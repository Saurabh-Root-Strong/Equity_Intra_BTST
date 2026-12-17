"""
fno_opt.py — the board's OPTIONS columns, from DCM Options Analysis' "Expiry by expiry" table.

User, 16 Dec 2026: Opt Near / Opt Next (one-session leg labels) replaced the same way the futures
columns were — by the DCM page's own read, called directly (no port):
    "Opt 1–2d"                        whole options book, last 5 sessions: contracts helping the
                                      price UP against contracts pushing it DOWN, all three
                                      monthlies summed, judged with DCM's own pre-registered rule
                                      (net share >= +15% bullish, <= -15% bearish).
    "Opt expiries (near · next · far)" each monthly contract's "Positions say" stance, in order.

WHY A BACKGROUND BUILD, NOT A CALL IN THE RENDER PATH
    DCM's contract_table() costs 8-24 s per stock (measured 16 Dec 2026: 36 queries, each opening
    and closing its own DuckDB connection, ~3.6 s of the 10 s is connect/close). 218 stocks would
    block the page for ~45 minutes. The read is END-OF-DAY — one F&O file a day — so it is built
    once per file date on a background thread (4 workers), saved to data/opt_stance/, and the page
    only reads the saved frame. Until it finishes the cells say so ("building 40/218").

WHAT IT IS NOT
    DCM measured the stance on 40 liquid stocks, Jan 2023 - Dec 2026: right to expiry 51.3% vs
    50.2% by chance (t +1.2), 5 sessions on 49.1% — NULL. It says who traded, not where the stock
    goes. The far month is QUIET almost every evening (stocks' far books barely trade).
"""
from __future__ import annotations

import datetime as dt
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

COL_LEAN = "Opt 1–2d"
COL_EXP = "Opt expiries (near · next)"
# User, 17 Dec 2026: far dropped, its slot = a number for the near contract. DCM has no survival
# ("pressure") model for options; its per-contract number is "Helping − pushing" -- the net share
# (helping − pushing) ÷ (helping + pushing) over 5 sessions that the near stance is judged on.
COL_NET = "Opt net (near)"
COLS = [COL_LEAN, COL_EXP, COL_NET]

_DIR = Path(__file__).resolve().parent.parent / "data" / "opt_stance"
# v2 (17 Dec 2026): "Opt 1–2d" = DCM's own book_read() on the same contract reads. v1 files used a
# private copy of the rule (500-contract floor only, no 1%-of-the-book activity floor) and are not
# reused: a v1 word can differ from what DCM's 1–2 day row shows for the same stock and evening.
# v3 (17 Dec 2026): each slot's 5-session net share (`<slot>_flow`) is saved too. While a v3 file
# is building, the v2 file of the same day still renders its words (net reads "…").
_VERSION = 3
_FALLBACK = (2,)             # older versions whose WORDS are still valid for display
_WORKERS = 4
_TRIES = 3                   # a symbol that hits a DuckDB lock is retried before it reads "—"

WORD = {"bullish": "🟢 BULLISH", "bearish": "🔴 BEARISH", "balanced": "⚪ BALANCED",
        "quiet": "· quiet", "no data": "—"}
LEAN = {"bullish": "🟢 up", "bearish": "🔴 down", "balanced": "⚪ Unclear",
        "quiet": "· quiet", "no data": "—"}

AUTO_BUILD = True            # tests switch this off (tests/conftest.py): a unit test must never
                             # start a 10-minute build against the real archive
_LOCK = threading.Lock()
_STATE: dict = {"day": None, "done": 0, "total": 0, "running": False, "error": ""}
_MEM: dict = {}              # day -> finished frame


def _file(day: dt.date, version: int = _VERSION) -> Path:
    return _DIR / f"opt_v{version}_{day:%Y%m%d}.parquet"


def _fallback(day: dt.date):
    """An older-version frame of the same day, or None: shown while the current version builds."""
    for v in _FALLBACK:
        f = _file(day, v)
        if f.exists():
            try:
                return pd.read_parquet(f)
            except Exception:                                # noqa: BLE001
                continue
    return None


def _thread_name(day: dt.date) -> str:
    return f"opt-stance-{day:%Y%m%d}"


def _read_one(day: dt.date, sym: str) -> dict:
    """One stock's row: per-slot stance + the summed 5-session flow. Never raises."""
    from src.analytics import options_stance as os_
    last = ""
    for k in range(_TRIES):
        try:
            tb = os_.contract_table(day, sym, "OPTSTK")
            break
        except Exception as exc:                            # noqa: BLE001 -- lock / transient
            last = type(exc).__name__
            time.sleep(1.5 * (k + 1))
    else:
        return {"symbol": sym, "err": last}
    out = {"symbol": sym, "err": "", "lean": "no data"}
    if tb is None or tb.empty:
        return out
    # the 1-2 day word: DCM's own call on the same rows its Options page sums (every contract read)
    out["lean"] = os_.book_read(tb)["word"]
    bull = bear = 0.0
    for r in tb.itertuples():
        if r.slot in ("near", "next", "far"):
            out[r.slot] = getattr(r, "stance", "no data") or "no data"
            fl = getattr(r, "flow5", np.nan)
            out[f"{r.slot}_flow"] = float(fl) if fl is not None and np.isfinite(fl) else np.nan
            b5, r5 = getattr(r, "bull5", np.nan), getattr(r, "bear5", np.nan)
            bull += b5 if np.isfinite(b5) else 0.0
            bear += r5 if np.isfinite(r5) else 0.0
    out["bull5"], out["bear5"] = bull, bear
    return out


def _build(day: dt.date, symbols: list) -> None:
    try:
        rows: list = []
        with ThreadPoolExecutor(max_workers=_WORKERS) as ex:
            for r in ex.map(lambda s: _read_one(day, s), symbols):
                rows.append(r)
                with _LOCK:
                    _STATE["done"] += 1
        df = pd.DataFrame(rows)
        for c in ("near", "next", "far", "bull5", "bear5", "err", "lean",
                  "near_flow", "next_flow", "far_flow"):
            if c not in df.columns:
                df[c] = np.nan if c in ("bull5", "bear5") or c.endswith("_flow") else ""
        df["lean"] = df["lean"].where(df["lean"].isin(list(LEAN)), "no data")
        failed = int((df["err"].fillna("") != "").sum())
        _DIR.mkdir(parents=True, exist_ok=True)
        if failed <= max(5, len(df) // 20):                 # a mostly-locked build is not saved
            tmp = _file(day).with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(_file(day))
        with _LOCK:
            _MEM.clear()
            _MEM[day] = df
            _STATE.update(running=False, error=(f"{failed} names unreadable" if failed else ""))
    except Exception as exc:                                 # noqa: BLE001
        with _LOCK:
            _STATE.update(running=False, error=f"build failed: {type(exc).__name__}")


def frame(day: dt.date, symbols: list) -> tuple:
    """(frame or None, status text). Starts the build for `day` if there is none. While the
    current version builds, an older version's frame of the same day is returned WITH the build
    status, so the words stay on screen and only the new part waits."""
    df, status = _frame_current(day, symbols)
    if df is None:
        fb = _fallback(day)
        if fb is not None:
            return fb, status
    return df, status


def _frame_current(day: dt.date, symbols: list) -> tuple:
    with _LOCK:
        if day in _MEM:
            return _MEM[day], ""
    f = _file(day)
    if f.exists():
        try:
            df = pd.read_parquet(f)
            with _LOCK:
                _MEM.clear()
                _MEM[day] = df
            return df, ""
        except Exception:                                    # noqa: BLE001 -- rebuild
            pass
    with _LOCK:
        if _STATE["running"]:
            if _STATE["day"] == day:
                return None, f"options columns building {_STATE['done']}/{_STATE['total']}"
            return None, "options columns waiting for another date's build"
        if any(t.name.startswith("opt-stance-") and t.is_alive() for t in threading.enumerate()):
            # a build started by an EARLIER copy of this module: Streamlit re-imports a changed
            # module (fresh _STATE) while the old thread runs on. Starting another would put 8
            # workers on the same DuckDB file. Let it finish.
            return None, "options columns: an earlier build is finishing — ↻ in a few minutes"
        if _STATE["day"] == day and _STATE["error"] and not _STATE["running"]:
            # finished but not saved (too many locked names): do not loop a 10-minute build
            return None, f"options build incomplete — {_STATE['error']}; ↻ refresh retries"
        if not AUTO_BUILD:
            return None, "options columns not built (auto-build off)"
        _STATE.update(day=day, done=0, total=len(symbols), running=True, error="")
    threading.Thread(target=_build, args=(day, list(symbols)), daemon=True,
                     name=_thread_name(day)).start()
    return None, f"options columns building 0/{len(symbols)}"


def reset_error() -> None:
    """↻ refresh: let a failed build run again."""
    with _LOCK:
        if not _STATE["running"]:
            _STATE.update(day=None, error="")


def cells(df: pd.DataFrame) -> pd.DataFrame:
    """Board cells indexed by symbol."""
    out = pd.DataFrame(index=df["symbol"].astype(str))
    has_net = "near_flow" in df.columns          # False on a v2 file still shown while v3 builds
    exp, net = [], []
    for r in df.itertuples():
        if getattr(r, "err", ""):
            exp.append("—")
            net.append("—")
            continue
        exp.append(", ".join(WORD.get(getattr(r, s, None) if isinstance(getattr(r, s, None), str)
                                      else "no data", "—") for s in ("near", "next")))
        net.append(net_cell(getattr(r, "near", None), getattr(r, "near_flow", np.nan))
                   if has_net else "…")
    out[COL_EXP] = exp
    out[COL_NET] = net
    out[COL_LEAN] = [("—" if getattr(r, "err", "") else LEAN.get(r.lean, "—"))
                     for r in df.itertuples()]
    return out[COLS]


def net_cell(stance, flow) -> str:
    """Signed net share, `+38%` / `−42%`. Only beside a stance DCM actually judged: a QUIET or
    no-data contract's share rests on a handful of trades (DCM withholds the word there), so it
    reads "—". The sign is the side: + helping the stock up, − pushing it down."""
    try:
        f = float(flow)
    except (TypeError, ValueError):
        return "—"
    if stance not in ("bullish", "bearish", "balanced") or not np.isfinite(f):
        return "—"
    v = round(100 * f)
    return f"+{v}%" if v > 0 else f"−{abs(v)}%" if v < 0 else "0%"


HELP_LEAN = (
    "**OPTIONS · NEXT 1–2 DAYS** — the whole options book (current + next + far month), last "
    "**5 sessions**, on the 17 strikes nearest the money: contracts **helping the stock up** "
    "(call buyers in, call writers out, put writers in, put buyers out) against contracts "
    "**pushing it down**. It is DCM Options Analysis' **next 1–2 days** row, by DCM's own code: "
    "net share ≥ +15% 🟢 up · ≤ −15% 🔴 down · between ⚪ Unclear · *quiet* = under 500 "
    "contracts, or under 1% of the book changing hands a session — the options twin of "
    "*Fut 1–2d*.\n\n"
    "**Measured (DCM, 40 stocks, 37,603 evenings, 2023–26): after any word the next 2 sessions "
    "rose about as often as on any day (largest |t| 1.8; 'stands out' needs 3) — NULL.** The word "
    "sides with the stock's last-5-session move 67% of the time: it mostly repeats the price. "
    "DCM's row adds the odds, the price side and the 2-session range the options price. "
    "EOD: previous close during a session."
)

HELP_NET = (
    "**NET (near contract)** — DCM's *Helping − pushing* for the near month: (contracts helping "
    "the stock up − contracts pushing it down) ÷ both, over the last 5 sessions. It is the number "
    "the near word is judged on: **≥ +15% BULLISH · ≤ −15% BEARISH · between BALANCED**. "
    "`+60%` = a one-sided book; `−18%` = barely bearish.\n\n"
    "**Not a pressure / survival %** — DCM has no such model for options; this is who traded, "
    "and the stance it sets is measured NULL for direction. **—** = near contract quiet or no "
    "reading · **…** = still building."
)

HELP_EXP = (
    "**OPTIONS · EXPIRIES** — DCM Options Analysis, *Expiry by expiry*, Stock options: each "
    "monthly contract's **Positions say**, in the order **near, next** (far dropped: quiet "
    "almost every evening).\n\n"
    "🟢 BULLISH = net ≥ +15% of contracts helping the stock up over 5 sessions · 🔴 BEARISH = "
    "≤ −15% · ⚪ BALANCED = between · *quiet* = too few contracts traded to say. On expiry day "
    "the expiring contract is not a row, so *near* is the next month.\n\n"
    "**Measured (DCM, 40 stocks, Jan 2023–Dec 2026): to expiry 51.3% right vs 50.2% by chance "
    "(t +1.2) — NULL.** What held is the straddle range (inside it 59% of expiries), not the "
    "direction. **—** = no stock options, or unreadable."
)
