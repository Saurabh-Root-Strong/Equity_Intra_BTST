"""
sector_view.py — the board's SECTOR / SUBSECTOR stance, from DCM Sector Performance.

User, 21 Dec 2026: the `sector tilt` cell reads
    sector view ┃ subsector view ┃ tilt (as before)
    🟢 LONG 77% ┃ 🟢 LONG 64% ┃ 🟢 OW #5/24 · Days → 2 · with your LONG
where the first two parts are DCM's "Sector by sector — trend stance" table and its subsector
drill-down (src/analytics/sector_stance.py): the stance (each basket's 21-session move against its
own year: LONG / SHORT beyond |z| 0.25, FLAT inside) and its PRESSURE (the measured chance that
stance is still the same 10 sessions on; FLAT has none).

CALLED, NOT PORTED (same rule as fno.py): sst.board() on DCM's own cache files, so this board and
the DCM page cannot disagree. Verified 21 Dec 2026: Textiles 77%, Automobile 48%, Forgings 64% --
the page's numbers; one all-subsectors call equals DCM's per-sector call.

WHAT IT IS NOT (DCM's study, 2018-07..2026-12): the sector stance earns nothing sector by sector
(+5.1%/yr, t +1.0); pressure forecasts how LONG a label lasts (AUC 0.68), not how far price goes.
Context, like the tilt: nothing in the engine reads it.

COST: ~4 s per as-of day (the 282-subsector board), cached on success only. If DCM's cache files
for the newest cash file do not exist yet, DCM builds them (~40 s) on a background thread and the
cells say "⏳" meanwhile -- the render path never waits for it.
"""
from __future__ import annotations

import datetime as dt
import os
import threading
import time

import pandas as pd

SEP = " ┃ "
HEADER = "sector ┃ sub-sector ┃ tilt"
_WORD = {"long": "🟢 LONG", "short": "🔴 SHORT", "flat": "⚪ FLAT"}
_LOOKBACK_DAYS = 60          # stock rows read: the leaders window is 21 sessions; a stock not
                             # traded for 60 days has no subsector reading here ("—")
_RETRY_S = 60
_BEHIND_S = 600              # re-read interval while DCM's newest stance is older than the as-of
_CACHE: dict = {}            # day -> (result, stored_at, ok)
_LOCK = threading.Lock()
_BUILD = "sector-stance-build"
AUTO_BUILD = True            # tests switch this off (tests/conftest.py)


def _sst():
    os.environ.setdefault("CLOUD_MODE", "true")            # DCM read-only: see fno.py
    from eqbtst import fno
    if fno._dcm() is None:                                 # puts DCM on sys.path
        raise RuntimeError("DCM not importable")
    from src.analytics import sector_stance as sst
    return sst


def _files(sst, latest):
    key = sst.file_stamp(latest)
    d = sst._cache_dir()
    return {x: d / f"{x}_{key}.parquet" for x in ("panel", "stocks", "subs")}


def _build(latest) -> None:
    try:
        sst = _sst()
        sst.get_panel(latest)                              # writes the three files
    except Exception:                                      # noqa: BLE001 -- retried on the next read
        pass
    finally:
        try:
            sst._MEM.clear()                               # do not keep ~300 MB in this process
        except Exception:                                  # noqa: BLE001
            pass


def _cell(stance, pressure, thin: bool = False) -> str:
    w = _WORD.get(str(stance))
    if w is None:
        return "—"
    if stance in ("long", "short") and pressure == pressure and pressure is not None:
        w += f" {float(pressure):.0%}"
    return w + (" ·thin" if thin else "")


def _read(day: dt.date) -> tuple:
    """({symbol: (sector cell, subsector cell)}, meta). Never raises."""
    try:
        sst = _sst()
        latest = sst.latest_session()
        if latest is None:
            return {}, {"reason": "no cash data in DCM"}
        f = _files(sst, latest)
        if not all(x.exists() for x in f.values()):
            if any(t.name == _BUILD and t.is_alive() for t in threading.enumerate()):
                return {}, {"reason": "⏳ DCM sector stance building", "building": True}
            if not AUTO_BUILD:
                return {}, {"reason": "DCM sector stance not built (auto-build off)"}
            threading.Thread(target=_build, args=(latest,), daemon=True, name=_BUILD).start()
            return {}, {"reason": "⏳ DCM sector stance building", "building": True}
        d = pd.Timestamp(min(day, latest))                 # as-of, never after
        p = pd.read_parquet(f["panel"])
        sp = pd.read_parquet(f["subs"])
        s = pd.read_parquet(f["stocks"], filters=[("trade_date", ">=", d - pd.Timedelta(days=_LOOKBACK_DAYS)),
                                                  ("trade_date", "<=", d)])
        if p.empty or s.empty:
            return {}, {"reason": f"no sector reading on {d:%d %b}"}
        m, _ = sst.pressure_model(p, d)
        sb = sst.board(p, s, d, m)
        m2, _ = sst.pressure_model(sp, d, min_n=sst.SUB_MIN_FIT_NAMES)
        ub = sst.board(sp, s, d, m2, level="sub", min_n=sst.SUB_MIN_NAMES)
        if sb.empty:
            return {}, {"reason": f"no sector reading on {d:%d %b}"}
        sec = {r.sector: _cell(r.stance, r.pressure) for r in sb.itertuples()}
        sub = {r.sector: _cell(r.stance, r.pressure, bool(r.thin)) for r in ub.itertuples()} \
            if len(ub) else {}
        raw = {r.sector: (str(r.stance), r.pressure) for r in sb.itertuples()}
        # each stock's sector and subsector as DCM files it, on its last session up to the as-of
        last = s.sort_values("trade_date").drop_duplicates("symbol", keep="last")
        out = {}
        for sym, a, b in zip(last["symbol"].astype(str), last["sector"].astype(str), last["sub"].astype(str)):
            st_, pr = raw.get(a, ("", float("nan")))
            # (sector cell, subsector cell, sector stance, sector name, pressure)
            out[sym] = (sec.get(a, "—"), sub.get(a + sst.SEP + b, "—"), st_, a, pr)
        return out, {"reason": "", "date_used": sb["trade_date"].iloc[0].date()}
    except Exception as exc:                               # noqa: BLE001
        return {}, {"reason": f"sector stance read failed: {type(exc).__name__}"}


def views(day: dt.date) -> tuple:
    """Success-only cache (a failed read retries after _RETRY_S; see fno._breakdown)."""
    with _LOCK:
        hit = _CACHE.get(day)
    if hit and (hit[2] or time.time() - hit[1] < _RETRY_S):
        return hit[0]
    res = _read(day)
    ok = not res[1].get("reason")
    # a failure is re-tried after _RETRY_S; a build in progress is re-checked after ~10 s
    stored = time.time() - (_RETRY_S - 10 if res[1].get("building") else 0)
    # A read OLDER than the day asked for is provisional: in the evening the cash archive can
    # reach today before DCM has built today's stance, and a permanent cache would serve
    # yesterday's stance under today's date until the process restarts. Re-read every
    # _BEHIND_S (a re-read costs ~4 s) until DCM catches up.
    du = res[1].get("date_used")
    if ok and du is not None and du < day:
        ok = False
        stored = time.time() - (_RETRY_S - _BEHIND_S)
    with _LOCK:
        if len(_CACHE) >= 8:
            _CACHE.clear()
        _CACHE[day] = (res, stored, ok)
    return res


def prefix(df: pd.DataFrame, as_of, col: str = "sector tilt") -> pd.DataFrame:
    """Prepend `sector ┃ subsector ┃` to the tilt cell. A stock DCM does not map (ETF, no cash
    trades in 60 days) reads "— ┃ —"; an unreadable DCM reads one short reason, never a raise."""
    if df is None or df.empty or "symbol" not in df.columns or col not in df.columns:
        return df
    try:
        day = pd.Timestamp(as_of).date()
    except Exception:                                      # noqa: BLE001
        return df
    v, meta = views(day)
    out = df.copy()
    if not v:
        lead = "⏳" if meta.get("building") else "—"
        out[col] = [f"{lead}{SEP}{lead}{SEP}{t}" for t in out[col].astype(str)]
        return out
    out[col] = [f"{v.get(s, ('—', '—'))[0]}{SEP}{v.get(s, ('—', '—'))[1]}{SEP}{t}"
                for s, t in zip(out["symbol"].astype(str), out[col].astype(str))]
    return out


# ── the side gate (user, 21 Dec 2026) ─────────────────────────────────────────────────────
# "For the LONG tab the stocks come from the sectors whose trend stance is LONG, for the SHORT
# tab from the sectors whose stance is SHORT." A LONG setup in a SHORT or FLAT sector -- or in a
# stock DCM's board does not carry -- moves to No side with the reason; names the setup gives no
# side are untouched. The stance is EOD: during a session it is the previous close's, so it
# cannot change between scans and the gate never flickers on the 5 s tick.
GATE_COL = "sector gate"
_NEED = {"LONG": "long", "SHORT": "short"}
# ONLY A STANCE ABOVE 40% OPENS A TAB (user: 21 Dec 2026 at 50%, 22 Dec 2026 moved to "more than
# 40%"). DCM's pressure = the walk-forward chance the sector keeps its stance 10 sessions on.
# Measured on DCM's own panel (2020-26, refit each January, sector excess over the same day's
# other sectors, signed by the stance; bands on the % the cell shows):
#   <= 40%  -0.009%/1 session (t -0.4) · -0.357%/10 non-overlapping (t -1.75)   12% of rows
#   41-49%  -0.006%/1 session (t -0.3) · +0.112%/10 non-overlapping (t +0.5, 6 of 7 yrs +)  12%
#   >= 50%  +0.036%/1 session (t +4.1) · +0.165%/10 non-overlapping (t +2.2)    76%
#   >  40%  +0.029%/1 session (t +3.7) · +0.150%/10 non-overlapping (t +2.25)   88%
# The real dead zone is 40% and under (DCM's "near the flip"): it runs AGAINST its own stance.
# 41-49% is weak but not wrong-way over 10 sessions, so admitting it costs ~0.015%/10 sessions for
# ~15% more names. A missing pressure (DCM's model not fitted) falls back to the stance alone.
GATE_MIN_PRESSURE = 0.40         # a stance must show MORE than this (41%+) to open a tab


def gate(df: pd.DataFrame, as_of, side) -> tuple:
    """(allowed mask, reason series, meta) for `df` rows whose side is `side` (a Series aligned
    with df, or a column name). Rows with any other side are always allowed. When DCM cannot be
    read the mask is all True and meta["reason"] says why -- the caller must say so loudly."""
    idx = df.index if df is not None else pd.Index([])
    allow = pd.Series(True, index=idx)
    why = pd.Series("", index=idx, dtype=object)
    if df is None or df.empty or "symbol" not in df.columns:
        return allow, why, {"reason": "", "on": False}
    sd = df[side] if isinstance(side, str) else side
    sd = pd.Series(sd, index=idx).astype(str)
    try:
        day = pd.Timestamp(as_of).date()
    except Exception:                                      # noqa: BLE001
        return allow, why, {"reason": "no as-of date", "on": False}
    v, meta = views(day)
    if not v:
        return allow, why, {"reason": meta.get("reason") or "DCM sector stance unavailable",
                            "on": False, "building": bool(meta.get("building"))}
    n_weak = n_na = 0
    for i, sym, sv in zip(idx, df["symbol"].astype(str), sd):
        need = _NEED.get(sv.upper())
        if need is None:
            continue
        rec = v.get(sym)
        if rec is None or len(rec) < 4 or not rec[2]:
            allow[i] = False
            why[i] = f"{sv.upper()} setup · not on DCM's sector board"
            continue
        if rec[2] != need:
            allow[i] = False
            why[i] = f"{sv.upper()} setup · {rec[3]} is {rec[0]}"
            continue
        pr = rec[4] if len(rec) > 4 else None
        try:
            pr = float(pr)
        except (TypeError, ValueError):
            pr = float("nan")
        if pr != pr:                                   # model not fitted: the stance alone decides
            n_na += 1
        # judged on the % the cell SHOWS: 0.404 reads "LONG 40%" and is blocked, 0.406 reads 41%
        elif round(pr * 100) <= round(GATE_MIN_PRESSURE * 100):
            allow[i] = False
            n_weak += 1
            why[i] = (f"{sv.upper()} setup · {rec[3]} is {rec[0]} — near the flip "
                      f"({GATE_MIN_PRESSURE:.0%} or under)")
    return allow, why, {"reason": "", "on": True, "date_used": meta.get("date_used"),
                        "blocked": int((~allow).sum()), "weak": n_weak, "press_na": n_na}


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


HELP = (
    "**Read it as `sector ┃ sub-sector ┃ tilt`.**\n\n"
    "**Sector and sub-sector** = DCM *Sector Performance* (trend stance table and its sub-sector "
    "drill-down): 🟢 LONG / 🔴 SHORT = the basket's 21-session move beyond its usual range, "
    "⚪ FLAT inside it. The % is DCM's **pressure** — the measured chance the stance is still the "
    "same 10 sessions on (80%+ firm · 65–79 holding · 50–64 fading · under 50 near the flip). "
    "**How long, not how far.** *·thin* = a sub-sector of 1–2 stocks (it is that stock).\n\n"
    "Measured (DCM, 2018–26): the sector stance earns nothing sector by sector (t +1.0) — "
    "description, not a call. EOD: during a session it is the previous close.\n\n---\n\n"
)
