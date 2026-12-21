"""
universe.py — WHICH stocks the Intraday structure board scans (user, 21 Dec 2026).

    F&O stocks      names with a stock future TODAY (~218, fno_now). Before 21 Dec 2026 this was
                    every name EVER in F&O (307, 89 since dropped) -- that list ("fno_all")
                    stays the BTST lanes' universe, the one their edge was validated on
    Nifty 500       NIFTY 500 plus the F&O names outside it (~500)
    All sector-board stocks
                    every stock DCM's Sector Performance board counts, with a median
                    turnover of at least ALL_MIN_CR (Rs Cr/day) over its last 21 sessions (~1,000)

WHAT A WIDER UNIVERSE COSTS — measured, not guessed. The board runs on NSE's website
(config.BOARD_FEED). One NSE call is ~0.3 s (NseClient min_gap) and every scanned name needs one
minute-price call; a name outside NIFTY 500 also needs its own quote call, because NSE's bulk
quote covers NIFTY 500 only. So a cold scan is roughly:

    F&O ~1.5 min · Nifty 500 ~3 min · All ~6 min

(268 s measured for 578 names; scales with the count). The board keeps names that traded
>= config.BOARD_LIQ_MIN_LACS (Rs 10 Cr, user 21 Dec 2026; was Rs 20 Cr) on the last session:
F&O 218 of 218, Nifty 500 452 of 501, All 715 of 967 on the 21 Dec close.

and the 5-second price tick re-prices only names inside NIFTY 500 (live._tick_symbols): ~500
single-name calls every 5 s would never finish.

INTRADAY HISTORY. The 15m/1h/2h/4h frames splice today's bars onto prior sessions from the local
candle cache. A name the board has never scanned has none. NIFTY 500 names get prior sessions from
the always-on capture's NSE tape (data/nse_tape, ~15 days), so they read from the first scan; a
name outside NIFTY 500 has no tape and its intraday frames stay n/a until the cache is
backfilled (scripts/backfill_15m.py) or the board has scanned it for a few sessions. 1D and 1W
come from the EOD archive and work for every name at once.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pandas as pd

from . import data

TIERS = ("fno", "n500", "all")
LABEL = {
    "fno": "F&O stocks",
    "n500": "Nifty 500",
    "all": "All sector-board stocks",
}
ALL_MIN_CR = 5.0                 # Rs Cr/day: DCM w0 (21-session median turnover, before the day)
N500_CSV = Path(__file__).resolve().parent.parent / "data" / "universe" / "nifty500.csv"
N500_MAX_AGE_DAYS = 7            # NSE rebalances semi-annually; a weekly refresh is plenty
_TTL = 600.0
_CACHE: dict = {}                # tier -> (frozenset, note, stored_at)
_LOCK = threading.Lock()


def _fetch_n500() -> list[str]:
    from urllib.parse import quote
    from . import nse_fallback as nf
    j = nf._client().get("/api/equity-stock-indices?index=" + quote("NIFTY 500"))
    rows = (j.get("data") or []) if isinstance(j, dict) else []
    return sorted({str(r.get("symbol") or "") for r in rows
                   if r.get("priority") != 1 and r.get("symbol")})


def nifty500() -> tuple[frozenset, str]:
    """(NIFTY 500 members, note). Disk copy refreshed weekly from NSE; a failed refresh keeps
    the old copy (membership changes twice a year), and only no copy at all gives an empty set."""
    old: list[str] = []
    age = None
    if N500_CSV.exists():
        try:
            old = pd.read_csv(N500_CSV)["symbol"].astype(str).tolist()
            age = (time.time() - N500_CSV.stat().st_mtime) / 86400.0
        except Exception:                                   # noqa: BLE001
            old = []
    if old and age is not None and age < N500_MAX_AGE_DAYS:
        return frozenset(old), ""
    try:
        new = _fetch_n500()
        # NSE serves 500 rows (501 with the index row, dropped above). A short answer is a
        # half-loaded page, not a membership change: keep the old copy.
        if len(new) >= 450:
            N500_CSV.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"symbol": new}).to_csv(N500_CSV, index=False)
            return frozenset(new), ""
    except Exception:                                       # noqa: BLE001
        pass
    if old:
        return frozenset(old), f"NIFTY 500 list is {age:.0f} days old (NSE refresh failed)"
    return frozenset(), "NIFTY 500 list unavailable (NSE unreachable, no saved copy)"


_GOOD: dict = {}                 # name -> last good frozenset, outlives a failed read


def _keep_good(name: str, res: tuple, what: str) -> tuple:
    """A good read is remembered; a failed one (empty set + note) falls back to the last good
    list, still noted. DCM's nightly sync holds its DuckDB file for writing, and every read in
    that window fails: without this the F&O tab jumped to every name ever in F&O, and the All
    tier lost its DCM names, for a scan, then jumped back."""
    syms, note = res
    if syms and not note:
        _GOOD[name] = syms
        return res
    if not syms and _GOOD.get(name):
        return _GOOD[name], f"{note} — using the last good {what}"
    return res


def dcm_stocks(min_cr: float = ALL_MIN_CR) -> tuple[frozenset, str]:
    """Every stock on DCM's sector board on its newest session with w0 >= min_cr (the last good
    list while DCM is unreadable)."""
    return _keep_good(f"dcm{min_cr:g}", _dcm_stocks(min_cr), "DCM list")


def _dcm_stocks(min_cr: float) -> tuple[frozenset, str]:
    """Reads DCM's own cache file, so the list is exactly the board the stance comes from."""
    from . import sector_view
    try:
        sst = sector_view._sst()
        latest = sst.latest_session()
        if latest is None:
            return frozenset(), "DCM has no cash data"
        f = sector_view._files(sst, latest)["stocks"]
        if not f.exists():
            return frozenset(), "DCM sector board not built yet"
        d = pd.Timestamp(latest)
        s = pd.read_parquet(f, columns=["symbol", "trade_date", "w0"],
                            filters=[("trade_date", "==", d)])
        s = s[pd.to_numeric(s["w0"], errors="coerce") >= float(min_cr)]
        return frozenset(s["symbol"].astype(str)), ""
    except Exception as exc:                                # noqa: BLE001
        return frozenset(), f"DCM sector board unreadable ({type(exc).__name__})"


FNO_NOW_MAX_LAG_DAYS = 7         # F&O list older than this vs the cash archive -> fall back


def _fno_latest() -> tuple:
    """(latest F&O bhavcopy date, names with a stock future that day)."""
    with data._connect() as c:
        last = c.execute("select max(trade_date) from fno_bhavcopy "
                         "where instrument='FUTSTK'").fetchone()[0]
        if last is None:
            return None, frozenset()
        rows = c.execute("select distinct symbol from fno_bhavcopy where instrument='FUTSTK' "
                         "and trade_date=?", [last]).fetchall()
    return pd.Timestamp(last), frozenset(str(r[0]) for r in rows)


def fno_now() -> tuple[frozenset, str]:
    """(today's single-stock F&O list, note) -- the names with a stock future on the newest F&O
    bhavcopy session. data.fno_universe() is every name EVER in F&O since 2022 (307 on 21 Dec
    2026, 89 of them since dropped): right for the backtests and the validated BTST lane, which
    were measured on it, wrong for a tab labelled "F&O stocks". Falls back to that all-time list,
    with a note, when the F&O table is unreadable or lags the cash archive."""
    with _LOCK:
        hit = _CACHE.get("_fno_now")
    if hit and time.time() - hit[2] < _TTL:
        return hit[0], hit[1]
    bad = ""
    try:
        d, s = _fno_latest()
        cash = data.last_trading_date()
        if d is None or len(s) < 100:
            bad = "today's F&O list unreadable"
        elif cash is not None and (pd.Timestamp(cash) - d).days > FNO_NOW_MAX_LAG_DAYS:
            res = (s, f"F&O list is from {d:%d %b} (F&O sync behind the cash archive)")
        else:
            res = (s, "")
            _GOOD["fno_now"] = s
    except Exception as exc:                                # noqa: BLE001
        bad = f"today's F&O list unreadable ({type(exc).__name__})"
    if bad:
        if _GOOD.get("fno_now"):                            # e.g. DCM's nightly sync holds the file
            res = (_GOOD["fno_now"], f"{bad} — using the last good F&O list")
        else:
            try:
                res = (frozenset(data.fno_universe()), f"{bad} — showing every name ever in F&O")
            except Exception:                               # noqa: BLE001
                res = (frozenset(), f"{bad} — no F&O list at all")
    with _LOCK:
        _CACHE["_fno_now"] = (res[0], res[1], time.time() - (_TTL - 60 if res[1] else 0))
    return res


def symbols(tier: str) -> tuple[frozenset, str]:
    """(symbols to scan, note). Today's F&O names are ALWAYS included, so a wider tier is a
    strict superset of the F&O tab. The note is empty unless the tier fell short.

    "fno_all" (not offered in the UI) is every name EVER in F&O: the universe the BTST edge was
    validated on, so the BTST Live snapshot, tf_scan, replay and scalp keep reading it."""
    if tier == "fno_all":
        return frozenset(data.fno_universe()), ""
    tier = tier if tier in TIERS else "fno"
    fno, fnote = fno_now()
    if tier == "fno":
        return fno, fnote
    with _LOCK:
        hit = _CACHE.get(tier)
    if hit and time.time() - hit[2] < _TTL:
        return hit[0], hit[1]
    n5, note = nifty500()
    out, notes = set(fno) | set(n5), [n for n in (fnote, note) if n]
    if tier == "all":
        ds, dnote = dcm_stocks()
        out |= set(ds)
        if dnote:
            notes.append(dnote + " — scanning Nifty 500 + F&O instead")
    res = (frozenset(out), " · ".join(notes))
    with _LOCK:
        # a short answer (DCM building, NSE down) is retried after a minute, not ten
        _CACHE[tier] = (res[0], res[1], time.time() - (_TTL - 60 if res[1] else 0))
    return res


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()
        _GOOD.clear()


SCAN_COST = {"fno": "~1.5 min", "n500": "~3 min", "all": "~6 min"}

HELP = (
    "**Which stocks the scan reads.** Every tier keeps all the F&O names.\n\n"
    "• **F&O stocks** — names with a stock future **today** (~218; names NSE has dropped "
    "from F&O are not here, but stay in Nifty 500 / All if they qualify).\n"
    "• **Nifty 500** — NIFTY 500 plus the F&O names outside it.\n"
    f"• **All sector-board stocks** — every stock on DCM *Sector Performance* trading at "
    f"least ₹{ALL_MIN_CR:g} Cr a day (median of its last 21 sessions), ~990 names.\n\n"
    "Every tier then keeps only names that trade **≥ ₹10 Cr**: on the last session, OR as their "
    "20-session median (a liquid name on a quiet day), OR today so far (a name surging now, "
    "Nifty 500 names, picked up at the next re-scan). 21 Dec: 218 / 473 / 783 names.\n\n"
    "**Cost** (NSE website feed, ~0.3 s a call): a cold scan takes about "
    f"{SCAN_COST['fno']} / {SCAN_COST['n500']} / {SCAN_COST['all']}, and the hourly auto "
    "re-scan pays it again. Prices tick every 5 s only for names inside NIFTY 500; the rest "
    "show the scan's price.\n\n"
    "**Intraday frames need history.** Names outside NIFTY 500 have no NSE tape, so their "
    "15m / 1h / 2h / 4h read n/a until the local candle cache has a few sessions of them. "
    "**1D / 1W (Positional) work for every name at once** — they come from the EOD archive.\n\n"
    "F&O columns read — for names without futures; the delivery columns work for all."
)
