"""
backfill_15m.py — seed the 15m candle cache for board names that have no intraday history.

WHY (21 Dec 2026). The Intraday board's universe selector can read Nifty 500 or every DCM
sector-board stock. NIFTY 500 names get prior sessions from the NSE tape, but a name OUTSIDE it
has no tape: its 1h/2h/4h frames stay n/a until the board has scanned it for many sessions (4h
needs ~10). One Fyers /history call per name (15-minute bars, DAYS back) fills the local cache at
once, after which the board's own NSE scans keep it current.

BUDGET. Fyers Standard allows 5,000 Data calls a day, and the board's design (10 Dec 2026) gives
the day to the Index F&O option chains. So this script:
  * refuses to run 09:00-15:35 IST on a weekday (the chains are using the budget) unless --force;
  * counts its calls in the same data/fyers_calls.json the app uses;
  * stops before the day's count reaches --budget-stop (default 4,900);
  * paces 1.3 s a call (Fyers also caps 50 a minute).

    python scripts/backfill_15m.py --tier all --dry-run     # list what it would fetch
    python scripts/backfill_15m.py --tier all               # fetch
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from pathlib import Path

os.environ["EQBTST_BOARD_FEED"] = "fyers"        # THIS process only: let /history through
os.environ.setdefault("CLOUD_MODE", "true")       # DCM read-only
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eqbtst import data, live, nse_fallback as nf, universe   # noqa: E402

PACE_S = 1.3


def _sessions_cached(sym: str) -> int:
    c = nf.cache_get(sym)
    return 0 if c is None or c.empty else int(c["ts"].dt.date.nunique())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=("n500", "all"), default="all")
    ap.add_argument("--days", type=int, default=60, help="calendar days of 15m bars (max ~100)")
    ap.add_argument("--min-sessions", type=int, default=10,
                    help="skip names whose cache already holds this many sessions")
    ap.add_argument("--budget-stop", type=int, default=4900)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="run during market hours anyway")
    a = ap.parse_args()

    now = dt.datetime.now()
    if not a.force and now.weekday() < 5 and dt.time(9, 0) <= now.time() <= dt.time(15, 35):
        print("Market hours: the Fyers budget belongs to the Index F&O chains now. "
              "Run after 15:35, or pass --force.")
        return 2

    syms, note = universe.symbols(a.tier)
    if note:
        print("note:", note)
    live.widen_board(syms)
    traded = set(live.liquid_universe(None, tier=a.tier, min_lacs=live.config.BOARD_LIQ_MIN_LACS, board=True)["symbol"])   # the names the board scans
    n500, _ = universe.nifty500()
    fno = set(data.fno_universe())
    want = sorted(s for s in traded if s not in fno and s not in n500
                  and _sessions_cached(s) < a.min_sessions)
    print(f"{a.tier}: {len(traded)} scanned names, {len(want)} outside NIFTY 500 / F&O with "
          f"< {a.min_sessions} cached sessions")
    if a.dry_run or not want:
        print(" ".join(want))
        return 0

    tok = live.fyers_token_status()
    print(tok["describe"].split("|")[-1].strip())       # status only, never the token
    if not tok["usable"]:
        print("Fyers token not usable — log in first (morning_token.bat).")
        return 3

    done = fail = 0
    for i, s in enumerate(want, 1):
        calls = int((live._read_calls_file() or {}).get("calls", 0)) \
            if (live._read_calls_file() or {}).get("date") == str(dt.date.today()) else 0
        if calls >= a.budget_stop:
            print(f"stopping: {calls} Fyers calls today (budget stop {a.budget_stop})")
            break
        t0 = time.time()
        try:
            df = live.fetch_intraday(s, "15m", lookback_days=a.days)
        except Exception as exc:                               # noqa: BLE001
            df = None
            print(f"  {s}: {type(exc).__name__}")
        if df is not None and not df.empty and df.attrs.get("src") != "NSE":
            done += 1
        else:
            fail += 1
        if i % 20 == 0 or i == len(want):
            print(f"  {i}/{len(want)}  ok {done}  failed {fail}")
        time.sleep(max(0.0, PACE_S - (time.time() - t0)))
    print(f"done: {done} cached, {fail} failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
