"""
fno.py — near/next-month FUTURES and OPTIONS positioning per stock, read onto this board.

WHY THIS EXISTS
    The board reads the CASH tape (price, delivery, structure). It says nothing about what the
    derivatives book is doing in the same name. Daily_Cash_Market already computes that per
    symbol from the NSE F&O bhavcopy, and it is the same read its sector pages show, so the two
    screens agree by construction.

WHY IT CALLS DCM INSTEAD OF PORTING IT
    sector_tilt.py is a hand-ported copy of a DCM engine, and upstream has already re-specified
    and then REVERTED it — twice — leaving this board publishing different badges than the DCM
    page for the same sector, silently, until someone eyeballed it. That cost two re-syncs and
    two dense parity walks.
    This module does not repeat that mistake. `get_fno_expiry_breakdown_by_symbol()` returns the
    WHOLE universe in one call in ~0.5s, which is cheaper than the port would be, so there is no
    performance argument for copying it. Calling upstream directly makes drift impossible.

    THE ONE THING THAT MUST NOT BE FORGOTTEN: DCM's ConnectionManager opens DuckDB READ-WRITE
    unless CLOUD_MODE is set, and DuckDB is many-readers-OR-one-writer. Importing DCM without
    that flag takes the EXCLUSIVE lock on the archive — locking out DCM's own dashboard, its
    nightly sync, and this board's own readers. CLOUD_MODE is set BEFORE the import, every time.

FUTURES COLUMNS (since 16 Dec 2026) — "Fut 1–2d" and "Fut expiries" come from DCM's
    futures_stance engine (the Futures Analysis "trend stance" table), not from the
    breakdown below; see _futures_view() and HELP_FUT_LEAN / HELP_FUT_EXP. The futures
    notes that follow describe the RETIRED cycle columns and are kept for the record.

WHAT THE LABELS MEAN
    FUTURES (retired) — the classic OI x price matrix, on that expiry's own contract:
        🟢 LB  Long Buildup     price up,   OI up    → new longs
        🔴 SB  Short Buildup    price down, OI up    → new shorts
        🔵 SC  Short Covering   price up,   OI down  → shorts buying back
        🟠 LU  Long Unwinding   price down, OI down  → longs leaving
        ⟳ rolling — within 3 sessions of the monthly roll, where OI change is mechanical
                     (everyone moves to the next contract) and means nothing directional.
    OPTIONS — OI x PREMIUM per leg, then combined:
        C.Buying / P.Buying    OI up,   premium up   → demand for that leg
        C.Writing / P.Writing  OI up,   premium down → supply (someone is selling it)
        C.SC / P.SC            OI down, premium up   → writers buying back
        C.LE / P.LE            OI down, premium down → buyers giving up
    Puts read INVERTED against calls: writing or closing a put is bullish, buying one is bearish.
    🔥 Bull C.Buy+P.Wrt = both legs bullish · ❄️ Bear C.Wrt+P.Buy = both bearish ·
    📊 Range C+P.Wrt = both legs WRITTEN (short volatility) · ⚡ Vol Bet C+P.Buy = both bought.
    PCR is appended as context, not as the call.
    CYCLE columns — the same reads taken over the MONTHLY EXPIRY CYCLE rather than one session:
        "🟢 LB +13% | +2, +3, +2, +6" — cumulative OI change since the last monthly roll on
        the SAME contract, then the last four DAILY steps, so a build still running is visually
        distinct from one that stalled a week ago. "⚠" means TODAY moved AGAINST the build.
        The CODE is PEER-RELATIVE (ranked against the other ~207 names); the number is raw.
    THE FUTURES COLUMNS CARRY THE CYCLE READ, THE OPTIONS COLUMNS THE 1-DAY READ. Not a style
    choice — see the block above COLS for the measurement behind each. Upstream also publishes
    an options CYCLE label ("🟢 Bull | CE Buy3 PE Wrt5 /6d", the cycle's daily verdicts
    counted); it is deliberately NOT carried, for the coverage reason recorded there.

WHAT IT IS NOT — READ THIS BEFORE YOU TRADE OFF THESE COLUMNS
    1. NOT MEASURED IN THIS BOOK, AND THE NEAREST THINGS THAT WERE ARE NULL. CE/PE OI crossover
       has IC ~ 0 here (mildly contrarian if anything); EOD OI walls did not bound next-day range
       better than an ATR band; max pain did not pin (49% vs a 50% coin). So these are CONTEXT,
       exactly like the sector tilt — nothing in the engine reads them and no filter uses them.
    2. THEY ARE EOD, NOT LIVE. The F&O bhavcopy publishes after the close, so during a session
       these columns describe YESTERDAY's positioning next to a live price. `meta["stale_days"]`
       says how far behind, and the board prints it rather than letting you assume it is today.
    3. NEXT-MONTH OI CHANGE IS NOISY EARLY IN THE CYCLE. A contract with a small base can print
       +143% off a handful of lots. Read the SIGN and the label, not the magnitude.
    4. A BLANK IS UPSTREAM WITHHOLDING, NOT A GAP. Rather than print a large percentage off a
       handful of lots, upstream refuses to label a contract that has not filled up. It is
       also the reason the options CYCLE read is not carried at all (100% blank on cycle
       day 1, 66.8% on day 6).
       THIS IS NOT RARE, AND AN EARLIER VERSION OF THIS NOTE UNDERSTATED IT BADLY by
       quoting the MID-CYCLE rate (0.0% near, 0.5% next) as though it held all month. Three
       guards blank these columns and they stack around the monthly roll:
         * cycle day 0        the cumulative has no anchor yet -- 100% of names, all expiries
         * pre-expiry (3d)    the near contract is being closed out market-wide -- near only
         * fill-up guard      the next contract is still ramping -- next only, and it ratchets
                              through the cycle (measured Aug-2026: 0% -> 13% -> 33% -> 100%)
       Net: FUT NEAR IS BLANK FOR 5 CONSECUTIVE SESSIONS PER CYCLE (~25% of all sessions) and
       FUT NEXT FOR ROUGHLY 8-10 (~45%). Measured across the Jul and Aug 2026 cycles, both of
       which show the identical shape. The columns recover in full on cycle day 1.
       A "-" here is the engine declining to make a claim, and around the roll that is the
       CORRECT state -- see note 7.
    5. STILL NO MEASURED FORWARD INFORMATION. Upstream tested the cycle read at every horizon
       and found under 0.08pp. It DESCRIBES positioning; it does not predict.
    7. THE BLANK IS THE SAFE STATE; THE FIRST POPULATED DAY IS THE ONE TO DISTRUST. On
       2026-08-27 -- cycle day 1, the session these columns come back -- the archive held a
       corrupt F&O ingest: futures OI 98.6% below the prior session, traded contracts 207x
       above it, prices correct so nothing looked wrong. Every upstream guard passed it,
       because the cycle read is PEER-RELATIVE: when a whole session is wrong every name is
       wrong by the same amount, so nothing is an outlier. It rendered at stale_days=0,
       "same session as the board". Upstream now refuses such a session at the write
       (FUTSTK OI outside [0.33, 3.0]x the previous session), but the lesson stands: these
       columns fail LOUDLY as a dash and QUIETLY as a number.
    8. ONLY 208 OF THE ~268 NAMES ON THIS BOARD HAVE F&O AT ALL. SEBI's tightened eligibility
       phased many out (ACC's last futures bar was 2025-07-31, BATAINDIA's 2025-02-27). A "—"
       is a correct answer, not a gap in the data.
"""
from __future__ import annotations

import datetime as dt
import functools
import threading
import time
import os
import sys

import pandas as pd

from eqbtst import config

# DCM computes a `far` month too; deliberately not carried — far-month stock contracts are thin
# enough that the label is mostly noise, and upstream blanks it behind a volume gate anyway.
#
# FOUR columns, and the choice of WHICH read each carries is measured, not stylistic.
#
# FUTURES -> the CYCLE read. Upstream also publishes a 1-day futures label, and it is fully
# REDUNDANT: measured on 208/208 names, both expiries, the 1-day % is exactly the leading
# element of the cycle cell's own step sequence ("+2" in "LB +13% | +2, +3, +2, +6"). Its only
# unique content is its own CODE, computed from an absolute OI x price matrix while the cycle
# code is peer-relative -- so the two share the LB/SB/SC/LU vocabulary and the colour scheme
# but disagree on 31-35% of names where both are directional (LU beside SC, orange beside
# blue, same contract). Showing both doubled the width and invited a comparison that is not
# valid. The cycle read also flips direction 30.7% of the time against the daily read's 70.7%.
#
# OPTIONS -> the 1-DAY read. Here the cycle label is NOT a superset: it counts how the cycle's
# sessions voted ("Bal | CE Wrt1 PE Wrt2 /6d") and carries neither today's leg verdict nor the
# PCR level. It is also withheld early in every cycle by upstream's minimum-sessions guard --
# measured 100% blank on cycle day 1, 66.8% on day 6, 29.5% by day 12. A column that says
# nothing for the first four sessions of every month is worse than one that always reads.
#
# FUTURES COLUMNS REPLACED, 16 Dec 2026 (user): the cycle-build cells ("SC -3%⚠ | +0, +2 ..")
# are gone. The futures read is now DCM Futures Analysis' "Month by month — trend stance"
# table (src/analytics/futures_stance.py), the same engine and the same cache file, so the
# board and that page cannot disagree:
#   "Fut 1–2d"     = its "next 1-2 days · read on the last 5 sessions" row: the 5-session
#                    price x open-interest word of the whole book (all months together).
#   "Fut expiries" = its near, next, far rows' trend stance, comma-separated in that order.
# See _futures_view() for the reads and HELP_FUT_* for what was measured about them.
# OPTIONS COLUMNS REPLACED the same day: Opt Near / Opt Next -> "Opt 1–2d" + "Opt expiries",
# from DCM Options Analysis' "Expiry by expiry" table (eqbtst/fno_opt.py, background-built).
# Headers carry the order (near · next · far); cells are colour-coded 🟢 long / 🔴 short.
from eqbtst import fno_opt as _opt                          # noqa: E402

# The reads are computed as separate PARTS and shown as TWO columns (user, 16 Dec 2026:
# "one column instead of two, it adjusts"): `1–2d ┃ near, next ┃ number` per instrument.
# User, 17 Dec 2026: the FAR month is dropped (thin, its closes lag) and its slot carries a
# NUMBER for the near month instead -- futures: DCM's "Pressure behind it" (measured chance the
# near month's LONG/SHORT stance is still the same 10 sessions on); options: DCM's "Helping −
# pushing" net share behind the near contract's stance (DCM has no survival model for options).
FUT_EXP = "Fut expiries (near · next)"
FUT_PRESS = "Fut pressure (near)"
FUT_COLS = ["Fut 1–2d", FUT_EXP, FUT_PRESS]                 # internal parts
_PARTS = FUT_COLS + _opt.COLS
SEP = " ┃ "
FUT = "Fut (1–2d ┃ near · next ┃ pressure)"
OPT = "Opt (1–2d ┃ near · next ┃ net)"
COLS = [FUT, OPT]

# NSE serves ~1 year of date-addressable UDiFF F&O bhavcopy and DCM retains a rolling window;
# before this there is simply nothing to read, which is a different answer from "no F&O".
_RETENTION_HINT = "F&O bhavcopy retention — the archive does not go back this far"

_EMPTY = pd.DataFrame(columns=_PARTS)


def _dcm():
    """Import DCM's F&O engine READ-ONLY, or None if it is not reachable.

    CLOUD_MODE must be set before the import: see the module docstring. setdefault, not
    assignment, so a caller that has deliberately chosen a mode keeps it.
    """
    os.environ.setdefault("CLOUD_MODE", "true")
    root = config.DCM_DUCKDB.parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from src.analytics.fno_stocks import get_fno_expiry_breakdown_by_symbol
        return get_fno_expiry_breakdown_by_symbol
    except Exception:                                        # noqa: BLE001
        return None


def _fno_dates() -> list:
    """Every date the F&O bhavcopy actually has, newest first. One archive read, then cached."""
    from eqbtst import data
    try:
        with data._connect() as c:
            return [r[0] for r in c.execute(
                "SELECT DISTINCT trade_date FROM fno_bhavcopy ORDER BY trade_date DESC"
            ).fetchall()]
    except Exception:                                        # noqa: BLE001
        return []


_STANCE_WORD = {"long": "🟢 LONG", "short": "🔴 SHORT", "flat": "⚪ FLAT"}
_LEAN_SIDE = {"long build-up": "🟢 up", "short covering": "🟢 up",
              "short build-up": "🔴 down", "long unwinding": "🔴 down"}
_LOOKBACK_DAYS = 60     # calendar days of the panel read: the 5-session word needs ~11 sessions


def _stance_panel(used: dt.date) -> pd.DataFrame:
    """DCM's stance panel, only the sessions around `used`.

    The full panel is ~1M rows / ~170 MB in memory; the board needs one session of it (plus the
    ten before, for the 5-session word). So the DCM cache file is read with a date filter. If
    that file does not exist yet (a new F&O file, DCM's page not opened since), DCM builds it
    (~25 s) exactly as its own page would, and its in-memory copy is dropped afterwards.
    Measured 16 Dec 2026: the 5-session word read from a 15-session slice equals the full-panel
    read on 224 of 224 symbols."""
    f = _panel_file()
    cut = pd.Timestamp(used) - pd.Timedelta(days=_LOOKBACK_DAYS)
    return pd.read_parquet(f, filters=[("trade_date", ">=", cut)])


def _panel_file():
    """Path of DCM's stance-panel cache for the newest F&O file; DCM builds it (~25 s) exactly as
    its own page would when it is missing, and its 170 MB in-memory copy is dropped after."""
    os.environ.setdefault("CLOUD_MODE", "true")            # read-only: see the module docstring
    if _dcm() is None:                                     # puts DCM on sys.path
        raise RuntimeError("DCM not importable")
    from src.analytics import futures_stance as fs
    latest = fs.latest_session()
    if latest is None:
        raise RuntimeError("no futures in the F&O archive")
    f = fs._cache_dir() / f"panel_{fs.file_stamp(latest)}.parquet"
    if not f.exists():
        try:
            fs.get_panel(latest)                           # writes the file
        finally:
            fs._MEM.clear()                                # do not keep 170 MB in this process
    if not f.exists():
        raise RuntimeError("DCM stance panel not built")
    return f


def _near_pressure(p: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """DCM's "Pressure behind it" for each stock's NEAR month on `day` (0..1), by DCM's own code.

    The model is DCM's pressure_model(): a logistic fit on every all-months reading whose
    10-session outcome was known by `day` (never later), read from the 'all' rows of the same
    panel file. Scored on the near month's three trailing features, exactly as fs.board() does
    per slot -- verified 17 Dec 2026: 18/18 symbols identical to board()'s near row. A FLAT or
    unreadable stance has no pressure (DCM leaves it blank too): missing from the result."""
    import numpy as np
    from src.analytics import futures_stance as fs
    a = pd.read_parquet(_panel_file(), columns=["symbol", "slot", "trade_date", "stance", "z", "oi_dir"],
                        filters=[("slot", "==", "all")])
    b, _n = fs.pressure_model(a, day.date())
    if b is None:
        return pd.Series(dtype=float)
    near = p[p["slot"] == "near"]
    if near.empty:
        return pd.Series(dtype=float)
    f = fs.pressure_frame(near)
    f = f[f["trade_date"] == day].set_index("symbol")
    X = f[["lhead", "slope", "oi_back"]].astype(float)
    ok = f["stance"].isin(["long", "short"]) & np.isfinite(X).all(axis=1)
    if not ok.any():
        return pd.Series(dtype=float)
    x = np.column_stack([np.ones(int(ok.sum())), X[ok].to_numpy()])
    return pd.Series(1.0 / (1.0 + np.exp(-np.clip(x @ b, -30, 30))), index=f.index[ok].astype(str))


def _futures_view(used: dt.date) -> tuple:
    """(frame indexed by symbol with FUT_COLS, reason). Never raises.

    Fut expiries: near, next, far trend stance ("⚪ FLAT, 🟢 LONG, 🟢 LONG"). A month with no
    reading (a far month that has not traded, warm-up) is "—" in its place, never skipped, so
    the position in the list always means the same month.
    Fut 1–2d: the whole book's last 5 sessions, price x open interest against its usual path
    for that point of the roll cycle — "🟢 up · short covering". "⚪ Unclear" inside the
    dead zones; "—" when the month is too new to have a usual path."""
    empty = pd.DataFrame(columns=FUT_COLS)
    try:
        p = _stance_panel(used)                            # puts DCM on sys.path first
        from src.analytics import futures_stance as fs
        day = pd.Timestamp(used)
        if p.empty or not (p["trade_date"] == day).any():
            return empty, f"no futures reading on {used:%d %b}"
        p = p[p["trade_date"] <= day]
        for c in ("symbol", "slot", "stance", "inst"):
            p[c] = p[c].astype(object)
        p = p[p["inst"] == "FUTSTK"]                       # the board lists stocks only
        today = p[p["trade_date"] == day]
        st_ = today.pivot_table(index="symbol", columns="slot", values="stance", aggfunc="last")
        cells = []
        for sym in st_.index:
            words = [_STANCE_WORD.get(st_.at[sym, s] if s in st_.columns else None, "—")
                     for s in ("near", "next")]
            cells.append(", ".join(words))
        out = pd.DataFrame({FUT_EXP: cells}, index=st_.index.astype(str))
        # the pressure part may fail on its own (model too thin early in the archive): the
        # stance words above are still right, so it degrades to "—" instead of blanking them
        try:
            pr = _near_pressure(p, day)
            out[FUT_PRESS] = [f"{pr[s]:.0%}" if s in pr.index else "—" for s in out.index]
        except Exception:                                    # noqa: BLE001
            out[FUT_PRESS] = "—"
        lf = fs.lean_frame(p)
        lf = lf[lf["trade_date"] == day].set_index("symbol")
        lean = {}
        for sym, r in lf.iterrows():
            q5 = r["q5"]
            if q5 == "quiet":
                lean[sym] = "⚪ Unclear"
            elif q5 in _LEAN_SIDE:
                lean[sym] = _LEAN_SIDE[q5]           # the word only (user: "just down")
            else:
                lean[sym] = "—"
        out["Fut 1–2d"] = pd.Series(lean).reindex(out.index).fillna("—")
        return out[FUT_COLS], ""
    except Exception as exc:                                 # noqa: BLE001
        return empty, f"futures stance read failed: {type(exc).__name__}"


# A FAILED READ IS NOT CACHED. This was functools.lru_cache, which kept a failure exactly like
# an answer: on 16 Dec 2026 a DCM process held the DuckDB lock for a few minutes, one board
# rerun in that window cached "no F&O" (or a futures-less frame), and every table showed "—" in
# all four F&O columns until ↻ refresh -- while a fresh process read all 218 names fine.
# Success is kept (EOD data, one file a day); a failure is retried after _RETRY_S.
_RETRY_S = 60
_BD: dict = {}                 # day -> (result, stored_at, ok)
_BD_LOCK = threading.Lock()


def _breakdown(day: dt.date) -> tuple:
    with _BD_LOCK:
        hit = _BD.get(day)
    if hit and (hit[2] or time.time() - hit[1] < _RETRY_S):
        return hit[0]
    res = _breakdown_read(day)
    ok = not res[1].get("reason") and not res[1].get("fut_reason")
    with _BD_LOCK:
        if len(_BD) >= 8:
            _BD.clear()
        _BD[day] = (res, time.time(), ok)
    return res


def _breakdown_read(day: dt.date) -> tuple:
    fn = _dcm()
    if fn is None:
        return _EMPTY.copy(), {"date_used": None, "stale_days": None, "n": 0,
                               "reason": "DCM F&O engine not importable"}
    dates = _fno_dates()
    if not dates:
        return _EMPTY.copy(), {"date_used": None, "stale_days": None, "n": 0,
                               "reason": "no F&O bhavcopy in the archive"}
    # AS-OF, never after: the board can be pointed at a past close (or Replay), and reading the
    # newest F&O row there would be a lookahead — tomorrow's positioning beside today's price.
    usable = [d for d in dates if d <= day]
    if not usable:
        return _EMPTY.copy(), {"date_used": None, "stale_days": None, "n": 0,
                               "reason": _RETENTION_HINT}
    used = usable[0]
    try:
        df = fn(used)
    except Exception as exc:                                 # noqa: BLE001
        return _EMPTY.copy(), {"date_used": None, "stale_days": None, "n": 0,
                               "reason": f"F&O read failed: {type(exc).__name__}"}
    if df is None or df.empty:
        return _EMPTY.copy(), {"date_used": used, "stale_days": (day - used).days, "n": 0,
                               "reason": "F&O engine returned nothing for that date"}
    out = pd.DataFrame(index=df["symbol"].astype(str))      # the F&O stock list of `used`
    # Futures from DCM's stance table, SAME session as the options (`used`): never a newer one
    fut, fut_why = _futures_view(used)
    out = out.join(fut, how="outer") if not fut.empty else out
    for c in FUT_COLS:                                       # keep the shape stable
        if c not in out.columns:
            out[c] = "—"
    out = out.fillna("—")
    return out[FUT_COLS], {"date_used": used, "stale_days": (day - used).days,
                       "n": int(len(out)), "reason": "", "fut_reason": fut_why}


def positioning(as_of) -> tuple:
    """(frame indexed by symbol with the 4 label columns, meta). Never raises."""
    try:
        ts = pd.Timestamp(as_of)
        # pd.Timestamp(None) is NaT, and NaT.date() returns NaT rather than raising -- so a
        # bad as-of sails past the try and dies later comparing NaT to a real date. Check it.
        if ts is pd.NaT or pd.isna(ts):
            raise ValueError("as-of is NaT")
        day = ts.date()
        if not isinstance(day, dt.date):
            raise TypeError("as-of did not resolve to a date")
    except Exception:                                        # noqa: BLE001
        return _merge(_EMPTY.copy()), {"date_used": None, "stale_days": None, "n": 0,
                                       "reason": "bad as-of"}
    base, meta = _breakdown(day)
    parts, meta = _with_options(base, meta)
    return _merge(parts), meta


def _join(lean, exp, num="—") -> str:
    """`lean ┃ near, next ┃ number`; one "—" when the stock has no reading at all. The number
    keeps its slot even when blank, so position always means the same thing."""
    lean, exp, num = (v if isinstance(v, str) and v else "—" for v in (lean, exp, num))
    if lean == "—" and exp == "—" and num == "—":
        return "—"
    return f"{lean}{SEP}{exp}{SEP}{num}"


def _merge(parts: pd.DataFrame) -> pd.DataFrame:
    """Six parts -> the two board columns: `🔴 down ┃ 🔴 SHORT, 🔴 SHORT ┃ 72%`."""
    out = pd.DataFrame(index=parts.index)
    out[FUT] = [_join(a, b, c) for a, b, c in
                zip(parts["Fut 1–2d"], parts[FUT_EXP], parts[FUT_PRESS])]
    out[OPT] = [_join(a, b, c) for a, b, c in
                zip(parts[_opt.COL_LEAN], parts[_opt.COL_EXP], parts[_opt.COL_NET])]
    return out[COLS]


def _with_options(base: pd.DataFrame, meta: dict) -> tuple:
    """Add the options columns. NOT cached with the rest: they come from a background build
    that finishes minutes after the first render, and must appear without a restart."""
    out = base.copy()
    for c in _opt.COLS:
        out[c] = "—"
    meta = dict(meta)
    used = meta.get("date_used")
    # the F&O STOCK list of that session (the options engine's own list), never the futures
    # cells: a futures read that failed must not hide options that are already built
    syms = list(out.index)
    if used is None or not syms:
        return out[_PARTS], meta
    try:
        df, status = _opt.frame(used, syms)
    except Exception as exc:                                 # noqa: BLE001
        df, status = None, f"options read failed: {type(exc).__name__}"
    meta["opt_status"] = status
    if df is not None and len(df):
        cells = _opt.cells(df)
        for c in _opt.COLS:
            out[c] = out.index.map(cells[c]).fillna("—")
    elif status:
        if "building" in status or "waiting" in status:
            out[_opt.COL_LEAN] = "⏳ building"
    return out[_PARTS], meta


def annotate(df: pd.DataFrame, as_of) -> pd.DataFrame:
    """Add the 4 F&O columns to a board frame, matched on `symbol`.

    A name with no F&O gets "—". That is the honest answer for ~60 of this board's names, whose
    contracts NSE has retired — not a missing-data hole to be hidden.
    """
    if df is None or df.empty or "symbol" not in df.columns:
        return df
    pos, _ = positioning(as_of)
    out = df.copy()
    if pos.empty:
        for c in COLS:
            out[c] = "—"
        return out
    sym = out["symbol"].astype(str)
    for c in COLS:
        out[c] = sym.map(pos[c]).fillna("—")
    return out


def stale_note(meta: dict) -> str:
    """One line for the board: what date these columns actually describe."""
    if not meta or meta.get("date_used") is None:
        return f"⚠ F&O positioning unavailable — {meta.get('reason') or 'no data'}."
    d, s = meta["date_used"], meta.get("stale_days") or 0
    base = f"F&O positioning as of the **{d:%d %b}** close ({meta.get('n', 0)} names)"
    if meta.get("fut_reason"):
        base += f" · ⚠ futures columns blank — {meta['fut_reason']}"
    if meta.get("opt_status"):
        base += f" · ⏳ {meta['opt_status']}"
    if s <= 0:
        return base + " — same session as the board."
    return (base + f" — **{s} day(s) behind** the board's as-of date. The bhavcopy publishes "
            "after the close, so during a session these describe yesterday's book.")


def clear_cache() -> None:
    with _BD_LOCK:
        _BD.clear()
    _opt.reset_error()


HELP_FUT_LEAN = (
    "**FUTURES · NEXT 1–2 DAYS** — DCM Futures Analysis, row *next 1–2 days · read on the last "
    "5 sessions*, for the whole futures book (all months together).\n\n"
    "**🟢 up** = long build-up (price ↑, open interest ↑) or short covering (price ↑, OI ↓) · "
    "**🔴 down** = short build-up (price ↓, OI ↑) or long unwinding (price ↓, OI ↓) · "
    "**⚪ Unclear** = inside the dead zone (price under 0.2%, OI under 3% off its usual "
    "path). The OI change is measured **against its usual path at that point of the roll "
    "cycle**, so the monthly roll does not read as a build.\n\n"
    "**Measured on NSE (Aug 2022–Dec 2026, 204k stock-days): this word does NOT call the next "
    "1–2 sessions** — following it was right 47–51% of the time, no pattern with |t| ≥ 2. "
    "Description of the last week's positions, not a forecast.\n\n"
    "EOD: the F&O file publishes after the close — see the date above the table. "
    "**—** = no stock futures, or the month is too new to have a usual path."
)

HELP_FUT_EXP = (
    "**FUTURES · EXPIRIES** — DCM Futures Analysis, *Month by month — trend stance*: the "
    "**near, next** month's stance, in that order (far dropped: thin, its closes lag).\n\n"
    "`⚪ FLAT, 🟢 LONG` = near FLAT · next LONG.\n\n"
    "Stance = the month's 21-session price move scored against its own year of 21-session "
    "moves: 🟢 LONG / 🔴 SHORT beyond the dead zone (|z| 0.25), ⚪ FLAT inside it. A position "
    "showing **—** = that month has no reading (warm-up).\n\n"
    "**Measured on NSE 2022–2026: the trend stance earned nothing** (pooled −1.0%/yr, t −0.4). "
    "**CONTEXT ONLY — nothing in the engine reads it.**"
)

# DCM futures_stance.PRESS_WORDS / PRESS_STUDY (walk-forward, 156,860 rows, AUC 0.69).
HELP_FUT_PRESS = (
    "**PRESSURE (near month)** — DCM's *Pressure behind it*: the measured chance the near "
    "month's 🟢 LONG / 🔴 SHORT stance is **still the same 10 sessions from now**.\n\n"
    "| shown | DCM word | held 10 sessions | sessions left (median) |\n"
    "|---|---|---|---|\n"
    "| 80%+ | firm | 85% | 17 |\n"
    "| 65–79% | holding | 69% | 11 |\n"
    "| 50–64% | fading | 56% | 7 |\n"
    "| under 50% | near the flip | 41% | 4 |\n\n"
    "**How long, not how far:** a firm stance did NOT move more. **—** = near month FLAT "
    "or no reading (no stance, no pressure)."
)


# One tooltip per column, keyed by the column's own name: the board's column config is built
# from this, so a renamed column cannot render without its explanation.
_FMT = ("**Read it as `1–2d ┃ near, next ┃ number`** — first: the last 5 sessions' read; "
        "middle: near and next monthly contract; last: a number for the NEAR month. 🟢 long / "
        "up · 🔴 short / down · ⚪ flat / Unclear · **—** = no reading.\n\n---\n\n")
_SEP = "\n\n---\n\n"
HELP = {FUT: _FMT + HELP_FUT_PRESS + _SEP + HELP_FUT_LEAN + _SEP + HELP_FUT_EXP,
        OPT: _FMT + _opt.HELP_NET + _SEP + _opt.HELP_LEAN + _SEP + _opt.HELP_EXP}
