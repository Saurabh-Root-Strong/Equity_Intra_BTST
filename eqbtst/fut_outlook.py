"""Futures outlook by horizon — Index F&O page, top of the 📈 Index futures box (user, 21 Dec 2026).

Four rows, each = what the futures show NOW, what history did after the same read, the usual
size of the move, and a verdict:

  Next 1–2 hours   last 60 min of the index futures: price x open interest (build-up / covering /
                   unwinding), all listed months summed. History = every 15-min checkpoint
                   09:45–14:30 in this page's own log.
  Rest of today    where the index sits in the day's range so far (near low / middle / near
                   high), at this time of day. Before 09:45: yesterday's close read instead.
  Tonight (BTST)   close-strength (where the index sits in the day's high–low range) x today's
                   futures state, against the next morning's OPEN. History = DCM EOD 2022–26.
  Next 1–2 days    DCM Futures Analysis' own "next 1–2 days" row for the index (same engine,
                   same odds — see eqbtst/fno.py for why DCM is called, never ported).

MEASURED BEFORE BUILDING (21 Dec 2026, scratchpad fh/*.py; 4 indices):
  * Next 1–2 h: NO EDGE. 118 sessions / 8.9k checkpoints. 60-min price move, 30-min move,
    futures OI state over the last 60 min (26 sessions) and position in the day's range all
    give 40–54% up with every 95% range across zero. SIZE is readable: last hour's realised
    volatility ranks the next hour's size (rank IC 0.20; quintiles 9 → 17 bp).
  * Rest of today: thin (116 sessions); a few leans (10:00 near the day's low: closed higher
    31 in 100, 49 days) — shown as "lean", never as an edge.
  * Tonight: strong close (top third of the range) → next open higher 69 in 100, +18 bp
    [+13,+22], every year 2022–26 positive; with long build-up 72 in 100 (+20 bp). Weak close
    53 in 100, −5 bp. Replicates project memory "BTST overnight edge" (8.5 yr).
  * Tomorrow's SESSION (open → close) after a strong close / long build-up FADES: 45 in 100,
    −8 bp [−13,−3]. The gap is the move, not the day after.
  * DCM trend stance (LONG/SHORT): adds nothing at any horizon here.

POINT IN TIME: history only uses outcomes known before the session shown (a past session in the
Session box never sees its own future). Live futures OI is provisional (near month runs high,
see project memory) — the state word is read from all months summed, shape not level.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "index_fno"
CODES = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
INDEX_NAME = {"NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank", "FINNIFTY": "Nifty Financial Services",
              "MIDCPNIFTY": "Nifty Midcap Select"}
BAR = 5                        # minutes per bar
B60, B120 = 60 // BAR, 120 // BAR
CHECK_FIRST, CHECK_LAST = "09:45", "14:30"
FULL_HOUR = "10:15"
BTST_RAW = "15:00"             # from here the BTST stance follows the raw read: the CLOSE's read is what
                               # counts, and a 10-min confirmation kept only 78 in 100 right at 15:30            # the 60-min read needs a whole hour of the session behind it
COST_BP = 3.0                  # index futures round trip, bp
EDGE_DAYS = 200                # an "edge" needs at least this many sessions behind it
EDGE_HIT = 0.05                # ...and a share up (or down) at least 5 points from 50: an average
                               # carried by a few big gaps is not a call (Bank weak close: 47 in 100,
                               # -12 bp — the weak-close gap-down lean failed at 4 yr before)
MIN_CASES = 30
SETTLE = 2                     # a new stance counts after 2 checks in a row (10 min): measured on 26
                               # sessions, raw 60-min state flips 10.8x/day and 38% of its runs are ONE
                               # 5-min bar; with 2 checks 5.6x/day, median run 35 min (21 Dec 2026)
AUTO_BUILD = True              # tests switch the background build off
RETRY_S = 300
STATE_WORD = {"LB": "long build-up", "SB": "short build-up", "SC": "short covering",
              "LU": "long unwinding"}
STATE_SIDE = {"LB": 1, "SC": 1, "SB": -1, "LU": -1}

_STATE: dict = {"eod": None, "lean": None, "intra": None, "err": "", "t": 0.0, "key": None}
_LOCK = threading.Lock()
_THREAD = "fut-outlook-build"


# ── shared feature maths (history and live go through the SAME functions) ───────────────────
OI_MIN = 0.001                 # an OI change under 0.1% of open interest is no side (21 Dec 2026:
                               # FINNIFTY read 'long unwinding' off OI -1 contract)


OI_MIN_ABS = 10               # ...and under 10 contracts over the hour (intraday; FINNIFTY: OI -2)


PX_MIN = 0.0002               # a futures move under 0.02% (about 5 Nifty points) is no side (user, 25 Dec 2026) —
                              # the line the page's futures blocks and the bucket table already use. For the
                              # reads inside the day only; the day / BTST / EOD reads are as they were.
                              # 29 dates: the 1-2 h row FLAT 35 in 100 (33 without), turns a day 4.6 (4.6)


def oi_state(dp, do, oi=None, min_abs: float = 0.0, px=None):
    """Price change x open-interest change → LB / SB / SC / LU; None when either is flat/unknown,
    or the OI change is under OI_MIN of the open interest (when `oi` is given), or the price change
    under PX_MIN of the price (when `px` is given)."""
    dp, do = np.asarray(dp, float), np.asarray(do, float)
    if px is not None:
        dp = np.where(np.abs(dp) < PX_MIN * np.abs(np.asarray(px, float)), 0.0, dp)
    if oi is not None:
        oi = np.asarray(oi, float)
        do = np.where(np.abs(do) < np.maximum(OI_MIN * np.abs(oi), min_abs), 0.0, do)
    out = np.select([(dp > 0) & (do > 0), (dp < 0) & (do > 0), (dp > 0) & (do < 0), (dp < 0) & (do < 0)],
                    ["LB", "SB", "SC", "LU"], "")
    return np.where(out == "", None, out)


def st_of(x) -> str | None:
    """A state word or None — pandas keeps a missing state as NaN, which is TRUTHY (21 Dec 2026:
    an hour with no clear side crashed the row with KeyError: nan)."""
    return x if isinstance(x, str) and x in STATE_WORD else None


def px_flat(dp, px) -> str:
    """' (price moved under 0.02%)' — why a read with an OI change still has no side."""
    return f" (price moved under {PX_MIN * 100:g}%)" if abs(dp) < PX_MIN * abs(px) else ""


def clr_band(x) -> str | None:
    if x is None or not np.isfinite(x):
        return None
    return "weak" if x < 1 / 3 else ("strong" if x >= 2 / 3 else "mid")


def pos_band(x) -> str | None:
    if x is None or not np.isfinite(x):
        return None
    return "near low" if x < 0.2 else ("near high" if x > 0.8 else "middle")


# A check counts as READ when the newest reading is at most STALE_MIN old at the bar's end — not only
# when a reading falls inside that 5-min bar. User, 22 Dec 2026: at 14:23 every row said "no reading
# in the last bar (log gap)" because ONE capture cycle took 6 min (14:14:45 → 14:20:54). Logged
# sessions: readings every ~2.1 min; hiccups of 5–12 min (1–2 empty bars) vs real outages of 24–148
# min. Two bars of tolerance passes every hiccup and still names every outage within 10 min.
# `n` (readings INSIDE the bar) is kept as it was: rod_call's frozen paper rule and opt_outlook's
# thin-session filter count it; the display's read-or-gap checks use `nr` / `nfr`.
STALE_MIN = 10


def fresh_count(read_times, ends, mins: int = STALE_MIN) -> np.ndarray:
    """Per bar end: readings in (end − mins, end]. 0 = nothing read for `mins` = a real log gap."""
    tr = np.sort(np.asarray(pd.to_datetime(pd.Series(read_times)).values, dtype="datetime64[ns]"))
    e = np.asarray(pd.to_datetime(pd.Series(ends)).values, dtype="datetime64[ns]")
    return (np.searchsorted(tr, e, side="right")
            - np.searchsorted(tr, e - np.timedelta64(int(mins), "m"), side="right")).astype(float)


def day_bars(t, u, oi=None, fpx=None) -> pd.DataFrame:
    """One session's readings → 5-min bars (right-labelled, last reading of each bar), 09:15–15:30.
    oi = all listed months summed; fpx = nearest contract's price. n = readings inside the bar;
    nr = readings in the STALE_MIN up to the bar's end (the read-or-gap test)."""
    d = pd.DataFrame({"t": pd.to_datetime(pd.Series(t), format="ISO8601"), "u": pd.to_numeric(pd.Series(u), errors="coerce")})
    d["oi"] = pd.to_numeric(pd.Series(oi), errors="coerce") if oi is not None else np.nan
    d["fpx"] = pd.to_numeric(pd.Series(fpx), errors="coerce") if fpx is not None else np.nan
    d = d.dropna(subset=["t"]).drop_duplicates("t", keep="last").sort_values("t")
    tm = d["t"].dt.time
    d = d[(tm >= dt.time(9, 15)) & (tm <= dt.time(15, 30))]
    if d.empty:
        return pd.DataFrame(columns=["bar", "u", "oi", "fpx", "n", "nr"])
    r = d.set_index("t")[["u", "oi", "fpx"]].resample(f"{BAR}min", label="right", closed="right")
    b = r.last()
    n = r["u"].count()
    b = b.ffill()
    b["n"] = n                     # readings inside the bar (the values are carried over an empty one)
    b["nr"] = fresh_count(d.loc[d["u"].notna(), "t"], b.index)    # 0 = a log gap
    return b.reset_index().rename(columns={"t": "bar"})


def add_features(b: pd.DataFrame) -> pd.DataFrame:
    """Per-bar reads (only the past) and outcomes (only the future; NaN when not yet known)."""
    b = b.copy().reset_index(drop=True)
    u = b["u"].astype(float)
    b["m60"] = u / u.shift(B60) - 1
    b["n60"] = u.shift(-B60) / u - 1
    b["n120"] = u.shift(-B120) / u - 1
    b["tc"] = u.iloc[-1] / u - 1 if len(u) else np.nan
    b["so"] = u / u.iloc[0] - 1 if len(u) else np.nan
    hi, lo = u.cummax(), u.cummin()
    b["pos"] = (u - lo) / (hi - lo).replace(0, np.nan)
    b["rv60"] = np.log(u).diff().rolling(B60).std()
    b["f60"] = b["fpx"] - b["fpx"].shift(B60)
    b["o60"] = b["oi"] - b["oi"].shift(B60)
    st = oi_state(b["f60"], b["o60"], b["oi"], OI_MIN_ABS, b["fpx"])
    fcol = "nfr" if "nfr" in b else ("nf" if "nf" in b else None)
    if fcol:        # no futures reading near either end of the hour = unknown, not a carried value
        nf = b[fcol].fillna(0)
        st = np.where((nf > 0) & (nf.shift(B60).fillna(0) > 0), st, None)
    b["st60"] = st
    b["hm"] = b["bar"].dt.strftime("%H:%M")
    return b


# ── history: intraday (this page's own log) ─────────────────────────────────────────────────
def live_months(F: dict, day: dt.date | None) -> dict:
    """The contracts that live past `day`. On an index futures expiry day the dying month's OI
    drains all session (closing + rolling) and would read as unwinding / covering all day."""
    if not F or day is None:
        return F or {}
    keep = {e: v for e, v in F.items() if e > day.isoformat()}
    return keep or F


def fill_months(rows: list, day: dt.date | None) -> list:
    """The readings with the same live months in every one. NSE leaves a month out of a reading while it has
    not traded, or for a few minutes at a time (25 Dec 2026: Fin Nifty and Midcap Select, 7 sessions of
    December); its whole OI then came and went as a 'build-up' / 'covering' and named the wrong side on 1 in
    50 of their checks. A later month that is missing or blanked keeps its last reading; before its first one it
    stands at yesterday's OI (OI − change), i.e. no change yet. A reading without the NEAREST month has no
    futures price: F = {}."""
    # live months are judged over ALL readings: on expiry day an early reading may list the dying one alone
    known = live_months({e: 1 for r in rows or [] for e in (r.get("F") or {})}, day)
    live = [{e: v for e, v in (r.get("F") or {}).items() if e in known} for r in rows or []]
    good = lambda v: bool(v and v[0] and v[2])                                  # noqa: E731
    first: dict = {}
    for F in live:
        for e, v in F.items():
            if good(v):
                first.setdefault(e, v)
    if not first:
        return [dict(r, F=F) for r, F in zip(rows or [], live)]
    near = min(first)
    last = {e: [v[1] or v[0], v[1], v[2] - (v[3] or 0), 0.0, 0.0] for e, v in first.items()}
    out = []
    for r, F in zip(rows, live):
        last.update({e: v for e, v in F.items() if good(v)})
        out.append(dict(r, F={e: last[e] for e in sorted(last)} if good(F.get(near)) else {}))
    return out


def _fut_series(rows: list, day: dt.date | None = None):
    """(t, oi summed over months, nearest contract price) from cleaned futures rows."""
    t, oi, fp = [], [], []
    for r in rows:
        F = live_months(r.get("F") or {}, day)
        # a contract blanked by fut_clean would drop out of the sum and fake an OI fall
        if not F or not all(v and v[0] and v[2] for v in F.values()):
            continue
        t.append(r["t"])
        oi.append(sum(v[2] for v in F.values()))
        fp.append(F[min(F)][0])
    return t, oi, fp


def month_bars(rows: list, day: dt.date) -> tuple:
    """(OI of each live month at every 5-min check, {month: yesterday's OI}) from fill_months() rows — the same
    readings the summed OI is made of, so the months add up to it."""
    good = [(r["t"], live_months(r["F"], day)) for r in rows if r.get("F")]
    good = [(t, F) for t, F in good if F and all(v and v[0] and v[2] for v in F.values())]
    if not good:
        return pd.DataFrame(), {}
    m = pd.DataFrame([{e: float(v[2]) for e, v in F.items()} for _t, F in good],
                     index=pd.to_datetime(pd.Series([t for t, _F in good]), format="ISO8601"))
    m = m[~m.index.duplicated(keep="last")].sort_index()
    m = m[(m.index.time >= dt.time(9, 15)) & (m.index.time <= dt.time(15, 30))]
    return (m.resample(f"{BAR}min", label="right", closed="right").last().ffill(),
            {e: float(v[2] - (v[3] or 0)) for e, v in good[-1][1].items()})


def session_bars(t: list, u: list, frows: list, day: dt.date) -> pd.DataFrame:
    """THE one builder of a session's 5-min checks, for history and live alike: index level,
    futures (live months only) OI / price, the 60-min read, the day's read vs yesterday's
    close (dp, do, day_st) and the running close-strength (clr, from every reading)."""
    frows = fill_months(frows, day)
    b = day_bars(t, u)
    ft, foi, ffp = _fut_series(frows, day)
    if ft:
        fb = day_bars(ft, ffp, foi, ffp)[["bar", "oi", "fpx", "n", "nr"]].rename(columns={"n": "nf", "nr": "nfr"})
        b = b.drop(columns=["oi", "fpx"]).merge(fb, on="bar", how="left")
    b = add_features(b)
    rs = pd.DataFrame({"t": pd.to_datetime(pd.Series(t), format="ISO8601"), "s": pd.to_numeric(pd.Series(u))})
    rs = rs.dropna().drop_duplicates("t", keep="last").sort_values("t")
    tm = rs["t"].dt.time
    rs = rs[(tm >= dt.time(9, 15)) & (tm <= dt.time(15, 30))]
    rs["clr"] = (rs["s"] - rs["s"].cummin()) / (rs["s"].cummax() - rs["s"].cummin()).replace(0, np.nan)
    rb = rs.set_index("t")[["clr"]].resample(f"{BAR}min", label="right", closed="right").last()
    b = b.merge(rb, left_on="bar", right_index=True, how="left")
    whole = [dict(r, F=live_months(r["F"], day)) for r in frows
             if r.get("F") and all(v and v[0] and v[1] and v[2] for v in live_months(r["F"], day).values())]
    if whole:
        ws = pd.DataFrame({"t": pd.to_datetime(pd.Series([r["t"] for r in whole]), format="ISO8601"),
                           "dp": [r["F"][min(r["F"])][0] - r["F"][min(r["F"])][1] for r in whole],
                           "do": [sum((v[3] or 0) for v in r["F"].values()) for r in whole],
                           "oit": [sum(v[2] for v in r["F"].values()) for r in whole]})
        wb = ws.set_index("t").resample(f"{BAR}min", label="right", closed="right").last()
        b = b.merge(wb, left_on="bar", right_index=True, how="left")
        b["day_st"] = [st_of(x) for x in oi_state(b["dp"], b["do"], b["oit"])]
    else:
        b["dp"] = b["do"] = b["oit"] = np.nan
        b["day_st"] = None
    b["day_st"] = b["day_st"].astype(object)
    b["st60"] = b["st60"].astype(object)
    b["n"] = b["n"].fillna(0)
    b["nr"] = b["nr"].fillna(0)
    return b


def _intra_day(code: str, d: dt.date) -> pd.DataFrame:
    from . import index_fno as f
    from . import index_mgmt as im
    spot = {}
    for r in im._load_jsonl(f._path("chain", code, d)):
        if r.get("t") and r.get("u"):
            spot[r["t"]] = r["u"]
    for r in im._load_jsonl(f._path("fut", code, d)):        # futures rows carry spot as "s"
        if r.get("t") and r.get("s") and r["t"] not in spot:
            spot[r["t"]] = r["s"]
    if len(spot) < 30:
        return pd.DataFrame()
    ts = sorted(spot)
    b = session_bars(ts, [spot[x] for x in ts], f.fut_clean(im._load_jsonl(f._path("fut", code, d)), d), d)
    b["code"], b["d"] = code, pd.Timestamp(d)
    return b


def build_intra(today: dt.date | None = None) -> pd.DataFrame:
    """Every finished logged session, every index; incremental on disk."""
    from . import index_fno as f
    today = today or dt.date.today()
    path = DATA_DIR / "outlook_intra_v8.parquet"   # v8: PX_MIN; v7: every month in every reading (fill_months);
                                                   # v6: read = newest reading <= STALE_MIN old (nr/nfr);
                                                   # v5: + day read & close-strength per check (v4: OI
                                                   # floor; v2: gap-aware hour, no expiry month)
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    have = set() if old.empty else set(zip(old["code"], old["d"].dt.date))
    new = []
    for code in CODES:
        for d in f.logged_days(code):
            if d < today and d.weekday() < 5 and (code, d) not in have:
                x = _intra_day(code, d)
                if not x.empty:
                    new.append(x)
    if new:
        old = pd.concat([old, *new], ignore_index=True) if not old.empty else pd.concat(new, ignore_index=True)
        old["st60"] = old["st60"].astype(object)
        old["day_st"] = old["day_st"].astype(object)
        tmp = path.with_suffix(".tmp")
        old.to_parquet(tmp)
        os.replace(tmp, path)
    return old


# ── history: EOD (DCM) ──────────────────────────────────────────────────────────────────────
def build_eod() -> tuple:
    """(eod frame, DCM lean frame) — index OHLC + DCM's futures panel (all months), 2022 on."""
    from . import data, fno
    p_file = fno._panel_file()
    p = pd.read_parquet(p_file, filters=[("inst", "==", "FUTIDX"), ("symbol", "in", list(CODES))])
    for c in ("symbol", "slot", "stance", "inst"):
        p[c] = p[c].astype(object)
    with data._connect() as c:
        ix = c.execute("SELECT trade_date d, index_name n, open_val o, high_val h, low_val l, close_val cl "
                       "FROM index_data WHERE index_name IN ?", [list(INDEX_NAME.values())]).df()
    ix["code"] = ix["n"].map({v: k for k, v in INDEX_NAME.items()})
    ix["d"] = pd.to_datetime(ix["d"])
    a = p[p["slot"] == "all"][["symbol", "trade_date", "ret1", "d_oi", "oi", "stance"]].rename(
        columns={"symbol": "code", "trade_date": "d"})
    x = ix.merge(a, on=["code", "d"]).sort_values(["code", "d"]).reset_index(drop=True)
    g = x.groupby("code")
    x["clr"] = (x["cl"] - x["l"]) / (x["h"] - x["l"]).replace(0, np.nan)
    x["clr_b"] = [clr_band(v) for v in x["clr"]]
    x["st"] = oi_state(x["ret1"], x["d_oi"], x["oi"])
    x["nd"] = g["d"].shift(-1)
    x["gap"] = g["o"].shift(-1) / x["cl"] - 1
    x["oc"] = g["cl"].shift(-1) / g["o"].shift(-1) - 1
    # a holiday-long hole is not "the next session"
    far = (x["nd"] - x["d"]).dt.days > 6
    x.loc[far, ["gap", "oc"]] = np.nan
    from src.analytics import futures_stance as fs          # on sys.path via fno._panel_file()
    lf = fs.lean_frame(p)
    return x[["code", "d", "nd", "cl", "clr", "clr_b", "st", "stance", "gap", "oc"]], lf, p_file.name


# ── background build ────────────────────────────────────────────────────────────────────────
def _build() -> None:
    try:
        eod, lf, stamp = build_eod()
        _STATE.update(eod=eod, lean=lf, key=stamp)
    except Exception as exc:                                # noqa: BLE001 - DCM locked / missing
        _STATE["err"] = f"EOD history: {type(exc).__name__}: {exc}"[:200]
    try:
        _STATE["intra"] = build_intra()
    except Exception as exc:                                # noqa: BLE001
        _STATE["err"] = (_STATE["err"] + " · " if _STATE["err"] else "") + \
            f"intraday history: {type(exc).__name__}"
    _STATE["t"] = time.time()


def history() -> dict:
    """The history frames, starting the background build when needed. Never blocks."""
    busy = any(th.name == _THREAD and th.is_alive() for th in threading.enumerate())
    stale = _STATE["intra"] is not None and _STATE.get("day") != dt.date.today()
    need = (_STATE["eod"] is None or _STATE["intra"] is None or stale)
    if need and not busy and AUTO_BUILD and time.time() - _STATE["t"] > (RETRY_S if _STATE["err"] else 0):
        with _LOCK:
            if not any(th.name == _THREAD and th.is_alive() for th in threading.enumerate()):
                _STATE["err"], _STATE["day"] = "", dt.date.today()
                threading.Thread(target=_build, name=_THREAD, daemon=True).start()
                busy = True
    return {**_STATE, "busy": busy}


# ── odds ────────────────────────────────────────────────────────────────────────────────────
def odds(y: pd.Series, days: pd.Series) -> dict | None:
    """Share up, mean, 95% range of the mean (resampling whole DAYS — one day's indices move
    together), cases, days. None under MIN_CASES."""
    m = y.notna()
    y, days = y[m].astype(float), days[m]
    if len(y) < MIN_CASES:
        return None
    s = pd.DataFrame({"y": y.values, "d": days.values}).groupby("d")["y"].agg(["sum", "count"])
    seed = int(hashlib.md5(f"{len(y)}{y.sum():.9f}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(s), (400, len(s)))
    bs = s["sum"].values[i].sum(1) / s["count"].values[i].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"up": float((y > 0).mean()), "mean": float(y.mean()), "lo": float(lo), "hi": float(hi),
            "n": int(len(y)), "days": int(len(s)), "abs": float(y.abs().median())}


def verdict(o: dict | None) -> tuple:
    """(kind, side): kind = edge / lean / none / few."""
    if o is None:
        return "few", 0
    side = 1 if o["mean"] > 0 else -1
    clear = o["lo"] > 0 or o["hi"] < 0
    hits = (o["up"] - 0.5) * side >= EDGE_HIT      # the share must lean the same way, not only the mean
    if clear and hits and o["days"] >= EDGE_DAYS and abs(o["mean"]) * 1e4 > COST_BP:
        return "edge", side
    if clear:
        return "lean", side
    return "none", 0


# ── live read ───────────────────────────────────────────────────────────────────────────────
def live_read(fut_rows: list, day: dt.date) -> dict:
    """Today's (or the shown session's) futures rows → the same checks as history + the latest read."""
    from . import index_fno as f
    rows = f.fut_clean(fut_rows or [], day)
    t = [r["t"] for r in rows if r.get("s")]
    if len(t) < 2:
        return {}
    s = [r["s"] for r in rows if r.get("s")]
    b = session_bars(t, s, rows, day)
    rows = fill_months(rows, day)
    whole = [dict(r, F=live_months(r["F"], day)) for r in rows
             if r.get("F") and all(v and v[0] and v[1] and v[2] for v in live_months(r["F"], day).values())]
    F = whole[-1]["F"] if whole else {}
    dp = (F[min(F)][0] - F[min(F)][1]) if F else np.nan
    do = sum((v[3] or 0) for v in F.values()) if F else np.nan
    hi, lo, now = max(s), min(s), s[-1]
    months, months0 = month_bars(rows, day)
    return {"bars": b, "months": months, "months0": months0, "now": pd.Timestamp(rows[-1]["t"]), "u": float(now),
            "clr": (now - lo) / (hi - lo) if hi > lo else np.nan,
            "day_st": (st_of(oi_state([dp], [do], [sum(v[2] for v in F.values())])[0]) if F else None),
            "dp": dp, "do": do,
            "fpx": F[min(F)][0] if F else np.nan, "fprev": F[min(F)][1] if F else np.nan}


# ── the four rows ───────────────────────────────────────────────────────────────────────────
def _pct(x) -> str:
    return f"{x * 100:+.2f}%"


def _hist_txt(o: dict, what: str, any_o: dict | None, base_word: str = "any time") -> str:
    base = f" · {base_word} {any_o['up'] * 100:.0f}" if any_o else ""
    return (f"{what} {o['up'] * 100:.0f} in 100 ({o['n']:,} cases, {o['days']} sessions), "
            f"avg {o['mean'] * 1e4:+.0f} bp [{o['lo'] * 1e4:+.0f}, {o['hi'] * 1e4:+.0f}]{base}")


def _side_word(kind: str, side: int, up: str, dn: str) -> str:
    if kind == "edge":
        return f"🟢 Edge · {up}" if side > 0 else f"🔴 Edge · {dn}"
    if kind == "lean":
        return f"{'🟢' if side > 0 else '🔴'} Lean · {up if side > 0 else dn} — not an edge (thin, or a few big moves)"
    if kind == "faded":
        return f"🟠 Faded · was {up if side > 0 else dn} — not since the closing auction (Aug 2026)"
    if kind == "wait":
        return "— nothing to read now"
    if kind == "few":
        return "⚪ Too few cases yet"
    return "⚪ No edge — coin flip"


def _state_txt(st, dp=None, do=None) -> str:
    st = st_of(st)
    if not st:
        return "no clear side"
    arrow = "🟢" if STATE_SIDE[st] > 0 else "🔴"
    extra = ""
    if dp is not None and do is not None and np.isfinite(dp) and np.isfinite(do):
        extra = f" (price {dp:+,.1f}, OI {do:+,.0f})"
    return f"{arrow} {STATE_WORD[st]}{extra}"


NAME = {"NIFTY": "Nifty", "BANKNIFTY": "Bank Nifty", "FINNIFTY": "Fin Nifty", "MIDCPNIFTY": "Midcap Select"}
OWN_MIN = 100                  # cases needed before an index's OWN history is used instead of all 4


def _own_first(h: pd.DataFrame, code: str, tries: list, n_min: int = OWN_MIN) -> tuple:
    """(cases, what, base frame, scope word): the most specific read with ≥ OWN_MIN cases, this
    index's own history first, then the four indices pooled. tries = [(mask fn, what), ...]
    from most to least specific. The base frame is the same scope (for the 'any day' rate)."""
    last = None
    for own in (True, False):
        hh = h[h["code"] == code] if own else h
        word = f"{NAME.get(code, code)} only" if own else "4 indices pooled"
        for fn, what in tries:
            sub = hh[fn(hh)]
            last = (sub, what, hh, word)
            if len(sub) >= n_min:
                return last
    return last


def _size_frame(ih: pd.DataFrame, code: str, n_min: int = 500) -> pd.DataFrame:
    """This index's own intraday history for SIZE (Midcap / Bank move more than Nifty)."""
    own = ih[ih["code"] == code]
    return own if len(own) >= n_min else ih


AUCTION = pd.Timestamp("2026-08-03")   # NSE closing auction: the official close is the auction price
REGIME_MIN = 60                        # cases since the auction before the regime check speaks
NEAR = 0.05                            # close-strength this close to 1/3 or 2/3 = the band can flip


def _busdays(a, b) -> int:
    """Weekdays from a (exclusive) to b (inclusive)… an NSE holiday can make this 2 on a fresh file;
    the warning words it as 'not updated since <date>', the date shown, so the reader can judge."""
    return int(np.busday_count(pd.Timestamp(a).date(), pd.Timestamp(b).date()))


def feed_note(last_t, day: dt.date, now: dt.datetime | None = None, max_gap_min: int = 10) -> str:
    """A warning when today's live feed has stopped: every 'since' / 'min' on the table counts to
    the LAST reading, so a dead feed silently freezes the stances."""
    if not last_t:
        return ""
    now = now or dt.datetime.now()
    if day != now.date() or not (dt.time(9, 20) <= now.time() <= dt.time(15, 30)):
        return ""
    t = pd.Timestamp(str(last_t)).to_pydatetime().replace(tzinfo=None)
    gap = (now - t).total_seconds() / 60
    if gap > max_gap_min:
        return (f"⚠ last futures reading {t:%H:%M} — {gap:.0f} min ago. The feed looks stopped; "
                "stances and 'since' times are frozen at that reading.")
    return ""


def frozen_note(what: str, last_t, page_t, max_gap_min: int = STALE_MIN) -> str:
    """'⚠ no futures reading since 11:59 …' when ONE side's log stopped while the page's index runs on: its
    stance would stand there as if it were live (25 Dec 2026). '' when it is up to date."""
    if last_t is None or page_t is None:
        return ""
    a, z = pd.Timestamp(last_t), pd.Timestamp(page_t)
    gap = (z - a).total_seconds() / 60
    return (f"⚠ no {what} reading since {a:%H:%M} ({gap:.0f} min) — its stances are frozen there, not live"
            if gap > max_gap_min else "")


def _near_line(clr) -> str:
    """' (near the strong line)' when close-strength sits within NEAR of a band edge: the live
    band matched the official close's band 83 in 100 (463 days, audit 21 Dec 2026), the misses
    almost all mid ↔ strong / weak."""
    if clr is None or not np.isfinite(clr):
        return ""
    if abs(clr - 2 / 3) < NEAR:
        return " (near the strong / mid line — can flip by the close)"
    if abs(clr - 1 / 3) < NEAR:
        return " (near the weak / mid line — can flip by the close)"
    return ""


def _regime(h: pd.DataFrame, code: str, tries: list, ycol: str, D, kind: str, side: int,
            what: str) -> tuple:
    """(kind, text): does the SAME read still work since the closing auction (3 Aug 2026)?
    The audit (21 Dec 2026) found the strong-close → gap-up edge gone on official closes since
    then (51 in 100, +4 bp, n 158; strong − weak spread 1 bp vs 25 bp before). An edge / lean
    whose recent cases no longer go its way ≥ EDGE_HIT and above cost becomes 'faded'."""
    if D <= AUCTION:
        return kind, ""
    r = h[h["d"] >= AUCTION]
    if r.empty:
        return kind, ""
    sub, _w, _b, scope = _own_first(r, code, tries, REGIME_MIN)
    o = odds(sub[ycol], sub["d"])
    if o is None or len(sub) < REGIME_MIN:
        return kind, " · since the closing auction (Aug 2026): too few cases to check yet"
    txt = (f" · <b>since the closing auction (Aug 2026): {what} {o['up'] * 100:.0f} in 100, "
           f"avg {o['mean'] * 1e4:+.0f} bp [{o['lo'] * 1e4:+.0f}, {o['hi'] * 1e4:+.0f}] "
           f"({o['n']:,} cases, {scope})</b>")
    if kind in ("edge", "lean") and side and (
            o["mean"] * side * 1e4 <= COST_BP or (o["up"] - 0.5) * side < EDGE_HIT):
        return "faded", txt
    return kind, txt


def _open_level(code: str, day: dt.date, fut_rows: list) -> float | None:
    """NSE's official open for the text's 'from the open' (index_fno.day_open: the log's stored
    open, else the EOD file, else a reading by 09:20, else unknown). 22 Dec 2026, Bank Nifty:
    the row said -0.80% 'from the open' while the index was -0.98% from NSE's open (62,877.5);
    it counted from the first 5-min block's close, and on 21 Dec the log began 09:20:42, 65 bp
    under the open. The chain log is cut at the futures' last reading (the ⏱ timer holds)."""
    from . import index_fno as f
    try:
        cut = str(fut_rows[-1]["t"])[11:16]
        ex = f.logged_expiries(code, day)
        rows = f.rewind(f.chain_log(code, day, min(ex)), cut) if ex else []
        v, _src = f.day_open(code, day, rows)
        return float(v) if v else None
    except Exception:                                        # noqa: BLE001 - text only; fall back
        return None


def _from_open(L: dict, lastb, op: float | None) -> float:
    return L["u"] / op - 1 if op and L.get("u") else lastb["so"]


def outlook(code: str, fut_rows: list, day: dt.date, hist: dict) -> list:
    """[{h, now, hist, size, verdict, kind, side}] — never raises (a broken row says why)."""
    out = []
    L = live_read(fut_rows, day)
    intra, eod, lf = hist.get("intra"), hist.get("eod"), hist.get("lean")
    D = pd.Timestamp(day)
    ih = None
    if intra is not None and not intra.empty:
        ih = intra[(intra["d"] < D)]
        ih = ih[(ih["hm"] >= CHECK_FIRST) & (ih["hm"] <= CHECK_LAST) & (ih["bar"].dt.minute % 15 == 0)]
    now = L.get("now")
    hm = now.strftime("%H:%M") if now is not None else ""
    bars = L.get("bars")
    lastb = bars.iloc[-1] if bars is not None and len(bars) else None
    closed = now is not None and now.time() >= dt.time(15, 29)
    op = _open_level(code, day, fut_rows) if L else None

    # 1 ─ next 1–2 hours
    row = {"h": "Next 1–2 hours"}
    try:
        if L == {}:
            row.update(now="no futures readings for this session", hist="—", size="—", kind="few", side=0)
        elif closed:
            row.update(now="market closed", hist="—", size="—", kind="wait", side=0)
        elif hm < FULL_HOUR:
            row.update(now=f"{hm} — the 60-min read needs a whole hour of trading (from {FULL_HOUR})",
                       hist="—", size="—", kind="wait", side=0)
        else:
            st60 = st_of(lastb["st60"])
            m60 = lastb["m60"]
            f60, o60, fpx = lastb.get("f60", np.nan), lastb.get("o60", np.nan), lastb["fpx"]
            if np.isfinite(f60) and np.isfinite(fpx) and fpx:
                mv = f"futures {f60:+,.1f} pts ({f60 / (fpx - f60) * 100:+.2f}%), OI {o60:+,.0f}"
            else:
                mv = f"index {_pct(m60) if np.isfinite(m60) else '—'} (no futures OI read)"
            now_txt = f"last 60 min: {_state_txt(st60)}{px_flat(f60, fpx)} · {mv}"
            hist_txt, kind, side, o = "history still building…", "few", 0, None
            if ih is not None and len(ih):
                y = "n120"
                anyo = odds(ih[y], ih["d"])
                sub = ih[ih["st60"] == st60] if st60 else None
                o = odds(sub[y], sub["d"]) if sub is not None else None
                if o is not None:
                    hist_txt = _hist_txt(o, f"after a {STATE_WORD[st60]} hour, the next 2 h rose", anyo) + \
                        " · 4 indices pooled (futures OI logged from 9 Nov 2026)"
                else:   # fall back on price only (futures OI is logged from 9 Nov 2026 only)
                    band = np.sign(m60) if np.isfinite(m60) and abs(m60) > 0.0015 else 0
                    pm = np.where(ih["m60"].abs() > 0.0015, np.sign(ih["m60"]), 0)
                    sub = ih[pm == band]
                    o = odds(sub[y], sub["d"])
                    what = {1: "after a rising hour", -1: "after a falling hour", 0: "after a flat hour"}[band]
                    hist_txt = (_hist_txt(o, f"{what}, the next 2 h rose", anyo) + " · 4 indices pooled"
                                if o else "too few cases")
                kind, side = verdict(o)
                if kind == "edge":                       # intraday is never called an edge on <200 days
                    kind = "lean"
            size = "—"
            rv = lastb["rv60"]
            if ih is not None and len(ih) and np.isfinite(rv):
                h = _size_frame(ih, code).dropna(subset=["rv60", "n60"])
                q = np.nanpercentile(h["rv60"], [20, 40, 60, 80])
                k = int(np.searchsorted(q, rv))
                cut = np.digitize(h["rv60"], q)
                a60 = h.loc[cut == k, "n60"].abs().median()
                a120 = h.loc[cut == k, "n120"].abs().median()
                size = (f"usual move ±{a60 * L['u']:,.0f} pts in 1 h, ±{a120 * L['u']:,.0f} in 2 h "
                        f"(last hour's pace: quintile {k + 1} of 5 for {NAME.get(code, code)})")
            row.update(now=now_txt, hist=hist_txt, size=size, kind=kind, side=side)
    except Exception as exc:                                 # noqa: BLE001
        row.update(now=f"not read: {type(exc).__name__}", hist="—", size="—", kind="few", side=0)
    out.append(row)

    # 2 ─ rest of today
    row = {"h": "Rest of today"}
    try:
        if L == {}:
            row.update(now="no readings yet", hist="—", size="—", kind="few", side=0)
        elif closed:
            so = _from_open(L, lastb, op)
            row.update(now=f"closed {_pct(so)} from the open · day's futures {_state_txt(L['day_st'], L['dp'], L['do'])}",
                       hist="—", size="—", kind="wait", side=0)
        elif hm < CHECK_FIRST or ih is None:
            # yesterday's close read → today's session (open → close), DCM EOD history
            txt, o, kind, side = "yesterday's read not available", None, "few", 0
            if eod is not None:
                e = eod[(eod["code"] == code) & (eod["d"] < D)]
                if len(e):
                    y = e.iloc[-1]
                    h = eod[(eod["nd"] < D) & eod["oc"].notna()]
                    sub, _w, base, scope = _own_first(h, code, [
                        (lambda f_: (f_["clr_b"] == y["clr_b"]) & (f_["st"] == y["st"]), ""),
                        (lambda f_: f_["clr_b"] == y["clr_b"], "")], EDGE_DAYS)
                    o = odds(sub["oc"], sub["d"])
                    kind, side = verdict(o)
                    kind, rec_txt = _regime(h, code, [(lambda f_: f_["clr_b"] == y["clr_b"], "")], "oc", D,
                                            kind, side, f"after a {y['clr_b']} close the next session rose")
                    txt = (f"{hm}: day's futures {_state_txt(L['day_st'], L['dp'], L['do'])} · until "
                           f"{CHECK_FIRST} the history is YESTERDAY's read: {y['d']:%a %d %b} closed {y['clr_b']} "
                           f"(close-strength {y['clr']:.2f}), futures {_state_txt(y['st'])}")
            hist_txt = (_hist_txt(o, "after that read, the next session (open → close) rose",
                                  odds(base["oc"], base["d"]), "any day") + f" · {scope}" + rec_txt) if o else "—"
            row.update(now=txt, hist=hist_txt, size=(f"usual open → close move ±{o['abs'] * L['u']:,.0f} pts"
                                                    if o else "—"), kind=kind, side=side)
        else:
            pb = pos_band(lastb["pos"])
            slot = f"{now.hour:02d}:{(now.minute // 15) * 15:02d}"
            slot = min(max(slot, CHECK_FIRST), CHECK_LAST)
            at = ih[ih["hm"] == slot]
            sub = at[[pos_band(v) == pb for v in at["pos"]]]
            o = odds(sub["tc"], sub["d"])
            kind, side = verdict(o)
            if kind == "edge":
                kind = "lean"
            now_txt = (f"{hm}: {_pct(_from_open(L, lastb, op))} from the open, {pb or '—'} of the day's range · "
                       f"day's futures {_state_txt(L['day_st'], L['dp'], L['do'])}")
            hist_txt = (_hist_txt(o, f"from {pb} at {slot}, the close was higher", odds(at["tc"], at["d"]))
                        + " · 4 indices pooled") if o else "too few cases at this time"
            own = at[(at["code"] == code)]
            own = own[[pos_band(v) == pb for v in own["pos"]]]
            a_tc = (own if len(own) >= 20 else sub)["tc"].abs().median()
            size = f"usual move to the close ±{a_tc * L['u']:,.0f} pts" if o else "—"
            row.update(now=now_txt, hist=hist_txt, size=size, kind=kind, side=side)
    except Exception as exc:                                 # noqa: BLE001
        row.update(now=f"not read: {type(exc).__name__}", hist="—", size="—", kind="few", side=0)
    out.append(row)

    # 3 ─ tonight (BTST)
    row = {"h": "Tonight → tomorrow's open (BTST)"}
    try:
        if L == {} or eod is None:
            row.update(now="—" if L == {} else f"close-strength {L.get('clr', np.nan):.2f}",
                       hist="history still building…" if eod is None else "—", size="—", kind="few", side=0)
        else:
            cb, st = clr_band(L["clr"]), L["day_st"]
            h = eod[(eod["nd"] <= D) & eod["gap"].notna()]
            # the CALL rests on close-strength only: the live day-futures state matched the official
            # EOD state on only 75 in 100 sessions (audit 21 Dec 2026), the band on 83 in 100
            tries = [(lambda f_: f_["clr_b"] == cb, f"after a {cb} close")]
            sub, what, base, scope = _own_first(h, code, tries, EDGE_DAYS)
            o = odds(sub["gap"], sub["d"])
            kind, side = verdict(o)
            when = "at the close" if closed else f"if it closed now ({hm})"
            now_txt = (f"close-strength {L['clr']:.2f} = {cb} {when}{_near_line(L['clr'])} · day's futures "
                       f"{_state_txt(st, L['dp'], L['do'])}")
            hist_txt = (_hist_txt(o, f"{what}, the next open was higher", odds(base["gap"], base["d"]),
                                  "any day") + f" · {base['d'].min():%Y}–{base['d'].max():%Y}, {scope}"
                        ) if o else "too few cases"
            if o and st:                                     # context only — not the call
                cx = sub[sub["st"] == st]
                ocx = odds(cx["gap"], cx["d"])
                if ocx:
                    hist_txt += f" · with {STATE_WORD[st]}: {ocx['up'] * 100:.0f} in 100 ({ocx['n']:,})"
            kind, rec_txt = _regime(h, code, tries, "gap", D, kind, side,
                                    f"after a {cb} close the next open was higher")
            hist_txt += rec_txt
            size = f"usual gap ±{o['abs'] * L['u']:,.0f} pts" if o else "—"
            tail = "" if closed or now is None or now.time() >= dt.time(15, 0) else \
                " · read firms up after 15:00"
            # the history is the CLOSE's read: before 15:00 it is only "if it closed now"
            row.update(now=now_txt + tail, hist=hist_txt, size=size, kind=kind, side=side,
                       early=not closed and (now is None or now.time() < dt.time(15, 0)))
    except Exception as exc:                                 # noqa: BLE001
        row.update(now=f"not read: {type(exc).__name__}", hist="—", size="—", kind="few", side=0)
    out.append(row)

    # 4 ─ next 1–2 days (DCM's own row)
    row = {"h": "Next 1–2 days (DCM)"}
    try:
        if lf is None:
            row.update(now="—", hist="history still building…" if not hist.get("err") else "DCM not readable",
                       size="—", kind="few", side=0)
        else:
            from src.analytics import futures_stance as fs
            m = lf[(lf["symbol"] == code) & (lf["trade_date"] < D)]
            if m.empty:
                raise ValueError("no DCM reading before this session")
            r = m.iloc[-1]
            q5, rel = r["q5"], r["rel"]
            up, n = fs.lean_odds(lf, r["trade_date"], "FUTIDX", q5, rel)
            base, nb = fs.lean_odds(lf, r["trade_date"], "FUTIDX", None, None)
            stn = eod[(eod["code"] == code) & (eod["d"] == r["trade_date"])]["stance"] if eod is not None else []
            trend = f" · trend {str(stn.iloc[0]).upper()}" if len(stn) else ""
            q = {"long build-up": "🟢 up · long build-up", "short covering": "🟢 up · short covering",
                 "short build-up": "🔴 down · short build-up", "long unwinding": "🔴 down · long unwinding",
                 "quiet": "⚪ no clear side"}.get(q5, "—")
            relw = {"with": " (with the trend)", "against": " (AGAINST the trend)"}.get(rel, "")
            stale = (" · ⚠ DCM not updated since — run its EOD update"
                     if _busdays(r["trade_date"], D) > 1 else "")
            row.update(now=f"last 5 sessions to {r['trade_date']:%a %d %b}: {q}{relw}{trend}{stale}",
                       hist=(f"next 2 days rose {up * 100:.0f} in 100 ({n} cases) · any day "
                             f"{base * 100:.0f} — DCM's study: 47–51% for every word" if n else "—"),
                       size="—", kind="none", side=0)
    except Exception as exc:                                 # noqa: BLE001
        row.update(now=f"not read: {type(exc).__name__}: {exc}"[:120], hist="—", size="—", kind="few", side=0)
    out.append(row)

    # STANCE = the side the row's read points to (a description, like DCM's trend stance);
    # `backed` = whether history after the same read went that way
    reads = {
        "Next 1–2 hours": STATE_SIDE.get(st_of(lastb["st60"]) if lastb is not None else None, 0)
        if out[0]["kind"] not in ("wait",) and L and lastb is not None and hour_read(bars).iloc[-1] else None,
        "Rest of today": _today_side(L, eod, code, D, hm),
        "Tonight → tomorrow's open (BTST)": ({"strong": 1, "weak": -1, "mid": 0}.get(clr_band(L.get("clr")))
                                             if L else None),
        "Next 1–2 days (DCM)": _dcm_side(lf, code, D),
    }
    tracks = _tracks(L, bars, lf, code, D, out[0]["kind"])
    ps = persistence(intra) if intra is not None and not intra.empty else None
    if ps is not None and lastb is not None and not closed:
        for name, rowkey in (("Rest of today", "today"), ("Tonight → tomorrow's open (BTST)", "btst")):
            tr = tracks.get(name)
            if tr and tr.get("since") is not None:
                tr["held"] = held_text(ps["hold"], rowkey, lastb["hm"], tr["side"], code, D)
        tr = tracks.get("Next 1–2 hours")
        r_ = ps["runs"]
        if tr and tr.get("since") is not None and len(r_) >= 30:
            tr["held"] = (f"on earlier days a confirmed stance here lasted {np.median(r_):.0f} min (median); "
                          f"{(r_ >= 60).mean() * 100:.0f} in 100 lasted an hour or more")
    if lf is not None and tracks.get("Next 1–2 days (DCM)"):
        tracks["Next 1–2 days (DCM)"]["held"] = _dcm_runs(lf, D)
    for r in out:
        r["track"] = tracks.get(r["h"])
        raw = reads.get(r["h"])
        sd = raw
        tr = r["track"]
        if tr and not tr.get("daily") and raw is not None:
            # the CONFIRMED stance; None when the last complete check fell in a log gap: the check running
            # now is not a stance yet (25 Dec 2026: it was drawn as one, over 'no reading in the last bar')
            sd = tr.get("side") if tr.get("since") is not None else None
        if r["h"].startswith("Tonight") and hm >= BTST_RAW:
            sd = raw              # from 15:00 the BTST stance is the close's read itself (no 10-min lag)
        if r["h"] == "Next 1–2 hours" and closed:
            sd = None
        # history speaks about the raw read: it backs the stance only when the two agree
        if sd != raw:
            r["kind_note"] = "unconfirmed"
        r["stance"] = None if sd is None else {1: "LONG", -1: "SHORT", 0: "FLAT"}[sd]
        # before 09:45 the rest-of-today history is YESTERDAY's read, not this one
        pre = r["h"] == "Rest of today" and hm < CHECK_FIRST
        r["backed"] = "" if (sd != raw or pre) else ("yes" if sd and r["kind"] == "edge" and r["side"] == sd else
                       "faded" if sd and r["kind"] == "faded" and r["side"] == sd else
                       "lean" if sd and r["kind"] in ("lean", "early") and r["side"] == sd else
                       "against" if sd and r["kind"] in ("edge", "lean", "early") and r["side"] == -sd else "")
    for r in out:
        early = r.pop("early", False)
        r["verdict"] = {
            "Next 1–2 hours": _side_word(r["kind"], r["side"], "up", "down"),
            "Rest of today": _side_word(r["kind"], r["side"], "higher close", "lower close"),
            "Tonight → tomorrow's open (BTST)": _side_word(r["kind"], r["side"], "gap up", "gap down"),
        }.get(r["h"], "⚪ Description only — no edge (DCM study)")
        if early and r["kind"] in ("edge", "lean"):
            r["verdict"] = "⏳ if it closed now: " + r["verdict"]
            r["kind"] = "early"
    return out


SIDE_NAME = {1: "LONG", -1: "SHORT", 0: "FLAT"}


def settle(sides: list, k: int = SETTLE) -> list:
    """Confirmed stance per check: a NEW side counts once it reads the same k checks in a row.
    None (no reading) stays unknown for that check and resets nothing; the first known read
    counts at once. Hence a confirmation at check i means checks i-k+1..i all read that side."""
    out, cur, cand, n = [], None, None, 0
    for v in sides:
        if v is None:
            out.append(None)
            continue
        if cur is None:
            cur = v
        elif v == cur:
            cand, n = None, 0
        else:
            n = n + 1 if v == cand else 1
            cand = v
            if n >= k:
                cur, cand, n = v, None, 0
        out.append(cur)
    return out


def complete(t, now) -> bool:
    """Is the check labelled t (its bar's END) finished, given the last reading `now`? Only once a reading at or after
    its end is in. Until 30 Dec 2026 a reading up to a minute early was enough: in that last minute the page called a
    turn confirmed that the bar's last reading then undid (13% of such views on Index F&O, 18% on Index Management;
    1% at other times). The day's last check is the exception: no reading comes after 15:30, so 15:29 closes it."""
    t, now = pd.Timestamp(t), pd.Timestamp(now)
    return bool(t <= now or (t.hour * 60 + t.minute >= 930 and t - now <= pd.Timedelta(minutes=1)))


def track(times: list, sides: list, now=None, k: int = SETTLE, step=None) -> dict | None:
    """Runs of the CONFIRMED stance (see settle()), one entry per check, in SCREEN TIME: every
    time is when the page could first show it, so a later look never rewrites an earlier one.

    times = check labels (a 5-min bar's END = when that read is complete). User, 21 Dec 2026:
    at 10:30 the options row said 'LONG since 10:25'; at 10:40 the same row said 'SHORT since
    10:25, before: LONG at 10:25' — the turn confirmed at 10:35 was BACKDATED to its first
    check and the first read was dated on another clock. Now:
      * a turn is dated when it was CONFIRMED (the k-th check in a row), the moment it would
        have appeared on screen; the check it was first read on is kept as `read_from`;
      * only COMPLETE checks (see complete()) can confirm; the bar still
        running (1-2 readings can flip it) shows only as `pending`;
      * a run lasts until the next run starts; a session run (step 0) keeps its own last day.
    None = no reading = unknown: it breaks the run and is drawn as a gap.
    Returns {since, mins, side, prev: (side, from, to), gap_before, flips, segs: [[from, to,
    side]], start, pending: (side, began, confirms_at) | None, read_from, opens: when the very
    first check completes, while it is still running}."""
    if not times:
        return None
    step = pd.Timedelta(minutes=BAR) if step is None else step
    end = pd.Timestamp(now) if now is not None else times[-1]
    if now is None or step <= pd.Timedelta(0):
        nc = len(times)
    else:
        nc = sum(1 for t in times if complete(t, end))
    # nothing complete yet: the first read counts, dated NOW — its bar's end is still ahead (user, 25 Dec
    # 2026, page rewound to 10:15: 'since 10:20')
    opens = times[0] if nc == 0 else None
    nc = max(nc, 1)
    # when each read was known; never later than the last reading (the 15:30 check closes from 15:29)
    at = [min(times[i], end) if i < nc and opens is None else end for i in range(len(times))]
    conf = settle(sides[:nc], k)
    runs = []                                         # [first index, last index, side]
    for i, sd in enumerate(conf):
        if runs and runs[-1][2] == sd:
            runs[-1][1] = i
        else:
            runs.append([i, i, sd])
    segs = [[at[i0], at[i1], sd] for i0, i1, sd in runs]
    if step > pd.Timedelta(0):                        # intraday pieces touch; the last runs to now
        for x, y in zip(segs, segs[1:]):
            x[1] = y[0]
        segs[-1][1] = max(segs[-1][0], end)
    known = [x for x in segs if x[2] is not None]
    flips = sum(1 for x, y in zip(known, known[1:]) if x[2] != y[2])
    if segs[-1][2] is None:                           # a real gap now: today's turns still counted
        return {"segs": segs, "since": None, "flips": flips, "start": segs[0][0], "pending": None}
    cur = segs[-1]
    prev = next((x for x in reversed(segs[:-1]) if x[2] is not None), None)
    gap = prev is not None and any(x[2] is None for x in segs[segs.index(prev) + 1:-1])
    read_from = None
    if prev is not None and k > 1:                    # the turn's first read (k-1 checks earlier)
        i0 = runs[-1][0]
        j = i0
        while j > 0 and j > i0 - (k - 1) and sides[j - 1] == cur[2]:
            j -= 1
        read_from = at[j] if j < i0 else None
    pending = None
    if sides[-1] is not None and sides[-1] != cur[2]:
        j = len(sides) - 1
        while j > 0 and sides[j - 1] == sides[-1]:
            j -= 1
        c = j + k - 1
        pending = (sides[-1], at[j], times[c] if c < len(times) else times[j] + step * (k - 1))
    return {"since": cur[0], "mins": max(0, int((end - cur[0]).total_seconds() // 60)), "side": cur[2],
            "prev": (prev[2], prev[0], prev[1]) if prev else None, "gap_before": gap,
            "flips": flips, "segs": segs, "start": segs[0][0], "pending": pending,
            "read_from": read_from, "opens": opens}


def hour_read(b: pd.DataFrame) -> pd.Series:
    """Per check: were the futures read at BOTH ends of the hour? An unread end is unknown, not FLAT (25 Dec
    2026: the futures log starts at 09:20, so the 10:15 check opened the day as a false FLAT)."""
    if "nfr" not in b:
        return pd.Series(True, index=b.index)
    nf = b["nfr"].fillna(0)
    return (nf > 0) & (nf.shift(B60).fillna(0) > 0)


def _tracks(L: dict, bars, lf, code: str, D, kind1: str) -> dict:
    """Stance track per row — the SAME rule as the stance cell, check by check (5-min bars)."""
    out = {}
    if not L or bars is None or not len(bars):
        return out
    b = bars
    seen = b["nr" if "nr" in b else "n"] > 0
    now = L["now"]
    m1 = (b["hm"] >= FULL_HOUR) & b["m60"].notna()
    seen1 = seen & hour_read(b)
    if m1.any():
        out["Next 1–2 hours"] = track(
            list(b.loc[m1, "bar"]), [STATE_SIDE.get(st_of(x), 0) if k else None
                                     for x, k in zip(b.loc[m1, "st60"], seen1[m1])], now)
    if b["oit"].notna().any():                        # the day's read exists from the first check
        out["Rest of today"] = track(
            list(b["bar"]), [STATE_SIDE.get(st_of(x), 0) if k else None
                             for x, k in zip(b["day_st"], seen)], now)
    out["Tonight → tomorrow's open (BTST)"] = track(
        list(b["bar"]), [{"strong": 1, "weak": -1, "mid": 0}.get(clr_band(x), 0) if k else None
                         for x, k in zip(b["clr"], seen)], now)
    if lf is not None:
        # long enough for the longest run on record (Midcap 179 sessions): with 40 the 'since' of a longer run was
        # the cut, not its first session (Midcap 188 of 1,220 days, audit 26 Dec 2026)
        m = lf[(lf["symbol"] == code) & (lf["trade_date"] < D)].tail(300)
        if len(m):
            sides = [{"long build-up": 1, "short covering": 1, "short build-up": -1,
                      "long unwinding": -1}.get(q, 0) if q != "—" else None for q in m["q5"]]
            tr = track(list(m["trade_date"]), sides, k=1, step=pd.Timedelta(0))   # sessions: no settle
            if tr:
                tr["daily"] = True
                if tr.get("since") is not None:
                    tr["sessions"] = next((i for i, x in enumerate(sides[::-1]) if x != sides[-1]), len(sides))
            out["Next 1–2 days (DCM)"] = tr
    return out


_PERSIST: dict = {}


def persistence(intra: pd.DataFrame) -> dict:
    """How the stances behaved on EARLIER sessions (same rules, same settle):
    hold  = per check: the confirmed day read / close-strength stance then, and whether it was
            still the read at the close (the raw last read — what the close actually showed);
    runs  = minutes each finished confirmed 1–2 h stance lasted (the day's last run is cut off
            by the close, so it is left out)."""
    # keyed by the frame ITSELF (held in the cache), not id(): a freed frame's id can be reused
    if _PERSIST.get("src") is intra:
        return _PERSIST["out"]
    rows, runs = [], []
    for (code, d), g in intra.groupby(["code", "d"], sort=False):
        g = g.sort_values("bar")
        nc = "nr" if "nr" in g else "n"
        seen = (g[nc] > 0).to_numpy() if nc in g else np.ones(len(g), bool)
        hm = g["hm"].to_numpy()
        reads = {}
        # 'still the read at the close' needs a close: 28 of 467 logged sessions stopped 14:50–15:10
        # (audit 22 Dec 2026) and their last read stood in for the close. The bucket table's rule.
        reached = bool(seen.any()) and str(hm[seen].max()) >= "15:20"
        if "clr" in g and reached:                      # older caches lack the per-check reads
            reads["btst"] = [{"strong": 1, "weak": -1, "mid": 0}.get(clr_band(x), 0) if k else None
                             for x, k in zip(g["clr"], seen)]
        if "oit" in g and g["oit"].notna().any() and reached:
            reads["today"] = [STATE_SIDE.get(st_of(x), 0) if k else None for x, k in zip(g["day_st"], seen)]
        for name, sides in reads.items():
            final = next((x for x in reversed(sides) if x is not None), None)
            if final is None:
                continue
            for h_, c, raw in zip(hm, settle(sides), sides):
                if name == "btst" and h_ >= BTST_RAW:      # the close's read itself, no lag
                    c = raw
                if c is not None:
                    rows.append((code, d, name, h_, c, c == final))
        m = (hm >= FULL_HOUR) & g["m60"].notna().to_numpy()
        if m.any():
            conf = settle([STATE_SIDE.get(st_of(x), 0) if k else None
                           for x, k in zip(g["st60"].to_numpy()[m], seen[m])])
            n_ = 0
            for i, c in enumerate(conf):
                n_ += 1
                if i + 1 < len(conf) and conf[i + 1] != c:
                    if c is not None:
                        runs.append(n_ * BAR)
                    n_ = 0
    out = {"hold": pd.DataFrame(rows, columns=["code", "d", "row", "hm", "side", "held"]),
           "runs": np.array(runs, dtype=float)}
    _PERSIST.clear()
    _PERSIST.update(src=intra, out=out)
    return out


def held_text(hold: pd.DataFrame, row: str, hm: str, side: int, code: str, D) -> str:
    """'from 12:05 this read held to the close 41 in 100 (52 days)' — earlier sessions only,
    the same confirmed side at the same check; widened to ±15 min when thin."""
    if hold is None or hold.empty or side is None:
        return ""
    h = hold[(hold["row"] == row) & (hold["d"] < D) & (hold["side"] == side)]
    for own in (True, False):
        hh = h[h["code"] == code] if own else h
        for w in (0, 15):
            lo_ = (pd.Timestamp(f"2000-01-01 {hm}") - pd.Timedelta(minutes=w)).strftime("%H:%M")
            hi_ = (pd.Timestamp(f"2000-01-01 {hm}") + pd.Timedelta(minutes=w)).strftime("%H:%M")
            x = hh[(hh["hm"] >= lo_) & (hh["hm"] <= hi_)]
            days = x.groupby(["code", "d"]).ngroups if len(x) else 0     # index-sessions, not dates
            if days >= 20:
                per_day = x.groupby(["code", "d"])["held"].mean()
                scope = NAME.get(code, code) if own else "4 indices"
                when = "at this time of day" if w == 0 else "around this time of day"
                return (f"on earlier days a {SIDE_NAME[side]} read {when} was still the read at the close "
                        f"{per_day.mean() * 100:.0f} in 100 ({len(per_day)} sessions, {scope})")
    return "too few earlier days to say how often it held"


def _today_side(L: dict, eod, code: str, D, hm: str):
    """Rest-of-today stance: the day's futures (price vs yesterday x OI vs yesterday); before
    09:45 yesterday's close read."""
    if not L:
        return None
    return STATE_SIDE.get(L.get("day_st"), 0)      # the day's futures, from the first check


def _dcm_runs(lf, D) -> str:
    """How many sessions a DCM 5-day word lasted on index futures, before this session."""
    x = lf[(lf["inst"] == "FUTIDX") & (lf["trade_date"] < D)].sort_values(["symbol", "trade_date"])
    lens = []
    for _sym, g in x.groupby("symbol"):
        sd = [{"long build-up": 1, "short covering": 1, "short build-up": -1,
               "long unwinding": -1}.get(q, 0) if q != "—" else None for q in g["q5"]]
        n_ = 0
        for i, c in enumerate(sd):
            n_ += 1
            if i + 1 < len(sd) and sd[i + 1] != c:
                if c not in (None, 0):
                    lens.append(n_)
                n_ = 0
    if len(lens) < 30:
        return ""
    lens = np.array(lens)
    return (f"on index futures a 5-day word lasted {np.median(lens):.0f} sessions (median); "
            f"{(lens >= 5).mean() * 100:.0f} in 100 lasted 5 or more")


def _dcm_side(lf, code: str, D):
    if lf is None:
        return None
    m = lf[(lf["symbol"] == code) & (lf["trade_date"] < D)]
    if m.empty:
        return None
    return {"long build-up": 1, "short covering": 1, "short build-up": -1, "long unwinding": -1}.get(
        m.iloc[-1]["q5"], 0)


STANCE_CSS = {"LONG": ("#1e8e3e", "▲ LONG"), "SHORT": ("#d32f2f", "▼ SHORT"), "FLAT": ("#5f6368", "■ FLAT")}
BACKED = {"yes": "✓ history backs it", "faded": "⚠ backed until Aug 2026 — not since the closing auction", "lean": "≈ leans that way, not an edge", "against": "✗ history went the other way"}


# ── page ────────────────────────────────────────────────────────────────────────────────────
_COL = {"edge": "#1b5e20", "lean": "#33302a", "early": "#1c2a1f", "faded": "#3a2a12", "none": "transparent",
        "few": "transparent"}
HELP = (
    "**How each row is judged.** History = what happened after the SAME read, using only sessions "
    "before the one shown. **Edge** = the 95% range of the average move excludes zero, the "
    f"average clears the ~{COST_BP:.0f} bp futures cost, and it rests on ≥{EDGE_DAYS} sessions "
    "(only the BTST row qualifies: DCM EOD 2022–26). **Lean** = the range excludes zero but the "
    "sample is thin (this page's own log starts Jun 2026; futures OI from 9 Nov) — not a trade. "
    "**No edge** = it went either way.\n\n"
    "**Measured 21 Dec 2026 before this was built:** next 1–2 h direction — price move, futures "
    "build-up / covering over the last hour, place in the day's range — all 40–54% up, no edge; "
    "the SIZE of the next hour is readable (last hour's pace). Tonight: strong close → next open "
    "higher 69 in 100 (+18 bp) over 2022–26, but fading — see the audit below; weak close 53 in 100. The session AFTER a "
    "strong close fades (45 in 100). DCM's trend stance adds nothing at any of these horizons.\n\n"
    "**Stance** = the side the row's read points to, like DCM's trend stance — a DESCRIPTION: "
    "next 1–2 h = last hour's build-up / covering (long build-up or short covering → LONG, short "
    "build-up or long unwinding → SHORT, no clear side → FLAT); rest of today = the day's futures "
    "vs yesterday (before 09:45: yesterday's); BTST = close-strength (strong → LONG, weak → "
    "SHORT, mid → FLAT); next 1–2 days = DCM's 5-session word. The line under it says whether "
    "history after the same read went that way (✓ backed / ≈ thin lean / ✗ the other way); "
    "nothing under it = it went either way.\n\n"
    "Live futures OI is provisional (the near month runs high until NSE's evening file) — the "
    "state word uses all months summed.\n\n"
    "**Audit 21 Dec 2026 — read this before trading the BTST row.** Since NSE's closing auction "
    "(3 Aug 2026) the official close is the auction price, and the strong-close → gap-up edge is "
    "NOT visible on it: 51 in 100, +4 bp [−8, +16] (158 cases); strong vs weak spread 1 bp (25 bp "
    "before). The auction close sits ~9 bp above the 15:25 price on average, so part of the old "
    "'gap' was the close itself. Read at 15:20–15:25 (what you can trade), strong closes rose 60–62 "
    "in 100 but weak closes 54 — no clear separation on ~90 sessions. The edge also shrank every "
    "year (2022–25: 65–87 in 100 → 2026: 52–63). So an old edge whose cases since the auction no "
    "longer go its way shows **🟠 Faded**. The BTST call uses close-strength only (live band = "
    "official band 83 in 100; live futures state = official 75 in 100, shown as context). "
    "'Near the line' = close-strength within 0.05 of 1/3 or 2/3 — the band can still flip. Exit: "
    "the session AFTER a strong close faded (45 in 100) — a BTST is an open trade, not a hold. "
    "Expiry days have a different futures-state mix (roll); special / Muhurat sessions are not "
    "modelled.")


# what each row READS — shown as a short line under the horizon, a hover tooltip, and the
# "How each row is read" popover (user, 21 Dec 2026: "how many past candles / data it considers")
ROW_INFO = {
    "Next 1–2 hours": ("reads the last 60 min · 12 × 5-min bars", [
        ("Reads", "the last 60 minutes = 12 five-minute bars of index futures. Price = nearest contract's "
                  "change over the hour; OI = all live months summed, change over the hour (the expiring "
                  "month is dropped on expiry day)."),
        ("Side", "price ↑ + OI ↑ long build-up → LONG · price ↓ + OI ↑ short build-up → SHORT · price ↑ + "
                 "OI ↓ short covering → LONG · price ↓ + OI ↓ long unwinding → SHORT. An OI change under "
                 "0.1% of OI or under 10 contracts, or a price move under 0.02% = no side → FLAT."),
        ("When", f"from {FULL_HOUR} (needs a whole hour of trading); re-read every 5-min bar; a new side "
                 f"counts after {SETTLE} bars in a row ({SETTLE * BAR} min)."),
        ("History", "the same read on earlier sessions, checked every 15 min 09:45–14:30; outcome = the "
                    "index move over the next 120 min. Index log from Jun 2026, futures OI from 9 Nov 2026; "
                    "4 indices pooled."),
        ("Size", "last hour's pace (spread of the 12 five-minute moves) → which fifth of the usual paces → "
                 "the usual 1 h / 2 h move for this index."),
        ("Measured", "direction 40–54 in 100 — no edge; the size is readable."),
    ]),
    "Rest of today": ("reads the session so far vs yesterday's close", [
        ("Reads", "the day's futures vs yesterday's close — nearest contract's price change × all live "
                  "months' OI change — from the first check (09:20). Same OI floor as above; any price move counts."),
        ("History", "from 09:45: where the index sits in today's range so far (near low = bottom 20%, "
                    "middle, near high = top 20%) at the same 15-min time on earlier sessions; outcome = "
                    "the move from then to the close. 09:45–14:30, 4 indices pooled, page log from Jun 2026."),
        ("Before 09:45", "yesterday's close read (close-strength band + EOD futures state) → the next "
                         "session's open → close, DCM daily history 2022–26."),
        ("Size", "the usual move to the close for this index at this time."),
        ("Held", "on earlier days a confirmed read at 10:00 was still the close's read 66 in 100, about "
                 "80 from 10:30."),
    ]),
    "Tonight → tomorrow's open (BTST)": ("reads today's high / low / last · daily history 2022–26", [
        ("Reads", "close-strength = (last − day low) ÷ (day high − day low) of the index, over all of "
                  "today's readings. Under 1/3 weak → SHORT, 2/3 or more strong → LONG, between mid → FLAT."),
        ("When", f"before {BTST_RAW} it is only 'if it closed now'; from {BTST_RAW} the raw read (no "
                 "10-min wait). Within 0.05 of 1/3 or 2/3 = can still flip."),
        ("History", "DCM daily index OHLC 2022–26, one case per index-day; outcome = next open vs today's "
                    "close. This index's own days first (needs 200+ cases), else 4 pooled. The day's "
                    "futures state is context only (live = official 75 in 100)."),
        ("Auction check", "the same read re-tested on sessions since NSE's closing auction (3 Aug 2026); "
                          "an old edge that no longer holds there = 🟠 Faded."),
        ("Held", "a confirmed read at 12:00 was the close's read only 50 in 100; 64 at 14:00; 70 at 15:00."),
    ]),
    "Next 1–2 days (DCM)": ("reads the last 5 completed sessions (DCM EOD)", [
        ("Reads", "DCM's 5-session word for this index's futures, all months: price move over 5 sessions "
                  "× OI change against its usual roll-cycle path; small moves = quiet → FLAT."),
        ("When", "sessions up to the last DCM EOD update — today's intraday is not in it; changes once a "
                 "day. 'with / against the trend' = vs DCM's trend stance."),
        ("History", "DCM's study: share of times the next 2 sessions rose after the same word on index "
                    "futures — 47–51 in 100 for every word, so description only."),
    ]),
}
COL_TIP = {
    "Horizon": "How far ahead the row talks. Hover a horizon for the data it reads.",
    "Stance": "The side the row's read points to now, when it began, what it was before, turns today; "
              "the strip is the day bar by bar. A description, not a call.",
    "Now": "The live read behind the stance, with its numbers.",
    "History after the same read": "What earlier sessions did after the SAME read: up N in 100, cases, "
                                   "sessions, average move in bp [95% range]. Only sessions before the one shown.",
    "Size": "The usual size of the move for this index — size is readable even where direction is not.",
    "Verdict": f"Edge = 95% range excludes 0, beats ~{COST_BP:.0f} bp cost, {EDGE_DAYS}+ sessions, share "
               f"55/45 or wider · Lean = not all of that · Faded = old edge gone since the Aug 2026 "
               f"closing auction · Coin flip = it went either way.",
}


def _tip(text: str) -> str:
    """Safe for a title='' attribute (hover tooltip)."""
    import html as _h
    # a raw newline (worse, a blank line) inside st.markdown HTML ends the HTML block and breaks
    # the table → line breaks go in as entities
    return _h.escape(text, quote=True).replace("\n", "&#10;")


def _row_tip(h: str) -> str:
    info = ROW_INFO.get(h)
    return "" if not info else _tip("\n\n".join(f"{k}: {v}" for k, v in info[1]))


def how_rows_md() -> str:
    """Markdown for the 'How each row is read' popover."""
    out = []
    for h, (short, parts) in ROW_INFO.items():
        out.append(f"**{h}** — {short}\n" + "\n".join(f"- **{k}:** {v}" for k, v in parts))
    return "\n\n".join(out)


_OUT: dict = {}
HEADER_BG = "#0288d1"           # one solid sky blue (user, 21 Dec 2026); white bold text stays readable
HEADERS = tuple((h, HEADER_BG) for h in ("Horizon", "Stance", "Now", "History after the same read", "Size",
                                         "Verdict"))
# column shares under table-layout:fixed (21 Dec 2026: with auto layout the stance cell's unwrapped
# track lines took ~40% and squeezed Now / History / Size into ~80 px columns, rows 15 lines tall)
COL_W = (11, 21, 20, 26, 10, 12)
TABLE_MIN_PX = 980              # below this the table scrolls sideways instead of crushing columns
_TD = "padding:6px 8px;vertical-align:top;border-bottom:1px solid #2a2d34;overflow-wrap:anywhere"
_RIB = {1: "#1e8e3e", -1: "#d32f2f", 0: "#5f6368", None: "#2a2d34"}


# the last check's side when it can no longer be confirmed: the same colours, pale, with a dashed edge
LIGHT_CSS = {"LONG": ("#c8e6c9", "#1b5e20"), "SHORT": ("#ffcdd2", "#b71c1c"), "FLAT": ("#dfe3e6", "#37474f")}


def last_only(r: dict, over: bool = False) -> str | None:
    """The newest check's side when it differs from the confirmed stance and its second check can never come: it would
    fall after 15:30, or the session's log has ended (over). None = the confirmed stance stands. User, 30 Dec 2026:
    29 Dec closed on a first LONG check and the row stayed a solid SHORT. Display only: r['stance'] is not changed."""
    tr = r.get("track") or {}
    p = tr.get("pending")
    if not r.get("stance") or r.get("raw") or tr.get("daily") or tr.get("since") is None or not p:
        return None
    if SIDE_NAME.get(tr["side"]) != r["stance"]:               # the cell already follows each check (Tonight from 15:00)
        return None
    late = pd.Timestamp(p[2]) > pd.Timestamp(p[1]).normalize() + pd.Timedelta(hours=15, minutes=30)
    return SIDE_NAME[p[0]] if over or late else None


def stance_html(r: dict, brief: bool = False, over: bool = False) -> str:
    """The Stance cell's inside — badge, since / before / turns, the day strip, the backed line.
    ONE builder for the futures table, the options table and the horizon table, so the same
    row always looks the same. brief = the horizon table's shorter cell (_track_html). over = the session is over:
    a turn still waiting for its second check is drawn pale, with the confirmed stance under it (last_only)."""
    lite = last_only(r, over)
    if lite:
        t0, m = r["track"]["since"], r["track"]["mins"]
        held = f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m} min"
        bg_, fg = LIGHT_CSS[lite]
        small = "<div style='font-size:0.72rem;opacity:.85;margin-top:2px'>"
        return (f"<span style='background:{bg_};color:{fg};font-weight:700;padding:2px 9px;border-radius:4px;border:1px dashed "
                f"{fg};display:inline-block;white-space:nowrap'>{STANCE_CSS[lite][1]}</span>"
                f"{small}last check only, not confirmed</div>{small}confirmed: {r['stance']} since {t0:%H:%M} · {held}</div>")
    if over and (r.get("track") or {}).get("pending"):
        r = {**r, "track": {**r["track"], "pending": None}}
    tr = _track_html(r.get("track"), r.get("stance"), brief)
    if not r.get("stance"):
        return f"—{tr}"
    col, word = STANCE_CSS[r["stance"]]
    sub = BACKED.get(r.get("backed"), "")
    return (f"<span style='background:{col};color:#fff;font-weight:700;padding:3px 10px;border-radius:4px;"
            f"display:inline-block;white-space:nowrap'>{word}</span>{tr}"
            + (f"<div style='font-size:0.74rem;opacity:.8;margin-top:3px'>{sub}</div>" if sub else ""))


def _span(a, z) -> str:
    return f"at {a:%H:%M}" if a == z else f"{a:%H:%M}–{z:%H:%M}"


def _track_html(tr: dict | None, stance: str | None, brief: bool = False) -> str:
    """brief = without when it was first read, the turns and the ribbon (horizon_ladder puts them on hover). 'since 11:05 · 15 min', what it was before, flips today, and a ribbon of the day."""
    if not tr or not tr.get("segs"):
        return ""
    lines = []
    if tr.get("daily"):
        if tr.get("since") is not None:
            n = tr.get("sessions", 1)
            lines.append(f"since {tr['since']:%a %d %b} · {n} session{'s' if n != 1 else ''}")
            if tr.get("prev"):
                ps, pa, pz = tr["prev"]
                lines.append(f"before: {SIDE_NAME[ps]} " + (f"{pa:%d %b}" if pa == pz else f"{pa:%d %b}–{pz:%d %b}"))
    else:
        if tr.get("since") is None:
            lines.append("no reading in the last bar (log gap)")
        elif stance:
            m = tr["mins"]
            lines.append((f"since {tr['since']:%H:%M} · {m // 60}h {m % 60:02d}m" if m >= 60 else
                          f"since {tr['since']:%H:%M} · {m} min")
                         + (f" (first read {tr['read_from']:%H:%M}, confirmed {tr['since']:%H:%M})"
                            if tr.get("read_from") is not None and not brief else ""))
            if tr.get("prev"):
                ps, pa, pz = tr["prev"]
                lines.append(f"before: {SIDE_NAME[ps]} {_span(pa, pz)}"
                             + (" (log gap between)" if tr.get("gap_before") else ""))
            elif tr.get("opens") is not None:
                lines.append(f"first check, still running — complete at {tr['opens']:%H:%M}")
            elif not brief:
                lines.append(f"held since {tr['start']:%H:%M} (first read)")
        pd_ = tr.get("pending")
        if pd_:
            lines.append(f"<b>reading {SIDE_NAME[pd_[0]]} since {pd_[1]:%H:%M} — not confirmed yet "
                         f"(counts at {pd_[2]:%H:%M} if it holds)</b>")
        if not brief:
            lines.append(f"turned {tr.get('flips', 0)}× today (a turn counts after {SETTLE * BAR} min)")
    if tr.get("held"):
        lines.append(f"<span style='color:#90caf9'>{tr['held']}</span>")
    rib = ""
    if not tr.get("daily") and not brief:
        nb = [max(1, int((z - a).total_seconds() // (60 * BAR))) for a, z, _sd in tr["segs"]]
        tot = sum(nb)
        rib = "".join(
            f"<span title='{SIDE_NAME[sd] if sd is not None else 'no reading'} {_span(a, z)}' "
            f"style='display:inline-block;height:6px;background:{_RIB[sd]};width:{100 * k / tot:.2f}%'></span>"
            for (a, z, sd), k in zip(tr["segs"], nb))
    out = "".join(f"<div style='font-size:0.72rem;opacity:.85;margin-top:2px'>{x}</div>" for x in lines)
    if rib:
        out += (f"<div style='width:150px;max-width:100%;margin-top:4px;line-height:0;white-space:nowrap;border-radius:2px;"
                f"overflow:hidden' title='the day, bar by bar'>{rib}</div>")
    return out


def rows_for(code: str, fut_rows: list, day: dt.date, h: dict | None = None) -> list:
    """The four rows, cached per (index, session, readings, history frames) — shared by this table
    and the horizon table (horizon_ladder), so both show the SAME stance."""
    h = h or history()
    last_t = (fut_rows or [{}])[-1].get("t") if fut_rows else None
    src = (h["eod"], h["lean"], h["intra"])
    key = (code, day, len(fut_rows or []), last_t) + tuple(id(x) for x in src)
    hit = _OUT.get(key)
    # the entry holds the frames, so their ids cannot be reused while it lives; `is` double-checks
    if hit is not None and all(a is b for a, b in zip(hit[1], src)):
        return hit[0]
    rows = outlook(code, fut_rows, day, h)
    if len(_OUT) > 16:
        _OUT.clear()
    _OUT[key] = (rows, src)
    return rows


def render(st, code: str, fut_rows: list, day: dt.date, now: dt.datetime | None = None) -> None:
    h = history()
    last_t = (fut_rows or [{}])[-1].get("t") if fut_rows else None
    rows = rows_for(code, fut_rows, day, h)
    st.markdown("**Futures outlook by horizon** — what the futures show now, and what history "
                "did after the same read", help=HELP)
    cells = []
    for r in rows:
        bg = _COL.get(r["kind"], "transparent")
        stc = f"<td style='{_TD}'>{stance_html(r)}</td>"
        cells.append(
            f"<tr style='background:{bg}'><td style='{_TD};cursor:help' title='{_row_tip(r['h'])}'>"
            f"<b>{r['h']}</b> <span style='opacity:.6'>ⓘ</span>"
            f"<div style='font-size:0.72rem;opacity:.7;margin-top:3px'>"
            f"{ROW_INFO.get(r['h'], ('',))[0]}</div></td>{stc}"
            f"<td style='{_TD}'>{r['now']}</td><td style='{_TD}'>{r['hist']}</td><td style='{_TD}'>{r['size']}</td>"
            f"<td style='{_TD}'><b>{r['verdict']}</b></td></tr>")
    st.markdown(
        "<div style='width:100%;overflow-x:auto'>"
        f"<table style='width:100%;min-width:{TABLE_MIN_PX}px;table-layout:fixed;font-size:0.84rem;"
        "line-height:1.35;border-collapse:collapse'>"
        "<colgroup>" + "".join(f"<col style='width:{w}%'>" for w in COL_W) + "</colgroup>"
        "<tr>" + "".join(f"<th style='background:{c};color:#fff;font-weight:700;text-align:left;"
                         f"padding:7px 8px;border:1px solid #0e1117;white-space:nowrap;overflow:hidden;"
                         f"text-overflow:ellipsis;cursor:help' title='{_tip(COL_TIP.get(h, h))}'>{h}</th>"
                         for h, c in HEADERS) + "</tr>"
        + "".join(cells) + "</table></div>", unsafe_allow_html=True)
    pop = getattr(st, "popover", None)          # an expander can't sit inside the futures expander
    if pop is not None:
        with pop("ⓘ How each row is read — data, window, history"):
            st.markdown(how_rows_md())
    fn = feed_note(last_t, day, now)          # now = the ⏱ timer's time when rewound
    if fn:
        st.caption(fn)
    if h.get("busy"):
        st.caption("⏳ building history in the background (first time ~1 min) — rows fill in on the next refresh")
    elif h.get("err"):
        st.caption(f"⚠ {h['err']}")
