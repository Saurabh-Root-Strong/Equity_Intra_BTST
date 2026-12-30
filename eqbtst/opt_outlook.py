"""Options outlook by horizon — Index F&O page, the options twin of fut_outlook (user, 21 Dec 2026).

Four rows, the same shape as the futures table: what the options show NOW, what history did
after the same read, the usual size, and a verdict. Built and measured 21 Dec 2026 on this page's
own chain log (Jun–Dec 2026, ~118 sessions x 4 indices, 37k five-minute bars).

WHO TRADED — OI x IV, NOT OI x PREMIUM
    An option's premium moves with the index by construction (a call gains when the index rises),
    so "premium up + OI up = buyers" mostly re-labels the index candle (this page's own audit,
    1 Dec 2026: the buyer/writer label = the index direction). IV takes the index out:
        OI up   + IV up    buyers adding       OI up   + IV down  writers adding
        OI down + IV up    writers covering    OI down + IV down  buyers exiting
        OI moves, IV flat  QUIET — positions added or cut without the price of risk moving
    (the user's "secretly closing positions but premium not moving"). OI move under 1% of the
    zone's OI = no read; IV under 0.15 vol points either way = flat. IV = this page's own model IV
    (forward-priced, both sides) where logged, else NSE's.

    CORRECTED 30 Dec 2026: IV does NOT take the index out. It rises when the index falls, whoever trades, so calls
    added on a fall read 'buyers adding' = LONG: after a Nifty fall over 0.40% in an hour the row said LONG 79 in 100.
    The 60-minute row (and the short rows of eqbtst/horizon_ladder.py) now read PUTS ADDED − CALLS ADDED (pcr60), the
    rule Rest of today always had. Nifty, index moves of 0.20%+ in the hour: with it 83, against it 6 (before 14 / 50).
    It describes; it forecasts no more than the old one (next 60 / 120 min and the close: rank links within ±0.04).
    The words on screen are the four standard ones, OI × the option's OWN PRICE (four()); they set no stance: made a
    rule they follow the index 100 in 100 on Nifty, and time decay writes 'short build-up' on both sides when it is
    still. flow60 and the _s60 words are kept for comparison only.

ZONES (user, 30 Dec 2026: big players use the round strikes, a 100-point gap)
    Nifty / Fin Nifty: round 100s only, Midcap: 50s. ATM = the round strike nearest the index and 1 either side, calls
    and puts · OTM calls = the next 2 above · OTM puts = the next 2 below. Nifty at 25,100: ATM 25,000–25,200, OTM
    calls 25,300 / 25,400, OTM puts 24,900 / 24,800. Bank Nifty is listed every 100: ATM ±1, OTM 2–6, as before.
    Deep ITM is thin and left out. See ZONE_GAP for the measurement.
    Side: calls — buyers adding / writers covering help the index UP; puts — writers adding /
    buyers exiting help it UP. Net flow = (contracts helping up − pushing down) / zones' OI.

WHICH EXPIRY (user: "weightage in the weekly; on expiry day the next one")
    The NEAREST expiry (Nifty: the weekly; Bank / Fin / Midcap have monthlies only). On its
    expiry day the next expiry is read instead — the expiring contract's OI empties as positions
    close and expire, so its flow says nothing about tomorrow — when the next one has enough
    readings (the writer logs it every ~3 min); else the expiring one with a warning. The day
    BEFORE expiry the next expiry's read is shown alongside (the roll starts).

MEASURED 21 Dec 2026 (day-clustered bootstrap; re-measured after the same-day audit on 432 sessions —
    the numbers below held; see the IV / price / history fixes in the constants and helpers)
    next 1–2 h direction after 60-min options flow / PCR flow / any zone's who-traded: 40–55 in
    100, rank correlation −0.03 — NO EDGE (and the strongest bucket, net flow > +5%, went the
    OTHER way, 41 in 100). Quiet adds / cuts: no direction, no bigger moves.
    rest of day after the day's put-minus-call additions: rank corr 0.11 but first half −0.02,
    second half +0.20, Midcap 0 — unstable, never better than a lean.
    tonight (day's positions at 15:20 → next open): 53–59 in 100 every bucket — NO EDGE.
    SIZE IS READABLE: ATM IV → next-hour size rank corr 0.23 (adds to price pace 0.22); ATM
    straddle → expiry: the expiry close fell inside ±straddle 64 in 100 [53–76], 38 expiries
    (1 day left 77, 2–7 days 66, 8+ days 57 — short-dated straddles run rich; rank corr 0.49).
    Expiry day: flow even emptier (rank corr −0.03).
"""
from __future__ import annotations

import datetime as dt
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import fut_outlook as fo
from . import opt_lean as ol

DATA_DIR = fo.DATA_DIR
CODES = fo.CODES
BAR, W60 = fo.BAR, fo.B60
CHECK_FIRST, CHECK_LAST, FULL_HOUR, BTST_RAW = fo.CHECK_FIRST, fo.CHECK_LAST, fo.FULL_HOUR, fo.BTST_RAW
OI_F = 0.01                     # an OI move under 1% of the zone's OI = no read
IV_F = 0.15                     # vol points: the 'IV flat' line when no history calibrates it
# AUDIT 21 Dec 2026: one fixed line is wrong — the median 60-min IV wobble is 0.90 vol pts on expiry
# day and 0.13 at 8+ days (quiet share 10% vs 52%), and the model IV DRIFTS up through the session
# (ATM +0.15..+0.39 a hour after 12:00 — intraday time decay is not charged), so every afternoon read
# 'buyers'. Now: IV change minus the usual change at that time and days-left (from earlier sessions),
# judged against half the usual wobble at that days-left. See calib() / label().
IV_SCALE = 0.5                  # 'IV moved' = |IV change − usual| ≥ this × the usual |wobble|
IV_MIN = 0.03                   # vol points: the 'IV moved' line never goes below this
MIN_BARS = 50                   # a history session needs this many 5-min bars with a reading
NET_BAND = 0.03                 # 60-min puts − calls added: under 3% of the zones' OI = FLAT
# The 'no side' line of the window rows, as a share of Nifty's. The other three list monthly expiries only: old
# positions make up most of their OI, so an hour adds less than half of what it adds to Nifty's weekly. With Nifty's line
# they read FLAT 49-63 checks in 100 (Nifty 30). Set from the 30th percentile of each index's own reads, 15 min to 4 h,
# before any outcome (30 Dec 2026, 115 dates, both halves alike): FLAT 27-30, the index's side 65 in 100 (was 45).
LINE_BY_INDEX = {"NIFTY": 1.0, "BANKNIFTY": 0.4, "FINNIFTY": 0.5, "MIDCPNIFTY": 0.4}
PCR_BAND = 0.05                 # day's put − call additions: under 5% of the zones' OI = FLAT
NEXT_MIN = 6                    # readings the next expiry needs on expiry day to be read instead —
                                # it is logged every ~3 min and has 6 by ~09:30; 24 came only at
                                # 10:22–10:58, so the read switched contracts mid-session (audit)
ZONE_LISTED = (1, 2, 6)         # every listed strike: ATM ±1, OTM 2..6 (the page's zones until 30 Dec 2026)
ZONE_N = (1, 2, 3)              # on the round grid: ATM ±1, OTM the next two
# The round grid per index; None = ZONE_LISTED. Measured 30 Dec 2026 on 108-117 sessions each. Share of the OI near the
# money: Nifty 100s 68%, Fin Nifty 100s 86%, Midcap 50s 91%. Against every listed strike: opposite side 0-2 checks in
# 100, same agreement with the index's own move, same 'no side' lines (30th percentile), the ATM strike changes half as
# often. The price afterwards is a coin flip on both. Bank Nifty: a 200 grid drops the 500s, which hold 63% of its OI;
# a 500 grid reads FLAT 43-54 in 100.
ZONE_GAP = {"NIFTY": 100.0, "BANKNIFTY": None, "FINNIFTY": 100.0, "MIDCPNIFTY": 50.0}
AUTO_BUILD = True
RETRY_S = 300
CACHE = DATA_DIR / "opt_outlook_v3.parquet"   # raw changes only, labels at load; v3: round strikes (ZONE_GAP)
SGN = {("c", "LB"): 1, ("c", "SB"): -1, ("c", "SC"): 1, ("c", "LU"): -1,
       ("p", "LB"): -1, ("p", "SB"): 1, ("p", "SC"): -1, ("p", "LU"): 1}
WHO = {"LB": "buyers adding", "SB": "writers adding", "SC": "writers covering", "LU": "buyers exiting",
       "Q+": "added, IV flat (quiet)", "Q-": "cut, IV flat (quiet)"}
PX_F = 0.01                     # the option's own price moved under 1% = 'price flat': none of the four words
FOUR = {"LB": "long build-up", "SB": "short build-up", "SC": "short covering", "LU": "long unwinding",
        "Q+": "opened, price flat", "Q-": "closed, price flat"}
ZS = (("atm", "c"), ("atm", "p"), ("oc", "c"), ("op", "p"))
ZNAME = {("atm", "c"): "ATM calls", ("atm", "p"): "ATM puts", ("oc", "c"): "OTM calls", ("op", "p"): "OTM puts"}

_STATE: dict = {"hist": None, "cal": None, "err": "", "t": 0.0, "day": None}
_LOCK = threading.Lock()
_THREAD = "opt-outlook-build"


# ── expiry choice ───────────────────────────────────────────────────────────────────────────
def pick_expiry(counts: dict, day: dt.date) -> tuple:
    """(primary, other, note). counts = {expiry iso: readings logged}. Nearest expiry; on its
    expiry day the next one when it has NEXT_MIN bars' worth of readings."""
    live = sorted(e for e in counts if e >= day.isoformat())
    if not live:
        return None, None, "no live expiry logged"
    near = live[0]
    nxt = live[1] if len(live) > 1 else None
    if near == day.isoformat():
        if nxt and counts.get(nxt, 0) >= NEXT_MIN:
            return nxt, near, "expiry day: reading the NEXT expiry — the expiring one's OI empties as it closes"
        return near, nxt, "⚠ expiry day and the next expiry is not logged enough — reading the expiring one (its OI empties as positions close)"
    dte = (dt.date.fromisoformat(near) - day).days
    if dte <= 1 and nxt:
        return near, nxt, "the day before expiry: the next expiry is shown alongside (the roll starts)"
    return near, nxt, ""


# A window side also needs this many contracts net. Fin Nifty's zones hold about 2,800 contracts, 7 to 500 in the days
# after a monthly expiry: 1.5% of 200 is 3 contracts (30 Dec 2026). The other three are far above it.
NET_MIN = 50


def line_scale(code: str) -> float:
    return LINE_BY_INDEX.get(code, 1.0)


def least(line, zoi):
    """The 'no side' line with the NET_MIN contracts in it; zoi = the zones' OI (unknown = the line alone)."""
    z = np.asarray(zoi, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.fmax(np.asarray(line, float), np.where(z > 0, NET_MIN / z, np.nan))


# ── the ONE builder (history and live) ─────────────────────────────────────────────────────
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def session_feats(rows: list, day: dt.date, w: int = W60, mn: int | None = None, gap: float | None = None) -> pd.DataFrame:
    """One expiry's chain readings for one session → per 5-min bar (right-labelled, last reading
    of the bar; n = readings in the bar, 0 = carried): zone OI, 60-min and since-yesterday OI
    change, OI-weighted IV change, who-traded states, net flow, put − call additions, ATM
    straddle and IV, the index. Only the past at every bar. w = bars the '60' columns look back
    (12 = the 1–2 h row; 6 = the 30 min – 1 h row, eqbtst/half_hour.py): same maths, shorter window.
    mn < w (eqbtst/horizon_ladder.py): from bar mn on, a window that is not full yet starts at the session's
    first bar; the bar compared with comes back as column 'bar0'.
    gap: only strikes on this round grid count, ATM = the one nearest the index (columns a, step = that strike, the
    gap). None = every listed strike in the zones of ZONE_LISTED: the 10:00 paper test's fixed rule."""
    from . import index_fno as f
    rows = sorted((r for r in rows or [] if r.get("k") and r.get("u") and r.get("t")), key=lambda r: str(r["t"]))
    if len(rows) < 2:
        return pd.DataFrame()
    rows, base, _uns = f.steady_rows(rows)
    ks = sorted({float(k[0]) for r in rows for k in r["k"]})
    kix = {k: i for i, k in enumerate(ks)}
    T = len(rows)
    A = {c: np.full((T, len(ks)), np.nan) for c in ("coi", "cdoi", "civ", "cl", "poi", "pdoi", "piv", "pl", "cg", "pg", "cy", "py")}
    t, u, a, o = [], np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
    for i, r in enumerate(rows):
        t.append(pd.Timestamp(r["t"]))
        u[i], a[i], o[i] = _num(r.get("u")), _num(r.get("a")), _num(r.get("o"))
        ivm = {float(x[0]): x for x in (r.get("v") or [])}
        for k in r["k"]:
            j = kix[float(k[0])]
            ce, pe = k[1:1 + f.NF], k[1 + f.NF:1 + 2 * f.NF]
            m = ivm.get(float(k[0]))
            A["coi"][i, j], A["cdoi"][i, j], A["cl"][i, j] = _num(ce[2]), _num(ce[3]), _num(ce[0])
            A["poi"][i, j], A["pdoi"][i, j], A["pl"][i, j] = _num(pe[2]), _num(pe[3]), _num(pe[0])
            # this page's model IV ONLY: NSE's is priced off spot and sits at another level —
            # falling back reading by reading (12.8% of strike-readings, audit) made fake IV jumps
            A["civ"][i, j] = _num(m[1]) if m is not None and m[1] is not None else np.nan
            A["piv"][i, j] = _num(m[2]) if m is not None and m[2] is not None else np.nan
            A["cl"][i, j] = _price(ce)
            A["pl"][i, j] = _price(pe)
            # NSE's own change since yesterday's close, and that close (last trade − change)
            A["cg"][i, j], A["cy"][i, j] = _num(ce[1]), _num(ce[0]) - _num(ce[1])
            A["pg"][i, j], A["py"][i, j] = _num(pe[1]), _num(pe[0]) - _num(pe[1])
    t = pd.DatetimeIndex(t)
    ok = (t.time >= dt.time(9, 15)) & (t.time <= dt.time(15, 30))
    if ok.sum() < 2:
        return pd.DataFrame()
    t, u, a, o = t[ok], u[ok], a[ok], o[ok]
    A = {c: v[ok] for c, v in A.items()}
    bar = t.ceil(f"{BAR}min")
    last = ~pd.Series(bar).duplicated(keep="last").to_numpy()      # the bar's last reading
    nread = pd.Series(1, index=bar).groupby(level=0).sum()
    grid = pd.date_range(bar[last][0], bar[last][-1], freq=f"{BAR}min")
    pos = pd.Series(np.arange(last.sum()), index=bar[last]).reindex(grid).ffill().astype(int).to_numpy()
    sel = np.flatnonzero(last)[pos]
    B = {c: v[sel] for c, v in A.items()}
    ub, ab = u[sel], a[sel]
    n = nread.reindex(grid).fillna(0).astype(int).to_numpy()
    # yesterday's OI per strike (steady rows: one base per strike) and the session's first IV
    base_c = np.array([_num(base.get((k, "CE"))) for k in ks])
    base_p = np.array([_num(base.get((k, "PE"))) for k in ks])
    # the day's IV reference = median of the first 3 bars (09:15–09:30): a single opening reading
    # wobbles ±0.21 vol pts (median, 470 sessions) — more than the 0.15 'flat' line
    with warnings.catch_warnings():                 # an all-blank strike → NaN, quietly
        warnings.simplefilter("ignore", RuntimeWarning)
        iv0 = {s_: np.nanmedian(B[f"{s_}iv"][:3], axis=0) for s_ in ("c", "p")}
    if grid[0].strftime("%H:%M") > "09:30":         # the log began late: no opening IV to measure from
        iv0 = {s_: np.full(len(ks), np.nan) for s_ in ("c", "p")}
    K = np.array(ks)
    step = f.listed_step(ks, f.pick_atm(ks, float(np.nanmedian(ab)))) or (float(np.min(np.diff(K))) if len(K) > 1 else 1.0)
    zn, za = ZONE_LISTED, ab
    on = np.array([f.on_grid(k, gap) for k in ks]) if gap else np.zeros(len(ks), bool)
    if on.sum() >= 2 * ZONE_N[2] + 1:
        Kg, zn, step = K[on], ZONE_N, float(gap)
        za = Kg[np.argmin(np.abs(Kg[None, :] - ub[:, None]), axis=1)]          # half-way = the lower strike
    else:
        on = np.ones(len(ks), bool)                                            # no such grid logged: every strike
    dist = np.where(on[None, :], np.round((K[None, :] - za[:, None]) / step), np.nan)
    zmask = {("atm", "c"): np.abs(dist) <= zn[0], ("atm", "p"): np.abs(dist) <= zn[0],
             ("oc", "c"): (dist >= zn[1]) & (dist <= zn[2]),
             ("op", "p"): (dist <= -zn[1]) & (dist >= -zn[2])}
    out = pd.DataFrame({"bar": grid, "n": n, "u": ub, "a": za, "step": step, "far": zn[2]})
    out["nr"] = fo.fresh_count(t, grid)            # read-or-gap: newest reading <= STALE_MIN old (n kept)
    L = len(grid)
    first = w if mn is None else mn                 # bars before this one have no window
    then = np.maximum(np.arange(L) - w, 0)
    early = np.arange(L) < first
    out["nr0"] = np.where(early, np.nan, out["nr"].to_numpy(float)[then])      # ... at the window's far end
    if mn is not None:
        out["bar0"] = pd.Series(grid[then]).where(~early)
    sh = lambda x: np.where(early[:, None], np.nan, x[then])  # noqa: E731
    tot = np.zeros(L)
    both = {"c": np.zeros(L, bool), "p": np.zeros(L, bool)}         # a strike of that side read at both ends
    for (z, s) in ZS:
        m = zmask[(z, s)]
        oi, iv = B[f"{s}oi"], B[f"{s}iv"]
        oi_then, iv_then = sh(oi), sh(iv)
        base = base_c if s == "c" else base_p
        wt = np.where(m & np.isfinite(oi), oi, 0.0)
        zoi = wt.sum(1)
        d60 = np.where(m & np.isfinite(oi) & np.isfinite(oi_then), oi - oi_then, 0.0).sum(1)
        dd = np.where(m & np.isfinite(oi) & np.isfinite(base[None, :]), oi - base[None, :], 0.0).sum(1)
        dv = iv - iv_then
        okv = m & np.isfinite(dv) & (wt > 0)
        div60 = np.where(okv.any(1), (np.where(okv, dv * wt, 0).sum(1)) / np.maximum(np.where(okv, wt, 0).sum(1), 1e-9), np.nan)
        dvd = iv - iv0[s][None, :]
        okd = m & np.isfinite(dvd) & (wt > 0)
        divd = np.where(okd.any(1), (np.where(okd, dvd * wt, 0).sum(1)) / np.maximum(np.where(okd, wt, 0).sum(1), 1e-9), np.nan)
        div60[early] = np.nan
        p = f"{z}_{s}"
        out[f"{p}_oi"], out[f"{p}_d60"], out[f"{p}_dd"] = zoi, np.where(early, np.nan, d60), dd
        out[f"{p}_v60"], out[f"{p}_vd"] = div60, divd
        both[s] |= (m & np.isfinite(oi) & np.isfinite(oi_then)).any(1)
        # the option's own price: OI-weighted ₹ change (_n) over the price it started from (_b), per window
        px, px0 = B[f"{s}l"], sh(B[f"{s}l"])
        for w_, d_, b_ in (("60", px - px0, px0), ("d", B[f"{s}g"], B[f"{s}y"])):
            k = m & (wt > 0) & np.isfinite(d_) & np.isfinite(b_) & (b_ > 0)
            out[f"{p}_n{w_}"], out[f"{p}_b{w_}"] = np.where(k, wt * d_, 0.0).sum(1), np.where(k, wt * b_, 0.0).sum(1)
        tot = tot + zoi
    tot = np.where(tot > 0, tot, np.nan)
    out["zoi"] = tot
    out["pcr60"] = (out["atm_p_d60"] + out["op_p_d60"] - out["atm_c_d60"] - out["oc_c_d60"]) / tot
    out["pcr60"] = out["pcr60"].where(both["c"] & both["p"])       # one side unread must not pass for a side
    out["pcrd"] = (out["atm_p_dd"] + out["op_p_dd"] - out["atm_c_dd"] - out["oc_c_dd"]) / tot
    ia = np.nanargmin(np.abs(K[None, :] - ab[:, None]), axis=1)
    rr = np.arange(L)
    out["strad"] = B["cl"][rr, ia] + B["pl"][rr, ia]
    cp = np.vstack([B["civ"][rr, ia], B["piv"][rr, ia]])
    cnt = np.isfinite(cp).sum(0)
    out["atm_iv"] = np.where(cnt > 0, np.nansum(cp, axis=0) / np.maximum(cnt, 1), np.nan)
    sp = pd.Series(ub)
    out["rv60"] = np.log(sp).diff().rolling(W60).std().to_numpy()
    out["m60"] = (sp / sp.shift(W60) - 1).to_numpy()
    out["n60"] = (sp.shift(-W60) / sp - 1).to_numpy()
    out["n120"] = (sp.shift(-2 * W60) / sp - 1).to_numpy()
    out["tc"] = (sp.iloc[-1] / sp - 1).to_numpy()
    out["hm"] = out["bar"].dt.strftime("%H:%M")
    out.attrs["open"] = next((x for x in o if np.isfinite(x)), np.nan)
    out.attrs["last_t"] = t[-1]
    return out


def window_read(b: pd.DataFrame) -> np.ndarray:
    """Per check: were the options read at BOTH ends of its window, like the futures half? (25 Dec 2026: after
    an outage the far end was a carried reading, so 'the last hour' could be an hour and a half.)"""
    ok = b["nr" if "nr" in b else "n"].to_numpy(float) > 0
    return ok & (b["nr0"].fillna(1).to_numpy(float) > 0) if "nr0" in b else ok


def _price(side: list) -> float:
    """The option's price: the bid/ask mid when the book is tight (within 5% or 2 ticks), else the
    last trade. Fin Nifty's ATM last trade sat >2% off the mid on 14% of readings (audit)."""
    b, a, ltp = _num(side[6]), _num(side[7]), _num(side[0])
    if np.isfinite(b) and np.isfinite(a) and b > 0 and a >= b and (a - b) <= max(0.10, 0.05 * (a + b) / 2):
        return (a + b) / 2
    return ltp


def dte_band(d) -> np.ndarray:
    d = np.asarray(d, float)
    return np.select([d <= 0, d <= 1, d <= 3, d <= 7], ["0", "1", "2-3", "4-7"], "8+")


def calib(h: pd.DataFrame | None) -> dict:
    """From earlier sessions: the usual IV change by hour (60-min) / 15-min slot (since the open)
    and days-left band, and the usual size of what is left over (the 'IV moved' line)."""
    if h is None or h.empty or "dte" not in h:
        return {}
    x = h.assign(db=dte_band(h["dte"]), hr=h["hm"].str[:2], slot=h["hm"].str[:4] + "0")
    v60 = pd.concat([x[[f"{z}_{s}_v60", "hr", "db"]].set_axis(["v", "hr", "db"], axis=1) for z, s in ZS])
    vd = pd.concat([x[[f"{z}_{s}_vd", "hm", "db"]].set_axis(["v", "hm", "db"], axis=1) for z, s in ZS])
    d60 = v60.groupby(["hr", "db"])["v"].mean()
    dd = vd.groupby(["hm", "db"])["v"].mean()
    r60 = (v60["v"] - d60.reindex(pd.MultiIndex.from_arrays([v60["hr"], v60["db"]])).to_numpy()).abs()
    rd = (vd["v"] - dd.reindex(pd.MultiIndex.from_arrays([vd["hm"], vd["db"]])).to_numpy()).abs()
    # a floor: a calm history must not make the line ~0, or rounding noise would name a side
    return {"d60": d60, "dd": dd,
            "t60": (IV_SCALE * r60.groupby(v60["db"].to_numpy()).median()).clip(lower=IV_MIN).to_dict(),
            "td": (IV_SCALE * rd.groupby(vd["db"].to_numpy()).median()).clip(lower=IV_MIN).to_dict()}


def drift_over(bars: pd.Series, mins, dte, cal: dict | None) -> np.ndarray:
    """The usual IV change over the `mins` minutes up to each bar: the 60-min drift added up hour by
    hour (25 Dec 2026, 474 sessions: what is left over averages 0.00–0.02 vol pts at 15, 30, 120 and 180
    minutes until 15:00; the 60-min figure taken whole left −0.1 to +0.4)."""
    out, left = np.zeros(len(bars)), np.nan_to_num(np.broadcast_to(np.asarray(mins, float), len(bars)).copy())
    if not cal or "d60" not in cal:
        return out
    t, db = pd.Series(bars).reset_index(drop=True), dte_band(np.broadcast_to(np.asarray(dte, float), len(bars)))
    while left.max(initial=0) > 0:
        x = cal["d60"].reindex(pd.MultiIndex.from_arrays([t.dt.strftime("%H"), db])).to_numpy(float)
        out += np.nan_to_num(x) * np.clip(left, 0, 60) / 60
        left, t = left - 60, t - pd.Timedelta(hours=1)
    return out


def label(b: pd.DataFrame, cal: dict | None, mins=None) -> pd.DataFrame:
    """Who traded per zone (60-min and since yesterday), net flow, day flow — from the raw changes,
    with the IV change taken against its usual drift and wobble (cal; fixed IV_F without one).
    mins (number or per bar): the '60' columns look back this long instead of 60 minutes — the drift is
    added up over it, the wobble grows with the square root of time (measured 25 Dec 2026: 0.49× at 15
    minutes, 0.69 at 30, 1.41 at 120, 1.79 at 180)."""
    if b is None or b.empty:
        return b
    b = b.copy()
    cal = cal or {}
    db = dte_band(b["dte"] if "dte" in b else np.full(len(b), 99))
    hr, slot = b["hm"].str[:2].to_numpy(), b["hm"].to_numpy()
    d60 = cal["d60"].reindex(pd.MultiIndex.from_arrays([hr, db])).to_numpy() if "d60" in cal else np.zeros(len(b))
    ddr = cal["dd"].reindex(pd.MultiIndex.from_arrays([slot, db])).to_numpy() if "dd" in cal else np.zeros(len(b))
    t60 = np.array([cal.get("t60", {}).get(x, IV_F) for x in db])
    if mins is not None:
        d60 = drift_over(b["bar"], mins, b["dte"] if "dte" in b else 99, cal)
        t60 = np.maximum(t60 * np.sqrt(np.nan_to_num(np.asarray(mins, float), nan=60.0) / 60), IV_MIN)
    td = np.array([cal.get("td", {}).get(x, 2 * IV_F) for x in db])
    flow60, flowd = np.zeros(len(b)), np.zeros(len(b))
    for z, s in ZS:
        p = f"{z}_{s}"
        r60 = b[f"{p}_v60"].to_numpy() - np.nan_to_num(d60)
        rd = b[f"{p}_vd"].to_numpy() - np.nan_to_num(ddr)
        b[f"{p}_s60"] = who(b[f"{p}_d60"], r60, b[f"{p}_oi"], t60)
        b[f"{p}_sd"] = who(b[f"{p}_dd"], rd, b[f"{p}_oi"], td)
        sg60 = np.array([SGN.get((s, x), 0) for x in b[f"{p}_s60"]])
        sgd = np.array([SGN.get((s, x), 0) for x in b[f"{p}_sd"]])
        flow60 += sg60 * np.abs(np.nan_to_num(b[f"{p}_d60"].to_numpy(float)))
        flowd += sgd * np.abs(np.nan_to_num(b[f"{p}_dd"].to_numpy(float)))
    b["flow60"] = np.where(b["atm_c_d60"].isna(), np.nan, flow60 / b["zoi"])
    b["flowd"] = flowd / b["zoi"]
    return b


def who(doi, div, oi, thr=IV_F) -> np.ndarray:
    """OI x IV → LB / SB / SC / LU, Q+ / Q- (OI moved, IV within ±thr), None (OI under OI_F).
    An unknown IV (no model IV in the zone) = None: the OI moved but who did it is not readable —
    calling it 'quiet' would invent a fact."""
    doi, div, oi = (np.asarray(x, float) for x in (doi, div, oi))
    thr = np.broadcast_to(np.asarray(thr, float), doi.shape)
    big = np.isfinite(doi) & (np.abs(doi) >= OI_F * np.where(np.isfinite(oi), oi, np.inf)) & (doi != 0)
    up, dn = div >= thr, div <= -thr
    s = np.where(doi > 0, np.where(up, "LB", np.where(dn, "SB", "Q+")), np.where(up, "SC", np.where(dn, "LU", "Q-")))
    return np.where(big & np.isfinite(div), s, None).astype(object)


def four(r, zs, when: str = "60") -> str | None:
    """The standard word for one zone, or several added together: OI change × the option's OWN price change
    (LB long build-up, SB short build-up, SC short covering, LU long unwinding, Q± price flat). None = OI moved
    under 1% of its OI, or no price. when = '60' (the row's window) or 'd' (since yesterday's close)."""
    ps = [f"{z}_{s}" for z, s in zs]
    try:
        doi, oi, n, b = (sum(float(r[f"{p}_{c}"]) for p in ps)
                         for c in ("d60" if when == "60" else "dd", "oi", f"n{when}", f"b{when}"))
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite([doi, oi, n, b]).all() or b <= 0 or not doi or abs(doi) < OI_F * oi:
        return None
    up = n / b
    if abs(up) < PX_F:
        return "Q+" if doi > 0 else "Q-"
    return ("LB" if up > 0 else "SB") if doi > 0 else ("SC" if up > 0 else "LU")


def side_of(x, band) -> int | None:
    if x is None or not np.isfinite(x):
        return None
    return 1 if x >= band else (-1 if x <= -band else 0)


# ── history ─────────────────────────────────────────────────────────────────────────────────
def _day_hist(code: str, d: dt.date) -> pd.DataFrame | None:
    from . import index_fno as f
    exps = f.logged_expiries(code, d)
    counts = {e: len(f.chain_log(code, d, e)) for e in exps}
    prim, _other, _note = pick_expiry(counts, d)
    if not prim:
        return None
    b = session_feats(f.chain_log(code, d, prim), d, gap=ZONE_GAP.get(code))
    if b.empty or (b["n"] > 0).sum() < MIN_BARS:     # 31 of 463 logged sessions were this thin (audit)
        return None
    b.insert(0, "code", code)
    b.insert(1, "d", pd.Timestamp(d))
    b["e"] = prim
    b["dte"] = (dt.date.fromisoformat(prim) - d).days
    b["open"] = b.attrs.get("open", np.nan)
    return b


def _build() -> None:
    try:
        from . import index_fno as f
        old = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame()
        have = set(zip(old["code"], old["d"].dt.date)) if len(old) else set()
        today = dt.date.today()
        parts = [old] if len(old) else []
        for code in CODES:
            for d in f.logged_days(code):
                if d >= today or (code, d) in have:
                    continue
                try:
                    x = _day_hist(code, d)
                except Exception:                            # noqa: BLE001 - one bad day never stops the build
                    x = None
                if x is not None:
                    parts.append(x)
        h = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(h):
            h = h.sort_values(["code", "d", "bar"]).reset_index(drop=True)
            if len(h) != len(old):
                tmp = CACHE.with_suffix(".tmp")
                h.to_parquet(tmp)
                tmp.replace(CACHE)
            h = with_outcomes(h)
            cal = calib(h)
            h = label(h, cal)
            _STATE["cal"] = cal
        _STATE["hist"] = h
    except Exception as exc:                                 # noqa: BLE001
        _STATE["err"] = f"options history: {type(exc).__name__}: {exc}"
    _STATE["t"] = time.time()


def with_outcomes(h: pd.DataFrame) -> pd.DataFrame:
    """Next-session gap and each expiry's closing level, from the sessions logged.
    gap: only when the next LOGGED session is the next weekday (a missing day must not pass
    for an overnight gap; a weekday holiday drops that one case). ue: the index's last reading
    on the expiry DATE, whatever contract that day read (on expiry day it reads the next one)."""
    dd = h.groupby(["code", "d"]).agg(last_u=("u", "last"), open=("open", "first")).reset_index()
    dd = dd.sort_values(["code", "d"])
    nd = dd.groupby("code")["d"].shift(-1)
    nxt = nd.notna() & (np.busday_count(dd["d"].values.astype("datetime64[D]"),
                                        nd.fillna(dd["d"]).values.astype("datetime64[D]")) == 1)
    dd["gap"] = np.where(nxt, dd.groupby("code")["open"].shift(-1) / dd["last_u"] - 1, np.nan)
    dd["nd"] = nd
    h = h.drop(columns=[c for c in ("gap", "nd", "ue") if c in h]).merge(dd[["code", "d", "gap", "nd"]],
                                                                        on=["code", "d"], how="left")
    close = dd.set_index(["code", "d"])["last_u"]
    h["ue"] = close.reindex(pd.MultiIndex.from_arrays([h["code"], pd.to_datetime(h["e"])])).to_numpy()
    return h


def _load_cal() -> None:
    """The IV yardstick from the saved history, at once (0.3 s). The build takes ~2 minutes after a restart, and until
    it was done the options stances were read without the usual IV drift: 14 in 100 of the 1–2 h ones came out
    different, with nothing in the cell to say so (audit 26 Dec 2026)."""
    try:
        if CACHE.exists():
            _STATE["cal"] = calib(pd.read_parquet(CACHE))
    except Exception:                                        # noqa: BLE001 - the build makes it, as before
        _STATE["cal"] = {}


def history() -> dict:
    busy = any(th.name == _THREAD and th.is_alive() for th in threading.enumerate())
    need = _STATE["hist"] is None or _STATE.get("day") != dt.date.today()
    if AUTO_BUILD and _STATE["cal"] is None:
        _load_cal()
    if need and not busy and AUTO_BUILD and time.time() - _STATE["t"] > (RETRY_S if _STATE["err"] else 0):
        with _LOCK:
            if not any(th.name == _THREAD and th.is_alive() for th in threading.enumerate()):
                _STATE["err"], _STATE["day"] = "", dt.date.today()
                threading.Thread(target=_build, name=_THREAD, daemon=True).start()
                busy = True
    return {**_STATE, "busy": busy}


# ── live ────────────────────────────────────────────────────────────────────────────────────
def live_read(code: str, day: dt.date, rows_by_exp: dict | None = None, cal: dict | None = None,
              listed: bool = False) -> dict:
    """{prim, other, note, b (primary bars), bo (other expiry's bars)} for the session shown.
    listed: every listed strike instead of ZONE_GAP (the 10:00 paper test, whose rule is fixed)."""
    from . import index_fno as f
    if rows_by_exp is None:
        rows_by_exp = {e: f.chain_log(code, day, e) for e in f.logged_expiries(code, day)}
    counts = {e: len(r) for e, r in rows_by_exp.items()}
    prim, other, note = pick_expiry(counts, day)
    if not prim:
        return {"note": note}
    def _read(e):
        x = session_feats(rows_by_exp[e], day, gap=None if listed else ZONE_GAP.get(code))
        if x.empty:
            return x
        lt = x.attrs.get("last_t")
        x["dte"] = (dt.date.fromisoformat(e) - day).days
        x = label(x, cal)
        x.attrs["last_t"] = lt
        return x
    b = _read(prim)
    # the other expiry only around expiry (the roll): any other day it is clutter, not context
    bo = _read(other) if other and note and counts.get(other, 0) >= 12 else pd.DataFrame()
    return {"prim": prim, "other": other, "note": note, "b": b, "bo": bo,
            "dte": (dt.date.fromisoformat(prim) - day).days,
            "last_t": b.attrs.get("last_t") if len(b) else None}


# ── the four rows ───────────────────────────────────────────────────────────────────────────
def _k(x) -> str:
    x = float(x)
    return f"{x / 1e5:+.1f}L" if abs(x) >= 1e5 else (f"{x / 1e3:+.1f}k" if abs(x) >= 1e3 else f"{x:+.0f}")


def zone_text(r, when: str) -> str:
    """'ATM calls short build-up +12.3k · OTM puts …' for one bar (when = '60' or 'd')."""
    parts = []
    for z, s in ZS:
        st_ = four(r, [(z, s)], when)
        d = r.get(f"{z}_{s}_d{when if when == '60' else 'd'}")
        if st_ and d is not None and np.isfinite(d):
            parts.append(f"{ZNAME[(z, s)]} {FOUR[st_]} {_k(d)}")
    return " · ".join(parts) if parts else "no zone moved 1% of its OI"


def _side_txt(x, band, up: str, dn: str) -> str:
    sd = side_of(x, band)
    if sd is None:
        return "—"
    word = {1: f"🟢 {up}", -1: f"🔴 {dn}", 0: "⚪ no clear side"}[sd]
    return f"{word} ({x * 100:+.1f}% of the zones' OI)"


def _checks(h: pd.DataFrame, D) -> pd.DataFrame | None:
    if h is None or h.empty:
        return None
    x = h[h["d"] < D]
    return x[(x["hm"] >= CHECK_FIRST) & (x["hm"] <= CHECK_LAST) & (x["bar"].dt.minute % 15 == 0)]


def outlook(code: str, day: dt.date, hist: dict, live: dict | None = None, now_t=None) -> list:
    """[{h, now, hist, size, verdict, kind, side, stance, track}] — never raises."""
    L = live if live is not None else live_read(code, day, cal=hist.get("cal"))
    h = hist.get("hist")
    D = pd.Timestamp(day)
    b = L.get("b") if L else None
    out = []
    if b is None or b.empty:
        msg = L.get("note") or "no options readings for this session" if L else "no options readings"
        for name in ROWS:
            out.append({"h": name, "now": msg, "hist": "—", "size": "—", "kind": "few", "side": 0,
                        "verdict": fo._side_word("few", 0, "", ""), "stance": None, "track": None})
        out[3] = _finish_lean(ol.row(code, day))          # DCM's EOD word needs no live chain
        return out
    last = b.iloc[-1]
    now = last["bar"] if now_t is None else pd.Timestamp(now_t)
    hm = last["hm"]
    lt = L.get("last_t") if L.get("last_t") is not None else last["bar"]
    closed = pd.Timestamp(lt).time() >= dt.time(15, 29)      # the LAST READING, not its bar's label
    # shown times + 'since … · how long' count to the LAST READING, like the futures table: the bar
    # label is the END of the 5-min block still running (12:10:39 sits in the '12:15' bar), which
    # read as a time not reached yet (21 Dec 2026). History matching keeps the bar labels.
    t_read = pd.Timestamp(lt) if now_t is None else pd.Timestamp(now_t)
    hm_txt = f"{t_read:%H:%M}"
    ih = _checks(h, D)
    lbl = f" · expiry {dt.date.fromisoformat(L['prim']):%d %b}"
    seen = b["nr" if "nr" in b else "n"] > 0         # one slow capture cycle is not a log gap

    # 1 ─ next 1–2 hours
    nb = float(least(NET_BAND * line_scale(code), last["zoi"]))
    row = {"h": ROWS[0]}
    try:
        if closed:
            row.update(now="market closed", hist="—", size="—", kind="wait", side=0)
        elif hm < FULL_HOUR or not np.isfinite(last["pcr60"]):
            row.update(now=f"{hm_txt} — the 60-min read needs a whole hour of trading (from {FULL_HOUR})",
                       hist="—", size="—", kind="wait", side=0)
        else:
            sd = side_of(last["pcr60"], nb)
            now_txt = (f"last 60 min: {zone_text(last, '60')} · puts − calls added "
                       + _side_txt(last["pcr60"], nb, "puts added more", "calls added more") + lbl)
            hist_txt, kind, side = "history still building…", "few", 0
            if ih is not None and len(ih):
                band = (ih["pcr60"] / ih["code"].map(line_scale)).apply(lambda v: side_of(v, NET_BAND))
                o = fo.odds(ih.loc[band == sd, "n120"], ih.loc[band == sd, "d"])
                word = {1: "more puts added", -1: "more calls added", 0: "no clear tilt"}[sd]
                hist_txt = (fo._hist_txt(o, f"after an hour of {word}, the next 2 h rose", fo.odds(ih["n120"], ih["d"]))
                            + " · 4 indices pooled") if o else "too few cases"
                kind, side = fo.verdict(o)
                kind = "lean" if kind == "edge" else kind           # never an edge on <200 sessions
            row.update(now=now_txt, hist=hist_txt, size=_size_hour(ih, code, last), kind=kind, side=side)
    except Exception as exc:                                     # noqa: BLE001
        row.update(now=f"not read: {type(exc).__name__}", hist="—", size="—", kind="few", side=0)
    out.append(row)

    # 2 ─ rest of today
    row = {"h": ROWS[1]}
    try:
        sd = side_of(last["pcrd"], PCR_BAND)
        now_txt = (f"{hm_txt} since yesterday's close: {zone_text(last, 'd')} · puts − calls added "
                   + _side_txt(last["pcrd"], PCR_BAND, "puts added more (support under)",
                               "calls added more (cap above)") + lbl)
        if closed:
            row.update(now=now_txt, hist="—", size="—", kind="wait", side=0)
        elif hm < CHECK_FIRST or ih is None or not len(ih):
            row.update(now=now_txt, hist=f"history is read from {CHECK_FIRST}" if ih is not None else
                       "history still building…", size="—", kind="wait" if ih is not None else "few", side=0)
        else:
            slot = min(max(f"{now.hour:02d}:{(now.minute // 15) * 15:02d}", CHECK_FIRST), CHECK_LAST)
            at = ih[ih["hm"] == slot]
            band = at["pcrd"].apply(lambda v: side_of(v, PCR_BAND))
            sub = at[band == sd]
            o = fo.odds(sub["tc"], sub["d"])
            kind, side = fo.verdict(o)
            kind = "lean" if kind == "edge" else kind
            word = {1: "puts added more", -1: "calls added more", 0: "no clear tilt"}[sd]
            hist_txt = (fo._hist_txt(o, f"with {word} at {slot}, the close was higher", fo.odds(at["tc"], at["d"]))
                        + " · 4 indices pooled · ⚠ unstable: −0.02 in the log's first half, +0.19 in the second, 0.05 on live-NSE days (rank corr, 21 Dec)"
                        ) if o else "too few cases at this time"
            own = at[at["code"] == code]
            a_tc = (own if len(own) >= 20 else at)["tc"].abs().median()
            size = f"usual move to the close ±{a_tc * last['u']:,.0f} pts" if np.isfinite(a_tc) else "—"
            row.update(now=now_txt, hist=hist_txt, size=size, kind=kind, side=side)
    except Exception as exc:                                     # noqa: BLE001
        row.update(now=f"not read: {type(exc).__name__}", hist="—", size="—", kind="few", side=0)
    out.append(row)

    # 3 ─ tonight (BTST)
    row = {"h": ROWS[2]}
    try:
        sd = side_of(last["pcrd"], PCR_BAND)
        when = "at the close" if closed else f"if it closed now ({hm_txt})"
        now_txt = (f"positions held {when}: puts − calls added "
                   + _side_txt(last["pcrd"], PCR_BAND, "puts more", "calls more")
                   + f" · ATM IV {last['atm_iv']:.1f}" + lbl)
        hist_txt, kind, side, size = "history still building…", "few", 0, "—"
        if h is not None and len(h):
            g = h[(h["hm"] == "15:20") & (h["d"] < D) & h["gap"].notna() & (h["nd"] <= D)]
            band = g["pcrd"].apply(lambda v: side_of(v, PCR_BAND))
            sub = g[band == sd]
            o = fo.odds(sub["gap"], sub["d"])
            word = {1: "puts added more", -1: "calls added more", 0: "no clear tilt"}[sd]
            hist_txt = (fo._hist_txt(o, f"with {word} at 15:20, the next open was higher", fo.odds(g["gap"], g["d"]),
                                     "any day") + " · 4 indices pooled") if o else "too few cases"
            kind, side = fo.verdict(o)
            kind = "lean" if kind == "edge" else kind
            own = g[g["code"] == code]
            a = (own if len(own) >= 20 else g)["gap"].abs().median()
            size = f"usual gap ±{a * last['u']:,.0f} pts" if np.isfinite(a) else "—"
        row.update(now=now_txt, hist=hist_txt, size=size, kind=kind, side=side,
                   early=not closed and hm < BTST_RAW)
    except Exception as exc:                                     # noqa: BLE001
        row.update(now=f"not read: {type(exc).__name__}", hist="—", size="—", kind="few", side=0)
    out.append(row)

    # 4 ─ next 1–2 days: DCM's own options word (EOD, last 5 sessions) — a description
    lean = ol.row(code, day)
    out.append(lean)

    # 5 ─ to expiry: the straddle's range (size only)
    row = {"h": ROWS[4]}
    try:
        st_ = last["strad"]
        e = dt.date.fromisoformat(L["prim"])
        if not np.isfinite(st_) or st_ <= 0:
            raise ValueError("no ATM straddle price")
        lo_, hi_ = last["u"] - st_, last["u"] + st_
        now_txt = (f"ATM straddle ₹{st_:,.1f} → ±{st_:,.0f} pts: {lo_:,.0f} – {hi_:,.0f} by the close of "
                   f"{e:%a %d %b} (DTE {L['dte']}) · ATM IV {last['atm_iv']:.1f}")
        hist_txt = "history still building…"
        if h is not None and len(h) and "ue" in h:
            g = h[(h["hm"] == "15:20") & (h["d"] < D) & h["ue"].notna() & (h["dte"] > 0)
                  & (pd.to_datetime(h["e"]) < D)]
            lo_d, hi_d, bw = next(x for x in DTE_BUCKETS if x[0] <= L["dte"] <= x[1])
            gb = g[(g["dte"] >= lo_d) & (g["dte"] <= hi_d)]
            if len(gb) >= 30:
                g, scope = gb, f"{bw}, "
            else:
                scope = "any days left, "
            if len(g) >= 30:
                # days of one expiry share its ending → count EXPIRIES, not days (audit: 293 days
                # were 33 expiries); the 95% range resamples whole expiries
                ins = ((g["ue"] / g["u"] - 1).abs() <= g["strad"] / g["u"]).groupby([g["code"], g["e"]]).mean()
                rng = np.random.default_rng(len(ins))
                bs = ins.to_numpy()[rng.integers(0, len(ins), (300, len(ins)))].mean(1)
                lo_b, hi_b = np.percentile(bs, [2.5, 97.5])
                hist_txt = (f"the expiry close fell inside ±straddle {ins.mean() * 100:.0f} in 100 "
                            f"[{lo_b * 100:.0f}–{hi_b * 100:.0f}] ({scope}{len(ins)} expiries, {len(g)} days, "
                            "4 indices) — a straddle prices about ±0.8 of a standard move (≈58 in 100)")
        row.update(now=now_txt, hist=hist_txt, size=f"±{st_:,.0f} pts to expiry", kind="size", side=0)
    except Exception as exc:                                     # noqa: BLE001
        row.update(now=f"not read: {type(exc).__name__}: {exc}"[:100], hist="—", size="—", kind="few", side=0)
    out.append(row)

    # stances + tracks (same settle as the futures table)
    m1 = (b["hm"] >= FULL_HOUR) & b["pcr60"].notna()
    tr1 = fo.track(list(b.loc[m1, "bar"]), [side_of(v, ln) if k else None
                                            for v, k, ln in zip(b.loc[m1, "pcr60"], window_read(b)[m1.to_numpy()],
                                                                least(NET_BAND * line_scale(code), b.loc[m1, "zoi"]))], t_read) if m1.any() else None
    tr2 = fo.track(list(b["bar"]), [side_of(v, PCR_BAND) if k else None for v, k in zip(b["pcrd"], seen)], t_read)
    tracks = {ROWS[0]: tr1, ROWS[1]: tr2, ROWS[2]: dict(tr2) if tr2 else None}
    # an unread end of the window = unknown now, as on the futures half and in the horizon table (26 Dec 2026)
    raws = {ROWS[0]: side_of(last["pcr60"], nb) if hm >= FULL_HOUR and not closed and window_read(b)[-1] else None,
            ROWS[1]: side_of(last["pcrd"], PCR_BAND), ROWS[2]: side_of(last["pcrd"], PCR_BAND),
            ROWS[3]: lean.pop("raw", None), ROWS[4]: None}
    for r in out:
        tr = tracks.get(r["h"])
        raw = raws.get(r["h"])
        # no complete check since a log gap = no stance yet, not the running check's side
        sd = tr.get("side") if tr and raw is not None else raw
        if r["h"] == ROWS[2] and hm >= BTST_RAW:
            sd = raw
        r["track"] = tr
        r["stance"] = None if sd is None else fo.SIDE_NAME[sd]
        r["backed"] = "" if sd != raw or not sd else (
            "lean" if r["kind"] in ("lean", "early") and r["side"] == sd else
            "against" if r["kind"] in ("lean", "early", "edge") and r["side"] == -sd else "")
        early = r.pop("early", False)
        r["verdict"] = ("📏 Size only — a range, not a side" if r["kind"] == "size" else
                        fo._side_word(r["kind"], r["side"], *UPDN[r["h"]]))
        if early and r["kind"] in ("edge", "lean"):
            r["verdict"] = "⏳ if it closed now: " + r["verdict"]
            r["kind"] = "early"
    return out


def _finish_lean(r: dict) -> dict:
    """The DCM row on its own (no live chain): stance = DCM's word, never backed (no edge)."""
    raw = r.pop("raw", None)
    r.update(track=None, backed="", stance=None if raw is None else fo.SIDE_NAME[raw],
             verdict=("📏 Size only — a range, not a side" if r["kind"] == "size" else
                      fo._side_word(r["kind"], r["side"], *UPDN[ROWS[3]])))
    return r


DTE_BUCKETS = ((0, 1, "1 day left"), (2, 7, "2–7 days left"), (8, 99, "8+ days left"))
ROWS = ("Next 1–2 hours", "Rest of today", "Tonight → tomorrow's open (BTST)", ol.ROW, "To expiry (range)")
UPDN = {ROWS[0]: ("up", "down"), ROWS[1]: ("higher close", "lower close"), ROWS[2]: ("gap up", "gap down"),
        ROWS[3]: ("up over 2 days", "down over 2 days"), ROWS[4]: ("", "")}


def _size_hour(ih, code: str, last) -> str:
    """Usual next-hour / 2-hour move for this index, by ATM IV and last hour's pace together
    (measured: each rank-correlates 0.22–0.23 with the next hour's size, and they add)."""
    if ih is None or not len(ih) or not np.isfinite(last.get("atm_iv", np.nan)) or not np.isfinite(last.get("rv60", np.nan)):
        return "—"
    hh = ih[ih["code"] == code]
    hh = hh if len(hh) >= 500 else ih
    hh = hh.dropna(subset=["atm_iv", "rv60", "n60"])
    if len(hh) < 100:
        return "—"
    piv = np.searchsorted(np.sort(hh["atm_iv"]), hh["atm_iv"]) / len(hh)
    prv = np.searchsorted(np.sort(hh["rv60"]), hh["rv60"]) / len(hh)
    sc = (piv + prv) / 2
    q = np.quantile(sc, [0.2, 0.4, 0.6, 0.8])
    live = (np.searchsorted(np.sort(hh["atm_iv"]), last["atm_iv"]) / len(hh)
            + np.searchsorted(np.sort(hh["rv60"]), last["rv60"]) / len(hh)) / 2
    k = int(np.searchsorted(q, live))
    cut = np.digitize(sc, q)
    a60 = hh.loc[cut == k, "n60"].abs().median()
    a120 = hh.loc[cut == k, "n120"].abs().median()
    return (f"usual move ±{a60 * last['u']:,.0f} pts in 1 h, ±{a120 * last['u']:,.0f} in 2 h "
            f"(ATM IV {last['atm_iv']:.1f} + last hour's pace: fifth {k + 1} of 5)")


# ── page ────────────────────────────────────────────────────────────────────────────────────
ROW_INFO = {
    ROWS[0]: ("reads the last 60 min · 12 × 5-min bars · 3 zones", [
        ("Reads", "the last 60 minutes = 12 five-minute bars of the chosen expiry: ATM (ATM ±1 strike, calls and "
                  "puts), OTM calls (the next 2 above), OTM puts (the next 2 below). Nifty and Fin Nifty: round 100 strikes "
                  "only, Midcap: 50s. Bank Nifty: every 100, OTM = strikes 2–6 away."),
        ("Side", f"puts added minus calls added, as a share of the zones' OI: {NET_BAND * 100:.0f}%+ → LONG, "
                 f"−{NET_BAND * 100:.0f}% → SHORT, else FLAT (Bank Nifty and Midcap {NET_BAND * 40:g}%, Fin Nifty {NET_BAND * 50:g}%: their monthly options "
                 "add less in an hour); contracts closed count the other way. The same rule as Rest of "
                 "today. Until 30 Dec 2026 it used option volatility, which rises on a fall whoever trades, and "
                 "read LONG on falls."),
        ("Words", "OI × the option's own price: OI ↑ price ↑ long build-up · OI ↑ price ↓ short build-up · OI ↓ price ↑ "
                  "short covering · OI ↓ price ↓ long unwinding. They do not set the stance: the option's price "
                  "follows the index, and time decay lowers it when nothing happens."),
        ("When", f"from {FULL_HOUR}; re-read every 5-min bar; a new side counts after 2 bars (10 min)."),
        ("History", "the same side on earlier sessions, checks every 15 min 09:45–14:30 → the index "
                    "over the next 120 min; this page's chain log Jun–Dec 2026, 4 indices pooled."),
        ("Measured", "30 Dec 2026: the next 2 h rose 50 in 100 after LONG, 44 after SHORT, 48 any time — no edge. It "
                     "mostly repeats what the index just did."),
        ("Size", "ATM IV and last hour's pace together → the usual 1 h / 2 h move for this index."),
    ]),
    ROWS[1]: ("reads positions since yesterday's close · 3 zones", [
        ("Reads", "each zone's OI and price vs yesterday's close; "
                  "puts − calls added as a share of the zones' OI."),
        ("Side", f"puts added more by {PCR_BAND * 100:.0f}%+ → LONG (put writers building support), calls added "
                 "more → SHORT (a cap above), else FLAT."),
        ("History", "same tilt at the same 15-min time (09:45–14:30) on earlier sessions → the move to the "
                    "close; 4 indices pooled."),
        ("Measured", "rank corr 0.10 overall but −0.02 in the first half of the log, +0.19 in the second, "
                     "0.05 on live-NSE days alone, 0 on Midcap — unstable, a lean at most."),
    ]),
    ROWS[2]: ("reads positions held into the close", [
        ("Reads", "the same puts − calls additions, at the close (before 15:00 'if it closed now')."),
        ("History", "the 15:20 read on earlier sessions → the NEXT weekday's open vs this session's last "
                    "price (a missing log day is never taken as overnight); ~360 index-sessions, 4 pooled."),
        ("Measured", "48–60 in 100 in every bucket, every range spanning zero — no edge."),
    ]),
    ROWS[3]: ("DCM's options word · last 5 sessions (EOD)", [
        ("Reads", "DCM Index Performance's 'Options say' for this index, the last DCM session before this one: "
                  "contracts whose new positions over 5 sessions help the index up vs push it down; net ≥ +15% "
                  "BULLISH, ≤ −15% BEARISH, between BALANCED, too little traded QUIET. Nifty = its nearest "
                  "weekly; Bank / Fin / Midcap = the whole book (no weekly listed)."),
        ("Measured", "no 1–2 day edge: Bank / Fin / Midcap / Next 50 next 2 days rose 53–56 in 100 for every "
                     "word vs 54 any day (2,187 days, best |t| 0.7); Nifty weekly bullish 58, bearish 51 vs 54 "
                     "(1,175 days), |t| ≤ 1.4 and gone in 2025–26. The word sits with the last 5 days' price "
                     "8 in 10 times — it re-states the recent move."),
        ("Size", "the near ATM IV's 2-session move: held the 2-day close 71 in 100 — use it as the range."),
    ]),
    ROWS[4]: ("reads the ATM straddle of the chosen expiry", [
        ("Reads", "ATM call + put price = the market's price of the move to expiry; ±straddle around the "
                  "index = the range."),
        ("History", "share of EXPIRIES whose closing level fell inside ±straddle (the 15:20 read, 1+ days "
                    "left), with a 95% range that resamples whole expiries: 64 in 100 [53–76] over 38 "
                    "expiries; 1 day left 77, 2–7 days 66, 8+ days 57 — short-dated straddles run rich. "
                    "Rank corr 0.49 with the actual move: size, not direction."),
        ("Price", "the bid/ask mid when the book is tight, else the last trade (Fin Nifty's last trade "
                  "sat >2% off the mid on 14 in 100 readings)."),
    ]),
}


def _expiry_line(L: dict) -> str:
    if not L or not L.get("prim"):
        return L.get("note", "") if L else ""
    s = f"Reading expiry **{dt.date.fromisoformat(L['prim']):%a %d %b}** (DTE {L['dte']})"
    if L.get("note"):
        s += f" · {L['note']}"
    bo = L.get("bo")
    if bo is not None and len(bo) and L.get("other"):
        r = bo.iloc[-1]
        s += (f" · other expiry {dt.date.fromisoformat(L['other']):%d %b}: day's puts − calls "
              + _side_txt(r["pcrd"], PCR_BAND, "puts more", "calls more")
              + (f", last hour {zone_text(r, '60')}" if np.isfinite(r.get("pcr60", np.nan)) else ""))
    return s


_OUT: dict = {}


def rows_for(code: str, day: dt.date, h: dict | None = None, upto: str | None = None) -> tuple:
    """(rows, live read) cached per (index, session, readings per expiry, history frame) — shared
    by this table and the horizon table (horizon_ladder). `upto` = the page's ⏱ timer ('HH:MM'):
    every expiry's log is cut there, like the rest of the page — nothing later leaks in (the
    expiry pick included: on expiry day the next contract's readings are counted up to then)."""
    from . import index_fno as f
    h = h or history()
    rows_by_exp = {e: f.chain_log(code, day, e) for e in f.logged_expiries(code, day)}
    if upto:
        rows_by_exp = {e: r for e, r in ((e, f.rewind(r, upto)) for e, r in rows_by_exp.items()) if r}
    sig = tuple(sorted((e, len(r), (r[-1].get("t") if r else None)) for e, r in rows_by_exp.items()))
    key = (code, day, sig, id(h["hist"]), id(h.get("cal")), ol.stamp(code, day))
    hit = _OUT.get(key)
    if hit is not None and hit[1] is h["hist"] and hit[3] is h.get("cal"):
        return hit[0], hit[2]
    L = live_read(code, day, rows_by_exp, h.get("cal"))
    rows = outlook(code, day, h, L)
    if len(_OUT) > 16:
        _OUT.clear()
    _OUT[key] = (rows, h["hist"], L, h.get("cal"))
    return rows, L


def render(st, code: str, day: dt.date, last_t=None, upto: str | None = None,
           now: dt.datetime | None = None) -> None:
    h = history()
    rows, L = rows_for(code, day, h, upto)
    st.markdown("**Options outlook by horizon** — calls and puts opened or closed now, and what "
                "history did after the same read", help=HELP)
    st.caption(_expiry_line(L))
    pop = getattr(st, "popover", None)
    if pop is not None:
        with pop("ⓘ How each options row is read — zones, window, history"):
            st.markdown("\n\n".join(f"**{n}** — {s}\n" + "\n".join(f"- **{k}:** {v}" for k, v in p)
                                    for n, (s, p) in ROW_INFO.items()))
    cells = []
    for r in rows:
        bg = fo._COL.get(r["kind"], "transparent")
        stc = f"<td style='{fo._TD}'>{fo.stance_html(r)}</td>"
        info = ROW_INFO.get(r["h"], ("", []))
        tip = fo._tip("\n\n".join(f"{k}: {v}" for k, v in info[1]))
        cells.append(
            f"<tr style='background:{bg}'><td style='{fo._TD};cursor:help' title='{tip}'>"
            f"<b>{r['h']}</b> <span style='opacity:.6'>ⓘ</span>"
            f"<div style='font-size:0.72rem;opacity:.7;margin-top:3px'>{info[0]}</div></td>{stc}"
            f"<td style='{fo._TD}'>{r['now']}</td><td style='{fo._TD}'>{r['hist']}</td>"
            f"<td style='{fo._TD}'>{r['size']}</td><td style='{fo._TD}'><b>{r['verdict']}</b></td></tr>")
    st.markdown(
        "<div style='width:100%;overflow-x:auto'>"
        f"<table style='width:100%;min-width:{fo.TABLE_MIN_PX}px;table-layout:fixed;font-size:0.84rem;"
        "line-height:1.35;border-collapse:collapse'>"
        "<colgroup>" + "".join(f"<col style='width:{w}%'>" for w in fo.COL_W) + "</colgroup>"
        "<tr>" + "".join(f"<th style='background:{c};color:#fff;font-weight:700;text-align:left;"
                         f"padding:7px 8px;border:1px solid #0e1117;white-space:nowrap;overflow:hidden;"
                         f"text-overflow:ellipsis;cursor:help' title='{fo._tip(fo.COL_TIP.get(hh, hh))}'>{hh}</th>"
                         for hh, c in fo.HEADERS) + "</tr>"
        + "".join(cells) + "</table></div>", unsafe_allow_html=True)
    fn = fo.feed_note(last_t, day, now)
    if fn:
        st.caption(fn.replace("futures", "options"))
    if h.get("busy"):
        st.caption("⏳ building options history in the background (first time ~2 min) — rows fill in on the next refresh")
    elif h.get("err"):
        st.caption(f"⚠ {h['err']}")


HELP = (
    "**The side = puts added minus calls added** (more puts = LONG, more calls = SHORT), in every row that reads the "
    "live chain. It treats new contracts as written ones; nobody publishes who traded, and every contract has a "
    "buyer and a writer. The words beside it are the standard four, OI × the option's own price. Until 30 Dec 2026 "
    "the 1–2 hour row used option volatility instead and read LONG on falls.\n\n"
    "**Which expiry.** The nearest (Nifty's weekly; Bank / Fin / Midcap are monthly only). On its "
    "expiry day the next expiry is read — the expiring one's OI empties as positions close and expire. "
    "The day before expiry the next one is shown alongside.\n\n"
    "**Audit 21 Dec 2026 (fixed before trusting any row):** this page's model IV DRIFTS up through the "
    "afternoon; "
    "NSE's spot-priced IV is never mixed in; prices are the bid/ask mid when tight; thin logged "
    "sessions are left out; a missing log day is never taken as an overnight gap; the straddle record "
    "counts expiries, not days. 336 of the 432 history sessions are imported Fyers chains, 96 live "
    "NSE (24 dates): the 1–2 h and rest-of-day nulls held on the live days alone; too few live days "
    "to test tonight's gap separately.\n\n"
    "**Measured (this page's chain log, 4 indices):** options positions do "
    "not call the next 1–2 hours (44–50 in 100, 30 Dec 2026), nor tonight's gap (53–59 in 100). "
    "The day's put − call additions vs the rest of the day: rank corr 0.10 but unstable between "
    "halves — a lean at most. What options DO tell: the SIZE — ATM IV with last hour's pace sizes the "
    "next hour; the straddle held the expiry close 64 in 100 [53–76] over 38 expiries. Stances are descriptions; nothing here "
    "is called an edge on under 200 sessions.")
