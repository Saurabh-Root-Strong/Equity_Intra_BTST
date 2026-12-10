"""
indicators.py — intraday indicators + price-action character. PURE functions
(no IO), computed from an intraday OHLCV candle frame. Offline-testable.

These are the LIVE-computable half of the footprint. Fyers streams price + volume,
so VWAP / RSI / clr-so-far / body-wick / volume-surge / relative-strength are all
available intraday. Delivery% is NOT (NSE publishes it post-close) — so the live
board shows a name FORMING the footprint; delivery confirms it after the bell.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vwap(candles: pd.DataFrame) -> float:
    """Session VWAP from intraday candles (typical price × volume, cumulative). Candles that
    carry the exchange's traded 'value' (NSE-fed bars, eqbtst/nse_tape.py) use value / volume —
    NSE's own session VWAP — instead of the typical-price estimate."""
    if "value" in candles.columns:
        v, val = candles["volume"].to_numpy(float), candles["value"].to_numpy(float)
        if v.sum() > 0 and val.sum() > 0:
            return float(val.sum() / v.sum())
    tp = (candles["high"] + candles["low"] + candles["close"]) / 3.0
    v = candles["volume"].to_numpy(float)
    if v.sum() <= 0:
        return float(candles["close"].iloc[-1])
    return float((tp.to_numpy(float) * v).sum() / v.sum())


def rsi(closes, period: int = 14) -> float:
    """Wilder RSI of a close series. Returns 50 on insufficient data."""
    c = np.asarray(closes, float)
    if len(c) <= period:
        return 50.0
    d = np.diff(c)
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    ag, al = up[:period].mean(), dn[:period].mean()
    for i in range(period, len(d)):                       # Wilder smoothing
        ag = (ag * (period - 1) + up[i]) / period
        al = (al * (period - 1) + dn[i]) / period
    if al == 0:
        # A SERIES THAT NEVER FELL IS RSI 100 — BUT A SERIES THAT NEVER MOVED IS NOT.
        # With zero average loss AND zero average gain the ratio is 0/0, and returning 100
        # called a frozen tape "maximally overbought": rsi_state then read tone='strong', so a
        # name that had not ticked in 14 bars displayed the strongest momentum on the board.
        # No gain and no loss is the definition of neutral.
        return 100.0 if ag > 0 else 50.0
    return float(100.0 - 100.0 / (1.0 + ag / al))


def rsi_state(closes) -> dict:
    """'Proactive' RSI read: fast (7) + standard (14) + slope of the fast line.
    Fast RSI turns before the slow one; the slope flags momentum rolling over
    EARLY — the point of a proactive read vs a lagging 14-only cross."""
    c = np.asarray(closes, float)
    fast, slow = rsi(c, 7), rsi(c, 14)
    slope = fast - rsi(c[:-1], 7) if len(c) > 8 else 0.0
    if fast >= 60 and slope >= 0:
        tone = "strong"
    elif fast <= 40 and slope <= 0:
        tone = "weak"
    elif slope < -3:
        tone = "rolling-over"
    else:
        tone = "neutral"
    return {"rsi7": round(fast, 1), "rsi14": round(slow, 1),
            "slope": round(slope, 1), "tone": tone}


def price_action(o: float, h: float, l: float, c: float) -> dict:
    """Candle anatomy + a small, honest character label (not a 60-pattern zoo)."""
    rng = h - l
    if rng <= 0:
        return {"clr": 0.5, "body": 0.0, "upper_wick": 0.0, "lower_wick": 0.0,
                "character": "flat"}
    body = (c - o) / rng
    upper = (h - max(o, c)) / rng
    lower = (min(o, c) - l) / rng
    clr = (c - l) / rng
    bull = c >= o
    if abs(body) >= 0.7:
        ch = "marubozu_bull" if bull else "marubozu_bear"
    elif lower >= 0.5 and upper <= 0.2:
        ch = "hammer"                 # long lower wick, tiny upper -> demand rejected lows
    elif upper >= 0.5 and lower <= 0.2:
        ch = "shooting_star"          # long upper wick, tiny lower -> supply capped highs
    elif abs(body) <= 0.15:
        ch = "doji"
    elif clr >= 0.66:
        ch = "strong_close"
    elif clr <= 0.33:
        ch = "weak_close"
    else:
        ch = "mid"
    return {"clr": round(clr, 3), "body": round(body, 3),
            "upper_wick": round(upper, 3), "lower_wick": round(lower, 3),
            "character": ch}


def volume_surge(candles: pd.DataFrame, ref_avg_day_vol: float | None = None) -> float:
    """RAW ratio of cumulative session volume so far vs a reference average daily
    volume (from the EOD archive). NOTE: this is TIME-BIASED intraday — at 10am only
    ~22% of a day's volume has traded, so a genuine 2x-volume day reads ~0.44 here.
    Correct at the CLOSE (what the 8yr backtest used); use volume_pace() intraday."""
    vol = float(candles["volume"].sum())
    if not ref_avg_day_vol or ref_avg_day_vol <= 0:
        return float("nan")
    return vol / ref_avg_day_vol


def day_fraction(now_hhmm: str | None = None) -> float:
    """Median fraction of a day's volume completed by `now` (config.VOL_PROFILE).
    Before the open -> the first bucket; after 15:25 -> 1.0. Interpolates by taking
    the latest bucket at or before `now`."""
    from . import config
    import datetime as _dt
    prof = config.VOL_PROFILE
    if now_hhmm is None:
        now_hhmm = _dt.datetime.now().strftime("%H:%M")
    keys = sorted(prof)
    if now_hhmm < keys[0]:
        return prof[keys[0]]
    if now_hhmm >= keys[-1]:
        return 1.0
    lo = keys[0]
    for k in keys:                      # latest bucket at or before now
        if k <= now_hhmm:
            lo = k
        else:
            break
    return prof[lo]


def volume_pace(candles: pd.DataFrame, ref_avg_day_vol: float | None = None,
                now_hhmm: str | None = None) -> float:
    """TIME-NORMALISED volume surge — 'is this name ON PACE for an N× volume day?'

    raw = cum_session_vol / median_daily_vol is mechanically small in the morning
    (only ~4% of the day has traded at 09:15), so the same 2.0 gate means a 2x day at
    the close but a ~7x-pace outlier at 10am. Dividing by the elapsed volume fraction
    makes the number mean the SAME THING at any hour: a true 2x-volume day reads 2.0
    all day. At/after 15:25 the fraction is 1.0, so this EQUALS the raw ratio — the
    validated close decision (and the 8yr backtest) is mathematically untouched."""
    raw = volume_surge(candles, ref_avg_day_vol)
    if raw != raw:                                   # NaN -> unknown, stays unknown
        return float("nan")
    frac = day_fraction(now_hhmm)
    return raw / frac if frac > 0 else float("nan")


def atr(candles: pd.DataFrame, period: int = 14) -> float:
    """Average True Range over the candle frame (any timeframe). Wilder mean of
    TR = max(h-l, |h-prev_close|, |l-prev_close|). Returns high-low mean if short."""
    h = candles["high"].to_numpy(float)
    l = candles["low"].to_numpy(float)
    c = candles["close"].to_numpy(float)
    if len(c) < 2:
        return float(h[-1] - l[-1]) if len(c) else 0.0
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    n = min(period, len(tr))
    return float(pd.Series(tr).rolling(n).mean().iloc[-1])


def levels(ltp: float, atr_val: float, day_low: float | None = None,
           day_high: float | None = None, direction: str = "long") -> dict:
    """RISK GEOMETRY for a long — NOT a price forecast. Entry at market (LTP) with a
    better-fill limit near the day's structure; stop = 1 ATR (or below day low, the
    tighter/structural one); targets at 1 and 2 ATR. R:R quoted vs the stop. The
    validated alpha is the overnight drift; these levels are for trade management,
    so a thin edge is not given back through sloppy exits."""
    if atr_val <= 0 or ltp <= 0:
        return {}
    stop_atr = ltp - 1.0 * atr_val
    # structural stop if tighter, but only if the day-low is genuinely below entry
    # (a name that closed AT its low would give stop == entry = zero risk)
    stop = max(stop_atr, day_low) if (day_low and day_low < ltp) else stop_atr
    risk = ltp - stop
    t1, t2 = ltp + 1.0 * atr_val, ltp + 2.0 * atr_val
    return {
        "entry": round(ltp, 2),
        "limit_buy": round(day_low, 2) if day_low else round(ltp - 0.3 * atr_val, 2),
        "stop": round(stop, 2),
        "t1": round(t1, 2), "t2": round(t2, 2),
        "risk%": round(100 * risk / ltp, 2),
        "rr1": round((t1 - ltp) / risk, 2) if risk > 0 else None,
        "atr%": round(100 * atr_val / ltp, 2),
    }


_CORP_ACTION_GAP = 0.25        # |overnight move| above which a gap is a corporate action


def adjust_corporate_actions(candles: pd.DataFrame,
                             thresh: float = _CORP_ACTION_GAP) -> pd.DataFrame:
    """BACK-ADJUST prices across splits / bonuses / demergers. Cash equity only — indices
    never do this, which is why the logic this was modelled on had no need for it.

    The EOD archive is UNADJUSTED: KOTAKBANK prints 2132.6 then 421.0 across its 1:5, and
    BAJFINANCE 9331 -> 938 across its 1:10. Measured: 26 of 268 names in the universe carry
    such a discontinuity, and 4 of the 5 with one inside the structure window were being
    labelled a FAKE TREND_DOWN — TATAMOTORS read TREND_DOWN on a 1D frame whose entire
    'decline' was a 40% demerger (post-event bars alone read RANGE). Any support/resistance
    built on those bars inherits the same fiction, with walls at pre-split prices.

    Back-adjustment (multiply every PRIOR bar by the close ratio) rather than truncation, so
    the 20-bar window keeps its history instead of going 'n/a' for months after an event.

    WHY 25%, AND WHAT IT CANNOT DO (corrected after an archive audit). The old justification
    here was FALSE: it claimed F&O stocks have daily price bands that cap real moves below 25%.
    They do not — stocks in the F&O segment have NO circuit limits, so a >25% single-day move
    is entirely possible. Measured over 2018-2026, the F&O universe has 211 such moves. Most
    are splits/bonuses (1:2 = -50%, 1:5 = -80%, 1:10 = -90%) and demergers, which MUST be
    back-adjusted — the earlier TATAMOTORS fix (a 40% demerger read as a fake TREND_DOWN) is
    exactly this case. But ~50 are genuine NEWS crashes (PAYTM -41% on the RBI action, IDEA
    -37% on AGR dues), which must NOT be adjusted — their pre-crash prices are real levels the
    stock fell away from.

    THE HARD TRUTH: from OHLCV alone a demerger and a news crash are INDISTINGUISHABLE. Both
    are permanent rebasings; demerger ratios are arbitrary (set by the spun-off entity's
    value), so they do NOT land on clean split fractions either, and "same-day price movement"
    smears every ratio off its nominal value. No price-only rule separates them.

    So this is a deliberate LESSER-EVIL choice, not a safe one: ADJUST. An unadjusted demerger
    corrupts BOTH the structure label AND every level; a wrongly-adjusted news crash corrupts
    only the absolute price of levels OLDER than the event (the recent structure label is
    unaffected), and only while that event sits inside the lookback window. Demergers are also
    more common here than >25% single-day news crashes. The residual risk is real but rare and
    self-clearing: once the event scrolls out of SR_LOOKBACK bars, the levels are clean again.
    (Widening SR_LOOKBACK 40->60 slightly lengthens that exposure window — a known trade for
    catching older, still-respected levels.)"""
    if candles is None or len(candles) < 3 or "close" not in candles.columns:
        return candles
    c = candles["close"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = c[1:] / c[:-1]
    idx = np.where(np.isfinite(ratio) & (np.abs(ratio - 1.0) > thresh))[0]
    if not len(idx):
        return candles
    out = candles.copy()
    cols = [x for x in ("open", "high", "low", "close") if x in out.columns]
    arr = {x: out[x].to_numpy(float).copy() for x in cols}
    for i in idx:                       # i = last bar BEFORE the event; ratio applies onward
        f = float(ratio[i])
        if not np.isfinite(f) or f <= 0:
            continue
        for x in cols:
            arr[x][:i + 1] *= f         # scale all prior bars onto the post-event scale
    for x in cols:
        out[x] = arr[x]
    return out


def structure(candles: pd.DataFrame, lookback: int | None = None) -> str:
    """Structure LABEL only — thin wrapper over struct_full (see it for the rules)."""
    return struct_full(candles, lookback)["struct"]


def _range_bound(vals: np.ndarray, atr_val: float, upper: bool) -> float:
    """The range top (upper=True) or bottom the breakout test should clear — IGNORING a single
    lone outlier bar. A high poking > STRUCT_SPIKE_ATR × ATR above every OTHER bar in the window
    is a wick / fat-finger / gap aberration, not the consolidation range; the raw max let it
    suppress genuine breakouts for the whole lookback. Returns the RAW extreme whenever there is
    no such lone outlier, so normal ranges — and real highs confirmed by a nearby second bar —
    are untouched. Symmetric for the low. See struct_full for the measured incidence."""
    from . import config
    v = np.asarray(vals, float)
    # NaN-SAFE, AND IT IS NOT COSMETIC. np.sort puts NaN at the END of the array, so a single
    # missing bar made s[-1] NaN; the spike test (NaN - s[-2] > gap) is False, so NaN was
    # returned as the range top. Every later comparison against it is False, which SILENTLY
    # disables the breakout test — the name simply reads RANGE forever, with no error and no
    # 'n/a' to signal that one candle poisoned it. Drop non-finite values instead.
    v = v[np.isfinite(v)]
    if len(v) < 3 or not atr_val or atr_val <= 0:
        return float(v.max() if upper else v.min()) if len(v) else float("nan")
    s = np.sort(v)
    gap = config.STRUCT_SPIKE_ATR * atr_val
    if upper:
        return float(s[-2] if (s[-1] - s[-2]) > gap else s[-1])   # drop a lone top spike
    return float(s[1] if (s[1] - s[0]) > gap else s[0])           # drop a lone bottom spike


def struct_full(candles: pd.DataFrame, lookback: int | None = None,
                forming: bool = False) -> dict:
    """Structure label PLUS the context a multi-timeframe synthesis needs: the window's
    range hi/lo (the BOX price lives in), Kaufman ER, coil ratio, bar count, last close.

    The box is the point. A label alone cannot tell you whether a lower-TF breakout is real
    — that depends on WHERE inside the higher-TF box price sits (edge = possible resolution,
    middle = statistically a false break). See mtf.synthesize.

    Market structure on this timeframe (CONTEXT, not a signal — intraday structure has
    no validated edge). MAGNITUDE-gated, ATR-normalised: the label is defined by the SIZE
    of the move, not just topology, so a marginal new high is NOT called a breakout.

    `forming=True` says the LAST bar has not closed yet (a live intraday frame). Only the
    COIL test changes: it then reads closed bars only, because a span comparison against a
    part-printed bar manufactures squeezes. Breakout/trend still see the live bar.

      BREAKOUT_UP/DOWN  last close clears the prior 19-bar range by >= STRUCT_BREAKOUT_ATR x
                        ATR (a real break, not a poke). On daily ATR that is ~1-1.5% beyond
                        the range; the ATR unit auto-scales the same rule to 15m..1W.
      TREND_UP/DOWN     efficient travel (Kaufman ER >= STRUCT_TREND_ER) AND the window's net
                        move covers >= STRUCT_TREND_ATR x ATR (a REAL directional move, not
                        micro-drift that happens to be efficient).
      CONSOLIDATION     range TIGHTENING — recent 3-bar range < STRUCT_COIL x the prior range.
      RANGE             oscillating sideways: no efficient direction, no break, not tightening.
    """
    from . import config
    lb = lookback if lookback is not None else config.STRUCT_LOOKBACK
    if candles is None or "close" not in getattr(candles, "columns", []):
        return {"struct": "n/a", "n": 0}
    c = candles["close"].to_numpy(float)
    if len(c) < 5:
        return {"struct": "n/a", "n": int(len(c))}
    seg = c[-lb:]
    net = seg[-1] - seg[0]
    denom = np.abs(np.diff(seg)).sum()
    er = abs(net) / denom if denom > 0 else 0.0            # Kaufman efficiency ratio
    hi = candles["high"].to_numpy(float)[-lb:]
    lo = candles["low"].to_numpy(float)[-lb:]
    last = seg[-1]
    # ATR = the frame's OWN volatility unit, so the % gates auto-scale across timeframes.
    a = atr(candles, min(14, len(candles)))
    if not a or a <= 0:                                    # flat/degenerate → fall back to span
        a = (hi.max() - lo.min()) / lb if lb else 0.0
    margin = config.STRUCT_BREAKOUT_ATR * a
    # THE RANGE, NOT THE ABERRATION. prior_hi/lo used the RAW max/min, so a single stale spike
    # (an old wick, a fat-finger, a gap bar) poisoned the breakout test for the whole 20-bar
    # window: a genuine break of the real range read RANGE because the close could not clear the
    # lone spike sitting above it. Measured on the archive, this suppressed MORE breakouts than
    # the raw rule fired (2.5% of bars up, 2.3% down, vs 4.0% that fired). It was also inconsistent
    # -- band_pct already trims the extreme for exactly this reason. _range_bound drops a bar only
    # if it pokes > STRUCT_SPIKE_ATR beyond every OTHER bar (a true lone outlier); a normal range,
    # or a real high confirmed by a second bar near it, is returned unchanged (measured +6% of
    # breakouts at 2 ATR, all of them stale-spike cases). The spike is not lost -- it still shows
    # as a resistance/support WALL in sr_levels; structure just stops pretending it is the range.
    prior_hi = _range_bound(hi[:-1], a, upper=True) if len(hi) > 1 else last
    prior_lo = _range_bound(lo[:-1], a, upper=False) if len(hi) > 1 else last
    coil = None
    # A COIL IS A COMPLETED OBSERVATION. "The range is contracting" cannot be said from a bar
    # that is five minutes old, and the coil test is precisely a span comparison — so a
    # part-printed newest bar makes the latest 3-bar span mechanically narrow and manufactures
    # a squeeze. Measured by replaying a session at wall-clock checkpoints, 4h frame, 60 names:
    #
    #     clock    coil fires INCL forming bar    EXCL forming bar
    #     12:20            7%                          17%
    #     13:20           30%   <- the 13:15 bar         7%
    #     13:35           28%      opens with ONE        7%
    #     15:20           20%      candle in it          7%
    #
    # A 4x spike the moment a coarse bar opens, decaying as it fills. Fourth instance of one
    # defect family in this codebase — after the original coil detector, the partial weekly
    # bar and the trailing session stub — all of them a window comparison where one side holds
    # fewer bars. The BREAKOUT and TREND tests deliberately keep the forming bar: detecting a
    # break as it happens is the point of a live board, and those tests compare a CLOSE to a
    # prior range rather than one span to another, so a young bar does not bias them.
    _h, _l = (hi[:-1], lo[:-1]) if (forming and len(hi) > 8) else (hi, lo)
    if len(_h) >= 8:
        _sp = np.array([_h[i:i + 3].max() - _l[i:i + 3].min() for i in range(len(_h) - 2)])
        _typ = float(np.median(_sp[:-1]))
        coil = round(float(_sp[-1]) / _typ, 2) if _typ > 0 else None
    ctx = {"hi": float(hi.max()), "lo": float(lo.min()), "er": round(float(er), 2),
           "coil": coil, "n": int(len(c)), "last": float(last), "atr": float(a)}

    def _r(s):
        return {"struct": s, **ctx}

    # BREAKOUT — only if the close clears the range by a MEANINGFUL margin (not a 0.1% poke)
    if last > prior_hi + margin:
        return _r("BREAKOUT_UP")
    if last < prior_lo - margin:
        return _r("BREAKOUT_DOWN")
    # TREND — efficient AND a real distance covered
    if er >= config.STRUCT_TREND_ER and abs(net) >= config.STRUCT_TREND_ATR * a:
        return _r("TREND_UP" if net > 0 else "TREND_DOWN")
    # COIL — the recent range is TIGHT vs its OWN typical range. Apples-to-apples: the latest
    # 3-bar span against the MEDIAN 3-bar span (same window length). The old test compared 3
    # bars to the other 17 — mechanically biased, since fewer bars always span less, so it fired
    # on ~70% of random walks (labelled normal chop as "coiling"). This measures a REAL
    # volatility contraction: the recent squeeze is < STRUCT_COIL x what this name usually does.
    if coil is not None and coil < config.STRUCT_COIL:
        return _r("CONSOLIDATION")
    return _r("RANGE")


def pivots(h, l, w: int = 2):
    """Swing highs / lows — a bar whose high (low) is the extreme of its +/-w neighbours.

    The +/-w requirement is also what makes this SAFE ON A FORMING BAR: the last w bars can
    never qualify, so a level cannot be invented from a candle that is still printing."""
    h = np.asarray(h, float)
    l = np.asarray(l, float)
    his, los = [], []
    for i in range(w, len(h) - w):
        wh, wl = h[i - w:i + w + 1], l[i - w:i + w + 1]
        # A SWING REQUIRES THE PRICE TO HAVE MOVED. On a window with zero range — a halted or
        # circuit-frozen name, or a thin intraday stretch where the broker repeats the last
        # price — the >= and <= tests BOTH pass on every bar, so each bar is logged as a swing
        # high AND a swing low at the same price. walls() then clusters them into one level
        # whose touch count is ~2x the bar count: a dead-flat 40-bar window produced a single
        # level "defended 72 times", the strongest wall the board can display, from a name
        # that never traded. Touch count is the whole value of the feature, so it must not be
        # manufacturable by inactivity. (Measured on 140 real names: this changes nothing —
        # 0.5% of pivots are adjacent and no level crosses the x2/x3 lines because of them.)
        if not (np.isfinite(wh).any() and np.isfinite(wl).any()) or wh.max() <= wl.min():
            continue
        if h[i] >= wh.max() - 1e-9:
            his.append(float(h[i]))
        if l[i] <= wl.min() + 1e-9:
            los.append(float(l[i]))
    return his, los


def walls(h, l, tol: float, w: int = 2) -> list[tuple[float, int]]:
    """TOUCH-COUNTED dynamic support/resistance: cluster swing pivots that sit within `tol`
    of each other, and carry HOW MANY times price turned there.

    A 3-touch cluster is a level the market rejected three separate times; a 1-touch cluster
    is just a pivot. That count is the whole point — it is the difference between a line
    drawn on a chart and a level someone is actually defending.

    `tol` MUST be volatility-scaled by the caller (a fraction of ATR), never a fixed rupee
    amount: 2 rupees is a wide zone on a 90-rupee name and noise on a 9,000-rupee one.

    Returns [(level, touches)] sorted by price. Levels are the touch-weighted mean of their
    cluster, so a level drifts toward where price actually turned most often.

    DELIBERATELY GLOBAL, NOT SPLIT PER SIDE OF PRICE (unlike live._live_levels). The live path
    clusters each side of price separately because it uses SINGLE-LINKAGE on the running EDGE,
    which chained a distant wall across price (the MPHASIS bug: a x4 resistance absorbed into a
    support 24pts below). This function uses the touch-weighted MEAN instead: a member only
    merges if within tol of the cluster's CENTRE, which lags and breaks the chain, so it does
    not drift the same way. MEASURED before trusting that (536 archive 1D/1W frames): 0 straddling
    clusters spanned >1.5 ATR across price; all 122 were <=1.22 ATR — i.e. price sitting ON one
    level, whose pivots fall slightly both sides. Splitting here would have broken 116 real
    price-on-level singles into weaker halves to fix ZERO actual chains. Leave it global."""
    return [(x, t) for x, t, _, _ in walls_ext(h, l, tol, w=w)]


def walls_ext(h, l, tol: float, w: int = 2) -> list[tuple[float, int, float, float]]:
    """`walls()` plus each cluster's LOW and HIGH member — (level, touches, lo, hi).

    The extra two numbers exist because a cluster is quoted at its touch-weighted MEAN, and a
    mean is the wrong number when PRICE IS INSIDE THE CLUSTER: the mean can land on the far
    side of price, so a ceiling above a long renders as a floor below it (measured: 12.5% of
    names on the weekly frame, 9.8% on the monthly). A caller that knows the trade's direction
    can quote the EDGE facing the trade instead. Nothing else changes -- the level list, the
    touch counts and the merge order are byte-identical to before."""
    his, los = pivots(h, l, w=w)
    lv: list[list] = []
    for x in sorted(his + los):
        for c in lv:
            if abs(x - c[0]) <= tol:
                c[0] = (c[0] * c[1] + x) / (c[1] + 1)     # running touch-weighted mean
                c[1] += 1
                c[2] = min(c[2], x)
                c[3] = max(c[3], x)
                break
        else:
            lv.append([x, 1, x, x])
    return [(round(x, 2), int(t), round(lo, 2), round(hi, 2)) for x, t, lo, hi in lv]


def walls_kind(h, l, tol: float, w: int = 2) -> list[tuple[float, int, int, int]]:
    """`walls()` plus WHAT BUILT each cluster — (level, touches, n_lows, n_highs).

    WHY THIS EXISTS. walls()/walls_ext() merge `sorted(his + los)`, so a level carries no
    memory of whether price turned UP there (swing LOWS = a demand shelf) or DOWN there
    (swing HIGHS = a supply ceiling). Everything downstream then classifies a level purely by
    POSITION -- below price is called "support", above is called "resistance". Those are not
    the same statement, and the gap is not small. Measured over 8,566 causal daily
    observations, the nearest "support" underfoot on this universe was built from:

        pure swing-LOW  (a real demand shelf)       21.4%
        pure swing-HIGH (an old ceiling, flipped)   25.3%
        mixed                                       53.3%
        -> LOW-dominant 43.7%   HIGH-dominant 46.1%   tied 10.2%

    So NEARLY HALF the levels the board calls "support" are built more from swing highs than
    swing lows: old ceilings price has broken above, not floors it has bounced off. Both are
    legitimate chart objects -- a broken ceiling acting as a floor is textbook polarity
    reversal -- but they are DIFFERENT objects, and a screen that says "support" while serving
    a coin flip between them is not describing what the user asked to see.

    NO EDGE CLAIM. Head to head over the same window the two are indistinguishable forward
    (20-day difference -0.002pp, t=-0.00; nothing at any horizon clears |t|=1.2). This is a
    DISPLAY-FIDELITY function, exactly like the SR_DAILY_LOOKBACK widening -- it makes the
    label mean what it says, it does not make the level predictive. Ranking or sorting on the
    kind would be inventing an edge the measurement denies.

    Clustering is byte-identical to walls_ext (same tolerance, same running touch-weighted
    mean, same merge order); only the bookkeeping is added.
    """
    his, los = pivots(h, l, w=w)
    return walls_kind_from(his, los, tol)


def pivot_flags(h, l, w: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """pivots() as boolean flags over the WHOLE series, computed once.

    A pivot at bar k depends only on bars k-w..k+w, so for any window [lo, hi) the pivots()
    of that window are exactly the flagged bars with lo+w <= k < hi-w, in order. A simulator
    that asks for the levels at every bar can therefore slice flags instead of re-running the
    O(window) Python loop per bar. Same NaN and zero-range rules as pivots(); tested equal."""
    h = np.asarray(h, float)
    l = np.asarray(l, float)
    n = len(h)
    fh, fl = np.zeros(n, bool), np.zeros(n, bool)
    if n < 2 * w + 1:
        return fh, fl
    from numpy.lib.stride_tricks import sliding_window_view as _sw
    wh, wl = _sw(h, 2 * w + 1), _sw(l, 2 * w + 1)
    with np.errstate(invalid="ignore"):
        mx, mn = wh.max(axis=1), wl.min(axis=1)
        # A NaN in the window makes max/min NaN, and every comparison against NaN is False --
        # exactly as in pivots(), so no extra NaN rule is needed (or wanted).
        ok = np.isfinite(wh).any(axis=1) & np.isfinite(wl).any(axis=1) & ~(mx <= mn)
        core = slice(w, n - w)
        fh[core] = ok & (h[core] >= mx - 1e-9)
        fl[core] = ok & (l[core] <= mn + 1e-9)
    return fh, fl


def walls_kind_from(his, los, tol: float) -> list[tuple[float, int, int, int]]:
    """walls_kind's clustering on pivot lists the caller already has."""
    pts = [(x, 0) for x in los] + [(x, 1) for x in his]      # 0 = swing low, 1 = swing high
    lv: list[list] = []
    for x, k in sorted(pts, key=lambda z: z[0]):
        for c in lv:
            if abs(x - c[0]) <= tol:
                c[0] = (c[0] * c[1] + x) / (c[1] + 1)
                c[1] += 1
                c[2 + k] += 1
                break
        else:
            lv.append([x, 1, 1 - k, k])
    return [(round(x, 2), int(t), int(nl), int(nh)) for x, t, nl, nh in lv]


def level_kind(n_lo: int, n_hi: int, role: str) -> str:
    """Is this level doing the job the pivots that BUILT it were doing?

    role = "SUP" (the level is under price, expected to hold it up) or "RES" (over price).
      SHELF  the dominant pivots match the role -- lows under price, highs over it. The
             textbook object: price came to this line and turned the way it is now expected
             to turn again.
      FLIP   the dominant pivots are the OPPOSITE kind -- an old ceiling now acting as a
             floor (or an old floor now capping). Real, classic, and a different trade.
      MIXED  neither kind dominates; the cluster has been both.
    """
    if n_lo == n_hi:
        return "MIXED"
    dominant_low = n_lo > n_hi
    return "SHELF" if dominant_low == (role == "SUP") else "FLIP"


def zone_visits(candles: pd.DataFrame, level: float, atr_val: float,
                tol_atr: float | None = None) -> dict:
    """How much ACTIVITY a level's zone actually saw — the chartist's sense of "strength".

    Touch count answers "how many 5-bar swing extremes formed here". That is not what the eye
    counts. Price can return to a shelf four times and pivot there twice, because a revisit
    inside a choppy range never becomes a fractal extreme. Measured on BHEL's 371 zone: 4
    separate visits, 10 bars traded into it, but only 2 pivots — so the board said x2 while the
    chart plainly showed a level being used repeatedly.

    Returns:
      visits    separate approaches (runs of consecutive bars intersecting the zone)
      bars      bars whose HIGH-LOW range intersected the zone at all
      closes    bars that CLOSED inside it (commitment, not just a wick through)
      time_pct  bars as a share of the window — how much of its life price spent here

    This is DESCRIPTIVE, exactly like the touch count beside it. Measured over 8 years, neither
    frequency NOR reaction size ranks levels by what they subsequently pay (see the level
    studies in memory): more touches came out mildly ANTI-predictive. So read this as "how real
    is this shelf on the chart", never as "how likely is it to hold".
    """
    from . import config
    if candles is None or len(candles) < 3 or not atr_val or atr_val <= 0:
        return {"visits": 0, "bars": 0, "closes": 0, "time_pct": 0.0}
    tol = (config.SR_TOL_ATR if tol_atr is None else tol_atr) * float(atr_val)
    lo, hi = float(level) - tol, float(level) + tol
    h = candles["high"].to_numpy(float)
    l = candles["low"].to_numpy(float)
    c = candles["close"].to_numpy(float)
    inz = (l <= hi) & (h >= lo)                    # the bar's range overlapped the zone
    visits = int(np.sum(inz & ~np.concatenate(([False], inz[:-1]))))   # count run STARTS
    return {"visits": visits, "bars": int(inz.sum()),
            "closes": int(((c >= lo) & (c <= hi)).sum()),
            "time_pct": round(100.0 * inz.mean(), 1)}


def sr_levels(candles: pd.DataFrame, spot: float | None = None,
              lookback: int | None = None, tol_atr: float | None = None,
              min_dist_atr: float = 0.25, forming: bool = False) -> dict:
    """Nearest touch-counted support and resistance around `spot`, plus headroom.

    Deliberately reports the nearest wall on EACH side separately from the nearest
    MULTI-TOUCH wall: a 1-touch pivot 0.1 ATR overhead is noise, a 3-touch wall in the same
    place is the reason your target will not fill.

      support / resistance      nearest cluster each side, beyond min_dist_atr (micro-swings
                                hugging price are not levels)
      sup_touches / res_touches rejection count = strength
      head_up / head_dn         distance to the nearest >=2-touch wall each way, in ATR

    Returns {} when there are too few bars to have structure at all."""
    from . import config
    if lookback is None:
        lookback = config.SR_LOOKBACK
    if tol_atr is None:
        tol_atr = config.SR_TOL_ATR
    if candles is None or len(candles) < 12:
        return {}
    cd = adjust_corporate_actions(candles)               # phantom walls at pre-split prices
    h = cd["high"].to_numpy(float)
    l = cd["low"].to_numpy(float)
    c = cd["close"].to_numpy(float)
    px = float(spot) if spot else float(c[-1])
    if px <= 0:
        return {}
    a = atr(cd, min(14, len(cd)))
    if not a or a <= 0:
        a = float(np.mean(h[-14:] - l[-14:])) if len(h) >= 14 else float(np.mean(h - l))
    if not a or a <= 0:
        return {}
    hh, ll = h[-lookback:], l[-lookback:]
    lv_ext = walls_ext(hh, ll, tol_atr * a)
    # SAME clustering, plus what BUILT each level (swing lows vs swing highs) -- so a
    # caller can tell a demand shelf from a flipped ceiling instead of guessing from
    # position alone. See walls_kind for why that distinction is load-bearing.
    lv_kind = walls_kind(hh, ll, tol_atr * a)
    lv = [(x, t) for x, t, _, _ in lv_ext]
    if not lv:
        return {}
    # THE PIVOT BLIND ZONE. pivots() needs +/-2 neighbours, so the LAST TWO BARS of this window
    # can never be classified as a level, however extreme they are. That is correct for anti-
    # repaint reasons, but it means "price is testing the high RIGHT NOW" is structurally
    # unsayable -- and on a coarse frame the blind zone is enormous: two bars is two WEEKS on
    # 1W and two MONTHS on 1M. Measured, it is the single largest source of a big-wall reading
    # "clear" with a level plainly on the chart (50.2% of names on 1W, 57.0% on 1M).
    # So report the blind zone's own extreme separately and let the caller use it as a level.
    # CLOSED BARS ONLY: when the frame carries a forming bar it is excluded, because its high
    # rises with every tick and a level that moves with price is not a level.
    bz_h, bz_l = (hh[-2:-1], ll[-2:-1]) if forming else (hh[-2:], ll[-2:])
    bz_h = bz_h[np.isfinite(bz_h)]
    bz_l = bz_l[np.isfinite(bz_l)]
    blind = (float(bz_l.min()) if len(bz_l) else float("nan"),
             float(bz_h.max()) if len(bz_h) else float("nan"))
    md = min_dist_atr * a
    above = [(x, t) for x, t in lv if x > px + md]
    below = [(x, t) for x, t in lv if x < px - md]
    res, res_t = min(above, key=lambda z: z[0]) if above else (None, 0)
    sup, sup_t = max(below, key=lambda z: z[0]) if below else (None, 0)
    # HEADROOM uses ALL >=2-touch walls with NO min-distance filter — that filter exists to
    # keep the DISPLAY clean, and applying it here would hide the closest, most dangerous
    # wall from the very warning meant to flag it.
    up2 = [x for x, t in lv if t >= 2 and x > px]
    dn2 = [x for x, t in lv if t >= 2 and x < px]
    # ACTIVITY beside the pivot count, for the two levels actually displayed. Same window the
    # levels were drawn from, so the two numbers describe the same stretch of chart.
    win = cd.iloc[-lookback:]
    zs = zone_visits(win, sup, a) if sup else {"visits": 0, "bars": 0, "closes": 0, "time_pct": 0.0}
    zr = zone_visits(win, res, a) if res else {"visits": 0, "bars": 0, "closes": 0, "time_pct": 0.0}
    return {
        "support": sup, "sup_touches": sup_t,
        "resistance": res, "res_touches": res_t,
        "sup_visits": zs["visits"], "sup_time_pct": zs["time_pct"], "sup_bars": zs["bars"],
        "res_visits": zr["visits"], "res_time_pct": zr["time_pct"], "res_bars": zr["bars"],
        "head_up": round((min(up2) - px) / a, 2) if up2 else None,
        "head_dn": round((px - max(dn2)) / a, 2) if dn2 else None,
        "atr": a, "levels": lv, "levels_ext": lv_ext, "levels_kind": lv_kind, "blind": blind,
    }


def big_wall(px: float, a: float, look_up: bool, frames, min_dist_atr: float = 0.25):
    """The nearest higher-frame wall IN THE TRADE'S DIRECTION -> (label, gap_in_atr, wall_px).

    `frames` is an iterable of (frame_label, levels, blind) where `levels` is sr_levels'
    levels_ext [(level, touches, lo, hi)] (plain (level, touches) is tolerated) and `blind` is
    its (low, high) pivot-blind-zone extreme. `a` is the TRIGGER frame's ATR, so the gap is in
    the same unit as the 1xATR stop/target it is compared against. No wall -> ("", inf, nan):
    inf means CLEAR ROAD, the opposite of unknown.

    Shared by the live board (live.add_setup) and the paper simulator (paper_hz) so the
    Upper-TF S/R filter means one thing on both.
    """
    md = min_dist_atr * a
    walls = []
    for f, wl, bz in frames:
        for _lv in (wl if isinstance(wl, (list, tuple)) else []):
            x, t = float(_lv[0]), int(_lv[1])
            lo, hi = (float(_lv[2]), float(_lv[3])) if len(_lv) >= 4 else (x, x)
            # (3) CLUSTER EDGE. A cluster is quoted at its touch-weighted MEAN. When price
            # sits INSIDE the cluster that mean falls on the wrong side, so the ceiling over
            # a long renders as a floor under it. Quote the edge facing the trade instead.
            if look_up and x <= px < hi:
                x = hi
            elif (not look_up) and x >= px > lo:
                x = lo
            # (1) KEEP 1-TOUCH LEVELS. Identical rule to the pair path in _live_levels: a
            # single violent rejection IS a level, and only the min-distance filter should
            # drop it. This gate used to be a bare `t >= 2`, which is the same bug already
            # found and fixed for headroom -- it made a lone spike-and-crash read "clear"
            # while the level sat plainly on the chart.
            if t >= 2 or (x > px + md if look_up else x < px - md):
                walls.append((x, t, f, ""))
        # (2) THE PIVOT BLIND ZONE. pivots() needs +/-2 neighbours, so the last two bars of
        # the frame can never BE a level -- two WEEKS on 1W, two MONTHS on 1M. That is where
        # "price is testing the high right now" lives, and it was the single biggest source
        # of a false "clear" (50.2% of names on 1W, 57.0% on 1M). Closed bars only, so it
        # cannot repaint. Marked "~" because it is an untested extreme, not a defended level.
        if isinstance(bz, (list, tuple)) and len(bz) == 2:
            e = bz[1] if look_up else bz[0]
            try:
                e = float(e)
            except (TypeError, ValueError):
                e = float("nan")
            if e == e and ((e > px) if look_up else (e < px)):
                walls.append((e, 1, f, "~"))
    side_walls = [w for w in walls if (w[0] > px) == look_up]
    if not side_walls:
        return "", float("inf"), float("nan")
    x, t, f, k = (min if look_up else max)(side_walls, key=lambda z: z[0])
    return f"{f} {x:.2f} ×{t}{k}", round(abs(x - px) / a, 2), x


def band_pct(candles: pd.DataFrame, label: str | None = None,
             lookback: int | None = None) -> float:
    """The oscillation band half-width as ±% of price — the LIVE, per-name, per-frame
    'how wide is this range' number (volatility-driven; auto-scales with timeframe because it
    is measured from THAT frame's own bars). For a COIL it reports the CONTRACTED box (recent
    3 bars — the tight squeeze); otherwise the full lookback range. NaN if too few bars."""
    from . import config
    lb = lookback if lookback is not None else config.STRUCT_LOOKBACK
    if candles is None or len(candles) < 3:
        return float("nan")
    hi = candles["high"].to_numpy(float)
    lo = candles["low"].to_numpy(float)
    c = float(candles["close"].to_numpy(float)[-1])
    if c <= 0:
        return float("nan")
    if label == "CONSOLIDATION" and len(hi) >= 3:
        span = hi[-3:].max() - lo[-3:].min()          # the tight coil box (current squeeze)
    else:
        # the oscillation channel — ROBUST to a single spike/wick: a lone outlier bar would
        # blow out a raw max-min and overstate how wide price actually swings. Trim the extreme
        # ~1 bar each side (95th-pct high vs 5th-pct low) so the band is the TYPICAL channel.
        h, l = hi[-lb:], lo[-lb:]
        span = (np.percentile(h, 95) - np.percentile(l, 5)) if len(h) >= 8 else (h.max() - l.min())
    return round(span / 2.0 / c * 100, 2)             # ± half-width, % of price


def band(price: float, atr_val: float) -> dict:
    """Calibrated expected-move BAND — where price is LIKELY to be, not a target.
    Uses the ATR-multiples calibrated on the F&O universe. Returns the ~68% next-day
    close band, the ~74% full-range band, and the expected-move %. Empty if no ATR."""
    from . import config
    if atr_val <= 0 or price <= 0:
        return {}
    b68 = config.BAND_CLOSE_68 * atr_val
    brg = config.BAND_RANGE * atr_val
    return {
        "band_lo": round(price - b68, 2), "band_hi": round(price + b68, 2),   # ~68% next close
        "range_lo": round(price - brg, 2), "range_hi": round(price + brg, 2),  # ~74% next H/L
        "exp_move%": round(100 * b68 / price, 2),                              # ±% at ~68%
    }


def live_state(candles: pd.DataFrame, prev_close: float,
               ref_avg_day_vol: float | None = None,
               index_ret: float | None = None,
               now_hhmm: str | None = None) -> dict:
    """Full live indicator + price-action state for one stock from its intraday
    candles. index_ret (Nifty % today) -> live relative strength.

    `now_hhmm` is the CLOCK time the state is computed at — it drives the volume-pace
    normalisation. It MUST be passed explicitly and must NOT be inferred from the last
    bar's timestamp: a bar's ts is its OPEN, so a 4h frame at a 15:15 cut would report
    13:15 and inflate the pace by ~1.5x (a false volume surge). Replay passes its cut;
    live defaults to the wall clock."""
    o = float(candles["open"].iloc[0])
    h = float(candles["high"].max())
    l = float(candles["low"].min())
    c = float(candles["close"].iloc[-1])
    vw = vwap(candles)
    pa = price_action(o, h, l, c)
    rs = rsi_state(candles["close"].to_numpy(float))
    day_ret = c / prev_close - 1 if prev_close else 0.0
    # 'now' for the volume-pace normalisation. Explicit only — NEVER the last bar's ts
    # (that is the bar's OPEN; on a 4h frame it lags the real clock by hours).
    if now_hhmm is None:
        import datetime as _dt
        now_hhmm = _dt.datetime.now().strftime("%H:%M")
    st = {
        "ltp": round(c, 2), "day_ret": round(100 * day_ret, 2),
        "vwap": round(vw, 2), "vs_vwap": round(100 * (c / vw - 1), 2),
        "above_vwap": c >= vw, "structure": structure(candles),
        "vol_surge": round(volume_surge(candles, ref_avg_day_vol), 2),      # raw (time-biased)
        "vol_pace": round(volume_pace(candles, ref_avg_day_vol, now_hhmm), 2),  # time-normalised
        **pa, **rs,
    }
    if index_ret is not None:
        st["rs_vs_index"] = round(100 * (day_ret - index_ret), 2)   # live RS vs Nifty
    return st
