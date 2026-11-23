"""
sector_structure.py — SECTOR-BASED SELECTION for the Intraday structure lane.

WHAT IT DOES
    Reads every SECTOR with the very same structure rules the board already applies to each
    name, on the very same two frames the Trade horizon picks (Intraday 15m/1h, BTST 1h/4h,
    Swing 4h/1D, Positional 1D/1W). Then it takes the TOP 4 sectors in an uptrend and the
    TOP 4 in a downtrend, and the LONG list is drawn only from the first four, the SHORT list
    only from the second four.

HOW A SECTOR GETS A CHART AT ALL
    A sector has no candles of its own, so one is built: an EQUAL-WEIGHT, per-bar-rebalanced,
    chain-linked index of its constituents. For every bar each member contributes its own
    open/high/low/close as a RATIO to its own previous close; the sector's ratio is the mean
    of those, and the index is the running product. Three properties matter:

      • Equal weight, not cap weight. A cap-weighted sector is its two biggest names wearing
        a sector label -- the DCM sector-rotation rebuild measured exactly that (mega-cap
        shadow rho -0.05, bottom-up rho +0.49). "Is the SECTOR moving" is a breadth question.
      • Ratio to the member's OWN previous close, so the overnight gap is in the bar (a sector
        that gaps up and holds is a breakout, not a flat open), a ₹5,000 name and a ₹50 name
        count the same, and a split already back-adjusted out of the series cannot leak in.
      • Ratios are CLIPPED to [0.80, 1.25] before averaging. One bad print or an unadjusted
        corporate action must not be able to move a whole sector.
    Because every member's high ratio >= its close ratio >= its low ratio, the means keep the
    same order, so the synthetic bar is a valid OHLC bar and indicators.struct_full reads it
    exactly as it reads a stock: same 20-bar window, same ATR-sized breakout, same Kaufman ER
    trend test, same coil test, same forming-bar rule. Then mtf.synthesize() gives the sector
    the same HTF x LTF setup tag, direction and side a stock would get. Nothing is re-tuned.

ZERO NETWORK COST
    The universe scan already fetched 60 days of 15m bars for every name and wrote each one to
    the local candle cache (nse_fallback.cache_put). 1h/2h/4h are resampled from it with the
    same session-stub folding the names use; 1D/1W come from the EOD archive the scan already
    warmed. This module only reads what is on disk / in memory.

HOW THE TOP FOUR ARE CHOSEN
    1. ELIGIBLE UP   = the sector's own setup says LONG  (same side_of() as a stock) AND
                       more of its constituents are LONG than SHORT (breadth agrees).
       ELIGIBLE DOWN = mirror image.
       A trap, a squeeze, a drift or a range takes no side, so it is never "top" either way.
    2. Among the eligible, rank by a composite of percentile ranks across all ranked sectors:
            0.50 * rank(relative strength over the HTF 20-bar window, vs the whole universe)
          + 0.25 * rank(relative strength over the LTF 20-bar window)
          + 0.25 * rank(net breadth = (LONG - SHORT) / names)
       Same shape as the DCM forward tilt (a slow RS leg, a fast RS leg, a participation leg).
       Up list = best four scores; down list = worst four.
    3. ALWAYS 4 + 4 (pad=True, the user's call 2026-11-22). Confirmed trends fill first; any
       empty slot is a RELATIVE fill -- the strongest remaining (not SHORT) sector for ↑, the
       weakest remaining (not LONG) for ↓ -- tagged `rel` everywhere (pick, `sec pick`, tier,
       why). On a broad up day a ↓ fill is a laggard, not a falling sector; a SHORT from it
       still needs its OWN short setup. pad=False restores strict "confirmed only".

THEN THE NAMES
    A name survives the sector gate if it is in an UP sector and is not a SHORT, or in a DOWN
    sector and is not a LONG. So a LONG can only come from an up sector and a SHORT only from a
    down sector; no-side names of the chosen sectors stay on the No-side tab as a watch list
    (sector moving, the stock not set up yet). Every surviving name carries `sec pick`
    (e.g. "↑1 Metals") and `vs sec%` -- its own return over the HTF window minus its sector's,
    i.e. is it LEADING the sector move (longs want +) or LAGGING it (shorts want −).

HONEST STATUS
    UNVALIDATED. Intraday multi-timeframe structure has no measured edge in this stack, the
    short side is measured anti-predictive at every hold, and the one sector call that survived
    validation is the DCM 1-2 week forward tilt (`sector tilt` column), which is a different
    question (relative momentum over 10 sessions). The sector table therefore shows that badge
    beside this read so the two can be compared, never merged.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd

from . import config, indicators, mtf

TOP_N = 4                     # sectors per side
MIN_NAMES = 5                 # fresh constituents before a sector index means anything --
                              # mirrors DCM _MIN_LIQ_NAMES: a 3-stock basket is 3 stocks, not a sector
MIN_BAR_FRAC = 0.5            # a bar prints only when this share of members printed it
RATIO_CLIP = (0.80, 1.25)     # per-member bar ratio clip (bad print / unadjusted action guard)
EXCLUDE = ("ETF", "Others")   # not sectors
W_RS_HTF, W_RS_LTF, W_BREADTH = 0.50, 0.25, 0.25

_INTRA = {"15m": None, "1h": "60min", "2h": "120min", "4h": "240min"}
_DAILY = ("1D", "1W")
_UP_S = {"BREAKOUT_UP", "TREND_UP"}
_DN_S = {"BREAKOUT_DOWN", "TREND_DOWN"}
_MEMO: dict = {}

# MEASURED 2026-11-22 -- walk-forward on the daily archive, Positional pair (1D x 1W), every 5th
# session 2022-01..2026-11 (241 dates), point-in-time bars, TODAY's sector map (survivorship
# caveat). Members' next-5-session return MINUS the universe mean, averaged per date:
#   ↑ confirmed  +0.35%  t +2.8 (n 170)   <- the one group with a forward edge
#   ↑ relative   -0.11%  t -1.0 (n 147)   <- filler, no edge
#   ↓ confirmed  +0.55%  t +1.9 (n  52)   <- confirmed-DOWN sectors went on to OUTPERFORM
#   ↓ relative   -0.20%  t -2.6 (n 225)   <- laggards kept lagging (relative, not absolute)
#   ↑ minus ↓ spread +0.28%/5d t +2.2, hit 56%; 2026 YTD spread ~0 (decaying).
# Intraday / BTST / Swing pairs cannot be tested (60 days of intraday history).
SR_FILL_MAX_ATR = 1.5          # S/R-lens fill: a level further than this is not "near"
MEASURED = {"up_conf": "+0.35%/5d t 2.8", "up_rel": "-0.11%/5d t -1.0",
            "dn_conf": "+0.55%/5d t 1.9", "dn_rel": "-0.20%/5d t -2.6"}


def eligible_sector(s) -> bool:
    return isinstance(s, str) and bool(s) and not s.startswith("_") and s not in EXCLUDE


# ── the synthetic index ────────────────────────────────────────────────────────────────
def composite_index(frames: dict, min_frac: float = MIN_BAR_FRAC,
                    min_names: int = 1) -> pd.DataFrame:
    """Equal-weight, per-bar-rebalanced, chain-linked OHLC index of `frames`
    ({symbol: DataFrame[ts, open, high, low, close]}). Base 100. See module docstring."""
    frames = {s: f for s, f in frames.items() if f is not None and not f.empty}
    if not frames:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])

    def _wide(col):
        return pd.DataFrame({s: f.drop_duplicates("ts", keep="last").set_index("ts")[col]
                             for s, f in frames.items()}).sort_index()

    O, H, L, C = _wide("open"), _wide("high"), _wide("low"), _wide("close")
    # WHICH BARS EXIST. Decided on raw availability FIRST, then the frame is restricted to
    # those timestamps BEFORE each member's previous close is taken -- so a dropped bar's move
    # folds into the next kept bar instead of vanishing from the chain.
    need = max(int(min_names), math.ceil(min_frac * C.shape[1]))
    keep = C.notna().sum(axis=1) >= need
    O, H, L, C = O[keep], H[keep], L[keep], C[keep]
    if C.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    prev = C.ffill().shift(1)
    valid = C.notna() & O.notna() & H.notna() & L.notna() & prev.notna() & (prev > 0)

    def _mean_ratio(X):
        return (X / prev).clip(*RATIO_CLIP).where(valid).mean(axis=1)

    rO, rH, rL, rC = (_mean_ratio(X) for X in (O, H, L, C))
    n = valid.sum(axis=1)
    ok = n > 0                         # the very first bar has no previous close: drop it
    rO, rH, rL, rC, n = rO[ok], rH[ok], rL[ok], rC[ok], n[ok]
    close = 100.0 * rC.cumprod()
    base = close.shift(1).fillna(100.0)
    out = pd.DataFrame({"open": base * rO, "high": base * rH, "low": base * rL,
                        "close": close, "volume": n.astype(float)})
    # belt and braces: a member with a malformed bar (high < close) cannot invert the index bar
    out["high"] = out[["open", "high", "close"]].max(axis=1)
    out["low"] = out[["open", "low", "close"]].min(axis=1)
    return out.rename_axis("ts").reset_index()


# ── per-name source frames (no network) ────────────────────────────────────────────────
def _load_intraday(symbols, scanned_at, fetch_days: int) -> tuple[dict, dt.date | None]:
    """15m bars per name: FIRST the exact frame the scan judged the name on (live._SCAN_BARS,
    already back-adjusted, includes NSE-fallback splices), ELSE the local candle cache the
    broker fetch writes. Truncated to the scan instant, and only names whose bars reach the
    scan's session. Returns ({sym: frame}, session_date)."""
    from . import live
    from . import nse_fallback as nf
    mem = getattr(live, "_SCAN_BARS", {}) or {}
    raw = {}
    cut_hi = pd.Timestamp(scanned_at) if scanned_at is not None else None
    cut_lo = pd.Timestamp(dt.date.today() - dt.timedelta(days=fetch_days))
    for s in symbols:
        f = mem.get(s)
        if f is None or f.empty:
            f = nf.cache_get(s)
        if f is None or f.empty:
            continue
        f = f[f["ts"] >= cut_lo]
        if cut_hi is not None:
            f = f[f["ts"] <= cut_hi]
        if len(f) < 5:
            continue
        raw[s] = f.sort_values("ts").reset_index(drop=True)
    if not raw:
        return {}, None
    # STALE CACHE IS NOT A MEMBER. A name whose newest cached bar is from an earlier session
    # (its fetch failed this scan) would hold its last price flat across today and drag the
    # sector toward zero. It is left out of the INTRADAY index (its 1D/1W still count).
    last = {s: f["ts"].iloc[-1].date() for s, f in raw.items()}
    session = max(last.values())
    out = {}
    for s, f in raw.items():
        if last[s] != session:
            continue
        try:
            out[s] = indicators.adjust_corporate_actions(f)
        except Exception:                                       # noqa: BLE001
            out[s] = f
    return out, session


def _resample(frame: pd.DataFrame, tf: str) -> pd.DataFrame:
    from . import live
    if frame is None or tf == "15m" or frame.empty:
        return frame
    if "volume" not in frame.columns:          # cache / memory frames may carry OHLC only
        frame = frame.assign(volume=0.0)
    return live._resample_ohlcv(frame, _INTRA[tf])


def _window_ret(frame: pd.DataFrame, spot: float | None = None,
                lb: int | None = None) -> float:
    """% move over the frame's structure window (last `lb` bars), up to `spot` if given."""
    lb = lb or config.STRUCT_LOOKBACK
    if frame is None or len(frame) < lb + 1:
        return float("nan")
    base = float(frame["close"].iloc[-lb - 1])
    last = float(spot) if spot is not None else float(frame["close"].iloc[-1])
    return 100.0 * (last / base - 1.0) if base > 0 else float("nan")


def _sr_cols(frame: pd.DataFrame, tf: str, forming: bool, sr_lb: int | None = None) -> dict:
    """The board columns live.mtf_structure._set writes for ONE stock on ONE frame (box +
    touch-counted walls), computed the same way for a sector index -- so the sector can be
    sent through live.add_setup and get the stock's S/R confluence read from the SAME code,
    never a re-implementation that drifts."""
    out = {f"s{tf}": "n/a", f"box_h{tf}": np.nan, f"box_l{tf}": np.nan, f"box_n{tf}": 0}
    if frame is None or len(frame) < 5:
        return out
    sf = indicators.struct_full(frame, forming=forming)
    lab = sf["struct"]
    out.update({f"s{tf}": lab, f"box_h{tf}": float(sf.get("hi", np.nan) or np.nan),
                f"box_l{tf}": float(sf.get("lo", np.nan) or np.nan),
                f"box_n{tf}": int(sf.get("n", 0))})
    if lab == "n/a":
        return out
    sr = indicators.sr_levels(frame, lookback=sr_lb, forming=forming)
    hu, hd = sr.get("head_up"), sr.get("head_dn")
    out.update({
        f"sr_sup{tf}": sr.get("support", np.nan) or np.nan,
        f"sr_supt{tf}": int(sr.get("sup_touches", 0) or 0),
        f"sr_res{tf}": sr.get("resistance", np.nan) or np.nan,
        f"sr_rest{tf}": int(sr.get("res_touches", 0) or 0),
        f"sr_hup{tf}": float("inf") if hu is None else float(hu),
        f"sr_hdn{tf}": float("inf") if hd is None else float(hd),
        f"sr_wall{tf}": sr.get("levels", []), f"sr_wallx{tf}": sr.get("levels_ext", []),
        f"sr_wallk{tf}": sr.get("levels_kind", []),
        f"sr_blind{tf}": sr.get("blind", (np.nan, np.nan)),
        f"sr_atr{tf}": sr.get("atr", np.nan)})
    return out


def _frame_payload(frame: pd.DataFrame, forming: bool) -> dict:
    if frame is None or len(frame) < 5:
        return {"struct": "n/a", "n": 0}
    return indicators.struct_full(frame, forming=forming)


# ── the read ───────────────────────────────────────────────────────────────────────────
def sector_read(board: pd.DataFrame, setup_board: pd.DataFrame | None, htf: str, ltf: str,
                scanned_at=None, live_bar: bool = False, top_n: int = TOP_N,
                intraday_src: dict | None = None, daily_src: dict | None = None,
                session=None, pad: bool = True, sr: bool = False,
                conf_tol_bps: float | None = None, conf_kind: str | None = None) -> dict:
    """Rank every sector on the horizon's HTF x LTF structure and pick the top `top_n` up and
    down. `board` = the FULL universe scan (never price-band cut -- a sizing cap must not decide
    which sector is leading); `setup_board` = the same scan after live.add_setup (for breadth).
    `intraday_src` / `daily_src` are injectable for tests; by default they come from the local
    candle cache and the EOD archive the scan already warmed."""
    res = {"ok": False, "htf": htf, "ltf": ltf, "up": [], "down": [], "table": pd.DataFrame(),
           "stock": pd.DataFrame(), "notes": [], "session": None}
    if board is None or board.empty or "sector" not in board.columns:
        res["error"] = "no scan board"
        return res
    b = board[board["sector"].map(eligible_sector)].copy()
    if b.empty:
        res["error"] = "no name carries a sector"
        return res
    syms = list(b["symbol"])
    sec_of = dict(zip(b["symbol"], b["sector"]))
    need_intra = any(t in _INTRA for t in (htf, ltf))
    need_daily = any(t in _DAILY for t in (htf, ltf))

    injected = intraday_src is not None or daily_src is not None      # tests: no archive I/O
    if need_intra and intraday_src is None:
        from . import live
        intraday_src, session = _load_intraday(syms, scanned_at,
                                               getattr(live, "_MTF_FETCH_DAYS", 60))
    intraday_src = {s: f for s, f in (intraday_src or {}).items() if s in sec_of}
    if daily_src is None and (need_daily or not injected):
        # Intraday pairs need no daily frame, but the sector `day%` off-hours does (the
        # broker's day% is 0.00 for every name once its previous close rolls). Cached per day.
        from . import live
        dh = live._daily_hist()
        daily_src = {s: dh[s] for s in syms if s in dh}     # full depth: 1W needs it
    daily_src = {s: f for s, f in (daily_src or {}).items() if s in sec_of}
    res["session"] = session
    if need_intra and not intraday_src:
        res["error"] = ("no intraday bars in the local cache for this scan -- the "
                        f"{'/'.join(t for t in (htf, ltf) if t in _INTRA)} frames cannot be "
                        "built. ↻ re-scan with a live Fyers token, or use the Positional horizon")
        return res
    # TODAY-ONLY BARS ARE NOT A HISTORY. When Fyers will not serve, the scan falls back to
    # NSE's minute prices, which cover ONE session: 25 fifteen-minute bars resample into ~6 1h
    # and 2 4h bars, every coarse frame reads "warming", and the read would come back as
    # "no sector qualifies" -- a data outage dressed up as a market reading. Say it.
    if need_intra and intraday_src:
        _days = pd.Series({s: f["ts"].dt.date.nunique() for s, f in intraday_src.items()})
        if float(_days.median()) < 2:
            from . import live
            _why = live.fyers_paused() or "the broker returned no prior sessions"
            res["error"] = (f"intraday history is only {int(_days.median())} session deep "
                            f"({_why}) -- the {'/'.join(t for t in (htf, ltf) if t in _INTRA)} "
                            "frames of every stock AND sector read 'warming', so no side is "
                            "possible. ↻ re-scan once Fyers serves, or use the Positional horizon "
                            "(EOD archive)")
            return res
    if session is not None and session < dt.date.today() and live_bar:
        res["notes"].append(f"intraday sector bars end {session:%d-%b} -- today's bars are not in "
                            "the cache (Fyers paused / NSE fallback). The sector read is "
                            "behind the names' read.")

    # THE MOVE NOT YET IN THE ARCHIVE, per name = ltp / archive's last close - 1.
    # NOT day%. day% is measured against the BROKER's previous close, and once the archive has
    # ingested that session (weekends, test mode, any time after the nightly sync) adding day%
    # on top of the archive's last close counts the same session TWICE. ltp vs the archive's
    # own last close is right in every state: 0 when the archive is current, today's move
    # mid-session, the full gap when the archive is N sessions stale -- which is also exactly
    # how the names' own loc is measured (live ltp against an archive box).
    day = pd.to_numeric(b.set_index("symbol")["day%"], errors="coerce") if "day%" in b.columns \
        else pd.Series(dtype=float)                                   # display only (median)
    ltp = pd.to_numeric(b.set_index("symbol")["ltp"], errors="coerce") if "ltp" in b.columns \
        else pd.Series(dtype=float)
    gap = {}
    for s_, f_ in (daily_src or {}).items():
        lc = float(f_["close"].iloc[-1]) if len(f_) else float("nan")
        lp = float(ltp.get(s_, float("nan")))
        if lc > 0 and lp == lp and lp > 0:
            gap[s_] = min(max(lp / lc - 1.0, RATIO_CLIP[0] - 1), RATIO_CLIP[1] - 1)
    gap = pd.Series(gap, dtype=float)
    # SECTOR day% = the move of the LAST session, per name, from the archive + ltp -- the
    # broker's day% reads 0.00 for every name off-hours/weekends (its previous close rolls to
    # the last close). Market open: ltp vs archive's last close (archive ends yesterday).
    # Closed: if ltp == archive's last close (archive current) the session is IN the archive
    # -> close[-1]/close[-2]; else (archive not yet synced) ltp vs archive's last close.
    sess = {}
    for s_, f_ in (daily_src or {}).items():
        g_ = gap.get(s_)
        if g_ is None or g_ != g_:
            continue
        if live_bar:
            continue                        # session live: the broker's day% IS today's move
        if abs(g_) < 1e-9 and len(f_) >= 2 and float(f_["close"].iloc[-2]) > 0:
            sess[s_] = 100 * (float(f_["close"].iloc[-1]) / float(f_["close"].iloc[-2]) - 1)
        else:
            sess[s_] = 100 * g_
    if sess:
        day = pd.Series(sess, dtype=float).combine_first(day)

    def _family_frames(members, tf):
        if tf in _INTRA:
            idx = composite_index({s: intraday_src[s] for s in members if s in intraday_src})
            return _resample(idx, tf), None
        idx = composite_index({s: daily_src[s] for s in members if s in daily_src})
        if idx.empty:
            return idx, None
        g_ = float(gap.reindex(members).mean()) if len(gap) else float("nan")
        spot = float(idx["close"].iloc[-1]) * (1 + (g_ if g_ == g_ else 0.0))
        if tf == "1W":
            from . import live
            return live.weekly_frame(idx), spot
        return idx.tail(config.SR_DAILY_LOOKBACK).reset_index(drop=True), spot

    def _read(members):
        """structure + setup + window returns for one basket of names."""
        out = {}
        frames = {}
        for tf in (htf, ltf):
            fr, spot = _family_frames(members, tf)
            frames[tf] = (fr, spot)
            pay = _frame_payload(fr, forming=live_bar and tf in _INTRA)
            out[f"s_{tf}"] = pay.get("struct", "n/a")
            out[f"_pay_{tf}"] = pay
            out[f"ret_{tf}"] = _window_ret(fr, spot)
        hfr, hspot = frames[htf]
        spot = hspot if hspot is not None else (float(hfr["close"].iloc[-1])
                                                 if hfr is not None and len(hfr) else None)
        syn = mtf.synthesize(out[f"_pay_{htf}"], out[f"_pay_{ltf}"], spot)
        out["setup"] = syn["tag"]
        out["dir"] = syn.get("dir", "NONE")
        out["side"] = mtf.side_of(syn["tag"], syn.get("dir", "NONE"))
        out["loc"] = syn.get("loc")
        out["read"] = syn.get("read", "")
        if sr:
            row_ = {"ltp": spot, "side": out["side"]}
            for tf in (htf, ltf):
                row_.update(_sr_cols(frames[tf][0], tf, forming=live_bar and tf in _INTRA,
                                     sr_lb=config.SR_DAILY_LOOKBACK if tf == "1D" else None))
            one = mtf.one_frame_up(htf)          # big-wall frame (context only)
            if one and one != "1M" and (one in _INTRA or daily_src):
                try:
                    fr1, _ = _family_frames(members, one)
                    row_.update({k: v for k, v in _sr_cols(
                        fr1, one, forming=live_bar and one in _INTRA,
                        sr_lb=config.SR_DAILY_LOOKBACK if one == "1D" else None).items()
                        if k.startswith("sr_")})
                except Exception:                                   # noqa: BLE001
                    pass
            out["_sr_row"] = row_
        return out

    universe = [s for s in syms if (s in intraday_src or not need_intra)
                and (s in daily_src or not need_daily)]
    mkt = _read(universe)
    res["market"] = {k: v for k, v in mkt.items() if not k.startswith("_pay")}

    _blind = 0
    for tf_ in (htf, ltf):
        if f"s{tf_}" in b.columns:
            _blind = max(_blind, int((b[f"s{tf_}"].astype(str) == "n/a").sum()))
    if _blind:
        res["notes"].append(
            f"{_blind} of {len(b)} names have no {htf}/{ltf} read this scan (broker returned no "
            "bars -- usually the 50-requests/minute limit). They have no side, so every sector's "
            "breadth (L / S of n) counts them as neither; ↻ re-scan to fill them.")
    sb = setup_board if setup_board is not None else pd.DataFrame()
    side_by = (dict(zip(sb["symbol"], sb["side"]))
               if {"symbol", "side"} <= set(sb.columns) else {})
    rows, sr_rows = [], []
    for sec, g in b.groupby("sector"):
        members = list(g["symbol"])
        fresh = [s for s in members if (s in intraday_src or not need_intra)
                 and (s in daily_src or not need_daily)]
        sides = [side_by.get(s, "—") for s in members]
        nL, nS = sides.count("LONG"), sides.count("SHORT")
        row = {"sector": sec, "names": len(members), "fresh": len(fresh),
               "n_long": nL, "n_short": nS,
               "breadth": (nL - nS) / len(members) if members else 0.0,
               "today%": round(float(day.reindex(members).median()), 2) if len(day) else np.nan}
        if len(fresh) < MIN_NAMES:
            row.update({"setup": "thin", "side": "—", "dir": "NONE",
                        f"s_{htf}": "n/a", f"s_{ltf}": "n/a",
                        "why": f"thin: {len(fresh)} readable name(s) < {MIN_NAMES}"})
            rows.append(row)
            continue
        r = _read(fresh)
        row.update({k: v for k, v in r.items() if not k.startswith("_pay")
                    and k != "_sr_row"})
        if sr and "_sr_row" in r:
            sr_rows.append({"symbol": sec, "sector": sec, **r["_sr_row"]})
        row["rs_htf"] = r[f"ret_{htf}"] - mkt[f"ret_{htf}"]
        row["rs_ltf"] = r[f"ret_{ltf}"] - mkt[f"ret_{ltf}"]
        rows.append(row)

    t = pd.DataFrame(rows)
    if t.empty:
        res["error"] = "no sector could be built"
        return res
    for c in ("rs_htf", "rs_ltf"):
        if c not in t.columns:
            t[c] = np.nan
    ranked = t["setup"] != "thin"
    pr = lambda s: s[ranked].rank(pct=True)                       # noqa: E731
    t["score"] = np.nan
    t.loc[ranked, "score"] = (W_RS_HTF * pr(t["rs_htf"]).fillna(0.5)
                              + W_RS_LTF * pr(t["rs_ltf"]).fillna(0.5)
                              + W_BREADTH * pr(t["breadth"]).fillna(0.5))
    if sr:
        # 🧲 S/R LENS -- the sector index goes through live.add_setup exactly like a stock row:
        # the same touch-counted walls on the horizon's two frames, the same price-relative
        # tolerance (the user's slider), the same "price is AT it" distance in the trigger
        # frame's ATR, the same same-side + same-kind agreement, and conf_any_side=True (the
        # whole-universe S/R rule: find the level first, the side follows from WHERE it is).
        from . import live
        t = _attach_sr(t, sr_rows, htf, ltf, conf_tol_bps, conf_kind, live)
        near = float(config.SR_CONF_NEAR_ATR)
        at = ranked & (pd.to_numeric(t["conf_gap"], errors="coerce") <= near)
        try:
            res["sr_chance"] = {"real": int(at.sum()), "n": int(ranked.sum()),
                                "chance": _sr_chance(sr_rows, htf, ltf, conf_tol_bps,
                                                     conf_kind, live)}
        except Exception:                                           # noqa: BLE001
            res["sr_chance"] = None
        up_ok = at & (t["sr_side"] == "SUP")
        dn_ok = at & (t["sr_side"] == "RES")
    else:
        up_ok = ranked & (t["side"] == "LONG") & (t["breadth"] > 0)
        dn_ok = ranked & (t["side"] == "SHORT") & (t["breadth"] < 0)
    # Inside either lens the STRONGER sector leads the up list (a floor under a leader beats a
    # floor under a laggard) and the WEAKER leads the down list.
    up = t[up_ok].sort_values("score", ascending=False).head(top_n)["sector"].tolist()
    dn = t[dn_ok].sort_values("score", ascending=True).head(top_n)["sector"].tolist()
    # ── RELATIVE FILL (pad=True, the default the user asked for: always 4 + 4) ────────────
    # The CONFIRMED picks above (own setup takes the side AND breadth agrees) come first. Empty
    # slots are then filled by RELATIVE rank: the strongest remaining sectors whose own setup is
    # not SHORT go to the up list, the weakest remaining whose setup is not LONG to the down
    # list. On a broad up day a "↓" fill is a LAGGARD, not a falling sector -- every fill is
    # tagged `rel` (pick, sec pick, tier, why) so it can never pass for a confirmed trend. The
    # name gate is unchanged: a LONG still needs its OWN long setup, a SHORT its own short one.
    up_rel, dn_rel = [], []
    if pad and sr:
        # S/R FILL: the sectors CLOSEST to a floor (↑) / ceiling (↓) on the trigger frame, in
        # its own ATR -- "nearly at a level", never a trend pick wearing an S/R label.
        rk = t[ranked & ~t["sector"].isin(up + dn)]
        up_rel = (rk[rk["sup_gap"] <= SR_FILL_MAX_ATR].sort_values(["sup_gap", "score"],
                                                             ascending=[True, False])
                  ["sector"].head(max(0, top_n - len(up))).tolist())
        rk = rk[~rk["sector"].isin(up_rel)]
        dn_rel = (rk[rk["res_gap"] <= SR_FILL_MAX_ATR].sort_values(["res_gap", "score"],
                                                             ascending=[True, True])
                  ["sector"].head(max(0, top_n - len(dn))).tolist())
    elif pad:
        rk = t[ranked & ~t["sector"].isin(up + dn)]
        _d = rk["dir"] if "dir" in rk.columns else pd.Series("NONE", index=rk.index)
        pool = rk[(rk["side"] != "SHORT") & (_d != "DOWN")].sort_values("score", ascending=False)
        up_rel = pool["sector"].head(max(0, top_n - len(up))).tolist()
        rk = rk[~rk["sector"].isin(up_rel)]
        _d = rk["dir"] if "dir" in rk.columns else pd.Series("NONE", index=rk.index)
        pool = rk[(rk["side"] != "LONG") & (_d != "UP")].sort_values("score", ascending=True)
        dn_rel = pool["sector"].head(max(0, top_n - len(dn))).tolist()
        # pools exhausted (e.g. every sector LONG): fall back to any remaining ranked sector
        rk = rk[~rk["sector"].isin(dn_rel)]
        if len(up) + len(up_rel) < top_n:
            more = rk.sort_values("score", ascending=False)["sector"]
            up_rel += more.head(top_n - len(up) - len(up_rel)).tolist()
            rk = rk[~rk["sector"].isin(up_rel)]
        if len(dn) + len(dn_rel) < top_n:
            more = rk.sort_values("score", ascending=True)["sector"]
            dn_rel += more.head(top_n - len(dn) - len(dn_rel)).tolist()
    confirmed = set(up) | set(dn)
    up, dn = up + up_rel, dn + dn_rel
    rel = set(up_rel) | set(dn_rel)

    def _tag(s):
        if s in up:
            return f"↑{up.index(s) + 1}" + (" rel" if s in rel else "")
        if s in dn:
            return f"↓{dn.index(s) + 1}" + (" rel" if s in rel else "")
        return ""

    def _why(r):
        if r["setup"] == "thin":
            return r.get("why", "thin")
        if sr:
            g_ = r.get("conf_gap", np.inf)
            lvl = str(r.get("sr_conf", "")).replace("🧲", "").strip()
            if r["sector"] in rel:
                arrow = "↑" if r["sector"] in up else "↓"
                k_, w_ = (("sup_gap", "floor") if arrow == "↑" else ("res_gap", "ceiling"))
                return (f"{_tag(r['sector'])} — S/R fill: nearest {ltf} {w_} "
                        f"{r.get(k_, np.inf):.2f} ATR away; the {htf} and {ltf} do NOT agree on "
                        "a level it is standing on")
            if r["sector"] in up:
                return f"{_tag(r['sector'])} — AT SUPPORT both frames agree on: {lvl} ({g_:.2f} ATR)"
            if r["sector"] in dn:
                return (f"{_tag(r['sector'])} — AT RESISTANCE both frames agree on: {lvl} "
                        f"({g_:.2f} ATR)")
            if np.isfinite(g_):
                return f"at {lvl} but outranked (top {top_n} taken)"
            return f"not at a level both {htf} and {ltf} agree on"
        if r["sector"] in rel:
            arrow = "↑" if r["sector"] in up else "↓"
            what = ("strongest remaining by relative strength" if arrow == "↑"
                    else "weakest remaining by relative strength (a laggard -- measured to keep "
                    f"lagging the tape, {MEASURED['dn_rel']}, Positional backtest)")
            return (f"{_tag(r['sector'])} — RELATIVE fill: {what}; own setup "
                    f"{r.get('setup', '')} is not a confirmed {'up' if arrow == '↑' else 'down'}"
                    " trend")
        if r["sector"] in up:
            return f"↑{up.index(r['sector']) + 1} — trending UP, breadth agrees"
        if r["sector"] in dn:
            return f"↓{dn.index(r['sector']) + 1} — trending DOWN, breadth agrees"
        if r["side"] == "LONG" and r["breadth"] <= 0:
            return "index says LONG but more names are SHORT/no-side than LONG — not broad"
        if r["side"] == "SHORT" and r["breadth"] >= 0:
            return "index says SHORT but more names are LONG/no-side than SHORT — not broad"
        if r["side"] == "LONG":
            return f"up, but outranked (top {top_n} taken)"
        if r["side"] == "SHORT":
            return f"down, but outranked (top {top_n} taken)"
        return "no side — " + str(r.get("setup", ""))

    def _caution(r):
        """The pick follows the same side rules as a stock; this says when the board's OWN
        evidence argues against acting on that side. Shown, never silently applied."""
        tag = str(r.get("setup", ""))
        if sr and (r["sector"] in up or r["sector"] in dn):
            bits = []
            if r["sector"] in up and r.get("side") == "SHORT":
                bits.append("standing on a floor INSIDE a downtrend -- a floor in a falling "
                            "sector is where it breaks")
            if r["sector"] in dn and r.get("side") == "LONG":
                bits.append("under a ceiling INSIDE an uptrend -- a ceiling in a rising sector "
                            "is where it breaks out")
            if r["sector"] in up and r["sector"] not in rel:
                bits.append("measured on stocks: a support both frames agree on BREAKS more "
                            "often than it holds (1D/1W, -0.21pp next day, t -3.7) -- a risk "
                            "map (stop under it), not a bounce call; unmeasured for sectors")
            if np.isfinite(r.get("big_gap", np.inf)) and r.get("big_gap", np.inf) < 0.5:
                bits.append(f"one frame up: {r.get('big_wall', '')} within "
                            f"{r.get('big_gap'):.2f} ATR")
            return " · ".join(bits)
        if r["sector"] in up and tag == "EXTENDED (aligned)":
            return ("late: both frames already up together -- chase risk; wait for a "
                    "pause/pullback (EXTENDED has no measured long edge)")
        if r["sector"] in up and tag == "COIL AT THE EXTREME":
            return "pausing AT its highs, not after a dip -- weakest long location"
        rs = r.get("rs_htf")
        if r["sector"] in up and r["sector"] not in rel and rs == rs and rs is not None and rs < 0:
            return (f"trend is up but it has LAGGED the whole tape over the {htf} window "
                    f"(RS {rs:+.2f}%) -- early rotation or a weak bounce, not a leader")
        if r["sector"] in dn and r["sector"] not in rel and rs == rs and rs is not None and rs > 0:
            return (f"trend is down but it has BEATEN the tape over the {htf} window "
                    f"(RS {rs:+.2f}%) -- a pullback in a leader, not a laggard")
        if r["sector"] in dn and r["sector"] not in rel:
            return (f"measured: CONFIRMED-down sectors went on to OUTPERFORM the tape "
                    f"({MEASURED['dn_conf']}, Positional backtest) -- reversion risk; read as "
                    "avoid-longs, not a short list")
        if r["sector"] in up and r["sector"] in rel:
            return (f"relative fill -- measured NO edge ({MEASURED['up_rel']} vs tape, "
                    "Positional backtest); only confirmed ↑ sectors led")
        if r["sector"] in dn and tag in mtf.SHORT_ANTI_PREDICTIVE:
            return (f"{tag} measured ANTI-predictive on shorts (a falling sector going quiet "
                    "is usually basing) -- avoid/exit list, not a short")
        return ""

    t["caution"] = t.apply(_caution, axis=1)
    t["pick"] = [_tag(s) for s in t["sector"]]
    t["tier"] = [("🧲 at level" if sr else "✓ trend") if s in confirmed
                 else ("near level" if sr else "relative") if s in rel else ""
                 for s in t["sector"]]
    t["why"] = t.apply(_why, axis=1)
    order = {s: i for i, s in enumerate(up)}
    order.update({s: 100 + i for i, s in enumerate(dn)})
    t["_o"] = [order.get(s, 1000) for s in t["sector"]]
    t = t.sort_values(["_o", "score"], ascending=[True, False]).drop(columns="_o")
    res.update({"ok": True, "lens": "sr" if sr else "trend", "up": up, "down": dn,
                "rel": sorted(rel),
                "up_confirmed": [s for s in up if s in confirmed],
                "down_confirmed": [s for s in dn if s in confirmed],
                "table": t.reset_index(drop=True),
                "n_ranked": int(ranked.sum()), "n_sectors": int(len(t))})

    # ── per-name leadership vs its own sector, over the HTF window ─────────────────
    sec_ret = dict(zip(t["sector"], t.get(f"ret_{htf}", pd.Series(np.nan, index=t.index))))
    chosen = set(up) | set(dn)
    stock = []
    for s in b.loc[b["sector"].isin(chosen), "symbol"]:
        if htf in _INTRA:
            f = intraday_src.get(s)
            rr = _window_ret(_resample(f, htf)) if f is not None else float("nan")
        else:
            f = daily_src.get(s)
            sp = None
            if f is not None and len(f) and s in gap.index:
                sp = float(f["close"].iloc[-1]) * (1 + float(gap[s]))
            rr = (_window_ret(live_weekly(f), sp) if htf == "1W"
                  else _window_ret(f.tail(config.SR_DAILY_LOOKBACK), sp)) \
                if f is not None else float("nan")
        sr_ = sec_ret.get(sec_of[s], float("nan"))
        stock.append({"symbol": s, "vs sec%": round(rr - sr_, 2) if rr == rr and sr_ == sr_
                      else np.nan})
    res["stock"] = pd.DataFrame(stock, columns=["symbol", "vs sec%"])
    return res


def _attach_sr(t: pd.DataFrame, sr_rows: list, htf: str, ltf: str, conf_tol_bps, conf_kind,
               live) -> pd.DataFrame:
    """Run the sector rows through live.add_setup (the stock S/R code, unchanged) and attach
    its confluence read: sr_conf (label), conf_gap (ATR from the agreeing level), sr_side
    (SUP / RES), sr_kind (SHELF / FLIP / MIXED), big_wall/big_gap (one frame up, context), and
    sup_gap / res_gap (nearest trigger-frame floor / ceiling in ATR -- used only to FILL)."""
    t = t.copy()
    for c, v in (("sr_conf", ""), ("conf_gap", np.inf), ("sr_side", ""), ("sr_kind", ""),
                 ("big_wall", ""), ("big_gap", np.inf), ("sup_gap", np.inf),
                 ("res_gap", np.inf)):
        t[c] = v
    if not sr_rows:
        return t
    sb = pd.DataFrame(sr_rows)
    a = live.add_setup(sb, ltf=ltf, htf=htf, conf_tol_bps=conf_tol_bps,
                       conf_kind=conf_kind, conf_any_side=True)
    if a is None or a.empty:
        return t
    a = a.set_index("sector")
    px = pd.to_numeric(a["ltp"], errors="coerce")
    atr = pd.to_numeric(a.get(f"sr_atr{ltf}"), errors="coerce")
    sup = pd.to_numeric(a.get(f"sr_sup{ltf}"), errors="coerce")
    res = pd.to_numeric(a.get(f"sr_res{ltf}"), errors="coerce")
    sg = ((px - sup) / atr).where((atr > 0) & (sup <= px))
    rg = ((res - px) / atr).where((atr > 0) & (res >= px))
    m = t["sector"]
    t["sr_conf"] = m.map(a["sr_conf"]).fillna("")
    t["conf_gap"] = pd.to_numeric(m.map(a["conf_gap"]), errors="coerce").fillna(np.inf)
    t["sr_side"] = m.map(a["_conf_side"]).fillna("")
    t["sr_kind"] = m.map(a["conf_kind"]).fillna("")
    if "big_wall" in a.columns:
        t["big_wall"] = m.map(a["big_wall"]).fillna("")
        t["big_gap"] = pd.to_numeric(m.map(a["big_gap"]), errors="coerce").fillna(np.inf)
    t["sup_gap"] = pd.to_numeric(m.map(sg), errors="coerce").fillna(np.inf).round(2)
    t["res_gap"] = pd.to_numeric(m.map(rg), errors="coerce").fillna(np.inf).round(2)
    t["_sr_tag_check"] = m.map(a["setup"])       # same synthesize via the stock path (sanity)
    return t


def _sr_chance(sr_rows: list, htf: str, ltf: str, conf_tol_bps, conf_kind, live,
               draws: int = 30) -> float:
    """How many sectors would stand on an 'agreeing' level BY CHANCE: each sector's higher-frame
    walls are swapped for another sector's, rescaled to this sector's price (the displaced-wall
    null config.SR_CONF_MEASURED uses for stocks), and the same add_setup test re-run. Measured
    2026-11-22 on the live board: Intraday real 39% vs chance 30-45% (no better than chance, for
    stocks too), BTST 44% vs 27%, Positional 6% vs 11% -- so the board must SAY this per read."""
    sb = pd.DataFrame(sr_rows)
    if len(sb) < 3:
        return float("nan")
    px = pd.to_numeric(sb["ltp"], errors="coerce").to_numpy()
    rng = np.random.default_rng(12345)                     # deterministic per read
    near = float(config.SR_CONF_NEAR_ATR)
    hits = []
    for _ in range(draws):
        p = rng.permutation(len(sb))
        if (p == np.arange(len(sb))).any():                # never a row's own walls
            p = np.roll(np.arange(len(sb)), 1 + int(rng.integers(len(sb) - 1)))
        d = sb.copy()
        for c in (f"sr_wall{htf}", f"sr_wallk{htf}"):
            if c not in sb.columns:
                continue
            col = []
            for i, j in enumerate(p):
                w, f = sb[c].iloc[j], (px[i] / px[j] if px[j] > 0 else np.nan)
                col.append([tuple([x[0] * f, *x[1:]]) for x in w]
                           if isinstance(w, list) and f == f else None)
            d[c] = col
        a = live.add_setup(d, ltf=ltf, htf=htf, conf_tol_bps=conf_tol_bps,
                           conf_kind=conf_kind, conf_any_side=True)
        hits.append(float((pd.to_numeric(a["conf_gap"], errors="coerce") <= near).sum()))
    return float(np.mean(hits))


def live_weekly(f: pd.DataFrame) -> pd.DataFrame:
    from . import live
    return live.weekly_frame(f)


def cached_read(board, setup_board, htf, ltf, scanned_at, live_bar: bool, sr: bool = False,
                conf_tol_bps: float | None = None, conf_kind: str | None = None) -> dict:
    """Memoised per (scan instant, frames, forming-bar mode): the read is a pure function of
    the pinned scan, so a filter click must never rebuild 25 sector indices."""
    key = (str(scanned_at), htf, ltf, bool(live_bar), len(board) if board is not None else 0,
           bool(sr), conf_tol_bps if sr else None, conf_kind if sr else None)
    hit = _MEMO.get(key)
    if hit is not None:
        return hit
    out = sector_read(board, setup_board, htf, ltf, scanned_at=scanned_at, live_bar=live_bar,
                      sr=sr, conf_tol_bps=conf_tol_bps, conf_kind=conf_kind)
    # Bounded LRU, not clear-all: with 🧲 on, every slider stop is a new key (10-15 s each);
    # wiping the whole memo at 8 made sliding back to a setting already read pay again.
    while len(_MEMO) >= 24:
        _MEMO.pop(next(iter(_MEMO)))
    _MEMO[key] = out
    return out


def gate(df: pd.DataFrame, read: dict) -> pd.DataFrame:
    """Keep a name only if its sector was picked AND its side does not fight the sector:
    LONG / no-side from an UP sector, SHORT / no-side from a DOWN sector. Adds `sec pick`
    and `vs sec%`. Safe to call repeatedly (the 5s tick re-derives `side` from live price)."""
    if df is None or df.empty or not read or not read.get("ok"):
        return df.iloc[0:0] if df is not None else df
    up, dn = list(read.get("up") or []), list(read.get("down") or [])
    side = df["side"] if "side" in df.columns else pd.Series("—", index=df.index)
    sec = df["sector"]
    if read.get("lens") == "sr":
        # 🧲 S/R LENS: the LEVEL decides the side, not the structure tag -- a stock on a floor
        # in a "↑ at support" sector is the candidate whatever its trend label. Here only the
        # sector membership is gated; the board's tab split (at SUPPORT -> LONG tab only from
        # ↑ sectors, at RESISTANCE -> SHORT tab only from ↓ sectors) applies the side rule.
        # A name standing on the OPPOSITE level (a ceiling inside an ↑-at-support sector, a
        # floor inside a ↓ one) is dropped: kept, it fell into the board's "left the level" tab,
        # which it never did. Judged on the PINNED scan-time side (_conf_side0) -- the live
        # `_conf_side` is blanked when price wanders off the level, and that name SHOULD stay
        # (it is what the "left the level" tab is for).
        lv = (df["_conf_side0"] if "_conf_side0" in df.columns else
              df["_conf_side"] if "_conf_side" in df.columns else pd.Series("", index=df.index))
        lv = lv.fillna("").astype(str)
        keep = (sec.isin(up) & (lv != "RES")) | (sec.isin(dn) & (lv != "SUP"))
    else:
        keep = (sec.isin(up) & (side != "SHORT")) | (sec.isin(dn) & (side != "LONG"))
    out = df[keep].copy()
    if out.empty:
        return out
    rel = set(read.get("rel") or [])
    out["sec pick"] = [(f"↑{up.index(s) + 1} {s}" if s in up else f"↓{dn.index(s) + 1} {s}")
                       + (" (rel)" if s in rel else "") for s in out["sector"]]
    st_ = read.get("stock")
    if st_ is not None and not st_.empty:
        out = out.drop(columns=["vs sec%"], errors="ignore").merge(st_, on="symbol", how="left")
        out.index = df[keep].index        # keep the caller's index (tabs split on it)
    elif "vs sec%" not in out.columns:
        out["vs sec%"] = np.nan
    return out


def describe(read: dict) -> str:
    if not read or not read.get("ok"):
        return "sector read unavailable"
    up = ", ".join(read["up"]) or "none"
    dn = ", ".join(read["down"]) or "none"
    return f"↑ {up}  ·  ↓ {dn}"
