"""
dashboard.py — the equity BTST decision board (Streamlit).

    streamlit run eqbtst/dashboard.py

HONEST SCOPE: this reads the EOD engine (Daily_Cash_Market archive, updated
post-market). It is a "as of last close" board, NOT a live intraday tape — live
Fyers ticks are Phase 2. The BTST signal is a CLOSE decision (act ~15:15-15:30),
so an EOD board is the correct surface for it. Long-only (short overnight is proven
dead). BUY = act tonight; HOLD = open position; SELL = exit an open long next
morning; AVOID = footprint seen but rejected by liquidity or the regime gate.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from eqbtst import (arb, config, data, fno, index_fno, index_mgmt, live, mtf, paper, paper_hz,
                    scalp, sector_leaders, sector_structure, sector_tilt, sector_view,
                    universe)

st.set_page_config(page_title="Equity BTST Board", layout="wide", page_icon="📊")

# ── make long column tooltips SCROLLABLE ──────────────────────────────────────────────
# Streamlit's help popup has no scrollbar: text longer than the popup is simply CLIPPED, with
# no indication that anything is missing. Several columns here carry the measured evidence for
# what they show (that is the point — a number with no provenance invites over-trust), so the
# tooltips are long and were being cut mid-sentence. Cap the height and let it scroll.
# Belt-and-braces: this targets a Streamlit internal test-id, so if a future version renames it
# the CSS silently stops applying — the tooltips are ALSO kept short enough to mostly fit, and
# the full text lives in an on-page expander that never depends on this working.
# The first attempt targeted only [data-testid="stTooltipContent"], which is Streamlit's WIDGET
# tooltip (the ⓘ beside a selectbox). A DATAFRAME column-header tooltip is a different element,
# so the rule never applied and long help text stayed clipped with no scrollbar. Cast wider and
# hit the generic ARIA/baseweb tooltip containers too — whichever one Streamlit is using, one of
# these matches. Still belt-and-braces: the help strings are also kept short enough to fit.
st.markdown("""<style>
div[data-testid="stTooltipContent"],
div[data-testid="stTooltipContent"] > div,
div[data-baseweb="tooltip"],
div[data-baseweb="popover"] div[role="tooltip"],
div[role="tooltip"]{
  max-height:24rem !important; overflow-y:auto !important;
  max-width:46rem !important; white-space:pre-wrap;
}
div[role="tooltip"] p{margin-bottom:.4rem;}
</style>""", unsafe_allow_html=True)


def _after_delivery(cols: list, timing: bool = False, sr: bool = False) -> list:
    """Right after `deliv trend` (user, 16 Dec 2026): `entered`, `at`, `since%` (when
    `timing` -- Structure rules, S/R toggle OFF), then `dn_age`, then `setup`.
    With `sr` (S/R toggle ON, user 17 Dec 2026): `conf_gap`, then the arrival clock --
    `entered` ('at level since'), `at`, `since%`, `at_bars` -- lead that block instead.
    A list without `deliv trend` is returned unchanged; columns not in it are not added."""
    lead = (("conf_gap", "entered", "at", "since%", "at_bars") if sr
            else ("entered", "at", "since%") if timing else ())
    want = lead + ("dn_age", "setup")
    shift = [c for c in want if c in cols]
    if "deliv trend" not in cols or not shift:
        return list(cols)
    rest = [c for c in cols if c not in shift]
    i = rest.index("deliv trend") + 1
    return rest[:i] + shift + rest[i:]


def _cols(df, cols):
    """Only the columns that actually exist, each ONCE — tolerates a stale cache / older board
    that predates a new column (e.g. 'entered'), so a missing column never crashes.

    DE-DUPLICATED, order-preserving (first mention wins). The column lists are assembled by
    concatenating conditional fragments, so the moment one fragment hoists a column to the
    front while another still declares it later, the name appears twice — and `df[[... twice
    ...]]` hands Streamlit a frame with two identical columns rather than raising. Caught when
    the S/R columns were promoted to lead the row while still sitting inside the shared
    structure block. Cheap to make impossible here instead of policing every list."""
    seen = set()
    return [c for c in cols
            if c in df.columns and not (c in seen or seen.add(c))]


# ── structure labels: the engine returns terse ENUMS (BREAKOUT_UP…); humans read glyph+word.
# The ENUM stays the underlying value everywhere (filter compares s{tf} == enum, columns store
# enum) — this map is DISPLAY ONLY: format_func on the dropdowns, and a cell rewrite in _fmt.
_STRUCT_LABEL = {
    "BREAKOUT_UP":   "🚀 Breakout ↑",
    "TREND_UP":      "📈 Uptrend",
    "CONSOLIDATION": "🌀 Coiling",
    "RANGE":         "↔️ Range",
    "TREND_DOWN":    "📉 Downtrend",
    "BREAKOUT_DOWN": "💥 Breakdown ↓",
    "n/a":           "—",
    "Any":           "Any (no filter)",
}
_STRUCT_COLS = ("s15m", "s1h", "s2h", "s4h", "s1D", "s1W", "structure")


def _struct_label(v):
    """Enum → friendly label for display; unknown/missing values pass through unchanged."""
    return _STRUCT_LABEL.get(v, v)


def _tally(shown, total, what="names", extra=""):
    """Footer under a table: how many rows you are LOOKING at vs how many exist upstream.
    A table that is capped or filtered otherwise reads as 'that is all there is' — the
    denominator is what stops a 12-row view being mistaken for a 12-name universe."""
    pct = f" · {shown / total * 100:.0f}% of universe" if total else ""
    same = shown == total
    body = (f"**{shown}** {what}" if same else f"showing **{shown}** of **{total}** {what}{pct}")
    return st.caption("Σ  " + body + (f"  ·  {extra}" if extra else ""))


def _fmt(df):
    """Render-time tidy-up. A name can sit in the timeframe list (it passed the tf verdict)
    while NEVER having fired the BTST footprint — so entered / at / since% are genuinely
    absent, not broken. Python's None then printed as the literal string 'None', which reads
    like a bug rather than an answer. Show '—' (nothing fired) and leave the numerics blank."""
    d = df.copy()
    if "entered" in d.columns:
        d["entered"] = d["entered"].where(d["entered"].notna(), "—")
    if "in_tab" in d.columns:
        d["in_tab"] = d["in_tab"].where(d["in_tab"].notna(), "—")
    # NULLABLE dtypes, not plain float. `pd.to_numeric` alone leaves numpy NaN, and this
    # Streamlit renders a NaN cell as the literal string "None" -- the exact thing the
    # em-dash above exists to prevent, just one column to the right. Reported from a
    # screenshot: `entered` read "—" while `at` and `since%` beside it read "None".
    # Float64/Int64 carry pd.NA, which crosses Arrow as a real null and renders BLANK,
    # while staying numeric so the column still sorts and formats.
    for c in ("at", "since%", "cvwap%", "rsCum%", "est_close", "vol×", "turn₹L", "wt%"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce").astype("Float64")
    for c in ("dn_age", "at_bars"):
        # Int64 (nullable), not float: a bar COUNT is an integer, and pd.NA crosses Arrow as a
        # real null. Left as a plain object column, the None on every row where the arrival
        # clock is off renders as the literal string "None" — the same defect the em-dash and
        # Float64 casts above exist to prevent, one column further right.
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce").astype("Int64")
    for c in _STRUCT_COLS:                                 # terse enum -> glyph+word (display only)
        if c not in d.columns:
            continue
        bcol = "bnd" + c                                  # s15m -> bnds15m (live ±band %)
        if bcol in d.columns:
            # append the LIVE, per-name band ±% to COIL/RANGE cells only (breakout/trend have
            # no meaningful 'band'). Volatility-driven, so it auto-scales across timeframes.
            d[c] = [
                _struct_label(v) + (f"  ±{b:.1f}%"
                                    if (v in ("CONSOLIDATION", "RANGE")
                                        and isinstance(b, (int, float)) and pd.notna(b))
                                    else "")
                for v, b in zip(d[c], d[bcol])
            ]
        else:
            d[c] = d[c].map(_struct_label)
    if "setup" in d.columns:                               # tag -> icon + tag (display only)
        # SHOW THE DIRECTION ON THE TAG. "WITH-TREND CONTINUATION" alone is ambiguous — it is a
        # LONG in an uptrend and a SHORT in a downtrend (the tag is direction-agnostic; `dir`
        # decides the side). A user reading it on the SHORT tab could not see it meant a
        # DOWNTREND continuation. Same for COIL AT THE EXTREME / EXTENDED / PULLBACK. Append the
        # HTF trend arrow from `dir` (↑ up, ↓ down) so the tag reads unambiguously; NONE-dir
        # tags (squeeze, drift, range, trap) get no arrow. RANGE-TOP/FLOOR BREAK carry their
        # own direction inherently and the arrow just reinforces it.
        _dirs = d["dir"].tolist() if "dir" in d.columns else [None] * len(d)
        _arrow = {"UP": " ↑", "DOWN": " ↓"}
        d["setup"] = [
            (f"{mtf.TAG_ICON.get(v, '')} {v}{_arrow.get(dv, '')}".strip()
             if isinstance(v, str) else "—")
            for v, dv in zip(d["setup"], _dirs)]
    if "headroom" in d.columns:
        # CLEAR ROAD IS AN ANSWER, AND IT WAS RENDERING AS AN EMPTY CELL. The scan stores
        # +inf when there is NO multi-touch wall overhead, precisely so that "nothing above
        # you" stays distinguishable from "not computed" (see the inf comment in live._set).
        # A NumberColumn then printed inf as blank -- identical to a missing value -- so the
        # column's own tooltip promised a symbol the table could never show. Measured 51 of
        # 243 names on the BTST preset, i.e. 21% of the board, silently ambiguous. Rendered
        # as text so the distinction survives to the screen.
        _hv = pd.to_numeric(d["headroom"], errors="coerce")
        d["headroom"] = ["∞ clear" if np.isinf(v) else ("—" if pd.isna(v) else f"{v:.2f}")
                         for v in _hv]
    if "big_gap" in d.columns:                             # same inf treatment as headroom
        _bg = pd.to_numeric(d["big_gap"], errors="coerce")
        d["big_gap"] = ["∞" if np.isinf(v) else ("—" if pd.isna(v) else f"{v:.2f}") for v in _bg]
    if "conf_gap" in d.columns:
        # inf here means "no level BOTH frames agree on, on the side this trade needs" — an
        # answer, not a missing value, same distinction headroom and big_gap carry. Rendered
        # as an em-dash rather than ∞ because the honest reading is "nothing aligned", not
        # "clear road": an absent confluence says nothing about what is overhead.
        _cg = pd.to_numeric(d["conf_gap"], errors="coerce")
        d["conf_gap"] = ["—" if (pd.isna(v) or np.isinf(v)) else f"{v:.2f}" for v in _cg]
    return d

# ── hover tooltips: what each column is + WHY it matters ───────────────────────
LIVE_COLS = {
    "symbol": st.column_config.TextColumn("symbol", help="NSE F&O stock (cash, no theta).", pinned=True),
    "bar": st.column_config.TextColumn("bar", help="Is the CURRENT candle on your selected timeframe still forming? ⏳ forming = the bar has NOT closed yet, so clr/structure/RSI can still CHANGE — the signal can REPAINT and may look different at the bar's close (on 4h that's 13:15 or 15:30). ✓ closed = the bar is done; that read is final. A trigger fired mid-candle is provisional until the bar closes."),
    "est_close": st.column_config.NumberColumn("est_close", help="ESTIMATE OF THE OFFICIAL CLOSING PRICE — this is the number the decision is judged on, not the LTP. NSE does NOT close at the last traded price: the official close is the VOLUME-WEIGHTED AVERAGE of all trades in the final 30 minutes (15:00-15:30), and THAT is what the EOD archive stores and what the 8-year backtest gated on. Measured on 38,099 stock-days: the last-30-min VWAP tracks the official close to 1.6 bps, while the 15:30 last-traded price is off by 14.8 bps. So from 15:00 onward, clr / day% / cvwap% are recomputed on this estimate — judging them on the LTP would evaluate a DIFFERENT price than the one that was validated. Blank before 15:00 (no closing window yet, so the LTP stands and the board is a forecast).", format="%.2f"),
    "at": st.column_config.NumberColumn("at", help="The PRICE when the footprint fired (the 'entered' bar's close). Paired with since%, it tells you what the name has done since it triggered. NOTE: this is NOT your entry — the validated BTST entry is at the CLOSE (15:15-15:25), not at the trigger.", format="%.2f"),
    "since%": st.column_config.NumberColumn("since%", help="Move SINCE the footprint fired = (ltp / trigger-price - 1). POSITIVE = the name has HELD or EXTENDED since it triggered (the footprint is persisting — higher conviction). NEGATIVE = it has FADED since firing (the move is decaying; it may not hold into the close, and a name that fades back below VWAP loses the path-signature leg). IMPORTANT: this is NOT profit and NOT your P&L — you do not enter at the trigger. The BTST entry is near the CLOSE. Treat since% as a signal-QUALITY read (is it holding?), never as a return you captured.", format="%.2f"),
    "entered": st.column_config.TextColumn("entered", help="WHEN THE TRADE TRIGGERED — the wall-clock time (5-min resolution) the footprint FIRST fired today, INDEPENDENT of the timeframe you picked. If it fires at 12:30 while the 4h candle (09:15→13:15) is still forming, this reads 12:30 — not 09:15 or 13:15. The timeframe governs the structure/RSI/levels lens; the trigger is a clock event. (Qualification time, NOT the candle/scan timestamp.) Replay & the timeframe scans compute it CAUSALLY — the HH:MM the footprint first FORMED (up ≥1% AND closing the running session in the top of its range AND above session VWAP). The Live 5s snapshot has no intraday bars, so there it is FIRST-SEEN — the wall-clock time our scanner first saw the name qualify (accurate if the board ran from the open; later if you started the dashboard mid-session). Earlier + still holding = footprint persisted = higher conviction; just entered near the close = fresher/less proven.\n\n**WHAT ACTUALLY STAMPS IT.** Only names standing at **BTST-CARRY** or **FORMING** (long), or **SHORT**/**WEAK** (short). FORMING = **4 of the 5** validated legs; BTST-CARRY = **all 5** plus trailing delivery, liquidity and the close window. The five legs: strong close (clr), up on the day, volume pace, PERSISTENT relative strength (the cumulative read, not a one-day burst), and closed above session VWAP (the path signature — trended-and-held, not spiked-and-faded).\n\n**BEING UP IS NOT ENOUGH — IT IS 4 OF 5.** The biggest day% on the board can show a dash while a smaller mover stamps, because it is failing volume, RS-persistence or the VWAP path. That is the column working, not a glitch.\n\n**BEFORE 15:10 THIS COLUMN IS STRUCTURALLY SPARSE.** BTST-CARRY has a hard near-close gate, so every stamp on a morning board is FORMING — and the day-return and volume legs are the hardest to fill in the first hour. A 10:45 board showing two stamps against ten listed names is the EXPECTED shape, not a fault. The column fills through the session and only means what it says near the close.\n\nA DASH (—) means the validated footprint has NOT fired for this name today — it is in the timeframe list because it passed the (unvalidated) tf verdict, not because it formed the BTST footprint. Most often it is the VOLUME leg that fails: a name can be up 2.5%, closing strong and above VWAP on merely ordinary volume — price without participation is not accumulation. Those rejected names were measured over 8 years: 1,235 of them, worth −0.1bps. A coin flip. The dash is the signal protecting you from a chart pattern that pays nothing."),
    "time": st.column_config.TextColumn("time", help="The candle the signal is on, as open→close (e.g. 13:15-15:15 = the 2h candle spanning 13:15 to 15:15). IMPORTANT: an intraday signal only CONFIRMS at the candle's CLOSE — during a live session the current candle is still forming and the signal can repaint until it closes. Live snapshot = scan time; replay = last bar at/before your cut."),
    "sector": st.column_config.TextColumn("sector", help="Canonical sector — used for the concentration cap (≤2 names/sector, so many longs in one sector aren't one macro bet)."),
    "sector tilt": st.column_config.TextColumn(sector_view.HEADER, width="large",
                                               help=sector_view.HELP + sector_tilt.HELP),
    "sec pick": st.column_config.TextColumn("sec pick", help="🏭 SECTOR-BASED SELECTION only. Which picked sector put this name on the list, and its rank: ↑1..↑4 = the top UP sectors, ↓1..↓4 = the top DOWN sectors, read on the SAME two frames and SAME structure rules as the names (an equal-weight synthetic sector index). A LONG can only come from an ↑ sector, a SHORT only from a ↓ sector. UNVALIDATED context — the measured sector call is `sector tilt`."),
    "vs sec%": st.column_config.NumberColumn("vs sec%", help="🏭 Leadership inside the sector: this name's % move over the HIGHER frame's 20-bar window MINUS its sector index's move over the same window. Positive = it is LEADING its sector (what a long in an ↑ sector wants); negative = LAGGING (what a short in a ↓ sector wants). Daily-based frames include today's live move.", format="%+.2f"),
    "ltp": st.column_config.NumberColumn("ltp", help="Last-traded price (Fyers) — LIVE, refreshed every 5s from one batch quote, on the live-snapshot board AND on the structure-scan tabs. In the TIMEFRAME tables a two-tier refresh runs: the price and everything cheap that hangs off it (day%, RS%, bar_clr, vs_vwap%, entry/stop/T1/T2, and the LONG/AVOID verdict itself) all re-derive on the live price every 5s. Only the CANDLE-derived columns (structure, RSI, tone) stay as-of the last scan — they need ~70 /history calls and only change when a BAR CLOSES anyway (on 4h, twice a day). Their age is stamped above the table; ↻ refresh to re-pull the candles.", format="%.2f"),
    "day%": st.column_config.NumberColumn("day%", help="Return vs previous close. The signal wants demand in control (≥ +1%).", format="%.2f"),
    "s15m": st.column_config.TextColumn("15m", help="Structure on 15-MINUTE bars (Kaufman efficiency over the last ~20 bars ≈ 5 hours). The fastest, noisiest frame — repaints until each 15m bar closes. Computed from one 15-min fetch (~20 days), NOT a separate API call per timeframe."),
    "s1h": st.column_config.TextColumn("1h", help="Structure on 1-HOUR bars (~20 bars ≈ 3 sessions), resampled locally from the same 15-min fetch. Includes today's forming bar → can repaint until it closes."),
    "s2h": st.column_config.TextColumn("2h", help="Structure on 2-HOUR bars (~20 bars ≈ 7 sessions), resampled from the 15-min fetch. Includes the forming bar → can repaint."),
    "s4h": st.column_config.TextColumn("4h", help="Structure on 4-HOUR bars (~20 bars ≈ 10 sessions; NSE's 6h15m session = 2 bars/day, 09:15–13:15 + a partial to 15:30). The big intraday frame. Includes the forming bar → can repaint until 13:15/15:30."),
    "s1D": st.column_config.TextColumn("1D", help="Structure on DAILY bars (last ~60 daily bars from the EOD archive). THROUGH THE LAST CLOSE — leak-free and it cannot repaint intraday, but it does not see today's bar yet. In the sister index project, Daily×Weekly BREAKOUT-from-tight-base was the one MTF pattern that survived validation — intraday MTF alignment has no such evidence and stays context."),
    "s1W": st.column_config.TextColumn("1W", help="Structure on WEEKLY bars (daily archive resampled W-FRI, ~20 weeks ≈ 5 months). The slowest frame — the regime this stock lives in. Through the last close; the current week's bar is still forming until Friday. Classic MTF read: trade in the direction of 1W/1D, time with the intraday frames — but remember the intraday lane itself is −5bps; this is tape-reading context, not a validated signal."),
    "clr": st.column_config.NumberColumn("clr", help="Close Location in Range = (close−low)/(high−low). ≥0.70 = closing strong, buyers held into the bar. Core of the accumulation footprint.", format="%.2f"),
    "character": st.column_config.TextColumn("character", help="Candle shape: marubozu_bull (strong body, best), hammer (demand rejected lows), shooting_star (supply capped highs, avoid), doji (indecision), strong/weak_close."),
    "body": st.column_config.NumberColumn("body", help="Signed body fraction of range. Positive & large = conviction green candle.", format="%.2f"),
    "vol×": st.column_config.NumberColumn("vol×", help="VOLUME PACE — is this name on pace for an N× volume day vs its own 20-day median? ≥2× required. THIS IS THE HEAVIEST-LIFTING LEG IN THE SIGNAL. Measured over 8 years: WITH the ≥2× gate = 748 trades, +20.2bps, 56% win. WITHOUT the volume leg = 1,983 trades, +7.6bps — you trade 2.6× more often for a THIRD of the return. And the names it REJECTS (every other leg passing, only volume failing) = 1,235 trades worth −0.1bps. Worthless. A coin flip. WHY: price is what people are willing to SHOW you; volume is what they are willing to PAY. A stock can drift up 2.5%, close at its high and sit above VWAP on a thin book — on a chart it looks identical to accumulation. It is not. INSTITUTIONS CANNOT BUY QUIETLY: moving real size MUST leave a volume footprint. No surge means no institution was there — you are looking at a chart pattern, not a footprint. This leg is what separates 'a stock went up' from 'someone with real money bought it'. TIME-NORMALISED so 2.0 means the same at any hour: the raw cumulative-volume/median is mechanically tiny early (only ~4% of a day's volume has traded by 09:15, ~35% by 11:00), so a genuine 2× day would read 0.27 at 09:30 and the gate could never pass before ~15:00. Dividing by the elapsed-volume fraction fixes that. At/after 15:25 the fraction is 1.0, so this EQUALS the raw ratio — the validated close decision (and the 8yr backtest) is unchanged. Blank = no volume yet (pre-open / market closed).", format="%.2f"),
    "RS%": st.column_config.NumberColumn("RS%", help="Relative strength vs Nifty today (stock% − index%). >0 = outperforming the market; persistent RS-leaders carry the overnight edge.", format="%.2f"),
    "delivTr": st.column_config.NumberColumn("delivTr", help="TRAILING delivery% (3-day avg through yesterday) from the EOD archive — the LEAK-FREE accumulation leg, known live at the close. ≥60 required for BTST-CARRY (a real footprint, not just price-action FORMING).", format="%.1f"),
    "book": st.column_config.TextColumn("book", help="THE RISK LAYER — is this name actually in tonight's book? '✓ TAKE' = it survived the sector cap (max 2 per sector, so five banks aren't one macro bet) and the top-5 cap, and is sized by the self-calibrator. '✗ capped' = it IS a valid BTST-CARRY signal, but it was dropped by the concentration cap or fell outside the top-5 by conviction. Only BTST-CARRY names get a book verdict. This board is what you act on at 15:10-15:30, so the book is constructed HERE, at the moment of the decision."),
    "wt%": st.column_config.NumberColumn("wt%", help="Portfolio weight — equal-weight across the selected names, SCALED by the self-calibration size multiplier (currently 0.30 = start small). Weights sum to the multiplier, not to 100%: the rest is CASH. 0 = capped out of the book, or the calibrator says stand aside.", format="%.1f"),
    "turn₹L": st.column_config.NumberColumn("turn₹L", help="TODAY's turnover in ₹ lacs (volume × price). Must be ≥2000 (₹20cr) for BTST-CARRY — the realism floor, so a fill is actually achievable without moving the price. IMPORTANT: this is TODAY's turnover, not yesterday's. A footprint day carries a 2× volume surge, so gating on yesterday's turnover was silently dropping 23% of validated signals — and the BEST ones (+29.3bps).", format="%.0f"),
    "rsCum%": st.column_config.NumberColumn("rsCum%", help="PERSISTENT relative strength — the 10-day CUMULATIVE RS vs Nifty (sum of daily stock−index returns), not a one-day burst. This is the VALIDATED leg: a name that has led the index for ~10 sessions carries the overnight edge; a one-day-burst laggard decays from ~+30bps to ~+19bps. Must be > 0.", format="%.2f"),
    "cvwap%": st.column_config.NumberColumn("cvwap%", help="PATH SIGNATURE — how far above the session VWAP the name is trading (%). ≥0.5% required. This separates a stock that TRENDED UP AND HELD (real accumulation) from one that SPIKED AND FADED back to VWAP (distribution into strength). A validated leg: it lifts net +26→+30bps, win 57→61%, and flips the losing 2025 year from −11.6 to +6.2. Blank = session VWAP not fetched (that leg is NOT met — no free pass).", format="%.2f"),
    "btst": st.column_config.TextColumn("btst", help="Footprint readiness x/5 — the EXACT legs the 8-year backtest was validated on: strong close (clr≥0.70) · up≥1% · volume pace≥2× · PERSISTENT 10-day RS>0 · PATH-SIGNATURE (≥0.5% above session VWAP). BTST-CARRY additionally requires trailing delivery ≥60 (delivTr), the regime gate, and the 15:10–15:30 close window. Proven identical to features.signal_mask over 474,315 rows / 8 years — so a name shown here is a name the backtest actually blessed. THE LEGS ARE NOT EQUAL. The VOLUME leg does the heaviest lifting: drop it and the edge collapses from +20.2 to +7.6bps. DELIVERY is the leg that fails most often in practice — plenty of names reach 5/5 on price and volume, then die on delivTr < 60. Strong price with weak delivery is churn, not accumulation: the shares changed hands but nobody kept them."),
    "exp_ON": st.column_config.TextColumn("exp_ON", help="Expected overnight drift IF the footprint holds (full-footprint historical average, gross — NOT a per-name forecast). Exit next-morning strength."),
    "entry": st.column_config.NumberColumn("entry", help="Suggested entry ≈ LTP. RISK GEOMETRY, not a forecast.", format="%.2f"),
    "stop": st.column_config.NumberColumn("stop", help="Protective stop = 1×ATR below (or below day-low if tighter). Defines your risk.", format="%.2f"),
    "t1": st.column_config.NumberColumn("t1", help="Target 1 = +1×ATR. An ATR-sized move, for trade management — not a predicted price.", format="%.2f"),
    "t2": st.column_config.NumberColumn("t2", help="Target 2 = +2×ATR. Stretch/runner target.", format="%.2f"),
    "risk%": st.column_config.NumberColumn("risk%", help="Distance to stop as % of price = position risk. Size so a name's stop-out is survivable.", format="%.2f"),
    "atr%": st.column_config.NumberColumn("atr%", help="Daily ATR as % of price = how much this name typically moves. Bigger = wider stops/targets.", format="%.2f"),
    "band_lo": st.column_config.NumberColumn("band_lo", help="Lower bound of the ~68% expected next-day CLOSE band (close − 0.6×ATR). Where price is LIKELY to be — a calibrated range, not a target.", format="%.1f"),
    "band_hi": st.column_config.NumberColumn("band_hi", help="Upper bound of the ~68% expected next-day CLOSE band (close + 0.6×ATR).", format="%.1f"),
    "action": st.column_config.TextColumn("action", help="BTST-CARRY = near close the full footprint holds → SHIFT this intraday name to an overnight hold (next-day move expectable; exit next-AM; delivery confirms at close). FORMING = footprint building earlier in the day. NEUTRAL = watch. AVOID = weak close / down / illiquid / regime-off. No SELL — short overnight is proven dead (20% win)."),
}


@st.cache_data(ttl=30)
def _last_date():
    return data.last_trading_date()


# ── sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("Equity BTST")
# The archive can be transiently unavailable — the DCM dashboard holds DuckDB read-write
# (many-readers-OR-one-writer), or the nightly sync is mid-write. data._connect already
# raises a plain-English RuntimeError; catch it HERE so the page shows that guidance as a
# clean banner instead of a Python traceback with an "Ask ChatGPT" button. Retry a couple
# of times first — a sync lock clears in seconds.
last = None
for _try in range(3):
    try:
        # A statement, not `x() if _try else None`: Streamlit's "magic" renders the value of
        # any bare expression, and that one is None on the first pass -- it printed a stray
        # "None" pill at the top of EVERY page.
        if _try:
            _last_date.clear()                # bypass the cached exception on retry
        last = _last_date()
        break
    except Exception as _e:
        _err = _e
        if _try < 2:
            import time as _t
            _t.sleep(1.0)
if last is None:
    st.error(str(_err))
    st.caption("This board only READS the archive — it never writes to it. The moment the "
               "other process releases the file, hit **↻ refresh** (top-left) and the board "
               "loads. Nothing here is broken.")
    if st.button("↻ retry now"):
        st.cache_data.clear()
        live.clear_universe_cache()
        sector_tilt.clear_cache()
        sector_view.clear_cache()
        fno.clear_cache()
        arb.clear_cache()
        scalp.clear_cache()
        sector_leaders.clear_cache()
        st.rerun()
    st.stop()
    # st.stop() only raises inside a real script-run context. Imported (tests, tooling) it is
    # a no-op and execution FALLS THROUGH to `last.date()` below, which then dies with a bare
    # `AttributeError: 'NoneType' has no attribute 'date'` four lines from the actual cause.
    # Re-raise so the lock names itself wherever this module is loaded.
    raise RuntimeError(str(_err))
# ── LANE ↔ URL. Every lane has its own address (?lane=index etc.) so two lanes can sit in two
# browser tabs: each tab is its own Streamlit session, the radio in one never moves the other.
# A radio button is not a link, so Ctrl+click on it can never open a tab -- the "open in a new
# tab" links under it are real <a href>s. The URL follows the radio too, so a browser refresh,
# a bookmark or "Duplicate tab" lands on the lane you were on instead of jumping back to BTST.
# Data cost of a second tab: the Fyers reads sit behind st.cache_data / live's own memos, which
# every session on this server shares, and Index Management makes no Fyers calls at all.
# The BTST (overnight) footprint page was removed 15 Dec 2026 at the user's request -- they
# trade from the Intraday page and its trade horizons only. An old ?lane=btst bookmark falls
# back to Intraday. The engine behind it (screen / ledger / cli emit-reconcile) is untouched.
LANES = {"intraday": "Intraday", "replay": "🎬 Replay (practice)",
         "sectors": "🏭 Sector Leaders (5–10d)",
         "arbitrage": "🧮 Arbitrage", "paper": "📝 Paper trade (R)",
         "index": "🏛️ Index Management", "indexfno": "📊 Index F&O Management"}
_LANE_OF = {v: k for k, v in LANES.items()}


def _lane_from_url() -> str:
    """The lane named in ?lane=..., or Intraday. Unknown / repeated / odd-case values fall back
    instead of raising -- a hand-typed or stale bookmark must still open the board."""
    raw = st.query_params.get_all("lane")
    slug = (raw[-1] if raw else "").strip().lower()
    return LANES.get(slug, LANES["intraday"])


def _lane_to_url() -> None:
    # only the lane key is touched: any other query parameter on the URL is left alone
    st.query_params["lane"] = _LANE_OF.get(st.session_state["tf_lane"], "intraday")


if "tf_lane" not in st.session_state:            # once per tab: the URL decides the start lane
    st.session_state["tf_lane"] = _lane_from_url()
tf = st.sidebar.radio("Timeframe", list(LANES.values()), key="tf_lane",
                      on_change=_lane_to_url)
if st.query_params.get("lane") != _LANE_OF[tf]:  # first load / bad value: show the real lane
    st.query_params["lane"] = _LANE_OF[tf]
st.sidebar.markdown(
    "<div style='font-size:0.8rem;opacity:0.75;margin:-0.4rem 0 0.6rem 0'>Open in a new tab: "
    + " · ".join(f"<a href='?lane={k}' target='_blank' rel='noopener'>{lbl}</a>"
                 for k, lbl in (("intraday", "Intraday"), ("index", "Index Mgmt"),
                                ("indexfno", "Index F&O"),
                                ("sectors", "Sectors"), ("replay", "Replay"),
                                ("arbitrage", "Arbitrage"), ("paper", "Paper")))
    + "</div>", unsafe_allow_html=True)
# Index Management capture starts with the board, not with the page: in market hours it logs
# all four indices from NSE (zero Fyers calls) so the session trend exists from the open even
# if that lane is never clicked. Returns at once when already running; never raises.
# Only inside a real Streamlit run: tests import this module for its helpers (test_core does
# `from eqbtst import dashboard`), and an import used to start BOTH pollers for real -- NSE calls
# from a test run, the live writer locks taken from the running board, and a sweep thread
# racing test_index_mgmt (7 Nov 2026).
if st.runtime.exists():
    try:
        index_mgmt.ensure_poller()
    except Exception:                                        # noqa: BLE001
        pass
    try:                             # index option chains: same NSE feed, its own writer lock
        index_fno.ensure_poller()
    except Exception:                                        # noqa: BLE001
        pass
date = st.sidebar.date_input("As-of close", value=last.date(),
                             max_value=last.date())
if st.sidebar.button("↻ refresh"):
    st.cache_data.clear()
    # Index Management reads NSE through its own background session; clearing caches never
    # reached it, so a stuck session stayed stuck through any number of clicks.
    try:
        index_mgmt.request_refresh()
        index_fno.request_refresh()
    except Exception:                                        # noqa: BLE001
        pass
    live.clear_universe_cache()      # also drop the EOD universe cache (picks up a new sync)
    sector_tilt.clear_cache()        # lru_cache is invisible to st.cache_data.clear()
    sector_leaders.clear_cache()
    sector_view.clear_cache()
    fno.clear_cache()
    arb.clear_cache()
    scalp.clear_cache()
test_mode = st.sidebar.checkbox("🧪 Test mode (show live board off-hours)", value=False,
                                help="Bypass the market-closed gate so you can exercise the "
                                     "UI now. Off-hours Fyers data is UNRELIABLE (indicative "
                                     "prices, junk volume) — for layout/flow testing only.")

# ── self-calibration panel (learns the KNOB, signal stays LOCKED) ───────────────
try:
    from eqbtst import calibrate as _cal

    @st.cache_data(ttl=3600)
    def _calib_now():                    # cache: never block the sidebar on a full backtest
        return _cal.calibrate()

    _cs = _cal.load_state()
    if _cs is None:                      # never run in the nightly loop yet — compute once, cached
        _cs = _calib_now()
    with st.sidebar.expander("🎛️ Self-calibration (size knob)", expanded=True):
        _mult = _cs["size_multiplier"]
        _emoji = "🟢" if _mult >= 0.8 else ("🟡" if _mult > 0 else "🔴")
        st.metric("Size multiplier", f"{_emoji} {_mult:.2f}",
                  help="Learned from the paper/live ledger, Bayesian-shrunk to the backtest "
                       "prior. Only CUTS below 1.0 when live underperforms; never levers above "
                       "backtest. 0 = stand aside (edge negative or decayed). The SIGNAL is "
                       "locked — this tunes SIZE only.")
        st.caption(f"posterior net-edge **{_cs['posterior_net_bps']:+.1f}bps** "
                   f"(±{_cs['posterior_sd_bps']:.0f}) · prior {_cs['prior']['mu0']:+.1f} · "
                   f"n={_cs['n_closed']} · {_cs['trust']}")
        st.caption(f"effective cost {_cs['cost']['effective_cost_bps']:.0f}bps "
                   f"({_cs['cost']['note']})")
        if _cs["decayed"]:
            st.warning("⚠ DECAY — edge underperforming; size forced to 0.")
except Exception as _e:
    st.sidebar.caption(f"calibration unavailable: {_e}")


# ── arbitrage spreads (CONTEXT — nothing here is wired to a decision) ──────────
# Deliberately NOT a menu of arbitrage strategies. The classic list was triaged against
# what an Indian retail cash account can execute and what this archive can compute, and
# almost none of it survives -- cash-and-carry nets ~2.6% annualised after Securities
# Transaction Tax and physical settlement, the reverse leg needs an overnight cash short
# India does not offer retail, and ETF-NAV / ADR / convertible / merger arb are either
# Authorised-Participant-only or have no data here. The reasoning, with the measured
# numbers behind every claim, lives in the arb.py module docstring. What is left is the
# CARRY SPREAD, read as a confirmation on the cash footprint rather than traded.
try:
    _mk = arb.market(date)
    with st.sidebar.expander("🧮 Arbitrage spreads (context)", expanded=False):
        _na = _mk["nifty_ann"]
        if _na == _na:                       # not NaN
            _e2 = "🟢" if _na >= 4 else ("🟡" if _na >= 0 else "🔴")
            st.metric("Cost of carry (Nifty)", f"{_e2} {_na:+.1f}%",
                      help=arb.HELP_MARKET)
            st.caption(f"{_mk['pctile']:.0f}th percentile of the last 2 years · "
                       f"median +6.2% · negative on only 5.8% of sessions")
        if _mk["roll_med"] == _mk["roll_med"]:
            st.caption(f"roll (near→next) **{_mk['roll_med']:+.1f}%** — the lending rate. "
                       f"Measured null as a signal (t +1.5); weather, not forecast.")
        if _mk["n"]:
            st.caption(f"⚠️ **{_mk['n_exdiv']} of {_mk['n']}** names carry a likely pending "
                       f"**ex-dividend** — their overnight gap averages −1.2bps against "
                       f"+8.4bps for the rest. Flagged in the `carry` column.")
        if _mk["stale_days"]:
            st.warning(f"F&O bhavcopy is **{_mk['stale_days']}d** behind "
                       f"({_mk['asof']:%d %b}) — carry is that stale.")
        st.caption("✅ in `carry` = top carry quintile — a **tie-breaker, not a trigger**. "
                   "With the close-strength footprint it measured **+20.9bps** overnight "
                   "(t +5.9) against **+10.2bps** for close-strength alone. Real ordering, "
                   "but **no combination clears the 22bps cost floor**. Prefer ✅ among names "
                   "the engine already picked; never open one because of it. "
                   "**Nothing here filters the board.**")
        st.info("📄 Full triage of all 21 classic arbitrages, the per-name carry board and "
                "the evidence behind these numbers → switch **Timeframe** to "
                "**🧮 Arbitrage**.")
except Exception as _e:
    st.sidebar.caption(f"arbitrage spreads unavailable: {_e}")


def render_price_band():
    """Compact price-band filter row, right-aligned above the table.

    Defaults come from config.PRICE_MIN_DEFAULT / PRICE_MAX_DEFAULT — a position-SIZING
    preference, so it belongs to the user, not to a measurement. Set them there.

    What the code owes you is VISIBILITY, not a decision: the band cuts BEFORE the structure
    logic, so it silently decides what the horizon dropdown may even consider. Measured on a
    243-name board, a Rs900 cap removed 137 names (56%) including RELIANCE / ICICIBANK / INFY
    and took LONG candidates from 9 to 2. Perfectly reasonable if the cap reflects real
    sizing; a trap only when forgotten. So the board always states the cut and the count."""
    sp, c1, c2 = st.columns([6, 1, 1])
    sp.markdown("**Price band (₹)** — sizing filter, off by default (Max 0 = no limit) →")
    c1.number_input("Min ₹", min_value=0.0, value=float(config.PRICE_MIN_DEFAULT),
                    step=50.0, key="price_min")
    c2.number_input("Max ₹ (0 = all)", min_value=0.0, value=float(config.PRICE_MAX_DEFAULT),
                    step=50.0, key="price_max")


def price_filter(df, col):
    """Keep rows whose price column is within the sidebar min/max band."""
    lo = st.session_state.get("price_min", 0.0)
    hi = st.session_state.get("price_max", 1e9) or 1e9
    if df.empty or col not in df.columns:
        return df
    return df[(df[col] >= lo) & (df[col] <= hi)]


# ── sector-tilt context column ────────────────────────────────────────────────────────
# WHICH CLOSE THE TILT IS READ AS-OF, per lane. This is the leakage contract, not a
# convenience: the tilt must be built from the last close that had ACTUALLY PRINTED at the
# decision instant. The EOD board decides ON a close, so it reads that same close (aligned).
# The live intraday board decides DURING a session that has not closed, so it reads the last
# COMPLETED close. Replay does the same relative to the replayed date — never that date's own
# close, which would feed the session's outcome back into a decision taken inside it.
_ASOF_EOD = pd.Timestamp(date)          # BTST tab: the signal close itself
_ASOF_LIVE = last                       # intraday: the last completed close (today has not closed)


def render_tilt_help():
    """The full `sector tilt` explainer, on the page rather than in a tooltip.

    A hover popup cannot be relied on for this: Streamlit clips it, and the clipped part is the
    honesty section (relative-not-absolute, UW-is-not-a-short, measured-and-it-does-not-help) —
    precisely the part that must not be the part you never see. No key needed: an expander is
    not a stateful widget, so the same label may appear in more than one lane."""
    with st.expander("🧭 What the **sector tilt** column means (and what it does NOT mean)"):
        st.markdown(sector_tilt.HELP_FULL)


def _render_sector_panel(read: dict, P: dict) -> None:
    """🏭 The sector table behind Sector-based selection: every sector's own HTF x LTF read,
    which four went UP / DOWN and -- for every one that did not -- WHY not. A picked list with
    no visible reasoning cannot be argued with, and arguing with it is the point."""
    htf, ltf = P["htf"], P["ltf"]
    t = read["table"].copy()
    up, dn = read["up"], read["down"]
    # DCM's measured 1-2 week tilt, beside -- never merged into -- this read.
    try:
        _tl, _ = sector_tilt.sector_tilt(_ASOF_LIVE)
        t["DCM tilt"] = [sector_tilt.badge(_tl.loc[s] if s in _tl.index else None)
                         for s in t["sector"]]
    except Exception:                                               # noqa: BLE001
        t["DCM tilt"] = "—"
    t["setup"] = [f"{mtf.TAG_ICON.get(x, '')} {x}".strip() for x in t["setup"].astype(str)]
    for c in (f"s_{htf}", f"s_{ltf}"):
        if c in t.columns:
            t[c] = t[c].map(_struct_label)
    t["L / S of n"] = [f"{a} / {b} of {n}" for a, b, n in zip(t["n_long"], t["n_short"],
                                                               t["names"])]
    view = t.rename(columns={f"s_{htf}": f"{htf} (HTF)", f"s_{ltf}": f"{ltf} (LTF)",
                             "rs_htf": f"RS {htf}%", "rs_ltf": f"RS {ltf}%",
                             "fresh": "readable"})
    view = view.rename(columns={"today%": "day%"})
    _sr = read.get("lens") == "sr"
    if _sr:
        view = view.rename(columns={"sr_conf": "level (both frames)", "conf_gap": "at (ATR)",
                                    "sup_gap": "floor (ATR)", "res_gap": "ceiling (ATR)",
                                    "big_wall": "one frame up"})
        for c in ("at (ATR)", "floor (ATR)", "ceiling (ATR)"):
            if c in view.columns:
                view[c] = pd.to_numeric(view[c], errors="coerce").replace([np.inf], np.nan)
    _lvl = (("level (both frames)", "at (ATR)", "floor (ATR)", "ceiling (ATR)", "one frame up")
            if _sr else ())
    cols = [c for c in ("pick", "tier", "sector", *_lvl, "side", "setup", "caution",
                        f"{htf} (HTF)",
                        f"{ltf} (LTF)", "loc", f"RS {htf}%", f"RS {ltf}%", "day%", "L / S of n",
                        "readable", "score", "DCM tilt", "why") if c in view.columns]
    _rel = set(read.get("rel") or [])
    _nm = lambda xs: ", ".join(x + ("*" if x in _rel else "") for x in xs) or "none"  # noqa: E731
    _hdr = ((f"🏭🧲 Sector S/R read on {ltf} × {htf} — at SUPPORT ↑ {_nm(up)}  ·  "
             f"at RESISTANCE ↓ {_nm(dn)}" + ("   (* = near a level, not on one)" if _rel else ""))
            if _sr else
            (f"🏭 Sector read on {ltf} × {htf} — ↑ {_nm(up)}  ·  ↓ {_nm(dn)}"
             + ("   (* = relative fill)" if _rel else "")))
    with st.expander(_hdr, expanded=True):
        _nu = len(read.get("up_confirmed", up))
        _nd = len(read.get("down_confirmed", dn))
        if _sr:
            st.caption(
                f"🧲 **S/R lens** — each sector index gets the SAME level read a stock gets: "
                f"touch-counted walls on the {htf} and {ltf}, the two frames must mark the same "
                "level (your tolerance slider + level-kind choice), on the SAME side of price, and "
                f"price must be AT it (≤ {config.SR_CONF_NEAR_ATR:g} ATR of the {ltf}). ↑ = "
                f"standing on such a FLOOR ({len(read.get('up_confirmed', []))}), ↓ = under such a "
                f"CEILING ({len(read.get('down_confirmed', []))}); the stronger sector leads ↑, "
                "the weaker leads ↓. Empty slots = `near level`: the closest "
                f"{ltf} floor/ceiling within {sector_structure.SR_FILL_MAX_ATR:g} ATR (frames do "
                "NOT agree) — never further, so a side can show fewer than 4. Stocks: LONG tab = "
                "names at support from ↑ sectors, SHORT tab = at resistance from ↓ sectors.")
            _ch = read.get("sr_chance") or {}
            if _ch.get("n") and _ch.get("chance") == _ch.get("chance"):
                _r, _c, _n = _ch["real"], _ch["chance"], _ch["n"]
                _msg = (f"**{_r} of {_n}** sectors stand on a level both frames agree on; with "
                        f"each sector's {htf} levels swapped for another sector's (rescaled), "
                        f"**~{_c:.1f}** would by pure chance.")
                if _r >= max(2.0, 1.5 * _c):
                    st.success("🎯 " + _msg + " The agreement here is more than chance.")
                elif _r > _c:
                    st.info("⚖️ " + _msg + " Only a little better than chance — treat the "
                            "at-level picks as a list of nearby levels, not confirmed ones.")
                else:
                    st.warning("⚠️ " + _msg + " **No better than chance** at this tolerance and "
                               "horizon: the two frames are agreeing about nothing in "
                               "particular. Tighten the slider, or use a slower horizon.")
        elif _rel:
            st.caption(
                f"Confirmed trends: ↑ {_nu} · ↓ {_nd} (own setup takes the side AND breadth "
                f"agrees). The other slots up to {sector_structure.TOP_N} are RELATIVE fills "
                "(`tier` = relative, `rel` in pick): ↑ = strongest remaining sector whose setup "
                "isn't SHORT, ↓ = weakest remaining whose setup isn't LONG. On an up day a ↓ fill "
                "is a laggard, not a falling sector. Stocks from any pick still need their OWN "
                "setup on that side.")
        for n_ in read.get("notes", []):
            st.warning("⚠ " + n_)
        st.dataframe(
            view[cols], use_container_width=True, hide_index=True,
            column_config={
                "pick": st.column_config.TextColumn("pick", help="↑1-↑4 = top UP sectors, "
                                                    "↓1-↓4 = top DOWN sectors; `rel` = relative "
                                                    "fill. Blank = not picked (see `why`)."),
                "tier": st.column_config.TextColumn("tier", help=(
                    "✓ trend = the sector's own HTF x LTF setup takes that side AND more of its "
                    "names agree. relative = slot filled by relative-strength rank only.")),
                "setup": st.column_config.TextColumn("setup", width="medium", help=(
                    "The sector index's own HTF x LTF setup tag — the SAME synthesize() a stock "
                    "gets. `thin` = too few readable names to build an index.")),
                "loc": st.column_config.NumberColumn("loc", format="%.2f", help=(
                    "Where the sector index sits in its higher-frame 20-bar box: 0 = floor, "
                    "1 = ceiling.")),
                f"RS {htf}%": st.column_config.NumberColumn(f"RS {htf}%", format="%+.2f", help=(
                    f"Sector index % move over the last 20 {htf} bars MINUS the whole "
                    "universe's equal-weight move over the same bars. 50% of the score.")),
                f"RS {ltf}%": st.column_config.NumberColumn(f"RS {ltf}%", format="%+.2f", help=(
                    f"Same over the last 20 {ltf} bars. 25% of the score.")),
                "day%": st.column_config.NumberColumn("day%", format="%+.2f", help=(
                    "Median day% of the sector's names (vs the broker's previous close — "
                    "off-hours that is the LAST session's move).")),
                "caution": st.column_config.TextColumn("caution", width="medium", help=(
                    "When the board's OWN evidence argues against acting on this pick's side: "
                    "↑ EXTENDED = late/chase; ↓ with a tag measured anti-predictive on shorts = "
                    "read as an avoid/exit list. Shown, never silently applied — the pick "
                    "follows the same rules a stock does.")),
                "L / S of n": st.column_config.TextColumn("L / S of n", help=(
                    "How many of the sector's names are LONG / SHORT on this horizon, of all "
                    "scanned. Net breadth is 25% of the score, and an UP pick needs more LONG "
                    "than SHORT (mirror for DOWN).")),
                "readable": st.column_config.NumberColumn("readable", help=(
                    "Names whose bars were usable for the index (fresh intraday cache / EOD "
                    "archive). Below 3 the sector is `thin` and not ranked.")),
                "score": st.column_config.NumberColumn("score", format="%.2f", help=(
                    "0.50·rank(RS HTF) + 0.25·rank(RS LTF) + 0.25·rank(breadth), percentile "
                    "ranks across ranked sectors. Up picks = highest, down picks = lowest — "
                    "among sectors whose own side already qualifies.")),
                "DCM tilt": st.column_config.TextColumn("DCM tilt", width="medium",
                                                        help=sector_tilt.HELP),
                "why": st.column_config.TextColumn("why", width="large"),
                "level (both frames)": st.column_config.TextColumn(
                    "level (both frames)", width="medium", help=(
                        "The level both frames agree on, from the stock S/R code itself: "
                        "🛡️ SHELF (price turned there) / 🔄 FLIP (old ceiling now floor, or vice "
                        "versa) / ➖ MIXED, the index price, ×touches and the pivot split.")),
                "at (ATR)": st.column_config.NumberColumn("at (ATR)", format="%.2f", help=(
                    f"Distance from that level in {ltf} ATR. ≤ {config.SR_CONF_NEAR_ATR:g} = "
                    "standing on it.")),
                "floor (ATR)": st.column_config.NumberColumn("floor (ATR)", format="%.2f", help=(
                    f"Nearest {ltf} support under the index, in {ltf} ATR (single frame).")),
                "ceiling (ATR)": st.column_config.NumberColumn(
                    "ceiling (ATR)", format="%.2f", help=(
                        f"Nearest {ltf} resistance over the index, in {ltf} ATR (single frame).")),
                "one frame up": st.column_config.TextColumn("one frame up", help=(
                    "The nearest defended wall one frame ABOVE the pair (context, like the "
                    "Upper-TF S/R column on stocks).")),
            })
        _m = read.get("market") or {}
        st.caption(
            f"Benchmark = equal-weight index of all {read.get('n_sectors', 0)} sectors' names: "
            f"{htf} {_struct_label(_m.get(f's_{htf}', 'n/a'))}, {ltf} "
            f"{_struct_label(_m.get(f's_{ltf}', 'n/a'))}. Sector charts are built from the "
            "bars the scan already pulled (zero fetch) and pinned with it — ↻ re-scan refreshes "
            "them. ⚠ UNVALIDATED: intraday multi-frame structure has no measured edge here, and "
            "short setups measured anti-predictive. When this read and `DCM tilt` disagree, the "
            "tilt is the one that was measured.")


DELIV_HELP_FULL = """
### 📦 The delivery columns, in plain English

**Delivery %** = out of everything traded in a stock that day, how much was actually *taken
home* instead of being bought and sold again the same day. High delivery means someone is
**building a position**. Low delivery means the volume was mostly day-traders passing it around.

---

#### The five numbers

They are the **five most recent readings, newest on the LEFT.** What one reading covers depends
on your **Trade horizon**:

| horizon | each number is | header says |
|---|---|---|
| Intraday · BTST | **one trading session** | `deliv 5d` |
| Swing · Positional | **one week** | `deliv 5wk` |

A one-night carry needs to see what the last few *days* did. A multi-week hold does not — daily
numbers would just be noise there.

⚠️ Because newest is on the left, the numbers run **backwards in time**. So a *rising* delivery
trend appears as *descending* numbers: `48, 43, 36, 33, 37` means delivery has been **climbing**.

---

#### A real cell, worked end to end

MANAPPURAM on 31-Jul, BTST horizon (`deliv 5d · base 30d`):

    48, 36, 44, 22, 48   Base -> (+3%)

**Step 1 — the five numbers** are just the last five sessions, latest first. Both the recent
figure and the Base come from the same formula:

    rate = SUM(delivery% x turnover)  /  SUM(turnover)

| session | delivery % | turnover (₹ lacs) | delivery % × turnover |
|---|---|---|---|
| Fri 31-Jul | 48.0% | 24,418 | 1,170,827 |
| Thu 30-Jul | 35.8% | 32,666 | 1,170,742 |
| Wed 29-Jul | 43.7% | 21,068 | 921,317 |
| Tue 28-Jul | 22.1% | 8,755 | 193,746 |
| Mon 27-Jul | 48.0% | 13,874 | 666,110 |
| **total** | | **100,781** | **4,122,742** |

    4,122,742 / 100,781  =  40.91%     <- the recent five sessions, together

Read that as: **of every rupee that traded across those five sessions, 40.9% was taken for
delivery.** Note the simple mean of the five percentages is 39.53% — a *different* number,
because it lets Tuesday (22.1% on the lightest turnover of the week) count as heavily as
Thursday's 32,666. An average of ratios is not the ratio.

**Step 2 — the Base** is the identical calculation over the **30 sessions before those five**
(12-Jun → 24-Jul):

    SUM(delivery% x turnover) = 14,600,485
    SUM(turnover)             =    366,660
                                ----------
                                    39.82%     <- this stock's normal rate

**Step 3 — compare them:**

    40.91 / 39.82 - 1  =  +3%

So MANAPPURAM is delivering **3% more than it normally does** — business as usual. Nothing to
see. The trend across the five is choppy too: one weak day (Tue 22%) inside an otherwise ~45%
week, no direction.

#### What "Base" is

**The stock's own normal delivery rate**, measured over the trading days immediately before the
window shown. Not a market average, not a fixed number — its own.

| trade horizon | baseline |
|---|---|
| Intraday | 15 sessions |
| BTST | 30 sessions |
| Swing | 45 sessions |
| Positional | 60 sessions |

Those are **trading days**, so they reach further back than they sound: 30 sessions ≈ **6 weeks**
of calendar time, 60 ≈ **3 months**.

**Why it has to be there.** Delivery % is not comparable between stocks — across this board the
normal rates run from about **15% to 66%**. So the same reading means opposite things:

| | this week | its normal | reads as |
|---|---|---|---|
| a high-delivery name | 62% | 69% | **−10%** — a *quiet* week |
| a low-delivery name | 31% | 14% | **+116%** — delivery *doubled* |

62% looks twice as impressive as 31%. It is the opposite. The **numbers give you the direction**;
the **Base % gives you the level**.

`Base -> (…)` is **not** a day-on-day change, **not** a slope, **not** a return.

---

#### How big is big

The `%` is a *relative* deviation, so it needs its own yardstick. Measured across 1,837 trading
days, this is where each stock sits among the names on the board that day:

| where it sits | typical value | how often |
|---|---|---|
| bottom 10% | **−22%** or worse | delivery draining out |
| lower quarter | −10% | |
| middle | +1% | ordinary week |
| upper quarter | +14% | |
| top 10% | **+28%** or better | genuine accumulation |

In plain terms — on a typical day about **31%** of names read above +10%, **17%** above +20%, and
only **9%** above +30%. So:

* within **±10%** — ordinary, most of the board lives here
* beyond **±20%** — top or bottom sixth
* beyond **±30%** — the extremes, roughly the top or bottom tenth

⚠️ **A fixed threshold is not a fixed rank.** The board widens and narrows: the top-10% cutoff
has ranged from **+18% to +41%** across days. On a quiet day +19% already puts a name in the top
tenth; on a wild one it takes +41%. Read the number against the rest of today's board, not
against a memorised line.

#### The small print

* **`*4d`** appears in the **weekly** view only: the week is still forming and has 4 sessions in
  it so far — the noisiest figure in the cell. **No star = the week is finished.** Daily buckets
  never carry it, because a session is done once its delivery publishes.
* A name that did not trade in a bucket shows `–`, and is never marked as forming.
* In the **daily** view the `%` compares the **last 5 sessions together** to the Base, not the
  newest single day. A one-day reading jumps a median **14.9pp per session** versus **3.6pp** for
  a five-day one — 4.1× jumpier. A number that repaints that hard every morning is not a read.
* The Base always ends where the `%` window starts, so what it overlaps differs by view: the
  daily view excludes all five sessions shown; the weekly view ends before the *current* week and
  so overlaps the four older weeks you can see. Switching horizon therefore moves the `%` for two
  reasons at once — a different baseline length **and** a different overlap.

⚠️ **A short baseline drifts with the stock.** If delivery declines slowly for two months, a
30-session base declines with it and the `%` can read near zero — the fall has *become* the new
normal. `KALYANKJIL` shows this: **+24% on a 15-session base, +16% on 30, −7% on 60**, same week.
Read the **numbers** for the trend and the **%** for "unusual versus recent". On a long slow
drift, only the numbers will tell you.

---

#### Does a high Base % actually pay? Measured — the best evidence on this board, still not wired

Joined to 8 years of this engine's own footprint triggers (n=744, regime-gated, net of 22bps),
split into thirds by the Base % **as this column computes it** (5 sessions against the 30 before
them):

| Base % third | n | net overnight | win% |
|---|---|---|---|
| low | 248 | +7.1 bps | 49.6% |
| mid | 248 | +17.4 bps | 58.1% |
| **HIGH** | 248 | **+31.3 bps** | **60.1%** |

Monotone, and the spread is large: **+24.3 bps**, night-clustered **t = +2.24** across 380
nights, **HIGH beat low in 8 of 9 years**. It survives removing the market's own overnight gap
(cross-sectional excess **+18.1 bps, t = +1.89**), so it is not a which-nights-you-traded
artifact, and it is genuinely new information rather than the delivery leg the footprint already
uses (correlation with `delivTr` only **+0.13**).

**So why is nothing wired to it?** Because those thresholds — |t| ≥ 2 and ≥ 7 of 9 years — were
written down in advance for the baseline that was shipped *at the time* (100 days). The 30-day
baseline was then chosen by testing several, and re-scored on the same 8 years. Clearing a bar
you moved the goalposts toward is not the same as passing it.

What genuinely supports it: the effect is positive at **every** baseline tested (5d +14.1, 15d
+6.3, 30d +24.3, 60d +19.4, 100d +21.3), so this is not one lucky cell in a grid — 30 is simply
the best of a set that all point the same way.

Treat a big Base % as a **tiebreaker between names you already like**. It becomes wireable on a
re-test over nights the search never saw, clearing the same bar.

**Context, not a signal.** Delivery's own forward IC is weak (~0.03–0.07). It earns its place as
one leg of the accumulation footprint — alongside close strength, volume and relative strength —
never as a reason to buy on its own.

**Two honest limits.** About **1 week in 4 is holiday-shortened** (15 of the last 61) and renders
identically to a full one. And a single huge-turnover day can dominate a bucket — measured, the
biggest day is a median 32% of weekly turnover and exceeds 70% in only **1.3%** of weeks, so it
is rare rather than routine, but a block deal can still lift one reading on its own.

**Leak-free.** NSE publishes delivery around 6pm, so today's figure does not exist at a 15:15
decision. Every value here is read through the last **completed** session.
"""


def render_deliv_help():
    """Full delivery-column note, on the page rather than in a tooltip.

    Streamlit clips a dataframe column tooltip at ~1,100 characters and gives it no scrollbar;
    two attempts to force one with CSS failed because the tooltip is an internal component this
    stylesheet cannot reliably target. Rather than keep guessing selectors, the long form lives
    here — the same fix already proven for the sector-tilt column."""
    with st.expander("📦 What the **delivery** columns mean (and what 'Base' is)"):
        st.markdown(DELIV_HELP_FULL)


def _dw(df, as_of, horizon: str | None):
    """Recompute `deliv 5wk` for the ACTIVE trade horizon, at render time.

    The baseline scales with the hold (see live.DELIV_BASE_BY_HORIZON), but the universe scan
    is cached and must not re-run just because the horizon dropdown moved — so the column is
    rebuilt here from the per-day delivery table instead. Degrades to whatever the scan already
    attached if the archive is momentarily unavailable."""
    if df is None or df.empty or "symbol" not in df.columns:
        return df
    try:
        bd = live.DELIV_BASE_BY_HORIZON.get(horizon or "btst", live._DELIV_WK_NORM)
        bk = live.DELIV_BUCKET_BY_HORIZON.get(horizon or "btst", "week")
        cells = live.deliv_weeks(as_of, base_days=bd, bucket=bk)["cell"]
        out = df.copy()
        out["deliv trend"] = out["symbol"].map(cells).fillna("—")
        return out
    except Exception as e:
        # SAY SO RATHER THAN LEAVE A STALE NUMBER. The header advertises this horizon's bucket
        # and baseline whether or not this call succeeded, so a silent fallback would print
        # last-computed values under a label describing different settings. Nothing upstream
        # pre-seeds the column any more, so writing the reason here is the only honest option.
        out = df.copy()
        out["deliv trend"] = f"— unavailable ({type(e).__name__})"
        return out


def _wt(df, as_of, side=None):
    """Attach the `sector tilt` column at RENDER time.

    Deliberately applied at the render site rather than upstream: `light` / `bb` / `bd` are
    reassigned by the 5-second price-refresh path, which rebuilds rows from the engine's own
    dicts and would drop a column added earlier. Annotating what is about to be drawn cannot
    go stale and cannot be dropped. Degrades to the unannotated frame — a locked archive must
    cost you a context column, never the board.
    """
    if df is None or df.empty or "sector" not in df.columns:
        return df                    # annotate would skip it: never prefix a cell twice
    try:
        df = sector_tilt.annotate(df, as_of, side=side)
    except Exception:
        return df
    # User, 21 Dec 2026: DCM Sector Performance's sector + sub-sector stance lead the cell
    # (`sector ┃ sub-sector ┃ tilt`). Its own guard: a DCM failure keeps the tilt.
    try:
        return sector_view.prefix(df, as_of)
    except Exception:
        return df
st.sidebar.caption(f"EOD archive latest: {last.date()}  •  now {dt.datetime.now():%H:%M}")
st.sidebar.caption("BTST tab = EOD engine (delivery-confirmed). Intraday tab = live Fyers.")

# ── LIVE intraday board (Fyers) ────────────────────────────────────────────────
@st.cache_data(ttl=5)
def _live_board():
    return live.quotes_board()


@st.cache_data(ttl=60)
def _tf_scan(tf: str):
    return live.tf_scan(tf)


_SLOT0 = 9 * 60 + 20            # first hourly auto re-scan, 09:20
_SLOT_LAST = 15 * 60 + 20       # last one, 15:20 (the market closes at 15:30)


def _hour_slot(t: dt.datetime | None = None) -> int:
    """Which hourly re-scan slot a time falls in: -1 before 09:20, 0 for 09:20-10:19, 1 for
    10:20-11:19 ... 6 from 15:20. A scan taken in a slot satisfies that slot."""
    t = t or dt.datetime.now()
    m = t.hour * 60 + t.minute
    if m < _SLOT0:
        return -1
    return (min(m, _SLOT_LAST) - _SLOT0) // 60


def _next_slot_txt(t: dt.datetime | None = None) -> str:
    t = t or dt.datetime.now()
    nxt = _SLOT0 + 60 * (_hour_slot(t) + 1)
    return f"{nxt // 60:02d}:{nxt % 60:02d}" if nxt <= _SLOT_LAST else "tomorrow 09:20"


@st.cache_data(show_spinner=False, max_entries=2)
def _uni_scan(nonce: int, offhours: bool = False, tier: str = "fno",
              max_price: float | None = None):
    # `tier` (F&O / Nifty 500 / all DCM sector stocks) is a cache key like `offhours`: two
    # entries, so flipping the universe selector back to the board you just had is instant.
    # max_entries=1 CAPS MEMORY. There is deliberately no TTL (the nonce is the only trigger),
    # but without a size cap st.cache_data kept ONE full-universe board (~270 names x 6 TF + wall
    # lists) PER nonce for the whole session -- and the nonce only increments, so a heavy day of
    # re-scans leaked dozens of stale boards that are never read again (the VM is OOM-prone). The
    # nonce is monotonic and only the CURRENT one is ever requested, so keeping a single entry is
    # functionally identical: a fresh nonce evicts the previous board, filters still hit instantly
    # within a nonce (it is the one live entry), and the ↻ button still forces a true re-fetch by
    # also clearing live._UNISCAN_CACHE.
    # NO TTL — the nonce is the ONLY trigger. A 30-minute TTL directly contradicted the intent
    # written below: once it expired, the next interaction of ANY kind paid a 30-60s cold
    # re-scan, so typing in the price box could kick off a full universe fetch and leave the
    # previous frame on screen looking like the filter had done nothing. Exactly the surprise
    # this design set out to prevent, reintroduced by a timer. Freshness is handled where it
    # belongs: the ↻ button, the opt-in bar-close auto-refresh, and an age stamp on screen.
    # Pinned by an explicit nonce, NOT by time: the ~270-fetch scan must re-run ONLY on the ↻
    # button (which bumps the nonce), never as a side effect of moving a filter widget. Without
    # this, a filter change that happens to land after the 5-min memo bucket rolls would trigger
    # a surprise ~30s cold re-scan. Filters must be instant; scanning must be deliberate.
    # `offhours` IS A CACHE KEY, NOT JUST AN ARGUMENT. The nonce does not change when the
    # market opens, so a pre-open test board cached under it would otherwise be served as
    # the LIVE board at 09:15: every price at yesterday's close, every day% zero. The flag
    # flips the moment the session opens, which forces a fresh live scan.
    # `max_price` (the share-price cap toggle) is a cache key for the same reason as `tier`.
    sc = live.universe_mtf_scan(allow_offhours=offhours, tier=tier, max_price=max_price)
    # RAISE on failure OR on an empty board, so st.cache_data NEVER stores a barren result.
    # Two poisoning paths this closes: (1) a scan before the ~06:00 token refresh -> ok=False;
    # (2) a scan in the pre-open / first seconds of the session -> ok=True but ZERO quotes ->
    # empty board. Either one, if cached, pins "no names" for the full 30-min TTL — so the board
    # stays empty even after the market opens. Raising keeps it OUT of the cache, so the very
    # next rerun (or the one-shot auto-retry below) re-fetches cleanly.
    if not sc.get("ok"):
        raise RuntimeError(sc.get("status") or "universe scan unavailable")
    if sc["board"].empty:
        raise RuntimeError("no names returned (pre-open, or a transient quote-fetch miss)")
    # (3) STRUCTURALLY BARREN: rows came back, but with NO structure on any frame. The quote
    # endpoint is cheap and usually survives while /history is rate-limited AND the DuckDB
    # archive is locked (DCM mid-sync) — that combination yields a full-looking board of ~243
    # names whose every timeframe reads '—'. It passes both guards above, so it used to be
    # cached for the whole TTL: a board that looks populated, filters to nothing, and cannot be
    # cleared by any action except ↻. The DAILY frame is the test — it comes from the archive
    # at zero API cost, so if even 1D is blank across the board, this scan is not usable.
    _bd = sc["board"]
    if "s1D" in _bd.columns and (_bd["s1D"] == "n/a").mean() > 0.9:
        raise RuntimeError("structure came back empty for every name — the EOD archive read "
                           "failed (DuckDB busy: DCM may be syncing) and/or the broker "
                           "rate-limited the history calls. Not caching this board.")
    return sc


SELL_COLS = {
    "short": st.column_config.TextColumn("short", help="Distribution readiness x/4: weak close · down ≥1% · vol surge · RS-laggard. High = supply in control."),
    "s_stop": st.column_config.NumberColumn("s_stop", help="Short stop = 1×ATR ABOVE entry. Defines risk on a short.", format="%.2f"),
    "s_t1": st.column_config.NumberColumn("s_t1", help="Short target 1 = −1×ATR (price falls). Risk geometry, not a forecast.", format="%.2f"),
    "s_t2": st.column_config.NumberColumn("s_t2", help="Short target 2 = −2×ATR.", format="%.2f"),
    "sell": st.column_config.TextColumn("sell", help="SHORT = full distribution footprint + bearish candle. WEAK = building. INTRADAY ONLY — square off before the close. Overnight short is proven -EV (win 20%). Not validated alpha; trade small."),
}

TF_COLS = {
    "bar_clr": st.column_config.NumberColumn("bar_clr", help="Close location in the LAST bar of the chosen timeframe (1h/2h). ≥0.70 = closing that bar strong."),
    "vs_vwap%": st.column_config.NumberColumn("vs_vwap%", help="Price vs session VWAP. Positive & above = buyers in control."),
    "rsi7": st.column_config.NumberColumn("rsi7", help="Fast RSI (proactive) — turns before RSI14."),
    "rsi14": st.column_config.NumberColumn("rsi14", help="Standard Wilder RSI(14)."),
    "tone": st.column_config.TextColumn("tone", help="Momentum tone: strong / neutral / rolling-over / weak (from fast-RSI slope)."),
    "structure": st.column_config.TextColumn("structure", help="Market structure on the timeframe you picked — computed over the last ~20 bars OF THAT TIMEFRAME, so it CHAINS ACROSS PRIOR DAYS (a 2h read spans ~7 trading days; a 4h read ~10). It is not today-only. Kaufman efficiency + range logic: TREND_UP/DOWN (efficient directional), RANGE (choppy), CONSOLIDATION (range contracting — coil), BREAKOUT_UP/DOWN (beyond prior range). CONTEXT ONLY — intraday structure has no validated edge; use it to understand the tape, not as a buy/sell signal."),
    "action": st.column_config.TextColumn("action", help="STAGE-2 verdict. The stock reached this table because the 1-DAY BAR let it in (day% ≥1% and day-clr ≥0.5, top 25). THIS column is the timeframe's judgement of it: LONG = the last bar OF THIS TIMEFRAME closed strong + above session VWAP + RSI not weak + RS-leader. AVOID = weak bar / below VWAP / regime-off. Long-only. NOTE: intraday direction has no validated overnight-grade edge — manage strictly by the stop."),
}

# HTF x LTF synthesis columns — the chartist read (see eqbtst/mtf.py).
SETUP_COLS = {
    "setup": st.column_config.TextColumn(
        "setup", width="medium",
        help="The HIGHER-TF × LOWER-TF read for your chosen horizon — what the two frames say "
             "TOGETHER, which neither says alone.\n\n"
             "**The ↑ / ↓ arrow is the direction of the HIGHER-TF TREND.** The same tag means "
             "opposite trades by direction: **↑ = LONG** (uptrend), **↓ = SHORT** (downtrend). "
             "WITH-TREND CONTINUATION ↑ is a bull flag; WITH-TREND CONTINUATION ↓ is a bear "
             "flag — same shape, opposite side. The `side` column follows the arrow.\n\n"
             "🎯 WITH-TREND CONTINUATION — HTF trending, LTF coiling into it. Textbook.\n"
             "🚀 RANGE-TOP BREAK — LTF breaking up AT the HTF ceiling (the only place a break "
             "can be real).\n"
             "🔻 RANGE-FLOOR BREAK — the mirror, at the HTF floor.\n"
             "↩️ PULLBACK vs HTF — LTF against the HTF trend: a dip zone if the HTF holds, an "
             "early reversal warning if it breaks.\n"
             "⚠️ EXTENDED (aligned) — both frames same direction but late; chasing.\n"
             "🌀 NESTED SQUEEZE — both compressing. Move loading, DIRECTION UNKNOWN. Wait.\n"
             "〰️ DRIFT-IN-RANGE — LTF wandering mid-box. Noise.\n"
             "🪤 FALSE-BREAK TRAP — LTF break in the MIDDLE of the HTF box. Statistically fades. "
             "Do not chase.\n\n"
             "CONTEXT, not a signal — intraday MTF alignment is unvalidated in this stack."),
    "loc": st.column_config.NumberColumn(
        "loc", format="%.2f",
        help="WHERE price is sitting inside the bigger timeframe's range — bottom to top.\n\n"
             "**0.0 = at the bottom (floor) · 1.0 = at the top (ceiling) · 0.5 = middle.**\n\n"
             "This decides if a breakout is real: near the top (≥0.72) a break UP can genuinely "
             "clear the range; near the bottom (≤0.28) a break DOWN is real. In the MIDDLE, a "
             "'break' is usually a fake — there was nothing to break through.\n\n"
             "**Example:** range ₹350–₹400, price ₹380 → loc = 0.60 (a bit above the middle). "
             "Price ₹398 → loc 0.96 (right at the ceiling — a break up here is real)."),
}

# Touch-counted dynamic support/resistance (eqbtst/indicators.py :: walls).
SR_COLS = {
    "sup": st.column_config.NumberColumn(
        "sup", format="%.2f",
        help="**SUPPORT — the nearest FLOOR below the current price.** A price level where the "
             "stock has BOUNCED UP before, so buyers tend to step in there. Not a line someone "
             "drew — a spot where price actually turned around, more than once.\n\n"
             "Blank = no clear floor below (price is in open air under it). Prices are adjusted "
             "for splits/bonuses, so they match today's scale.\n\n"
             "**Example:** `sup 355.00` — the stock keeps bouncing up from around ₹355. If it "
             "drops toward there, buyers have stepped in before, so it may hold again."),
    "sup_t": st.column_config.NumberColumn(
        "sup×", format="%d",
        help="**How many times price has BOUNCED off that support** (the ×). This is your "
             "question answered: how often the stock got held up at this floor.\n\n"
             "**1 = touched once (weak, could be luck) · 2–3 = a real floor the market keeps "
             "defending.**\n\n"
             "⚠ MORE IS NOT ALWAYS STRONGER. Measured: at **5+ touches the edge flips** — a "
             "floor hit that many times is usually being worn down and about to BREAK. So a "
             "high number means 'this level is about to matter, one way or the other', not "
             "'rock-solid floor'.\n\n"
             "**Example:** `sup 355 · sup× 3` — price bounced up off ₹355 three separate times. "
             "A defended floor. `sup× 1` at the same price = it only touched once — much weaker."),
    "res": st.column_config.NumberColumn(
        "res", format="%.2f",
        help="**RESISTANCE — the nearest CEILING above the current price.** A level where the "
             "stock has been REJECTED (turned back down) before, so sellers tend to appear "
             "there.\n\n"
             "Blank = clear sky above, no ceiling nearby — common right after a real breakout.\n\n"
             "**Example:** `res 400.00` — the stock keeps getting pushed back down from around "
             "₹400. If it rises toward there, expect sellers; it may stall or reverse."),
    "res_t": st.column_config.NumberColumn(
        "res×", format="%d",
        help="**How many times price has been REJECTED at that ceiling** (the ×). Same reading "
             "as sup×: 1 = weak, 2–3 = a defended ceiling, 5+ = worn down and about to break.\n\n"
             "**Example:** `res 400 · res× 4` — price was turned back down from ₹400 four times. "
             "A strong ceiling — but by 5+ it is more likely to finally break than hold."),
    "side": st.column_config.TextColumn(
        "side", width="small",
        help="Which side the HTF × LTF setup argues for — read off the setup's DIRECTION, "
             "not its name.\n\n"
             "This distinction matters: `WITH-TREND CONTINUATION` is the textbook setup in "
             "EITHER direction. A downtrend coiling for continuation is a **SHORT**, and it "
             "carries the identical tag to the bullish version. Same for `PULLBACK vs HTF` — "
             "a pullback inside a downtrend is a short entry, not a dip to buy.\n\n"
             "**—** = the setup takes no side (squeeze, trap, or sideways). Most of the "
             "universe sits here most of the time."),
    "sr_conf": st.column_config.TextColumn(
        "S/R aligned", width="small",
        help="**The price level BOTH your charts agree on \u2014 with the stock sitting on it "
             "right now.**\n\n"
             "`\U0001f9f2 \U0001f6e1\ufe0f SUP 5176.62 \u00d74 4\u2193/0\u2191 \u00b7 1D+1W` reads as:\n"
             "\u2022 **\U0001f6e1\ufe0f SUP** \u2014 a real floor (see the icon guide below)\n"
             "\u2022 **5176.62** \u2014 where it is, priced on your FAST chart (that is where "
             "your stop goes)\n"
             "\u2022 **\u00d74** \u2014 price has turned there 4 times\n"
             "\u2022 **4\u2193/0\u2191** \u2014 and of those turns, **4 were bounces UP** and 0 were "
             "rejections down. This is the number that tells you what kind of level it is\n"
             "\u2022 **1D+1W** \u2014 the two charts that agree on it\n\n"
             "**Blank** = your two charts do not agree on any level price is standing at.\n\n"
             "**The three icons:**\n\n"
             "\u2022 \U0001f6e1\ufe0f **SUP / RES** \u2014 the real thing. A floor price has "
             "actually **bounced UP off** (or a ceiling it has been **pushed DOWN from**), on "
             "both charts. This is what you want.\n"
             "\u2022 \U0001f504 **SUP-flip / RES-flip** \u2014 an old **ceiling** that price "
             "broke above and is now resting on (or an old floor now capping it). A real "
             "pattern \u2014 the classic breakout throwback \u2014 but this line has never once "
             "held price up. Do not read it as a proven floor.\n"
             "\u2022 \u2796 **SUP? / RES?** \u2014 the two charts agree on the PRICE but not on "
             "what the level is (one sees a floor there, the other a ceiling), or the level "
             "has been both. Unresolved, and labelled that way rather than guessed.\n\n"
             "**Why this distinction exists.** The board finds levels from swing points, and a "
             "swing is either a LOW (price fell there and turned up) or a HIGH (price rose "
             "there and turned down). Both end up under price sooner or later. Measured over "
             "8,566 days on this universe, the nearest 'support' under price was **21% pure "
             "swing-low, 25% pure swing-high, 53% mixed \u2014 46% leaning HIGH**. So before "
             "this column split them, roughly every other 'support' on the board was an old "
             "ceiling, not a floor the stock had ever bounced off.\n\n"
             "*(\u00d7count is the HIGHER of the two charts' counts \u2014 never the two added "
             "up, since your slow chart is built from your fast chart's candles and would "
             "count one swing twice. The \u2193/\u2191 split is your FAST chart's own, so it "
             "matches the price quoted beside it.)*\n\n"
             "The price shown is the **fast chart's** \u2014 that is where your stop goes. The "
             "\u00d7count is the **higher** of the two charts, never the two added together: "
             "your slow chart is built out of your fast chart's candles, so it is the same "
             "swing counted twice, and adding them would invent strength that was never there. "
             "Same reason the two levels must match to within a quarter of one percent instead "
             "of just being 'close': a loose match said YES on **196 names out of 197**.\n\n"
             "\u26a0\ufe0f **The kind tells you WHAT the level is, not whether it pays.** Head "
             "to head, real shelves and flipped ceilings are indistinguishable going forward "
             "(20-day difference \u22120.002pp, t=\u22120.00). Use \U0001f6e1\ufe0f because it means "
             "what it says, not because it wins.\n\n"
             "\u26d4 **It is a map, not a buy signal.** Tested on 8 years: a support both "
             "charts agree on goes **\u22120.89% over a month** and was negative in **8 years "
             "out of 8**, while a randomly placed fake level did nothing at all. A shelf "
             "everybody can see is a shelf that **BREAKS**.\\n\\n"
             "\u23f3 **A SLOW effect \u2014 not a next-day one.** The day-after figure "
             "(\u22120.21%) does NOT survive once you allow for hundreds of stocks sharing each "
             "date and moving together: tested date by date, only 53% of days come out negative "
             "(p=0.53). The monthly result does survive (62% of days, p=0.014). Use this to "
             "place the stop and size the trade, never to time tomorrow.\\n\\n"
             "\u23f1\ufe0f **And the list churns** \u2014 73% of the time a name qualifies for "
             "exactly ONE session (measured on the slowest pair), so re-scan rather than "
             "carrying it forward."),
    "conf_gap": st.column_config.TextColumn(
        "conf gap",
        help="**How far price is from that agreed level**, counted in typical bars of your "
             "fast chart (the same unit as `headroom` and `big gap`).\n\n"
             "\u2022 **0.00** \u2014 standing right on it\n"
             "\u2022 **0.50** \u2014 the furthest the filter allows; past that, price is not "
             "really *at* the level any more\n"
             "\u2022 **\u2014** \u2014 no agreed level on the side your trade needs\n\n"
             "Why there is a cut-off at all: *'both charts have a level somewhere'* is true of "
             "nearly every stock in the market and tells you nothing. It only means something "
             "while price is actually touching it.\n\n"
             "This updates live. If price cuts **through** the level, the flag disappears "
             "instead of carrying on calling it a floor when it has just become a ceiling."),
    "big_wall": st.column_config.TextColumn(
        "big wall", width="small",
        help="**THE ONE HIGHER-FRAME WALL YOUR PAIR CANNOT SEE.** The setup, sup/res and "
             "headroom all read only the TWO frames of your horizon (e.g. 1h + 4h). But a long "
             "can sit right under a resistance ONE FRAME ABOVE the pair that it never looked "
             "at — you buy, hit the big level, and it reverses. This column shows the nearest "
             "DEFENDED (≥2-touch) wall from the ONE next confirmation frame up, in your trade's "
             "direction: a ceiling above a long, a floor below a short.\n\n"
             "Which frame, by horizon: **Intraday** (15m/1h) → **4h** · **BTST** (1h/4h) → "
             "**1D** · **Swing** (4h/1D) → **1W** · **Positional** (1D/1W) → **1M** "
             "(the month). Just the next chart up, as a chartist checks.\n\n"
             "`1D 3745.40 ×4` = a 4-touch DAILY resistance overhead. The `big gap` column is "
             "how far, in your trigger-frame ATR (same unit as headroom). **< 0.5 = you are "
             "buying straight into a major level** — expect a fight; a break THROUGH it is the "
             "real move, so wait for the break or size for the wall. Blank = no defended "
             "bigger-frame wall in your direction (or you are on Positional, the top frame). "
             "Context, not a veto — but you must SEE the level before you trade into it."),
    "big_gap": st.column_config.TextColumn(
        "big gap",
        help="Distance to the `big wall` (the nearest defended level ONE FRAME ABOVE your pair "
             "— 4h / 1D / 1W / 1M by horizon — in your trade's direction), measured in "
             "your TRIGGER-frame ATR. ∞ = clear of any bigger-frame wall. "
             "< 0.5 = trading straight into a daily/weekly level — the pair's own headroom can "
             "say 'clear' while THIS says you are capped."),
    "at_wall": st.column_config.TextColumn(
        "at wall", width="small",
        help="**Price is TESTING a defended level RIGHT NOW.** It is sitting on a floor or "
             "ceiling it has already bounced off ≥2 times before.\n\n"
             "`RES 2896.41 x3` = price is at a ceiling it was rejected from 3 times. This is the "
             "decision moment: it either turns away again (4th rejection) or breaks through — "
             "and a break of a well-defended level is the bigger event.\n\n"
             "Blank = price is not near any such level right now.\n\n"
             "⚠ Trust this on the DAILY and WEEKLY only. On fast frames (15m–4h) the 'bounce' "
             "is just intraday chop — measured no better than a random line."),
    "long_note": st.column_config.TextColumn(
        "long evidence", width="medium",
        help="**Did this setup actually make money — over the hold YOU picked?** Tested on 9 "
             "years of this exact universe, buying at the next open. "
             "**The number compares it to buying ANY random stock.** That matters, because "
             "this market drifts up on its own: a plain positive return proves nothing. "
             "**Where the money is:** a random stock gains +0.17% overnight, then GIVES BACK "
             "-0.10% during the next day's session. So the profit is the overnight GAP, not "
             "the trend. And 5 days of holding earns the same +0.17% as that one night — four "
             "extra days add nothing. That is why the rule is: sell next day, early. "
             "**Best per hold:** overnight → 🚀 RANGE-TOP BREAK (+0.26%, worked 9 of 9 years — "
             "the most reliable result on this board). 5 days and longer → 🎯 WITH-TREND "
             "CONTINUATION (+0.41% and +0.93%). "
             "**Careful:** RANGE-TOP BREAK is the BEST overnight and LOSES money if you hold "
             "it 5 days. 🧱 COIL AT THE EXTREME is the weakest buy anywhere. "
             "That is why this tab re-sorts when you change the Trade Horizon."),
    "short_note": st.column_config.TextColumn(
        "short evidence", width="medium",
        help="**Did shorting this setup actually make money — over the hold YOU picked?** "
             "Same 9-year test, same universe, entry at the next open. "
             "**The number compares it to shorting ANY random stock.** "
             "**The short answer: nothing here works.** Not one setup beats a random short on "
             "the day after the signal, and EVERY multi-day short loses money outright — "
             "because the market drifts up while you are short. Shorting a random stock for 20 "
             "days loses 1.2%; the least-bad setup still loses 0.9%. "
             "**The one thing worth knowing:** 🔻 RANGE-FLOOR BREAK — a fresh breakdown — is "
             "the WORST thing to short the next day (-0.41% vs a random short). It BOUNCES. "
             "Over weeks it is the least-bad short, but that is a different trade entirely. "
             "**So read this tab as a list of names to AVOID or EXIT, never to short.** "
             "Note the direction was NOT flipped into buy signals: a signal that measures "
             "backwards is evidence the logic is wrong, not free money the other way."),
    "headroom": st.column_config.TextColumn(
        "headroom",
        help="**How far to the level shown in `res` (long) / `sup` (short)** — the SAME nearest "
             "level, just expressed as a distance in ATR (the unit of your stop and target). For "
             "a **LONG** it is room UP to `res`; for a **SHORT** it is room DOWN to `sup`. The "
             "LONG/SHORT tab sets which way it looks.\n\n"
             "• **∞** = CLEAR ROAD — no level that side at all.\n"
             "• **< 0.5** = you are trading RIGHT INTO the level — it sits between you and your "
             "1-ATR target. The `res×`/`sup×` count tells you how many times price turned there.\n\n"
             "**It matches `res`/`sup` by construction** — if the `res` column shows a level "
             "overhead, headroom is finite, never '∞ clear'. (It used to gate on ≥2 touches, so a "
             "single violent rejection — one big spike-and-crash — read '∞ clear' while `res` "
             "showed the level right there. Fixed.)\n\n"
             "**Example (long):** price ₹380, `res` ₹388, ATR ₹8 → headroom = (388−380)/8 = "
             "**1.0**. If `res` were ₹383 → **0.4**, you'd hit it almost at once. A short reads "
             "the same toward `sup` below.\n\n"
             "⚠ A MAP, NOT A SIGNAL. Measured (7,061 daily approaches, placebo-controlled): a "
             "real swing high is respected **69.2%** vs **70.5%** for a random line — the level "
             "does NOT cap price more than chance, and the touch count does not change that. Use "
             "it to SEE where the visible level is, never as a reason the trade will work."),
}

# ── ⏱ `in tab since` (user, 29 Dec 2026) ───────────────────────────────────────────────
IN_TAB_COL = st.column_config.TextColumn(
    "in tab since", width="small",
    help="**When this stock came onto THIS tab today** (IST), and has stayed on it since. "
         "The tabs are re-read from the live price every 5 s, so names come and go.\n\n"
         "• `10:05` — came onto the tab at 10:05 and has stayed\n"
         "• `≤10:23` — it was already here when the board first saw it (board opened late, "
         "universe or price band changed, or the board was closed for a while) — so 10:23 "
         "**or earlier**\n"
         "• `· 2nd` — its second stay today (it left for more than 2 minutes and came back)\n"
         "• `· gap` — on the tab before and after a stretch the board was not open\n\n"
         "Out and back within 2 minutes counts as the same stay (price flicker at the edge "
         "of a setup). Timed only while a board is open during market hours — nothing is "
         "rebuilt from the past. Kept separately for each trade horizon and for the 🧭 sector "
         "gate on / off, so flipping the gate does not restart the clock.\n\n"
         "**Not the same as `entered`**: that is the BTST footprint time (LONG) or when the "
         "structure turned SHORT today. A long time on the tab is not evidence for or against "
         "the trade — no study behind this column; it is a clock.")


# ── 🧲 MODE: `entered` / `at` / `since%` MEAN SOMETHING ELSE ─────────────────────────
# A column that silently changes meaning is a trap, so it is RENAMED as well as refilled --
# the header itself tells you which clock you are reading.
CONF_ENTRY_COLS = {
    "entered": st.column_config.TextColumn(
        "at level since",
        help="**WHEN PRICE ARRIVED AT THE ALIGNED LEVEL** — the start of the CURRENT unbroken "
             "stay inside the level's zone, read off your trigger-frame candles.\n\n"
             "⚠️ **This is NOT the `entered` column you get with 🧲 off.** With the filter off, "
             "`entered` is the validated BTST accumulation footprint (up ≥1%, strong close, "
             "above VWAP, persistent RS, volume on pace ≥2×). That is a MOMENTUM event. This "
             "filter selects names PARKED on a level — close to the opposite condition — so "
             "the footprint clock would read '—' on almost every row here. Different screen, "
             "different question, different clock.\n\n"
             "**How to read it:**\n"
             "• `09:45` — arrived at 09:45 today\n"
             "• `03 14:15` — arrived on the 3rd (the stay has crossed a session)\n"
             "• `04-Sep` — a 1D/1W trigger frame stamps the date, not a clock time\n"
             "• `just now` — price is in the zone but the last CLOSED bar is not; it walked in "
             "mid-bar\n\n"
             "**Why arrival is the trigger:** the claim this filter makes is *price is standing "
             "on a level both frames mark*. That became true the moment price entered the zone. "
             "Read it with `bars` beside it: **freshly arrived = a decision point** (it either "
             "holds or breaks), while **many bars on the same shelf = a level being worn down** "
             "— which, on this board's own 8-year measurement, is the more common ending.\n\n"
             "The zone is the same ±0.5 ATR band the filter uses, so this clock and the flag "
             "can never disagree about whether price is 'at' the level. A bar counts once its "
             "RANGE touches the zone — a wick into the shelf is a test of it."),
    "at": st.column_config.NumberColumn(
        "at (arrival)", format="%.2f",
        help="The price when it ARRIVED at the aligned level (that bar's close) — not the "
             "footprint trigger price. With 🧲 off this column means the footprint price "
             "instead."),
    "since%": st.column_config.NumberColumn(
        "since arrival%", format="%.2f",
        help="Move since price arrived at the level = (ltp / arrival price − 1).\n\n"
             "For a **support**, a positive number means it has lifted off the shelf so far; "
             "negative means it is pressing into it. For a **ceiling**, read it the other way "
             "round.\n\n"
             "⚠️ NOT profit, and NOT a forecast — you did not necessarily enter here. It is a "
             "*is the level holding so far* read. And remember the measured base rate: an "
             "aligned support has gone on to BREAK more often than hold (−0.21% next day, "
             "negative in 8 of 8 years), so a level that is quietly bleeding is the normal "
             "case, not an anomaly."),
    "at_bars": st.column_config.NumberColumn(
        "bars", format="%d",
        help="How many trigger-frame bars price has been inside the level's zone on this "
             "approach. **1–2 = just arrived**, the decision point. **Many = it has been "
             "grinding there**, which historically favours a break over a hold. Counts the "
             "CURRENT unbroken stay only: price that left the zone and came back starts a new "
             "count, because that is a second test of the level, not a continuation of the "
             "first."),
}

# Delivery-conviction columns — ported from the DCM sector-rotation view (same formulas).
DELIV_HELP_SHORT = ("DELIVERY % — share of volume taken for delivery, not squared off intraday.\n\n"
             "'48, 36, 44, 22, 48  Base -> (+3%)'\n"
             "• FIRST = most recent; the rest go BACKWARDS (a RISING trend reads DESCENDING).\n"
             "• Each number = one SESSION on Intraday/BTST, one WEEK on Swing/Positional — the "
             "header says which.\n"
             "• 'Base -> (+3%)' = vs this stock's OWN normal rate over the header's baseline "
             "('base 30d' = the 30 sessions before them).\n\n"
             "SCALE: ±10% = ordinary · ±20% = top/bottom sixth · ±30% = the extremes "
             "(~top/bottom tenth). Cutoffs drift daily.\n\n"
             "Full note + worked example: the '📦 delivery columns' expander.")

# F&O positioning columns. Tooltips live in fno.py beside the code that builds the labels,
# so a label change and its explanation cannot drift apart (they have, twice, in this file).
# Built from fno.COLS so the config can never drift out of step with the column list -- the
# two have already disagreed once (the block vanished under a filter). Futures = DCM's trend
# stance table (next 1-2 days word + near/next/far stance, 16 Dec 2026); options = the 1-DAY
# read per expiry. See the block above fno.COLS.
_FNO_HELP = fno.HELP
# `carry` rides with the F&O block: same instrument (the futures), same status
# (CONTEXT, wired to no decision). It is a separate module because it is a SPREAD read
# -- futures against cash -- not a positioning label. See arb.py for the measurement.
ARB_COLS = {"carry": st.column_config.TextColumn(
    "carry", width="small", help=arb.HELP_CARRY)}
# How long the name has been bearish on the DAILY frame, in sessions. Numeric so the tab
# sorts by it -- "how long has this been broken" is the question you scan a short list with.
SECTOR_GATE_HELP = (
    "**ON (default):** the 🟢 LONG tab only takes stocks whose **sector's trend stance is "
    "LONG** on DCM *Sector Performance*, and the 🔴 SHORT tab only stocks whose sector is "
    "**SHORT**, and only when that stance shows **pressure above 40%** (DCM's chance it still "
    "holds 10 sessions on). A LONG setup in a SHORT or FLAT sector, in a LONG sector at 40% or under "
    "(*near the flip*), or in a stock DCM's sector board does not carry moves to ⚪ No side, and "
    "the `sector gate` column says why. With 🧲 S/R on, the same "
    "rule splits *at SUPPORT* / *at RESISTANCE*.\n\n"
    "The stance is DCM's end-of-day read (the board's as-of close), so it does not change "
    "during the session. The `sector tilt` cell shows it on every row.\n\n"
    "**Why above 40%** (measured on DCM's panel, 2020–26, each sector against the same day's "
    "other sectors, over the next 10 sessions): 50%+ stances went their way by +0.17% (t 2.2); "
    "41–49% by +0.11% (t 0.5, positive in 6 of 7 years) — weak, but not the wrong way; **40% "
    "and under by −0.36% (t −1.75), against their own stance.** So a stance at 40% or under is "
    "treated like FLAT. Above 40% as a whole: +0.15% (t 2.25), and about 1 in 8 LONG/SHORT "
    "readings is blocked.\n\n"
    "**Measured (DCM, 2018–26):** one sector's stance earns nothing on its own (t +1.0). "
    "Across sectors, LONG − SHORT sectors = +0.35% over 10 sessions (t 2.1), and the labels "
    "flip ~40 times a year, so costs eat most of it. Inside a subsector, the stocks AHEAD of "
    "their peers did slightly WORSE the next 5 sessions (−0.22%, t −4.4). Read it as **trading "
    "with the sector's tide**, which is a choice, not a measured edge.\n\n"
    "**OFF:** the tabs split by the setup alone, as before."
)

ARB_DN_AGE = st.column_config.NumberColumn(
    "dn age", width="small", format="%d",
    help=("**SESSIONS THE DAILY STRUCTURE HAS BEEN BEARISH** (TREND_DOWN or "
          "BREAKOUT_DOWN), counted back from the last close and stopping at the first "
          "session that was not.\n\n"
          "**Why an age and not a clock time.** A short here has no moment in the "
          "session. The side comes from the higher timeframe’s STRUCTURE, which changes "
          "when a bar CLOSES — usually days before today — not when price ticks. So there "
          "is no 09:15 to show; the honest answer is how long it has been in this state.\n\n"
          "**This is a DAILY read beside an intraday tab**, deliberately: it is free (the "
          "EOD archive is already loaded and back-adjusted for splits and bonuses), it "
          "works with a dead broker token, and it reaches past the broker’s ~60-day "
          "intraday limit — which would truncate exactly the names that have been bearish "
          "longest.\n\n"
          "Blank = not currently bearish on the daily frame. That is common and correct: "
          "this tab reads its side on the 1h/4h frames, so a name can be SHORT there while "
          "its DAILY structure is still a range.\n\n"
          "**Not a trade.** This list is *names to AVOID or EXIT, never to short.*"))

FNO_COLS = {
    c: st.column_config.TextColumn(
        c, width="large", help=_FNO_HELP[c])
    for c in fno.COLS
}

DELIV_COLS = {
    "deliv trend": st.column_config.TextColumn(
        "deliv trend", width="medium",
        # SHORT ON PURPOSE. Streamlit clips a dataframe column tooltip at roughly 1,100
        # characters with no scrollbar, and two attempts to force one via CSS failed because the
        # element is an internal component this stylesheet cannot reliably reach. So the tooltip
        # now carries only what fits, and the full explanation lives in the on-page expander
        # (render_deliv_help) — the pattern already proven to render in this app.
        # ORDER IS THE DEFENCE. Streamlit clips this tooltip near ~650 characters with no
        # scrollbar, and the previous version lost its SCALE line to exactly that cut. So the
        # scale now sits ABOVE everything optional: whatever survives the clip contains the
        # numbers that make the column readable. The worked example moved to the expander.
        # STALE TEXT IS WORSE THAN SHORT TEXT. This still said "Weekly", "THIS week" and "its
        # 100-day average" long after the buckets began following the trade horizon and the
        # baseline became 15/30/45/60 sessions — describing a column that no longer existed,
        # under a header that plainly said otherwise. Rewritten to read correctly in BOTH modes
        # and to name the header as the source of truth for which one is active.
        help=DELIV_HELP_SHORT),
    "wtd_deliv7": st.column_config.NumberColumn(
        "wtdDeliv7 %", format="%.1f%%",
        help="7-CALENDAR-day TURNOVER-WEIGHTED delivery % = SUM(deliv%×turnover)/SUM(turnover). "
             "The share of recent volume that took actual delivery (not intraday churn), weighted "
             "by rupees traded. High = real accumulation, not day-trading noise. Ported verbatim "
             "from the Daily_Cash_Market sector-rotation engine. Leak-free (through last close)."),
    "deliv_vs_100d": st.column_config.NumberColumn(
        "vs100D %", format="%+.1f%%",
        help="(7D wtd-delivery ÷ own 100-trading-day baseline − 1) × 100. +15% = recent delivery "
             "is 15% ABOVE this stock's OWN historical norm (conviction building); −10% = fading. "
             "0% = exactly at its own average. Compares a name to ITSELF, not to peers — so a "
             "structurally high- or low-delivery stock is judged fairly. DCM-ported."),
}


HELP_INTRADAY = """
### What am I looking at? How do I use it?

**Purpose:** find NSE-F&O cash stocks showing a *smart-money accumulation footprint*,
and act on the ONE validated edge — the **overnight BTST long** (buy near close, exit
next morning, ~+20bps net on 8yr data, LEAK-FREE). Long-only. Nothing auto-executes.

**Two lanes — do NOT mix them:**
| Lane | Signal | Hold | Validated? |
|---|---|---|---|
| **Intraday** (1h/2h/15m scan, or SELL tab) | price-action strength/weakness | **square off SAME DAY** | ❌ no proven edge — context only, trade small |
| **BTST** (🌙 BTST-CARRY box) | full accumulation footprint at the close | **overnight**, exit next AM | ✅ the real edge |

**The day, step by step:**
1. **09:15–15:00** — watch. BUY tab shows ⏳ **FORMING** names (footprint building). Delivery% (the core leg) only confirms after the close, so nothing is final yet.
2. **~15:10–15:30** — the FORMING names that still hold the full footprint flip to 🌙 **BTST-CARRY** (top green box). **These are your overnight picks.** Enter LONG near the close.
3. **Overnight → next 09:15–09:30** — exit into morning strength.

**BTST-CARRY** = the full LEAK-FREE footprint holding into the close: price legs (clr/up/
vol/RS) AND trailing delivery ≥60 (`delivTr`, sustained accumulation, known live). FORMING
= price legs there but the delivery leg isn't — so it does NOT carry. A name only carries
overnight if flagged 🌙 BTST-CARRY — never just because you bought it intraday earlier.

**Columns:** hover any header. `btst` x/4 = live footprint legs met. `Entry/Stop/T1/T2`
= ATR risk geometry (trade management), **not** a price forecast. `action=EARNINGS` =
excluded (reports results during the hold).
"""

if tf == "📝 Paper trade (R)":
    # ITS OWN LANE. This page does not screen anything -- it MEASURES the two lenses the rest
    # of the board renders, by taking every signal they produce and managing it to a stop or a
    # target in R. That is a different question from "what do I trade tonight", it needs no
    # broker token (EOD archive only), and st.stop() keeps the live lanes from also running.
    st.title("📝 Paper trade — expectancy in R")
    st.caption("Every signal the lens produces, taken and managed to a stop or a target. "
               "No screening, no cherry-picking, no discretion — the point is the "
               "distribution, not a trade idea.")

    with st.expander("💡 Why this page exists — the 40% / 1:3 claim, tested", expanded=True):
        st.markdown(
            "Van Tharp's expectancy formula is exact arithmetic:\n\n"
            "> **E = (win% × avg win R) − (loss% × avg loss R)**\n\n"
            "and at a 40% win rate with 1:3 it gives **(0.40×3R) − (0.60×1R) = "
            "+0.60R**, which beats 60% at 1:1 (**+0.20R**). That much is not in dispute.\n\n"
            "⚠️ **What the formula does not say is that you may CHOOSE both numbers.** "
            "Win rate and reward multiple are not independent — widening the target is "
            "exactly what lowers the hit rate. Assuming 40% *and* 1:3 assumes the answer.\n\n"
            "So this page never assumes a win rate. It runs the **same signal** at 1:1, 1:1.5, "
            "1:2, 1:3 and 1:5, and reports the win rate **each target actually earned**. "
            "Expectancy is then computed from the measured pair — the only "
            "non-circular version of the formula. Read the **R:R sweep** table first; "
            "everything else on the page is detail.")

    # ── SCALPER MODE ────────────────────────────────────────────────────────────────
    # Its own path, not another entry in the horizon table, because three things change at a
    # 1-minute trigger that the slower simulator has no concept of: the position MUST be
    # squared off (carrying moves it onto the delivery schedule and roughly triples the bill),
    # cost is a FUNCTION of position size and price rather than a constant, and the FILL MODEL
    # decides the answer. cost_R = cost / stop, so the tight stop that defines a scalp is
    # exactly what makes the round trip an enormous fraction of risk.
    _sc_on = st.columns([5, 2])[1].toggle(
        "\u26a1 Scalper mode", key="paper_scalp",
        help=("Switch the simulator to the **1m trigger / 5m confirm** lane.\n\n"
              "Different arithmetic, not a faster version of the same thing. **cost_R = "
              "round trip \u00f7 stop**, so the tighter you scalp the LARGER a fraction of "
              "your risk the exchange takes. At a 10-tick stop on a \u20b91,000 name the "
              "round trip EXCEEDS the whole stop and breakeven needs a win rate above "
              "100%.\n\n"
              "It needs a live broker token (1-minute bars are not in the archive) and takes "
              "1\u20133 minutes."))
    if _sc_on:
        st.title("\u26a1 Scalper paper trade \u2014 1m trigger / 5m confirm")
        st.caption("Squared off every session. Cost from the real sheet, by position size "
                   "and price. The question is not whether the chart is right \u2014 it is "
                   "whether anything can pay a bill this large relative to the stop.")
        _q = st.columns([2, 2, 2, 2])
        _sl = _q[0].radio("Which lens?", ["STRUCTURE", "SR"], horizontal=True,
                          format_func=lambda k: {"STRUCTURE": "\U0001f4d0 Structure",
                                                 "SR": "\U0001f9f2 S/R"}[k],
                          key="sc_lens")
        _srr = _q[1].slider("Reward multiple", 1.0, 5.0, 2.0, 0.5, key="sc_rr")
        _shold = _q[2].select_slider("Hold (minutes)", options=list(paper.SCALP_HOLDS),
                                     value=15, key="sc_hold",
                                     help="Time stop in 1-minute bars. A position still open "
                                          "at the session's last bar is closed there "
                                          "regardless \u2014 a scalp does not carry.")
        _sfill = _q[3].radio("Fill model", ["TAKER", "MAKER"], horizontal=True, key="sc_fill",
                             help=("**TAKER** \u2014 cross the spread, fill at the next "
                                   "bar's open. You PAY the spread line.\n\n"
                                   "**MAKER** \u2014 rest a limit at the signal bar's close; "
                                   "filled only if the next bar actually trades through it. "
                                   "You do not pay the spread.\n\n"
                                   "\u26a0\ufe0f This is **not a discount**. A resting order "
                                   "fills when price comes TO it \u2014 disproportionately "
                                   "when the market is about to continue against you. That is "
                                   "adverse selection, and it is why 'just use limit orders' "
                                   "mostly fails. Unfilled signals are not counted as trades; "
                                   "the fill rate is reported separately."))
        _q2 = st.columns([2, 2, 2, 2])
        _sn = _q2[0].slider("Names", 4, 30, 12, 2, key="sc_names",
                            help=("Taken from the scalper universe, ranked by **ATR%** not "
                                  "turnover \u2014 Spearman +0.902 against realised mean "
                                  "5-minute move, where turnover ranks \u22120.10. 1R is the "
                                  "only term in cost_R you control, so the study runs where "
                                  "it is LARGEST. These are the best case, not the average."))
        _sd = _q2[1].slider("Days of 1m history", 5, 30, 20, 5, key="sc_days")
        _spos = _q2[2].number_input("Position size (\u20b9)", 25_000, 5_000_000,
                                    int(scalp.DEFAULT_POSITION), 25_000, key="sc_pos",
                                    help=("Cost is NOT a constant. The flat \u20b920 "
                                          "brokerage is 6bps of a \u20b950,000 trade and "
                                          "0.4bps of a \u20b910,00,000 one \u2014 but STT "
                                          "(2.50bps) and the spread do not scale at all, so "
                                          "the floor is ~5bps however large you go."))
        _ssp = _q2[3].number_input("Spread (ticks)", 0.0, 10.0, 2.0, 1.0, key="sc_spread")
        _ssides = st.multiselect("Sides", ["LONG", "SHORT"], default=["LONG", "SHORT"],
                                 key="sc_sides")
        if not _ssides:
            st.warning("Pick at least one side.")
            st.stop()

        @st.cache_data(show_spinner=False, ttl=1800)
        def _sc_bundle(lens, n, days, pos, spread):
            return paper.build_scalp_bundle(n_names=int(n), days=int(days), lens=lens,
                                            position=float(pos), spread_ticks=float(spread))

        _k = ("sc", _sl, _sn, _sd, _spos, _ssp)
        if st.button("\u25b6 Run the scalp simulation", type="primary"):
            st.session_state["sc_key"] = _k
        if st.session_state.get("sc_key") != _k:
            st.caption("\u2b06 Set the knobs, then press **Run**. Needs a live broker token "
                       "\u2014 1-minute bars are not in the EOD archive \u2014 and takes "
                       "1\u20133 minutes.")
            st.stop()
        with st.spinner("Fetching 1-minute bars and replaying every one\u2026"):
            _b = _sc_bundle(_sl, _sn, _sd, _spos, _ssp)
        if not _b["sig"]:
            st.error("No 1-minute data came back. The Fyers token is the usual cause \u2014 "
                     "it expires ~06:00 IST daily. Run `run_dashboard.bat` to re-auth.")
            st.stop()
        _r = paper.simulate_scalp(bundle=_b, rr=_srr, max_bars=int(_shold),
                                  maker=(_sfill == "MAKER"), sides=tuple(_ssides))
        _m, _t = _r["meta"], _r["trades"]
        if _t.empty:
            st.warning("No fills. Try TAKER, or more names/days.")
            st.stop()
        st.caption(f"{_m['n_names']} names \u00b7 {_m['days']}d of 1m bars \u00b7 "
                   f"{_m['n_signals']:,} raw signals \u00b7 median round trip "
                   f"**{_m['med_cost_bps']}bps** \u00b7 fill rate {_m.get('fill_rate')}% "
                   f"\u00b7 median **cost_R {_m.get('med_cost_R')}**")

        st.subheader("What the cost demands vs what the signal delivers")
        st.dataframe(_r["rr_curve"], use_container_width=True, hide_index=True)
        st.caption(
            "`need%` is the breakeven win rate implied by cost alone: "
            "**p = (1 + cost_R) / (1 + R:R)**. `gap` is measured minus required \u2014 "
            "it must be POSITIVE for the setting to pay.")
        st.warning(
            "\u26a0\ufe0f **Read `gap` together with `tgtHits%`.** The breakeven formula "
            "assumes every win is a FULL target hit. At a wide target that is mostly false "
            "\u2014 when `tgtHits%` is low, most 'wins' are small time-stop exits worth a "
            "fraction of R, so a positive `gap` there can still sit beside a negative `E_R`. "
            "**`E_R` is the number that decides it**; `gap` only shows how far the cost bar is "
            "from the hit rate.")
        _e = _r["summary"]
        _cc = st.columns(6)
        _cc[0].metric("trades", _e["n"])
        _cc[1].metric("win rate", f"{_e['win%']:.1f}%")
        _cc[2].metric("expectancy", f"{_e['expectancy_R']:+.3f}R")
        _cc[3].metric("t-stat", _e["t"])
        _cc[4].metric("median hold", f"{int(_t['mins'].median())}m")
        _cc[5].metric("1R", f"{_t['risk_bps'].median():.1f}bps")
        _w = _t["why"].value_counts().rename_axis("exit").reset_index(name="n")
        _w["share%"] = (100 * _w["n"] / len(_t)).round(1)
        _c1, _c2 = st.columns(2)
        _c1.markdown("**How trades ended**")
        _c1.dataframe(_w, use_container_width=True, hide_index=True)
        _c1.caption("`session` = squared off at the close because the time stop had not been "
                    "reached. A scalp does not carry.")
        _c2.markdown("**By tag**")
        _c2.dataframe(_t.groupby("tag")["R"].agg(["count", "mean"]).round(3)
                      .rename(columns={"count": "n", "mean": "E_R"}).reset_index()
                      .sort_values("n", ascending=False),
                      use_container_width=True, hide_index=True)
        with st.expander(f"All {len(_t)} trades"):
            st.dataframe(_t.sort_values("ts", ascending=False), use_container_width=True,
                         hide_index=True)
        st.caption(
            "\U0001f9ea **Assumptions.** Confirm bar counted CLOSED-ONLY (indexing a 1m bar "
            "to the 5m bar CONTAINING it is what made this lane's first replay print "
            "+16.6bps at t=33). Ambiguous bar resolves to the STOP. Hard session-end exit. "
            "Cost per name from `scalp.cost_parts` at your size and the name's price. "
            "**The maker fill model is OPTIMISTIC**: it fills whenever price TOUCHES the "
            "limit, whereas a real resting order sits in a queue and often does not fill on a "
            "touch \u2014 so the true maker win rate is below what is shown here.")
        st.stop()

    # ── HORIZON LANE — the 20 most volatile Nifty 100 names, on the board's four horizons ──
    # The same Trade horizon and Upper-TF S/R controls the Intraday board carries, so a setup
    # read there can be checked here against every time it fired before. Signals are built
    # ONCE per (horizon, lens, years, universe) behind the Run button; every exit knob below
    # re-walks those signals instantly, so dragging R:R never re-replays the tape.
    _hz_opts = paper_hz.HORIZON_ORDER
    _r1 = st.columns([3, 2, 2, 2])
    _hz = _r1[0].selectbox(
        "Trade horizon (sets both timeframes)", _hz_opts, index=_hz_opts.index("btst"),
        key="paper_hz", format_func=lambda k: paper_hz.HORIZONS[k]["label"],
        help=("**Pick the HOLD, and the timeframes follow** — same presets as the Intraday "
              "board.\n\n| Horizon | Trigger | Confirm | Upper-TF S/R | History |\n"
              "|---|---|---|---|---|\n"
              "| Sml-Intraday | 5m | 15m | 1h | 2 yr of 5m bars |\n"
              "| Intraday | 15m | 1h | 4h | 2 yr of 15m bars |\n"
              "| BTST | 1h | 4h | 1D | 2 yr of 15m bars |\n"
              "| Swing | 4h | 1D | 1W | 2 yr of 15m bars |\n"
              "| Positional | 1D | 1W | 1M | 8 yr EOD archive |\n\n"
              "Sml-Intraday and Intraday trades are **squared off at the session's last "
              "bar**. The intraday-built horizons read Tradebot's 2-year 5- and 15-minute "
              "downloads plus this page's broker top-up — not the 60-day live fetch.\n\n"
              "⚠ **Sml-Intraday has the tightest stop on the page** (one 5m ATR ≈ 0.2–0.3% "
              "of price), so the same ~7bps intraday cost is the LARGEST fraction of risk "
              "here. It is a paper-page horizon only; the live board has no 5m frame."))
    _HZ = paper_hz.HORIZONS[_hz]
    _room = _r1[1].selectbox(
        "Upper-TF S/R (one frame up)", ["All", *paper_hz.ROOM_BUCKETS[:3]], index=0,
        key="paper_room",
        help=(f"The wall on the ONE frame above the pair — **{_HZ['up']}** for this horizon "
              "— in the trade's direction (a ceiling over a long, a floor under a short), "
              "measured in trigger-frame ATR. Same rule and thresholds as the board's "
              "`big wall` column: ✅ **Has room** ∞ or ≥ 1 ATR · ⚠ **Tight** 0.5–1 ATR · "
              "🧱 **Capped** < 0.5 ATR.\n\nFiltering here changes WHICH signals are taken. "
              "The *By Upper-TF S/R* table below measures all three buckets on the same "
              "signals, so whether the filter earns its place is read off evidence."))
    _lens = _r1[2].radio(
        "Which lens?", ["STRUCTURE", "SR"], horizontal=True, key="paper_lens",
        format_func=lambda k: {"STRUCTURE": "📐 Structure", "SR": "🧲 S/R"}[k],
        help=("📐 **Structure** — trade when the confirm-frame box × trigger-frame structure "
              "read takes a SIDE.\n\n🧲 **S/R** — trade when both frames mark a level at the "
              "same price and price stands on it: LONG at a support, SHORT at a resistance. "
              "Measured on this board: a shared support tends to BREAK, not bounce."))
    _umode = _r1[3].radio(
        "Universe", ["pit", "today"], horizontal=True, key="paper_umode",
        format_func=lambda k: {"pit": "Point-in-time", "today": "Today's 20"}[k],
        help=("**Point-in-time** (honest) — the top 20 by ATR% is re-ranked every month on "
              "data that ended BEFORE the month began; a name only trades in months it was "
              "really in the list.\n\n**Today's 20** — the current list across all of history. "
              "⚠️ Look-ahead: those names are in the list BECAUSE they were volatile, so the "
              "past is judged by a filter it could not have known.\n\nBoth use TODAY's "
              "Nifty 100 membership (NSE publishes no free historical constituent file)."))

    _r2 = st.columns([2, 2, 2, 2, 2])
    _rr = _r2[0].slider("Reward multiple (R:R)", 1.0, 5.0, 2.0, 0.5, key="paper_rr",
                        help="Target = this × the initial risk. The R:R sweep below reports "
                             "every setting at once.")
    _stop_atr = _r2[1].slider("Stop (× ATR)", 0.5, 3.0, 1.0, 0.25, key="paper_stopatr",
                              help="1R = this × the TRIGGER frame's ATR.")
    _h0, _h1 = paper_hz.HOLD_RANGE[_hz]
    _maxbars = _r2[2].slider(f"Time stop ({_HZ['ltf']} bars)", _h0, _h1,
                             paper_hz.DEFAULT_HOLD[_hz], 1, key=f"paper_maxbars_{_hz}",
                             help=("Close at the market after this many trigger bars. "
                                   "Defaults: Intraday 12×15m (3h, and square-off at the "
                                   "close regardless) · BTST 6×1h = one session · Swing "
                                   "10×4h = 5 sessions · Positional 20 days."))
    # INTRADAY PAYS THE MIS SHEET, NOT DELIVERY. Squared-off equity carries STT on the sell leg
    # only (2.5bps vs 10bps each way on delivery), so charging 22bps to an intraday trade would
    # overstate its bill ~3x. The default comes from scalp.cost_parts at ₹2L, the same sheet the
    # scalper lane prints line by line.
    _cost_def = (round(float(sum(scalp.cost_parts(scalp.DEFAULT_POSITION, 1000.0).values())), 1)
                 if paper_hz.SQUARE_OFF[_hz] else float(config.COST_BPS))
    _cost = _r2[3].number_input("Cost (bps round trip)", 0.0, 100.0, _cost_def, 1.0,
                                key=f"paper_cost_{_hz}",
                                help=("Charged **in R**: a flat bps charge is a different "
                                      "fraction of risk for every stop width.\n\nDefault: "
                                      "Intraday = the MIS sheet at ₹2L incl. a 1-tick spread; "
                                      "other horizons = the 22bps delivery round trip."))
    _src = paper_hz.SOURCE[_hz]
    _intra_src = _src != "1D"
    # 5m is 3x the bars of 15m and every one goes through the real structure code, so the
    # default window is a year there -- two years is still one click away.
    _ydef = 1 if _src == "5m" else (2 if _intra_src else 3)
    _yrs = _r2[4].slider("Years of history", 1, 2 if _intra_src else 8, _ydef, 1,
                         key=f"paper_years_{_hz}",
                         help="5- and 15-minute history starts 2024-06, so the intraday-built "
                              "horizons are capped at 2 years (Sml-Intraday defaults to 1: three "
                              "times the bars of 15m). Positional reads the 8-year EOD archive.")
    _sides = st.pills("Sides", ["LONG", "SHORT"], selection_mode="multi",
                      default=["LONG", "SHORT"], key="paper_sides",
                      help=("A SHORT held overnight is not a cash-equity trade (a delivery "
                            "short cannot be carried). On BTST / Swing / Positional read the "
                            "short side as a stock-futures proxy — all 20 names are F&O."))
    if not _sides:
        st.warning("Pick at least one side.")
        st.stop()

    # ── the focus universe, shown before anything runs ──
    @st.cache_data(show_spinner=False, ttl=3600)
    def _focus20(_stamp):
        _syms = paper_hz.nifty100()
        _d = paper_hz.daily_adjusted(_syms, start=(pd.Timestamp(_stamp) - pd.Timedelta(days=260))
                                     .strftime("%Y-%m-%d"))
        return paper_hz.vol_rank(_d, as_of=pd.Timestamp(_stamp) + pd.Timedelta(days=1)), len(_syms)

    try:
        _top, _n100 = _focus20(str(last))
    except Exception as _e:                   # noqa: BLE001 — DuckDB lock (DCM writer)
        st.error(f"EOD archive unavailable — {str(_e)[:240]}")
        st.stop()
    with st.expander(f"🎯 Focus universe — the {paper_hz.N_NAMES} most volatile of the Nifty 100 "
                     f"(ATR%, last {paper_hz.VOL_WINDOW} sessions to {pd.Timestamp(last).date()})",
                     expanded=False):
        if _top.empty:
            st.error("Could not rank the universe — the EOD archive returned nothing.")
        else:
            st.dataframe(_top[["rank", "symbol", "atr%", "close"]], hide_index=True,
                         width="stretch", height=260)
        st.caption(f"Nifty 100 list: {_n100} names from NSE (`ind_nifty100list.csv`, cached "
                   f"{paper_hz.universe_asof()}). Ranked by **ATR%** (mean true range ÷ close) — "
                   "the unit a stop and a target are measured in — not by beta. "
                   "Split-adjusted before ranking.")
        if st.button("⟳ Refresh the Nifty 100 list from NSE", key="paper_n100"):
            paper_hz.nifty100(refresh=True)
            _focus20.clear()
            st.rerun()

    if _intra_src:
        _tp = [paper_hz.load_bars(s, _src) for s in _top["symbol"].head(3)] if not _top.empty else []
        _tape = max((f["ts"].max() for f in _tp if not f.empty), default=None)
        _age = ((pd.Timestamp(last) - pd.Timestamp(_tape).normalize()).days
                if _tape is not None else None)
        _tc = st.columns([5, 2])
        if _tape is None or (_age is not None and _age > 4):
            _tc[0].warning(f"⏳ {_src} history ends **{_tape}** — "
                           f"{_age} days behind the archive. Trades after that date cannot "
                           "appear until it is topped up from the broker.")
        else:
            _tc[0].caption(f"{_src} history through **{_tape}**.")
        if _tc[1].button(f"⟳ Top up {_src} history", key="paper_topup",
                         help="Pulls the missing tail for every Nifty 100 name from Fyers in "
                              "90-day chunks. Needs a live token; ~1–2 minutes."):
            _pb = st.progress(0.0, text=f"Fetching {_src} bars…")
            paper_hz.topup_bars(paper_hz.nifty100(), _src,
                               progress=lambda f, s: _pb.progress(f, text=f"{s}…"))
            st.cache_data.clear()
            st.rerun()

    @st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=8)
    def _hz_bundle(hz, lens, yrs, umode, _stamp):
        return paper_hz.build_bundle(hz, lens=lens, years=float(yrs), universe_mode=umode)

    _key = ("paper_hz", _hz, _lens, _yrs, _umode)
    if st.button("▶ Run the simulation", type="primary", key="paper_go"):
        st.session_state["paper_key"] = _key
    if st.session_state.get("paper_key") != _key:
        # A RUN IS EXPENSIVE AND MUST BE ASKED FOR — but only the SIGNAL replay is. Exit knobs
        # (R:R, stop, time stop, cost, sides, Upper-TF) re-walk the cached signals instantly.
        st.caption("⬆ Pick the horizon, lens and universe, then press **Run**. Signal replay "
                   "takes ~1–4 minutes on the 15m-built horizons and ~5–15 on Sml-Intraday (5m "
                   "is three times the bars; every bar goes through the real structure / level "
                   "code). After that every other knob is instant.")
        st.stop()
    with st.spinner(f"Replaying every {_HZ['ltf']} bar through the real structure / level code…"):
        _bundle = _hz_bundle(_hz, _lens, _yrs, _umode, str(last))
    _meta = _bundle["meta"]
    if not _bundle["sig"]:
        _hz_bundle.clear()                    # a failed read must not be cached for 6 hours
        st.error(f"No signals. {_meta.get('error', '')}")
        st.stop()

    _wk = dict(rr=float(_rr), stop_atr=float(_stop_atr), max_bars=int(_maxbars),
               cost_bps=float(_cost), sides=tuple(_sides))
    _all = paper_hz.walk_bundle(_bundle, room=_room, **_wk)
    if _all.empty:
        st.warning("No trades under these settings. Loosen the Upper-TF filter or add a side.")
        st.stop()
    st.caption(f"**{_HZ['ltf']} trigger / {_HZ['htf']} confirm / {_HZ['up']} upper-TF** · "
               f"{_meta['start']} → {_meta['end']} · universe "
               f"{'point-in-time top ' if _umode == 'pit' else 'today’s top '}{_meta['n']} "
               f"({len(_bundle['sig'])} names traded at some point) · stop {_stop_atr}×ATR · "
               f"cost {_cost:g}bps · Upper-TF filter: {_room}")
    if _meta.get("missing"):
        st.caption("No usable history for: " + ", ".join(_meta["missing"]))

    _pend = _all[_all["status"] == "PENDING"]
    _open = _all[_all["status"] == "OPEN"]
    _closed = _all[_all["status"] == "CLOSED"]
    _cols_live = ["symbol", "side", "setup", "signal_ts", "entry", "stop", "target", "risk%",
                  "upper_tf", "room"]
    _cfg = {
        "result": st.column_config.TextColumn("Result", help="✅ WIN = made money AFTER cost. "
                                              "❌ LOSS = lost money after cost. A target hit is "
                                              "almost always a win; a time-limit exit a few "
                                              "paise up can still be a LOSS once cost is paid."),
        "symbol": st.column_config.TextColumn("Stock"),
        "side": st.column_config.TextColumn("Side", help="LONG = bought first; SHORT = sold first."),
        "signal_ts": st.column_config.DatetimeColumn("Signal bar", format="YYYY-MM-DD HH:mm"),
        "entry_ts": st.column_config.DatetimeColumn("Bought/sold at", format="DD-MMM HH:mm"),
        "exit_ts": st.column_config.DatetimeColumn("Closed at", format="DD-MMM HH:mm"),
        "entry": st.column_config.NumberColumn("Entry ₹", format="%.2f"),
        "exit": st.column_config.NumberColumn("Exit ₹", format="%.2f"),
        "stop": st.column_config.NumberColumn("Stop ₹", format="%.2f"),
        "target": st.column_config.NumberColumn("Target ₹", format="%.2f"),
        "exit_how": st.column_config.TextColumn("How it ended"),
        "pnl_pct": st.column_config.NumberColumn(
            "P&L % (after cost)", format="%+.2f%%",
            help="Price move in the trade's favour, as % of entry, minus the round-trip cost."),
        "pnl_rs": st.column_config.NumberColumn("P&L ₹ per share (before cost)", format="%+.2f"),
        "R": st.column_config.NumberColumn(
            "Result in R", format="%+.2f",
            help="R = multiples of the risk taken. +1.00 = won as much as the stop would have "
                 "lost; −1.00 = the full stop. After cost."),
        "R_gross": st.column_config.NumberColumn("R before cost", format="%+.2f"),
        "cost_R": st.column_config.NumberColumn("Cost in R", format="%.2f"),
        "bars": st.column_config.NumberColumn(f"Held ({_HZ['ltf']} bars)"),
        "setup": st.column_config.TextColumn("Setup"),
        "upper_tf": st.column_config.TextColumn(f"{_HZ['up']} wall (price ×touches)"),
        "up_gap_atr": st.column_config.NumberColumn(
            "Distance to wall (ATR)", format="%.2f",
            help="In ATR = Average True Range of the trigger frame. ∞ = no wall in the way."),
        "room": st.column_config.TextColumn("Upper-TF S/R"),
        "risk%": st.column_config.NumberColumn("Risk % (entry→stop)", format="%.2f"),
    }

    def _tint(df, col="result"):
        # Row colour follows the RESULT, not the exit reason: green made money after cost,
        # red lost it. Low alpha so the numbers stay readable in both themes.
        good = df[col].astype(str).str.startswith("✅").to_numpy()
        css = np.where(good, "background-color: rgba(34,197,94,0.16)",
                       "background-color: rgba(239,68,68,0.16)")
        return pd.DataFrame(np.repeat(css[:, None], df.shape[1], axis=1),
                            index=df.index, columns=df.columns)

    st.subheader("🔔 Signals on the latest bar — fill at the next open")
    if _pend.empty:
        st.caption(f"No stock fired on the last {_HZ['ltf']} bar of the data ({_meta['end']}).")
    else:
        st.dataframe(_pend[_cols_live], hide_index=True, width="stretch", column_config=_cfg)
        st.caption("Entry/stop/target are quoted off the signal bar's close; the simulator "
                   "fills at the NEXT bar's open, so the real levels shift by the gap.")

    st.subheader("📂 Open positions — marked to the last bar")
    if _open.empty:
        st.caption("None open at the end of the data.")
    else:
        _ov = paper_hz.trade_view(_open, float(_cost))
        _ov["result"] = np.where(_ov["R"] > 0, "✅ in profit", "❌ in loss")
        st.dataframe(_ov[["result", "symbol", "side", "entry_ts", "entry", "exit", "pnl_pct",
                          "R", "stop", "target", "setup", "upper_tf", "room"]]
                     .style.apply(_tint, axis=None),
                     hide_index=True, width="stretch",
                     column_config={**_cfg, "exit": st.column_config.NumberColumn(
                         "Last price ₹", format="%.2f")})
        st.caption("Still running, so NOT counted in any result below.")

    # ── TRADE LOG — every closed trade, coloured by whether it made money ─────────────
    _v = paper_hz.trade_view(_closed, float(_cost))
    st.subheader("📋 Trade log — every closed trade")
    st.caption("Each row is ONE simulated trade: the setup fired on a bar's close, the trade "
               "was entered at the next bar's open, and closed at the stop, the target, the "
               "time limit or the session close. **Green = made money after cost, red = lost "
               "money.**")
    _f = st.columns([2, 2, 2, 3])
    _period = _f[0].selectbox(
        "Period", ["Last session", "Last 5 sessions", "Last 20 sessions", "Last 60 sessions",
                   "Everything"], index=1, key="paper_period")
    _res_f = _f[1].segmented_control("Result", ["All", "✅ Wins", "❌ Losses"], default="All",
                                     key="paper_resf") or "All"
    _side_f = _f[2].segmented_control("Side", ["Both", "LONG", "SHORT"], default="Both",
                                      key="paper_sidef") or "Both"
    _pick = _f[3].multiselect("Stocks", sorted(_v["symbol"].unique()), key="paper_pick",
                              placeholder="All stocks")
    _days = sorted(pd.to_datetime(_v["entry_ts"]).dt.normalize().unique())
    _nd = {"Last session": 1, "Last 5 sessions": 5, "Last 20 sessions": 20,
           "Last 60 sessions": 60}.get(_period)
    _log = _v
    if _nd and _days:
        _log = _log[pd.to_datetime(_log["entry_ts"]).dt.normalize() >= _days[-min(_nd, len(_days))]]
    if _side_f != "Both":
        _log = _log[_log["side"] == _side_f]
    if _pick:
        _log = _log[_log["symbol"].isin(_pick)]
    # The scoreboard describes the filtered set BEFORE the Wins/Losses view narrows it --
    # otherwise picking "Wins" would print a 100% win rate.
    _scope = _log
    if _res_f == "✅ Wins":
        _log = _log[_log["R"] > 0]
    elif _res_f == "❌ Losses":
        _log = _log[_log["R"] <= 0]

    _wn, _ls = int((_scope["R"] > 0).sum()), int((_scope["R"] <= 0).sum())
    _sb = st.columns(6)
    _sb[0].metric("Trades", f"{len(_scope):,}")
    _sb[1].metric("✅ Wins", f"{_wn:,}")
    _sb[2].metric("❌ Losses", f"{_ls:,}")
    _sb[3].metric("Win rate", f"{100 * _wn / max(len(_scope), 1):.1f}%")
    _sb[4].metric("Avg P&L per trade",
                  f"{_scope['pnl_pct'].mean() if len(_scope) else 0:+.2f}%",
                  help="Average % gained or lost per trade, after cost.")
    _sb[5].metric("Net result", f"{_scope['R'].sum():+.1f}R",
                  help="Sum of every trade's result in R (multiples of risk), after cost. "
                       "Risking ₹1,000 per trade, this × ₹1,000 is the rupee outcome.")

    _show = ["result", "symbol", "side", "entry_ts", "entry", "exit_ts", "exit", "exit_how",
             "pnl_pct", "R", "stop", "target", "bars", "setup", "upper_tf", "up_gap_atr", "room",
             "R_gross", "cost_R", "pnl_rs", "signal_ts"]
    _cap = 2000                                     # colouring 10k+ rows stalls the browser
    if _log.empty:
        st.info("No trades match these filters.")
    else:
        st.dataframe(_log[_show].head(_cap).style.apply(_tint, axis=None), hide_index=True,
                     width="stretch", height=460, column_config=_cfg)
        if len(_log) > _cap:
            st.caption(f"Showing the newest {_cap:,} of {len(_log):,}. Narrow the period or "
                       "use the CSV for all of them.")

    with st.expander("📅 Day by day — did each session make or lose money?", expanded=False):
        _dsb = paper_hz.day_scoreboard(_scope)
        if not _dsb.empty:
            st.dataframe(_dsb.style.apply(_tint, col="day_result", axis=None),
                         hide_index=True, width="stretch", height=320,
                         column_config={"day": st.column_config.DateColumn("Session"),
                                        "day_result": st.column_config.TextColumn("Day"),
                                        "net_R": st.column_config.NumberColumn(
                                            "Net R", format="%+.2f"),
                                        "avg_pnl_pct": st.column_config.NumberColumn(
                                            "Avg P&L %", format="%+.2f%%")})
    st.download_button("⬇ All trades as CSV", _v.to_csv(index=False).encode(), key="paper_csv",
                       file_name=f"paper_{_hz}_{_lens}_{_rr:g}R.csv", mime="text/csv")

    _sm = paper_hz.summarize(_all)
    if not _sm:
        st.stop()
    st.subheader(f"Result at 1:{_rr:g}")
    _m = st.columns(6)
    _m[0].metric("trades", f"{_sm['n']:,}")
    _m[1].metric("win rate", f"{_sm['win%']:.1f}%")
    _m[2].metric("expectancy", f"{_sm['expectancy_R']:+.3f}R",
                 help="Mean R per closed trade, net of cost. The number that decides it.")
    _m[3].metric("t (per trade)", _sm["t"])
    _m[4].metric("t (by session)", _sm["t_clustered"],
                 help=("Trades CLUSTERED by entry session. Twenty volatile names are one "
                       "market: on a gap-down morning half of them stop out together, and the "
                       "per-trade t counts those as independent. Trust this one. |t| under ~2 "
                       "= indistinguishable from zero."))
    _m[5].metric("max drawdown", f"{_sm['max_dd_R']:.1f}R")

    st.markdown("**R:R sweep — same signals, every target** (win rate is not independent of "
                "the target)")
    _sw = paper_hz.rr_sweep(_bundle, room=_room, stop_atr=float(_stop_atr),
                            max_bars=int(_maxbars), cost_bps=float(_cost), sides=tuple(_sides))
    st.dataframe(_sw, hide_index=True, width="stretch")
    if not _sw.empty and float(_sw["expectancy_R"].max()) <= 0:
        st.error("⛔ **Every reward multiple is NEGATIVE after cost.** No R:R rescues a signal "
                 "with no directional edge — it only reshuffles the same negative expectancy.")

    _c1, _c2 = st.columns(2)
    with _c1:
        st.markdown(f"**By Upper-TF S/R ({_HZ['up']})** — same signals, each bucket alone")
        st.dataframe(paper_hz.by_room(_bundle, **_wk), hide_index=True, width="stretch")
        st.caption("If ✅ Has room does not beat 🧱 Capped here, the filter is a chart "
                   "preference, not an edge.")
    with _c2:
        st.markdown("**How trades ended**")
        _why = _closed["why"].value_counts().rename_axis("exit").reset_index(name="n")
        _why["share%"] = (100 * _why["n"] / len(_closed)).round(1)
        _why["mean R"] = _why["exit"].map(_closed.groupby("why")["R"].mean()).round(2)
        st.dataframe(_why, hide_index=True, width="stretch")
        st.caption("`gap-stop` = the bar OPENED beyond the stop and filled there — a loss "
                   "worse than −1R. The old simulator capped these at −1R.")

    _c3, _c4 = st.columns(2)
    with _c3:
        st.markdown("**By name**")
        _bn = (_closed.groupby("symbol")["R"].agg(["count", "mean", "sum"]).round(3)
               .rename(columns={"count": "n", "mean": "E_R", "sum": "total_R"})
               .sort_values("total_R", ascending=False).reset_index())
        st.dataframe(_bn, hide_index=True, width="stretch", height=300)
    with _c4:
        st.markdown("**By setup**")
        st.dataframe(_closed.groupby("setup")["R"].agg(["count", "mean"]).round(3)
                     .rename(columns={"count": "n", "mean": "E_R"})
                     .sort_values("n", ascending=False).reset_index(),
                     hide_index=True, width="stretch", height=300)

    _eq = _closed.sort_values("entry_ts").copy()
    _eq["cum_R"] = _eq["R"].cumsum()
    st.line_chart(_eq.set_index("entry_ts")["cum_R"], height=220)
    st.caption("Cumulative R, closed trades in entry order.")

    st.caption(
        "🧪 **Assumptions, in one place.** Signal at a bar's CLOSE reads that bar and earlier; "
        "entry at the NEXT bar's open. A higher-frame bar counts only once it has CLOSED "
        "(weekly from Friday 15:30, monthly from month-end). Prices split-adjusted. A bar "
        "that OPENS through the stop or target fills at that open; a bar containing both is "
        "a STOP. One position per name at a time. Intraday squared off at the session's last "
        "bar. Trades still running at the end are OPEN and excluded. Cost in R. **Not "
        "modelled:** slippage beyond the cost figure, short-borrow, position sizing, and "
        "historical index membership (survivorship) — each makes the real number worse.")
    st.stop()


if tf == "🏛️ Index Management":
    # Its own LANE and deliberately ABOVE the token gate: it reads NSE's website feed, not
    # Fyers, so it spends none of the broker quota Tradebot runs close to (~4,237 of 5,000
    # data calls a day) and it works with a dead broker session. st.stop() keeps the live
    # boards from also drawing.
    index_mgmt.render_page(st)
    st.stop()
    raise SystemExit  # st.stop() is a no-op outside a script-run context (tests, tooling)

if tf == "📊 Index F&O Management":
    # NSE's index option chain, 17 strikes around the money. Same reasons as Index Management
    # for sitting above the token gate: NSE website feed, zero Fyers calls.
    index_fno.render_page(st)
    st.stop()
    raise SystemExit  # st.stop() is a no-op outside a script-run context (tests, tooling)

if tf == "🏭 Sector Leaders (5–10d)":
    # EOD archive only, above the token gate like Arbitrage: a 5-10 session read needs no live
    # quote, so it spends no Fyers calls and works with a dead broker session.
    sector_leaders.render_page(date, st)
    st.stop()
    raise SystemExit  # st.stop() is a no-op outside a script-run context (tests, tooling)

if tf == "🧮 Arbitrage":
    # Its own LANE, not a tab inside another board, because it answers a different question
    # from every other page here: not "what do I trade tonight" but "which of the classic
    # arbitrages are even real for this account". It renders from EOD only -- no Fyers token,
    # no live quotes -- so it works when the broker session is dead, and st.stop() keeps the
    # live lanes from also drawing.
    arb.render_page(date, st)
    st.stop()
    raise SystemExit  # st.stop() is a no-op outside a script-run context (tests, tooling)

if tf == "Intraday":
    # The index strip is RESERVED here and FILLED further down. Streamlit renders in
    # execution order, so a container claims the top of the page now while the code that
    # fills it still runs after the token and market-closed gates. Rendering it inline up
    # here instead would put three tiles above an error on a dead token -- the quotes need
    # the same token the gate is about to reject.
    _index_slot = st.container()
    st.title("Live Intraday Board  ·  " + ("NSE" if live.board_on_nse() else "Fyers"))
    with st.expander("❓ How to use this board — purpose, the two lanes, where BTST-CARRY is"):
        st.markdown(HELP_INTRADAY)
    tok = live.token_status()
    st.caption(tok["describe"])
    if not tok["usable"]:
        st.error("Fyers token not usable (daily ~06:00 IST expiry). Re-auth in Tradebot "
                 "(`python fyers_auth.py`), then refresh. Live board needs a fresh token.")
        st.stop()

    # market-closed gate: Fyers /quotes returns unreliable indicative prices outside
    # the session (lp far off the real close, junk volume). Don't render junk.
    if not live.market_open() and not test_mode:
        st.info("🔒 **Market closed** (live scan runs Mon–Fri 09:15–15:30 IST). Fyers "
                "quotes outside the session are unreliable indicative prices, so the live "
                "board is hidden to avoid showing junk.\n\n*(To exercise the live UI now, "
                "tick 🧪 Test mode in the sidebar.)*")
        st.stop()
    if not live.market_open() and test_mode:
        st.warning("🧪 **TEST MODE** — market is closed; data below is UNRELIABLE off-hours "
                   "Fyers (indicative prices, junk volume). Layout/flow testing only.")

    def _render_fyers_budget():
        """The Fyers daily-budget meter and, once the cap is hit, the NSE-fallback notice.
        Drawn inside the 5s index-strip fragment so the count moves while you watch."""
        b = live.budget_status()
        cap, ours = b["cap"], b["ours"]
        kinds = " · ".join(f"{k} {n:,}" for k, n in sorted(b["by_kind"].items())) or "none yet"
        if live.board_on_nse():
            # FEED SPLIT (10 Dec 2026): this board reads NSE's website by choice; the Fyers
            # budget is the Index F&O page's. Same limits as the old cap fallback.
            st.caption(
                f"🟦 **Source: NSE's website (by choice)** — Fyers is kept for the Index F&O "
                f"option chains ({ours:,} of {cap:,} Fyers calls used today: {kinds}). Quotes, "
                f"indices and 1D are full-fidelity; intraday bars = NSE's minute prices + REAL "
                f"volume and VWAP from NSE's cumulative quote tape (recorded every minute by the "
                f"capture job; NSE refreshes it every 2-4 min, so single 5m bars are lumpy but "
                f"running totals are exact; the footprint trigger can fire only from the tape's "
                f"first snapshot of the day). High/low from minute samples. Past-date Replay needs Fyers "
                f"(already-fetched dates still open). `EQBTST_BOARD_FEED=fyers` switches back.")
            return
        if b["capped"]:
            _others = (f" Before that this board had sent **{b['ours_at_cap']:,}**, so about "
                       f"**{b['others_at_cap']:,}** were spent by the login's other user(s) "
                       f"— Tradebot's capturer (its VM count is not visible from here)."
                       if b["ours_at_cap"] is not None else "")
            st.error(
                f"🚫 **Fyers daily data limit reached at {b['cap_at']} — 0 of {cap:,} left** "
                f"(confirmed by the broker, not estimated).{_others}\n\n"
                f"↪ **Now running on NSE's website.** Quotes, indices and the 1D frame are "
                f"full-fidelity (1D = EOD archive + today's NSE bar). Intraday frames = prior "
                f"days from the local cache of earlier Fyers fetches + today's bars built from "
                f"NSE's minute prices: **no volume** (the footprint trigger cannot fire), VWAP = "
                f"NSE's published session average, high/low from minute samples. Names with no "
                f"cached history show **n/a on 1h/2h/4h** rather than a starved label. Fyers is "
                f"re-tried every 10 min; full service returns at the broker's daily reset.")
            return
        _tb = (f" · Tradebot on this PC **{b['tradebot_local']:,}**"
               if b["tradebot_local"] is not None else "")
        _bud = ""
        if b["budget"]:
            _bud = (f" · own budget **{b['budget']:,}**"
                    + (" — **spent, running on NSE**" if b["budget_spent"] else ""))
        st.progress(min(1.0, (cap - b["left"]) / cap) if cap else 0.0,
                    text=(f"📶 Fyers data calls today — this board **{ours:,}** ({kinds}){_tb}"
                          f"{_bud} · **≤ {b['left']:,} of {cap:,} left**"))
        st.caption("'Left' is an upper bound: the cap is per login and Tradebot's VM spends "
                   "from the same pool without this board seeing it. When the broker refuses, "
                   "it becomes exact (0) and the board switches to NSE by itself."
                   + (" **Source right now: NSE.**" if b["src"] == "NSE" else ""))

    # ── HEADLINE INDEX STRIP ──────────────────────────────────────────────────────────
    # Deliberately AFTER the token and market-closed gates, not under the title: both of
    # those st.stop() the page, so rendering above them would put three blank tiles on a
    # screen whose actual problem is a dead token -- an unreadable quote and an unusable
    # session would look identical.
    #
    # ITS OWN 5s FRAGMENT so the prices stay live without re-running the whole page (a full
    # rerun re-scans the universe). live.index_quotes() widens its own memo to 60s when the
    # market is shut, so this does not spend the /quotes budget on off-hours junk.
    #
    # INTRADAY LANE ONLY, on purpose. BTST and Arbitrage are EOD engines that are documented
    # to work with a dead broker session; hanging live quotes off them would break that. And
    # Replay must never see a live price at all -- that is a lookahead, and sealing the
    # future is the entire point of that lane.
    @st.fragment(run_every="5s")
    def _render_index_strip():
        _render_fyers_budget()
        rows, stamp = live.index_quotes()
        for col, r in zip(st.columns(len(rows)), rows):
            if r["lp"] is None:
                # A MISSING QUOTE IS SAID OUT LOUD. Fyers returns lp=None for an unknown
                # index name rather than erroring, so a silent blank here would read as
                # "market closed" when it actually means the symbol is wrong.
                col.metric(r["name"], "—", help="Quote unavailable for this index right now.")
            else:
                # POINTS then PERCENT: "-95.25 (-0.39%)". The points answer "how far did
                # it move", which a percent alone does not on an index whose levels differ
                # by 2.4x across the strip -- +0.92% on BANK is ~530 points, +0.03% on FIN
                # SERVICE is ~8. Streamlit colours the delta from the leading sign, so the
                # points must come first for the arrow to match the move.
                bits = []
                if r.get("ch") is not None:
                    bits.append(f"{r['ch']:+,.2f}")
                if r["chp"] is not None:
                    bits.append(f"({r['chp']:+.2f}%)" if bits else f"{r['chp']:+.2f}%")
                col.metric(r["name"], f"{r['lp']:,.2f}", " ".join(bits) or None)
        if stamp:
            st.caption(f"indices {stamp}" + ("" if live.market_open() else
                                             " · off-hours indicative, not a real print"))
    with _index_slot:                      # fills the container reserved above the title
        _render_index_strip()

    render_price_band()          # shared by BOTH lanes (structure scan + live snapshot)
    # ── VIEW TOGGLE — the old "Timeframe → stock list" dropdown is gone. Two lanes:
    #    • Live snapshot  = the validated 5s BTST accumulation board (unchanged, falls through).
    #    • Structure scan = the WHOLE liquid universe with its 6-TF structure, narrowed ONLY by
    #      the HTF/LTF structure filter. No day-move / close-strength pre-screen (Stage-1 gone).
    _, vcol = st.columns([2, 1])
    # Opens on STRUCTURE SCAN (user, 16 Dec 2026): the horizon dropdown + LONG/SHORT tabs are
    # where the user trades; Live snapshot is one click away. Session state keeps a choice
    # made in this tab across reruns. Only inside a real Streamlit run (same guard as the
    # pollers above): a test import of this module has no runtime, st.stop() does not stop
    # there, and the structure lane would fire a 265-name network scan from a unit test.
    view = vcol.radio("View", ["Live snapshot", "🔬 Structure scan"],
                      index=1 if st.runtime.exists() else 0, horizontal=True,
                      key="intraday_view",
                      help=(
                          "TWO LANES.\n\n"
                          "• LIVE SNAPSHOT — the validated lane. A 5s price-action scan for the "
                          "BTST accumulation footprint (delivery confirms at the close). This is "
                          "where BTST-CARRY lives.\n\n"
                          "• STRUCTURE SCAN — structure-first research. The ENTIRE F&O universe "
                          "(~270 names, NO turnover floor; the price band still applies) is pulled "
                          "on SIX timeframes, then YOU narrow it with the Higher-TF / Lower-TF "
                          "structure and delivery filters (e.g. BREAKOUT_UP on 4h + CONSOLIDATION "
                          "on 1h). No 1-day-bar pre-screen — the filters ARE the selection. Thin "
                          "names appear too; watch turn₹L for fill risk.\n\n"
                          "HONEST: the structure lane is intraday CONTEXT. Backtested −5bps at "
                          "every bar size; MTF alignment is unvalidated. The one validated trade "
                          "is BTST-CARRY on the 1-day bar at 15:25–15:29 → Live snapshot."))

    # ---- STRUCTURE-FIRST scan: full liquid universe, narrowed by the HTF/LTF filter ----
    if view == "🔬 Structure scan":
        # ── SCALPER MODE ────────────────────────────────────────────────────────────────
        # Top-right of this lane, above everything it changes. It is a LANE SWITCH, not a
        # fifth horizon preset, and it deliberately sits ABOVE the horizon dropdown rather
        # than beside the table: a control that reorders the widgets rendered above it reads
        # as a glitch, and scalper mode replaces the whole control block, not just the frames.
        #
        # WHY IT CANNOT BE A PRESET. At a five-minute hold the delivery columns, the F&O
        # block and `carry` all describe end-of-day or overnight state that cannot change
        # inside the trade, and every one of them costs an archive read. See eqbtst/scalp.py.
        _hd, _tg = st.columns([3, 1])
        _scalper = _tg.toggle(
            "⚡ **Scalper Mode**", value=False, key="scalper_mode",
            help=("Switch this lane to a **1-minute trigger inside a 5-minute box**, for a "
                  "1-5 minute hold (10 at the outside).\n\n"
                  "**What changes:** the delivery, F&O positioning, `carry` and sector-tilt "
                  "columns all disappear -- every one is an end-of-day or multi-week number "
                  "that cannot move inside a five-minute trade. They are replaced by expected "
                  "5-minute movement, YOUR round-trip cost, and whether the first can pay for "
                  "the second.\n\n"
                  "**The cost floor also changes**, and in your favour: an intraday square-off "
                  "pays ~5-12bps, not the 22bps delivery figure the rest of this board uses "
                  "(delivery STT is 0.1% on BOTH legs; intraday is 0.025% on the sell leg "
                  "only).\n\n"
                  "⚠ It is a **VETO, not a trigger**. Direction over five minutes measured "
                  "46.2% up across 457k observations -- the board will not give you a side."))
        if _scalper:
            scalp.render_page(st)
            st.stop()
            raise SystemExit   # st.stop() is a no-op outside a script-run context
        _hd.caption(
            "**Structure-first.** The **entire F&O universe** appears — **no 1-day-bar pre-screen, "
            "no turnover floor** (the price band above still applies). Set a **Higher-TF** and/or "
            "**Lower-TF** structure (and/or a delivery slider) below; only names where the filters "
            "hold survive, and those get levels / RSI / verdict on your **Lower TF**. "
            "⚠ **Watch `turn₹L`** (today's turnover, ₹lacs) — thin names now appear too, and a "
            "tape-reading level on a low-turnover name may be unfillable. 15m/1h/2h/4h include "
            "today's forming bar (can repaint); 1D/1W are from the EOD archive (leak-free).")
        st.session_state.setdefault("uni_nonce", 0)
        rsc1, rsc2 = st.columns([3, 1])
        # User, 15 Dec 2026: "rescan after every 1 hr till 3:30 when market opens, from 9:20".
        # The break-and-retest side is read off CLOSED higher-frame bars pinned at scan time, so a
        # break that FAILS (a bar closing back inside) only leaves the tab on the next scan.
        # 09:20 skips the first-minute feed (no day range yet); every :20 after lands 5 minutes
        # past an hourly close (10:15, 11:15 ...), and 13:20 / 15:20 follow the 4h closes.
        auto_struct = rsc1.toggle(
            "Auto re-scan every hour (09:20 → 15:20)", value=True, key="auto_struct_hourly",
            help="ON (default): the whole universe is re-scanned at 09:20, 10:20, 11:20, 12:20, "
                 "13:20, 14:20 and 15:20 while the market is open — 7 scans a day, each just "
                 "after an hourly bar has closed, so a break that failed drops off the LONG/SHORT "
                 "tabs within the hour. Prices and the retest distance still tick every 5s "
                 "between scans. The page must stay open for this to run. OFF: structure stays a "
                 "manual snapshot — ↻ re-scan universe to refresh.")
        if rsc2.button("↻ re-scan universe",
                       help="Force a fresh full-universe pull (~270 concurrent /history calls, "
                            "~30s). The scan is otherwise PINNED — moving a filter never re-scans, "
                            "so filtering stays instant."):
            st.session_state["uni_nonce"] += 1     # only this bumps the nonce → only this re-scans
            live._UNISCAN_CACHE.clear()            # also drop the module memo so it truly re-fetches
        # 🏭 SECTOR-BASED SELECTION — a different QUESTION, not another filter knob: first find
        # which SECTORS are trending (same structure rules, same two frames as the names), then
        # draw LONGS only from the top-4 up sectors and SHORTS only from the top-4 down sectors.
        # Drawn here (under ↻) by request; read further down where the list is built.
        sector_sel = rsc2.toggle(
            "🏭 Sector based selection", value=False, key="sector_sel",
            help=("**Pick the sectors first, then the stocks.**\n\n"
                  "Every sector gets its own chart — an **equal-weight index of its F&O names** "
                  "(each name's bar as a ratio to its own previous close, averaged, chained; one "
                  "bad print is clipped so it cannot move a sector). That chart is read with the "
                  "**exact same rules** as a stock, on the **same two frames** your Trade horizon "
                  "uses (e.g. Swing = 4h trigger / 1D confirm): breakout / trend / coil / range, "
                  "WHERE price sits in the higher-frame box, and the same setup tag and side.\n\n"
                  "**Top 4 UP** = sectors whose own setup reads LONG *and* more of their names "
                  "are LONG than SHORT, ranked by relative strength vs the whole universe "
                  "(higher-frame window 50%, lower-frame 25%) and breadth (25%). **Top 4 DOWN** "
                  "= the mirror. **Never padded** — if only 2 sectors are really trending up, "
                  "you get 2.\n\n"
                  "Then the lists: **LONG only from ↑ sectors, SHORT only from ↓ sectors**, and "
                  "every other filter you set still applies. Two new columns: `sec pick` (which "
                  "sector, its rank) and `vs sec%` (is the name LEADING its sector?).\n\n"
                  "⚡ No extra fetch — built from the bars the scan already pulled.\n\n"
                  "⚠ UNVALIDATED context, like the rest of this lane. The measured sector call is "
                  "the DCM 1-2 week `sector tilt`, shown beside each sector for comparison."))
        # ── STOCK UNIVERSE + SECTOR-STANCE SIDES (user, 21 Dec 2026) ─────────────────────
        # Which stocks the scan reads (F&O / Nifty 500 / every DCM sector-board stock), and
        # whether the LONG / SHORT tabs only take names from sectors DCM's Sector Performance
        # board calls LONG / SHORT. The universe is a scan input (changing it re-scans); the
        # gate is applied at render, so flipping it is instant.
        _uc1, _uc3, _uc2 = st.columns([1, 1, 2])
        _tier = _uc1.selectbox(
            "Stock universe", list(universe.TIERS), index=0, key="board_universe",
            format_func=lambda t: f"{universe.LABEL[t]} ({universe.SCAN_COST[t]} scan)",
            help=universe.HELP)
        _stance_gate = _uc2.toggle(
            "🧭 **LONG / SHORT only from sectors DCM calls LONG / SHORT (pressure > 40%)**", value=True,
            key="sec_stance_gate", help=SECTOR_GATE_HELP)
        # One toggle PER TIER (its own key), ON by default for "All" only (user, 21 Dec 2026).
        _px_cap = _uc3.toggle(
            f"💰 Share price under ₹{config.BOARD_MAX_PRICE:,.0f}", value=(_tier == "all"),
            key=f"px_cap_{_tier}",
            help=(f"Scan only stocks whose **last close** was under ₹{config.BOARD_MAX_PRICE:,.0f} "
                  "a share. Applied before the scan, so the left-out names cost no scan time, and "
                  "the list stays fixed all day (a stock crossing ₹1,000 intraday does not jump "
                  "in or out). ON by default for *All sector-board stocks* (21 Dec close: 444 of "
                  "715), OFF for F&O (96 of 218) and Nifty 500 (236 of 452). Flipping it "
                  "re-scans. A price filter, not an edge: a cheap share is not a better trade."))
        try:
            with st.spinner(f"Scanning {universe.LABEL[_tier]} on 6 timeframes "
                            f"({universe.SCAN_COST[_tier]} cold; instant once pinned)…"):
                sc = _uni_scan(st.session_state["uni_nonce"],
                               offhours=bool(test_mode and not live.market_open()),
                               tier=_tier,
                               max_price=config.BOARD_MAX_PRICE if _px_cap else None)
            st.session_state.pop("_uni_retried", None)      # success — clear the retry guard
        except Exception as _e:
            # DIAGNOSE THE CAUSE, DO NOT INFER IT FROM THE CLOCK. This branch used to decide
            # what to say purely from market_open(): open -> "transient, just hit re-scan";
            # closed -> "your token may be stale, re-auth". Those are exactly inverted for the
            # case that happens EVERY TRADING MORNING. The Fyers token expires ~06:00 IST, more
            # than three hours BEFORE the 09:15 open, so the normal first failure of the day is
            # a DEAD TOKEN while the market is OPEN — and the board would tell the user it was
            # transient and to keep pressing ↻, which can never fix it. Ask the token.
            _tok = live.token_status()
            _open = live.market_open()
            if not _tok["usable"]:
                st.session_state.pop("_uni_retried", None)
                st.error(
                    f"🔑 **The Fyers token is not usable — re-authenticate.** `{_tok['describe']}`"
                    "\n\nThe token expires around **06:00 IST every day**, which is before the "
                    "09:15 open, so this is the normal state of the first scan each morning. "
                    "**↻ re-scan will not fix it** — no number of retries will.\n\n"
                    "**Fix:** close this, run `run_dashboard.bat` (it checks the token and walks "
                    "you through re-auth), then come back.")
                st.stop()
            # Token is fine, so an empty scan really can be transient (the first seconds of the
            # session, or a quote-fetch miss). Auto-retry ONCE. Guarded so it can never loop.
            if _open and not st.session_state.get("_uni_retried"):
                st.session_state["_uni_retried"] = True
                st.session_state["uni_nonce"] += 1
                live._UNISCAN_CACHE.clear()
                st.rerun()
            st.session_state.pop("_uni_retried", None)
            st.info(
                (f"Universe scan came back empty — {_e}. Token is valid and the **market is "
                 "OPEN**, so this is a transient quote-fetch miss (or the very first seconds of "
                 "the session). It is **not cached** — just hit **↻ re-scan universe**.")
                if _open else
                (f"Universe scan unavailable — {_e}. The token is valid, so this is the market "
                 "being closed / pre-open. The live scan runs Mon–Fri 09:15–15:30 IST."))
            st.stop()
        # SCOPE OF THE S/R FILTER, read here because the pool is built here. The widget is
        # drawn down beside the table (same session_state pattern as the toggle it belongs to).
        _conf_on_pre = bool(st.session_state.get("mtf_conff", False))
        _conf_scope = str(st.session_state.get("mtf_confscope", "NONE"))
        _sr_universe = _conf_on_pre and _conf_scope == "UNIVERSE"
        # WHOLE-TAPE MODE BYPASSES THE PRICE BAND, and only the price band. Re-ordering the
        # filters would change nothing (they commute -- band AND S/R is the same set either
        # way), so the scope control has to actually drop one to mean anything. The band is
        # the right one to drop: it is a position-SIZING cap, and the census below already
        # refuses to let it decide what the tape is doing.
        light = sc["board"].copy() if _sr_universe else price_filter(sc["board"], "ltp")
        # How many names every LATER filter gets to see. The band runs before all of them, so
        # this is the real denominator for "how much of the universe did that filter examine".
        _n_band = len(light)
        _sa = sc.get("scanned_at")
        _age = (dt.datetime.now() - _sa).total_seconds() if _sa else 0

        # ── AUTO RE-SCAN EVERY HOUR, 09:20 -> 15:20 (on by default) ──────────────────────
        # Slots come from _hour_slot: a scan taken inside a slot satisfies it, so opening the
        # board at 10:40 scans once and the next automatic pull is 11:20.
        st.session_state["scanned_bucket"] = (_hour_slot(_sa) if _sa else _hour_slot())
        if auto_struct:
            @st.fragment(run_every="20s")
            def _auto_rescan():
                if not live.market_open():
                    return
                _now = _hour_slot()
                if _now >= 0 and _now != st.session_state.get("scanned_bucket"):
                    st.session_state["scanned_bucket"] = _now
                    st.session_state["uni_nonce"] += 1     # force a fresh pull on the next run
                    live._UNISCAN_CACHE.clear()
                    st.rerun()
            _auto_rescan()

        # ARCHIVE STALENESS — the 1D/1W frames come from the EOD archive, and if the DCM
        # nightly sync has not ingested the latest session those frames are behind the market
        # WITHOUT the scan age showing it (the scan is fresh; the DATA under it is old). Fyers
        # is the independent calendar. Warn loudly, because a name that moved big on the
        # missing session shows a verdict built on pre-move data (MOTILALOFS -7.3% on 07-24
        # read WITH-TREND CONTINUATION LONG off the 07-23 archive, price already below its
        # 'support'). Cached once/day; never blocks the board if Fyers is unreachable.
        _stale = live.archive_staleness()
        if _stale.get("ok") and _stale["stale_days"] >= 1:
            st.error(
                f"⚠ **The EOD archive is {_stale['stale_days']} trading day(s) behind the "
                f"market.** It has **{_stale['archive_date']:%d-%b}** as its latest close, but "
                f"the market has traded through **{_stale['market_date']:%d-%b}**. So every "
                f"**1D / 1W structure, level and verdict on this page is that many sessions "
                f"old** — a name that moved hard on the missing session is judged on "
                f"pre-move data (live prices still tick; the STRUCTURE under them does not). "
                f"**Fix:** run the Daily_Cash_Market nightly sync to ingest the missing "
                f"session(s), then ↻ re-scan. The Intraday frames (15m–4h) come straight from "
                f"Fyers and are unaffected.")
        # THE ARCHIVE'S TWO HALVES CAN ALSO DISAGREE WITH EACH OTHER. index_data and
        # daily_data are synced separately, so the index side can lag the stock side even
        # when the archive as a whole is current — and everything measured RELATIVE to the
        # index loses its newest session when it does. Caught live 2026-09-04 (stocks 09-04,
        # Nifty 09-03): rs_cum9 came back NaN for all 249 names, which made the live
        # accumulation footprint silently drop its relative-strength leg and run on four of
        # its five validated legs. The only symptom on screen was a blank `entered` column.
        _istale = live.index_staleness()
        if _istale.get("ok") and _istale.get("lag_days", 0) >= 1:
            _n = _istale["lag_days"]
            st.warning(
                f"⚠ **The index series is {_n} session(s) behind the stock series** in the "
                f"same archive — stocks through **{_istale['stock_date']:%d-%b}**, Nifty only "
                f"through **{_istale['index_date']:%d-%b}**. Everything measured *relative to "
                f"the index* is missing its newest session: `RS%`, the relative-strength leg "
                f"of the accumulation footprint, and the `entered` trigger that depends on it. "
                f"The cumulative RS now sums the sessions that DO exist (a slightly shorter "
                f"window) instead of going blank, so the leg still applies — but it is one "
                f"session short. **Fix:** re-run the Daily_Cash_Market index sync. "
                + ("At **2+ sessions** the leg drops out entirely." if _n < 2 else
                   "**At this lag the leg has dropped out entirely — the live footprint is "
                   "looser than the validated one.**"))
        # AGE IS ALWAYS SHOWN. With no TTL the board holds its scan until you re-scan, so the
        # only thing that can mislead is not knowing how old it is. Off-hours this used to be
        # hidden entirely, which is when the board sits stalest.
        if _sa:
            _amin = int(_age // 60)
            _warn = _amin >= 30 and live.market_open() and not auto_struct
            st.caption(("⚠️ " if _warn else "🕒 ")
                       + f"structure as-of **{_sa:%H:%M:%S}** ({_amin}m {int(_age % 60)}s ago)"
                       + (" — prices tick live, but STRUCTURE and LEVELS are this old. "
                          "↻ re-scan universe." if _warn else
                          " · filters re-apply instantly; ↻ re-scan universe to re-pull bars."))
        # idx_ret is None when the Nifty quote failed in THAT scan (broker timeout/rate-limit,
        # 4 Nov 2026 10:02). `.get(k, 0)` does not cover a key that exists with None, and the
        # cached scan made the whole Intraday lane crash on every refresh until a re-scan.
        _ir = sc.get("idx_ret")
        _sc_tier = sc.get("tier", "fno")
        st.caption(f"scanned **{sc['n_scanned']}** names ({universe.LABEL.get(_sc_tier, _sc_tier)}) · Nifty "
                   + (f"{_ir:+.2f}%" if _ir is not None else "—") + " · regime "
                   f"{'RISK-ON' if sc['risk_on'] else 'RISK-OFF'}"
                   + (f"  ·  🔄 auto re-scan ON (next {_next_slot_txt()})" if auto_struct else ""))
        if _ir is None:
            st.warning("The Nifty quote failed in this scan, so relative strength vs Nifty "
                       "could not be worked out for it. Press **↻ re-scan universe**.")
        # A name with no intraday candles cannot match ANY intraday structure filter — it just
        # disappears. Say how many, so the board is never silently answering from a subset.
        # A failed /quotes chunk removes FIFTY names before a single row is built, so
        # n_scanned already excludes them and the board looks complete at a smaller size.
        _qg = sc.get("n_quote_gap", 0)
        if _qg:
            st.error(f"⚠ **{_qg} names are MISSING from this scan entirely** — their quote "
                     f"batch failed twice (broker timeout or rate-limit). They are not `—` "
                     f"rows; no row exists for them at all, so every count and filter on this "
                     f"page is answering from a smaller universe. ↻ re-scan.")
        _nz = sc.get("n_zero_range", 0)
        if _nz:
            st.warning(f"⚠ **{_nz} names left out as halted** — their day high equals their "
                       f"low (no trade range yet). A few are real halts; if this is a large "
                       f"number, ↻ re-scan in a minute.")
        if sc.get("feed_flat"):
            st.caption("ℹ️ The quote feed had no day range yet for most names (first minute "
                       "after the open), so every name was kept with its last price as the "
                       "range. ↻ re-scan after 09:20 for real day ranges.")
        if sc.get("tier_note"):
            st.warning(f"⚠ **Universe fell short:** {sc['tier_note']}.")
        if (_sc_tier != "fno" or sc.get("max_price")) and sc.get("n_tier_req"):
            _pxs = (f" → **{sc.get('n_tier', 0) - sc.get('n_px_cut', 0)}** closed under "
                    f"₹{sc['max_price']:,.0f}" if sc.get("max_price") else "")
            # Checked in order, a stock counted once, under the FIRST reading that passes it.
            _nm, _nt = int(sc.get("n_liq_median") or 0), int(sc.get("n_liq_today") or 0)
            _npass = int(sc.get("n_tier", 0))
            _nlast = max(_npass - _nm - _nt, 0)
            _drop = max(int(sc["n_tier_req"]) - _npass, 0)
            st.caption(f"🌐 {universe.LABEL.get(_sc_tier)}: **{sc['n_tier_req']}** stocks in the "
                       f"tier → **{_npass}** qualify (EITHER last session's traded value ≥ "
                       f"₹{config.BOARD_LIQ_MIN_LACS / 100:g} Cr, OR 20-session median traded "
                       f"value ≥ ₹{config.BOARD_LIQ_MIN_LACS / 100:g} Cr, OR today's so far ≥ "
                       f"₹{config.BOARD_LIQ_MIN_LACS / 100:g} Cr): **{_nlast}** on last session · "
                       f"**{_nm}** stocks on their 20-session median only · **{_nt}** on today "
                       f"so far only · {_drop} dropped{_pxs} → **{sc['n_scanned']}** priced now.")
        _nb = sc.get("n_no_hist", 0) if _sc_tier != "fno" else sc.get("n_blank_intraday", 0)
        if _nb and _sc_tier != "fno":
            # A WIDER UNIVERSE HAS A KNOWN, NOT A TRANSIENT, GAP: names outside NIFTY 500 have
            # no NSE tape, so until the candle cache holds a few sessions of them their
            # intraday frames are empty. Retrying will not fix it; saying "rate-limit" would lie.
            st.info(f"⏳ **{_nb}** of {sc['n_scanned']} names have no intraday history yet — "
                    "mostly names outside NIFTY 500, which the NSE tape does not record. Their "
                    "15m reads today's bars only and 1h/2h/4h read `n/a`, so on the Intraday / "
                    "BTST / Swing horizons they wait in No side as *warming*. **1D / 1W "
                    "(Positional) read every one of them.** The cache fills as the board scans "
                    "them each session, or at once with `scripts/backfill_15m.py`.")
        _nb = sc.get("n_blank_intraday", 0)
        if _nb and _sc_tier == "fno":
            st.caption(f"⚠ **{_nb}** of {sc['n_scanned']} names have no intraday candles (broker "
                       "rate-limit or no data) — they show `—` on 15m/1h/2h/4h and CANNOT match "
                       "an intraday structure filter. Their 1D/1W are unaffected. ↻ refresh to "
                       "retry them.")

        # ── DELIVERY-CONVICTION FILTERS — ported from the DCM sector-rotation view ──
        # Same two sliders you use there, same formulas (turnover-weighted delivery). Default 0
        # = show everything (this lane's premise is 'all names appear, THEN you filter'); raise
        # them to demand real accumulation. These narrow the list BEFORE the per-name enrich, so
        # they also cut the fetch cost.
        dc1, dc2 = st.columns(2)
        min_wtd = dc1.slider(
            "Min stock Wtd Delivery % — filters the list below", 0, 100, 0, step=1,
            key="eqbtst_min_wtd",
            help="Hide names whose 7-day turnover-weighted delivery % is BELOW this. DCM uses 48 "
                 "as its default cut for 'genuine accumulation'; 0 here = show all.")
        min_vs = dc2.slider(
            "Min 7D vs 100D excess % — filters the list below", 0, 100, 0, step=5,
            key="eqbtst_min_vs",
            help="Hide names whose recent delivery is not at least this % ABOVE their own 100-day "
                 "norm. 0 = show all; +10 = only names delivering ≥10% above their own baseline "
                 "(conviction accelerating). Names with no 100D history are dropped when >0.")

        def _deliv_filter(df_):
            d_ = df_
            if min_wtd > 0 and "wtd_deliv7" in d_.columns:
                d_ = d_[d_["wtd_deliv7"] >= min_wtd]          # NaN >= n is False → dropped, correct
            if min_vs > 0 and "deliv_vs_100d" in d_.columns:
                d_ = d_[d_["deliv_vs_100d"] >= min_vs]
            return d_

        # ── MULTI-TIMEFRAME STRUCTURE FILTER — now THE selection mechanism ──
        with st.expander("❓ How structure is computed — the 20-bar window (read this)"):
            st.markdown(
                "**Every label reads the LAST 20 BARS of that frame** — not the whole history. "
                "So \"20 bars\" is a different amount of calendar time on each one:\n\n"
                "| Frame | Bars/day | 20 bars ≈ | Where the bars come from |\n"
                "|---|---|---|---|\n"
                "| **15m** | 25 | **~1 trading day** | Fyers, 60 calendar days of 15m candles |\n"
                "| **1h** | 6 | **~3 trading days** | same 15m candles, joined into 1h |\n"
                "| **2h** | 3 | **~7 trading days** | ″ |\n"
                "| **4h** | 2 | **~10 trading days** | ″ |\n"
                "| **1D** | 1 | **~20 trading days (~1 month)** | EOD archive (last close) |\n"
                "| **1W** | 1/wk | **~20 weeks (~5 months)** | EOD archive, last COMPLETE week |\n\n"
                "*One 15m fetch per name feeds the top four frames — 1h/2h/4h are built from it, "
                "not fetched separately.*\n\n"
                "**Why 1h is 6 bars/day and not 7:** NSE trades 09:15–15:30 = 375 minutes, which "
                "60 does not divide. The leftover 15:15–15:30 would be a 15-minute bar wearing a "
                "1h label, so it is folded into the 14:15 bar (which then spans 14:15–15:30). "
                "Same on 2h. Measured, this changed the structure label on **a third of names** — "
                "a quarter-length bar is a different animal with the same name.\n\n"
                "**1D and 1W do NOT see today.** They come from the end-of-day archive, so during "
                "a live session they are as-of the last close. The weekly also drops a "
                "part-formed week — a weekly breakout is not one until the week closes.\n\n"
                "**Why only 20 bars, when we have 8+ years?** Deliberate — structure = the "
                "**current regime, not ancient history**:\n"
                "- 🚀 **Breakout ↑** = today's close above the *prior 19 bars'* highest high. Over "
                "20 bars that means a fresh ~N-bar high. Over *thousands* of bars it would mean an "
                "*all-time* high → almost never fires, useless.\n"
                "- **Efficiency ratio** (trend detection) washes to ~0 over huge windows — every "
                "stock would read ↔️ Range.\n\n"
                "20 is the standard Kaufman window: long enough to define a range, short enough to "
                "react. The 8 years of data feed the **validated overnight edge** + delivery "
                "baselines — *not* the tape-reading structure label.\n\n"
                "**How each label is decided (by SIZE of move, not just topology):**\n"
                "- 🚀 **Breakout ↑ / 💥 Breakdown ↓** — close clears the prior 19-bar high/low "
                "by **≥ 0.5×ATR** (a real break, ~1–1.5% beyond the range on a daily frame — not "
                "a marginal poke). ATR = the frame's own volatility, so the rule stays sensible "
                "on 15m *and* 1W.\n"
                "- 📈 **Uptrend / 📉 Downtrend** — Kaufman efficiency **ER ≥ 0.40** *and* the "
                "net move covers **≥ 1×ATR** — an efficient, real directional move (not a tiny "
                "drift that happens to be smooth).\n"
                "- 🌀 **Coiling** — the latest **3-bar span** is **< 60%** of the *typical* 3-bar "
                "span in the window (the median of all of them). In plain words: *the last 3 "
                "bars covered less than 60% of the ground this name normally covers in 3 bars.* "
                "It is a **contraction**, measured against the name's own habit — which is why "
                "one rule works on a ₹50 stock and a ₹5,000 stock, on 15m and on 1W. Note it is "
                "3 bars vs the TYPICAL 3 bars, never 3 bars vs the other 17: comparing a short "
                "window to a long one fires on almost anything.\n"
                "- ↔️ **Range** — none of the above: drifting sideways, **not** tightening. "
                "Sideways is not coiled, and this is the most common label on any given day.\n\n"
                "**During market hours the coil test ignores the bar still forming.** A coil is "
                "a finished observation — you cannot say the range is contracting from a bar "
                "five minutes old, and since the window keeps the last 20 bars, a new one pushes "
                "a full-width bar out of the comparison. Measured: coil fired on 7% of the board "
                "at 12:20 and **30% at 13:20**, purely because the 13:15 bar had just opened with "
                "one candle in it. Breakout and trend still use the live bar — catching a break "
                "as it happens is the point of a live board.\n\n"
                "*(All four thresholds are tunable in config: STRUCT_BREAKOUT_ATR, "
                "STRUCT_TREND_ER, STRUCT_TREND_ATR, STRUCT_COIL. Want stronger, ~3% breakouts? "
                "raise STRUCT_BREAKOUT_ATR toward 1.0.)*\n\n"
                "**A combo reading 0 matches is normal, not broken.** 4h 🚀 Breakout ↑ together "
                "with 1h 🌀 Coiling is genuinely rare — it needs a breakout AND a pause caught in "
                "the same snapshot. Loosen one leg (4h 📈 Uptrend, or Lower TF = Any) to populate.")
        _TF_RANK = {"15m": 15, "1h": 60, "2h": 120, "4h": 240, "1D": 1440, "1W": 10080}
        _NONE = "— none —"                     # disable this whole TF leg (TF + its structure)
        _STRUCTS = ["Any", "BREAKOUT_UP", "TREND_UP", "CONSOLIDATION", "RANGE",
                    "TREND_DOWN", "BREAKOUT_DOWN"]
        # ── TRADE HORIZON PRESET ──────────────────────────────────────────────────────
        # The LTF/HTF pair is not a taste, it is the HOLD PERIOD. Each preset nests a trigger
        # frame inside a confirmation frame ~4x coarser (the classical ratio: fine enough to
        # time an entry, coarse enough for the context to mean something). Picking a horizon
        # sets BOTH frames at once and turns on the HTFxLTF setup read.
        _PRE_OPTS = ["custom"] + mtf.PRESET_ORDER
        _pre_lbl = {"custom": "⚙ Custom — pick both frames myself",
                    **{k: v["label"] for k, v in mtf.PRESETS.items()}}
        pc1, pc2, pc3 = st.columns([3, 2, 2])
        preset = pc1.selectbox("Trade horizon (sets both timeframes)", _PRE_OPTS,
                               index=_PRE_OPTS.index("btst"), key="mtf_preset",
                               format_func=lambda k: _pre_lbl[k],
                               help=(
                                   "**Pick the HOLD, and the timeframes follow.**\n\n"
                                   "A pair is only useful if the confirmation bar closes inside "
                                   "your holding period — a weekly bar cannot inform a trade you "
                                   "exit at 15:20. Each preset nests the trigger frame inside a "
                                   "confirmation frame about 4× coarser.\n\n"
                                   "| Horizon | Trigger (LTF) | Confirm (HTF) | Hold |\n"
                                   "|---|---|---|---|\n"
                                   "| Intraday | 15m | 1h | same day |\n"
                                   "| BTST | 1h | 4h | buy today → sell next day |\n"
                                   "| Swing | 4h | 1D | 2–10 sessions |\n"
                                   "| Positional | 1D | 1W | weeks |\n\n"
                                   "The higher frame gives the **box and the trend**; the lower "
                                   "frame gives the **trigger**. Where price sits inside that box "
                                   "(`loc`) is what separates a real break from a trap.\n\n"
                                   "⚠ Longer horizons stand on firmer ground — not because the "
                                   "structure is better, but because the ~22bps round-trip cost "
                                   "eats a far smaller share of a multi-day move than of a "
                                   "30-minute one. The intraday hunt in this stack is closed."))
        _P = mtf.PRESETS.get(preset)
        _hz = preset            # active trade horizon — scales the delivery baseline (_dw)
        if _P and preset != "intraday" and tf == "Intraday":
            # NAME COLLISION: the sidebar radio picks WHICH BOARD you are on (validated
            # BTST-carry board / this structure lane / replay); this dropdown picks the
            # ANALYSIS HORIZON inside this lane. Both use the word "BTST", so the sidebar can
            # read "Intraday" while the horizon reads "BTST" and look self-contradictory.
            st.caption("ℹ️ Sidebar **Intraday** = which BOARD you are on (this structure lane). "
                       f"**{_P['label'].split('·')[0].strip()}** above = the HORIZON this lane "
                       "is analysing. Different questions: the sidebar is the page, the "
                       "dropdown is the hold.")
        _setup_f = "All"
        _room_f = "All"
        # THE 🧲 TOGGLE IS DRAWN LATER, BESIDE THE TABLE -- BUT IT IS READ HERE.
        # Streamlit executes top-to-bottom, so a widget sitting above the table cannot also
        # be read by a filter that runs before it. Take the value from session_state, which
        # holds what the PREVIOUS run's widget was set to, and draw the widget itself at the
        # table (see _conf_toggle). Flipping it triggers a full rerun, so this line sees the
        # new value on the very next pass and the board filters on the same click.
        def _sync_conf_tol():
            """The slider reads in % (what a trader thinks in); the engine takes bps. Keep the
            two in one place rather than converting at three call sites."""
            st.session_state["mtf_conftol"] = float(
                st.session_state.get("mtf_conftol_pct", config.SR_CONF_TOL_BPS / 100.0)) * 100.0

        _conf_f = bool(st.session_state.get("mtf_conff", False))
        # HOW CLOSE THE TWO FRAMES MUST AGREE — read here, drawn beside the toggle below.
        # It is a control and not a constant because it decides how many names survive, and
        # the measured cost of loosening it is steep and non-obvious (see SR_CONF_MEASURED).
        _conf_tol = float(st.session_state.get("mtf_conftol", config.SR_CONF_TOL_BPS))
        # WHAT KIND of shared level counts. "SHELF" = built from the swings that turned price
        # the way this level is now expected to turn it (lows under price, highs over it) --
        # the thing a chartist means by support. Default, because the column says SUP and it
        # should mean SUP: measured, 46% of levels sitting under price are built mostly from
        # swing HIGHS, i.e. old ceilings, not floors price ever bounced off.
        # DEFAULT "Either". Narrowing to real shelves by default hid two thirds of the
        # matches behind a radio the user had to discover first — and the honest fix for
        # "SUP should mean SUP" is the LABEL (🛡️ / 🔄 / ➖ now says which it is), not a
        # silent pre-filter. The measurement agrees: shelf and flip are indistinguishable
        # forward, so defaulting to one of them asserts a difference that is not there.
        _conf_kind = str(st.session_state.get("mtf_confkind", "ANY"))
        _conf_help = ""
        if _P:
            _setup_f = pc2.selectbox(
                "Setup quality", ["All", "🎯 Textbook only", "🟢 Long-side setups",
                                  "🪤 Exclude traps"], index=0, key="mtf_setupf",
                help=("Keep only certain kinds of setup.\n\n"
                      "• **🎯 Textbook only** — the cleanest one: the big picture is trending, "
                      "and the stock has paused and gone quiet, resting before it likely "
                      "continues the same way.\n"
                      "• **🟢 Long-side** — everything pointing UP (continuation, a real "
                      "breakout, or a dip inside an uptrend).\n"
                      "• **🪤 Exclude traps** — hides the fake breakouts (a pop in the middle of "
                      "the range that usually fades).\n\n"
                      "Either way, the best setups are sorted to the top."))
            _room_f = pc3.selectbox(
                "Upper-TF S/R (one frame up)", ["All", "✅ Has room", "⚠ Tight", "🧱 Capped"],
                index=0, key="mtf_roomf",
                help=("Filter on the ONE HIGHER frame's wall (the `big wall` column) — the level "
                      "your two trading frames are blind to. Per horizon that frame is: Intraday "
                      "→ 4h, BTST → 1D, Swing → 1W, Positional → 1M. 'Room' is always in the "
                      "TRADE'S direction: for a LONG it is clear of the RESISTANCE above (room "
                      "to rise); for a SHORT it is clear of the SUPPORT below (room to fall).\n\n"
                      "• **✅ Has room** — the higher-frame wall in the trade's direction is **∞ "
                      "clear** or **≥ 1 ATR away**, so the 1×ATR target has space. This is the "
                      "'horizon setup AND the upper frame is not blocking it' list.\n"
                      "• **⚠ Tight** — **0.5 to 1.0 ATR**: the wall sits ON your 1×ATR target. "
                      "These used to belong to NEITHER option, so flipping between 'room' and "
                      "'capped' never showed them at all (3.4–8.5% of names, worst on Swing).\n"
                      "• **🧱 Capped** — the opposite: **< 0.5 ATR** from a higher-frame "
                      "wall in the trade's direction — most likely to stall or reverse into the "
                      "big level (AVOID, or wait for a clean break of it — a break THROUGH is "
                      "often the real move, so capped is not automatically 'goes the other way').\n\n"
                      "**WHAT COUNTS AS A WALL** (three fixes, 2026-08-04 — the read used to miss "
                      "the level on ~62–73% of names, now ~2–6%):\n"
                      "• a level touched **once** still counts (`×1`). It used to need two touches, "
                      "so a single violent rejection read '∞ clear' with the level plainly on the "
                      "chart. Touch count does NOT rank levels (measured), so it must not gate them.\n"
                      "• a **`~`** suffix means the level is the high/low of the frame's last two "
                      "bars. A pivot needs two bars either side of it, so the most recent two bars "
                      "can never BE a level — two WEEKS on 1W, two MONTHS on 1M. That blind spot "
                      "is exactly where 'price is testing the high right now' lives. Closed bars "
                      "only, so it cannot repaint.\n"
                      "• when price sits INSIDE a cluster of pivots, the wall is quoted at the "
                      "cluster's near EDGE, not its average — an average can fall on the wrong "
                      "side of price and turn a ceiling into a floor.\n\n"
                      "⚠ MEASURED — a CHARTIST screen, NOT a return edge. Backtested on 1,010 "
                      "footprint longs with a causal weekly-wall read: 'has room' longs earned "
                      "+7.5bps overnight vs +21.7 for 'capped' ones — room did NOT beat capped "
                      "(t=-0.66, not significant), if anything the reverse, consistent with 'a "
                      "break THROUGH the big level is the move'. So 'has room' does not predict "
                      "the stock rises; it only tells you the higher frame is not blocking it. "
                      "SHORT side same (43,042 down-structure days, causal weekly-FLOOR read): "
                      "room-to-fall did NOT beat capped (t=0.41), and EVERY class loses as a "
                      "short (room -14.5bps, capped -16.3) — the short side has no edge, room or "
                      "not. Use this to SEE the level and size the trade, not to pick winners. "
                      "The validated trade here is the overnight BTST carry (delivery "
                      "footprint), not these levels.\n\n"
                      "Composes with Setup quality: 🟢 Long-side + ✅ Has room = longs with a "
                      "clear higher frame."))
            # ── S/R CONFLUENCE — help text only; the widget itself is drawn at the table ──
            # Selects on the PAIR'S OWN two frames agreeing on a level that price is sitting
            # on right now — a different question from `Upper-TF S/R`, which looks ONE FRAME
            # ABOVE the pair. Both can be on at once (aligned level here, clear road above).
            # It does NOT live in this row: it is the only control here that is a plain
            # on/off, and the three selectboxes beside it are all "pick a value" — mixing the
            # two shapes in one row read as a fourth dropdown that had lost its label.
            # THE TOOLTIP OPENS BY NAMING BOTH LENSES. A reader arriving at this control has
            # no way to know that the board they were already looking at IS a named thing —
            # so the switch reads as "filter on/off" rather than "swap the question". Saying
            # what it swaps FROM is half the explanation.
            _conf_help = ("**This board can be read two ways. This switch picks which.**\n\n"
                      "\U0001f4d0 **Structure rules** (off) — *which WAY is price "
                      "going?* Your two charts' shapes (trend / range / breakout / squeeze) "
                      "plus WHERE price sits inside the slow chart's box. The answer is a "
                      "**direction**: LONG, SHORT, or no side.\n\n"
                      "\U0001f9f2 **Support / Resistance rules** (on) — *WHERE is price "
                      "standing?* A price level both charts mark in the same place. The "
                      "answer is a **place**: at support, or at resistance.\n\n"
                      "⚠️ **They pull against each other, and that is not a bug.** A "
                      "stock parked on a level both charts agree on is usually a stock going "
                      "SIDEWAYS — which is exactly what Structure calls *no side*. So "
                      "expect the two reads to disagree; that disagreement is information.\n\n"
                      "---\n\n"
                      "**Show me only stocks that are SITTING ON a price level BOTH of my "
                      "charts agree on.**\n\n"
                      f"**Which two charts?** The two your **Trade horizon** already uses: "
                      f"the fast one you time the entry on (**{_P['ltf']}**) and the slow one "
                      f"that confirms it (**{_P['htf']}**). Those two, and only those two — "
                      f"change the horizon and this pair changes with it.\n\n"
                      "It does **not** look at the chart ABOVE them. That is the separate "
                      "`Upper-TF S/R` box, which asks a different question: *is a bigger level "
                      "in the way?* This one asks: *do my own two charts mark the same line?*"
                      "\n\n"
                      f"So: do the {_P['ltf']} and the {_P['htf']} both draw a line at the "
                      "*same price*, and is the stock touching that line now.\n\n"
                      f"Example: the stock is resting at ₹481. The {_P['ltf']} chart shows "
                      f"a floor at ₹481. The {_P['htf']} chart shows a floor at ₹481 "
                      "too. That is a real shelf — the kind you can see without squinting."
                      "\n\n"
                      "**All three must be true:**\n\n"
                      f"1. the **{_P['ltf']}** chart (fast) has a level within **half a typical "
                      f"{_P['ltf']} bar** of price — a FLOOR if you are long, a CEILING if you "
                      "are short;\n"
                      f"2. the **{_P['htf']}** chart (slow) has a level at the **same price** — "
                      f"within **{_conf_tol:g} paise per ₹100**, which is what the slider under "
                      "this toggle sets;\n"
                      "3. price is actually TOUCHING it — not just somewhere nearby.\n\n"
                      "Two columns tell you the rest: **`S/R aligned`** names the level, "
                      "**`conf gap`** is how far price is from it (0.00 = standing on it).\n\n"
                      "---\n\n"
                      "⛔ **READ THIS BEFORE YOU USE IT TO BUY.**\n\n"
                      "Everyone is taught that a support both charts agree on is a strong floor "
                      "that will bounce. We tested that on **8 years** of this exact universe "
                      "(43,101 cases) and it is **not true — it is the opposite.**\n\n"
                      "The test was fair: these names were compared against *other names that "
                      "also had a level under them*, so the only thing being tested is whether "
                      "the two charts AGREE. A fake level (a real one shifted a few percent at "
                      "random) went through the same test as a control.\n\n"
                      "| if you buy it | agreed level | fake level | holds up? |\n"
                      "|---|---|---|---|\n"
                      "| next day | −0.21% | +0.05% | **no** |\n"
                      "| after a week | −0.29% | +0.12% | marginal |\n"
                      "| **after a month** | **−0.89%** | −0.16% | **yes** |\n"
                      "| overnight only | **0.00%** | −0.03% | flat either way |\n\n"
                      "**The `holds up?` column is not decoration.** The raw numbers "
                      "treat every stock-day as an independent draw, and they are not "
                      "\u2014 hundreds of names share each date and move with the market "
                      "together. Re-tested date by date, the **next-day** number falls "
                      "apart (only 53% of dates negative, p=0.53) while the **monthly** "
                      "one survives (62% of dates, p=0.014, and negative in 8 years out "
                      "of 8). So this is a **slow** effect: an aligned support "
                      "underperforms over WEEKS. Do not read it as a next-day signal.\n\n"
                      "Read the columns together. **The fake level does nothing** — "
                      "which is how you know the real one is not a fluke — and the real "
                      "one lost in **8 years out of 8** at the monthly horizon.\n\n"
                      "⏱️ **THE LIST CHURNS DAILY.** Measured on the slowest pair "
                      "(1D+1W): **73% of the times a name qualifies it qualifies for "
                      "exactly ONE session**, and only 1% stay five sessions or more. "
                      "Even within a flagged day the median name spent only ~68% of its "
                      "range inside the zone. Treat this as a fresh scan every session, "
                      "never a watchlist that persists — and expect the faster horizons "
                      "to churn harder still.\n\n"
                      "In plain words: a shelf both charts can see is a shelf *everybody* can "
                      "see — and it tends to **BREAK**, not hold. (Same answer this board "
                      "got everywhere else: a level holds 69% of the time, and a random line "
                      "drawn anywhere holds 70%.)\n\n"
                      "✅ **So what is it actually good for?** Knowing exactly where the "
                      "shelf is, so you can:\n"
                      "• put your stop just under it (or just above, if short)\n"
                      "• trade smaller, because a break is the likely outcome\n"
                      "• or leave it alone\n\n"
                      "✅ **The one safe pairing:** the overnight row is **0.00%** — "
                      "flat. So this does not damage the one trade on this board that IS proven "
                      "(the overnight delivery carry). It just does not add to it either.\n\n"
                      "ℹ️ **Pairs well with `Upper-TF S/R`** — that box reads the chart ABOVE "
                      "your pair, this one reads the pair itself. Together: standing on a line "
                      "both my charts agree on, with clear road on the bigger chart.\n\n"
                      "⚠️ **Expect very few names** — usually a handful. And they "
                      "are usually going SIDEWAYS (a stock parked on a shelf is not trending), "
                      "so look for them on the **No side** tab.\n\n"
                      "*(For shorts the ceiling version is weaker still, and the fake level "
                      "nearly matches it — so read that side as description only.)*")
            st.caption(f"📐 **{_P['label']}** · hold: *{_P['hold']}* — {_P['note']}")
            # HOW PROVISIONAL IS THIS TAG? A forming trigger bar can relabel until it closes,
            # and the board never said so. Measured per preset (see mtf.REPAINT) rather than
            # hand-waved, because the answer differs by an order of magnitude across the four.
            _rp = mtf.REPAINT.get(preset or "", {})
            # THE BANNER MUST KEY OFF WHAT THE TRIGGER FRAME ACTUALLY IS, NOT off midday_differs==0.
            # Only a 1D/1W trigger is archive-based and truly fixed for the session. Swing's trigger
            # is 4h -- a LIVE intraday resample of today's 15m fetch: it sees today and repaints
            # until the 4h bar closes (13:15, 15:30). Routing it through the FIXED text (as
            # midday_differs==0 did) told the user the 4h bar was "a closed daily bar from the
            # archive" that "does NOT see today" -- all three claims false. Three honest cases:
            _arch_trigger = _P["ltf"] in ("1D", "1W")           # archive-based, cannot repaint
            if _arch_trigger:
                st.caption(
                    f"🔒 **This read is FIXED for the session** — the {_P['ltf']} trigger bar "
                    f"is a closed archive bar, so nothing here can repaint intraday. It also "
                    f"means it does NOT see today's session; only `ltp`, `loc` and the live "
                    f"levels move.")
            elif _rp and _rp.get("midday_differs"):
                st.caption(
                    f"🔄 **This read is PROVISIONAL — the {_P['ltf']} trigger bar is still "
                    f"printing.** Replaying full sessions: a name passes through "
                    f"**{_rp['tags_per_session']} different setup tags** in one session, the "
                    f"midday tag differs from the closing tag **{_rp['midday_differs']}% of "
                    f"the time**, and the label only settles after **{_rp['settles_pct']}% of "
                    f"the session has elapsed**. Treat it as a running commentary, not a "
                    f"decision — and remember each change of mind is another ~22bps round trip.")
            else:
                # Live INTRADAY trigger that repaints little (Swing's 4h: only ~2 bars form per
                # day). Honest middle: it is live and sees today, updates when the trigger bar
                # closes, and its forming bar can still shift the read -- but it settles fast.
                st.caption(
                    f"🟡 **This read is LIVE but slow-moving** — the {_P['ltf']} trigger is an "
                    f"intraday bar, so it DOES see today and updates when each {_P['ltf']} bar "
                    f"closes (e.g. 4h at 13:15 and 15:30). The forming bar can still shift the "
                    f"tag, but only ~2 bars print per session, so it settles far faster than the "
                    f"15m/1h triggers. Not archive-fixed; not fast-repainting either.")
        with st.expander("🧭 Higher TF vs Lower TF — the whole idea in 30 seconds"):
            st.markdown(
                "**Think of it like a map.**\n\n"
                "- **Higher TF = zoomed OUT.** The big picture — which way the stock is really "
                "going. Slow to change, but it is the direction that matters. *(This is the "
                "\"confirm\" frame.)*\n"
                "- **Lower TF = zoomed IN.** The close-up — what price is doing right now. Fast, "
                "noisy, but it is where you actually time the entry. *(This is the \"trigger\" "
                "frame.)*\n\n"
                "**Why you need both.** One frame alone lies to you. A stock can look like it is "
                "breaking out on the close-up while the big picture shows it is just wiggling in "
                "the middle of a range — a fake move. The higher frame tells you *whether the "
                "little move even means anything.*\n\n"
                "**The one number that ties them together — `loc`.** It says WHERE price sits "
                "inside the big-picture range: **0.0 = at the bottom, 1.0 = at the top.** A "
                "breakout only counts at the top (loc near 1); a breakdown only at the bottom "
                "(loc near 0). A \"break\" in the middle is the trap.\n\n"
                "**You do not have to pick these** — the **Trade Horizon** dropdown above sets "
                "both for you (BTST = 1h close-up inside a 4h big-picture). These boxes are for "
                "when you want to choose the pair yourself.\n\n"
                "*Golden rule: the Lower TF must be SMALLER than the Higher TF. Zoom in, never out.*")
        fc1, fc2, fc3, fc4 = st.columns(4)
        f_htf = fc1.selectbox("Higher TF", [_NONE, "1h", "2h", "4h", "1D", "1W"], index=3,
                              key="mtf_htf", disabled=bool(_P),
                              help=(
                                  "**Higher TF = the big picture (zoomed OUT).**\n\n"
                                  "Pick the bigger timeframe you want to judge the overall "
                                  "direction on. It changes slowly and matters more — this is the "
                                  "CONTEXT the smaller frame gets read inside.\n\n"
                                  "• **1h / 2h / 4h** — built from recent days' candles, including "
                                  "the bar forming now, so they can still CHANGE until it closes.\n"
                                  "• **1D / 1W** — from the end-of-day archive. Rock-solid, never "
                                  "change during the day — but they don't see today yet.\n\n"
                                  "This box picks the frame; the next box picks the SHAPE you want "
                                  "on it. **'— none —'** turns the Higher-TF filter off."))
        f_hst = fc2.selectbox("HTF structure", _STRUCTS, index=0, key="mtf_hst",
                              format_func=_struct_label,
                              help=(
                                  "**What SHAPE must the Higher TF be in?** Keep only stocks whose "
                                  "big-frame structure matches this. `Any` = don't filter on the "
                                  "big frame.\n\n"
                                  "The six shapes — defined by the SIZE of the move (ATR = the "
                                  "frame's own volatility unit, so the % auto-scales 15m→1W):\n"
                                  "• 🚀 **Breakout ↑** — closed ABOVE its last-20-bar high by a "
                                  "REAL margin (≥0.5×ATR ≈ 1–1.5% beyond the range on a daily "
                                  "frame) — not a 0.1% poke\n"
                                  "• 📈 **Uptrend** — already climbing efficiently (Kaufman "
                                  "ER≥0.4) AND covered ≥1×ATR of ground — momentum in progress, "
                                  "no fresh break needed\n"
                                  "• 🌀 **Coiling** — range TIGHTENING (recent 3 bars < 60% of "
                                  "the prior range) — volatility contracting, energy building\n"
                                  "• ↔️ **Range** — oscillating sideways in its band: no "
                                  "efficient direction, no break, not tightening\n"
                                  "• 📉 **Downtrend** — efficient fall (mirror of Uptrend)\n"
                                  "• 💥 **Breakdown ↓** — closed BELOW its 20-bar low by "
                                  "≥0.5×ATR (mirror of Breakout)"))
        f_ltf = fc3.selectbox("Lower TF", [_NONE, "15m", "1h", "2h", "4h", "1D"], index=2,
                              key="mtf_ltf", disabled=bool(_P),
                              help=(
                                  "**Lower TF = the close-up (zoomed IN).**\n\n"
                                  "Pick the smaller timeframe where you actually TIME the entry, "
                                  "inside the big frame's context. Same chart, zoomed in.\n\n"
                                  "It does two jobs:\n"
                                  "1. Filters on the close-up SHAPE (next box).\n"
                                  "2. Your **entry / stop / target levels are built on THIS "
                                  "frame** — smaller frame means tighter levels.\n\n"
                                  "Keep it SMALLER than the Higher TF (e.g. Higher 4h, Lower 1h). "
                                  "Zoom in, never out.\n\n"
                                  "**'— none —'** turns the filter off; the levels then fall back "
                                  "to your Higher TF."))
        f_lst = fc4.selectbox("LTF structure", _STRUCTS, index=0, key="mtf_lst",
                              format_func=_struct_label,
                              help=(
                                  "**What SHAPE must the Lower TF be in?** Keep only stocks whose "
                                  "small-frame structure matches this. `Any` = don't filter on the "
                                  "small frame. (Same six shapes as HTF structure.)\n\n"
                                  "**The whole idea — a worked example:**\n"
                                  "Higher TF **4h = 🚀 Breakout ↑** + Lower TF **1h = 🌀 Coiling** "
                                  "→ the stock BROKE OUT on the big frame and is now COILING on the "
                                  "small one: it made its move, then paused to gather energy — a "
                                  "classic continuation setup. A name shows ONLY if BOTH boxes "
                                  "match.\n\n"
                                  "⚠ This is tape-reading CONTEXT, not a proven edge — intraday "
                                  "alignment is unvalidated. The validated trade is BTST-CARRY."))
        # A leg is ON only if BOTH its TF is a real frame (not '— none —') AND its structure is a
        # shape (not 'Any'). Either one off = that leg does not filter.
        # A preset OVERRIDES the two frame boxes (they render disabled, showing the pair). The
        # SHAPE boxes stay live — they are an optional extra cut on top of the setup read.
        if _P:
            f_htf, f_ltf = _P["htf"], _P["ltf"]
        _htf_on = (f_htf != _NONE) and (f_hst != "Any")
        _ltf_on = (f_ltf != _NONE) and (f_lst != "Any")
        # LEVELS/RSI/verdict need a REAL frame even if the Lower TF is '— none —': fall back to
        # the Higher TF, then to 1h. (The Lower TF is both a filter leg AND the entry frame.)
        levels_tf = f_ltf if f_ltf != _NONE else (f_htf if f_htf != _NONE else "1h")

        if (_htf_on and _ltf_on and _TF_RANK[f_ltf] >= _TF_RANK[f_htf]):
            st.warning(f"⚠ your 'lower' TF ({f_ltf}) is not below your 'higher' TF ({f_htf}) — "
                       "the filter still applies, but the HTF/LTF logic is inverted.")

        # STATUS LINE — a TF pick does NOTHING until its structure box is a shape (and the TF
        # itself is not '— none —'). Say so, so a selected frame next to 'Any' never reads as an
        # active-but-empty filter.
        if not (_htf_on or _ltf_on or min_wtd > 0 or min_vs > 0):
            st.caption("⚪ **No filter active.** Showing all names. A timeframe filters only once "
                       "BOTH its **frame** (not '— none —') AND its **structure** (not 'Any') are "
                       f"set. When you do filter, **{levels_tf}** builds the levels/RSI/verdict.")
        else:
            _bits = []
            if _htf_on:
                _bits.append(f"Higher **{f_htf}** = {_struct_label(f_hst)}")
            if _ltf_on:
                _bits.append(f"Lower **{f_ltf}** = {_struct_label(f_lst)}")
            if min_wtd > 0:
                _bits.append(f"wtdDeliv ≥ **{min_wtd}%**")
            if min_vs > 0:
                _bits.append(f"vs100D ≥ **{min_vs}%**")
            st.caption("🟢 **Active filter:** " + "  ·  ".join(_bits)
                       + f"  →  levels/verdict on **{levels_tf}**.")

        def _mtf_filter(df_):
            d_ = df_
            if _htf_on and f"s{f_htf}" in d_.columns:
                d_ = d_[d_[f"s{f_htf}"] == f_hst]
            if _ltf_on and f"s{f_ltf}" in d_.columns:
                d_ = d_[d_[f"s{f_ltf}"] == f_lst]
            return d_

        # SETUP READ — free (pure arithmetic on boxes the scan already carried). Applied to the
        # WHOLE universe so the default view is already sorted best-context-first.
        _setup_on = False
        _room_on = False
        _conf_on = False
        _n_setup = None
        _n_room = None
        _census = None
        if _P:
            light = live.add_setup(light, ltf=_P["ltf"], htf=_P["htf"], conf_tol_bps=_conf_tol,
                                   conf_kind=_conf_kind, conf_any_side=_conf_f)
            # CENSUS OF THE WHOLE TAPE — from the FULL SCAN, not from `light`. Taken after the
            # setup filter it once reported "1 setup type across 7 names", which describes your
            # filter and not the market; that was fixed. But `light` has ALREADY been cut by the
            # PRICE BAND (applied the moment the board is loaded), so with a Rs900 cap the census
            # read "6 setup types across all 106 scanned names" while 243 were scanned — it
            # silently described 44% of the market and called that "all". A price cap is a
            # position-SIZING choice; it must never decide what the tape is doing. The census is
            # therefore built from sc["board"] directly. Cost is nil — add_setup is arithmetic
            # over boxes the scan already carried.
            _census = live.add_setup(sc["board"], ltf=_P["ltf"], htf=_P["htf"],
                                     conf_tol_bps=_conf_tol, conf_kind=_conf_kind,
                                     conf_any_side=_conf_f)[
                ["setup", "setup_read", "turn₹L", "symbol", "side", "sector", "dir"]].copy()
            # WHOLE-UNIVERSE MODE: the S/R read is the ONLY thing allowed to decide the list.
            # The question is "which names ANYWHERE are standing on a level both frames of my
            # horizon agree on", and any other filter still running makes the answer a silent
            # subset of that -- the same defect the price band already caused once. The horizon
            # itself is not a filter here; it defines WHICH two frames the question is about.
            # What the user asked for is remembered so the funnel can name what it ignored.
            _setup_f_req, _room_f_req = _setup_f, _room_f
            if _sr_universe:
                _setup_f, _room_f = "All", "All"
            # ONE PREDICATE, TWO CALLERS. These cuts now run twice: once on the live chain,
            # and once as a SHADOW so whole-universe mode can say how many of its names the
            # current list was actually hiding. Duplicating the branch would let the two
            # answers drift apart silently -- the very class of bug this control exists to
            # expose. The body below is the block that used to sit here, unchanged but for
            # the rename to parameters.
            def _quality_filter(d_, setup_f, room_f):
                _s_on = _r_on = False
                if setup_f == "🎯 Textbook only":
                    d_, _s_on = d_[d_["setup"] == "WITH-TREND CONTINUATION"], True
                elif setup_f == "🟢 Long-side setups":
                    # DIRECTION, not tag: a continuation/pullback tag reads identically in a
                    # downtrend, so filtering on the tag alone served short setups as longs.
                    d_, _s_on = d_[d_["side"] == "LONG"], True
                elif setup_f == "🔴 Short-side setups":
                    d_, _s_on = d_[d_["side"] == "SHORT"], True
                elif setup_f == "🪤 Exclude traps":
                    d_, _s_on = d_[~d_["setup"].isin(mtf.AVOID_TAGS)], True
                # UPPER-TF S/R FILTER — on the big-wall (one frame up), the level the pair is blind
                # to. big_gap is still NUMERIC here (float, inf for clear); _fmt stringifies it only
                # at render. "Room" = the higher frame is not capping the trade (clear or >=1 ATR);
                # "Capped" = a defended higher-frame wall sits <0.5 ATR in the trade's direction.
                # A SEPARATE flag from setup quality so the funnel can attribute each cut honestly:
                # picking "Has room" with Setup quality = All must NOT read as a "setup" cut.
                _n_s = len(d_)                       # count AFTER setup quality, BEFORE room
                if room_f != "All" and "big_gap" in d_.columns:
                    _bg = pd.to_numeric(d_["big_gap"], errors="coerce")
                    if room_f == "✅ Has room":
                        d_, _r_on = d_[np.isinf(_bg) | (_bg >= 1.0)], True
                    elif room_f == "⚠ Tight":
                        # 0.5-1.0 ATR. These names belonged to NEITHER of the old two options, so
                        # flipping between them never showed them (measured 3.4-8.5% of the universe,
                        # worst on Swing). Not a third opinion -- the missing third of the range.
                        d_, _r_on = d_[(_bg >= 0.5) & (_bg < 1.0)], True
                    elif room_f == "🧱 Capped":
                        d_, _r_on = d_[_bg < 0.5], True
                return d_, _s_on, _r_on, _n_s

            light, _setup_on, _room_on, _n_setup = _quality_filter(light, _setup_f, _room_f)
            # S/R CONFLUENCE — the pair's OWN two frames agreeing on a level price is at.
            # Its own flag and its own funnel stage: it is a different question from the
            # room filter (which reads ONE FRAME ABOVE the pair), so attributing a cut to
            # the wrong stage would make an empty board undiagnosable.
            _n_room = len(light)                        # count AFTER room, BEFORE confluence
            if _conf_f and "conf_gap" in light.columns:
                _cg = pd.to_numeric(light["conf_gap"], errors="coerce")
                light, _conf_on = light[_cg <= config.SR_CONF_NEAR_ATR], True
            light = light.sort_values(["setup_rank", "turn₹L"], ascending=[True, False])

        _sr_new = None
        # ── THE 🧲 TOGGLE ITSELF — drawn at the top right of whichever table this run
        # renders. Called from THREE places because there are three reachable table paths
        # (unfiltered tabs / filtered panel / the empty board) and exactly one of them runs
        # per pass, so there is never a duplicate-key collision.
        #
        # THE EMPTY-BOARD CALL IS THE LOAD-BEARING ONE. This filter can legitimately cut the
        # board to zero — it is meant to be selective. If st.stop() fired before the widget
        # was drawn, the control that emptied the board would itself vanish, and the only way
        # back would be a page reload. A filter must always be reachable from the state it
        # produces.
        #
        # AND IT MUST STAY OUTSIDE THE 5s FRAGMENTS. A widget inside a fragment reruns only
        # that fragment; the filter chain above lives outside it, so the toggle would flip,
        # the table would redraw, and nothing would actually be filtered until some unrelated
        # event forced a full rerun.
        def _conf_toggle():
            if not _P:
                return                       # custom TF pair: no horizon, so no second frame
            _c = st.columns([5, 2])[1]
            # NAME BOTH LENSES, NOT JUST ONE. Until now only the S/R side had a name; the
            # default read was nameless — literally just "the table" — which made the toggle
            # look like a filter that narrows one list rather than a switch between two
            # different questions. They are not variations of one idea:
            #
            #   Structure asks WHICH WAY price is going  (HTF box x LTF structure, `loc`
            #                                             decides; output is a DIRECTION)
            #   S/R asks     WHERE price is STANDING     (both frames' pivots agreeing on a
            #                                             price; output is a PLACE)
            #
            # And they pull against each other by construction: a name parked on a level both
            # frames agree on is, almost by definition, a name that is NOT trending — which is
            # exactly the case Structure files under "no side". Measured on the last archive
            # close, every aligned name on the 1D/1W pair carried a no-side tag.
            #
            # THE SCOPE RADIO, NOT THE TOGGLE, IS WHAT SWITCHES LENS. Toggle on + Current list
            # is a BLEND (S/R is the last cut in a chain that still runs the price band, Setup
            # quality, Upper-TF and the structure boxes); only Whole universe is the pure S/R
            # lens. That is precisely why those two scope options produced identical tables
            # when nothing else was narrowing the board — the blend collapses onto the lens.
            _lens = ("\U0001f4d0 **Structure** — reading which **way** price is going."
                     if not _conf_f else
                     ("\U0001f9f2 **Support / Resistance** — reading **where** price is "
                      "standing. Structure is not applied."
                      if _sr_universe else
                      "\U0001f4d0 **Structure** → \U0001f9f2 **S/R** — direction "
                      "first, then the level."))
            _c.caption(_lens)
            _c.toggle("\U0001f9f2 Support / Resistance rules", key="mtf_conff",
                      help=_conf_help)
            if not _conf_f:
                return                       # the knob only exists while the filter is on
            _c.slider(
                "how closely must the two frames agree?",
                min_value=config.SR_CONF_TOL_MIN_BPS / 100.0,
                max_value=config.SR_CONF_TOL_MAX_BPS / 100.0,
                step=config.SR_CONF_TOL_STEP_BPS / 100.0,
                # WITHOUT AN EXPLICIT value= A SLIDER ANCHORS TO ITS MINIMUM, which here is the
                # strictest setting — so the board would have opened tighter than the default
                # the filter was measured and documented at, and the caption would have
                # disagreed with the config.
                value=config.SR_CONF_TOL_BPS / 100.0,
                format="%.2f%%", key="mtf_conftol_pct",
                on_change=_sync_conf_tol,
                help=("**Two levels this close count as the SAME level.**\n\n"
                      "0.25% on a \u20b91,000 stock means the two charts must both mark the "
                      "level within \u20b92.50 of each other. Slide right and more names "
                      "qualify \u2014 but they qualify for a weaker reason.\n\n"
                      "**Loosening is not free, and the caption under the slider says what it "
                      "costs.** We measured how often the two charts agree at each setting, "
                      "and how often two UNRELATED charts would agree just as well (another "
                      "random stock's weekly levels, rescaled to this price \u2014 so the "
                      "comparison controls for simply having a lot of levels lying around):\n\n"
                      "| setting | names that qualify | the same, by pure chance |\n"
                      "|---|---|---|\n"
                      "| 0.25% | 8 in 100 | 5 in 100 |\n"
                      "| 0.50% | 15 in 100 | 10 in 100 |\n"
                      "| 1.00% | 26 in 100 | 21 in 100 |\n"
                      "| 2.00% | 46 in 100 | 42 in 100 |\n\n"
                      "At **2.00%** almost half the board qualifies and **nine tenths of that "
                      "is chance** \u2014 the filter has stopped saying anything. That is not "
                      "a softer version of this screen, it is the exact failure it was built "
                      "to avoid: 2% is a typical **0.66 ATR** on this universe, which is "
                      "essentially the same-level rule that once flagged **196 names out of "
                      "197**.\n\n"
                      "**0.50% is the default** \u2014 about double the names of the strictest "
                      "setting, while still agreeing meaningfully more often than chance.\n\n"
                      "One thing the slider does NOT change: **the drift stays negative at "
                      "every width** (negative in 8 years out of 8 at 0.25%, 0.50% *and* "
                      "2.00%). Widening does not turn this into a buy signal \u2014 it only "
                      "waters down the *reason* a name is on the list, until you are really "
                      "just listing stocks sitting on a level."))
            _c.radio(
                "what kind of level?", ["SHELF", "FLIP", "ANY"], key="mtf_confkind",
                horizontal=True, index=2,          # Either — see the default note above
                format_func=lambda k: {"SHELF": "\U0001f6e1\ufe0f Real shelf",
                                       "FLIP": "\U0001f504 Flipped",
                                       "ANY": "\u2796 Either"}[k],
                # REWRITTEN IN PLAIN ENGLISH, and one stale sentence removed with it: this
                # text still told the reader "Real shelf ... This is the default" long after
                # the default moved to Either (index=2 above). A tooltip that misstates the
                # control's own default is worse than no tooltip -- it teaches the wrong
                # mental model of a screen the reader cannot otherwise see inside. The example
                # now runs ONE price through all three options instead of naming a different
                # abstraction per bullet, because the whole difficulty here is that the two
                # kinds look IDENTICAL on the board and only differ in how they were built.
                help=("**Two completely different things can both look like "
                      "'a level under price'.**\n\n"
                      "The board finds levels by looking for turning points, and a turning "
                      "point is one of two things:\n\n"
                      "\u2022 a **low** \u2014 price dropped to there and turned back **UP** "
                      "(buyers showed up)\n"
                      "\u2022 a **high** \u2014 price rose to there and turned back **DOWN** "
                      "(sellers showed up)\n\n"
                      "Give it enough time and *both* end up sitting below price. On the "
                      "board they look exactly the same. This control lets you say which one "
                      "you actually want.\n\n"
                      "---\n\n"
                      "**An example.** Say \u20b9480 shows up on both of your charts, and the "
                      "stock is trading at \u20b9485 now. Two ways it could have got there:\n\n"
                      "\U0001f6e1\ufe0f **Real shelf** \u2014 \u20b9480 was built from **lows**. "
                      "Price fell to \u20b9480 three times and bounced back up every time. "
                      "Buyers have actually defended it. That is a floor in the ordinary "
                      "meaning of the word \u2014 and it is the level your stop belongs "
                      "under.\n\n"
                      "\U0001f504 **Flipped** \u2014 \u20b9480 was built from **highs**. For "
                      "weeks, every rally died at \u20b9480. Then price finally broke through "
                      "and is now resting just above it. This is the well-known 'old ceiling "
                      "becomes the new floor', and it is a real setup \u2014 but be honest "
                      "about what it is: **this line has never once held price up.** It is a "
                      "breakout coming back to touch its old ceiling, not a shelf with a "
                      "track record.\n\n"
                      "\u2796 **Either** \u2014 do not care what built it; show both kinds. "
                      "**This is the default**, and it is what the board did before this "
                      "control existed.\n\n"
                      "*(A short is the same story upside down: for a **Real shelf** ceiling "
                      "the level was built from **highs** price got pushed down from.)*\n\n"
                      "---\n\n"
                      "**Why the control is here at all.** Over 8,566 days on this universe, "
                      "the nearest 'support' sitting under price was **21% pure low**, "
                      "**25% pure high**, 53% a mix \u2014 **46% of them leaning HIGH**. So "
                      "without this filter, roughly every second 'support' on your board is "
                      "an old ceiling the stock broke through, not a floor it has ever "
                      "bounced off.\n\n"
                      "\u26a0\ufe0f **Choosing \U0001f6e1\ufe0f makes the label TRUE. It does "
                      "not make you money.** Head to head, shelves and flips are "
                      "indistinguishable going forward (20-day difference \u22120.002pp, "
                      "t=\u22120.00; nothing at any horizon reaches t=1.2). Pick "
                      "\U0001f6e1\ufe0f when you want the word *support* to mean what it "
                      "says \u2014 not because it wins."))
            _c.radio(
                "search where?", ["NONE", "UNIVERSE"], key="mtf_confscope",
                horizontal=True,
                format_func=lambda k: {"NONE": "\u25ab\ufe0f Current list",
                                       "UNIVERSE": "\U0001f310 Whole universe"}[k],
                help=("**How much does this filter decide?**\n\n"
                      "\u25ab\ufe0f **Current list** (default) \u2014 it narrows what is already "
                      "on the board. Everything else you have set still applies: the price "
                      "band, Setup quality, Upper-TF S/R, the delivery sliders, the structure "
                      "boxes. S/R is the LAST cut in a chain.\n\n"
                      "\U0001f310 **Whole universe** \u2014 the S/R read becomes the **only** "
                      "thing that decides the list. Every scanned name is asked one question: "
                      "*is price standing on a level that both frames of my horizon mark at "
                      "the same price?* Nothing else is applied \u2014 not the price band, not "
                      "Setup quality, not Upper-TF S/R, not the delivery sliders, not the "
                      "structure boxes.\n\n"
                      "Your **Trade horizon** still applies, because it is not a filter \u2014 "
                      "it defines WHICH two charts the question is asked about. So do the "
                      "tolerance slider and the level-kind radio beside this one: those are "
                      "the S/R condition itself.\n\n"
                      "**The funnel above the table names every control this mode overrode**, "
                      "so a setting that has stopped biting is never silent.\n\n"
                      "\u26a1 **It does not re-fetch anything.** The scan already holds every "
                      "name in the F&O universe with its levels attached, so this is instant. "
                      "It is NOT the \u21bb re-scan universe button higher up the page, which "
                      "really does re-pull ~270 histories.\n\n"
                      "\u26a0\ufe0f Expect a LONGER list, and remember only the top 60 get "
                      "the per-name levels/RSI read \u2014 ranked by TIGHTEST confluence "
                      "while this filter is on, so the cap drops the loosest matches rather "
                      "than the smallest names."))
            if _sr_universe:
                _c.caption("\U0001f310 **Whole universe** \u2014 this list is decided by the "
                           "S/R read ALONE. Price band, Setup quality, Upper-TF S/R, delivery "
                           "and structure are all ignored while this is selected.")
                # THE DELTA, NOT JUST THE PROMISE. Reported live 2026-09-07 as "current list
                # and whole universe show the same data". They did, and correctly so: with
                # nothing else narrowing the board the two questions are the same question.
                # Saying that outright is the fix -- silence made a no-op look like a defect.
                if _sr_new == 0:
                    _c.warning(
                        "\u2194\ufe0f **Same list as \u25ab\ufe0f Current list right now "
                        "\u2014 and that is arithmetic, not a fault.** Nothing else is "
                        "narrowing the board, so your current list already **is** the whole "
                        "universe. These two options can only differ once a price band, "
                        "Setup quality, Upper-TF S/R, a delivery slider or a structure box "
                        "is actually cutting names.")
                elif _sr_new:
                    _c.caption(
                        f"\U0001f195 **{_sr_new}** of these were hidden by your other "
                        f"filters \u2014 \u25ab\ufe0f Current list would show "
                        f"**{len(filtered) - _sr_new}** of the same **{len(filtered)}**.")
            _pct = _conf_tol / 100.0
            # SNAP TO THE NEAREST MEASURED SETTING. The slider steps finer than the study
            # did, so name the setting the numbers actually come from rather than quietly
            # presenting an interpolation as a measurement.
            _m = min(config.SR_CONF_MEASURED, key=lambda k: abs(k - _conf_tol))
            _approx = "" if abs(_m - _conf_tol) < 1e-6 else f" (measured at {_m/100:.2f}%)"
            _hit, _chance = config.SR_CONF_MEASURED[_m]
            _edge = _hit / _chance if _chance else float("inf")
            # SAY WHAT THIS SETTING BUYS, AT THE MOMENT IT IS CHOSEN. A slider that silently
            # degrades what it filters on is how a screen turns into decoration -- the whole
            # reason this flag did not ship for a year. The ratio is the honest summary: 1.0
            # means the agreement is entirely explained by there being levels everywhere.
            if _edge >= 1.40:
                _c.caption(f"\u2705 **{_pct:.2f}%** \u00b7 {_hit:.0f} names in 100 qualify, "
                           f"{_chance:.0f} would by chance \u2014 **{_edge:.2f}\u00d7** chance. "
                           f"Strict and meaningful.{_approx}")
            elif _edge >= 1.20:
                _c.caption(f"\u2696\ufe0f **{_pct:.2f}%** \u00b7 {_hit:.0f} names in 100 "
                           f"qualify, {_chance:.0f} would by chance \u2014 "
                           f"**{_edge:.2f}\u00d7** chance. A fair trade for a longer list.{_approx}")
            else:
                _c.caption(f"\u26a0\ufe0f **{_pct:.2f}%** \u00b7 {_hit:.0f} names in 100 "
                           f"qualify and {_chance:.0f} would by **pure chance** "
                           f"(**{_edge:.2f}\u00d7**). At this width the two charts are barely "
                           f"agreeing about anything \u2014 you are just listing stocks that "
                           f"have a level somewhere nearby.{_approx}")

        # The delivery sliders and the HTF/LTF structure boxes are skipped for the same reason
        # as the two above: in whole-universe mode the S/R condition is the whole answer.
        after_deliv = light if _sr_universe else _deliv_filter(light)
        filtered = after_deliv if _sr_universe else _mtf_filter(after_deliv)
        # WHAT DID WHOLE-UNIVERSE ACTUALLY ADD? Every filter this mode overrode is a pure row
        # predicate on columns `filtered` still carries, so the current-list answer is exactly
        # `filtered` put back through them -- no second scan, no second add_setup, and the
        # order does not matter because they all commute. Measured on a live 254-name board
        # with no other filter set, the two modes returned the SAME 74 names. That is not a
        # bug: narrowing a list that is already the whole universe IS scanning the whole
        # universe. But two identical tables with no explanation is how a working control gets
        # read as broken, so the delta is stated on screen rather than left to be diffed by
        # eye against a table whose top rows overlap by construction.
        if _P and _sr_universe:
            _shadow = price_filter(filtered, "ltp")
            _shadow, _, _, _ = _quality_filter(_shadow, _setup_f_req, _room_f_req)
            _shadow = _mtf_filter(_deliv_filter(_shadow))
            _sr_new = int(len(filtered) - len(_shadow))

        # ── 🏭 SECTOR-BASED SELECTION ─────────────────────────────────────────────────────
        # The sector read is built from the FULL scan (sc["board"]), never from the price-band
        # cut list: a sizing cap must not decide which SECTOR is leading -- the same rule the
        # census follows. Breadth comes from the census (the full scan after add_setup). The
        # GATE then runs LAST, on whatever the other filters left, so every control still bites.
        # Whole-universe S/R mode is "the S/R read alone decides the list" -- the gate stands
        # down there and the funnel says so, exactly like every other filter that mode ignores.
        _sec_read, _sec_on, _n_pre_sec = None, False, len(filtered)
        if sector_sel:
            if not _P:
                st.warning("🏭 **Sector based selection needs a Trade horizon** (Intraday / BTST "
                           "/ Swing / Positional) — the sector read uses that horizon's two "
                           "frames, and a stock only has a LONG/SHORT side under one. It is "
                           "OFF while the horizon is ⚙ Custom.")
            elif _sr_universe:
                st.caption("🏭 Sector based selection is **standing down**: 🌐 Whole universe "
                           "S/R mode lets the S/R read alone decide the list.")
            else:
                with st.spinner("Reading every sector on "
                                f"{_P['ltf']} × {_P['htf']} (no fetch — scan bars)…"):
                    try:
                        # 🧲 S/R toggle ON -> the SECTORS are chosen by the S/R rules too
                        # (same walls / tolerance / level-kind as the stocks), so the LONG tab
                        # = names at support from sectors at support, SHORT = at resistance
                        # from sectors at resistance.
                        _sec_read = sector_structure.cached_read(
                            sc["board"], _census, _P["htf"], _P["ltf"], _sa,
                            live_bar=live.market_open(), sr=bool(_conf_f),
                            conf_tol_bps=_conf_tol, conf_kind=_conf_kind)
                    except Exception as _se:                       # noqa: BLE001
                        _sec_read = {"ok": False, "error": f"{type(_se).__name__}: {_se}"}
                if _sec_read.get("ok"):
                    filtered = sector_structure.gate(filtered, _sec_read)
                    _sec_on = True
                    _render_sector_panel(_sec_read, _P)
                else:
                    # NOT a silent no-op: the user asked for sector selection and cannot get it.
                    # Fall back to the unchanged list and say why, loudly.
                    st.error(f"🏭 **Sector read unavailable** — {_sec_read.get('error')}. The "
                             "list below is NOT sector-filtered.")
        active = (_htf_on or _ltf_on or _setup_on or _room_on or _conf_on or _sec_on
                  or (min_wtd > 0) or (min_vs > 0))
        # `deliv 5wk` sits immediately after `side`: once you know WHICH WAY a setup points, the
        # next question is whether anyone is actually accumulating into it, and that read is
        # useless twenty columns to the right. The per-side evidence note (`long/short evidence`)
        # takes its old slot beside the other delivery columns — it is a long text field, so it
        # scans poorly in the middle of numeric columns and costs nothing sitting further out.
        # `turn₹L` sits LAST. It is a fill-risk CHECK, not something you scan row by row: you
        # consult it once you have a candidate, to ask whether the level you just read is
        # actually tradeable in that name. Holding a prime column for it pushed the reads you
        # do scan further right. NOTE it is still load-bearing — the universe carries no
        # turnover floor, so thin names appear, and the caption above the table keeps saying so.
        # F&O positioning sits IMMEDIATELY AFTER the delivery read, by request and because the
        # two answer the same question from opposite books: delivery is who took stock in the
        # CASH market, near/next futures+options is what the DERIVATIVES book did in the same
        # name on the same day. Twenty columns apart they would never be compared.
        # `side` SITS LAST, with turn₹L. The board splits into LONG / SHORT / No-side TABS,
        # so within any table every row carries the same value — the column is constant and
        # tells you what the tab heading already said, while occupying a prime slot and
        # pushing the delivery and F&O reads toward the right edge. Kept (it confirms the
        # split, and the no-preset table has no tabs) but demoted.
        # The pre-filter table gets the same treatment, so switching the toggle on does not
        # move the evidence column from one place to another between the two panels.
        # User, 16 Dec 2026 (S/R toggle ON): conf gap right after symbol, `S/R aligned` the
        # LAST column, `deliv trend` AFTER the F&O block (Opt Next). Same order in the
        # filtered lists below (_sc / _day_by_setup), so nothing jumps when you filter.
        light_cols = (["symbol"] + (["conf_gap"] if _conf_f else [])
                      + ["sector", "sector tilt", "ltp", "day%"]
                      + (["setup"] + fno.COLS + ["deliv trend"] + ["carry"] +
                         ["loc", "at_wall", "sr_conf", "conf_gap", "sup", "sup_t", "res",
                          "res_t", "headroom", "big_wall", "big_gap"]
                         if _P else fno.COLS + ["deliv trend"] + ["carry"])
                      + ["wtd_deliv7", "deliv_vs_100d",
                         "s15m", "s1h", "s2h", "s4h", "s1D", "s1W", "turn₹L", "side"])
        if _conf_f:
            light_cols = [c for c in light_cols if c != "sr_conf"] + ["sr_conf"]

        # WHAT THE TAPE LOOKS LIKE RIGHT NOW — the census of setups across the whole universe,
        # with the full read for each. A tag in a cell is a label; this is what it MEANS.
        if _P and _census is not None and not _census.empty:
            # GROUP BY (tag, DIRECTION), not tag alone. A directional tag means opposite things
            # up vs down: WITH-TREND CONTINUATION ↑ is a bull flag (LONG), ↓ is a bear flag
            # (SHORT); COIL AT THE EXTREME ↑ is a flag at the highs, ↓ a base at the lows. The
            # old census lumped them under one heading and showed ONE read — so a group of 28
            # 'COIL AT THE EXTREME' could be a mix of longs and shorts with the read of whichever
            # sorted first. Split them, arrow the header, and show each direction's own read.
            _arrow = {"UP": " ↑", "DOWN": " ↓"}
            _key = _census["setup"] + _census["dir"].map(lambda d: _arrow.get(d, ""))
            _vc = _key.value_counts()
            # WHAT THE BAND HIDES IS THE BAND'S CUT, NOT EVERY CUT. This read
            # `len(_census) - len(light)`, but by here `light` has also been through Setup
            # quality, the Upper-TF room filter AND the S/R confluence filter — and the
            # `not _setup_on` guard only excused the first of those three. With the S/R toggle
            # on it announced "incl. 218 your price band hides" on a board whose own funnel,
            # four lines above it, read `scanned 247 → price band → 112` — a 135-name cut. Two
            # numbers for the same quantity on one screen, the louder one blaming a control
            # that did not make the cut. `_n_band` is counted immediately after the band and
            # after nothing else, so it cannot absorb a later stage's work.
            _band_cut = (len(_census) - _n_band) if _n_band is not None else None
            _band_cut = _band_cut if (_band_cut or 0) > 0 else None
            with st.expander(f"🔭 What the {_P['ltf']} × {_P['htf']} tape says right now — "
                             f"{len(_vc)} setup types across all {len(_census)} scanned names"
                             + (f"  (incl. {_band_cut} your price band hides)"
                                if _band_cut else "")):
                for _lbl, _cnt in _vc.items():
                    _r = _census[_key == _lbl]
                    _tag = _r["setup"].iloc[0]
                    _ex = ", ".join(_r.nlargest(min(4, len(_r)), "turn₹L")["symbol"])
                    st.markdown(f"**{mtf.TAG_ICON.get(_tag, '')} {_lbl}** — {_cnt} names  \n"
                                f"{_r['setup_read'].iloc[0]}  \n"
                                f"*most liquid:* {_ex}")
                st.caption("⚠ Setup quality is a CHARTIST ranking, not an expected return. "
                           "Intraday multi-TF alignment has no validated edge in this stack; the "
                           "one validated trade here is the overnight BTST carry, which is "
                           "selected by delivery + close-strength, not by these shapes.")

        if not active:
            _cut = sc["n_scanned"] - len(light)
            st.info(
                (f"**All {len(light)} scanned names** are in the tabs below, split by what the "
                 f"**{_P['ltf']} × {_P['htf']}** read says about each one."
                 if not _cut else
                 f"**{len(light)} of {sc['n_scanned']} scanned names** shown — your **price "
                 f"band is cutting {_cut}** (Max ₹ = 0 shows the whole universe). "
                 f"MEASURED: a price cap is not a neutral cut on this edge — over 8 years of "
                 f"footprint triggers the overnight payoff falls MONOTONICALLY with price "
                 f"(≤₹900: **+33.8bps**, n=358 · >₹900: **+7.8bps**, n=390 · diff t=3.04), "
                 f"cheap beat rich in **8 of 8 years**, and it is not a liquidity artifact — "
                 f"the gap is WIDEST in the most-traded third. Keeping a cap here is a "
                 f"selection choice that has paid.")
                + " Raise a **delivery** slider or pick a **structure** to narrow further; "
                  "levels, RSI and a verdict are added on your Lower TF once you filter.")
            _cfg = {**LIVE_COLS, **TF_COLS, **DELIV_COLS, **SETUP_COLS, **SR_COLS, **FNO_COLS, **ARB_COLS}
            # NAME THE ACTIVE BASELINE IN THE HEADER. It now moves with the trade horizon, so a
            # bare "deliv trend" would leave the reader guessing which yardstick the % is against
            # — and the answer changes the sign on real names (KALYANKJIL reads +24% on a 15-day
            # base and −7% on a 60-day one).
            _bd = live.DELIV_BASE_BY_HORIZON.get(_hz or "btst", live._DELIV_WK_NORM)
            _bk = live.DELIV_BUCKET_BY_HORIZON.get(_hz or "btst", "week")
            # help MUST come from the shared constant. Reading it back off the config object
            # (`DELIV_COLS[...].help`) silently returned None -- st.column_config returns a
            # plain DICT, so the attribute never existed, hasattr was False, and the column
            # lost its tooltip entirely while still rendering perfectly.
            _cfg["deliv trend"] = st.column_config.TextColumn(
                f"deliv {'5d' if _bk == 'day' else '5wk'} · base {_bd}d",
                width="medium", help=DELIV_HELP_SHORT)
            render_tilt_help()
            render_deliv_help()
            # WHICH SESSION THE F&O COLUMNS DESCRIBE. The bhavcopy publishes after the close, so
            # on the Intraday tab these sit beside a LIVE price while describing yesterday's
            # book. Saying the date is the difference between context and a silent lie.
            _fmeta = fno.positioning(_ASOF_LIVE)[1]
            if _fmeta.get("stale_days"):
                st.warning("🧮 " + fno.stale_note(_fmeta))
            else:
                st.caption("🧮 " + fno.stale_note(_fmeta))

            def _side_table(df_, note=None, extra_cols=(), timed=False):
                if df_.empty:
                    st.caption("No name is on this side right now. That is a reading of the "
                               "tape, not an error — in a one-way market one side empties.")
                    return
                if note:
                    st.warning(note)
                _c = list(light_cols)
                # `entered` ON THE LONG TAB ONLY. universe_mtf_scan is a STRUCTURE scan --
                # it never evaluates the BTST footprint, so it ships no trigger time and this
                # table had no `entered` column at all while every other board had one
                # (reported from a screenshot). The trigger needs today's 5m bars, one fetch
                # per name, so it is computed per-tab rather than for all ~250 scanned: the
                # full fan-out trips the same rate limit that already produces the
                # "unreadable, not neutral" rows.
                #
                # NOT ON THE SHORT TAB, and this is not a cost decision -- the column CANNOT
                # fill there. `entered` is the ACCUMULATION footprint trigger and every leg
                # is long-directional: day_ret >= RET_TH (+1% UP on the day), close-in-range
                # >= CLR_TH, close >= CVWAP_TH above session VWAP, cumulative RS > RS_MIN,
                # volume on pace for VOL_TH x normal. A name the structure calls SHORT is
                # down on the day, so `day_ret >= +1%` is false at every bar and the trigger
                # is None by construction. Shipped that way once: three columns of "—" on the
                # SHORT tab, bought with ~17 network fetches per 5-minute bucket.
                # There is also nothing to time. The short side's own banner says it: +4.4bps
                # against a ~22bps round trip, "a weakness screen, not an entry signal". A
                # short ENTRY time would be timing a trade this board says not to take.
                if timed == "SHORT":
                    # `entered` HERE MEANS: the bar TODAY at which this became a SHORT --
                    # structure recomputed at each of today's lower-frame bar closes and put
                    # through the same synthesize()/side_of() the live board runs. It is NOT
                    # the accumulation footprint (that is long-only by construction, which is
                    # why this column was blank), and it is NOT a fixed-box price replay
                    # (that stamps a fake 09:15 on the structure-driven majority).
                    # Blank = the flip predates today; `dn age` carries that duration.
                    df_ = live.add_short_entry_times(df_, _P["htf"], _P["ltf"],
                                                    symbols=list(df_["symbol"]))
                    if "ltp" in _c:
                        _base = _c.index("ltp")
                        for _i, _e in enumerate(("entered", "at", "since%")):
                            if _e in df_.columns and _e not in _c:
                                _c.insert(_base + _i, _e)
                    # `dn age` is the COMPANION to that time, not a replacement. Most shorts
                    # turned before today, so `entered` is legitimately blank for them -- the
                    # side is decided by the higher frame's structure ENUM, which changes on a
                    # BAR CLOSE, often days back. The age answers those rows: sessions the
                    # DAILY structure has been bearish. Free (the EOD archive is already
                    # warmed for the 1D/1W reads and back-adjusted), works with a dead broker
                    # token, and reaches past the broker's ~60-day intraday limit, which
                    # truncates exactly the names that have been bearish longest.
                    # Together: `entered` = it happened TODAY at HH:MM; `dn age` = it has been
                    # broken for N sessions. Blank in both = short on the intraday frames only.
                    df_ = live.add_downtrend_age(df_, symbols=list(df_["symbol"]))
                    if "ltp" in _c and "dn_age" not in _c:
                        _c.insert(_c.index("ltp"), "dn_age")
                elif timed:
                    df_ = live.add_trigger_times(df_, symbols=list(df_["symbol"]))
                    # sits immediately BEFORE ltp -- when-then-what. `at`/`since%` ride along
                    # so the entry price lands next to the live one.
                    # ANCHOR ONCE. Re-reading _c.index("ltp") inside the loop walks the
                    # anchor right as each insert shifts it, which lands `at`/`since%` AFTER
                    # ltp instead of before it.
                    if "ltp" in _c:
                        _base = _c.index("ltp")
                        for _i, _e in enumerate(("entered", "at", "since%")):
                            if _e in df_.columns and _e not in _c:
                                _c.insert(_base + _i, _e)
                for _e in extra_cols:                 # per-side columns (e.g. the short verdict)
                    # a reason column that is blank on every row (`edge` outside Swing /
                    # Positional) would be a wide empty column: leave it out
                    if _e in ("edge", sector_view.GATE_COL) and _e in df_.columns and \
                            not df_[_e].fillna("").astype(str).str.len().gt(0).any():
                        continue
                    if _e == sector_view.GATE_COL and _e in df_.columns and _e not in _c:
                        # WHY a LONG/SHORT setup is sitting in No side is the first thing to
                        # read on that row, so it goes right after the symbol.
                        _c.insert(1 if _c and _c[0] == "symbol" else 0, _e)
                        continue
                    if _e in df_.columns and _e not in _c:
                        # LANDS WITH THE DELIVERY BLOCK, not beside `side`. It used to sit right
                        # after the side column, which pushed the level columns out and put a
                        # wide sentence in the middle of the numbers you scan. `deliv 5wk` holds
                        # that slot now; the evidence note reads fine further right.
                        _anchor = next((c for c in ("deliv_vs_100d", "wtd_deliv7", "side")
                                        if c in _c), None)
                        _c.insert(_c.index(_anchor) + 1 if _anchor else 1, _e)
                # User, 16 Dec 2026: `dn age` and `setup` move to just AFTER `deliv trend`
                # (which itself follows the F&O block), so the row reads price -> F&O ->
                # delivery -> dn age -> setup. Done last, after every per-tab insert above.
                _c = _after_delivery(_c, timing=not _conf_f, sr=_conf_f)
                # User, 29 Dec 2026: WHEN the name came onto this tab, right beside the symbol.
                if "in_tab" in df_.columns and "in_tab" not in _c:
                    _c.insert(1 if _c and _c[0] == "symbol" else 0, "in_tab")
                df_ = arb.annotate(fno.annotate(_wt(_dw(df_, _ASOF_LIVE, _hz), _ASOF_LIVE), _ASOF_LIVE), _ASOF_LIVE)
                st.dataframe(_fmt(df_)[_cols(df_, _c)], use_container_width=True,
                             hide_index=True,
                             column_config={**_cfg, "dn_age": ARB_DN_AGE, "in_tab": IN_TAB_COL})
                # Denominator = the pool the SIDES were split from, not the raw scan. Quoting
                # the scan made "3 of 243 (1%)" appear under tabs that summed to 106, implying
                # the split ran over the whole universe when a price band had already cut it.
                _tally(len(df_), len(light), "names",
                       f"of {sc['n_scanned']} scanned" if len(light) != sc["n_scanned"] else "")

            _conf_toggle()
            # ── LONG / SHORT split by the setup's OWN direction, not by its tag ──────────
            # Only shown when a horizon preset is active, because without one there is no
            # HTF x LTF read to take a side from — and inventing a side from a single
            # timeframe label is how a downtrend gets bought.
            if _P and "side" in light.columns:
                # ── PRICE TICKS HERE TOO, 5s, WHILE STRUCTURE STAYS PINNED ────────────────
                # These tabs are what the board opens on, and they had no fragment at all: the
                # ltp column was frozen at scan time while its own tooltip promised "LIVE,
                # refreshed every 5s on every tab". One batch quote re-prices the whole board
                # (243 names = 5 /quotes requests, not 243 /history), then add_setup re-derives
                # everything that is a FUNCTION of price — loc, the setup tag, the side, and the
                # nearest support/resistance/headroom. The 20-bar boxes, wall lists and ATRs are
                # untouched: those only change when a BAR closes, which is what ↻ is for.
                @st.fragment(run_every="5s")
                def _side_tabs(base=light):
                    light_live = base
                    if live.market_open():
                        _re = live.refresh_light_prices(base)
                        light_live = live.add_setup(_re, ltf=_P["ltf"], htf=_P["htf"],
                                                    conf_tol_bps=_conf_tol,
                                                    conf_kind=_conf_kind,
                                                    conf_any_side=_conf_f)
                        st.caption(f"💹 prices live ({dt.datetime.now():%H:%M:%S}) · structure & "
                                   f"walls pinned at {_sa:%H:%M}" if _sa else "💹 prices live")
                    light = light_live
                    _moved = light.iloc[0:0]
                    _gate_on = False
                    # `in tab since` books. The setup-only split is recorded on every tick, so
                    # turning the 🧭 gate off shows real times rather than a burst of "now".
                    _watch = list(light["symbol"])
                    _tick = live.market_open()
                    _raw_lbl = live.mark_tab_stays(
                        f"{preset}|raw",
                        {t: list(light.loc[light["side"] == t, "symbol"]) for t in ("LONG", "SHORT")},
                        _watch, update=_tick)
                    # 🧭 SECTOR-STANCE GATE — LONG only from LONG sectors, SHORT only from SHORT
                    # ones; the rest move to No side with the reason (sector_view.gate).
                    if _stance_gate:
                        _ok, _why, _gm = sector_view.gate(light, _ASOF_LIVE, "side")
                        if _gm.get("on"):
                            light = light.assign(**{sector_view.GATE_COL: _why})
                            _moved = light[~_ok]
                            light = light[_ok]
                            _gate_on = True
                            st.caption(f"🧭 Sector-stance gate ON (DCM, {_gm.get('date_used'):%d %b} "
                                       f"close): **{len(_moved)}** LONG/SHORT setups moved to No "
                                       "side — their sector's stance points the other way, is "
                                       "FLAT, or is near the flip (40% or under) "
                                       f"({_gm.get('weak', 0)} of them; `sector gate` column)."
                                       + (f" {_gm['press_na']} judged on the stance alone (DCM "
                                          "pressure not fitted)." if _gm.get("press_na") else "") if _gm.get("date_used") else
                                       f"🧭 Sector-stance gate ON: {len(_moved)} moved to No side.")
                        else:
                            st.warning(f"🧭 **Sector-stance gate is NOT applied** — "
                                       f"{_gm.get('reason')}. LONG / SHORT below follow the setup "
                                       "alone" + (" until it finishes (~40 s)." if _gm.get("building")
                                                  else "."))
                    # THE LONG SIDE IS RE-SORTED BY HOLD TOO. Measured: RANGE-TOP BREAK is the
                    # best OVERNIGHT long (+32.1bps excess, 9 of 9 years) and the WORST 5-day one
                    # (-24.7, and negative in absolute terms). WITH-TREND CONTINUATION is its
                    # mirror. TAG_RANK ranks continuation first, which is right for Swing and
                    # Positional and backwards for BTST.
                    _lo = light[light["side"] == "LONG"].copy()
                    if not _lo.empty:
                        _lo["long_note"] = [mtf.long_verdict(t, preset) for t in _lo["setup"]]
                        _lo["_lrank"] = [mtf.long_rank(t, preset) for t in _lo["setup"]]
                        _lo = _lo.sort_values(["_lrank", "turn₹L"], ascending=[True, False])
                    _no = pd.concat([light[light["side"] == "—"], _moved])
                    # THE SHORT SIDE IS RE-SORTED BY WHAT WAS MEASURED, NOT BY TEXTBOOK QUALITY.
                    # setup_rank is a chartist ranking; on the short side it is inverted (see
                    # mtf.SHORT_RANK). Sorting the SHORT tab by it put the tag that measured
                    # +0.47% AGAINST a short at the top of every list, and the one tag that
                    # worked at the bottom.
                    _sh = light[light["side"] == "SHORT"].copy()
                    if not _sh.empty:
                        _sh["short_note"] = [mtf.short_verdict(t, preset) for t in _sh["setup"]]
                        _sh["_srank"] = [mtf.short_rank(t, preset) for t in _sh["setup"]]
                        _sh = _sh.sort_values(["_srank", "turn₹L"], ascending=[True, False])
                    # ⏱ `in tab since` -- the book that matches what the tabs show right now
                    _lbl = (live.mark_tab_stays(
                        f"{preset}|gate",
                        {"LONG": list(_lo["symbol"]), "SHORT": list(_sh["symbol"])},
                        _watch, update=_tick) if _gate_on else _raw_lbl)
                    if not _lo.empty:
                        _lo["in_tab"] = _lo["symbol"].map(_lbl.get("LONG", {}))
                    if not _sh.empty:
                        _sh["in_tab"] = _sh["symbol"].map(_lbl.get("SHORT", {}))
                    _ruled = mtf.BRK_RULE.get(_P["htf"], set())
                    if _ruled:
                        _rs = " and ".join(w for d_, w in (("UP", "LONG"), ("DOWN", "SHORT"))
                                           if d_ in _ruled)
                        st.caption(
                            f"🔁 **{_rs} on this horizon = BREAK & RETEST, plus "
                            f"{', '.join(sorted(mtf.BRK_KEEP_TAGS))}** (those keep their side; "
                            f"the row's note still says whether the {_P['htf']} level is broken). "
                            f"BREAK & RETEST: the {_P['htf']} "
                            f"must have CLOSED ≥{mtf.BRK_CLEAR_PCT:g}% through its 20-bar box "
                            f"(last {mtf.BRK_RECENT} bars, not closed back inside) and price must "
                            f"be back at the broken level (−{mtf.BRK_FAIL_PCT:g}%..+"
                            f"{mtf.BRK_CLEAR_PCT:g}%). Anything else — trend with nothing broken, "
                            f"or a break already running — waits on No side with the reason.")
                    tL, tS, tN = st.tabs([f"🟢 LONG ({len(_lo)})", f"🔴 SHORT ({len(_sh)})",
                                          f"⚪ No side ({len(_no)})"])
                    with tL:
                        st.caption("Setups pointing UP: an uptrend coiling for continuation, a break "
                                   "at the top of the higher-TF range, or a pullback INTO an uptrend.")
                        _side_table(_lo, extra_cols=("long_note", "edge"), timed=True)
                    with tS:
                        _cash_ok = mtf.SHORTABLE_IN_CASH.get(preset, False)
                        _edge = mtf.SHORT_EDGE_BPS.get(preset, 0.0)
                        if _cash_ok:
                            _side_table(_sh, extra_cols=("short_note", "edge"), timed="SHORT", note=(
                                "⚠ **Intraday only — square off before the close.** Measured on this "
                                "universe (43,042 down-structure days, 2018–2026): a same-day short "
                                f"earns **{_edge:+.1f}bps** before the ~22bps round-trip cost. That is "
                                "the BEST case on this board and it is still under the cost floor — "
                                "a weakness screen, not an entry signal."))
                        else:
                            _side_table(_sh, extra_cols=("short_note", "edge"), timed="SHORT", note=(
                                f"🛑 **This horizon cannot hold a short — twice over.**\n\n"
                                f"**1. Mechanically:** Indian cash equity has no overnight short — it "
                                f"must be squared off the SAME DAY. The *{_P['hold']}* hold is "
                                f"unreachable in cash. These are all F&O names so a stock FUTURE "
                                f"exists, but that is a different instrument: margin, lot size, "
                                f"expiry and rollover.\n\n"
                                f"**2. Economically — the part that matters more:** measured over "
                                f"43,042 down-structure days, a short held to this horizon earns "
                                f"**{_edge:+.1f}bps BEFORE costs**"
                                f"{' (that is the 5-day figure; over 20 days even a RANDOM short loses ~1.2%, because this universe drifts up ~+122bps a month)' if preset == 'positional' else ''}"
                                f". The downtrend is real but it is an "
                                f"INTRADAY move (−4.4bps in-session); overnight the same names gap "
                                f"**+10.8bps AGAINST a short**, and only 32.5% of nights gap down at "
                                f"all. The overnight gap that IS the long edge here is a nightly toll "
                                f"for a short — with a tail that runs +438bps in the worst 1%.\n\n"
                                f"Read this list as **names to AVOID or EXIT**, never to short."))
                        # PER-TAG EVIDENCE. The horizon warning above is about the INSTRUMENT;
                        # this is about the SETUP itself, and it is the more damaging result.
                        if not _sh.empty:
                            _anti = _sh[_sh["setup"].isin(mtf.SHORT_ANTI_PREDICTIVE)]
                            _ok = _sh[_sh["setup"].isin(mtf.SHORT_VALIDATED)]
                            st.error(
                                f"🔬 **{len(_anti)} of these {len(_sh)} names sit on a setup measured "
                                f"ANTI-PREDICTIVE on the short side.** Reconstructing this exact "
                                f"pipeline over 468,661 observations (2018–2026), shorts "
                                f"OUTPERFORMED the universe by +0.57% over 20 days — the side is "
                                f"inverted, not merely weak.\n\n"
                                f"Per setup (excess vs market; **positive = the short LOST**):\n"
                                f"• ⚠️ EXTENDED (aligned) **+1.62%** — an extended downtrend is an "
                                f"OVERSOLD name; shorting it is selling the low\n"
                                f"• ↩️ PULLBACK vs HTF **+0.50%**\n"
                                f"• 🎯 WITH-TREND CONTINUATION **+0.47%** — a downtrend that COILS is "
                                f"a base forming, not a continuation\n"
                                f"• 🔻 RANGE-FLOOR BREAK **−1.09%** — the only short setup that "
                                f"worked ({len(_ok)} here now)\n\n"
                                f"In a structurally rising market, most 'bearish' structure is a "
                                f"bottoming pattern.")
                        st.caption("Short P&L by hold, before the ~22bps cost floor (measured, "
                                   "n=43,042): intraday **+4.4bps** · overnight **−5.1** · 5-day "
                                   "**−13.6**. It decays monotonically with hold length — the exact "
                                   "opposite of the long side, where a longer horizon amortises cost.")
                    with tN:
                        # A DATA GAP IS NOT A MARKET READING. Names whose intraday candles failed
                        # come back "HTF warming" and would otherwise sit here indistinguishable
                        # from names the tape genuinely has nothing to say about. Measured: 34 of
                        # 243 on the intraday-frame presets, and 0 on positional — the archive
                        # feeds 1D/1W, so the gap is frame-specific, not name-specific.
                        _warm = int(_no["setup"].astype(str).str.contains("warming").sum())
                        st.caption("Squeezes, traps and sideways names — the setup takes no side. "
                                   "Most of the universe lives here most of the time, and that is "
                                   "the honest default: no trade.")
                        st.caption("🧱 **COIL AT THE EXTREME lives here**, arrow kept (on "
                                   "**Positional** a COIL ↑ that is NOT on the 1W edge is a LONG: "
                                   "+24bps/5d, 8 of 9 years). It is "
                                   "price PAUSING on the edge of the box — at a floor (↓) or a "
                                   "ceiling (↑) — not an entry. Measured: ↓ did worse than a "
                                   "random short at every hold (it bounces off the floor), ↑ was "
                                   "the weakest long at every hold. Wait for it to resolve: a dip "
                                   "back into the box (→ WITH-TREND CONTINUATION) or a break of "
                                   "the edge (→ RANGE BREAK) moves it to a side tab.")
                        if _warm:
                            st.info(f"⏳ **{_warm} of these {len(_no)} are UNREADABLE, not neutral** "
                                    f"— no candles came back for the {_P['ltf']}/{_P['htf']} frames "
                                    + ("(Fyers paused, and NSE has no prior-day history for "
                                       "these names) " if live.fyers_paused() else
                                       "(broker rate-limit) ")
                                    + f"so they could not be judged either way. "
                                    f"↻ refresh retries them. The **Positional** horizon reads "
                                    f"1D/1W from the EOD archive and can judge all of them.")
                        # HELD BACK BY THE HIGHER FRAME'S EDGE (Swing / Positional only). These
                        # have a directional setup but sit in the zone that measured as a trap:
                        # under the ceiling, a <3% break of it, or on/under the floor.
                        _held = int((_no.get("edge", pd.Series("", index=_no.index))
                                     .astype(str) != "").sum())
                        if _held:
                            st.warning(
                                f"🧱 **{_held} of these have a {_P['htf']} setup but sit on the "
                                f"{_P['htf']} box's own edge** — see the `edge` column. Measured "
                                f"(1D×1W, 2018–26, 16,386 longs): from 3% under the ceiling to 3% "
                                f"above it a long earned **−5.7bps over 5 days, 3 of 9 years** — "
                                f"vs **+32.8bps, 9 of 9 years** everywhere else; a short within 3% "
                                f"of the floor or below it lost 35bps (1 of 9 years). It moves to "
                                f"a side tab once price clears the level by 3% or comes back "
                                f"well inside the box.")
                        _side_table(_no.sort_values("edge", ascending=False)
                                    if "edge" in _no.columns else _no,
                                    extra_cols=("edge", sector_view.GATE_COL))
                _side_tabs()
            else:
                _lt = arb.annotate(fno.annotate(_wt(_dw(light, _ASOF_LIVE, _hz), _ASOF_LIVE), _ASOF_LIVE), _ASOF_LIVE)
                st.dataframe(_fmt(_lt)[_cols(_lt, light_cols)], use_container_width=True,
                             hide_index=True, column_config=_cfg)
                _tally(len(light), sc["n_scanned"], "names",
                       "no filter active" if len(light) == sc["n_scanned"]
                       else "price band is the only cut")
            st.stop()

        # ── FILTER FUNNEL — show WHERE names drop, so a 0 is diagnosable (which stage killed
        # it?), not a mystery. Only stages you actually engaged appear.
        _funnel = [f"scanned **{sc['n_scanned']}**"]
        # THE PRICE BAND GOES FIRST, BECAUSE IT RUNS FIRST. It is applied to the raw scan
        # before add_setup and before every other filter, so listing it last -- and quoting
        # the FINAL row count for it -- made it look like it cut nothing. Measured live:
        # "scanned 254 -> S/R aligned -> 17 -> price band -> 17" on a board where the band had
        # already removed 137 names. Anyone reading the funnel to learn how many names the S/R
        # filter examined would have answered 254; the true answer was 117. The funnel exists
        # to make a 0 diagnosable, so its ORDER has to be the execution order and each stage
        # has to quote its OWN survivor count.
        if _sr_universe:
            # NAME WHAT WAS IGNORED. A control that silently stops working is worse than one
            # that is absent, so every filter this mode overrode is listed by name.
            _ign = [n for n, on in (
                ("price band", _n_band < sc["n_scanned"]),
                ("setup quality", _setup_f_req != "All"),
                ("upper-TF", _room_f_req != "All"),
                ("delivery", (min_wtd or 0) > 0 or (min_vs or 0) > 0),
                ("structure", bool(_htf_on or _ltf_on)),
                ("sector selection", bool(sector_sel))) if on]
            _funnel.append("**whole universe** — S/R only"
                           + (f" (ignoring {', '.join(_ign)})" if _ign else ""))
        elif _n_band is not None and _n_band < sc["n_scanned"]:
            _funnel.append(f"price band → **{_n_band}**")
        if _setup_on:
            _funnel.append(f"setup ({_setup_f}) → **{_n_setup if _n_setup is not None else len(light)}**")
        if _room_on:
            _funnel.append(f"upper-TF ({_room_f}) → **{_n_room if _n_room is not None else len(light)}**")
        if _conf_on:
            _kindw = {"SHELF": "real-shelf", "FLIP": "flipped", "ANY": "any-kind"}
            _funnel.append(f"S/R aligned ({_kindw.get(_conf_kind, '')}) on "
                           f"{_P['ltf']}+{_P['htf']} → **{len(light)}**")
        if min_wtd > 0 or min_vs > 0:
            _funnel.append(f"delivery (wtd≥{min_wtd} · vs100D≥{min_vs}) → **{len(after_deliv)}**")
        if _htf_on or _ltf_on:
            _legs = " · ".join(
                ([f"HTF {f_htf}={_struct_label(f_hst)}"] if _htf_on else [])
                + ([f"LTF {f_ltf}={_struct_label(f_lst)}"] if _ltf_on else []))
            _funnel.append(f"structure ({_legs}) → **"
                           f"{_n_pre_sec if _sec_on else len(filtered)}**")
        if _sec_on:
            _funnel.append(f"🏭{'🧲' if _sec_read.get('lens') == 'sr' else ''} sector "
                           f"(↑{len(_sec_read['up'])} / ↓{len(_sec_read['down'])}) "
                           f"→ **{len(filtered)}**")
        st.caption("🔎 funnel:  " + "  →  ".join(_funnel))
        if filtered.empty:
            _conf_toggle()
            st.info("No name survives this combination right now. That is an answer, not an error "
                    "— read the funnel above to see WHICH stage emptied it, then loosen that leg "
                    "(a slider to 0, or a structure box to 'Any').")
            if _sec_on and not (_sec_read["up"] or _sec_read["down"]):
                st.caption("🏭 **No sector qualifies on either side right now** — no sector's "
                           "own setup takes a side with its breadth agreeing. In a sideways tape "
                           "that is the honest answer. Open the sector table above to see each "
                           "sector's read, or switch the toggle off.")
            if _conf_on and _setup_on:
                # These two filters PULL AGAINST EACH OTHER, and that is structural, not a bug.
                # A name parked on a level both frames agree on is, almost by definition, a name
                # that is NOT trending — measured on the last archive close, all 7 aligned names
                # on the 1D/1W pair carried a no-side tag (RANGE-BOUND, DRIFT-IN-RANGE, one
                # FALSE-BREAK TRAP). Stacking a directional setup filter on top will usually
                # empty the board, so say so rather than let it read as "nothing is happening".
                st.caption("💡 **🧲 S/R aligned and a directional Setup quality fight each "
                           "other.** A name standing on a level both frames agree on is usually "
                           "a name going SIDEWAYS — that is what being parked on a shelf means. "
                           "On the last close, every aligned name on the 1D/1W pair carried a "
                           "no-side tag. Drop **Setup quality** back to *All* and read the "
                           "aligned list on the **No side** tab; that is where it lives.")
            st.stop()

        # CAP the per-name enrich (cost bound). Sort by TURNOVER, not day% — day%-desc kept the
        # top gainers and would drop the very names a Downtrend/Breakdown filter is looking for
        # (they have LOW day%). Liquidity-first keeps the most FILLABLE matches, any direction.
        _MAXE = 60
        _cap_key = "turn₹L" if "turn₹L" in filtered.columns else "day%"
        _cap_asc = False
        if _conf_f and "conf_gap" in filtered.columns:
            # WHEN THE S/R READ DECIDES THE LIST, IT DECIDES THE CAP TOO. Ranking the overflow
            # by turnover let a name that qualified on the current list fall OUT of the whole
            # universe -- a superset returning fewer names, which is precisely the confusion
            # the scope control was added to remove. Tightest confluence first: the cap then
            # drops the loosest matches, the same ordering the table itself is sorted by.
            _cap_key, _cap_asc = "conf_gap", True
        capped = filtered.sort_values(_cap_key, ascending=_cap_asc).head(_MAXE)
        if len(filtered) > _MAXE:
            st.caption(f"⚠ {len(filtered)} matches — reading the top **{_MAXE}** by "
                       + ("**tightest confluence**" if _cap_asc else "turnover (most fillable)")
                       + " for levels/verdict. Tighten a leg to see the rest.")
        with st.spinner(f"Reading {len(capped)} matches on {levels_tf} bars for levels & verdict…"):
            # WITH 🧲 ON, `entered` MEASURES A DIFFERENT EVENT. The footprint clock answers
            # "did smart money step in today"; the confluence answers "how long has price been
            # standing on this shelf". Those are different screens, and the footprint almost
            # never fires on a confluence name anyway (it wants a +1% strong-close volume
            # surge; this filter selects names going sideways on a level), so leaving the
            # footprint clock in place would have left the column permanently blank here.
            enr = live.enrich_mtf(capped, ltf=levels_tf, risk_on=sc["risk_on"],
                                  idx_ret=sc.get("idx_ret", 0.0), conf_entry=_conf_f)
        # The band is applied a SECOND time here, after the per-name enrich. In whole-tape
        # mode that would quietly undo the bypass on exactly the rows it was meant to reveal,
        # and the funnel would still claim the universe had been searched.
        if not _sr_universe:
            enr = price_filter(enr, "ltp")
        # enrich_mtf rebuilds each row from a fixed column list, so the 🏭 columns would be
        # dropped there; re-attach them by symbol (they are scan-pinned, not price-derived).
        if _sec_on and not enr.empty and "sec pick" in filtered.columns:
            enr = enr.drop(columns=["sec pick", "vs sec%"], errors="ignore").merge(
                filtered[["symbol", "sec pick", "vs sec%"]].drop_duplicates("symbol"),
                on="symbol", how="left")
        # The F&O labels are EOD and do not move on a 5s price tick, so they are attached ONCE
        # here rather than inside the refresh fragment -- everything downstream (including
        # live.refresh_prices) inherits them.
        enr = arb.annotate(fno.annotate(enr, _ASOF_LIVE), _ASOF_LIVE)
        if enr.empty:
            # FOURTH EXIT, SAME REASON AS THE EMPTY-BOARD ONE. Streamlit drops a widget's
            # state on any run that does not draw it, so a pass that stops here would reset
            # the toggle to OFF behind the user's back — the board would appear to "forget"
            # the filter whenever the Lower-TF read came back thin.
            _conf_toggle()
            # SAY WHICH OF TWO VERY DIFFERENT THINGS EMPTIED IT. A broker that refused every
            # call (Fyers' 5,000/day cap, shared with Tradebot) used to be reported as "thin
            # candles -- try a coarser Lower TF", sending the user cycling through timeframes
            # that all fail identically.
            _qmsg = live.fyers_paused()
            if _qmsg:
                st.error(f"🚫 **Fyers is not being used ({_qmsg}), and the NSE fallback could not "
                         f"rebuild the {levels_tf} frame for any of the {len(capped)} "
                         f"matches.** NSE publishes only TODAY's minute prices; the prior "
                         f"days a {levels_tf} read needs come from a local cache that fills "
                         f"only when a Fyers scan succeeds — and these names have none yet. "
                         f"**1D (Positional)** reads the EOD archive and works now; **15m** "
                         f"works from today's NSE minutes. Broker said: *{_qmsg}*")
            else:
                st.info("Matches found, but none could be read on the Lower TF (thin candles). "
                        "Try a coarser Lower TF.")
            st.stop()

        # `deliv trend` sits after `side` here TOO. The pre-filter table already placed it
        # there; leaving the enriched lists with it out in the delivery block meant the
        # column JUMPED across the table the moment a filter was applied — same board,
        # same row, different position depending on whether you had narrowed it.
        # THE F&O BLOCK TRAVELS WITH IT, for the same reason and by the same mistake: added
        # to the pre-filter list only, the four columns VANISHED the moment any filter was
        # applied (reported on "Has room"). Any column added to one list must be added to
        # both, or the board silently shows a different shape once you narrow it.
        _sc = (["setup"] + fno.COLS + ["deliv trend"] + ["carry"] +
               ["loc", "at_wall", "sr_conf", "conf_gap", "sup", "sup_t", "res",
                "res_t", "headroom", "big_wall", "big_gap"]) if _P else []

        def _day_by_setup(cols):
            # ltp + day% belong BESIDE the setup, not buried after the risk columns: you read the
            # shape, the price, and the day's move together, and day% is a validated footprint leg
            # (the signal wants day_ret >= +1%). Relocates them right after `setup` when a preset
            # is active; with no setup column (custom TF) they stay where they were.
            #
            # `sector` + `sector tilt` RIDE ALONG, immediately after day%, because that is the
            # question day% raises: this name moved — is its whole SECTOR moving with it, or is it
            # alone? Left in declaration order the pair landed at column ~20, off the right edge of
            # the table, which for a context column is the same as not existing. The two travel
            # TOGETHER so the badge is never orphaned from the sector it describes: "🔴 UW #19/24"
            # with no sector name beside it is a verdict about nothing you can see.
            # `entered` LEADS the relocated block. It is declared before `ltp` in both lists,
            # but this very function used to hop ltp/day%/sector over it -- which left the fire
            # TIME stranded past the whole S/R block while the price it fired against sat at
            # column 3. Reported from a screenshot. Reading order is when-then-what: a name
            # that triggered at 10:55 is a different read from one that triggered at 09:30,
            # and that question comes BEFORE the price. Rows that never fired show "—", so it
            # costs one narrow column.
            # THE FILTER'S OWN EVIDENCE LEADS THE ROW. When 🧲 decides which names are on the
            # board, `S/R aligned` and `conf gap` are the answer to "why is this here" -- and
            # they were sitting ~15 columns right, behind the F&O block, off the edge of the
            # screen. A list built on a condition must show that condition first; otherwise
            # the eye lands on `setup` and reads a structure tag as the reason. Placed BEFORE
            # `setup` because on this board the level is the thesis and the shape is context.
            # User, 16 Dec 2026: `conf gap` stays right after symbol, but `S/R aligned` moves
            # to the LAST column (appended at the end of this function).
            # User, 17 Dec 2026: `conf gap` + `at level since` now sit right after
            # `deliv trend` -- _after_delivery(sr=True) below makes the final placement.
            if _conf_f:
                _sr = [c for c in ("conf_gap",) if c in cols]
                if _sr:
                    cols = [c for c in cols if c not in _sr]
                    _at = cols.index("symbol") + 1 if "symbol" in cols else 0
                    cols = cols[:_at] + _sr + cols[_at:]
            if "setup" in cols:
                move = [c for c in ("entered", "ltp", "day%", "sector", "sec pick", "vs sec%",
                                    "sector tilt")
                        if c in cols]
                cols = [c for c in cols if c not in move]
                i = cols.index("setup") + 1
                cols = cols[:i] + move + cols[i:]
            # User, 16 Dec 2026 (S/R toggle on): `setup` goes AFTER `deliv trend`, like the
            # unfiltered table -- so the column sits in the same place whether a filter is on
            # or not. ltp / day% / sector stay where the relocation above put them.
            cols = _after_delivery(cols, timing=not _conf_f, sr=_conf_f)
            if _conf_f and "sr_conf" in cols:
                cols = [c for c in cols if c != "sr_conf"] + ["sr_conf"]
            return cols

        long_cols = _day_by_setup(["symbol", *_sc, "entered", "at", "since%", "at_bars", "time", "bar", "sector", "sec pick", "vs sec%", "sector tilt", "ltp",
                     "day%", "wtd_deliv7", "deliv_vs_100d",
                     "s15m", "s1h", "s2h", "s4h", "s1D", "s1W",
                     "bar_clr", "character", "vs_vwap%", "rsi7", "rsi14", "tone", "RS%",
                     "entry", "stop", "t1", "t2", "atr%", "action", "turn₹L", "side"])
        sell_cols_tf = _day_by_setup(["symbol", *_sc, "entered", "at", "since%", "at_bars", "time", "bar", "sector", "sec pick", "vs sec%", "sector tilt", "ltp",
                        "day%", "wtd_deliv7", "deliv_vs_100d",
                        "s15m", "s1h", "s2h", "s4h", "s1D", "s1W",
                        "bar_clr", "character", "vs_vwap%", "rsi7", "rsi14", "tone", "RS%",
                        "entry", "s_stop", "s_t1", "s_t2", "atr%", "sell", "turn₹L", "side"])

        @st.fragment(run_every="5s")
        def _struct_panel():
            bb = live.refresh_prices(enr, risk_on=sc["risk_on"]) if live.market_open() else enr
            st.caption(f"💹 prices live ({dt.datetime.now():%H:%M:%S}) · structure/levels as-of "
                       f"{_sa:%H:%M}" if (_sa and live.market_open())
                       else "market closed — last-session values")
            # SPLIT BY THE SETUP SIDE, consistent with the filter chain and the pre-filter tabs
            # (the user selected these names by side + room, which are SIDE concepts). `action`
            # / `sell` — the intraday FOOTPRINT verdict — stay as columns, so you see whether the
            # footprint agrees with the MTF side. The old split was by `action` and, when no
            # footprint fired (every off-hours session), fell back to dumping ALL matches under
            # LONG — which is why NESTED SQUEEZE / RANGE-BOUND (no-side) rows appeared as longs.
            _has_side = "side" in bb.columns
            # ORDER BY THE FILTER'S OWN SUBJECT. With 🧲 on, the question every row is
            # answering is "how close is price to the level, and how long has it been there"
            # — so the name standing ON the shelf (the decision point) must lead, not
            # whichever name happened to sort first by the footprint verdict. Ties go to the
            # FRESHER arrival: a level tested once is a decision, a level ground against for
            # twenty bars is a level being worn down.
            def _conf_order(_d):
                if not _conf_f or "conf_gap" not in _d.columns or _d.empty:
                    return _d
                _k = _d.assign(_cg=pd.to_numeric(_d["conf_gap"], errors="coerce"),
                               _cb=pd.to_numeric(_d.get("at_bars"), errors="coerce"))
                return _k.sort_values(["_cg", "_cb", "turn₹L"],
                                      ascending=[True, True, False]).drop(
                                          columns=["_cg", "_cb"])

            # THREE TABS, MATCHING THE PRE-FILTER PANEL. This panel used to split only two
            # ways, so every row whose setup takes NO direction was computed, enriched,
            # counted in the funnel and then dropped at render. Fatal for the S/R filter in
            # particular: a name standing on a level both frames agree on is almost by
            # definition a name going sideways, so its main output had nowhere to appear.
            # Counts in the labels for the same reason the pre-filter panel has them --
            # "LONG (1) SHORT (0)" beside "133 matched" is a question you ask on sight.
            # WITH 🧲 ON, THE LEVEL DECIDES THE SIDE. `side` is the STRUCTURE read, and a
            # name standing on a shelf is almost always range-bound by that measure -- which
            # dumped the entire S/R list into "no side" (measured: 143 matched, LONG 0,
            # SHORT 4, No side 56). The claim this filter makes is far simpler and is already
            # in `_conf_side`: price on a floor is a long candidate, price under a ceiling is
            # a short candidate. Split on that instead, and the structure tag stays visible in
            # the `setup` column as context rather than as the classifier.
            _by_level = _conf_f and "_conf_side" in bb.columns
            if _by_level:
                _lo_n = _conf_order(bb[bb["_conf_side"] == "SUP"])
                _sh_n = _conf_order(bb[bb["_conf_side"] == "RES"])
            else:
                _lo_n = _conf_order(bb[bb["side"] == "LONG"] if _has_side
                                    else bb[bb["action"] == "LONG"])
                _sh_n = _conf_order(bb[bb["side"] == "SHORT"] if _has_side
                                    else bb[bb["sell"].isin(["SHORT", "WEAK"])])
            if _sec_on and _by_level:
                # 🧲 SPLITS ON THE LEVEL, NOT ON `side` -- so a no-side name the sector gate kept
                # (from a ↓ sector) could land on the LONG tab just by standing on a floor.
                # The sector rule is "LONG only from ↑ sectors, SHORT only from ↓": re-impose it.
                _lo_n = _lo_n[_lo_n["sector"].isin(_sec_read["up"])]
                _sh_n = _sh_n[_sh_n["sector"].isin(_sec_read["down"])]
                # best-ranked sector first; the level order (_conf_order) survives inside it
                if "sec pick" in bb.columns:
                    _lo_n = _lo_n.sort_values("sec pick", kind="mergesort")
                    _sh_n = _sh_n.sort_values("sec pick", kind="mergesort")
            if _sec_on and not _by_level and "vs sec%" in bb.columns:
                # 🏭 SECTOR MODE ORDER: best-ranked sector first; inside it the board's MEASURED
                # per-hold tag rank (long_rank / short_rank -- e.g. RANGE-TOP BREAK beats
                # EXTENDED, which has no measured long edge); only then leadership vs the
                # sector (longs: leaders first, shorts: laggards first). Sorting on leadership
                # alone floated "late" EXTENDED names over the measured best tag.
                if not _lo_n.empty:
                    _lo_n = _lo_n.assign(_r=[mtf.long_rank(x, preset) for x in _lo_n["setup"]]) \
                        .sort_values(["sec pick", "_r", "vs sec%"], ascending=[True, True, False],
                                     na_position="last").drop(columns="_r")
                if not _sh_n.empty:
                    _sh_n = _sh_n.assign(_r=[mtf.short_rank(x, preset) for x in _sh_n["setup"]]) \
                        .sort_values(["sec pick", "_r", "vs sec%"], ascending=[True, True, True],
                                     na_position="last").drop(columns="_r")
            # 🧭 SECTOR-STANCE GATE — same rule as the pre-filter tabs. With 🧲 on the tab is
            # chosen by the level, so "at SUPPORT" is judged as a LONG and "at RESISTANCE" as a
            # SHORT. Gated rows fall to the third tab below with the reason in `sector gate`.
            _gate_moved = 0
            if _stance_gate:
                _okL, _whyL, _gmL = sector_view.gate(
                    _lo_n, _ASOF_LIVE, pd.Series("LONG", index=_lo_n.index))
                _okS, _whyS, _gmS = sector_view.gate(
                    _sh_n, _ASOF_LIVE, pd.Series("SHORT", index=_sh_n.index))
                if _gmL.get("on") or _gmS.get("on"):
                    _why_all = pd.concat([_whyL[~_okL], _whyS[~_okS]])
                    bb = bb.assign(**{sector_view.GATE_COL: ""})
                    bb.loc[_why_all.index, sector_view.GATE_COL] = _why_all
                    _lo_n, _sh_n = _lo_n[_okL], _sh_n[_okS]
                    _gate_moved = len(_why_all)
                elif not (_lo_n.empty and _sh_n.empty):
                    _r = _gmL.get("reason") or _gmS.get("reason")
                    st.warning(f"🧭 **Sector-stance gate is NOT applied** — {_r}. The tabs below "
                               "follow the setup alone.")
            _no_n = _conf_order(bb[~bb.index.isin(_lo_n.index.union(_sh_n.index))])
            if _gate_moved:
                st.caption(f"🧭 Sector-stance gate ON: **{_gate_moved}** "
                           + ("level" if _by_level else "LONG/SHORT")
                           + " candidates moved to the third tab — their sector's DCM stance "
                           "points the other way, is FLAT, or is near the flip (40% or under) "
                           f"({_gmL.get('weak', 0) + _gmS.get('weak', 0)} of them; "
                           "`sector gate` column).")
            _lbl_l = ("🟢 LONG · at SUPPORT" if _by_level
                      else f"🟢 LONG · {levels_tf} bars")
            _lbl_s = ("🔴 SHORT · at RESISTANCE" if _by_level
                      else f"🔴 SHORT · {levels_tf} bars")
            # THE THIRD TAB MEANS SOMETHING DIFFERENT IN EACH MODE. Splitting on the level,
            # a row lands here only because price has LEFT the zone since the scan -- which is
            # the common case, not an edge one (measured: the median flagged name spends ~68%
            # of the session's range inside the zone). Calling that "no side" would be wrong
            # twice over: it had a side, and the reason it is here is worth reading.
            _lbl_n = ("⚪ left the level" if _by_level else "⚪ No side")
            tb, tsh, tno = st.tabs([f"{_lbl_l} ({len(_lo_n)})", f"{_lbl_s} ({len(_sh_n)})",
                                    f"{_lbl_n} ({len(_no_n)})"])
            with tb:
                lo = _lo_n
                if lo.empty:
                    # THE EMPTY STATE HAS TO NAME THE SAME TEST THE TAB DOES. Splitting on the
                    # level, "no LONG-side setup" describes a filter that is no longer running:
                    # nothing here consults the structure side. Same mistake as the third tab's
                    # old "No side" label, and it misleads in the direction that costs — it
                    # reads as "the setups dried up" when the true statement is "nothing is
                    # standing on a floor right now".
                    st.caption(
                        "No name is standing at a **support both frames agree on** right now. "
                        "A reading of the tape, not an error — widen the tolerance or "
                        "↻ re-scan." if _by_level else
                        "No LONG-side setup among the matches. That is a reading of the "
                        "tape, not an error — loosen a filter to see more.")
                else:
                    lo = _wt(_dw(lo, _ASOF_LIVE, _hz), _ASOF_LIVE, "LONG")
                    st.dataframe(_fmt(lo)[_cols(lo, long_cols)], use_container_width=True,
                                 hide_index=True, column_config={**LIVE_COLS, **TF_COLS, **DELIV_COLS, **SETUP_COLS, **SR_COLS, **FNO_COLS, **ARB_COLS, **(CONF_ENTRY_COLS if _conf_f else {})})
                    _tally(len(lo), sc["n_scanned"], "names",
                           f"{len(filtered)} matched the filter · {len(bb)} read on {levels_tf}")
            with tsh:
                st.warning("⚠ **Intraday short only — SQUARE OFF BEFORE THE CLOSE.** Overnight "
                           "short is proven -EV (win 20%); intraday direction has no validated "
                           "edge either. Weakness screen, not alpha — trade small, manage by s_stop.")
                if _by_level:
                    # WHAT SELECTED THESE NAMES, SAID OUT LOUD. This tab used to require
                    # `side == "SHORT"` — the MTF structure read, which is direction- and
                    # regime-aware. Splitting on the level replaced that with a single
                    # question: is price under a ceiling both frames mark? That is exactly
                    # what was asked for, and it is also strictly LESS gated than what it
                    # replaced, on the side this board's own evidence is harshest about. The
                    # structure read still travels in `setup` / `sell`, so the fix is to say
                    # where it went rather than to quietly re-impose it.
                    st.caption(
                        "🧲 **The LEVEL alone put these here.** A name is on this tab because "
                        "price is standing under a ceiling both of your frames mark at the "
                        "same price — *not* because its trend, regime or setup reads short. "
                        "The structure side that used to gate this tab now travels in the "
                        "`setup` and `sell` columns, so read them: a name that is **UP on the "
                        "day**, in an **overweight sector**, at a level marked 🔄 (an old "
                        "floor price broke below — never a proven ceiling) is a weak short "
                        "however tight the confluence.")
                    if levels_tf in ("1D", "1W"):
                        # THE FRAME AND THE HOLD PERIOD HAVE TO AGREE. A ceiling read off
                        # DAILY or WEEKLY bars is a multi-week thesis; the rule directly above
                        # says square off before the close. Both are individually right and
                        # they do not compose, so a short taken here is a weeks-long idea
                        # expressed as a one-day trade — which is neither.
                        st.caption(
                            f"⏳ **Frame check:** these levels are read off **{levels_tf}** "
                            "bars, so the thesis is weeks long — but the rule above says "
                            "square off before the close, and that rule is the measured one. "
                            "The two do not compose. Either drop the Lower TF to an intraday "
                            "frame, or read this list as a *map of where the ceiling is*, "
                            "not as a trade list.")
                sh = _sh_n
                if sh.empty:
                    st.caption(
                        "No name is standing at a **resistance both frames agree on** right "
                        "now. A reading of the tape, not an error." if _by_level else
                        "No SHORT-side setup among the matches. A reading of the tape, "
                        "not an error.")
                else:
                    sh = _wt(_dw(sh, _ASOF_LIVE, _hz), _ASOF_LIVE, "SHORT")
                    st.dataframe(_fmt(sh)[_cols(sh, sell_cols_tf)], use_container_width=True,
                                 hide_index=True,
                                 column_config={**LIVE_COLS, **TF_COLS, **DELIV_COLS, **SETUP_COLS, **SR_COLS, **SELL_COLS, **FNO_COLS, **ARB_COLS, **(CONF_ENTRY_COLS if _conf_f else {})})
                    _tally(len(sh), sc["n_scanned"], "names",
                           f"{len(filtered)} matched the filter · {len(bb)} read on {levels_tf}")

            with tno:
                if _by_level:
                    st.caption("These **qualified at the scan and price has since walked off "
                               "the level** — so they are no longer at support or at "
                               "resistance, and their `S/R aligned` cell is blank.")
                    st.info("⏱️ **This is normal, not a fault.** The scan is a snapshot; "
                            "prices keep moving. Measured on this board, the median flagged "
                            "name spends only about **68%** of the session's range inside the "
                            "zone, and **73% of the time a name qualifies it qualifies for a "
                            "single session** — so expect steady traffic into this tab as "
                            "the day runs. ↻ re-scan to re-ask the question at current "
                            "prices.")
                else:
                    st.caption("Setups that take **no direction** — squeezes, traps and "
                               "sideways names. Most of the universe sits here most of the "
                               "time, and that is the honest default: no trade.")
                if _no_n.empty:
                    st.caption("Every match took a side. Unusual for this filter.")
                else:
                    _no = _wt(_dw(_no_n, _ASOF_LIVE, _hz), _ASOF_LIVE)
                    _no_cols = long_cols
                    if sector_view.GATE_COL in _no.columns and \
                            _no[sector_view.GATE_COL].fillna("").astype(str).str.len().gt(0).any():
                        _no = _no.sort_values(sector_view.GATE_COL, ascending=False, kind="mergesort")
                        _no_cols = [long_cols[0], sector_view.GATE_COL, *long_cols[1:]]
                    st.dataframe(_fmt(_no)[_cols(_no, _no_cols)], use_container_width=True,
                                 hide_index=True,
                                 column_config={**LIVE_COLS, **TF_COLS, **DELIV_COLS,
                                                **SETUP_COLS, **SR_COLS, **FNO_COLS, **ARB_COLS,
                                                **(CONF_ENTRY_COLS if _conf_f else {})})
                    _tally(len(_no), sc["n_scanned"], "names",
                           f"{len(filtered)} matched the filter · {len(bb)} read on {levels_tf}")

        _conf_toggle()
        _struct_panel()
        st.caption("Entry/Stop/T1/T2 = ATR risk geometry on your Lower TF, NOT a forecast. "
                   "Structure-first is a research lens; the validated trade is BTST-CARRY.")
        st.stop()

    # ---- live snapshot (5s price-action scan) — Buy / Sell tabs ---------------
    st.caption("Live price-action scan, refreshing every 5s. **BUY** = accumulation "
               "footprint (validated overnight edge; delivery confirms at close). **SELL** "
               "= intraday distribution/weakness (square off same day — overnight short is "
               "proven -EV).")

    @st.fragment(run_every="5s")
    def _live_panel():
        # THE LOCK GUARD HAS TO LIVE HERE TOO. The one at the top of the script only covers
        # page LOAD; this fragment re-runs every 5 seconds and touches the archive on each
        # tick (quotes_board -> last_trading_date). A writer that grabs the DuckDB mid-session
        # therefore blew past that guard and rendered a raw traceback with an "Ask ChatGPT"
        # button — the same failure the top-of-script handler exists to prevent, just later.
        try:
            lb = _live_board()
        except Exception as e:
            st.error(f"⚠ **Archive unavailable right now.** {e}")
            st.caption("This board only READS the archive. The live prices above are "
                       "unaffected — it is the EOD-derived fields (prev close, volume "
                       "baseline, ATR, delivery) that need it. It clears on its own the "
                       "moment the other process lets go; this panel retries every 5s.")
            return
        if not lb["ok"] or lb["board"].empty:
            st.warning("No live quotes right now (market closed / pre-open). Scan "
                       "populates 09:15–15:30.")
            return
        if not lb.get("market_open", True):
            st.warning("⚠ **MARKET CLOSED** (outside Mon–Fri 09:15–15:30 IST). This is the "
                       "**last-session snapshot** — `day%`, `Nifty today`, `character` are "
                       "STALE, and `vol×` is blank (no volume today). Live values build "
                       "during the session. For actionable picks now, use the **BTST tab**.")
        # ARCHIVE-STALENESS GUARD — if our EOD baseline is not the broker's baseline, then
        # prev_close / vol_med20 / atr14 / deliv_trail are from the WRONG session and every
        # signal below is corrupted. This must be impossible to miss.
        _ah = lb.get("archive") or {}
        if _ah.get("stale"):
            st.error(
                f"🛑 **STALE EOD ARCHIVE — DO NOT TRADE THIS BOARD.** "
                f"{_ah['mismatch']}/{_ah['checked']} names ({_ah['pct']}%) disagree with the "
                "broker's previous close. The nightly DCM sync has not run for the last "
                "session, so `prev_close`, `vol×` baseline, `ATR` and `delivTr` are all from "
                "the WRONG day — every signal here is corrupted. Run the DCM EOD sync, then "
                "hit ↻ refresh.")
        bd = price_filter(lb["board"], "ltp")
        # Annotate ONCE on the parent frame so every sub-table (carry / forming / short)
        # inherits the columns. Attaching per-table is how the structure lane ended up with
        # the block in one list and not the other.
        bd = arb.annotate(fno.annotate(bd, _ASOF_LIVE), _ASOF_LIVE)
        counts = bd["action"].value_counts().to_dict()
        scounts = bd["sell"].value_counts().to_dict()
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Regime", "RISK-ON" if lb["risk_on"] else "RISK-OFF")
        _lir = lb.get("idx_ret")          # None when the Nifty quote failed (see the scan caption)
        h2.metric("Nifty today", f"{_lir:+.2f}%" if _lir is not None else "—")
        h3.metric("BUY (carry/forming)",
                  f"{counts.get('BTST-CARRY', 0) + counts.get('FORMING', 0)}")
        h4.metric("SELL (short/weak)",
                  f"{scounts.get('SHORT', 0) + scounts.get('WEAK', 0)}")
        render_tilt_help()

        # F&O block follows the DELIVERY column where there is one (`delivTr` here), and the
        # sector tilt otherwise — the short list carries no delivery read, so the two
        # DCM-sourced context blocks sit together instead.
        buy_cols = ["symbol", "entered", "at", "since%", "time", "sector", "sector tilt", "ltp", "est_close", "day%", "clr", "character", "vol×",
                    "RS%", "rsCum%", "cvwap%", "delivTr"] + fno.COLS + ["carry"] + ["turn₹L", "btst", "book", "wt%", "exp_ON", "band_lo", "band_hi",
                    "entry", "stop", "t1", "t2", "risk%", "atr%", "action"]
        sell_cols = ["symbol", "entered", "at", "since%", "time", "sector", "sector tilt"] + fno.COLS + ["carry"] + ["ltp", "day%", "clr", "character", "vol×",
                     "RS%", "short", "entry", "s_stop", "s_t1", "s_t2", "atr%", "sell"]
        t_buy, t_sell = st.tabs(["🟢 BUY (long — validated overnight edge)",
                                 "🔴 SELL (intraday short — square off same day)"])
        with t_buy:
            carry = bd[bd["action"] == "BTST-CARRY"].sort_values("btst", ascending=False)
            forming = bd[bd["action"] == "FORMING"].sort_values("btst", ascending=False)
            # 🌙 BTST-CARRY — its own prominent box: THIS is the overnight signal at ~15:15
            st.markdown("#### 🌙 BTST-CARRY — hold overnight")
            if carry.empty:
                st.caption("None yet. Names appear here in the **15:10–15:30** window when a "
                           "full footprint holds into the close. **These are the overnight "
                           "picks** — enter LONG near close, exit next morning.")
            else:
                st.success(f"{len(carry)} name(s) ready to carry overnight — act 15:15–15:30, "
                           "exit next 09:15–09:30.")
                carry = _wt(carry, _ASOF_LIVE, "LONG")
                st.dataframe(_fmt(carry)[_cols(carry, buy_cols)], use_container_width=True, hide_index=True,
                             column_config={**LIVE_COLS, **FNO_COLS, **ARB_COLS})
            # ⏳ FORMING — watch list, may flip to CARRY near the close
            st.markdown("#### ⏳ FORMING — building (watch)")
            if forming.empty:
                b = _wt(bd.sort_values("clr", ascending=False).head(10), _ASOF_LIVE, "LONG")
                st.caption("No footprint building yet — top-10 by close-strength meanwhile:")
                st.dataframe(_fmt(b)[_cols(b, buy_cols)], use_container_width=True, hide_index=True,
                             column_config={**LIVE_COLS, **FNO_COLS, **ARB_COLS})
            else:
                st.caption(f"{len(forming)} building — may flip to 🌙 BTST-CARRY near the close.")
                forming = _wt(forming, _ASOF_LIVE, "LONG")
                st.dataframe(_fmt(forming)[_cols(forming, buy_cols)], use_container_width=True, hide_index=True,
                             column_config={**LIVE_COLS, **FNO_COLS, **ARB_COLS})
        with t_sell:
            st.warning("⚠ **Intraday short only — SQUARE OFF BEFORE THE CLOSE.** Holding "
                       "these short OVERNIGHT is proven -EV (net −42bps, win 20% on 8yr — "
                       "weak names bounce overnight). Intraday direction has no validated "
                       "edge either; this is a price-action *weakness* screen, not alpha. "
                       "Trade small, manage by s_stop.")
            s = bd[bd["sell"].isin(["SHORT", "WEAK"])].sort_values("short", ascending=False)
            if s.empty:
                st.caption("No distribution/weakness names live right now.")
            else:
                s = _wt(s, _ASOF_LIVE, "SHORT")
                st.dataframe(_fmt(s)[_cols(s, sell_cols)], use_container_width=True, hide_index=True,
                             column_config={**LIVE_COLS, **SELL_COLS, **FNO_COLS, **ARB_COLS})
        st.caption(f"updated {dt.datetime.now():%H:%M:%S} • hover any header for what+why. "
                   "VWAP · RSI7/14 · tone appear in the table when you pick a 1h/2h/15m "
                   "timeframe above.")
    _live_panel()
    st.stop()
if tf == "🎬 Replay (practice)":
    st.title("🎬 Replay / Practice — the board at any past time")
    with st.expander("❓ What is this — backtest & practice, causally (no lookahead)"):
        st.markdown(
            "Freeze the live board at any **past date + time**. Only data up to that "
            "minute is used — **no lookahead**, so it's honest practice. At **1pm** you see "
            "⏳ FORMING names; move the time to **15:15** to see which became 🌙 **BTST-CARRY**. "
            "This is how you learn the FORMING→CARRY flow before risking money.\n\n"
            "First load of a date is slow (fetches ~250 names' candles); after that, "
            "scrubbing the time is instant. Delivery% is still EOD — replay shows the "
            "price-action state, the BTST tab is the delivery-confirmed truth.")
    tok = live.token_status()
    st.caption(tok["describe"])
    if not tok["usable"]:
        st.error("Fyers token not usable — re-auth in Tradebot (`python fyers_auth.py`).")
        st.stop()
    rc1, rc2, rc3 = st.columns([1, 2, 1])
    rdate = rc1.date_input("Date", value=_last_date().date(), max_value=_last_date().date(),
                           key="replay_date")
    rtime = rc2.select_slider("Time (IST)",
                              options=[f"{h:02d}:{m:02d}" for h in range(9, 16)
                                       for m in (0, 15, 30, 45)
                                       if (h, m) >= (9, 15) and (h, m) <= (15, 30)],
                              value="13:00", key="replay_time")
    rtf = rc3.selectbox("Timeframe", ["15m", "1h", "2h", "4h"], index=0, key="replay_tf",
                        help="Candle timeframe the VWAP/RSI/structure read is computed on. "
                             "15m = native fine bars; 1h/2h/4h resample the causal bars up "
                             "to your cut. Coarse tf = fewer bars early in the day (structure "
                             "may read n/a until enough bars form).")

    @st.cache_data(ttl=3600)
    def _replay(dstr, t, tf_):
        return live.replay_board(dstr, t, tf=tf_)

    with st.spinner(f"Reconstructing the board as of {rdate} {rtime} ({rtf}; first load of a day "
                    "fetches ~250 names)…"):
        rb = _replay(pd.Timestamp(rdate).strftime("%Y-%m-%d"), rtime, rtf)
    if not rb["ok"] or rb["board"].empty:
        st.info("No data for that date/time (not a trading day, or candles unavailable). "
                "Try a recent trading day.")
        st.stop()
    render_price_band()
    bd = price_filter(rb["board"], "ltp")
    near_close = rtime >= "15:10"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("As of", f"{rb['date']} {rtime}")
    m2.metric("Regime", "RISK-ON" if rb["risk_on"] else "RISK-OFF")
    m3.metric("Nifty so far", f"{rb.get('idx_ret') or 0:+.2f}%")
    carry_n = int((bd["action"] == "BTST-CARRY").sum())
    form_n = int((bd["action"] == "FORMING").sum())
    m4.metric("🌙 CARRY / ⏳ FORMING", f"{carry_n} / {form_n}")
    if not near_close:
        st.info(f"It's **{rtime}** — before the 15:10 window, so names show as ⏳ **FORMING** "
                "(building). Move the slider to **15:15** to see which flip to 🌙 BTST-CARRY.")
    render_tilt_help()
    buy_cols = ["symbol", "entered", "at", "since%", "time", "sector", "sector tilt"] + fno.COLS + ["carry"] + ["ltp", "day%", "structure", "clr", "character",
                "vs_vwap%", "rsi7", "rsi14", "tone", "vol×", "RS%", "rsCum%", "cvwap%", "btst", "entry",
                "stop", "t1", "t2", "atr%", "action"]
    sell_cols_r = ["symbol", "entered", "at", "since%", "time", "sector", "sector tilt"] + fno.COLS + ["carry"] + ["ltp", "day%", "structure", "clr", "character",
                   "vs_vwap%", "rsi7", "rsi14", "tone", "vol×", "RS%", "entry",
                   "s_stop", "s_t1", "s_t2", "atr%", "sell"]
    # THE REPLAY AS-OF IS THE DAY BEFORE, NOT THE REPLAYED DAY. A replay reconstructs a
    # decision taken INSIDE session `rdate`, which had not closed at that moment — reading
    # that session's own close would feed its outcome back into the decision. This is the
    # same class of lookahead that retracted two "edges" in this stack, so it is resolved by
    # the module, not by hand.
    # NOTE the fallback is None, NOT rdate. If the prior close cannot be resolved, the honest
    # outcome is NO tilt column ("— tilt unavailable"); falling back to rdate would quietly
    # substitute the one value this whole comment exists to forbid.
    _asof_replay = sector_tilt.last_close_before(pd.Timestamp(rdate))
    # SAME LOOKAHEAD RULE FOR F&O. The bhavcopy for `rdate` publishes AFTER that session's
    # close, so reading it inside a replay of that session is exactly the leak the comment
    # above forbids. Anchor on the prior close; a None as-of yields "—", never rdate.
    bd = arb.annotate(fno.annotate(bd, _asof_replay), _asof_replay)
    rt_long, rt_short = st.tabs(["🟢 LONG (BTST-CARRY / FORMING)", "🔴 SHORT (intraday)"])
    with rt_long:
        long_side = bd[bd["action"].isin(["BTST-CARRY", "FORMING"])]
        if long_side.empty:
            st.caption("None building at this time — top-10 by close-strength so far:")
            long_side = bd.sort_values("clr", ascending=False).head(10)
        long_side = _wt(long_side, _asof_replay, "LONG")
        st.dataframe(_fmt(long_side)[_cols(long_side, buy_cols)], use_container_width=True, hide_index=True,
                     column_config={**LIVE_COLS, **TF_COLS, **FNO_COLS, **ARB_COLS})
        st.caption("Practice: note the FORMING names now, scrub to 15:15, see which held into "
                   "🌙 BTST-CARRY — those were the overnight picks. VWAP/RSI/tone point-in-time.")
    with rt_short:
        st.warning("⚠ **Intraday short only** (square off same day). Overnight short is "
                   "proven -EV; intraday direction is unvalidated. Weakness screen, not alpha.")
        sh = bd[bd["sell"].isin(["SHORT", "WEAK"])].sort_values("sell")
        if sh.empty:
            st.caption("No distribution/weakness names at this time.")
        else:
            sh = _wt(sh, _asof_replay, "SHORT")
            _c = [c for c in sell_cols_r if c in sh.columns]
            st.dataframe(_fmt(sh)[_c], use_container_width=True, hide_index=True,
                         column_config={**LIVE_COLS, **TF_COLS, **SELL_COLS, **FNO_COLS, **ARB_COLS})
    st.stop()
