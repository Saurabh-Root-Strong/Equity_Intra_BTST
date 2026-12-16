"""Multi-timeframe HTF x LTF synthesis — the classical chartist read, ported from the
TradeBoard scout (Tradebot/tradeboard.py :: synthesize) and adapted to cash equity.

THE IDEA (why two timeframes, not one)
--------------------------------------
One frame gives you a label; it cannot tell you whether that label MEANS anything. A 15m
breakout is a completely different animal depending on where it happens inside the 1h box:

  * at the TOP of the higher-TF range  -> the only place a break can resolve the range
  * in the MIDDLE of it                -> statistically a false break; the trap that pays
                                          the people on the other side

So the higher timeframe supplies the BOX (and the trend), the lower timeframe supplies the
TRIGGER, and `loc` (where price sits in the HTF box, 0 = at the low, 1 = at the high) is the
variable that decides which of the two you are actually looking at. That is the whole read.

HORIZON PRESETS
---------------
The LTF/HTF pair is not a preference, it is the HOLD PERIOD. A pair whose HTF bar takes a
week to close cannot inform a trade you exit at 15:20. Each preset nests the trigger frame
inside a confirmation frame roughly 4x coarser -- the classical ratio (fine enough to time,
coarse enough to mean something).

HONESTY -- READ THIS
--------------------
This is CONTEXT, not a signal. Nothing here is a validated edge:
  * intraday MTF alignment was measured in the sister project and produced no edge
    (60m price-action study: impulse +0.9bps = the cost floor; the band-fade "edge" died to
    an honest-fill audit).
  * the one validated thing in this whole stack is the overnight BTST carry, and it comes
    from the delivery/close-strength footprint, NOT from structure.
  * the Daily x Weekly breakout-from-tight-base result (sister project) is the closest thing
    to support here, and it is universe-dependent and bull-concentrated.
The tags rank SETUP QUALITY as a chartist would read it. They do not predict returns. Longer
presets sit on firmer ground than shorter ones purely because the cost floor eats less of a
multi-day move than of a 30-minute one.
"""
from __future__ import annotations

import numpy as np

# LTF = trigger/entry frame, HTF = confirmation frame. hold = intended horizon.
PRESETS: dict[str, dict] = {
    "intraday": {
        "label": "Intraday  ·  15m trigger / 1h confirm",
        "ltf": "15m", "htf": "1h", "hold": "square off same day",
        "note": "Fastest pair here. Also the WEAKEST ground: a same-day move must clear "
                "~22bps of round-trip cost, and the intraday directional hunt in this stack "
                "is closed (no variant beat the cost floor). Read it, do not mechanise it.",
    },
    "btst": {
        "label": "BTST  ·  1h trigger / 4h confirm",
        "ltf": "1h", "htf": "4h", "hold": "buy today, sell NEXT DAY (one night)",
        "note": "Matches the ONE validated edge in this project (overnight carry) in HORIZON "
                "only. The edge itself comes from the delivery + close-strength footprint, "
                "not from these bars -- use structure to size and time, not to select. "
                "WHERE THE MONEY IS: the measured payoff is the OVERNIGHT GAP, i.e. it is "
                "already in your hands at the next open. The following day session added "
                "nothing in testing, and holding a SECOND night (day-2) was dead. So sell "
                "next day -- early in it, not late.",
    },
    "swing": {
        "label": "Swing  ·  4h trigger / 1D confirm",
        "ltf": "4h", "htf": "1D", "hold": "2-10 sessions",
        "note": "Cost is ~1/10th of the move you are hunting, so structure has room to pay. "
                "1D is a CLOSED-bar frame (cannot repaint, but does not see today).",
    },
    "positional": {
        "label": "Positional  ·  1D trigger / 1W confirm",
        "ltf": "1D", "htf": "1W", "hold": "weeks",
        "note": "The nearest neighbour to the one measured multi-TF result in this stack: "
                "Daily x Weekly breakout-from-a-tight-base (+1.86%/10d, t=3.2, sister "
                "project) -- which INVERTS when the weekly is down, so the weekly gate is "
                "the whole trade. Both bars are closed-bar: no repaint.",
    },
}
PRESET_ORDER = ["intraday", "btst", "swing", "positional"]

# THE ONE FRAME ABOVE THE PAIR -- the Upper-TF S/R frame. Walks the 4x confirmation ladder
# (1h -> 4h -> 1D -> 1W -> 1M); the 2h "tweener" is skipped because no preset confirms on it.
# Intraday (HTF 1h) -> 4h, BTST (4h) -> 1D, Swing (1D) -> 1W, Positional (1W) -> 1M.
_TF_ORD = ("15m", "1h", "2h", "4h", "1D", "1W", "1M")
_LADDER = ("1h", "4h", "1D", "1W", "1M")


def one_frame_up(htf: str) -> str | None:
    hi = _TF_ORD.index(htf) if htf in _TF_ORD else -1
    return next((f for f in _LADDER if _TF_ORD.index(f) > hi), None)

# ── HOW PROVISIONAL IS THE READ? (measured, not asserted) ────────────────────────────
# The trigger bar is still PRINTING, so its label can change until it closes. Measured by
# replaying a full session on 49 names: at every 15-minute checkpoint both frames were
# rebuilt from candles TRUNCATED to that instant -- exactly what a scan fired at that moment
# would have seen -- and the tag re-derived.
#
#   preset      distinct tags per name per session    midday tag != closing tag   settles at
#   Intraday    3-5 for 44 of 49 names                57%                         92% of session
#   BTST        2-3 for 40 of 49 names                53%                         79% of session
#   Swing       1 (the daily trigger bar cannot repaint intraday -- the archive has no
#   Positional   bar for today at all, so these two frames are FIXED all session)
#
# Read the Intraday row again: the label does not settle until the session is 92% over,
# which is when it stops being actionable. That is a structural reason the intraday hunt
# keeps dying at the cost floor, arrived at from a completely different direction than the
# cost studies -- you cannot act on a read that will change 3-5 times before the close, and
# every change is another 22bps round trip. It also means the 15-minute auto-rescan is
# largely re-reading an unfinished bar rather than resolving new information.
#
# The law: the faster the trigger frame, the more PROVISIONAL the tag. Slower presets are
# steadier not because they are smarter but because their bar has already closed.
REPAINT = {
    "intraday":   {"tags_per_session": "3-5", "midday_differs": 57, "settles_pct": 92},
    "btst":       {"tags_per_session": "2-3", "midday_differs": 53, "settles_pct": 79},
    "swing":      {"tags_per_session": "1", "midday_differs": 0, "settles_pct": 0},
    "positional": {"tags_per_session": "1", "midday_differs": 0, "settles_pct": 0},
}

_TREND_UP_S = {"BREAKOUT_UP", "TREND_UP"}
_TREND_DN_S = {"BREAKOUT_DOWN", "TREND_DOWN"}
_RANGE_S = {"CONSOLIDATION", "RANGE"}

G, R, A, B, N = "#22c55e", "#f87171", "#fbbf24", "#40c4ff", "#94a3b8"

# Setup-quality rank (best chartist context -> worst). Sorting the board by this puts the
# textbook setups on top and the traps at the bottom. It ranks CONTEXT, not expected return.
TAG_RANK = {
    "BREAK & RETEST": 0,               # HTF broke its box >=2.5%, price back at the broken level
    "WITH-TREND CONTINUATION": 0,      # HTF trend + a REAL retracement coil = the textbook setup
    "RANGE-TOP BREAK": 1,              # resolution watch, at the only location it can be real
    "RANGE-FLOOR BREAK": 1,
    "PULLBACK vs HTF": 2,              # dip zone with the HTF trend
    "COIL AT THE EXTREME": 3,          # coiling at the far end of the box -- nothing retraced
    "EXTENDED (aligned)": 4,           # aligned but late -- chase risk
    "DRIFT-IN-RANGE": 5,               # wait
    "NESTED SQUEEZE": 6,               # wait, direction unknown, but energy IS building
    "RANGE-BOUND (no setup)": 7,       # nothing happening at all
    "FALSE-BREAK TRAP": 8,             # avoid
    "HTF warming": 9, "LTF warming": 9, "n/a": 10,
}

TAG_ICON = {
    "WITH-TREND CONTINUATION": "🎯", "RANGE-TOP BREAK": "🚀", "RANGE-FLOOR BREAK": "🔻",
    "PULLBACK vs HTF": "↩️", "EXTENDED (aligned)": "⚠️", "DRIFT-IN-RANGE": "〰️",
    "COIL AT THE EXTREME": "🧱", "BREAK & RETEST": "🔁",
    "NESTED SQUEEZE": "🌀", "FALSE-BREAK TRAP": "🪤", "RANGE-BOUND (no setup)": "😴",
    "HTF warming": "⏳", "LTF warming": "⏳", "n/a": "—",
}


def synthesize(htf: dict, ltf: dict, spot: float) -> dict:
    """HTF x LTF structure confluence read. Returns {tag, read, color, loc}.

    `htf`/`ltf` are indicators.struct_full() payloads (need: struct, hi, lo, n).
    `loc` = where spot sits in the HTF box: 0.0 at the low, 1.0 at the high. It is the
    decisive variable whenever the HTF is a range -- see the module docstring."""
    hs = (htf or {}).get("struct", "n/a")
    ls = (ltf or {}).get("struct", "n/a")
    if hs == "n/a" or (htf or {}).get("n", 0) < 6:
        return {"tag": "HTF warming", "color": N, "loc": None, "dir": "NONE",
                "read": "higher timeframe has too few closed bars — no multi-TF read yet."}
    if ls == "n/a":
        return {"tag": "LTF warming", "color": N, "loc": None, "dir": "NONE",
                "read": "lower timeframe has too few closed bars — no trigger frame."}

    hi, lo = htf.get("hi"), htf.get("lo")
    loc = None
    if hi and lo and hi > lo and spot:
        loc = max(0.0, min(1.0, (float(spot) - float(lo)) / (float(hi) - float(lo))))
    near_hi = loc is not None and loc >= 0.72
    near_lo = loc is not None and loc <= 0.28

    # ── HTF is a RANGE / CONSOLIDATION — location decides everything ──────────────
    if hs in _RANGE_S:
        if ls in _RANGE_S:
            # A squeeze requires an actual volatility CONTRACTION on at least one frame.
            # Lumping plain RANGE (oscillating, not tightening) in with CONSOLIDATION would
            # stamp "NESTED SQUEEZE" on every quietly sideways name — measured at 85 of 140 on
            # a live board, which makes the tag meaningless. Sideways is not coiled.
            if "CONSOLIDATION" not in (hs, ls):
                return {"tag": "RANGE-BOUND (no setup)", "color": N, "loc": loc, "dir": "NONE",
                        "read": "GOING NOWHERE. Both timeframes are just drifting sideways — no "
                                "trend, no breakout, and not even tightening up. This is what "
                                "most stocks do most of the time. Nothing to trade here."}
            both = hs == ls == "CONSOLIDATION"
            return {"tag": "NESTED SQUEEZE", "color": A, "loc": loc, "dir": "NONE",
                    "read": ("volatility CONTRACTING on both timeframes — the tightest version "
                             "of this setup. " if both else
                             "volatility CONTRACTING on one timeframe while the other stays "
                             "range-bound — a coil building inside a bigger box. ")
                            + "A big move is building, but NOBODY KNOWS WHICH WAY. Do not "
                              "guess. Mark the high and the low of the bigger range, wait, and "
                              "trade whichever side actually breaks."}
        if ls == "BREAKOUT_UP":
            if near_hi:
                return {"tag": "RANGE-TOP BREAK", "color": G, "loc": loc, "dir": "UP",
                        "read": "A REAL BREAKOUT. Price broke UP right at the ceiling of the "
                                "bigger range — the only place a breakout can mean anything. It "
                                "now has to HOLD above that line, ideally on strong volume, or "
                                "it snaps back in and becomes a trap."}
            return {"tag": "FALSE-BREAK TRAP", "color": R, "loc": loc, "dir": "NONE",
                    "read": "FAKE BREAKOUT. It popped up in the MIDDLE of the range, not at "
                            "the top — so there was nothing to break. These usually fall back "
                            "in. Do not chase it. The range HIGH is the only line that counts."}
        if ls == "BREAKOUT_DOWN":
            if near_lo:
                return {"tag": "RANGE-FLOOR BREAK", "color": R, "loc": loc, "dir": "DOWN",
                        "read": "A REAL BREAKDOWN. Price broke DOWN right at the floor of the "
                                "bigger range — the only place a breakdown counts. It has to "
                                "STAY below, or it snaps back up into the range."}
            return {"tag": "FALSE-BREAK TRAP", "color": R, "loc": loc, "dir": "NONE",
                    "read": "FAKE BREAKDOWN. It dropped in the MIDDLE of the range, not at "
                            "the floor — nothing was broken. These usually snap back. Do not "
                            "chase it. The range LOW is the only line that counts."}
        return {"tag": "DRIFT-IN-RANGE", "color": N, "loc": loc, "dir": "NONE",
                "read": "DRIFTING IN THE MIDDLE. Price is wandering inside the bigger "
                        "range, nowhere near either edge. It is noise until it reaches the top "
                        "or the bottom. Those two lines are the only ones that matter."}

    # ── HTF is TRENDING / BROKEN OUT ─────────────────────────────────────────────
    htf_up = hs in _TREND_UP_S
    d = "UP" if htf_up else "DOWN"
    if ls in _RANGE_S:
        # A PULLBACK IS A MOVE AGAINST THE TREND. THIS BRANCH USED TO ASSUME ONE HAPPENED.
        # The tag fired on two LABELS alone -- HTF trending, LTF ranging -- and called the
        # result "a pullback loading for CONTINUATION" without ever checking WHERE in the box
        # the coil sat. In a downtrend a pullback is a RALLY, so a genuine continuation short
        # needs price back UP inside the box. What the board actually served was the opposite:
        # every short continuation on a live BTST board sat at loc 0.04-0.20, i.e. price
        # pinned to the FLOOR. That is not a pullback, it is a base forming.
        #
        # Measured, weekly x daily, 24,813 cases (the trade's P&L, so sign-corrected):
        #     SHORT, loc 0.0-0.2 (floor)   n=19,679   -0.54%   t=-7.47   <- 79% of them
        #     SHORT, loc 0.2-0.4           n= 4,931   +0.20%   t= 1.30
        #     SHORT, loc >0.4              too rare to rate
        # The floor bucket IS the short-side inversion. It is not that the tag is backwards;
        # one geometry inside it is backwards and that geometry is four-fifths of the sample.
        # The textbook version barely exists -- once a downtrend rallies far enough to be a
        # real retracement, the LTF stops reading as a range.
        #
        # The long side confirms it is about LOCATION, not direction (n=50,538):
        #     LONG, loc 0.4-0.6 (real dip) n=   660   +0.87%   t=1.92
        #     LONG, loc 0.6-0.8            n=14,277   +0.44%   t=4.59
        #     LONG, loc 0.8-1.0 (ceiling)  n=35,565   +0.14%   t=2.18
        # Monotone: the deeper the pullback, the better the long. Textbook, and the mirror of
        # it is what the short side should have looked like.
        #
        # Split on the module's EXISTING 0.28/0.72 thresholds -- no new fitted parameter.
        at_extreme = (near_lo if not htf_up else near_hi)
        if at_extreme:
            return {"tag": "COIL AT THE EXTREME", "color": A, "loc": loc,
                    "dir": "UP" if htf_up else "DOWN",
                    "read": (f"LOOKS LIKE A CONTINUATION SETUP, BUT IS NOT. The trend is "
                             f"{d} and price is pausing — but it is pausing at the "
                             f"{'BOTTOM' if not htf_up else 'TOP'} of the range, not back "
                             f"inside it. Nothing pulled back, so there is no dip to buy or "
                             f"rally to sell. "
                             + ("A falling stock that goes quiet ON ITS LOWS is usually "
                                "BUILDING A BASE, not about to fall further. Shorting it means "
                                "selling the low — measured the worst thing on this board."
                                if not htf_up else
                                "A rising stock going quiet at its HIGHS is a flag. Still "
                                "slightly positive, but the WEAKEST place to buy — waiting for a "
                                "real dip has paid about 6x more."))}
        return {"tag": "WITH-TREND CONTINUATION", "color": G if htf_up else R, "loc": loc,
                "dir": "UP" if htf_up else "DOWN",
                "read": f"THE TEXTBOOK ONE. Trend is {d}, price pulled back into the "
                        f"range, and is now going quiet — resting before it likely continues. "
                        f"This is the pullback the other coil tag only pretends to be. Your "
                        f"trigger is the smaller timeframe breaking {d}. If it breaks the OTHER "
                        f"way, the idea is dead — get out."}
    ltf_up = ls in _TREND_UP_S
    if ltf_up == htf_up:
        return {"tag": "EXTENDED (aligned)", "color": A, "loc": loc, "dir": "UP" if htf_up else "DOWN",
                "read": f"YOU ARE LATE. Both timeframes are already moving {d} together. "
                        f"Getting in now is chasing a move that has run. Wait for it to pause "
                        f"and pull back, then take the resumption."}
    return {"tag": "PULLBACK vs HTF", "color": A, "loc": loc, "dir": "UP" if htf_up else "DOWN",
            "read": f"LTF {'DOWN' if htf_up else 'UP'} against an HTF {d} — a dip/rally zone "
                    f"WITH the higher-TF trend IF that structure holds; an early REVERSAL "
                    f"warning if the HTF level breaks. Watch the HTF pivot, not the LTF bar."}


# Setups that argue for a SIDE at all. Everything else is wait/avoid.
#
# DIRECTION IS NOT IN THE TAG. "WITH-TREND CONTINUATION" is the textbook setup in EITHER
# direction — a downtrend coiling for continuation is a SHORT, and the tag reads identically.
# Splitting long/short on the tag alone therefore served bearish continuations as long
# candidates (and pullbacks in a downtrend as dip-buys, which is precisely the trade that
# catches a falling knife). Split on `dir`, which synthesize() now returns explicitly.
#
# COIL AT THE EXTREME TAKES NO SIDE (14 Dec 2026). It keeps its tag and arrow (the trend it
# sits in) but lands on the No side tab. It is a PAUSE at the edge of the box, not an entry,
# and serving it as LONG/SHORT sent a trader into MAHABANK (COIL ↑, -3.5% on the day) and
# TATASTEEL (COIL ↓, pinned on a 4h/1D double floor at ~159) — both "setups" were price
# resting ON the level the side bets against. The board's own measurement already said so
# (SHORT_EVIDENCE / LONG_EVIDENCE below, faithful synthesize() replay, next-open entry):
#   ↓ as a short, excess vs shorting any name:  intraday -9.1 · overnight -1.9 · 5d -37.2
#     · 20d -70.8 — WORSE than a random short at EVERY hold (it bounces: a base forming).
#   ↑ as a long, excess vs buying any name:     intraday -3.8 · overnight +5.2 (3 of 9 years)
#     · 5d +7.4 · 20d +57.9 — weakest long tag at every hold, beaten by a real dip
#     (WITH-TREND CONTINUATION) by ~6x at 5d. Only the 20d figure is material, and there
#     CONTINUATION (+93.2) is the better entry into the same trend.
# Wait for it to RESOLVE: a pullback into the box re-tags it WITH-TREND CONTINUATION, a
# break of the higher-frame edge re-tags it as a break. Either way it re-enters a side tab.
DIRECTIONAL_TAGS = {"WITH-TREND CONTINUATION", "RANGE-TOP BREAK", "RANGE-FLOOR BREAK",
                    "PULLBACK vs HTF", "EXTENDED (aligned)", "BREAK & RETEST"}
AVOID_TAGS = {"FALSE-BREAK TRAP"}
WAIT_TAGS = {"NESTED SQUEEZE", "DRIFT-IN-RANGE", "RANGE-BOUND (no setup)",
             "COIL AT THE EXTREME"}


# ── THE EDGE ZONE: A MULTI-DAY SIDE MUST NOT SIT ON THE HIGHER FRAME'S OWN EDGE ──────
# User, 14 Dec 2026 (APOLLOTYRE): "RANGE-TOP BREAK" at 461 with the 1W ceiling at 464.5 —
# rejected there on 29 Jun, 6 Jul and 25 Aug. near_hi only asks for the top 28% of the box, so
# a "break" never had to clear the ceiling; a chartist's break clears it by 3-4%.
# Measured, faithful 1D x 1W synthesize() replay, 2018-2026, current F&O universe, entry next
# open, excess bps vs the same-date universe, P&L-signed. Zone = close vs the 1W box edge in
# the trade's direction (+ = cleared):
#   LONG, all tags       n       5d           20d        5d yrs+
#     >5% under the high 10,091  +40.8 t3.0   +133.6 t7.1   8/9
#     3-5% under          3,369  +36.8 t3.9   +113.6 t4.2   8/9
#     3% under..3% over  16,386   -5.7 t-3.5   +23.3        3/9   <- THE ZONE (held back)
#       (worst slice: cleared 1-2%, -19.3 t-1.9, 2/9 — the marginal break is a trap)
#     cleared >3%         5,872  +17.0        +109.5 t5.0   6/9   <- a REAL break
#     everything outside the zone: +32.8 t4.2, +122.8 t8.1, 9 of 9 years
#   RANGE-TOP BREAK cleared 0-3%: -22.7 next session (t-3.0), -36.9 5d, -70.3 20d, 1/9 years.
#   SHORT, all tags (positive = the short paid)
#     within 3% above the floor or anywhere below it   9,305  -35.4 t-3.4  -66.9 t-3.5  1/9
#     further up inside the box                        7,015   +3.8        +21.0        5/9
#     (a big breakdown, >3% through the floor: -68.6 5d, 0 of 9 years — it BOUNCES)
# The cut sits at 3% both ways because the bins say so: 3-5% under the high is as good as
# deep inside (+36.8, 8/9) while 2-3% under is already dead (-7.6, 3/9); and 3% is the
# trader's own "a break clears the level by 3-4%".
# OVERNIGHT IS THE EXCEPTION, so the gate is for MULTI-DAY holds only: close -> next open,
# RANGE-TOP BREAK earns +9.5..+18.3 bps (t 2.4-5.6) in EVERY zone — the BTST carry is paid
# before the ceiling matters. BTST and Intraday presets are untouched.
#
# AUDIT (same day) — what survived and what did not:
#   * Robust on 1D x 1W: Newey-West t (lag = horizon) zone -2.6 vs kept +3.1; FIRST APPEARANCE
#     only (a name re-counted every day it sits there removed) zone -9.7 t-2.7 vs kept +12.2
#     t2.1; both halves (2018-21, 2022-26) and every box-width tercile keep the sign; and it
#     holds inside the 2024-07..2026-11 window alone (zone +8.6 vs kept +40.7, t2.2).
#   * Does NOT transfer to SWING (4h x 1D). Faithful replay on the 2-year 15m download
#     (210 names, 2024-07..2026-11, 6,726 longs): vs the 1D box 71% of longs sit in the zone
#     (median 20-day box is only 13.5% wide) and zone +10.3 vs kept +16.2 (t ~ +-1); vs the 1W
#     box zone +15.8 vs kept +9.1. Same window where Positional shows the effect, so it is
#     the pair, not the period. Swing therefore gets the 1W-ceiling NOTE on the row and keeps
#     its side — gating it would hide ~half the list on no evidence.
#   * The short gate is weaker than the long one: first-appearance only it fades to
#     -7.3 vs +2.0 (t<1.3). Kept on Positional (all-rows -35.4 t-2.2, 1/9 years; same sign
#     in both halves) — the short list is an avoid-list there anyway.
#   * Reference box = PRIOR bars only (live.mtf_structure ebox_*): never today's daily bar or
#     this week's weekly bar, which after the evening archive sync would make today's breakout
#     its own ceiling.
EDGE_ZONE_LONG = (-3.0, 3.0)        # % vs the 1W box HIGH: under-by-3% .. cleared-by-3%
EDGE_ZONE_SHORT_FROM = -3.0         # % vs the 1W box LOW: within 3% above it, or anywhere below
EDGE_ZONE_HTF = {"1W"}              # GATES the side: Positional (1D x 1W)
EDGE_NOTE_HTF = {"1D"}              # NOTE only, vs the 1W box one frame up: Swing (4h x 1D)
EDGE_REF_TF = "1W"                  # the box the zone is measured against, for both


def edge_zone(direction: str, spot, hi, lo) -> str | None:
    """Why a multi-day side is blocked by the higher frame's own edge, or None.
    'clr' = % past the edge in the trade's direction (+ = cleared, - = still inside)."""
    try:
        spot, hi, lo = float(spot), float(hi), float(lo)
    except (TypeError, ValueError):
        return None
    if not (spot > 0 and hi > 0 and lo > 0):
        return None
    if direction == "UP":
        clr = (spot / hi - 1) * 100
        if EDGE_ZONE_LONG[0] < clr <= 0:
            return f"🧱 under the ceiling {hi:,.2f} ({clr:+.1f}%) — wait for a >3% clear"
        if 0 < clr <= EDGE_ZONE_LONG[1]:
            return f"🧱 marginal break of {hi:,.2f} ({clr:+.1f}%) — <3% clears fail; wait"
    elif direction == "DOWN":
        clr = (1 - spot / lo) * 100
        if clr > EDGE_ZONE_SHORT_FROM:
            return (f"🧱 on/under the floor {lo:,.2f} ({clr:+.1f}% past) — multi-day shorts "
                    f"here bounce")
    return None


def edge_note(direction: str, spot, hi, lo) -> str:
    """The SWING wording for the same geometry: a fact about the weekly level, no verdict.
    On 4h x 1D the zone measured null, so the note must not say "fails" or "wait"."""
    try:
        spot, hi, lo = float(spot), float(hi), float(lo)
    except (TypeError, ValueError):
        return ""
    if direction == "UP" and hi > 0:
        return (f"🧱 1W high {hi:,.2f} ({(spot / hi - 1) * 100:+.1f}%) — weekly ceiling in "
                f"view; a trap on Positional, not measured to matter on Swing")
    if direction == "DOWN" and lo > 0:
        return (f"🧱 1W low {lo:,.2f} ({(1 - spot / lo) * 100:+.1f}% past) — weekly floor in "
                f"view; shorts bounce there on Positional, not measured on Swing")
    return ""


# ── BREAK & RETEST: A SIDE NEEDS THE HIGHER FRAME TO HAVE ACTUALLY BROKEN ITS BOX ─────
# User, 15 Dec 2026 (IIFL on SHORT, Swing 4h x 1D): "the higher frame must BREAK OUT by at
# least 2.5% — down for a short, up for a long — and then the lower frame pulls back to the
# broken level; only then take it". IIFL was served SHORT as EXTENDED (both frames falling)
# while sitting 2.4% above the 1W floor at 512.7 with no floor broken at all — a short taken
# INTO support. The trend labels never asked whether anything was broken.
# The rule, on CLOSED higher-frame bars only (a break is not one until its bar closes):
#   break   = an HTF close >= BRK_CLEAR_PCT beyond the prior BRK_LOOKBACK-bar ceiling (floor),
#             within the last BRK_RECENT HTF bars, the most recent such bar
#   alive   = no closed HTF bar since has closed back inside by > BRK_FAIL_PCT
#   retest  = price now within -BRK_FAIL_PCT .. +BRK_CLEAR_PCT of the broken level
# Measured (scratchpad bnr_study, excess vs the same-date universe, first-episode in brackets):
#   SWING 4h x 1D, 5d (15m download 2024-08..2026-11, 209 names):
#     LONG  break-and-retest >=2.5%   n=1,451 (401 ep)  +40.4 t3.9 [+53.8]  3/3 yrs, halves +25/+27
#           the board's own LONG rows              n=6,267          +14.0       [-7.4]
#           same break, price RUNNING >2.5% past it                +2.7        (chasing pays nothing)
#     SHORT break-and-retest >=2.5%                                -15.8  — no short works on Swing;
#           the board's own SHORT rows                             -12.1    the rule removes shorts
#                                                                           taken INTO support
#   POSITIONAL 1D x 1W, 20d (daily archive 2018-26):
#     SHORT break-and-retest >=2.5%   n=7,729 (1,832 ep) +26.1 t3.1 [+31.9]  7/9 yrs
#           the board's own SHORT rows                   -30.4             3/9 yrs  <- reversed
#           breakdown RUNNING >2.5% past the floor       -30.7  (it bounces — the old edge gate)
#     LONG — COUNTED PER ENTRY, NOT PER DAY. Counting every day a name sits on the tab
#     (all-rows) said the board's longs won (+77 vs +31): a months-long trend is re-counted
#     every day it stays EXTENDED. Counted once per NEW appearance (absent >10 days before),
#     which is what a trader acting on the tab actually takes, it reverses:
#           the board's own LONG rows            6,808 ep  +12.0  NW t-0.4  5/9 yrs  <- null
#             ...those with NO 1W break alive    5,822 ep   -0.6            5/9
#           break-and-retest >=2.5%              2,669 ep  +76.2 (5d +28.5) 7/9, halves +73/+78
#           break >=4% + retest                  1,717 ep +125.1 NW t2.4   7/9
#           breakout RUNNING >2.5% past it       2,784 ep  +28.7            (chasing, weaker)
#       -> Positional LONG is ruled too (user, 15 Dec: "for long tab as well").
#   FAST PAIRS, per entry (15m download 2024-07..2026-11, production htf_breaks/break_retest):
#     INTRADAY 15m x 1h, rest of day:  board LONG +1.9 · rule +3.4 (t1.7) · board SHORT -2.0 ·
#       rule SHORT +3.4. Equal-or-better both ways and NOTHING beats the 22bps cost either way
#       -> ruled, so the list follows the chart logic at no measured price.
#     BTST 1h x 4h, overnight:  board LONG +5.0 (t2.8, 3/3) · rule +2.5 (t-0.2) · a 4h break
#       still RUNNING +10.5 (t3.0). Overnight pays strength that is still going, not the
#       pullback. Excess per entry: board LONG +5.6 (t2.6) · rule UP +3.3 (t0.0) · board
#       SHORT +2.7 (t0.2) · rule DOWN -0.9 (t0.4) — all a few bps, all below cost.
#     -> RULED ANYWAY (user, 15 Dec, JUBLFOOD): the board served JUBLFOOD LONG as RANGE-TOP
#       BREAK at 429 while the 4h ceiling 434 (1 Dec high) was still UNBROKEN — a long INTO
#       resistance. The user trades the chart logic; the measured cost of following it
#       overnight is ~2 bps on longs, inside the noise. The board's BTST edge lives in the
#       delivery/footprint lane, not in these structure tags.
BRK_CLEAR_PCT = 2.5
BRK_RECENT = 10
BRK_FAIL_PCT = 1.0
BRK_LOOKBACK = 20
BRK_RULE = {"1D": {"UP", "DOWN"},       # Swing: the side IS the break-and-retest read
            "1W": {"UP", "DOWN"},       # Positional: both (per-entry measurement, above)
            "4h": {"UP", "DOWN"},       # BTST: both (user's rule; ~neutral overnight, above)
            "1h": {"UP", "DOWN"}}       # Intraday: both (neutral-to-better, above)
BRK_TAG = "BREAK & RETEST"
# Tags that keep their LONG/SHORT side BESIDE the break-and-retest rule (user, 16 Dec 2026:
# "Range floor break and range top break and pull back vs HTF is also work nicely"). A row
# with one of these keeps its tag-based side; the rule's read (no HTF break yet / break
# running, with the level) still rides on the row's note so an unbroken ceiling is visible.
# Measured, per entry vs the same-date universe (LONG_EVIDENCE / SHORT_EVIDENCE):
#   RANGE-TOP BREAK  long:  overnight +25.5 (9 of 9 yrs, best BTST long) · intraday -12.4 ·
#                          5d -7.3 · 20d +24.4; Positional still gated by edge_zone.
#   RANGE-FLOOR BREAK short: intraday -41.3 (bounces) · overnight +13.4 · 5d +14.0 · 20d +89.6
#                          excess, but every multi-day short loses in absolute terms.
#   PULLBACK vs HTF: 20d side excess LONG +1.01% · SHORT +0.50% (= the short LOST).
# Each row's verdict column carries its horizon's number, so the trader sees the price.
BRK_KEEP_TAGS = {"RANGE-TOP BREAK", "RANGE-FLOOR BREAK", "PULLBACK vs HTF"}


def htf_breaks(high, low, close) -> dict:
    """Most recent up / down break on CLOSED higher-frame bars, plus the current box.
    Pass closed bars only — a forming bar is not a break yet."""
    h = np.asarray(high, float); l = np.asarray(low, float); c = np.asarray(close, float)
    n = len(c)
    out = {"n": n}
    if n < BRK_LOOKBACK + 1:
        return out
    out["ceil"] = float(np.nanmax(h[-BRK_LOOKBACK:])); out["floor"] = float(np.nanmin(l[-BRK_LOOKBACK:]))
    for side in ("up", "dn"):
        best = None
        for j in range(max(BRK_LOOKBACK, n - BRK_RECENT), n):
            if side == "up":
                lvl = float(np.nanmax(h[j - BRK_LOOKBACK:j])); clr = (c[j] / lvl - 1) * 100
            else:
                lvl = float(np.nanmin(l[j - BRK_LOOKBACK:j])); clr = (1 - c[j] / lvl) * 100
            if clr >= BRK_CLEAR_PCT:
                best = (j, lvl, clr)
        if best is None:
            continue
        j, lvl, clr = best
        after = c[j + 1:]
        failed = bool(len(after)) and bool(
            (after < lvl * (1 - BRK_FAIL_PCT / 100)).any() if side == "up"
            else (after > lvl * (1 + BRK_FAIL_PCT / 100)).any())
        out[side] = {"lvl": lvl, "clr": round(float(clr), 2), "age": int(n - j), "failed": failed}
    return out


def break_retest(brk, spot, tf: str = "") -> tuple[str | None, str]:
    """(direction the break-and-retest rule allows — "UP"/"DOWN"/None, plain reason)."""
    try:
        spot = float(spot)
    except (TypeError, ValueError):
        return None, ""
    if not isinstance(brk, dict) or not spot or brk.get("n", 0) < BRK_LOOKBACK + 1:
        return None, ""
    live_ = []
    notes = []
    for side, d in (("up", "UP"), ("dn", "DOWN")):
        b = brk.get(side)
        if not b:
            continue
        lvl = b["lvl"]
        dist = (spot / lvl - 1) * 100 if side == "up" else (1 - spot / lvl) * 100
        word = "ceiling" if side == "up" else "floor"
        if b["failed"]:
            notes.append(f"{tf} broke the {word} {lvl:,.2f} by {b['clr']:.1f}% but closed back "
                         f"inside — failed break")
        elif dist < -BRK_FAIL_PCT:
            notes.append(f"{tf} {word} {lvl:,.2f} broken {b['clr']:.1f}%, price now back inside "
                         f"({dist:+.1f}%) — not a retest")
        elif dist > BRK_CLEAR_PCT:
            notes.append(f"{tf} broke the {word} {lvl:,.2f} by {b['clr']:.1f}% · now "
                         f"{dist:+.1f}% past it — running; wait for a pullback to within "
                         f"{BRK_CLEAR_PCT:g}%")
        else:
            live_.append((b["age"], d, f"🔁 {tf} broke the {word} {lvl:,.2f} by {b['clr']:.1f}% "
                                       f"({b['age']} bar{'s' if b['age'] != 1 else ''} ago) · "
                                       f"retest: price {dist:+.1f}% from it"))
    if live_:
        live_.sort()
        if len(live_) == 2 and live_[0][0] == live_[1][0]:
            return None, "both sides broke on the same bar — no read"
        return live_[0][1], live_[0][2]
    if notes:
        return None, notes[0]
    ce, fl = brk.get("ceil"), brk.get("floor")
    if ce and fl:
        return None, (f"no {tf} break ≥{BRK_CLEAR_PCT:g}% — box {fl:,.2f}–{ce:,.2f} "
                      f"(price {(spot / fl - 1) * 100:+.1f}% above the floor, "
                      f"{(spot / ce - 1) * 100:+.1f}% vs the ceiling)")
    return None, ""


def side_of(tag: str, direction: str) -> str:
    """LONG / SHORT / — for one row. A setup only takes a side when it is BOTH directional
    and pointing somewhere; traps and squeezes take none."""
    if tag in AVOID_TAGS or tag not in DIRECTIONAL_TAGS:
        return "—"
    return {"UP": "LONG", "DOWN": "SHORT"}.get(direction, "—")


# ── WHAT A SHORT ACTUALLY EARNS, BY HOLD LENGTH ──────────────────────────────────────
# Measured on this universe's own archive: 495,607 daily observations, 2018-2026, corporate
# actions back-adjusted, structure labelled causally with the same 20-bar rules the board
# uses. Population = every bar labelled TREND_DOWN or BREAKDOWN on the daily frame
# (n=43,042) -- i.e. exactly the "stock is in a downtrend on a 1D basis" case.
#
# Decomposition of the next day, from the SHORT's point of view (bps):
#
#     overnight GAP      +10.8     <- the short PAYS this, every night
#     intraday move       -4.4     <- the down move happens HERE, in the session
#     -----------------------
#     close-to-close      +5.1
#
# So the downtrend is real, but it is an INTRADAY phenomenon. Overnight, equities carry a
# structural upward drift that shows up in EVERY structure bucket -- +13.0bps even in
# TREND_DOWN, +1.9bps even after a BREAKDOWN -- and only 32.5% of nights gap down at all.
# The same overnight gap that IS the validated long edge in this project is, for a short,
# a nightly toll plus an unbounded tail: the worst 1% of gaps runs +438bps against you and
# 4.8% of nights gap more than 2% against you.
#
# Net short P&L before the ~22bps round-trip cost, by hold:
SHORT_EDGE_BPS = {"intraday": +4.4, "btst": -5.1, "swing": -13.6, "positional": -13.6}
# It decays MONOTONICALLY with hold length -- the exact opposite of the long side, where a
# longer horizon helps because the cost floor is amortised over a bigger move. Even the best
# case (+4.4bps, intraday) sits well under the 22bps cost floor, so no short here is
# tradeable; the difference is between "not tradeable" and "structurally paying to hold".


# ── DOES THE BOARD'S OWN SIDE LOGIC ACTUALLY SEPARATE WINNERS FROM LOSERS? ───────────
# Ran the REAL pipeline over history rather than trusting it: daily structure -> weekly
# structure (last COMPLETE week only) -> synthesize() -> side_of(), causally, on the
# corporate-action-adjusted archive. 468,661 observations, 2018-2026. This reconstructs the
# POSITIONAL preset exactly (1D trigger / 1W confirm); the intraday-frame presets cannot be
# validated this way because the broker only serves ~60 days of intraday history.
#
# Forward 20-day return, as EXCESS over the same-period universe baseline (+1.74%):
#
#     side        n         excess
#     LONG    81,129        +0.93%
#     SHORT   34,343        +0.57%     <- shorts OUTPERFORM. The side is INVERTED.
#     none   353,189        -0.27%
#
# Two things are true at once. The setup logic DOES find movers -- both sides beat the
# do-nothing bucket, so the tags are not noise. But the DIRECTION assignment is right on the
# long side and backwards on the short side. Per tag, on the short side:
#
#     EXTENDED (aligned) DOWN      n= 8,906   +1.62%   worst offender
#     PULLBACK vs HTF    DOWN      n=   753   +0.50%
#     WITH-TREND CONT.   DOWN      n=20,220   +0.47%
#     RANGE-FLOOR BREAK            n= 4,464   -1.09%   the ONLY one that works short
#
# The chartist reading of why: in a structurally rising market, a downtrend that has become
# EXTENDED is an oversold name at the end of its decline, and a downtrend that COILS is a
# base forming. Both are bottoming patterns. Shorting them is selling the low. Only a fresh
# break of the range FLOOR is genuinely bearish, and it is the smallest bucket.
#
# Long side for contrast (all four tags positive), but NOT stable: year-by-year LONG excess
# runs -1.36, +0.63, -0.58, +0.31, +0.95, +1.05, +0.93, +0.01, -0.95 -- five up, four down.
# Positive on average, sign-unstable in practice. Consistent with everything else in this
# stack: structure is context, not an edge.
SIDE_EXCESS_20D = {
    ("LONG", "EXTENDED (aligned)"): +1.36, ("LONG", "PULLBACK vs HTF"): +1.01,
    ("LONG", "WITH-TREND CONTINUATION"): +0.81, ("LONG", "RANGE-TOP BREAK"): +0.36,
    ("SHORT", "COIL AT THE EXTREME"): +0.54, ("LONG", "COIL AT THE EXTREME"): +0.14,
    ("SHORT", "EXTENDED (aligned)"): +1.62, ("SHORT", "PULLBACK vs HTF"): +0.50,
    ("SHORT", "WITH-TREND CONTINUATION"): +0.47, ("SHORT", "RANGE-FLOOR BREAK"): -1.09,
}
# Short setups measured ANTI-PREDICTIVE (the name rose more than the market). Positive excess
# on a SHORT means the trade lost. Only RANGE-FLOOR BREAK survived.
SHORT_ANTI_PREDICTIVE = {"EXTENDED (aligned)", "PULLBACK vs HTF", "WITH-TREND CONTINUATION",
                         "COIL AT THE EXTREME"}
SHORT_VALIDATED = {"RANGE-FLOOR BREAK"}


# ── THE SHORT SIDE MUST NOT BE SORTED BY TAG_RANK ────────────────────────────────────
# TAG_RANK encodes CHARTIST textbook quality, and on the short side the measurement says
# that ordering is upside down. WITH-TREND CONTINUATION is TAG_RANK 0 -- the best-looking
# setup on the board -- and it measured +0.47% excess against a short (n=20,220), i.e. it
# LOST. RANGE-FLOOR BREAK, the only tag that actually worked short (-1.09%), sits at rank 1
# and therefore sorted BELOW it.
#
# On the live board that produced an inverted list: of the SHORT names, 88% / 95% / 100% /
# 50% were anti-predictive tags (intraday / BTST / swing / positional), and the top TEN rows
# as sorted were 10 of 10 WITH-TREND CONTINUATION on three of the four presets, with the
# single validated RANGE-FLOOR BREAK buried underneath. The warning box above the table said
# "these are names to AVOID, never to short" while the table beneath it ranked the worst ones
# first -- and people act on order, not on prose.
#
# So the SHORT tab sorts by MEASURED short outcome (most negative excess = best short) and
# every row carries its own verdict. Lower is better, same convention as TAG_RANK.
# ── THE SHORT EVIDENCE IS HORIZON-SPECIFIC, AND IT INVERTS ───────────────────────────
# The ranking above came from a 20-DAY forward study and was applied to all four presets.
# Re-measured at the hold each preset actually trades, it reverses. Same universe, same
# causal labelling, entry at the NEXT OPEN (the only price a signal at today's close can
# actually get), 499,387 rows:
#
#   tag                        next-day (open->close)      20-day (relative)
#   WITH-TREND CONTINUATION    +15.6 excess  n= 1,549      +7.8   <- WORST of the three
#   COIL AT THE EXTREME         +3.7 excess  n=34,577      +20.3
#   RANGE-FLOOR BREAK          -40.6 excess  n= 8,922      +33.0  <- BEST of the three
#
# Exactly reversed. A fresh breakdown is the best MULTI-WEEK short and the worst NEXT-DAY
# short -- it BOUNCES, hard, and it is not close: 1 of 9 years positive next-day, -162.8bps
# in 2020. The board was labelling it "works short" and sorting it FIRST on every preset,
# including the two fastest ones where it is the single worst thing on the page.
#
# AND THE BIGGER POINT -- "EXCESS" IS NOT PROFIT. Over 20 days, shorting a random name in
# this universe loses 122bps, because the market rises. Measured ABSOLUTE 20-day P&L:
#     RANGE-FLOOR BREAK        -89.0 bps     still loses
#     COIL AT THE EXTREME     -101.7 bps     still loses
#     WITH-TREND CONTINUATION -114.2 bps     still loses
# Every multi-day short loses money. The 20-day "excess" numbers measured which tag lost
# LEAST while the market carried them up. That is a relative-strength read, not a trade.
# Only the NEXT-DAY INTRADAY window has a positive base rate at all (+10.2bps, because
# names gap up overnight and bleed down in-session), which is also the only window Indian
# cash equity can hold a short in. The two facts agree, for once.
# CORRECTED. The first version of this table was measured with a PROXY for the board's tags
# -- one frame's label plus loc against a prior-20-day range -- instead of the board's own
# synthesize(). Those are different populations: the real RANGE-TOP BREAK additionally
# requires the HIGHER frame to be a range with price at its top, and turned out to be only
# 43% of the proxy's rows. Re-measured through the ACTUAL synthesize() branches, two of the
# three short numbers CHANGED SIGN, and the board was telling the user that WITH-TREND
# CONTINUATION was the best short geometry when it is not.
#
#   short P&L, excess bps over shorting a random name    PROXY (shipped)   FAITHFUL
#     RANGE-FLOOR BREAK, next-day intraday                   -40.6          -41.3
#     WITH-TREND CONTINUATION, next-day intraday             +15.6           -8.7  <- flipped
#     COIL AT THE EXTREME, next-day intraday                  +3.7           -9.1  <- flipped
#
# The corrected reading is simpler AND more damning: on the session that follows the signal,
# NO structural short tag beats shorting a random name. The only short-side result that
# survived contact with the real pipeline is that a fresh breakdown BOUNCES (-41.3), which
# was never a trade -- it is a warning.
SHORT_EVIDENCE = {
    "intraday":  {"WITH-TREND CONTINUATION": -8.7, "COIL AT THE EXTREME": -9.1,
                  "RANGE-FLOOR BREAK": -41.3, "BREAK & RETEST": +3.4},
    "overnight": {"RANGE-FLOOR BREAK": +13.4, "WITH-TREND CONTINUATION": -1.3,
                  "COIL AT THE EXTREME": -1.9, "BREAK & RETEST": -0.9},
    "5d":        {"RANGE-FLOOR BREAK": +14.0, "WITH-TREND CONTINUATION": +5.8,
                  "COIL AT THE EXTREME": -37.2, "BREAK & RETEST": -15.8},
    "20d":       {"RANGE-FLOOR BREAK": +89.6, "WITH-TREND CONTINUATION": -23.1,
                  "COIL AT THE EXTREME": -70.8, "BREAK & RETEST": +26.1},
}


# ── THE LONG SIDE INVERTS TOO, AND IN THE OPPOSITE DIRECTION ─────────────────────────
# Same archive, same causal labels, entry at the next open. Buying a RANDOM name:
#
#     overnight (close -> next open)   +17.3 bps
#     intraday  (next open -> close)   -10.2 bps      <- the session GIVES BACK
#     5-day                            +17.4 bps
#     20-day                          +122.0 bps
#
# Two things fall out of that column. First, the 5-day baseline (+17.4) is the overnight
# baseline (+17.3): on average, holding four more sessions adds NOTHING beyond the first
# night. That is the "sell next day, early in it" rule, arrived at from the drift rather
# than from the backtest. Second, the session after the gap is NEGATIVE -- the same fact
# that makes intraday SHORTS mildly positive. The long edge is a gap, not a trend.
#
# Per tag, as EXCESS over buying a random name (absolute in the comment beneath):
#
#   tag                      overnight   intraday      5d       20d     yrs+ (overnight)
#   RANGE-TOP BREAK             +32.1      -13.1     -24.7     +28.0     9 of 9
#   WITH-TREND CONT. (dip)       +4.4       -4.6     +36.3     +69.8     5 of 9
#   COIL AT THE EXTREME          +2.3       -1.3      +9.8     +51.5     3 of 9
#
# RANGE-TOP BREAK is the best OVERNIGHT long by a distance -- +49.4bps absolute, POSITIVE
# IN ALL NINE YEARS, the only unanimous result anywhere in this stack -- and the WORST
# 5-day long (-7.3bps absolute: it loses money if you hold it). WITH-TREND CONTINUATION is
# its mirror, weak overnight and best at 20 days. TAG_RANK puts CONTINUATION first and
# RANGE-TOP BREAK second, which is right for Swing/Positional and backwards for BTST.
#
# AND THE ASYMMETRY WITH THE SHORT SIDE IS THE REAL LESSON. Shorts only paid on FAILURE
# patterns (bull trap +14.0 excess, 8 of 9 years) while trend continuation was dead. Longs
# are the exact reverse: the breakout pays, and the failure patterns do not mirror at all --
# BEAR TRAP measured -7.4 excess overnight (3 of 9 years; -199.4bps in 2020 with the
# "quality" filters on) and GAP-DOWN REVERSAL +8.4 but only 5 of 9. In a market that drifts
# up, strength CARRIES overnight and weakness gets ABSORBED. You are paid to buy strength
# and paid to short breakage, and not the other way round in either case.
# CORRECTED alongside SHORT_EVIDENCE -- same proxy defect, but the long side SURVIVED it:
# every ordering held and only the magnitudes moved (RANGE-TOP BREAK overnight +32.1 proxy
# -> +25.5 faithful, still the best by a distance, still 9 of 9 years). One real change: on
# the session AFTER the gap, WITH-TREND CONTINUATION is +10.5 excess faithfully, not the
# -4.6 the proxy gave -- though in ABSOLUTE terms that is only +0.3bps, i.e. flat, so the
# "the session gives the gap back" reading stands for every geometry.
LONG_EVIDENCE = {
    "intraday":  {"WITH-TREND CONTINUATION": +10.5, "COIL AT THE EXTREME": -3.8,
                  "RANGE-TOP BREAK": -12.4, "BREAK & RETEST": +3.4},
    "overnight": {"RANGE-TOP BREAK": +25.5, "COIL AT THE EXTREME": +5.2,
                  "WITH-TREND CONTINUATION": +3.1, "BREAK & RETEST": +3.3},
    "5d":        {"WITH-TREND CONTINUATION": +41.0, "COIL AT THE EXTREME": +7.4,
                  "RANGE-TOP BREAK": -7.3, "BREAK & RETEST": +40.4},
    "20d":       {"WITH-TREND CONTINUATION": +93.2, "COIL AT THE EXTREME": +57.9,
                  "RANGE-TOP BREAK": +24.4, "BREAK & RETEST": +76.2},
}
# ABSOLUTE long P&L for the intraday hold, so nothing here can be read as a green light:
# baseline -10.2bps, so +10.5 excess is +0.3 absolute. Flat, not an edge.
_INTRADAY_BASE = -10.2
_LONG_HOLD = {"intraday": "intraday", "btst": "overnight", "swing": "5d", "positional": "20d"}
_LONG_YRS = {"RANGE-TOP BREAK": "9 of 9", "WITH-TREND CONTINUATION": "5 of 9",
             "COIL AT THE EXTREME": "3 of 9"}
# BREAK & RETEST was measured per horizon, so its year count is per horizon too -- quoting the
# Swing/Positional count on a BTST row claimed a track record that hold never had.
_LONG_YRS_BY_PRESET = {"BREAK & RETEST": {"swing": "3 of 3", "positional": "7 of 9"}}


def long_rank(tag: str, preset: str = "btst") -> int:
    """Sort key for the LONG tab AT THE HOLD THIS PRESET TRADES. Lower = better."""
    ev = LONG_EVIDENCE[_LONG_HOLD.get(preset, "overnight")]
    return -int(round(ev.get(tag, -999) * 10))


def long_verdict(tag: str, preset: str = "btst") -> str:
    """Per-row marker for the LONG tab, in plain words, priced at the selected hold.

    Written to be readable at a glance by someone deciding whether to click BUY. The number
    is a PERCENT (bps/100) because that is the unit a trade is felt in, and it is always
    stated as "better/worse than buying any random stock" -- the comparison that matters,
    since this universe drifts up on its own and a raw positive number proves nothing."""
    hold = _LONG_HOLD.get(preset, "overnight")
    ex = LONG_EVIDENCE[hold].get(tag)
    if ex is None:
        return "— not measured for this hold"
    pct = ex / 100.0
    yrs = _LONG_YRS_BY_PRESET.get(tag, {}).get(preset) if tag in _LONG_YRS_BY_PRESET \
        else _LONG_YRS.get(tag, "")
    yrs_txt = f" · worked {yrs} years" if yrs else ""
    if hold == "intraday":
        absol = (ex + _INTRADAY_BASE) / 100.0
        return f"⛔ Gap is already gone — the day gives it back ({absol:+.2f}% on the day)"
    if ex >= 25:
        return f"✅ BEST for this hold — {pct:+.2f}% vs buying any stock{yrs_txt}"
    if ex <= 0:
        return f"⛔ LOSES money if you hold this long ({pct:+.2f}% vs buying any stock)"
    return f"⚠️ Weak here — only {pct:+.2f}% vs buying any stock{yrs_txt}"


def short_rank(tag: str, preset: str = "btst") -> int:
    """Sort key for the SHORT tab AT THE HOLD THIS PRESET TRADES. Lower = better short."""
    ev = SHORT_EVIDENCE[_LONG_HOLD.get(preset, "overnight")]
    return -int(round(ev.get(tag, -999) * 10))          # most positive excess first


def short_verdict(tag: str, preset: str = "btst") -> str:
    """Per-row honesty marker, priced at the horizon the user actually selected.

    NOTHING here may read as a green light. Corrected measurement: no structural short tag
    beats shorting a random name on the session after the signal, and every MULTI-DAY short
    loses in absolute terms because the baseline itself is -122bps over 20 days."""
    hold = _LONG_HOLD.get(preset, "overnight")
    ex = SHORT_EVIDENCE[hold].get(tag)
    if ex is None:
        return "— not measured for this hold"
    pct = ex / 100.0
    if ex <= -35:
        return f"⛔ It BOUNCES — worst short here ({pct:+.2f}% vs shorting any stock)"
    if ex < 0:
        return f"⛔ Worse than shorting a random stock ({pct:+.2f}%)"
    if hold in ("5d", "20d"):
        return f"⛔ Every multi-day short LOSES — this one loses least ({pct:+.2f}%)"
    return f"⚠️ Only {pct:+.2f}% better than a random short — not an edge"


# Can this horizon actually be SHORTED in the cash segment? No: Indian cash equity has no
# overnight short — an unsold short must be squared off the same day (delivery you do not own
# cannot be carried). Anything beyond intraday needs the futures leg, and the overnight short
# was separately measured -EV in this project. So the short side is a WEAKNESS SCREEN whose
# execution constraint changes with the horizon, and the UI must say which.
SHORTABLE_IN_CASH = {"intraday": True, "btst": False, "swing": False, "positional": False}
