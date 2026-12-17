"""S/R confluence flag — offline unit tests. No DB, no network.

The flag's whole value rests on it being SELECTIVE: the two frames of a horizon are
resampled from one price series, so a loose match fires on everything and means nothing
(measured: 196 of 197 names at an ATR-scale tolerance, with a shuffled control at 148).
These tests pin the three conditions that make it separable — same price on both frames,
inside the tolerance, and price actually AT the level on the side the trade needs.
"""
import io

import numpy as np
import pandas as pd

from eqbtst import config, live


def _kind(walls, built):
    """(level, touches) -> (level, touches, n_lows, n_highs).
    `built` is "L" (all swing lows = a demand shelf), "H" (all swing highs = a supply
    ceiling), or a FLIP that has done its new job once (14 Dec 2026: a level must have turned
    price the expected way at least once on the trade frame): "HL" = mostly highs + ONE low
    (an old ceiling that has since held price up once), "LH" = mostly lows + ONE high."""
    if built == "HL":
        return [(x, t, 1, t - 1) for x, t in walls]
    if built == "LH":
        return [(x, t, t - 1, 1) for x, t in walls]
    return [(x, t, t if built == "L" else 0, 0 if built == "L" else t) for x, t in walls]


def _board(ltf_walls, htf_walls, ltp=100.0, atr=2.0, side="LONG",
           ltf="1h", htf="4h", built="L", built_htf=None):
    """One-row board shaped like universe_mtf_scan's output, enough for add_setup.

    `built` says what kind of swing formed the levels — the distinction the board was blind
    to until walls_kind: "L" makes them demand shelves (price turned UP there), "H" makes
    them old ceilings. `built_htf` overrides it for the confirm frame only, so a test can
    make the two frames agree on the PRICE and disagree on what the level actually is."""
    row = {
        "symbol": "X", "sector": "Test", "ltp": ltp, "day%": 0.0, "turn₹L": 100.0,
        "_pc": ltp, "_vol_med20": 1e6, "_rs_cum9": 0.0,
        f"sr_wall{ltf}": ltf_walls, f"sr_wall{htf}": htf_walls,
        f"sr_wallk{ltf}": _kind(ltf_walls, built),
        f"sr_wallk{htf}": _kind(htf_walls, built_htf or built),
        f"sr_atr{ltf}": atr, f"sr_atr{htf}": atr * 2,
        f"sr_wallx{ltf}": [], f"sr_wallx{htf}": [],
        f"sr_blind{ltf}": (float("nan"), float("nan")),
        f"sr_blind{htf}": (float("nan"), float("nan")),
    }
    # boxes: an HTF uptrend with an LTF range -> a directional tag, so `side` is not "—"
    for tf, st_ in ((ltf, "CONSOLIDATION"), (htf, "TREND_UP" if side == "LONG" else "TREND_DOWN")):
        row[f"s{tf}"] = st_
        row[f"box_h{tf}"], row[f"box_l{tf}"], row[f"box_n{tf}"] = 110.0, 90.0, 20
    return pd.DataFrame([row])


def _conf(b, ltf="1h", htf="4h", **kw):
    out = live.add_setup(b, ltf=ltf, htf=htf, **kw)
    return out["sr_conf"].iloc[0], out["conf_gap"].iloc[0]


def test_fires_when_both_frames_hold_the_same_floor_under_price():
    # 99.5 is 0.25 ATR under a 100.0 spot, and both frames have it.
    txt, gap = _conf(_board([(99.5, 3)], [(99.5, 2)]))
    assert "SUP 99.50" in txt and "🛡️" in txt        # a real shelf, not a flip
    assert "3↓/0↑" in txt                            # 3 turns up, 0 turns down
    assert "1h+4h" in txt
    assert gap == 0.25


def test_touches_are_MAXed_across_frames_never_summed():
    # One swing seen twice by two resamples of one series is not two swings.
    txt, _ = _conf(_board([(99.5, 3)], [(99.5, 4)]))
    assert "×4" in txt          # not ×7


def test_higher_frame_disagreeing_on_the_price_kills_it():
    # A 4h level 4% away is a DIFFERENT level, not a confirmation of the 1h one. Deliberately
    # beyond the LOOSEST setting the slider offers, so this stays true at every tolerance.
    txt, gap = _conf(_board([(99.5, 3)], [(95.6, 4)]))
    assert txt == ""
    assert np.isinf(gap)


def test_confluence_reads_THE_PAIR_and_never_the_one_frame_up_wall():
    """🧲 S/R aligned and `Upper-TF S/R` answer DIFFERENT questions and must never share a
    wall list. Confluence = the horizon's OWN two frames (ltf + htf) agreeing. big_wall = the
    single frame ABOVE the pair, which the pair is blind to. Wiring confluence to the upper
    frame would silently turn one control into the other, and the two disagree constantly."""
    # 1h + 4h agree at 99.50; the frame ABOVE the pair (1D) has a level somewhere else.
    b = _board([(99.5, 3)], [(99.5, 2)])
    b["sr_wall1D"] = [[(80.0, 9)]]
    b["sr_wallx1D"] = [[(80.0, 9, 80.0, 80.0)]]
    b["sr_atr1D"] = 2.0
    b["sr_blind1D"] = [(float("nan"), float("nan"))]
    out = live.add_setup(b, ltf="1h", htf="4h")
    assert "SUP 99.50" in out["sr_conf"].iloc[0]                # the PAIR decided it
    # ...and moving the upper frame's wall onto price does NOT create a confluence, because
    # the upper frame is not one of the two frames being compared.
    b2 = _board([(99.5, 3)], [(97.0, 2)])                        # the pair does NOT agree
    b2["sr_wall1D"] = [[(99.5, 9)]]                              # but the frame above does
    b2["sr_wallx1D"] = [[(99.5, 9, 99.5, 99.5)]]
    b2["sr_atr1D"] = 2.0
    b2["sr_blind1D"] = [(float("nan"), float("nan"))]
    assert live.add_setup(b2, ltf="1h", htf="4h")["sr_conf"].iloc[0] == ""


def test_tolerance_is_adjustable_and_the_loose_end_is_reachable():
    """The user picks how closely the frames must agree. A 1% disagreement must be rejected
    at the default and accepted at the 2% end — otherwise the slider is decorative."""
    # Both levels BELOW price (a floor is confirmed by a floor, never by a ceiling on the
    # other side of the tape), ~1% of price apart.
    b = _board([(99.5, 3)], [(98.5, 4)])
    assert _conf(b)[0] == ""                        # default 0.50% -> not the same level
    tight = live.add_setup(b.copy(), ltf="1h", htf="4h",
                           conf_tol_bps=config.SR_CONF_TOL_MIN_BPS)
    loose = live.add_setup(b.copy(), ltf="1h", htf="4h",
                           conf_tol_bps=config.SR_CONF_TOL_MAX_BPS)
    assert tight["sr_conf"].iloc[0] == ""
    assert "SUP 99.50" in loose["sr_conf"].iloc[0]
    # The level is still quoted at the TRIGGER frame's price, whatever the tolerance.
    assert loose["_conf_px"].iloc[0] == 99.5


def test_loosening_can_only_ever_add_names_never_drop_one():
    """Monotonicity. A wider tolerance is a superset — if it ever removed a name the slider
    would be unreadable (loosening would have to be tried in both directions)."""
    b = _board([(99.5, 3)], [(99.9, 4)])
    fired = [live.add_setup(b.copy(), ltf="1h", htf="4h", conf_tol_bps=t)["sr_conf"].iloc[0] != ""
             for t in (25.0, 50.0, 100.0, 150.0, 200.0)]
    assert fired == sorted(fired)                   # False... then True, never back again


def test_tolerance_boundary_is_price_relative_not_atr_relative():
    tol = config.SR_CONF_TOL_BPS / 1e4 * 100.0        # bps of a 100.00 spot
    inside, _ = _conf(_board([(99.5, 3)], [(99.5 + tol * 0.5, 2)]))
    outside, _ = _conf(_board([(99.5, 3)], [(99.5 + tol * 3, 2)]))
    assert inside != ""
    assert outside == ""
    # ...and the ATR-scale match a naive implementation would use must NOT fire: 0.6 ATR is
    # 1.20 on this board, ~60x the price tolerance. This is the whole tautology guard.
    assert _conf(_board([(99.5, 3)], [(99.5 + 0.6 * 2.0, 2)]))[0] == ""


def test_price_must_be_AT_the_level_not_merely_somewhere_in_the_box():
    near = config.SR_CONF_NEAR_ATR * 2.0              # 0.5 ATR = 1.00 on this board
    at, _ = _conf(_board([(100.0 - near * 0.5, 3)], [(100.0 - near * 0.5, 2)]))
    far, gap = _conf(_board([(100.0 - near * 3, 3)], [(100.0 - near * 3, 2)]))
    assert at != ""
    assert far == "" and np.isinf(gap)


def test_direction_follows_the_trade_long_wants_a_floor_short_a_ceiling():
    # The SAME wall pair, read from each side. A long needs it UNDER price; a short OVER.
    below, above = [(99.5, 3)], [(100.5, 3)]
    assert "SUP" in _conf(_board(below, below, side="LONG"))[0]
    assert _conf(_board(above, above, side="LONG"))[0] == ""      # ceiling is not a long's level
    assert "RES" in _conf(_board(above, above, side="SHORT", built="H"))[0]
    assert _conf(_board(below, below, side="SHORT", built="H"))[0] == ""


def test_nearest_agreeing_level_wins_when_several_align():
    txt, gap = _conf(_board([(99.8, 2), (99.2, 5)], [(99.8, 2), (99.2, 5)]))
    assert "99.80" in txt        # 0.1 ATR away beats the stronger x5 at 0.4 ATR
    assert gap == 0.10


def test_missing_or_degenerate_inputs_never_raise_and_never_claim_a_level():
    for ltf_w, htf_w, atr in (([], [(99.5, 2)], 2.0),
                              ([(99.5, 2)], [], 2.0),
                              ([(99.5, 2)], [(99.5, 2)], 0.0)):
        b = _board(ltf_w, htf_w, atr=atr)
        txt, gap = _conf(b)
        assert txt == "" and np.isinf(gap)


def test_refresh_clears_the_flag_once_price_trades_through_the_level():
    """A support is only a support while it is UNDERFOOT. The live tick must drop the flag
    rather than keep advertising a floor that price has fallen through."""
    b = live.add_setup(_board([(99.5, 3)], [(99.5, 2)]), ltf="1h", htf="4h")
    assert b["sr_conf"].iloc[0] != ""
    px = b["_conf_px"].iloc[0]
    assert px == 99.5
    # Re-derive exactly as refresh_prices does, with price now BELOW the level.
    for new_ltp, expect in ((99.6, True), (99.4, False), (105.0, False)):
        gap = (new_ltp - px) / 2.0
        live_ok = bool(0 <= gap <= config.SR_CONF_NEAR_ATR)
        assert live_ok is expect


# ── WHAT BUILT THE LEVEL — the difference between a floor and a broken ceiling ───────
def test_a_support_built_from_swing_LOWS_is_a_shelf():
    """The textbook object: price came down to it and turned UP, on both frames."""
    txt, _ = _conf(_board([(99.5, 3)], [(99.5, 2)], built="L"))
    assert "🛡️" in txt and "SUP 99.50" in txt
    assert "flip" not in txt


def test_a_support_built_from_swing_HIGHS_is_labelled_a_FLIP_not_a_shelf():
    """An old ceiling price has broken above. Still a level under price — but it has never
    once held price up, and calling it plain 'support' is the conflation this read ends."""
    txt, _ = _conf(_board([(99.5, 3)], [(99.5, 3)], built="HL", built_htf="HL"))
    assert "SUP-flip" in txt and "🔄" in txt
    assert "1↓/2↑" in txt                    # mostly turns DOWN, one hold since the flip
    # the split is the TRIGGER frame's own (3), never the two frames summed (3+2=5):
    # the same "one swing seen twice" inflation that touches are MAXed to avoid.
    assert "×3" in txt


def test_the_two_frames_must_agree_on_WHAT_the_level_is_not_only_its_price():
    """A 1h swing low and a 4h swing high at the same rupee do not confirm each other —
    one is a floor, the other a ceiling. Same price, opposite meaning -> MIXED, so the
    default SHELF filter rejects it. Since 15 Dec 2026 'Either' rejects it too: the 4h never
    held price up there, so it confirms nothing (INDHOTEL on BTST)."""
    b = _board([(99.5, 3)], [(99.5, 2)], built="L", built_htf="H")
    assert _conf(b, conf_kind="SHELF")[0] == ""
    assert _conf(b, conf_kind="FLIP")[0] == ""
    assert _conf(b, conf_kind="ANY")[0] == ""
    # the frames still disagree on the KIND but both have held price there -> MIXED, labelled
    b = _board([(99.5, 3)], [(99.5, 3)], built="L", built_htf="HL")
    txt, _ = _conf(b, conf_kind="ANY")
    assert "SUP?" in txt and "➖" in txt


def test_kind_filter_selects_and_ANY_keeps_everything():
    shelf = _board([(99.5, 3)], [(99.5, 2)], built="L")
    flip = _board([(99.5, 3)], [(99.5, 3)], built="HL", built_htf="HL")
    assert _conf(shelf, conf_kind="SHELF")[0] != ""
    assert _conf(shelf, conf_kind="FLIP")[0] == ""
    assert _conf(flip, conf_kind="FLIP")[0] != ""
    assert _conf(flip, conf_kind="SHELF")[0] == ""
    assert _conf(shelf, conf_kind="ANY")[0] != ""
    assert _conf(flip, conf_kind="ANY")[0] != ""


def test_short_side_mirrors_it_a_real_ceiling_is_built_from_swing_HIGHS():
    """Role decides which pivot kind counts as genuine: highs make a real ceiling over a
    short, exactly as lows make a real floor under a long."""
    above = [(100.5, 3)]
    real = _conf(_board(above, above, side="SHORT", built="H"))[0]
    flipped = _conf(_board(above, above, side="SHORT", built="LH"))[0]
    assert "RES 100.50" in real and "🛡️" in real
    assert "RES-flip" in flipped


def test_a_board_without_the_kind_list_still_works_and_says_it_does_not_know():
    """Backward compatibility: a board built before walls_kind existed has no sr_wallk. It
    must not crash, and must not silently claim the level is a verified shelf."""
    b = _board([(99.5, 3)], [(99.5, 2)])
    b = b.drop(columns=["sr_wallk1h", "sr_wallk4h"])
    txt, gap = _conf(b, conf_kind="ANY")
    assert "SUP?" in txt and gap == 0.25
    assert "↓/" not in txt                   # no pivot split invented from missing data


# ── AUDIT REGRESSIONS ────────────────────────────────────────────────────────────────
def test_the_confirming_level_must_be_on_the_SAME_SIDE_of_price():
    """A 4h CEILING cannot confirm a 1h FLOOR. Matching on price distance alone let one do
    exactly that whenever the two sat within tolerance across the tape — measured on the live
    board at 9% of matches at 0.50% tolerance and 22% at 2.00%, growing with the width."""
    # price 100.00; 1h floor at 99.50; the only 4h level is at 101.40, ABOVE price.
    b = _board([(99.5, 3)], [(101.4, 4)])
    for tol in (25.0, 50.0, 100.0, 200.0):
        assert _conf(b.copy(), conf_tol_bps=tol, conf_kind="ANY")[0] == "", tol
    # with a 4h level on the correct side, the same geometry DOES confirm
    ok = _board([(99.5, 3)], [(99.4, 4)])
    assert "SUP 99.50" in _conf(ok, conf_kind="ANY")[0]


def test_a_no_side_row_can_show_a_CEILING_not_only_a_floor():
    """No-side rows are where this filter actually lives (a name parked on a shelf is not
    trending), and they used to look DOWN unconditionally — so a resistance confluence was
    unreachable there. Live board: 10 of 30 confluence names were ceilings."""
    def _noside(walls, built):
        b = _board(walls, walls, built=built)
        b.loc[0, "s1h"] = "RANGE"
        b.loc[0, "s4h"] = "RANGE"
        return b
    up = _conf(_noside([(100.5, 3)], "H"), conf_kind="ANY")[0]     # ceiling overhead
    dn = _conf(_noside([(99.5, 3)], "L"), conf_kind="ANY")[0]      # floor underfoot
    assert "RES 100.50" in up
    assert "SUP 99.50" in dn


def test_no_side_picks_the_NEARER_of_the_two_when_price_sits_between_levels():
    """Given both a floor and a ceiling in range, the row reports the one price is actually
    standing on — not whichever the loop happened to reach first."""
    b = _board([(99.9, 3), (100.6, 3)], [(99.9, 3), (100.6, 3)], built="L")
    b.loc[0, "s1h"] = "RANGE"
    b.loc[0, "s4h"] = "RANGE"
    txt, gap = _conf(b, conf_kind="ANY")
    assert "99.90" in txt            # 0.05 ATR away beats the ceiling 0.30 ATR away
    assert gap == 0.05


# ── THE 🧲 CLOCK: `entered` becomes "when did price arrive at the level" ─────────────
def _cndl(lows, highs, tf="1h", start="2026-09-04 09:15"):
    freq = {"15m": "15min", "1h": "60min", "4h": "240min", "1D": "D"}[tf]
    ts = pd.date_range(start, periods=len(lows), freq=freq)
    return pd.DataFrame({"ts": ts, "open": highs, "high": highs, "low": lows,
                         "close": [(a + b) / 2 for a, b in zip(lows, highs)],
                         "volume": [1] * len(lows)})


def test_arrival_is_the_start_of_the_current_stay_in_the_zone():
    d = _cndl([105, 104, 100.2, 100.1, 100.3], [106, 105, 101, 100.8, 100.9])
    lab, px, bars = live._level_arrival(d, 100.0, 2.0, "1h")   # zone 99.00-101.00
    assert lab == "11:15" and bars == 3


def test_leaving_the_zone_and_returning_starts_a_NEW_test():
    """A level price walked away from and came back to has been tested TWICE. Reporting the
    first arrival would date the stay before a departure the trader can see on the chart."""
    d = _cndl([100.2, 100.1, 105, 100.3, 100.2], [101, 100.8, 106, 100.9, 100.7])
    lab, _, bars = live._level_arrival(d, 100.0, 2.0, "1h")
    assert lab == "12:15" and bars == 2      # the second approach, not the first


def test_a_stay_that_has_ENDED_is_marked_was_never_shown_as_current():
    """Price was on the shelf and has left. Reporting that visit bare would read as a live
    stay — the column would claim price has been at the level since 09:15 when it walked away
    at 11:15. Past visits are useful; past visits disguised as current ones are not."""
    d = _cndl([100.2, 100.1, 105], [101, 100.8, 106])
    lab, _, bars = live._level_arrival(d, 100.0, 2.0, "1h")
    assert lab.startswith("was ") and bars == 2
    # With no in-zone bar anywhere there is nothing to date at all.
    empty = _cndl([105, 104], [106, 105])
    assert live._level_arrival(empty, 100.0, 2.0, "1h")[0] == "just now"


def test_a_wick_into_the_shelf_counts_as_a_test_of_it():
    """Range intersection, not close-inside: the rejection bars a chartist watches for are
    exactly the ones that wick in and close back out."""
    d = _cndl([104, 99.5], [105, 103])
    lab, _, bars = live._level_arrival(d, 100.0, 2.0, "1h")
    assert lab == "10:15" and bars == 1


def test_label_follows_the_trigger_frame_daily_stamps_a_DATE():
    """'09:15' is meaningless on a 1D trigger — Positional must stamp the session."""
    d = _cndl([105, 100.2, 100.1], [106, 101, 100.8], tf="1D")
    lab, _, _ = live._level_arrival(d, 100.0, 2.0, "1D")
    assert lab == "05-Sep"


def test_a_stay_crossing_a_session_prefixes_the_day():
    d = _cndl([100.2] * 30, [100.8] * 30, tf="1h")
    lab, _, bars = live._level_arrival(d, 100.0, 2.0, "1h")
    assert lab.startswith("04 ") and bars == 30


def test_arrival_clock_degrades_quietly_on_bad_input():
    d = _cndl([100.2, 100.1], [101, 100.8])
    assert live._level_arrival(None, 100.0, 2.0, "1h") == (None, None, 0)
    assert live._level_arrival(d, float("nan"), 2.0, "1h") == (None, None, 0)
    assert live._level_arrival(d, 100.0, 0.0, "1h") == (None, None, 0)
    assert live._level_arrival(d, 100.0, float("nan"), "1h") == (None, None, 0)


def test_the_clock_and_the_flag_use_the_SAME_zone():
    """If the arrival zone and the confluence zone ever diverged, a row could show a level it
    is 'at' with no arrival time, or an arrival time for a level it is not at."""
    import inspect
    src = inspect.getsource(live._level_arrival)
    assert "SR_CONF_NEAR_ATR" in src


def test_the_clock_reads_the_SAME_price_the_flag_fired_on():
    """The flag fires on `ltp`; the clock reads candle ranges. Off-hours the newest bar is a
    zero-range indicative stub (measured live: WIPRO L=H=C=189.98 against a 184.16 quote, a
    3.1% gap; GAIL 9.1%; SUNTV 10.8%), so nothing intersected the zone and every row read
    'just now'. Widening the last bar by the live price is the same rule refresh_prices
    already applies to bar_clr, and it makes the two agree by construction."""
    stub = _cndl([105, 104, 100.2, 100.1, 189.98], [106, 105, 101, 100.8, 189.98])
    # Without the live price the clock can only report the last visit, correctly marked past.
    assert live._level_arrival(stub, 100.0, 2.0, "1h")[0] == "was 04 11:15"
    lab, _, bars = live._level_arrival(stub, 100.0, 2.0, "1h", ltp=100.0)
    assert lab == "11:15" and bars == 3                                      # real arrival


def test_a_fresh_mid_bar_arrival_counts_one_bar_not_zero():
    """Price walked into the zone inside the forming bar: the stay is one bar old, dated at
    that bar, not an unhelpful 'just now'."""
    d = _cndl([105, 104, 103], [106, 105, 104])
    lab, _, bars = live._level_arrival(d, 100.0, 2.0, "1h", ltp=100.2)
    assert lab == "11:15" and bars == 1
    # ...and with no live price supplied there is genuinely nothing to date it with
    assert live._level_arrival(d, 100.0, 2.0, "1h")[0] == "just now"


def test_the_clock_never_mutates_the_callers_candles():
    """deep_state's frame is shared with every other column on the row. Widening the last bar
    in place would silently rewrite the high/low that structure, RSI and bar_clr read."""
    d = _cndl([105, 104, 103], [106, 105, 104])
    before = d["high"].tolist(), d["low"].tolist()
    live._level_arrival(d, 100.0, 2.0, "1h", ltp=100.2)
    assert (d["high"].tolist(), d["low"].tolist()) == before


# ── SCOPE: "whole universe" must actually bypass the band, at BOTH sites ────────────
def test_whole_universe_scope_bypasses_the_price_band_everywhere():
    """Filters COMMUTE, so a scope control that merely re-ordered the stages would return a
    byte-identical list and be decoration. It has to drop the band -- and the band is applied
    TWICE (once building the pool, once after the per-name enrich). Missing the second one
    would silently undo the bypass on exactly the rows it was meant to reveal, while the
    funnel still claimed the universe had been searched."""
    dash = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    # the pool is built unbanded in universe mode
    assert 'light = sc["board"].copy() if _sr_universe else price_filter(sc["board"], "ltp")' in dash
    # ...and the post-enrich re-application is guarded by the same flag
    i = dash.index('enr = price_filter(enr, "ltp")')
    assert "if not _sr_universe:" in dash[i - 400:i],         "the post-enrich price_filter must be skipped in whole-universe mode"
    # the scope is read BEFORE the pool is built, or the branch above cannot see it
    assert dash.index('mtf_confscope') < dash.index('light = sc["board"].copy()') or         dash.index('_conf_scope = str(') < dash.index('light = sc["board"].copy()')
    # ...and in whole-universe mode the S/R read is the ONLY thing deciding the list:
    # every other filter is overridden, not merely re-ordered.
    assert '_setup_f, _room_f = "All", "All"' in dash,         "setup-quality and upper-TF must be overridden in whole-universe mode"
    assert "after_deliv = light if _sr_universe else _deliv_filter(light)" in dash,         "the delivery sliders must be skipped in whole-universe mode"
    assert "filtered = after_deliv if _sr_universe else _mtf_filter(after_deliv)" in dash,         "the structure boxes must be skipped in whole-universe mode"
    # the horizon is NOT a filter -- it defines which two frames the question is about
    assert 'ltf=_P["ltf"], htf=_P["htf"]' in dash


def test_whole_universe_names_every_control_it_overrode():
    """A control that silently stops biting is worse than one that is absent, so the funnel
    lists each overridden filter by name -- which means the REQUESTED values have to be
    captured before they are forced to 'All'."""
    dash = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    assert "_setup_f_req, _room_f_req = _setup_f, _room_f" in dash
    assert dash.index("_setup_f_req, _room_f_req") < dash.index('_setup_f, _room_f = "All", "All"')
    for named in ("price band", "setup quality", "upper-TF", "delivery", "structure"):
        assert f'"{named}"' in dash, f"funnel must be able to name {named}"


def test_scope_defaults_to_the_current_list():
    """Opening the board must not silently widen what every other filter was set against."""
    dash = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    assert 'st.session_state.get("mtf_confscope", "NONE")' in dash


def test_filtered_panel_has_a_NO_SIDE_tab_like_the_prefilter_panel():
    """The pre-filter panel splits LONG / SHORT / No side; the FILTERED panel split only two
    ways, so every row whose setup takes no direction was computed, enriched, counted in the
    funnel and then dropped at render. That is fatal for the S/R filter specifically: a name
    standing on a level both frames agree on is almost by definition going sideways, so its
    main output had nowhere to appear. Reported as 'whole universe shows the same as current
    list' — it did not, both just collapsed to the same one or two directional rows."""
    dash = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = dash.index("def _struct_panel")
    body = dash[i:dash.index("        _struct_panel()", i)]
    assert "tb, tsh, tno = st.tabs(" in body, "the filtered panel must split three ways"
    # the label is built from a variable now (it changes with the split rule), so assert the
    # BUCKET exists and both namings are reachable rather than one fixed string
    assert "No side" in body and "left the level" in body
    assert "with tno:" in body
    # the no-side frame must be the COMPLEMENT of the two directional ones, so nothing can
    # fall between the cracks the way it did before.
    assert "_no_n = _conf_order(bb[~bb.index.isin(_lo_n.index.union(_sh_n.index))])" in body
    # counts in the labels — this defect was invisible precisely because they were absent.
    # Asserted on the COUNT EXPRESSIONS, not on a fixed label string: the labels themselves
    # change with the split rule (structure tag vs level side), the counts must not.
    assert "{len(_lo_n)}" in body and "{len(_sh_n)}" in body and "{len(_no_n)}" in body


def test_every_enriched_row_lands_in_exactly_one_tab():
    """LONG, SHORT and No side must partition the enriched frame — no row shown twice, none
    dropped. Pinned as set algebra on the index rather than on labels."""
    import pandas as _pd
    bb = _pd.DataFrame({"side": ["LONG", "SHORT", "—", "LONG", "—"]})
    lo = bb[bb["side"] == "LONG"]
    sh = bb[bb["side"] == "SHORT"]
    no = bb[~bb.index.isin(lo.index.union(sh.index))]
    assert len(lo) + len(sh) + len(no) == len(bb)
    assert set(lo.index) | set(sh.index) | set(no.index) == set(bb.index)
    assert not (set(lo.index) & set(sh.index)) and not (set(no.index) & set(lo.index))


def test_sr_columns_lead_the_row_when_the_filter_decides_the_list():
    """If 🧲 chose which names are on the board, `S/R aligned` is the answer to "why is this
    here" — and it was sitting ~15 columns right, behind the F&O block, off the edge of the
    screen. Reported as "it should come based on support/resistance": the filter was right,
    the table was not saying so. Same defect the `sector tilt` relocation already fixed."""
    dash = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = dash.index("def _day_by_setup")
    # SCAN THE WHOLE FUNCTION, never a fixed byte count — a comment added inside it would
    # otherwise push the assertion out of the window and fail a test about unchanged code.
    body = dash[i:dash.index("long_cols = _day_by_setup(", i)]
    # User, 16 Dec 2026 re-specified it: `conf gap` still leads (right after symbol), but
    # `S/R aligned` moves to the LAST column of the row.
    assert "if _conf_f:" in body and '_sr = [c for c in ("conf_gap",)' in body
    assert body.index('_sr = [c for c in ("conf_gap",)') < body.index('if "setup" in cols:')
    assert body.index('if "setup" in cols:') < body.index(
        'cols = [c for c in cols if c != "sr_conf"] + ["sr_conf"]')


def test_column_lists_cannot_render_a_duplicate_column():
    """The column lists are built by concatenating conditional fragments, so the moment one
    fragment hoists a column to the front while another still declares it later, the name
    appears twice — and df[[...twice...]] hands Streamlit two identical columns rather than
    raising. Caught for real when the S/R columns were promoted to lead the row while still
    sitting inside the shared structure block. _cols must de-duplicate, first mention wins."""
    import pandas as _pd
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("def _cols(df, cols):")
    j = src.index("def _struct_label", i)          # next top-level def after it
    ns = {}
    exec(src[i:j], ns)
    df = _pd.DataFrame({"a": [1], "b": [2], "c": [3]})
    out = ns["_cols"](df, ["a", "b", "c", "a", "b", "zzz"])
    assert out == ["a", "b", "c"], out
    assert len(df[out].columns) == len(set(df[out].columns))


def test_the_real_light_cols_list_survives_dedup():
    """light_cols legitimately mentions sr_conf/conf_gap twice once the filter hoists them —
    the hoist is conditional, the structure block is not. Proves the render path is safe."""
    import pandas as _pd
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("def _cols(df, cols):")
    j = src.index("def _struct_label", i)
    ns = {}
    exec(src[i:j], ns)
    cols = ["symbol", "sr_conf", "conf_gap", "sector", "setup",
            "loc", "at_wall", "sr_conf", "conf_gap", "sup"]
    df = _pd.DataFrame({c: [0] for c in set(cols)})
    out = ns["_cols"](df, cols)
    assert out.count("sr_conf") == 1 and out.count("conf_gap") == 1
    assert out.index("sr_conf") == 1, "the hoisted position must win, not the later one"


# ── THE LEVEL DECIDES THE SIDE (not the structure tag) ──────────────────────────────
def test_setup_tag_must_not_gate_which_side_is_searched():
    """The structure tag used to decide which side of price the confluence was allowed to look
    at, so a name reading LONG could never surface a resistance confluence however plainly
    price sat under a ceiling. Measured on the live board: 143 matched with LONG 0 / SHORT 4 /
    No side 56, and 7 names were invisible outright."""
    # tag says LONG (HTF uptrend), but the only aligned level is a CEILING overhead
    b = _board([(100.5, 3)], [(100.5, 2)], side="LONG", built="H")
    assert _conf(b.copy(), conf_kind="ANY")[0] == ""            # gated: never searched
    out = live.add_setup(b.copy(), ltf="1h", htf="4h", conf_kind="ANY", conf_any_side=True)
    assert "RES 100.50" in out["sr_conf"].iloc[0]               # found once ungated
    assert out["_conf_side"].iloc[0] == "RES"


def test_conf_any_side_can_only_add_matches_never_remove_one():
    """Ungating is a superset: every level the tag-gated search could find is still found."""
    for side, walls, built in (("LONG", [(99.5, 3)], "L"), ("SHORT", [(100.5, 3)], "H")):
        b = _board(walls, walls, side=side, built=built)
        gated = live.add_setup(b.copy(), ltf="1h", htf="4h", conf_kind="ANY")
        free = live.add_setup(b.copy(), ltf="1h", htf="4h", conf_kind="ANY",
                              conf_any_side=True)
        if gated["sr_conf"].iloc[0]:
            assert free["sr_conf"].iloc[0] == gated["sr_conf"].iloc[0]


def test_tabs_split_on_the_LEVEL_side_when_the_filter_is_on():
    """price on a floor = long candidate, price under a ceiling = short candidate. Splitting
    on the structure tag instead put ~93% of matches under 'No side', because a name parked on
    a shelf is range-bound BY THAT MEASURE — which is the whole point of the filter."""
    dash = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = dash.index("def _struct_panel")
    body = dash[i:dash.index("        _struct_panel()", i)]
    assert '_by_level = _conf_f and "_conf_side" in bb.columns' in body
    assert '_lo_n = _conf_order(bb[bb["_conf_side"] == "SUP"])' in body
    assert '_sh_n = _conf_order(bb[bb["_conf_side"] == "RES"])' in body
    # ...and the tab says which rule produced it, so the meaning is never ambiguous
    assert "at SUPPORT" in body and "at RESISTANCE" in body
    # the structure split must still exist for when the filter is OFF
    assert 'bb["side"] == "LONG"' in body and 'bb["side"] == "SHORT"' in body


def test_every_field_describing_the_flag_dies_with_the_flag():
    """refresh_prices clears the confluence when price walks out of the zone. It cleared
    sr_conf and conf_kind but not _conf_side — harmless while the tabs split on the structure
    tag, fatal the moment _conf_side became the classifier: stale rows stayed filed under
    'LONG - at SUPPORT' with an empty level cell. Reported from a screenshot where 14 of 16
    rows in that tab carried no level at all."""
    # ASSERTS THE BEHAVIOUR, NOT THE SOURCE LINE. This originally grepped for the literal
    # `b.loc[~_live, "x"] = ""` and so went red when clear-only was replaced by
    # derive-from-pinned-original -- a rewrite that keeps the clearing and ADDS the restore.
    # A test that fails on a strictly better implementation is testing the spelling.
    import numpy as _np
    run = _conf_block()
    b = _conf_row(481.0)
    b["ltp"] = 489.0                                  # walked out of the zone
    r = run(b).iloc[0]
    assert r["sr_conf"] == "" and r["conf_kind"] == "" and r["_conf_side"] == ""
    assert not _np.isfinite(r["conf_gap"])


def test_a_row_that_left_the_zone_is_not_reported_as_being_at_the_level():
    """Same arithmetic refresh_prices runs: inside the band the flag lives, outside it dies."""
    import pandas as _pd
    for ltp, still_there in ((99.6, True), (95.0, False), (105.0, False)):
        gap = (ltp - 99.5) / 2.0                      # SUP: price above the level
        assert bool(0 <= gap <= config.SR_CONF_NEAR_ATR) is still_there, ltp


def test_third_tab_is_named_for_what_it_holds_in_each_mode():
    """Splitting on the level, a row lands in the third tab only because price LEFT the zone —
    calling that 'No side' would be wrong twice: it had a side, and the reason it is there is
    the thing worth reading."""
    dash = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = dash.index("def _struct_panel")
    body = dash[i:dash.index("        _struct_panel()", i)]
    assert '_lbl_n = ("⚪ left the level" if _by_level else "⚪ No side")' in body         or "left the level" in body
    assert "walked off" in body or "walked off the level" in body


# ─────────────────────────────────────────────────────────────────────────────────────
# SCOPE: "current list" vs "whole universe"
# Reported live as "both options show the same table". They did, and correctly: measured on
# a 254-name board with no other filter active, both modes returned the SAME 74 names --
# narrowing a list that is already the whole universe IS scanning the whole universe. What
# was missing was the board SAYING so, and a cap that could make the superset return fewer.
# ─────────────────────────────────────────────────────────────────────────────────────

def _load_quality_filter():
    """Lift _quality_filter out of the dashboard so the branches can be exercised directly."""
    import textwrap
    import pandas as _pd
    import numpy as _np
    from eqbtst import mtf as _mtf
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("            def _quality_filter(")
    j = src.index("            light, _setup_on, _room_on, _n_setup", i)
    ns = {"pd": _pd, "np": _np, "mtf": _mtf}
    exec(textwrap.dedent(src[i:j]), ns)
    return ns["_quality_filter"]


def _qf_frame():
    import pandas as _pd
    import numpy as _np
    return _pd.DataFrame({
        "symbol": ["A", "B", "C", "D"],
        "setup":  ["WITH-TREND CONTINUATION", "RANGE-BOUND", "FALSE-BREAK TRAP", "RANGE-BOUND"],
        "side":   ["LONG", "SHORT", "LONG", "-"],
        "big_gap": [_np.inf, 0.7, 0.2, 1.4],
    })


def test_quality_filter_all_is_a_true_noop():
    """`All`/`All` must not drop a row or claim a cut. Whole-universe mode forces exactly this
    pair, so any accidental cut here would silently narrow the mode that promises not to."""
    qf = _load_quality_filter()
    df = _qf_frame()
    out, s_on, r_on, n_s = qf(df, "All", "All")
    assert len(out) == len(df) and not s_on and not r_on and n_s == len(df)


def test_quality_filter_reproduces_every_branch():
    qf = _load_quality_filter()
    df = _qf_frame()
    from eqbtst import mtf
    assert set(qf(df, "\U0001f3af Textbook only", "All")[0]["symbol"]) == {"A"}
    assert set(qf(df, "\U0001f7e2 Long-side setups", "All")[0]["symbol"]) == {"A", "C"}
    assert set(qf(df, "\U0001f534 Short-side setups", "All")[0]["symbol"]) == {"B"}
    _traps = set(df[df["setup"].isin(mtf.AVOID_TAGS)]["symbol"])
    assert _traps, "fixture must contain a trap or the branch is untested"
    assert set(qf(df, "\U0001faa4 Exclude traps", "All")[0]["symbol"]) == set(df["symbol"]) - _traps
    # room legs partition the big_gap line: >=1 has room, 0.5-1 tight, <0.5 capped
    assert set(qf(df, "All", "\u2705 Has room")[0]["symbol"]) == {"A", "D"}
    assert set(qf(df, "All", "\u26a0 Tight")[0]["symbol"]) == {"B"}
    assert set(qf(df, "All", "\U0001f9f1 Capped")[0]["symbol"]) == {"C"}


def test_quality_filter_flags_which_stage_cut():
    """The funnel attributes each cut to a named stage; a room cut must never read as a setup
    cut, or an empty board becomes undiagnosable."""
    qf = _load_quality_filter()
    _, s_on, r_on, _ = qf(_qf_frame(), "All", "\u2705 Has room")
    assert r_on and not s_on


def test_shadow_chain_uses_the_REQUESTED_filters_not_the_overridden_ones():
    """Whole-universe mode sets _setup_f/_room_f to "All" so the live chain stops cutting. The
    shadow that reports "N were hidden by your other filters" must therefore read the SAVED
    _setup_f_req/_room_f_req -- feeding it the overridden values would make the shadow equal
    the universe and report 0 hidden names forever, i.e. exactly the bug it exists to explain."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("        if _P and _sr_universe:")
    blk = src[i:src.index("_sr_new = int(", i)]
    assert "_setup_f_req, _room_f_req" in blk, blk
    assert "_quality_filter(_shadow, _setup_f, _room_f)" not in blk


def test_shadow_puts_back_every_filter_the_mode_overrode():
    """Each override announced in the funnel has to be re-applied by the shadow, or the delta
    over-reports: price band, setup, room, delivery, structure."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("        if _P and _sr_universe:")
    blk = src[i:src.index("_sr_new = int(", i)]
    for leg in ("price_filter(", "_quality_filter(", "_deliv_filter(", "_mtf_filter("):
        assert leg in blk, f"shadow does not re-apply {leg}"


def test_cap_ranks_by_confluence_when_the_sr_read_decides_the_list():
    """The 60-name enrich cap used to drop the overflow by TURNOVER. With the S/R filter on
    that let a name which qualified on the current list fall out of the whole universe -- a
    superset returning fewer names. Tightest confluence first instead."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("        _MAXE = 60")
    blk = src[i:src.index("capped = filtered.sort_values", i) + 120]
    assert '_cap_key, _cap_asc = "conf_gap", True' in blk
    assert "ascending=_cap_asc" in blk
    assert '_conf_f and "conf_gap" in filtered.columns' in blk


def test_identical_scopes_are_called_out_rather_than_left_silent():
    """A zero delta is the normal state when no other filter is set, and it is the state that
    reads as "the control is broken". It must be stated, not left to be inferred from two
    identical tables."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("if _sr_new == 0:")
    blk = src[i:i + 900]
    assert "_c.warning(" in blk, "a zero delta must be surfaced, not captioned quietly"
    assert "Current list" in blk


def test_census_band_cut_counts_only_the_band():
    """The census header claims "incl. N your price band hides". N was `len(_census) - len(light)`
    with `light` already past setup quality, the Upper-TF room filter and the S/R confluence
    filter — so with the S/R toggle on it read 218 on a board whose funnel said the band cut
    247 -> 112. It must be measured against `_n_band`, the count taken right after the band."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("_band_cut = ")
    blk = src[i:src.index("your price band hides", i)]
    assert "len(_census) - _n_band" in blk, blk
    assert "len(light)" not in blk, "band cut must not be measured against the filtered frame"


def test_empty_state_names_the_test_the_tab_actually_runs():
    """Splitting on the level, "No SHORT-side setup among the matches" describes a filter that
    is no longer running — nothing on that tab consults the structure side. It misleads in the
    expensive direction: it reads as "the setups dried up" when the true statement is "nothing
    is standing at a level right now"."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    for word in ("support both frames agree on", "resistance both frames agree on"):
        assert word in src, word
    # and the old wording must survive for the non-level split, which still is a side read
    assert "No SHORT-side setup among the matches" in src
    assert "No LONG-side setup among the matches" in src


def test_short_tab_discloses_that_the_level_alone_selected_it():
    """The tab used to require side == "SHORT" (direction- and regime-aware). The level split
    replaced that with "is price under a ceiling" — strictly less gated, on the side this
    board's own evidence is harshest about. That has to be stated, not left to be inferred."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("**Intraday short only")
    blk = src[i:i + 2600]
    assert "The LEVEL alone put these here" in blk
    assert "_by_level" in blk


def test_daily_and_weekly_frames_flag_the_hold_period_clash():
    """A ceiling read off 1D/1W bars is a multi-week thesis; the banner above it says square off
    before the close. Both are right, and they do not compose."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("**Intraday short only")
    blk = src[i:i + 2600]
    assert 'levels_tf in ("1D", "1W")' in blk
    assert "Frame check" in blk


# ─────────────────────────────────────────────────────────────────────────────────────
# THE LIVE FLAG IS DERIVED, NOT DESTROYED
# refresh_prices used to CLEAR sr_conf / conf_kind / _conf_side and never restore them, while
# `_conf_side` was simultaneously the tab classifier AND an input to the gap arithmetic. Three
# compounding failures came out of that one design fault; these pin all three.
# ─────────────────────────────────────────────────────────────────────────────────────

def _conf_block():
    """The confluence half of refresh_prices, executed straight from source (no network)."""
    import textwrap
    import numpy as _np
    import pandas as _pd
    from eqbtst import config as _cfg
    src = io.open("eqbtst/live.py", encoding="utf-8").read()
    i = src.index('    if "_conf_px" in b.columns:')
    j = src.index("    return _live_levels(b)", i)
    code = textwrap.dedent(src[i:j])

    def _run(b):
        ns = {"pd": _pd, "np": _np, "config": _cfg, "b": b}
        exec(code, ns)
        return ns["b"]
    return _run


def _conf_row(ltp, clock=True, side="SUP", lv=480.0, atr=10.0):
    import pandas as _pd
    return _pd.DataFrame([{
        "symbol": "T", "ltp": ltp, "_sr_atr": atr,
        "_conf_px": lv, "_conf_side": side, "conf_kind": "SHELF",
        "sr_conf": "SUP 480.00", "conf_gap": 0.10,
        "_conf_str0": "SUP 480.00", "_conf_side0": side, "_conf_kind0": "SHELF",
        "_conf_clock": clock, "entered": "09:15", "at": 481.0, "since%": 0.1, "at_bars": 3,
    }])


def test_the_flag_comes_back_when_price_does():
    """The old code only ever cleared, so the FIRST time a name left the zone it was stranded
    under "left the level" for the rest of the session however many times price returned —
    draining the directional tabs monotonically through the day on a board whose median
    flagged name spends only ~68% of the session's range inside the zone."""
    import numpy as _np
    run = _conf_block()
    b = _conf_row(481.0)
    for px in (481.0, 489.0, 481.5):        # on it, off it, back on it
        b["ltp"] = px
        b = run(b)
    r = b.iloc[0]
    assert _np.isfinite(r["conf_gap"]), "gap must be live again"
    assert r["_conf_side"] == "SUP", "the tab classifier must be restored"
    assert r["sr_conf"], "the level cell must be restored, not left blank beside a live gap"
    assert r["conf_kind"] == "SHELF"


def test_a_broken_support_never_re_reads_as_a_resistance():
    """`_conf_side` was blanked to mark "left the level" and then read back as an INPUT to the
    gap arithmetic, so the next tick evaluated a cleared SUPPORT with the RESISTANCE formula.
    Probed: price 0.40 ATR BELOW a broken shelf reported conf_gap 0.40 — a live-looking number
    on a floor that had just failed."""
    import numpy as _np
    run = _conf_block()
    b = _conf_row(481.0)
    for px in (489.0, 476.0):               # leaves upward, then breaks DOWN through it
        b["ltp"] = px
        b = run(b)
    assert not _np.isfinite(b.iloc[0]["conf_gap"]), "a broken support is not 'at' anything"
    assert b.iloc[0]["_conf_side"] == ""


def test_the_arrival_clock_dies_with_the_flag():
    """With the filter on, `entered`/`at`/`since%`/`at_bars` time the stay AT THE LEVEL, so a
    row that has left it was still reading "at level since 09:15" beside a blank level."""
    import pandas as _pd
    run = _conf_block()
    b = _conf_row(481.0)
    b["ltp"] = 489.0
    r = run(b).iloc[0]
    for c in ("entered", "at", "since%", "at_bars"):
        assert r[c] is None or _pd.isna(r[c]), f"{c} outlived the flag"


def test_the_footprint_clock_survives_when_the_filter_is_off():
    """With the filter OFF those same columns carry the validated BTST footprint trigger — a
    different event on a different clock. Clearing it would delete the board's one validated
    signal because an unrelated level moved."""
    run = _conf_block()
    b = _conf_row(489.0, clock=False)
    assert run(b).iloc[0]["entered"] == "09:15"


def test_add_setup_pins_the_originals_it_restores_from():
    """The restore is only possible because add_setup writes an immutable copy. If these ever
    stop being emitted the live path silently degrades back to clear-only."""
    src = io.open("eqbtst/live.py", encoding="utf-8").read()
    i = src.index('    b["sr_conf"], b["conf_gap"] = conf, conf_gap')
    blk = src[i:i + 1400]
    for c in ("_conf_str0", "_conf_side0", "_conf_kind0"):
        assert f'b["{c}"]' in blk, c


def test_gap_arithmetic_reads_the_pinned_side_not_the_displayed_one():
    src = io.open("eqbtst/live.py", encoding="utf-8").read()
    i = src.index('    if "_conf_px" in b.columns:')
    blk = src[i:src.index("    return _live_levels(b)", i)]
    assert "_side0" in blk and '_sup = _side0 == "SUP"' in blk
    assert '_sup = b["_conf_side"].astype(str) == "SUP"' not in blk, "reads the mutated field"


# ─────────────────────────────────────────────────────────────────────────────────────
# TWO NAMED LENSES, NOT A FILTER TOGGLE
# Only the S/R side ever had a name; the default read was literally "the table". That made
# the switch look like it narrows one list rather than swapping the question being asked.
# ─────────────────────────────────────────────────────────────────────────────────────

def test_both_lenses_are_named_on_screen():
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("_lens = (")
    blk = src[i:src.index("_c.toggle(", i)]
    assert "**Structure**" in blk, "the default read must be named, not left as 'the table'"
    assert "**Support / Resistance**" in blk
    assert "way" in blk and "where" in blk, "each lens must say WHICH question it answers"


def test_the_lens_line_distinguishes_all_three_states():
    """Structure alone / Structure-then-S-R / S-R alone. The middle one is a BLEND — S/R as
    the last cut in a chain that still runs the price band, Setup quality, Upper-TF and the
    structure boxes — and conflating it with the pure lens is what made the two scope options
    look identical when nothing else was narrowing the board."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("_lens = (")
    blk = src[i:src.index("_c.toggle(", i)]
    assert "not _conf_f" in blk and "_sr_universe" in blk, "must branch on BOTH controls"
    assert blk.count("Structure") >= 2, "structure is named in the off state AND the blend"


def test_the_toggle_says_rules_so_it_pairs_with_the_other_lens():
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    # ASCII-ONLY ANCHOR. dashboard.py stores this emoji as a \u escape in SOURCE, so
    # an assertion written with the interpreted character silently fails to match.
    assert 'Support / Resistance rules", key="mtf_conff"' in src


def test_the_tooltip_opens_by_naming_what_it_switches_FROM():
    """A reader at this control has no way to know the board they were already looking at is a
    named thing. Saying what the switch swaps FROM is half the explanation."""
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("_conf_help = (")
    head = src[i:i + 1800]
    assert "read two ways" in head
    assert "Structure rules" in head and "Support / Resistance rules" in head
    assert "pull against each other" in head, "the conflict is the point, not a caveat"


def test_resistance_must_have_rejected_price_at_least_once():
    """14 Dec 2026, Swing @2% / Either: ONGC, CHAMBLFERT, PNB, CGPOWER were served as 'SHORT ·
    at RESISTANCE' on levels built ONLY from swing lows — old floors price had just slipped
    under, never once turned down by. A ceiling needs >= 1 swing HIGH on the trade frame; a
    floor needs >= 1 swing LOW. A flip that HAS rejected a retest still counts."""
    # price 100 under a level at 100.5 built from lows only, on both frames -> not a ceiling
    txt, _ = _conf(_board([(100.5, 3)], [(100.5, 2)], side="SHORT", built="L"),
                   conf_any_side=True)
    assert "RES" not in txt
    # the same level after ONE rejection from below (3 lows + 1 high) -> a real flip
    b = _board([(100.5, 4)], [(100.5, 2)], side="SHORT", built="L")
    b.at[0, "sr_wallk1h"] = [(100.5, 4, 3, 1)]
    b.at[0, "sr_wallk4h"] = [(100.5, 3, 2, 1)]  # the 4h turned it down once too
    txt, _ = _conf(b, conf_any_side=True)
    assert "RES-flip 100.50" in txt and "3↓/1↑" in txt
    # mirror: a 'support' built only from swing highs it never bounced off -> not a floor
    txt, _ = _conf(_board([(99.5, 3)], [(99.5, 2)], built="H"), conf_any_side=True)
    assert "SUP" not in txt


def test_label_names_the_confirm_frames_own_level():
    """At a wide tolerance the confirm frame's level can sit up to 2% away (TATAPOWER: no 1D
    pivot near 329 at all). The label quotes it, so the gap is visible, not implied away."""
    txt, _ = _conf(_board([(99.5, 3)], [(98.2, 2)]), conf_tol_bps=200)
    assert "1h+4h 98.20" in txt


def test_confirm_frame_must_also_have_turned_price_the_same_way():
    """15 Dec 2026, BTST 1h x 4h: INDHOTEL was served SUP where every 4h pivot at the level
    was a swing HIGH (a 4h ceiling), JUBLFOOD/PAYTM RES where every 4h pivot was a LOW. Same
    price is not the same level: the confirm frame must have bounced price there too."""
    # 1h floor, 4h has the price but only as a ceiling -> no confluence, at any kind setting.
    for k in ("ANY", None):
        kw = {"conf_kind": k} if k else {}
        assert _conf(_board([(99.5, 3)], [(99.5, 2)], built_htf="H"), **kw)[0] == ""
    # 1h ceiling above price, 4h only lows there -> no RES.
    b = _board([(100.5, 3)], [(100.5, 2)], built="H", built_htf="L", side="SHORT")
    assert _conf(b)[0] == ""
    # A real 4h floor slightly further away is preferred over a nearer 4h ceiling-price.
    b = _board([(99.5, 3)], [(99.5, 2)])
    b[f"sr_wallk4h"] = [[(99.5, 2, 0, 2), (99.3, 2, 2, 0)]]
    txt = _conf(b)[0]
    assert "SUP 99.50" in txt and "1h+4h 99.30" in txt
