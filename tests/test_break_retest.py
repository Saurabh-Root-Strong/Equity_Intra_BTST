"""Break & retest side rule (mtf.htf_breaks / break_retest / live.add_setup) — offline.

User, 15 Dec 2026: a side needs the HIGHER frame to have closed >=2.5% through its box, and
price back at the broken level. IIFL was served SHORT on Swing while sitting on support with
nothing broken."""
import numpy as np
import pandas as pd

from eqbtst import live, mtf


def _bars(closes, spread=0.5):
    c = np.asarray(closes, float)
    return c + spread, c - spread, c


def _flat_then(last):
    """20 bars ranging 99..101 (ceiling 101.5 / floor 98.5 incl. spread), then `last` closes."""
    base = [100 + (1 if i % 2 else -1) for i in range(22)]
    return base + list(last)


def test_up_break_needs_a_close_2_5pct_past_the_ceiling():
    h, l, c = _bars(_flat_then([102.5]))              # ceiling 101.5 -> +0.99% only
    assert "up" not in mtf.htf_breaks(h, l, c)
    h, l, c = _bars(_flat_then([104.2]))              # +2.66%
    b = mtf.htf_breaks(h, l, c)["up"]
    assert abs(b["lvl"] - 101.5) < 1e-9 and b["clr"] >= 2.5 and b["age"] == 1 and not b["failed"]


def test_retest_zone_running_and_failed():
    h, l, c = _bars(_flat_then([104.2, 103.0]))
    b = mtf.htf_breaks(h, l, c)
    assert mtf.break_retest(b, 102.0, "1D")[0] == "UP"          # +0.5% from 101.5: retest
    d, why = mtf.break_retest(b, 105.0, "1D")                    # +3.4%: running
    assert d is None and "running" in why
    d, why = mtf.break_retest(b, 99.0, "1D")                     # back inside by 2.5%
    assert d is None and "back inside" in why
    h, l, c = _bars(_flat_then([104.2, 100.0]))                  # a CLOSE back inside > 1%
    b = mtf.htf_breaks(h, l, c)
    d, why = mtf.break_retest(b, 102.0, "1D")
    assert d is None and "failed" in why


def test_down_break_mirrors():
    h, l, c = _bars(_flat_then([95.9]))                         # floor 98.5 -> 2.64% under
    b = mtf.htf_breaks(h, l, c)
    assert b["dn"]["clr"] >= 2.5
    assert mtf.break_retest(b, 98.0, "1W")[0] == "DOWN"
    d, why = mtf.break_retest(mtf.htf_breaks(*_bars(_flat_then([100.0]))), 99.0, "1W")
    assert d is None and why.startswith("no 1W break")


def test_old_break_beyond_the_recent_window_does_not_count():
    h, l, c = _bars(_flat_then([104.2] + [104.0] * mtf.BRK_RECENT))
    assert "up" not in mtf.htf_breaks(h, l, c)


def _row(htf, ltf, brk, ltp, hs="TREND_DOWN", ls="TREND_DOWN"):
    r = {"symbol": "X", "ltp": ltp, f"s{htf}": hs, f"s{ltf}": ls, f"brk_{htf}": brk}
    for tf in (htf, ltf, "1W"):
        r[f"box_h{tf}"], r[f"box_l{tf}"], r[f"box_n{tf}"] = 120.0, 99.0, 20
    return pd.DataFrame([r])


def test_swing_short_without_a_break_goes_to_no_side_IIFL():
    brk = mtf.htf_breaks(*_bars(_flat_then([100.0])))
    out = live.add_setup(_row("1D", "4h", brk, 99.2), ltf="4h", htf="1D")
    assert out["side"].iloc[0] == "—"
    assert "no 1D break" in out["edge"].iloc[0]


def test_swing_break_and_retest_takes_the_side_and_tag():
    brk = mtf.htf_breaks(*_bars(_flat_then([104.2])))
    out = live.add_setup(_row("1D", "4h", brk, 102.0, hs="RANGE", ls="RANGE"), ltf="4h", htf="1D")
    assert out["side"].iloc[0] == "LONG" and out["setup"].iloc[0] == mtf.BRK_TAG
    assert "broke the ceiling" in out["edge"].iloc[0]


def test_btst_long_into_an_unbroken_4h_ceiling_waits():
    # JUBLFOOD 15 Dec: 4h ceiling ~434 never broken, price 429 -> served LONG; now No side
    flat = mtf.htf_breaks(*_bars(_flat_then([100.0])))
    out = live.add_setup(_row("4h", "1h", flat, 100.5, hs="TREND_UP", ls="TREND_UP"), ltf="1h", htf="4h")
    assert out["side"].iloc[0] == "—" and "no 4h break" in out["edge"].iloc[0]
    brk_up = mtf.htf_breaks(*_bars(_flat_then([104.2])))
    out = live.add_setup(_row("4h", "1h", brk_up, 102.0, hs="RANGE", ls="RANGE"), ltf="1h", htf="4h")
    assert out["setup"].iloc[0] == mtf.BRK_TAG and out["side"].iloc[0] == "LONG"


def test_positional_and_intraday_ruled():
    brk_up = mtf.htf_breaks(*_bars(_flat_then([104.2])))
    out = live.add_setup(_row("1W", "1D", brk_up, 102.0, hs="RANGE", ls="RANGE"), ltf="1D", htf="1W")
    assert out["setup"].iloc[0] == mtf.BRK_TAG and out["side"].iloc[0] == "LONG"
    # a Positional long with nothing broken (trend only) waits
    flat = mtf.htf_breaks(*_bars(_flat_then([100.0])))
    out = live.add_setup(_row("1W", "1D", flat, 100.5, hs="TREND_UP", ls="TREND_UP"), ltf="1D", htf="1W")
    assert out["side"].iloc[0] == "—" and "no 1W break" in out["edge"].iloc[0]
    assert mtf.BRK_RULE.get("4h") == {"UP", "DOWN"}        # BTST: user's rule, ~neutral overnight
    assert mtf.BRK_RULE.get("1h") == {"UP", "DOWN"}        # Intraday: ruled both ways


def test_board_without_the_read_keeps_the_tag_side():
    out = live.add_setup(_row("1D", "4h", None, 99.2), ltf="4h", htf="1D")
    assert out["side"].iloc[0] == "SHORT"
