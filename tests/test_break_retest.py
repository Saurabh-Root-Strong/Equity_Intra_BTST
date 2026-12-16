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


def test_a_dividend_drop_is_not_a_floor_break(monkeypatch):
    """A 3.5% payout on a name sitting on its floor (ONGC/COALINDIA/PSU banks) used to read as
    a >=2.5% breakdown and serve a SHORT 'retest'. Back-adjusted, it is no break at all."""
    closes = _flat_then([95.2, 95.4])                           # ex-date = first of the two
    ts = pd.date_range("2026-10-01", periods=len(closes), freq="B")
    h, l, c = _bars(closes)
    fr = pd.DataFrame({"ts": ts, "open": c, "high": h, "low": l, "close": c})
    ex = ts[len(closes) - 2]
    monkeypatch.setattr(live, "_dividends", lambda: {"XYZ": [(ex, 3.45)]})
    raw = mtf.htf_breaks(fr["high"], fr["low"], fr["close"])
    assert "dn" in raw and mtf.break_retest(raw, 96.5, "1D")[0] == "DOWN"   # the old fake
    adj = live._div_adjust(fr, "XYZ")
    b = mtf.htf_breaks(adj["high"], adj["low"], adj["close"])
    assert "dn" not in b, "a dividend must not read as a floor break"
    assert adj["close"].iloc[-1] == fr["close"].iloc[-1]          # ex-date bars untouched
    assert live._div_adjust(fr, "OTHER") is fr                     # no payout -> same object
    # an ex-date outside the frame changes nothing
    monkeypatch.setattr(live, "_dividends", lambda: {"XYZ": [(ts[0] - pd.Timedelta(days=30), 3.45)]})
    assert live._div_adjust(fr, "XYZ") is fr


def test_results_inside_the_hold_are_flagged_on_the_row(monkeypatch):
    import datetime as dt
    ev = pd.DataFrame({"symbol": ["X"], "date": [dt.date.today() + dt.timedelta(days=2)]})
    monkeypatch.setattr(live, "_EVT", {"at": 1e18, "df": ev})       # never stale in the test
    brk = mtf.htf_breaks(*_bars(_flat_then([95.9])))
    out = live.add_setup(_row("1D", "4h", brk, 98.0, hs="RANGE", ls="RANGE"), ltf="4h", htf="1D")
    assert out["side"].iloc[0] == "SHORT" and "RESULTS" in out["edge"].iloc[0]   # 2d < 7d hold
    out = live.add_setup(_row("1h", "15m", brk, 98.0, hs="RANGE", ls="RANGE"), ltf="15m", htf="1h")
    assert "RESULTS" not in out["edge"].iloc[0]                                  # intraday: today only


def test_range_breaks_and_pullback_keep_their_side_with_the_rule_note():
    """User, 16 Dec 2026: RANGE-TOP BREAK, RANGE-FLOOR BREAK and PULLBACK vs HTF also go on
    the LONG / SHORT tabs. They keep their tag's side; the row still says the HTF level is
    unbroken. Other tags with nothing broken (continuation, extended) still wait."""
    flat = mtf.htf_breaks(*_bars(_flat_then([100.0])))
    cases = [("RANGE", "BREAKOUT_UP", 118.0, "RANGE-TOP BREAK", "LONG"),
             ("RANGE", "BREAKOUT_DOWN", 100.0, "RANGE-FLOOR BREAK", "SHORT"),
             ("TREND_UP", "TREND_DOWN", 110.0, "PULLBACK vs HTF", "LONG")]
    for htf, ltf in (("4h", "1h"), ("1D", "4h"), ("1h", "15m")):
        for hs, ls, ltp, tag, side in cases:
            out = live.add_setup(_row(htf, ltf, flat, ltp, hs=hs, ls=ls), ltf=ltf, htf=htf)
            assert out["setup"].iloc[0] == tag, (htf, tag, out["setup"].iloc[0])
            assert out["side"].iloc[0] == side, (htf, tag)
            assert f"no {htf} break" in out["edge"].iloc[0]
    assert mtf.BRK_TAG not in mtf.BRK_KEEP_TAGS
    assert "WITH-TREND CONTINUATION" not in mtf.BRK_KEEP_TAGS
    out = live.add_setup(_row("4h", "1h", flat, 100.5, hs="TREND_UP", ls="TREND_UP"), ltf="1h", htf="4h")
    assert out["side"].iloc[0] == "—"                       # EXTENDED, nothing broken: waits
