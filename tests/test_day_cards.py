"""Hover cards of the Rest of today / Tonight rows (eqbtst/day_cards.py) — they must repeat the rows' own rule."""
import datetime as dt
import re

import numpy as np
import pandas as pd

from eqbtst import day_cards as dc
from eqbtst import fut_outlook as fo
from eqbtst import opt_outlook as oo

DAY = dt.date(2026, 12, 18)


def _txt(h):
    return re.sub(" +", " ", re.sub("<[^>]+>", " ", h))


def _fut(px, start="09:16", oi=100000, prev=100.0, step=50):
    t = pd.date_range(f"{DAY} {start}", periods=len(px), freq="1min")
    return [{"t": x.isoformat(), "s": p, "F": {"2026-12-29": [p + 1, prev + 1, oi + step * i, step * i, 1],
                                              "2027-01-25": [p + 2, prev + 2, 50000, -20, 1]}}
            for i, (x, p) in enumerate(zip(t, px))]


def test_today_card_is_against_yesterdays_close():
    R = _fut([98 - i * 0.05 for i in range(60)])
    L = fo.live_read(R, DAY)
    h = dc.fut_today(L)
    b = L["bars"].iloc[-1]
    top = _txt(h[:h.index("Earlier checks")])
    assert f"101.0 → {b['fpx']:,.1f}" in top and "| short build-up | Bearish" in top and f"{b['do']:+,.0f}" in top
    assert "since yesterday's close" in top and "Dec +2,950 · Jan −20" in top and "OPTIONS" not in h
    assert h.count("<tr>") == 1 + dc.hh.EARLIER and "no futures check" in dc.fut_today({})


def test_btst_card_low_high_and_strength_add_up():
    px = [100, 110, 90, 95] + [104] * 40
    R = _fut(px)
    L = fo.live_read(R, DAY)
    h = _txt(dc.fut_btst(L, R))
    assert "90" in h and "110" in h and "0.70" in h and "strong | Bullish" in h      # (104 − 90) ÷ 20
    assert "no check yet" in dc.fut_btst(None, None)


def test_btst_follows_each_check_from_three_oclock():
    bars = list(pd.date_range(f"{DAY} 14:50", periods=4, freq="5min"))
    now = bars[-1]
    assert dc._shown(bars, [1, 1, 1, -1], now, True) == [1, 1, 1, -1]
    assert dc._shown(bars, [1, 1, 1, -1], now, False) == [1, 1, 1, 1]
    late = pd.Timestamp(f"{DAY} 14:58")                      # the 15:00 bar still runs at 14:58
    assert dc._shown(bars[:3], [1, 1, -1], late, True, clock=True)[-1] == 1
    assert dc._shown(bars[:3], [1, 1, -1], late, True)[-1] == -1
    assert dc._shown(bars, [1, -1, 1, 1], now, True)[1] == 1                       # before 15:00: 2 checks


def _opt(p, c):
    t = pd.date_range(f"{DAY} 11:00", periods=6, freq="5min")
    b = pd.DataFrame({"bar": t, "hm": t.strftime("%H:%M"), "nr": 1.0, "pcrd": (2 * p - 2 * c) / 100000})
    for z, s in oo.ZS:
        b[f"{z}_{s}_dd"], b[f"{z}_{s}_oi"] = float(p if s == "p" else c), 25000.0
        b[f"{z}_{s}_nd"], b[f"{z}_{s}_bd"] = 5.0, 100.0                             # its own price up 5%
    b.attrs["last_t"] = t[-1]
    return b


def test_options_box_follows_the_rows_rule_and_the_earlier_checks():
    from eqbtst import horizon_ladder as hl
    h = hl.opt_sheet(_opt(1000, 9000), True)                                       # no strikes known: the total alone
    assert "Total</b>: calls ahead 16.0%" in h and "Bearish" in h and "SHORT" in h and "LONG" not in h and "FUTURES" not in h
    assert "Neutral" in hl.opt_sheet(_opt(5000, 4000), True)
    b = _opt(1000, 9000)
    b.loc[5, "pcrd"] = np.nan
    assert "No options reading now" in hl.opt_sheet(b, True) and "no options check" in hl.opt_sheet(None, True)


def test_boxes_are_one_line_of_html():
    from eqbtst import horizon_ladder as hl
    R = _fut([98 - i * 0.05 for i in range(60)])
    L = fo.live_read(R, DAY)
    for h in (dc.fut_today(L), dc.fut_btst(L, R), hl.opt_sheet(_opt(1, 2), True, raw_late=True), dc.fut_today({}), dc.fut_btst({}, []),
              *hl.days_card().values()):
        assert "\n" not in h and h.count("<div") == h.count("</div>")
