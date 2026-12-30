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
    return re.sub("<[^>]+>", " ", h)


def _fut(px, start="09:16", oi=100000, prev=100.0, step=50):
    t = pd.date_range(f"{DAY} {start}", periods=len(px), freq="1min")
    return [{"t": x.isoformat(), "s": p, "F": {"2026-12-29": [p + 1, prev + 1, oi + step * i, step * i, 1],
                                              "2027-01-25": [p + 2, prev + 2, 50000, -20, 1]}}
            for i, (x, p) in enumerate(zip(t, px))]


def test_today_card_is_against_yesterdays_close():
    R = _fut([98 - i * 0.05 for i in range(60)])
    L = fo.live_read(R, DAY)
    h = _txt(dc.fut_today(L))
    b = L["bars"].iloc[-1]
    assert f"101.0 → {b['fpx']:,.1f}" in h and "short build-up →  SHORT" in h and f"{b['do']:+,.0f}" in h
    m = _txt(dc.month_today(R, DAY))
    assert "Dec  +2,950" in m and "Jan  -20" in m and "against yesterday's close" in m
    assert "no futures check" in dc.fut_today({}) and dc.month_today([], DAY) == ""


def test_btst_card_low_high_and_strength_add_up():
    px = [100, 110, 90, 95] + [104] * 40
    R = _fut(px)
    L = fo.live_read(R, DAY)
    h = _txt(dc.fut_btst(L, R))
    assert "90" in h and "110" in h and "0.70" in h and "strong →  LONG" in h      # (104 − 90) ÷ 20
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


def test_options_colours_follow_the_rows_rule_not_who_added():
    h = dc.opt_day(_opt(1000, 9000), False)
    assert "color:#ef9a9a'>+9.0k" in h and "color:#a5d6a7'>+1.0k" in h and "long build-up" in h
    assert "-16.0%" in h and "SHORT" in h and "LONG" not in h
    assert "FLAT" in dc.opt_day(_opt(5000, 4000), False)
    b = _opt(1000, 9000)
    b.loc[5, "pcrd"] = np.nan
    assert "not read" in dc.opt_day(b, False) and "no options check" in dc.opt_day(None, True)


def test_cards_are_one_line_of_html():
    R = _fut([98 - i * 0.05 for i in range(60)])
    L = fo.live_read(R, DAY)
    for h in (dc.today_card(L, R, _opt(1, 2), DAY), dc.btst_card(L, R, _opt(1, 2)),
              dc.today_card({}, [], None, DAY), dc.btst_card({}, [], None)):
        assert "\n" not in h and h.count("<div") == h.count("</div>") and "How this row is worked out" in h
