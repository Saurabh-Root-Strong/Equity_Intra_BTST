"""Likely close in Rest of today (eqbtst/close_range.py)."""
import datetime as dt
import re

import numpy as np
import pandas as pd
import pytest

from eqbtst import close_range as cr
from eqbtst import horizon_ladder as hl

DAY = dt.date(2026, 12, 28)


def T(hm, day=DAY):
    return pd.Timestamp(f"{day} {hm}")


def _in(hm="13:25", u=63085.55, iv=14.27, prim="2026-12-29", day=DAY, iv_at=None):
    b = pd.DataFrame({"bar": [T(iv_at or hm, day)], "atm_iv": [iv]})
    return [(T(hm, day), u)], {"b": b, "prim": prim}, day, T(hm, day)


CHAIN = {"k": [[float(k)] + [1.0] * 16 for k in range(60000, 66100, 100)]}


def test_the_users_screen_28_dec_13_25():
    r = cr.read(*_in())
    assert (round(r["lo"]), round(r["hi"])) == (62802, 63369)                # last reading that day 63,344.6: inside
    assert "Likely close" in cr.line(r) and "(80 in 100)" in cr.line(r)
    assert np.isclose(r["hi"] - r["u"], r["u"] - r["lo"])                    # no side


def test_narrows_through_the_day_but_never_under_the_auction_jump():
    w = [cr.read(*_in(hm))["w"] for hm in ("09:20", "11:00", "13:00", "15:00", "15:15", "15:28")]
    assert all(a > b for a, b in zip(w[:5], w[1:5])) and w[4] == w[5] == cr.JUMP
    assert cr.read(*_in(prim=DAY.isoformat()))["w"] > cr.read(*_in())["w"]    # the contract's last day
    assert cr.read(*_in(prim=DAY))["w"] == cr.read(*_in(prim=DAY.isoformat()))["w"]


def test_chances_are_even_at_the_index_and_match_the_range():
    r = cr.read(*_in())
    c = lambda k: cr.chance_above(k, r["u"], r["w"])                          # noqa: E731
    assert c(r["u"]) == 0.5 and np.isclose(c(r["hi"]), 0.1) and np.isclose(c(r["lo"]), 0.9)
    v = [c(k) for k in range(60000, 66100, 100)]
    assert all(a >= b for a, b in zip(v, v[1:])) and 0 < v[-1] < v[0] < 1


@pytest.mark.parametrize("args, why", [
    (_in("09:16"), "starts at 09:20"),
    (_in(iv=np.nan), "no option volatility"),
    (_in(iv=0.0), "no option volatility"),
    (_in(iv=140.0), "looks wrong"),
    (_in(iv=1.4), "looks wrong"),
    (_in("13:25", iv_at="12:40"), "no option volatility"),
    (_in(day=dt.date(2026, 7, 31)), "before 3 Aug 2026"),
    (([], {}, DAY, T("13:25")), "no fresh index"),
    ((_in()[0], {}, DAY, T("13:25")), "no option volatility"),
    ((_in()[0], None, DAY, T("13:25")), "no option volatility"),
    ((_in()[0], _in()[1], DAY, T("13:36")), "no fresh index"),
])
def test_when_it_cannot_be_said_the_cell_is_empty_and_the_card_says_why(args, why):
    r = cr.read(*args)
    assert cr.line(r) == "" and why in r["why"] and why in cr.card(r, CHAIN)


def test_nothing_after_the_close():
    r = cr.read(*_in("15:29"))
    assert r == {} and cr.line(r) == "" == cr.card(r, CHAIN)


def test_card_lists_a_few_strikes_until_15_00_only():
    c = cr.card(cr.read(*_in()), CHAIN)
    assert "\n" not in c and "63,100" in c and "61,000" not in c and "names no side" in c
    rows = [re.findall(r">(\d+)</td>", x) for x in c.split("Closes ")[1:]]
    assert 3 <= len(rows[0]) <= 10 and all(int(a) + int(b) == 100 for a, b in zip(*rows))
    late = cr.card(cr.read(*_in("15:00")), CHAIN)
    assert "LIKELY CLOSE" in late and "Closes above" not in late
    for bad in (None, {}, {"k": None}, {"k": [[], [None], ["x"]]}):
        assert "LIKELY CLOSE" in cr.card(cr.read(*_in()), bad)


@pytest.mark.parametrize("u, step", [(13900.0, 25), (25280.0, 50), (28000.0, 50), (63085.0, 100)])
def test_every_index_gets_a_short_list_of_its_own_strikes(u, step):
    ch = {"k": [[k] for k in np.arange(u // 1000 * 1000 - 4000, u + 4000, step)]}
    for hm in ("09:20", "13:25", "14:59"):
        r = cr.read(*_in(hm, u))
        ks = cr.strikes_near(ch, r)
        assert 2 <= len(ks) <= 10 and min(ks) < u < max(ks) and all(k % step == 0 for k in ks)


def test_the_line_sits_in_rest_of_today_only():
    r = cr.read(*_in())
    blank = hl._blank("x")
    far = [hl.Far(n, "c", "reads", False, blank, blank, e) for n, e in ((hl.dc.TODAY, cr.line(r)), (hl.dc.BTST, ""))]
    h = hl.table([], T("13:25"), [], {hl.dc.TODAY: {"name": cr.card(r, CHAIN)}}, far)
    cell = h[h.index(f"<b>{hl.dc.TODAY}"):h.index("ldcard'>")]
    assert "Likely close" in cell and h.count("Likely close") == 1 and "\n" not in h
    assert hl.Far("n", "c", "r", False, blank, blank).extra == ""             # Index Management's rows are unchanged
