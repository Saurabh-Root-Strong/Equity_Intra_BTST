"""Hover cards of the bucket trade horizon tables (eqbtst/bucket_cards.py) and their switch's place."""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd
import pytest

from eqbtst import bucket_cards as bc
from eqbtst import bucket_horizon as bh
from eqbtst import index_mgmt as im

DAY = dt.date(2026, 12, 18)
MEM = ["A", "B"]


def _book(n=186, seed=3, drop=None):
    """A noisy session, readings every 2 min 09:16–15:26; `drop` = (from, to) with nothing read."""
    ts = [pd.Timestamp(f"{DAY} 09:16") + pd.Timedelta(minutes=2 * i) for i in range(n)]
    rng = np.random.default_rng(seed)
    walk = lambda k: rng.normal(0, k, n).cumsum() / 2                                       # noqa: E731
    fr = lambda v: pd.DataFrame({s: v for s in MEM}, index=ts)                              # noqa: E731
    oi, ce, pe = walk(3), walk(4), walk(4)
    book = {"ser": {"oi": fr(oi), "gross": fr(1000 + oi), "px": fr(walk(.05))}, "zce": fr(ce), "zpe": fr(pe), "cp": fr(ce - pe),
            "quad": {c: fr(walk(1)) for c in im._QCOLS},
            "last": {s: {"C": {"2026-12-29": 1000.0}, "P": {"2026-12-29": 1000.0}, "vs": 0.5} for s in MEM}}
    if drop:
        keep = lambda f: f[[not drop[0] <= f"{t:%H:%M}" <= drop[1] for t in f.index]]       # noqa: E731
        book = {k: keep(v) if isinstance(v, pd.DataFrame) else {c: keep(f) for c, f in v.items()} if k != "last" else v
                for k, v in book.items()}
    return book


def _cut(book, t):
    cut = lambda f: f[f.index <= t]                                                         # noqa: E731
    return {k: cut(v) if isinstance(v, pd.DataFrame) else {c: cut(f) for c, f in v.items()} if k != "last" else v
            for k, v in book.items()}


def _at(book, hm, half=True, expiry=False):
    book = _cut(book, pd.Timestamp(f"{DAY} {hm}"))
    now = book["cp"].index[-1]
    fr = bh.readings(book, MEM, {}, None)
    b = bh.opt_reads(bh.bucket_bars(fr), bh.option_book(book, MEM))
    rows = bh.bucket_rows(b, book, MEM, now, False, {"err": "x"}, None, "top", expiry=expiry, half=half)
    return rows, bc.cards(b, fr, book, MEM, now, half, expiry)


def _lines(card, half):
    """The cells (text) of a card's futures (0) or options (1) table."""
    g = re.search(r"<table.*?</table>", card.split("<b>OPTIONS</b>")[half])
    return [[re.sub("<.*?>", "", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", r)]
            for r in re.findall(r"<tr>(.*?)</tr>", g[0])[1:]] if g else []


@pytest.mark.parametrize("seed,drop", [(3, None), (8, None), (5, ("12:00", "12:40"))])
def test_newest_line_is_what_the_row_shows(seed, drop):
    book = _book(seed=seed, drop=drop)
    n = 0
    for hm in ("09:32", "09:50", "10:20", "11:34", "12:46", "13:22", "14:58", "15:02", "15:22"):
        rows, cards = _at(book, hm)
        assert set(cards) == {r["h"] for r in rows[:4]}
        for r in rows[:4]:
            for i, k in enumerate(("fut", "opt")):
                ls = _lines(cards[r["h"]], i)
                assert (ls[0][-1] if ls and ls[0][-1] != "not read" else None) == r[k]["stance"], (hm, r["h"], k)
                assert len(ls) <= 5
                n += bool(ls)
    assert n > 55


def test_option_sides_add_up_and_day_legs_match():
    num = lambda s: float(re.search(r"([+−])₹([\d,]+)", s).expand(r"\1\2").replace("−", "-").replace(",", ""))     # noqa: E731
    _rows, cards = _at(_book(), "13:20")
    for h in bh.WINDOWS:
        for c in _lines(cards[h], 1):
            assert num(c[2]) - num(c[3]) == pytest.approx(num(c[4]), abs=1.01)
    for c in _lines(cards[bh.ROWS[1]], 1):
        assert num(c[2]) - num(c[1]) == pytest.approx(num(c[3]), abs=1.01)


def test_flat_names_the_line_it_stayed_under_and_never_says_build_up():
    w = lambda st, dl, dp: bc._why(st, dl, dp, 2000.0, bh.F60_OI, bh.PX_FLOOR)              # noqa: E731
    assert w("", 1.0, 0.5) == "OI change too small" and w("", 50.0, 0.01) == "price move too small"
    assert w("", 1.0, 0.01) == "price move and OI change too small"
    assert w("SB", 50.0, -0.5) == "price down · live OI up"
    _rows, cards = _at(_book(), "13:20")
    assert not any("build-up" in c or "covering" in c or "\n" in c for c in cards.values())


def test_expiry_day_and_switch_off_and_no_data():
    _rows, cards = _at(_book(), "13:20", half=False, expiry=True)
    assert bh.HALF not in cards and len(cards) == 3
    assert all("not read today: stock F&O expiry day" in c and not _lines(c, 1) for c in cards.values())
    assert bc.cards(pd.DataFrame(), pd.DataFrame(), {}, MEM, None, True, False) == {}


def test_a_card_that_fails_leaves_the_plain_hover(monkeypatch):
    monkeypatch.setattr(bc, "fut_day", lambda *a: 1 / 0)
    rows, cards = _at(_book(), "13:20")
    assert bh.ROWS[1] not in cards and len(cards) == 3
    out = []
    st = type("S", (), {"markdown": lambda self, h, **k: out.append(h)})()
    bh._table(st, "Top 10", MEM, rows, "#000", cards)
    assert out[0].count("class='fncard'") == 3 and "title='Futures: the day so far" in out[0]


def test_one_switch_in_the_first_tables_header(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(im, "_screen_book", lambda snap: {})
    monkeypatch.setattr(bh, "since_path", lambda *a: [])
    monkeypatch.setattr(bh, "AUTO_BUILD", False)
    monkeypatch.setattr(bh, "AUTO_READ", False)

    def app():
        import datetime as dt
        import streamlit as st
        from eqbtst import bucket_horizon as bh
        bh.render(st.expander("x"), {"day": dt.date(2026, 12, 18), "code": "NIFTY"}, ["Top", "Rest"], {"Top": ["A"], "Rest": ["B"]})
    at = AppTest.from_function(app, default_timeout=30).run()
    assert not at.exception and len(at.toggle) == 1
    tables = [m.value for m in at.markdown if "bhwrap" in m.value]
    assert len(tables) == 2 and [f"height:{bc.HEAD_PX}px" in t for t in tables] == [True, False]
    assert ["<style>" in t for t in tables] == [True, False] and not any(bh.HALF in t for t in tables)
    at.toggle[0].set_value(True).run()
    assert not at.exception and all(bh.HALF in m.value for m in at.markdown if "bhwrap" in m.value)
