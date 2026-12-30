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


def _at(book, hm, expiry=False):
    book = _cut(book, pd.Timestamp(f"{DAY} {hm}"))
    now = book["cp"].index[-1]
    fr = bh.readings(book, MEM, {}, None)
    b = bh.opt_reads(bh.bucket_bars(fr), bh.option_book(book, MEM))
    rows = bh.bucket_rows(b, book, MEM, now, False, {"err": "x"}, None, "top", expiry=expiry)
    return rows, bc.cards(b, fr, book, MEM, now, rows, expiry)


def _lines(card, half):
    """The cells (text) of the earlier checks in a row's futures (0) or options (1) box."""
    g = re.search(r"<table.*?</table>", card[("fut", "opt")[half]])
    return [[re.sub("<.*?>", "", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", r)]
            for r in re.findall(r"<tr>(.*?)</tr>", g[0])[1:]] if g else []


@pytest.mark.parametrize("seed,drop", [(3, None), (8, None), (5, ("12:00", "12:40"))])
def test_newest_line_is_what_the_row_shows(seed, drop):
    book = _book(seed=seed, drop=drop)
    n = 0
    for hm in ("09:32", "09:50", "10:20", "11:34", "12:46", "13:22", "14:58", "15:02", "15:22"):
        rows, cards = _at(book, hm)
        assert set(cards) == set(bh.ORDER)
        for r in rows[:8]:
            for i, k in enumerate(("fut", "opt")):
                box = cards[r["h"]][k]
                read = {"Bullish": "LONG", "Bearish": "SHORT", "Neutral": "FLAT"}.get(
                    (re.findall(r">(Bullish|Bearish|Neutral)</b>", box.split("Earlier checks")[0]) or [None])[-1])
                still = re.search(r"Stance still <b[^>]*>(\w+)<", box)
                assert (still[1] if still else read) == r[k]["stance"], (hm, r["h"], k)
                assert len(_lines(cards[r["h"]], i)) <= 4 and {"fut": "OPTIONS", "opt": "FUTURES"}[k] not in box
                n += read is not None
    assert n > 100


def test_option_sides_add_up_and_day_legs_match():
    num = lambda s: float(re.search(r"([+−])₹([\d,]+)", s).expand(r"\1\2").replace("−", "-").replace(",", ""))     # noqa: E731
    _rows, cards = _at(_book(), "13:20")
    for h in (*bh.WINDOWS, bh.ROWS[1]):
        for c in _lines(cards[h], 1):
            d = num(c[2]) - num(c[1])
            assert abs(d) == pytest.approx(num(c[3]), abs=1.01) and (abs(d) < 1.01 or c[3].startswith("puts" if d > 0 else "calls"))


def test_flat_names_the_line_it_stayed_under_and_never_says_build_up():
    w = lambda st, dl, dp: bh.why(st, dl, dp, 2000.0, bh.F60_OI, bh.PX_FLOOR)              # noqa: E731
    assert w("", 1.0, 0.5) == "OI change too small" and w("", 50.0, 0.01) == "price move too small"
    assert w("", 1.0, 0.01) == "price move and OI change too small"
    assert w("SB", 50.0, -0.5) == "price down · live OI up"
    _rows, cards = _at(_book(), "13:20")
    assert not any("build-up" in c or "covering" in c or "\n" in c for x in cards.values() for c in x.values())


def test_expiry_day_and_no_data():
    rows, cards = _at(_book(), "13:20", expiry=True)
    assert len(cards) == 9
    assert all("not read today: stock F&O expiry day" in cards[h]["opt"] and  not _lines(cards[h], 1) for h in bh.ORDER[:8])
    assert all("drains all day" in cards[h]["fut"] for h in bh.ORDER[:7])
    none = bc.cards(pd.DataFrame(), pd.DataFrame(), {}, MEM, None, rows, False)
    assert [h for h, c in none.items() if c] == [bh.ROWS[3]]


def test_zones_and_earlier_days_are_on_the_card_not_in_the_cell():
    book = _book()
    fr = bh.readings(book, MEM, {}, None)
    b = bh.opt_reads(bh.bucket_bars(fr), bh.option_book(book, MEM))
    now = b["bar"].iloc[-1]
    rows = bh.bucket_rows(b, book, MEM, now, False, None, None, "top")
    r = next(x for x in rows if x["h"] == bh.ROWS[1])
    r["fut"].update(zones="<div>Res: 1</div>", held="on earlier days …")
    c = bc.cards(b, fr, book, MEM, now, rows, False)
    assert "Res: 1" in c[bh.ROWS[1]]["fut"] and "On earlier days …" in c[bh.ROWS[1]]["fut"]
    assert "ldz" not in c[bh.ROWS[1]]["opt"] and "ldz" not in c[bh.ROWS[0]]["fut"]
    out = []
    bh._table(type("S", (), {"markdown": lambda self, h, **k: out.append(h)})(), "Top", MEM, rows, "#000", {}, [], now, False)
    assert "Res: 1" not in out[0] and "on earlier days" not in out[0]


def test_a_box_that_fails_leaves_the_others(monkeypatch):
    monkeypatch.setattr(bc, "fut_day", lambda *a: 1 / 0)
    _rows, cards = _at(_book(), "13:20")
    assert set(cards[bh.ROWS[1]]) == {"opt"} and set(cards[bh.ROWS[0]]) == {"fut", "opt"}


def test_page_draws_one_table_per_bucket_and_no_switch(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(im, "_screen_book", lambda snap: _book())
    monkeypatch.setattr(bh, "since_path", lambda *a: [])
    monkeypatch.setattr(bh, "AUTO_BUILD", False)
    monkeypatch.setattr(bh, "AUTO_READ", False)
    monkeypatch.setattr(bh, "_read_words", lambda day: {"err": "test: DCM not read"})

    def app():
        import datetime as dt
        import streamlit as st
        from eqbtst import bucket_horizon as bh
        bh.render(st.expander("x"), {"day": dt.date(2026, 12, 18), "code": "NIFTY", "oi_tape": [{"t": "2026-12-18T15:26:00"}]},
                  ["Top", "Rest"], {"Top": ["A"], "Rest": ["B"]})
    at = AppTest.from_function(app, default_timeout=30).run()
    assert not at.exception and not at.toggle
    tables = [m.value for m in at.markdown if "ldtab" in m.value]
    assert len(tables) == 2 and ["st-key-bucket_box_" in t for t in tables] == [True, False]
    assert all(h in t and "class='ldcard'" not in t and t.count("class='ldtip'") > 27 for t in tables for h in bh.ORDER)
