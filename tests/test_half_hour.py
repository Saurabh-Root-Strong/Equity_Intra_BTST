"""The 'Next 30 min – 1 hour' row and the worked-out hover card (eqbtst/half_hour.py)."""
import datetime as dt

import numpy as np
import pandas as pd

from eqbtst import fno_master as fm
from eqbtst import fut_outlook as fo
from eqbtst import half_hour as hh
from eqbtst import opt_outlook as oo

DAY = dt.date(2026, 12, 18)


def _bars(px, oi, nfr=None):
    t = pd.date_range(f"{DAY} 09:20", periods=len(px), freq="5min")
    return pd.DataFrame({"bar": t, "fpx": np.array(px, float), "oi": np.array(oi, float),
                         "nfr": np.ones(len(px)) if nfr is None else nfr})


def _L(b, now=None):
    return {"bars": b, "now": pd.Timestamp(now) if now else b["bar"].iloc[-1]}


def test_compares_with_exactly_30_minutes_ago():
    b = _bars(range(100, 112), range(100000, 101200, 100))
    x = hh.fut_sides(b)
    assert (x["bar"] - x["bar0"] == pd.Timedelta(minutes=30)).all() and f"{x['bar'].iloc[0]:%H:%M}" == "09:50"
    assert (x["dp"] == 6).all() and (x["doi"] == 600).all() and set(x["side"]) == {1}


def test_four_readings_and_the_oi_floor():
    def side(dp, doi, oi=100000):
        return hh.fut_sides(_bars([100] * 6 + [100 + dp], [oi] * 6 + [oi + doi]))["side"].iloc[-1]
    assert side(5, 200) == 1 and side(5, -200) == 1 and side(-5, 200) == -1 and side(-5, -200) == -1
    assert side(5, 40) == 0 and side(5, 60) == 1                    # floor 0.05% of 100,000 = 50 contracts
    assert side(0, 500) == 0 and side(5, 8, 1000) == 0              # no price move; under 10 contracts


def test_same_maths_as_the_hour_row_when_given_the_hour_window():
    rng = np.random.default_rng(1)
    b = _bars(25000 + rng.normal(0, 8, 70).cumsum(), 200000 + rng.normal(0, 300, 70).cumsum().round())
    f = fo.add_features(b.assign(u=b["fpx"], n=1, nr=1))
    want = [fo.STATE_SIDE.get(fo.st_of(s), 0) for s in f["st60"][12:]]
    assert list(hh.fut_sides(b, fo.B60, fo.OI_MIN)["side"]) == want and len(set(want)) == 3


def test_a_turn_needs_two_checks_and_a_running_bar_cannot_confirm():
    px = [100, 100, 100, 100, 100, 100, 95, 94, 106, 107]
    b = _bars(px, range(100000, 101000, 100))
    r = hh.fut_row(_L(b.iloc[:9]))
    assert r["stance"] == "SHORT" and r["track"]["pending"][0] == 1
    assert hh.fut_row(_L(b, f"{DAY} 10:02"))["stance"] == "SHORT"   # the 10:05 bar still runs
    r = hh.fut_row(_L(b))
    assert r["stance"] == "LONG" and f"{r['track']['since']:%H:%M}" == "10:05" and "+7.0 pts" in r["now"]
    c = hh.fut_checks(_L(b, f"{DAY} 10:02"), hh.W, hh.OI_MIN, hh.FULL)
    assert "now 10:02" in c and c.index("now 10:02") < c.index("09:55")          # newest first


def test_gap_early_close_and_empty_never_name_a_side():
    b = _bars(range(100, 112), range(100000, 101200, 100), nfr=np.array([1.0] * 11 + [0.0]))
    r = hh.fut_row(_L(b))
    assert r["stance"] is None and "no futures reading" in r["now"]
    assert "not read" in hh.fut_checks(_L(b), hh.W, hh.OI_MIN, hh.FULL)
    assert "needs 30 minutes" in hh.fut_row(_L(b.iloc[:4]))["now"]
    assert hh.fut_row(_L(b, f"{DAY} 15:29"))["now"] == "market closed"
    for bad in (None, {}, {"bars": pd.DataFrame(), "now": None}, {"bars": 3, "now": 1}):
        assert hh.fut_row(bad)["stance"] is None
    assert hh.opt_row(None, None)["stance"] is None and hh.opt_bars([], "2026-12-29", DAY, None).empty
    assert "no futures check" in hh.fut_checks(None, 6, .001, "09:45")


def _opt(flow, last="10:15"):
    t = pd.date_range(f"{DAY} 09:50", periods=len(flow), freq="5min")
    b = pd.DataFrame({"bar": t, "hm": t.strftime("%H:%M"), "flow60": flow, "nr": 1.0})
    for z, s in oo.ZS:
        b[f"{z}_{s}_s60"], b[f"{z}_{s}_d60"] = "SB", 1200.0
    b.attrs["last_t"] = pd.Timestamp(f"{DAY} {last}")
    return b


def test_options_net_line_is_two_percent():
    assert hh.opt_row(_opt([.021] * 6), "2026-12-22")["stance"] == "LONG"
    assert hh.opt_row(_opt([.019] * 6), "2026-12-22")["stance"] == "FLAT"
    r = hh.opt_row(_opt([-.05] * 6), "2026-12-22")
    assert r["stance"] == "SHORT" and "last 30 min" in r["now"] and "22 Dec" in r["now"]
    c = hh.opt_checks(_opt([-.05] * 6), hh.NET_BAND, hh.FULL)
    assert "writers +1.2k" in c and "-5.0%" in c


def test_iv_yardstick_is_scaled_not_changed_in_place():
    cal = {"d60": pd.Series([1.0]), "t60": {"8+": 0.10, "0": 0.04}, "td": {"8+": .2}}
    s = hh.scaled_cal(cal)
    assert s["d60"].iloc[0] == 0.82 and round(s["t60"]["8+"], 6) == 0.069 and s["t60"]["0"] == oo.IV_MIN and s["td"] == cal["td"]
    assert cal["t60"]["8+"] == 0.10 and hh.scaled_cal(None) == {}


def _month_rows(near, far):
    t = pd.date_range(f"{DAY} 09:20", periods=len(near), freq="5min")
    return [{"t": x.isoformat(), "F": {"2026-12-29": [100.0 + i, 99, a, 1, 1],
                                       **({"2027-01-25": [101.0, 99, b, 1, 1]} if b else {})}}
            for i, (x, a, b) in enumerate(zip(t, near, far))]


def test_month_line_uncovers_closing_hidden_by_the_total():
    near, far = [100000 - 40 * i for i in range(8)], [50000 + 400 * i for i in range(8)]
    L = _L(_bars(range(100, 108), [a + b for a, b in zip(near, far)]))
    h = hh.month_line(_month_rows(near, far), L, hh.W, hh.FULL, DAY)
    assert "Dec <b style='color:#fff'>-240</b>" in h and "Jan <b style='color:#fff'>+2,400</b>" in h
    assert "closing in Dec, opening in Jan" in h and "may be a roll" in h and "09:55 against 09:25" in h
    assert hh.fut_sides(L["bars"])["doi"].iloc[-1] == 2400 - 240             # adds up to the table's line
    h = hh.month_line(_month_rows(far, far), L, hh.W, hh.FULL, DAY)
    assert "no month closing" in h and "roll" not in h


def test_month_line_is_silent_when_months_cannot_be_compared():
    near, far = [100000] * 8, [0, 0] + [50000] * 6                          # Jan missing at the first moment
    L = _L(_bars(range(100, 108), range(100000, 100800, 100)))
    assert hh.month_line(_month_rows(near, far), L, hh.W, hh.FULL, DAY) == ""
    assert hh.month_line([], L, hh.W, hh.FULL, DAY) == "" == hh.month_line(None, None, hh.W, hh.FULL, DAY)
    # expiry day: the dying contract is left out, like in the reading itself
    h = hh.month_line(_month_rows([100000 - 900 * i for i in range(8)], [50000 + 100 * i for i in range(8)]), L,
                      hh.W, hh.FULL, dt.date(2026, 12, 29))
    assert "Dec" not in h and "Jan" in h


class _St:
    def __init__(self, on):
        self.out, self.session_state, self.on = [], {}, on

    def markdown(self, x, **k):
        self.out.append(x)

    caption = markdown

    def toggle(self, label, key=None, **k):
        self.session_state[key] = self.on
        return self.on


def _html(monkeypatch, on):
    monkeypatch.setattr(fo, "history", lambda: {"intra": None, "eod": None, "lean": None, "busy": False})
    monkeypatch.setattr(oo, "history", lambda: {"hist": None, "busy": False})
    monkeypatch.setattr(fo, "rows_for", lambda *a, **k: [])
    monkeypatch.setattr(oo, "rows_for", lambda *a, **k: ([], {}))
    st = _St(on)
    fm.render(st, "NIFTY", DAY, [{"t": f"{DAY}T10:00:00"}])
    return st, next(x for x in st.out if "<table" in x)


def test_switch_adds_the_row_under_the_hour_row(monkeypatch):
    st, h = _html(monkeypatch, False)
    assert hh.ROW not in h and "How this row is worked out" in h and "\n" not in h
    st, h = _html(monkeypatch, True)
    assert h.index("<b>Next 1–2 hours</b>") < h.index(f"<b>{hh.ROW}</b>") < h.index("<b>Rest of today</b>")
    assert h.count("How this row is worked out") == 4 and "\n" not in h
    assert st.session_state[fm.SWITCH + "_kept"] is True
    del st.session_state[fm.SWITCH]                                  # Streamlit dropped the widget's state
    seen = {}
    st.toggle = lambda label, key=None, **k: seen.setdefault("v", st.session_state[key])
    assert fm._switch(st) is True and seen["v"] is True
