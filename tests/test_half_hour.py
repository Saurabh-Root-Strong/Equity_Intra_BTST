"""The 'Next 30 min – 1 hour' row and the worked-out hover card (eqbtst/half_hour.py)."""
import datetime as dt

import numpy as np
import pandas as pd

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
    b = pd.DataFrame({"bar": t, "hm": t.strftime("%H:%M"), "pcr60": flow, "nr": 1.0})
    for z, s in oo.ZS:
        b[f"{z}_{s}_oi"], b[f"{z}_{s}_d60"], b[f"{z}_{s}_n60"], b[f"{z}_{s}_b60"] = 9e3, 1200.0, -5.0, 100.0
    b.attrs["last_t"] = pd.Timestamp(f"{DAY} {last}")
    return b


def test_options_net_line_is_two_percent():
    assert hh.opt_row(_opt([.021] * 6), "2026-12-22")["stance"] == "LONG"
    assert hh.opt_row(_opt([.019] * 6), "2026-12-22")["stance"] == "FLAT"
    r = hh.opt_row(_opt([-.05] * 6), "2026-12-22")
    assert r["stance"] == "SHORT" and "last 30 min" in r["now"] and "22 Dec" in r["now"]
    c = hh.opt_checks(_opt([-.05] * 6), hh.NET_BAND, hh.FULL)
    assert "+1.2k" in c and "short build-up" in c and "-5.0%" in c


def test_usual_iv_change_adds_up_hour_by_hour():
    cal = {"d60": pd.Series({("12", "8+"): 0.6, ("11", "8+"): 0.2, ("10", "8+"): 0.1})}
    bar = pd.Series(pd.to_datetime([f"{DAY} 12:20"]))
    got = [round(float(oo.drift_over(bar, m, 9, cal)[0]), 6) for m in (15, 30, 60, 90, 120, 180)]
    assert got == [0.15, 0.3, 0.6, 0.7, 0.8, 0.9]
    assert oo.drift_over(bar, 30, 9, None)[0] == 0 and oo.drift_over(bar, 30, 0, cal)[0] == 0     # not measured = 0
    assert cal["d60"].iloc[0] == 0.6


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


# ── OI lines on the ladder's card (user, 26 Dec 2026) ───────────────────────────────────────
def _oi_rows(near, far, px=None, start="2026-12-24 09:20"):
    t = pd.date_range(start, periods=len(near), freq="5min")
    px = [25000.0] * len(near) if px is None else px
    return [{"t": x.isoformat(), "s": p, "F": {"2026-12-29": [p, 25000.0, float(a), 0.0, 1.0],
                                               "2027-01-25": [p + 90, 25090.0, float(b), 0.0, 1.0]}}
            for x, p, a, b in zip(t, px, near, far)]


def test_peak_line_names_closing_since_the_peak():
    up = [100000, 101000, 102000, 101000]
    h = hh.peak_line(_oi_rows(up, [20000] * 4, [25000, 25010, 25020, 24980]))
    assert h.count("since 09:30") == 2 and h.count("long unwinding") == 2 and "(-1,000)" in h
    assert "short covering" in hh.peak_line(_oi_rows(up, [20000] * 4, [25000, 25010, 25020, 25060]))
    assert "positions closing" in hh.peak_line(_oi_rows(up, [20000] * 4))              # price did not move
    h = hh.peak_line(_oi_rows(up, [20000, 20000, 20000, 25000]))
    assert "all months at today's peak now" in h and "closing, or rolling to Jan" in h
    h = hh.peak_line(_oi_rows([100000, 99800], [20000] * 2))
    assert "small" in h and "since 09:20 (first check)" in h and "→" not in h
    assert hh.peak_line([]) == hh.peak_line(None) == hh.peak_line(_oi_rows([1000], [1])) == hh.peak_line([{"F": {}}]) == ""


def test_near_month_warning_only_where_and_when_measured():
    r, d = _oi_rows([1000], [1000]), dt.date
    assert "Dec expires in 5 days" in hh.near_warning(r, "NIFTY", d(2026, 12, 24)) and "17%" in hh.near_warning(
        r, "MIDCPNIFTY", d(2026, 12, 22))
    assert "in 1 day:" in hh.near_warning(r, "NIFTY", d(2026, 12, 28))
    assert hh.near_warning(r, "NIFTY", d(2026, 12, 21)) == hh.near_warning(r, "FINNIFTY", d(2026, 12, 24)) == ""
    assert hh.near_warning([], "NIFTY", d(2026, 12, 24)) == ""


# ── the OI change month by month in every check (user, 28 Dec 2026) ─────────────────────────
def test_every_check_shows_its_months_and_names_a_roll():
    n = 20
    rows = _oi_rows([30000 - 82 * i for i in range(n)], [20000 + 102 * i for i in range(n)], [25000.0 + 10 * i for i in range(n)])
    for r in rows:                                                             # NSE's change column: from 30,000 / 20,000
        for v, y in zip(r["F"].values(), (30000.0, 20000.0)):
            v[3] = v[2] - y
    L = fo.live_read(rows, dt.date(2026, 12, 24))
    b, m = L["bars"].set_index("bar"), L["months"]
    assert (m.sum(axis=1) == b.loc[m.index, "oi"]).all()                       # the months add up to the total
    ch = hh.month_split(L, m.index[-4], m.index[-1])
    assert ch == [("Dec", -246.0), ("Jan", 306.0)] and hh.rolling_to(ch) == "Jan"
    from eqbtst import horizon_ladder as hl
    h, r = hh.fut_checks(L, 3, hl.oi_floor, "00:00", 3), hl.fut_read(L, hl.RUNGS[0])
    assert h.count("Dec −246 · Jan +306") == hh.CHECKS and "price up · rolling Dec to Jan" in h and "build-up" not in h
    assert r["stance"] == "LONG" and r["now"].startswith("price up · rolling Dec to Jan · futures +30 pts, OI +60")
    from eqbtst import day_cards as dc
    t = dc.fut_today(L)                                                       # against yesterday's close
    assert "Dec −1,558 · Jan +1,938" in t and "price up · rolling Dec to Jan" in t


def test_a_roll_is_named_only_when_it_is_the_larger_part():
    assert hh.rolling_to([("Dec", -82.0), ("Jan", 102.0)]) == "Jan" and hh.rolling_to([("Dec", -500.0), ("Jan", 300.0)]) == "Jan"
    for ch in ([("Dec", -82.0), ("Jan", 300.0)], [("Dec", 82.0), ("Jan", 102.0)], [("Dec", -300.0), ("Jan", 40.0)],
               [("Dec", 90.0), ("Jan", -80.0)], [("Dec", -9.0), ("Jan", 9.0)], [("Jan", -50.0)], []):
        assert hh.rolling_to(ch) == ""                                         # real opening / closing, or noise
    assert hh.state_words("SB", [("Dec", -82.0), ("Jan", 102.0)]) == "price down · rolling Dec to Jan"
    assert hh.state_words("SB", []) == "short build-up" and hh.state_words(None, [("Dec", -82.0), ("Jan", 102.0)]) is None
    assert hh.month_split({}, None, 1) == [] == hh.month_split(None, None, 1) and hh.split_txt([]) == ""
    assert hh.split_txt([("Dec", -82.0), ("Jan", 102.0), ("Feb", 0.0)]).count("·") == 1
