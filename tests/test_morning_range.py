"""The next morning's likely range at the head of the horizon table (eqbtst/morning_range.py)."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from eqbtst import horizon_ladder as hl
from eqbtst import morning_range as mr

DAY, NXT = dt.date(2026, 12, 30), dt.date(2026, 12, 31)


def T(hm, day=DAY):
    return pd.Timestamp(f"{day} {hm}")


def _b(end="15:25", iv=12.0, n=24):
    return pd.DataFrame({"bar": pd.date_range(end=T(end), periods=n, freq="5min"), "atm_iv": np.full(n, iv)})


def _r(hm="15:29", b=None, nxt=NXT, day=DAY, u=25000.0):
    return mr.read([(T(hm, day), u)], _b() if b is None else b, day, nxt, T(hm, day))


def test_width_is_the_fitted_rule_and_names_no_side():
    r = _r()
    half = 25000 * 1.15 * 0.12 / np.sqrt(252)
    assert np.isclose(r["hi"] - 25000, half) and np.isclose(25000 - r["lo"], half)
    assert 0 < r["usual"] < half


def test_wider_over_a_weekend_or_holiday():
    a, b = _r(), _r(nxt=dt.date(2027, 1, 2))
    assert np.isclose((b["hi"] - b["u"]) / (a["hi"] - a["u"]), mr.GAP_K)


def test_one_bad_iv_print_does_not_move_it():
    b = _b()
    b.loc[[3, 23], "atm_iv"] = [140.0, 0.5]
    assert np.isclose(_r(b=b)["hi"], _r()["hi"])


@pytest.mark.parametrize("r, why", [
    (_r(b=_b(n=4)), "too few"),
    (_r(b=_b(end="14:40")), "too few"),                                       # stopped long before the close
    (_r(b=_b(iv=np.nan)), "too few"),
    (_r(b=pd.DataFrame()), "too few"),
    (mr.read([(T("14:50"), 25000.0)], _b(), DAY, NXT, T("15:20")), "no fresh index"),
    (mr.read([], _b(), DAY, NXT, T("15:20")), "no fresh index"),
])
def test_when_it_cannot_be_said_it_says_why(r, why):
    assert "lo" not in r and why in mr.line(r) and mr.card(r) == ""


def test_options_missing_altogether():
    assert "too few" in mr.read([(T("15:29"), 25000.0)], None, DAY, NXT, T("15:29"))["why"]


def test_not_before_14_00_and_not_without_a_calendar():
    assert _r("13:59", _b("13:55")) == {} == _r(nxt=None) and "lo" in _r("14:00", _b("13:55"))
    assert mr.line({}) == "" == mr.card({})


def test_next_session_skips_weekend_and_holiday(monkeypatch):
    from eqbtst import index_mgmt as im
    off = {dt.date(2027, 1, 26)}
    monkeypatch.setattr(im, "_dcm", lambda: None)
    monkeypatch.setattr(im, "_sessions_after", lambda a, b: sum(
        1 for i in range(1, (b - a).days + 1)
        if (a + dt.timedelta(days=i)).weekday() < 5 and a + dt.timedelta(days=i) not in off))
    assert mr.next_session(dt.date(2027, 1, 25)) == dt.date(2027, 1, 27)
    assert mr.next_session(dt.date(2027, 1, 8)) == dt.date(2027, 1, 11)


def test_the_morning_itself_keeps_last_nights_range_until_10_30(monkeypatch):
    monkeypatch.setattr(mr, "at_close", lambda code, day: _r())
    p = [(T("09:20", NXT), 25010.0)]
    r = mr.for_page("NIFTY", NXT, p, None, T("09:20", NXT))
    assert "this morning" in mr.line(r) and "outside" not in mr.line(r)
    out = mr.for_page("NIFTY", NXT, p + [(T("09:40", NXT), 25900.0), (T("10:20", NXT), 25000.0)], None, T("10:20", NXT))
    assert "already went outside" in mr.line(out)
    for hm in ("10:30", "10:31"):                                              # last night's range is over
        assert "day" not in mr.for_page("NIFTY", NXT, p, None, T(hm, NXT))
    monkeypatch.setattr(mr, "at_close", lambda code, day: {})
    assert mr.for_page("NIFTY", NXT, p, None, T("09:20", NXT)) == {}


def test_the_line_is_the_tables_first_row_and_index_management_has_none():
    r = _r()
    h = hl.table([], T("15:29"), [], {}, top_line=hl.tip_box(mr.line(r), mr.card(r)))
    assert h.index("Likely range next morning, till 10:30 (Thu 31 Dec)") < h.index("Trade horizon")
    assert "\n" not in h and "<tr class='ldhead'>" in h
    assert "<tr class='ldhead'>" not in hl.table([], T("15:29"), [], {})


def test_index_management_shows_the_same_range_with_the_index_name(monkeypatch):
    asked = []
    monkeypatch.setattr(mr, "from_logs", lambda c, d, upto=None: asked.append(upto) or ([(T("15:29"), 25000.0)], _b()))
    monkeypatch.setattr(mr, "next_session", lambda d: NXT)
    monkeypatch.setattr(mr, "official", lambda c, d: None)
    r = mr.for_buckets("NIFTY", DAY, "15:29", T("15:28"))
    assert r == mr.for_page("NIFTY", DAY, [(T("15:29"), 25000.0)], _b(), T("15:29")) and asked == ["15:29"]
    h = mr.head(r, "Nifty 50")
    assert h.count("Nifty 50 likely range next morning") == 1 and "ldtip" in h and mr.head({}) == ""
    asked.clear()
    assert mr.for_buckets("NIFTY", DAY, None, None) == {} and not asked


def test_only_the_first_bucket_table_carries_it(monkeypatch):
    from eqbtst import bucket_horizon as bh
    from eqbtst import index_mgmt as im
    tops = []
    monkeypatch.setattr(mr, "for_buckets", lambda *a: _r())
    monkeypatch.setattr(bh, "_table", lambda *a: tops.append(a[-1]))
    monkeypatch.setattr(bh, "since_path", lambda *a: [])
    monkeypatch.setattr(im, "_screen_book", lambda snap: {})
    monkeypatch.setattr(bh, "bucket_rows", lambda *a, **k: [
        {"h": h, "fut": {"stance": "FLAT", "now": ""}, "opt": {"stance": None, "now": ""}} for h in bh.ORDER])
    quiet = lambda *a, **k: None                                               # noqa: E731
    st = type("S", (), {"markdown": quiet, "caption": quiet, "info": quiet, "warning": quiet, "metric": quiet})()
    names = ["Top", "Next", "Rest"]
    snap = {"day": DAY, "code": "NIFTY", "display": "Nifty 50"}
    bh.render(st, snap, names, {k: ["A", "B"] for k in names})
    assert "Nifty 50 likely range" in tops[0] and tops[1:] == ["", ""]
    monkeypatch.setattr(mr, "for_buckets", lambda *a: 1 / 0)                   # a failure never costs the tables
    tops.clear()
    bh.render(st, snap, names, {k: ["A", "B"] for k in names})
    assert tops == ["", "", ""]


# ── the official close as the base (user, 31 Dec 2026) ──────────────────────────────────────
def _close_file(monkeypatch, u=25078.65, t="15:45", day=DAY, dcm=None):
    from eqbtst import data, index_fno as f
    got = {"chain": {"x": {"t": f"{day}T{t}:00", "u": u}}} if u else {}
    monkeypatch.setattr(f, "load_close", lambda c, d: got if d == day else {})

    class Con:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, q, a):
            assert "trade_date = ?" in q                                       # never an older session's close
            return type("R", (), {"fetchone": lambda s: (dcm,) if dcm else None})()
    monkeypatch.setattr(data, "_connect", Con)


def test_after_the_bell_the_range_moves_to_the_official_close(monkeypatch):
    monkeypatch.setattr(mr, "next_session", lambda d: NXT)
    p = [(T("15:29"), 25148.15)]
    _close_file(monkeypatch)
    a, r = mr.read(p, _b(), DAY, NXT, T("15:29")), mr.for_page("NIFTY", DAY, p, _b(), T("15:29"))
    assert r["u"] == 25078.65 and r["bell"] == 25148.15
    assert np.isclose(r["hi"] / r["u"], a["hi"] / a["u"]) and np.isclose(r["lo"] / r["u"], a["lo"] / a["u"])
    assert "official close 25,078.65 (the index was 25,148.15 at 15:29)" in mr.card(r)
    assert mr.for_page("NIFTY", DAY, p, _b(), T("15:29"), "15:29") == a         # the timer: not known then
    monkeypatch.setattr(mr, "_over", lambda d: False)
    assert mr.for_page("NIFTY", DAY, p, _b(), T("15:29")) == a


@pytest.mark.parametrize("kw", [dict(u=None), dict(t="15:31"), dict(u=26000.0), dict(u=float("nan"))])
def test_no_official_close_yet_or_a_bad_one_keeps_the_last_index(monkeypatch, kw):
    monkeypatch.setattr(mr, "next_session", lambda d: NXT)
    _close_file(monkeypatch, **kw)
    r = mr.for_page("NIFTY", DAY, [(T("15:29"), 25148.15)], _b(), T("15:29"))
    assert r["u"] == 25148.15 and "bell" not in r and "From the index at 15:29" in mr.card(r)


def test_dcm_stands_in_for_a_missing_print(monkeypatch):
    _close_file(monkeypatch, u=None, dcm=25078.65)
    assert mr.official("NIFTY", DAY) == 25078.65


def test_the_morning_keeps_asking_until_the_official_close_is_in(monkeypatch):
    from eqbtst import index_mgmt as im
    monkeypatch.setattr(mr, "_LAST", {})
    monkeypatch.setattr(im, "_dcm", lambda: None)
    monkeypatch.setattr(im, "_prev_session", lambda d: DAY)
    monkeypatch.setattr(mr, "from_logs", lambda c, d, upto=None: ([(T("15:29"), 25148.15)], _b()))
    _close_file(monkeypatch, u=None)
    assert mr.at_close("NIFTY", NXT)["u"] == 25148.15 and not mr._LAST
    _close_file(monkeypatch)
    assert mr.at_close("NIFTY", NXT)["u"] == 25078.65 and mr._LAST


# ── two widths, and live from 09:45 (user, 31 Dec 2026: 'you give much wider range') ─────────
def _walk(end="09:52", swing=6.0, start="09:15"):
    t = pd.date_range(T(start, NXT), T(end, NXT), freq="1min")
    return [(x, 25000.0 + swing * ((i % 4) - 1.5)) for i, x in enumerate(t)]


def test_the_line_leads_with_the_narrower_range():
    r = _r()
    assert r["lo"] < r["lo5"] < r["u"] < r["hi5"] < r["hi"]
    h = mr.line(r)
    assert h.index("50 in 100") < h.index("80 in 100") and f"{r['lo5']:,.0f} – {r['hi5']:,.0f}</b>" in h


def test_from_09_45_it_is_read_from_now_and_narrows(monkeypatch):
    night = _r()
    monkeypatch.setattr(mr, "at_close", lambda c, d: night)
    page = lambda hm, **k: mr.for_page("NIFTY", NXT, _walk(hm, **k), None, T(hm, NXT))      # noqa: E731
    assert not page("09:44").get("live") and page("09:44")["hi"] == night["hi"]
    w = [r["hi"] - r["lo"] for r in (page(x) for x in ("09:45", "10:00", "10:15", "10:29"))]
    assert all(a > b for a, b in zip(w, w[1:])) and w[0] < (night["hi"] - night["lo"]) / 2 and w[-1] > 0
    r = page("09:52")
    assert "from now (09:52) till 10:30" in mr.line(r) and r["lo"] < r["lo5"] < r["u"] < r["hi5"] < r["hi"]
    assert not page("10:30").get("live")


def test_a_wild_morning_is_wider_and_a_quiet_one_is_not_narrower_than_the_volatility_says():
    f = lambda sw: mr.live(_r(), _walk(swing=sw), T("09:52", NXT))                            # noqa: E731
    w = lambda r: (r["hi"] - r["lo"]) / r["u"]                                                # noqa: E731
    assert np.isclose(w(f(0.5)), w(f(2.0)), rtol=1e-3) and w(f(60.0)) > 1.3 * w(f(2.0))


def test_live_needs_a_fresh_and_long_enough_log(monkeypatch):
    monkeypatch.setattr(mr, "at_close", lambda c, d: _r())
    assert mr.live(_r(), _walk("09:40"), T("10:00", NXT)) == {}                              # the feed stopped
    assert mr.live(_r(), _walk("09:52", start="09:44"), T("09:52", NXT)) == {}               # the log started late
    assert mr.live({}, _walk(), T("09:52", NXT)) == {} == mr.live(_r(), [], T("09:52", NXT))
    assert mr.live(_r(), _walk("10:20"), T("09:50", NXT))["t"] == T("09:50", NXT)            # nothing later is used
    assert mr.for_page("NIFTY", NXT, _walk("09:40"), None, T("10:00", NXT))["hi"] == _r()["hi"]


# ── the next 1–2 hours, 10:30–15:00 ──────────────────────────────────────────────────────
def _day(hm, step=5.0, start="09:15", last=None):
    """An index path that swings `step` points every 5 minutes, one reading a minute."""
    ts = pd.date_range(T(start), T(last or hm), freq="1min")
    return [(t, 25000.0 + step * ((t.hour * 60 + t.minute) // 5 % 2)) for t in ts]


def _h(hm="12:00", path=None, b=None, **k):
    return mr.hours(_day(hm) if path is None else path, _b(hm) if b is None else b, DAY, T(hm), **k)


def test_hours_two_ranges_around_the_index_the_second_wider():
    a, b = _h()["spans"]
    assert (a["till"], b["till"]) == (T("13:00"), T("14:00")) and not a["bell"] and not b["bell"]
    for x in (a, b):
        assert x["lo"] < x["lo5"] < _h()["u"] < x["hi5"] < x["hi"]
    assert np.isclose((b["hi5"] - b["lo5"]) / (a["hi5"] - a["lo5"]), np.sqrt(2))
    # narrow: at 12% volatility the hour's first range is well under half a per cent of the index
    assert (a["hi5"] - a["lo5"]) / 25000 < 0.005


def test_hours_only_from_10_30_to_15_00_and_never_past_the_bell():
    assert _h("10:29") == {} == _h("15:00") == _h("09:30") == _h("15:29")
    assert "spans" in _h("10:30") and "spans" in _h("14:59")
    assert [x["till"] for x in _h("14:00")["spans"]] == [T("15:00"), T("15:30")]
    for hm in ("14:15", "14:45"):                                              # the two would be nearly the same
        assert [x["till"] for x in _h(hm)["spans"]] == [min(T(hm) + pd.Timedelta(hours=1), T("15:30"))]


def test_hours_follow_the_days_own_swings_within_limits():
    w = lambda step, **k: (lambda x: x["hi5"] - x["lo5"])(_h(path=_day("12:00", step), **k)["spans"][0])     # noqa: E731
    assert w(2) < w(25) < w(60) and np.isclose(w(2), w(0)) and np.isclose(w(900), w(2000), rtol=.1)
    assert np.isclose(w(25, expiry=True) / w(25), mr.HRS_EXP)


def test_hours_a_late_log_uses_the_usual_swing_and_a_hole_is_not_a_swing():
    late = _h(path=_day("12:00", 60, start="11:45"))["spans"][0]
    s = 0.12 / np.sqrt(252) * np.sqrt(mr.OWN_USUAL) * np.sqrt(12 / 75)
    assert np.isclose(late["hi5"] / 25000 - 1, mr.HRS50 * s, rtol=.05)
    p = [(t, u) for t, u in _day("12:00", 25) if not T("10:30") <= t < T("11:00")]
    jump = [(t, u + (400 if t >= T("11:00") else 0)) for t, u in p]            # moved while nothing was logged
    a, b = _h(path=p)["spans"][0], _h(path=jump)["spans"][0]
    assert np.isclose((a["hi5"] - a["lo5"]), (b["hi5"] - b["lo5"]), rtol=.03)


def test_hours_say_why_when_they_cannot_be_read():
    assert "fresh" in _h(path=[])["why"] and "fresh" in _h(path=_day("12:00", last="11:00"))["why"]
    assert "volatility" in _h(b=_b("12:00", n=3))["why"] and "volatility" in _h(b=_b("11:00"))["why"]
    assert "volatility" in _h(b=pd.DataFrame())["why"] == mr.hours(_day("12:00"), None, DAY, T("12:00"))["why"]
    h = mr.head({"hours": {"why": "no fresh index reading"}})
    assert "next 1–2 hours: not shown, no fresh index reading" in h and "ldtip" not in h


def test_hours_never_read_past_the_clock():
    more = _day("12:00") + [(T("12:30"), 26000.0)]
    assert _h(path=more) == _h()


def test_the_head_shows_both_lines_from_14_00_and_one_before(monkeypatch):
    monkeypatch.setattr(mr, "next_session", lambda d: NXT)
    monkeypatch.setattr(mr, "_expires", lambda c, d: False)
    page = lambda hm: mr.head(mr.for_page("NIFTY", DAY, _day(hm), _b(hm), T(hm)), "Nifty 50")               # noqa: E731
    noon, two, late = page("12:00"), page("14:05"), page("15:10")
    assert "from now (12:00) till 13:00" in noon and "till 14:00" in noon and "morning" not in noon
    assert two.index("from now (14:05)") < two.index("next morning") and two.count("ldtip") == 2
    assert "from now" not in late and "next morning" in late
    assert noon.count("80 in 100") == 2 and "80 in 100" in noon.split("ldtip")[1]                           # on hover only
