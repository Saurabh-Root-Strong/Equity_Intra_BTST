"""The 'Day so far' line (eqbtst/day_quiet.py): the day's name, honest gaps, nothing from later in the day."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from eqbtst import day_quiet as dq
from eqbtst import fut_outlook as fo

DAY = dt.date(2026, 12, 24)
P0 = 25_000.0


def _path(f, end="13:00", day=DAY, start="09:16"):
    """Readings every minute: level = 25,000 + f(minutes since 09:16)."""
    t0 = pd.Timestamp(f"{day} 09:16")
    return [(t, P0 + f((t - t0).seconds / 60)) for t in pd.date_range(f"{day} {start}", f"{day} {end}", freq="1min")]


def swing(a):
    return lambda m: a * np.sin(m / 7)


def _hist(n=20):
    out = []
    for d in pd.bdate_range(end="2026-12-23", periods=n):
        p = _path(swing(50), "15:30", d.date())
        b = fo.day_bars([t for t, _u in p], [u for _t, u in p])
        out.append(b.assign(hm=b["bar"].dt.strftime("%H:%M"), code="NIFTY", d=d)[["code", "d", "hm", "u", "nr"]])
    return pd.concat(out, ignore_index=True)


H = _hist()                                    # a usual day: 100 points wide, reached in the first hour


def _k(f, end="13:00", prev=P0 - 30, **k):
    return dq.read(H, "NIFTY", DAY, _path(f, end, **k), prev)


def test_every_kind_of_day_gets_its_name():
    assert _k(lambda m: m * .5)["k"] == "UP" and _k(lambda m: -m * .5)["k"] == "DOWN"
    assert _k(swing(20))["k"] == "QUIET" and _k(swing(50))["k"] == "CONS" and _k(swing(90))["k"] == "WIDE"
    # up 90 points by 11:00, back to yesterday's close by 12:30
    trip = lambda m: 90 * min(m / 100, 1) if m < 110 else max(0, 90 - (m - 110) * 1.2)       # noqa: E731
    r = _k(trip, prev=P0)
    assert r["k"] == "BACK" and "went up +0.36%" in dq.where(r)
    assert _k(trip, "11:00", prev=P0)["k"] == "UP" and _k(trip, prev=None)["k"] != "BACK"


def test_name_needs_three_bars_and_the_running_bar_never_turns_it():
    turn = lambda m: 20 * np.sin(m / 7) if m < 164 else -(m - 164) * 8.0                      # 12:00 on: a slide  # noqa: E731
    names = {e: _k(turn, e)["k"] for e in ("12:00", "12:10", "12:30")}
    assert names["12:00"] == "QUIET" and names["12:30"] == "DOWN"
    raw = [_k(turn, f"12:{m:02d}")["raw"] for m in range(5, 35, 5)]
    first = raw.index("DOWN")
    assert _k(turn, f"12:{5 + 5 * (first + 1):02d}")["k"] == "QUIET" and _k(turn, f"12:{5 + 5 * (first + 2):02d}")["k"] == "DOWN"
    p = _path(swing(20), "12:03")
    a = dq.read(H, "NIFTY", DAY, p, P0)
    p[-1] = (p[-1][0], P0 + 900)
    b = dq.read(H, "NIFTY", DAY, p, P0)
    assert (a["k"], a["day"], a["hm"]) == (b["k"], b["day"], b["hm"]) == ("QUIET", a["day"], "12:00")


def test_later_sessions_and_later_readings_change_nothing():
    full = dq.read(H, "NIFTY", DAY, [x for x in _path(swing(20), "15:30") if f"{x[0]:%H:%M}" <= "12:00"], P0)
    future = H.assign(d=H["d"] + pd.Timedelta(days=60), u=H["u"] * 2)
    assert dq.read(pd.concat([H, future]), "NIFTY", DAY, _path(swing(20), "12:00"), P0) == full


def test_named_after_two_oclock_and_at_the_close():
    r = _k(lambda m: -m * .5, "14:40")
    s = dq.html(r)
    assert "Day so far" in s and "TRENDING DOWN" in s and "since 1" in s and "near the day's low" in s and "76 in 100" in s
    s = dq.html(_k(lambda m: -m * .5, "15:30")).split("cursor:help")[1]
    assert "Day was" in s and "TRENDING DOWN" in s and "in 100" not in s and "last hour" not in s


def test_says_why_when_it_cannot_name_it():
    why = lambda h, p, c="NIFTY": dq.read(h, c, DAY, p, P0).get("why", "")                     # noqa: E731
    assert "too early" in why(H, _path(swing(20), "10:15")) and "k" in dq.read(H, "NIFTY", DAY, _path(swing(20), "10:20"), P0)
    assert "loading" in why(None, _path(swing(20))) and "no index" in why(H, [])
    assert "gaps" in why(H, _path(swing(20), start="09:50"))              # a late log would read falsely quiet
    assert "gaps" in why(H, [x for x in _path(swing(20)) if not "12:10" < f"{x[0]:%H:%M}" < "12:45"])
    assert "too few" in why(H, _path(swing(20)), "BANKNIFTY") and "too few" in why(H[H["d"] >= "2026-12-16"], _path(swing(20)))


def test_only_a_quiet_day_warns_and_nothing_recommends(monkeypatch):
    q, c = dq.html(_k(swing(20))), dq.html(_k(swing(50)))
    assert "poor time to buy options" in q and "options" not in c.split("cursor:help")[1]
    assert "options" not in dq.html(_k(swing(20)), True).split("cursor:help")[1]            # option expiry day: not measured
    assert "options" not in dq.html(_k(swing(20), "14:40")).split("cursor:help")[1]
    assert not any(w in q + c for w in ("LONG", "SHORT", "\n", "nan"))
    monkeypatch.setattr(dq, "read", lambda *a: 1 / 0)
    assert "not read (ZeroDivisionError)" in dq.line("NIFTY", DAY, _path(swing(20)))


def test_a_hole_in_an_earlier_session_is_left_out_of_usual():
    h = H.copy()
    h.loc[(h["d"] == h["d"].max()) & h["hm"].between("11:00", "12:30"), ["u", "nr"]] = [P0, 0]
    a, b = dq.usual(H, "NIFTY", DAY), dq.usual(h, "NIFTY", DAY)
    assert b[1]["12:00"] == pytest.approx(a[1]["12:00"], rel=.01) and b[2] == pytest.approx(a[2], rel=.01)
