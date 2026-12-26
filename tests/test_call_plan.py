"""Entry zone / Exit zone / SL of a call (eqbtst/call_plan.py)."""
import datetime as dt
import re

import pandas as pd

from eqbtst import call_plan as cp
from eqbtst import fno_master as fm
from eqbtst import oi_levels as lvl

DAY = dt.date(2026, 12, 23)
R = (25506.0, "res src", (25506.0, 25529.0))
S = (25367.5, "sup src", (25355.0, 25380.0))
T0 = pd.Timestamp(f"{DAY} 12:25")


def _p(*x):
    return [(pd.Timestamp(f"{DAY} {t}"), u) for t, u in x]


def _t(h):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", h.replace("</div>", " ")))


def test_long_enters_at_support_short_enters_at_resistance():
    z = cp.zones(1, R, S)
    assert z["entry"] == S[2] and z["exit"] == R[2] and z["sl"] == 25355
    z = cp.zones(-1, R, S)
    assert z["entry"] == R[2] and z["exit"] == S[2] and z["sl"] == 25529
    assert cp.zones(1, R, None)["sl"] is None and cp.zones(1, None, S)["exit"] is None


def test_long_lines_with_distance_from_the_index_now():
    t = _t(cp.html(cp.zones(1, R, S), _p(("12:24", 25403), ("12:42", 25432)), T0))
    assert "Entry zone: 25,355–25,380 −52 pts" in t and "Exit zone: 25,506–25,529 +74 pts" in t
    assert "SL: below 25,355 −77 pts" in t
    t = _t(cp.html(cp.zones(-1, R, S), _p(("12:24", 25403), ("12:42", 25432)), T0))
    assert "Entry zone: 25,506–25,529 +74 pts" in t and "Exit zone: 25,355–25,380 −52 pts" in t
    assert "SL: above 25,529 +97 pts" in t


def test_reached_and_hit_are_kept_after_price_comes_back():
    p = _p(("12:20", 25300), ("12:30", 25370), ("12:40", 25350), ("12:50", 25510), ("13:00", 25450))
    st = cp.status(cp.zones(1, R, S), p, T0)                       # 12:20 is before the call: ignored
    assert [f"{st[k]:%H:%M}" for k in ("entry", "sl", "exit")] == ["12:30", "12:40", "12:50"]
    t = _t(cp.html(cp.zones(1, R, S), p, T0))
    assert "25,380 · ✓ 12:30" in t and "25,529 · ✓ 12:50" in t and "✗ hit 12:40" in t
    assert "here now" in _t(cp.html(cp.zones(1, R, S), p[:2], T0))
    assert cp.status(cp.zones(1, R, S), _p(("12:30", 25355.0)), T0)["sl"] is None       # on the line = not broken


def test_missing_sides_and_too_few_readings():
    t = _t(cp.html(cp.zones(1, R, None), _p(("12:42", 25432)), T0))
    assert "Entry zone: —" in t and "SL" not in t and "Exit zone: 25,506" in t
    assert "too few readings at 12:25" in cp.html(cp.zones(1, None, None), [], T0)
    assert cp.html(None, [], T0) == "" and cp.html(cp.zones(1, R, S), [], T0)


def test_only_a_dated_long_or_short_of_today_is_a_call():
    tr = {"since": T0}
    assert cp.call_of({"stance": "SHORT", "track": tr}) == (-1, T0)
    for r in (None, {}, {"stance": "FLAT", "track": tr}, {"stance": None, "track": tr}, {"stance": "LONG", "track": None},
              {"stance": "LONG", "track": {"since": None}}, {"stance": "LONG", "track": {"since": T0, "daily": True}}):
        assert cp.call_of(r) is None


def test_zones_use_only_readings_up_to_the_call(monkeypatch):
    seen = {}
    monkeypatch.setattr(lvl, "read", lambda rows, b, e=None: seen.update(ch=rows, b=b) or {"early": False})
    monkeypatch.setattr(lvl, "fut_zones", lambda rows, day=None: seen.update(fut=rows))
    monkeypatch.setattr(lvl, "fut_levels", lambda *a: (R, S))
    monkeypatch.setattr(lvl, "opt_levels", lambda *a: (R, S))
    rows = [{"t": f"{DAY}T12:{m}:00"} for m in (20, 25, 30)] + [{"x": 1}]
    b = pd.DataFrame({"bar": pd.to_datetime([f"{DAY} 12:25", f"{DAY} 12:30"])})
    P = cp.at_call({"stance": "LONG", "track": {"since": T0}}, "2h", rows, rows, b, "2026-12-29", DAY)
    assert len(seen["ch"]) == len(seen["fut"]) == 2 and len(seen["b"]) == 1 and P["fut"]["entry"] == S[2]
    assert cp.at_call({"stance": "FLAT", "track": {"since": T0}}, "2h", rows, rows, b, "", DAY) == {}


def test_master_cell_flat_keeps_res_sup_and_index_line():
    path = _p(("12:24", 25403), ("12:42", 25432))
    plan = {"fut": cp.zones(1, R, S)}
    long_ = {"stance": "LONG", "track": {"since": T0}}
    h = fm.zone_lines(long_, "fut", "LIVE", plan, path)
    assert "LIVE" not in h and "Entry zone" in h and "Since 12:25" in fm.since_html(long_, path)
    h = fm.zone_lines({"stance": "FLAT", "track": {"since": T0}}, "fut", "LIVE", {}, path)
    assert h.startswith("LIVE") and "Entry zone" not in h
    assert fm.zone_lines(long_, "fut", "LIVE", {}, path).startswith("LIVE")            # zones not read
    assert "Index 25,432 at 12:42" in _t(fm.index_line(path)) and fm.index_line([]) == ""
