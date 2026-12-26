"""Shared parts of the Index F&O horizon table (eqbtst/fno_master.py)."""
import datetime as dt

import pandas as pd

from eqbtst import fno_master as fm

DAY = dt.date(2026, 12, 18)


def _row(h, stance, now="", **kw):
    return {"h": h, "stance": stance, "now": now, "track": None, "backed": "", **kw}


FR = [_row("Next 1–2 hours", "LONG", "last 60 min: long build-up",
           track={"since": pd.Timestamp(f"{DAY} 11:05"), "mins": 25, "segs": [[pd.Timestamp(f"{DAY} 11:05"),
                                                                              pd.Timestamp(f"{DAY} 11:30"), 1]],
                  "flips": 1, "prev": None, "start": pd.Timestamp(f"{DAY} 11:05")}),
      _row("Rest of today", "SHORT", "day's futures short build-up"),
      _row("Tonight → tomorrow's open (BTST)", "SHORT", "close-strength 0.17 = weak", backed="faded"),
      _row("Next 1–2 days (DCM)", "SHORT", "last 5 sessions: down")]
OR = [_row("Next 1–2 hours", None, "market closed"), _row("Rest of today", "SHORT", "calls added more"),
      _row("Tonight → tomorrow's open (BTST)", "SHORT", "positions held at the close"),
      _row("To expiry (range)", None, "ATM straddle ₹153 → ±153 pts")]


def test_master_pairs_the_two_tables_rows_by_horizon():
    rows = {r["h"]: r for r in fm.master(FR, OR)}
    assert list(rows) == [x[0] for x in fm.ROWS]
    assert rows["Next 1–2 hours"]["fut"] is FR[0] and rows["Next 1–2 hours"]["opt"] is OR[0]
    assert rows["Next 1–2 days"]["opt"] is None and "To expiry" not in rows
    assert all(r["fut"] is None and r["opt"] is None for r in fm.master([], []))


def _call(stance, hm, **kw):
    return {"stance": stance, "track": {"since": pd.Timestamp(f"{DAY} {hm}"), **kw}}


def _path(*x):
    return [(pd.Timestamp(f"{DAY} {t}"), u) for t, u in x]


P = _path(("10:15:20", 25400.0), ("10:19:40", 25370.0), ("10:21:00", 25390.0), ("10:30:00", 25310.0),
          ("10:40:10", 25325.0))


def test_since_call_counts_from_the_reading_on_screen_at_the_call():
    m = fm.since_call(_call("SHORT", "10:20"), P)
    assert m["u0"] == 25370 and m["pts"] == -45 and m["up"] == 20 and m["dn"] == -60
    h = fm.since_html(_call("SHORT", "10:20"), P)
    assert "Since 10:20:" in h and "▼ 45 pts" in h and "(-0.18%)" in h and "with the call" in h
    assert "against the call" in fm.since_html(_call("LONG", "10:20"), P)
    assert " the call" not in fm.since_html(_call("FLAT", "10:20"), P).split(">", 1)[1]    # no side to judge
    h = fm.since_html(_call("LONG", "10:45"), P)                                # just called: no move yet
    assert "0 pts" in h and "the call<" not in h


def test_since_call_shows_nothing_when_it_cannot_know():
    assert fm.since_html(None, P) == "" and fm.since_html(_call("LONG", "10:20"), []) == ""
    assert fm.since_html({"stance": "LONG", "track": None}, P) == ""
    assert fm.since_html({"stance": "LONG", "track": {"since": None}}, P) == ""            # log gap now
    assert fm.since_html(_call(None, "10:20"), P) == ""                                     # market closed
    assert fm.since_html(_call("LONG", "10:20", daily=True), P) == ""
    assert fm.since_html(_call("LONG", "10:10"), P) == ""                                   # nothing read before
    assert fm.since_html(_call("LONG", "11:20"), P) == ""                                   # 40 min old price


def test_index_path_uses_one_log_never_both():
    c = [{"t": f"{DAY}T10:{m:02d}:00", "u": 100 + m} for m in range(0, 40)]
    f = [{"t": f"{DAY}T10:{m:02d}:30", "s": 900 + m} for m in range(0, 40, 2)]
    assert all(u < 200 for _t, u in fm.index_path(c, f)) and len(fm.index_path(c, f)) == 40
    assert all(u > 800 for _t, u in fm.index_path(c[:20], f))                    # options log stopped
    assert all(u > 800 for _t, u in fm.index_path(c[20:], f))                    # options log began late
    assert fm.index_path([], f) and fm.index_path(c, None) and fm.index_path(None, None) == []
    bad = [{"t": f"{DAY}T09:05:00", "u": 5}, {"t": f"{DAY}T10:00:00", "u": None},
           {"t": f"{DAY}T10:01:00", "u": float("nan")}, {"u": 7}]
    assert fm.index_path(bad, None) == []
