"""⚠ Options do not back this move (eqbtst/trend_check.py)."""
import datetime as dt
import json

import pytest

from eqbtst import index_fno as f
from eqbtst import trend_check as tc

DAY, E = dt.date(2026, 12, 30), "2027-01-05"


def rows(call_add, put_add, falls=True, start="09:15", end="15:30", exp=E):
    """A steady fall (or rise) of 1 point a minute, one reading every 3 minutes."""
    out, t = [], dt.datetime.combine(DAY, dt.time.fromisoformat(start))
    while f"{t:%H:%M}" <= end:
        u = 25000.0 + (-1 if falls else 1) * ((t.hour - 9) * 60 + t.minute - 15)
        k = [[24950.0 + 50 * i, 9, 0, 1000.0, call_add, 1, None, 9, 9, 9, 0, 1000.0, put_add, 1, None, 9, 9] for i in range(3)]
        out.append({"t": t.isoformat(), "e": exp, "u": u, "k": k + [[30000.0, 9, 0, 9e9, 9e9, 1, None, 9, 9, 9, 0, 1.0, 1.0, 1, None, 9, 9]]})
        t += dt.timedelta(minutes=3)
    return out


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)

    def put(rs, code="NIFTY"):
        f._READ.clear()     # rewritten to the same size within a clock tick; the real log only grows
        f._path("chain", code, DAY).write_text("".join(json.dumps(r) + "\n" for r in rs))
    return put


def at(hm, code="NIFTY"):
    return tc.line(code, DAY, E, dt.datetime.combine(DAY, dt.time.fromisoformat(hm)))


def test_it_warns_only_when_options_lean_against_the_move(log):
    log(rows(0, 100))                                                       # a fall, puts added: options lean up
    assert "this fall** (read at 11:00)" in at("11:07") and "38 in 100, against 52" in at("11:07")
    log(rows(100, 0))
    assert at("11:07") is None                                              # calls added: options back the fall
    log(rows(0, 100, falls=False))
    assert at("11:07") is None
    log(rows(100, 0, falls=False))
    assert "this rise**" in at("11:07")
    log(rows(0, 15))
    assert at("11:07") is None                                              # 0.75% of open interest: too little to say


def test_its_hours_and_the_index_it_never_worked_on(log):
    log(rows(0, 100))
    assert [bool(at(h)) for h in ("10:29", "10:30", "12:29", "12:30", "15:00")] == [False, True, True, False, False]
    assert "read at 12:00" in at("12:29")
    log(rows(0, 100), "FINNIFTY")
    assert at("11:07", "FINNIFTY") is None


def test_the_check_does_not_see_later_readings(log):
    rs = rows(0, 100)
    for r in rs:
        if r["t"][11:16] > "11:00":
            r["u"] = 26000.0
    log(rs)
    assert "this fall** (read at 11:00)" in at("11:20")


def test_no_line_from_a_late_or_broken_log(log):
    log(rows(0, 100, start="09:45"))
    assert at("11:07") is None                                              # the day's range is not known
    log([r for r in rows(0, 100) if not "10:45" < r["t"][11:16] <= "11:00"])
    assert at("11:07") is None                                              # no fresh reading at the check
    log(rows(0, 100, exp="2027-01-12"))
    assert at("11:07") is None
    f._path("chain", "NIFTY", DAY).unlink()
    assert at("11:07") is None and tc.line("NIFTY", DAY, None, dt.datetime.combine(DAY, dt.time(11))) is None


def test_each_finished_session_is_written_once(log, monkeypatch):
    log(rows(0, 100))
    monkeypatch.setattr(f, "logged_days", lambda c: [DAY, dt.date(2026, 12, 28)] if c == "NIFTY" else [])
    p = f.DATA_DIR / "trend_check.csv"
    tc.record(dt.datetime.combine(DAY, dt.time(15, 40)))
    assert not p.exists()                                                   # the session is not over
    for _ in range(2):
        tc.record(dt.datetime.combine(DAY, dt.time(15, 50)))
    a = p.read_text().split()
    assert len(a) == 5 and a[1].startswith("2026-12-30,NIFTY,10:30,-1,") and a[1].endswith("24925.0,24625.0")
