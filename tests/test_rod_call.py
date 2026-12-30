"""The 10:00 rest-of-day paper call (eqbtst/rod_call.py): a forward test is only worth anything
if its rule cannot move and its call cannot see past 10:00."""
import datetime as dt

import pandas as pd
import pytest

from eqbtst import index_fno as f
from eqbtst import rod_call as rc
from test_opt_outlook import DAY, _rows


@pytest.fixture
def logs(monkeypatch):
    """Serve one synthetic expiry log for every index; returns a setter."""
    box = {}
    monkeypatch.setattr(f, "logged_expiries", lambda c, d: ["2026-12-22"])
    monkeypatch.setattr(f, "chain_log", lambda c, d, e: box["rows"])
    monkeypatch.setattr(rc, "_C", {})

    def put(rows):
        box["rows"] = rows
        return rows
    return put


def _path(rows, start_i, step):
    """index level flat to `start_i`, then `step` points a minute"""
    for i, r in enumerate(rows):
        if i >= start_i:
            r["u"] = rows[start_i - 1]["u"] + step * (i - start_i + 1)
    return rows


def test_the_rule_is_frozen():
    """Changing any of these after 22 Dec 2026 turns the forward test into a fitted one."""
    assert rc.RULE == {"call_at": "10:00", "entry_within_min": 3, "exit_at": "15:25", "stop_bp": 60.0,
                       "read": "options rest-of-day stance (puts − calls added since yesterday's close), confirmed"}
    assert rc.RULE_VERSION == "rod-1 (22 Dec 2026)"
    assert rc.FORWARD_FROM == dt.date(2026, 12, 23) and rc.JUDGE_AT == 40
    assert rc.COST_BP == {"NIFTY": 2.5, "BANKNIFTY": 3.0, "FINNIFTY": 3.5, "MIDCPNIFTY": 4.0}


def test_puts_added_more_is_a_long_call_entered_at_the_10_00_reading(logs):
    logs(_path(_rows(375, put_add=150), 46, 0.5))                      # 09:15 .. 15:29
    c = rc._call_of("NIFTY", DAY)
    assert c["call"] == 1 and c["entry_t"] == pd.Timestamp(f"{DAY} 10:00")
    assert c["exit_why"] == "close" and c["exit_t"] == pd.Timestamp(f"{DAY} 15:25") and c["final"]
    assert c["gross_bp"] > 0 and c["net_bp"] == pytest.approx(c["gross_bp"] - 2.5)


def test_nothing_after_10_00_changes_the_call(logs):
    a = _rows(375, put_add=150)
    b = [dict(r) for r in a]
    for i, r in enumerate(b):                                          # after 10:00: calls pile in
        if i > 45:
            r["k"] = [[k[0], *k[1:3], k[3] + 900 * i, *k[4:]] for k in r["k"]]
    logs(a)
    ca = rc._call_of("NIFTY", DAY)
    logs(b)
    cb = rc._call_of("NIFTY", DAY)
    assert (ca["call"], ca["entry_t"], ca["entry_u"]) == (cb["call"], cb["entry_t"], cb["entry_u"])


def test_the_disaster_stop_fills_at_the_reading_that_crossed(logs):
    logs(_path(_rows(375, put_add=150), 46, -3.0))                      # LONG, then 3 pts a minute down
    c = rc._call_of("NIFTY", DAY)
    assert c["call"] == 1 and c["exit_why"] == "stop" and c["final"]
    assert -66 < c["gross_bp"] <= -60                                  # first reading past 60 bp
    assert c["exit_t"] < pd.Timestamp(f"{DAY} 11:00")


def test_timer_and_a_running_day(logs):
    logs(_path(_rows(375, put_add=150), 46, 0.5))
    assert rc._call_of("NIFTY", DAY, upto="09:55")["call"] is None    # before the call
    c = rc._call_of("NIFTY", DAY, upto="12:00")
    assert c["call"] == 1 and c["exit_why"] == "open" and not c["final"]
    assert c["exit_t"] <= pd.Timestamp(f"{DAY} 12:00:59")
    logs(_path(_rows(225, put_add=150), 46, 0.5))                       # a past log that stopped at 12:59
    assert rc._call_of("NIFTY", DAY)["exit_why"] == "close (log ended early)"


def test_flat_or_no_reading_is_no_trade(logs):
    logs(_rows(375))                                                   # nothing added either side
    c = rc._call_of("NIFTY", DAY)
    assert c["call"] in (0, None) and "no trade" in c["why"] and "net_bp" not in c
    logs(_rows(375, start="10:30", put_add=150))                       # first reading after 10:00
    assert rc._call_of("NIFTY", DAY)["call"] is None


def test_ledger_is_forward_only_and_never_rewritten(logs, monkeypatch, tmp_path):
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    monkeypatch.setattr(rc, "WRITE", True)
    logs(_path(_rows(375, put_add=150), 46, 0.5))
    c = rc._call_of("NIFTY", DAY)
    assert not rc.record("NIFTY", DAY, c)                              # before the rule existed
    fwd = dt.date(2026, 12, 23)
    assert rc.record("NIFTY", fwd, c)
    assert not rc.record("NIFTY", fwd, dict(c, gross_bp=999.0, net_bp=999.0))
    assert not rc.record("BANKNIFTY", fwd, dict(c, final=False))       # a running day waits
    x = rc.load()
    assert len(x) == 1 and x["net_bp"].iloc[0] == pytest.approx(c["net_bp"])
    s = rc.score(x, "NIFTY")
    assert s["n"] == 1 and "too early" in rc.verdict(s)


def test_render_shows_both_indices_and_the_rule(logs, monkeypatch, tmp_path):
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    logs(_path(_rows(375, put_add=150), 46, 0.5))
    out = []

    class St:
        def markdown(self, x, **k):
            out.append(x)

        def caption(self, x, **k):
            out.append(x)
    rc.render(St(), "NIFTY", DAY)
    html = next(x for x in out if "<table" in x)
    assert "\n" not in html and "NIFTY" in html and "BANKNIFTY" in html and "▲ LONG" in html
    assert any("Judged after 40 forward trades" in x for x in out)


def test_the_ledger_is_written_with_the_box_shut(monkeypatch):
    """29 Dec 2026: the box runs nothing while shut, so its daily record goes on by itself."""
    import threading
    calls = []
    monkeypatch.setattr(rc, "catch_up", lambda today, cal: calls.append(today))
    monkeypatch.setattr(rc, "_DONE", set())
    now = dt.datetime(2026, 12, 30, 11, 0)
    assert rc.catch_up_soon(now, None) is False                             # the usual IV change is still loading
    assert rc.catch_up_soon(now, {"x": 1}) and not rc.catch_up_soon(now, {"x": 1})
    assert rc.catch_up_soon(now.replace(hour=16), {"x": 1})                 # once more after the close
    for t in threading.enumerate():
        if t.name == "rod-call":
            t.join(5)
    assert calls == [now.date()] * 2
