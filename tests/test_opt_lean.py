"""Options 'Next 1–2 days (DCM)': DCM's own options word, shown as a description with its
measured (null) odds and the IV's 2-day range."""
import datetime as dt
import time

import numpy as np
import pandas as pd

from eqbtst import fno_master as fm
from eqbtst import opt_lean as ol
from eqbtst import opt_outlook as oo

DAY = dt.date(2026, 12, 22)
BN = {"d": dt.date(2026, 12, 21), "word": "bearish", "weekly": None, "r5": -0.012, "rel": "with price",
      "move": 0.0138, "spot": 59000.0, "up": 0.556, "n": 196, "up_all": 0.542, "t": 0.4}
NIFTY = dict(BN, word="bullish", weekly=dt.date(2026, 12, 22), r5=0.008, spot=26000.0, n=0, up=np.nan)


def _put(code, res, day=DAY, age=0.0):
    ol._C[(code, day)] = {"res": res, "t": time.time() - age}


def test_bank_nifty_row_is_dcms_word_with_its_null_odds_and_the_range():
    _put("BANKNIFTY", BN)
    r = ol.row("BANKNIFTY", DAY)
    assert "Mon 21 Dec" in r["now"] and "BEARISH" in r["now"] and "whole options book" in r["now"]
    assert "WITH the last 5 days' price" in r["now"] and "(-1.2%)" in r["now"]
    assert "rose 56 in 100 (196 cases)" in r["hist"] and "any day 54" in r["hist"] and "no edge" in r["hist"]
    assert "±814 pts" in r["size"] and "71 in 100" in r["size"]
    assert r["raw"] == -1 and r["kind"] == "size" and r["side"] == 0           # never a side verdict


def test_nifty_reads_its_weekly_with_the_nifty_study():
    _put("NIFTY", NIFTY)
    r = ol.row("NIFTY", DAY)
    assert "Nifty weekly (expiry 22 Dec)" in r["now"] and "BULLISH" in r["now"]
    assert "rose 58 in 100 (384 days)" in r["hist"] and "no edge" in r["hist"] and r["raw"] == 1


def test_balanced_and_quiet_are_flat_and_failures_say_so():
    _put("FINNIFTY", dict(BN, word="quiet", rel="no side"))
    assert ol.row("FINNIFTY", DAY)["raw"] == 0
    _put("MIDCPNIFTY", {"err": "DCM not readable"})
    r = ol.row("MIDCPNIFTY", DAY)
    assert "DCM options not read" in r["now"] and r["raw"] is None and r["kind"] == "few"


def test_a_session_behind_is_flagged():
    _put("BANKNIFTY", dict(BN, d=dt.date(2026, 12, 18)))
    assert "DCM a session behind" in ol.row("BANKNIFTY", DAY)["now"]
    assert ol._prev_busday(dt.date(2026, 12, 21)) == dt.date(2026, 12, 18)     # Monday → Friday


def test_first_read_runs_in_the_background(monkeypatch):
    calls = []
    monkeypatch.setattr(ol, "compute", lambda c, d: calls.append(c) or dict(BN))
    monkeypatch.setattr(ol, "AUTO_READ", True)
    r = ol.row("BANKNIFTY", DAY)
    assert "reading DCM" in r["now"] and r["raw"] is None
    for _ in range(50):
        if ("BANKNIFTY", DAY) in ol._C:
            break
        time.sleep(0.02)
    assert calls == ["BANKNIFTY"] and "BEARISH" in ol.row("BANKNIFTY", DAY)["now"]
    assert ol.stamp("BANKNIFTY", DAY) > 0


def test_options_table_and_master_carry_the_row():
    _put("BANKNIFTY", BN)
    from test_opt_outlook import _feats, _rows
    live = {"prim": "2026-12-29", "other": None, "note": "", "dte": 7,
            "b": _feats(_rows(150), DAY), "bo": pd.DataFrame()}
    rows = oo.outlook("BANKNIFTY", DAY, {"hist": None}, live)
    lean = rows[3]
    assert lean["h"] == ol.ROW and lean["stance"] == "SHORT" and lean["backed"] == ""
    assert "Size only" in lean["verdict"] and rows[4]["h"] == "To expiry (range)"
    m = {r["h"]: r for r in fm.master([], rows)}
    assert m["Next 1–2 days"]["opt"] is lean and m["To expiry"]["opt"] is rows[4]
    # no live chain: the DCM row still reads
    none = oo.outlook("BANKNIFTY", DAY, {"hist": None}, {"note": "no live expiry logged"})
    assert none[3]["stance"] == "SHORT" and "BEARISH" in none[3]["now"]
