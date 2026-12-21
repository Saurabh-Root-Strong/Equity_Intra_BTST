"""User, 21 Dec 2026: the `sector tilt` cell leads with DCM Sector Performance's sector and
sub-sector stance -- `sector ┃ sub-sector ┃ tilt`."""
import datetime as dt
import io

import numpy as np
import pandas as pd
import pytest

from eqbtst import config, sector_view as sv


def test_cell_words_and_pressure():
    assert sv._cell("long", 0.7749) == "🟢 LONG 77%"
    assert sv._cell("short", 0.41) == "🔴 SHORT 41%"
    assert sv._cell("flat", np.nan) == "⚪ FLAT"            # FLAT has no pressure (DCM too)
    assert sv._cell("long", np.nan) == "🟢 LONG"            # no model yet: the word alone
    assert sv._cell("short", 0.6, thin=True) == "🔴 SHORT 60% ·thin"
    assert sv._cell("no data", 0.5) == "—"


def test_prefix_keeps_the_tilt_and_marks_unmapped(monkeypatch):
    monkeypatch.setattr(sv, "views", lambda d: ({"AAA": ("🟢 LONG 77%", "🟢 LONG 64%")},
                                                {"reason": ""}))
    df = pd.DataFrame({"symbol": ["AAA", "ZZZ"], "sector tilt": ["🟢 OW #5/24", "⚪ NEUTRAL #9/24"]})
    out = sv.prefix(df, dt.date(2026, 12, 18))
    assert out.loc[0, "sector tilt"] == "🟢 LONG 77% ┃ 🟢 LONG 64% ┃ 🟢 OW #5/24"
    assert out.loc[1, "sector tilt"] == "— ┃ — ┃ ⚪ NEUTRAL #9/24"   # not in DCM's map
    assert df.loc[0, "sector tilt"] == "🟢 OW #5/24"                   # input untouched


def test_prefix_degrades_to_a_dash_or_hourglass(monkeypatch):
    df = pd.DataFrame({"symbol": ["AAA"], "sector tilt": ["🟢 OW"]})
    monkeypatch.setattr(sv, "views", lambda d: ({}, {"reason": "locked"}))
    assert sv.prefix(df, dt.date(2026, 12, 18)).loc[0, "sector tilt"] == "— ┃ — ┃ 🟢 OW"
    monkeypatch.setattr(sv, "views", lambda d: ({}, {"reason": "⏳", "building": True}))
    assert sv.prefix(df, dt.date(2026, 12, 18)).loc[0, "sector tilt"] == "⏳ ┃ ⏳ ┃ 🟢 OW"
    # no tilt column / no symbol: returned as-is, never a raise
    assert sv.prefix(pd.DataFrame({"x": [1]}), dt.date(2026, 12, 18)).columns.tolist() == ["x"]


def test_a_failed_read_is_retried_not_cached(monkeypatch):
    calls = []

    def flaky(day):
        calls.append(day)
        return ({}, {"reason": "locked"}) if len(calls) == 1 else ({"A": ("x", "y")}, {"reason": ""})
    monkeypatch.setattr(sv, "_read", flaky)
    monkeypatch.setattr(sv, "_CACHE", {})
    d = dt.date(2026, 12, 18)
    assert sv.views(d)[1]["reason"] == "locked"
    monkeypatch.setattr(sv, "_RETRY_S", 0)
    assert sv.views(d)[0] == {"A": ("x", "y")}
    sv.views(d)
    assert len(calls) == 2, "a success must be cached"


def test_board_wires_the_view_into_the_tilt_column():
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    i = src.index("def _wt(")
    body = src[i:src.index("\ndef ", i + 10)]
    assert "sector_tilt.annotate(" in body and "sector_view.prefix(" in body
    assert body.index("sector_tilt.annotate(") < body.index("sector_view.prefix(")
    assert "sector_view.HEADER" in src and "sector_view.clear_cache()" in src


def test_real_cells_match_the_dcm_board():
    """Live archive: every mapped stock gets its sector's stance, and the cell equals DCM's own
    sector board row for that sector."""
    if not config.DCM_DUCKDB.exists():
        pytest.skip("archive not reachable")
    v, meta = sv._read(dt.date(2026, 12, 21))
    if not v:
        pytest.skip(f"sector stance unavailable: {meta.get('reason')}")
    assert len(v) > 500
    sst = sv._sst()
    latest = sst.latest_session()
    f = sv._files(sst, latest)
    p = pd.read_parquet(f["panel"])
    d = pd.Timestamp(latest)
    s = pd.read_parquet(f["stocks"], filters=[("trade_date", ">=", d - pd.Timedelta(days=60))])
    m, _ = sst.pressure_model(p, d)
    sb = sst.board(p, s, d, m).set_index("sector")
    last = s.sort_values("trade_date").drop_duplicates("symbol", keep="last").set_index("symbol")
    for sym in ["RELIANCE", "TCS", "SUNPHARMA", "TATASTEEL"]:
        if sym in v and sym in last.index:
            r = sb.loc[str(last.loc[sym, "sector"])]
            assert v[sym][0] == sv._cell(r["stance"], r["pressure"]), sym
