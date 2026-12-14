"""NSE quote tape: real intraday volume + VWAP for the NSE-fed board (eqbtst/nse_tape.py)."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from eqbtst import config, indicators, live
from eqbtst import nse_tape as nt

DAY = dt.date(2026, 12, 10)


@pytest.fixture
def tape(tmp_path, monkeypatch):
    monkeypatch.setattr(nt, "TAPE_DIR", tmp_path)
    monkeypatch.setattr(nt, "_MEMO", {})
    monkeypatch.setattr(nt, "_STATE", {"at": 0.0, "last_t": None, "day": None})

    def write(snaps):
        with (tmp_path / f"tape_{DAY:%Y%m%d}.jsonl").open("w", encoding="utf-8") as f:
            for t, v, val in snaps:
                f.write(json.dumps({"t": f"2026-12-10T{t}", "r": {"ABC": [100.0, v, val]}}) + "\n")
    return write


def bars(start="09:15", n=6, freq=5, px=100.0):
    ts = pd.date_range(f"2026-12-10 {start}", periods=n, freq=f"{freq}min")
    return pd.DataFrame({"ts": ts, "open": px, "high": px, "low": px, "close": px, "volume": 0.0})


def test_bar_volume_is_the_difference_of_cumulative_snapshots(tape):
    # snapshots at the END of bars: 09:20:00 belongs to the 09:15 bar
    tape([("09:20:00", 1000, 100_000), ("09:25:00", 1600, 161_000), ("09:30:00", 1600, 161_000),
          ("09:35:00", 2600, 263_000)])
    b = nt.with_volume("ABC", bars(), 5)
    assert b["volume"].tolist() == [1000, 600, 0, 1000, 0, 0]       # 09:40/09:45 not seen yet
    assert b["value"].tolist()[:4] == [100_000, 61_000, 0, 102_000]
    assert indicators.vwap(b) == pytest.approx(263_000 / 2600)        # the exchange's VWAP


def test_late_tape_start_lumps_the_morning_on_its_first_bar(tape):
    tape([("10:31:10", 50_000, 5_000_000), ("10:32:10", 51_000, 5_101_000)])
    b = nt.with_volume("ABC", bars("10:15", 5, 5), 5)
    # 10:15 / 10:20 / 10:25: nothing seen; the 10:30 bar holds everything up to 10:32:10
    assert b["volume"].tolist() == [0, 0, 0, 51_000, 0]
    vw = nt.session_vwap_series(b)
    assert np.isnan(vw[:3]).all() and vw[3] == pytest.approx(5_101_000 / 51_000)


def test_no_tape_leaves_bars_untouched(tape):
    b = bars()
    assert nt.with_volume("NOPE", b, 5) is b


def test_nse_glitch_never_makes_negative_volume(tape):
    tape([("09:20:00", 1000, 100_000), ("09:25:00", 900, 90_000), ("09:30:00", 1500, 150_000)])
    b = nt.with_volume("ABC", bars(), 5)
    assert (b["volume"] >= 0).all() and b["volume"].sum() == 1500


def test_tick_writes_new_stamps_only_in_session(tape, tmp_path):
    rows = {"ABC": {"lastPrice": 101, "totalTradedVolume": 10, "totalTradedValue": 1010,
                    "lastUpdateTime": "2026-12-10 10:00:01"},
            "BAD": {"lastPrice": 0, "totalTradedVolume": 0, "totalTradedValue": 0}}
    now = dt.datetime(2026, 12, 10, 10, 0, 5)
    assert nt.tick(now, fetch=lambda: rows)
    nt._STATE["at"] = 0.0
    assert not nt.tick(now, fetch=lambda: rows)                 # same NSE stamp: nothing new
    nt._STATE["at"] = 0.0
    assert not nt.tick(dt.datetime(2026, 12, 10, 16, 0), fetch=lambda: rows)   # after the bell
    old = dict(rows, ABC=dict(rows["ABC"], lastUpdateTime="2026-12-09 15:30:00"))
    nt._STATE["at"] = 0.0
    assert not nt.tick(dt.datetime(2026, 12, 11, 10, 0), fetch=lambda: old)    # holiday
    lines = (tmp_path / "tape_20261210.jsonl").read_text().splitlines()
    assert len(lines) == 1 and "BAD" not in json.loads(lines[0])["r"]


def test_trigger_fires_on_nse_bars_with_tape_volume(tape):
    """The footprint on NSE-fed bars: up >= 1%, closing strong, above the exchange's VWAP and
    on pace for >= 2x a normal day — all four legs from real data."""
    n = 12
    b = bars("09:15", n, 5)
    px = np.linspace(100, 104, n)
    b["open"], b["close"], b["high"], b["low"] = px - 0.1, px, px + 0.05, px - 0.2
    cum = np.cumsum(np.full(n, 40_000.0))
    tape([((pd.Timestamp("2026-12-10 09:20") + pd.Timedelta(minutes=5 * i)).strftime("%H:%M:00"),
           cum[i], float((cum[i]) * 101.0)) for i in range(n)])
    b = nt.with_volume("ABC", b, 5)
    t, p = live._formed_at(b, prev_close=100.0, ref_avg_vol=500_000.0)
    assert t is not None and p >= 101.0
    # the same bars WITHOUT the tape (old behaviour): VWAP == price, the trigger is dead
    assert live._formed_at(bars("09:15", n, 5).assign(close=px, high=px + 0.05, low=px - 0.2),
                           prev_close=100.0, ref_avg_vol=500_000.0)[0] is None


def _px_tape(tmp_path, rows):
    with (tmp_path / f"tape_{DAY:%Y%m%d}.jsonl").open("w", encoding="utf-8") as f:
        for t, px, v in rows:
            f.write(json.dumps({"t": f"2026-12-10T{t}", "r": {"ABC": [px, v, v * px]}}) + "\n")


def test_past_session_bars_rebuilt_from_tape(tape, tmp_path):
    _px_tape(tmp_path, [("09:16:00", 100.0, 10), ("09:20:00", 103.0, 20), ("09:29:00", 99.0, 30),
                        ("09:31:00", 101.0, 45)])
    b = nt.bars_for_day("ABC", DAY, 15)
    assert b["ts"].dt.strftime("%H:%M").tolist() == ["09:15", "09:30"]
    assert b.iloc[0][["open", "high", "low", "close"]].tolist() == [100.0, 103.0, 99.0, 99.0]
    assert b["volume"].tolist() == [30, 15]


def test_fill_gaps_adds_only_missing_bars_never_overwrites_cache(tape, tmp_path):
    # 14 Dec 2026: a session the board was not open on (no cache) blanked every 1h/4h frame.
    _px_tape(tmp_path, [("09:16:00", 100.0, 10), ("09:31:00", 101.0, 45)])
    cached = pd.DataFrame({"ts": [pd.Timestamp("2026-12-10 09:15")], "open": [1.0], "high": [1.0],
                           "low": [1.0], "close": [1.0], "volume": [999.0]})
    g = nt.fill_gaps("ABC", cached, today=dt.date(2026, 12, 11))
    assert g["ts"].tolist() == [pd.Timestamp("2026-12-10 09:30")]    # broker 09:15 bar kept
    assert nt.fill_gaps("ABC", cached, today=DAY).empty              # today is never "past"
