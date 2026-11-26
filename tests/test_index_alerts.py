from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from eqbtst import index_alerts as ia
from eqbtst import index_fno as f

DAY = dt.date(2026, 11, 23)
NOW = dt.datetime(2026, 11, 23, 9, 42)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ia, "path", lambda day: tmp_path / f"alerts_{day:%Y%m%d}.jsonl")
    return tmp_path


def _e(key, t="2026-11-23T09:40:00", push=True, kind="cycle", text="x"):
    return dict(id=f"NIFTY:{kind}:{key}", code="NIFTY", kind=kind, t=t, text=text, push=push)


def test_record_dedupes_and_pushes_once(store):
    first = ia.record("NIFTY", DAY, [_e("a"), _e("b", push=False)], NOW)
    assert [r["id"] for r in first] == ["NIFTY:cycle:a"]
    assert ia.record("NIFTY", DAY, [_e("a"), _e("b", push=False)], NOW) == []
    assert len(ia.load(DAY)) == 2


def test_record_upgrades_a_running_block_that_crosses_the_bar(store):
    # 09:38: the block is half built, below the push bar — recorded, not pushed
    assert ia.record("NIFTY", DAY, [_e("blk", push=False, text="1.3x")],
                     dt.datetime(2026, 11, 23, 9, 38)) == []
    # 09:42: same block, now over the bar — pushed once, with the new numbers
    up = ia.record("NIFTY", DAY, [_e("blk", push=True, text="1.8x")], NOW)
    assert len(up) == 1 and up[0]["upgraded"] and up[0]["text"] == "1.8x"
    assert ia.record("NIFTY", DAY, [_e("blk", push=True, text="2.2x")], NOW) == []
    latest = ia.load(DAY, "NIFTY", latest=True)
    assert len(latest) == 1 and latest[0]["text"] == "1.8x" and latest[0]["pushed"]


def test_record_keeps_but_does_not_push_old_news(store):
    # the process started late: a 09:00-ish event seen at 13:00 is recorded silently
    late = dt.datetime(2026, 11, 23, 13, 0)
    assert ia.record("NIFTY", DAY, [_e("old", t="2026-11-23T09:45:00")], late) == []
    rows = ia.load(DAY)
    assert len(rows) == 1 and rows[0]["pushed"] is False
    # and a later scan cannot 'upgrade' stale news into a push either
    assert ia.record("NIFTY", DAY, [_e("old", t="2026-11-23T09:45:00")], late) == []
    assert len(ia.load(DAY)) == 1


def test_plain_strips_page_markup():
    md = "🔴 **09:30 · 25,700 ★ · call writers in +101,749** · :orange[block still running]"
    assert ia.plain(md) == "🔴 09:30 · 25,700  · call writers in +101,749 · block still running"


def _stt(first_rows, later=True):
    recs = []
    b0 = pd.Timestamp("2026-11-23 09:15")
    for k, side, d_oi, oi in first_rows:
        recs.append(dict(block=b0, t=b0 + pd.Timedelta("14min"), K=k, side=side, d_oi=d_oi,
                         oi=oi, state="Short build-up", lean=-1))
    if later:
        recs.append(dict(block=b0 + pd.Timedelta("15min"), t=b0 + pd.Timedelta("29min"),
                         K=25_000.0, side="CE", d_oi=10.0, oi=1e5, state="x", lean=0))
    return pd.DataFrame(recs)


def test_opening_block_waits_for_the_block_to_close_and_takes_the_largest_share():
    rows = [(25_000.0 + 100 * i, s, 1_000.0, 100_000.0) for i in range(5) for s in ("CE", "PE")]
    rows[3] = (25_100.0, "PE", -30_000.0, 100_000.0)
    assert ia.opening_block(_stt(rows, later=False)) is None        # 09:15 block still open
    ob = ia.opening_block(_stt(rows))
    assert ob["K"] == 25_100.0 and ob["side"] == "PE" and ob["d_oi"] == -30_000.0
    assert ob["share"] == pytest.approx(30_000 / 500_000)


def test_tick_skips_a_frozen_feed_and_weekends(store, monkeypatch):
    called = []
    monkeypatch.setattr(ia, "scan", lambda *a, **k: called.append(a) or [])
    monkeypatch.setattr(ia, "_beat", lambda *a: None)
    monkeypatch.setattr(f, "_st", lambda code: {"nearest": "2026-11-24"})
    stale = [dict(t="2026-11-23T09:30:00", u=25_000.0)]
    monkeypatch.setattr(f, "chain_log", lambda code, day, e: stale)
    ia._LAST.clear()
    ia.tick(dt.datetime(2026, 11, 23, 9, 42))         # last reading 12 min old: no scan
    assert called == []
    ia._LAST.clear()
    ia.tick(dt.datetime(2026, 11, 22, 10, 0))         # Sunday
    assert called == []
    ia._LAST.clear()
    monkeypatch.setattr(f, "chain_log", lambda code, day, e: [dict(t="2026-11-23T09:41:00",
                                                                   u=25_000.0)])
    ia.tick(dt.datetime(2026, 11, 23, 9, 42))
    assert len(called) == len(f.CODES)


def test_toast_is_inert_under_pytest():
    assert ia.toast("t", "b") is False
