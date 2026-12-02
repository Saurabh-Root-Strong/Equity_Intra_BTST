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


# ── audit of 1 Dec 2026 ──────────────────────────────────────────────────────────────────
def _chain(upto, jump, base=lambda i: 50_000.0, big=4_000.0, day="2026-11-23", exp="2026-11-30"):
    """17 strikes, a reading a minute from 09:16; the 25,000 call gains `big` a minute in the
    10:00 block; `jump(i)` adds to its OI afterwards."""
    from eqbtst import index_fno as f
    out = []
    for i in range(upto):
        t = pd.Timestamp(f"{day} 09:16:30") + pd.Timedelta(minutes=i)
        k = []
        for j in range(17):
            K = 24_200.0 + 100 * j
            row = [K]
            for sd in ("CE", "PE"):
                oi = 100_000.0 + 40 * i
                if K == 25_000.0 and sd == "CE":
                    oi += big * min(max(i - 44, 0), 15) + jump(i)
                row += [100.0 - 0.5 * i, -1.0, oi, oi - base(i), 1e6 + 9_000.0 * i, 12.0, None,
                        None]
            k.append(row)
        out.append({"t": t.isoformat(), "e": exp, "u": 25_000.0, "a": 25_000.0, "F": 25_000.0,
                    "o": 25_000.0, "k": k, "v": [[r[0], 12 - 0.1 * i, 12 - 0.1 * i] for r in k]})
    assert f.NF == 8
    return out


@pytest.fixture
def quiet(monkeypatch, store):
    from eqbtst import index_scorecard as sc
    ks = [24_200.0 + 100 * j for j in range(17)]
    monkeypatch.setattr(sc, "ladder_for", lambda rows, code, day: (ks, 25_000.0, 100.0))
    monkeypatch.setattr(f, "or_calib", lambda: None)
    monkeypatch.setattr(f, "base_truth", lambda *a: {})
    monkeypatch.setattr(f, "stage_prior", lambda *a: None)     # the monthly rule here
    monkeypatch.setattr(f, "wrong_side", lambda df, k: {"events": pd.DataFrame()})
    monkeypatch.setattr(ia, "open_history", lambda code, day: [0.0001] * 12)
    rec = dict(a=20_000.0, d_oi=20_000.0, day="2026-11-20", block="10:00", K=25_000.0)
    monkeypatch.setattr(f, "cycle_prior", lambda *a: dict(logged=[DAY], missing=[], max={
        "CE": rec, "PE": dict(rec)}, prev_exp=None))


def _kinds(ev):
    return {e["kind"]: e for e in ev}


def test_scan_says_what_changed_and_what_the_reading_is_worth(quiet):
    ev = ia.scan("NIFTY", DAY, _chain(70, lambda i: 0.0))
    for k in ("block", "cycle"):
        t = _kinds(ev)[k]["text"]
        assert "call OI +" in t and "premium" in t and "IV" in t
        assert "index UP" not in t and "index DOWN" not in t
        assert "→ call " in t
        for gone in ("most probable", "strong:", "fair:", "weak:", "too early"):
            assert gone not in t, gone
        assert "<" not in t            # a notification is plain text
    running = ia.scan("NIFTY", DAY, _chain(56, lambda i: 0.0))
    assert "→ call " in _kinds(running)["cycle"]["text"]
    assert "undo" not in _kinds(ev)


def test_block_done():
    d = DAY
    assert not ia.block_done(d, "10:00", f"{d} 10:16:59")
    assert ia.block_done(d, "10:00", f"{d} 10:17:00")
    assert ia.block_done(d, "15:15", f"{d} 15:28:00")         # the last block: 15:28 is final
    assert not ia.block_done(d, "15:15", f"{d} 15:27:59")


def _cyc(ev):
    return [e for e in ev if e["kind"] in ("block", "cycle") and e.get("blk") == "10:00"]


def test_a_running_block_says_so_and_is_settled_once(quiet):
    """Flagged at 10:12 on what it held; the block ends 10:15; at 10:17 the text is final."""
    early = ia.scan("NIFTY", DAY, _chain(57, lambda i: 0.0))
    assert _cyc(early) and all(e["text"].endswith(ia.RUNNING) for e in _cyc(early))
    now = dt.datetime(2026, 11, 23, 10, 13)
    ia.record("NIFTY", DAY, early, now)
    rows = _chain(60, lambda i: 0.0)                        # 10:15:30: ended, not settled
    assert ia.finalize("NIFTY", DAY, rows, ia.scan("NIFTY", DAY, rows), {"block", "cycle"},
                       now) == 0
    rows = _chain(70, lambda i: 0.0)
    ok: set = set()
    late = ia.scan("NIFTY", DAY, rows, ok)
    assert ok == {"block", "cycle"}
    assert not any(e["text"].endswith(ia.RUNNING) for e in _cyc(late))
    n = ia.finalize("NIFTY", DAY, rows, late, ok, now)
    assert n == len(_cyc(early)) and n >= 2
    got = {r["id"]: r for r in ia.load(DAY, "NIFTY", latest=True)}
    for e in _cyc(early):
        r = got[e["id"]]
        assert r["final"] and r["t1"] == e["t"] and r["kt"] == rows[-1]["t"][:19]
        assert ia.RUNNING not in r["text"] and r["pushed"] == bool(e["push"])
        assert abs(r["d_oi"]) >= abs(e["d_oi"])               # the whole block, not part
    assert ia.finalize("NIFTY", DAY, rows, late, ok, now) == 0          # once
    assert ia.record("NIFTY", DAY, late, now) == []                      # no second push


def test_a_flag_that_did_not_last_says_so(quiet):
    early = ia.scan("NIFTY", DAY, _chain(57, lambda i: 0.0))
    ia.record("NIFTY", DAY, early, NOW)
    rows = _chain(70, lambda i: -40_000.0 if 58 <= i else 0.0)    # shrank after the flag
    ev = [e for e in ia.scan("NIFTY", DAY, rows) if e["id"] not in {x["id"] for x in early}]
    assert ia.finalize("NIFTY", DAY, rows, ev, set(), NOW) == 0          # rule never ran
    assert ia.finalize("NIFTY", DAY, rows, ev, {"block", "cycle"}, NOW) == len(_cyc(early))
    for r in ia.load(DAY, "NIFTY", latest=True):
        if r["id"] in {e["id"] for e in _cyc(early)}:
            assert r["gone"] and "No longer" in r["text"] and "while the block ran" in r["text"]
    rows = _chain(80, lambda i: -40_000.0 if 58 <= i else 0.0)
    assert ia.undo_events("NIFTY", DAY, rows) == []                      # gone: no ↩ too


def test_an_upgrade_while_running_keeps_the_first_sighting_through_final(quiet):
    early = [dict(e, push=False) for e in ia.scan("NIFTY", DAY, _chain(55, lambda i: 0.0))]
    ia.record("NIFTY", DAY, early, dt.datetime(2026, 11, 23, 10, 11))
    mid = [dict(e, push=True) for e in ia.scan("NIFTY", DAY, _chain(58, lambda i: 0.0))]
    ia.record("NIFTY", DAY, mid, dt.datetime(2026, 11, 23, 10, 14))
    rows = _chain(70, lambda i: 0.0)
    ia.finalize("NIFTY", DAY, rows, ia.scan("NIFTY", DAY, rows), {"block", "cycle"}, NOW)
    first = {e["id"]: e["t"] for e in _cyc(early)}
    hit = [r for r in ia.load(DAY, "NIFTY", latest=True) if r["id"] in first]
    assert hit and all(r["final"] and r["t1"] == first[r["id"]] for r in hit)


def test_tick_settles_during_the_session(store, monkeypatch):
    seen = []
    monkeypatch.setattr(ia, "scan", lambda *a, **k: [])
    monkeypatch.setattr(ia, "undo_events", lambda *a: [])
    monkeypatch.setattr(ia, "finalize", lambda code, *a: seen.append(code) or 0)
    monkeypatch.setattr(ia, "_beat", lambda *a: None)
    monkeypatch.setattr(f, "_st", lambda code: {"nearest": "2026-11-24"})
    monkeypatch.setattr(f, "chain_log", lambda code, day, e: [dict(t="2026-11-23T10:19:00",
                                                                   u=25_000.0)])
    ia._LAST.clear()
    ia.tick(dt.datetime(2026, 11, 23, 10, 20))
    assert seen == list(f.CODES)


def test_upgrade_keeps_the_first_sighting_and_final_text(quiet):
    early = [dict(e, push=False) for e in ia.scan("NIFTY", DAY, _chain(57, lambda i: 0.0))]
    ia.record("NIFTY", DAY, early, dt.datetime(2026, 11, 23, 10, 13))
    rows = _chain(70, lambda i: 0.0)
    late = ia.scan("NIFTY", DAY, rows)
    ia.finalize("NIFTY", DAY, rows, late, {"block", "cycle"}, NOW)
    up = [dict(e, push=True) for e in late if e["id"] in {x["id"] for x in _cyc(early)}]
    assert ia.record("NIFTY", DAY, up, dt.datetime(2026, 11, 23, 10, 18))
    for r in ia.load(DAY, "NIFTY", latest=True):
        if r["id"] in {e["id"] for e in up}:
            assert r["final"] and r["upgraded"] and r["t1"] < r["t"]


def test_strip_is_point_in_time(quiet):
    """Rewound to 10:14 the half text shows; at 10:30 the final one (known from the 10:25 reading), under the first time."""
    import contextlib
    early = ia.scan("NIFTY", DAY, _chain(57, lambda i: 0.0))
    ia.record("NIFTY", DAY, early, dt.datetime(2026, 11, 23, 10, 13))
    rows = _chain(70, lambda i: 0.0)
    ia.finalize("NIFTY", DAY, rows, ia.scan("NIFTY", DAY, rows), {"block", "cycle"}, NOW)
    out = []

    class S:
        session_state: dict = {}

        def markdown(self, x, **k):
            out.append(x)
        caption = markdown

        def container(self, **k):
            return contextlib.nullcontext()

        def expander(self, *a, **k):
            return contextlib.nullcontext()

        def columns(self, n):
            return [self] * len(n)

        def toggle(self, *a, value=False, **k):
            return value

    for hm, half in (("10:14:00", True), ("10:25:00", True), ("10:30:00", False)):
        out.clear()
        ia.render_strip(S(), "NIFTY", DAY, {"t": f"{DAY}T{hm}"}, False)
        cyc = [x for x in out if "10:00" in x and "Alerts today" not in x]
        assert cyc and all((ia.RUNNING.strip(" ·") in x) == half for x in cyc), (hm, cyc)
        assert all("`10:12`" in x for x in cyc)                # the first sighting's time


def test_tick_settles_after_the_close(store, monkeypatch):
    seen = []
    monkeypatch.setattr(ia, "unsettled", lambda day, code, t: [1] if code == "NIFTY" else [])
    monkeypatch.setattr(ia, "scan", lambda *a, **k: [])
    monkeypatch.setattr(ia, "record", lambda *a, **k: seen.append("record") or [])
    monkeypatch.setattr(ia, "finalize", lambda code, *a: seen.append(code) or 0)
    monkeypatch.setattr(ia, "_beat", lambda *a: None)
    monkeypatch.setattr(f, "_st", lambda code: {"nearest": "2026-11-24"})
    monkeypatch.setattr(f, "chain_log", lambda code, day, e: [dict(t="2026-11-23T15:29:00",
                                                                   u=25_000.0)])
    ia._LAST.clear()
    ia.tick(dt.datetime(2026, 11, 23, 15, 45))
    assert seen == ["NIFTY"]
    ia._LAST.clear()
    ia.tick(dt.datetime(2026, 11, 23, 15, 51))
    assert seen == ["NIFTY"]


def test_the_hover_no_longer_claims_60_percent():
    import inspect
    src = inspect.getsource(f)
    assert "60-62%" not in src and "64-66%" not in src and "45-46% of 78 days" in src


@pytest.mark.parametrize("back,when", [(-35_000.0, "half"), (-60_000.0, "whole")])
def test_an_undone_alert_is_followed_up_once(quiet, back, when):
    """Half or ALL of it taken back. The whole one vanishes from a fresh scan's records."""
    now = dt.datetime(2026, 11, 23, 10, 25)
    first = ia.scan("NIFTY", DAY, _chain(64, lambda i: 0.0))
    ia.record("NIFTY", DAY, first, now)
    rows = _chain(80, lambda i: back if i >= 65 else 0.0)
    assert ia.undo_events("NIFTY", DAY, _chain(64, lambda i: 0.0)) == []
    ev = ia.undo_events("NIFTY", DAY, rows)
    assert len(ev) == 1 and "half of it was gone by 10:21" in ev[0]["text"]
    assert "call OI +" in ev[0]["text"] and ia.ICON["undo"]
    if when == "whole":
        assert not [e for e in ia.scan("NIFTY", DAY, rows)
                    if e["kind"] == "cycle" and e["blk"] == "10:00" and e["side"] == "CE"]
    assert len(ia.record("NIFTY", DAY, ev, now)) == 1
    assert ia.record("NIFTY", DAY, ia.undo_events("NIFTY", DAY, rows), now) == []


def test_undo_is_pushed_only_if_its_alert_was(quiet):
    first = [dict(e, push=False) for e in ia.scan("NIFTY", DAY, _chain(64, lambda i: 0.0))]
    ia.record("NIFTY", DAY, first, NOW)
    ev = ia.undo_events("NIFTY", DAY, _chain(80, lambda i: -35_000.0 if i >= 65 else 0.0))
    assert len(ev) == 1 and ev[0]["push"] is False
    assert ia.undo_events("BANKNIFTY", DAY, _chain(
        80, lambda i: -35_000.0 if i >= 65 else 0.0)) == []


def test_undo_survives_rows_stored_before_it_existed(quiet):
    ia.record("NIFTY", DAY, [_e("old")], NOW)              # no K / side / d_oi
    assert ia.undo_events("NIFTY", DAY, _chain(80, lambda i: 0.0)) == []


def test_tick_runs_the_follow_up(store, monkeypatch):
    seen = []
    monkeypatch.setattr(ia, "scan", lambda *a, **k: [])
    monkeypatch.setattr(ia, "undo_events", lambda code, day, rows: seen.append(code) or [])
    monkeypatch.setattr(ia, "_beat", lambda *a: None)
    monkeypatch.setattr(f, "_st", lambda code: {"nearest": "2026-11-24"})
    monkeypatch.setattr(f, "chain_log", lambda code, day, e: [dict(t="2026-11-23T09:41:00",
                                                                   u=25_000.0)])
    ia._LAST.clear()
    ia.tick(dt.datetime(2026, 11, 23, 9, 42))
    assert seen == list(f.CODES)


def test_scan_drops_tiny_blocks(quiet, monkeypatch):
    monkeypatch.setattr(f, "cycle_prior", lambda *a: dict(logged=[DAY], missing=[], max={
        "CE": dict(a=5.0, d_oi=5.0)}, prev_exp=None))
    al = pd.DataFrame([dict(block=pd.Timestamp("2026-11-23 10:00"), t=pd.Timestamp(
        "2026-11-23 10:14"), K=25_000.0, side="CE", d_oi=9.0, state="Short build-up", lean=-1,
        ratio=40.0, typical=1.0, share=0.5, gap=False, undone=False)])
    monkeypatch.setattr(f, "unusual_blocks", lambda s, m: al)
    monkeypatch.setattr(f, "cycle_records", lambda s, p, m: al.assign(
        a=9.0, beat=[dict(a=5.0)])[["block", "t", "K", "side", "d_oi", "state", "lean", "a",
                                    "beat"]])
    assert not {"block", "cycle"} & set(_kinds(ia.scan("NIFTY", DAY, _chain(70, lambda i: 0.0))))


def test_scan_expiry_day_needs_a_bigger_record_to_push(quiet):
    ev = _kinds(ia.scan("NIFTY", DAY, _chain(70, lambda i: 0.0)))
    assert ev["cycle"]["push"] is True                    # 3.0x on a normal day
    exp = _kinds(ia.scan("NIFTY", DAY, _chain(70, lambda i: 0.0, big=3_000.0,
                                              exp=DAY.isoformat())))
    assert exp["cycle"]["push"] is False                  # 2.3x on expiry day


@pytest.mark.parametrize("weeks,want", [(2, True), (1, False)])
def test_scan_weekly_compares_the_same_stage(quiet, monkeypatch, weeks, want):
    rec = dict(a=20_000.0, d_oi=20_000.0, day="2026-11-18", block="10:00", K=25_000.0)
    sp = dict(left=0, weeks=[DAY] * weeks, skipped=[], max={"CE": rec, "PE": dict(rec)})
    monkeypatch.setattr(f, "stage_prior", lambda *a: sp)
    monkeypatch.setattr(f, "cycle_prior", lambda *a: pytest.fail("monthly rule used"))
    ok: set = set()
    ev = _kinds(ia.scan("NIFTY", DAY, _chain(70, lambda i: 0.0, big=3_000.0,
                                             exp=DAY.isoformat()), ok))
    assert ("cycle" in ev) is want and ("cycle" in ok) is want  # too few weeks: never judged
    if want:
        t = ev["cycle"]["text"]
        assert "block for expiry day in 3 weeks" in t and "contract's cycle" not in t
        assert ev["cycle"]["push"] is True        # 2.3x: expiry days meet expiry days now


def test_opening_alert_is_silent_while_yesterdays_oi_flips(quiet):
    ok = _chain(20, lambda i: 9_000.0)
    assert "open" in _kinds(ia.scan("NIFTY", DAY, ok))
    assert "call OI" in _kinds(ia.scan("NIFTY", DAY, ok))["open"]["text"]
    flip = _chain(20, lambda i: 9_000.0, base=lambda i: 50_000.0 if i % 4 < 2 else 90_000.0)
    assert "open" not in _kinds(ia.scan("NIFTY", DAY, flip))
