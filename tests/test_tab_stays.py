"""`in tab since` -- the per-day tracker of when a name came onto the LONG / SHORT tab."""
import datetime as dt

from eqbtst import live


def _t(h, m, s=0):
    return h * 3600 + m * 60 + s


def _cell(view, sym, tab):
    return live.tab_label(view.get(sym, {}).get("t", {}).get(tab))


def test_first_sight_is_at_or_before():
    v = {}
    live.tab_step(v, {"LONG": ["A"]}, ["A", "B"], _t(10, 23))
    assert _cell(v, "A", "LONG") == "≤10:23"          # already there when first seen


def test_arrival_watched_is_exact_and_flicker_keeps_stay():
    v = {}
    live.tab_step(v, {"LONG": []}, ["A"], _t(10, 4))
    live.tab_step(v, {"LONG": ["A"]}, ["A"], _t(10, 5))
    assert _cell(v, "A", "LONG") == "10:05"
    live.tab_step(v, {"LONG": []}, ["A"], _t(10, 6))     # drops out ...
    assert _cell(v, "A", "LONG") is None
    live.tab_step(v, {"LONG": ["A"]}, ["A"], _t(10, 7))  # ... back inside the grace
    assert _cell(v, "A", "LONG") == "10:05"


def test_reentry_after_grace_is_second_stay():
    v = {}
    live.tab_step(v, {"LONG": []}, ["A"], _t(10, 4))
    live.tab_step(v, {"LONG": ["A"]}, ["A"], _t(10, 5))
    for m in range(6, 12):                              # watched outside for 6 minutes
        live.tab_step(v, {"LONG": []}, ["A"], _t(10, m))
    live.tab_step(v, {"LONG": ["A"]}, ["A"], _t(10, 12))
    assert _cell(v, "A", "LONG") == "10:12 · 2nd"


def test_side_flip_starts_new_tab_clock():
    v = {}
    live.tab_step(v, {"LONG": ["A"], "SHORT": []}, ["A"], _t(10, 58))
    live.tab_step(v, {"LONG": [], "SHORT": ["A"]}, ["A"], _t(11, 0))
    assert _cell(v, "A", "SHORT") == "11:00"            # watched it leave LONG
    assert _cell(v, "A", "LONG") is None


def test_unwatched_stretch():
    v = {}
    live.tab_step(v, {"LONG": []}, ["A"], _t(10, 4))
    live.tab_step(v, {"LONG": ["A"]}, ["A"], _t(10, 5))
    # board closed 10:05 -> 12:00, still on the tab: same stay, flagged
    live.tab_step(v, {"LONG": ["A"]}, ["A"], _t(12, 0))
    assert _cell(v, "A", "LONG") == "10:05 · gap"
    # board closed again and the name is now on SHORT: arrival time unknown
    live.tab_step(v, {"LONG": [], "SHORT": ["A"]}, ["A"], _t(14, 0))
    assert _cell(v, "A", "SHORT") == "≤14:00"


def test_back_after_gap_is_not_bridged():
    v = {}
    live.tab_step(v, {"LONG": []}, ["A"], _t(10, 4))
    live.tab_step(v, {"LONG": ["A"]}, ["A"], _t(10, 5))
    live.tab_step(v, {"LONG": []}, ["B"], _t(10, 6))     # A out of the universe (band moved)
    live.tab_step(v, {"LONG": ["A"]}, ["A"], _t(11, 0))
    assert _cell(v, "A", "LONG") == "10:05 · gap"         # never seen leave: same stay, flagged


def test_mark_tab_stays_persists_and_reads_back(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "_LIVE_STATE", tmp_path)
    monkeypatch.setattr(live, "_TAB_MEM", {})
    d = dt.datetime(2026, 12, 29, 10, 4)
    live.mark_tab_stays("x|raw", {"LONG": []}, ["A"], now=d)
    out = live.mark_tab_stays("x|raw", {"LONG": ["A"]}, ["A"], now=d.replace(minute=5))
    assert out == {"LONG": {"A": "10:05"}}
    assert (tmp_path / "tabs_2026-12-29.json").exists()
    monkeypatch.setattr(live, "_TAB_MEM", {})           # fresh process (R reload)
    out = live.mark_tab_stays("x|raw", {"LONG": ["A"]}, ["A"], update=False,
                              now=d.replace(minute=6))
    assert out == {"LONG": {"A": "10:05"}}
    # a separate book per view key
    out = live.mark_tab_stays("x|gate", {"LONG": ["A"]}, ["A"], now=d.replace(minute=6))
    assert out == {"LONG": {"A": "≤10:06"}}
