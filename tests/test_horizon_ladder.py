"""Next 15 minutes to 5 hours (eqbtst/horizon_ladder.py)."""
import datetime as dt
import re

import numpy as np
import pandas as pd
import pytest

from eqbtst import fut_outlook as fo
from eqbtst import half_hour as hh
from eqbtst import horizon_ladder as hl
from eqbtst import opt_outlook as oo

DAY = dt.date(2026, 12, 18)
G = {g.w: g for g in hl.RUNGS}


def _all(h):
    return re.sub("<[^>]+>", "", h)


def _plain(h):
    """What the cell shows: without the hover box."""
    return re.sub("<[^>]+>", "", re.sub("<div class='ldtip'>.*?</div>", "", h))


def T(hm):
    return pd.Timestamp(f"{DAY} {hm}")


def _L(n, px=None, oi=None, now=None, nfr=None, start="09:20"):
    t = pd.date_range(f"{DAY} {start}", periods=n, freq="5min")
    b = pd.DataFrame({"bar": t, "fpx": np.arange(100.0, 100 + n) if px is None else np.array(px, float),
                      "oi": 100000 + 100.0 * np.arange(n) if oi is None else np.array(oi, float),
                      "nfr": np.ones(n) if nfr is None else nfr})
    return {"bars": b, "now": T(now) if now else t[-1]}


def test_window_clock_and_the_close():
    assert hl.window(G[3], T("12:42")) == "12:57–13:12"
    assert hl.window(G[12], T("13:30")) == "14:30–15:30"
    assert hl.window(G[12], T("13:31")) == "14:31 to the close"
    assert hl.window(G[36], T("12:15")) == "15:15 to the close"
    assert hl.window(G[36], T("12:16")) == "market closes in 194 min"
    assert hl.window(G[12], T("14:19") + pd.Timedelta(seconds=50)) == "market closes in 71 min"     # as the page's clock reads
    assert [hl.window(g, T("15:28")) for g in hl.RUNGS] == ["market closes in 2 min"] * 6
    assert [hl.window(g, T("15:29")) for g in hl.RUNGS] == ["market closed"] * 6
    assert hl.window(G[48], T("11:15")) == "15:15 to the close" and hl.window(G[48], T("11:16")) == "market closes in 254 min"


def test_each_row_speaks_only_when_it_has_its_minimum():
    say = {w: next(n for n in range(1, 40) if hl.fut_read(_L(n), g)["stance"]) for w, g in G.items()}
    assert say == {3: 4, 6: 7, 12: 13, 24: 13, 36: 13, 48: 13}               # bars; the first is 09:20
    assert hl.fut_read(_L(5), G[24])["now"] == "starts at 10:20" and hl.fut_read(_L(2), G[3])["now"] == "starts at 09:35"
    assert hl.fut_read(_L(3, start="11:00"), G[12])["now"] == "starts at 12:00"           # a log that began late


def test_a_growing_window_is_the_same_comparison_and_the_same_answer():
    rng = np.random.default_rng(2)
    L = _L(13, 25000 + rng.normal(0, 9, 13).cumsum(), 2e5 + rng.normal(0, 400, 13).cumsum())
    a = [hl.fut_read(L, G[w]) for w in (12, 24, 36, 48)]
    assert len({(r["stance"], r["now"], r["bar0"]) for r in a}) == 1 and a[0]["bar0"] == T("09:20")
    L = _L(40)
    assert [hl.fut_read(L, G[w])["bar0"] for w in (3, 12, 24, 36)] == [T("12:20"), T("11:35"), T("10:35"), T("09:35")]
    assert hl.reads_text(G[24], T("09:20"), T("10:40")) == "reads since 09:20 (window not full yet)"
    assert hl.reads_text(G[24], T("10:35"), T("12:33")) == "reads the last 2h 00m"


def test_the_shared_rows_use_the_tables_own_lines():
    assert np.isclose(hl.oi_floor(60), fo.OI_MIN) and np.isclose(hl.oi_floor(30), hh.OI_MIN)
    assert hl.net_line(60) == oo.NET_BAND and hl.net_line(30) == hh.NET_BAND
    m = np.arange(15, 181, 5)
    assert (np.diff(hl.net_line(m)) > 0).all()


def test_oi_floor_grows_with_the_window():
    def side(w, doi):
        n = w + 1
        b = _L(n, [100] * w + [105], [100000] * w + [100000 + doi])["bars"]
        return fo.SIDE_NAME[hh.fut_sides(b, w, hl.oi_floor, G[w].mn)["side"].iloc[-1]]
    assert side(3, 24) == "FLAT" and side(3, 26) == "LONG"           # 0.025% of 100,000
    assert side(36, 290) == "FLAT" and side(36, 310) == "LONG"        # 0.3%


def test_gaps_and_broken_input_never_name_a_side():
    r = hl.fut_read(_L(20, nfr=np.array([1.0] * 19 + [0.0])), G[3])
    assert r["stance"] is None and "no futures reading" in r["now"]
    for bad in (None, {}, {"bars": 3, "now": 1}, {"bars": pd.DataFrame(), "now": None}):
        assert hl.fut_read(bad, G[3])["stance"] is None
    assert hl.opt_read(None, G[3])["stance"] is None and hl.opt_read(pd.DataFrame(), G[3])["stance"] is None
    assert hl.opt_bars("NIFTY", [], None, DAY, None) == {}


def _opt(flow, mins, last):
    t = pd.date_range(end=T(last), periods=len(flow), freq="5min")
    b = pd.DataFrame({"bar": t, "hm": t.strftime("%H:%M"), "pcr60": flow, "nr": 1.0, "mins": float(mins),
                      "bar0": t - pd.Timedelta(minutes=mins)})
    for z, s in oo.ZS:
        b[f"{z}_{s}_s60"], b[f"{z}_{s}_d60"] = "SB", 1200.0
    b.attrs["last_t"] = T(last)
    return b


def test_options_line_depends_on_the_minutes_looked_back():
    assert hl.opt_read(_opt([.013] * 5, 15, "11:00"), G[3])["stance"] == "LONG"
    assert hl.opt_read(_opt([.029] * 5, 60, "10:20"), G[36])["stance"] == "FLAT"
    assert hl.opt_read(_opt([-.06] * 5, 180, "13:00"), G[36])["stance"] == "FLAT"
    assert hl.opt_read(_opt([-.07] * 5, 180, "13:00"), G[36])["stance"] == "SHORT"


def _table(t, path_end=None):
    n = 60
    L = _L(n, now=t)
    L["bars"] = L["bars"][L["bars"]["bar"] <= T(t).ceil("5min")]
    path = [(x, 25000.0 + i) for i, x in enumerate(L["bars"]["bar"])]
    rows = [(g, hl.fut_read(L, g), hl.opt_read(None, g)) for g in hl.RUNGS]
    return hl.table(rows, T(t), path, {g.name: hl.cards_of(g, L, None) for g in hl.RUNGS}), rows


def test_table_shows_window_stance_and_index_since_the_call():
    h, rows = _table("12:10")
    assert "\n" not in h and h.count("<tr>") >= 7 and "class='ldcard'" not in h and h.count("class='ldtip'") == 3 * 6
    five = h.index(f"<b>{hl.RUNGS[-1].name}")
    assert "12:25–12:40" in h and "15:10 to the close" in h and "market closes in 200 min" in h[five:] and "market closes" not in h[:five]
    assert "▲ LONG" in h and "with the call" in h and "Index 25,0" in h and "no options readings" in h
    assert [h.index(g.name) for g in hl.RUNGS] == sorted(h.index(g.name) for g in hl.RUNGS)


def test_a_row_past_the_close_says_the_minutes_left_and_is_not_faded():
    """User, 28 Dec 2026: 'instead of fade, just market closes in … minutes'."""
    h, rows = _table("11:35")
    last = h[h.index(f"<b>{hl.RUNGS[-1].name}"):]
    assert "market closes in 235 min" in last and rows[-1][1]["stance"] == "LONG" and "opacity:.45" not in h
    assert "market closes" not in h[:h.index(f"<b>{hl.RUNGS[-1].name}")]
    shut = hl.table(rows, T("11:35"), [(T("11:35"), 25000.0)], {}, shut=True)                 # its log stopped early
    assert shut.count("market closed") == 6 and "market closes in" not in shut and "opacity:.45" not in shut


def test_an_unconfirmed_turn_is_announced_and_does_not_count():
    px = [100 + i for i in range(20)] + [80]
    r = hl.fut_read(_L(21, px), G[3])
    c = hl.stance_cell(r, False)
    assert r["stance"] == "LONG" and "reading SHORT since 11:00 — not confirmed yet (counts at 11:05 if it holds)" in c
    c = hl.stance_cell(r, True)                          # the log ended: it can never be confirmed, so it is drawn pale
    assert "not confirmed yet" not in c and "last check only, not confirmed" in c and fo.LIGHT_CSS["SHORT"][0] in c
    rows = [(G[36], r, hl._blank("x"))]
    h = hl.table(rows, T("14:19"), [(T("14:19"), 25000.0)], {})
    assert "market closes in 71 min" in h and "not confirmed yet" in h                        # live: the turn is announced


class _St:
    session_state: dict = {}

    def __init__(self):
        self.out = []

    def markdown(self, x, **k):
        self.out.append(x)

    caption = markdown


def test_render_without_any_log_says_so(monkeypatch):
    from eqbtst import index_fno as f
    monkeypatch.setattr(oo, "history", lambda: {"hist": None, "busy": False})
    monkeypatch.setattr(oo, "rows_for", lambda *a, **k: ([], {}))
    monkeypatch.setattr(f, "chain_log", lambda *a, **k: [])
    st = _St()
    hl.render(st, "NIFTY", DAY, [])
    assert len(st.out) == 1 and "Nothing logged" in st.out[0]


def test_rows_on_the_same_data_say_so():
    def said(t):
        h, _ = _table(t)
        cut = [h.index(f"<b>{g.name}") for g in hl.RUNGS] + [len(h)]
        return [g.w for g, a, z in zip(hl.RUNGS, cut, cut[1:]) if "same data as the row above" in h[a:z]]
    assert said("10:20") == [24, 36, 48]
    assert said("11:00") == [36, 48] and said("11:30") == [48] and said("13:30") == []


def test_net_text_never_prints_the_line_for_a_flat_read():
    assert _plain(hl.net_text(-0.0496, 0.05)) == "calls ahead 4.96% · needs 5.0% · Neutral"
    assert _plain(hl.net_text(0.046, 0.03)) == "puts ahead 4.6% · needs 3.0% · Bullish"
    assert _plain(hl.net_text(-0.03, 0.03)) == "calls ahead 3.00% · needs 3.0% · Bearish"            # on the line = a side


# ── audit, 25 Dec 2026 ──────────────────────────────────────────────────────────────────────
def test_an_unread_first_bar_does_not_blank_the_long_rows():
    """Nifty 22 Dec 2026: the 09:15 reading held no contract."""
    L = _L(30, nfr=np.array([0.0] + [1.0] * 29), start="09:15")
    L["bars"].loc[0, ["fpx", "oi"]] = np.nan
    for w in (24, 36, 48):
        r = hl.fut_read(L, G[w])
        assert r["stance"] == "LONG" and r["bar0"] == max(T("09:20"), T("11:40") - pd.Timedelta(minutes=5 * w))
    L = {"bars": L["bars"].iloc[:6], "now": T("09:40")}
    assert hl.fut_read(L, G[24])["now"] == "starts at 10:20"


def test_a_side_whose_log_stopped_is_not_shown_as_live():
    r = hl.fut_read(_L(30), G[3])
    assert hl.frozen(r, "futures", T("11:59"), T("12:08")) is r                       # one slow cycle
    z = hl.frozen(r, "futures", T("11:59"), T("13:30"))
    assert z["stance"] is None and z["now"] == "no futures reading since 11:59; it read LONG then"
    assert fo.frozen_note("options", T("11:59"), T("13:30")).startswith("⚠ no options reading since 11:59 (91 min)")
    assert fo.frozen_note("options", None, T("13:30")) == ""


def test_the_running_check_after_a_gap_is_not_a_stance():
    n = np.array([1.0] * 10 + [0.0] * 9 + [1.0])
    r = hl.fut_read(_L(20, nfr=n, now="10:52", px=[100 + (i % 3) for i in range(20)]), G[12])
    assert r["stance"] is None and "gap in the log" in r["now"]


def test_options_need_a_reading_at_both_ends_of_the_window():
    b = pd.DataFrame({"nr": [1, 1, 0, 2.0], "nr0": [np.nan, 0, 1, 3]})
    assert oo.window_read(b).tolist() == [True, False, False, True]
    assert oo.window_read(b[["nr"]]).tolist() == [True, True, False, True]


# ── the stance cell, and Rest of today / Tonight / Next 1–2 days (user, 26 Dec 2026) ────────
def test_stance_cell_is_short_and_the_rest_is_on_hover():
    r = hl.fut_read(_L(24, [100 + i for i in range(15)] + [114 - 4 * i for i in range(1, 10)]), G[3])
    c = hl.stance_cell(r, False)
    text = _plain(c)
    assert r["stance"] == "SHORT" and "SHORT" in text and "before: LONG" in text and "since " in text
    assert not any(x in text for x in ("irst read", "confirmed", "urned")) and "the day, bar by bar" not in c
    assert "title=" not in c
    box = hl.table([(G[3], r, hl._blank("x"))], T("11:20"), [], {}).split("class='ldtip'>")[1]
    assert "First read " in box and ", confirmed " in box and "Turned 1× today." in box and box.count("one after the other, before the stance changes (a check every 5 min)") == 1
    full = fo.stance_html(r)                                                      # the outlook tables keep all of it
    assert all(x in full for x in ("first read", "turned 1× today", "the day, bar by bar"))
    assert hl.track_tip(None) == "" == hl.track_tip({"daily": True, "since": 1}) == hl.track_tip({"since": None})


def _tr(side, since, **k):
    return {"since": pd.Timestamp(since), "mins": 60, "side": side, "prev": None, "gap_before": False, "flips": 0,
            "segs": [[pd.Timestamp(since), T("15:05"), side]], "start": pd.Timestamp(since), "pending": None,
            "read_from": None, "opens": None, **k}


def _far(hm="12:20", btst="LONG", now_opt="x"):
    names = ("Rest of today", "Tonight → tomorrow's open (BTST)", "Next 1–2 days (DCM)")
    day3 = _tr(-1, "2026-12-14", daily=True, sessions=5)
    f = [{"h": names[0], "stance": "SHORT", "now": "long text", "track": _tr(-1, T("11:00")), "backed": ""},
         {"h": names[1], "stance": btst, "now": "long text", "track": _tr(1, T("11:30")), "backed": "faded"},
         {"h": names[2], "stance": "SHORT", "now": "last 5 sessions", "track": day3, "backed": ""}]
    o = [{"h": names[0], "stance": "FLAT", "now": "t", "track": _tr(0, T("09:20")), "backed": ""},
         {"h": names[1], "stance": "FLAT", "now": "t", "track": _tr(0, T("09:20")), "backed": ""},
         {"h": names[2], "stance": None, "now": "reading DCM's options", "track": None, "backed": ""}]
    L = {"day_st": "SB", "dp": -120.0, "do": 9000.0, "clr": 0.69}
    path = [(T("09:20"), 25000.0), (T("11:00"), 25100.0), (T("11:30"), 25080.0), (T(hm), 25050.0)]
    b = pd.DataFrame({"pcrd": [-0.02]})
    closes = pd.Series([25200.0], index=[pd.Timestamp("2026-12-14")])
    far = hl.far_rows(f, o, L, b, closes, path, T(hm))
    h = hl.table([], T(hm), path, {x.name: {"name": "card"} for x in far}, far)
    return far, h


def test_three_longer_rows_are_the_main_tables_rows():
    far, h = _far()
    assert [x.name for x in far] == ["Rest of today", "Tonight → tomorrow's open (BTST)", "Next 1–2 days"]
    assert "\n" not in h and h.count("class='ldcard'") == 3 and "opacity:.45" not in h
    assert "12:20 to the close" in h and "short build-up · futures -120 pts, OI +9,000 since yesterday" in h
    assert "close-strength 0.69 = strong (near the strong / mid line" in h and "if it closed now" in h
    assert "calls ahead 2.0% · needs 5.0% · " in h and "Neutral" in h and "backed until Aug 2026" in h
    assert "Since Mon 14 Dec close: <b" in h and "▼ 150 pts" in h and "5 sessions" in h     # from that day's close
    assert "reading DCM&#x27;s options" in h or "reading DCM's options" in h                  # no stance yet: says why


def test_after_the_close_rest_of_today_says_market_closed():
    far, h = _far("15:29")
    assert [x.over for x in far] == [True, True, False] and "if it closed now" not in h
    cut = h.index("<b>Tonight")
    assert "market closed" in h[:cut] and "market closed" not in h[cut:] and "opacity:.45" not in h


def test_tonight_from_three_never_borrows_the_other_sides_since():
    _x, h = _far("15:05", btst="SHORT")
    row = h[h.index("<b>Tonight"):h.index("<b>Next 1–2 days")]
    assert "▼ SHORT" in row and "the 10-minute rule still reads LONG since 11:30" in row
    fut = row[:row.index("border-left")]
    assert "Since 11:30" not in fut and "the call" not in fut


def test_longer_rows_without_any_read_say_so():
    far = hl.far_rows([], [], {}, None, None, [], T("12:00"))
    assert all(x.fut["stance"] is None and x.opt["stance"] is None for x in far)
    assert "no futures readings" in hl.table([], T("12:00"), [], {}, far)


def test_a_call_keeps_its_own_zones_and_the_page_has_one_horizon_table():
    """User, 26 Dec 2026: the F&O trade horizon box went; its zones and day-type line live here."""
    import inspect

    from eqbtst import index_fno as f
    L = _L(30)
    t = L["now"]
    path = [(x, 25000.0 + i) for i, x in enumerate(L["bars"]["bar"])]
    z = hl.Zoner("NIFTY", DAY, [], [], {}, path, None)
    r = z.add("Next 1–2 hours", hl.fut_read(L, G[12]), hl.opt_read(None, G[12]))[0]
    assert r["stance"] == "LONG" and "no entry / exit zones: too few readings" in hl.zones_part(r)
    assert "zones" not in hl.since_cell(r, path)
    assert t is not None and not hasattr(f, "_fno_master_box") and "dq.line(" in inspect.getsource(hl.render)


# ── audit, 26 Dec 2026 ──────────────────────────────────────────────────────────────────────
def test_options_yardstick_is_there_before_the_long_build(monkeypatch, tmp_path):
    """After a restart the options stances were read without the usual IV change for ~2 minutes."""
    class Th:
        def __init__(self, **k): self.name = k["name"]                             # noqa: E704
        def start(self): pass                                                      # noqa: E704
    seen = []
    monkeypatch.setattr(oo, "AUTO_BUILD", True)
    monkeypatch.setattr(oo, "CACHE", tmp_path / "x.parquet")
    (tmp_path / "x.parquet").write_bytes(b"")
    monkeypatch.setattr(oo.pd, "read_parquet", lambda p: "raw")
    monkeypatch.setattr(oo, "calib", lambda h: seen.append(h) or {"t60": {}})
    monkeypatch.setattr(oo, "_STATE", {"hist": None, "cal": None, "err": "", "t": 0.0, "day": None})
    monkeypatch.setattr(oo.threading, "Thread", Th)
    assert oo.history()["cal"] == {"t60": {}} and oo.history()["cal"] == {"t60": {}} and seen == ["raw"]
    monkeypatch.setattr(oo.pd, "read_parquet", lambda p: 1 / 0)
    oo._STATE["cal"] = None
    assert oo.history()["cal"] == {}                                               # unreadable: the build makes it


def test_the_page_redraws_itself_when_what_it_waits_for_arrives(monkeypatch):
    runs = []

    class St:
        def __init__(self): self.out = []                                          # noqa: E704
        def caption(self, x): self.out.append(x)                                   # noqa: E704
        def rerun(self): runs.append(1)                                            # noqa: E704
        def fragment(self, run_every=None): return lambda fn: (setattr(self, "fn", fn), fn)[1]   # noqa: E704
    left = [["DCM's futures", "DCM's options"]]
    monkeypatch.setattr(hl, "loading", lambda *a: left[0])
    st = St()
    hl.redraw_when_loaded(st, lambda: hl.loading("NIFTY", DAY))
    assert "still loading: DCM's futures, DCM's options" in st.out[0] and not runs
    st.fn()
    assert not runs
    left[0] = ["DCM's options"]
    st.fn()
    assert runs == [1]
    left[0] = []
    st = St()
    hl.redraw_when_loaded(st, lambda: hl.loading("NIFTY", DAY))
    assert not st.out and not hasattr(st, "fn")                                    # nothing to wait for


def test_dcm_row_says_it_is_loading_not_a_bare_dash():
    fr = [{"h": "Next 1–2 days (DCM)", "stance": None, "now": "—", "hist": "history still building…", "track": None}]
    assert "fills in by itself" in hl.far_rows(fr, [], None, None, None, [], T("11:00"))[2].fut["now"]
    fr[0]["hist"] = "DCM not readable"
    assert hl.far_rows(fr, [], None, None, None, [], T("11:00"))[2].fut["now"] == "DCM not readable"


def test_a_five_day_word_older_than_40_sessions_keeps_its_first_day():
    d = pd.bdate_range("2026-01-01", periods=120)
    lf = pd.DataFrame({"symbol": "NIFTY", "trade_date": d, "q5": ["quiet"] * 20 + ["long build-up"] * 100})
    L = _L(30)
    L["bars"] = L["bars"].assign(m60=np.nan, oit=np.nan, clr=0.5, nr=1, hm="10:00")
    tr = fo._tracks(L, L["bars"], lf, "NIFTY", pd.Timestamp("2026-12-24"), "x")["Next 1–2 days (DCM)"]
    assert tr["since"] == d[20] and tr["sessions"] == 100


def test_since_line_first_reading_and_a_move_too_small_to_judge():
    from eqbtst import fno_master as fm
    r = {"stance": "LONG", "track": {"since": T("09:15") + pd.Timedelta(seconds=50)}}
    path = [(T("09:16"), 25000.0), (T("09:20"), 25010.0)]
    assert fm.since_call(r, path)["pts"] == 10 and "with the call" in fm.since_html(r, path)
    assert "the call<" not in fm.since_html(r, [path[0], (T("09:20"), 25001.0)])   # 1 point is no move
    assert fm.since_call(r, [(T("09:19"), 25000.0)]) is None


def test_the_index_price_sits_just_above_the_table(monkeypatch):
    """User, 28 Dec 2026: the index price just above the table; a failing price never loses the table."""
    from eqbtst import index_fno as f
    L = _L(30)
    path = [(x, 25000.0 + i) for i, x in enumerate(L["bars"]["bar"])]
    monkeypatch.setattr(oo, "history", lambda: {"hist": None, "busy": False})
    monkeypatch.setattr(oo, "rows_for", lambda *a, **k: ([], {}))
    monkeypatch.setattr(f, "chain_log", lambda *a, **k: [])
    monkeypatch.setattr(hl.fm, "index_path", lambda *a: path)
    monkeypatch.setattr(hl.dq, "line", lambda *a: "Day so far: x")
    monkeypatch.setattr(hl, "redraw_when_loaded", lambda *a: None)
    monkeypatch.setattr(f, "prev_close", lambda code, d: 25_280.40)
    st = _St()
    st.metric = lambda name, v, d, **k: st.out.append(f"METRIC {name} {v} {d}")
    latest = {"u": 25_215.85, "t": f"{DAY}T09:42:30"}
    hl.render(st, "NIFTY", DAY, [], above=lambda: f._index_metric(st, "NIFTY", latest))
    i = next(k for k, x in enumerate(st.out) if x.startswith("METRIC"))
    assert "25,215.85 -64.55 (-0.26%)" in st.out[i]
    assert st.out[i - 1] == "Day so far: x" and "<table" in st.out[i + 1]
    st2 = _St()
    hl.render(st2, "NIFTY", DAY, [], above=lambda: 1 / 0)
    assert any("<table" in x for x in st2.out)


def _late(sides, last, first="15:05"):
    t = list(pd.date_range(f"{DAY} {first}", periods=len(sides), freq="5min"))
    tr = fo.track(t, sides, T(last))
    return {"stance": fo.SIDE_NAME[tr["side"]], "track": tr, "now": "x", "bar0": None}


def test_a_turn_first_read_at_the_close_is_pale_and_names_the_confirmed_one():
    """User, 30 Dec 2026: 29 Dec 15:30 read LONG once; the row stayed a solid SHORT."""
    r = _late([-1, -1, -1, -1, 0, 1], "15:30")
    for over in (True, False):                                   # nothing after 15:30 can confirm it, open or shut
        c = hl.stance_cell(r, over)
        assert fo.LIGHT_CSS["LONG"][0] in c and "▲ LONG" in c and "#d32f2f" not in c
        assert "last check only, not confirmed" in c and "confirmed: SHORT since 15:05" in c and "counts at" not in c
    assert r["stance"] == "SHORT"                                # what other parts read is untouched
    path = [(T("15:05"), 25000.0), (T("15:29"), 25050.0)]
    assert "against the SHORT call" in hl.since_cell(r, path, True)
    for sides, name in (([1, 1, 1, 1, 1, -1], "SHORT"), ([1, 1, 1, 1, 1, 0], "FLAT")):
        assert fo.last_only(_late(sides, "15:30"), True) == name


def test_the_box_of_a_light_badge_says_what_the_light_colour_means():
    """User, 30 Dec 2026: 'its a light green, not proper green as usual, so mention in tooltip'."""
    own = "X" + hl.hh.note(hl.hh.waits(0, -1) + " Stance held.")
    assert "Stance still" in own
    for sides, col, name, conf in (([-1, -1, -1, -1, 0, 1], "Light green", "LONG", "SHORT"),
                                   ([1, 1, 1, 1, 1, -1], "Light red", "SHORT", "LONG"),
                                   ([1, 1, 1, 1, 1, 0], "Light grey", "FLAT", "LONG")):
        r = _late(sides, "15:30")
        b = hl.light_box(r, True, own)
        assert f"{col}</span> = {name} on the last check only" in b and f"Confirmed stance: <b>{conf}</b>" in b
        assert "Stance still" not in b and "Stance held." in b and b.index(col) < b.index("X")
        h = hl.table([(G[3], r, hl._blank("x"))], T("15:30"), [], {G[3].name: {"fut": own}}, shut=True)
        assert h.count(f"{col}</span>") == 2 and "\n" not in h             # the stance cell's box and the Now cell's
    solid = _late([-1, -1, 1, 1], "15:30", "15:15")
    assert hl.light_box(solid, True, own) == own


def test_pale_only_when_the_second_check_cannot_come():
    live = _late([-1, -1, -1, 1], "14:20", "14:05")               # 14:25 can still confirm it
    assert fo.last_only(live) is None and "not confirmed yet" in hl.stance_cell(live, False)
    assert fo.last_only(live, True) == "LONG"                    # the log ended there
    assert fo.last_only(_late([-1, -1, -1, 1], "15:25", "15:10")) is None        # 15:30 is still a check
    assert fo.last_only(_late([-1, -1, 1, 1], "15:30", "15:15"), True) is None  # two in a row: confirmed, solid
    t = list(pd.date_range(f"{DAY} 15:15", periods=4, freq="5min"))                   # unread last check says nothing
    assert fo.last_only({"stance": None, "track": fo.track(t, [-1, -1, -1, None], T("15:30"))}, True) is None
    assert fo.last_only({"stance": None, "track": None}, True) is None
    r = _late([-1, -1, -1, 1], "15:30", "15:15")
    assert fo.last_only({**r, "raw": True}, True) is None and fo.last_only({**r, "stance": "LONG"}, True) is None


# ── audit 30 Dec 2026 ───────────────────────────────────────────────────────────────────────
def test_a_check_is_finished_only_when_a_reading_at_its_end_is_in():
    """In a check's last minute the page called a turn confirmed that the bar's last reading then undid."""
    t = list(pd.date_range(f"{DAY} 11:00", periods=4, freq="5min"))
    early = fo.track(t, [1, 1, -1, -1], pd.Timestamp(f"{DAY} 11:14:20"))
    assert early["side"] == 1 and early["pending"][0] == -1
    done = fo.track(t, [1, 1, -1, -1], pd.Timestamp(f"{DAY} 11:15:00"))
    assert done["side"] == -1 and done["since"] == T("11:15")
    assert not fo.complete(T("11:15"), pd.Timestamp(f"{DAY} 11:14:59")) and fo.complete(T("15:30"), pd.Timestamp(f"{DAY} 15:29:02"))
    assert not fo.complete(T("15:30"), pd.Timestamp(f"{DAY} 15:28:59"))


def test_monthly_indices_have_their_own_no_side_line():
    b = _opt([.02] * 5, 60, "11:00")
    assert hl.opt_read(b, G[12])["stance"] == "FLAT"                                          # Nifty: 3%
    for code, need in (("BANKNIFTY", "1.2%"), ("MIDCPNIFTY", "1.2%"), ("FINNIFTY", "1.5%")):
        r = hl.opt_read(b.assign(ls=oo.line_scale(code)), G[12])
        assert r["stance"] == "LONG" and f"needs {need}" in r["now"], code
    assert oo.line_scale("NIFTY") == 1.0 and set(oo.LINE_BY_INDEX) == set(fo.CODES)


@pytest.mark.parametrize("line", [0.0048, 0.006, 0.0325, 0.0375, 0.012])
def test_net_text_number_always_sits_on_its_side_of_the_line(line):
    for v in (line - 1e-5, line, line + 1e-5, line + 1e-4, line - 1e-4):
        m = re.match(r"puts ahead ([\d.]+)% · needs ([\d.]+)% · (\w+)", _plain(hl.net_text(v, line)))
        assert (float(m[1]) >= float(m[2])) == (m[3] == "Bullish") == (v >= line), (v, m[0])


# ── ATM side / OTM side on hover, and a thin chain (user, 30 Dec 2026) ──────────────────────
_Z = {"zoi": 10_000.0, "a": 25_100.0, "step": 100.0, "far": 3, "atm_c_d60": 300.0, "atm_p_d60": 100.0, "oc_c_d60": 50.0,
      "op_p_d60": 160.0, "atm_c_oi": 4_000.0, "atm_p_oi": 2_000.0, "oc_c_oi": 2_500.0, "op_p_oi": 1_500.0}
_V = (100 - 300 + 160 - 50) / 10_000


def test_the_cell_shows_the_atm_side_and_the_otm_side_total_on_hover():
    h = hl.opt_lines(_Z, False, _V, 0.012)
    assert "\n" not in h
    rows = [_plain(x) for x in h.split("</div>")[:2]]
    assert "Total" not in h
    assert rows == ["ATM side → calls ahead 3.3% | Bearish", "OTM side → puts ahead 2.8% | Bullish"]
    tip = [_plain(x) for x in hl.split_lines(hl._split(_Z, False, 0.012), _V)]
    assert tip[0] == "ATM side (25,000 · 25,100 · 25,200): Calls +300 · Puts +100 | Calls ahead +200 (3.3%) | Bearish"
    assert tip[1] == ("OTM side (calls 25,300 · 25,400, puts 24,800 · 24,900): Calls +50 · Puts +160 | Puts ahead +110 (2.8%) | Bullish")
    assert tip[2] == "Total: Calls +350 · Puts +260 | Calls ahead +90 (0.9%, needs 1.2%) | Neutral"
    moved = hl.split_lines(hl._split({**_Z, "a": 25_000.0}, False, 0.012), _V)
    assert "24,900 · 25,000 · 25,100" in moved[0]                                          # follows the index
    bank = hl.split_lines(hl._split({**_Z, "a": 62_600.0, "far": 6}, False, 0.012), _V)
    assert "calls 62,800 to 63,200, puts 62,000 to 62,400" in bank[1]
    for bad in ({}, {**_Z, "zoi": 0.0}, {**_Z, "oc_c_d60": float("nan")}, {**_Z, "a": None}):
        assert _plain(hl.opt_lines(bad, False, _V, 0.012)).startswith("calls ahead")      # the total alone
    assert "no open contracts" in hl.opt_lines({**_Z, "oc_c_oi": 0.0, "op_p_oi": 0.0}, False, _V, 0.012)


def test_the_total_never_takes_a_side_both_sides_lack():
    rng = np.random.default_rng(0)
    word = lambda t: _plain(t).split("| ")[-1]                                               # noqa: E731
    for i in range(400):
        n = rng.integers(20, 400 if i % 2 else 40_000, 4).astype(float)
        d = np.round(rng.normal(0, .03, 4) * n)
        r = {**_Z, "zoi": n.sum(), **dict(zip(("atm_c_oi", "atm_p_oi", "oc_c_oi", "op_p_oi"), n)),
             **dict(zip(("atm_c_d60", "atm_p_d60", "oc_c_d60", "op_p_d60"), d))}
        v = (d[1] + d[3] - d[0] - d[2]) / n.sum()
        a, o = map(word, hl.opt_lines(r, False, v, 0.012).split("</div>")[:2])
        t = _plain(hl.net_text(v, 0.012, n.sum())).split("· ")[-1]
        assert t == "Neutral" or t in (a, o), (a, o, t)


def test_a_thin_chain_needs_contracts_not_a_share():
    b = _opt([-.02] * 5, 60, "11:00").assign(ls=0.5)
    thin, full = hl.opt_read(b.assign(zoi=200.0), G[12]), hl.opt_read(b.assign(zoi=20_000.0), G[12])
    assert thin["stance"] == "FLAT" and _plain(thin["now"]) == "calls ahead 4 contracts · needs 50 · Neutral"
    assert full["stance"] == "SHORT" and "needs 1.5%" in full["now"]
    assert "SHORT" not in hl.opt_sheet(b.assign(zoi=200.0), False, 12)                        # the box says the same
    assert oo.least(0.03, float("nan")) == 0.03 and oo.least(0.03, 0.0) == 0.03


def test_the_day_rows_name_the_line_they_use():
    r = {k.replace("_d60", "_dd"): v for k, v in _Z.items()} | {"zoi": 200.0}
    assert "needs" not in _plain(hl.opt_lines(r, True, -0.45, oo.PCR_BAND))
    assert "needs 5%" in hl.split_lines(hl._split(r, True, oo.PCR_BAND), -0.45)[2]
    thin = hl.split_lines(hl._split({**_Z, "zoi": 200.0, "atm_c_oi": 60., "atm_p_oi": 60., "oc_c_oi": 40., "op_p_oi": 40.}, False, 0.012), -0.1)
    assert "needs 50 contracts" in thin[2] and "Calls ahead <b>+200</b> |" in thin[0]


def test_each_half_opens_its_own_box():
    """User, 30 Dec 2026: the futures side showed futures and options in one box."""
    b = _opt([.02, .02, .02, -.02], 15, "11:00")
    c = hl.cards_of(G[3], _L(24), b)
    assert "FUTURES" in c["fut"] and "OPTIONS" not in c["fut"] and "OPTIONS" in c["opt"] and "FUTURES" not in c["opt"]
    assert "last 15 min (11:00 → 11:15)" in c["fut"] and "Stance still" in c["opt"]
    assert c["opt"].count("<tr>") == 1 + 3 and c["fut"].count("<tr>") == 1 + hh.EARLIER             # newest = the lines on top
    h = hl.table([(G[3], hl.fut_read(_L(24), G[3]), hl.opt_read(b, G[3]))], T("11:15"), [], {G[3].name: c})
    cells = re.findall(r"<td style='[^']*'>(.*?)</td>(?=<td|</tr>)", h)
    assert "ⓘ" not in h and h.count("class='ldtip'") == 4 and cells
    left, right = h.split("border-left:2px")
    assert _all(left).count("OI: + = positions added, − = positions closed.") == 2 and hh.signs("close-strength") == ""
    assert "Calls / Puts: + = positions added" in _all(hh.signs(hl.opt_sheet(b, False, 3).replace("<b>Total</b>: ", "Calls ")))
    assert left.count(hl._DOT) == 1 and hl._DOT not in hl.since_cell(hl.fut_read(_L(24), G[3]), [])     # dotted = has a box
    assert [hh._SQ[k] in hl.side_word(k) for k in (1, -1, 0)] == [True] * 3 and hl.side_word(None) == ""
    assert "<b>OPTIONS</b>" not in left and "<b>FUTURES</b>" not in right
    assert "since 09:20 (1h 40m so far" in hh.span(T("09:20"), T("11:00"), T("11:00"), 24)


def test_hover_boxes_are_drawn_by_the_page():
    """A title= tooltip closes on any key press, so it could not be put in a screenshot (user, 30 Dec 2026)."""
    r = {**hl.fut_read(_L(24), G[3]), "now": hl.opt_lines(_Z, False, _V, 0.012)}
    c = hl.since_cell(r, [], box="b")
    assert "title=" not in c and "\n" not in c and c.count("class='ldtip'") == 1
    assert c.endswith("<div class='ldtip'>b</div></div>") and hl.tip_box("x", "") == "x"      # no see-through parent
    rows = [(g, r, r) for g in hl.RUNGS]
    assert hl.table(rows, T("12:00"), [], {}).count("<tr class='ld") == 3
    assert "position-anchor:--ldf" in hl.CSS and "td:nth-child(n+4) .ldtip{position-anchor:--ldo;" in hl.CSS     # each half keeps to its side
