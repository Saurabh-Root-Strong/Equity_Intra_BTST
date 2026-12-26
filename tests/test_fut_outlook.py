"""Futures outlook by horizon (eqbtst/fut_outlook.py)."""
import datetime as dt

import numpy as np
import pandas as pd

from eqbtst import fut_outlook as fo

DAY = dt.date(2026, 12, 18)
EXP = ("2026-12-29", "2027-01-25")


def _rows(n=300, start="09:15", drift=0.5, oi_step=10.0, day=DAY, blank_at=None):
    """Synthetic futures log: spot "s", two contracts whose OI − change stays yesterday's close."""
    t0 = pd.Timestamp(f"{day} {start}")
    out = []
    for i in range(n):
        px = 26000 + drift * i
        F = {}
        for j, e in enumerate(EXP):
            oi = 100000 + 1000 * j + oi_step * i
            F[e] = [px + 50 * j, 25900 + 50 * j, oi, oi - (100000 + 1000 * j), 10 * i]
        if blank_at == i:
            F[EXP[1]] = [None] * 5
        out.append({"t": (t0 + pd.Timedelta(minutes=i)).isoformat(), "s": px - 20, "F": F})
    return out


def test_oi_state_reads_price_times_oi():
    got = fo.oi_state([1, -1, 1, -1, 0], [1, 1, -1, -1, 5])
    assert list(got) == ["LB", "SB", "SC", "LU", None]


def test_features_use_only_the_past_and_outcomes_only_the_future():
    b = fo.add_features(fo.day_bars([f"{DAY} 09:{m:02d}" for m in range(15, 60)] +
                                    [f"{DAY} 1{h}:{m:02d}" for h in range(0, 6) for m in range(60)],
                                    np.linspace(100, 110, 45 + 360)))
    assert b["m60"].iloc[:fo.B60].isna().all() and b["m60"].iloc[fo.B60:].notna().all()
    assert b["n120"].iloc[-fo.B120:].isna().all()                 # not known yet
    assert b["pos"].iloc[-1] == 1.0 and b["bar"].max() <= pd.Timestamp(f"{DAY} 15:30")


def test_a_blanked_contract_drops_the_reading_not_part_of_the_sum():
    t, oi, _ = fo._fut_series(_rows(5, blank_at=2))
    assert len(t) == 4 and all(o > 200000 for o in oi)          # never one contract alone


def _odds_case(mean, days, per=4, sd=0.002, seed=0):
    r = np.random.default_rng(seed)
    d = np.repeat(np.arange(days), per)
    return fo.odds(pd.Series(r.normal(mean, sd, len(d))), pd.Series(d))


def test_verdict_needs_range_cost_and_a_long_history():
    assert fo.verdict(_odds_case(0.002, 400)) == ("edge", 1)
    assert fo.verdict(_odds_case(0.002, 40)) == ("lean", 1)    # clear but thin
    assert fo.verdict(_odds_case(0.0001, 400, sd=0.0001))[0] == "lean"   # clear, under the cost
    flat = fo.odds(pd.Series(np.tile([0.002, -0.002], 800)), pd.Series(np.repeat(np.arange(400), 4)))
    assert fo.verdict(flat)[0] == "none"
    assert fo.verdict(None) == ("few", 0)


def _eod(n_days=600):
    """Strong close → gap up every time; weak → down. The day itself and later are poisoned."""
    days = pd.bdate_range("2023-01-02", periods=n_days)
    rows = []
    for i, d in enumerate(days[:-1]):
        strong = i % 2 == 0
        g = 0.003 if strong else -0.003
        if d >= pd.Timestamp(DAY) - pd.Timedelta(days=1):
            g = -g * 50                                           # lookahead would flip it
        rows.append({"code": "NIFTY", "d": d, "nd": days[i + 1], "cl": 26000.0, "clr": 0.9 if strong else 0.1,
                     "clr_b": "strong" if strong else "weak", "st": "LB" if strong else "SB",
                     "stance": "long", "gap": g, "oc": -g / 3})
    return pd.DataFrame(rows)


def test_btst_row_reads_the_close_and_never_sees_its_own_future():
    h = {"eod": _eod(1300), "lean": None, "intra": None}
    rows = {r["h"]: r for r in fo.outlook("NIFTY", _rows(380, drift=1.0), DAY, h)}
    bt = rows["Tonight → tomorrow's open (BTST)"]
    assert bt["kind"] == "edge" and bt["side"] == 1 and "100 in 100" in bt["hist"]
    assert "at the close" in bt["now"] and "long build-up" in bt["now"]


def test_btst_before_15_is_only_if_it_closed_now():
    h = {"eod": _eod(1300), "lean": None, "intra": None}
    rows = {r["h"]: r for r in fo.outlook("NIFTY", _rows(120, drift=1.0), DAY, h)}
    bt = rows["Tonight → tomorrow's open (BTST)"]
    assert bt["kind"] == "early" and bt["verdict"].startswith("⏳ if it closed now")
    assert "if it closed now (11:14)" in bt["now"]


def test_rows_without_history_say_so_and_never_raise():
    rows = fo.outlook("NIFTY", _rows(120), DAY, {"eod": None, "lean": None, "intra": None})
    assert [r["h"] for r in rows] == ["Next 1–2 hours", "Rest of today", "Tonight → tomorrow's open (BTST)",
                                      "Next 1–2 days (DCM)"]
    assert all(r["verdict"] for r in rows)
    assert "building" in rows[2]["hist"]
    empty = fo.outlook("NIFTY", [], DAY, {"eod": None, "lean": None, "intra": None})
    assert empty[0]["now"].startswith("no futures readings")


def test_next_hours_uses_earlier_sessions_only_and_is_never_called_an_edge():
    days = pd.bdate_range("2026-06-01", periods=260)
    parts = []
    for i, d in enumerate(days):
        b = fo.day_bars([f"{d.date()} 09:15"] + [str(d + pd.Timedelta(hours=9, minutes=15 + k)) for k in range(375)],
                        np.r_[100.0, 100 + 0.01 * np.arange(375)],
                        np.r_[1000.0, 1000 + np.arange(375)], np.r_[100.0, 100 + 0.01 * np.arange(375)])
        b = fo.add_features(b)
        b["code"], b["d"] = "NIFTY", d
        parts.append(b)
    intra = pd.concat(parts, ignore_index=True)
    h = {"eod": None, "lean": None, "intra": intra}
    later = dt.date(2027, 6, 1)
    r = fo.outlook("NIFTY", _rows(150, drift=1.0, day=later), later, h)[0]
    assert r["kind"] == "lean" and "long build-up hour" in r["hist"]     # clear, but intraday ≠ edge
    early = fo.outlook("NIFTY", _rows(150, drift=1.0), dt.date(2026, 6, 1), h)[0]
    assert early["kind"] == "few"                                          # nothing before it


class _St:
    def __init__(self):
        self.out = []

    def markdown(self, x, **k):
        self.out.append(x)

    def caption(self, x, **k):
        self.out.append(x)


def test_render_draws_the_table_while_history_builds(monkeypatch):
    monkeypatch.setattr(fo, "_STATE", {"eod": None, "lean": None, "intra": None, "err": "", "t": 0.0, "key": None})
    st = _St()
    fo.render(st, "NIFTY", _rows(120), DAY)
    html = "".join(st.out)
    assert "<table" in html and "Next 1–2 hours" in html and "Tonight" in html


def test_a_closed_session_has_nothing_to_read_for_the_next_hours():
    h = {"eod": _eod(1300), "lean": None, "intra": None}
    rows = fo.outlook("NIFTY", _rows(380, drift=1.0), DAY, h)
    assert rows[0]["now"] == "market closed" and rows[0]["verdict"] == "— nothing to read now"
    assert rows[1]["verdict"] == "— nothing to read now"
    pre = fo.outlook("NIFTY", _rows(20), DAY, h)[0]
    assert pre["verdict"] == "— nothing to read now" and "whole hour" in pre["now"]


def test_an_hour_with_no_clear_side_is_flat_not_a_crash():
    """21 Dec 2026 11:00: OI unchanged over the hour → state NaN in pandas (truthy) → KeyError."""
    assert fo.st_of(float("nan")) is None and fo.st_of(None) is None and fo.st_of("SB") == "SB"
    assert fo._state_txt(float("nan")) == "no clear side"
    rows = fo.outlook("NIFTY", _rows(120, drift=1.0, oi_step=0.0), DAY,
                      {"eod": None, "lean": None, "intra": None})
    assert "not read" not in rows[0]["now"] and rows[0]["stance"] == "FLAT"


def test_stance_is_the_reads_side_and_says_when_history_backs_it():
    h = {"eod": _eod(1300), "lean": None, "intra": None}
    rows = {r["h"]: r for r in fo.outlook("NIFTY", _rows(380, drift=1.0), DAY, h)}
    bt = rows["Tonight → tomorrow's open (BTST)"]
    assert bt["stance"] == "LONG" and bt["backed"] == "yes"            # strong close, history up
    assert rows["Rest of today"]["stance"] == "LONG"                   # long build-up on the day
    assert rows["Next 1–2 hours"]["stance"] is None                    # market closed: nothing read
    down = {r["h"]: r for r in fo.outlook("NIFTY", _rows(380, drift=-1.0), DAY, h)}
    assert down["Tonight → tomorrow's open (BTST)"]["stance"] == "SHORT"
    assert down["Rest of today"]["stance"] == "SHORT"


def test_the_table_draws_a_solid_stance_cell():
    st = _St()
    fo._OUT.clear()
    fo.render(st, "NIFTY", _rows(380, drift=1.0), DAY)
    html = "".join(st.out)
    assert ">Stance</th>" in html and "▼ SHORT" not in html


def test_a_one_check_blip_never_turns_the_stance():
    """21 Dec 2026: 38% of raw 60-min runs were ONE 5-min bar. A turn needs 2 checks in a row."""
    assert fo.settle([-1, -1, 0, -1, 1, 1, 1]) == [-1, -1, -1, -1, -1, 1, 1]
    assert fo.settle([None, 1, None, 1]) == [None, 1, None, 1]          # a gap is unknown, not a turn


def test_track_dates_a_turn_when_it_was_confirmed_and_keeps_its_first_read():
    T = [pd.Timestamp(f"{DAY} 10:{m:02d}") for m in range(15, 60, 5)]       # 10:15 .. 10:55
    tr = fo.track(T, [-1, -1, -1, 0, 1, 1, 1, 1, 1], now=pd.Timestamp(f"{DAY} 10:57"))
    # the FLAT blip at 10:30 never counted; LONG first read at 10:35, confirmed (on screen) 10:40
    assert tr["side"] == 1 and tr["since"] == pd.Timestamp(f"{DAY} 10:40") and tr["mins"] == 17
    assert tr["read_from"] == pd.Timestamp(f"{DAY} 10:35")
    assert tr["prev"] == (-1, T[0], pd.Timestamp(f"{DAY} 10:40")) and tr["flips"] == 1
    assert tr["pending"] is None
    assert "since 10:40 · 17 min (first read 10:35, confirmed 10:40)" in fo._track_html(tr, "LONG")


def test_a_later_look_never_rewrites_what_the_screen_showed():
    """User, 21 Dec 2026 (options, next 1–2 hours): at 10:30 'LONG since 10:25'; at 10:40 the
    same row said 'SHORT since 10:25, before: LONG at 10:25'. Real reads: 10:25 LONG, 10:30
    SHORT, 10:35 SHORT, 10:40 SHORT, the running 10:35 / 10:45 bars flipping on 1-2 readings."""
    T = [pd.Timestamp(f"{DAY} 10:{m:02d}") for m in range(25, 50, 5)]       # 10:25 .. 10:45
    raw = [1, -1, -1, -1, 1]
    seen = {}
    for now, n in (("10:30:56", 3), ("10:35:42", 4), ("10:40:32", 5)):
        sides = raw[:n]
        if now == "10:30:56":
            sides = [1, -1, 1]                                         # the running bar read LONG
        seen[now] = fo.track(T[:n], sides, now=pd.Timestamp(f"{DAY} {now}"))
    a, b, c = seen["10:30:56"], seen["10:35:42"], seen["10:40:32"]
    assert a["side"] == 1 and a["since"] == T[0]                       # LONG since 10:25
    assert b["side"] == -1 and b["since"] == T[2] and b["read_from"] == T[1]
    assert c["side"] == -1 and c["since"] == T[2]                      # still dated 10:35
    assert c["prev"] == (1, T[0], T[2])                                # LONG 10:25-10:35: as shown
    assert c["pending"] == (1, pd.Timestamp(f"{DAY} 10:40:32"), pd.Timestamp(f"{DAY} 10:50"))
    # the running bar never confirms: at 10:30:56 the 10:35 bar (2 readings) is pending only
    assert fo.track(T[:3], [1, -1, -1], now=pd.Timestamp(f"{DAY} 10:30:56"))["side"] == 1


def test_an_unconfirmed_turn_is_named_with_when_it_would_count():
    T = [pd.Timestamp(f"{DAY} 11:{m:02d}") for m in range(30, 55, 5)]       # 11:30 .. 11:50
    tr = fo.track(T, [1, 1, 1, 1, -1])
    assert tr["side"] == 1 and tr["pending"] == (-1, pd.Timestamp(f"{DAY} 11:50"), pd.Timestamp(f"{DAY} 11:55"))
    html = fo._track_html(tr, "LONG")
    assert "reading SHORT since 11:50 — not confirmed yet (counts at 11:55 if it holds)" in html


def test_a_log_gap_breaks_the_run_and_is_named():
    T = [pd.Timestamp(f"{DAY} 11:{m:02d}") for m in range(0, 30, 5)]
    tr = fo.track(T, [1, 1, None, None, 1, 1])
    assert tr["since"] == pd.Timestamp(f"{DAY} 11:20") and tr["prev"][0] == 1 and tr["gap_before"]
    assert tr["flips"] == 0                                           # same side, not a flip
    assert fo.track(T, [1, None])["since"] is None                     # last check unread


def _minute_bars(skip):
    t = [f"{DAY} 09:{m:02d}" for m in range(15, 60)] + [f"{DAY} 10:{m:02d}" for m in range(0, 60) if not skip(m)]
    n = len(t)
    b = fo.day_bars(t, np.linspace(100, 101, n), np.linspace(1000, 1100, n), np.linspace(100, 101, n))
    return fo.add_features(b.rename(columns={"n": "nf", "nr": "nfr"}).assign(n=1, nr=1))


def test_the_hour_is_unknown_when_either_end_had_no_futures_reading():
    # a REAL outage: last reading 10:09, next 10:30 — bars count as read while the newest reading is
    # <= STALE_MIN old, so 10:15 is read, 10:20 and 10:25 are not, 10:30 is again
    at = _minute_bars(lambda m: 10 <= m < 30).set_index("hm")["st60"]
    assert at["10:15"] == "LB" and at["10:30"] == "LB"
    assert fo.st_of(at["10:20"]) is None and fo.st_of(at["10:25"]) is None
    assert at["11:00"] == "LB"


def test_one_slow_capture_cycle_is_not_a_log_gap():
    # 22 Dec 2026: 14:14:45 → 14:20:54 left one 5-min bar empty and every row said "no reading in
    # the last bar (log gap)". Here 10:19 → 10:30: the 10:25 bar has no reading inside it.
    b = _minute_bars(lambda m: 20 <= m < 30)
    assert b.loc[b["hm"] == "10:25", "nf"].iloc[0] == 0 and b.loc[b["hm"] == "10:25", "nfr"].iloc[0] > 0
    assert b["st60"].map(fo.st_of).loc[b["hm"] >= "10:15"].notna().all()


def test_fresh_count_window():
    ends = pd.to_datetime([f"{DAY} 10:05", f"{DAY} 10:10", f"{DAY} 10:15"])
    reads = pd.to_datetime([f"{DAY} 10:00", f"{DAY} 10:04"])
    assert fo.fresh_count(reads, ends).tolist() == [2.0, 1.0, 0.0]     # (end − 10 min, end]
    assert fo.fresh_count([], ends).tolist() == [0.0, 0.0, 0.0]


def test_a_gap_now_keeps_todays_turn_count():
    T = [pd.Timestamp(f"{DAY} 11:{m:02d}") for m in range(0, 40, 5)]
    tr = fo.track(T, [1, 1, 1, -1, -1, -1, None, None])
    assert tr["since"] is None and tr["flips"] == 1


def test_expiry_day_leaves_the_dying_month_out():
    day = dt.date(2026, 12, 29)
    F = {"2026-12-29": [1, 1, 500, -400, 1], "2027-01-25": [2, 2, 100, 10, 1]}
    assert list(fo.live_months(F, day)) == ["2027-01-25"]
    assert list(fo.live_months(F, DAY)) == list(F)
    t, oi, fp = fo._fut_series([{"t": f"{day} 10:00", "F": F}], day)
    assert oi == [100] and fp == [2]


def test_next_hours_waits_for_a_whole_hour_and_its_track_starts_at_10_15():
    h = {"eod": None, "lean": None, "intra": None}
    r = fo.outlook("NIFTY", _rows(50), DAY, h)[0]                       # to 10:04
    assert r["stance"] is None and "whole hour" in r["now"]
    r = fo.outlook("NIFTY", _rows(150, drift=1.0), DAY, h)[0]          # to 11:44
    assert r["stance"] == "LONG" and r["track"]["start"] == pd.Timestamp(f"{DAY} 10:15")
    html = fo._track_html(r["track"], r["stance"])
    assert "since 10:15" in html and "turned 0× today" in html and "#1e8e3e" in html


def test_headers_are_solid_colour():
    st = _St()
    fo._OUT.clear()
    fo.render(st, "NIFTY", _rows(150, drift=1.0), DAY)
    html = "".join(st.out)
    assert html.count("<th style='background:#0288d1;color:#fff") == 6 and "since 10:15" in html


def test_strip_pieces_touch_and_none_is_zero_length():
    T = [pd.Timestamp(f"{DAY} 09:{m:02d}") for m in range(25, 60, 5)]
    tr = fo.track(T, [-1, 0, 0, 0, -1, -1, -1])
    for x, y in zip(tr["segs"], tr["segs"][1:]):
        assert x[1] == y[0] and x[1] >= x[0]
    # SHORT, a FLAT confirmed at 09:35, SHORT again confirmed at 09:50 (no backdating)
    assert [x[2] for x in tr["segs"]] == [-1, 0, -1] and tr["since"] == pd.Timestamp(f"{DAY} 09:50")
    assert "before: FLAT 09:35–09:50" in fo._track_html(tr, "SHORT")


def test_dcm_sessions_keep_their_own_last_day():
    D = list(pd.to_datetime(["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]))
    tr = fo.track(D, [1, 1, 1, -1, -1], k=1, step=pd.Timedelta(0))
    assert tr["prev"] == (1, D[0], D[2]) and tr["since"] == D[3]


def test_each_index_reads_its_own_history_when_it_has_enough():
    e = _eod(1300)
    other = e.assign(code="MIDCPNIFTY", gap=-e["gap"])            # the opposite story on another index
    h = {"eod": pd.concat([e, other]), "lean": None, "intra": None}
    bt = fo.outlook("NIFTY", _rows(380, drift=1.0), DAY, h)[2]
    assert "Nifty only" in bt["hist"] and bt["side"] == 1
    bt = fo.outlook("MIDCPNIFTY", _rows(380, drift=1.0), DAY, h)[2]
    assert "Midcap Select only" in bt["hist"] and bt["side"] == -1


def test_a_tiny_oi_change_is_no_side():
    assert list(fo.oi_state([1, 1], [-2, -50], [1500, 1500], fo.OI_MIN_ABS)) == [None, "SC"]
    assert list(fo.oi_state([1], [-1], [100000])) == [None]          # under 0.1% of OI


def test_an_average_carried_by_a_few_moves_is_not_an_edge():
    y = pd.Series(np.r_[np.full(530, 0.001), np.full(470, -0.004)])  # 53 in 100 up, mean down
    o = fo.odds(y, pd.Series(np.arange(1000) // 2))
    assert o["mean"] < 0 and fo.verdict(o)[0] == "lean"


def _intra_days(n_days=40, drift=1.0):
    parts = []
    for d in pd.bdate_range("2026-06-01", periods=n_days):
        rows = _rows(375, drift=drift, day=d.date())
        b = fo.session_bars([r["t"] for r in rows], [r["s"] for r in rows], rows, d.date())
        b["code"], b["d"] = "NIFTY", d
        parts.append(b)
    return pd.concat(parts, ignore_index=True)


def test_rest_of_today_is_tracked_from_the_first_check_not_from_09_45():
    rows = {r["h"]: r for r in fo.outlook("NIFTY", _rows(150, drift=1.0), DAY,
                                          {"eod": None, "lean": None, "intra": None})}
    tr = rows["Rest of today"]["track"]
    assert rows["Rest of today"]["stance"] == "LONG" and tr["start"] < pd.Timestamp(f"{DAY} 09:45")


def test_held_to_the_close_compares_with_earlier_days_only():
    intra = _intra_days()
    ps = fo.persistence(intra)
    hold = ps["hold"]
    assert set(hold["row"]) == {"today", "btst"}
    assert hold[hold["hm"] >= "10:00"]["held"].all()                     # steady up days: held
    txt = fo.held_text(hold, "btst", "12:00", 1, "NIFTY", pd.Timestamp("2026-08-01"))
    assert "100 in 100" in txt and "40 sessions" in txt
    assert "too few" in fo.held_text(hold, "btst", "12:00", 1, "NIFTY", pd.Timestamp("2026-06-05"))


def test_the_session_builder_is_the_same_for_history_and_live():
    rows = _rows(200, drift=-1.0)
    live = fo.live_read(rows, DAY)["bars"]
    hist = fo.session_bars([r["t"] for r in rows], [r["s"] for r in rows], rows, DAY)
    cols = ["bar", "u", "oi", "st60", "day_st", "clr"]
    pd.testing.assert_frame_equal(live[cols].reset_index(drop=True), hist[cols].reset_index(drop=True))


def test_pooled_hold_counts_index_sessions_not_dates():
    hold = pd.DataFrame([(c, pd.Timestamp("2026-11-02") + pd.Timedelta(days=i), "today", "12:00", -1, True)
                         for c in fo.CODES for i in range(6)], columns=["code", "d", "row", "hm", "side", "held"])
    txt = fo.held_text(hold, "today", "12:00", -1, "NIFTY", pd.Timestamp("2026-12-21"))
    assert "24 sessions, 4 indices" in txt                     # 6 dates x 4 indices


# ── audit 21 Dec 2026 ───────────────────────────────────────────────────────────────────────
def test_btst_edge_that_died_at_the_closing_auction_shows_faded():
    e = _eod(1300)
    after = (e["d"] >= fo.AUCTION) & (e["d"] < pd.Timestamp(DAY) - pd.Timedelta(days=1))
    e.loc[after, "gap"] = np.where(e.loc[after, "clr_b"] == "strong", -0.0005, 0.0005)
    e = pd.concat([e, e.assign(code="BANKNIFTY")], ignore_index=True)   # enough cases pooled
    rows = {r["h"]: r for r in fo.outlook("NIFTY", _rows(380, drift=1.0), DAY,
                                          {"eod": e, "lean": None, "intra": None})}
    bt = rows["Tonight → tomorrow's open (BTST)"]
    assert bt["kind"] == "faded" and bt["verdict"].startswith("🟠 Faded")
    assert "since the closing auction" in bt["hist"] and bt["backed"] == "faded"


def test_btst_edge_still_working_after_the_auction_stays_an_edge():
    e = _eod(1300)
    e = pd.concat([e, e.assign(code="BANKNIFTY")], ignore_index=True)
    bt = fo.outlook("NIFTY", _rows(380, drift=1.0), DAY, {"eod": e, "lean": None, "intra": None})[2]
    assert bt["kind"] == "edge" and "since the closing auction (Aug 2026): after a strong close" in bt["hist"]


def test_regime_check_is_silent_for_sessions_before_the_auction():
    e = _eod(1300)
    assert fo._regime(e, "NIFTY", [(lambda f_: f_["clr_b"] == "strong", "")], "gap",
                      pd.Timestamp("2026-06-01"), "edge", 1, "x") == ("edge", "")


def test_btst_call_rests_on_close_strength_not_the_live_state():
    e = _eod(1300)
    e.loc[e["clr_b"] == "strong", "st"] = "SB"          # state never matches today's long build-up
    bt = fo.outlook("NIFTY", _rows(380, drift=1.0), DAY, {"eod": e, "lean": None, "intra": None})[2]
    assert bt["kind"] == "edge" and "after a strong close," in bt["hist"]


def test_near_the_band_line_is_flagged():
    assert "strong / mid" in fo._near_line(0.68) and "weak / mid" in fo._near_line(0.30)
    assert fo._near_line(0.9) == "" and fo._near_line(np.nan) == "" and fo._near_line(None) == ""


def test_stopped_feed_is_flagged_only_live_and_in_market_hours():
    now = dt.datetime(2026, 12, 21, 11, 30)
    assert "feed looks stopped" in fo.feed_note("2026-12-21T11:05:00", now.date(), now)
    assert fo.feed_note("2026-12-21T11:25:00", now.date(), now) == ""
    assert fo.feed_note("2026-12-18T15:29:00", dt.date(2026, 12, 18), now) == ""      # past session
    assert fo.feed_note("2026-12-21T15:29:00", now.date(), dt.datetime(2026, 12, 21, 17, 0)) == ""
    assert fo.feed_note(None, now.date(), now) == ""


def test_dcm_staleness_counts_weekdays():
    assert fo._busdays("2026-12-18", "2026-12-21") == 1        # Fri → Mon: fresh
    assert fo._busdays("2026-12-17", "2026-12-21") == 2        # a session missed


def test_persistence_cache_follows_the_frame_not_its_id():
    a = pd.DataFrame({"code": ["NIFTY"], "d": [pd.Timestamp(DAY)], "bar": [pd.Timestamp(f"{DAY} 10:00")],
                      "hm": ["10:00"], "m60": [np.nan], "st60": [None], "n": [1]})
    p1 = fo.persistence(a)
    assert fo.persistence(a) is p1
    assert fo.persistence(a.copy()) is not p1


def test_table_keeps_its_columns_when_the_window_shrinks(monkeypatch):
    """Fixed layout + set shares: no cell may refuse to wrap (the stance cell used to take ~40%)."""
    monkeypatch.setattr(fo, "_STATE", {"eod": None, "lean": None, "intra": None, "err": "", "t": 0.0, "key": None})
    st = _St()
    fo.render(st, "NIFTY", _rows(380, drift=1.0), DAY)
    html = next(x for x in st.out if "<table" in x)
    assert "table-layout:fixed" in html and "overflow-x:auto" in html and f"min-width:{fo.TABLE_MIN_PX}px" in html
    assert html.count("<col style") == len(fo.HEADERS) == len(fo.COL_W) and sum(fo.COL_W) == 100
    import re
    assert not [t for t in re.findall(r"<td[^>]*>", html) if "nowrap" in t]


def test_every_row_and_column_explains_what_it_reads(monkeypatch):
    monkeypatch.setattr(fo, "_STATE", {"eod": None, "lean": None, "intra": None, "err": "", "t": 0.0, "key": None})
    st = _St()
    fo.render(st, "NIFTY", _rows(380, drift=1.0), DAY)
    html = next(x for x in st.out if "<table" in x)
    for h in ("Next 1–2 hours", "Rest of today", "Tonight → tomorrow's open (BTST)", "Next 1–2 days (DCM)"):
        assert h in fo.ROW_INFO and fo.ROW_INFO[h][0] in html
    assert "12 five-minute bars" in html and "History: DCM daily index OHLC" in html   # tooltips
    assert all(h in fo.COL_TIP for h, _c in fo.HEADERS)
    assert fo._tip("a 'b' <c>") == "a &#x27;b&#x27; &lt;c&gt;"                       # can't break the attribute
    assert "**Next 1–2 hours**" in fo.how_rows_md()


def test_table_html_has_no_raw_newline_that_would_end_the_markdown_html_block(monkeypatch):
    monkeypatch.setattr(fo, "_STATE", {"eod": None, "lean": None, "intra": None, "err": "", "t": 0.0, "key": None})
    st = _St()
    fo.render(st, "NIFTY", _rows(380, drift=1.0), DAY)
    html = next(x for x in st.out if "<table" in x)
    assert "\n" not in html and "&#10;" in html


def test_from_the_open_counts_from_nse_official_open(monkeypatch):
    """22 Dec 2026, Bank Nifty: '-0.80% from the open' while the index was -0.98% from NSE's
    official open — it counted from the first 5-min block's close."""
    from eqbtst import index_fno as f
    rows = _rows(375, drift=0.5)                                     # spot 25,980 → 26,167, to 15:29
    last = rows[-1]["s"]
    monkeypatch.setattr(f, "logged_expiries", lambda c, d: [EXP[0]])
    monkeypatch.setattr(f, "_dcm_open", lambda c, d: None)
    chain = [{"t": f"{DAY}T09:16:00", "u": 25990.0, "o": 26100.0, "os": "nse"},
             {"t": f"{DAY}T15:29:00", "u": last, "o": 26100.0, "os": "nse"}]
    monkeypatch.setattr(f, "chain_log", lambda c, d, e: chain)
    h = {"eod": None, "lean": None, "intra": None}
    fo._OUT.clear()
    r = fo.outlook("NIFTY", rows, DAY, h)[1]
    assert f"closed {(last / 26100.0 - 1) * 100:+.2f}% from the open" in r["now"]
    # no official open stored, capture from 09:15 → the first reading stands in (day_open's rule)
    monkeypatch.setattr(f, "chain_log", lambda c, d, e: [dict(x, o=None) for x in chain])
    r = fo.outlook("NIFTY", rows, DAY, h)[1]
    assert f"closed {(last / 25990.0 - 1) * 100:+.2f}% from the open" in r["now"]


def test_persistence_skips_sessions_whose_log_stopped_before_the_close():
    bars = pd.date_range(f"{DAY} 09:20", f"{DAY} 15:10", freq="5min")
    g = pd.DataFrame({"code": "NIFTY", "d": pd.Timestamp(DAY), "bar": bars, "hm": bars.strftime("%H:%M"),
                      "nr": 1.0, "clr": 0.9, "oit": 1.0, "day_st": "LB", "st60": "LB", "m60": 0.001})
    full = g.copy()
    full = pd.concat([full, full.iloc[[-1]].assign(bar=pd.Timestamp(f"{DAY} 15:25"), hm="15:25")])
    assert fo.persistence(g.copy())["hold"].empty
    assert not fo.persistence(full.assign(d=pd.Timestamp("2026-12-17")))["hold"].empty


def test_first_check_still_running_is_never_dated_later_than_now():
    """User, 25 Dec 2026: page rewound to 10:15 said 'LONG since 10:20' — the running bar's END."""
    end = pd.Timestamp(f"{DAY} 10:15:28")
    tr = fo.track([pd.Timestamp(f"{DAY} 10:20")], [1], now=end)
    assert tr["since"] == end and tr["mins"] == 0 and tr["side"] == 1
    assert all(x <= end for sg in tr["segs"] for x in sg[:2])
    h = fo._track_html(tr, "LONG")
    assert "since 10:15 · 0 min" in h and "first check, still running — complete at 10:20" in h and "held since" not in h
    done = fo.track([pd.Timestamp(f"{DAY} 10:20")], [1], now=pd.Timestamp(f"{DAY} 10:20:10"))
    assert done["opens"] is None and f"{done['since']:%H:%M}" == "10:20"


def test_an_unread_end_of_the_hour_is_unknown_not_flat():
    t = pd.date_range("2026-12-22 09:15", periods=14, freq="5min")
    b = pd.DataFrame({"nfr": [0.0] + [1.0] * 13}, index=range(14))
    assert list(fo.hour_read(b))[11:] == [False, False, True]             # 10:15 looks back to an unread 09:15
    b = b.assign(bar=t, hm=t.strftime("%H:%M"), m60=0.001, st60=[None] * 13 + ["SB"], nr=1.0, clr=0.5,
                 oit=np.nan, day_st=None)
    tr = fo._tracks({"now": t[-1]}, b, None, "NIFTY", t[0], "none")["Next 1–2 hours"]
    assert tr["side"] == -1 and tr["since"] == t[13] and tr["pending"] is None


def test_a_check_closing_a_minute_early_is_not_dated_after_the_last_reading():
    t = list(pd.date_range("2026-12-24 15:15", periods=4, freq="5min"))
    tr = fo.track(t, [1, 1, -1, -1], pd.Timestamp("2026-12-24 15:29:40"))
    assert tr["side"] == -1 and tr["since"] == pd.Timestamp("2026-12-24 15:29:40") and tr["mins"] == 0


def test_a_month_missing_from_a_reading_is_not_a_covering():
    """Fin Nifty 21-24 Dec 2026: the next month came and went in NSE's list; its whole OI read as OI change."""
    d = dt.date(2026, 12, 22)
    near, far = "2026-12-29", "2027-01-25"
    row = lambda t, F: {"t": f"2026-12-22T{t}", "s": 100.0, "F": F}                  # noqa: E731
    n = lambda oi: [101.0, 100.0, oi, oi - 1000, 5.0]                                 # noqa: E731
    rows = [row("09:20:00", {near: n(1000.0)}), row("09:21:00", {near: n(1010.0), far: [103.0, 102.0, 500.0, 20.0, 1.0]}),
            row("09:22:00", {near: n(1015.0)}), row("09:23:00", {near: n(1020.0), far: [None] * 5}),
            row("09:24:00", {far: [103.0, 102.0, 505.0, 25.0, 1.0]}), row("09:25:00", {near: n(1030.0), far: [103.0, 102.0, 510.0, 30.0, 1.0]})]
    t, oi, px = fo._fut_series(fo.fill_months(rows, d), d)
    assert oi == [1480.0, 1510.0, 1515.0, 1520.0, 1540.0]            # before its first reading: yesterday's 480
    assert px == [101.0] * 5 and "2026-12-22T09:24:00" not in t      # no nearest month = no futures price
    assert fo.fill_months([], d) == [] and fo.fill_months([row("09:20:00", {})], d)[0]["F"] == {}


def test_expiry_day_opening_with_the_dying_month_alone_keeps_the_day():
    """Fin Nifty 23 Nov 2026: its first readings listed only the contract expiring that day."""
    d, v = dt.date(2026, 12, 29), [101.0, 100.0, 1000.0, 10.0, 5.0]
    rows = [{"t": "2026-12-29T09:15:10", "s": 100.0, "F": {"2026-12-29": v}},
            {"t": "2026-12-29T09:20:10", "s": 100.0, "F": {"2026-12-29": v, "2027-01-25": v}}]
    assert [list(r["F"]) for r in fo.fill_months(rows, d)] == [[], ["2027-01-25"]]
    assert [list(r["F"]) for r in fo.fill_months(rows[:1], d)] == [["2026-12-29"]]       # nothing else listed


def test_a_hairline_price_move_is_no_side_inside_the_day():
    from eqbtst import bucket_horizon as bh
    from eqbtst import half_hour as hh
    from eqbtst import index_fno as f
    assert fo.PX_MIN == f.FUT_PX_FLOOR and np.isclose(fo.PX_MIN * 100, bh.PX_FLOOR)            # one line on the page
    assert list(fo.oi_state([4.9, 5.1, -4.9, -5.1], [900] * 4, px=[25000] * 4)) == [None, "LB", None, "SB"]
    assert list(fo.oi_state([4.9], [900])) == ["LB"]                      # the day / EOD reads give no price: as before
    assert fo.px_flat(4, 25000) == " (price moved under 0.02%)" and fo.px_flat(-6, 25000) == ""
    b = pd.DataFrame({"bar": pd.date_range("2026-12-22 09:20", periods=8, freq="5min"), "nfr": 1.0,
                      "fpx": [25000.0] * 6 + [25004.0, 25006.0], "oi": [1e5] * 6 + [1.01e5] * 2})
    assert list(hh.fut_sides(b)["side"]) == [0, 1]
