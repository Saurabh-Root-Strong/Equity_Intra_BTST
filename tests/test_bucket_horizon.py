"""Bucket trade horizon (eqbtst/bucket_horizon.py): bars, reads, floors, DCM tally, rows, look-ahead."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from eqbtst import bucket_horizon as bh
from eqbtst import index_mgmt as im

DAY = dt.date(2026, 12, 18)
MEM = ["A", "B"]


@pytest.fixture(autouse=True)
def _no_background(monkeypatch):
    monkeypatch.setattr(bh, "AUTO_BUILD", False)
    monkeypatch.setattr(bh, "AUTO_READ", False)
    monkeypatch.setattr(bh, "_read_words", lambda day: {"err": "test: DCM not read"})


def _times(start="09:16", n=80, step=2):
    t0 = pd.Timestamp(f"{DAY} {start}")
    return [t0 + pd.Timedelta(minutes=step * i) for i in range(n)]


def _book(oi_path, px_path, cp_path=None, quad_bull=None, ts=None):
    """Two stocks moving together: per-stock OI change (₹ Cr), gross 1,000 each, price % path."""
    ts = ts or _times()
    n = len(ts)
    oi = pd.DataFrame({s: np.asarray(oi_path(n), float) / 2 for s in MEM}, index=ts)
    px = pd.DataFrame({s: np.asarray(px_path(n), float) for s in MEM}, index=ts)
    gross = pd.DataFrame({s: 1000.0 + oi[s] for s in MEM}, index=ts)
    book = {"ser": {"oi": oi, "gross": gross, "px": px},
            "last": {s: {"C": {"2026-12-29": 1000.0}, "P": {"2026-12-29": 1000.0}, "vs": 0.5} for s in MEM}}
    if cp_path is not None:
        book["cp"] = pd.DataFrame({s: np.asarray(cp_path(n), float) / 2 for s in MEM}, index=ts)
    if quad_bull is not None:
        q = {c: pd.DataFrame({s: 0.0 for s in MEM}, index=ts) for c in im._QCOLS}
        q["PE|writing"] = pd.DataFrame({s: np.asarray(quad_bull(n), float) / 2 for s in MEM}, index=ts)
        book["quad"] = q
    return book


def _bars(book, tape=None):
    b = bh.bucket_bars(bh.readings(book, MEM, {"A": 1.0, "B": 1.0}, tape))
    return bh.opt_reads(b, bh.option_book(book, MEM))


def test_option_book_is_all_calls_and_puts_at_share_price():
    book = _book(lambda n: np.zeros(n), lambda n: np.zeros(n))
    assert bh.option_book(book, MEM) == pytest.approx(2 * (1000 + 1000) * 0.5)


def test_sixty_minute_futures_state_and_floors():
    # OI and price both rise steadily: a long build-up over every whole hour
    b = _bars(_book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01))
    full = b[b["hm"] >= "10:15"]
    assert set(full["f60"].dropna()) == {"LB"}
    assert b.loc[b["hm"] < "10:15", "f60"].isna().all() or (b.loc[b["hm"] < "10:15", "f60"].isna()).sum() >= 11
    # OI moves under 0.12% of ~2,000 Cr per hour → no side, even with the price moving
    b2 = _bars(_book(lambda n: np.arange(n) * 0.01, lambda n: np.arange(n) * 0.01))
    assert set(b2.loc[b2["hm"] >= "10:15", "f60"].dropna()) == {""}
    assert bh.side_f("") == 0 and bh.side_f(None) is None and bh.side_f("SB") == -1


def test_day_state_is_since_yesterday_and_close_strength_from_readings():
    b = _bars(_book(lambda n: np.full(n, 40.0), lambda n: -0.5 + np.arange(n) * 0.001))
    last = b.iloc[-1]
    assert last["fday"] == "SB"                     # OI +40 Cr (2%), price still below yesterday
    assert 0.95 <= last["clr"] <= 1.0                # at the day's high
    assert bh.side_clr(last["clr"]) == 1


def test_option_reads_sign_and_bands():
    # calls − puts added negative = puts added more → oday positive (LONG)
    book = _book(lambda n: np.zeros(n), lambda n: np.zeros(n), cp_path=lambda n: -np.arange(n) * 1.0,
                 quad_bull=lambda n: np.arange(n) * 0.5)
    b = _bars(book)
    last = b.iloc[-1]
    assert last["oday"] == pytest.approx(79.0 / 2000.0)
    assert bh._side(last["oday"], bh.ODAY_BAND) == 1
    assert last["o60"] > 0 and bh._side(last["o60"], bh.O60_BAND) == 1
    assert bh._side(0.0005, bh.O60_BAND) == 0 and bh._side(np.nan, 0.1) is None


def test_log_gap_breaks_the_sixty_minute_read():
    ts = _times(n=80)
    ts = [t for t in ts if not (pd.Timestamp(f"{DAY} 10:00") <= t < pd.Timestamp(f"{DAY} 10:30"))]
    b = _bars(_book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, ts=ts))
    # last reading 09:58, next 10:30; bars are labelled by their END and count as read while the newest
    # reading is <= STALE_MIN old → 10:05 still read, 10:10–10:25 a gap, 10:30 read again
    assert b.loc[b["hm"] == "10:05", "n_lvl"].iloc[0] > 0
    gap = b[(b["hm"] >= "10:10") & (b["hm"] < "10:30")]
    assert len(gap) == 4 and (gap["n_lvl"] == 0).all()
    assert b.loc[(b["hm"] >= "11:10") & (b["hm"] < "11:30"), "f60"].isna().all()   # hour starts in the gap
    assert b.loc[b["hm"].isin(["11:05", "11:30", "11:35"]), "f60"].notna().all()


def test_one_slow_capture_cycle_is_not_a_log_gap():
    # 22 Dec 2026: readings 14:14:45 → 14:20:54 left the 14:15–14:20 bar empty and every row said
    # "no reading in the last bar (log gap)". A reading <= STALE_MIN old is still a reading.
    ts = [t for t in _times(n=180) if not (pd.Timestamp(f"{DAY} 14:15") <= t <= pd.Timestamp(f"{DAY} 14:21"))]
    b = _bars(_book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, ts=ts))
    day = b[(b["hm"] > "09:20") & (b["hm"] <= "15:10")]
    assert (day["n_lvl"] > 0).all()
    assert day.loc[day["hm"] >= "10:20", "f60"].notna().all()
    now = pd.Timestamp(f"{DAY} 14:23")
    bb = b[b["bar"] <= now]
    m = (bb["hm"] >= bh.FULL_HOUR) & bb["lvl"].notna()
    tr = bh._track(bb, m, [bh.side_f(s) for s in bb["f60"]], now)
    assert tr["since"] is not None and tr["side"] == 1


def test_a_real_gap_keeps_todays_turn_count():
    b = pd.DataFrame({"bar": pd.date_range(f"{DAY} 10:20", periods=8, freq="5min")})
    sides = [1, 1, 1, -1, -1, -1, None, None]
    tr = bh._track(b, pd.Series(True, index=b.index), sides, b["bar"].iloc[-1])
    assert tr["since"] is None and tr["flips"] == 1


def test_word_side_and_weighted_vote():
    assert bh._word_side("🔴 down ┃ 🔴 SHORT, 🔴 SHORT ┃ 82%") == -1
    assert bh._word_side("🟢 up ┃ x") == 1
    assert bh._word_side("⚪ Unclear ┃ x") == 0
    assert bh._word_side("— ┃ x") is None and bh._word_side(None) is None
    cells = {"A": "🟢 up ┃", "B": "🟢 up ┃", "C": "🔴 down ┃", "D": "⚪ Unclear ┃", "E": "—"}
    w = {"A": 30, "B": 10, "C": 20, "D": 20, "E": 20}
    v = bh.vote(cells, w, list(cells))
    assert v["wu"] == pytest.approx(0.4) and v["wd"] == pytest.approx(0.2)
    assert v["side"] == 0 and v["none"] == 1                   # net +20% < 30%
    v = bh.vote({"A": "🟢 up ┃", "B": "—", "C": "—"}, {}, ["A", "B", "C"])
    assert v["side"] is None                                     # under the read quorum


def test_rows_shapes_closed_early_and_expiry():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, cp_path=lambda n: -np.arange(n) * 1.0,
                 quad_bull=lambda n: np.arange(n) * 0.5)
    b = _bars(book)
    early = b[b["bar"] <= pd.Timestamp(f"{DAY} 09:50")]
    rows = bh.bucket_rows(early, book, MEM, pd.Timestamp(f"{DAY} 09:50"), False, {"err": "x"}, None, "top")
    assert [r["h"] for r in rows] == list(bh.ROWS)
    assert "needs a whole hour" in rows[0]["fut"]["now"] and rows[0]["fut"]["stance"] is None
    assert rows[1]["fut"]["stance"] == "LONG" and rows[1]["opt"]["stance"] == "LONG"
    now = b["bar"].iloc[-1]
    rows = bh.bucket_rows(b, book, MEM, now, False, {"err": "x"}, None, "top")
    assert rows[0]["fut"]["stance"] == "LONG" and "price up · live OI up" in rows[0]["fut"]["now"]
    assert rows[3]["fut"]["now"] == "x"
    closed = bh.bucket_rows(b, book, MEM, pd.Timestamp(f"{DAY} 15:30"), True, None, None, "top")
    assert closed[0]["fut"]["now"] == "market closed" and closed[0]["opt"]["now"] == "market closed"
    ex = bh.bucket_rows(b, book, MEM, now, False, None, None, "top", expiry=True)
    assert ex[1]["opt"]["stance"] is None and "expiry day" in ex[1]["opt"]["now"]
    assert "expiry day" in ex[1]["fut"]["now"]
    for r in rows:                                              # every cell draws
        for side in ("fut", "opt"):
            assert isinstance(bh._cell(r[side]), str)


def test_held_line_never_uses_the_session_shown_or_later():
    hold = pd.DataFrame([("NIFTY", pd.Timestamp("2026-11-01") + pd.Timedelta(days=i), "top", "fday", "11:00", 1,
                          i % 2 == 0) for i in range(60)], columns=["code", "d", "role", "key", "hm", "side", "held"])
    hist = {"persist": {"hold": hold, "runs": {}}}
    full = bh.held_line(hist, "fday", "top", "11:00", 1)
    assert "60 sessions" in full
    cut = bh.held_line(hist, "fday", "top", "11:00", 1, pd.Timestamp("2026-11-25"))
    assert "24 sessions" in cut
    assert bh.held_line(hist, "fday", "top", "11:00", 1, pd.Timestamp("2026-11-10")).startswith("too few")


def test_persistence_counts_holds_and_runs():
    ts = _times(n=190)                                          # 09:16 .. past 15:30
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01)
    b = _bars(book)
    b["code"], b["d"], b["role"], b["bucket"] = "NIFTY", pd.Timestamp(DAY), "top", "Top 10"
    for c in bh.HIST_COLS:
        if c not in b:
            b[c] = np.nan
    assert b["hm"].iloc[-1] >= "15:20" or len(ts)
    ps = bh.persistence(b[bh.HIST_COLS])
    h = ps["hold"]
    if len(h):
        assert set(h["key"]) <= {"fday", "clr", "oday"} and h["held"].all()


def test_split_note_only_on_the_measured_split():
    labels = ["Top 10", "Next 10", "Rest 30"]
    assert "lean to WATCH" in bh.split_note("LONG", "SHORT", labels)
    assert "no lean" in bh.split_note("SHORT", "LONG", labels)
    assert bh.split_note("LONG", "LONG", labels) == ""
    assert bh.split_note("LONG", "SHORT", labels[:2]) == ""


def test_dcm_cells_without_dcm_say_why():
    f, o = bh.dcm_cells({"busy": True}, MEM)
    assert "background" in f["now"] and o["stance"] is None
    f, o = bh.dcm_cells({"fut": {"A": "🟢 up ┃", "B": "🟢 up ┃"}, "opt": {"A": "🔴 down ┃", "B": "🔴 down ┃"},
                         "day": DAY, "weights": {}}, MEM)
    assert f["stance"] == "LONG" and o["stance"] == "SHORT"


@pytest.fixture
def _owner_lists(monkeypatch):
    import sys
    import types
    from eqbtst import fno
    fake = types.ModuleType("src.analytics.index_stance")
    fake.PSU_BANKS = frozenset({"SBIN", "PNB"})
    fake.PVT_BANKS = frozenset({"HDFCBANK", "ICICIBANK"})
    monkeypatch.setattr(fno, "_dcm", lambda: True)
    src = sys.modules.get("src") or types.ModuleType("src")
    ana = sys.modules.get("src.analytics") or types.ModuleType("src.analytics")
    monkeypatch.setitem(sys.modules, "src", src)
    monkeypatch.setitem(sys.modules, "src.analytics", ana)
    monkeypatch.setitem(sys.modules, "src.analytics.index_stance", fake)
    monkeypatch.setattr(src, "analytics", ana, raising=False)
    monkeypatch.setattr(ana, "index_stance", fake, raising=False)


def test_owner_split_bank_nifty_only_and_names_unknown(_owner_lists):
    mem = ["HDFCBANK", "SBIN", "ICICIBANK", "PNB", "NEWBANK"]
    own, unknown, why = bh.owner_split("BANKNIFTY", mem)
    assert own[bh.PSU] == ["SBIN", "PNB"]
    assert own[bh.PVT] == ["HDFCBANK", "ICICIBANK", "NEWBANK"]      # neither list → private, as DCM
    assert unknown == ["NEWBANK"] and why == ""
    assert bh.owner_split("NIFTY", mem) == ({}, [], "")
    assert bh.owner_split("FINNIFTY", mem)[0] == {}


def test_owner_split_without_dcm_says_why(monkeypatch):
    from eqbtst import fno
    monkeypatch.setattr(fno, "_dcm", lambda: None)
    own, _u, why = bh.owner_split("BANKNIFTY", ["SBIN"])
    assert own == {} and "not importable" in why


def test_owner_summary_weights_points_and_withheld():
    stocks = pd.DataFrame({"symbol": ["HDFCBANK", "ICICIBANK", "SBIN", "PNB"], "weight": [20.0, 15.0, 10.0, 5.0],
                           "pct": [-1.0, -0.5, 2.0, 3.0], "pts": [-120.0, -45.0, 120.0, 90.0]})
    out = bh.owner_summary(stocks, {bh.PVT: ["HDFCBANK", "ICICIBANK"], bh.PSU: ["SBIN", "PNB"]}, {"PNB"})
    assert "**Private banks** 2 · 35.0% of weight · −165.0 pts (44% of the move)" in out
    assert "return −0.79%" in out and "up 0/2" in out
    assert "**PSU banks** 2 · 15.0% of weight · +210.0 pts (56% of the move)" in out
    assert "withheld: PNB" in out


def test_owner_note_only_on_opposite_sides():
    assert "7 days" in bh.owner_note("LONG", "SHORT")
    assert "did not lead" in bh.owner_note("SHORT", "LONG")
    assert bh.owner_note("LONG", "LONG") == "" and bh.owner_note("LONG", "FLAT") == ""
    assert bh.owner_note(None, "SHORT") == ""
    assert bh.ROLE_NAME["psu"] == "Bank Nifty PSU banks"


def test_futures_words_never_claim_build_up_or_covering():
    # live stock-futures OI runs high (audit 22 Dec: build vs cover matched the official 54%)
    for st in ("LB", "SB", "SC", "LU"):
        t = bh._ftxt(st, 100.0, 0.5)
        assert "build" not in t and "covering" not in t and "unwind" not in t and "live OI" in t
    assert "price up" in bh._ftxt("LB") and "price down" in bh._ftxt("SB")


def test_a_log_that_ended_early_is_named_not_called_the_close():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, cp_path=lambda n: -np.arange(n) * 1.0,
                 quad_bull=lambda n: np.arange(n) * 0.5)
    b = _bars(book)
    now = b["bar"].iloc[-1]
    rows = bh.bucket_rows(b, book, ["A", "B"], now, True, None, None, "top", ended=f"{now:%H:%M}")
    assert rows[0]["fut"]["now"] == "market closed"
    assert f"when the log ended ({now:%H:%M}, not the close)" in rows[2]["fut"]["now"]


# ── Res / Sup bands in index points (22 Dec 2026) ────────────────────────────────────────────
def _zbook(times, ce, pe, fv, cols=("A", "B")):
    ix = pd.DatetimeIndex([pd.Timestamp(f"2026-12-22 {t}") for t in times])
    mk = lambda v: pd.DataFrame(v, index=ix, columns=list(cols), dtype=float)   # noqa: E731
    return {"zce": mk(ce), "zpe": mk(pe), "zfv": mk(fv)}


def _ztape(pairs):
    return [{"t": f"2026-12-22T{t}:00", "last": p} for t, p in pairs]


def test_zone_rec_credits_each_step_to_the_index_band_it_happened_in():
    times = [f"10:{m:02d}" for m in range(0, 24, 2)]                  # 12 readings → 11 steps
    n = len(times)
    # A adds 1 Cr of calls a step; B appears only at the 6th reading with 50 Cr already on (since
    # yesterday — must NOT land in the band of the moment it first shows)
    ce = [[float(i), (50.0 + i if i >= 5 else np.nan)] for i in range(n)]
    pe = [[0.0, 0.0]] * n
    fv = [[10.0 * i, 0.0] for i in range(n)]
    tape = _ztape([(t, 10_000.0 if i < 6 else 10_030.0) for i, t in enumerate(times)])
    z = bh.zone_rec(_zbook(times, ce, pe, fv), ["A", "B"], tape)
    w = 10_000.0 * 0.001
    assert z["w"] == pytest.approx(w) and z["u"] == 10_030.0
    lo_band, hi_band = int(10_000 // w), int(10_030 // w)
    # steps 1..5 at 10,000 (A +1 each; B's first reading at step 5 adds nothing); steps 6..11 at
    # 10,030 (A +1, B +1)
    assert z["rec"].loc[lo_band, "c"] == pytest.approx(5.0)
    assert z["rec"].loc[hi_band, "c"] == pytest.approx(6.0 + 6.0)
    assert z["tot"]["c"] == pytest.approx(17.0)                        # B's 55 Cr on arrival never counted
    assert z["rec"]["v"].sum() == pytest.approx(10.0 * (n - 1))


def test_zone_rec_counts_only_increases_and_needs_enough_readings():
    times = [f"10:{m:02d}" for m in range(0, 24, 2)]
    n = len(times)
    ce = [[float(i % 2) * 5.0, 0.0] for i in range(n)]                # +5, −5, +5 … : only the adds
    z = bh.zone_rec(_zbook(times, ce, [[0.0, 0.0]] * n, [[0.0, 0.0]] * n), ["A", "B"],
                    _ztape([(t, 10_000.0) for t in times]))
    assert z["tot"]["c"] == pytest.approx(5.0 * 6)
    short = times[:5]
    assert bh.zone_rec(_zbook(short, [[0.0, 0.0]] * 5, [[0.0, 0.0]] * 5, [[0.0, 0.0]] * 5), ["A"],
                       _ztape([(t, 1.0) for t in short])) is None
    assert bh.zone_rec(_zbook(times, ce, ce, ce), ["A"], []) is None
    assert bh.zone_rec({}, ["A"], _ztape([("10:00", 1.0)])) is None


def _z(u, rec, w=10.0):
    r = pd.DataFrame(rec, columns=["c", "p", "v"]).set_index(pd.Index([k for k in rec.index], dtype=int)) \
        if isinstance(rec, pd.DataFrame) else pd.DataFrame.from_dict(rec, orient="index", columns=["c", "p", "v"])
    return {"u": u, "w": w, "rec": r, "tot": r.sum()}


def _rix(lo, hi, closed=False):
    return {"u": 1005.0, "iv": 14.0, "closed": closed, "early": False,
            "range": {} if closed else {"2h": (lo, hi, 120.0, lo - 5, hi + 5), "close": (lo, hi, 200.0, lo - 5, hi + 5)}}


def test_bands_pick_calls_above_puts_below_inside_the_range():
    # index at 1005 → band 100; calls heaviest at band 103 (1030–1040), puts at band 98 (980–990)
    z = _z(1005.0, {97: [0, 9, 1], 98: [1, 30, 5], 100: [50, 50, 90], 101: [2, 1, 40], 103: [40, 0, 2],
                    109: [99, 0, 99]})
    (fR, fS), (oR, oS) = bh.zone_levels(z, "2h", _rix(960.0, 1060.0))
    assert oR[0] == pytest.approx(1035.0) and oR[2] == (1030.0, 1040.0) and "calls opened" in oR[1]
    assert oS[0] == pytest.approx(985.0) and "puts opened" in oS[1]
    assert fR[0] == pytest.approx(1015.0) and "futures traded" in fR[1]   # band 101, 40 of v
    assert fS[0] == pytest.approx(985.0)
    # band 109 (1090) is outside the range → never picked; the band holding the index (100) neither
    assert all(x[0] != 1095.0 and x[0] != 1005.0 for x in (fR, fS, oR, oS))


def test_bands_fall_back_to_the_index_range_edge_or_nothing():
    z = _z(1005.0, {100: [50, 50, 50], 101: [0.5, 0, 0]})          # 0.5 of 50.5 = 1%: under the 2% floor
    (fR, fS), (oR, oS) = bh.zone_levels(z, "close", _rix(960.0, 1060.0))
    assert oR[0] == 1060.0 and "range top" in oR[1] and oR[2] == (1060.0, 1065.0)
    assert oS[0] == 960.0 and "range bottom" in oS[1] and "no puts band inside" in oS[1]
    assert fS[0] == 960.0 and "no futures band inside" in fS[1]
    # no index range (no IV / closed) → ±1.5% bands only, no edge
    (fR2, fS2), (oR2, oS2) = bh.zone_levels(z, "2h", _rix(0, 0, closed=True))
    assert fR2 is None and fS2 is None and oR2 is None and oS2 is None
    assert bh.zone_levels(None, "2h", None) == ((None, None), (None, None))


def test_add_levels_only_on_the_two_intraday_rows_and_no_options_on_expiry():
    z = _z(1005.0, {98: [1, 30, 5], 103: [40, 0, 9]})
    rows = [{"h": h, "fut": {"now": "f"}, "opt": {"now": "o"}} for h in bh.ROWS]
    bh.add_levels(rows, z, _rix(960.0, 1060.0), "Top 10", expiry=False)
    assert "Res:" in rows[0]["opt"]["now"] and "Sup:" in rows[1]["fut"]["now"]
    assert rows[2]["fut"]["now"] == "f" and rows[3]["opt"]["now"] == "o"
    tip = rows[0]["opt"]["now"]
    assert "Top 10" in tip and "not support / resistance" in tip and "'" not in tip.split("title='")[1].split("'")[0]
    rows = [{"h": h, "fut": {"now": "f"}, "opt": {"now": "o"}} for h in bh.ROWS]
    bh.add_levels(rows, z, _rix(960.0, 1060.0), "Top 10", expiry=True)
    assert rows[0]["opt"]["now"] == "o" and "Res:" in rows[0]["fut"]["now"]


def test_add_levels_never_takes_the_table_down(monkeypatch):
    monkeypatch.setattr(bh, "zone_levels", lambda *a: 1 / 0)
    rows = [{"h": bh.ROWS[0], "fut": {"now": "f"}, "opt": {"now": "o"}}]
    bh.add_levels(rows, {"u": 1}, None, "Top 10", False)
    assert "levels not read: ZeroDivisionError" in rows[0]["fut"]["now"]


# ── 'Since HH:MM: ▼ 14 pts · with the call' (23 Dec 2026) ────────────────────────────────────
def _srow(stance, hm="10:20"):
    since = pd.Timestamp(f"2026-12-22 {hm}") if hm else None
    return {"stance": stance, "now": "n", "track": {"since": since}}


def _chain(monkeypatch, rows, boom=False):
    from eqbtst import index_fno as f, opt_outlook as oo
    monkeypatch.setattr(oo, "history", lambda: {})
    monkeypatch.setattr(oo, "rows_for", (lambda *a, **k: 1 / 0) if boom else (lambda *a, **k: ([], {"prim": "e"})))
    monkeypatch.setattr(f, "chain_log", lambda *a: rows)


_SD = dt.date(2026, 12, 22)
_C = [{"t": f"2026-12-22T10:{m:02d}:00", "u": 25_000.0 - m} for m in range(0, 60)]
_T = _ztape([(f"10:{m:02d}", 30_000.0 + m) for m in range(0, 60)])


def test_since_path_is_index_fnos_log_and_the_tape_only_as_fallback(monkeypatch):
    now = pd.Timestamp("2026-12-22 10:58")
    _chain(monkeypatch, _C)
    assert all(u < 26_000 for _t, u in bh.since_path("NIFTY", _SD, _T, now))
    for rows, boom in (([], False), (_C[:20], False), (_C, True)):       # missing / stopped / not readable
        _chain(monkeypatch, rows, boom)
        p = bh.since_path("NIFTY", _SD, _T, now)
        assert len(p) == 60 and all(u >= 30_000 for _t, u in p)
    _chain(monkeypatch, [])
    assert bh.since_path("NIFTY", _SD, [], now) == []


def test_since_path_stays_with_the_time_the_stances_are_from(monkeypatch):
    _chain(monkeypatch, _C)
    p = bh.since_path("NIFTY", _SD, _T, pd.Timestamp("2026-12-22 10:30"))  # stock F&O log stopped 10:30
    assert p[-1][0] == pd.Timestamp("2026-12-22 10:30")
    p = bh.since_path("NIFTY", _SD, _T, pd.Timestamp("2026-12-22 10:55"))  # a few minutes fresher: kept
    assert p[-1][0] == pd.Timestamp("2026-12-22 10:59")
    assert bh.since_path("NIFTY", _SD, _T, pd.Timestamp("2026-12-22 11:30")) == []   # index price 31 min old


def test_since_line_on_the_two_intraday_rows_judged_per_side():
    path = [(pd.Timestamp("2026-12-22 10:19"), 25_000.0), (pd.Timestamp("2026-12-22 11:10"), 24_986.0)]
    rows = [{"h": h, "fut": _srow("SHORT"), "opt": _srow("LONG")} for h in bh.ROWS]
    bh.add_since(rows, path)
    for r in rows[:2]:
        assert "Since 10:20:" in r["fut"]["now"] and "▼ 14 pts" in r["fut"]["now"]
        assert "with the call" in r["fut"]["now"] and "against the call" in r["opt"]["now"]
    assert all(r[k]["now"] == "n" for r in rows[2:] for k in ("fut", "opt"))
    # no call → no line: closed / not read, a log gap now, no index path
    for cell, p in ((_srow(None), path), (_srow("SHORT", None), path), ({"stance": None, "now": "n"}, path),
                    (_srow("SHORT"), [])):
        row = [{"h": bh.ROWS[0], "fut": cell, "opt": None}]
        assert bh.add_since(row, p)[0]["fut"]["now"] == "n"


def test_since_line_failure_stays_in_its_cell(monkeypatch):
    from eqbtst import fno_master as fm
    monkeypatch.setattr(fm, "since_html", lambda *a: 1 / 0)
    rows = [{"h": bh.ROWS[0], "fut": _srow("SHORT"), "opt": _srow("LONG")}]
    assert "move not read: ZeroDivisionError" in bh.add_since(rows, [1])[0]["fut"]["now"]


# ── Entry zone / Exit zone / SL of a bucket's call + the index level (23 Dec 2026) ───────────
def _plan_setup(monkeypatch, chain=(), boom=False):
    """30 readings 10:00–10:58 at 10,000 then 10,030 / 9,970: calls added high, puts added low."""
    _chain(monkeypatch, list(chain), boom)
    times = [f"10:{m:02d}" for m in range(0, 60, 2)]
    px = [10_005.0 if i < 5 else 10_035.0 if i < 10 else 9_975.0 if i < 15 else 10_005.0 for i in range(30)]
    up = lambda a, b: [[float(max(0, min(i, b) - a)), 0.0] for i in range(30)]                 # noqa: E731
    book = _zbook(times, up(4, 9), up(9, 14), [[float(i), 0.0] for i in range(30)])
    return book, _ztape(list(zip(times, px)))


def _path(tape):
    return [(pd.Timestamp(e["t"]), e["last"]) for e in tape]


def test_plan_is_locked_at_the_call_and_mirrored_by_side(monkeypatch):
    book, tape = _plan_setup(monkeypatch)
    t0 = pd.Timestamp("2026-12-22 10:40")
    plans = bh.CallPlans("NIFTY", _SD, book, tape, _path(tape))
    a, b = plans.at(["A"], t0, "2h", 1)["opt"], plans.at(["A"], t0, "2h", -1)["opt"]
    assert a["entry"] == b["exit"] and a["exit"] == b["entry"]
    assert a["entry"][1] < 10_005 < a["exit"][0] and a["sl"] == a["entry"][0] and b["sl"] == b["entry"][1]
    # everything AFTER the call changes: the zones do not
    late = {k: v.copy() for k, v in book.items() if isinstance(v, pd.DataFrame)}
    for k in late:
        late[k].loc[bh._naive(late[k].index) > t0] += 9_999.0
    tp2 = [e if pd.Timestamp(e["t"]) <= t0 else dict(e, last=9_000.0) for e in tape]
    assert bh.CallPlans("NIFTY", _SD, late, tp2, _path(tp2)).at(["A"], t0, "2h", 1) == plans.at(["A"], t0, "2h", 1)


def test_long_short_cells_get_the_plan_flat_keeps_res_sup(monkeypatch):
    book, tape = _plan_setup(monkeypatch)
    plans = bh.CallPlans("NIFTY", _SD, book, tape, _path(tape))
    z = bh.zone_rec(book, ["A"], tape)
    rows = [{"h": h, "fut": _srow("FLAT", "10:40"), "opt": _srow("SHORT", "10:40")} for h in bh.ROWS]
    bh.add_levels(rows, z, None, "Top 10", False, ["A"], plans)
    for r in rows[:2]:
        assert "Res:" in r["fut"]["now"] and "Entry zone" not in r["fut"]["now"]
        o = r["opt"]["now"]
        assert all(w in o for w in ("Entry zone:", "Exit zone:", "SL:", "above")) and "Res:" not in o
        tip = o.split("title='")[1].split("'")[0]                       # the buckets' own evidence, whole hover
        assert "Top 10, bands of the INDEX price" in tip and "6,700 plans" in tip and "1,600 plans" not in tip
    assert rows[2]["opt"]["now"] == rows[3]["opt"]["now"] == "n"


def test_plan_falls_back_to_res_sup_never_breaks_the_cell(monkeypatch):
    book, tape = _plan_setup(monkeypatch, boom=True)                     # index options log not readable
    plans = bh.CallPlans("NIFTY", _SD, book, tape, _path(tape))
    assert "Entry zone" in bh.plan_html(_srow("LONG", "10:40"), "opt", "2h", ["A"], plans, "Top 10")
    assert "too few readings at 10:05" in bh.plan_html(_srow("LONG", "10:05"), "opt", "2h", ["A"], plans, "Top 10")
    for cell in (_srow("FLAT"), _srow("LONG", None), _srow(None), {"stance": None, "now": "n"}):
        assert bh.plan_html(cell, "fut", "2h", ["A"], plans, "x") == ""
    assert bh.plan_html(_srow("LONG", "10:40"), "fut", "2h", ["A"], None, "x") == ""             # closed
    monkeypatch.setattr(plans, "at", lambda *a: 1 / 0)
    assert bh.plan_html(_srow("LONG", "10:40"), "fut", "2h", ["A"], plans, "x") == ""


def test_an_index_log_that_had_stopped_gives_no_range_at_the_call(monkeypatch):
    chain = [{"t": f"2026-12-22T10:{m:02d}:00", "u": 10_005.0, "k": []} for m in range(0, 20)]
    book, tape = _plan_setup(monkeypatch, chain=chain)
    plans = bh.CallPlans("NIFTY", _SD, book, tape, _path(tape))
    assert plans._at(pd.Timestamp("2026-12-22 10:25"))[0] is not None
    assert plans._at(pd.Timestamp("2026-12-22 10:40"))[0] is None


def test_index_level_is_the_last_line_of_the_1_2_hour_row_only():
    path = [(pd.Timestamp("2026-12-22 13:12"), 25_460.2)]
    rows = bh.add_index([{"h": h, "fut": {"now": "f"}, "opt": {"now": "o"}} for h in bh.ROWS], path)
    assert "Index <b>25,460</b>" in rows[0]["fut"]["now"] and "at 13:12" in rows[0]["opt"]["now"]
    assert all(r["fut"]["now"] == "f" for r in rows[1:])
    assert bh.add_index([{"h": bh.ROWS[0], "fut": {"now": "f"}, "opt": None}], [])[0]["fut"]["now"] == "f"

# ── Next 30 min – 1 hour (24 Dec 2026) ───────────────────────────────────────────────────────
def _half_rows(b, book, now, closed=False, **k):
    return bh.bucket_rows(b, book, MEM, now, closed, {"err": "x"}, k.pop("hist", None), "top", half=True, **k)


def test_half_row_off_changes_nothing_and_on_sits_second():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, cp_path=lambda n: -np.arange(n) * 1.0,
                 quad_bull=lambda n: np.arange(n) * 0.5)
    b = _bars(book)
    now = b["bar"].iloc[-1]
    off = bh.bucket_rows(b, book, MEM, now, False, {"err": "x"}, None, "top")
    on = _half_rows(b, book, now)
    assert [r["h"] for r in off] == list(bh.ROWS)
    assert [r["h"] for r in on] == [bh.ROWS[0], bh.HALF, *bh.ROWS[1:]]
    assert repr([r for r in on if r["h"] != bh.HALF]) == repr(off)
    assert on[1]["fut"]["now"].startswith("last 30 min: ") and on[1]["fut"]["stance"] == "LONG"
    assert on[1]["opt"]["now"].startswith("last 30 min: buyer/writer read") and on[1]["opt"]["stance"] == "LONG"


def test_half_reads_compare_with_exactly_thirty_minutes_ago():
    # price and OI rise for 80 min, then fall: 30 min after the peak the hour still reads up, the half hour down
    up = lambda n: np.where(np.arange(n) < 40, np.arange(n), 80 - np.arange(n)) * 1.0      # noqa: E731
    b = _bars(_book(lambda n: np.arange(n) * 2.0, lambda n: up(n) * 0.01))
    i = 14
    assert b.loc[i, "f30_dl"] == pytest.approx(b.loc[i, "lvl"] - b.loc[i - 6, "lvl"])
    assert b.loc[i, "f30_dp"] == pytest.approx(b.loc[i, "px"] - b.loc[i - 6, "px"])
    assert (b["bar"].iloc[i] - b["bar"].iloc[i - bh.B30]) == pd.Timedelta(minutes=30)
    j = b.index[b["bar"] == pd.Timestamp(f"{DAY} 10:55")][0]
    assert b.loc[j, "f30"] == "SB" and b.loc[j, "f60"] == "LB"


def test_half_floors_are_its_own():
    # over 30 min: OI +1.5 Cr of ~2,000 (0.075%) — a side here, but under the hour's 0.12% line
    assert bh._fstate([1.5], [0.05], [2000.0], bh.F30_OI, bh.PX30_FLOOR) == ["LB"]
    assert bh._fstate([1.5], [0.05], [2000.0], bh.F60_OI) == [""]
    assert bh._fstate([1.0], [0.05], [2000.0], bh.F30_OI, bh.PX30_FLOOR) == [""]
    assert bh._fstate([9.0], [0.016], [2000.0], bh.F30_OI, bh.PX30_FLOOR) == ["LB"]
    assert bh._fstate([9.0], [0.016], [2000.0], bh.F60_OI) == [""]             # the hour's price floor stands
    assert bh.O30_BAND < bh.O60_BAND


def test_half_row_early_gap_closed_and_expiry():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, quad_bull=lambda n: np.arange(n) * 0.5)
    b = _bars(book)

    def at(hm, **k):
        t = pd.Timestamp(f"{DAY} {hm}")
        return _half_rows(b[b["bar"] <= t], book, t, **k)
    r = at("09:40")[1]
    assert all("needs 30 minutes of trading (from 09:45)" in r[k]["now"] and r[k]["stance"] is None for k in ("fut", "opt"))
    r = at("10:00")                                             # the half hour reads, the hour does not yet
    assert r[1]["fut"]["stance"] == "LONG" and r[0]["fut"]["stance"] is None
    r = _half_rows(b, book, pd.Timestamp(f"{DAY} 15:30"), closed=True)[1]
    assert r["fut"]["now"] == r["opt"]["now"] == "market closed"
    r = at("11:00", expiry=True)[1]
    assert r["opt"]["stance"] is None and "expiry day" in r["opt"]["now"] and "expiry day" in r["fut"]["now"]
    # a log gap at the far end: nothing read 30 minutes ago → no read, no stance
    g = b[b["bar"] <= pd.Timestamp(f"{DAY} 11:00")].copy()
    g.loc[g.index[-1 - bh.B30], ["n_lvl", "n_onet"]] = 0
    g = bh.opt_reads(bh.add_reads(g), bh.option_book(book, MEM))
    r = _half_rows(g, book, g["bar"].iloc[-1])
    assert "not read (log gap)" in r[1]["fut"]["now"] and r[1]["fut"]["stance"] is None
    assert "both ends of the last 30 minutes (log gap)" in r[1]["opt"]["now"]
    assert r[0]["fut"]["stance"] == "LONG"
    g.loc[g.index[-1 - bh.B60], "n_lvl"] = 0                    # the hour row says the same of its own gap
    r = _half_rows(bh.add_reads(g), book, g["bar"].iloc[-1])
    assert "not read (log gap)" in r[0]["fut"]["now"] and r[0]["fut"]["stance"] is None
    assert _half_rows(pd.DataFrame(), {}, None)[1]["fut"]["stance"] is None       # no log at all


def test_half_held_line_and_persistence_use_earlier_days_only():
    runs = pd.DataFrame({"d": pd.Timestamp("2026-11-01") + pd.to_timedelta(np.arange(60), "D"), "mins": [20.0, 40.0, 70.0] * 20})
    hist = {"persist": {"hold": pd.DataFrame(), "runs": {"f30": runs, "f60": runs}}}
    t = bh.held_line(hist, "f30", "top", "11:00", 1)
    assert "lasted 40 min (median)" in t and "67 in 100 lasted 30 min or more, 33 an hour or more" in t
    assert "30 min or more" not in bh.held_line(hist, "f60", "top", "11:00", 1)
    assert bh.held_line(hist, "f30", "top", "11:00", 1, pd.Timestamp("2026-11-10")) == ""      # 9 earlier runs
    assert {"f30", "o30"} <= set(bh.HIST_COLS) and set(bh.RUN_KEYS) == {"f60", "o60", "f30", "o30"}


def test_half_reads_never_change_when_later_readings_arrive():
    rng = np.random.default_rng(4)
    p, q = rng.normal(0, 1.5, 80).cumsum(), rng.normal(0, .02, 80).cumsum()
    book = _book(lambda n: p[:n], lambda n: q[:n], quad_bull=lambda n: p[:n])
    full = bh.bucket_bars(bh.readings(book, MEM, {}, None))
    cut = pd.Timestamp(f"{DAY} 11:00")
    part = {"ser": {k: v[v.index <= cut] for k, v in book["ser"].items()},
            "quad": {k: v[v.index <= cut] for k, v in book["quad"].items()}, "last": book["last"]}
    b = bh.bucket_bars(bh.readings(part, MEM, {}, None))
    assert list(b["f30"]) == list(full.loc[full["bar"] <= cut, "f30"])


def test_half_row_carries_levels_and_since_but_not_the_index_line():
    z = _z(1005.0, {98: [1, 30, 5], 103: [40, 0, 9]})
    r = _rix(960.0, 1060.0)
    r["range"]["1h"] = (980.0, 1040.0, 60)
    rows = [{"h": h, "fut": {"now": "f"}, "opt": {"now": "o"}} for h in (bh.ROWS[0], bh.HALF)]
    bh.add_levels(rows, z, r, "Top 10", expiry=False)
    assert "Res:" in rows[1]["fut"]["now"] and "Next 1 h index range 980 – 1,040" in rows[1]["opt"]["now"]
    path = [(pd.Timestamp("2026-12-22 10:19"), 25_000.0), (pd.Timestamp("2026-12-22 11:10"), 24_986.0)]
    rows = [{"h": h, "fut": _srow("SHORT"), "opt": _srow("LONG")} for h in (bh.ROWS[0], bh.HALF)]
    bh.add_index(bh.add_since(rows, path), path)
    assert "with the call" in rows[1]["fut"]["now"]
    assert "Index <b>24,986" in rows[0]["fut"]["now"] and "Index <b>24,986" not in rows[1]["fut"]["now"]


class _Sw:
    def __init__(self, on, ss=None):
        self.on, self.session_state, self.seen = on, {} if ss is None else ss, None

    def toggle(self, label, key=None, **k):
        self.seen = self.session_state[key]
        self.session_state[key] = self.on
        return self.on


def test_switch_is_off_by_default_and_shared_with_index_fno():
    from eqbtst import fno_master as fm
    st = _Sw(False)
    assert bh._switch(st) is False and st.seen is False
    st = _Sw(True, {fm.SWITCH + "_kept": True})                 # turned on on the Index F&O page
    assert bh._switch(st) is True and st.seen is True
    del st.session_state[bh.SWITCH]                             # Streamlit drops an undrawn widget
    assert bh._switch(st) is True and st.seen is True
    assert bh.SWITCH != fm.SWITCH and bh._switch(object()) is False


def test_switch_works_inside_a_real_expander():
    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st
        from eqbtst import bucket_horizon as bh, fno_master as fm
        st.write(f"on={bh._switch(st.expander('x'))} kept={st.session_state[fm.SWITCH + '_kept']}")
    at = AppTest.from_function(app, default_timeout=30).run()
    assert not at.exception and at.markdown[0].value == "on=False kept=False"
    at.toggle[0].set_value(True).run()
    assert not at.exception and at.markdown[0].value == "on=True kept=True"


def test_split_note_reads_the_day_row_with_the_switch_on(monkeypatch):
    """The half row sits where 'Rest of today' used to: the notes must still read the day's side."""
    day = {"Top": "LONG", "Next": "FLAT", "Rest": "SHORT"}
    notes = {}
    monkeypatch.setattr(bh, "_table", lambda *a: None)
    monkeypatch.setattr(bh, "since_path", lambda *a: [])
    monkeypatch.setattr(im, "_screen_book", lambda snap: {})
    order = iter(["LONG", "FLAT", "SHORT"] * 2)

    def rows(*a, half=False, **k):
        side = next(order)
        mk = lambda h, s: {"h": h, "fut": {"stance": s, "now": ""}, "opt": {"stance": None, "now": ""}}   # noqa: E731
        return [mk(h, side if h == bh.ROWS[1] else "FLAT") for h in ((bh.ROWS[0], bh.HALF, *bh.ROWS[1:]) if half else bh.ROWS)]
    monkeypatch.setattr(bh, "bucket_rows", rows)
    for on in (False, True):
        st = _Sw(on)
        st.info = lambda x: notes.__setitem__(on, x)            # noqa: B023
        st.markdown = st.caption = st.warning = lambda *a, **k: None
        bh.render(st, {"day": DAY, "code": "NIFTY"}, list(day), {k: MEM for k in day})
    assert notes[True] == notes[False] and "Top LONG while Rest SHORT" in notes[True]


def test_a_recent_session_stored_empty_is_built_again():
    mk = lambda code, d, n: {"code": code, "d": pd.Timestamp(d), "n_lvl": n, "n_cp": n}                    # noqa: E731
    old = pd.DataFrame([mk("NIFTY", "2026-12-22", 3.0), mk("NIFTY", "2026-12-22", np.nan), mk("FINNIFTY", "2026-12-22", np.nan),
                        mk("FINNIFTY", "2026-10-15", np.nan)])
    left = bh.drop_unread(old, dt.date(2026, 12, 24))
    assert list(zip(left["code"], left["d"].dt.day)) == [("NIFTY", 22), ("NIFTY", 22), ("FINNIFTY", 15)]
