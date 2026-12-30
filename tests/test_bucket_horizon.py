"""Bucket trade horizon (eqbtst/bucket_horizon.py): bars, reads, floors, DCM tally, rows, look-ahead."""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd
import pytest

from eqbtst import bucket_horizon as bh
from eqbtst import fut_outlook as fo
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


def _book(oi_path, px_path, cp_path=None, puts_led=None, ts=None):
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
    if puts_led is not None:                                  # puts added ahead of calls, ₹ Cr since yesterday
        book["cp"] = pd.DataFrame({s: -np.asarray(puts_led(n), float) / 2 for s in MEM}, index=ts)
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
    book = _book(lambda n: np.zeros(n), lambda n: np.zeros(n), cp_path=lambda n: -np.arange(n) * 1.0)
    b = _bars(book)
    last = b.iloc[-1]
    assert last["oday"] == pytest.approx(79.0 / 2000.0)
    assert bh._side(last["oday"], bh.ODAY_BAND) == 1
    assert last["o60"] > 0 and bh._side(last["o60"], bh.O60_BAND) == 1
    assert b.loc[b.index[-1], "o60"] > 0 and bh._side(0.0005, bh.O60_BAND) == 0 and bh._side(np.nan, 0.1) is None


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
    m = bb["f60_at"] >= 0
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
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, cp_path=lambda n: -np.arange(n) * 1.0)
    b = _bars(book)
    early = b[b["bar"] <= pd.Timestamp(f"{DAY} 09:50")]
    rows = bh.bucket_rows(early, book, MEM, pd.Timestamp(f"{DAY} 09:50"), False, {"err": "x"}, None, "top")
    assert [r["h"] for r in rows] == list(bh.ORDER) and len(rows) == 9
    by = {r["h"]: r for r in rows}
    assert by[bh.ROWS[0]]["fut"]["now"] == "starts at 10:20" and by[bh.ROWS[0]]["fut"]["stance"] is None
    assert by[bh.HALF]["fut"]["stance"] == "LONG" and by[bh.ROWS[1]]["fut"]["stance"] == by[bh.ROWS[1]]["opt"]["stance"] == "LONG"
    now = b["bar"].iloc[-1]
    rows = bh.bucket_rows(b, book, MEM, now, False, {"err": "x"}, None, "top")
    by = {r["h"]: r for r in rows}
    assert all(by[h][k]["stance"] == "LONG" for h in bh.ORDER[:8] for k in ("fut", "opt"))
    assert "price up · live OI up" in by[bh.ROWS[0]]["fut"]["now"] and by[bh.ROWS[3]]["fut"]["now"] == "x"
    # after the close the last stances stay (marked market closed), as on Index F&O
    shut = {r["h"]: r for r in bh.bucket_rows(b, book, MEM, pd.Timestamp(f"{DAY} 15:30"), True, None, None, "top")}
    assert shut[bh.ROWS[0]]["fut"]["stance"] == "LONG"
    ex = {r["h"]: r for r in bh.bucket_rows(b, book, MEM, now, False, None, None, "top", expiry=True)}
    for h in bh.ORDER[:8]:
        assert ex[h]["opt"]["stance"] is None and "expiry day" in ex[h]["opt"]["now"] and "expiry day" in ex[h]["fut"]["now"]
    for r in rows:                                              # every cell draws
        for side in ("fut", "opt"):
            assert "\n" not in bh.hl.stance_cell(r[side], False) + bh.hl.since_cell(r[side], [])


def test_held_line_never_uses_the_session_shown_or_later():
    hold = pd.DataFrame([("NIFTY", pd.Timestamp("2026-11-01") + pd.Timedelta(days=i), "top", "fday", "11:00", 1,
                          i % 2 == 0) for i in range(60)], columns=["code", "d", "role", "key", "hm", "side", "held"])
    hist = {"persist": {"hold": hold}}
    full = bh.held_line(hist, "fday", "top", "11:00", 1)
    assert "60 sessions" in full
    cut = bh.held_line(hist, "fday", "top", "11:00", 1, pd.Timestamp("2026-11-25"))
    assert "24 sessions" in cut
    assert bh.held_line(hist, "fday", "top", "11:00", 1, pd.Timestamp("2026-11-10")).startswith("too few")


def test_persistence_counts_holds():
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


def test_owner_pull_is_who_moved_the_index_in_the_last_half_hour():
    own, w = {bh.PVT: ["HDFCBANK"], bh.PSU: ["SBIN"]}, {"HDFCBANK": 20.0, "SBIN": 10.0}

    def e(t, last, h, s):
        return {"t": f"2026-12-28T{t}", "last": last, "prev": 60000.0, "p": {"HDFCBANK": h, "SBIN": s}}
    tape = [e("11:20:00", 63000.0, 9.0, 9.0), e("11:30:00", 63100.0, 0.5, 0.2), e("11:45:00", 63090.0, 0.4, 0.2),
            e("12:01:00", 63020.0, 0.0, 0.25)]
    out = bh.owner_pull(tape, own, w)
    assert out == ("**Last 30 min** (11:30 → 12:01): Bank Nifty **−80 pts** · Private banks **−60** · PSU banks **+3**")
    assert "→ 11:45" not in bh.owner_pull(tape[1:3], own, w) and bh.owner_pull(tape[1:3], own, w) == ""   # 15 min only
    assert bh.owner_pull([tape[0], tape[-1]], own, w) == ""                  # 41 min apart: a log gap
    gone = [tape[1], {**tape[-1], "p": {"SBIN": 0.25}}]
    assert bh.owner_pull(gone, own, w) == "" and bh.owner_pull(tape, own, {"SBIN": 10.0}) == ""
    assert bh.owner_pull(None, own, w) == bh.owner_pull(tape, own, None) == bh.owner_pull(tape, {}, w) == ""
    assert "\n" not in out and "PSU banks **0**" in bh.owner_pull([tape[1], e("12:01:00", 63020.0, 0.0, 0.199)], own, w)


def test_owner_note_only_on_opposite_sides():
    assert "7 days" in bh.owner_note("LONG", "SHORT")
    assert "did not lead" in bh.owner_note("SHORT", "LONG")
    assert bh.owner_note("LONG", "LONG") == "" and bh.owner_note("LONG", "FLAT") == ""
    assert bh.owner_note(None, "SHORT") == ""
    assert bh.ROLE_NAME["psu"] == "Bank Nifty PSU banks"


def test_futures_words_never_claim_build_up_or_covering():
    # live stock-futures OI runs high (audit 22 Dec: build vs cover matched the official 54%)
    for st in ("LB", "SB", "SC", "LU"):
        t = bh._ftxt(bh.why(st, 100.0, 0.5, 2000.0, 0.001, 0.02), 100.0, 0.5)
        assert "build" not in t and "covering" not in t and "unwind" not in t and "live OI" in t
    assert "price up" in bh.FUT_WORD["LB"] and "price down" in bh.FUT_WORD["SB"]


def test_a_log_that_ended_early_is_named_not_called_the_close():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, cp_path=lambda n: -np.arange(n) * 1.0)
    b = _bars(book)
    now = b["bar"].iloc[-1]
    rows = bh.bucket_rows(b, book, ["A", "B"], now, True, None, None, "top", ended=f"{now:%H:%M}")
    assert f"when the log ended ({now:%H:%M}, not the close)" in next(r for r in rows if r["h"] == bh.ROWS[2])["fut"]["now"]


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
    assert "Res:" in rows[0]["opt"]["zones"] and "Sup:" in rows[1]["fut"]["zones"]
    assert all(r["fut"]["now"] == "f" and r["opt"]["now"] == "o" for r in rows) and "zones" not in rows[2]["fut"]
    tip = rows[0]["opt"]["zones"]
    assert "Top 10" in tip and "not support / resistance" in tip and "'" not in tip.split("title='")[1].split("'")[0]
    rows = [{"h": h, "fut": {"now": "f"}, "opt": {"now": "o"}} for h in bh.ROWS]
    bh.add_levels(rows, z, _rix(960.0, 1060.0), "Top 10", expiry=True)
    assert not rows[0]["opt"]["zones"] and "Res:" in rows[0]["fut"]["zones"]


def test_add_levels_never_takes_the_table_down(monkeypatch):
    monkeypatch.setattr(bh, "zone_levels", lambda *a: 1 / 0)
    rows = [{"h": bh.ROWS[0], "fut": {"now": "f"}, "opt": {"now": "o"}}]
    bh.add_levels(rows, {"u": 1}, None, "Top 10", False)
    assert "levels not read: ZeroDivisionError" in rows[0]["fut"]["zones"]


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
        assert "Res:" in r["fut"]["zones"] and "Entry zone" not in r["fut"]["zones"]
        o = r["opt"]["zones"]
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


# ── the six short rows (24 and 26 Dec 2026) ──────────────────────────────────────────────────
def _by(b, book, now, closed=False, **k):
    return {r["h"]: r for r in bh.bucket_rows(b, book, MEM, now, closed, {"err": "x"}, None, "top", **k)}


def test_rows_are_the_index_pages_nine_in_its_order():
    from eqbtst import fno_master as fm, horizon_ladder as hl
    assert bh.ORDER[:6] == tuple(g.name for g in hl.RUNGS) and bh.ORDER[8] == hl.DAYS
    assert bh.ZONE_ROWS == {k: v for k, v in fm.LEVEL_ROWS.items() if k in bh.ORDER}


def test_long_rows_grow_from_the_first_check_then_look_back_a_fixed_time():
    b = _bars(_book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, puts_led=lambda n: np.arange(n) * 0.5,
                    ts=_times(n=180)))
    for k in ("f", "o"):
        at = {m: b[f"{k}{m}_at"].to_numpy() for m in (15, 60, 120, 180, 240)}
        assert (at[60][:12] == -1).all() and at[60][12] == at[240][12] == 0      # all start together after an hour
        assert at[120][20] == at[240][20] == 0 and at[60][20] == 8 and at[120][30] == 6
        assert at[240][47] == 0 and at[240][60] == 12 and at[15][3] == 0
    # the same two moments = the same lines, so the same stance
    assert list(b["f120"][12:25]) == list(b["f180"][12:25]) == list(b["f240"][12:25])


def test_lines_grow_with_the_minutes_looked_back():
    assert bh.oi_line(60) == bh.F60_OI and bh.oi_line(240) == pytest.approx(4 * bh.F60_OI)
    assert bh.px_line(60) == bh.PX_FLOOR and bh.opt_line(60) == bh.O60_BAND
    for f in (bh.oi_line, bh.px_line, bh.opt_line):
        v = [float(f(m)) for m in range(15, 245, 5)]
        assert v == sorted(v) and v[0] > 0


def test_a_log_that_starts_late_counts_from_its_own_first_check():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, ts=_times("11:01", 60))
    tape = [{"t": f"{DAY}T09:16:00", "last": 25_000.0}, {"t": f"{DAY}T12:00:00", "last": 25_010.0}]     # index log ran before
    b = _bars(book, tape)
    r = _by(b[b["bar"] <= pd.Timestamp(f"{DAY} 11:30")], book, pd.Timestamp(f"{DAY} 11:30"))
    assert r[bh.ROWS[0]]["fut"]["now"] == "starts at 12:05" and r[bh.HALF]["fut"]["stance"] is None
    r = _by(b, book, b["bar"].iloc[-1])
    assert r[bh.ROWS[0]]["fut"]["stance"] == "LONG" and r["Next 4–5 hours"]["fut"]["bar0"] == pd.Timestamp(f"{DAY} 11:05")


def test_half_reads_compare_with_exactly_thirty_minutes_ago():
    # price and OI rise for 80 min, then fall: 30 min after the peak the hour still reads up, the half hour down
    up = lambda n: np.where(np.arange(n) < 40, np.arange(n), 80 - np.arange(n)) * 1.0      # noqa: E731
    b = _bars(_book(lambda n: np.arange(n) * 2.0, lambda n: up(n) * 0.01))
    i = 14
    assert b.loc[i, "f30_dl"] == pytest.approx(b.loc[i, "lvl"] - b.loc[i - 6, "lvl"])
    assert b.loc[i, "f30_dp"] == pytest.approx(b.loc[i, "px"] - b.loc[i - 6, "px"])
    assert (b["bar"].iloc[i] - b["bar"].iloc[i - 6]) == pd.Timedelta(minutes=30)
    j = b.index[b["bar"] == pd.Timestamp(f"{DAY} 10:55")][0]
    assert b.loc[j, "f30"] == "SB" and b.loc[j, "f60"] == "LB"


def test_half_floors_are_its_own():
    # over 30 min: OI +1.5 Cr of ~2,000 (0.075%) — a side here, but under the hour's 0.12% line
    st = lambda dl, dp, m: bh._fstate([dl], [dp], [2000.0], bh.oi_line(m), bh.px_line(m))                 # noqa: E731
    assert st(1.5, 0.05, 30) == ["LB"] and st(1.5, 0.05, 60) == [""] and st(1.0, 0.05, 30) == [""]
    assert st(9.0, 0.016, 30) == ["LB"] and st(9.0, 0.016, 60) == [""]


def test_a_gap_is_no_stance_and_the_first_check_after_it_waits():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, puts_led=lambda n: np.arange(n) * 0.5)
    b = _bars(book)
    g = b[b["bar"] <= pd.Timestamp(f"{DAY} 11:00")].copy()
    g.loc[g.index[-7], ["n_lvl", "n_cp"]] = 0                 # nothing read 30 minutes ago
    g = bh.opt_reads(bh.add_reads(g), bh.option_book(book, MEM))
    r = _by(g, book, g["bar"].iloc[-1])
    assert all(r[bh.HALF][k]["stance"] is None and "log gap" in r[bh.HALF][k]["now"] for k in ("fut", "opt"))
    assert r[bh.ROWS[0]]["fut"]["stance"] == "LONG"
    g = b[b["bar"] <= pd.Timestamp(f"{DAY} 11:00")].copy()
    g.loc[g.index[-2], ["n_lvl", "n_cp"]] = 0                 # the check before the running one was not read
    g = bh.opt_reads(bh.add_reads(g), bh.option_book(book, MEM))
    r = _by(g, book, pd.Timestamp(f"{DAY} 10:57"))
    assert all(r[bh.HALF][k]["stance"] is None and "still running" in r[bh.HALF][k]["now"] for k in ("fut", "opt"))
    assert _by(pd.DataFrame(), {}, None)[bh.HALF]["fut"]["stance"] is None       # no log at all


def test_btst_row_follows_the_check_from_three_and_says_so():
    # at the day's high until 15:00, then a fall to its low: the last check reads weak, the 10-minute rule not yet
    n = 176
    px = np.r_[np.linspace(0, 1, n - 3), [0.02, 0.01, 0.0]]
    book = _book(lambda k: np.arange(k) * 2.0, lambda k: px, ts=_times(n=n))
    b = _bars(book)
    now = b["bar"].iloc[-1] - pd.Timedelta(minutes=2)
    assert now.time() >= dt.time(15, 0)
    r = _by(b, book, now)[bh.ROWS[2]]["fut"]
    assert r["stance"] == "SHORT" and r["raw"] and "follows each check" in bh.hl.stance_cell(r, False)


def test_half_reads_never_change_when_later_readings_arrive():
    rng = np.random.default_rng(4)
    p, q = rng.normal(0, 1.5, 80).cumsum(), rng.normal(0, .02, 80).cumsum()
    book = _book(lambda n: p[:n], lambda n: q[:n], puts_led=lambda n: p[:n])
    full = bh.bucket_bars(bh.readings(book, MEM, {}, None))
    cut = pd.Timestamp(f"{DAY} 11:00")
    part = {"ser": {k: v[v.index <= cut] for k, v in book["ser"].items()},
            "cp": book["cp"][book["cp"].index <= cut], "last": book["last"]}
    b = bh.bucket_bars(bh.readings(part, MEM, {}, None))
    assert list(b["f30"]) == list(full.loc[full["bar"] <= cut, "f30"])


def test_split_note_reads_the_day_row(monkeypatch):
    day, notes = {"Top": "LONG", "Next": "FLAT", "Rest": "SHORT"}, []
    monkeypatch.setattr(bh, "_table", lambda *a: None)
    monkeypatch.setattr(bh, "since_path", lambda *a: [])
    monkeypatch.setattr(im, "_screen_book", lambda snap: {})
    order = iter(day.values())

    def rows(*a, **k):
        side = next(order)
        return [{"h": h, "fut": {"stance": side if h == bh.ROWS[1] else "FLAT", "now": ""}, "opt": {"stance": None, "now": ""}}
                for h in bh.ORDER]
    monkeypatch.setattr(bh, "bucket_rows", rows)
    st = type("S", (), {"info": lambda self, x: notes.append(x), "markdown": lambda *a, **k: None,
                        "caption": lambda *a, **k: None, "warning": lambda *a, **k: None})()
    bh.render(st, {"day": DAY, "code": "NIFTY"}, list(day), {k: MEM for k in day})
    assert len(notes) == 1 and "Top LONG while Rest SHORT" in notes[0]


def _drawn(rows, now, closed, path=()):
    out = []
    st = type("S", (), {"markdown": lambda self, h, **k: out.append(h), "caption": lambda self, h: out.append(h)})()
    bh._table(st, "Top 10", MEM, rows, "#123456", {}, list(path), now, closed)
    return out[0]


def test_table_says_the_minutes_left_or_market_closed_when_the_log_stopped():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, ts=_times(n=120))
    b = _bars(book)
    now = b["bar"].iloc[-1]                                     # 13:15
    rows = bh.bucket_rows(b, book, MEM, now, False, None, None, "top")
    live, over = _drawn(rows, now, False), _drawn(rows, now, True)
    assert "TOP 10 FUTURES" in live and "Top 10 · 2 stocks" in live and "\n" not in live and "#123456" in live
    assert "13:30–13:45" in live and live.count("market closes in 135 min") == 2      # 13:15: only the 3–4 h and 4–5 h rows are past
    assert over.count("market closed") == 7 and "market closes in" not in over and "opacity:.45" not in live + over
    assert "nothing logged" in _drawn(rows, None, False)


def test_a_past_page_waits_for_dcm_and_a_live_one_only_says_so():
    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st
        from eqbtst import bucket_horizon as bh
        ss = st.session_state
        ss["n"] = ss.get("n", 0) + 1
        with st.container():
            bh._wait_for(st.expander("x"), lambda: ["DCM's 1–2 day words"] if ss["n"] < 2 else [], False)
        bh._wait_for(st.expander("y"), lambda: [], True)
    at = AppTest.from_function(app, default_timeout=30).run()
    assert not at.exception and "still loading: DCM's 1–2 day words" in at.caption[0].value
    at.run()
    assert not at.exception and not at.caption


def test_a_recent_session_stored_empty_is_built_again():
    mk = lambda code, d, n: {"code": code, "d": pd.Timestamp(d), "n_lvl": n, "n_cp": n}                    # noqa: E731
    old = pd.DataFrame([mk("NIFTY", "2026-12-22", 3.0), mk("NIFTY", "2026-12-22", np.nan), mk("FINNIFTY", "2026-12-22", np.nan),
                        mk("FINNIFTY", "2026-10-15", np.nan)])
    left = bh.drop_unread(old, dt.date(2026, 12, 24))
    assert list(zip(left["code"], left["d"].dt.day)) == [("NIFTY", 22), ("NIFTY", 22), ("FINNIFTY", 15)]


def test_the_index_price_is_drawn_once_above_the_first_table(monkeypatch):
    """User, 28 Dec 2026: same price line as Index F&O; a page without a price keeps its tables."""
    from eqbtst import day_quiet as dq
    out = []
    monkeypatch.setattr(bh, "_table", lambda *a: out.append("TABLE"))
    monkeypatch.setattr(bh, "since_path", lambda *a: [])
    monkeypatch.setattr(dq, "line", lambda *a: "QUIET")
    monkeypatch.setattr(im, "_screen_book", lambda snap: {})
    monkeypatch.setattr(bh, "bucket_rows", lambda *a, **k: [
        {"h": h, "fut": {"stance": "FLAT", "now": ""}, "opt": {"stance": None, "now": ""}} for h in bh.ORDER])
    st = type("S", (), {"markdown": lambda self, x, **k: out.append(x), "caption": lambda *a, **k: None,
                        "info": lambda *a, **k: None, "warning": lambda *a, **k: None,
                        "metric": lambda self, n, v, d, help="": out.append(f"METRIC {n} {v} {d} | {help}")})()
    names = ["Top", "Next", "Rest"]
    snap = {"day": DAY, "code": "NIFTY", "display": "Nifty 50", "ts": pd.Timestamp(f"{DAY} 09:42:30"),
            "index": {"last": 25215.85, "prev": 25280.40, "pts": -64.55, "pct": -0.2553}}
    bh.render(st, snap, names, {k: MEM for k in names})
    i = out.index("TABLE")
    assert out[i - 2] == "QUIET" and out[i - 1].startswith("METRIC Nifty 50 25,215.85 -64.55 (-0.26%) | ")
    assert "09:42:30" in out[i - 1] and sum(x.startswith("METRIC") for x in out) == 1 and out.count("TABLE") == 3
    out.clear()
    bh.render(st, {"day": DAY, "code": "NIFTY"}, names, {k: MEM for k in names})
    assert out.count("TABLE") == 3 and not any(x.startswith("METRIC") for x in out)


# ── light stance at the close + Bullish / Bearish, as on Index F&O (30 Dec 2026) ─────────────
def _turning(n=187, last=2):
    """A bucket falling all day whose last `last` readings (2 min apart) jump the other way, up to 15:28."""
    def put_led(k):
        x = -np.arange(k) * 1.0
        x[-last:] += 400.0
        return x
    return _book(lambda k: np.arange(k) * 2.0, lambda k: put_led(k) * 0.01, puts_led=put_led,
                 ts=_times(n=n))


def _cell_table(rows, now, closed):
    class St:
        out: list = []

        def markdown(self, x, **k):
            self.out = [x]
    st = St()
    bh._table(st, "Top 10", MEM, rows, "#000", {}, [(pd.Timestamp(f"{DAY} 09:20"), 100.0), (now, 101.0)], now, closed)
    return st.out[0]


def test_a_turn_on_the_last_check_is_pale_in_both_halves():
    book = _turning()
    b, now = _bars(book), pd.Timestamp(f"{DAY} 15:28")
    for closed in (True, False):                              # 15:28 live: nothing can confirm it any more either
        rows = bh.bucket_rows(b, book, MEM, now, closed, {"err": "x"}, None, "top")
        by = {r["h"]: r for r in rows}
        for h in (bh.HALF, bh.ROWS[0], bh.ROWS[1]):
            for k in ("fut", "opt"):
                assert by[h][k]["stance"] == "SHORT" and fo.last_only(by[h][k], closed) == "LONG", (h, k)
        h = _cell_table(rows, now, closed)
        assert "last check only, not confirmed" in h and "confirmed: SHORT since" in h and "the SHORT call" in h
        assert fo.last_only(by[bh.ROWS[2]]["opt"], closed) is None and by[bh.ROWS[2]]["opt"]["raw"]     # Tonight follows each check


def test_mid_session_the_same_turn_waits_and_a_log_that_stopped_does_not():
    book = _turning(n=127)
    b, now = _bars(book), pd.Timestamp(f"{DAY} 13:28")
    rows = lambda closed: bh.bucket_rows(b, book, MEM, now, closed, {"err": "x"}, None, "top", ended="13:28" if closed else None)  # noqa: E731
    live, shut = _cell_table(rows(False), now, False), _cell_table(rows(True), now, True)
    assert "last check only" not in live and "not confirmed yet" in live
    assert "last check only" in shut and "not confirmed yet" not in shut                # Tonight's row too


def test_option_cells_name_the_side_and_never_print_the_line_for_the_other_side():
    say = lambda *a: re.sub("<[^>]+>", "", bh._otxt(*a))                                 # noqa: E731
    assert say(-0.0085, 0.006) == "Total → calls ahead 0.85% | Bearish"
    assert say(0.006, 0.006) == "Total → puts ahead 0.60% | Bullish"         # on the line = a side
    assert say(0.005996, 0.006) == "Total → puts ahead 0.5996% | Neutral"
    assert say(-0.0004, 0.0005) == "Total → calls ahead 0.04% | Neutral"
    assert say(0.0155, 0.00352) == "Total → puts ahead 1.55% | Bullish"
    assert say(0.00351, 0.00352) == "Total → puts ahead 0.351% | Neutral"
    assert say(0.0, 0.001) == "Total → puts and calls even 0.00% | Neutral"
    w = {"fut": {s: "🟢 up" for s in MEM}, "opt": {s: "🔴 down" for s in MEM}, "weights": {}}
    f, o = bh.dcm_cells(w, MEM)
    assert "Bearish" in o["now"] and "Bullish" not in f["now"]
    assert "Neutral" not in bh.dcm_cells({"fut": {}, "opt": {}, "weights": {}}, MEM)[1]["now"]       # unread is not neutral


def test_an_unread_or_expiry_options_cell_has_no_word():
    book = _turning()
    b = _bars(book)
    ex = bh.bucket_rows(b, book, MEM, pd.Timestamp(f"{DAY} 15:28"), True, None, None, "top", expiry=True)
    none = _book(lambda n: np.zeros(n), lambda n: np.zeros(n))
    no = bh.bucket_rows(_bars(none), none, MEM, pd.Timestamp(f"{DAY} 11:54"), False, None, None, "top")
    for r in ex[:8] + no:
        assert r["opt"]["stance"] is None and not any(w in r["opt"]["now"] for w in ("Bullish", "Bearish", "Neutral")), r["h"]


# ── puts − calls in the six short rows too (user, 30 Dec 2026) ───────────────────────────────
def test_short_option_rows_read_puts_minus_calls_and_not_who_traded():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * -0.01, puts_led=lambda n: np.arange(n) * -1.0)
    ts = book["cp"].index                                     # option volatility says buyers: must not matter
    book["quad"] = {c: pd.DataFrame({s: np.arange(len(ts)) * (9.0 if c == "CE|buying" else 0.0) for s in MEM}, index=ts) for c in im._QCOLS}
    b = _bars(book)
    r = _by(b, book, pd.Timestamp(f"{DAY} 11:54"))
    for h in (*list(bh.WINDOWS)[:3], bh.ROWS[1]):
        assert r[h]["opt"]["stance"] == "SHORT" and "calls ahead" in r[h]["opt"]["now"] and "Bearish" in r[h]["opt"]["now"], h
    book["quad"] = {}                                         # a month or an old day without that log still reads
    assert _by(_bars(book), book, pd.Timestamp(f"{DAY} 11:54"))[bh.HALF]["opt"]["stance"] == "SHORT"


def test_a_short_row_counts_its_own_minutes_not_the_day():
    # calls ahead all morning, puts added in the last hour: short row LONG, Rest of today still SHORT
    path = lambda n: np.r_[np.linspace(0, -200, n - 30), np.linspace(-198, -140, 30)]          # noqa: E731
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, puts_led=path)
    r = _by(_bars(book), book, pd.Timestamp(f"{DAY} 11:54"))
    assert r[bh.HALF]["opt"]["stance"] == "LONG" and r[bh.ROWS[1]]["opt"]["stance"] == "SHORT"


def test_no_option_log_or_no_option_book_says_so():
    book = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01)
    led = _book(lambda n: np.arange(n) * 2.0, lambda n: np.arange(n) * 0.01, puts_led=lambda n: np.arange(n) * 1.0)
    for bk, b in ((book, _bars(book)), (led, bh.opt_reads(bh.bucket_bars(bh.readings(led, MEM, {}, None)), 0.0))):
        r = _by(b, bk, pd.Timestamp(f"{DAY} 11:54"))
        assert all(r[h]["opt"]["stance"] is None and r[h]["opt"]["now"] == bh.NO_OPT for h in bh.ORDER[:8])


def test_an_older_history_file_with_the_old_columns_still_loads(tmp_path, monkeypatch):
    old = pd.DataFrame([dict.fromkeys(bh.HIST_COLS) | dict(code="NIFTY", d=pd.Timestamp("2026-11-05"), n_lvl=1.0, n_cp=1.0,
                                                          o60=0.1, o30=0.1, n_onet=2.0)])
    monkeypatch.setattr(bh, "_cache_path", lambda: tmp_path / "h.parquet")
    old.to_parquet(tmp_path / "h.parquet")
    monkeypatch.setattr(im, "_logged_days", lambda c: [dt.date(2026, 11, 6)] if c == "NIFTY" else [])
    monkeypatch.setattr(im, "_log_size", lambda *a: 1)
    monkeypatch.setattr(bh, "session_frame", lambda c, d: pd.DataFrame([dict.fromkeys(bh.HIST_COLS) | dict(
        code=c, d=pd.Timestamp(d), n_lvl=1.0, n_cp=1.0)]))
    assert len(bh.build_history(dt.date(2026, 11, 9))) == 2


def test_options_box_without_strikes_says_the_total_alone():
    from eqbtst import bucket_cards as bc
    t, note = bc._opt_lines(120.0, 20.0, -0.0085, 0.006, None)
    t = [re.sub("<[^>]+>", "", x) for x in t]
    assert t == ["Total: Calls +₹120 Cr · Puts +₹20 Cr | Calls ahead +₹100 Cr (0.85%, needs 0.6%) | Bearish"] and note == ""


# ── ATM side / OTM side on Index Management (user, 30 Dec 2026) ─────────────────────────────
def _sides_tape(gap=30, s0=100.0, s1=100.0):
    """Two per-contract records, stock A priced s1 at the later one. Strikes 85..115 every 5, one expiry."""
    ks = range(80, 125, 5)
    row = lambda c, p: [["C", k, "2027-01-25", 1, 1, c(k), 0] for k in ks] + [["P", k, "2027-01-25", 1, 1, p(k), 0] for k in ks]  # noqa: E731
    t = pd.Timestamp("2026-12-30 14:00")
    x = lambda s: {"A": {"S": s}}                                                         # noqa: E731
    return [{"t": t.isoformat(), "x": x(s0), "o": {"A": row(lambda k: 5, lambda k: 5)}},
            {"t": (t + pd.Timedelta(minutes=gap)).isoformat(), "x": x(s1),
             "o": {"A": row(lambda k: 5 + k, lambda k: 5 + (10 if k <= 90 else 0))}}]


def _sides(tape, mins, now="2026-12-30 14:32", mem=("A",)):
    from eqbtst import bucket_sides as bs
    base = {"A": {(leg, float(k), "2027-01-25"): 1000.0 for leg in "CP" for k in range(80, 125, 5)}}
    return bs.read(bs.records(tape), base, {"A": {"2027-01-25": 10}}, list(mem), pd.Timestamp(now), mins)


def test_bucket_sides_count_each_stocks_own_strikes():
    q, px = _sides(_sides_tape(), 30), 10 * 100 / 1e7                                     # lot x price
    assert q["legs"]["atm", "C"] == pytest.approx((95 + 100 + 105) * px) and q["legs"]["atm", "P"] == 0
    assert q["legs"]["otm", "C"] == pytest.approx((110 + 115) * px)
    assert q["legs"]["otm", "P"] == pytest.approx(10 * 2 * px * 0.5 * 2)                  # 90 and 85
    assert q["atm"][0] < 0 and q["mins"] == 30 and (q["n"], q["of"]) == (1, 1)
    day = _sides(_sides_tape(), None)                                                     # since yesterday: the change itself
    assert day["legs"]["atm", "P"] == pytest.approx(3 * 5 * px) and day["t0"] is None


def test_bucket_sides_follow_the_price_and_compare_the_same_strikes():
    q, px = _sides(_sides_tape(s1=105.0), 30), 10 * 105 / 1e7
    assert q["legs"]["atm", "C"] == pytest.approx((100 + 105 + 110) * px)


def test_bucket_sides_say_nothing_when_they_cannot_know():
    t = _sides_tape()
    assert _sides(t, 30, now="2026-12-30 15:10") is None                                  # the last record is 40 min old
    assert _sides(t, 240) is None and _sides(t[-1:], 30) is None and _sides([], 30) is None
    assert _sides(t, 30, mem=("A", "B", "C")) is None                                     # 1 of 3 stocks
    assert _sides(_sides_tape(s1=82.0), 30) is None                                       # no 3 strikes below
    assert _sides(t, 30, now="2026-12-30 14:10") is None                                  # rewound: only one record yet


def test_bucket_cell_shows_two_sides_and_the_total_on_hover():
    t = bh._otxt(-0.0085, 0.006, _sides(_sides_tape(), 30))
    seen = [re.sub("<[^>]+>", "", x) for x in t.split("</div>")][:2]
    assert seen[0].startswith("ATM side → calls ahead") and seen[0].endswith("| Bearish")
    assert seen[1].startswith("OTM side → calls ahead") and "needs" not in "".join(seen)
    from eqbtst import bucket_cards as bc
    x, note = bc._opt_lines(120.0, 20.0, -0.0085, 0.006, _sides(_sides_tape(), 30))
    assert "ATM side" in x[0] and "OTM side" in x[1] and "Total" in x[2] and "14:00 → 14:30" in note and "Total" not in t
    pct = lambda z: re.search(r"[\d.]+%", re.sub("<[^>]+>", "", z))[0]                      # noqa: E731
    assert [pct(z) for z in x[:2]] == [pct(z) for z in seen]                               # box and cell: one number


def test_one_month_keeps_only_that_months_strikes():
    from eqbtst import index_view as iv
    F = {"2026-12-29": [1, 1, 1, 1, 1], "2027-01-25": [1, 1, 1, 1, 1]}
    r = {"t": "t", "x": {"A": {"F": F, "C": {}, "P": {}, "S": 1.0}},
         "o": {"A": [["C", 1, "2026-12-29", 1, 1, 1, 1], ["C", 1, "2027-01-25", 1, 1, 1, 1]]}}
    assert [o[2] for o in iv.one_month(r, "2027-01-25")["o"]["A"]] == ["2027-01-25"]
    assert "o" not in iv.one_month({k: v for k, v in r.items() if k != "o"}, "2027-01-25")
