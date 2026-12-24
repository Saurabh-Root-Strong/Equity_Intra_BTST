"""Index Management's ⏱ timer and Expiry pick (index_view.py), offline."""
import copy
import datetime as dt
import json

import pytest

from eqbtst import index_mgmt as im
from eqbtst import index_view as iv

DAY = dt.date(2026, 10, 29)
NEAR, NEXT, FAR = "2026-11-23", "2026-12-29", "2027-01-25"


def _quads(a, b):
    return {"CE": [[a, a / 10.0]] * 5, "PE": [[b, b / 10.0]] * 5}


def _reading(hhmm, k=1.0, far=True, by=True):
    """Two stocks; `k` scales the day's changes so every reading is different. B has no far future."""
    x = {}
    for s in "AB":
        F = {NEAR: [1000 + 100 * k, 100.0 * k, 5.0, 100 + k, 100.0], NEXT: [400 - 20 * k, -20.0 * k, 1.0, 101.0, 100.0]}
        if far and s == "A":
            F[FAR] = [30.0, 5.0, 1.0, 102.0, 100.0]
        x[s] = {"F": F, "C": {NEAR: [500.0, 50.0 * k, 9.0], NEXT: [100.0, 10.0, 2.0]},
                "P": {NEAR: [300.0, 30.0 * k, 7.0]}, "S": 100.0 + k}
    d = {s: [sum(v[i] for v in x[s][leg].values()) for leg in "FCP" for i in (0, 1)] for s in x}
    q = {"iv": _quads(10, 20), "premium": _quads(1, 2)}
    if by:
        q["iv_by_exp"] = {NEXT: _quads(3, 4)}
    return dict(t=f"{DAY}T{hhmm}:10", d=d, x=x, ns={s: f"{DAY}T{hhmm}:05" for s in x}, q={s: copy.deepcopy(q) for s in x})


# ── one contract month ───────────────────────────────────────────────────────────────────────
def test_the_months_add_up_to_all_months_together():
    r = _reading("10:00")
    months = [iv.one_month(r, e) for e in (NEAR, NEXT, FAR)]
    for i in range(6):
        assert sum(m["d"]["A"][i] for m in months) == pytest.approx(r["d"]["A"][i])
    assert set(months[2]["d"]) == {"A"}                      # B has no far future yet: left out, not zero
    assert months[0]["x"]["A"]["F"].keys() == {NEAR} and months[0]["x"]["A"]["S"] == r["x"]["A"]["S"]


def test_buyers_and_writers_of_the_front_month_are_the_total_minus_the_others():
    r = _reading("10:00")
    near, nxt = (iv.one_month(r, e)["q"]["A"]["iv"] for e in (NEAR, NEXT))
    assert near["CE"][0] == [7, 0.7] and nxt["CE"][0] == [3, 0.3]
    assert near["PE"][0] == [16, 1.6] and nxt["PE"][0] == [4, 0.4]
    assert iv.one_month(r, FAR)["q"]["A"]["iv"]["CE"][0] == [0, 0.0]   # logged, nothing traded there


def test_a_day_without_the_per_month_log_shows_no_buyers_and_writers_rather_than_all_months():
    r = _reading("10:00", by=False)
    assert all(iv.one_month(r, e)["q"] == {} for e in (NEAR, NEXT, FAR))


def test_picking_a_month_never_changes_the_log_itself():
    r = _reading("10:00")
    before = copy.deepcopy(r)
    for e in (NEAR, NEXT, FAR):
        iv.one_month(r, e)
    assert r == before


def test_yesterdays_total_is_that_months_and_the_lot_proof_keeps_every_month():
    k = dt.date.fromisoformat
    base = {"A": dict(fut=150.0, ce=60.0, pe=30.0, fut_by_exp={k(NEAR): 100.0, k(NEXT): 50.0},
                      ce_by_exp={k(NEAR): 60.0}, pe_by_exp={k(NEAR): 30.0})}
    m = iv.month_base(base, NEXT)["A"]
    assert (m["fut"], m["ce"], m["pe"]) == (50.0, 0.0, 0.0)
    assert m["fut_by_exp"] == base["A"]["fut_by_exp"] and base["A"]["fut"] == 150.0


def test_the_converted_log_follows_the_timer_a_growing_log_and_a_rewritten_one():
    iv._TAPES.clear()
    log = [_reading(h, k) for h, k in (("10:00", 1), ("10:05", 2), ("10:10", 3))]
    full = iv.month_tape("NIFTY", DAY, log, NEAR)
    assert iv.month_tape("NIFTY", DAY, log[:2], NEAR) == full[:2]
    assert len(iv.month_tape("NIFTY", DAY, log, NEAR)) == 3                  # the cut did not shorten it
    more = log + [_reading("10:15", 4)]
    assert iv.month_tape("NIFTY", DAY, more, NEAR) == [iv.one_month(r, NEAR) for r in more]
    other = [_reading(h, 9) for h in ("10:01", "10:06")]
    assert iv.month_tape("NIFTY", DAY, other, NEAR) == [iv.one_month(r, NEAR) for r in other]
    assert iv.month_tape("NIFTY", DAY, [], NEAR) == []


def test_expired_months_are_not_offered():
    r = _reading("10:00")
    assert iv.expiries(r, DAY) == [NEAR, NEXT, FAR]
    assert iv.expiries(r, dt.date(2026, 11, 23))[0] == NEAR  # on its last day it still trades
    assert iv.expiries(r, dt.date(2026, 11, 24))[0] == NEXT
    assert iv.expiries(None, DAY) == [] and iv.front_of({"x": {}}, DAY) is None


# ── capture: buyers and writers per month ────────────────────────────────────────────────────
def test_the_logged_split_by_month_adds_up_to_the_logged_total():
    """What capture writes from 28 Dec 2026: front (= total − the rest) + the other months = total, every
    quadrant, and each month alone gives what a log holding only that month's options would."""
    prev, now = dt.datetime(2026, 10, 28, 15, 30), dt.datetime(2026, 10, 29, 11, 0)
    opts = [(t, 1000.0 + st_, e, last, 30.0, chg, 50) for e, mul in ((NEAR, 1), (NEXT, 2)) for t, st_, last, chg in
            (("CE", 0, 34.0, 100 * mul), ("CE", 20, 22.0, -60 * mul), ("PE", 0, 25.0, 80 * mul), ("PE", -20, 41.0, -30 * mul),
             ("PE", -40, 0.05, 10 * mul))]                    # the last one cannot be priced: 'unread'
    F = {e: [5000.0, 10.0, 1.0, 1005.0, 1000.0] for e in (NEAR, NEXT)}
    base = {"fut_by_exp": {dt.date.fromisoformat(e): 4990.0 * 250 for e in F}, "fut": 2 * 4990.0 * 250}

    def flow(rows):
        return im.stock_option_flow({"by_exp": {"F": F}, "opts": rows}, base, "A", now, prev, remember=False)
    q = flow(opts)
    assert q is not None and set(q["iv_by_exp"]) == {NEXT}
    assert sum(abs(v[1]) for leg in ("CE", "PE") for v in q["iv"][leg]) > 0
    for e in (NEAR, NEXT):
        alone = flow([o for o in opts if o[2] == e])["iv"]
        got = iv._month_quads(q, F, e)["iv"]
        for leg in ("CE", "PE"):
            for x, y in zip(got[leg], alone[leg]):
                assert x == pytest.approx(y, abs=0.011)
    # the two older reads are untouched by the split
    assert set(q) == {"iv", "premium", "iv_by_exp"}


# ── the page's snapshot ──────────────────────────────────────────────────────────────────────
@pytest.fixture
def logs(monkeypatch, tmp_path):
    for name, v in (("DATA_DIR", tmp_path), ("_REPLAY_CACHE", {}), ("_COV_CACHE", {}), ("_RAW_LOGS", {})):
        monkeypatch.setattr(im, name, v)
    monkeypatch.setattr(iv, "_TAPES", {})
    monkeypatch.setattr(im, "_dcm", lambda: None)
    monkeypatch.setattr(im, "_archive_oi_base", lambda s, d: {})
    monkeypatch.setattr(im, "_archive_corp", lambda s, d: {})
    monkeypatch.setattr(im, "_archive_norms", lambda s, before=None: {})
    times = ("09:16", "10:00", "11:00", "14:00", "15:29")
    tape = [dict(t=f"{DAY}T{h}:00", ns=f"{DAY}T{h}:00", last=20000.0 + 10 * i, prev=20000.0, hi=20050.0, lo=19990.0,
                 p={"A": 0.5 * i, "B": -0.5 * i}, v={"A": 100.0 * i, "B": 50.0 * i}) for i, h in enumerate(times)]
    oi = [_reading(h, i) for i, h in enumerate(times) if i]
    _put(tmp_path, tape, oi)
    (tmp_path / f"weights_NIFTY_{DAY:%Y%m%d}.json").write_text(
        json.dumps({"day": DAY.isoformat(), "w": {"A": 60.0, "B": 40.0}}), encoding="utf-8")
    (tmp_path / f"meta_NIFTY_{DAY:%Y%m%d}.json").write_text(json.dumps(dict(
        day=DAY.isoformat(), prev={"A": 100.0, "B": 50.0}, ban=[], corp={}, weights_day=DAY.isoformat(),
        weights={"A": 60.0, "B": 40.0})), encoding="utf-8")
    return tmp_path, tape, oi


def _put(path, tape, oi):
    for kind, rows in (("tape", tape), ("oi", oi)):
        (path / f"{kind}_NIFTY_{DAY:%Y%m%d}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                                                             encoding="utf-8")


def _same(a, b):
    assert a["index"] == b["index"] and a["as_of"] == b["as_of"]
    assert a["stocks"].equals(b["stocks"]) and a["oi_tape"] == b["oi_tape"] and a["tape"] == b["tape"]


@pytest.mark.parametrize("expiry", [None, NEAR, NEXT])
def test_the_page_at_eleven_is_the_page_of_a_log_that_ended_at_eleven(logs, monkeypatch, expiry):
    """No look-ahead: the later readings make no difference to anything on the rewound page."""
    path, tape, oi = logs
    a = im.session_snapshot("NIFTY", DAY, "11:00", expiry)
    assert a["as_of"].hour == 11 and len(a["tape"]) == 3 and len(a["oi_tape"]) == 2
    _put(path, tape[:3], oi[:2])
    for c in (im._REPLAY_CACHE, im._RAW_LOGS, iv._TAPES):
        c.clear()
    _same(a, im.session_snapshot("NIFTY", DAY, None, expiry))


def test_the_last_stamp_is_the_full_day_and_the_views_do_not_share_a_cache(logs):
    full = im.session_snapshot("NIFTY", DAY)
    _same(full, im.session_snapshot("NIFTY", DAY, "15:29"))
    assert full["rewound"] is None and full["view_now"] is None
    early = im.session_snapshot("NIFTY", DAY, "10:00")
    assert early["view_now"] == dt.datetime(2026, 10, 29, 10, 0)
    assert im.session_snapshot("NIFTY", DAY, "10:00", NEXT)["stocks"]["fut_oi_pct"].tolist() \
        != early["stocks"]["fut_oi_pct"].tolist()
    _same(full, im.session_snapshot("NIFTY", DAY))


def test_before_the_first_reading_there_is_nothing_to_show(logs):
    assert im.session_snapshot("NIFTY", DAY, "09:15") is None
    a = im.session_snapshot("NIFTY", DAY, "09:20")           # prices yes, open interest not yet
    assert a is not None and a["oi_tape"] == [] and a["deriv_ts"] is None


def test_a_repaired_log_of_the_same_size_is_read_again(logs):
    path, tape, oi = logs
    assert im._day_logs("NIFTY", DAY)[0][-1]["last"] == 20040.0
    tape[-1]["last"] = 20041.0
    import os
    _put(path, tape, oi)
    f = path / f"tape_NIFTY_{DAY:%Y%m%d}.jsonl"
    os.utime(f, ns=(1, 1))
    assert im._day_logs("NIFTY", DAY)[0][-1]["last"] == 20041.0


def test_one_month_has_no_all_months_option_word(logs):
    s = im.session_snapshot("NIFTY", DAY, None, NEXT)
    assert s["expiry"] == NEXT and all(b["opt_read"] is None for b in s["buckets"])
    assert len(s["raw_last"]["x"]["A"]["F"]) == 3            # the whole reading, for the roll-week note


def test_the_running_block_of_a_rewound_page_is_the_one_the_timer_sits_in(logs):
    import pandas as pd
    s = im.session_snapshot("NIFTY", DAY, "11:00")
    end = pd.Series([pd.Timestamp("2026-10-29 11:00:10")])
    assert im._running_end(s, end, 60) is not None
    assert im._running_end(im.session_snapshot("NIFTY", DAY), end, 60) is None


# ── the two controls ─────────────────────────────────────────────────────────────────────────
class _St:
    def __init__(self, press=None, **state):
        self.session_state, self.press, self.said = dict(state), press, []

    def selectbox(self, label, opts, key=None, format_func=str, help=None):
        self.session_state.setdefault(key, opts[0])
        self.labels = [format_func(o) for o in opts]
        assert self.session_state[key] in opts
        return self.session_state[key]

    def select_slider(self, label, opts, key=None, help=None):
        assert self.session_state[key] in opts
        return self.session_state[key]

    def columns(self, spec):
        return [self] * len(spec)

    def button(self, label, key=None, help=None):
        return key == self.press

    def caption(self, t):
        self.said.append(t)


TAPE = [{"t": f"{DAY}T{h}:07"} for h in ("09:16", "11:00", "14:12")]


def _go(st, tape=TAPE, oi=None, day=DAY):
    return iv.controls(st, day, tape, [_reading("14:10")] if oi is None else oi, lambda e: (e - DAY).days)


def test_the_page_opens_on_latest_and_all_months():
    st = _St()
    assert _go(st) == (None, None)
    assert "All months" in st.labels[0] and "near month" in st.labels[1] and "far month" in st.labels[3]


def test_a_month_that_is_not_in_the_session_on_screen_falls_back_to_all_months():
    st = _St(im_expiry="2026-09-28", im_asof="11:00")
    assert _go(st) == ("11:00", None) and st.session_state["im_expiry"] == iv.ALL
    assert _go(_St(im_expiry=NEXT)) == (None, NEXT)


def test_the_timer_past_the_last_reading_is_the_latest_picture_and_says_so():
    st = _St(im_asof="15:00")
    assert _go(st) == (None, None) and "at or past the last reading (14:12)" in st.said[0]
    assert _go(_St(im_asof="nonsense")) == (None, None)


def test_the_arrows_step_five_minutes_and_come_back_to_latest():
    assert _go(_St("im_asof_back", im_asof="latest")) == ("14:10", None)
    assert _go(_St("im_asof_back", im_asof="11:00")) == ("10:55", None)
    st = _St("im_asof_fwd", im_asof="14:10")
    assert _go(st) == (None, None) and st.session_state["im_asof"] == "latest"


def test_a_session_with_no_log_draws_no_timer():
    assert _go(_St(im_asof="11:00"), tape=[], oi=[]) == (None, None)
    assert _go(_St(), tape=[], oi=[], day=None) == (None, None)


def test_the_note_warns_in_roll_week_and_names_what_is_not_split():
    left = {dt.date.fromisoformat(NEAR): 3, dt.date.fromisoformat(NEXT): 27}.get
    near, nxt = (iv.month_note(e, DAY, NEAR, 0.6, left, True) for e in (NEAR, NEXT))
    assert "Roll week" in near and "being closed" in near and "arrive here" in nxt
    assert "not logged per month" not in near
    assert "not logged per month before 28 Dec 2026" in iv.month_note(NEAR, DAY, NEAR, None, left, False)
    assert "Roll week" not in iv.month_note(NEAR, DAY, NEAR, 0.9, lambda e: 15, True)
