"""Options outlook by horizon (eqbtst/opt_outlook.py)."""
import datetime as dt

import numpy as np
import pandas as pd

from eqbtst import index_fno as f
from eqbtst import opt_outlook as oo

DAY = dt.date(2026, 12, 18)
KS = [25000.0 + 50 * i for i in range(21)]          # 25000 … 26000


def _rows(n=300, day=DAY, u0=25500.0, drift=0.0, call_add=0.0, put_add=0.0, iv_drift=0.0, e="2026-12-22",
          start="09:15", zone="atm"):
    """Synthetic chain log, one reading a minute. call_add / put_add = contracts added a minute
    at the zone's strikes; iv_drift = vol points a minute (both sides)."""
    t0 = pd.Timestamp(f"{day} {start}")
    out = []
    for i in range(n):
        u = u0 + drift * i
        a = round(u / 50) * 50
        ks, vs = [], []
        for K in KS:
            dist = round((K - a) / 50)
            inz = abs(dist) <= 1 if zone == "atm" else (2 <= dist <= 6 or -6 <= dist <= -2)
            coi = 10000 + (call_add * i if inz else 0)
            poi = 10000 + (put_add * i if inz else 0)
            civ = piv = 12.0 + iv_drift * i
            ce = [max(1.0, u - K) + 50, 0.0, coi, coi - 10000, 100 * i, civ, None, None]
            pe = [max(1.0, K - u) + 50, 0.0, poi, poi - 10000, 100 * i, piv, None, None]
            ks.append([K, *ce, *pe])
            vs.append([K, civ, piv])
        out.append({"t": (t0 + pd.Timedelta(minutes=i)).isoformat(), "u": u, "a": a, "e": e, "k": ks, "v": vs,
                    "o": u0})
    return out


def _feats(rows, day=DAY, dte=4, cal=None):
    b = oo.session_feats(rows, day)
    return oo.label(b.assign(dte=dte), cal) if len(b) else b


def test_who_reads_oi_against_iv_not_premium():
    got = oo.who([500, 500, -500, -500, 500, -500, 5], [0.3, -0.3, 0.3, -0.3, 0.0, 0.05, 0.3],
                 [10000] * 7)
    assert list(got) == ["LB", "SB", "SC", "LU", "Q+", "Q-", None]      # tiny OI move = no read
    assert list(oo.who([500], [np.nan], [10000])) == [None]            # no IV = no read, not 'quiet'
    assert list(oo.who([500, 500], [0.3, 0.3], [10000] * 2, [0.2, 0.4])) == ["LB", "Q+"]   # per-row line


def test_expiry_rule_weekly_first_next_on_expiry_day():
    near, nxt = "2026-12-22", "2026-12-29"
    assert oo.pick_expiry({near: 300, nxt: 90}, dt.date(2026, 12, 18))[:2] == (near, nxt)
    p, o, note = oo.pick_expiry({near: 300, nxt: 90}, dt.date(2026, 12, 21))
    assert (p, o) == (near, nxt) and "day before expiry" in note
    p, o, note = oo.pick_expiry({near: 300, nxt: 90}, dt.date(2026, 12, 22))
    assert (p, o) == (nxt, near) and "NEXT expiry" in note
    assert oo.pick_expiry({near: 30, nxt: 6}, dt.date(2026, 12, 22))[0] == nxt   # ~09:30 already
    p, o, note = oo.pick_expiry({near: 300, nxt: 3}, dt.date(2026, 12, 22))
    assert p == near and note.startswith("⚠")
    assert oo.pick_expiry({"2026-12-15": 300}, DAY)[0] is None          # only expired contracts


def test_call_writers_at_the_money_push_down():
    b = _feats(_rows(150, call_add=40, iv_drift=-0.01), DAY)
    r = b.iloc[-1]
    assert r["atm_c_s60"] == "SB" and r["atm_c_sd"] == "SB"
    assert r["flow60"] < -oo.NET_BAND and r["pcrd"] < -oo.PCR_BAND
    assert r["pcr60"] < -oo.NET_BAND


def _fall(call_add=0.0, **kw):
    """Index and option prices as they move on a fall: calls get cheaper, puts dearer, IV up on both sides."""
    rows = _rows(150, drift=-0.6, iv_drift=0.02, **kw)
    for i, r in enumerate(rows):
        for k in r["k"]:
            k[1], k[9] = 200 - 0.5 * i, 200 + 0.5 * i                  # last trade: call, put
            k[2], k[10] = -0.5 * i, 0.5 * i                            # change since yesterday's close
            if abs(k[0] - 25_450) <= 300:                              # the same strikes all along, as in a real chain
                k[3], k[4] = 10000 + call_add * i, call_add * i
    return rows


def test_calls_added_on_a_fall_are_short_whatever_iv_does():
    """User, 30 Dec 2026: 'futures short, market goes down, but the options show long or flat'."""
    rows = _fall(call_add=60)
    r = _feats(rows).iloc[-1]
    assert r["flow60"] > 0 > r["pcr60"]                                # the old rule read buyers = up
    L = oo.live_read("NIFTY", DAY, {"2026-12-22": rows})
    row = oo.outlook("NIFTY", DAY, {"hist": None, "cal": None}, L)[0]
    assert row["stance"] == "SHORT" and "calls added more" in row["now"] and "short build-up" in row["now"]
    from eqbtst import horizon_ladder as hl
    for g in hl.RUNGS[:3]:
        b = hl.opt_bars("NIFTY", rows, "2026-12-22", DAY, None)[g.w]
        total = hl.opt_sheet(b, False, g.w).split("<b>Total</b>")[1].split("Earlier checks")[0]
        assert hl.opt_read(b, g)["stance"] == "SHORT" and "Calls ahead" in total and "Bearish" in total, g.name


def test_the_four_words_from_oi_and_the_options_own_price():
    def r(d, n):
        return {"atm_c_d60": d, "atm_c_oi": 10000.0, "atm_c_n60": n, "atm_c_b60": 100.0}
    got = [oo.four(r(d, n), [("atm", "c")]) for d, n in ((500, 5), (500, -5), (-500, 5), (-500, -5), (500, .5), (-500, 0), (50, 5))]
    assert got == ["LB", "SB", "SC", "LU", "Q+", "Q-", None]
    assert oo.four({**r(500, 5), "atm_c_b60": 0.0}, [("atm", "c")]) is None      # no price then = no word
    assert oo.four({}, [("atm", "c")]) is None and oo.four(r(np.nan, 5), [("atm", "c")]) is None
    x = _feats(_fall(put_add=60)).iloc[-1]
    assert oo.four(x, [("atm", "p"), ("op", "p")]) == "LB" and oo.four(x, [("atm", "p")], "d") == "LB"
    assert x["pcr60"] > 0           # the word sets no side


def test_one_side_unread_is_no_side_not_a_big_one():
    rows = _rows(150, call_add=40, put_add=40)
    for r in rows:
        for k in r["k"]:
            k[11] = None                                               # no put OI at all
    assert np.isnan(_feats(rows).iloc[-1]["pcr60"])


def test_put_writers_help_up_and_quiet_when_iv_is_flat():
    b = _feats(_rows(150, put_add=40, iv_drift=-0.01), DAY)
    assert b.iloc[-1]["flow60"] > oo.NET_BAND and b.iloc[-1]["pcrd"] > oo.PCR_BAND
    q = _feats(_rows(150, put_add=40), DAY).iloc[-1]
    assert q["atm_p_s60"] == "Q+" and abs(q["flow60"]) < 1e-9         # quiet adds carry no side


def test_otm_zones_use_strikes_two_to_six_away():
    r = _feats(_rows(150, call_add=40, put_add=40, iv_drift=0.01, zone="otm"), DAY).iloc[-1]
    assert r["atm_c_d60"] == 0 and r["oc_c_s60"] == "LB" and r["op_p_s60"] == "LB"


def test_features_never_use_a_later_reading():
    rows = _rows(240, drift=0.5, call_add=20, put_add=10, iv_drift=-0.005)
    a = _feats(rows[:150])
    b = _feats(rows)
    m = b[b["bar"].isin(a["bar"])].iloc[:-1]                           # a's last bar is still open
    for c in ("flow60", "pcrd", "atm_c_d60", "strad", "atm_iv", "m60", "rv60"):
        assert np.allclose(a[c].iloc[:-1].to_numpy(float), m[c].to_numpy(float), equal_nan=True), c
    assert b["n60"].iloc[-oo.W60:].isna().all()                        # outcomes not known yet


def test_day_iv_reference_is_the_first_three_bars_median():
    rows = _rows(120, put_add=40)
    for k in rows[0]["v"]:                                             # one silly opening print
        k[2] = 30.0
    r = _feats(rows, DAY).iloc[-1]
    assert r["atm_p_sd"] == "Q+"                                       # not 'writers' off a -18 pt 'move'


def test_blank_and_missing_fields_never_raise():
    rows = _rows(80)
    rows[10]["k"][5][3] = None                                         # a blank OI
    rows[11]["v"] = []                                                 # no model IV: NSE's is used
    rows[12]["k"] = rows[12]["k"][:4]                                  # a short chain
    assert len(oo.session_feats(rows, DAY))
    assert oo.session_feats([], DAY).empty and oo.session_feats(rows[:1], DAY).empty


def _hist(n_days=60, poison_from=DAY):
    parts = []
    for i, d in enumerate(pd.bdate_range("2026-09-01", periods=n_days)):
        writers = i % 2 == 0
        b = _feats(_rows(375, day=d.date(), call_add=40 if writers else 0,
                         put_add=0 if writers else 40, iv_drift=-0.01,
                         drift=-0.2 if writers else 0.2), d.date(), 2)
        b.insert(0, "code", "NIFTY")
        b.insert(1, "d", d)
        b["e"], b["dte"] = (d + pd.Timedelta(days=2)).date().isoformat(), 2
        b["gap"], b["nd"] = (-0.003 if writers else 0.003), d + pd.offsets.BDay(1)
        b["ue"] = b["u"].iloc[-1]
        if d >= pd.Timestamp(poison_from):
            b[["n120", "tc", "gap"]] *= -50
        parts.append(b)
    return pd.concat(parts, ignore_index=True)


def test_rows_read_only_earlier_sessions_and_intraday_is_never_an_edge():
    h = _hist(80)
    live = {"prim": "2026-12-22", "other": None, "note": "", "dte": 4,
            "b": _feats(_rows(300, call_add=40, iv_drift=-0.01), DAY), "bo": pd.DataFrame()}
    rows = {r["h"]: r for r in oo.outlook("NIFTY", DAY, {"hist": h}, live)}
    assert [r for r in rows] == list(oo.ROWS)
    one = rows["Next 1–2 hours"]
    assert one["kind"] in ("lean", "none", "few") and one["stance"] == "SHORT"
    assert rows["Rest of today"]["kind"] != "edge" and rows["Tonight → tomorrow's open (BTST)"]["kind"] != "edge"
    assert "−" not in rows["Rest of today"]["hist"][:3]
    exp = rows["To expiry (range)"]
    assert exp["verdict"].startswith("📏") and exp["stance"] is None and "±" in exp["now"]


def test_btst_before_15_is_only_if_it_closed_now():
    live = {"prim": "2026-12-22", "other": None, "note": "", "dte": 4,
            "b": _feats(_rows(150, call_add=40, iv_drift=-0.01), DAY), "bo": pd.DataFrame()}
    bt = oo.outlook("NIFTY", DAY, {"hist": _hist(80)}, live)[2]
    assert "if it closed now" in bt["now"]


def test_no_readings_and_no_history_say_so():
    rows = oo.outlook("NIFTY", DAY, {"hist": None}, {"note": "no live expiry logged"})
    assert len(rows) == 5 and all(r["now"] == "no live expiry logged" for i, r in enumerate(rows) if i != 3)
    assert rows[3]["h"] == "Next 1–2 days (DCM)"                  # DCM's EOD word needs no live chain
    live = {"prim": "2026-12-22", "other": None, "note": "", "dte": 4,
            "b": _feats(_rows(150), DAY), "bo": pd.DataFrame()}
    rows = oo.outlook("NIFTY", DAY, {"hist": None}, live)
    assert "building" in rows[2]["hist"] and all(r["verdict"] for r in rows)


def test_expiry_day_reads_the_next_expiry_rows():
    d = dt.date(2026, 12, 22)
    rows_by = {"2026-12-22": _rows(200, day=d, call_add=40, iv_drift=-0.01, e="2026-12-22"),
               "2026-12-29": _rows(60, day=d, put_add=40, iv_drift=-0.01, e="2026-12-29")}
    L = oo.live_read("NIFTY", d, rows_by)
    assert L["prim"] == "2026-12-29" and L["other"] == "2026-12-22" and L["b"]["pcrd"].iloc[-1] > 0


class _St:
    def __init__(self):
        self.out = []

    def markdown(self, x, **k):
        self.out.append(x)

    def caption(self, x, **k):
        self.out.append(x)


def test_render_table_tooltips_and_no_raw_newline(monkeypatch):
    monkeypatch.setattr(oo, "_STATE", {"hist": None, "err": "", "t": 0.0, "day": None})
    rows = _rows(150, call_add=40, iv_drift=-0.01)
    monkeypatch.setattr(f, "logged_expiries", lambda c, d: ["2026-12-22"])
    monkeypatch.setattr(f, "chain_log", lambda c, d, e: rows)
    st = _St()
    oo.render(st, "NIFTY", DAY, rows[-1]["t"])
    html = next(x for x in st.out if "<table" in x)
    assert "\n" not in html and "table-layout:fixed" in html and "Next 1–2 hours" in html
    assert "puts added minus calls added" in html                      # the rule's tooltip
    assert any("Reading expiry" in x for x in st.out)


def test_timer_cuts_the_options_logs_like_the_page(monkeypatch):
    """⏱ rewound to a minute: the options read must stop there (21 Dec 2026: rewound to 12:10,
    the table still showed the 15:30 close). Cut == a log that simply ended at that minute."""
    monkeypatch.setattr(oo, "_OUT", {})
    h = {"hist": None, "cal": None}
    full = _rows(375, call_add=40, iv_drift=-0.01)
    stamp = full[150]["t"][11:16]
    early = f.rewind(full, stamp)
    assert 0 < len(early) < len(full)
    monkeypatch.setattr(f, "logged_expiries", lambda c, d: ["2026-12-22"])
    monkeypatch.setattr(f, "chain_log", lambda c, d, e: full)
    cut, Lc = oo.rows_for("NIFTY", DAY, h, upto=stamp)
    whole, Lw = oo.rows_for("NIFTY", DAY, h)
    monkeypatch.setattr(f, "chain_log", lambda c, d, e: early)
    ref, Lr = oo.rows_for("NIFTY", DAY, h)
    assert Lc["last_t"] == Lr["last_t"] != Lw["last_t"]
    assert [(r["now"], r["stance"]) for r in cut] == [(r["now"], r["stance"]) for r in ref]
    assert cut[0]["now"] != "market closed" and whole[0]["now"] == "market closed"


def test_sessions_on_or_after_the_day_shown_change_nothing():
    h = _hist(80)
    live = {"prim": "2026-12-22", "other": None, "note": "", "dte": 4,
            "b": _feats(_rows(300, call_add=40, iv_drift=-0.01), DAY), "bo": pd.DataFrame()}
    full = oo.outlook("NIFTY", DAY, {"hist": h}, live)
    cut = oo.outlook("NIFTY", DAY, {"hist": h[h["d"] < pd.Timestamp(DAY)]}, live)
    assert h["d"].max() >= pd.Timestamp(DAY)                           # poisoned days are there
    assert [(r["hist"], r["kind"]) for r in full] == [(r["hist"], r["kind"]) for r in cut]


def test_other_expiry_context_only_around_expiry():
    rows_by = {"2026-12-22": _rows(100, e="2026-12-22"), "2026-12-29": _rows(100, e="2026-12-29")}
    assert oo.live_read("NIFTY", dt.date(2026, 12, 18), rows_by)["bo"].empty          # 4 days out
    assert not oo.live_read("NIFTY", dt.date(2026, 12, 21), rows_by)["bo"].empty      # the day before



# ── audit 21 Dec 2026 ───────────────────────────────────────────────────────────────────────
def test_model_iv_only_never_nse_iv():
    rows = _rows(150, call_add=40, iv_drift=-0.01)
    for r in rows:
        r["v"] = []                                                    # NSE's iv (field 6) still there
    r = _feats(rows).iloc[-1]
    assert np.isnan(r["atm_c_v60"]) and r["atm_c_s60"] is None and r["flow60"] == 0


def test_price_is_the_mid_when_the_book_is_tight_else_the_last_trade():
    assert oo._price([120.0, 0, 0, 0, 0, 0, 100.0, 101.0]) == 100.5    # stale last 120, tight book
    assert oo._price([120.0, 0, 0, 0, 0, 0, 90.0, 110.0]) == 120.0     # wide book: last trade
    assert oo._price([120.0, 0, 0, 0, 0, 0, None, None]) == 120.0


def test_calibration_takes_out_the_afternoon_iv_drift_and_scales_with_days_left():
    parts = []
    for d in pd.bdate_range("2026-10-01", periods=30):
        b = oo.session_feats(_rows(375, day=d.date(), put_add=40, iv_drift=0.01), d.date())
        parts.append(b.assign(code="NIFTY", d=d, dte=5))
    h = pd.concat(parts, ignore_index=True)
    cal = oo.calib(h)
    raw = oo.label(h.tail(1), None).iloc[-1]
    fix = oo.label(h.tail(1), cal).iloc[-1]
    assert raw["atm_p_s60"] == "LB"                                    # every afternoon 'buyers'
    assert fix["atm_p_s60"] == "Q+"                                    # = the usual drift: quiet
    assert set(oo.dte_band([0, 1, 3, 5, 20])) == {"0", "1", "2-3", "4-7", "8+"}


def test_outcomes_never_take_a_missing_day_for_overnight_and_find_the_expiry_close():
    rows = []
    for d, u in (("2026-12-14", 100.0), ("2026-12-15", 101.0), ("2026-12-17", 103.0)):   # 16th missing
        rows.append({"code": "NIFTY", "d": pd.Timestamp(d), "u": u, "open": u - 0.5, "e": "2026-12-15"})
    h = oo.with_outcomes(pd.DataFrame(rows))
    assert np.isclose(h["gap"].iloc[0], 100.5 / 100 - 1) and np.isnan(h["gap"].iloc[1])
    assert (h["ue"] == 101.0).all()                                    # the 15th's close, any contract


def test_market_closed_is_the_last_reading_not_its_bar_label():
    b = _feats(_rows(372))                                             # last reading 15:26 → bar 15:30
    live = {"prim": "2026-12-22", "other": None, "note": "", "dte": 4, "b": b, "bo": pd.DataFrame(),
            "last_t": pd.Timestamp(f"{DAY} 15:26")}
    assert b["hm"].iloc[-1] == "15:30"
    rows = oo.outlook("NIFTY", DAY, {"hist": None}, live)
    assert rows[0]["now"] != "market closed"


def test_thin_logged_sessions_stay_out_of_history(monkeypatch):
    monkeypatch.setattr(f, "logged_expiries", lambda c, d: ["2026-12-22"])
    monkeypatch.setattr(f, "chain_log", lambda c, d, e: _rows(120))      # 24 bars < MIN_BARS
    assert oo._day_hist("NIFTY", DAY) is None
    monkeypatch.setattr(f, "chain_log", lambda c, d, e: _rows(375))
    assert oo._day_hist("NIFTY", DAY) is not None


def test_straddle_record_counts_expiries_with_a_range():
    h = _hist(80)
    live = {"prim": "2026-12-22", "other": None, "note": "", "dte": 4,
            "b": _feats(_rows(300)), "bo": pd.DataFrame()}
    ex = oo.outlook("NIFTY", DAY, {"hist": h}, live)[4]
    assert "expiries" in ex["hist"] and "[" in ex["hist"]


# ── round strikes (user, 30 Dec 2026: "big players in Nifty prefer a 100-point gap") ────────
def _grid_rows(u0=25_104.0, u1=25_104.0, ks=range(24_500, 25_701, 50)):
    """Two readings an hour apart, the later with +1,000 calls and puts at every strike x (strike / 50 odd ? 10 : 1)."""
    from eqbtst import index_fno as f
    def leg(k, add):
        x = [100.0, 0.0, 10_000 + add, add] + [0.0] * (f.NF - 4)
        return x
    out = []
    for i in range(61):
        u = u0 if i < 60 else u1
        k_ = [[k, *leg(k, 0 if i < 60 else 1000 * (10 if k % 100 else 1)), *leg(k, 0)] for k in ks]
        out.append({"t": f"2026-12-21T{10 + i // 60:02d}:{i % 60:02d}:00", "u": u, "a": float(min(ks, key=lambda q: abs(q - u))), "k": k_, "v": []})
    return out


def test_zones_count_only_the_round_strikes_around_the_index():
    b = oo.session_feats(_grid_rows(), DAY, gap=100.0).iloc[-1]
    assert (b["a"], b["step"], b["far"]) == (25_100, 100, 3)
    assert b["atm_c_d60"] == 3_000 and b["oc_c_d60"] == 2_000                    # 25,000-25,200 and 25,300 / 25,400
    old = oo.session_feats(_grid_rows(), DAY).iloc[-1]
    assert (old["step"], old["far"]) == (50, 6) and old["atm_c_d60"] == 21_000   # the 50s in: the old zones


def test_round_zones_follow_the_index_and_compare_the_same_strikes():
    b = oo.session_feats(_grid_rows(25_104, 25_160), DAY, gap=100.0).iloc[-1]
    assert b["a"] == 25_200 and b["atm_c_d60"] == 3_000                          # moved up; no fake additions
    tie = oo.session_feats(_grid_rows(25_150, 25_150), DAY, gap=100.0).iloc[-1]
    assert tie["a"] == 25_100                                                    # half-way = the lower strike


def test_without_the_round_strikes_every_listed_strike_is_used():
    b = oo.session_feats(_grid_rows(ks=range(24_900, 25_301, 50)), DAY, gap=100.0).iloc[-1]
    assert (b["step"], b["far"]) == (50, 6) and np.isfinite(b["pcr60"])          # only 5 round strikes logged


def test_the_paper_test_keeps_its_own_strikes():
    rows = {"2026-12-22": _grid_rows()}
    assert oo.live_read("NIFTY", DAY, rows)["b"]["step"].iloc[-1] == 100
    assert oo.live_read("NIFTY", DAY, rows, listed=True)["b"]["step"].iloc[-1] == 50
    import inspect
    from eqbtst import rod_call
    assert "listed=True" in inspect.getsource(rod_call._call_of)
    assert oo.ZONE_GAP == {"NIFTY": 100.0, "BANKNIFTY": None, "FINNIFTY": 100.0, "MIDCPNIFTY": 50.0}
