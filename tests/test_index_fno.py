"""Index F&O Management (eqbtst/index_fno.py) — offline tests, no NSE, no DCM."""
from __future__ import annotations

import datetime as dt
import json
import re

import numpy as np
import pandas as pd
import pytest

from eqbtst import index_fno as f

EXP = dt.date(2026, 11, 9)
DAY = dt.date(2026, 11, 6)


def _side(K, spot, call, oi=1000.0, doi=100.0, vol=5000.0, iv=15.0, chg=1.0):
    intr = max(spot - K, 0) if call else max(K - spot, 0)
    ltp = intr + 50.0
    return {"strikePrice": K, "lastPrice": ltp, "change": chg, "openInterest": oi,
            "changeinOpenInterest": doi, "totalTradedVolume": vol,
            "impliedVolatility": iv, "buyPrice1": ltp - 0.5, "sellPrice1": ltp + 0.5,
            "underlyingValue": spot}


def payload(spot=25030.0, lo=24000, hi=26000, step=50, ts="06-Nov-2026 10:00:00",
            oi=None, doi=None, iv=None, vol=None, exp="09-Nov-2026", drop_pe=()):
    oi, doi, iv, vol = oi or {}, doi or {}, iv or {}, vol or {}
    data = []
    for K in range(lo, hi + 1, step):
        r = {"strikePrice": K, "expiryDates": exp}
        for s in ("CE", "PE"):
            if s == "PE" and K in drop_pe:
                continue
            r[s] = _side(K, spot, s == "CE", oi.get((s, K), 1000.0), doi.get((s, K), 100.0),
                         vol.get((s, K), 5000.0), iv.get((s, K), 15.0))
        data.append(r)
    return {"records": {"data": data, "timestamp": ts, "underlyingValue": spot,
                        "expiryDates": [exp]},
            "filtered": {"data": data, "CE": {"totOI": 5e5, "totVol": 1e7},
                         "PE": {"totOI": 8e5, "totVol": 9e6}}}


# ── parsing ─────────────────────────────────────────────────────────────────────────────
def test_parse_chain_basic():
    ch = f.parse_chain(payload(), EXP)
    assert ch["spot"] == 25030.0 and ch["ts"] == dt.datetime(2026, 11, 6, 10, 0)
    assert len(ch["strikes"]) == 41 and ch["tot"] == [5e5, 1e7, 8e5, 9e6]
    assert ch["ce"][25000.0][2] == 1000.0


def test_parse_chain_zero_means_missing():
    j = payload()
    s = j["records"]["data"][10]["CE"]
    s["lastPrice"], s["impliedVolatility"], s["buyPrice1"] = 0, 0, 0
    ch = f.parse_chain(j, EXP)
    v = dict(zip(f.FIELDS, ch["ce"][float(s["strikePrice"])]))
    assert v["ltp"] is None and v["iv"] is None and v["bid"] is None and v["oi"] == 1000.0


def test_parse_chain_rejects_other_expiry_rows_and_thin_chain():
    j = payload(lo=24900, hi=25100)                      # only 5 strikes
    with pytest.raises(f.im.NseError):
        f.parse_chain(j, EXP)
    j = payload()
    for r in j["records"]["data"][:20]:
        r["expiryDates"] = "17-Nov-2026"
    ch = f.parse_chain(j, EXP)
    assert len(ch["strikes"]) == 21
    for r in j["records"]["data"][:30]:                  # 11 left: too thin to show 17
        r["expiryDates"] = "17-Nov-2026"
    with pytest.raises(f.im.NseError):
        f.parse_chain(j, EXP)


def test_parse_chain_empty_raises():
    with pytest.raises(f.im.NseError):
        f.parse_chain({"records": {"data": []}}, EXP)


def test_one_sided_strike_not_atm_candidate():
    ch = f.parse_chain(payload(spot=25010, drop_pe=(25000,)), EXP)
    assert 25000.0 not in ch["strikes"]
    assert f.pick_atm(ch["strikes"], ch["spot"]) == 25050.0 or \
        f.pick_atm(ch["strikes"], ch["spot"]) == 24950.0


def test_parse_expiries_and_monthly():
    ex = f.parse_expiries({"expiryDates": ["17-Nov-2026", "09-Nov-2026", "23-Nov-2026",
                                           "01-Dec-2026", "29-Dec-2026", "bad"]})
    assert ex[0] == dt.date(2026, 11, 9) and len(ex) == 5
    assert not f.is_monthly(dt.date(2026, 11, 9), ex)
    assert f.is_monthly(dt.date(2026, 11, 23), ex)
    cap = f.captured_expiries(ex, DAY)
    assert cap == [dt.date(2026, 11, 9), dt.date(2026, 11, 17), dt.date(2026, 11, 23)]
    # monthly-only index: nearest IS the monthly -> two expiries
    mo = [dt.date(2026, 11, 23), dt.date(2026, 12, 29), dt.date(2027, 1, 25)]
    assert f.captured_expiries(mo, DAY) == mo[:2]
    # expiry day: today's expiry still captured; a past one never
    assert f.captured_expiries(ex, dt.date(2026, 11, 9))[0] == dt.date(2026, 11, 9)
    assert f.captured_expiries(ex, dt.date(2026, 11, 10))[0] == dt.date(2026, 11, 17)


# ── strikes ─────────────────────────────────────────────────────────────────────────────
def test_pick_atm_tie_goes_lower():
    assert f.pick_atm([24950.0, 25000.0, 25050.0], 25025.0) == 25000.0
    assert f.pick_atm([24950.0, 25000.0, 25050.0], 25026.0) == 25050.0
    assert f.pick_atm([], 25000) is None


def test_window_uses_listed_strikes_and_edges():
    ks = [float(k) for k in range(24000, 25001, 50)] + [25100.0, 25200.0, 25300.0]
    w = f.window(ks, 25000.0, 8)
    assert w[0] == 24600.0 and w[-1] == 25300.0 and len(w) == 12     # only 3 listed above
    assert len(f.window(ks, 24500.0, 8)) == 17
    assert f.window(ks, 24990.0, 2) == [24900.0, 24950.0, 25000.0, 25100.0, 25200.0]


def test_max_pain_known_answer():
    ce = {100.0: 0, 110.0: 1000, 120.0: 0}
    pe = {100.0: 0, 110.0: 0, 120.0: 0}
    assert f.max_pain(ce, pe) in (100.0, 110.0)
    ce = {100.0: 10, 110.0: 10, 120.0: 500}
    pe = {100.0: 500, 110.0: 10, 120.0: 10}
    assert f.max_pain(ce, pe) == 110.0
    assert f.max_pain({}, {}) is None


def test_compact_roundtrip():
    ch = f.parse_chain(payload(lo=20000, hi=30000), EXP)
    row = f.compact(ch, keep=5)
    ks = [k[0] for k in row["k"]]
    assert row["a"] == 25050.0
    # 5 listed either side + every 100-pt strike within 21 steps (2,100 pts) of ATM
    assert set(f.window(ch["strikes"], 25050.0, 5)) <= set(ks)
    assert {float(k) for k in range(23000, 27101, 100)} <= set(ks)
    assert 22900.0 not in ks and 24975.0 not in ks and 23050.0 not in ks
    ce, pe = f.row_sides(row)
    assert set(ce) == set(pe) and ce[25050.0]["oi"] == 1000.0
    json.dumps(row)                                      # serialisable


# ── reads ───────────────────────────────────────────────────────────────────────────────
def test_premium_read_quadrants():
    assert f.premium_read("CE", 5, 10) == "long build"
    assert f.premium_read("CE", -5, 10) == "writing"
    assert f.premium_read("CE", 5, -10) == "short covering"
    assert f.premium_read("CE", -5, -10) == "long unwind"
    assert f.premium_read("CE", 0, 10) is None and f.premium_read("CE", None, 1) is None


def test_iv_read_and_lean():
    assert f.iv_read(500, 1.0, 1000) == "buyers adding"
    assert f.iv_read(500, -1.0, 1000) == "writers adding"
    assert f.iv_read(-500, 1.0, 1000) == "writers covering"
    assert f.iv_read(-500, -1.0, 1000) == "buyers exiting"
    assert f.iv_read(500, 0.2, 1000) == "unclear"
    assert f.iv_read(5, 2.0, 1000) == "little change"
    assert f.iv_read(None, 1.0, 1000) is None and f.iv_read(np.nan, 1.0, 1000) is None
    assert f.lean("PE", "writers adding") == "🟢" and f.lean("CE", "writers adding") == "🔴"
    assert f.lean("PE", "writing") == "🟢" and f.lean("CE", "long build") == "🟢"
    assert f.lean("CE", "unclear") == "⚪"


def _session(n=30, start=dt.datetime(2026, 11, 6, 9, 16), gap_after=None, drift=5.0):
    """n compact rows a minute apart: spot drifts up, 25000 PE OI builds, IV falls."""
    rows = []
    for i in range(n):
        t = start + dt.timedelta(minutes=i + (60 if gap_after is not None and i > gap_after
                                               else 0))
        spot = 25000 + drift * i
        oi = {("PE", 25000): 1000.0 + 100 * i, ("CE", 25200): 2000.0 + 50 * i}
        doi = {("PE", 25000): 100.0 + 100 * i, ("CE", 25200): 100.0 + 50 * i}
        iv = {("PE", 25000): 16.0 - 0.1 * i}
        vol = {("PE", 25000): 1000.0 * (i + 1)}
        j = payload(spot=spot, ts=t.strftime("%d-%b-%Y %H:%M:%S"), oi=oi, doi=doi, iv=iv,
                    vol=vol)
        rows.append(f.compact(f.parse_chain(j, EXP)))
    return rows


def test_ladder_iv_read_from_first_reading():
    rows = _session()
    ks = f.window([k[0] for k in rows[-1]["k"]], rows[-1]["a"])
    tab = f.ladder(rows[-1], rows[0], ks, "iv")
    r = tab[tab["Strike"] == 25000.0].iloc[0]
    assert r["PE ΔOI since first"] == 2900.0 and r["PE ΔIV"] == pytest.approx(-2.9)
    assert r["PE read"] == "🟢 writers adding"
    assert tab["atm"].sum() == 1
    tab2 = f.ladder(rows[-1], None, ks, "premium")
    assert tab2["PE ΔIV"].isna().all()


def test_headline_numbers():
    rows = _session()
    last = rows[-1]
    ks = f.window([k[0] for k in last["k"]], last["a"])
    h = f.headline(last, rows[0], ks)
    assert h["atm"] == last["a"] and h["straddle"] == pytest.approx(
        2 * 50 + abs(last["u"] - last["a"]))
    assert h["pcr_all"] == pytest.approx(1.6) and h["pe_oi"] == 25000.0
    assert h["mp"] is not None


def test_session_series_fixed_strikes_and_units():
    rows = _session()
    df = f.frame(rows)
    ks = f.window([k[0] for k in rows[-1]["k"]], rows[-1]["a"])
    ss = f.session_series(df, rows, ks, lot=65, base="yday")
    assert len(ss) == 30
    # calls: 17 strikes, 16 at doi 100 + 25200 at 100+50i ; ₹ Cr = contracts*65*spot/1e7
    i = 29
    calls = (16 * 100 + 100 + 50 * i) * 65 * rows[0]["u"] / 1e7   # first reading's level
    assert ss["calls"].iloc[-1] == pytest.approx(calls)
    first = f.session_series(df, rows, ks, lot=None, base="first")
    assert first["puts"].iloc[0] == 0 and first["puts"].iloc[-1] == pytest.approx(2900.0)
    assert (ss["calls − puts"] == ss["calls"] - ss["puts"]).all()
    assert ss["straddle"].notna().all() and ss["atm iv"].notna().all()


def test_session_series_quorum_blanks_partial_readings():
    rows = _session(5)
    rows[2]["k"] = rows[2]["k"][:15]                     # most of the window missing
    df = f.frame(rows)
    ks = f.window([k[0] for k in rows[-1]["k"]], rows[-1]["a"])
    ss = f.session_series(df, rows, ks, lot=65)
    assert np.isnan(ss["calls"].iloc[2]) and not np.isnan(ss["calls"].iloc[3])


def test_strike_panels_volume_blocks_never_negative():
    rows = _session(20)
    # NSE volume going backwards once (a bad print) must not plot negative volume
    for k in rows[10]["k"]:
        if k[0] == 25000.0:
            k[1 + f.NF + 4] = 10.0
    df = f.frame(rows)
    p = f.strike_panels(df, [25000.0], "Volume per block")
    assert (p["v"].dropna() >= 0).all() and len(p)
    p2 = f.strike_panels(df, [25000.0, 25050.0], "Implied volatility")
    assert set(p2["side"]) == {"CE", "PE"}


def test_oi_blocks_sum_to_days_change():
    rows = _session(40)
    df = f.frame(rows)
    blk = f.oi_blocks(df, [25000.0], 15)
    pe = blk[(blk["side"] == "PE") & (blk["K"] == 25000.0)]
    # day's change at last reading = doi of last row = 100 + 100*39
    assert pe["chg"].sum() == pytest.approx(100 + 100 * 39)


def test_frame_skips_malformed():
    rows = _session(2)
    rows.append({"t": "bad"})
    rows.append({"t": "2026-11-06T10:00:00", "k": [[25000.0, 1, 2]]})
    df = f.frame(rows)
    assert df["t"].nunique() == 2


def test_fut_series_and_word():
    rows = [{"t": "2026-11-06T09:20:00", "s": 25000.0,
             "F": {"2026-11-23": [25050.0, 24900.0, 2.0e5, 5000.0, 1e5],
                   "2026-12-29": [25200.0, 25000.0, 2e4, 100.0, 1e4]}},
            {"t": "2026-11-23T09:20:00", "s": 25000.0,                 # expiry day -> next
             "F": {"2026-11-23": [25001.0, 24900.0, 1e5, -1e5, 1e5],
                   "2026-12-29": [25200.0, 25000.0, 2e4, 100.0, 1e4]}}]
    fs = f.fut_series(rows)
    assert fs["expiry"].tolist() == ["2026-11-23", "2026-12-29"]
    assert fs["premium bps"].iloc[0] == pytest.approx(20.0)
    assert f.fut_word(5, 10) == "long build" and f.fut_word(-5, 10) == "short build"
    assert f.fut_word(5, -10) == "short covering" and f.fut_word(-5, -10) == "long unwind"
    assert f.fut_word(0, 10) is None


def test_parse_fut():
    j = {"timestamp": "06-Nov-2026 10:00:00",
         "data": [{"instrumentType": "FUTIDX", "expiryDate": "23-Nov-2026", "lastPrice": 25008,
                   "prevClose": 24588, "openInterest": 203350, "changeinOpenInterest": 8864,
                   "totalTradedVolume": 125137, "underlyingValue": 25030.35},
                  {"instrumentType": "OPTIDX", "expiryDate": "09-Nov-2026"}]}
    r = f.parse_fut(j)
    assert r["t"] == "2026-11-06T10:00:00" and list(r["F"]) == ["2026-11-23"]
    with pytest.raises(f.im.NseError):
        f.parse_fut({"data": [{"instrumentType": "OPTIDX"}]})


# ── capture: dedupe, session clock, lock ───────────────────────────────────────────────
@pytest.fixture
def tmpdir_fno(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    monkeypatch.setattr(f, "_S", {})
    monkeypatch.setattr(f, "_READ", {})
    return tmp_path


class _Client:
    def __init__(self, pages):
        self.pages = list(pages)
        self.calls = 0

    def get(self, path):
        self.calls += 1
        return self.pages.pop(0) if len(self.pages) > 1 else self.pages[0]


def test_poll_chain_logs_once_per_nse_stamp(tmpdir_fno, monkeypatch):
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 10, 0, 30))
    moved = {("CE", 25000): 1500.0}
    c = _Client([payload(ts="06-Nov-2026 10:00:00"), payload(ts="06-Nov-2026 10:00:00"),
                 payload(ts="06-Nov-2026 10:01:00", oi=moved),
                 payload(ts="06-Nov-2026 10:02:00", oi=moved)])   # clock moved, numbers did not
    for _ in range(4):
        assert f.poll_chain("NIFTY", EXP, c)
    rows = f.chain_log("NIFTY", DAY, EXP.isoformat())
    assert [r["t"][11:16] for r in rows] == ["10:00", "10:01"]
    # a restarted writer reads the log and does not re-log the same numbers
    monkeypatch.setattr(f, "_S", {})
    f.poll_chain("NIFTY", EXP, _Client([payload(ts="06-Nov-2026 10:03:00", oi=moved)]))
    f._READ.clear()
    assert len(f.chain_log("NIFTY", DAY, EXP.isoformat())) == 2
    assert EXP.isoformat() in f.load_latest("NIFTY")["chain"]


def test_poll_chain_outside_session_not_logged(tmpdir_fno, monkeypatch):
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 15, 40))
    f.poll_chain("NIFTY", EXP, _Client([payload(ts="06-Nov-2026 15:37:23")]))
    assert f.chain_log("NIFTY", DAY, EXP.isoformat()) == []
    assert f.load_latest("NIFTY")["chain"][EXP.isoformat()]["t"].startswith("2026-11-06T15:37")


def test_poll_chain_bad_payload_keeps_last_good(tmpdir_fno, monkeypatch):
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 10, 0, 30))
    f.poll_chain("NIFTY", EXP, _Client([payload(ts="06-Nov-2026 10:00:00")]))
    assert not f.poll_chain("NIFTY", EXP, _Client([{"records": {"data": []}}]))
    assert f.load_latest("NIFTY")["chain"][EXP.isoformat()]["t"].endswith("10:00:00")


def test_claim_respects_live_owner(tmpdir_fno):
    (tmpdir_fno / "poller.lock").write_text(json.dumps({"pid": -1, "beat": 9e12}))
    assert not f._claim()
    (tmpdir_fno / "poller.lock").write_text(json.dumps({"pid": -1, "beat": 0}))
    assert f._claim()
    f._release()
    assert not (tmpdir_fno / "poller.lock").exists()


def test_cycle_polls_captured_expiries_only_in_hours(tmpdir_fno, monkeypatch):
    calls = []
    monkeypatch.setattr(f, "market_window", lambda now=None: True)
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 10, 0))
    monkeypatch.setattr(f, "poll_expiries", lambda code, client=None: f._st(code).update(
        expiries=[dt.date(2026, 11, 9), dt.date(2026, 11, 17), dt.date(2026, 11, 23),
                  dt.date(2026, 12, 29)], exp_at=9e12, exp_day=DAY) or f._st(code)["expiries"])
    monkeypatch.setattr(f, "poll_chain", lambda code, e, client=None: calls.append((code, e))
                        or f._st(code)["chain_at"].__setitem__(e.isoformat(), 9e12))
    monkeypatch.setattr(f, "poll_fut", lambda code, client=None: f._st(code).update(fut_at=9e12))
    f._cycle()
    nifty = [e for c, e in calls if c == "NIFTY"]
    assert nifty == [dt.date(2026, 11, 9), dt.date(2026, 11, 17), dt.date(2026, 11, 23)]
    calls.clear()
    f._cycle()
    assert calls == []                                    # cadence respected
    # outside hours: nothing unless someone is looking
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 20, 0))
    monkeypatch.setattr(f, "_S", {})
    f._cycle()
    assert calls == []


def test_viewer_in_another_process_drives_off_hours_fetch(tmpdir_fno, monkeypatch):
    """The writer may be the scheduled job; a page open in the dashboard must still get an
    off-hours chain, and an expiry outside the captured three must still be read."""
    calls = []
    monkeypatch.setattr(f, "market_window", lambda now=None: False)
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 20, 0))
    monkeypatch.setattr(f, "poll_expiries", lambda code, client=None: f._st(code).update(
        expiries=[dt.date(2026, 11, 9), dt.date(2026, 11, 17), dt.date(2026, 11, 23),
                  dt.date(2026, 12, 29)], exp_at=9e12, exp_day=DAY) or f._st(code)["expiries"])
    monkeypatch.setattr(f, "poll_chain", lambda code, e, client=None: calls.append((code, e))
                        or f._st(code)["chain_at"].__setitem__(e.isoformat(), 9e12))
    monkeypatch.setattr(f, "poll_fut", lambda code, client=None: f._st(code).update(fut_at=9e12))
    f._cycle()
    assert calls == []
    # "another process" = a view file this process's memory knows nothing about
    f.im._write_json(tmpdir_fno / "view_BANKNIFTY.json",
                     {"at": __import__("time").time(), "exp": "2026-12-29"})
    f._cycle()
    assert [c for c, _ in calls] and {c for c, _ in calls} == {"BANKNIFTY"}
    assert dt.date(2026, 12, 29) in [e for _, e in calls]
    # touch() writes the file
    f.touch("NIFTY", dt.date(2026, 11, 17))
    assert json.loads((tmpdir_fno / "view_NIFTY.json").read_text())["exp"] == "2026-11-17"


def test_compress_old_logs(tmpdir_fno):
    p = f._path("chain", "NIFTY", dt.date(2026, 11, 5))
    p.write_text('{"t": "2026-11-05T10:00:00", "e": "2026-11-09"}\n', encoding="utf-8")
    today = f._path("chain", "NIFTY", DAY)
    today.write_text("{}\n", encoding="utf-8")
    assert f.compress_old_logs(DAY) == 1
    assert not p.exists() and today.exists()
    assert f.chain_log("NIFTY", dt.date(2026, 11, 5), "2026-11-09")[0]["t"].startswith("2026")
    assert dt.date(2026, 11, 5) in f.logged_days("NIFTY")


# ── audit 6 Nov 2026: model IV, corrected close, heal, holidays, races ─────────────────
def _b76_payload(F=25000.0, sig=0.18, T=5 / 252, spot=None, ts="06-Nov-2026 10:00:00",
                 skew=0.0, nse_iv=(14.0, 21.0)):
    """A chain priced by Black-76 off forward F (spot may differ — carry / stale index)."""
    spot = spot or F
    data = []
    for K in range(24000, 26001, 50):
        s = sig + skew * (25000 - K) / 1000
        c, _ = f.im.b76(F, K, T, s, True)
        p, _ = f.im.b76(F, K, T, s, False)
        r = {"strikePrice": K, "expiryDates": "09-Nov-2026"}
        for side, px, iv in (("CE", float(c), nse_iv[0]), ("PE", float(p), nse_iv[1])):
            r[side] = {"strikePrice": K, "lastPrice": round(px, 2), "change": 1.0,
                       "openInterest": 1000, "changeinOpenInterest": 10,
                       "totalTradedVolume": 100, "impliedVolatility": iv,
                       "buyPrice1": round(px - 0.05, 2), "sellPrice1": round(px + 0.05, 2)}
        data.append(r)
    return {"records": {"data": data, "timestamp": ts, "underlyingValue": spot},
            "filtered": {}}


def test_model_iv_recovers_vol_and_forward_despite_bad_spot(monkeypatch):
    """NSE prices IV off spot; with spot 60 pts off the forward its call and put IVs split.
    The model takes the forward from parity and recovers one IV for both sides."""
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 5 / 252)
    ch = f.parse_chain(_b76_payload(F=25000.0, spot=25060.0), EXP)
    row = f.compact(ch)
    m = f.model_iv(row, EXP, dt.datetime(2026, 11, 6, 10, 0))
    assert m["F"] == pytest.approx(25000.0, abs=0.5)
    row.update(m)
    ce, pe = f.row_sides(row)
    for K in (24700.0, 25000.0, 25300.0):
        assert ce[K]["IV"] == pytest.approx(18.0, abs=0.15)
        assert pe[K]["IV"] == pytest.approx(18.0, abs=0.15)
        assert ce[K]["iv"] == 14.0                       # NSE's figure kept, not used
    h = f.headline(row, None, f.window(sorted(ce), row["a"]))
    assert h["atm_iv"] == pytest.approx(18.0, abs=0.15) and h["fwd"] == m["F"]


def test_model_iv_empty_without_time_or_parity(monkeypatch):
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 0.0)
    row = f.compact(f.parse_chain(_b76_payload(), EXP))
    assert f.model_iv(row, EXP, dt.datetime(2026, 11, 9, 15, 31)) == {}
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 5 / 252)
    assert f.model_iv(row, EXP, None) == {}
    row["u"] = 30000.0                                   # forward 17% off spot: broken
    assert f.model_iv(row, EXP, dt.datetime(2026, 11, 6, 10)) == {}


def test_iv_never_mixes_sources_between_rows(monkeypatch):
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 5 / 252)
    old = f.compact(f.parse_chain(_b76_payload(), EXP))            # NSE IV only
    new = dict(f.compact(f.parse_chain(_b76_payload(), EXP)))
    new.update(f.model_iv(new, EXP, dt.datetime(2026, 11, 6, 10)))
    ks = f.window([k[0] for k in new["k"]], new["a"])
    tab = f.ladder(new, old, ks, "iv")
    assert tab["CE ΔIV"].isna().all()                    # 18 (model) - 14 (NSE) is not a change
    assert f.headline(new, old, ks)["atm_iv0"] is None


def test_smile_uses_out_of_the_money_side(monkeypatch):
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 5 / 252)
    row = f.compact(f.parse_chain(_b76_payload(skew=0.02), EXP))
    row.update(f.model_iv(row, EXP, dt.datetime(2026, 11, 6, 10)))
    sm = f.smile_points(row, [24800.0, 25000.0, 25200.0])
    assert sm[24800.0] > sm[25000.0] > sm[25200.0]      # put skew comes through


def _off(oi_ce=980.0, doi_ce=-20.0, oi_pe=1000.0, doi_pe=100.0, lot=65, ks=None):
    return {EXP.isoformat(): {(float(K), s): (o * lot, d * lot)
            for K in (ks or range(24000, 26001, 50))
            for s, o, d in (("CE", oi_ce, doi_ce), ("PE", oi_pe, doi_pe))}}


def _log_session(monkeypatch, last="15:25", close=True):
    """One live reading, then NSE's UNCORRECTED 15:40 row (equal to the live one)."""
    clock = {"now": dt.datetime(2026, 11, 6, int(last[:2]), int(last[3:]))}
    monkeypatch.setattr(f, "_now", lambda: clock["now"])
    oi = {("CE", K): 1100.0 for K in range(24000, 26001, 50)}
    f.poll_chain("NIFTY", EXP, _Client([payload(ts=f"06-Nov-2026 {last}:00", oi=oi)]))
    if close:
        clock["now"] = dt.datetime(2026, 11, 6, 15, 41)
        f.poll_chain("NIFTY", EXP, _Client([payload(ts="06-Nov-2026 15:40:00", oi=oi)]))
    clock["now"] = dt.datetime(2026, 11, 7, 9, 0)
    return clock


def test_close_snapshot_is_kept_apart_and_the_score_uses_the_evening_file(tmpdir_fno,
                                                                          monkeypatch):
    """Session rows go to the log, a chain stamped after 15:35 to the close file only. The
    15:40 row here is the live estimate itself (as on most days): grading against it would
    say 100% right. The evening file says every call's sign was wrong."""
    _log_session(monkeypatch)
    assert len(f.chain_log("NIFTY", DAY, EXP.isoformat())) == 1
    assert f.load_close("NIFTY", DAY)["chain"][EXP.isoformat()]["t"].endswith("15:40:00")
    monkeypatch.setattr(f, "opt_official", lambda c, d: _off() if c == "NIFTY" else {})
    rec = f.reconcile_day("NIFTY", DAY)[0]
    assert rec["sign"] == pytest.approx(50.0) and rec["v"] == f.RECONCILE_V
    assert rec["bias_CE"] == pytest.approx((1100 / 980 - 1) * 100, abs=0.01)
    assert rec["bias_PE"] == 0.0 and rec["n"] == 34
    assert f.reconcile() == 1 and f.reconcile() == 0     # once per day
    s = f.reconcile_summary("NIFTY")
    assert s["days"] == 1 and s["sign"] == pytest.approx(50.0)


def test_reconcile_waits_for_a_late_evening_file(tmpdir_fno, monkeypatch):
    _log_session(monkeypatch, close=False)               # no close row is needed any more
    monkeypatch.setattr(f, "opt_official", lambda c, d: {})
    assert f.reconcile_day("NIFTY", DAY) is None and f.reconcile() == 0
    assert f.reconcile_summary("NIFTY") is None
    monkeypatch.setattr(f, "opt_official", lambda c, d: _off())
    assert f.reconcile() == 1 and f.reconcile_summary("NIFTY")["sign"] == 50.0


def test_reconcile_regrades_days_scored_on_the_old_reference(tmpdir_fno, monkeypatch):
    _log_session(monkeypatch)
    f.im._append(f.DATA_DIR / f.RECONCILE_FILE, dict(
        day=DAY.isoformat(), code="NIFTY", e=EXP.isoformat(), sign=100.0, err=0.0,
        bias_CE=0.0, bias_PE=0.0, n=34))
    assert f.reconcile_summary("NIFTY") is None          # a version-1 score is never shown
    monkeypatch.setattr(f, "opt_official", lambda c, d: _off())
    assert f.reconcile() == 1 and f.reconcile_summary("NIFTY")["sign"] == 50.0


@pytest.mark.parametrize("last,scored", [("14:45", False), ("15:20", True)])
def test_reconcile_skips_a_log_that_stops_early(tmpdir_fno, monkeypatch, last, scored):
    _log_session(monkeypatch, last, close=False)
    monkeypatch.setattr(f, "opt_official", lambda c, d: _off())
    assert bool(f.reconcile_day("NIFTY", DAY)) == scored
    assert f.reconcile() == 1 and f.reconcile() == 0     # 'nothing to score' is remembered
    assert (f.reconcile_summary("NIFTY") is not None) == scored


def test_reconcile_never_scores_today_before_the_close(tmpdir_fno, monkeypatch):
    clock = _log_session(monkeypatch)
    monkeypatch.setattr(f, "opt_official", lambda c, d: _off())
    clock["now"] = dt.datetime(2026, 11, 6, 15, 50)
    assert f.reconcile() == 0
    clock["now"] = dt.datetime(2026, 11, 6, 19, 0)
    assert f.reconcile() == 1


def test_reconcile_does_a_bounded_amount_per_call(tmpdir_fno, monkeypatch):
    days = [DAY - dt.timedelta(days=i) for i in range(5)]
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 7, 9, 0))
    monkeypatch.setattr(f, "logged_days", lambda code: days)
    monkeypatch.setattr(f, "reconcile_day", lambda code, d: [])
    total = []
    while (n := f.reconcile()):
        total.append(n)
    assert max(total) == f.RECONCILE_CAP and sum(total) == 5 * len(f.CODES)


def test_option_file_must_tie_to_the_log(tmpdir_fno, monkeypatch):
    _log_session(monkeypatch)
    live = f.chain_log("NIFTY", DAY, EXP.isoformat())[-1]
    off = _off()[EXP.isoformat()]
    tied = f.opt_tie(live, off)
    assert len(tied) > 30 and tied[(25000.0, "CE")] == (980.0, -20.0)
    # one strike that does not tie is dropped alone
    odd = off | {(25000.0, "CE"): (980.0 * 65 + 65, -20.0 * 65)}
    assert (25000.0, "CE") not in f.opt_tie(live, odd) and len(f.opt_tie(live, odd)) == \
        len(tied) - 1
    # another day's file, a file in another unit's fraction, too few strikes, nothing
    assert f.opt_tie(live, {k: (o + 650 * (i % 7), d) for i, (k, (o, d)) in
                            enumerate(off.items())}) == {}
    assert f.opt_tie(live, {k: (o * 0.01, d * 0.01) for k, (o, d) in off.items()}) == {}
    assert f.opt_tie(live, dict(list(off.items())[:2])) == {} and f.opt_tie(live, {}) == {}
    monkeypatch.setattr(f, "opt_official", lambda c, d: {"2026-12-29": off})
    assert f.reconcile_day("NIFTY", DAY) == []


def test_trust_score_is_point_in_time_and_counts_a_day_once(tmpdir_fno):
    def put(day, e, sign):
        f.im._append(f.DATA_DIR / f.RECONCILE_FILE, dict(
            v=f.RECONCILE_V, day=day, code="NIFTY", e=e, sign=sign, err=1.0, bias_CE=1.0,
            bias_PE=1.0, n=34))
    put("2026-11-05", "2026-11-09", 90.0)
    put("2026-11-06", "2026-11-09", 80.0)
    put("2026-11-06", "2026-11-09", 80.0)                # two processes scored it
    put("2026-11-06", "2026-11-17", 10.0)                # a later expiry is not the headline
    put("2026-11-11", "2026-11-17", 20.0)
    put("2026-11-11", "2026-11-11", 40.0)
    assert f.reconcile_summary("NIFTY")["sign"] == 70.0
    assert f.reconcile_summary("NIFTY", before=dt.date(2026, 11, 11))["sign"] == 85.0
    assert f.reconcile_summary("NIFTY", before=dt.date(2026, 11, 5)) is None
    assert f.reconcile_summary("NIFTY", n=1)["sign"] == 40.0


def test_heal_ignores_viewed_and_expired_chains(tmpdir_fno, monkeypatch):
    """First version reset the NSE session every 2 minutes all day once any chain held in
    memory went old (an expiry viewed once, yesterday's expired contract)."""
    resets = []
    monkeypatch.setattr(f, "_reset_client", lambda why: resets.append(why))
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 11, 0))
    monkeypatch.setattr(f, "_HEAL", {"at": 0.0, "refresh_seen": 9e12})
    s = f._st("NIFTY")
    fresh = dt.datetime(2026, 11, 6, 10, 59, 30).isoformat()
    s["chain"] = {"2026-11-09": {"f": fresh}, "2026-12-29": {"f": "2026-11-06T09:30:00"},
                  "2026-11-05": {"f": "2026-11-05T15:30:00"}}
    s["nearest"] = "2026-11-09"
    s["changed_at"] = {"2026-11-09": __import__("time").time() - 30}
    s["chain_at"] = {"2026-11-09": __import__("time").time() - 20}     # polled just now
    f._maybe_heal()
    assert resets == []
    # nearest expiry frozen (stamp ticking, numbers not) -> heal
    s["changed_at"]["2026-11-09"] = __import__("time").time() - f.HEAL_AFTER - 5
    f._maybe_heal()
    assert len(resets) == 1 and "frozen" in resets[0]


def test_max_pain_uses_the_fyers_window_on_both_feeds():
    """Fyers serves ATM +-50 listed strikes; NSE's whole chain is cut to the same window, so
    far put OI outside it cannot move one feed's max pain and not the other's."""
    row = lambda oi: (1.0, 0.0, oi, 0.0, 0.0, None, None, None)
    ks = range(10000, 30001, 100)                       # 201 listed strikes, spot 20000
    ce = {float(k): row(100.0) for k in ks}
    pe = {float(k): row(100.0) for k in ks}
    pe[30000.0] = row(5e6)                              # huge ITM put OI outside the window
    whole = f.max_pain({k: v[2] for k, v in ce.items()}, {k: v[2] for k, v in pe.items()})
    win = {k: v for k, v in ce.items() if 15000 <= k <= 25000}
    assert f.chain_mp(ce, pe, 20000.0) == f.chain_mp(win, {k: pe[k] for k in win}, 20000.0)
    assert whole != f.chain_mp(ce, pe, 20000.0)


def test_heal_ignores_a_state_that_is_not_polling(tmpdir_fno, monkeypatch):
    """10 Dec 2026 09:45:58: a module copy left idle by a hot-reload woke holding 5-minute-old
    rows and called all four live Fyers chains 'frozen'. Old rows nobody is polling say
    nothing about the feed."""
    resets = []
    monkeypatch.setattr(f, "_reset_client", lambda why: resets.append(why))
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 11, 0))
    monkeypatch.setattr(f, "_HEAL", {"at": 0.0, "refresh_seen": 9e12})
    monkeypatch.setattr(f.fc, "_failed", lambda *a, **k: resets.append("fyers"))
    now = __import__("time").time()
    s = f._st("NIFTY")
    s["chain"] = {"2026-11-09": {"f": "2026-11-06T10:54:00", "fs": "fyers"}}
    s["nearest"] = "2026-11-09"
    s["changed_at"] = {"2026-11-09": now - 360}
    s["chain_at"] = {"2026-11-09": now - 360}                          # this copy went idle
    f._maybe_heal()
    assert resets == []


def test_log_never_runs_backwards_across_module_copies(tmpdir_fno, monkeypatch):
    """The same 09:45:58 event logged NSE's 09:44:49 reading after Fyers' 09:45:54: the idle
    copy's own last stamp was old. The floor is shared on sys, so a second state (a fresh
    _S here) still refuses an older reading."""
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 10, 5))
    monkeypatch.setattr(f, "_LOG_LAST", {})
    f.poll_chain("NIFTY", EXP, _Client([payload(ts="06-Nov-2026 10:03:00")]))
    p = f._path("chain", "NIFTY", dt.date(2026, 11, 6))
    n = len(p.read_text(encoding="utf-8").splitlines())
    monkeypatch.setattr(f, "_S", {})               # another copy: its own, stale state
    s = f._st("NIFTY")
    s["last_t"][EXP.isoformat()], s["log_fp"][EXP.isoformat()] = "2026-11-06T09:40:00", None
    moved = {("CE", 25000): 1500.0}
    f.poll_chain("NIFTY", EXP, _Client([payload(ts="06-Nov-2026 10:01:00", oi=moved)]))
    assert len(p.read_text(encoding="utf-8").splitlines()) == n


def test_cycle_prunes_expired_and_slows_on_holiday(tmpdir_fno, monkeypatch):
    calls = []
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 10, 11, 0))   # a holiday
    monkeypatch.setattr(f, "poll_expiries", lambda code, client=None: f._st(code).update(
        expiries=[dt.date(2026, 11, 17), dt.date(2026, 11, 23)], exp_at=9e12,
        exp_day=dt.date(2026, 11, 10)) or f._st(code)["expiries"])
    monkeypatch.setattr(f, "poll_chain", lambda code, e, client=None: calls.append((code, e))
                        or f._st(code)["chain_at"].__setitem__(e.isoformat(),
                                                               __import__("time").time()))
    monkeypatch.setattr(f, "poll_fut", lambda code, client=None: f._st(code).update(
        fut_at=__import__("time").time()))
    s = f._st("NIFTY")
    s["chain"] = {"2026-11-09": {"t": "2026-11-09T15:40:00"},
                  "2026-11-17": {"t": "2026-11-09T15:40:00"}}   # NSE still serving Monday
    f._cycle()
    assert "2026-11-09" not in s["chain"]                 # expired: out of memory
    # the nearest chain is a day old after 09:20 -> polled every 5 min, not every minute
    s["chain_at"]["2026-11-17"] = __import__("time").time() - 120
    calls.clear()
    f._cycle()
    assert ("NIFTY", dt.date(2026, 11, 17)) not in calls


def test_chain_log_dedupes_double_writer(tmpdir_fno):
    p = f._path("chain", "NIFTY", DAY)
    for t, x in (("2026-11-06T10:00:00", 1), ("2026-11-06T10:01:00", 2),
                 ("2026-11-06T10:00:00", 3)):
        f.im._append(p, {"t": t, "e": "2026-11-09", "x": x})
    rows = f.chain_log("NIFTY", DAY, "2026-11-09")
    assert [r["x"] for r in rows] == [3, 2]


def test_rupee_lines_use_one_index_level():
    """A pure index move with no position change must not move the ₹ lines."""
    rows = _session(10, drift=50.0)                       # index +450 pts, OI fixed below
    for r in rows:
        for k in r["k"]:
            k[1 + 3] = 100.0                              # CE doi constant
    df = f.frame(rows)
    ks = f.window([k[0] for k in rows[-1]["k"]], rows[0]["a"], 4)
    ss = f.session_series(df, rows, ks, lot=65)
    assert ss["calls"].dropna().nunique() == 1


# ── strike gap (user, 6 Nov: Nifty OI sits on the hundreds) ─────────────────────────────
def test_grid_and_listed_step():
    ks = [float(k) for k in range(24000, 26001, 50)]
    g = f.grid(ks, 100)
    assert g[:3] == [24000.0, 24100.0, 24200.0] and len(g) == 21
    assert f.grid(ks, None) == ks
    assert f.grid([24050.0, 24150.0], 100) == [24050.0, 24150.0]     # never an empty ladder
    assert f.listed_step(ks, 25000.0) == 50.0
    mid = [float(k) for k in range(13500, 14501, 25)]
    assert f.listed_step(mid, 14000.0) == 25.0
    assert f.on_grid(25000.0, 100) and not f.on_grid(25050.0, 100) and f.on_grid(1.0, None)


def test_ladder_and_headline_on_100_grid(monkeypatch):
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 5 / 252)
    row = f.compact(f.parse_chain(_b76_payload(spot=25030.0, F=25030.0), EXP))
    row.update(f.model_iv(row, EXP, dt.datetime(2026, 11, 6, 10)))
    ce, pe = f.row_sides(row)
    assert row["a"] == 25050.0                            # NSE's listed ATM
    atm = f.grid_atm(row, 100)
    assert atm == 25000.0                                 # 30 from 25,000 vs 70 from 25,100
    ks = f.window(f.grid(set(ce) & set(pe), 100), atm, 8)
    assert ks[0] == 24200.0 and ks[-1] == 25800.0 and len(ks) == 17
    assert all(k % 100 == 0 for k in ks)
    tab = f.ladder(row, None, ks, "iv", atm)
    assert tab.loc[tab["atm"], "Strike"].tolist() == [25000.0]
    assert tab["CE ΔIV"].dtype == float                   # NaN, never the word 'None'
    h = f.headline(row, None, ks, 100)
    assert h["atm"] == 25000.0
    assert h["straddle"] == pytest.approx(f._px(ce[25000.0]) + f._px(pe[25000.0]))


def test_session_series_straddle_on_grid():
    rows = _session(5)                                    # spot 25000..25020
    df = f.frame(rows)
    ks = f.window(f.grid([k[0] for k in rows[-1]["k"]], 100), 25000.0, 4)
    ss = f.session_series(df, rows, ks, lot=65, step=100)
    # payload premium = intrinsic + 50 (mid of a tight book): ATM 25,000 at every reading
    exp = [100.0 + (25000 + 5 * i - 25000) for i in range(5)]
    assert ss["straddle"].tolist() == pytest.approx(exp)


# ── test-data findings (Fyers 5-6 Nov import): stale prices at a gap open ──────────────
def test_untraded_contract_has_no_price():
    assert f._px({"ltp": 1345.5, "vol": 0.0}) is None            # 5 Nov Fin 26100 CE 09:15
    assert f._px({"ltp": 335.3, "vol": 66.0}) == 335.3
    assert f._px({"ltp": 9.0, "vol": 0.0, "bid": 99.0, "ask": 101.0}) == 100.0  # tight book


def test_model_row_without_forward_is_blank_not_nse(monkeypatch):
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 5 / 252)
    row = f.compact(f.parse_chain(_b76_payload(), EXP))
    for k in row["k"]:
        k[1 + 4] = 0.0                                   # no call traded, no book
        k[1 + 6] = k[1 + 7] = None
    m = f.model_iv(row, EXP, dt.datetime(2026, 11, 6, 9, 15))
    assert m == {}
    row.update(m or {"v": []})
    ce, pe = f.row_sides(row)
    assert f.iv_source(row) == "model"
    assert all(v["IV"] is None for v in ce.values())     # never NSE's 14.0 instead


def test_itm_side_iv_dropped_when_it_disagrees(monkeypatch):
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 5 / 252)
    j = _b76_payload(F=25000.0)
    for r in j["records"]["data"]:
        if r["strikePrice"] == 25300:                    # ITM put, stale: priced 40 rupees rich
            r["PE"]["lastPrice"] += 150
            r["PE"]["buyPrice1"] = r["PE"]["sellPrice1"] = 0
    row = f.compact(f.parse_chain(j, EXP))
    row.update(f.model_iv(row, EXP, dt.datetime(2026, 11, 6, 10)))
    ce, pe = f.row_sides(row)
    assert pe[25300.0]["IV"] is None and ce[25300.0]["IV"] == pytest.approx(18.0, abs=0.2)
    assert pe[24700.0]["IV"] == pytest.approx(18.0, abs=0.2)     # OTM side always kept
    assert ce[24700.0]["IV"] == pytest.approx(18.0, abs=0.2)     # consistent ITM kept


def test_baseline_is_each_strikes_first_valid_iv():
    def r(t, ivs):
        k = [[K, 10, 1, 100, 1, 5, None, None, None, 10, 1, 100, 1, 5, None, None, None]
             for K in (24900.0, 25000.0, 25100.0)]
        return {"t": t, "u": 25000.0, "a": 25000.0, "k": k,
                "v": [[K, ivs.get(K), ivs.get(K)] for K in (24900.0, 25000.0, 25100.0)]}
    rows = [r("2026-11-05T09:15:00", {}), r("2026-11-05T09:20:00", {25000.0: 14.0}),
            r("2026-11-05T09:28:00", {24900.0: 15.0, 25000.0: 13.0, 25100.0: 12.5})]
    b = f.baseline_iv(rows, [24900.0, 25000.0, 25100.0])
    assert b["CE"] == {25000.0: 14.0, 24900.0: 15.0, 25100.0: 12.5} and b["atm"] == 14.0
    tab = f.ladder(rows[-1], rows[0], [24900.0, 25000.0, 25100.0], "iv", 25000.0, b)
    assert tab.loc[tab.Strike == 25000.0, "CE ΔIV"].iloc[0] == pytest.approx(-1.0)


def test_fyers_import_converts_units_and_tags(tmp_path, monkeypatch):
    from eqbtst import index_fno_fyers as fy
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    monkeypatch.setattr(f, "_READ", {})
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 5 / 252)
    monkeypatch.setattr(fy, "_expiries", lambda code, day: [EXP])
    monkeypatch.setattr(fy, "_official", lambda code, day, e: pd.DataFrame(
        columns=["k", "s", "oi", "doi"]))
    recs, cds = [], []
    for i, ts in enumerate(pd.to_datetime(["2026-11-06 03:44:10", "2026-11-06 03:46:00",
                                           "2026-11-06 03:47:00"], utc=True)):
        for K in range(24000, 26001, 50):
            for side in ("CE", "PE"):
                recs.append(dict(ts=ts, symbol="NSE:NIFTY50-INDEX", strike=K, side=side,
                                 ltp=100.0 + i, ltpch=1.0, oi=65 * (1000 + i), oich=65 * i,
                                 volume=65 * (10 + i), delta=0.5, iv=15.0, expiry=0))
        cds.append(dict(ts=ts, symbol="NSE:NIFTY50-INDEX", resolution="1sec", close=25010.0))
    src = tmp_path / "src"
    src.mkdir()
    pd.DataFrame(recs).to_parquet(src / "2026-11-06_chain_snapshots.parquet")
    pd.DataFrame(cds).to_parquet(src / "2026-11-06_candles.parquet")
    res = fy.convert_day(dt.date(2026, 11, 6), src)
    rows = res["rows"]["NIFTY"]
    assert [r["t"][11:19] for r in rows] == ["09:16:00", "09:17:00"]   # 09:14 dropped, IST
    ce, _ = f.row_sides(rows[0])
    assert ce[25000.0]["oi"] == 1001 and ce[25000.0]["doi"] == 1 and ce[25000.0]["vol"] == 11
    assert all(r["src"] == "fyers" and "v" in r for r in rows)
    assert res["report"]["NIFTY"]["not_whole_lots_pct"] == 0


def test_fyers_only_through_the_chain_feed():
    """Since 10 Dec 2026 Fyers is the chain's primary feed — but only via fyers_chain (counted,
    budgeted, NSE fallback). index_fno itself never imports the broker layer directly."""
    import inspect
    import re
    src = inspect.getsource(f)
    assert "from . import fyers_chain as fc" in src
    assert not re.search(r"import\s+.*\blive\b|from\s+\.\s+import\s+.*\blive\b|fyers_apiv3", src)


# ── the page renders end to end (Streamlit AppTest, synthetic log) ─────────────────────
def test_page_renders_live_and_past(tmpdir_fno, monkeypatch):
    from streamlit.testing.v1 import AppTest
    now = dt.datetime(2026, 11, 6, 9, 50)
    monkeypatch.setattr(f, "_now", lambda: now)
    monkeypatch.setattr(f, "_lazy", f._lazy)      # the app below swaps it: put it back after
    monkeypatch.setattr(f, "ensure_poller", lambda: None)
    monkeypatch.setattr(f, "_claim", lambda: False)
    monkeypatch.setattr(f, "_lot", lambda *a: (65, "test"))
    monkeypatch.setattr(f, "sessions_left", lambda d, e: 1)
    rows = _session(30)
    for r in rows:
        f.im._append(f._path("chain", "NIFTY", DAY), r)
    for r in _session(10, start=dt.datetime(2026, 11, 5, 9, 16)):
        f.im._append(f._path("chain", "NIFTY", dt.date(2026, 11, 5)), r)
    fut = {"t": "2026-11-06T09:49:00", "s": 25100.0,
           "F": {"2026-11-23": [25150.0, 24900.0, 2e5, 5e3, 1e5]}}
    f.im._append(f._path("fut", "NIFTY", DAY), fut)
    f.im._write_json(tmpdir_fno / "latest_NIFTY.json", {
        "expiries": ["2026-11-09", "2026-11-17", "2026-11-23"],
        "chain": {"2026-11-09": rows[-1]}, "fut": fut})

    def app():
        import streamlit as st
        from eqbtst import index_fno
        # the held dropdowns open only on a click, which AppTest cannot replay: '_open_all'
        # stands in for it, so their widgets below are still exercised
        real = index_fno.__dict__.setdefault("_lazy_real", index_fno._lazy)
        index_fno._lazy = ((lambda st_, label, key: (st_.expander(label, expanded=True), True))
                           if st.session_state.get("_open_all") else real)
        index_fno.render_page(st)

    at = AppTest.from_function(app, default_timeout=60).run()
    assert not at.exception, at.exception
    assert not [e for e in at.error], [e.value for e in at.error]
    assert any("strikes — calls left" in e.label for e in at.expander)
    assert len(at.dataframe) >= 2
    # the index + expiry row above the 📊/🏆/⚡ boxes (user, 4 Dec 2026): a third expiry box,
    # its own key, following the top one; picking there moves the whole page
    boxes = {b.key: b for b in at.selectbox if b.key and b.key.startswith("if_exp_NIFTY")}
    top = next(k for k in boxes if not k.endswith("_twin") and "_twin_" not in k)
    # the grids' own twin is drawn only once their dropdown is opened (held, user 16 Dec
    # 2026: a closed box builds nothing); the one above the 📊 ranking is always there
    assert top + "_twin_alerts" in boxes and top + "_twin" not in boxes
    held = {e.label for e in at.expander}
    assert {"🟩🟥 CALLS / PUTS grids — who moved each strike, block by block",
            "📊 INDEX — points moved in each block, and the level",
            "📈 Calls vs puts in the ladder's strikes through the session",
            "📉 Strike by strike — calls vs puts through the session",
            "🟦 Where positions were opened and closed — by block (heatmap)",
            # held since 29 Dec 2026 (user: 'why its page getting much time to load')
            "📈 Index futures — OI through the day (build-up · covering · unwinding)",
            "🧮 Day total per strike and tug of war — who did what, added up",
            "🔁 Same grids counted BACK from the latest reading",
            "📊 Index futures — outlook by horizon (what the futures show now)",
            "🧾 Index options — outlook by horizon (who is buying / writing, by expiry)",
            "🕙 10:00 rest-of-day call — paper forward test (Nifty, Bank Nifty)",
            "🕯 Each strike — calls − puts OI change, and who moved it",
            # closed since 30 Dec 2026 (user)
            "📋 Strike table — who is in calls and puts at each strike",
            "🟩🟥 Index futures — who did what, block by block",
            "📊 Each strike — calls − puts OI change, small charts",
            "📊 Open interest now — calls and puts at each strike",
            "🌊 Volatility — IV, straddle, PCR and max pain",
            "📉 Futures premium and OI change through the session"} <= held
    # the two buttons drive other sections too: they stay in sight with the table shut
    assert {"if_dby_NIFTY", "if_dblk_NIFTY"} <= {x.key for x in at.segmented_control}
    assert not any("Max pain vs the index" in c.value for c in at.caption)
    assert any(x in held for x in ("🏆 Biggest blocks since the last expiry — cycle record",
                                   "📊 Rank every block today — top 5 / 10 / 20 / 50, whole day or hour by hour · 🏆 cycle record"))
    said = " ".join(m.value for m in at.markdown)
    assert "above 0 = more calls added" not in said
    assert "Tug of war" not in said and "who moved it" not in said and "Day total per strike" not in said
    # closed = nothing inside was built: none of their charts' captions is on the page
    assert not any("Each cell = contracts opened" in c.value for c in at.caption)
    assert boxes[top + "_twin_alerts"].value == boxes[top].value
    at.session_state["_open_all"] = True
    at.run()
    assert not at.exception, at.exception
    assert any("Each cell = contracts opened" in c.value for c in at.caption)   # built now
    assert any("Max pain vs the index" in c.value for c in at.caption)
    assert "above 0 = more calls added" in " ".join(m.value for m in at.markdown)
    assert any("Strike says" in d.value.columns for d in at.dataframe)
    said = " ".join(m.value for m in at.markdown)
    assert "Tug of war" in said and "who moved it" in said and "Day total per strike" in said
    assert "blocks ending at" in said and "Session:" in said
    bad = [c.value for c in at.caption if re.search(r"not shown: \w+(Error|Exception)", c.value)]
    assert not bad, bad
    assert top + "_twin" in {b.key for b in at.selectbox}                        # grids' twin
    pick = dt.date(2026, 11, 17)
    at.selectbox(key=top + "_twin_alerts").set_value(pick).run()
    at.run()
    assert not at.exception, at.exception
    assert at.selectbox(key=top).value == pick          # (no chain logged for it: no grids)
    at.selectbox(key=top).set_value(dt.date(2026, 11, 9)).run()
    assert not at.exception and at.selectbox(key=top + "_twin_alerts").value == dt.date(2026, 11, 9)
    # every metric shown, switches work
    at.segmented_control(key="if_mode_NIFTY").set_value("premium read").run()
    assert not at.exception
    at.segmented_control(key="if_metric_NIFTY").set_value("Volume per block").run()
    assert not at.exception
    at.segmented_control(key="if_pblk_NIFTY_v").set_value(60).run()
    assert not at.exception
    at.segmented_control(key="if_metric_NIFTY").set_value("Open interest").run()
    at.segmented_control(key="if_pblk_NIFTY").set_value("each reading").run()
    assert not at.exception
    at.segmented_control(key="if_pblk_NIFTY").set_value(30).run()
    assert not at.exception
    at.segmented_control(key="if_blk_NIFTY").set_value(60).run()
    assert not at.exception
    at.segmented_control(key="if_bmetric_NIFTY").set_value("Volume per 5 min").run()
    assert not at.exception
    at.segmented_control(key="if_dby_NIFTY").set_value("IV").run()
    assert not at.exception
    at.segmented_control(key="if_dblk_NIFTY").set_value(60).run()
    assert not at.exception
    at.segmented_control(key="if_dblk_NIFTY").set_value(5).run()
    assert not at.exception
    at.segmented_control(key="if_anchor2_NIFTY").set_value("live ATM").run()
    assert not at.exception
    at.select_slider(key="if_nside_NIFTY").set_value(20).run()
    assert not at.exception and not at.error
    for gap in ("listed", 50, 100, 200, "auto"):
        at.segmented_control(key="if_step_NIFTY").set_value(gap).run()
        assert not at.exception and not at.error, gap
    assert any("Best / Better / Good" in x.value for x in at.subheader)
    for m in ("Open interest", "Volume per block", "OI change"):
        at.segmented_control(key="if_bmetric_NIFTY").set_value(m).run()
        assert not at.exception and not at.error, m
    at.segmented_control(key="if_bbase_NIFTY").set_value("since this morning's first reading").run()
    assert not at.exception and not at.error
    # past session
    at.selectbox(key="if_day_NIFTY").set_value(dt.date(2026, 11, 5)).run()
    assert not at.exception and not at.error


def test_no_real_poller_from_tests_or_a_bare_import():
    """7 Nov 2026: test_core imports eqbtst.dashboard for a helper, and that import started
    BOTH real pollers -- NSE calls from a test run, the live writer locks taken from the
    running board, and a sweep thread that made test_index_mgmt flaky."""
    import pathlib
    import threading
    before = {t.name for t in threading.enumerate()}
    f.ensure_poller()
    f.im.ensure_poller()
    started = {t.name for t in threading.enumerate()} - before
    assert not {"eqbtst-index-fno", "eqbtst-index-mgmt"} & started
    src = (pathlib.Path(__file__).parent.parent / "eqbtst" / "dashboard.py").read_text(
        encoding="utf-8")
    i = src.index("if st.runtime.exists():")
    assert i < src.index("index_mgmt.ensure_poller()") and i < src.index("index_fno.ensure_poller()")


# ── strike buckets Best / Better / Good (user, 7 Nov 2026) ─────────────────────────────
def test_bucket_map_6_4_6_around_atm():
    ks = [float(k) for k in range(24200, 25801, 100)]          # 17 strikes, centre 25,000
    b = f.bucket_map(ks, 25000.0)
    best = sorted(k for k, v in b.items() if v == "Best")
    better = sorted(k for k, v in b.items() if v == "Better")
    good = sorted(k for k, v in b.items() if v == "Good")
    assert best == [float(k) for k in range(24700, 25301, 100)]  # ATM + 3 either side
    assert better == [24500.0, 24600.0, 25400.0, 25500.0]
    assert good == [24200.0, 24300.0, 24400.0, 25600.0, 25700.0, 25800.0]
    # narrower ladder: no Good; wider: everything past step 5 is Good
    assert set(f.bucket_map(ks[4:13], 25000.0).values()) == {"Best", "Better"}
    wide = [float(k) for k in range(23000, 27001, 100)]
    assert f.bucket_map(wide, 25000.0)[23000.0] == "Good"
    assert f.bucket_map([], 25000.0) == {}


def test_drill_strikes_keeps_two_strikes_beyond_the_days_extreme():
    # 23 Nov 2026: Nifty centre 25,900 (ladder 25,100-26,700), index fell to 25,356
    ks = [float(k) for k in range(25100, 26701, 100)]
    b = f.bucket_map(ks, 25900.0)
    best = [float(k) for k in range(25600, 26201, 100)]
    # two Best strikes still beyond the nearest one on both sides: unchanged
    assert f.drill_strikes(b, "Best", [25900, 25760, 26040]) == (best, [])
    # BEFORE the edge breaks: low nearest 25,700 leaves one strike under -> Better run added
    s, add = f.drill_strikes(b, "Best", [25900, 25700])
    assert add == [25400.0, 25500.0] and s == sorted(best + add)
    _, add = f.drill_strikes(b, "Best", [25900, 25660])
    assert add == [25400.0, 25500.0]
    # midway 25,750: the outer (lower) strike counts as nearest -> fires
    assert f.drill_strikes(b, "Best", [25750])[1] == [25400.0, 25500.0]
    # just under the edge: same Better run
    assert f.drill_strikes(b, "Best", [25900, 25590])[1] == [25400.0, 25500.0]
    # the real day: low 25,356 -> nearest 25,400, two beyond = down to 25,200
    _, add = f.drill_strikes(b, "Best", [25929, 25356, 25975])
    assert add == [25200.0, 25300.0, 25400.0, 25500.0]
    # high side mirrors: high nearest 26,100 -> 26,300 / 26,400; midway 26,050 -> higher strike
    assert f.drill_strikes(b, "Best", [25900, 26100])[1] == [26300.0, 26400.0]
    assert f.drill_strikes(b, "Best", [26050])[1] == [26300.0, 26400.0]
    # sticky (the low counts after the bounce), both sides, NaN/None ignored
    _, add = f.drill_strikes(b, "Best", [25900, 25356, 26260, None, float("nan")])
    assert add == [25200.0, 25300.0, 25400.0, 25500.0, 26300.0, 26400.0, 26500.0]
    # past the ladder: capped at its edge
    _, add = f.drill_strikes(b, "Best", [24000])
    assert add == [25100.0, 25200.0, 25300.0, 25400.0, 25500.0]
    # other buckets and empty readings: untouched
    assert f.drill_strikes(b, "Better", [24000])[1] == []
    assert f.drill_strikes(b, "Best", [None])[1] == []
    assert f.drill_strikes({}, "Best", [25000]) == ([], [])


def test_bucket_table_and_series_add_up():
    rows = _session(20)
    df = f.frame(rows)
    last = rows[-1]
    ks = f.window(f.grid([k[0] for k in last["k"]], 100), f.grid_atm(last, 100), 8)
    bmap = f.bucket_map(ks, f.grid_atm(last, 100))
    bt = f.bucket_table(last, rows[0], bmap, 65)
    ce, pe = f.row_sides(last)
    assert bt["Call OI"].sum() == pytest.approx(sum(ce[k]["oi"] for k in ks))
    assert bt["Put ΔOI"].sum() == pytest.approx(sum(pe[k]["doi"] for k in ks))
    best = bt.set_index("Bucket").loc["Best"]
    assert best["PCR"] == pytest.approx(best["Put OI"] / best["Call OI"])
    assert list(bt["Bucket"]) == ["Best", "Better", "Good"]
    # the bucket lines add up to the all-strikes line at every reading
    bs = f.bucket_series(df, bmap, 65)
    whole = f.session_series(df, rows, ks, 65)
    tot = bs.groupby("t")[["calls", "puts"]].sum()
    assert tot["calls"].to_numpy() == pytest.approx(whole["calls"].to_numpy())
    assert tot["puts"].to_numpy() == pytest.approx(whole["puts"].to_numpy())


def test_lean_words():
    assert f._lean(100, 300) == "🟢 put side heavier"
    assert f._lean(300, 100) == "🔴 call side heavier"
    assert f._lean(100, 105) == "⚪ balanced"
    assert f._lean(None, 5) == "—" and f._lean(0, 0) == "—"


def test_bucket_table_rupees_equal_the_lines_last_point():
    """Audit 7 Nov: the table used the live index level, the lines the first reading's, so on
    5 Nov Nifty Best said -78,435 Cr in the table and -77,744 Cr at the line's end."""
    rows = _session(20, drift=40.0)                       # the index moves +760 pts
    df = f.frame(rows)
    last = rows[-1]
    ks = f.window(f.grid([k[0] for k in last["k"]], 100), f.grid_atm(last, 100), 8)
    bmap = f.bucket_map(ks, f.grid_atm(last, 100))
    bt = f.bucket_table(last, rows[0], bmap, 65).set_index("Bucket")
    bs = f.bucket_series(df, bmap, 65)
    end = bs[bs["t"] == bs["t"].max()].set_index("bucket")["calls − puts"]
    for b in end.index:
        assert bt.loc[b, "Calls − puts ₹ Cr"] == pytest.approx(end[b])


def test_auto_gap_reaches_the_priced_move():
    """100 unless 8 x 100 falls short of the ATM straddle's move; then 200. Decided from the
    first COMPUTABLE straddle; 100 when none is."""
    def row(u, straddle, traded=True):
        k = []
        for K in range(int(u) - 2000, int(u) + 2001, 100):
            px = straddle / 2 if K == round(u / 100) * 100 else 10.0
            vol = 5.0 if traded else 0.0
            k.append([float(K), px, 0, 100, 1, vol, 15, None, None, px, 0, 100, 1, vol, 15, None, None])
        return {"t": "2026-11-05T09:20:00", "u": u, "a": round(u / 100) * 100, "k": k}
    assert f.auto_gap([row(25000.0, 250.0)])[0] == 100                 # Nifty: ±1.0%
    assert f.auto_gap([row(58000.0, 1450.0)])[0] == 200                # Bank monthly: ±2.5%
    assert f.auto_gap([row(58000.0, 600.0)])[0] == 100                 # Bank near expiry
    assert f.auto_gap([row(58000.0, 9000.0)])[0] == 200                # beyond: widest allowed
    assert f.auto_gap([row(58000.0, 1450.0, traded=False)]) [0] == 100  # untraded: default
    g, em, _ = f.auto_gap([row(58000.0, 1450.0, False), row(58000.0, 1450.0)])
    assert g == 200 and em == pytest.approx(2.5)                       # first computable
    assert f.auto_gap([], None)[0] == 100


# ── ladder + buckets fixed at the 09:15 OPEN (user, 7 Nov 2026) ─────────────────────────
def test_open_anchor_example_23780():
    """User's example: the index opens at 23,780 -> centre 23,800 -> 8 strikes either side on a
    100-point gap -> buckets decided from there for the day."""
    ks = [float(k) for k in range(22000, 25601, 50)]
    g = f.grid(ks, 100)
    centre = f.pick_atm(g, 23780.0)
    w = f.window(g, centre, 8)
    assert centre == 23800.0 and w[0] == 23000.0 and w[-1] == 24600.0 and len(w) == 17
    b = f.bucket_map(w, centre)
    assert [k for k in w if b[k] == "Best"] == [float(k) for k in range(23500, 24101, 100)]


def test_day_open_sources_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "_dcm_open", lambda code, day: None)
    monkeypatch.setattr(f.im, "DATA_DIR", tmp_path)
    day = dt.date(2026, 11, 6)
    r = lambda t, u, **kw: dict({"t": f"2026-11-06T{t}", "u": u}, **kw)  # noqa: E731
    # 1. NSE open stored by the writer wins, whatever the first reading says
    o, src = f.day_open("NIFTY", day, [r("09:16:47", 24399.0), r("10:00:00", 24450.0,
                                                                 o=24538.2, os="nse")])
    assert o == 24538.2 and "official" in src
    # 2. Index Management's same-day read (zero NSE calls)
    f.im._write_json(tmp_path / "latest_NIFTY.json", {"cash": {
        "ts": "2026-11-06T09:16:46", "index": {"open": 24538.2}}})
    assert f.day_open("NIFTY", day, [r("09:16:47", 24399.0)])[0] == 24538.2
    (tmp_path / "latest_NIFTY.json").unlink()
    # 3. first reading only when it IS the open (by 09:20)
    o, src = f.day_open("NIFTY", day, [r("09:16:47", 24399.0)])
    assert o == 24399.0 and "first reading" in src
    # 4. a late start is never passed off as the open
    o, src = f.day_open("NIFTY", day, [r("11:00:05", 24800.0)])
    assert o is None and "11:00" in src
    # yesterday's Index Management read does not count for today
    f.im._write_json(tmp_path / "latest_NIFTY.json", {"cash": {
        "ts": "2026-11-05T15:30:00", "index": {"open": 24378.05}}})
    assert f.day_open("NIFTY", day, [r("11:00:05", 24800.0)])[0] is None


def test_log_keeps_the_open_ladder_after_a_big_move():
    """Bank Nifty on a 200 gap: the open ladder reaches 1,600 points; after a 1,000-point run
    those strikes must still be logged."""
    ch = f.parse_chain(payload(spot=59000.0, lo=54000, hi=62000, step=100), EXP)
    ks = [k[0] for k in f.compact(ch)["k"]]
    assert 56200.0 not in ks                              # beyond 2,100 of today's ATM
    ks2 = [k[0] for k in f.compact(ch, anchor=58000.0)["k"]]
    assert {float(k) for k in range(56400, 59601, 200)} <= set(ks2)   # open 58,000 +-1,600


def test_writer_stamps_the_open_on_rows(tmpdir_fno, monkeypatch):
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 10, 0, 30))
    monkeypatch.setattr(f, "nse_open", lambda code, day, client=None: 24538.2)
    f.poll_chain("NIFTY", EXP, _Client([payload(ts="06-Nov-2026 10:00:00")]))
    row = f.chain_log("NIFTY", DAY, EXP.isoformat())[0]
    assert row["o"] == 24538.2 and row["os"] == "nse"
    # before 09:16 the open is not asked for
    monkeypatch.setattr(f, "_S", {})
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 9, 15, 20))
    assert f._day_open_writer("NIFTY", f._now()) is None


# ── time strip (user, 9 Nov: Index F&O lacked Index Management's clocks) ───────────────
def test_freshness_clocks_and_levels(monkeypatch):
    now = dt.datetime(2026, 11, 9, 10, 0, 41)
    latest = {"t": "2026-11-09T09:59:58", "f": "2026-11-09T10:00:31", "c": "2026-11-09T10:00:31"}
    fut = {"t": "2026-11-09T09:58:48", "f": "2026-11-09T10:00:05"}
    fr = f.freshness(latest, fut, [{"t": "2026-11-09T09:20:53"}], True, now)
    assert fr["chain_age"] == 43 and fr["chain_level"] == "ok" and fr["open"]
    assert fr["next_chain"] == pytest.approx(f.CHAIN_EVERY - 10)
    assert fr["next_fut"] == pytest.approx(f.FUT_EVERY - 36)
    assert fr["fut_level"] == "ok" and fr["log_from"] == "09:20" and fr["logged"] == 1
    # NSE's data was 5 min old when read (frozen feed) -> orange; 10 min -> red
    old = dict(latest, t="2026-11-09T09:55:00")
    assert f.freshness(old, fut, [], True, now)["chain_level"] == "warn"
    older = dict(latest, t="2026-11-09T09:50:00")
    assert f.freshness(older, fut, [], True, now)["chain_level"] == "stale"
    # 9 Nov false alarm: futures stamp 3 min 10 s old, but it was 66 s old when read 124 s
    # ago and the next read is due -> green, not orange
    fut2 = {"t": "2026-11-09T09:57:31", "f": "2026-11-09T09:58:37"}
    assert f.freshness(latest, fut2, [], True, now)["fut_level"] == "ok"
    # the writer died: last read 8 min ago -> red even though the data was fresh then
    dead = {"t": "2026-11-09T09:52:00", "f": "2026-11-09T09:52:40", "c": None}
    assert f.freshness(dead, fut, [], True, now)["chain_level"] == "stale"
    # after the bell, or a past session: grey, no next check
    shut = f.freshness(latest, fut, [], True, dt.datetime(2026, 11, 9, 16, 30))
    assert shut["chain_level"] == "closed" and shut["next_chain"] is None and not shut["open"]
    assert f.freshness(latest, fut, [], False, now)["chain_level"] == "closed"
    assert f.freshness({}, None, [], True, now)["chain_level"] == "none"


def test_chain_error_logged_once_an_hour(tmpdir_fno, monkeypatch):
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 9, 10, 0))
    bad = _Client([{"records": {"data": [{"strikePrice": 27000, "expiryDates": "29-Dec-2026",
                                          "CE": _side(27000, 27200, True)}]}}])
    for _ in range(3):
        assert not f.poll_chain("FINNIFTY", dt.date(2026, 12, 29), bad)
    log = (tmpdir_fno / "errors.log").read_text(encoding="utf-8")
    assert log.count("FINNIFTY 2026-12-29") == 1


def test_panel_titles_carry_level_and_change():
    """9 Nov: on one shared axis the bucket PCRs (0.47 / 0.72 / 1.32) were flat lines; each
    bucket now gets its own panel and the header says the level and the change."""
    idx = pd.to_datetime(["2026-11-09 09:20", "2026-11-09 10:00", "2026-11-09 11:00"])
    wide = pd.DataFrame({"Best": [0.46, 0.50, 0.47], "Good": [1.26, np.nan, 1.32],
                         "Better": [np.nan, np.nan, np.nan]}, index=idx)
    t = f.panel_titles(wide)
    assert t["Best"] == "Best · 0.47 now · +0.01 since 09:20"
    assert t["Good"] == "Good · 1.32 now · +0.06 since 09:20"
    assert t["Better"] == "Better"


def test_index_column_marks_one_bucket_and_distances():
    ks = list(range(24300, 26000, 100))                 # 17 strikes, centre 25,100
    bmap = f.bucket_map(ks, 25100)
    w = f.spot_vs_buckets(25312.4, bmap)               # nearest 25,300 -> Best
    assert w["Best"] == "◀ index here"
    assert w["Better"].startswith("188 pts up to 25,500")
    assert w["Good"].startswith("388 pts up to 25,700")
    w = f.spot_vs_buckets(25460, bmap)                 # nearest 25,500 -> Better
    assert w["Better"] == "◀ index here" and "down to 25,400" in w["Best"]
    assert sum(v == "◀ index here" for v in f.spot_vs_buckets(25450, bmap).values()) == 1
    w = f.spot_vs_buckets(26100, bmap)                 # off the ladder: no bucket holds it
    assert "◀ index here" not in w.values() and w["Good"].startswith("⚠ index past the ladder")
    assert set(f.spot_vs_buckets(None, bmap).values()) == {"—"}


def test_blocks_count_from_0915():
    t = pd.Series(pd.to_datetime(["2026-11-10 09:15:00", "2026-11-10 10:14:59",
                                  "2026-11-10 10:15:00", "2026-11-10 15:29:00"]))
    assert [x.strftime("%H:%M") for x in f.block_start(t, 60)] == ["09:15", "09:15", "10:15",
                                                                   "15:15"]
    assert [x.strftime("%H:%M") for x in f.block_start(t, 30)] == ["09:15", "09:45", "10:15",
                                                                   "15:15"]


def test_volume_blocks_keep_opening_trades_and_sum_to_day():
    rows = _session(70)                                # 09:16 .. 10:25, cumulative 1,000/min
    df = f.frame(rows)
    p = f.strike_panels(df, [25000.0], "Volume per block", 60)
    pe = p[p["side"] == "PE"].set_index("t")["v"]
    # first hour 09:15-10:15 includes the 09:15-09:16 trades of the first reading
    assert pe.iloc[0] == 59_000 and pe.iloc[1] == 11_000 and pe.sum() == 70_000
    # a late start (first reading 10:40) must NOT dump the whole morning into one bar
    late = f.frame(_session(30, start=dt.datetime(2026, 11, 6, 10, 40)))
    q = f.strike_panels(late, [25000.0], "Volume per block", 60)
    assert q[q["side"] == "PE"]["v"].sum() == 29_000


def test_level_blocks_take_last_reading_of_each_block():
    rows = _session(40)                                # 09:16 .. 09:55
    df = f.frame(rows)
    p = f.strike_panels(df, [25000.0], "Open interest", 15)
    pe = p[p["side"] == "PE"].sort_values("t")
    # blocks 09:15 / 09:30 / 09:45: last readings 09:29, 09:44, 09:55 (still running = now)
    assert [x.strftime("%H:%M") for x in pe["t"]] == ["09:29", "09:44", "09:55"]
    assert pe["v"].iloc[-1] == 1000.0 + 100 * 39
    raw = f.strike_panels(df, [25000.0], "Open interest")
    assert len(raw[raw["side"] == "PE"]) == 40


def test_index_domain_is_the_days_own_range():
    t = pd.date_range("2026-11-09 09:16", periods=4, freq="min")
    s = pd.Series([24950.0, 25000.0, 25110.0, 25008.0], index=t)
    lo, hi = f.index_domain(s, 25076.4)
    assert 24930 < lo < 24950 and 25110 < hi < 25130          # not a 1,000-point axis
    lo, hi = f.index_domain(pd.Series([25000.0] * 3, index=t[:3]))
    assert hi - lo == pytest.approx(25000 * 0.001 * 1.16)     # flat day still has room
    assert f.index_domain(pd.Series(dtype=float)) is None


def test_build_state_four_quadrants_and_side_lean():
    bs = f.build_state
    assert bs("CE", 500, 10, 10_000) == ("Long build-up", 1)
    assert bs("CE", 500, -10, 10_000) == ("Short build-up", -1)       # call writing = bearish
    assert bs("CE", -500, 10, 10_000) == ("Short covering", 1)
    assert bs("CE", -500, -10, 10_000) == ("Long unwinding", -1)
    assert bs("PE", 500, 10, 10_000) == ("Long build-up", -1)         # put buying = bearish
    assert bs("PE", 500, -10, 10_000) == ("Short build-up", 1)        # put writing = bullish
    assert bs("PE", -500, 10, 10_000) == ("Short covering", -1)
    assert bs("PE", -500, -10, 10_000) == ("Long unwinding", 1)
    assert bs("CE", 100, 10, 10_000) == ("Quiet", 0)                  # 1% < 2% floor
    assert bs("CE", 500, 0.3, 10_000, "IV") == ("Unclear", 0)          # IV move under band
    assert bs("CE", 500, None, 10_000) == (None, 0)
    assert bs("CE", 500, float("nan"), 10_000) == (None, 0)


def test_strike_states_blocks_sum_to_days_change():
    rows = _session(40)
    df = f.frame(rows)
    st_ = f.strike_states(df, [25000.0], 15)
    pe = st_[st_["side"] == "PE"]
    assert len(pe) == 3 and pe["d_oi"].sum() == pytest.approx(100 + 100 * 39)
    assert set(pe["state"]) <= set(f.STATE_CODE)
    bb = f.bull_bear(st_)
    assert list(bb.columns) == ["block", "bull", "bear", "net"] and len(bb) == 3
    assert (bb["net"] == bb["bull"] - bb["bear"]).all()


def test_drill_table_rows_low_to_high_with_markers():
    rows = _session(10)
    df = f.frame(rows)
    ks = [24900.0, 25000.0, 25100.0]
    tab = f.drill_table(rows[-1], df, ks, 25000.0, "premium", 25010.0)
    assert list(tab["Strike"]) == ["24,900", "25,000 ★ ◀ index", "25,100"]
    # by number, not by text or by the order given ("9,950" < "10,000"); each row keeps its
    # own strike's numbers
    mix = f.drill_table(rows[-1], df, [25100.0, 9950.0, 24900.0, 10000.0], 25000.0)
    assert list(mix["Strike"]) == ["9,950", "10,000", "24,900", "25,100"]
    ce, pe = f.row_sides(rows[-1])
    for K, r in zip((24900.0, 25000.0, 25100.0), tab.to_dict("records")):
        assert r["Call OI"] == ce[K]["oi"] and r["Put OI"] == pe[K]["oi"]
    for c in ("Call state", "Put state", "Strike says", "Calls − puts ΔOI", "Put Δ premium"):
        assert c in tab.columns
    tiv = f.drill_table(rows[-1], df, ks, 25000.0, "IV", 25010.0)
    assert "Put Δ IV" in tiv.columns
    r = tiv[tiv["Strike"].str.startswith("25,000")].iloc[0]
    assert r["Put Δ IV"] == pytest.approx(-0.9)                    # 16.0 -> 15.1


def test_every_strike_view_runs_low_to_high():
    """One order on the whole page (user, 1 Dec 2026): small panels, heatmap, OI profile and
    the 17-strike table, whatever order the strikes arrive in, by number and not by text."""
    specs = []

    class S:
        def altair_chart(self, ch, **k):
            specs.append(ch.to_dict())

        caption = markdown = lambda self, *a, **k: None
    ks = [10100.0, 9950.0, 10000.0]
    t = pd.Timestamp("2026-11-06 09:30")
    long = pd.DataFrame([dict(t=t + pd.Timedelta(minutes=m), K=k, side=sd, v=1.0 + m)
                         for k in ks for sd in ("CE", "PE") for m in (0, 1)])
    f._panels_chart(S(), long, ks, 10000.0, next(iter(f.METRICS)), False)
    f._heatmap(S(), pd.DataFrame([dict(block=t, K=k, side=sd, chg=5.0)
                                  for k in ks for sd in ("CE", "PE")]), ks, 10000.0, 15)
    live = {k: dict(oi=100.0, doi=10.0) for k in ks}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(f, "row_sides", lambda row: (live, live))
        f._profile(S(), {"a": 10000.0}, ks)
    assert len(specs) == 3
    orders = [specs[0]["facet"]["sort"]] + [
        x["spec"]["encoding"]["y"]["sort"] for x in specs[1:]]
    for o in orders:
        assert [v.split(" ")[0] for v in o] == ["9,950", "10,000", "10,100"]
        assert "★" in o[1]
    # the order names every label the data uses, or Vega would append strays at the end
    for x, o in zip(specs, orders):
        assert {r["strike"] for d in x["datasets"].values() for r in d} <= set(o)
    assert list(f.ladder(_session(2)[-1], None, f.window([24900.0, 25000.0, 25100.0], 25000.0),
                         "iv")["Strike"]) == [24900.0, 25000.0, 25100.0]


def test_strike_says_same_state_both_sides():
    assert f._strike_says(-1, 1, "Short build-up", "Short build-up").startswith(
        "⚪ writers on both sides")
    assert f._strike_says(1, -1, "Long build-up", "Long build-up").startswith("⚪ buyers")
    assert f._strike_says(1, 1, "Long build-up", "Short build-up") == "🟢 bullish (both sides)"
    assert f._strike_says(-1, 0, "Short build-up", "Quiet") == "🔴 leaning bearish"
    assert f._strike_says(0, 0, "Quiet", "Quiet") == "⚪ quiet"


def _smile_df(spots, extra=None):
    """Sticky-moneyness smile IV_K = 20 - 0.002 (K - S): an index move alone re-prices every
    strike along the smile with nobody trading. `extra` = {(t_index, K): vol pts added}."""
    recs = []
    for i, S in enumerate(spots):
        t = pd.Timestamp("2026-11-09 09:20") + pd.Timedelta(minutes=i)
        for K in (24800.0, 24900.0, 25000.0, 25100.0, 25200.0):
            iv = 20 - 0.002 * (K - S) + (extra or {}).get((i, K), 0.0)
            for side in ("CE", "PE"):
                recs.append(dict(t=t, u=S, a=25000.0, K=K, side=side, ltp=100.0, chg=1.0,
                                 oi=10_000.0 + 500 * i, doi=500.0 * (i + 1),
                                 vol=1000.0 * (i + 1), iv=iv, bid=99.0, ask=101.0, IV=iv))
    return pd.DataFrame(recs)


def test_iv_pressure_removes_the_slide_along_the_smile():
    df = _smile_df([25000, 25050, 25100])                  # index +100, no one trades vol
    raw = df[(df.K == 25000) & (df.side == "CE")]["IV"]
    assert raw.iloc[-1] - raw.iloc[0] == pytest.approx(0.2)   # raw IV says 'buyers'
    p = f.iv_pressure(df).dropna()
    assert p.abs().max() == pytest.approx(0.0, abs=1e-9)   # pressure: nothing
    df2 = _smile_df([25000, 25050, 25100], {(2, 25000.0): 0.6})
    p2 = f.iv_pressure(df2)
    assert p2.loc[(pd.Timestamp("2026-11-09 09:22"), 25000.0, "CE")] > 0.5


def test_strike_states_iv_uses_pressure_and_reports_volume():
    df = _smile_df([25000, 25050, 25100])
    st_ = f.strike_states(df, [25000.0], 15, "IV")
    r = st_[st_["side"] == "CE"].iloc[0]
    assert r["state"] == "Unclear"                          # slide alone is not buying
    assert r["vol"] == 3000.0 and r["fresh"] == pytest.approx(r["d_oi"] / 3000.0)
    tab = f.drill_table({"t": "x", "k": []}, df, [25000.0], 25000.0, "IV", 25100.0)
    assert "Call volume" in tab.columns and "Call fresh %" in tab.columns


def test_day_flow_adds_up_who_did_it():
    st_ = pd.DataFrame([
        dict(block=1, K=25000.0, side="CE", d_oi=500.0, state="Long build-up", lean=1),
        dict(block=2, K=25000.0, side="CE", d_oi=-200.0, state="Long unwinding", lean=-1),
        dict(block=3, K=25000.0, side="CE", d_oi=300.0, state="Long build-up", lean=1),
        dict(block=1, K=25000.0, side="PE", d_oi=400.0, state="Short build-up", lean=1),
        dict(block=2, K=25000.0, side="PE", d_oi=50.0, state="Quiet", lean=0)])
    g = f.day_flow(st_).set_index(["side", "word"])
    assert g.loc[("CE", "Buyers in"), "v"] == 800 and g.loc[("CE", "Buyers out"), "v"] == 200
    assert g.loc[("CE", "Buyers out"), "signed"] == -200
    assert g.loc[("PE", "Writers in"), "signed"] == 400                # put writing = up
    assert ("PE", "·") not in g.index                                  # quiet left out


def test_prev_close_reads_index_mgmt_same_day(tmp_path, monkeypatch):
    monkeypatch.setattr(f.im, "DATA_DIR", tmp_path)
    (tmp_path / "latest_NIFTY.json").write_text(json.dumps({"cash": {
        "ts": "2026-11-11T12:24:33", "index": {"last": 25330.05, "prev": 25044.65}}}),
        encoding="utf-8")
    assert f.prev_close("NIFTY", dt.date(2026, 11, 11)) == 25044.65


def test_check_label_rules():
    cl = f.check_label
    V = 100_000
    assert cl("Long build-up", 5_000, V, 0.9, False)[0].startswith("✅")         # paid up
    assert cl("Long build-up", 5_000, V, -0.9, False)[1] == "Short build-up"    # IV says writing
    assert cl("Short build-up", 5_000, V, -0.9, False)[0].startswith("✅")
    assert cl("Short covering", -5_000, V, 0.9, False)[0].startswith("✅")
    assert cl("Long unwinding", -5_000, V, 0.9, False)[1] == "Short covering"
    assert cl("Long build-up", 5_000, V, 0.2, False)[0] == "≈ index move only"
    assert cl("Long build-up", 5_000, V, 0.9, False, band=1.5)[0].startswith("≈ inside")
    assert cl("Long build-up", 1_000, V, 0.9, False)[0].startswith("≈ churn")   # 1% of volume
    assert cl("Long build-up", 500, 2_000, 0.9, False)[0].startswith("— too thin")
    assert cl("Long build-up", 5_000, V, 0.9, True)[0].startswith("— not checked")
    assert cl("Long build-up", 5_000, V, None, False)[0] == "— no IV to check"
    assert cl("Quiet", 5_000, V, 0.9, False) == ("—", None)


def test_day_check_removes_slide_and_chain_move():
    # sticky-moneyness smile, index +100 and the WHOLE surface 1 pt cheaper; one strike paid up
    def row(S, shift, bump=None):
        k = []
        for K in range(24600, 25501, 100):
            iv = 20 - 0.002 * (K - S) + shift + ((bump or {}).get(K, 0.0))
            ce = [100.0, 1.0, 1000.0, 10.0, 50_000.0, iv, 99.0, 101.0]
            pe = [100.0, -1.0, 1000.0, 10.0, 50_000.0, iv, 99.0, 101.0]
            k.append([float(K), *ce, *pe])
        return {"t": "2026-11-11T10:00:00", "u": float(S), "a": 25000.0, "e": "2026-11-17", "k": k}
    base, now = row(25000, 0.0), row(25100, -1.0, {25000: 1.2})
    chk = f.day_check(pd.DataFrame(), now, base)
    assert chk["base"] == "close" and chk["common"] == pytest.approx(-1.0, abs=1e-6)
    own, rel = chk["by"][("CE", 25000.0)]
    assert rel == pytest.approx(1.2, abs=1e-6)                      # only the bump is left
    assert abs(chk["by"][("CE", 25300.0)][1]) < 1e-6


def test_close_base_only_previous_session(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "load_close", lambda code, d: (
        {"chain": {"2026-11-17": {"u": 1.0, "v": [[1, 2, 3]]}}} if d == dt.date(2026, 11, 6)
        else {}))
    monkeypatch.setattr(f, "prev_session", lambda code, d: dt.date(2026, 11, 9))
    # the newest snapshot is from 6 Nov but the previous session was 9 Nov: no base
    assert f.close_base("NIFTY", dt.date(2026, 11, 11), "2026-11-17") is None
    monkeypatch.setattr(f, "prev_session", lambda code, d: dt.date(2026, 11, 6))
    assert f.close_base("NIFTY", dt.date(2026, 11, 11), "2026-11-17") is not None


def test_day_check_uses_forward_when_both_rows_have_it():
    def row(S, F, shift=0.0):
        k = []
        for K in range(24600, 25501, 100):
            iv = 20 - 0.002 * (K - F) + shift
            leg = [100.0, 1.0, 1000.0, 10.0, 50_000.0, iv, 99.0, 101.0]
            k.append([float(K), *leg, *leg])
        return {"t": "2026-11-11T10:00:00", "u": float(S), "F": float(F), "a": 25000.0,
                "e": "2026-11-17", "k": k}
    # spot moved +60 but the forward +100: the smile slid with the FORWARD, nothing else
    chk = f.day_check(pd.DataFrame(), row(25060, 25100), row(25000, 25000))
    assert max(abs(v[0]) for v in chk["by"].values()) < 1e-6


def test_net_driver_level_and_who_moved_it():
    S = pd.DataFrame([
        # block 1: calls +500 (writers in, bearish), puts +100 (writers in, bullish)
        dict(K=25000.0, block=1, side="CE", d_oi=500.0, state="Short build-up", lean=-1),
        dict(K=25000.0, block=1, side="PE", d_oi=100.0, state="Short build-up", lean=1),
        # block 2: calls +50, puts -400 (buyers out, bullish) -> puts drove it
        dict(K=25000.0, block=2, side="CE", d_oi=50.0, state="Quiet", lean=0),
        dict(K=25000.0, block=2, side="PE", d_oi=-400.0, state="Long unwinding", lean=1),
        # block 3: only calls logged
        dict(K=25000.0, block=3, side="CE", d_oi=-100.0, state="Long unwinding", lean=-1)])
    nd = f.net_driver(S).set_index("block")
    assert list(nd["level"]) == [400.0, 850.0, 750.0]                 # cumulative calls − puts
    assert nd.loc[1, "side"] == "CE" and nd.loc[1, "lean"] == -1 and nd.loc[1, "code"] == "CW+"
    assert nd.loc[2, "side"] == "PE" and nd.loc[2, "lean"] == 1 and nd.loc[2, "code"] == "PB−"
    assert nd.loc[3, "dP"] == 0.0 and nd.loc[3, "side"] == "CE"       # missing side counts zero
    assert f.net_driver(pd.DataFrame()).empty


def _cells(blocks, big=None, oi=100_000.0):
    """A ladder of 17 strikes x 2 sides: every cell changes 500 contracts, except `big`
    = {(block_index, K, side): d_oi}."""
    recs = []
    t0 = pd.Timestamp("2026-11-11 09:15")
    for i in range(blocks):
        b = t0 + pd.Timedelta(minutes=15 * i)
        for K in range(24300, 26000, 100):
            for side in ("CE", "PE"):
                d = (big or {}).get((i, float(K), side), 500.0)
                recs.append(dict(block=b, t=b + pd.Timedelta(minutes=14), K=float(K),
                                 side=side, oi=oi, d_oi=d, d_px=1.0, d_iv=np.nan, vol=5000.0,
                                 fresh=0.1, state="Long build-up" if d > 0 else "Long unwinding",
                                 lean=(1 if d > 0 else -1) if side == "CE" else
                                 (-1 if d > 0 else 1)))
    return pd.DataFrame(recs)


def test_unusual_blocks_flags_only_the_outsized_change():
    st_ = _cells(6, {(0, 25000.0, "CE"): 90_000.0,          # first block: overnight, never judged
                     (3, 25200.0, "PE"): 40_000.0,          # 80x the ladder's blocks, 2.4% of put OI
                     (4, 25200.0, "PE"): -25_000.0,         # takes most of it back
                     (4, 24300.0, "CE"): 900.0})            # 1.8x: nothing
    al = f.unusual_blocks(st_, 15)
    assert [(r.K, r.side) for r in al.itertuples()] == [(25200.0, "PE"), (25200.0, "PE")]
    r = al.iloc[0]
    assert r["ratio"] == pytest.approx(80.0) and r["share"] == pytest.approx(40_000 / 1.7e6)
    assert bool(r["undone"]) is True and bool(al.iloc[1]["undone"]) is False
    lines = f.alert_lines(al, 25100.0, None, False)
    assert lines[0].startswith("▪ **10:15 · 25,200 · put OI -25,000** → can't tell who")   # newest first
    assert "half taken back next block" in lines[1] and "80× the day's big blocks" in lines[1]
    assert "block still running" in f.alert_lines(al, 25100.0, al["block"].max(), False)[0]
    assert "expiry day" not in f.alert_lines(al, 25100.0, None, True)[0]   # 10:15: not settling
    late = al.copy()
    late["block"] = pd.Timestamp("2026-11-11 14:30")
    assert "expiry day: " in f.alert_lines(late, 25100.0, None, True)[0]


def test_unusual_blocks_needs_a_baseline_and_skips_gaps_and_thin_wings():
    assert f.unusual_blocks(_cells(2, {(1, 25000.0, "CE"): 90_000.0}), 15).empty   # no yardstick
    g = _cells(6, {(3, 25000.0, "CE"): 40_000.0})
    g.loc[(g["block"] == g["block"].unique()[3]) & (g["K"] == 25000.0) & (g["side"] == "CE"),
          "t"] += pd.Timedelta(minutes=45)                   # that reading came after a hole
    assert f.unusual_blocks(g, 15).empty
    thin = _cells(6, {(3, 24300.0, "PE"): 9_000.0}, oi=100_000.0)   # 18x but 0.5% of put OI
    assert f.unusual_blocks(thin, 15).empty
    assert f.unusual_blocks(pd.DataFrame(), 15).empty


def test_block_span_labels_start_to_end_and_marks_first_and_running():
    b = pd.to_datetime(["2026-11-13 09:15", "2026-11-13 13:15", "2026-11-13 15:15"])
    s = f.block_span(b, 15, b[0], b[2])
    assert list(s) == ["09:15–09:30 · from yesterday's close", "13:15–13:30", "15:15–15:30 · so far"]
    assert list(f.block_span(b, 60)) == ["09:15–10:15", "13:15–14:15", "15:15–15:30"]
    assert "12:15–12:30" in f.alert_lines(
        pd.DataFrame([dict(block=pd.Timestamp("2026-11-13 12:15"), t=None, K=25100.0, side="CE",
                           d_oi=50_000.0, state="Long build-up", lean=1, ratio=7.0,
                           typical=7_000.0, share=0.03, gap=False, undone=False)]),
        25200.0, None, False, 15)[0]


def test_block_start_counted_back_from_an_anchor():
    t = pd.to_datetime(["2026-11-13 09:16", "2026-11-13 13:13", "2026-11-13 13:14",
                        "2026-11-13 13:28"])
    a = pd.Timestamp("2026-11-13 13:28")
    s = list(f.block_start(t, 15, a))
    assert s[3] == a - pd.Timedelta(minutes=15)                 # (13:13, 13:28] = last 15 min
    assert s[2] == a - pd.Timedelta(minutes=15) and s[1] == a - pd.Timedelta(minutes=30)
    assert s[0] == a - pd.Timedelta(minutes=17 * 15)            # 09:13–09:28 holds 09:16
    rows = _session(40)
    df = f.frame(rows)
    fwd = f.strike_states(df, [25000.0], 15)
    back = f.strike_states(df, [25000.0], 15, "premium", df["t"].max())
    pe_f, pe_b = fwd[fwd["side"] == "PE"], back[back["side"] == "PE"]
    assert pe_f["d_oi"].sum() == pytest.approx(pe_b["d_oi"].sum())   # same day's change
    assert (pe_b["block"].max() + pd.Timedelta(minutes=15)) == df["t"].max()


def test_rewind_cuts_the_log_at_the_minute_and_steps_five_minutes():
    rows = [{"t": f"2026-11-13T{hm}:30"} for hm in ("09:15", "09:16", "13:09", "13:10", "13:11")]
    assert f.rewind(rows, "latest") is rows
    assert [r["t"][11:16] for r in f.rewind(rows, "13:10")] == ["09:15", "09:16", "13:09", "13:10"]
    assert f.rewind(rows, "09:00") == []
    # ◀ from latest lands on the last 5-min stamp at or before the latest reading
    assert f.rewind_step("latest", -1, "13:11") == "13:10"
    assert f.rewind_step("13:10", -1, "13:11") == "13:05"
    assert f.rewind_step("09:15", -1, "13:11") == "09:15"          # floor
    assert f.rewind_step("13:10", +1, "13:11") == "latest"         # past the end = latest
    assert f.rewind_step("13:05", +1, "13:11") == "13:10"
    assert f.rewind_step("latest", +1, "13:11") == "latest"
    assert f.rewind_step("14:30", -1, "13:11") == "13:10"         # beyond the data: snap back
    assert f.rewind_step("14:30", +1, "13:11") == "latest"
    assert f.REWIND_STAMPS[1] == "09:15" and f.REWIND_STAMPS[-1] == "15:30"


def test_fut_blocks_count_from_yesterday_and_sum_to_the_day():
    # near month 23 Nov, next 29 Dec; readings every ~2 min across two 15-min blocks
    def row(hm, ltp, oi, doi, vol, ltp2=25300.0, oi2=20000.0, doi2=0.0, d="2026-11-11"):
        return {"t": f"{d}T{hm}:00", "s": ltp - 100,
                "F": {"2026-11-23": [ltp, 25000.0, oi, doi, vol],
                      "2026-12-29": [ltp2, 25280.0, oi2, doi2, 1000.0]}}
    rows = [row("09:16", 25050.0, 100000.0, 1000.0, 5000.0),
            row("09:28", 25080.0, 100400.0, 1400.0, 9000.0),     # last of block 09:15
            row("09:31", 25040.0, 100900.0, 1900.0, 11000.0),
            row("09:44", 25010.0, 101000.0, 2000.0, 14000.0)]    # last of block 09:30
    fb = f.fut_blocks(rows, 15, dt.date(2026, 11, 11))
    near = fb[fb["near"]].set_index("block")
    b1, b2 = pd.Timestamp("2026-11-11 09:15"), pd.Timestamp("2026-11-11 09:30")
    assert near.loc[b1, "d_oi"] == 1400 and near.loc[b1, "d_px"] == 80      # from yesterday
    assert near.loc[b2, "d_oi"] == 600 and near.loc[b2, "d_px"] == -70
    assert near["d_oi"].sum() == 2000                                        # = day's change
    # last reading to last reading, like OI (18 Dec 2026): 09:28's 9,000 → 09:44's 14,000;
    # first-to-last inside the block (14,000 − 11,000) dropped the 09:28-09:31 trades
    assert near.loc[b1, "vol"] == 9000 and near.loc[b2, "vol"] == 14000 - 9000
    assert near.loc[b1, "state"] == "Long build-up" and near.loc[b1, "lean"] == 1
    assert near.loc[b2, "state"] == "Short build-up" and near.loc[b2, "lean"] == -1
    # quiet / flat floors
    assert f.fut_block_state(30, 50, 25000, 100000) == "Quiet"                # 0.05% of OI
    assert f.fut_block_state(2, 500, 25000, 100000) == "Unclear"              # price flat
    assert f.fut_block_state(-30, -500, 25000, 100000) == "Long unwinding"
    # roll window (1 session to expiry): near loses OI while next gains -> both 'Roll'
    rows_r = [row("09:16", 25050.0, 100000.0, -100.0, 5000.0, oi2=20000.0, doi2=100.0,
                  d="2026-11-20"),
              row("09:29", 25050.0, 100000.0, -100.0, 5000.0, oi2=20000.0, doi2=100.0,
                  d="2026-11-20"),
              row("09:31", 25080.0, 99000.0, -1100.0, 9000.0, oi2=21500.0, doi2=1600.0,
                  d="2026-11-20")]
    fr = f.fut_blocks(rows_r, 15, dt.date(2026, 11, 20))
    assert set(fr[fr["block"] == pd.Timestamp("2026-11-20 09:30")]["state"]) == {"Roll"}
    assert f.fut_blocks([], 15).empty


def test_session_coverage_counts_silences_and_names_the_holes(tmp_path, monkeypatch):
    import json as _json
    day = dt.date(2026, 11, 13)

    def at(h, m, s=0):
        return f"2026-11-13T{h:02d}:{m:02d}:{s:02d}"

    full = [at(h, m) for h in range(9, 16) for m in range(60) if (9, 15) <= (h, m) < (15, 30)]
    c = f.session_coverage(full, day)
    assert c["pct"] == 100.0 and c["holes"] == [] and c["first"] == "09:15" and c["last"] == "15:29"
    # a 30-minute silence 11:00-11:30 loses 30 - 3 = 27 of 375 minutes
    holed = [x for x in full if not (at(11, 0) < x < at(11, 30))]
    c = f.session_coverage(holed, day)
    assert c["pct"] == round(100 * (1 - 27 / 375), 1) and c["holes"] == [["11:00", "11:30", 30]]
    # late start and early stop are holes too
    c = f.session_coverage([x for x in full if at(9, 45) <= x <= at(14, 45)], day)
    assert [h[:2] for h in c["holes"]] == [["09:15", "09:45"], ["14:45", "15:30"]]
    assert c["pct"] == round(100 * (1 - (27 + 42) / 375), 1)
    # a 4-minute step loses a minute but is not named
    c = f.session_coverage([x for x in full if not (at(10, 0) < x < at(10, 4))], day)
    assert c["pct"] == round(100 * (1 - 1 / 375), 1) and c["holes"] == []
    # nothing logged; other days' and after-hours stamps do not count
    assert f.session_coverage([], day)["pct"] == 0.0
    assert f.session_coverage(["2026-11-12T10:00:00", at(16, 0)], day)["n"] == 0
    # a running session is graded against the clock, and is undefined before the open
    c = f.session_coverage([x for x in full if x <= at(10, 0)], day,
                           upto=dt.datetime(2026, 11, 13, 10, 1))
    assert c["pct"] == 100.0
    assert f.session_coverage([], day, upto=dt.datetime(2026, 11, 13, 9, 0))["pct"] is None
    # the day grade uses the most-read expiry and is cached for a finished day
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    f._COVER.clear()
    rows = ([{"t": x, "e": "2026-11-17"} for x in holed]
            + [{"t": x, "e": "2026-11-23"} for x in full[::3]])
    f._path("chain", "NIFTY", day).write_text("\n".join(_json.dumps(r) for r in rows),
                                              encoding="utf-8")
    now = dt.datetime(2026, 11, 14, 10, 0)
    c = f.day_coverage("NIFTY", day, now)
    assert c["holes"] == [["11:00", "11:30", 30]]
    kept = _json.loads((tmp_path / "coverage.json").read_text(encoding="utf-8"))
    assert kept["NIFTY_20261113"]["pct"] == c["pct"]
    assert f.day_coverage("NIFTY", day, now) is c
    note = f.coverage_note(c)
    assert "Not captured" in note and "11:00–11:30 (30 min)" in note
    f._COVER.clear()


def _cyc_states(cells):
    """cells: (block 'HH:MM', t 'HH:MM:SS', K, side, d_oi)"""
    rows = []
    for b, t, k, sd, d in cells:
        rows.append(dict(block=pd.Timestamp(f"2026-11-19 {b}"), t=pd.Timestamp(f"2026-11-19 {t}"),
                         K=k, side=sd, d_oi=d, oi=1e6, state="Short build-up", lean=-1.0))
    return pd.DataFrame(rows)


def test_cycle_records_beat_everything_before_them_per_side():
    s = _cyc_states([
        ("09:15", "09:29:00", 100, "CE", 900_000),   # first block: overnight, never judged
        ("09:30", "09:44:00", 100, "CE", 30_000),
        ("09:45", "09:59:00", 100, "CE", 45_000),    # beats prior 40k -> record
        ("10:00", "10:14:00", 100, "CE", -60_000),   # beats 45k (today) -> second record
        ("10:15", "10:29:00", 100, "CE", 20_000),    # not above 60k (and not a take-back)
        ("09:30", "09:44:00", 100, "PE", 20_000),    # puts: prior 25k, never beaten
    ])
    prior = {"CE": dict(day="2026-11-18", block="11:45", K=200.0, d_oi=40_000.0, a=40_000.0,
                        state="Long build-up", lean=1.0),
             "PE": dict(day="2026-11-18", block="12:00", K=200.0, d_oi=-25_000.0, a=25_000.0,
                        state="Long unwinding", lean=1.0)}
    r = f.cycle_records(s, prior, 15)
    assert list(r["d_oi"]) == [45_000, -60_000] and set(r["side"]) == {"CE"}
    assert r.iloc[0]["beat"]["day"] == "2026-11-18" and r.iloc[1]["beat"]["a"] == 45_000


def test_cycle_records_need_something_to_beat_and_skip_gap_blocks():
    s = _cyc_states([("09:15", "09:29:00", 100, "CE", 1), ("09:30", "09:44:00", 100, "CE", 5_000),
                     ("09:45", "09:59:00", 100, "CE", 9_000)])
    # first day of the cycle: today's own second block is the first yardstick, then it beats it
    r = f.cycle_records(s, {}, 15)
    assert list(r["d_oi"]) == [9_000]
    g = _cyc_states([("09:15", "09:29:00", 100, "CE", 1), ("09:30", "09:44:00", 100, "CE", 5_000),
                     ("10:30", "10:44:00", 100, "CE", 99_000)])   # after a 60-min hole
    assert f.cycle_records(g, {"CE": dict(a=6_000.0, d_oi=6_000.0)}, 15).empty


def test_read_cache_keeps_only_the_most_recent_files(tmp_path, monkeypatch):
    f._READ.clear()
    monkeypatch.setattr(f, "READ_KEEP", 2)
    ps = []
    for i in range(3):
        p = tmp_path / f"chain_X_2026111{i}.jsonl"
        p.write_text('{"t": "2026-11-10T09:15:00", "e": "2026-11-17"}\n', encoding="utf-8")
        ps.append(p)
    f._rows(ps[0]); f._rows(ps[1]); f._rows(ps[0])      # 0 used again -> 1 is the oldest
    f._rows(ps[2])
    assert set(f._READ) == {ps[0], ps[2]}
    f._READ.clear()


def test_cycle_records_ignore_a_print_taken_straight_back():
    # +80k then -78k next block: a corrected print, neither a record nor a yardstick
    s = _cyc_states([("09:15", "09:29:00", 100, "CE", 1), ("09:30", "09:44:00", 100, "CE", 80_000),
                     ("09:45", "09:59:00", 100, "CE", -78_000), ("10:00", "10:14:00", 100, "CE", 30_000)])
    r = f.cycle_records(s, {"CE": dict(a=25_000.0, d_oi=25_000.0)}, 15)
    # 09:30 is out (taken back), 09:45 itself is a real move (not reversed after), 10:00 < 78k
    assert list(r["d_oi"]) == [-78_000]
    assert f.side_max(s, 15)["CE"]["d_oi"] == -78_000


# ── wrong-side strikes ──────────────────────────────────────────────────────────────────
WS_KS = [24_900.0 + 100 * i for i in range(8)]          # 24,900 .. 25,600


def _ws_frame(path, odd=None, start="09:31", day="2026-11-19"):
    """One reading a minute. path: list of index levels. odd: {K: (from_min, to_min, net)}
    overrides calls − puts at that strike for those minutes; every other strike leans the
    ordinary way by 10k (calls heavier above the index, puts heavier below)."""
    odd = odd or {}
    t0 = pd.Timestamp(f"{day} {start}")
    recs = []
    for i, u in enumerate(path):
        t = t0 + pd.Timedelta(minutes=i)
        for k in WS_KS:
            net = 10_000.0 if k > u else -10_000.0
            for kk, (a, b, v) in odd.items():
                if kk == k and a <= i <= b:
                    net = v
            recs += [(t, u, k, "CE", max(net, 0.0)), (t, u, k, "PE", max(-net, 0.0))]
    return pd.DataFrame(recs, columns=["t", "u", "K", "side", "doi"])


def test_wrong_side_puts_above_held_then_reached():
    path = [25_300.0] * 60 + [25_510.0] * 5
    ws = f.wrong_side(_ws_frame(path, {25_500.0: (5, 64, -20_000.0)}), WS_KS)
    ev = ws["events"]
    assert list(ev["K"]) == [25_500.0]
    r = ev.iloc[0]
    assert r["heavy"] == "puts" and r["where"] == "above"
    assert r["since"] == pd.Timestamp("2026-11-19 09:36")
    assert r["confirmed"] == pd.Timestamp("2026-11-19 09:46")      # held 10 min
    assert r["reached"] == pd.Timestamp("2026-11-19 10:31")
    assert r["pts"] == pytest.approx(200.0)


def test_wrong_side_calls_below_mirror():
    ws = f.wrong_side(_ws_frame([25_300.0] * 30, {25_100.0: (0, 29, 20_000.0)}), WS_KS)
    ev = ws["events"]
    assert list(ev["K"]) == [25_100.0] and ev.iloc[0]["heavy"] == "calls"
    assert ev.iloc[0]["reached"] is None and bool(ev.iloc[0]["on_now"])


def test_wrong_side_needs_hold_size_unreached_and_settled_open():
    # held 9 minutes only
    assert f.wrong_side(_ws_frame([25_300.0] * 30, {25_500.0: (0, 9, -20_000.0)}),
                        WS_KS)["events"].empty
    # tilted but smaller than the ladder's typical lean
    assert f.wrong_side(_ws_frame([25_300.0] * 30, {25_500.0: (0, 29, -4_000.0)}),
                        WS_KS)["events"].empty
    # the index already stood at the strike earlier today: positions from the other side
    path = [25_500.0] * 3 + [25_300.0] * 30
    assert f.wrong_side(_ws_frame(path, {25_500.0: (0, 32, -20_000.0)}), WS_KS)["events"].empty
    # before 09:30 NSE's change in OI is unsettled: 09:15-09:29 alone never names a strike
    assert f.wrong_side(_ws_frame([25_300.0] * 15, {25_500.0: (0, 14, -20_000.0)},
                                  start="09:15"), WS_KS)["events"].empty
    # out of the 0.2-1.2% window (25,600 is 1.6% above 25,200)
    assert f.wrong_side(_ws_frame([25_200.0] * 30, {25_600.0: (0, 29, -20_000.0)}),
                        WS_KS)["events"].empty


def test_wrong_side_reading_gap_breaks_the_run():
    df = _ws_frame([25_300.0] * 30, {25_500.0: (0, 29, -20_000.0)})
    t = df["t"]
    df = df[~((t > pd.Timestamp("2026-11-19 09:37")) & (t < pd.Timestamp("2026-11-19 09:45")))]
    df = df[df["t"] <= pd.Timestamp("2026-11-19 09:52")]
    # 09:31-09:37 (6 min), hole, 09:45-09:52 (7 min): never 10 min unbroken
    assert f.wrong_side(df, WS_KS)["events"].empty


def test_wrong_side_samples_and_lines():
    path = [25_300.0] * 60 + [25_510.0] * 5
    ws = f.wrong_side(_ws_frame(path, {25_500.0: (5, 64, -20_000.0)}), WS_KS, samples=True)
    s = ws["samples"]
    assert not s.empty and (s["dist"].between(0.002, 0.012)).all()
    assert 25_500.0 not in set(s.loc[s["t"] >= pd.Timestamp("2026-11-19 09:45"), "K"])
    head, lines, note = f.wrong_side_lines("NIFTY", ws, expiry_day=True)
    assert "25,500" in lines[0] and "reached 10:31" in lines[0]
    assert "Expiry day" in note
    head, lines, _ = f.wrong_side_lines("NIFTY", f.wrong_side(_ws_frame([25_300.0] * 5),
                                                               WS_KS), False)
    assert lines == [] and "none today" in head


# ── day size from the opening range ─────────────────────────────────────────────────────
OR_CAL = {
    "normal": {"NIFTY": {"09:20": 0.20, "09:30": 0.30, "09:45": 0.40, "10:00": 0.45,
                         "14:00": 0.80, "15:25": 1.00}},
    "table": {k: dict(a=np.log(0.7), b=0.3, r50=0.0, r80=0.4, n=300, x_lo=np.log(0.3),
                      x_hi=np.log(3.0), all50=0.7, all80=1.0)
              for k in ("09:30", "09:45", "10:00", "14:00")},
    "adr_n": 5, "days": 82, "first": "2026-06-22", "last": "2026-11-23",
    "oos": {"by_time": {"09:45": dict(days=41, ic_day=0.45, cover50=0.37, cover80=0.77)}}}


def test_or_predict_monotone_and_clamped():
    lo = f.or_predict(OR_CAL, "NIFTY", "09:45", 0.2)       # half a normal 09:45
    mid = f.or_predict(OR_CAL, "NIFTY", "09:45", 0.4)
    hi = f.or_predict(OR_CAL, "NIFTY", "09:45", 0.8)
    assert lo[0] == pytest.approx(0.5) and hi[0] == pytest.approx(2.0)
    assert lo[1] < mid[1] < hi[1] and lo[2] < mid[2] < hi[2]
    assert mid[1] == pytest.approx(0.7) and mid[2] == pytest.approx(0.7 * np.exp(0.4))
    # a freak open is clamped to the 97.5% seen, not extrapolated
    assert f.or_predict(OR_CAL, "NIFTY", "09:45", 40.0)[1] == pytest.approx(
        f.or_predict(OR_CAL, "NIFTY", "09:45", 1.2)[1])
    assert f.or_predict(OR_CAL, "NIFTY", "11:11", 0.4) is None          # no such time
    assert f.or_predict(OR_CAL, "BANKNIFTY", "09:45", 0.4) is None


def test_or_forward_interpolates_and_runs_down_to_the_close():
    a = f.or_forward(OR_CAL, "NIFTY", "09:45", 0.4)
    assert a[1] == pytest.approx(0.7)
    # after the last calibrated mark the expected rest of day shrinks to 0 at 15:30
    late = f.or_forward(OR_CAL, "NIFTY", "15:25", 1.0)
    half = f.or_forward(OR_CAL, "NIFTY", "14:45", 0.8)
    assert 0 < late[1] < half[1] < 0.7 and late[1] == pytest.approx(0.7 * 5 / 90)


def _or_rows(path, start="09:15:20", o=25_000.0, day="2026-11-23"):
    t0 = pd.Timestamp(f"{day} {start}")
    return [dict(t=(t0 + pd.Timedelta(minutes=i)).isoformat(), u=u, o=o, e=day)
            for i, u in enumerate(path)]


def test_open_range_read_counts_the_open_and_waits_for_0920():
    adr = dict(adr=1.0, n=5, last=dt.date(2026, 11, 20))
    # the open (25,000) is the day's high: the readings alone would say 25 pts, not 100
    rows = _or_rows([24_975.0] * 5 + [24_900.0] + [24_950.0] * 25)
    rd = f.open_range_read("NIFTY", rows, OR_CAL, adr)
    assert rd["rng"] == pytest.approx(100.0) and rd["hm"] == "09:45"
    assert rd["rs"] == pytest.approx(0.4) and rd["ratio"] == pytest.approx(1.0)
    assert rd["q50"] == pytest.approx(0.7 * 0.01 * 24_950.0) and not rd["late"]
    assert f.open_range_read("NIFTY", rows[:4], OR_CAL, adr) is None    # before 09:20
    late = f.open_range_read("NIFTY", _or_rows([24_950.0] * 20, start="09:26:00"), OR_CAL, adr)
    assert late["late"]
    assert f.open_range_read("NIFTY", rows, OR_CAL, None) is None
    assert f.open_range_read("NIFTY", rows, None, adr) is None


def test_day_size_lines_words_follow_threshold_and_flags():
    adr = dict(adr=1.0, n=5, last=dt.date(2026, 11, 20))
    rows = _or_rows([24_975.0] * 5 + [24_900.0] + [24_950.0] * 25)
    rd = f.open_range_read("NIFTY", rows, OR_CAL, adr)
    lines, cap = f.day_size_lines("NIFTY", rd, OR_CAL, adr, True, (12e5, 3e5), 0.5)
    txt = "\n".join(lines)
    assert "ordinary open" in txt and "Direction: not in this data" in txt
    assert "calls +12.0L" in txt and "already moving" in txt          # -0.2% and calls heavier
    assert "expiry day" in txt and "Gap at the open +0.50%" in txt
    assert "covered 37%" in cap and "77%" in cap
    # a +0.04% drift is not 'writers on the side it is moving'
    rd2 = dict(rd, mv=0.04)
    t2 = "\n".join(f.day_size_lines("NIFTY", rd2, OR_CAL, adr, False, (1e5, 2e5))[0])
    assert "already moving" not in t2
    # late in the day the words describe, they do not forecast; no forward line at 15:25
    rd3 = dict(rd, hm="15:25", ratio=2.4)
    t3 = "\n".join(f.day_size_lines("NIFTY", rd3, OR_CAL, adr, False)[0])
    assert "a wild day so far" in t3 and "Rest of the day" not in t3
    stale = dict(adr, last=dt.date(2026, 11, 10))
    assert "may be stale" in "\n".join(f.day_size_lines("NIFTY", rd, OR_CAL, stale, False)[0])


# ── futures OI chart ─────────────────────────────────────────────────────────────────────
FD, FE, FE2 = dt.date(2026, 11, 27), "2026-12-29", "2027-01-25"


def _r(hm, ltp, oi, e=FE, base=100_000.0, prev=25_000.0, vol=1_000.0, d="2026-11-27"):
    return {"t": f"{d}T{hm}:00", "s": ltp - 50, "F": {e: [ltp, prev, oi, oi - base, vol]}}


def _day(upto="15:29", skip=(), e=FE, base=100_000.0, step=120.0, start="09:16"):
    """A reading a minute; OI rises `step` a minute from `base`, price rises 1 pt a minute.
    skip = [(from, to)] holes, inclusive."""
    out, t = [], pd.Timestamp(f"2026-11-27 {start}")
    t0 = pd.Timestamp("2026-11-27 09:15")
    while t.strftime("%H:%M") <= upto:
        hm, m = t.strftime("%H:%M"), (t - t0) / pd.Timedelta("1min")
        if not any(x <= hm <= y for x, y in skip):
            out.append(_r(hm, 25_000.0 + m, base + step * m, e, base))
        t += pd.Timedelta("1min")
    return out


def _path(rows, mins=15, e=FE):
    return f.fut_path(f.fut_blocks(rows, mins, FD), e, mins)


class _Stub:
    """Just enough Streamlit for _fut_chart; every chart spec is really built."""

    def __init__(self, stamp="latest", pinned=None):
        self.text, self.specs = [], []
        self.session_state = {"if_asof_NIFTY": stamp, "if_view_now": pinned}

    def markdown(self, s, **k):
        self.text.append(s)

    caption = markdown

    def altair_chart(self, ch, **k):
        self.specs.append(ch.to_dict())

    def columns(self, n, **k):
        import contextlib
        return [contextlib.nullcontext() for _ in range(n)]

    @property
    def all(self):
        return "\n".join(self.text)


@pytest.fixture
def fut_env(monkeypatch):
    """bhavcopy + track stubbed; returns a setter for the official day change (contracts)."""
    monkeypatch.setattr(f, "fut_track", lambda code, day: {})
    monkeypatch.setattr(f, "sessions_left", lambda d, e: 20)
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 28, 9, 0))

    def put(chg=None, base=100_000.0, lot=65):
        monkeypatch.setattr(f, "fut_official", lambda code, day: {} if chg is None else {
            FE: ((base + chg) * lot, chg * lot)})
    put()
    return put


def _draw_fut(rows, st=None):
    st = st or _Stub()
    f._fut_chart(st, "NIFTY", rows, 15, None, FD)
    return st


def test_fut_candles_open_on_the_last_close_and_wick_from_the_readings():
    rows = [_r("09:16", 25_010, 100_100), _r("09:20", 25_040, 100_900),
            _r("09:29", 25_020, 100_200),                       # block 1: up to 25,040
            _r("09:31", 25_000, 100_300), _r("09:36", 24_980, 99_000),
            _r("09:44", 25_060, 103_200),                       # block 2: dips then rallies
            _r("09:46", 25_060, 103_210), _r("09:59", 25_060, 103_220)]   # block 3: flat
    c = f.fut_candles(_path(rows), 15)
    assert c["cand"].all()
    # day's first block opens at its own first reading, not yesterday's close
    assert c["c_open"].iloc[0] == 25_010 and c["c_hi"].iloc[0] == 25_040
    # later blocks open on the previous close: body = the block's price move
    assert c["c_open"].iloc[1] == 25_020 and c["c_lo"].iloc[1] == 24_980
    assert c["c_hi"].iloc[1] == 25_060 and list(c["dir"]) == ["up", "up", "flat"]
    assert list(c["pc"][:2]) == [f.FUT_UP, f.FUT_UP] and c["pc"].iloc[2] == f.FUT_FLAT
    # a flat body still gets a visible thickness
    assert c["b_hi"].iloc[2] > c["b_lo"].iloc[2]
    # OI candle: previous level -> this level, wick from the swing inside (99,000 = -1,000)
    assert c["o_lo"].iloc[1] == pytest.approx(-1_000) and c["o_hi"].iloc[1] == \
        pytest.approx(3_200)
    assert (c["xa"] < c["t"]).all() and (c["xb"] > c["t"]).all()
    # the running block is marked forming
    run = f.fut_candles(_path(rows), 15, c["block"].iloc[-1])
    assert list(run["forming"]) == [False, False, True]


def test_fut_candles_skip_a_hole_and_reopen_after_it(fut_env):
    rows = _day("11:30", skip=[("10:01", "10:44")])
    c = f.fut_candles(_path(rows), 15)
    hole = c[c["kind"] == f.FUT_HOLE_KIND]
    assert len(hole) == 1 and hole["c_open"].isna().all() and not hole["cand"].any()
    nxt = c.loc[hole.index[0] + 1]
    assert nxt["c_open"] == pytest.approx(nxt["px_first"])      # opens where the log resumed
    st = _draw_fut(rows)
    f._fut_chart(st, "NIFTY", rows, 15, None, FD, "Candles")
    assert any("Candles: one per 15 min block" in x for x in st.text)
    marks = json.dumps(st.specs[-2:])
    assert '"bar"' in marks and "c_hi" in marks and "o_hi" in marks
    # line mode is unchanged: no candle fields in its specs
    assert "c_hi" not in json.dumps(st.specs[:2])


def test_strike_candles_wick_from_both_sided_readings_in_each_block():
    t = lambda hm: pd.Timestamp(f"2026-12-04 {hm}")                 # noqa: E731
    df = pd.DataFrame([
        dict(t=t("09:16"), K=100.0, side="CE", doi=10.0), dict(t=t("09:16"), K=100.0, side="PE", doi=0.0),
        dict(t=t("09:20"), K=100.0, side="CE", doi=50.0), dict(t=t("09:20"), K=100.0, side="PE", doi=0.0),
        dict(t=t("09:25"), K=100.0, side="CE", doi=999.0),            # one side only: not net
        dict(t=t("09:29"), K=100.0, side="CE", doi=20.0), dict(t=t("09:29"), K=100.0, side="PE", doi=0.0),
        dict(t=t("09:33"), K=100.0, side="CE", doi=20.0), dict(t=t("09:33"), K=100.0, side="PE", doi=60.0),
        dict(t=t("09:44"), K=100.0, side="CE", doi=20.0), dict(t=t("09:44"), K=100.0, side="PE", doi=30.0)])
    nd = pd.DataFrame(dict(K=[100.0, 100.0], block=[t("09:15"), t("09:30")], level=[20.0, -10.0]))
    w = f.strike_net_wicks(df, nd).set_index("block")
    assert w.loc[t("09:15"), "n_hi"] == 50 and w.loc[t("09:15"), "n_lo"] == 10
    assert w.loc[t("09:30"), "n_lo"] == -40 and w.loc[t("09:30"), "n_hi"] == -10
    # how many both-sided readings each candle rests on (the one-sided 09:25 is not one)
    assert list(w["n_read"]) == [3, 2]
    nd["t"], nd["y0"] = nd["block"], [0.0, 20.0]
    nd["effect"] = ["helps the index UP", "pushes the index DOWN"]
    c = f._driver_candles(nd, w.reset_index(), 15, t("09:30"))
    # wicks never inside the body: open 0 / 20 count too
    assert list(c["w_lo"]) == [0.0, -40.0] and list(c["w_hi"]) == [50.0, 20.0]
    assert list(c["forming"]) == [False, True] and c["cand"].all()
    assert f.strike_net_wicks(df.iloc[:0], nd).empty


def _is_catch(ly) -> bool:
    """The crosshair's hover band layer: transparent full-height rects, one per block (8 Dec
    2026: replaced the x-only voronoi, which left the right end of a panel dead)."""
    m = ly.get("mark")
    return isinstance(m, dict) and m.get("type") == "rect" and m.get("fill") == "transparent"


def _drv_states():
    t = lambda hm: pd.Timestamp(f"2026-12-04 {hm}")                 # noqa: E731
    rows = []
    for b, (dc, dp) in zip(("09:15", "09:30", "09:45"), ((500, -200), (-300, 900), (100, 50))):
        rows.append(dict(block=t(b), t=t(b), K=100.0, side="CE", oi=5_000.0, d_oi=float(dc),
                         d_px=-4.1, d_iv=np.nan, vol=10_322.0, fresh=-0.096,
                         state="Long unwinding", lean=-1,
                         proof="can't tell: IV moved under 0.25"))
        if b != "09:45":                                       # puts missing in the last block
            rows.append(dict(block=t(b), t=t(b), K=100.0, side="PE", oi=8_000.0,
                             d_oi=float(dp), d_px=2.5, d_iv=0.4, vol=7_000.0, fresh=0.12,
                             state="Short build-up", lean=1, proof=""))
    return pd.DataFrame(rows)


def test_driver_details_carry_both_grid_cells_and_leave_a_missing_side_blank():
    s = _drv_states()
    c = f.driver_details(f.net_driver(s), s).sort_values("block").reset_index(drop=True)
    assert list(c["c_vol"]) == [10_322.0] * 3 and c["c_dpx"].iloc[0] == pytest.approx(-4.1)
    assert c["c_why"].iloc[0].startswith("can't tell") and c["c_fresh"].iloc[1] == \
        pytest.approx(-0.096)
    assert c["p_div"].iloc[0] == pytest.approx(0.4) and c["p_oi"].iloc[1] == 8_000
    # no put reading in the last block: blank, not zero
    assert np.isnan(c["p_vol"].iloc[2]) and c["p_why"].iloc[2] == "—"
    # an empty proof reads '—', and no states at all still gives the columns
    assert c["p_why"].iloc[0] == "—"
    e = f.driver_details(f.net_driver(s), None)
    assert e["c_vol"].isna().all() and (e["c_why"] == "—").all()


@pytest.mark.parametrize("style", ["Candles", "Line"])
def test_strike_panel_hover_shows_the_full_details_over_the_candles(monkeypatch, style):
    # the crosshair's voronoi sits on top of every candle: it must carry the tooltip itself,
    # or hovering a candle shows nothing (7 Dec 2026)
    monkeypatch.setattr(f, "_pick", lambda *a, **k: style)
    s = _drv_states()
    st = _Stub()
    f._driver_panels(st, f.net_driver(s), [100.0], 100.0, 15, [], "15 min", set(), None,
                     "", {}, None, s)
    spec = st.specs[-1]
    # one chart per strike now (user, 12 Dec 2026), not a facet
    assert "facet" not in spec and "spec" not in spec
    layers = spec["layer"]
    # the volume strip (user, 18 Dec 2026): under everything, the panel's layers above it
    assert len(layers) == 2 and "v_n" in json.dumps(layers[0]) and "layer" in layers[1]
    layers = layers[1]["layer"]
    catch = [ly for ly in layers if _is_catch(ly)]
    assert len(catch) == 1
    titles = [x.get("title") for x in catch[0]["encoding"]["tooltip"]]
    # compact: one line per idea, not 27 fields (7 Dec 2026)
    unit = "candle" if style == "Candles" else "block"           # user, 11 Dec 2026
    assert titles[:3] == [unit, "effect", "calls − puts"]
    # + the day's OI ± per side (user, 11 Dec 2026)
    assert {"CALLS", "PUTS", "who? (can't tell unless ✓)",
            f"OI ± today, up to this {unit}", f"volume this {unit} (bar below)"} <= set(titles)
    assert len(titles) <= 9
    assert "candle O·H·L·C" not in titles             # user 15 Dec: the candle shows it
    # hover bands, keyed on the block time as a number, edges per strike panel; no voronoi
    sel = [p for p in spec.get("params", []) + [q for ly in layers for q in ly.get("params", [])]
           if p.get("select", {}).get("on") == "pointermove"]
    assert sel and all(p["select"]["fields"] == ["hk"] and not p["select"].get("nearest")
                       for p in sel)
    win = [t for t in catch[0]["transform"] if "window" in t][0]
    assert win["groupby"] == ["strike"]
    assert catch[0]["encoding"]["x"]["field"] == "hx0" and catch[0]["encoding"]["x2"]["field"] == "hx1"
    assert layers[-1] is catch[0]                      # on top: nothing steals the pointer
    rows = spec["datasets"][spec["data"]["name"]] if "datasets" in spec else spec["data"]["values"]
    assert all("t_calls" in r and "t_who" in r for r in rows)


def test_driver_tip_text_is_short_and_says_when_a_side_has_no_reading():
    s = _drv_states()
    nd = f.driver_details(f.net_driver(s), s).sort_values("block").reset_index(drop=True)
    nd["span"], nd["strike"] = "09:15–09:30", "100 ★"
    nd["y0"], nd["w_hi"], nd["w_lo"] = 0.0, nd["level"] + 50, nd["level"] - 50
    c = f.driver_tip_text(nd, True)
    assert c["t_head"].iloc[0] == "09:15–09:30 · 100 ★"
    assert c["t_calls"].iloc[0] == ("Long unwinding".replace("Long unwinding",
                                    f.PLAIN_STATE["Long unwinding"])
                                    + " · OI +500 · ₹ −4.10 · vol 10.3k · fresh −10%")
    # IV pressure only where there is one; a missing side says so, no zeros
    assert "IV +0.40" in c["t_puts"].iloc[0] and "IV" not in c["t_calls"].iloc[0]
    assert c["t_puts"].iloc[2] == "no reading in this block"
    assert c["t_who"].iloc[0] == "calls: IV flat, just the index"
    assert c["t_ohlc"].iloc[0].count("·") == 3 and "reading" not in c["t_ohlc"].iloc[0]
    nd["n_read"] = [6, 1, np.nan]
    c = f.driver_tip_text(nd, True)
    assert c["t_ohlc"].iloc[0].endswith("(6 readings)") and         c["t_ohlc"].iloc[1].endswith("(1 reading)") and "(" not in c["t_ohlc"].iloc[2]
    assert f._kfmt(141_266) == "+1.41L" and f._kfmt(-25_722) == "−25.7k" and f._kfmt(np.nan) == ""
    assert f._why_short("can't tell: changes when the block is cut 5 min later") == \
        "flips if cut 5 min later"
    assert f._why_short("IV agrees, holds when re-cut (inference)") == "✓ IV confirms"


def test_fut_hover_carries_the_tooltip_over_the_candles(fut_env):
    rows = _day("11:30")
    st = _Stub()
    f._fut_chart(st, "NIFTY", rows, 15, None, FD, "Candles")
    for spec in st.specs[-2:]:
        layers = spec.get("layer") or spec["vconcat"][0]["layer"]
        # the price panel's volume strip sits under it (18 Dec 2026): its layers one deeper
        layers = [q for ly in layers for q in (ly["layer"] if "layer" in ly else [ly])]
        catch = [ly for ly in layers if _is_catch(ly)]
        assert catch and catch[0]["encoding"].get("tooltip")
    oi = json.dumps(st.specs[-2], ensure_ascii=False)
    assert "O·H·L·C" not in oi and "1st third" in oi           # no candle O·H·L·C line
    px = json.dumps(st.specs[-1], ensure_ascii=False)
    assert "O·H·L·C" not in px and "open (price)" not in px


def test_fut_path_sums_to_the_day_and_labels_the_big_blocks():
    rows = [_r("09:16", 25_010, 100_100), _r("09:29", 25_010, 100_200),
            _r("09:31", 25_020, 100_300), _r("09:44", 25_060, 103_200),
            _r("09:46", 25_050, 103_000), _r("09:59", 25_000, 101_000),
            _r("10:01", 24_990, 101_100), _r("10:14", 24_950, 104_500)]
    g = _path(rows)
    assert g["level"].iloc[-1] == pytest.approx(4_500) == pytest.approx(g["d_oi"].sum())
    assert list(g["kind"]) == ["Long build-up", "Long build-up", "Long unwinding",
                               "Short build-up"]
    labs = set(g.loc[g["lab"] != "", "lab"])
    assert "SB +4k" in labs and labs <= {"SB +4k", "LB +3k", "LU −2k"}
    assert g["y0"].iloc[0] == 0 and list(g["y0"][1:]) == list(g["level"][:-1])
    assert list(g["t0"][1:]) == list(g["t"][:-1])


# 1 — 'official' means the evening file, never a 15:40 stamp
def test_after_bell_print_is_not_official_by_its_clock():
    bell = _r("15:40", 25_300, 102_312)
    row, status = f.fut_after_bell(bell, {})
    assert status == "unchecked" and row["F"][FE][3] == 2_312
    row, status = f.fut_after_bell(bell, {FE: (88_463.0, -11_537.0)})    # 18 Nov 2026
    assert status == "official" and row["F"][FE][2:4] == [88_463.0, -11_537.0]
    assert row["F"][FE][0] == 25_300 and bell["F"][FE][3] == 2_312       # input untouched
    two = dict(bell, F=dict(bell["F"], **{FE2: [25_400, 25_100, 5_000, 10, 1]}))
    row, status = f.fut_after_bell(two, {FE: (88_463.0, -11_537.0)})
    assert status == "part" and row["F"][FE2][3] == 10
    assert f.fut_after_bell(_r("14:00", 25_300, 102_312), {})[1] == "live"
    # a session row of a past day turns official too once the file ties
    assert f.fut_after_bell(_r("15:29", 25_300, 102_312), {FE: (1.0, -1.0)})[1] == "official"


def test_index_futures_section_shows_the_evening_file_not_the_print(tmpdir_fno, monkeypatch):
    """End to end through _draw: the label and the table follow the file and the timer."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 7, 9, 0))
    for k, v in dict(ensure_poller=lambda: None, _claim=lambda: False,
                     _lot=lambda *a: (65, "test"), sessions_left=lambda d, e: 1).items():
        monkeypatch.setattr(f, k, v)
    clock = {}
    monkeypatch.setattr(f, "_now", lambda: clock["now"])
    for hh, mm in ((9, 20), (9, 40), (15, 29)):
        clock["now"] = dt.datetime(2026, 11, 6, hh, mm)
        f.poll_chain("NIFTY", EXP, _Client([payload(ts=f"06-Nov-2026 {hh:02d}:{mm:02d}:00")]))
        f.im._append(f._path("fut", "NIFTY", DAY),
                     _r(f"{hh:02d}:{mm:02d}", 25_050, 100_500, EXP.isoformat(), d="2026-11-06"))
    clock["now"] = dt.datetime(2026, 11, 7, 9, 0)
    f.im._write_json(f._close_path("NIFTY", DAY), {"fut": _r(
        "15:40", 25_060, 102_312, EXP.isoformat(), d="2026-11-06")})
    off = {}
    monkeypatch.setattr(f, "fut_official", lambda code, day: off)
    monkeypatch.setattr(f, "fut_track", lambda code, day: {})

    def app():
        import datetime as dt

        import streamlit as st

        from eqbtst import index_fno as f
        f._draw(st, "NIFTY", "2026-11-09", dt.date(2026, 11, 6), False)

    def text(at):
        return "\n".join(m.value for m in at.markdown)
    at = AppTest.from_function(app, default_timeout=90).run()
    assert not at.exception, at.exception
    assert "after-bell print — not confirmed" in text(at) and "**Official close**" not in text(at)
    off[EXP.isoformat()] = ((100_000 - 11_537) * 65.0, -11_537 * 65.0)
    at = at.run()
    assert "**Official close**" in text(at)
    tab = next(d.value for d in at.dataframe if "doi" in d.value.columns)
    assert tab["doi"].iloc[0] == -11_537 and tab["oi"].iloc[0] == 88_463
    # 2 — the timer at 15:30 (past the last reading) must not know either of them
    at.session_state["if_asof_NIFTY"] = "15:30"
    at = at.run()
    # a timer move redraws the whole app once (squeezed-row fix, 21 Dec 2026) and settles
    assert not at.exception, at.exception
    assert at.session_state["if_asof_prev_NIFTY"] == "15:30"
    assert "**Official close**" not in text(at) and "after-bell" not in text(at)
    assert "Provisional — live" in text(at)
    # the same on the LIVE page after the bell, whose newest futures row IS the print
    clock["now"] = dt.datetime(2026, 11, 6, 15, 45)
    off.clear()
    bell = _r("15:40", 25_060, 102_312, EXP.isoformat(), d="2026-11-06")
    monkeypatch.setattr(f, "load_latest", lambda code: {"fut": bell, "chain": {}})

    def live():
        import datetime as dt

        import streamlit as st

        from eqbtst import index_fno as f
        f._draw(st, "NIFTY", "2026-11-09", dt.date(2026, 11, 6), True)
    for stamp, want in (("latest", 2_312), ("15:30", 500)):
        at = AppTest.from_function(live, default_timeout=90)
        at.session_state["if_asof_NIFTY"] = stamp
        at.run()
        assert not at.exception, at.exception
        tab = next(d.value for d in at.dataframe if "doi" in d.value.columns)
        assert tab["doi"].iloc[0] == want
        assert ("after-bell print — not confirmed" in text(at)) == (stamp == "latest")


# 2 — hindsight
@pytest.mark.parametrize("stamp", ["09:40", "15:25", "15:30"])
def test_chart_never_shows_the_official_close_on_a_timer_stamp(fut_env, stamp):
    fut_env(-29_203)
    rows = f.rewind(_day(), stamp)
    assert "fficial OI" not in _draw_fut(rows, _Stub(stamp)).all
    st = _draw_fut(rows, _Stub("latest", pinned=dt.datetime(2026, 11, 27, 15, 25)))
    assert "fficial OI" not in st.all and "official −29k" not in str(st.specs)
    assert "official OI -29,203" in _draw_fut(_day()).all


def test_chart_text_quotes_no_session(fut_env):
    for rows in (_day(), _day("11:00")):
        st = _draw_fut(rows)
        txt = st.all.replace(f"{dt.date.fromisoformat(FE):%d %b}", "")
        assert not pd.Series([txt]).str.contains(r"\d{1,2} Nov|\d{1,2}[–-]\d{1,2} Nov").any()
    import inspect
    src = inspect.getsource(f._fut_strip)
    assert "11 Nov" not in src[src.index("st.caption(\n        \"Futures carry"):]


def test_track_needs_a_log_that_reaches_the_close_and_a_file_that_ties(monkeypatch):
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 28, 9, 0))
    monkeypatch.setattr(f, "sessions_left", lambda d, e: 20)
    off = {FE: ((100_000 - 29_203) * 65.0, -29_203 * 65.0)}
    monkeypatch.setattr(f, "fut_official", lambda code, day: off)
    for rows, want in ((_day("14:00"), 0), (_day(), 1), (_day(base=100_007.0), 0)):
        monkeypatch.setattr(f, "_FUT_TRACK", {})
        monkeypatch.setattr(f, "fut_log", lambda code, day, r=rows: r)
        assert len(f._fut_day_pairs("NIFTY", FD)) == want


def test_fut_track_is_point_in_time_and_counts_sign_agreement(monkeypatch):
    days = [dt.date(2026, 11, d) for d in (27, 26, 25, 24)]
    monkeypatch.setattr(f, "logged_days", lambda code: days)
    pairs = {days[1]: [(0, 9_870.0, -29_203.0), (1, 100.0, 120.0)],
             days[2]: [(0, 500.0, 300.0)], days[3]: [(0, -200.0, -900.0)],
             days[0]: [(0, 1e9, -1e9)]}
    monkeypatch.setattr(f, "_fut_day_pairs", lambda code, d: pairs.get(d, []))
    tr = f.fut_track("NIFTY", days[0])                 # 27 Nov itself is never used
    assert tr[0]["n"] == 3 and tr[0]["agree"] == 2
    assert tr[0]["gap_med"] == pytest.approx(-700.0)
    assert tr[1]["n"] == 1


# 3 — a late start is a hole, not a block
@pytest.mark.parametrize("mins", [5, 15, 30, 60])
def test_late_start_is_a_hole_not_one_big_block(mins):
    rows = _day(start="12:40")
    fb, g = f.fut_blocks(rows, mins, FD), _path(rows, mins)
    total = rows[-1]["F"][FE][3]
    assert fb["d_oi"].sum() == pytest.approx(total) == pytest.approx(g["level"].iloc[-1])
    h = g.iloc[0]
    assert h["kind"] == f.FUT_HOLE_KIND and h["lab"] == "" and h["lean"] == 0
    assert h["level"] == pytest.approx(rows[0]["F"][FE][3])          # all the unseen part
    assert g["d_oi"].iloc[1:].abs().max() <= 120 * mins + 1           # no block bigger than itself
    assert fb["vol"].iloc[0] == 0                                     # not the whole morning's
    ok = _path(_day(start="09:24"), mins)                             # inside the first block
    assert (ok["kind"].iloc[0] != f.FUT_HOLE_KIND) == (mins > 5)


def test_late_start_chart_draws_even_with_one_reading(fut_env):
    for rows in (_day(start="12:40"), [_r("13:06", 25_100, 101_000)], _day()[:1]):
        st = _draw_fut(rows)
        assert len(st.specs) == 2 and "LB +" not in str(st.specs[0].get("x", ""))
    assert _path([_r("13:06", 25_100, 101_000)])["kind"].tolist() == [f.FUT_HOLE_KIND]


# 4 — no build/cover word from the nearest contract's live OI
def test_nearest_contract_gets_no_word_from_live_oi(fut_env):
    both = [dict(r, F=dict(r["F"], **r2["F"])) for r, r2 in
            zip(_day(), _day(e=FE2, base=20_000.0, step=10.0))]
    heads = [x for x in _draw_fut(both).text if x.startswith("**") and "futures**" in x]
    assert "reads" not in heads[0] and "not known until the evening file" in heads[0]
    assert "live reads **long build**" in heads[1]
    fut_env(-29_203)
    heads = [x for x in _draw_fut(both).text if x.startswith("**") and "futures**" in x]
    assert "official reads **short covering**" in heads[0]           # price up, official OI down
    fut_env(-50)                                                      # under the floor: no word
    assert "official reads" not in _draw_fut(_day()).text[0]


# 5 — bad readings
@pytest.mark.parametrize("bad", [
    [25_100, 25_000, 0, -100_000, 5], [25_100, 25_000, -5, 10, 5], [0, 25_000, 103_000, 3_000, 5],
    [25_100, 25_000, 163_937, 3_000, 5], [25_100, 25_000, float("nan"), 3_000, 5],
    [25_100, 25_000, "x", 3_000, 5], [25_100, 25_000, None, None, None], [], None,
    [25_100, 25_000, 400_000, 300_000, 5], [25_100, 25_000, float("inf"), 3_000, 5]])
def test_one_bad_reading_draws_no_cliff(bad):
    rows = _day()
    clean = _path(rows)
    k = next(i for i, r in enumerate(rows) if r["t"][11:16] == "10:29")    # a block's last reading
    rows[k] = dict(rows[k], F={FE: bad})
    g = _path(rows)
    assert g["level"].iloc[-1] == clean["level"].iloc[-1]
    assert (g["level"].values - clean["level"].values).__abs__().max() <= 120 + 1e-6
    assert rows[k]["F"][FE] is bad or rows[k]["F"][FE] == bad              # log not mutated


def test_bad_reading_blanks_one_contract_only_and_real_moves_stay():
    rows = [dict(r, F=dict(r["F"], **r2["F"])) for r, r2 in
            zip(_day(), _day(e=FE2, base=20_000.0, step=10.0))]
    rows[50] = dict(rows[50], F=dict(rows[50]["F"], **{FE: [1, 1, 0, 0, 0]}))
    c = f.fut_clean(rows, FD)
    assert c[50]["F"][FE] == [None] * 5 and c[50]["F"][FE2][2] == 20_000 + 10 * 51
    jump = _day("10:00")                       # a 40% step that STAYS is a move, not a spike
    for r in jump[20:]:
        r["F"][FE][2] += 40_000
        r["F"][FE][3] += 40_000
    assert all(r["F"][FE][2] for r in f.fut_clean(jump, FD))
    for k in (30, -1):                         # small, and as the newest reading: only the
        small = _day("10:00")                  # yesterday's-close identity can catch it
        small[k]["F"][FE][2] += 4_000
        assert f.fut_clean(small, FD)[k]["F"][FE] == [None] * 5
    miss = _day("10:00")                       # a missing change is filled from yesterday's close
    miss[0]["F"][FE][3] = None
    assert f.fut_clean(miss, FD)[0]["F"][FE][3] == 120


# 6 — unreadable times
@pytest.mark.parametrize("t", ["garbage", "", None, "NaT", 5, "2026-11-26T10:00:00",
                               "2026-11-27T10:00:30+05:30"])
def test_one_bad_timestamp_does_not_kill_the_chart(fut_env, t):
    rows = _day()
    rows[40] = dict(rows[40], t=t)
    rows.append({"F": {FE: [1, 1, 1, 1, 1]}})                         # no time at all
    st = _draw_fut(rows)
    assert len(st.specs) == 2
    assert _path(rows)["level"].iloc[-1] == _path(_day())["level"].iloc[-1]
    assert {r["t"][:10] for r in f.fut_clean(rows, FD)} == {"2026-11-27"}
    rows2 = _day()[::-1]                                              # out of order
    assert f.fut_clean(rows2, FD) == f.fut_clean(_day(), FD)
    assert _path(rows2)["level"].tolist() == _path(_day())["level"].tolist()


# 7 — the marker never flattens the line
def test_official_marker_never_flattens_the_line(fut_env):
    g = _path(_day())
    dom = f._fut_y_domain(g)
    span = g["level"].max() - min(g["level"].min(), 0)
    for of in (-500_000.0, -29_203.0, 0.0, 9_000.0, 46_000.0, 900_000.0):
        y, lab, d, on = f.fut_marker(of, dom)
        assert d[0] <= y <= d[1] and span / (d[1] - d[0]) >= 0.4
        assert (y == of) == on and ("off this scale" in lab) == (not on)
    assert "▼" in f.fut_marker(-500_000.0, dom)[1] and "▲" in f.fut_marker(900_000.0, dom)[1]
    flat = f._fut_y_domain(pd.DataFrame(dict(level=[0.0], y0=[0.0])))
    assert flat[0] < 0 < flat[1]
    fut_env(-500_000 + 450_000)
    spec = str(_draw_fut(_day()).specs[0])
    assert "off this scale" in spec


def test_both_panels_share_one_clock_with_room_for_the_last_label(fut_env):
    def x_of(spec):
        return next(l["encoding"]["x"] for l in spec["layer"] if "t0" in str(l.get("encoding")))
    for rows in (_day(), _day(start="12:40"), _day("09:40")):
        oi, px = (x_of(s) for s in _draw_fut(rows).specs)
        assert oi["scale"] == px["scale"] and oi["axis"] == px["axis"]
        last = oi["scale"]["domain"][1]
        assert (last["hours"], last["minutes"]) > tuple(map(int, rows[-1]["t"][11:16].split(":"))) \
            or rows[-1]["t"][11:16] == "15:29" and last["hours"] == 15 and last["minutes"] > 30
        tick = oi["axis"]["values"][0]
        assert (tick["hours"], tick["minutes"]) == (9, 15)            # also on a late start


# expiry day
def _exp_day(d_near, d_next=200.0, exp="2026-11-27", dp=1.0):
    """Two contracts, a reading a minute; OI moves d_near / d_next a minute."""
    n = _day("10:29")
    for m, r in enumerate(n):
        px = 25_000.0 + dp * m
        r["F"] = {exp: [px, 25_000.0, 100_000.0 + d_near * m, d_near * m, 1.0],
                  FE: [px + 50, 25_050.0, 90_000.0 + d_next * m, d_next * m, 1.0]}
    return n


def _states(rows, exp="2026-11-27"):
    fb = f.fut_blocks(rows, 15, FD)
    return (set(fb[fb["expiry"] == exp]["state"]), set(fb[fb["expiry"] == FE]["state"]),
            set(fb[fb["expiry"] == exp]["lean"]))


@pytest.mark.parametrize("dp,own", [(1.0, "Long build-up"), (-1.0, "Short build-up")])
def test_expiry_day_marks_only_the_expiring_month(monkeypatch, dp, own):
    monkeypatch.setattr(f, "sessions_left", lambda d, e: (e - d).days)
    near, nxt, lean = _states(_exp_day(-200.0, dp=dp))
    assert near == {"Roll / settle"} and lean == {0}      # not unwinding / covering
    assert nxt == {own}                                    # December keeps its own colour
    # settling needs no buyer next door: the next month flat or falling changes nothing
    assert _states(_exp_day(-200.0, 0.0, dp=dp))[0] == {"Roll / settle"}
    # a flat price does not hide it either; real quiet and a real build stay what they are
    assert _states(_exp_day(-200.0, dp=0.0))[0] == {"Roll / settle"}
    assert _states(_exp_day(-1.0))[0] == {"Quiet"}
    assert "Long build-up" in _states(_exp_day(+200.0, dp=1.0))[0]
    # one contract only in the feed
    one = [dict(r, F={"2026-11-27": r["F"]["2026-11-27"]}) for r in _exp_day(-200.0)]
    assert set(f.fut_blocks(one, 15, FD)["state"]) == {"Roll / settle"}
    g = f.fut_path(f.fut_blocks(_exp_day(-200.0), 15, FD), "2026-11-27", 15)
    assert set(g["lab"]) == {""} and set(g["kind"]) <= set(f.FUT_PATH_COLORS)


def test_roll_window_includes_expiry_day_and_ends_there(monkeypatch):
    monkeypatch.setattr(f, "sessions_left", lambda d, e: (e - d).days)
    for left, want in ((0, True), (1, True), (5, True), (6, False), (30, False)):
        assert f.in_roll(FD, (FD + dt.timedelta(days=left)).isoformat()) is want
    assert f.in_roll(FD, "2026-11-26") is False            # dead contract still in the feed
    monkeypatch.setattr(f, "sessions_left", lambda d, e: None)
    assert f.in_roll(FD, "2026-11-27") is False
    # the day before expiry keeps the old rule: both months marked
    monkeypatch.setattr(f, "sessions_left", lambda d, e: 1)
    near, nxt, _ = _states(_exp_day(-200.0, exp="2026-11-28"), "2026-11-28")
    assert "Roll" in near and "Roll" in nxt and "Roll / settle" not in near


def test_expiry_day_hole_with_one_reading_is_not_called_settling(monkeypatch):
    monkeypatch.setattr(f, "sessions_left", lambda d, e: 0)
    rows = [r for r in _exp_day(-200.0) if not "09:30" <= r["t"][11:16] <= "10:28"]
    fb = f.fut_blocks(rows, 15, FD)
    last = fb[fb["expiry"] == "2026-11-27"].iloc[-1]
    assert last["n_in"] == 1 and last["state"] == "Unclear"


def test_roll_share_is_an_upper_bound_from_real_moves():
    assert f.roll_share(-30_000, 60_000, 100) == 0.5
    assert f.roll_share(-90_000, 60_000, 100) == 1.0       # capped
    for a, b in ((30_000, 60_000), (-30_000, -5), (-50, 60_000), (-30_000, 50), (0, 0),
                 (None, 1e5), (np.nan, 1e5)):
        assert f.roll_share(a, b, 100) is None


def test_expiry_day_chart_gives_the_dying_month_no_view(fut_env, monkeypatch):
    monkeypatch.setattr(f, "sessions_left", lambda d, e: (e - d).days)
    st = _draw_fut(_exp_day(-100.0, 200.0))
    heads = [x for x in st.text if "futures**" in x]
    assert "closing / settling" in heads[0] and "reads" not in heads[0]
    assert "live reads **long build** :orange[(part may be rolled in)]" in heads[1]
    assert "up to 50% of the rise" in st.all and "live, which tends" in st.all
    # evening file in: both legs official, and still no word on the dying month
    monkeypatch.setattr(f, "fut_official", lambda c, d: {
        "2026-11-27": (40_000 * 65.0, -60_000 * 65.0), FE: (170_000 * 65.0, 80_000 * 65.0)})
    st = _draw_fut(_exp_day(-100.0, 200.0))
    heads = [x for x in st.text if "futures**" in x]
    assert "reads" not in heads[0] and "up to 75% of the rise" in st.all
    # one leg official only: never mix the two sources
    monkeypatch.setattr(f, "fut_official", lambda c, d: {
        FE: (170_000 * 65.0, 80_000 * 65.0)})
    assert "up to 50% of the rise" in _draw_fut(_exp_day(-100.0, 200.0)).all
    # far from expiry there is no such note
    monkeypatch.setattr(f, "sessions_left", lambda d, e: 20)
    t = _draw_fut(_exp_day(-100.0, 200.0, exp="2026-12-24")).all
    assert "could be positions moved" not in t and "rolled in" not in t


# 8 — the block after a hole keeps the state of what was seen in it
def test_block_after_a_hole_keeps_its_own_state():
    rows = [r for r in _day("12:00", skip=[("11:08", "11:31")])]
    g = _path(rows)
    i = g.index[g["kind"] == f.FUT_HOLE_KIND]
    assert len(i) == 1
    nxt = g.loc[i[0] + 1]
    assert nxt["block"] == pd.Timestamp("2026-11-27 11:30") and nxt["kind"] == "Long build-up"
    assert nxt["d_oi"] == pytest.approx(120 * 12)                     # 11:32 -> 11:44 only
    assert g["level"].iloc[-1] == pytest.approx(rows[-1]["F"][FE][3])
    assert list(g["t0"][1:]) == list(g["t"][:-1])
    # a hole that only eats a block's tail: the next block must not be charged with it
    g2 = _path(_day("12:00", skip=[("10:20", "10:31")]))
    assert (g2["kind"] == f.FUT_HOLE_KIND).sum() == 1
    # a short silence inside a block, or a slow 4-min feed, is not a hole
    assert f.FUT_HOLE_KIND not in set(_path(_day("12:00", skip=[("10:18", "10:24")]))["kind"])
    assert f.FUT_HOLE_KIND not in set(_path(_day("12:00")[::4])["kind"])
    # one reading after the hole: nothing seen, only the hole is drawn
    g3 = _path([r for r in _day("11:30", skip=[("11:01", "11:29")])])
    assert g3["kind"].iloc[-1] == f.FUT_HOLE_KIND
    fb3 = f.fut_blocks(_day("11:30", skip=[("11:01", "11:29")]), 15, FD)
    assert fb3["state"].iloc[-1] == "Unclear" and fb3["n_in"].iloc[-1] == 1   # not 'Quiet'


# 9 — the verdict looks at size, not only at the sign
@pytest.mark.parametrize("live,of,want", [
    (9_870, -29_203, "wrong"), (-2_878, -31_584, "missed"), (8_901, 1_712, "missed"),
    (-30_996, -39_756, "near"), (29_097, 29_147, "near"), (0, -5_000, "missed"),
    (1, -15, "near"), (9_870, -50, "missed"), (40, -60, "near"), (0, 0, "near")])
def test_verdict_by_size_and_sign(live, of, want):
    assert f.fut_verdict(live, of, 100_000) == want


def test_chart_warns_on_size_and_stays_quiet_on_a_log_that_stops_early(fut_env):
    live = _day()[-1]["F"][FE][3]
    fut_env(live * 4)
    assert "cannot be trusted that day" in _draw_fut(_day()).all
    fut_env(-live)
    assert "opposite sign" in _draw_fut(_day()).all
    fut_env(live + 10)
    t = _draw_fut(_day()).all
    assert "opposite sign" not in t and "cannot be trusted" not in t
    fut_env(-live)
    t = _draw_fut(_day("14:00")).all
    assert "not comparable" in t and "opposite sign" not in t


def test_fut_lots_tie_exactly_per_contract_or_not_at_all(fut_env):
    rows = [dict(r, F=dict(r["F"], **r2["F"], **r3["F"])) for r, r2, r3 in zip(
        _day(), _day(e=FE2, base=20_000.0, step=1.0), _day(e="2027-02-23", base=40.0, step=1.0))]
    off = {FE: (100_500 * 65.0, 500 * 65.0), FE2: (20_500 * 65.0, 500 * 65.0),
           "2027-02-23": (60 * 65.0, 20 * 65.0)}
    assert f.fut_lots(rows, off) == {FE: 65, FE2: 65, "2027-02-23": 65}
    assert f.fut_lots(rows, dict(off, **{FE2: (20_500 * 75.0, 500 * 75.0)})) == {FE: 65, FE2: 75}
    other = dict(off, **{FE: (100_500 * 65.0 + 65 * 30, 500 * 65.0)})   # another day's file
    assert FE not in f.fut_lots(rows, other)
    assert f.fut_lots(rows, {}) == {} and f.fut_lots([], off) == {}
    fut_env(-500, base=100_030.0)
    t = _draw_fut(_day()).all
    assert "does not tie" in t and "official OI" not in t


# ── audit of 1 Dec 2026: one 'yesterday's OI', evidence instead of a word ────────────────
A, B_ = 273_238.0, 159_464.0                     # the 26,000 call's two figures that morning


def _crow(hm, cells, u=26_000.0, d="2026-12-01", e="2026-12-01"):
    """A compact chain row; cells = {(K, side): (ltp, oi, doi, vol, iv)}."""
    ks = sorted({k for k, _ in cells})
    none = [None] * f.NF
    pack = lambda c: none if c is None else [c[0], 0.0, c[1], c[2], c[3], c[4], None, None]  # noqa: E731
    return {"t": f"{d}T{hm}", "e": e, "u": u, "a": 26_000.0, "F": u,
            "k": [[k, *pack(cells.get((k, "CE"))), *pack(cells.get((k, "PE")))] for k in ks],
            "v": [[k, (cells.get((k, "CE")) or [None] * 5)[4],
                   (cells.get((k, "PE")) or [None] * 5)[4]] for k in ks]}


def _flip_rows(bases, n_k=10):
    """A reading a minute from 09:19; every strike's yesterday figure follows `bases`."""
    out = []
    for i, b in enumerate(bases):
        oi = 330_000.0 + 1_000 * i
        out.append(_crow(f"09:{19 + i:02d}:05", {(25_800.0 + 50 * j, sd): (
            50.0, oi + j, oi + j - (b + j), 1e6 + i, 12.0)
            for j in range(n_k) for sd in ("CE", "PE")}))
    return out


@pytest.mark.parametrize("seq,want", [
    ([A, A, B_, B_, A, A, B_, B_, B_, B_, B_], B_),          # the real morning
    ([A] * 25 + [B_] * 5, B_),                               # a later correction wins
    ([A] * 25 + [B_] * 4, A),                                # not yet held
    ([B_] * 30 + [A] + [B_] * 2, B_), ([B_] * 30 + [A], B_),  # one stale reading
    ([A] * 25 + [B_] * 6 + [A], B_),                         # a glitch must not bring it back
    ([A, B_], None), ([A, B_, 7.0], None), ([A], A), ([A, A, B_], A), ([], None), ([None, float("nan")], None),
    ([None, B_, None], B_)])
def test_settle_base(seq, want):
    assert f.settle_base(seq) == want


def test_every_reader_counts_from_the_settled_figure():
    rows = _flip_rows([A, A, B_, B_, A, A] + [B_] * 12)
    steady, base, unsettled = f.steady_rows(rows)
    assert not unsettled and set(round(v - k[0] / 50 + 516) for k, v in base.items()) == {B_}
    assert f.frame(rows)["doi"].tolist() == f.frame(steady)["doi"].tolist()
    for r in (steady, rows):                             # steady rows, and frame() on raw ones
        d = f.frame(r)
        assert (d["oi"] - d["doi"]).groupby([d["side"], d["K"]]).nunique().eq(1).all()
    assert rows[0]["k"][0][4] == 330_000.0 - A            # the log itself is never edited
    assert steady[0]["k"][0][4] == 330_000.0 - B_
    s = f.strike_states(f.frame(rows), [26_000.0], 5)
    now = f.row_sides(steady[-1])[0][26_000.0]["doi"]
    tot = s[s["side"] == "CE"]["d_oi"].sum()
    assert tot == pytest.approx(now) == pytest.approx(330_000 + 17_000 - B_)
    clean = _flip_rows([B_] * 9)
    assert f.steady_rows(clean)[0][3] is clean[3]         # nothing to change: same rows back


def test_unsettled_is_said_only_while_it_flips():
    assert f.steady_rows(_flip_rows([A, A, B_, B_]))[2]
    assert f.steady_rows(_flip_rows([A, A, B_, B_, B_, B_]))[2]
    assert not f.steady_rows(_flip_rows([A, A] + [B_] * 5))[2]
    assert not f.steady_rows(_flip_rows([B_] * 3))[2] and not f.steady_rows([])[2]
    one = _flip_rows([B_] * 8)
    one[5]["k"][0][4] = 1.0                               # one odd strike is not the feed
    assert not f.steady_rows(one)[2]


def test_a_few_odd_strikes_are_not_a_feed_flip():
    """9-30 Nov 2026 against the evening files: newly listed strikes are served with no OI
    change ('yesterday' = today's OI, the truth is 0) and 4,600,200 / 65 is not two numbers."""
    rows = _flip_rows([B_] * 12)
    for i, r in enumerate(rows):
        c = r["k"][0]                                      # new strike: 0 first, then tracks
        c[3], c[4] = 10.0 * i, 10.0 * i if i < 3 else 0.0
        c = r["k"][1]                                      # new strike, never served as 0
        c[3], c[4] = 272.0 + 7 * i, 0.0
        c = r["k"][2]
        c[3], c[4] = 4_600_200 / 65 + i, i + (1e-11 if i % 2 else 0.0)
    b, uns = f.session_bases(rows)
    k = [x[0] for x in rows[0]["k"]]
    assert b[(k[0], "CE")] == 0.0 and b[(k[1], "CE")] is None and not uns
    assert b[(k[2], "CE")] == pytest.approx(4_600_200 / 65, abs=1e-3)
    for src in (rows, f.steady_rows(rows)[0]):
        d = f.frame(src)
        z = d[d["side"] == "CE"].groupby("K")["doi"].last()
        assert z[k[0]] == 110.0 and z[k[1]] == 0.0 and z[k[2]] == pytest.approx(11.0)
    x = 4_600_200 / 65
    assert f.settle_base([1.0] * 9 + [x, x + 1e-11] * 5) == pytest.approx(x)
    late = {i: [50.0 + i] * 20 for i in range(20)} | {"new": [0.0] * 4 + [3.0] * 16}
    assert f.settle_all(late)["new"] == 0.0               # 3 was held longer, and is wrong
    assert f.settle_all({}) == {} and f.settle_all({1: []}) == {1: None}
    # the feed really flips: then the zero of a stale version must not win
    flip = {i: [0.0] * 3 + [500.0 + i] * 6 for i in range(10)}
    assert f.settle_all(flip) == {i: 500.0 + i for i in range(10)}


def test_the_evening_file_decides_only_when_it_ties():
    rows = _flip_rows([A] * 8 + [B_] * 2)                 # held long, and wrong
    keys = {(25_800.0 + 50 * j, sd): j for j in range(10) for sd in ("CE", "PE")}
    truth = {k: B_ + j for k, j in keys.items()}
    assert f.session_bases(rows)[0][(26_000.0, "CE")] == A + 4
    b, uns = f.session_bases(rows, truth)
    assert b[(26_000.0, "CE")] == B_ + 4 and not uns
    other = {k: 7.0 + j for k, j in keys.items()}          # another session's file
    assert f.session_bases(rows, other)[0][(26_000.0, "CE")] == A + 4
    few = dict(list(truth.items())[:3])
    k3 = list(few)[0]
    assert f.session_bases(rows, few)[0][k3] == A + keys[k3]


def test_futures_second_version_is_recounted_not_lost():
    rows = _day("10:00")
    for r in rows[2:6]:                                    # the same other figure comes back
        r["F"][FE][3] += 1_085
    c = f.fut_clean(rows, FD)
    assert all(r["F"][FE][2] for r in c)
    assert {r["F"][FE][2] - r["F"][FE][3] for r in c} == {100_000.0}
    two = [dict(r, F=dict(r["F"], **r2["F"])) for r, r2 in
           zip(_day("10:00"), _day("10:00", e=FE2, base=20_000.0, step=10.0))]
    for e, x in ((FE, 650), (FE2, 204)):                   # one reading, every contract off
        two[3]["F"][e] = list(two[3]["F"][e])
        two[3]["F"][e][3] += x
    c = f.fut_clean(two, FD)
    assert c[3]["F"][FE][2] - c[3]["F"][FE][3] == 100_000.0 and c[3]["F"][FE2][2]


# evidence --------------------------------------------------------------------------------
def _ev_rows(side="CE", dpx=-1.0, div=-0.1, doi=8_000.0, dvol=40_000.0, upto=25, jump=None):
    """26,000 strike, a reading a minute from 09:15: steady drift in premium, IV, OI, volume."""
    out = []
    for m in range(upto):
        p, iv = 100.0 + dpx * m, 20.0 + div * m
        if jump:
            p, iv = jump(m, p, iv)
        oi = 1e6 + doi * m
        out.append(_crow(f"09:{15 + m:02d}:30", {(26_000.0, side): (
            p, oi, oi - 1e6, 1e6 + dvol * m, iv)}))
    return f.frame(out)


def _ev(df, side="CE", mins=5, hm="09:25", exp=False, d=None):
    cell = pd.DataFrame([dict(K=26_000.0, side=side, block=pd.Timestamp(f"2026-12-01 {hm}"))])
    return f.evidence(df, cell, mins, exp)[0]


@pytest.mark.parametrize("dpx,div,doi,want", [
    (-1.0, -0.1, 8_000, "Short build-up"), (1.0, 0.1, 8_000, "Long build-up"),
    (1.0, 0.1, -8_000, "Short covering"), (-1.0, -0.1, -8_000, "Long unwinding")])
def test_evidence_confirms_when_everything_agrees(dpx, div, doi, want):
    e = _ev(_ev_rows(dpx=dpx, div=div, doi=doi))
    assert e["state"] == want and e["why"] == ""
    assert e["d_px"] == pytest.approx(5 * dpx) and e["div"] == pytest.approx(5 * div)
    assert e["vol"] == pytest.approx(200_000)


@pytest.mark.parametrize("kw,exp,why", [
    (dict(div=0.1), False, "opposite"), (dict(div=-0.04), False, "just the index"),
    (dict(div=-0.08), True, "just the index"), (dict(dvol=500_000.0), False, "churn"),
    (dict(dvol=0.0), False, "churn"), (dict(doi=100.0), False, "hardly moved"),
    (dict(dpx=0.0), False, "hardly moved"), (dict(upto=15), False, "too early"),
    (dict(upto=16), False, "too early"), (dict(div=float("nan")), False, "no IV")])
def test_evidence_refuses_with_the_reason(kw, exp, why):
    e = _ev(_ev_rows(**kw), exp=exp)
    assert e["state"] is None and why in e["why"], e


def test_evidence_first_block_hole_and_unknown_strike():
    assert "first block" in _ev(_ev_rows(), hm="09:15")["why"]
    df = _ev_rows()
    gap = df[(df["t"].dt.minute < 18) | (df["t"].dt.minute >= 26)]
    assert "hole" in _ev(gap)["why"]
    assert _ev(df, side="PE")["why"] == "no readings"
    assert f.evidence(df, pd.DataFrame(columns=["K", "side", "block"]), 5, False) == []


@pytest.mark.parametrize("m0,cut", [(8, "2 min earlier"), (9, "earlier"), (15, "later"),
                                    (16, "2 min later")])
def test_evidence_dies_when_a_recut_changes_the_word(m0, cut):
    """One strong tick near an edge: the block as cut says writers, a re-cut says buyers."""
    def jump(m, p, iv):
        return (p + 60.0, iv) if m >= m0 and cut.endswith("later") else \
            (p - 60.0, iv) if m < m0 and cut.endswith("earlier") else (p, iv)
    e = _ev(_ev_rows(jump=jump))
    assert e["state"] is None
    assert "cut" in e["why"] and cut.split()[-1] in e["why"], e


def test_evidence_the_real_1_dec_records_name_nobody():
    """26,000 call and 25,900 put, 09:20 block, as logged: the page said 'call writers in',
    'put buyers in', both 'push the index DOWN'; it rose 90 points in the next 6 minutes."""
    hm = ["09:19:08", "09:20:01", "09:20:59", "09:21:59", "09:22:39", "09:23:35", "09:24:05",
          "09:25:29", "09:27:15"]
    ce = [(76.25, 329726, 745009, 12.26), (65.5, 330942, 862371, 11.69),
          (58.05, 353222, 976750, 12.1), (58.35, 384142, 1071658, 11.8),
          (68.2, 413450, 1165380, 11.75), (61.0, 415449, 1265690, 11.39),
          (53.05, 442510, 1336824, 11.51), (60.1, 463171, 1448395, 11.25),
          (81.95, 475847, 1752459, 11.59)]
    pe = [(40.7, 212268, 494553, 12.15), (41.45, 223728, 556071, 11.48),
          (51.8, 236319, 657516, 11.79), (48.0, 251384, 732892, 11.53),
          (40.45, 266955, 782976, 11.63), (41.35, 276158, 840662, 11.2),
          (48.45, 284920, 882593, 11.15), (39.5, 292798, 976542, 10.96),
          (30.35, 299741, 1124182, 11.54)]
    df = f.frame([_crow(t, {(26_000.0, "CE"): (c[0], c[1], c[1] - 159_464, c[2], c[3]),
                            (25_900.0, "PE"): (p[0], p[1], p[1] - 152_795, p[2], p[3])})
                  for t, c, p in zip(hm, ce, pe)])
    st_ = f.strike_states(df, [25_900.0, 26_000.0], 5)
    b = st_[st_["block"] == pd.Timestamp("2026-12-01 09:20")].set_index("side")
    assert b.loc["CE", "d_oi"] == 112_784 and b.loc["PE", "d_oi"] == 72_652
    cells = b.reset_index()
    ev = {r.side: e for r, e in zip(cells.itertuples(), f.evidence(df, cells, 5, True))}
    assert ev["CE"]["state"] is None and "cut" in ev["CE"]["why"]
    assert ev["PE"]["state"] is None and "opposite" in ev["PE"]["why"]
    txt = f.event_text("CE", 112_784, ev["CE"])
    assert "call OI +112,784" in txt and "premium -23.20" in txt and "IV -0.75" in txt
    assert "can't tell who" in txt and "writers" not in txt


def test_evidence_counts_back_the_same_way():
    df = _ev_rows(upto=40)
    anc = df["t"].max()
    s = f.strike_states(df, [26_000.0], 5, "premium", anc)
    ev = f.evidence(df, s, 5, False, anc)
    assert "too early" in ev[-1]["why"]
    assert {e["state"] for e in ev[2:-1]} == {"Short build-up"}
    for r, e in list(zip(s.itertuples(), ev))[2:-1]:
        assert e["d_px"] == pytest.approx(r.d_px)
    # a reading ON the edge belongs to the block it closes (a drift that speeds up shows it)
    df = _ev_rows(upto=40, jump=lambda m, p, iv: (200.0 - 0.1 * m * m, iv))
    s = f.strike_states(df, [26_000.0], 5, "premium", df["t"].max())
    for r, e in list(zip(s.itertuples(), f.evidence(df, s, 5, False, df["t"].max())))[2:]:
        assert e["d_px"] == pytest.approx(r.d_px)


def test_evidence_expiry_afternoon_names_nobody():
    rows = [_crow(f"14:{m:02d}:30", {(26_000.0, "CE"): (
        100.0 - m, 1e6 + 8e3 * m, 8e3 * m, 1e6 + 4e4 * m, 20 - 0.2 * m)}) for m in range(30)]
    df = f.frame(rows)
    assert "after 14:00" in _ev(df, hm="14:10", exp=True)["why"]
    assert _ev(df, hm="14:10", exp=False)["state"] == "Short build-up"


def test_back_note_hover_in_plain_words():
    def df(ois):
        return f.frame([_crow(f"09:{20 + i:02d}:00", {(26_000.0, "CE"): (50.0, o, 0.0, 1e6,
                                                                          12.0)})
                        for i, o in enumerate(ois)])
    t = "2026-12-01T09:24:00"
    tip = f.back_tip(f.taken_back(df([0] * 4 + [100, 90, 40]), 26_000.0, "CE", t, 100.0), "CE")
    assert "went up by 100 (0 → 100)" in tip and "there are 40 (-60 since" in tip
    assert "40 of the 100 still stand (40%) and 60 have closed again" in tip
    assert "not whether the same traders" in tip
    tip = f.back_tip(f.taken_back(df([100] * 4 + [0, 20, 60, 130]), 26_000.0, "CE", t, -100.0),
                     "PE")
    assert "open puts went down by 100 (100 → 0)" in tip
    assert "new contracts replaced all 100 by 09:27, and 30 more were opened on top" in tip
    tip = f.back_tip(f.taken_back(df([100] * 4 + [0, 20, 60]), 26_000.0, "CE", t, -100.0), "CE")
    assert "60 of them have been replaced by new contracts and 40 are still closed (40%)" in tip
    tip = f.back_tip(f.taken_back(df([0] * 4 + [100, 50, -20]), 26_000.0, "CE", t, 100.0), "CE")
    assert "all 100 have closed again by 09:26, and 20 more besides" in tip
    tip = f.back_tip(f.taken_back(df([0] * 4 + [100, 260]), 26_000.0, "CE", t, 100.0), "CE")
    assert "More were opened after it: 160" in tip
    tip = f.back_tip(f.taken_back(df([200] * 4 + [100, 40]), 26_000.0, "CE", t, -100.0), "CE")
    assert "Closing went on after it: 60 more closed" in tip
    assert f.back_tip(None, "CE") == "" and f.back_tip(dict(t=None, left=0.4), "CE") == ""
    # on the line: a hover in orange on the page, plain in a notification
    al = pd.DataFrame([dict(block=pd.Timestamp("2026-12-01 09:20"), t=pd.Timestamp(t),
                            K=26_000.0, side="CE", d_oi=100.0, state="Long build-up", lean=1.0,
                            ratio=5.0, typical=20.0, share=np.nan, gap=False, undone=False)])
    d = df([0] * 4 + [100, 90, 40])
    page = f.alert_lines(al, 0, None, False, None, d, True)[0]
    assert f'<span style="color:{f.NOTE_ORANGE}">' in page and 'class="ifh"' in page
    assert ":orange[" not in page and "40 of the 100 still stand" in page
    assert page.count("**") % 2 == 0
    plain = f.alert_lines(al, 0, None, False, None, d, False)[0]
    assert (":orange[half of it was gone by 09:26 · -60 since · 40 of it still there (40%)]"
            in plain and "<" not in plain)
    assert f._notes([]) == "" and f._notes(["a", "b"]) == " · :orange[a · b]"


def test_taken_back_and_notes():
    def df(ois):
        return f.frame([_crow(f"09:{20 + i:02d}:00" if i < 40 else f"10:{i - 40:02d}:00", {
            (26_000.0, "CE"): (50.0, o, 0.0, 1e6, 12.0)}) for i, o in enumerate(ois)])
    t = "2026-12-01T09:24:00"
    tb = f.taken_back(df([0, 0, 0, 0, 100, 100, 80, 50, 40, 160]), 26_000.0, "CE", t, 100.0)
    assert str(tb["t"])[11:16] == "09:27"
    assert f.back_note(tb) == "half of it was gone by 09:27, built again: +60 more since"
    tb = f.taken_back(df([0, 0, 0, 0, 100, 90, 40]), 26_000.0, "CE", t, 100.0)
    assert f.back_note(tb) == "half of it was gone by 09:26 · -60 since · 40 of it still there (40%)"
    tb = f.taken_back(df([100, 100, 100, 100, 0, 20, 60]), 26_000.0, "CE", t, -100.0)
    assert tb["t"] is not None                                # a closing block refilled
    tb = f.taken_back(df([0, 0, 0, 0, 100, 95, 110]), 26_000.0, "CE", t, 100.0)
    assert tb["t"] is None and f.back_note(tb) == ""
    tb = f.taken_back(df([0] * 4 + [100] * 70 + [10]), 26_000.0, "CE", t, 100.0)
    assert tb["t"] is None and f.back_note(tb) == "-90 since · 10 of it still there (10%)"
    assert f.taken_back(df([0, 0, 0, 0, 100]), 26_000.0, "CE", t, 100.0) is None
    assert f.back_note(None) == ""
    # closing blocks (user, 3 Dec 2026: 25,600 call -16,073 then +41,315 showed '0% there now')
    tb = f.taken_back(df([100] * 4 + [0, 20, 60, 130]), 26_000.0, "CE", t, -100.0)
    assert tb["left"] == pytest.approx(-0.3)                  # never clamped
    assert f.back_note(tb) == "refilled by 09:27 · now +30 above where it started"
    tb = f.taken_back(df([100] * 4 + [0, 50, 100]), 26_000.0, "CE", t, -100.0)
    assert f.back_note(tb) == "refilled by 09:26 · back where it started"
    tb = f.taken_back(df([100] * 4 + [0, 20, 60]), 26_000.0, "CE", t, -100.0)
    assert f.back_note(tb) == "half refilled by 09:26 · +60 since · 40 still closed (40%)"
    tb = f.taken_back(df([200] * 4 + [100, 40]), 26_000.0, "CE", t, -100.0)
    assert f.back_note(tb) == "closing went on: -60 more since"
    tb = f.taken_back(df([0] * 4 + [100, 50, -20]), 26_000.0, "CE", t, 100.0)
    assert f.back_note(tb) == "all of it closed again by 09:26 · OI now 20 below where it started"
    assert f.back_note(dict(t=None, left=0.4)) == "40% of it still there"   # an old record
    for ois, d in (([100] * 4 + [0, 20, 60, 130], -100.0), ([0] * 4 + [100, 50, -20], 100.0)):
        assert "0% there now" not in f.back_note(f.taken_back(df(ois), 26_000.0, "CE", t, d))
    assert "settle" in f.expiry_note(-5) and "settle" not in f.expiry_note(5)


def test_no_arrow_and_no_name_in_records_and_alerts(tmpdir_fno, monkeypatch):
    """The whole 🏆 and ⚡ text on a morning like 1 Dec."""
    import contextlib
    import inspect
    text = []

    class S:
        session_state = {}

        def markdown(self, x, **k):
            text.append(x)

        caption = markdown

        def container(self, **k):
            return contextlib.nullcontext()

        expander = lambda self, *a, **k: contextlib.nullcontext()  # noqa: E731
    df = _ev_rows(div=0.1, upto=40)
    stt = f.strike_states(df, [26_000.0], 5)
    prior = dict(day="2026-11-30", block="13:15", K=25_900.0, d_oi=-100.0, a=100.0,
                 state="Short covering", lean=1.0)
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 12, 1, 16, 0))
    monkeypatch.setattr(f, "cycle_prior", lambda *a: dict(
        prev_exp=dt.date(2026, 11, 23), logged=[dt.date(2026, 11, 26)],
        missing=[dt.date(2026, 11, 25)], max={"CE": prior}, start_is_log=False))
    lat = {"t": "2026-12-01T15:29:00", "e": "2026-12-01"}
    f._cycle_alerts(S(), "NIFTY", stt, 5, 26_000.0, [26_000.0], lat, df)
    al = pd.DataFrame([dict(block=pd.Timestamp("2026-12-01 09:25"), t=pd.Timestamp(
        "2026-12-01 09:29:30"), K=26_000.0, side="CE", d_oi=40_000.0, state="Short build-up",
        lean=-1, ratio=9.0, typical=100.0, share=0.05, gap=False, undone=False)])
    text += f.alert_lines(al, 26_000.0, None, True, 5, df)
    body = "\n".join(x for x in text if "Who traded is not" not in x)
    for word in ("helps the index", "pushes the index", "settling", "writers in",
                 "🔴", "🟢"):
        assert word not in body.lower() and word not in body, word
    assert "▲ call buyers in</span><span" in body        # the word, coloured; the rest is hover
    assert "#21c354" in body and "textbook" in body
    assert "most probable" not in body and "(fair" not in body and "(weak" not in body
    assert "Fair: the IV is clear, but the premium moved the other way" in body
    assert body.count('class="ift"') == 5 and "</span>" in body   # 4 + the note's hover
    assert "since the block ended" in body
    assert "since Thu 26 Nov" in body and "25 Nov not logged" in body
    assert "since Wed 25 Nov" not in body and "opened on the contract's last day" in body
    assert all(x.count("**") % 2 == 0 for x in text)
    import eqbtst.index_alerts as ia
    src = inspect.getsource(ia.scan)
    assert "_who(" not in src and "index UP" not in src


def _g(d_oi=100.0, cuts=(1, 1, 1, 1, 1), ois=None, state=None, why="IV says the opposite",
       div=None, d_px=1.0, other=np.nan, exp=False):
    ois = ois or [d_oi] * 5
    return f.probable(d_oi, list(zip(map(float, cuts), ois)), dict(
        state=state, why=why, d_px=d_px, div=float(cuts[0]) if div is None else div), other, exp)


@pytest.mark.parametrize("d_oi,iv,word", [(9.0, 1, "Long build-up"), (9.0, -1, "Short build-up"),
                                          (-9.0, 1, "Short covering"), (-9.0, -1, "Long unwinding")])
def test_probable_is_oi_then_iv_not_premium(d_oi, iv, word):
    g = _g(d_oi, [iv] * 5, d_px=-99.0 * iv)
    assert g == dict(guess=word, strength="fair", votes=(5, 5), basis="IV")


def test_probable_strength():
    nan = float("nan")
    assert _g(state="Long build-up", why="")["strength"] == "strong"
    assert _g(cuts=(1, 1, 1, 1, -1))["strength"] == "fair"
    assert _g(cuts=(1, 1, 1, -1, -1))["strength"] == "weak"
    assert _g(cuts=(-1, 1, 1, 1, 1)) == dict(guess="Long build-up", strength="weak",
                                             votes=(4, 5), basis="IV")   # the shown cut differs
    assert _g(cuts=(1, 1, 1, 1, 1), ois=[100, 100, -5, 100, 100])["strength"] == "weak"
    assert _g(cuts=(1, 1, 1, 1, 1), ois=[100, 100, nan, 100, 100])["strength"] == "weak"
    for why in ("too early: x", "churn: x", "a hole in the log", "expiry day after 14:00: x",
                "IV moved under 0.25", "OI or premium hardly moved"):
        assert _g(why=why)["strength"] == "weak", why
    assert _g(why="changes when the block is cut 1 min later")["strength"] == "fair"
    small = [0.24] * 5
    assert _g(cuts=small)["strength"] == "weak"
    assert _g(cuts=[0.3] * 5)["strength"] == "fair"
    assert _g(cuts=[0.3] * 5, exp=True)["strength"] == "weak"
    assert _g(cuts=[0.6] * 5, exp=True)["strength"] == "fair"


def test_probable_fallbacks_and_nothing():
    nan = float("nan")
    none = [nan] * 5
    assert _g(cuts=none, div=nan, other=-2.0)["basis"] == "other side"
    assert _g(cuts=none, div=nan, other=-2.0)["guess"] == "Short build-up"
    g = _g(cuts=none, div=nan, d_px=-1.0)
    assert g == dict(guess="Short build-up", strength="weak", votes=(0, 5), basis="premium")
    assert _g(cuts=none, div=nan, d_px=0.0)["guess"] is None
    assert _g(cuts=none, div=nan, d_px=nan)["guess"] is None
    assert _g(0.0)["guess"] is None and _g(nan)["guess"] is None
    assert _g(cuts=(1e-9, 0, 0, 0, 0), d_px=-1.0)["basis"] == "premium"   # float dust is no sign
    assert _g(cuts=(1, -1, 0, 0, 0))["guess"] == "Long build-up"           # tie: the shown cut
    assert _g(cuts=(0, -1, 1, 0, 0))["guess"] == "Short build-up"          # ... then the first
    # a confirmed reading is never contradicted by the vote
    assert _g(cuts=(-1,) * 5, state="Long build-up", why="")["guess"] == "Long build-up"


def test_probable_on_the_real_line_and_its_boxes():
    """The whole chain -> evidence -> text path, with every number in the boxes."""
    df = _ev_rows(div=0.1, upto=40)
    s = f.strike_states(df, [26_000.0], 5)
    c = s[(s["block"] == pd.Timestamp("2026-12-01 09:25")) & (s["side"] == "CE")]
    e = f.evidence(df, c, 5, False, guess=True)[0]
    plain = f.evidence(df, c, 5, False)[0]
    assert {k: e[k] for k in plain if k != "why"} == pytest.approx(
        {k: v for k, v in plain.items() if k != "why"}) and e["why"] == plain["why"]
    assert e["guess"] == "Long build-up" and e["strength"] == "fair" and e["votes"] == (5, 5)
    assert e["px"][1] - e["px"][0] == pytest.approx(e["d_px"])
    assert e["iv"][1] - e["iv"][0] == pytest.approx(e["div"])
    assert e["atm"] == pytest.approx(e["div"])               # this IS the ATM strike
    t = f.ev_tips("CE", e)
    assert set(t) == {"px", "iv", "vol", "who"}
    assert f"{e['px'][0]:,.2f} to {e['px'][1]:,.2f}" in t["px"]
    assert "dearer" in t["iv"] and "with the whole chain" in t["iv"]
    assert "OPENED" in t["who"] and "5 of 5 cuts" in t["who"] and "Fair" in t["who"]
    for x in t.values():                                     # would break the line's markdown
        assert not any(q in x for q in ("**", " → ", " · ", "<", ":orange", "index UP"))
    a, b = f.event_text("CE", 1.0, e), f.event_text("CE", 1.0, e, True)
    import re
    assert "<" not in a
    assert re.sub(r"</?span[^>]*>", "", re.sub(r'<span class="ift">.*?</span>', "", b)).replace(
        "▲ ", "") == a
    assert b.count("<span") == b.count("</span>") == 9 and "▲" not in a and "color" not in a
    # first block of the day: nothing before it to compare with
    c = s[(s["side"] == "CE")].sort_values("block").head(1)
    e0 = f.evidence(df, c, 5, False, guess=True)[0]
    assert "can't tell who: the session's first block" in f.event_text("CE", 1.0, e0, True)
    assert f.ev_tips("CE", e0) == {}


def test_tips_say_what_the_index_did_and_warn_on_expiry():
    base = dict(d_px=5.0, div=-1.0, vol=100.0, state=None, why="expiry day after 14:00: x",
                guess="Short build-up", strength="weak", votes=(4, 5), basis="IV",
                px=(10.0, 15.0), iv=(20.0, 19.0), doi=50.0, atm=0.5)
    up = lambda sd, du, **k: f.ev_tips(sd, dict(base, d_u=du, **k))  # noqa: E731
    assert "that way" in up("CE", 10.0)["px"] and "OTHER way" in up("CE", -10.0)["px"]
    assert "OTHER way" in up("PE", 10.0)["px"] and "that way" in up("PE", -10.0)["px"]
    assert "way" not in up("CE", 0.0)["px"] and "index moved" not in up("CE", np.nan)["px"]
    assert "cheaper" in up("CE", 1.0)["iv"] and "1.50 points below" in up("CE", 1.0)["iv"]
    assert "weak hint" in up("CE", 1.0)["iv"]
    assert "weak hint" not in up("CE", 1.0, why="")["iv"]
    assert "noise" in up("CE", 1.0, iv=(20.0, 20.04))["iv"]
    assert "At-the-money" not in up("CE", 1.0, atm=np.nan)["iv"]
    assert "iv" not in up("CE", 1.0, iv=(np.nan, 19.0)) and "px" not in up("CE", 1.0, px=(None, 1.0))
    assert "50.0%" in up("CE", 1.0)["vol"] and "vol" not in up("CE", 1.0, vol=0.0)
    assert "CLOSED" in up("CE", 1.0, doi=-50.0)["who"]
    assert "other side" in up("CE", 1.0, basis="other side")["who"]
    assert "premium alone" in up("CE", 1.0, basis="premium")["who"]


def test_a_running_block_is_too_early_not_a_hole():
    df = _ev_rows(upto=12)                                   # the last reading is 09:27
    e = _ev(df)
    assert "too early" in e["why"]
    s = f.strike_states(df, [26_000.0], 15)
    c = s[s["block"] == s["block"].max()]
    for x in f.evidence(df, c, 15, False, guess=True):
        assert "hole" not in x["why"] and x.get("strength", "weak") in ("weak", "")


def test_evidence_hands_probable_the_right_numbers(monkeypatch):
    """The block as shown first, the OTHER side's IV, and the index move with its sign."""
    rows = []
    for m in range(40):
        r = _crow(f"09:{15 + m:02d}:30", {
            (26_000.0, "CE"): (100.0 - m, 1e6 + 800.0 * m * m, 800.0 * m * m, 1e6 + 5e4 * m,
                               20 - 0.1 * m),
            (26_000.0, "PE"): (50.0 + m, 1e6, 0.0, 1e6, 30 + 0.2 * m)})
        r["u"] = 26_000.0 + 2.0 * m
        rows.append(r)
    df = f.frame(rows)
    s = f.strike_states(df, [26_000.0], 5)
    c = s[(s["block"] == pd.Timestamp("2026-12-01 09:25")) & (s["side"] == "CE")]
    got = []
    real = f.probable
    monkeypatch.setattr(f, "probable", lambda *a: got.append(a) or real(*a))
    e = f.evidence(df, c, 5, False, guess=True)[0]
    d_oi, cuts, _, other, _ = got[0]
    assert len(cuts) == 1 + len(f.EV_CUTS)
    assert cuts[0] == pytest.approx((e["div"], d_oi)) and cuts[1][1] != pytest.approx(d_oi)
    assert other == pytest.approx(0.2 * 5) and e["div"] == pytest.approx(-0.1 * 5)
    assert e["d_u"] == pytest.approx(10.0)


def test_a_young_running_block_is_too_early_not_a_hole():
    df = _ev_rows(upto=18)                # the 09:30 15-min block has 3 readings, ends 09:45
    s = f.strike_states(df, [26_000.0], 15)
    c = s[s["block"] == s["block"].max()]
    assert len(c) and all("too early" in x["why"] for x in f.evidence(df, c, 15, False))


@pytest.mark.parametrize("votes,basis,says", [
    ((3, 5), "IV", "only 3 of 5 cuts"), ((4, 5), "IV", "OI change itself flips"),
    ((0, 5), "premium", "no usable IV")])
def test_a_weak_reading_says_why_it_is_weak(votes, basis, says):
    ev = dict(strength="weak", why="IV says the opposite", votes=votes, basis=basis)
    assert says in f._why(ev)
    assert "premium moved the other way" in f._why(dict(ev, strength="fair"))
    assert f._why(dict(ev, why="churn: x")) == "churn: x"
    assert f._why(dict(ev, why="")) == "nothing confirms it"


def test_hover_box_escapes_and_stays_off_for_notifications():
    assert f._tip("a", "b", False) == "a" and f._tip("a", "", True) == "a"
    assert "&lt;b&gt; &amp;" in f._tip("a", "<b> &", True)
    got = []

    class S:
        def markdown(self, x, **k):
            got.append((x, k))
    f.tip_line(S(), "plain")
    f.tip_line(S(), f._tip("a", "b", True))
    assert got[0][0] == "plain" and got[1][0].startswith('<span class="ifl">')
    assert got[1][1]["unsafe_allow_html"] and "<style" not in got[1][0]


def _stage_world(monkeypatch, logged, n=None, gap=7):
    """logged = {day: nearest expiry}; sessions left = weekdays (no holidays)."""
    import eqbtst.index_mgmt as im
    days = sorted(logged)
    monkeypatch.setattr(f, "logged_days", lambda code: days + [dt.date(2026, 12, 2)])
    monkeypatch.setattr(f, "logged_expiries", lambda code, d: [logged.get(d, "2026-12-08")])
    monkeypatch.setattr(f, "prev_expiry", lambda code, d: dt.date(2026, 12, 8)
                        - dt.timedelta(days=gap))
    monkeypatch.setattr(im, "_sessions_after", lambda d, e: int(np.busday_count(
        d + dt.timedelta(days=1), e + dt.timedelta(days=1))))
    mx = {d: {"CE": dict(a=1000.0 * (i + 1), day=str(d)), "PE": dict(a=500.0, day=str(d))}
          for i, d in enumerate(days)}
    monkeypatch.setattr(f, "day_side_max", lambda code, d, e, s, m: mx[d])
    monkeypatch.setattr(f, "day_readings", lambda code, d, e, s, m: (n or {}).get(d, 300))


def test_stage_prior_matches_the_stage_and_skips_what_it_cannot_trust(monkeypatch):
    D = dt.date
    logged = {D(2026, 11, 4): "2026-11-10", D(2026, 11, 11): "2026-11-17",   # first sessions
              D(2026, 11, 12): "2026-11-17",                                 # a second one
              D(2026, 11, 18): "2026-11-24", D(2026, 11, 25): "2026-12-01",
              D(2026, 10, 28): "2026-11-03"}
    _stage_world(monkeypatch, logged, n={D(2026, 11, 18): 89})
    sp = f.stage_prior("NIFTY", D(2026, 12, 2), "2026-12-08", 100.0, 5)
    assert sp["left"] == 4
    assert sp["weeks"] == [D(2026, 11, 4), D(2026, 11, 11), D(2026, 11, 25)]   # 4 expiries looked
    assert sp["later"] == [] and 4000.0 not in [r["a"] for r in sp["max"].values()]
    assert sp["skipped"] == [("2026-11-24", "Wed 18 Nov only partly logged")]   # no 19 Nov
    assert sp["max"]["CE"]["a"] == 6000.0 and sp["max"]["PE"]["a"] == 500.0  # 25 Nov's
    # the first session missing: the NEXT one stands in, never an earlier one
    _stage_world(monkeypatch, {D(2026, 11, 12): "2026-11-17", D(2026, 11, 10): "2026-11-17",
                               D(2026, 11, 26): "2026-12-01", D(2026, 11, 19): "2026-11-24",
                               D(2026, 11, 18): "2026-11-24"},
                 n={D(2026, 11, 18): 50})
    sp = f.stage_prior("NIFTY", D(2026, 12, 2), "2026-12-08", 100.0, 5)
    assert sp["weeks"] == [D(2026, 11, 12), D(2026, 11, 19), D(2026, 11, 26)]
    assert sp["later"] == sp["weeks"]          # 11 Nov missing (10 Nov is earlier: not used)
    # point in time: on 25 Nov itself that day is not compared
    sp = f.stage_prior("NIFTY", D(2026, 11, 25), "2026-12-01", 100.0, 5)
    assert D(2026, 11, 25) not in sp["weeks"]
    # the next session stands in; two sessions later does not, and is said
    _stage_world(monkeypatch, {D(2026, 11, 26): "2026-12-01"})
    sp = f.stage_prior("NIFTY", D(2026, 12, 2), "2026-12-08", 100.0, 5)
    assert sp["weeks"] == sp["later"] == [D(2026, 11, 26)] and sp["skipped"] == []
    _stage_world(monkeypatch, {D(2026, 11, 27): "2026-12-01"})
    sp = f.stage_prior("NIFTY", D(2026, 12, 2), "2026-12-08", 100.0, 5)
    assert sp["weeks"] == [] and sp["skipped"] == [("2026-12-01", "not logged")]
    # expiry day has no 'next session': only expiry days
    _stage_world(monkeypatch, {D(2026, 11, 30): "2026-12-01"})
    assert f.stage_prior("NIFTY", D(2026, 12, 8), "2026-12-08", 100.0, 5)["weeks"] == []


def test_stage_prior_never_uses_this_weeks_own_days(monkeypatch):
    D = dt.date
    _stage_world(monkeypatch, {D(2026, 12, 3): "2026-12-08", D(2026, 11, 26): "2026-12-01",
                               D(2026, 11, 19): "2026-11-24", D(2026, 11, 12): "2026-11-17",
                               D(2026, 11, 5): "2026-11-10"})
    monkeypatch.setattr(f, "logged_days", lambda code: [D(2026, 11, 5), D(2026, 11, 12),
                                                          D(2026, 11, 19), D(2026, 11, 26),
                                                          D(2026, 12, 3), D(2026, 12, 4)])
    sp = f.stage_prior("NIFTY", D(2026, 12, 4), "2026-12-08", 100.0, 5)
    assert all(E != "2026-12-08" for E, _ in sp["skipped"]) and D(2026, 12, 3) not in sp["weeks"]
    assert len(sp["weeks"]) + len(sp["skipped"]) == f.STAGE_WEEKS


def test_stage_prior_is_only_for_weekly_contracts(monkeypatch):
    _stage_world(monkeypatch, {dt.date(2026, 11, 25): "2026-12-01"}, gap=35)
    assert f.stage_prior("BANKNIFTY", dt.date(2026, 12, 2), "2026-12-08", 100.0, 5) is None
    _stage_world(monkeypatch, {dt.date(2026, 11, 25): "2026-12-01"}, gap=10)
    assert f.stage_prior("NIFTY", dt.date(2026, 12, 2), "2026-12-08", 100.0, 5) is not None
    assert f.stage_prior("NIFTY", dt.date(2026, 12, 2), "bad", 100.0, 5) is None
    monkeypatch.setattr(f, "prev_expiry", lambda code, d: None)
    assert f.stage_prior("NIFTY", dt.date(2026, 12, 2), "2026-12-08", 100.0, 5) is None
    assert f.stage_name(0) == "expiry day" and f.stage_name(1) == "the day before expiry"
    assert f.stage_name(4) == "4 sessions before expiry"


def test_day_readings_counts_the_contract_and_is_cached(tmpdir_fno, monkeypatch):
    rows = [_crow(f"09:{20 + i:02d}:00", {(26_000.0, "CE"): (50.0, 1e6 + i, 0.0, 1e6, 12.0)},
                  d="2026-11-25", e="2026-12-01") for i in range(7)]
    rows += [dict(rows[0], t="2026-11-25T09:30:00", e="2026-12-08")]      # another contract
    p = f._path("chain", "NIFTY", dt.date(2026, 11, 25))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(f, "_CYCLE", {})
    assert f.day_readings("NIFTY", dt.date(2026, 11, 25), "2026-12-01", 100.0, 5) == 7
    hit = f._CYCLE[f._cyc_key("NIFTY", dt.date(2026, 11, 25), "2026-12-01", 100.0, 5)]
    assert hit["n"] == 7
    f._CYCLE[f._cyc_key("NIFTY", dt.date(2026, 11, 25), "2026-12-01", 100.0, 5)].pop("n")
    assert f.day_readings("NIFTY", dt.date(2026, 11, 25), "2026-12-01", 100.0, 5) == 7  # old cache
    assert f.day_readings("NIFTY", dt.date(2026, 11, 24), "2026-12-01", 100.0, 5) == 0


def _box():
    import contextlib
    out = []

    class S:
        session_state: dict = {}

        def markdown(self, x, **k):
            out.append(x)
        caption = markdown

        def container(self, **k):
            return contextlib.nullcontext()

        def expander(self, *a, **k):
            out.append("[expander] " + (a[0] if a else ""))
            return contextlib.nullcontext()

        def columns(self, n):
            return [self] * (n if isinstance(n, int) else len(n))

        def segmented_control(self, label, opts, default=None, key=None, **k):
            v = self.session_state.get(key, default)
            assert v in opts, (key, v)
            return v

        def selectbox(self, label, opts, index=0, key=None, **k):
            v = self.session_state.get(key, opts[index])
            assert v in opts, (key, v)
            return v
    return S(), out


def _day_states(n_blocks=8, mins=15, big=None, busy=()):
    """17 strikes x 2 sides, a reading a minute from 09:15 for n_blocks blocks; OI grows
    100/min everywhere, the 09:15 block carries +50,000 (overnight) and `big` =
    {(block_index, K, side): extra OI added over that block}; `busy` blocks: 20x the flow."""
    big = big or {}
    ks = [25_600.0 + 50 * i for i in range(17)]
    oi = {(k, s): 1e6 for k in ks for s in ("CE", "PE")}
    out = []
    for m in range(n_blocks * mins):
        b = m // mins
        q = {}
        for (k, s) in oi:
            oi[(k, s)] += 100.0 * (20 if b in busy else 1) + big.get((b, k, s), 0.0) / mins + (50_000.0 if m == 0 else 0)
            q[(k, s)] = (100.0 + m, oi[(k, s)], oi[(k, s)] - 1e6, 1e6 + 1000 * m, 15.0)
        t = (dt.datetime(2026, 12, 1, 9, 15) + dt.timedelta(minutes=m)).strftime("%H:%M:30")
        out.append(_crow(t, q))
    df = f.frame(out)
    return df, f.strike_states(df, ks, mins), ks


def test_session_hours():
    assert f.session_hour(pd.Timestamp("2026-12-01 09:15")) == 0
    assert f.session_hour(pd.Timestamp("2026-12-01 10:14")) == 0
    assert f.session_hour(pd.Timestamp("2026-12-01 10:15")) == 1
    assert f.session_hour(pd.Timestamp("2026-12-01 15:15")) == 6
    assert f.hour_label(0) == "09:15–10:15" and f.hour_label(6) == "15:15–15:30 (15 min)"
    for m in f.BLOCKS:                    # every block size fits whole inside one hour
        assert 60 % m == 0


def test_ranked_blocks_by_x_and_by_contracts():
    df, stt, ks = _day_states(16, 5, {(1, 25_600.0, "CE"): 30_000.0,
                                     (14, 25_700.0, "PE"): 9_000.0,
                                     (2, 25_650.0, "CE"): 20_000.0}, busy=(1,))
    x = f.ranked_blocks(stt, 5, "x")
    oi = f.ranked_blocks(stt, 5, "oi")
    first = stt["block"].min()
    second = sorted(stt["block"].unique())[1]
    assert first not in set(x["block"]) and first not in set(oi["block"])   # overnight block
    assert second not in set(x["block"])                  # no yardstick: not ranked by ×
    assert oi.iloc[0]["block"] == second and oi.iloc[0]["K"] == 25_600.0         # but by contracts
    assert pd.isna(oi.iloc[0]["ratio"])
    assert x["ratio"].is_monotonic_decreasing
    assert oi["d_oi"].abs().is_monotonic_decreasing
    # the quiet hour's smaller block beats the busier one by ×, not by contracts
    blk = sorted(stt["block"].unique())

    def at(t, b, k, sd):
        return t.index[(t["block"] == blk[b]) & (t["K"] == k) & (t["side"] == sd)][0]
    assert at(x, 14, 25_700.0, "PE") == 0                    # quiet hour: #1 by ×
    assert at(x, 2, 25_650.0, "CE") > 0
    assert at(oi, 2, 25_650.0, "CE") < at(oi, 14, 25_700.0, "PE")
    # hour filter and n
    h1 = f.ranked_blocks(stt, 5, "oi", hour=1, n=3)
    assert len(h1) == 3 and set(h1["hour"]) == {1}
    assert f.top_blocks(stt, 5, 4).equals(x.head(4))
    # the alert itself is unchanged: no thin block, no NaN ratio
    assert f.unusual_blocks(stt, 5, x=0.0, min_share=0.0)["ratio"].notna().all()


def test_ranked_lines_keep_the_order_and_show_decimals():
    df, stt, _ = _day_states(6, 15, {(1, 25_600.0, "CE"): 30_000.0,
                                     (3, 25_700.0, "PE"): 9_000.0})
    oi = f.ranked_blocks(stt, 15, "oi", n=5)
    ln = f.alert_lines(oi, 25_600.0, None, False, 15, df, False, ranked=True)
    assert _ranked(ln[0]) == [(1, "09:30")] and _ranked(ln[1])[0][0] == 2
    assert "#4da3ff" in ln[0] and "▪" not in ln[0]
    assert "no × yet" in ln[0]
    x = f.ranked_blocks(stt, 15, "x", n=3)
    lx = f.alert_lines(x, 25_600.0, None, False, 15, df)
    r0 = x.iloc[0]["ratio"]
    assert (f"{r0:.1f}×" if r0 < f.ALERT_X else f"{r0:.0f}×") in "".join(lx)
    assert all(lx_.count("**") % 2 == 0 for lx_ in ln + lx)


def _ranked(text: str) -> list:
    """[(rank, 'HH:MM')] of the ranked lines, in the order shown: '7 → **15:15–15:30 ...'."""
    import re
    return [(int(k), hm) for k, hm in re.findall(
        r'<span style="' + re.escape(f.RANK_STYLE) + r'">(\d+) →</span> \*\*(\d\d:\d\d)–', text)]


def test_rank_box_choices(monkeypatch):
    df, stt, ks = _day_states(10, 15, {(1, 25_600.0, "CE"): 30_000.0,
                                       (6, 25_700.0, "PE"): 9_000.0})
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 12, 1, 16, 0))
    lat = {"t": "2026-12-01T11:44:30", "e": "2026-12-08"}
    bmap = {k: "Best" for k in ks}

    def run(**ss):
        s, out = _box()
        s.session_state.update(ss)
        f._top_box(s, "NIFTY", stt, 15, 25_600.0, bmap, lat, df)
        return s, "\n".join(out)
    _, b = run()
    assert "📊 The 5 most unusual 15 min blocks so far" in b and len(_ranked(b)) == 5
    assert "never ranked" in b and "+51,500)" in b and "more ranked below" in b
    assert "▪" not in "".join(x for x in b.split("\n") if _ranked(x))   # the rank replaces it
    _, b = run(if_top_n_NIFTY=20, if_top_by_NIFTY="oi")
    got = _ranked(b)
    starts = [hm for _, hm in got]
    assert starts == sorted(starts, reverse=True)                 # newest first
    assert sorted(k for k, _ in got) == list(range(1, 21))
    assert got[0][0] != 1 and (1, "09:30") in got                 # the biggest is 09:30
    assert "biggest 15 min blocks by contracts so far" in b
    _, b = run(if_top_h_NIFTY="each", if_top_n_NIFTY=5)
    hrs = [x for x in b.split("\n") if x.startswith("**") and "–" in x and "top" in x]
    assert hrs[0].startswith("**11:15–12:15**") and hrs[-1].startswith("**09:15–10:15**")
    assert "[expander]" not in b                           # headings: no nested expanders
    _, b = run(if_top_h_NIFTY=1)
    assert "in 10:15–11:15" in b and "never ranked" not in b
    s, b = run(if_top_h_NIFTY=6, if_top_by_NIFTY="nope")    # remembered values gone stale
    assert "Whole day" not in b and len(_ranked(b)) == 5 and "if_top_h_NIFTY" not in s.session_state


def test_rank_box_one_side(monkeypatch):
    """Puts alone (user, 3 Dec 2026: calls took the whole top 10): the same ranking with the
    calls taken out — one yardstick per block, so the puts keep their order."""
    import re
    df, stt, ks = _day_states(10, 15, {(1, 25_600.0, "CE"): 30_000.0,
                                       (6, 25_700.0, "PE"): 9_000.0,
                                       (4, 25_650.0, "PE"): 5_000.0})
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 12, 1, 16, 0))
    lat = {"t": "2026-12-01T11:44:30", "e": "2026-12-08"}

    def run(**ss):
        s, out = _box()
        s.session_state.update(ss)
        f._top_box(s, "NIFTY", stt, 15, 25_600.0, {}, lat, df)
        return "\n".join(out)
    both = run()                                          # default: both sides, as before
    assert "most unusual 15 min blocks" in both and "among" not in both
    assert {"call OI", "put OI"} <= {w for w in ("call OI", "put OI") if w in both}
    b = run(if_top_side_NIFTY="PE", if_top_n_NIFTY=10)
    lines = [x for x in b.split("\n") if _ranked(x)]
    assert len(lines) == 10 and all("put OI" in x for x in lines)
    assert "most unusual 15 min put blocks" in b and "among puts only" in b
    assert sorted(k for k, _ in _ranked(b)) == list(range(1, 11))
    hms = [hm for _, hm in _ranked(b)]
    assert hms == sorted(hms, reverse=True)               # still newest first
    x = f.ranked_blocks(stt, 15, "x")
    want = x[x["side"] == "PE"].head(10)
    got = sorted(_ranked(b))                              # by rank
    assert [hm for _, hm in got] == [pd.Timestamp(t).strftime("%H:%M") for t in want["block"]]
    assert re.search(r"its biggest: [\d,]+ put", b)        # the open's note: that side too
    c = run(if_top_side_NIFTY="CE")
    assert all("call OI" in x for x in c.split("\n") if _ranked(x))
    # nothing on that side: says so, no crash
    monkeypatch.setattr(f, "TOP_MIN_ABS", 10**12)
    e = run(if_top_side_NIFTY="PE")
    assert "no 15 min put block of" in e and not _ranked(e)


def test_flagged_day_offers_the_ranking(monkeypatch):
    df, stt, ks = _day_states(8, 15, {(5, 25_600.0, "CE"): 200_000.0})
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 12, 1, 16, 0))
    lat = {"t": "2026-12-01T11:14:30", "e": "2026-12-08"}
    s, out = _box()
    al = f._alerts(s, "NIFTY", stt, 15, 25_600.0, {k: "Best" for k in ks}, lat, df=df)
    body = "\n".join(out)
    # no separate ⚡ list: it repeated the ranking's lines (user, 5 Dec 2026)
    assert not al.empty and "Unusual blocks today" not in body
    assert "[expander] 📊 Rank every block today" in body and _ranked(body)
    assert f"⚡ {len(al)} unusual today" in body
    # the flagged block is marked ⚡ in the ranking, and only it
    marked = [x for x in out if _ranked(x) and "⚡ <span" in x]
    assert len(marked) == len(al) and all("10:30–10:45" in x for x in marked)
    # the page's order: 📊, then the ⚡ call draws nothing more
    s, out = _box()
    bm = {k: "Best" for k in ks}
    # the 🏆 cycle record goes INSIDE the box, first (user, 22 Dec 2026)
    assert f._rank_expander(s, "NIFTY", stt, 15, 25_600.0, bm, lat, None, df,
                            top=lambda: out.append("🏆 cycle record")) is True
    i = next(j for j, x in enumerate(out) if "📊 Rank every block today" in x)
    assert out[i + 1] == "🏆 cycle record" and out.count("🏆 cycle record") == 1
    n = len(out)
    f._alerts(s, "NIFTY", stt, 15, 25_600.0, bm, lat, df=df, rank=False)
    assert len(out) == n and "\n".join(out).count("📊 Rank every block today") == 1
    # a quiet day: no folded ranking (the ⚡ spot shows it open)
    _, q, _ = _day_states(8, 15)
    s, out = _box()
    drawn = []
    assert f._rank_expander(s, "NIFTY", q, 15, 25_600.0, bm, lat, None, df, top=lambda: drawn.append(1)) is False
    assert out == [] and drawn == []                              # the caller draws 🏆 alone


def test_stage_box(monkeypatch):
    df = _ev_rows(div=0.1, upto=40)
    stt = f.strike_states(df, [26_000.0], 5)
    lat = {"t": "2026-12-01T09:55:00", "e": "2026-12-08"}
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 12, 1, 16, 0))
    rec = dict(day="2026-11-25", block="10:15", K=25_900.0, d_oi=100.0, a=100.0,
               state="Short build-up", lean=-1.0)
    sp = dict(left=4, weeks=[dt.date(2026, 11, 18), dt.date(2026, 11, 25)],
              later=[dt.date(2026, 11, 25)], skipped=[("2026-11-24", "x")], max={"CE": rec})
    monkeypatch.setattr(f, "stage_prior", lambda *a: sp)
    monkeypatch.setattr(f, "cycle_prior", lambda *a: pytest.fail("monthly rule used"))
    s, out = _box()
    f._cycle_alerts(s, "NIFTY", stt, 5, 26_000.0, [26_000.0], lat, df)
    body = "\n".join(out)
    assert "Biggest for this stage of the week — 08 Dec contract, 4 sessions before expiry" in body
    assert "against 2 earlier weeks (Wed 18 Nov, Wed 25 Nov†)" in body
    assert "† = that week's session at this stage is not in the log" in body
    for x in out:                     # a stray * turns the bold heading into italics
        assert x.count("**") % 2 == 0 and x.replace("**", "").count("*") == 0, x
    assert "block for 4 sessions before expiry in 3 weeks" in body
    assert "Wed 25 Nov 10:15 · 25,900 call" in body and "Left out: 24 Nov expiry: x" in body
    s, out = _box()
    f._cycle_alerts(s, "NIFTY", stt, 5, 26_000.0, [26_000.0], lat, df)
    sp["weeks"] = sp["weeks"][:1]
    s, out = _box()
    f._cycle_alerts(s, "NIFTY", stt, 5, 26_000.0, [26_000.0], lat, df)
    assert "needs 2 earlier weeks" in out[0] and "the log has 1 (Wed 18 Nov)" in out[0]
    sp.update(weeks=sp["weeks"] * 2, max={"CE": dict(rec, a=9e9, d_oi=9e9)})
    s, out = _box()
    f._cycle_alerts(s, "NIFTY", stt, 5, 26_000.0, [26_000.0], lat, df)
    assert any("Nothing today beats the biggest block of the earlier weeks" in x for x in out)


def test_first_monthly_session_says_why_nothing_is_compared(monkeypatch):
    df = _ev_rows(div=0.1, upto=40)
    stt = f.strike_states(df, [26_000.0], 5)
    monkeypatch.setattr(f, "stage_prior", lambda *a: None)
    monkeypatch.setattr(f, "cycle_prior", lambda *a: dict(prev_exp=dt.date(2026, 11, 30),
                        logged=[], missing=[], max={}, start_is_log=False))
    s, out = _box()
    f._cycle_alerts(s, "BANKNIFTY", stt, 5, 26_000.0, [26_000.0],
                    {"t": "2026-12-01T09:55:00", "e": "2026-12-29"}, df)
    assert "nothing earlier to beat" not in out[0] and "not compared" in out[0]


def test_a_quiet_day_lists_its_biggest_blocks(monkeypatch):
    ks = [25_200.0 + 100 * j for j in range(17)]
    rows = [_crow(f"{9 + (15 + m) // 60:02d}:{(15 + m) % 60:02d}:30", {
        (K, sd): (50.0 + m % 3, 1e5 + 200.0 * m + (3_000.0 * min(max(m - 30, 0), 4)
                                                   if K == 26_000.0 and sd == "CE" else 0.0),
                  0.0, 1e5 + 1e3 * m, 12.0) for K in ks for sd in ("CE", "PE")})
        for m in range(45)]
    df = f.frame(rows)
    stt = f.strike_states(df, ks, 5)
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 12, 2, 16, 0))
    lat = {"t": "2026-12-01T09:59:30", "e": "2026-12-08"}
    top = f.top_blocks(stt, 5)
    assert top.iloc[0]["K"] == 26_000.0 and top.iloc[0]["side"] == "CE"
    assert 0 < len(top) <= f.TOP_SHOW and (top["d_oi"].abs() >= f.TOP_MIN_ABS).all()
    assert top["ratio"].is_monotonic_decreasing
    assert pd.Timestamp("2026-12-01 09:15") not in set(top["block"])     # first block never
    s, out = _box()
    got = f._alerts(s, "NIFTY", stt, 5, 26_000.0, {26_000.0: "Best"}, lat,
                    al=pd.DataFrame(columns=["block"]), df=df)
    body = "\n".join(out)
    assert got.empty                                                    # nothing flagged
    assert "No unusual block yet today — the" in body and "none reaches 4×" in body
    assert _ranked(body) and "Show top" not in body
    assert "× the day's big blocks so far" in body and "Best" in body
    assert "no alert went out" in body
    # nothing of 100+ contracts: says so, lists nothing
    monkeypatch.setattr(f, "TOP_MIN_ABS", 10**12)
    s, out = _box()
    f._alerts(s, "NIFTY", stt, 5, 26_000.0, {}, lat, al=pd.DataFrame(columns=["block"]), df=df)
    assert len(out) == 1 and "no block of" in out[0]
    # too early in the day: unchanged
    s, out = _box()
    f._alerts(s, "NIFTY", stt[stt["block"] <= stt["block"].min() + pd.Timedelta(minutes=5)], 5,
              26_000.0, {}, lat, al=pd.DataFrame(columns=["block"]), df=df)
    assert "start from the third" in out[0]


@pytest.mark.parametrize("side,state,lean", [
    ("CE", "Long build-up", 1), ("CE", "Short covering", 1), ("CE", "Short build-up", -1),
    ("CE", "Long unwinding", -1), ("PE", "Short build-up", 1), ("PE", "Long unwinding", 1),
    ("PE", "Long build-up", -1), ("PE", "Short covering", -1)])
def test_textbook_colour(side, state, lean):
    assert f.textbook_lean(side, state) == lean
    ev = dict(d_px=1.0, div=0.3, vol=10.0, state=None, why="x", guess=state, strength="weak",
              votes=(3, 5), basis="IV", px=(1.0, 2.0), iv=(10.0, 10.3), doi=5.0, d_u=1.0,
              atm=0.1)
    html = f.event_text(side, 5.0, ev, True)
    assert (f.LEAN_COLOR[lean > 0] in html) and ("▲" if lean > 0 else "▼") in html
    assert ("Green" if lean > 0 else "Red") in f.ev_tips(side, ev)["who"]
    plain = f.event_text(side, 5.0, ev)
    assert "▲" not in plain and "▼" not in plain and "<" not in plain


def test_tug_of_war_names_no_winner():
    import inspect
    src = inspect.getsource(f)
    assert "bears ahead" not in src and "bulls ahead" not in src


def test_grid_fades_what_cannot_be_told():
    df = _ev_rows(upto=40)
    s = f.strike_states(df, [26_000.0], 5)
    d = f.add_proof(s, df, 5, False, "premium")
    assert d["sure"].tolist()[0] is False or not d["sure"].iloc[0]
    assert d["sure"].iloc[2:-1].all() and not d["sure"].iloc[-1]
    assert all(x.startswith("can't tell") for x in d.loc[~d["sure"], "proof"])
    assert f.add_proof(s, df, 5, False, "IV")["sure"].all()
    assert "sure" not in s


def test_live_stamp_moves_on_new_data_not_on_a_mere_reread(tmpdir_fno, monkeypatch):
    """The live page redraws only when live_stamp changes (user, 7 Dec 2026: a redraw every
    15 s greyed the page out and wiped the hover)."""
    now = [dt.datetime(2026, 11, 6, 10, 0, 30)]
    monkeypatch.setattr(f, "_now", lambda: now[0])
    ch = {"t": "2026-11-06T10:00:00", "f": "2026-11-06T10:00:20", "c": "2026-11-06T10:00:00"}
    fu = {"t": "2026-11-06T10:00:00", "f": "2026-11-06T10:00:20"}

    def put(c, u):
        f.im._write_json(tmpdir_fno / "latest_NIFTY.json",
                         {"chain": {"2026-11-09": c}, "fut": u})
    put(ch, fu)
    s0 = f.live_stamp("NIFTY", "2026-11-09")
    # the writer asked NSE again, NSE had nothing new: no redraw
    put({**ch, "f": "2026-11-06T10:00:50"}, {**fu, "f": "2026-11-06T10:00:50"})
    assert f.live_stamp("NIFTY", "2026-11-09") == s0
    # a new NSE stamp: redraw
    put({**ch, "t": "2026-11-06T10:01:00"}, fu)
    s1 = f.live_stamp("NIFTY", "2026-11-09")
    assert s1 != s0
    # the writer dies: nothing new arrives, but the clock turns colour -> one redraw
    now[0] = dt.datetime(2026, 11, 6, 10, 9, 0)
    assert f.live_stamp("NIFTY", "2026-11-09") != s1
    # a new alert alone does not redraw: the page no longer shows alerts (7 Dec 2026)
    s2 = f.live_stamp("NIFTY", "2026-11-09")
    from eqbtst import index_alerts
    index_alerts.path(now[0].date()).write_text("{}\n", encoding="utf-8")
    assert f.live_stamp("NIFTY", "2026-11-09") == s2
    # after the close nothing moves: no redraws at all
    now[0] = dt.datetime(2026, 11, 6, 16, 40)
    s3 = f.live_stamp("NIFTY", "2026-11-09")
    now[0] = dt.datetime(2026, 11, 6, 17, 40)
    assert f.live_stamp("NIFTY", "2026-11-09") == s3


def test_time_strip_is_its_own_30s_fragment_only_while_open(tmpdir_fno, monkeypatch):
    class S(_Stub):
        def __init__(self):
            super().__init__()
            self.frag = []

        def fragment(self, run_every=None):
            self.frag.append(run_every)
            return lambda fn: fn

        def container(self, **k):
            import contextlib
            return contextlib.nullcontext()

        def columns(self, n, **k):
            return [self] * n
    f.im._write_json(tmpdir_fno / "latest_NIFTY.json", {
        "chain": {"2026-11-09": {"t": "2026-11-06T10:00:50", "f": "2026-11-06T10:00:55"}},
        "fut": {"t": "2026-11-06T10:00:40", "f": "2026-11-06T10:00:55"}})
    old = {"t": "2026-11-06T09:58:00", "f": "2026-11-06T09:58:00"}
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 10, 1, 0))
    st = S()
    f._freshness(st, old, old, [], True, "NIFTY", "2026-11-09")
    # open: a 30 s fragment that re-reads the stamps from disk (10:00:50, not the 09:58 passed)
    assert st.frag == [f.STRIP_EVERY] and "10:00:50" in st.all and "this strip every" in st.all
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 16, 40))
    st = S()
    f._freshness(st, old, old, [], True, "NIFTY", "2026-11-09")
    assert st.frag == []                                     # closed: no timer at all


def test_chart_style_switch_works(tmpdir_fno, monkeypatch):
    """Candles / Line really switches what is drawn (user, 6 Dec 2026: the switch showed
    'Line' over candles)."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 9, 50))
    monkeypatch.setattr(f, "ensure_poller", lambda: None)
    monkeypatch.setattr(f, "_claim", lambda: False)
    monkeypatch.setattr(f, "_lot", lambda *a: (65, "test"))
    monkeypatch.setattr(f, "sessions_left", lambda d, e: 1)
    rows = _session(30)
    for r in rows:
        f.im._append(f._path("chain", "NIFTY", DAY), r)
    fut = {"t": "2026-11-06T09:49:00", "s": 25100.0,
           "F": {"2026-11-23": [25150.0, 24900.0, 2e5, 5e3, 1e5]}}
    f.im._append(f._path("fut", "NIFTY", DAY), fut)
    f.im._write_json(tmpdir_fno / "latest_NIFTY.json", {
        "expiries": ["2026-11-09", "2026-11-17", "2026-11-23"],
        "chain": {"2026-11-09": rows[-1]}, "fut": fut})
    calls = []
    real = f._driver_candles
    monkeypatch.setattr(f, "_driver_candles", lambda *a, **k: calls.append(1) or real(*a, **k))

    def app():
        import streamlit as st
        from eqbtst import index_fno
        index_fno.render_page(st)

    at = AppTest.from_function(app, default_timeout=60).run()
    assert not calls and not at.exception                               # the box is shut: nothing drawn
    at.session_state["if_lazy_drv_NIFTY"] = True                        # opened
    at.run()
    assert calls and not at.exception
    calls.clear()
    at.button_group(key="if_drv_style").set_value("Line").run()
    assert not calls and not at.exception
    assert not [b for b in at.button if b.key and "zoom" in b.key]      # removed, 7 Dec 2026
    assert not at.exception and not [e for e in at.error]
    import re as _re                      # error captions: "... not shown: TypeName: msg"
    assert not [c for c in at.caption if _re.search(r"not shown: [A-Z]\w+: ", c.value)]



# ── futures over several sessions (user, 8 Dec 2026) ─────────────────────────────────────
def _sess(d, base, oi_end, px0=25_000.0, n=12, e=FE):
    """One session: readings every 30 min from 09:16, OI from base to oi_end."""
    rows = []
    for i in range(n):
        t = pd.Timestamp(f"{d} 09:16") + pd.Timedelta(minutes=30 * i)
        oi = base + (oi_end - base) * i / (n - 1)
        rows.append({"t": t.strftime("%Y-%m-%dT%H:%M:00"), "s": px0 - 50,
                     "F": {e: [px0 + i, px0 - 10, oi, oi - base, 1_000.0 + i]}})
    return f.fut_clean(rows, dt.date.fromisoformat(d))


def test_fut_window_carries_oi_across_sessions_and_shows_the_overnight_count():
    # day 1: 100,000 -> 103,000 live; NSE's official close was 101,500 (day 2's yesterday)
    s1 = _sess("2026-12-03", 100_000.0, 103_000.0)
    s2 = _sess("2026-12-04", 101_500.0, 102_500.0)
    g, links, anchor = f.fut_window([(dt.date(2026, 12, 3), s1), (dt.date(2026, 12, 4), s2)],
                                    FE, 30)
    assert anchor == 100_000.0
    # the OI line counts from the close before the first session, day after day
    assert g["level"].iloc[-1] == pytest.approx(2_500)
    # = each day's own change + the overnight correction (3,000 + 1,000 − 1,500)
    assert len(links) == 1 and links["d_oi"].iloc[0] == pytest.approx(-1_500)
    assert links["lab"].iloc[0] == "EOD −2k" or links["lab"].iloc[0].startswith("EOD")
    assert g.groupby("day")["d_level"].last().sum() + links["d_oi"].sum() == \
        pytest.approx(g["level"].iloc[-1])
    # the link joins the last live level to the next session's start
    assert links["y0"].iloc[0] == pytest.approx(3_000) and links["level"].iloc[0] == \
        pytest.approx(1_500)
    # sessions sit side by side on the joined axis: day 2 starts one slot later
    d2 = g[g["day"] == "2026-12-04"]
    slot = f.syn_slot(30)
    assert d2["t"].min() >= f.SYN0 + pd.Timedelta(minutes=slot)
    assert d2["span"].iloc[0].startswith("Fri 04 Dec") and d2["hm"].iloc[0] == "04 Dec 09:15"
    # the note says what the jump is, and counts a weekday that was not logged
    s0 = _sess("2026-12-01", 100_000.0, 103_000.0)
    g2, l2, _ = f.fut_window([(dt.date(2026, 12, 1), s0), (dt.date(2026, 12, 4), s2)], FE, 30)
    assert "2 weekday(s)" in l2["note"].iloc[0] and "not trading" in l2["note"].iloc[0]


def test_fut_window_skips_a_session_without_the_contract():
    s1 = _sess("2026-12-03", 100_000.0, 103_000.0)
    other = _sess("2026-12-04", 5_000.0, 6_000.0, e=FE2)
    g, links, _ = f.fut_window([(dt.date(2026, 12, 3), s1), (dt.date(2026, 12, 4), other)],
                               FE, 30)
    assert set(g["day"]) == {"2026-12-03"} and links.empty


def test_fut_sessions_window_and_cycle(monkeypatch):
    days = [dt.date(2026, 11, 24), dt.date(2026, 11, 26), dt.date(2026, 11, 27),
            dt.date(2026, 11, 28)]
    logs = {d: [{"t": f"{d}T09:20:00",
                 "F": {("2026-11-25" if d <= dt.date(2026, 11, 24) else FE):
                       [25_000.0, 24_990.0, 1e5, 10.0, 5.0], FE2: [25_100.0, 25_090.0, 1e4, 1.0, 1.0]}}]
            for d in days}
    monkeypatch.setattr(f, "logged_days", lambda code: sorted(days, reverse=True))
    monkeypatch.setattr(f, "fut_log", lambda code, d: logs.get(d, []))
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 28, 10, 0))
    f._FUT_DAY_CACHE.clear()
    day = dt.date(2026, 11, 28)
    assert [d for d, _ in f.fut_sessions("NIFTY", day, "2 sessions")] == days[2:]
    assert [d for d, _ in f.fut_sessions("NIFTY", day, "5 sessions")] == days
    # the cycle stops where the nearest contract was still November's
    assert [d for d, _ in f.fut_sessions("NIFTY", day, "This cycle")] == days[1:]
    assert f.fut_win_mins("This cycle", 5) == 60 and f.fut_win_mins("Today", 5) == 5
    assert f.fut_win_mins("2 sessions", 30) == 30            # never finer than the page's


def test_fut_window_chart_draws_joined_panels(monkeypatch):
    s1 = _sess("2026-12-03", 100_000.0, 103_000.0)
    s2 = _sess("2026-12-04", 101_500.0, 102_500.0)
    monkeypatch.setattr(f, "fut_sessions", lambda code, day, w, rows=None: [
        (dt.date(2026, 12, 3), s1), (dt.date(2026, 12, 4), s2)])
    monkeypatch.setattr(f, "logged_days", lambda code: [dt.date(2026, 12, 4),
                                                        dt.date(2026, 12, 3)])
    for style in f.FUT_STYLES:
        st = _Stub()
        f._fut_window_chart(st, "NIFTY", dt.date(2026, 12, 4), s2, 5, None, style,
                            "2 sessions")
        spec = json.dumps(st.specs)
        assert len(st.specs) == 2 and "EOD" in spec and f.FUT_EOD_COLOR in spec
        assert "Thu 03 Dec" in spec and "datetime(2000, 0, 3, 9, 15)" in spec
        assert "2 sessions joined" in st.all and "not '200 positions closed" in st.all
    # one session only: says so, draws nothing
    monkeypatch.setattr(f, "fut_sessions", lambda code, day, w, rows=None: [
        (dt.date(2026, 12, 4), s2)])
    st = _Stub()
    f._fut_window_chart(st, "NIFTY", dt.date(2026, 12, 4), s2, 5, None, "Line", "2 sessions")
    assert not st.specs and "Only 1 session" in st.all


# ── per-strike panels over several sessions (user, 8 Dec 2026) ───────────────────────────
D1, D2 = dt.date(2026, 11, 5), dt.date(2026, 11, 6)


def _opt_frames(monkeypatch, n=20):
    fr = {D1: f.frame(_session(n, start=dt.datetime(2026, 11, 5, 9, 16))),
          D2: f.frame(_session(n, start=dt.datetime(2026, 11, 6, 9, 16)))}
    monkeypatch.setattr(f, "_opt_day_frame", lambda code, d, e, tdf, day: fr.get(d))
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 11, 6, 10, 0))
    f._OPT_STATE_CACHE.clear()
    return fr


def test_strike_window_carries_calls_minus_puts_and_links_the_night(monkeypatch):
    _opt_frames(monkeypatch)
    ks = [25000.0, 25200.0]
    nd, states, reads = f.strike_window("NIFTY", D2, EXP, ks, 15, [D1, D2])
    k = nd[nd["K"] == 25000.0].sort_values("t")
    night = k[k["eod"]]
    # day 1 ends at calls − puts −1,900 vs its yesterday (puts built faster); NSE's day-2
    # 'yesterday' puts it back at 0: the night link carries +1,900
    assert len(night) == 1 and night["step"].iloc[0] == pytest.approx(
        -k[~k["eod"] & (k["day"] == D1.isoformat())]["d_level"].iloc[-1])
    assert night["dP"].iloc[0] < 0 and night["eodlab"].iloc[0].startswith("EOD")
    # identity: last level = each day's own change + the nights
    blocks = k[~k["eod"]]
    assert k["level"].iloc[-1] == pytest.approx(
        blocks.groupby("day")["d_level"].last().sum() + night["step"].sum())
    # the link joins day 1's last level to day 2's start
    assert night["y0"].iloc[0] == pytest.approx(blocks[blocks["day"] == D1.isoformat()]
                                                ["level"].iloc[-1])
    d2 = blocks[blocks["day"] == D2.isoformat()]
    assert night["level"].iloc[0] == pytest.approx(d2["y0"].iloc[0])
    assert d2["t"].min() >= f.SYN0 + pd.Timedelta(minutes=f.syn_slot(15))
    assert d2["span"].iloc[0].startswith("Fri 06 Nov") and "night" in night["hm"].iloc[0]
    assert set(states["K"]) <= set(ks) and len(reads)


def test_driver_window_draws_joined_panels_in_both_styles(monkeypatch):
    _opt_frames(monkeypatch)
    monkeypatch.setattr(f, "opt_sessions", lambda code, day, e, w: [D1, D2])
    latest = {"e": EXP, "t": "2026-11-06T09:35:00"}
    df = f.frame(_session(20))
    for style in f.FUT_STYLES:
        monkeypatch.setattr(f, "_pick", lambda *a, **k: style)
        st = _Stub()
        f._driver_window(st, "NIFTY", latest, df, [25000.0, 25200.0], 25000.0, 5, None, "",
                         {}, "2 sessions")
        spec = json.dumps(st.specs[-1])
        assert f.DRV_EOD in spec and f.FUT_EOD_COLOR in spec and "eodlab" in spec
        assert "datetime(2000, 0, 3, 9, 15)" in spec and "Thu 05 Nov" in spec
        assert "2 sessions of the" in st.all and "not positions closed at night" in st.all
    # one session only: says so
    monkeypatch.setattr(f, "opt_sessions", lambda code, day, e, w: [D2])
    st = _Stub()
    f._driver_window(st, "NIFTY", latest, df, [25000.0], 25000.0, 5, None, "", {},
                     "2 sessions")
    assert not st.specs and "Only 1 logged session" in st.all


def test_opt_sessions_cycle_starts_after_the_previous_expiry(monkeypatch):
    days = [dt.date(2026, 12, d) for d in (1, 2, 3, 4, 7, 8)]
    monkeypatch.setattr(f, "logged_days", lambda code: sorted(days, reverse=True))
    monkeypatch.setattr(f, "logged_expiries", lambda code, d: ["2026-12-08", "2026-12-15"]
                        if d > dt.date(2026, 12, 1) else ["2026-12-01", "2026-12-08"])
    monkeypatch.setattr(f, "prev_expiry", lambda code, d: dt.date(2026, 12, 1))
    day = dt.date(2026, 12, 8)
    assert f.opt_sessions("NIFTY", day, "2026-12-08", "This cycle") == days[1:]
    assert f.opt_sessions("NIFTY", day, "2026-12-08", "3 sessions") == days[3:]
    assert f.opt_sessions("NIFTY", day, "2026-12-08", "Today") == [day]


# ── Pick a cycle: any expiry cycle, any of its sessions (user, 10 Dec 2026) ─────────────
def test_expiry_cycles_split_the_log_by_expiry_and_drop_far_months(monkeypatch):
    days = [dt.date(2026, 11, 30), dt.date(2026, 12, 1), dt.date(2026, 12, 2),
            dt.date(2026, 12, 3), dt.date(2026, 12, 8), dt.date(2026, 12, 9)]
    ex = {d: ["2026-12-01", "2026-12-29"] for d in days[:2]}
    ex.update({d: ["2026-12-08", "2026-12-15", "2026-12-29"] for d in days[2:5]})
    ex[days[5]] = ["2026-12-15", "2026-12-22", "2026-12-29"]
    monkeypatch.setattr(f, "logged_days", lambda code: sorted(days, reverse=True))
    monkeypatch.setattr(f, "logged_expiries", lambda code, d: ex[d])
    cy = {c["e"]: c for c in f.expiry_cycles("NIFTY", dt.date(2026, 12, 9))}
    # newest first, the upcoming contracts included (user, 10 Dec 2026)
    assert list(cy) == ["2026-12-29", "2026-12-22", "2026-12-15", "2026-12-08", "2026-12-01"]
    lab = {e: f.cycle_label(c, days[5]) for e, c in cy.items()}
    # 29 Dec: logged every day as the month-end, its own cycle (after 22 Dec) not begun
    assert cy["2026-12-29"]["upcoming"] and cy["2026-12-29"]["sessions"] == days
    assert "monthly · upcoming · 6 sessions logged 30 Nov–09 Dec" in lab["2026-12-29"]
    assert cy["2026-12-22"]["upcoming"] and cy["2026-12-22"]["sessions"] == [days[5]]
    # 15 Dec: running; the days logged while it was the next weekly stay, before its S1
    c15 = cy["2026-12-15"]
    assert c15["sessions"] == days[2:] and c15["start"] == 3 and not c15["upcoming"]
    assert "weekly · running · 1 session 09 Dec (+3 before)" in lab["2026-12-15"]
    assert cy["2026-12-08"]["start"] == 0 and cy["2026-12-08"]["prev"] == dt.date(2026, 12, 1)
    assert "running" not in lab["2026-12-08"] and "upcoming" not in lab["2026-12-08"]
    assert cy["2026-12-01"]["partial"] and "mid-cycle" in lab["2026-12-01"]
    # the ⏱ view day bounds it: on 3 Dec, 15 Dec was upcoming and 22 Dec unknown
    cy3 = {c["e"]: c for c in f.expiry_cycles("NIFTY", days[3])}
    assert list(cy3) == ["2026-12-29", "2026-12-15", "2026-12-08", "2026-12-01"]
    assert cy3["2026-12-15"]["upcoming"] and cy3["2026-12-15"]["sessions"] == days[2:4]
    assert "running" in f.cycle_label(cy3["2026-12-08"], days[3])


def test_cycle_ladder_centres_on_that_cycles_money():
    df = f.frame(_session(20))                       # index 25,000 -> 25,095
    ks, centre, last = f.cycle_ladder(df, 5)
    assert ks == [25000.0, 25050.0, 25100.0, 25150.0, 25200.0]
    assert len(ks) == 5 and last == pytest.approx(25095.0) and centre == 25000.0
    assert f.cycle_ladder(None, 5) == ([], None, None)
    assert f.cycle_ladder(df.iloc[0:0], 5) == ([], None, None)


def test_cycle_auto_window_fits_the_session_count():
    assert f._cycle_auto_window(1) == "Today"
    assert f._cycle_auto_window(3) == "3 sessions"
    assert f._cycle_auto_window(5) == "5 sessions"
    assert f._cycle_auto_window(20) == "This cycle"


def test_driver_cycle_draws_another_cycle_on_its_own_ladder(monkeypatch):
    _opt_frames(monkeypatch)
    cyc = [dict(e=EXP.isoformat(), sessions=[D1, D2], partial=False, prev=dt.date(2026, 11, 3),
                monthly=False)]
    monkeypatch.setattr(f, "expiry_cycles", lambda code, day: cyc)
    monkeypatch.setattr(f, "trading_days", lambda code, a, b: [dt.date(2026, 11, 4), D1, D2])
    monkeypatch.setattr(f, "_pick", lambda st, w, kind, key, label, opts, default, **k:
                        default if label == "Cycle (expiry)" else
                        f.BLK_AUTO if label == "Time block" else "Line")
    seen = {}
    real = f.strike_window

    def spy(code, day, expiry, ks, mins, sessions, today_df=None, running=None):
        seen.update(ks=ks, expiry=expiry, today_df=today_df)
        return real(code, day, expiry, ks, mins, sessions, today_df, running)
    monkeypatch.setattr(f, "strike_window", spy)
    latest = {"e": "2026-12-15", "t": "2026-12-10T10:00:00"}     # another expiry on screen
    st = _Stub()
    f._driver_cycle(st, "NIFTY", latest, f.frame(_session(5)), [26000.0, 26050.0],
                    26000.0, 5, None, " · today", {26000.0: " ◀ now"})
    assert st.specs, "nothing drawn"
    # that cycle's money (index 25,095 at D2's last reading), as many strikes as the page
    assert seen["ks"] == [25050.0, 25100.0] and seen["expiry"] == EXP.isoformat()
    assert seen["today_df"] is None                     # the page's readings are another expiry
    assert "2 sessions of the 2026-11-09 expiry joined" in st.all
    assert "this cycle's money" in st.all and "Wed 04 Nov" in st.all   # missed session named
    assert "cycle **09 Nov 2026**" in st.all and "today" not in st.all.split("expiry joined")[0]
    # one session of a cycle is allowed here (not on the fixed windows)
    cyc[0]["sessions"] = [D2]
    st = _Stub()
    f._driver_cycle(st, "NIFTY", latest, f.frame(_session(5)), [26000.0, 26050.0], 26000.0,
                    5, None, "", {})
    assert st.specs and "1 session of the 2026-11-09 expiry shown" in st.all


def test_driver_cycle_on_the_page_expiry_keeps_the_page_ladder(monkeypatch):
    _opt_frames(monkeypatch)
    cyc = [dict(e=EXP.isoformat(), sessions=[D1, D2], partial=True, prev=None, monthly=False)]
    monkeypatch.setattr(f, "expiry_cycles", lambda code, day: cyc)
    monkeypatch.setattr(f, "_pick", lambda st, w, kind, key, label, opts, default, **k:
                        default if label == "Cycle (expiry)" else
                        f.BLK_AUTO if label == "Time block" else "Line")
    seen = {}
    real = f.strike_window

    def spy(code, day, expiry, ks, mins, sessions, today_df=None, running=None):
        seen.update(ks=ks, today_df=today_df, sessions=sessions)
        return real(code, day, expiry, ks, mins, sessions, today_df, running)
    monkeypatch.setattr(f, "strike_window", spy)
    latest = {"e": EXP.isoformat(), "t": "2026-11-06T09:35:00"}
    df = f.frame(_session(20))
    st = _Stub()
    f._driver_cycle(st, "NIFTY", latest, df, [25000.0, 25200.0], 25000.0, 5, None, "", {})
    assert seen["ks"] == [25000.0, 25200.0] and seen["today_df"] is df
    assert "ladder on screen today" in st.all
    # another expiry on screen: the page's readings are NOT passed in as that cycle's day
    latest = {"e": "2026-11-17", "t": "2026-11-06T09:35:00"}
    f._driver_cycle(_Stub(), "NIFTY", latest, df, [25000.0, 25200.0], 25000.0, 5, None, "", {})
    assert seen["today_df"] is None


def test_driver_cycle_upcoming_expiry_shows_its_logged_sessions(monkeypatch):
    _opt_frames(monkeypatch)
    cyc = [dict(e=EXP.isoformat(), sessions=[D1, D2], start=2, upcoming=True,
                prev=dt.date(2026, 11, 8), partial=False, monthly=False)]
    monkeypatch.setattr(f, "expiry_cycles", lambda code, day: cyc)
    monkeypatch.setattr(f, "trading_days", lambda code, a, b: [D1, D2])
    monkeypatch.setattr(f, "_pick", lambda st, w, kind, key, label, opts, default, **k:
                        default if label == "Cycle (expiry)" else
                        f.BLK_AUTO if label == "Time block" else "Line")
    latest = {"e": "2026-11-06", "t": "2026-11-06T09:35:00"}
    st = _Stub()
    f._driver_cycle(st, "NIFTY", latest, f.frame(_session(5)), [25000.0, 25200.0], 25000.0,
                    5, None, "", {})
    assert st.specs and "Upcoming expiry" in st.all and "after 08 Nov" in st.all
    assert "2 sessions of the 2026-11-09 expiry joined" in st.all   # all it has, by default
    assert "Not in the log" not in st.all


def test_cycle_ladder_and_gap_helpers():
    df = f.frame(_session(20))                       # listed every 50; index 25,000 -> 25,095
    ks, centre, last = f.cycle_ladder(df, 3, 100.0)
    assert ks == [25000.0, 25100.0, 25200.0] and centre == 25000.0
    assert f.cycle_ladder(df, 3, None)[0] == [25050.0, 25100.0, 25150.0]
    assert f.page_gap([25600.0, 25700.0, 25800.0], "NIFTY") == 100.0
    assert f.page_gap([25650.0, 25700.0], "NIFTY") == 50.0
    assert f.page_gap([], "BANKNIFTY") == float(f.GRID_DEFAULT["BANKNIFTY"])
    assert f.cycle_gap_options(50.0) == ["page", "listed", 100, 200, 500]
    assert f.cycle_gap_options(100.0) == ["page", "listed", 200, 500]     # Bank: no 50 / 100
    assert f.cycle_gap_options(None) == ["page", "listed", 50, 100, 200, 500]


def _cycle_env(monkeypatch, gap_pick):
    _opt_frames(monkeypatch)
    cyc = [dict(e=EXP.isoformat(), sessions=[D1, D2], start=0, upcoming=False,
                prev=None, partial=True, monthly=False)]
    monkeypatch.setattr(f, "expiry_cycles", lambda code, day: cyc)
    monkeypatch.setattr(f, "_pick", lambda st, w, kind, key, label, opts, default, **k:
                        default if label == "Cycle (expiry)" else
                        f.BLK_AUTO if label == "Time block" else
                        gap_pick(opts, default) if label == "Strike gap" else "Line")
    seen = {}
    real = f.strike_window

    def spy(code, day, expiry, ks, mins, sessions, today_df=None, running=None):
        seen["ks"] = ks
        return real(code, day, expiry, ks, mins, sessions, today_df, running)
    monkeypatch.setattr(f, "strike_window", spy)
    return seen


def test_old_cycle_uses_the_pages_100_point_gap_by_default(monkeypatch):
    """11 Dec 2026: an old Nifty cycle came out on the listed 50s (25,750 / 25,850)."""
    seen = _cycle_env(monkeypatch, lambda opts, d: d)
    latest = {"e": "2026-12-15", "t": "2026-12-10T10:00:00"}
    st = _Stub()
    f._driver_cycle(st, "NIFTY", latest, None, [26000.0, 26100.0, 26200.0], 26100.0, 5,
                    None, "", {})
    assert seen["ks"] == [25000.0, 25100.0, 25200.0]
    assert "strikes 100 pts apart" in st.all
    # 'listed' on request: every listed strike nearest the index
    seen = _cycle_env(monkeypatch, lambda opts, d: "listed")
    f._driver_cycle(_Stub(), "NIFTY", latest, None, [26000.0, 26100.0, 26200.0], 26100.0, 5,
                    None, "", {})
    assert seen["ks"] == [25050.0, 25100.0, 25150.0]
    # a stale remembered gap (not offered for this cycle) falls back to the page's
    seen = _cycle_env(monkeypatch, lambda opts, d: 25)
    f._driver_cycle(_Stub(), "NIFTY", latest, None, [26000.0, 26100.0, 26200.0], 26100.0, 5,
                    None, "", {})
    assert seen["ks"] == [25000.0, 25100.0, 25200.0]


def test_page_expiry_keeps_page_ladder_unless_another_gap_is_picked(monkeypatch):
    latest = {"e": EXP.isoformat(), "t": "2026-11-06T09:35:00"}
    df = f.frame(_session(20))
    seen = _cycle_env(monkeypatch, lambda opts, d: d)
    f._driver_cycle(_Stub(), "NIFTY", latest, df, [25000.0, 25200.0], 25000.0, 5, None, "", {})
    assert seen["ks"] == [25000.0, 25200.0]                   # the page's own ladder
    seen = _cycle_env(monkeypatch, lambda opts, d: "listed")
    f._driver_cycle(_Stub(), "NIFTY", latest, df, [25000.0, 25200.0], 25000.0, 5, None, "", {})
    assert seen["ks"] == [25050.0, 25100.0]                   # re-cut on the listed grid


def test_driver_cycle_without_cycles_says_so(monkeypatch):
    monkeypatch.setattr(f, "expiry_cycles", lambda code, day: [])
    st = _Stub()
    f._driver_cycle(st, "NIFTY", {"e": EXP.isoformat(), "t": "2026-11-06T09:35:00"},
                    f.frame(_session(5)), [25000.0], 25000.0, 5, None, "", {})
    assert not st.specs and "No expiry cycle" in st.all


# ── a chart's own Time block beside its Window switch (user, 8 Dec 2026) ─────────────────
def test_blk_options_drop_sizes_that_would_overcrowd_a_panel():
    assert f.blk_options(1) == [f.BLK_AUTO, 5, 15, 30, 60]
    assert f.blk_options(5) == [f.BLK_AUTO, 5, 15, 30, 60]      # 375 blocks: allowed
    assert f.blk_options(15) == [f.BLK_AUTO, 15, 30, 60]        # 5 min = 1,125: not offered
    assert f.blk_options(0) == f.blk_options(1)


def test_blk_resolve_auto_keeps_the_window_size():
    assert f.blk_resolve(f.BLK_AUTO, 30) == 30
    assert f.blk_resolve(None, 15) == 15
    assert f.blk_resolve(5, 30) == 5


def test_running_at_recuts_the_running_block_on_the_chart_size():
    rb5 = pd.Timestamp("2026-12-08 12:40")
    assert f.running_at("2026-12-08T12:43:10", rb5, 5, 5) == rb5
    assert f.running_at("2026-12-08T12:43:10", rb5, 30, 5) == pd.Timestamp("2026-12-08 12:15")
    assert f.running_at("2026-12-08T12:43:10", None, 30, 5) is None      # session over
    assert f.running_at(None, rb5, 30, 5) is None


def test_window_charts_use_the_picked_block(monkeypatch):
    _opt_frames(monkeypatch)
    monkeypatch.setattr(f, "opt_sessions", lambda code, day, e, w: [D1, D2])
    latest = {"e": EXP, "t": "2026-11-06T09:35:00"}
    df = f.frame(_session(20))
    seen = {}

    def pick(st, where, kind, key, label, opts, default, **k):
        if label == "Time block":
            seen[key] = opts
            return 30
        return "Line"
    monkeypatch.setattr(f, "_pick", pick)
    st = _Stub()
    f._driver_window(st, "NIFTY", latest, df, [25000.0, 25200.0], 25000.0, 5, None, "", {},
                     "2 sessions", blk_where=st)
    assert "if_drv_blk_NIFTY_2 sessions" in seen and "(30 min blocks)" in st.all
    # without a place for the picker: the window's own size, as before
    st = _Stub()
    f._driver_window(st, "NIFTY", latest, df, [25000.0, 25200.0], 25000.0, 5, None, "", {},
                     "2 sessions")
    assert "(15 min blocks)" in st.all


# ── charts keep their spec text between readings (user, 8 Dec 2026: crosshair) ──────────
def _tiny_chart(vals):
    import altair as alt
    d = pd.DataFrame({"t": pd.date_range("2026-12-08 09:15", periods=len(vals), freq="5min"),
                      "v": vals})
    return alt.Chart(d).mark_line().encode(x="t:T", y="v:Q")


def test_stable_spec_names_data_by_position_so_new_data_keeps_the_text():
    a, b = f.stable_spec(_tiny_chart([1, 2, 3])), f.stable_spec(_tiny_chart([1, 2, 4]))
    assert list(a["datasets"]) == ["ds0"] and a["data"] == {"name": "ds0"}
    assert a["datasets"]["ds0"] != b["datasets"]["ds0"]              # the data moved ...
    a.pop("datasets"), b.pop("datasets")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)   # ... the text did not


def test_show_chart_sends_the_stable_spec_and_falls_back_on_a_stub():
    seen = {}

    class S:
        def vega_lite_chart(self, spec, **k):
            seen["spec"], seen["k"] = spec, k
    f._show_chart(S(), _tiny_chart([1, 2]), key="x", width="stretch")
    assert "ds0" in seen["spec"]["datasets"] and seen["k"] == {"key": "x", "width": "stretch"}
    st = _Stub()                                    # no vega_lite_chart: the chart itself
    f._show_chart(st, _tiny_chart([1, 2]))
    assert len(st.specs) == 1


def test_hour_end_holds_for_the_hour_on_the_0915_clock():
    T = pd.Timestamp
    assert f.hour_end(T("2026-12-08 09:15")) == T("2026-12-08 10:15")
    assert f.hour_end(T("2026-12-08 10:10")) == T("2026-12-08 10:15")
    assert f.hour_end(T("2026-12-08 10:15")) == T("2026-12-08 11:15")
    assert f.hour_end(T("2026-12-08 15:15")) == T("2026-12-08 15:30")   # capped at the close


# ── joined views: wicks follow the line's per-session shift (8 Dec 2026) ──────────────────
def test_joined_wicks_carry_the_same_shift_as_the_line():
    nd = pd.DataFrame({"K": [1.0, 1.0], "block": pd.to_datetime(["2026-12-07 09:15", "2026-12-08 09:15"]),
                       "t": pd.to_datetime(["2000-01-03 09:15", "2000-01-03 16:15"]),
                       "level": [10.0, -90.0], "d_level": [10.0, 5.0], "y0": [0.0, -95.0],
                       "effect": ["small move"] * 2})
    w = pd.DataFrame({"K": [1.0, 1.0], "block": nd["block"], "n_hi": [12.0, 8.0],
                      "n_lo": [-1.0, 4.0], "n_read": [3, 3]})
    c = f._driver_candles(nd, w, 15)
    # day 2 is shifted -95 (level -90 vs its own 5): its readings 4..8 become -91..-87
    assert c["w_hi"].iloc[1] == -87.0 and c["w_lo"].iloc[1] == -95.0
    assert c["w_hi"].iloc[0] == 12.0                                    # day 1 untouched


# ── headings name the session + expiry on screen (user, 8 Dec 2026) ───────────────────────
def test_session_tag_names_day_and_option_expiry():
    s = f.session_tag({"t": "2026-11-27T15:29:23", "e": "2026-12-01"})
    assert "Fri 27 Nov 2026" in s and "options expiry **01 Dec**" in s


def test_session_tag_futures_flags_weekly_vs_monthly():
    rows = [{"F": {"2026-12-29": [], "2027-01-25": [], "2027-02-23": []}}]
    s = f.session_tag({"t": "2026-11-27T15:29:23", "e": "2026-12-01"}, rows)
    assert "contracts 29 Dec, 25 Jan" in s and "Feb" not in s and "weekly" in s
    s = f.session_tag({"t": "2026-11-27T15:29:23", "e": "2026-12-29"}, rows)
    assert "weekly" not in s


def test_session_tag_no_date_is_empty():
    assert f.session_tag({}) == "" and f.session_tag({"t": ""}, []) == ""


# ── chart keys carry the session, so a date switch builds fresh charts (9 Dec 2026) ───────
def test_show_chart_key_carries_session_salt():
    import altair as alt
    seen = {}

    class _St:
        def vega_lite_chart(self, spec, **kw):
            seen.update(kw)
    ch = alt.Chart(pd.DataFrame({"a": [1]})).mark_point().encode(x="a:Q")
    f.chart_salt("2026-12-07", "2026-12-08")
    f._show_chart(_St(), ch, key="fut_px")
    assert seen["key"] == "fut_px@2026-12-07_2026-12-08"
    f.chart_salt("2026-12-09", "2026-12-15")
    f._show_chart(_St(), ch, key="fut_px")
    assert seen["key"] == "fut_px@2026-12-09_2026-12-15"
    seen.clear()
    f._show_chart(_St(), ch)                     # unkeyed stays unkeyed
    assert "key" not in seen
    f._CHART_SALT.v = ""                         # leave no salt for other tests

# ── the index line inside every strike panel, right-hand axis (user, 9 Dec 2026) ─────────
def _spot_rows(pairs):
    return pd.DataFrame([{"t": pd.Timestamp(f"2026-12-08 {hm}"), "u": u, "K": 1.0}
                         for hm, u in pairs])



def test_index_blocks_open_at_the_previous_close_and_wick_from_the_readings():
    df = _spot_rows([("09:16", 100), ("09:20", 104), ("09:28", 102),
                     ("09:31", 103), ("09:35", 99), ("09:44", 101)])
    ix = f.index_blocks(df, 15, running=pd.Timestamp("2026-12-08 09:30"))
    a, b = ix.iloc[0], ix.iloc[1]
    assert (a.o, a.h, a.l, a.c, a.n, a.dir) == (100, 104, 100, 102, 3, "up")
    assert (b.o, b.h, b.l, b.c, b.dir) == (102, 103, 99, 101, "down")     # open = prev close
    assert not a.forming and b.forming
    assert a.b_lo <= a.b_hi and b.xa < pd.Timestamp("2026-12-08 09:30") < b.xb
    assert f.index_blocks(None, 15).empty and f.index_blocks(pd.DataFrame(), 15).empty


def test_index_window_blocks_sit_on_the_joined_axis_with_the_date():
    d1 = _spot_rows([("09:16", 100), ("09:20", 101)])
    d2 = _spot_rows([("09:16", 110), ("09:20", 111)])
    d1["t"] = d1["t"] - pd.Timedelta(days=1)
    ix = f.index_window_blocks(pd.concat([d1, d2]), [dt.date(2026, 12, 7), dt.date(2026, 12, 8)], 15)
    assert list(ix["day"]) == ["2026-12-07", "2026-12-08"]
    assert ix["t"].iloc[0] == f.SYN0 and ix["t"].iloc[1] == f.SYN0 + pd.Timedelta(minutes=f.syn_slot(15))
    assert ix["o"].iloc[1] == 110                       # a session opens at its own first reading
    assert ix["hm"].iloc[1] == "08 Dec 09:15" and ix["span"].iloc[1].startswith("Tue 08 Dec")


# ── Fyers history import, Jun–Nov 2026 (user, 9 Dec 2026) ──────────────────────────────────
def _fy_src(tmp_path, day="2026-10-15", stamps=("03:46:00", "03:46:30", "03:47:05"),
            oi_unit=65):
    """A tiny Tradebot capture: NIFTY chain + 1-second candles, OI in shares."""
    recs, cds = [], []
    for i, ts in enumerate(pd.to_datetime([f"{day} {s}" for s in stamps], utc=True)):
        for K in range(24000, 26001, 50):
            for side in ("CE", "PE"):
                recs.append(dict(ts=ts, symbol="NSE:NIFTY50-INDEX", strike=K, side=side,
                                 ltp=100.0 + i, ltpch=1.0, oi=oi_unit * (1000 + i),
                                 oich=65 * i, volume=65 * (10 + i), delta=0.5, iv=15.0,
                                 expiry=1))
        cds.append(dict(ts=ts, symbol="NSE:NIFTY50-INDEX", resolution="1sec", close=25010.0))
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    pd.DataFrame(recs).to_parquet(src / f"{day}_chain_snapshots.parquet")
    pd.DataFrame(cds).to_parquet(src / f"{day}_candles.parquet")
    return src


def _fy_env(tmp_path, monkeypatch, exps=("2026-10-20",)):
    from eqbtst import index_fno_fyers as fy
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    monkeypatch.setattr(f, "_READ", {})
    monkeypatch.setattr(f, "_COVER", {})
    monkeypatch.setattr(f, "_EXPS", {})
    monkeypatch.setattr(f.im, "_trading_years", lambda t, e: 5 / 252)
    monkeypatch.setattr(f, "_dcm_open", lambda code, day: None)
    monkeypatch.setattr(fy, "_expiries", lambda code, day: [dt.date.fromisoformat(e) for e in exps])
    monkeypatch.setattr(fy, "_official", lambda code, day, e: pd.DataFrame(
        columns=["k", "s", "oi", "doi"]))
    return fy


def test_fyers_thin_keeps_one_reading_a_minute():
    from eqbtst import index_fno_fyers as fy
    ts = [pd.Timestamp("2026-10-15 09:15:00") + pd.Timedelta(seconds=s)
          for s in (0, 30, 56, 80, 112, 170)]
    assert [x.second for x in fy.thin(ts)] == [0, 56, 52, 50]      # :00, :56, 1:52, 2:50


def test_fyers_pick_expiry_matches_the_bhavcopy_or_refuses(monkeypatch):
    from eqbtst import index_fno_fyers as fy
    last = pd.DataFrame(dict(strike=[25000, 25000], side=["CE", "PE"], oi=[1100.0, 2100.0],
                             oich=[100.0, 100.0]))                # yesterday 1000 / 2000
    monkeypatch.setattr(fy, "_prev_day", lambda c, d: dt.date(2026, 10, 14))
    e1, e2 = dt.date(2026, 10, 20), dt.date(2026, 10, 27)
    off = {e1: [400.0, 500.0], e2: [1010.0, 1990.0]}              # the feed served the 2nd
    monkeypatch.setattr(fy, "_official", lambda c, d, e: pd.DataFrame(
        dict(k=[25000.0, 25000.0], s=["CE", "PE"], oi=off[e], doi=[0, 0])))
    e, gap = fy.pick_expiry("NIFTY", dt.date(2026, 10, 15), last, [e1, e2])
    assert e == e2 and abs(gap) < 1
    off[e2] = [100.0, 100.0]                                      # neither within 15 %
    e, gaps = fy.pick_expiry("NIFTY", dt.date(2026, 10, 15), last, [e1, e2])
    assert e is None and set(gaps) == {e1, e2}


def test_fyers_refuses_days_nse_did_not_trade(tmp_path, monkeypatch):
    fy = _fy_env(tmp_path, monkeypatch, exps=())
    res = fy.convert_day(dt.date(2026, 10, 15), _fy_src(tmp_path))
    assert res["rows"] == {} and "did not trade" in res["report"]["NIFTY"]["skipped"]


def test_fyers_refuses_stale_lots(tmp_path, monkeypatch):
    fy = _fy_env(tmp_path, monkeypatch)
    res = fy.convert_day(dt.date(2026, 10, 15), _fy_src(tmp_path, oi_unit=64))
    assert res["rows"] == {} and "not whole lots" in res["report"]["NIFTY"]["skipped"]


def test_fyers_import_writes_gz_never_over_nse_and_is_named(tmp_path, monkeypatch):
    import gzip
    fy = _fy_env(tmp_path, monkeypatch)
    day = dt.date(2026, 10, 15)
    src = _fy_src(tmp_path, stamps=("03:46:00", "03:47:00", "03:48:00"))
    rep = fy.import_days([day], src=src, log=lambda *a: None)
    gz = f._path("chain", "NIFTY", day).with_suffix(".jsonl.gz")
    assert rep[str(day)]["NIFTY"]["written"] and gz.exists()
    rows = [json.loads(x) for x in gzip.open(gz, "rt", encoding="utf-8")]
    assert len(rows) == 3 and all(r["src"] == "fyers" for r in rows)
    assert f.day_coverage("NIFTY", day)["src"] == "fyers"
    assert f.logged_expiries("NIFTY", day) == ["2026-10-20"]
    assert (tmp_path / f.EXPS_FILE).exists()                       # cached for the next start
    rep = fy.import_days([day], src=src, log=lambda *a: None)      # re-run: nothing changes
    assert "already imported" in rep[str(day)]["NIFTY"]["skipped"]
    # a real NSE log is never touched, even with force
    gz.unlink()
    p = f._path("chain", "NIFTY", day)
    p.write_text(json.dumps({"t": "2026-10-15T09:15:00", "e": "2026-10-20"}) + "\n",
                 encoding="utf-8")
    rep = fy.import_days([day], force=True, src=src, log=lambda *a: None)
    assert "real NSE log" in rep[str(day)]["NIFTY"]["skipped"] and not gz.exists()


def test_logged_expiries_disk_cache_survives_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    monkeypatch.setattr(f, "_EXPS", {})
    day = dt.date(2026, 10, 15)
    f._path("chain", "NIFTY", day).write_text(
        json.dumps({"t": "2026-10-15T09:15:00", "e": "2026-10-20"}) + "\n", encoding="utf-8")
    assert f.logged_expiries("NIFTY", day) == ["2026-10-20"]
    monkeypatch.setattr(f, "_EXPS", {})                            # a fresh process
    monkeypatch.setattr(f.im, "_load_jsonl", lambda p: (_ for _ in ()).throw(AssertionError))
    assert f.logged_expiries("NIFTY", day) == ["2026-10-20"]       # from expiries.json


def test_day_oi_text_counts_each_day_from_its_own_close():
    nd = pd.DataFrame(dict(
        K=[25800.0] * 5,
        day=["2026-12-10", "2026-12-10", "2026-12-11", "2026-12-11", "2026-12-11"],
        eod=[False, False, True, False, False],
        dC=[1000.0, 2000.0, 999999.0, 16800.0, -800.0],
        dP=[-500.0, 0.0, 999999.0, -11700.0, np.nan],
        c_oi=[11000.0, 13000.0, np.nan, 116800.0, np.nan],     # yesterday 10k, then 100k
        p_oi=[9500.0, np.nan, np.nan, 188300.0, 188300.0]))    # yesterday 10k, then 200k
    t = f.day_oi_text(nd)
    assert t.iloc[0] == "Thu 10 Dec · net +1.5k (calls heavier) · calls +1.0k (+10%) · puts −500 (−5%)"
    assert t.iloc[1] == "Thu 10 Dec · net +3.5k (calls heavier) · calls +3.0k (+30%) · puts −500 (−5%)"
    assert t.iloc[2] == "—"                                    # the night link
    # 11 Dec starts afresh; the night link adds nothing; a block with no call reading
    # still gets the day's base; NaN step counts zero
    assert t.iloc[3] == "net +28.5k (calls heavier) · calls +16.8k (+17%) · puts −11.7k (−6%)"
    assert t.iloc[4] == "net +27.7k (calls heavier) · calls +16.0k (+16%) · puts −11.7k (−6%)"


def test_day_oi_text_single_day_new_strike_and_no_oi():
    nd = pd.DataFrame(dict(K=[100.0, 100.0, 200.0], eod=[False] * 3,
                           dC=[500.0, 0.0, 300.0], dP=[0.0, 0.0, 0.0],
                           c_oi=[500.0, 500.0, 900.0], p_oi=[50.0, 50.0, np.nan]))
    t = f.day_oi_text(nd)
    assert t.iloc[0] == "net +500 (calls heavier) · calls +500 · puts +0 (+0%)"   # listed today: no %
    assert t.iloc[1] == "net +500 (calls heavier) · calls +500 · puts +0 (+0%)"
    assert t.iloc[2] == "net +300 (calls heavier) · calls +300 (+50%) · puts +0"  # strikes kept apart
    nd2 = nd.drop(columns=["c_oi", "p_oi"])
    assert f.day_oi_text(nd2).iloc[2] == "net +300 (calls heavier) · calls +300 · puts +0"
    assert f.day_oi_text(nd.iloc[:0]).empty


def test_close_label_names_the_previous_session(monkeypatch):
    monkeypatch.setattr(f, "prev_session", lambda code, d: dt.date(2026, 12, 4))
    assert f.close_label("NIFTY", dt.date(2026, 12, 7)) == "Fri 04 Dec close (15:30)"
    monkeypatch.setattr(f, "prev_session", lambda code, d: None)       # archive unreadable
    assert f.close_label("NIFTY", dt.date(2026, 12, 7)) == "Fri 04 Dec close (15:30)"
    assert f.close_label("NIFTY", dt.date(2026, 12, 8)) == "Mon 07 Dec close (15:30)"


# ── futures: Pick a cycle + the 'OI ± today' row (user, 11 Dec 2026) ─────────────────────
def _fut_multi(d, near_base, near_end, far_base, far_end, e1=FE, e2=FE2, n=12):
    rows = []
    for i in range(n):
        t = pd.Timestamp(f"{d} 09:16") + pd.Timedelta(minutes=30 * i)
        a = near_base + (near_end - near_base) * i / (n - 1)
        b = far_base + (far_end - far_base) * i / (n - 1)
        rows.append({"t": t.strftime("%Y-%m-%dT%H:%M:00"), "s": 24_950.0,
                     "F": {e1: [25_000.0 + i, 24_990.0, a, a - near_base, 1_000.0],
                           e2: [25_200.0 + i, 25_190.0, b, b - far_base, 100.0]}})
    return rows


def test_fut_cycles_split_own_month_from_before(monkeypatch):
    days = [dt.date(2026, 11, 20), dt.date(2026, 11, 23), dt.date(2026, 11, 26),
            dt.date(2026, 11, 27)]
    logs = {days[0]: _fut_multi("2026-11-20", 1e5, 1e5, 2e4, 2e4, "2026-11-23", FE),
            days[1]: _fut_multi("2026-11-23", 1e5, 9e4, 2e4, 2e4, "2026-11-23", FE),
            days[2]: _fut_multi("2026-11-26", 1e5, 1e5, 9e3, 9e3, FE, FE2),
            days[3]: _fut_multi("2026-11-27", 1e5, 1e5, 9e3, 9e3, FE, FE2)}
    monkeypatch.setattr(f, "logged_days", lambda code: sorted(days, reverse=True))
    monkeypatch.setattr(f, "_fut_day_rows",
                        lambda code, d, rows, day: f.fut_clean(logs[d], d))
    cyc = {c["e"]: c for c in f.fut_cycles("NIFTY", days[-1])}
    assert list(cyc) == [FE2, FE, "2026-11-23"]                     # newest first
    nov, dec, jan = cyc["2026-11-23"], cyc[FE], cyc[FE2]
    assert nov["sessions"] == days[:2] and nov["start"] == 0 and nov["partial"]
    # December: 20 / 23 Nov as the next month ('before'), its own month from 26 Nov
    assert dec["sessions"] == days and dec["start"] == 2 and dec["prev"] == days[1]
    assert jan["upcoming"] and jan["start"] == len(jan["sessions"]) == 2
    lab = f.cycle_label(dec, days[-1])
    assert "monthly · running · 2 sessions 26 Nov–27 Nov (+2 before)" in lab
    assert "upcoming" in f.cycle_label(jan, days[-1])


def test_fut_day_text_dot_pct_day_and_since():
    g = pd.DataFrame(dict(d_level=[1_000.0, -500.0, 0.0, np.nan],
                          oi=[101_000.0, 99_500.0, 50_000.0, 1.0],
                          day=["2026-12-10", "2026-12-11", "2026-12-11", "2026-12-11"]))
    t = f.fut_day_text(g)                                      # no states: no dot
    assert t.iloc[0] == "Thu 10 Dec · +1,000 (+1.0%)"           # an earlier session: dated
    assert t.iloc[1] == "−500 (−0.5%)" and t.iloc[2] == "+0 (+0.0%)"
    assert t.iloc[3] == "—"
    # Today frame: level only, no day; the close it counts from at the end
    t = f.fut_day_text(pd.DataFrame(dict(level=[5_706.0], oi=[183_000.0])),
                       "Thu 10 Dec close (15:30)")
    assert t.iloc[0] == "+5,706 (+3.2%) · since Thu 10 Dec close (15:30)"
    assert f.fut_day_text(pd.DataFrame(dict(level=[1.0]))).iloc[0] == "+1"   # no OI: no %
    assert f.fut_day_text(pd.DataFrame(columns=["level"])).empty


def test_fut_day_text_dot_is_the_days_position_not_the_sign():
    # short build-up 900 then short covering 100: OI up, bearish so far (🔴); a hole counts
    # nothing; the next day starts afresh
    g = pd.DataFrame(dict(d_level=[900.0, 800.0, 850.0, 50.0],
                          d_oi=[900.0, -100.0, 50.0, 50.0], lean=[-1, 1, 0, 1],
                          kind=["Short build-up", "Short covering", f.FUT_HOLE_KIND,
                                "Long build-up"],
                          oi=[90_900.0, 90_800.0, 90_850.0, 90_900.0],
                          day=["2026-12-11"] * 3 + ["2026-12-14"]))
    t = f.fut_day_text(g)
    assert t.iloc[0] == "Fri 11 Dec · 🔴 +900 (+1.0%) · bearish"
    assert t.iloc[1] == "Fri 11 Dec · 🔴 +800 (+0.9%) · bearish"
    assert t.iloc[2].startswith("Fri 11 Dec · 🔴 +850")
    assert t.iloc[3] == "🟢 +50 (+0.1%) · bullish"
    mixed = g.assign(d_oi=[100.0, -95.0, 0.0, 0.0], lean=[-1, 1, 0, 0])
    assert "⚪" in f.fut_day_text(mixed).iloc[1] and "mixed" in f.fut_day_text(mixed).iloc[1]


def test_fut_tip_cols_compact_lines():
    g = pd.DataFrame(dict(state=["Short build-up", "Quiet"], effect=["price down", "—"],
                          level=[785.0, 800.0], d_oi=[274.0, 15.0], px=[26_030.4, 26_031.0],
                          d_px=[-11.6, np.nan]))
    c = f.fut_tip_cols(g, "candle", "Fri 11 Dec close (15:30)", (-4219.0, "Wed 25 Nov close",
                                                                 "cycle start"))
    assert c["t_eff"].tolist() == ["Short build-up · price down", "Quiet"]
    assert c["t_lvl"].iloc[0] == "−3,434 since Wed 25 Nov close (cycle start) · +274 this candle"
    assert c["t_px"].tolist() == ["26,030.4 · −11.6 in candle", "26,031.0"]
    c2 = f.fut_tip_cols(g, "block", "X close")
    assert c2["t_lvl"].iloc[0] == "+785 since X close · +274 this block"
    g3 = pd.DataFrame(dict(state=["Quiet"] * 3, level=[883.0, 50.0, 60.0], d_oi=[1.0] * 3,
                           d_level=[883.0, 50.0, 60.0], oi=[181_438.0, 187_742.0, np.nan],
                           day=["2026-12-14", "2026-12-10", "2026-12-10"]))
    c3 = f.fut_tip_cols(g3, "candle", "Fri 11 Dec close (15:30)",
                        day_close={"2026-12-14": "Fri 11 Dec close (15:30)",
                                   "2026-12-10": "Wed 09 Dec close (15:30)"})
    assert c3["t_oi"].tolist() == [
        "181,438 contracts open · +883 today", "187,742 contracts open · +50 today", "—"]
    titles = [t.to_dict()["title"] for t in f.fut_tip("candle", True)]
    assert "total OI at candle end" in titles
    assert len(titles) == 12 and "candle O·H·L·C" not in titles
    assert "index, same span" in titles and "contract listed (OI from 0)" in titles
    assert {"1st third", "2nd third", "last third"} <= set(titles)
    th = f.fut_tip("candle", True, "Nifty 50", ["1st third (Fri 23 Oct – Sun 08 Nov)", "b", "c"])
    assert th[7].to_dict()["title"] == "1st third (Fri 23 Oct – Sun 08 Nov)"
    assert len(f.fut_tip("block", False)) == 12
    assert f.fut_tip("block", False, "Nifty 50")[3].to_dict()["title"] == "Nifty 50, same span"


def test_fut_pick_a_cycle_draws_one_contract(monkeypatch):
    s1 = _sess("2026-12-03", 100_000.0, 103_000.0)
    s2 = _sess("2026-12-04", 101_500.0, 102_500.0)
    monkeypatch.setattr(f, "close_label", lambda code, d: f"X{d:%d} close (15:30)")
    monkeypatch.setattr(f, "fut_track", lambda code, day: {})
    for style in f.FUT_STYLES:
        st = _Stub()
        f._fut_window_chart(st, "NIFTY", dt.date(2026, 12, 4), s2, 5, None, style, f.DRV_PICK,
                            sess=[(dt.date(2026, 12, 3), s1), (dt.date(2026, 12, 4), s2)],
                            only=FE)
        spec = json.dumps(st.specs, ensure_ascii=False)
        unit = "candle" if style == "Candles" else "block"
        assert len(st.specs) == 2 and "EOD" in spec
        assert f"OI ± today, up to this {unit}" in spec and "since X03 close (15:30) ·" in spec
        assert "2 sessions of the 29 Dec 2026 contract joined" in st.all
        assert "live OI change since X03 close (15:30)" in st.all
    # one session is enough when picked
    st = _Stub()
    f._fut_window_chart(st, "NIFTY", dt.date(2026, 12, 4), s2, 5, None, "Line", f.DRV_PICK,
                        sess=[(dt.date(2026, 12, 4), s2)], only=FE)
    assert len(st.specs) == 2 and "1 session of the 29 Dec 2026 contract shown" in st.all


def test_fut_cycle_box_defaults_to_the_running_contract(monkeypatch):
    s1 = _sess("2026-12-03", 100_000.0, 103_000.0)
    s2 = _sess("2026-12-04", 101_500.0, 102_500.0)
    cyc = [dict(e=FE2, sessions=[dt.date(2026, 12, 3)], start=1, prev=dt.date(2026, 12, 29),
                upcoming=True, partial=False, monthly=True),
           dict(e=FE, sessions=[dt.date(2026, 12, 3), dt.date(2026, 12, 4)], start=0,
                prev=dt.date(2026, 11, 23), upcoming=False, partial=False, monthly=True)]
    monkeypatch.setattr(f, "fut_cycles", lambda code, day, rows=None: cyc)
    monkeypatch.setattr(f, "trading_days", lambda code, a, b: [dt.date(2026, 12, 2),
                                                              dt.date(2026, 12, 3),
                                                              dt.date(2026, 12, 4)])
    monkeypatch.setattr(f, "_fut_day_rows", lambda code, d, rows, day:
                        s1 if d == dt.date(2026, 12, 3) else s2)
    picked = {}
    monkeypatch.setattr(f, "_pick", lambda st, w, kind, key, label, opts, default, **k:
                        picked.setdefault(label, default) if label == "Contract (expiry)"
                        else f.BLK_AUTO)
    seen = {}
    monkeypatch.setattr(f, "_fut_window_chart", lambda *a, **k: seen.update(k))
    st = _Stub()
    f._fut_cycle(st, "NIFTY", dt.date(2026, 12, 4), s2, 5, None, "Line")
    assert picked["Contract (expiry)"] == FE and seen["only"] == FE      # the nearest, not Jan
    assert [d for d, _ in seen["sess"]] == [dt.date(2026, 12, 3), dt.date(2026, 12, 4)]
    assert "Wed 02 Dec" in st.all                                 # a missed session named
    # a remembered contract from another index falls back
    monkeypatch.setattr(f, "_pick", lambda *a, **k: "2025-01-01")
    f._fut_cycle(_Stub(), "NIFTY", dt.date(2026, 12, 4), s2, 5, None, "Line")
    assert seen["only"] == FE
    # the upcoming contract says so
    monkeypatch.setattr(f, "_pick", lambda *a, **k: FE2)
    st = _Stub()
    f._fut_cycle(st, "NIFTY", dt.date(2026, 12, 4), s2, 5, None, "Line")
    assert seen["only"] == FE2 and "Upcoming contract" in st.all


# ── joined views back to back, one chart per strike (user, 12 Dec 2026) ──────────────────
def test_syn_slot_puts_sessions_back_to_back():
    # whole blocks of a session, nothing more: the next day's first block opens where this
    # day's last block sits, so the night is a vertical jump
    assert [f.syn_slot(m) for m in (5, 15, 30, 60)] == [375, 375, 390, 420]
    for m in (5, 15, 30, 60):
        last = f._syn(pd.Timestamp("2026-12-10 09:15") + pd.Timedelta(minutes=(f.syn_slot(m) // m - 1) * m),
                      0, dt.date(2026, 12, 10), f.syn_slot(m))
        nxt0 = f._syn(pd.Timestamp("2026-12-11 09:15"), 1, dt.date(2026, 12, 11), f.syn_slot(m)) \
            - pd.Timedelta(minutes=m)
        assert last == nxt0, m
    b = f.day_bounds(3, 30)
    assert b == [f.SYN0 + pd.Timedelta(minutes=375), f.SYN0 + pd.Timedelta(minutes=765)]
    assert f.day_bounds(1, 30) == [] and f._day_rules([], None, None) is None


def test_joined_strike_panels_one_chart_each_with_day_rules(monkeypatch):
    _opt_frames(monkeypatch)
    monkeypatch.setattr(f, "_pick", lambda st, w, kind, key, label, opts, default, **k:
                        f.BLK_AUTO if label == "Time block" else "Candles")
    monkeypatch.setattr(f, "opt_sessions", lambda code, day, e, w: [D1, D2])
    latest = {"e": EXP.isoformat(), "t": f"{D2}T10:00:00"}
    st = _Stub()
    ks = [25000.0, 25100.0, 25200.0]
    f._driver_window(st, "NIFTY", latest, f.frame(_session(20)), ks, 25100.0, 15, None, "",
                     {}, "2 sessions")
    assert len(st.specs) == 3                                   # one chart per strike
    for sp in st.specs:
        assert "facet" not in sp and sp["title"]["text"].split(" ")[0] in ("25,000", "25,100",
                                                                          "25,200")
        txt = json.dumps(sp)
        assert '"tb"' in txt                                    # the day boundary rule
        assert "ixday" not in txt                               # the index line is one line
        assert "!datum.eod" in txt                              # night rows not hover bands
    rows = [r for sp in st.specs for d in sp.get("datasets", {}).values() for r in d]
    night = [r for r in rows if r.get("eod")]
    assert night and all(r["t0"] <= r["t"] for r in night)


def test_wall_box_is_a_browser_only_button_no_rerun():
    """Wall view opens in the browser (16 Dec 2026): a button + CSS on a <body> class, no
    Streamlit widget (a widget's rerun queued behind the page's full redraw)."""
    import contextlib as _cl

    class _W:
        def __init__(self):
            self.got, self.keys = [], []

        def container(self, key=None):
            self.keys.append(key)
            return _cl.nullcontext()

        def html(self, body, unsafe_allow_javascript=False):
            self.got.append((body, unsafe_allow_javascript))

    w = _W()
    box, on = f._wall_box(w, "drv_Candles_This cycle")
    assert on is False and len(w.got) == 1
    body, js = w.got[0]
    assert js and "<script>" in body and "sessionStorage" in body and "Escape" in body
    assert " " not in w.keys[0] and w.keys[0].endswith("_box")
    assert f"body.ifw-drv_Candles_This_cycle .st-key-{w.keys[0]} " in body
    assert "position:fixed" in body and 'class="ifw-btn ifw-for-ifw-drv_Candles_This_cycle"' in body
    assert not hasattr(w, "toggle")
    assert f._wall_box(object(), "drv_Line")[1] is False      # stub without widgets
    k2 = _W()
    f._wall_box(k2, "pcr_Line", legend=[("up <a>", "#22b864"), ("gap", "#6b7280", True)])
    key = k2.got[0][0]
    assert "up &lt;a&gt;" in key and "border-top-color:#22b864;" in key
    assert key.count("border-top-style:dashed") == 1 and 'class="ifw-bar"' in key


def test_drop_legends_clears_field_legends_only():
    spec = {"layer": [
        {"encoding": {"color": {"field": "effect", "legend": {"orient": "bottom"}},
                      "strokeDash": {"condition": {"test": "x", "value": [4, 4]},
                                     "value": [1, 0]}}},
        {"layer": [{"encoding": {"fill": {"field": "effect"}, "x": {"field": "t"}}}]}],
        "datasets": {"ds0": b"..."}}
    f._drop_legends(spec)
    assert spec["layer"][0]["encoding"]["color"]["legend"] is None
    assert "legend" not in spec["layer"][0]["encoding"]["strokeDash"]
    assert spec["layer"][1]["layer"][0]["encoding"]["fill"]["legend"] is None
    assert "legend" not in spec["layer"][1]["layer"][0]["encoding"]["x"]


def test_fut_wall_view_puts_both_panels_in_the_pinned_box(monkeypatch):
    s1 = _sess("2026-12-03", 100_000.0, 103_000.0)
    s2 = _sess("2026-12-04", 101_500.0, 102_500.0)
    monkeypatch.setattr(f, "close_label", lambda code, d: f"X{d:%d} close (15:30)")
    monkeypatch.setattr(f, "fut_track", lambda code, day: {})
    seen = {}

    class _Box(_Stub):
        def columns(self, n, **k):
            seen["cols"] = n
            return super().columns(n, **k)

    def _wall(st, key, label=""):
        seen["key"], seen["label"] = key, label
        seen["box"] = _Box()
        return seen["box"], False
    monkeypatch.setattr(f, "_wall_box", _wall)
    st = _Stub()
    f._fut_window_chart(st, "NIFTY", dt.date(2026, 12, 4), s2, 5, None, "Candles", f.DRV_PICK,
                        sess=[(dt.date(2026, 12, 3), s1), (dt.date(2026, 12, 4), s2)], only=FE)
    assert seen["key"].startswith("futw_NIFTY_Candles") and "contracts" in seen["label"]
    assert seen["cols"] == 1 and st.specs                     # the contract columns in the box


def test_syn_axis_short_names_and_greedy_on_a_long_window():
    d0 = dt.date(2026, 11, 26)
    many = [(d0 + dt.timedelta(days=i), []) for i in range(21)]
    ax = f._syn_axis(many, 60).to_dict()
    assert ax["labelOverlap"] == "greedy" and "26 Nov" in ax["labelExpr"]
    assert "Thu 26 Nov" not in ax["labelExpr"]
    few = f._syn_axis(many[:3], 30).to_dict()
    assert few["labelOverlap"] is False and "Thu 26 Nov" in few["labelExpr"]


def test_day_oi_text_net_says_which_side_added_more_without_a_dot():
    nd = pd.DataFrame(dict(K=[100.0, 100.0, 100.0], eod=[False] * 3,
                           dC=[1300.0, 0.0, 57000.0], dP=[58300.0, 0.0, 0.0]))
    t = f.day_oi_text(nd)
    assert t.iloc[0] == "net −57.0k (puts heavier) · calls +1.3k · puts +58.3k"
    assert t.iloc[2] == "net +0 (even) · calls +58.3k · puts +58.3k"


def test_add_cycle_level_counts_from_the_cycle_start(monkeypatch):
    d1, d2, d3 = dt.date(2026, 12, 9), dt.date(2026, 12, 10), dt.date(2026, 12, 11)
    frames = {d1: "f1", d2: "f2", d3: "f3"}
    # official 'yesterday' calls − puts per session: 8 Dec close 1,000; 10 Dec close −4,000
    ends = {"f1": {100.0: dict(base=1000.0)},
            "f2": {100.0: dict(base=-2000.0), 200.0: dict(base=50.0)},
            "f3": {100.0: dict(base=-4000.0), 200.0: dict(base=0.0), 300.0: dict(base=7.0)}}
    monkeypatch.setattr(f, "opt_sessions", lambda code, day, e, w: [d1, d2, d3])
    monkeypatch.setattr(f, "_opt_day_frame", lambda code, d, e, tdf, day: frames[d])
    monkeypatch.setattr(f, "_net_ends", lambda df, ks: {k: v for k, v in ends[df].items()
                                                        if k in ks})
    monkeypatch.setattr(f, "close_label", lambda code, d: f"X{d:%d} close")
    nd = pd.DataFrame(dict(K=[100.0, 200.0, 300.0], level=[-500.0, 10.0, 3.0],
                           step=[1.0, 1.0, 1.0]))
    out = f.add_cycle_level(nd, "NIFTY", d3, "2026-12-15", [100.0, 200.0, 300.0], "f3")
    assert out["cyc_level"].iloc[0] == -500.0 + (-4000.0 - 1000.0)
    assert out["cyc_since"].iloc[0] == "X09 close"
    assert out["cyc_level"].iloc[1] == 10.0 + (0.0 - 50.0)     # from its own first session
    assert out["cyc_since"].iloc[1] == "X10 close"
    assert pd.isna(out["cyc_level"].iloc[2])                   # new today: since yesterday
    tip = f.driver_tip_text(out, False, "X10 close (15:30)")
    assert tip["t_net"].iloc[0] == "−5.5k since X09 close (cycle start) · +1 this block"
    assert tip["t_net"].iloc[2] == "+3 since X10 close (15:30) · +1 this block"
    # an upcoming cycle (today not in it) keeps 'since yesterday'
    monkeypatch.setattr(f, "opt_sessions", lambda code, day, e, w: [])
    assert f.add_cycle_level(nd, "NIFTY", d3, "2026-12-22", [100.0], "f3")["cyc_level"].isna().all()
    # the cycle's first session: same close, labelled as the start
    monkeypatch.setattr(f, "opt_sessions", lambda code, day, e, w: [d3])
    one = f.add_cycle_level(nd, "NIFTY", d3, "2026-12-15", [100.0, 200.0, 300.0], "f3")
    assert one["cyc_level"].iloc[0] == -500.0 and one["cyc_since"].iloc[0] == "X11 close"


def test_day_oi_text_net_dot_follows_the_position_not_the_sign():
    # put writing (bullish) heavier than call writing (bearish): net negative but 🟢
    nd = pd.DataFrame(dict(K=[100.0] * 3, eod=[False] * 3,
                           dC=[1000.0, 300.0, 0.0], dP=[50000.0, 8000.0, 0.0],
                           bull=[49000.0, 7700.0, 0.0], moved=[51000.0, 8300.0, 0.0]))
    t = f.day_oi_text(nd)
    assert t.iloc[0] == "net 🟢 −49.0k (puts heavier · bullish) · calls +1.0k · puts +50.0k"
    assert t.iloc[2].startswith("net 🟢 −56.7k (puts heavier · bullish)")   # running total
    # call writing heavier: net positive but 🔴; a near-even tally: ⚪ mixed
    nd2 = nd.assign(dC=[50000.0, 0.0, 0.0], dP=[1000.0, 0.0, 0.0],
                    bull=[-49000.0, 0.0, 0.0], moved=[51000.0, 0.0, 0.0])
    assert f.day_oi_text(nd2).iloc[0].startswith("net 🔴 +49.0k (calls heavier · bearish)")
    nd3 = nd2.assign(bull=[-3000.0, 0.0, 0.0])
    assert f.day_oi_text(nd3).iloc[0].startswith("net ⚪ +49.0k (calls heavier · mixed)")


def test_fut_spot_market_and_listing_lines():
    rows = {"2026-12-14": [dict(t="2026-12-14T09:16:00", s=25_900.0),
                           dict(t="2026-12-14T09:19:30", s=25_910.0),
                           dict(t="2026-12-14T09:21:00", s=None),
                           dict(t="2026-12-14T09:31:00", s=25_950.0)]}
    g = pd.DataFrame(dict(block=pd.to_datetime(["2026-12-14 09:15", "2026-12-14 09:20",
                                                "2026-12-14 09:30", "2026-12-14 09:40"])))
    sp = f.fut_spot(g, rows, 5, dt.date(2026, 12, 14))
    assert sp.iloc[0] == 25_910.0 and pd.isna(sp.iloc[1])     # no index reading in 09:20
    assert sp.iloc[2] == 25_950.0 and pd.isna(sp.iloc[3])
    c = f.fut_market_cols(g, sp, "Nifty 50", 25_819.25, "Wed 25 Nov close (15:30)",
                          dt.date(2026, 9, 30), 22_716.2)
    assert c["t_mkt"].iloc[0] == "+90.8 pts (+0.35%) since Wed 25 Nov close (15:30) · 25,910.0 at end"
    assert c["t_mkt"].iloc[1] == "—"
    assert c["t_lst"].iloc[0] == "Wed 30 Sep 2026 (OI started at 0) · Nifty 50 +3,193.8 pts (+14.06%) since"
    assert c["t_lst"].iloc[1] == "Wed 30 Sep 2026 (OI started at 0)"
    none = f.fut_market_cols(g, sp, "Nifty 50", None, "x", None, None)
    assert none["t_mkt"].iloc[0] == "25,910.0 at end" and none["t_lst"].iloc[0] == "—"
    assert f._ix_move(25_000.0, 25_100.0) == "−100.0 pts (−0.40%)"


def test_fut_thirds_split_the_life_and_name_it():
    d = [dt.date(2026, 11, 2) + dt.timedelta(days=i) for i in range(8)]
    life = dict(dates=d, oi=[650.0 * x for x in (10, 20, 30, 30, 20, 25, 40, 50)],
                px=[100.0, 101, 102, 101, 99, 98, 100, 103], base_px=100.0,
                prev_e=dt.date(2026, 11, 5))
    t3 = f.fut_thirds(life, 60.0, 104.0, 650.0)          # 9 sessions with the candle's own
    assert t3[0] == ("Mon 02 Nov – Wed 04 Nov", "3 sessions · OI +30 · +2.0 pts (+2.00%) · "
                     "🟢 long build-up · roll (05 Nov expiry)")   # roll = 5 sessions to 05 Nov
    assert t3[1][0] == "Thu 05 Nov – Sat 07 Nov"
    assert t3[1][1].startswith("3 sessions · OI −5 · −4.0 pts (−3.92%) · 🔴 long unwinding")
    assert t3[2] == ("Sun 08 Nov – now", "3 sessions · OI +35 · +6.0 pts (+6.12%) · "
                     "🟢 long build-up")
    # a later expiry not yet passed: no roll; under 3 sessions: one run each
    one = dict(life, dates=d[:1], oi=[6500.0], px=[100.0], prev_e=dt.date(2026, 12, 29))
    t2 = f.fut_thirds(one, 12.0, 100.1, 650.0)
    assert t2[0] == ("Mon 02 Nov", "1 session · OI +10 · +0.0 pts (+0.00%) · ⚪ OI added, "
                     "index flat")
    assert t2[1][0] == "today" and t2[2] == ("", "—")
    g = pd.DataFrame(dict(t_r1=["A", "Mon 02 Nov – Wed 04 Nov"], t_r2=["", "x"], t_r3=["", ""]))
    assert f.third_titles(g) == ["1st third (Mon 02 Nov – Wed 04 Nov)", "2nd third (x)",
                                 "last third"]


def test_fut_thirds_window_opens_a_month_before_the_cycle():
    d = [dt.date(2026, 10, 20) + dt.timedelta(days=i) for i in range(10)]   # 20..29 Oct
    life = dict(dates=d, oi=[650.0 * x for x in range(10, 20)], px=[100.0 + i for i in range(10)],
                base_px=99.0, prev_e=dt.date(2026, 11, 23))
    assert f.fut_window_start(life) == dt.date(2026, 10, 23)
    t3 = f.fut_thirds(life, 21.0, 110.0, 650.0, start=f.fut_window_start(life))
    # 23..29 Oct archived + the candle = 8 sessions: 3 / 3 / 2, counted from the 22 Oct close
    assert t3[0][0] == "Fri 23 Oct – Sun 25 Oct" and t3[0][1].startswith("3 sessions · OI +3 · +3.0 pts")
    assert t3[2][0] == "Thu 29 Oct – now" and t3[2][1].startswith("2 sessions · OI +3 · ")
    assert f.fut_window_start(dict(dates=d, prev_e=None)) == d[0]   # no earlier contract


def test_price_note_puts_the_level_on_the_marked_panels(monkeypatch):
    monkeypatch.setattr(f, "prev_close", lambda code, d: 25_931.50)
    latest = {"o": 26_017.20, "u": 25_861.95, "t": "2026-12-15T10:00:00", "e": "2026-12-15"}
    ks = [25_800.0, 25_900.0, 26_000.0]
    _, tags = f.price_note("NIFTY", latest, ks, pd.Timestamp("2026-12-15 10:01"))
    assert tags[25_900.0] == " ◀ now 25,861.95"
    assert tags[f.NOW_D] == pytest.approx(-69.55)              # from YESTERDAY's close
    assert tags[f.OPEN_TAG] == " open 26,017.20" and f.OPEN_D not in tags   # no gap figure
    assert f._star_segs(25_900.0, 26_000.0, tags) == [
        ("25,900", None), (" ◀ now 25,861.95", None), (" (−69.55)", f.DN_TXT)]
    assert f._star_segs(26_000.0, 26_000.0, tags) == [("26,000", None),
                                                      (" ★ open 26,017.20", None)]
    assert f._title_layers(f._star_segs(26_000.0, 26_000.0, tags)) is None  # plain title
    assert f._star_tag(25_900.0, 25_900.0, tags) == (" ★ open 26,017.20"
                                                     " ◀ now 25,861.95 (−69.55)")
    assert f._star_tag(25_800.0, 26_000.0, tags) == ""
    assert f._title_layers([("25,800", None)]) is None         # plain: the Vega title
    hl = f._title_layers(f._star_segs(25_900.0, 26_000.0, tags)).to_dict()
    w, c = hl["layer"]
    assert w["mark"]["align"] == "right" and c["mark"]["align"] == "left"
    assert c["mark"]["fontSize"] > w["mark"]["fontSize"]          # the change a bit bigger
    assert c["encoding"]["x"]["value"] == {"expr": "width / 2 + datum.off + 5"}
    vals = hl["datasets"][next(iter(hl["datasets"]))]
    assert vals[0]["m"] == "25,900 ◀ now 25,861.95" and vals[0]["dl"] == "(−69.55)"


def test_stable_spec_data_hash_changes_with_the_values_not_the_spec():
    """Streamlit's browser swaps a dataset only when counts/bytes/column names change: a
    same-length new value ('(−26.15)' → '(−31.40)') must still change the column names, while
    the spec text stays the same (15 Dec 2026)."""
    import altair as alt
    import pyarrow as pa
    def spec(v):
        ch = alt.Chart(pd.DataFrame([dict(dl=v, off=30.5)])).mark_text().encode(text="dl:N")
        s = f.stable_spec(ch)
        cols = pa.ipc.open_stream(s.pop("datasets")["ds0"]).read_all().column_names
        return json.dumps(s, sort_keys=True), cols
    a, ca = spec("(−26.15)")
    b, cb = spec("(−31.40)")
    c, cc = spec("(−26.15)")
    assert a == b                                       # same spec text → hover survives
    assert ca != cb and ca == cc                        # names follow the values
    assert ca[:2] == ["dl", "off"]


def test_total_oi_text_is_the_last_tooltip_row_in_contracts():
    """User, 16 Dec 2026: the chart is the CHANGE in OI; the total goes in the tooltip, last,
    net first, then calls and puts. Dot = the sign: puts heavier bullish, calls bearish."""
    nd = pd.DataFrame(dict(K=[100.0] * 6, eod=[False, True, False, False, False, False],
                           c_oi=[44100.0, np.nan, 950.0, np.nan, 50000.0, 10500.0],
                           p_oi=[70700.0, np.nan, np.nan, np.nan, 20000.0, 10000.0]))
    t = f.total_oi_text(nd)
    assert t[0] == "net 🟢 −26.6k (puts heavier · bullish) · calls 44.1k · puts 70.7k"
    assert t[1] == "—"                                                      # a night link
    assert t[2] == "net +950 (calls only) · calls 950 · puts —"
    assert t[3] == "—"                                                      # no reading
    assert t[4] == "net 🔴 +30.0k (calls heavier · bearish) · calls 50.0k · puts 20.0k"
    assert t[5] == "net ⚪ +500 (calls heavier · mixed) · calls 10.5k · puts 10.0k"


# ── PCR based chart type (user, 16 Dec 2026) ─────────────────────────────────────────────
def _pcr_reads():
    """Two sessions, two strikes, 15-min blocks. Strike 100: yesterday 1,000 calls / 1,200
    puts (PCR 1.20); strike 200: puts only 40 contracts (under PCR_MIN_OI) on day 1."""
    rows = []
    for day, c100, p100, c_b, p_b in (("2026-12-14", [1100, 1000, 1000], [1300, 1500, 1400],
                                       1000, 1200),
                                      ("2026-12-15", [900, 950], [1500, 1520], 1050, 1470)):
        for i, (cv, pv) in enumerate(zip(c100, p100)):
            t = pd.Timestamp(f"{day} 09:{16 + i * 5:02d}")
            rows += [dict(t=t, K=100.0, side="CE", oi=float(cv), doi=float(cv - c_b)),
                     dict(t=t, K=100.0, side="PE", oi=float(pv), doi=float(pv - p_b)),
                     dict(t=t, K=200.0, side="CE", oi=500.0, doi=0.0),
                     dict(t=t, K=200.0, side="PE", oi=40.0 if day < "2026-12-15" else 600.0,
                          doi=0.0)]
    return pd.DataFrame(rows)


def _pcr_skeleton():
    """nd-shaped block rows: one 15-min block a session (09:15) per strike, a night link."""
    rows = []
    for K in (100.0, 200.0):
        rows += [dict(K=K, block=pd.Timestamp("2026-12-14 09:15"), t=pd.Timestamp("2026-12-14 09:30"),
                      t0=pd.Timestamp("2026-12-14 09:15"), eod=False, day="2026-12-14"),
                 dict(K=K, block=pd.NaT, t=pd.Timestamp("2026-12-14 09:30"),
                      t0=pd.Timestamp("2026-12-14 09:30"), eod=True, day="2026-12-15"),
                 dict(K=K, block=pd.Timestamp("2026-12-15 09:15"), t=pd.Timestamp("2026-12-14 09:45"),
                      t0=pd.Timestamp("2026-12-14 09:30"), eod=False, day="2026-12-15")]
    return pd.DataFrame(rows)


def test_pcr_frame_opens_at_yesterdays_official_pcr_and_links_the_night():
    fr, wk = f.pcr_frame(_pcr_skeleton(), _pcr_reads(), 15)
    a = fr[fr["K"] == 100.0].reset_index(drop=True)
    assert list(a["eod"]) == [False, True, False]               # night link between sessions
    assert a["y0"][0] == pytest.approx(1.2)                      # 1,200 / 1,000 yesterday
    assert a["level"][0] == pytest.approx(1400 / 1000)           # last reading of the block
    assert a["y0"][1] == pytest.approx(1.4)                      # last live …
    assert a["level"][1] == pytest.approx(1470 / 1050)           # … to the official base
    assert a["y0"][2] == pytest.approx(1.4) and a["level"][2] == pytest.approx(1520 / 950)
    w = wk[wk["K"] == 100.0].sort_values("block")
    assert w["n_hi"].iloc[0] == pytest.approx(1.5) and w["n_lo"].iloc[0] == pytest.approx(1300 / 1100)
    assert int(w["n_read"].iloc[0]) == 3
    # a side under PCR_MIN_OI: blank on day 1, drawn on day 2 (opens at its official 600/500)
    b = fr[fr["K"] == 200.0].reset_index(drop=True)
    assert np.isnan(b["level"][0]) and b["level"][2] == pytest.approx(1.2)
    # the ladder: sums over the strikes at readings that hold both (day 1: 200's puts count)
    z = fr[fr["K"] == f.PCR_ALL].reset_index(drop=True)
    assert z["level"][0] == pytest.approx((1400 + 40) / (1000 + 500))
    assert z["level"][2] == pytest.approx((1520 + 600) / (950 + 500))
    eff = f.pcr_effect(fr, 15)
    assert eff[(fr["K"] == 100.0) & fr["eod"]].iloc[0] == f.DRV_EOD
    assert eff[(fr["K"] == 100.0) & ~fr["eod"]].tolist() == [f.PCR_UP, f.PCR_UP]


def test_pcr_word_uses_the_total_oi_rule():
    assert f.pcr_word(1.31) == "🟢 1.31 (puts heavier · bullish)"
    assert f.pcr_word(0.70) == "🔴 0.70 (calls heavier · bearish)"
    assert f.pcr_word(1.10) == "⚪ 1.10 (puts heavier · mixed)"
    assert f.pcr_word(0.90) == "⚪ 0.90 (calls heavier · mixed)"
    assert f.pcr_word(np.nan) == "—"
    assert np.isnan(f.pcr_of([50.0], [1000.0])[0]) and f.pcr_of([500.0], [1000.0])[0] == 0.5


@pytest.mark.parametrize("style", ["Candles", "Line"])
def test_pcr_chart_type_draws_a_panel_a_strike_and_the_ladder(monkeypatch, style):
    monkeypatch.setattr(f, "_pick", lambda st, w, k, key, label, *a, **kw:
                        "PCR based" if label == "Chart type" else style)
    st = _Stub()
    nd = _pcr_skeleton()
    for c in ("level", "step", "dC", "dP", "lean", "bull", "moved"):
        nd[c] = 0.0
    nd["side"], nd["code"], nd["state"], nd["c_state"], nd["p_state"] = "", "", None, None, None
    nd["span"], nd["hm"] = "s", "h"
    win = dict(xs=None, x_axis=None, window="2 sessions", since="Fri 11 Dec close", ix=None,
               bounds=[])
    import altair as alt
    win["xs"] = alt.Scale(domain=[alt.DateTime(year=2026, month=12, date=14, hours=9),
                                  alt.DateTime(year=2026, month=12, date=14, hours=10)])
    win["x_axis"] = alt.Axis(format="%H:%M")
    f._driver_panels(st, nd, [100.0, 200.0], 100.0, 15, [], "15 min", set(), None, "", {},
                     _pcr_reads(), None, win=win)
    assert "PCR (put OI ÷ call OI)" in st.all and "calls − puts OI change" not in st.all
    assert len(st.specs) == 3                                 # All 2 strikes, 100, 200
    titles = [s_["title"]["text"] for s_ in st.specs]
    assert titles[0] == "All 2 strikes"
    catch = [ly for ly in st.specs[1]["layer"] if _is_catch(ly)]
    tips = [x.get("title") for x in catch[0]["encoding"]["tooltip"]]
    unit = "candle" if style == "Candles" else "block"
    # the OI chart's rows, in its order, PCR in place of 'calls − puts' (user, 16 Dec 2026)
    assert tips == [unit, "effect", f"total OI PCR ({unit} end)",
                    f"PCR ± today (till this {unit})",
                    "who? (can't tell unless ✓)", f"total OI ({unit} end)",
                    f"volume this {unit} (bar below)"]
    rows = st.specs[0]["datasets"][st.specs[0]["data"]["name"]]
    z = [r for r in rows if not r["eod"] and r["day"] == "2026-12-15"][0]
    # the ladder's day: calls 1,450 vs base 1,550; puts 2,120 vs base 2,070
    assert z["t_day"] == "net −150 · calls −100 (−6%) · puts +50 (+2%)"
    assert z["t_who"].startswith("sum of the strikes")
    night = [r for r in st.specs[1]["datasets"][st.specs[1]["data"]["name"]] if r["eod"]][0]
    assert night["t_calls"].endswith("overnight") and "official close" in night["t_pcr"]


def test_show_panel_template_matches_a_full_build():
    """Wall view speed (16 Dec 2026): panels after the first of a shape copy its spec and swap
    their data (and a ★ panel's title row) — the result must equal a full Altair build."""
    import altair as alt

    class St:
        def __init__(self):
            self.got = []

        def vega_lite_chart(self, spec, **kw):
            self.got.append(spec)

    inner = alt.layer(alt.Chart().mark_line().encode(x="t:Q", y="v:Q"),
                      alt.Chart().mark_point().encode(x="t:Q", y="v:Q", tooltip=["v:Q"]))

    def frame(k):
        return pd.DataFrame({"t": [1.0, 2.0, 3.0], "v": [k, k + 1.0, k - 2.0]})

    def make(sub, title, row=None):
        body = inner
        if row is not None:
            body = alt.layer(inner, alt.Chart(row).mark_text().encode(text="m:N"))
        return body.properties(data=sub, height=200, title=alt.TitleParams(title))

    st, cache = St(), {}
    for k in (10.0, 20.0, 30.0):
        sub = frame(k)
        f._show_panel(st, cache, "plain", lambda sub=sub, k=k: make(sub, f"{k:g}"), sub,
                      f"{k:g}", no_legend=True)
        want = f.stable_spec(make(sub, f"{k:g}"))
        f._drop_legends(want)
        assert st.got[-1] == want
    for k in (40.0, 50.0):                                   # title-row panels: own shape
        sub, row = frame(k), pd.DataFrame([{"m": f"★ {k:g}"}])
        hl = alt.Chart(row).mark_text()
        f._show_panel(st, cache, "hl", lambda sub=sub, row=row: make(sub, " ", row), sub,
                      " ", extra=f._layer_frames(hl))
        assert st.got[-1] == f.stable_spec(make(sub, " ", row))
    assert set(cache) == {"plain", "hl"}


def test_block_volume_sums_both_sides_and_never_invents_a_zero():
    """Volume strip under each panel (18 Dec 2026): calls + puts traded in the block; one
    side missing still counts the other, both missing or a night link = no bar."""
    nd = pd.DataFrame(dict(c_vol=[1200.0, np.nan, np.nan, 500.0],
                           p_vol=[3400.0, 800.0, np.nan, 700.0],
                           eod=[False, False, False, True]))
    c = f.add_block_volume(nd)
    assert c["v_tot"].iloc[0] == 4600.0 and c["v_tot"].iloc[1] == 800.0
    assert pd.isna(c["v_tot"].iloc[2]) and pd.isna(c["v_tot"].iloc[3])
    assert c["t_vol"].iloc[0] == "4.6k · calls 1.2k · puts 3.4k"
    assert c["t_vol"].iloc[1] == "800 · calls — · puts 800" and c["t_vol"].iloc[2] == "—"
    assert f.add_block_volume(pd.DataFrame(dict(eod=[False])))["t_vol"].iloc[0] == "—"


def test_fut_price_panels_carry_a_volume_strip_under_the_price(fut_env):
    """Futures volume (18 Dec 2026): bars in the bottom of the price panel, candles and
    line; the price keeps the top share of the plot."""
    for style in ("Candles", "Line"):
        st = _Stub()
        f._fut_chart(st, "NIFTY", _day("11:30"), 15, None, FD, style)
        px = json.dumps(st.specs[-1])
        assert "v_n" in px and "v_max" in px, style
        assert f"height * {f.DRV_PLOT_SHARE:g}" in px, style


def test_pick_a_cycle_reaches_past_the_pages_session(monkeypatch):
    """19 Dec 2026: with the Session box on 15 Dec, the 22 Dec cycle stopped at 15 Dec and
    read 'upcoming' though its own sessions (16-18 Dec) were logged."""
    days = [dt.date(2026, 12, d) for d in (14, 15, 16, 17, 18)]
    page = days[1]
    monkeypatch.setattr(f, "logged_days", lambda code: list(reversed(days)))
    monkeypatch.setattr(f, "logged_expiries", lambda code, d: [
        e for e in ("2026-12-15", "2026-12-22") if e >= d.isoformat()])
    monkeypatch.setattr(f, "trading_days", lambda *a, **k: None)
    log_reads, drawn = [], {}

    def frame_(code, d, expiry, today_df, day):
        log_reads.append((d, today_df is None))
        return f.frame(_session(5))
    monkeypatch.setattr(f, "_opt_day_frame", frame_)
    monkeypatch.setattr(f, "_driver_window", lambda *a, **k: drawn.update(k))
    st = _Stub()
    latest = {"e": "2026-12-22", "t": "2026-12-15T15:29:00"}
    f._driver_cycle(st, "NIFTY", latest, f.frame(_session(5)), [26000.0, 26050.0], 26000.0, 5,
                    None, "", {})
    assert drawn["expiry"] == "2026-12-22" and drawn["sess"] == days[2:]
    assert log_reads == [(days[-1], True)]                    # never the page's own readings
    assert "run to **Fri 18 Dec**" in st.all and "Upcoming" not in st.all
    # futures: same reach, every session from the log
    rows = lambda d: [{"t": f"{d}T09:16:00", "F": {"2026-12-29": [1, 1, 100, 5, 1]}}]  # noqa: E731
    seen = []
    monkeypatch.setattr(f, "_fut_day_rows",
                        lambda code, d, own, day: seen.append(own is None) or rows(d))
    monkeypatch.setattr(f, "_fut_window_chart", lambda *a, **k: drawn.update(fut=k["sess"]))
    f._fut_cycle(_Stub(), "NIFTY", page, rows(page), 5, None, "Line")
    assert [d for d, _ in drawn["fut"]] == days and all(seen)


def test_a_rewound_page_day_never_enters_the_finished_session_cache(monkeypatch):
    f._OPT_STATE_CACHE.clear()
    d = dt.date(2026, 11, 6)
    df = f.frame(_session(5))
    ks = sorted(df["K"].unique())[:2]
    f.strike_window("NIFTY", d, EXP.isoformat(), ks, 5, [d], df)
    assert not f._OPT_STATE_CACHE
    monkeypatch.setattr(f, "_opt_day_frame", lambda *a: df)
    f.strike_window("NIFTY", d, EXP.isoformat(), ks, 5, [d], None)
    assert len(f._OPT_STATE_CACHE) == 1
    f._OPT_STATE_CACHE.clear()
