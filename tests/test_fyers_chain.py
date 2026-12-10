"""Fyers option chain as Index F&O's live feed (eqbtst/fyers_chain.py) + the feed split
(board on NSE). Offline: no Fyers, no NSE."""
from __future__ import annotations

import datetime as dt

import pytest

from eqbtst import config, live
from eqbtst import fyers_chain as fc
from eqbtst import index_fno as f

EXP = dt.date(2026, 12, 15)
EXP2 = dt.date(2026, 12, 22)
DAY = dt.date(2026, 12, 10)
LOT = 65


def fy_payload(spot=25030.0, lo=24000, hi=26000, step=50, lot=LOT, oi_lots=1000,
               prev_lots=900, vol_lots=5000, bad=(), expiries=(EXP, EXP2), s="ok", off=7):
    chain = [{"strike_price": -1, "option_type": "", "ltp": spot, "symbol": "NSE:NIFTY50-INDEX"}]
    for K in range(lo, hi + 1, step):
        for side in ("CE", "PE"):
            intr = max(spot - K, 0) if side == "CE" else max(K - spot, 0)
            oi = oi_lots * lot + (off if (side, K) in bad else 0)
            chain.append({"strike_price": K, "option_type": side, "ltp": intr + 50.0,
                          "ltpch": 1.5, "oi": oi, "prev_oi": prev_lots * lot,
                          "oich": oi - prev_lots * lot, "volume": vol_lots * lot,
                          "bid": intr + 49.5, "ask": intr + 50.5})
    return {"s": s, "code": 200, "data": {
        "callOi": 123 * lot, "putOi": 456 * lot, "optionsChain": chain,
        "expiryData": [{"date": e.strftime("%d-%m-%Y"), "expiry": str(1_000 + i)}
                       for i, e in enumerate(expiries)]}}


@pytest.fixture
def fy(monkeypatch):
    """Fyers on, answers queued; records the params of every call."""
    calls, answers = [], []
    monkeypatch.setattr(config, "FNO_FEED", "fyers")
    monkeypatch.setattr(fc, "_EXP", {})
    monkeypatch.setattr(fc, "_FAIL", {"n": 0, "until": 0.0, "why": None})
    monkeypatch.setattr(fc, "_KFAIL", {})
    monkeypatch.setattr(fc, "_LAST", {})
    monkeypatch.setattr(fc, "_now", lambda: dt.datetime(2026, 12, 10, 10, 0, 5))

    def get(url, params, timeout, kind):
        calls.append(dict(params, kind=kind))
        a = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(live, "_fyers_get", get)
    return calls, answers


def test_parse_converts_shares_to_contracts_in_nse_field_order(fy):
    calls, answers = fy
    answers.append(fy_payload())
    ch = fc.fetch("NIFTY", EXP)
    assert ch["src"] == "fyers" and ch["lot"] == LOT and ch["spot"] == 25030.0
    ltp, chg, oi, doi, vol, iv, bid, ask = ch["ce"][25000.0]
    assert (oi, doi, vol) == (1000, 100, 5000)            # contracts, like NSE's chain
    assert chg == 1.5 and bid == 79.5 and ask == 80.5 and iv is None
    assert ch["tot"] == [123, sum(v[4] for v in ch["ce"].values()), 456,
                         sum(v[4] for v in ch["pe"].values())]
    assert len(calls) == 1 and calls[0]["timestamp"] == "" and calls[0]["kind"] == "chain"
    row = f.compact(ch)                                   # loggable exactly like an NSE read
    assert row["u"] == 25030.0 and row["a"] == 25050.0 or row["a"] == 25000.0


def test_lot_is_gcd_of_previous_close_oi():
    chain = [{"prev_oi": 65 * n, "oi": 65 * n + 1} for n in (3, 10, 17, 40, 81, 200)]
    assert fc.lot_from(chain) == 65
    assert fc.lot_from([{"prev_oi": 0, "oi": 30 * n} for n in (3, 7, 11, 20, 29)]) == 30
    assert fc.lot_from([{"prev_oi": 1, "oi": 1}] * 3) is None


def test_pre_open_rounded_oi_is_refused_and_backs_off(fy):
    calls, answers = fy
    bad = {(sd, K) for K in range(24000, 25500, 50) for sd in ("CE", "PE")}  # ~73% 27 off
    answers.append(fy_payload(bad=bad, off=27))
    with pytest.raises(fc.FyersChainError, match="whole lots"):
        fc.fetch("NIFTY", EXP)
    # only THIS chain backs off; the broker and the other indices keep Fyers
    assert fc._FAIL["n"] == 0
    assert fc.blocked("NIFTY", EXP) and not fc.blocked("BANKNIFTY", EXP)


def test_fyers_rounding_to_20_shares_is_snapped_exactly(fy):
    """10 Dec 2026: NSE 5,826,795 shown by Fyers as 5,826,800; 3,181,165 as 3,181,160."""
    calls, answers = fy
    bad = {("PE", K) for K in range(24000, 26001, 50)}    # every put off by 5 shares
    answers.append(fy_payload(bad=bad, off=5))
    ch = fc.fetch("NIFTY", EXP)
    assert ch["pe"][25000.0][2] == 1000 and ch["pe"][25000.0][3] == 100  # exact contracts


def test_far_expiry_uses_fyers_epoch_from_the_list(fy):
    calls, answers = fy
    answers.append(fy_payload())
    fc.fetch("NIFTY", EXP2)                               # not the nearest: 2 calls first time
    assert [c["timestamp"] for c in calls] == ["", "1001"]
    fc.fetch("NIFTY", EXP2)                               # list cached for the day
    assert [c["timestamp"] for c in calls] == ["", "1001", "1001"]


def test_expiry_fyers_does_not_list_is_not_a_failure(fy):
    calls, answers = fy
    answers.append(fy_payload())
    with pytest.raises(fc.FyersChainError, match="not in Fyers"):
        fc.fetch("NIFTY", dt.date(2027, 3, 30))
    assert fc._FAIL["n"] == 0


def test_why_not_gates(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(config, "FNO_FEED", "fyers")
    monkeypatch.setattr(fc, "_FAIL", {"n": 0, "until": 0.0, "why": None})
    good = {"usable": True, "describe": "", "left_s": 9e4}
    monkeypatch.setattr(live, "fyers_token_status", lambda: good)
    monkeypatch.setattr(live, "data_quota_exhausted", lambda: None)
    monkeypatch.setattr(live, "_calls_today", lambda: 10)
    t = dt.datetime(2026, 12, 10, 10, 0)
    assert fc.why_not(t) is None
    assert "outside" in fc.why_not(dt.datetime(2026, 12, 10, 9, 15, 30))
    assert "outside" in fc.why_not(dt.datetime(2026, 12, 10, 15, 40))   # NSE's corrected close
    assert "outside" in fc.why_not(dt.datetime(2026, 12, 12, 10, 0))    # Saturday
    monkeypatch.setattr(live, "_calls_today", lambda: config.FNO_FYERS_BUDGET)
    assert "budget" in fc.why_not(t)
    monkeypatch.setattr(live, "_calls_today", lambda: 10)
    monkeypatch.setattr(live, "fyers_token_status", lambda: dict(good, usable=False))
    assert "token" in fc.why_not(t)
    monkeypatch.setattr(config, "FNO_FEED", "nse")
    assert "switched off" in fc.why_not(t)


def test_fast_every_slows_when_budget_would_not_last(monkeypatch):
    monkeypatch.setattr(config, "FNO_FYERS_BUDGET", 4500)
    monkeypatch.setattr(live, "_calls_today", lambda: 0)
    assert fc.fast_every(dt.datetime(2026, 12, 10, 9, 15)) == 30.0     # ~3,600 for the day
    monkeypatch.setattr(live, "_calls_today", lambda: 3000)
    assert fc.fast_every(dt.datetime(2026, 12, 10, 10, 0)) == 60.0


class _Nse:
    def __init__(self, page):
        self.page, self.calls = page, 0

    def get(self, path):
        self.calls += 1
        return self.page


@pytest.fixture
def fno(tmp_path, monkeypatch, fy):
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    monkeypatch.setattr(f, "_S", {})
    monkeypatch.setattr(f, "_READ", {})
    monkeypatch.setattr(f, "_now", lambda: dt.datetime(2026, 12, 10, 10, 0, 5))
    monkeypatch.setattr(f, "_day_open_writer", lambda code, now: None)
    monkeypatch.setattr(fc, "why_not", lambda now=None: None)
    return fy


def test_poll_chain_logs_fyers_rows_tagged_once_market_is_live(fno, monkeypatch):
    calls, answers = fno
    answers.append(fy_payload())
    f._st("NIFTY")["fut"] = {"t": "2026-12-10T10:00:00"}     # NSE futures: trading today
    assert f.poll_chain("NIFTY", EXP)
    rows = f.chain_log("NIFTY", DAY, EXP.isoformat())
    assert len(rows) == 1 and rows[0]["fs"] == "fyers" and "src" not in rows[0]
    assert rows[0]["t"] == "2026-12-10T10:00:05"
    assert fc.status()["by_code"]["NIFTY"]["src"] == "fyers"


def test_holiday_frozen_fyers_chain_is_not_logged(fno, monkeypatch):
    calls, answers = fno
    answers.append(fy_payload())
    f._st("NIFTY")["fut"] = {"t": "2026-12-09T15:30:00"}     # NSE still on yesterday
    for _ in range(3):
        f.poll_chain("NIFTY", EXP)
    assert f.chain_log("NIFTY", DAY, EXP.isoformat()) == []
    # numbers move (NSE itself down, market open): logged from then on
    answers.clear()
    answers.append(fy_payload(oi_lots=1010))
    f.poll_chain("NIFTY", EXP)
    assert len(f.chain_log("NIFTY", DAY, EXP.isoformat())) == 1


def test_fyers_failure_falls_back_to_nse_in_the_same_poll(fno, monkeypatch):
    calls, answers = fno
    answers.append({"s": "error", "message": "Please provide valid token"})
    try:
        from tests.test_index_fno import payload
    except ImportError:                                   # rootdir-relative import mode
        from test_index_fno import payload
    nse = _Nse(payload(ts="10-Dec-2026 10:00:00", exp="15-Dec-2026"))
    monkeypatch.setattr(f, "_client", lambda: nse)
    assert f.poll_chain("NIFTY", EXP)
    assert nse.calls == 1
    rows = f.chain_log("NIFTY", DAY, EXP.isoformat())
    assert len(rows) == 1 and "fs" not in rows[0]
    st = fc.status()["by_code"]["NIFTY"]
    assert st["src"] == "nse" and "valid token" in st["why"]


def test_cycle_polls_nearest_every_30s_while_fyers_serves(fno, monkeypatch):
    calls = []
    monkeypatch.setattr(fc, "fast_every", lambda now=None, **k: 30.0)
    monkeypatch.setattr(f, "poll_expiries", lambda code, client=None: f._st(code).update(
        expiries=[EXP, EXP2], exp_at=9e12, exp_day=DAY) or f._st(code)["expiries"])
    monkeypatch.setattr(f, "poll_chain", lambda code, e, client=None: calls.append((code, e)))
    monkeypatch.setattr(f, "poll_fut", lambda code, client=None: f._st(code).update(fut_at=9e12))
    import time as _t
    f._cycle()
    for s in f._S.values():                       # both read 40 s ago: nearest due at 30 s
        for e in (EXP, EXP2):
            s["chain_at"][e.isoformat()] = _t.time() - 40
    calls.clear()
    f._cycle()
    assert ("NIFTY", EXP) in calls and ("NIFTY", EXP2) not in calls


def test_board_on_nse_refuses_fyers_but_index_chain_passes(monkeypatch):
    monkeypatch.setattr(config, "BOARD_FEED", "nse")
    sent = []
    monkeypatch.setattr(live.requests, "get", lambda *a, **k: sent.append(a) or (_ for _ in ()
                        ).throw(RuntimeError("network")))
    with pytest.raises(live.FyersCapped):
        live._fyers_get(config.FYERS_QUOTES_URL, {}, 5, "quotes")
    with pytest.raises(live.FyersCapped):
        live._fyers_get(config.FYERS_HISTORY_URL, {}, 5, "history")
    assert sent == [] and live._calls_today() == 0         # unsent, uncounted
    assert live.token_status()["usable"]                  # board needs no token
    assert "NSE" in live.fyers_paused()
    with pytest.raises(RuntimeError, match="network"):    # the F&O chain still goes out
        live._fyers_get(fc.OC_URL, {}, 5, "chain")
    assert len(sent) == 1


def test_token_reader_decodes_expiry(tmp_path, monkeypatch):
    import base64
    import json
    import time as _t
    body = base64.urlsafe_b64encode(json.dumps({"exp": _t.time() + 7200, "iat": _t.time()})
                                    .encode()).decode().rstrip("=")
    p = tmp_path / "access_token.txt"
    p.write_text(f"h.{body}.sig")
    monkeypatch.setattr(config, "FYERS_TOKEN_FILE", p)
    t = live.fyers_token_status()
    assert t["usable"] and "left" in t["describe"]
    assert live._auth_header() == f"{config.FYERS_APP_ID}:h.{body}.sig"
    p.write_text("garbage")
    assert not live.fyers_token_status()["usable"]


def test_nse_built_15m_bars_are_kept_for_tomorrow(monkeypatch, tmp_path):
    import pandas as pd
    from eqbtst import nse_fallback as nf
    monkeypatch.setattr(nf, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(live, "_NSE_KEPT", {})
    bars = pd.DataFrame({"ts": pd.date_range(f"{dt.date.today()} 09:15", periods=3, freq="15min"),
                         "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 0.0})
    live._keep_nse_15m("ABC", bars)
    assert len(nf.cache_get("ABC")) == 3
    # broker bars for the session are never overwritten
    monkeypatch.setattr(live, "_NSE_KEPT", {})
    nf.cache_put("XYZ", bars.assign(volume=10.0))
    live._keep_nse_15m("XYZ", bars.assign(close=9.0))
    assert (nf.cache_get("XYZ")["close"] == 1.5).all()


def test_lot_from_volume_when_fyers_rounds_big_oi():
    """10 Dec 2026 09:12, Nifty: 33 of 201 OI values rounded off 65 (5,826,800), volume all
    whole lots -> lot 65 (the OI GCD said 5)."""
    chain = [{"prev_oi": 65 * n + (20 if n % 6 == 0 else 0), "oi": 65 * n,
              "volume": 65 * (n * 7 + 3)} for n in range(1, 60)]
    assert fc.lot_from(chain, known=65) == 65


def test_frozen_fyers_numbers_hand_the_chain_to_nse(fno, monkeypatch):
    import time as _t
    monkeypatch.setattr(f, "in_session", lambda now: True)
    monkeypatch.setattr(f, "_reset_client", lambda why: None)
    s = f._st("NIFTY")
    s["nearest"] = EXP.isoformat()
    s["chain"][EXP.isoformat()] = {"fs": "fyers", "f": "2026-12-10T10:00:05"}
    s["changed_at"][EXP.isoformat()] = _t.time() - 400          # same numbers for 400 s
    s["chain_at"][EXP.isoformat()] = _t.time() - 25             # though polled every 30 s
    f._HEAL["at"] = 0.0
    f._maybe_heal()
    assert "frozen" in (fc.blocked("NIFTY", EXP) or "") and fc._FAIL["n"] == 0


def test_few_coarse_rounded_big_figures_do_not_cost_the_chain(fy):
    """Nifty 29-Dec monthly, 10 Dec 2026: 2% of figures 30-35 shares off -> nearest lot."""
    calls, answers = fy
    answers.append(fy_payload(bad={("PE", 24000), ("CE", 24000)}, off=30))
    ch = fc.fetch("NIFTY", EXP)
    assert ch["pe"][24000.0][2] == 1000                 # 65,030 shares -> 1,000 contracts


def test_usage_meter_numbers(monkeypatch):
    monkeypatch.setattr(live, "budget_status", lambda: {"ours": 1200, "cap": 5000, "capped": False,
                                                        "cap_at": None, "by_kind": {"chain": 1200}})
    monkeypatch.setattr(live, "_calls_today", lambda: 1200)
    monkeypatch.setattr(live, "fyers_token_status",
                        lambda: {"usable": True, "describe": "ok", "left_s": 9e4})
    u = fc.usage(dt.datetime(2026, 12, 10, 12, 0))
    assert (u["used"], u["left"], u["budget_left"]) == (1200, 3800, 3300)
    assert 1200 < u["projected"] < 5000 and u["every"] == 30.0
    monkeypatch.setattr(live, "budget_status", lambda: {"ours": 4990, "cap": 5000, "capped": True,
                                                        "cap_at": "14:02", "by_kind": {}})
    assert fc.usage(dt.datetime(2026, 12, 10, 14, 5))["left"] == 0
