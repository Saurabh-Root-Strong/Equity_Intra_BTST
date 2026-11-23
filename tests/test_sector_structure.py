"""Sector-based selection (eqbtst/sector_structure.py): the synthetic sector index, the
top-N pick (never padded, breadth-gated) and the name gate (LONG only from UP sectors)."""
import numpy as np
import pandas as pd
import pytest

from eqbtst import sector_structure as ss


def _bars(closes, start="2026-01-01", freq="B", spread=0.004):
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    hi = np.maximum(o, c) * (1 + spread)
    lo = np.minimum(o, c) * (1 - spread)
    ts = pd.date_range(start, periods=len(c), freq=freq)
    return pd.DataFrame({"ts": ts, "open": o, "high": hi, "low": lo, "close": c})


# ── composite_index ──────────────────────────────────────────────────────────────────
def test_index_is_equal_weight_mean_of_ratios():
    a = _bars(100 * 1.01 ** np.arange(30))          # +1% per bar
    b = _bars(np.full(30, 50.0))                     # flat, different price level
    idx = ss.composite_index({"A": a, "B": b})
    r = idx["close"].pct_change().dropna()
    assert np.allclose(r, 0.005, atol=1e-9)          # mean of +1% and 0%, price level irrelevant


def test_index_bars_are_valid_ohlc():
    rng = np.random.default_rng(0)
    fr = {f"S{i}": _bars(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80)))) for i in range(6)}
    idx = ss.composite_index(fr)
    assert (idx["high"] >= idx[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (idx["low"] <= idx[["open", "close"]].min(axis=1) + 1e-9).all()


def test_one_bad_print_cannot_move_the_sector():
    good = [_bars(np.full(30, 100.0)) for _ in range(3)]
    bad = np.full(30, 100.0)
    bad[15] = 1000.0                                  # 10x print
    idx = ss.composite_index({"a": good[0], "b": good[1], "c": good[2], "x": _bars(bad)})
    # clipped to +25% for the one member -> at most +6.25% on the sector bar
    assert idx["close"].pct_change().abs().max() <= 0.0626


def test_sparse_bar_is_dropped_and_its_move_folds_forward():
    a = _bars([100, 101, 102, 103, 104])
    b = _bars([100, 100, 100, 100, 110])
    c = _bars([100, 100, 100, 100, 100])
    # bar 3 printed by only one of three names -> dropped; B's +10% still lands on bar 4
    b2 = b.drop(index=3)
    c2 = c.drop(index=3)
    idx = ss.composite_index({"a": a, "b": b2, "c": c2})
    assert pd.Timestamp(a["ts"][3]) not in set(idx["ts"])
    # chained total equals the product of kept-bar mean ratios; B's jump is not lost
    assert idx["close"].iloc[-1] > idx["close"].iloc[-2] * 1.03


def test_empty_index():
    assert ss.composite_index({}).empty


# ── sector_read on the POSITIONAL pair (1D trigger / 1W confirm): archive frames only ──
def _trend(n, drift, seed, level=100.0):
    rng = np.random.default_rng(seed)
    return level * np.exp(np.cumsum(drift + rng.normal(0, 0.002, n)))


def _range(n, seed, level=100.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return level * (1 + 0.03 * np.sin(t / 3.0) + rng.normal(0, 0.002, n))


@pytest.fixture
def universe():
    n = 220
    end = pd.Timestamp.today().normalize() - pd.offsets.BDay(10)   # all weeks complete
    start = (end - pd.offsets.BDay(n - 1)).strftime("%Y-%m-%d")
    spec = {  # sector -> list of (symbol, closes)
        "Metals": [(f"M{i}", _trend(n, 0.006, i)) for i in range(5)],
        "Autos": [(f"A{i}", _trend(n, 0.003, 10 + i)) for i in range(5)],
        "IT": [(f"I{i}", _trend(n, -0.006, 20 + i)) for i in range(5)],
        "FMCG": [(f"F{i}", _range(n, 30 + i)) for i in range(5)],
        "Tiny": [("T0", _trend(n, 0.01, 40)), ("T1", _trend(n, 0.01, 41))],   # thin
    }
    daily, rows, sides = {}, [], []
    for sec, names in spec.items():
        for s, c in names:
            daily[s] = _bars(c, start=start)
            rows.append({"symbol": s, "sector": sec, "day%": 0.0, "ltp": float(c[-1])})
    board = pd.DataFrame(rows)
    side = {"Metals": "LONG", "Autos": "LONG", "IT": "SHORT", "FMCG": "—", "Tiny": "LONG"}
    setup = board.assign(side=board["sector"].map(side))
    return board, setup, daily


def test_picks_up_and_down_sectors_never_padded(universe):
    board, setup, daily = universe
    r = ss.sector_read(board, setup, "1W", "1D", daily_src=daily, top_n=4, pad=False)
    assert r["ok"], r.get("error")
    assert "Metals" in r["up"] and "Autos" in r["up"]
    assert r["up"].index("Metals") < r["up"].index("Autos")       # stronger RS ranks first
    assert r["down"] == ["IT"]
    assert "FMCG" not in r["up"] + r["down"]                        # sideways: no side
    assert "Tiny" not in r["up"]                                    # thin: not ranked
    assert len(r["up"]) == 2                                        # NOT padded to 4
    t = r["table"].set_index("sector")
    assert t.loc["Tiny", "setup"] == "thin"
    assert set(r["up"]).isdisjoint(r["down"])


def test_default_pads_to_top_n_with_tagged_relative_fills(universe):
    board, setup, daily = universe
    r = ss.sector_read(board, setup, "1W", "1D", daily_src=daily, top_n=4)
    assert r["ok"], r.get("error")
    assert r["up_confirmed"] == ["Metals", "Autos"] and r["down_confirmed"] == ["IT"]
    # only 4 ranked sectors exist: the sideways one fills an up slot, nothing is invented
    assert r["up"] == ["Metals", "Autos", "FMCG"] and r["down"] == ["IT"]
    assert r["rel"] == ["FMCG"] and "Tiny" not in r["up"] + r["down"]
    t = r["table"].set_index("sector")
    assert t.loc["FMCG", "pick"] == "↑3 rel" and t.loc["FMCG", "tier"] == "relative"
    assert t.loc["Metals", "tier"] == "✓ trend" and "RELATIVE" in t.loc["FMCG", "why"]
    g = ss.gate(setup, r)
    assert set(g.loc[g["sector"] == "FMCG", "sec pick"]) == {"↑3 FMCG (rel)"}


def test_down_fill_takes_laggards_never_a_long_sector_first():
    # 9 sectors, all trending UP at different speeds + one SHORT: ↓ fills = the weakest
    # non-LONG sectors before any LONG one, and never overlap the up list.
    n = 220
    end = pd.Timestamp.today().normalize() - pd.offsets.BDay(10)
    start = (end - pd.offsets.BDay(n - 1)).strftime("%Y-%m-%d")
    daily, rows, side = {}, [], {}
    drifts = {f"S{k}": 0.001 * k for k in range(1, 8)}
    drifts["Flat"] = 0.0
    drifts["Fall"] = -0.005
    for k, (sec, d) in enumerate(drifts.items()):
        for i in range(5):
            s = f"{sec}_{i}"
            c = _range(n, 100 * k + i) if d == 0 else _trend(n, d, 100 * k + i)
            daily[s] = _bars(c, start=start)
            rows.append({"symbol": s, "sector": sec, "day%": 0.0, "ltp": float(c[-1])})
            side[s] = "LONG" if d > 0 else "SHORT" if d < 0 else "—"
    board = pd.DataFrame(rows)
    setup = board.assign(side=board["symbol"].map(side))
    r = ss.sector_read(board, setup, "1W", "1D", daily_src=daily, top_n=4)
    assert r["ok"], r.get("error")
    assert len(r["up"]) == 4 and len(r["down"]) == 4
    assert set(r["up"]).isdisjoint(r["down"])
    assert r["down"][0] == "Fall"
    assert "Flat" in r["down"]


def test_breadth_must_agree(universe):
    board, setup, daily = universe
    setup = setup.copy()
    setup.loc[setup["sector"] == "Metals", "side"] = "SHORT"        # names disagree with index
    r = ss.sector_read(board, setup, "1W", "1D", daily_src=daily, pad=False)
    assert "Metals" not in r["up"]
    assert "not broad" in r["table"].set_index("sector").loc["Metals", "why"]


def test_unknown_and_excluded_sectors_are_not_sectors(universe):
    board, setup, daily = universe
    b2 = pd.concat([board, pd.DataFrame([{"symbol": "Z", "sector": "_Z", "day%": 0, "ltp": 1},
                                         {"symbol": "E", "sector": "ETF", "day%": 0, "ltp": 1}])])
    r = ss.sector_read(b2, setup, "1W", "1D", daily_src=daily)
    assert not {"_Z", "ETF"} & set(r["table"]["sector"])


def test_no_intraday_bars_is_a_stated_error_not_an_empty_pick():
    board = pd.DataFrame({"symbol": ["A"], "sector": ["X"], "day%": [0.0], "ltp": [1.0]})
    r = ss.sector_read(board, None, "4h", "1h", intraday_src={}, session=None)
    assert not r["ok"] and "intraday" in r["error"]


# ── gate ─────────────────────────────────────────────────────────────────────────────
def test_gate_long_only_from_up_short_only_from_down():
    read = {"ok": True, "up": ["Metals"], "down": ["IT"],
            "stock": pd.DataFrame({"symbol": ["a", "c"], "vs sec%": [1.5, -2.0]})}
    df = pd.DataFrame({
        "symbol": ["a", "b", "c", "d", "e", "f", "g"],
        "sector": ["Metals", "Metals", "IT", "IT", "Metals", "IT", "FMCG"],
        "side":   ["LONG", "SHORT", "SHORT", "LONG", "—", "—", "LONG"],
    }, index=[10, 11, 12, 13, 14, 15, 16])
    out = ss.gate(df, read)
    assert list(out["symbol"]) == ["a", "c", "e", "f"]
    assert list(out.index) == [10, 12, 14, 15]                     # caller's index preserved
    assert out.set_index("symbol").loc["a", "sec pick"] == "↑1 Metals"
    assert out.set_index("symbol").loc["c", "sec pick"] == "↓1 IT"
    assert out.set_index("symbol").loc["a", "vs sec%"] == 1.5


def test_gate_with_failed_read_returns_nothing_not_everything():
    df = pd.DataFrame({"symbol": ["a"], "sector": ["X"], "side": ["LONG"]})
    assert ss.gate(df, {"ok": False}).empty


def test_day_pct_is_not_double_counted_on_a_current_archive(universe):
    """Weekend / after the nightly sync the archive already holds the session day% describes.
    The read must use ltp vs the archive's last close (0 here), so day% cannot move it."""
    board, setup, daily = universe
    a = ss.sector_read(board, setup, "1W", "1D", daily_src=daily)
    b = ss.sector_read(board.assign(**{"day%": 5.0}), setup, "1W", "1D", daily_src=daily)
    cols = ["sector", "rs_htf", "rs_ltf", "loc", "score"]
    pd.testing.assert_frame_equal(a["table"][cols], b["table"][cols])
    pd.testing.assert_frame_equal(a["stock"], b["stock"])


def test_live_gap_vs_archive_moves_the_spot(universe):
    board, setup, daily = universe
    up = board.copy()
    up.loc[up["sector"] == "FMCG", "ltp"] *= 1.10        # FMCG names 10% above the archive close
    a = ss.sector_read(board, setup, "1W", "1D", daily_src=daily)["table"].set_index("sector")
    b = ss.sector_read(up, setup, "1W", "1D", daily_src=daily)["table"].set_index("sector")
    assert b.loc["FMCG", "rs_htf"] > a.loc["FMCG", "rs_htf"] + 5


def test_picks_carry_a_caution_when_evidence_argues_against(universe):
    board, setup, daily = universe
    t = ss.sector_read(board, setup, "1W", "1D", daily_src=daily)["table"].set_index("sector")
    assert "caution" in t.columns
    for sec in ("Metals", "IT"):
        tag = t.loc[sec, "setup"]
        if tag == "EXTENDED (aligned)" or tag in ss.mtf.SHORT_ANTI_PREDICTIVE:
            assert t.loc[sec, "caution"]


def test_today_only_intraday_is_a_stated_error():
    """NSE fallback = one session of 15m bars -> every coarse frame 'warming'. Must be an
    explicit error, never an empty 'no sector qualifies'."""
    one_day = _bars(np.linspace(100, 101, 25), start="2026-11-20 09:15", freq="15min")
    src = {f"S{i}": one_day for i in range(6)}
    board = pd.DataFrame({"symbol": list(src), "sector": ["X"] * 6, "day%": 0.0, "ltp": 101.0})
    r = ss.sector_read(board, None, "4h", "1h", intraday_src=src,
                       session=pd.Timestamp("2026-11-20").date())
    assert not r["ok"] and "session deep" in r["error"]


def test_per_second_throttle_is_not_the_daily_cap(monkeypatch):
    from eqbtst import live
    msg = ("You've reached the Standard plan limit of 5 requests/second. Upgrade to Prime "
           "for higher API limits.")
    assert live._note_quota({"code": -360, "message": msg}) is False
    assert live.data_quota_exhausted() is None and not live._quota_skip()
    # the real daily cap is still recognised
    assert live._note_quota({"code": -360,
                             "message": "limit of 5,000 requests/day reached"}) is True


def test_fyers_get_backs_off_and_retries_a_throttle(monkeypatch):
    from eqbtst import live
    replies = iter([{"s": "error", "code": -360, "message": "limit of 5 requests/second"},
                    {"s": "ok", "candles": [[1, 1, 1, 1, 1, 1]]}])

    class _R:
        def __init__(self, j): self._j = j
        def json(self): return self._j
    monkeypatch.setattr(live.requests, "get", lambda *a, **k: _R(next(replies)))
    monkeypatch.setattr(live, "_auth_header", lambda: "x")
    monkeypatch.setattr(live, "_THROTTLE_BACKOFF", (0.0, 0.0))
    j = live._fyers_get("u", {}, 1, "history")
    assert j["s"] == "ok"
    assert live.data_quota_exhausted() is None


def test_intraday_horizon_end_to_end_without_volume_column():
    """BTST pair (1h/4h) from 15m member frames that carry OHLC only (the in-memory scan bars
    used to): index build, resample, and per-stock `vs sec%` must all work."""
    rng = np.random.default_rng(5)
    ts = pd.bdate_range("2026-09-01", periods=40)
    grid = pd.DatetimeIndex([d + pd.Timedelta(minutes=555 + 15 * k) for d in ts for k in range(25)])

    def mk(drift, seed):
        r = np.random.default_rng(seed)
        c = 100 * np.exp(np.cumsum(drift + r.normal(0, 0.001, len(grid))))
        o = np.r_[c[0], c[:-1]]
        return pd.DataFrame({"ts": grid, "open": o, "high": np.maximum(o, c) * 1.001,
                             "low": np.minimum(o, c) * 0.999, "close": c})
    src, rows = {}, []
    for sec, drift, base in (("Up", 0.0004, 0), ("Dn", -0.0004, 10), ("Flat", 0.0, 20)):
        for i in range(5):
            s = f"{sec}{i}"
            src[s] = mk(drift, base + i)
            rows.append({"symbol": s, "sector": sec, "day%": 0.0,
                         "ltp": float(src[s]["close"].iloc[-1])})
    board = pd.DataFrame(rows)
    side = {"Up": "LONG", "Dn": "SHORT", "Flat": "—"}
    setup = board.assign(side=board["sector"].map(side))
    r = ss.sector_read(board, setup, "4h", "1h", intraday_src=src, session=grid[-1].date())
    assert r["ok"], r.get("error")
    assert r["up_confirmed"] == ["Up"] and r["down_confirmed"] == ["Dn"]
    assert r["stock"]["vs sec%"].notna().all()


# ── 🧲 S/R LENS: sectors chosen by the stock S/R rules (live.add_setup on the sector index) ──
def test_sr_lens_picks_only_sectors_at_an_agreeing_level(universe):
    board, setup, daily = universe
    r = ss.sector_read(board, setup, "1W", "1D", daily_src=daily, intraday_src={}, sr=True)
    assert r["ok"], r.get("error")
    assert r["lens"] == "sr"
    t = r["table"].set_index("sector")
    near = ss.config.SR_CONF_NEAR_ATR
    for s in r["up_confirmed"]:
        assert t.loc[s, "sr_side"] == "SUP" and t.loc[s, "conf_gap"] <= near
    for s in r["down_confirmed"]:
        assert t.loc[s, "sr_side"] == "RES" and t.loc[s, "conf_gap"] <= near
    for s in r["rel"]:                                   # fills: near, never far
        g = t.loc[s, "sup_gap"] if s in r["up"] else t.loc[s, "res_gap"]
        assert g <= ss.SR_FILL_MAX_ATR
    assert set(r["up"]).isdisjoint(r["down"]) and "Tiny" not in r["up"] + r["down"]
    # the sector went through the STOCK path: same setup tag as the sector's own read
    rk = r["table"][r["table"]["setup"] != "thin"]
    assert (rk["setup"] == rk["_sr_tag_check"]).all()


def test_sr_lens_gate_is_membership_only():
    read = {"ok": True, "lens": "sr", "up": ["A"], "down": ["B"], "rel": [],
            "stock": pd.DataFrame(columns=["symbol", "vs sec%"])}
    df = pd.DataFrame({"symbol": ["a1", "a2", "a3", "a4", "b1", "b2", "c1"],
                       "sector": ["A", "A", "A", "A", "B", "B", "C"],
                       "side": ["SHORT", "LONG", "LONG", "—", "LONG", "SHORT", "LONG"],
                       "_conf_side0": ["SUP", "SUP", "RES", "", "RES", "SUP", "SUP"],
                       "_conf_side": ["SUP", "", "RES", "", "RES", "SUP", "SUP"]})
    g = ss.gate(df, read)
    # the level, not the trend, decides; a ceiling inside an at-support sector (a3) and a floor
    # inside an at-resistance one (b2) go; a1 (SHORT trend, on a floor) stays; a2 left the
    # level live but was on the floor at scan time -> stays for the "left the level" tab
    assert list(g["symbol"]) == ["a1", "a2", "a4", "b1"]


def test_cached_read_keys_on_lens_and_tolerance(monkeypatch):
    calls = []
    monkeypatch.setattr(ss, "sector_read", lambda *a, **k: calls.append(k) or {"ok": True})
    ss._MEMO.clear()
    b = pd.DataFrame({"symbol": ["x"]})
    ss.cached_read(b, None, "4h", "1h", "t0", False)
    ss.cached_read(b, None, "4h", "1h", "t0", False, sr=True, conf_tol_bps=50, conf_kind="ANY")
    ss.cached_read(b, None, "4h", "1h", "t0", False, sr=True, conf_tol_bps=25, conf_kind="ANY")
    ss.cached_read(b, None, "4h", "1h", "t0", False, sr=True, conf_tol_bps=25, conf_kind="ANY")
    assert len(calls) == 3
