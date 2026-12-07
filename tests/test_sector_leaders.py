"""sector_leaders: the large-cap gate, the measured verdicts, the toggle, no lookahead."""
import numpy as np
import pandas as pd

from eqbtst import sector_leaders as sl

N_DAYS = 130


def _universe(drift: dict, tv: dict | None = None):
    """drift[(sector, i)] = daily return of member i (rank 0 = biggest traded value).
    12 sectors x 12 names = 144 liquid names; default drift 0."""
    dates = pd.bdate_range("2026-01-01", periods=N_DAYS)
    rows, master = [], []
    for si in range(12):
        sec = f"SEC{si:02d}"
        for i in range(12):
            sym = f"{sec}_{i:02d}"
            d = drift.get((sec, i), 0.0)
            px = 100 * (1 + d) ** np.arange(1, N_DAYS + 1)
            t = (tv or {}).get(sym, 5000.0 - 100 * i)       # rank by i inside the sector
            for k, day in enumerate(dates):
                rows.append((day, sym, px[k], px[k] / (1 + d), t, 40.0))
            cap = "Large Cap" if i < 3 else "Mid Cap" if i < 6 else "Small Cap"
            master.append((sym, sec, cap))
    eod = pd.DataFrame(rows, columns=["trade_date", "symbol", "close_price", "adj_pc",
                                      "turnover_lacs", "deliv_per"])
    return eod, pd.DataFrame(master, columns=["symbol", "sector", "cap"]), dates


def _drift_sector(sec, value, members=range(12)):
    return {(sec, i): value for i in members}


def test_large_cap_gate_confirms_or_not():
    drift = {}
    drift.update(_drift_sector("SEC00", 0.004))                       # everyone up
    drift.update({("SEC01", i): (-0.001 if i < 10 else 0.03) for i in range(12)})  # 2 small rip
    eod, master, _ = _universe(drift)
    r = sl.compute(eod, master, fno=set())
    s = r.sectors.set_index("sector")
    assert s.at["SEC00", "status"] == "↑ CONFIRMED"
    assert s.at["SEC00", "lc_up"] == 10
    assert s.at["SEC01", "side"] == "↑" and not s.at["SEC01", "confirmed"]
    assert s.at["SEC01", "status"].startswith("↑ unconfirmed")


def test_verdicts_follow_the_measured_table():
    # SEC00 confirmed up; inside it: large leader (0), large laggard (1), small laggard (7),
    # small extended leader (8), large deep laggard (2)
    drift = _drift_sector("SEC00", 0.004)
    drift[("SEC00", 0)] = 0.006
    drift[("SEC00", 1)] = 0.003
    drift[("SEC00", 2)] = -0.006
    drift[("SEC00", 7)] = 0.002
    drift[("SEC00", 8)] = 0.02
    eod, master, _ = _universe(drift)
    st = sl.compute(eod, master, fno={"SEC00_00"}).stocks.set_index("symbol")
    assert st.at["SEC00_00", "verdict"] == "BUY-LIST · leader"
    assert st.at["SEC00_01", "verdict"] == "no edge"
    assert "broken" in st.at["SEC00_02", "why"]
    assert st.at["SEC00_07", "verdict"] == "BUY-LIST · small catch-up"
    assert st.at["SEC00_08", "verdict"] == "watch" and "extended" in st.at["SEC00_08", "why"]


def test_toggle_only_filters_the_list_never_the_sector_call():
    drift = _drift_sector("SEC00", 0.004)
    eod, master, _ = _universe(drift)
    r = sl.compute(eod, master, fno={"SEC00_00", "SEC00_01"})
    on = sl.filter_stocks(r.stocks, include_cash=True)
    off = sl.filter_stocks(r.stocks, include_cash=False)
    assert len(on) == len(r.stocks) and off["fno"].all() and len(off) < len(on)
    assert set(off["symbol"]) <= {"SEC00_00", "SEC00_01"} | set(r.stocks.loc[r.stocks.fno, "symbol"])


def test_no_lookahead():
    drift = _drift_sector("SEC00", 0.004)
    eod, master, dates = _universe(drift)
    asof = dates[100]
    a = sl.compute(eod, master, set(), asof)
    later = eod["trade_date"] > asof
    eod2 = eod.copy()
    eod2.loc[later, "close_price"] *= 3          # wild future must change nothing
    b = sl.compute(eod2, master, set(), asof)
    assert a.asof == asof
    pd.testing.assert_frame_equal(a.sectors, b.sectors)


def test_liquidity_uses_sessions_before_asof():
    eod, master, dates = _universe({})
    # a name that is illiquid for 60 days and spikes only on the as-of day stays out
    m = eod["symbol"] == "SEC05_11"
    eod.loc[m, "turnover_lacs"] = 10.0
    eod.loc[m & (eod["trade_date"] == dates[-1]), "turnover_lacs"] = 1e6
    r = sl.compute(eod, master, set())
    assert "SEC05_11" not in set(r.stocks.get("symbol", []))
    assert r.n_liquid == 143


def test_thin_universe_returns_empty_not_crash():
    eod, master, _ = _universe({})
    eod = eod[eod["symbol"].str.startswith(("SEC00", "SEC01"))]
    r = sl.compute(eod, master, set())
    assert r.sectors.empty and r.n_liquid < 100


def _nifty(dates, daily):
    return pd.Series(10000 * (1 + daily) ** np.arange(1, len(dates) + 1), index=dates)


def test_vs_nifty_is_display_only_and_one_constant_shift():
    drift = _drift_sector("SEC00", 0.004)
    drift.update(_drift_sector("SEC03", -0.003))
    eod, master, dates = _universe(drift)
    a = sl.compute(eod, master, set())
    b = sl.compute(eod, master, set(), nifty=_nifty(dates, 0.002))
    # picks and ranks untouched by the Nifty
    pd.testing.assert_frame_equal(a.stocks, b.stocks)
    for c in ("rank", "status", "ew20"):
        assert (a.sectors[c] == b.sectors[c]).all()
    # vs Nifty = vs market minus one constant, same for every sector
    d20 = (b.sectors["ew20"] - b.sectors["nf20"]).round(9).unique()
    d10 = (b.sectors["ew10"] - b.sectors["nf10"]).round(9).unique()
    assert len(d20) == 1 and len(d10) == 1
    n20 = 100 * ((1.002) ** 20 - 1)
    assert abs(b.bench["nifty20"] - n20) < 1e-9
    assert abs(d20[0] - (n20 - b.bench["mkt20"])) < 1e-6


def test_missing_nifty_close_blanks_columns_not_stale():
    eod, master, dates = _universe(_drift_sector("SEC00", 0.004))
    n = _nifty(dates, 0.002).iloc[:-1]            # index archive one day behind
    r = sl.compute(eod, master, set(), nifty=n)
    assert r.sectors["nf20"].isna().all() and r.sectors["nf10"].isna().all()
    assert "missing" in sl.bench_line(r.bench)
    assert r.sectors["ew10"].notna().all()


def test_bench_line_explains_the_gap():
    up = sl.bench_line({"nifty20": 4.74, "mkt20": 1.44, "nifty10": 0.72, "mkt10": -0.16})
    assert "heavyweights carried" in up and "+3.30" in up
    dn = sl.bench_line({"nifty20": -1.0, "mkt20": 1.5, "nifty10": 0.0, "mkt10": 0.1})
    assert "broad market beat" in dn
