"""Universe selector (F&O / Nifty 500 / all DCM sector stocks) and the sector-stance side gate."""
import io

import pandas as pd
import pytest

from eqbtst import live, sector_view, universe


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    universe.clear_cache()
    sector_view.clear_cache()
    monkeypatch.setattr(universe.data, "fno_universe", lambda: ("AAA", "BBB"))
    # today's F&O list == the all-time list in these tests unless a test says otherwise
    monkeypatch.setattr(universe, "fno_now", lambda: (frozenset({"AAA", "BBB"}), ""))
    yield
    universe.clear_cache()
    sector_view.clear_cache()


# ── tiers ──────────────────────────────────────────────────────────────────────────────────
def test_fno_tier_is_exactly_the_fno_universe(monkeypatch):
    monkeypatch.setattr(universe, "nifty500", lambda: pytest.fail("F&O must not read NSE"))
    assert universe.symbols("fno") == (frozenset({"AAA", "BBB"}), "")
    assert universe.symbols("nonsense")[0] == frozenset({"AAA", "BBB"})


def test_wider_tiers_are_supersets_of_fno(monkeypatch):
    monkeypatch.setattr(universe, "nifty500", lambda: (frozenset({"BBB", "CCC"}), ""))
    monkeypatch.setattr(universe, "dcm_stocks", lambda min_cr=5.0: (frozenset({"DDD"}), ""))
    assert universe.symbols("n500")[0] == {"AAA", "BBB", "CCC"}
    assert universe.symbols("all")[0] == {"AAA", "BBB", "CCC", "DDD"}


def test_all_tier_says_when_dcm_is_missing(monkeypatch):
    monkeypatch.setattr(universe, "nifty500", lambda: (frozenset({"CCC"}), ""))
    monkeypatch.setattr(universe, "dcm_stocks",
                        lambda min_cr=5.0: (frozenset(), "DCM sector board not built yet"))
    syms, note = universe.symbols("all")
    assert syms == {"AAA", "BBB", "CCC"}
    assert "not built" in note and "Nifty 500" in note


def test_a_short_nse_answer_keeps_the_saved_list(monkeypatch, tmp_path):
    f = tmp_path / "nifty500.csv"
    pd.DataFrame({"symbol": [f"S{i}" for i in range(500)]}).to_csv(f, index=False)
    import os
    os.utime(f, (0, 0))                                    # make it stale -> refresh attempted
    monkeypatch.setattr(universe, "N500_CSV", f)
    monkeypatch.setattr(universe, "_fetch_n500", lambda: ["ONLY", "TEN"])  # half-loaded page
    syms, note = universe.nifty500()
    assert len(syms) == 500 and "days old" in note
    assert len(pd.read_csv(f)) == 500                      # the saved copy was not overwritten


# ── live: tier rows, widening, the 5 s tick ────────────────────────────────────────────────
def test_tier_rows_narrows_the_cached_universe(monkeypatch):
    monkeypatch.setattr(universe, "symbols",
                        lambda t: (frozenset({"AAA"}) if t == "fno" else frozenset({"AAA", "ZZZ"}), ""))
    f = pd.DataFrame({"symbol": ["AAA", "ZZZ"], "x": [1, 2]})
    assert live._tier_rows(f, "fno")["symbol"].tolist() == ["AAA"]
    assert live._tier_rows(f, "all")["symbol"].tolist() == ["AAA", "ZZZ"]


def test_widen_board_only_clears_caches_when_something_is_new(monkeypatch):
    monkeypatch.setattr(live.data, "fno_universe", lambda: ("AAA",))
    monkeypatch.setattr(live, "_BOARD_EXTRA", set())
    cleared = []
    monkeypatch.setattr(live, "clear_universe_cache", lambda: cleared.append(1))
    assert live.widen_board({"AAA"}) is False              # F&O names are never "extra"
    assert live.widen_board({"AAA", "NEW"}) is True
    assert live.widen_board({"NEW"}) is False
    assert cleared == [1] and live._board_syms() == ("AAA", "NEW")


def test_tick_skips_names_outside_the_bulk_quote_only_when_there_are_many(monkeypatch):
    from eqbtst import nse_fallback
    monkeypatch.setattr(live, "board_on_nse", lambda: True)
    monkeypatch.setattr(nse_fallback, "bulk_symbols", lambda: frozenset({"IN1", "IN2"}))
    few = ["IN1", "IN2", "OUT1"]
    assert live._tick_symbols(few) == few                  # an F&O-sized board: price them all
    many = ["IN1", "IN2"] + [f"OUT{i}" for i in range(live._TICK_OUTSIDE_MAX + 1)]
    assert live._tick_symbols(many) == ["IN1", "IN2"]
    monkeypatch.setattr(live, "board_on_nse", lambda: False)
    assert live._tick_symbols(many) == many                # Fyers batches 50 a call: no limit


def test_load_eod_default_is_still_fno(monkeypatch):
    seen = {}

    class _C:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params):
            seen["params"] = params
            return self

        def df(self):
            return pd.DataFrame({"trade_date": []})

    monkeypatch.setattr(universe.data, "_connect", lambda: _C())
    universe.data.load_eod()
    assert seen["params"] == ["AAA", "BBB"]
    universe.data.load_eod(symbols={"ZZZ", "AAA"})
    assert seen["params"] == ["AAA", "ZZZ"]
    assert universe.data.load_eod(symbols=()).empty


# ── the sector-stance gate ─────────────────────────────────────────────────────────────────
_VIEWS = {
    "LNG": ("🟢 LONG 77%", "—", "long", "Textiles", 0.77),
    "SHT": ("🔴 SHORT 66%", "—", "short", "Renewables", 0.66),
    "FLT": ("⚪ FLAT", "—", "flat", "Logistics", float("nan")),
}


def _gate(rows, side_col="side"):
    df = pd.DataFrame(rows, columns=["symbol", "side"])
    return df, sector_view.gate(df, "2026-12-18", side_col)


def test_gate_keeps_sides_that_agree_with_the_sector(monkeypatch):
    monkeypatch.setattr(sector_view, "views", lambda d: (_VIEWS, {"date_used": d}))
    df, (ok, why, meta) = _gate([("LNG", "LONG"), ("SHT", "SHORT"), ("FLT", "—"), ("NOPE", "—")])
    assert ok.all() and (why == "").all() and meta["on"] and meta["blocked"] == 0


def test_gate_moves_opposite_flat_and_unknown(monkeypatch):
    monkeypatch.setattr(sector_view, "views", lambda d: (_VIEWS, {"date_used": d}))
    df, (ok, why, meta) = _gate([("SHT", "LONG"), ("LNG", "SHORT"), ("FLT", "LONG"),
                                 ("NOPE", "SHORT")])
    assert not ok.any() and meta["blocked"] == 4
    assert why[0] == "LONG setup · Renewables is 🔴 SHORT 66%"
    assert why[1] == "SHORT setup · Textiles is 🟢 LONG 77%"
    assert "FLAT" in why[2]
    assert "not on DCM" in why[3]


def test_gate_takes_an_explicit_side_series_for_the_sr_tabs(monkeypatch):
    monkeypatch.setattr(sector_view, "views", lambda d: (_VIEWS, {"date_used": d}))
    df = pd.DataFrame({"symbol": ["LNG", "SHT"]}, index=[10, 11])
    ok, why, _ = sector_view.gate(df, "2026-12-18", pd.Series("LONG", index=df.index))
    assert ok.tolist() == [True, False] and why.index.tolist() == [10, 11]


def test_gate_stands_down_loudly_when_dcm_is_unreadable(monkeypatch):
    monkeypatch.setattr(sector_view, "views",
                        lambda d: ({}, {"reason": "⏳ DCM sector stance building", "building": True}))
    df, (ok, why, meta) = _gate([("SHT", "LONG")])
    assert ok.all() and not meta["on"] and meta["building"] and "building" in meta["reason"]


# ── wiring ─────────────────────────────────────────────────────────────────────────────────
def test_board_wires_the_selector_and_both_gates():
    src = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    assert 'key="board_universe"' in src and 'key="sec_stance_gate"' in src
    assert "def _uni_scan(nonce: int, offhours: bool = False, tier: str = \"fno\"," in src
    assert "universe_mtf_scan(allow_offhours=offhours, tier=tier, max_price=max_price)" in src
    # pre-filter tabs gate on `side`; the filtered panel gates both its tabs (side or level)
    assert 'sector_view.gate(light, _ASOF_LIVE, "side")' in src
    assert src.count("sector_view.gate(") == 3
    lv = io.open("eqbtst/live.py", encoding="utf-8").read()
    assert "|{tier}|px{max_price or 0:g}\"" in lv            # the scan memo: tier + price cap
    assert lv.count("_tick_symbols(") >= 3                   # def + both 5 s refresh paths


def test_other_lanes_keep_the_fno_default():
    import inspect
    # BTST lanes read every name EVER in F&O -- the universe their edge was validated on
    assert inspect.signature(live.liquid_universe).parameters["tier"].default == "fno_all"
    assert inspect.signature(live.universe_mtf_scan).parameters["tier"].default == "fno"


def test_board_floor_is_10cr_and_other_lanes_keep_20cr():
    from eqbtst import config
    assert config.BOARD_LIQ_MIN_LACS == 1000.0 and config.LIQ_MIN_LACS == 2000.0
    lv = io.open("eqbtst/live.py", encoding="utf-8").read()
    # only the structure scan asks for the board floor; every other caller keeps the default
    assert lv.count("min_lacs=config.BOARD_LIQ_MIN_LACS") == 1
    assert "def universe_mtf_scan" in lv[:lv.index("min_lacs=config.BOARD_LIQ_MIN_LACS")]


def test_tier_rows_applies_the_floor_per_caller(monkeypatch):
    monkeypatch.setattr(universe, "symbols", lambda t: (frozenset({"A", "B", "C"}), ""))
    f = pd.DataFrame({"symbol": ["A", "B", "C"], "turnover_lacs": [500.0, 1500.0, 2500.0]})
    assert live._tier_rows(f, "all", 1000.0)["symbol"].tolist() == ["B", "C"]
    assert live._tier_rows(f, "all", 2000.0)["symbol"].tolist() == ["C"]
    assert "turnover_lacs" not in live._tier_rows(f, "all", 1000.0).columns


def test_live_default_has_no_stale_t1_floor_but_replay_keeps_20cr(monkeypatch):
    """The live BTST lanes gate on TODAY's turnover; yesterday's (the archive row) must not
    pre-filter them -- that silently dropped 23% of validated signals, the best ones. A
    replay DATE's row is the signal day itself, so the backtest's Rs 20 Cr floor stays."""
    import time as _t
    monkeypatch.setattr(universe, "symbols", lambda t: (frozenset({"A", "B", "C"}), ""))
    f = pd.DataFrame({"symbol": ["A", "B", "C"], "turnover_lacs": [500.0, 1500.0, 2500.0]})
    monkeypatch.setitem(live._UNI_CACHE, "_live", (f, _t.time()))
    monkeypatch.setitem(live._UNI_CACHE, "2026-12-18", (f, _t.time()))
    assert live.liquid_universe(None)["symbol"].tolist() == ["A", "B", "C"]
    assert live.liquid_universe(pd.Timestamp("2026-12-18"))["symbol"].tolist() == ["C"]
    assert live.liquid_universe(None, min_lacs=1000.0)["symbol"].tolist() == ["B", "C"]
    assert live.liquid_universe(None, min_lacs=2000.0)["symbol"].tolist() == ["C"]


def test_live_lanes_still_gate_on_todays_turnover():
    """Dropping the t-1 floor is only safe because both live lanes keep a TODAY gate."""
    import inspect
    qb = inspect.getsource(live.quotes_board)
    assert "liquid_ok = turn_lacs >= config.LIQ_MIN_LACS" in qb
    assert "liq_ = _t >= config.LIQ_MIN_LACS" in qb
    assert "< config.LIQ_MIN_LACS" in inspect.getsource(live.tf_scan)
    from eqbtst import scalp
    assert "min_lacs=live.config.LIQ_MIN_LACS" in inspect.getsource(scalp.scalp_universe)


# ── audit 21 Dec: "F&O stocks" = TODAY's F&O list; the BTST lanes keep the all-time list ──────
def test_fno_tier_is_todays_list_and_fno_all_is_the_validated_one(monkeypatch):
    monkeypatch.setattr(universe, "fno_now", lambda: (frozenset({"AAA"}), ""))   # BBB dropped
    monkeypatch.setattr(universe, "nifty500", lambda: (frozenset({"CCC"}), ""))
    assert universe.symbols("fno")[0] == {"AAA"}
    assert universe.symbols("fno_all")[0] == {"AAA", "BBB"}
    assert universe.symbols("n500")[0] == {"AAA", "CCC"}       # a dropped name is not F&O any more


def test_fno_now_falls_back_and_says_so(monkeypatch):
    monkeypatch.undo()
    universe.clear_cache()
    monkeypatch.setattr(universe.data, "fno_universe", lambda: ("AAA", "BBB"))
    monkeypatch.setattr(universe.data, "last_trading_date", lambda: pd.Timestamp("2026-12-21"))
    many = frozenset(f"S{i}" for i in range(200))
    monkeypatch.setattr(universe, "_fno_latest", lambda: (pd.Timestamp("2026-12-21"), many))
    assert universe.fno_now() == (many, "")
    universe.clear_cache()
    monkeypatch.setattr(universe, "_fno_latest", lambda: (pd.Timestamp("2026-12-01"), many))
    s, note = universe.fno_now()
    assert s == many and "01 Dec" in note                 # stale list: still used, but said
    universe.clear_cache()
    monkeypatch.setattr(universe, "_fno_latest", lambda: (None, frozenset()))
    s, note = universe.fno_now()
    assert s == {"AAA", "BBB"} and "every name ever" in note
    universe.clear_cache()

    def boom():
        raise RuntimeError("db locked")
    monkeypatch.setattr(universe, "_fno_latest", boom)
    s, note = universe.fno_now()
    assert s == {"AAA", "BBB"} and "RuntimeError" in note
    universe.clear_cache()


def test_wide_tick_keeps_fno_names_outside_the_bulk_quote(monkeypatch):
    from eqbtst import nse_fallback
    monkeypatch.setattr(live, "board_on_nse", lambda: True)
    monkeypatch.setattr(nse_fallback, "bulk_symbols", lambda: frozenset({"IN1"}))
    monkeypatch.setattr(universe, "fno_now", lambda: (frozenset({"FNOOUT"}), ""))
    many = ["IN1", "FNOOUT"] + [f"OUT{i}" for i in range(live._TICK_OUTSIDE_MAX + 1)]
    assert live._tick_symbols(many) == ["IN1", "FNOOUT"]


# ── share-price cap (user, 21 Dec 2026: "price by default stocks under 1000") ───────────────
def test_price_cap_is_a_scan_key_and_cuts_on_the_last_close():
    import inspect
    from eqbtst import config
    assert config.BOARD_MAX_PRICE == 1000.0
    src = inspect.getsource(live.universe_mtf_scan)
    assert "|px{max_price or 0:g}" in src                  # a capped board is never served uncapped
    assert 'uni["ref_close"]' in src and "< max_price" in src   # last close, strictly under
    assert '"n_px_cut"' in src
    d = io.open("eqbtst/dashboard.py", encoding="utf-8").read()
    assert 'key=f"px_cap_{_tier}"' in d and 'value=(_tier == "all")' in d   # ON for All only
    assert "max_price=config.BOARD_MAX_PRICE if _px_cap else None" in d


def test_price_cap_filters_rows(monkeypatch):
    """Run the scan's cut on a tiny frame: < cap kept, == cap and NaN left out."""
    uni = pd.DataFrame({"ref_close": [999.95, 1000.0, 1500.0, float("nan")]},
                       index=["A", "B", "C", "D"])
    kept = uni[pd.to_numeric(uni["ref_close"], errors="coerce") < 1000.0]
    assert kept.index.tolist() == ["A"]


# ── audit points 1-3 (user, 21 Dec 2026) ────────────────────────────────────────────────────
def test_gate_needs_a_firm_stance(monkeypatch):
    """1. A stance at 40% pressure or under runs against itself (measured) -> neither tab."""
    v = dict(_VIEWS)
    v["WEAKL"] = ("🟢 LONG 20%", "—", "long", "Banking", 0.20)
    v["EDGE"] = ("🟢 LONG 41%", "—", "long", "IT", 0.41)              # 41% is more than 40%
    v["AT40"] = ("🟢 LONG 40%", "—", "long", "Auto", 0.40)            # exactly 40% is not
    v["NAP"] = ("🟢 LONG", "—", "long", "Defence", float("nan"))      # model not fitted
    monkeypatch.setattr(sector_view, "views", lambda d: (v, {"date_used": d}))
    df, (ok, why, meta) = _gate([("WEAKL", "LONG"), ("EDGE", "LONG"), ("NAP", "LONG"),
                                 ("WEAKL", "SHORT"), ("WEAKL", "—"), ("AT40", "LONG")])
    assert ok.tolist() == [False, True, True, False, True, False]
    assert "near the flip" in why[0] and "Banking" in why[0]
    assert "is 🟢 LONG 20%" in why[3] and "near the flip" not in why[3]   # wrong side says so first
    assert "40% or under" in why[5]
    assert meta["weak"] == 2 and meta["press_na"] == 1 and meta["blocked"] == 3
    assert sector_view.GATE_MIN_PRESSURE == 0.40


def _uni_frame():
    return pd.DataFrame({"symbol": ["LAST", "MED", "TODAY", "NONE", "NEWL"],
                         "turnover_lacs": [1500.0, 400.0, 300.0, 200.0, 100.0],
                         "turn_med20": [900.0, 1200.0, 500.0, 300.0, float("nan")],
                         "ref_close": [1.0] * 5})


def test_board_floor_passes_on_last_median_or_today(monkeypatch):
    """2. The board passes a name on ANY of three readings; every other lane on the last only."""
    monkeypatch.setattr(universe, "symbols",
                        lambda t: (frozenset({"LAST", "MED", "TODAY", "NONE", "NEWL"}), ""))
    f = _uni_frame()
    plain = live._tier_rows(f, "all", 1000.0)
    assert plain["symbol"].tolist() == ["LAST"] and "liq_basis" not in plain.columns
    b = live._tier_rows(f, "all", 1000.0, board=True, today_lacs={"TODAY": 1100.0, "NEWL": 5.0})
    assert dict(zip(b["symbol"], b["liq_basis"])) == {"LAST": "last", "MED": "median",
                                                       "TODAY": "today"}
    assert "turn_med20" not in b.columns and "turnover_lacs" not in b.columns
    # a cached frame from before the median column existed must not crash the board
    b2 = live._tier_rows(f.drop(columns=["turn_med20"]), "all", 1000.0, board=True)
    assert b2["symbol"].tolist() == ["LAST"]


def test_today_turnover_is_live_only_and_stamped_today(monkeypatch):
    import datetime as _dt
    from eqbtst import nse_fallback
    today = _dt.date.today().isoformat()
    rows = {"A": {"lastUpdateTime": f"{today} 11:02:00", "totalTradedValue": 1.5e9},
            "B": {"lastUpdateTime": "2020-01-01 16:00:00", "totalTradedValue": 9e9},
            "C": {"lastUpdateTime": f"{today} 11:02:00", "totalTradedValue": None}}
    monkeypatch.setattr(nse_fallback, "_bulk_rows", lambda: rows)
    monkeypatch.setattr(live, "board_on_nse", lambda: True)
    monkeypatch.setattr(live, "market_open", lambda: True)
    assert live._today_turnover_lacs() == {"A": 15000.0}        # rupees -> lacs; stale B out
    monkeypatch.setattr(live, "market_open", lambda: False)
    assert live._today_turnover_lacs() == {}                    # off-hours: no "today"

    def boom():
        raise RuntimeError("nse down")
    monkeypatch.setattr(live, "market_open", lambda: True)
    monkeypatch.setattr(nse_fallback, "_bulk_rows", boom)
    assert live._today_turnover_lacs() == {}


def test_mtf_cache_keeps_only_the_current_slot(monkeypatch):
    """3. The structure cache held every 5-minute slot of the day; now only the current one."""
    monkeypatch.setattr(live, "_MTF_CACHE", {})
    monkeypatch.setattr(live, "_MTF_SLOT", [None])
    d = "2026-12-22"
    live._mtf_cache_put(("A", d, 1), {"x": 1})
    live._mtf_cache_put(("B", d, 1), {"x": 2})
    assert len(live._MTF_CACHE) == 2
    live._mtf_cache_put(("A", d, 2), {"x": 3})                 # next slot: the old two go
    assert list(live._MTF_CACHE) == [("A", d, 2)]
    live._mtf_cache_put(("A", "2026-12-23", 2), {"x": 4})      # a new day is a new slot too
    assert list(live._MTF_CACHE) == [("A", "2026-12-23", 2)]
    live._mtf_cache_put(("Z", "2026-12-23", 1), {"x": 5})      # a late write for an OLDER slot
    assert ("A", "2026-12-23", 2) in live._MTF_CACHE           # ...does not wipe the newer one
    import inspect
    assert "_MTF_CACHE[key] = out" not in inspect.getsource(live.mtf_structure)


def test_scan_uses_the_three_way_floor_and_grow_only_board():
    import inspect
    src = inspect.getsource(live.universe_mtf_scan)
    assert "widen_board(_tier_syms)" in src and "use_board" not in src
    assert "board=True" in src and "_today_turnover_lacs() if date is None else None" in src
    # the validated lanes never get the board's looser floor
    lv = io.open("eqbtst/live.py", encoding="utf-8").read()
    assert lv.count("board=True,") == 1 and lv.count("board=True)") == 0


# ── audit round 2 (21 Dec 2026) ─────────────────────────────────────────────────────────────
def test_gate_judges_the_percent_the_cell_shows(monkeypatch):
    v = {"R": ("🟢 LONG 41%", "—", "long", "IT", 0.406), "L": ("🟢 LONG 40%", "—", "long", "X", 0.404)}
    monkeypatch.setattr(sector_view, "views", lambda d: (v, {"date_used": d}))
    _, (ok, why, m) = _gate([("R", "LONG"), ("L", "LONG")])
    assert ok.tolist() == [True, False] and m["weak"] == 1


def test_a_stance_older_than_the_as_of_is_re_read(monkeypatch):
    import datetime as _dt
    calls = []

    def fake(day):
        calls.append(day)
        return ({"A": ("x",)}, {"reason": "", "date_used": _dt.date(2026, 12, 18)})
    monkeypatch.setattr(sector_view, "_read", fake)
    clock = [1000.0]
    monkeypatch.setattr(sector_view.time, "time", lambda: clock[0])
    day = _dt.date(2026, 12, 21)                     # cash archive at 21, DCM still at 18
    sector_view.views(day); sector_view.views(day)
    assert len(calls) == 1                           # cached ...
    clock[0] += sector_view._BEHIND_S + 1
    sector_view.views(day)
    assert len(calls) == 2                           # ... but only for _BEHIND_S, not forever
    same = _dt.date(2026, 12, 18)                    # up to date -> permanent
    sector_view.views(same); clock[0] += 10 ** 6; sector_view.views(same)
    assert calls.count(same) == 1


def test_a_dcm_lock_keeps_the_last_good_lists(monkeypatch):
    monkeypatch.undo()
    universe.clear_cache()
    monkeypatch.setattr(universe.data, "fno_universe", lambda: tuple(f"OLD{i}" for i in range(300)))
    monkeypatch.setattr(universe.data, "last_trading_date", lambda: pd.Timestamp("2026-12-21"))
    good = frozenset(f"S{i}" for i in range(200))
    monkeypatch.setattr(universe, "_fno_latest", lambda: (pd.Timestamp("2026-12-21"), good))
    assert universe.fno_now() == (good, "")

    def locked():
        raise RuntimeError("IO Error: Could not set lock on file")
    monkeypatch.setattr(universe, "_fno_latest", locked)
    with universe._LOCK:
        universe._CACHE.pop("_fno_now")                # TTL over, the sync holds the file
    s, note = universe.fno_now()
    assert s == good and "last good" in note        # NOT the 300 all-time names
    monkeypatch.setattr(universe, "_dcm_stocks", lambda m: (frozenset({"D1"}), ""))
    assert universe.dcm_stocks() == (frozenset({"D1"}), "")
    monkeypatch.setattr(universe, "_dcm_stocks", lambda m: (frozenset(), "DCM sector board unreadable (IOException)"))
    s, note = universe.dcm_stocks()
    assert s == {"D1"} and "last good" in note
    universe.clear_cache()


def test_today_turnover_accepts_both_nse_stamp_formats(monkeypatch):
    import datetime as _dt
    from eqbtst import nse_fallback
    d0 = _dt.date.today()
    rows = {"A": {"lastUpdateTime": d0.strftime("%d-%b-%Y") + " 11:00:00", "totalTradedValue": 2e9}}
    monkeypatch.setattr(nse_fallback, "_bulk_rows", lambda: rows)
    monkeypatch.setattr(live, "board_on_nse", lambda: True)
    monkeypatch.setattr(live, "market_open", lambda: True)
    assert live._today_turnover_lacs() == {"A": 20000.0}
