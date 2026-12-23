"""Res / Sup levels (eqbtst/oi_levels.py): a two-sided IV range per horizon + where options OI
sits, measured as friction, never as stance-picked targets."""
import datetime as dt
import re

import numpy as np
import pandas as pd

from eqbtst import fno_master as fm
from eqbtst import fut_outlook as fo
from eqbtst import oi_levels as lv
from eqbtst import opt_outlook as oo

DAY = "2026-12-22"
NONE8 = [None] * 8


def _k(K, coi=None, cdoi=None, poi=None, pdoi=None):
    ce = [None, None, coi, cdoi, None, None, None, None]
    pe = [None, None, poi, pdoi, None, None, None, None]
    return [K, *ce, *pe]


def _row(hm, u=25000.0, k=None):
    return {"t": f"{DAY}T{hm}:00", "u": u, "k": k if k is not None else _chain()}


def _chain(call_heavy=25300, call_add=25100, put_heavy=24700, put_add=24900, add=50_000.0):
    k = []
    for K in range(24300, 25800, 50):                       # 50-pt listed: only the 100s are read
        coi = 1e6 if K == call_heavy else 2e5
        poi = 1e6 if K == put_heavy else 2e5
        k.append(_k(K, coi, add if K == call_add else 1000.0, poi, add if K == put_add else 1000.0))
    return k


def _bars(hm, iv=12.0):
    t = pd.Timestamp(f"{DAY} {hm}")
    return pd.DataFrame({"bar": [t - pd.Timedelta(minutes=5), t], "atm_iv": [iv, iv]})


def _full(html):
    """Visible text plus the hover text (where each level came from lives in the title)."""
    return _txt(html) + " || " + " ".join(re.findall(r"title='([^']*)'", html))


def _txt(html):
    return re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", html).replace("&nbsp;", " "))


def test_range_is_iv_scaled_and_two_sided():
    r = lv.read([_row("10:45"), _row("11:00")], _bars("11:00"), "2026-12-29")
    s = 0.12 * np.sqrt(120 / (375 * 252))
    lo, hi, m, lo90, hi90 = r["range"]["2h"]
    assert abs(hi90 - 25000 * (1 + 0.86 * s)) < 1e-6 and abs(lo90 - 25000 * (1 - 0.98 * s)) < 1e-6
    assert m == 120 and abs(lo - 25000 * (1 - 0.71 * s)) < 1e-6 and abs(hi - 25000 * (1 + 0.64 * s)) < 1e-6
    assert 25000 - lo > hi - 25000                           # the bottom sits further (down moves run bigger)
    lo_c, hi_c, mc = r["range"]["close"][:3]
    assert mc == 270 and lo_c < lo and hi_c > hi
    t = _full(lv.opt_rs(r, "2h"))
    # strikes 25,100 / 24,900 sit outside the 2-h range → R / S fall back to the range edges
    assert "Res: 25,068 (zone 25,068–25,092)" in t and "Sup: 24,924 (zone 24,895–24,924)" in t
    assert "range top (no calls strike ahead inside) — above it ~23 in 100, above the zone ~12" in t
    assert "next 2 h range 24,924 – 25,068." in t and "Spot 25,000 at 11:00, ATM IV 12.0" in t
    assert "stance did not tilt" in lv.opt_rs(r, "2h")             # in the hover note
    tc = _full(lv.opt_rs(r, "close"))                                # wider range: the strikes are inside
    assert "Res: 25,100 (zone 25,075–25,125)" in tc and "calls added most +50.0k" in tc and "Sup: 24,900 (zone 24,875–24,925)" in tc


def test_last_two_hours_count_to_the_close_and_closed_shows_no_range():
    r = lv.read([_row("14:30")], _bars("14:30"))
    assert r["range"]["2h"][2] == 60 and "to the close (60 min)" in _full(lv.opt_rs(r, "2h"))
    c = lv.read([_row("15:29")], _bars("15:29"))
    assert c["closed"] and not c["range"] and lv.opt_rs(c, "close") == ""
    assert lv.opt_levels(c, "close") == (None, None)
    assert lv.fut_rs(None, "close", c) == ""                    # no levels after the close


def test_no_or_stale_iv_hides_the_range_only():
    r = lv.read([_row("11:00")], _bars("11:00", iv=np.nan))
    t = _full(lv.opt_rs(r, "2h"))
    assert not r["range"] and "No ATM IV in the last 30 min" in t and "Res: 25,100" in t   # strikes still give levels
    old = pd.DataFrame({"bar": [pd.Timestamp(f"{DAY} 10:00"), pd.Timestamp(f"{DAY} 11:00")], "atm_iv": [12.0, np.nan]})
    assert not lv.read([_row("11:00")], old)["range"]                         # last IV 60 min old
    ok = pd.DataFrame({"bar": [pd.Timestamp(f"{DAY} 10:45"), pd.Timestamp(f"{DAY} 11:00")], "atm_iv": [12.0, np.nan]})
    assert lv.read([_row("11:00")], ok)["iv"] == 12.0                         # a blank last bar is not 'no IV'


def test_strikes_read_100s_within_3pct_and_skip_blank_oi():
    k = [x for x in _chain() if x[0] != 25500] + [_k(26000, 9e9, 9e9, None, None), _k(25500, None, None, None, None)]
    s = lv.strikes({"k": k}, 25000.0)
    assert all(K % 100 == 0 and abs(K / 25000 - 1) <= 0.03 for K in s["call"] | s["put"])
    assert 26000 not in s["call"] and 25500 not in s["call"]                 # beyond 3% / no OI read
    assert lv.walls(s["call"]) == {"heavy": 25300, "fresh": 25100}
    assert lv.walls(s["put"]) == {"heavy": 24700, "fresh": 24900}


def test_a_handful_of_lots_is_not_a_fresh_build():
    s = lv.strikes({"k": _chain(add=500.0)}, 25000.0)       # 500 < 1% of the side's OI
    assert lv.walls(s["call"])["fresh"] is None
    r = lv.read([_row("11:00", k=_chain(add=500.0))], _bars("11:00"))
    R, S = lv.opt_levels(r, "2h")                            # no strike inside the 2-h range → its edges
    assert "range top" in R[1] and "range bottom" in S[1]     # 25,100 / 24,900 lie outside this range
    wide = dict(r, range={"close": (24500.0, 25500.0, 270, 24400.0, 25600.0)})
    R, S = lv.opt_levels(wide, "close")
    assert R[0] == 25300 and "calls held most" in R[1] and S[0] == 24700
    assert lv.walls({}) == {"heavy": None, "fresh": None}


def test_moved_and_unwinding_against_15_min_earlier():
    before = _row("10:40", k=_chain(put_heavy=24800))
    now_k = _chain(put_heavy=24700)
    for x in now_k:                                          # the call strike lost 5% of its OI
        if x[0] == 25300:
            x[3] = 0.95e6
    r = lv.read([before, _row("10:50"), _row("10:56", k=now_k)], _bars("10:56"))
    assert r["put"]["moved"] == (24800, pd.Timestamp(f"{DAY} 10:40")) and r["call"]["unwind"] < -0.03
    tip = lv.opt_rs(r, "2h")                                # strike detail lives in the hover note
    assert "was 24,800 at 10:40" in tip and "— closing" in tip
    first = lv.read([_row("09:20")], _bars("09:20"))         # nothing 15 min back yet
    assert first["put"]["moved"] is None and first["call"]["unwind"] is None


def test_opening_and_stale_readings_are_flagged():
    r = lv.read([_row("09:30")], _bars("09:30"))
    assert "before 09:45" in _full(lv.opt_rs(r, "2h"))
    st = lv.read([_row("14:03")], _bars("14:03"), ref="14:10")
    assert "no reading since 14:03" in _full(lv.opt_rs(st, "2h"))
    assert not lv.read([_row("14:08")], _bars("14:08"), ref="14:10")["stale"]


def test_strikes_outside_the_range_say_so_and_nothing_to_read():
    r = lv.read([_row("11:00")], _bars("11:00"))
    t = _full(lv.opt_rs(r, "2h"))
    assert "still ended through it" in t                      # the measured note, in the hover
    assert lv.read([], None) is None and lv.opt_rs(None, "2h") == ""
    assert lv.read([{"t": f"{DAY}T11:00:00", "u": None, "k": []}], None) is None
    assert lv.for_page("NIFTY", dt.date(2026, 12, 22), {}) is None


def test_master_table_draws_a_level_line_under_the_two_intraday_rows(monkeypatch):
    from test_fno_master import FR, OR, _St
    monkeypatch.setattr(fo, "history", lambda: {"intra": None, "eod": None, "lean": None, "busy": False})
    monkeypatch.setattr(oo, "history", lambda: {"hist": None, "busy": False})
    monkeypatch.setattr(fo, "rows_for", lambda *a, **k: FR)
    monkeypatch.setattr(oo, "rows_for", lambda *a, **k: (OR, {"prim": "2026-12-29"}))
    monkeypatch.setattr(lv, "for_page", lambda *a, **k: lv.read([_row("11:00")], _bars("11:00"), "2026-12-29"))
    st = _St()
    fm.render(st, "NIFTY", dt.date(2026, 12, 22), [{"t": "x"}], upto="11:00")
    html = next(x for x in st.out if "<table" in x)
    # Res / Sup sit inside the Now cells of the two intraday rows — no separate rows
    assert html.count("Res:") == 3 and html.count("Sup:") == 3 and html.count("no entry / exit zones") == 1 and "min-width:720px" in html   # 3 cells without a call; the LONG has no readings
    assert "📏" not in html and html.count("<tr>") == len(fm.ROWS) + 2           # 2 header rows + 1 per horizon
    assert "next 2 h range" in html and "to the close (270 min) range" in html
    assert "\n" not in html
    # after the close: one 📏 row only (no 2-h range then)
    monkeypatch.setattr(lv, "for_page", lambda *a, **k: lv.read([_row("15:29")], _bars("15:29"), "2026-12-29"))
    st = _St()
    fm.render(st, "NIFTY", dt.date(2026, 12, 22), [{"t": "x"}])
    html = next(x for x in st.out if "<table" in x)
    assert "Res:" not in html                                         # no levels after the close
    # a failure in the levels never takes the table down
    monkeypatch.setattr(lv, "for_page", lambda *a, **k: 1 / 0)
    st = _St()
    fm.render(st, "NIFTY", dt.date(2026, 12, 22), [{"t": "x"}])
    assert "levels not read: ZeroDivisionError" in next(x for x in st.out if "<table" in x)


def _fut(hm, s, oi_near, oi_next=None, near="2026-12-29", nxt="2027-01-25"):
    F = {near: [s + 50, s, oi_near, 0, 0]}
    if oi_next is not None:
        F[nxt] = [s + 150, s, oi_next, 0, 0]
    return {"t": f"{DAY}T{hm}", "s": s, "F": F}


def _fut_day(n=40):
    """Price walks 25,000 → 25,100 → 25,000; OI built at 25,080–25,100 while price fell,
    closed near 25,020."""
    rows, oi = [], 200_000.0
    for i in range(n):
        s = 25000 + (i * 5 if i <= 20 else (40 - i) * 5)
        if 21 <= i <= 24:
            oi += 2000                                        # short build-up near the top
        if i in (36, 37):
            oi -= 1500                                        # closing near the bottom
        rows.append(_fut(f"10:{i:02d}:00", float(s), oi, 30_000.0))
    return rows


def test_futures_zones_credit_oi_change_to_the_price_it_happened_at():
    z = lv.fut_zones(_fut_day() + [_fut("10:41:00", 24990.0, 197_000.0, 30_000.0)], dt.date(2026, 12, 22))
    zz = lv.zones_in(z)
    lo, hi, amt, fell = zz["above"]["built"]
    assert lo <= 25080 <= hi + 30 and amt == 8000 and fell == 1.0     # built while price fell
    c = zz["above"]["closed"]
    assert c is not None and c[2] == 3000 and c[0] < 25020
    t = _full(lv.fut_rs(z, "close"))                        # no range → zones within ±1.5%
    assert "Res: 25,088 (zone 25,075–25,100)" in t and "futures OI built +8.0k (short build-up)" in t and "Sup: —" in t


def test_futures_zones_ignore_a_contract_that_appears_and_the_expiring_one():
    rows = _fut_day()
    rows[0]["F"].pop("2027-01-25")                          # 09:15-style first reading: one month only
    rows[1]["F"]["2027-01-25"][2] = 30_000.0
    z = lv.fut_zones(rows, dt.date(2026, 12, 22))
    assert lv.zones_in(z)["above"]["built"][2] == 8000      # the next month's 30k is not a build
    exp = [_fut(r["t"][11:], r["s"], r["F"]["2026-12-29"][2], 30_000.0, near="2026-12-22") for r in _fut_day()]
    for r in exp:
        r["F"]["2026-12-22"][2] -= 100 * int(r["t"][14:16])   # the expiring contract emptying
    ze = lv.fut_zones(exp, dt.date(2026, 12, 22))
    assert ze["thin"] is False and ze["oi"] == 30_000.0                  # only the next month counts
    zz = lv.zones_in(ze)
    assert all(zz[x][k] is None for x in ("above", "below") for k in ("built", "closed"))


def test_futures_zones_floor_thin_and_too_few():
    assert lv.fut_zones(_fut_day(20), dt.date(2026, 12, 22)) is None      # under 30 readings
    assert lv.fut_rs(None, "2h") == ""
    thin = [_fut(r["t"][11:], r["s"], r["F"]["2026-12-29"][2] / 1000) for r in _fut_day()]
    z = lv.fut_zones(thin, dt.date(2026, 12, 22))
    assert z["thin"] and lv.fut_rs(z, "2h") == "" and lv.fut_levels(z, "2h") == (None, None)
    tiny = _fut_day()
    for r in tiny:                                          # +/- a couple of contracts on 230k
        r["F"]["2026-12-29"][2] = 200_000.0 + (2 if r["t"][14:16] > "30" else 0)
    zt = lv.fut_zones(tiny, dt.date(2026, 12, 22))
    assert lv.zones_in(zt)["above"]["built"] is None and lv.fut_levels(zt, "close") == (None, None)


def test_futures_zones_are_cut_to_the_rows_range():
    z = lv.fut_zones(_fut_day() + [_fut("10:41:00", 24990.0, 197_000.0, 30_000.0)], dt.date(2026, 12, 22))
    near = {"range": {"2h": (24950.0, 25040.0, 120, 24930.0, 25060.0)}}             # the 25,080 build is out of reach
    t = _full(lv.fut_rs(z, "2h", near))
    assert "Res: 25,040 (zone 25,040–" in t and "range top (no futures build inside)" in t and "where positions were made" in t
    wide = {"range": {"close": (24900.0, 25200.0, 200, 24850.0, 25250.0)}}
    t2 = _full(lv.fut_rs(z, "close", wide))
    assert "Res: 25,088" in t2 and "(short build-up)" in t2 and "Sup: 24,900" in t2 and "range bottom" in t2


def test_a_strike_the_index_sits_on_is_not_a_level_and_the_add_floor_counts_the_whole_side():
    k = _chain(call_add=25000, put_add=24900)
    for x in k:                                              # a heavy call build AT spot (25,010)
        if x[0] == 25000:
            x[3], x[4] = 5e6, 4e6
    r = lv.read([_row("11:00", u=25010.0, k=k)], _bars("11:00"))
    wide = dict(r, range={"close": (24500.0, 25500.0, 270, 24400.0, 25600.0)})
    R, S = lv.opt_levels(wide, "close")
    assert R[0] != 25000 and R[0] > 25010 + lv.GRID / 4        # 25,000 holds the price: skipped
    assert S[0] == 24900 and S[2] == (24875.0, 24925.0)
    # a build that is big inside the range but tiny against the whole side is not 'added most'
    k2 = _chain(add=1500.0)                                  # 1.5k vs ~3.4M side OI: under 1%
    r2 = lv.read([_row("11:00", k=k2)], _bars("11:00"))
    R2, _ = lv.opt_levels(dict(r2, range={"close": (24950.0, 25150.0, 270, 24900.0, 25200.0)}), "close")
    assert "held most" in R2[1]


def test_range_edge_zone_runs_to_the_90pct_edge():
    rng = (24900.0, 25100.0, 120, 24850.0, 25140.0)
    R = lv._edge(rng, True, "")
    S = lv._edge(rng, False, "")
    assert R[0] == 25100 and R[2] == (25100.0, 25140.0) and "above the zone ~12" in R[1]
    assert S[0] == 24900 and S[2] == (24850.0, 24900.0) and "below it ~23 in 100" in S[1]
    assert "price in the zone now" in lv._zone_txt((25000, "", (24990.0, 25010.0)), 25000.0)


def test_each_level_shows_the_room_from_the_index_now():
    R, S = (25418, "", (25406.0, 25431.0)), (25342, "", (25330.0, 25355.0))
    t = _txt(lv._rs(R, S, 25356.0, "tip"))
    assert "Res: 25,418 (zone 25,406–25,431) +62 pts" in t and "Sup: 25,342 (zone 25,330–25,355) −14 pts" in t
    t = _txt(lv._rs(R, S, 25350.0, "tip"))                       # inside the zone: said once, no distance
    assert "price in the zone now" in t and t.count(" pts") == 1 and "+68 pts" in t
    for u in (None, float("nan")):
        assert " pts" not in _txt(lv._rs(R, S, u, "tip"))
    assert lv._away(R, 25500.0, True) == "" and lv._away(S, 25300.0, False) == ""      # already past it
    assert "Not a target or a stop" in lv._rs(R, None, 25356.0, "tip")
