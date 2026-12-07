"""sector_leaders.py — large-cap-led sector momentum, then the stocks to pick inside it.

The idea (user, 7 Dec 2026): an index moves when its top 10-15 large caps move, so a sector
whose own large caps are moving together is a sector in momentum; pick that sector's stocks
(large, mid, small) from there.

WHAT WAS MEASURED (daily NSE EOD, 2019-03..2026-11, ~1,900 sessions, liquid >= Rs 5 Cr/day,
returns in excess of the equal-weight universe, non-overlapping windows):

  sector, next 5 / 10 sessions
    top-4 by equal-weight 20d move                      +0.30% t5.1 / +0.61% t5.0
    top-4 by EW 20d AND >=7 of its top-10 up over 20d   +0.41% t5.7 / +0.70% t4.9   <- used
    bottom-4 AND <=3 of its top-10 up                   -0.25% t-3.7 / -0.49% t-3.4
  The large caps ALONE rank sectors slightly worse than all members (IC .069 vs .080): they
  are a confirmation GATE on the equal-weight read, not a replacement for it.

  stocks inside a confirmed-up sector, next 10 sessions ("moved" = 20d move above the
  sector median)
    large moved +0.70 t2.0 | large laggard -0.16 (none)
    mid   moved +0.65 t2.7 | mid   laggard +0.14 (none)
    small moved +0.70 t3.7 | small laggard +0.67 t3.4   <- catch-up is real ONLY for small
  confirmed-down sector: large/mid -0.5..-0.9 either way; small that HELD UP -0.59 t-2.9,
  small already down +0.03 (none).
  Extremes (20d move > 15% from the sector median): small leaders that far ahead +0.21 t0.5
  (none -- extended); large laggards that far behind -2.07 t-2.8 (n 74, broken, not catch-up).
  Deep small laggards still catch up (+1.49 t3.2).

Every number above is a relative return before costs (~0.3-0.5% round trip for delivery),
over a 5-10 SESSION hold. This is not an intraday signal and it is not a market call: a long
basket still falls with the market. Size in the test was a traded-value proxy; the board
shows NSE's official Large / Mid / Small list (AMFI, current) because that is what a trader
means by the words. The sector call is always made on the FULL liquid cash universe -- the
F&O / cash toggle only changes which stocks are LISTED, never which sectors are picked.

EOD only: reads the Daily_Cash_Market archive, zero broker calls.
"""
from __future__ import annotations

import datetime as dt
import functools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data

LOOKBACK = 20            # sessions for the momentum read (5 was unstable, measured)
SHORT_LB = 10            # display only: the recent half of that window
TV_WINDOW = 60           # sessions of traded value for liquidity + size ranks
MIN_TV_LACS = 500.0      # Rs 5 Cr/day average = liquid
TOP_N = 4                # sectors per side
LC_N = 10                # a sector's "large caps" = its top-10 by traded value
LC_MIN = 5               # fewer than this and the gate means nothing
MIN_MEMBERS = 8
GATE_UP = 0.70           # >= 7 of 10 up
GATE_DN = 0.30           # <= 3 of 10 up
EXTENDED = 0.15          # 20d move this far from the sector median = an extreme (measured)
DACC_FAST, DACC_SLOW = 5, 100
_SKIP_SECTORS = {"ETF", "Others", "Unknown", ""}

SIZE_LABEL = {"L": "Large", "M": "Mid", "S": "Small", "X": "Micro"}
_NSE_SIZE = {"Large Cap": "L", "Mid Cap": "M", "Small Cap": "S"}


@dataclass
class Read:
    asof: pd.Timestamp
    sectors: pd.DataFrame          # one row per sector, ranked
    stocks: pd.DataFrame           # members of the picked sectors with a verdict
    n_liquid: int
    bench: dict = field(default_factory=dict)   # market / Nifty moves, % (display only)


# ── data ─────────────────────────────────────────────────────────────────────────────────
_SQL = """
with ca as (
    select symbol, ex_date, exp(sum(ln(share_factor))) as f
    from corp_actions where share_factor > 0 and share_factor <> 1
    group by 1, 2),
dm as (
    select distinct symbol, ex_date from corp_actions where kind in ('DEMERGER', 'SCHEME'))
select d.trade_date, d.symbol, d.close_price, d.turnover_lacs, d.deliv_per,
       case when d.open_price > 0 and dm.symbol is not null then d.open_price
            else d.prev_close / coalesce(ca.f, 1) end as adj_pc
from daily_data d
left join ca on ca.symbol = d.symbol and ca.ex_date = d.trade_date
left join dm on dm.symbol = d.symbol and dm.ex_date = d.trade_date
where d.series = 'EQ' and d.close_price > 0 and d.trade_date between ? and ?
"""


def load_window(asof) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(EOD rows for ~1 year up to asof, symbol master). Split/bonus/demerger-adjusted
    previous close, the same rule as DCM's adjusted_returns (dividends not adjusted)."""
    end = pd.Timestamp(asof).date()
    start = end - dt.timedelta(days=200)
    with data._connect() as c:
        eod = c.execute(_SQL, [start, end]).df()
        master = c.execute(
            "select symbol, sector, coalesce(market_cap_category, '') as cap "
            "from v_sector_master").df()
    eod["trade_date"] = pd.to_datetime(eod["trade_date"])
    return eod, master


# ── the read ─────────────────────────────────────────────────────────────────────────────
def _nifty_ret(nifty: pd.Series | None, dates: pd.DatetimeIndex, k: int) -> float:
    """Nifty 50 % move over the SAME k sessions the stocks are measured on (close of
    dates[-1-k] -> close of dates[-1]). NaN when either close is missing -- e.g. the index
    archive not yet synced for the as-of day -- never a stale close quietly standing in."""
    if nifty is None or len(dates) < k + 1:
        return float("nan")
    a, b = nifty.get(dates[-1 - k]), nifty.get(dates[-1])
    if a is None or b is None or not (a > 0 and b > 0):
        return float("nan")
    return 100.0 * (float(b) / float(a) - 1.0)


def compute(eod: pd.DataFrame, master: pd.DataFrame, fno: set[str], asof=None,
            nifty: pd.Series | None = None) -> Read:
    """Pure: no I/O. `eod` needs trade_date, symbol, close_price, adj_pc, turnover_lacs,
    deliv_per. Uses rows up to and including `asof` only. `nifty` (trade_date -> close) only
    feeds the DISPLAY-ONLY "vs Nifty" columns; ranking and picks never read it."""
    eod = eod[eod["trade_date"] <= pd.Timestamp(asof)] if asof is not None else eod
    if eod.empty:
        return Read(pd.NaT, pd.DataFrame(), pd.DataFrame(), 0)
    t = eod["trade_date"].max()
    eod = eod.assign(r=eod["close_price"] / eod["adj_pc"].where(eod["adj_pc"] > 0) - 1)
    R = eod.pivot_table(index="trade_date", columns="symbol", values="r")
    TV = eod.pivot_table(index="trade_date", columns="symbol", values="turnover_lacs")
    DP = eod.pivot_table(index="trade_date", columns="symbol", values="deliv_per")

    # liquidity from the sessions BEFORE the as-of day (the day's own spike can't qualify it)
    tv_prev = TV.iloc[:-1].tail(TV_WINDOW)
    tv60 = tv_prev.mean().where(tv_prev.count() >= 0.66 * TV_WINDOW)
    traded_today = R.iloc[-1].notna()
    win = R.tail(LOOKBACK)
    k20 = (1 + win.fillna(0)).prod() - 1
    k20 = k20.where(win.count() >= 0.75 * LOOKBACK)
    win10 = R.tail(SHORT_LB)
    k10 = ((1 + win10.fillna(0)).prod() - 1).where(win10.count() >= 0.75 * SHORT_LB)

    sec = master.drop_duplicates("symbol").set_index("symbol")
    names = [s for s in R.columns
             if traded_today.get(s, False) and tv60.get(s, 0) >= MIN_TV_LACS
             and pd.notna(k20.get(s)) and s in sec.index
             and str(sec.at[s, "sector"] or "") not in _SKIP_SECTORS]
    if len(names) < 100:
        return Read(t, pd.DataFrame(), pd.DataFrame(), len(names))
    U = pd.DataFrame({"k20": k20[names], "k10": k10[names], "tv60": tv60[names],
                      "sector": sec.loc[names, "sector"].astype(str)})
    U["cap"] = [_NSE_SIZE.get(c, "X") for c in sec.loc[names, "cap"]]
    U["fno"] = U.index.isin(fno)
    U["sec_rank"] = U.groupby("sector")["tv60"].rank(ascending=False, method="first")
    U["is_lc"] = U["sec_rank"] <= LC_N
    dfast = DP[names].tail(DACC_FAST).mean()
    dslow = DP[names].tail(DACC_SLOW)
    U["dacc"] = (dfast / dslow.median()).where(dslow.count() >= 60)
    umean = U["k20"].mean()
    umean10 = U["k10"].mean()
    n20, n10 = _nifty_ret(nifty, R.index, LOOKBACK), _nifty_ret(nifty, R.index, SHORT_LB)
    bench = {"mkt20": 100 * umean, "mkt10": 100 * umean10, "nifty20": n20, "nifty10": n10}

    rows = []
    for s, g in U.groupby("sector"):
        lc = g[g["is_lc"]]
        if len(g) < MIN_MEMBERS or len(lc) < LC_MIN:
            continue
        lc_sorted = lc.sort_values("tv60", ascending=False)
        rows.append({
            "sector": s, "n": len(g), "n_fno": int(g["fno"].sum()),
            "ew20": 100 * (g["k20"].mean() - umean),
            "nf20": 100 * g["k20"].mean() - n20,
            "ew10": 100 * (g["k10"].mean() - umean10),
            "nf10": 100 * g["k10"].mean() - n10,
            "lc_up": int((lc["k20"] > 0).sum()), "lc_n": len(lc),
            "lc_br": float((lc["k20"] > 0).mean()),
            "lc20": 100 * (lc["k20"].median() - U["k20"].median()),
            "leaders": " ".join(f"{x}{'↑' if v > 0 else '↓'}"
                                for x, v in lc_sorted["k20"].items()),
            "sec_med": g["k20"].median(),
        })
    S = pd.DataFrame(rows)
    if S.empty:
        return Read(t, S, pd.DataFrame(), len(names), bench)
    S = S.sort_values("ew20", ascending=False).reset_index(drop=True)
    S["rank"] = np.arange(1, len(S) + 1)
    k = min(TOP_N, len(S) // 2)
    S["side"] = ""
    S.loc[S["rank"] <= k, "side"] = "↑"
    S.loc[S["rank"] > len(S) - k, "side"] = "↓"
    S["confirmed"] = ((S["side"] == "↑") & (S["lc_br"] >= GATE_UP)) | \
                     ((S["side"] == "↓") & (S["lc_br"] <= GATE_DN))
    S["status"] = np.select(
        [S["confirmed"] & (S["side"] == "↑"), S["confirmed"] & (S["side"] == "↓"),
         S["side"] == "↑", S["side"] == "↓"],
        ["↑ CONFIRMED", "↓ CONFIRMED", "↑ unconfirmed — large caps not with it",
         "↓ unconfirmed — large caps not with it"], "")

    picked = S[S["side"] != ""].set_index("sector")
    stk = U[U["sector"].isin(picked.index)].copy()
    stk["sec_side"] = stk["sector"].map(picked["side"])
    stk["sec_ok"] = stk["sector"].map(picked["confirmed"]).astype(bool)
    stk["sec_rank"] = stk["sector"].map(picked["rank"])
    stk["rel20"] = stk["k20"] - stk["sector"].map(picked["sec_med"])
    stk["verdict"], stk["why"] = zip(*[_verdict(r) for r in stk.itertuples()])
    stk = stk.reset_index(names="symbol")
    stk["k20"] *= 100
    stk["rel20"] *= 100
    stk["tv_cr"] = stk["tv60"] / 100
    stk["size"] = stk["cap"].map(SIZE_LABEL)
    order = {"BUY-LIST": 0, "AVOID / SHORT": 1, "watch": 2, "no edge": 3}
    stk["_o"] = stk["verdict"].map(lambda v: order.get(v.split(" ·")[0], 9))
    stk = stk.sort_values(["sec_rank", "_o", "dacc"], ascending=[True, True, False],
                          na_position="last").drop(columns="_o").reset_index(drop=True)
    return Read(t, S.drop(columns="sec_med"), stk, len(names), bench)


def _verdict(r) -> tuple[str, str]:
    small = r.cap in ("S", "X")
    moved = r.rel20 > 0
    if r.sec_side == "↑":
        if not r.sec_ok:
            return ("watch", "sector leads on breadth but its own large caps are not with it "
                    "(measured +0.20%/5d t1.2 — weak)")
        if small and r.rel20 > EXTENDED:
            return ("watch", "small cap already >15% ahead of its sector: +0.21%/10d t0.5 — "
                    "no edge left (extended)")
        if not small and r.rel20 < -EXTENDED:
            return ("no edge", "large/mid >15% behind a strong sector: large measured "
                    "−2.07%/10d t−2.8 (n 74) — a broken story, not a catch-up")
        if small:
            return (("BUY-LIST · small leader", "small cap ahead of its sector: +0.70%/10d t3.7")
                    if moved else
                    ("BUY-LIST · small catch-up", "small cap behind a confirmed sector: "
                     "+0.67%/10d t3.4 — the only size where catch-up is real"))
        if moved:
            return ("BUY-LIST · leader", "ahead of its sector: large +0.70 t2.0 / "
                    "mid +0.65 t2.7 %/10d")
        return ("no edge", "large/mid laggard in a strong sector does NOT catch up "
                "(large −0.16, mid +0.14 %/10d, none)")
    # down side
    if not r.sec_ok:
        return ("watch", "sector lags on breadth but its large caps are not falling with it")
    if small and not moved:
        return ("no edge", "small cap already down with its sector: +0.03%/10d, no further fall")
    return ("AVOID / SHORT",
            ("small cap that held up in a falling sector: −0.59%/10d t−2.9" if small else
             "large/mid in a confirmed-down sector: −0.5..−0.9%/10d")
            + ("" if r.fno else " · no F&O, so avoid only (no short)"))


# ── cached entry point ───────────────────────────────────────────────────────────────────
@functools.lru_cache(maxsize=4)
def read_asof(asof_iso: str) -> Read:
    eod, master = load_window(asof_iso)
    try:
        n = data.load_nifty(end=asof_iso).set_index("trade_date")["close_val"].tail(200)
    except Exception:                                               # noqa: BLE001
        n = None                     # display-only columns go blank; the read itself stands
    return compute(eod, master, set(data.fno_universe()), asof_iso, nifty=n)


def clear_cache() -> None:
    read_asof.cache_clear()


def filter_stocks(stocks: pd.DataFrame, include_cash: bool) -> pd.DataFrame:
    """The toggle. OFF = only F&O names (tradeable both ways, deep books). ON = every liquid
    cash name too, which is where the small/micro caps live."""
    if stocks.empty or include_cash:
        return stocks
    return stocks[stocks["fno"]].reset_index(drop=True)


def bench_line(b: dict) -> str:
    """One line: the market against the Nifty, and what the gap means for the vs-Nifty
    columns. Empty when the Nifty close is missing for the as-of day."""
    parts = []
    for k in (20, 10):
        n, m = b.get(f"nifty{k}"), b.get(f"mkt{k}")
        if n is None or m is None or n != n or m != m:
            continue
        parts.append(f"{k}d: Nifty 50 **{n:+.2f}%** vs average stock **{m:+.2f}%** "
                     f"(gap {n - m:+.2f})")
    if not parts:
        return ("Nifty 50 close missing for this date in the index archive — the vs-Nifty "
                "columns are blank (run the DCM index sync).")
    g = b.get("nifty20", np.nan) - b.get("mkt20", np.nan)
    tail = ""
    if g == g and abs(g) >= 1.0:
        tail = (" — a few index heavyweights carried the Nifty; most sectors look weaker vs "
                "Nifty than vs the market" if g > 0 else
                " — the broad market beat the index heavyweights; most sectors look stronger "
                "vs Nifty than vs the market")
    return "📏 " + " · ".join(parts) + tail + "."


# ── page ─────────────────────────────────────────────────────────────────────────────────
HELP = __doc__.split("EOD only:")[0]


def render_page(asof, st) -> None:
    st.title("🏭 Sector Leaders — large caps confirm, then pick (5–10 sessions)")
    st.caption("EOD archive only · zero broker calls · works with a dead token. Read as of the "
               "selected close; hold horizon 5–10 sessions, NOT intraday.")
    with st.expander("❓ What this is and what was measured"):
        st.markdown(f"```\n{HELP}\n```")
    include_cash = st.toggle(
        "Include mid / small caps from the cash market (non-F&O)", value=False,
        key="sl_cash",
        help="OFF: only F&O stocks are listed (deep books, can be shorted). ON: every cash "
             "stock trading ≥ ₹5 Cr/day is listed too — that is where most small caps are. "
             "The SECTOR call is identical either way: it always reads the whole liquid "
             "cash market.")
    try:
        rd = read_asof(pd.Timestamp(asof).strftime("%Y-%m-%d"))
    except RuntimeError as e:                 # DCM archive locked by a writer
        st.error(str(e))
        return
    if rd.sectors.empty:
        st.warning(f"Not enough data to read sectors as of {asof} "
                   f"({rd.n_liquid} liquid names).")
        return
    if pd.Timestamp(asof).normalize() != rd.asof.normalize():
        st.info(f"No session on {pd.Timestamp(asof):%d %b %Y}; read as of the last close "
                f"before it, {rd.asof:%d %b %Y}.")
    S = rd.sectors
    conf_up = S[(S["status"] == "↑ CONFIRMED")]["sector"].tolist()
    conf_dn = S[(S["status"] == "↓ CONFIRMED")]["sector"].tolist()
    st.markdown(f"**As of {rd.asof:%d %b %Y}** · {rd.n_liquid} liquid names · "
                f"↑ confirmed: **{', '.join(conf_up) or 'none'}** · "
                f"↓ confirmed: **{', '.join(conf_dn) or 'none'}**")
    if not conf_up:
        st.warning("No sector passes the large-cap gate on the up side today — the measured "
                   "rule says stand aside rather than buy the 'least bad' sector.")

    line = bench_line(rd.bench)
    if line:
        st.markdown(line)
    show = S.assign(**{"LC up": S["lc_up"].astype(str) + "/" + S["lc_n"].astype(str)})
    st.dataframe(
        show[["rank", "status", "sector", "ew20", "nf20", "ew10", "nf10", "lc20", "LC up",
              "n", "n_fno", "leaders"]],
        hide_index=True, width="stretch",
        column_config={
            "rank": st.column_config.NumberColumn("#", help="Rank by the sector's equal-weight "
                                                  "20-session move vs the whole market."),
            "status": st.column_config.TextColumn(
                "call", help="Top-4 / bottom-4 by equal-weight move. CONFIRMED = at least 7 "
                "(↑) / at most 3 (↓) of its top-10 large caps moved the same way over 20 "
                "sessions."),
            "ew20": st.column_config.NumberColumn(
                "20d vs mkt", format="%+.2f",
                help="THE RANKED, TESTED NUMBER. Average 20-session move of ALL liquid members "
                     "minus the market average."),
            "nf20": st.column_config.NumberColumn(
                "20d vs Nifty", format="%+.2f",
                help="DISPLAY ONLY. Same sector average minus the Nifty 50's move over the "
                     "same 20 sessions. Differs from 'vs mkt' by ONE constant for every sector "
                     "(the Nifty-minus-average-stock gap), so the order is identical. It "
                     "answers a different question: did the sector beat simply holding the "
                     "index? Nifty is cap-weighted (banks/financials ~1/3), so Banking vs Nifty "
                     "is partly the sector against itself."),
            "ew10": st.column_config.NumberColumn(
                "10d vs mkt", format="%+.2f",
                help="DISPLAY ONLY. The recent half of the window: sector average minus market "
                     "average over the last 10 sessions. Shows whether the 20-day leader is "
                     "still leading or has paused. Measured (2019-26): a CONFIRMED-up sector "
                     "whose last week went NEGATIVE did no worse next (+0.43%/5d t2.9, "
                     "+0.95%/10d t2.8) than one still rising (+0.41%/5d, +0.68%/10d) -- a "
                     "pullback inside the trend, not a reason to drop it."),
            "nf10": st.column_config.NumberColumn(
                "10d vs Nifty", format="%+.2f",
                help="DISPLAY ONLY. Sector average minus the Nifty 50 over the last 10 "
                     "sessions."),
            "lc20": st.column_config.NumberColumn(
                "large caps 20d % vs mkt", format="%+.2f",
                help="Median 20-session move of the sector's top-10 by traded value, minus "
                     "the market median."),
            "LC up": st.column_config.TextColumn(
                "large caps up", help="How many of the sector's top-10 (by 60-day traded "
                "value) are up over 20 sessions."),
            "n": st.column_config.NumberColumn("names", help="Liquid members (≥ ₹5 Cr/day)."),
            "n_fno": st.column_config.NumberColumn("F&O", help="Of those, in F&O."),
            "leaders": st.column_config.TextColumn(
                "top-10 large caps (by traded value)",
                help="↑ = up over 20 sessions, ↓ = down."),
        })

    stocks = filter_stocks(rd.stocks, include_cash)
    hidden = len(rd.stocks) - len(stocks)
    if stocks.empty:
        st.info("No stocks in the picked sectors" + (" among F&O names — turn on the cash "
                "toggle to see mid/small caps." if hidden else "."))
        return
    cols = ["symbol", "sector", "verdict", "size", "fno", "k20", "rel20", "dacc", "tv_cr", "why"]
    cfg = {
        "verdict": st.column_config.TextColumn("verdict", help="From the measured table in ❓."),
        "size": st.column_config.TextColumn(
            "size", help="NSE / AMFI official list: Large = top 100, Mid = 101-250, Small = "
            "251-500 by market cap. Micro = beyond 500 but still ≥ ₹5 Cr/day traded."),
        "fno": st.column_config.CheckboxColumn("F&O"),
        "k20": st.column_config.NumberColumn("20d %", format="%+.2f"),
        "rel20": st.column_config.NumberColumn(
            "vs sector %", format="%+.2f",
            help="20-session move minus the sector median. > 0 = leader, ≤ 0 = laggard."),
        "dacc": st.column_config.NumberColumn(
            "delivery vs own normal", format="%.2f",
            help="Average delivery % of the last 5 sessions ÷ the stock's own 100-session "
                 "median. > 1 = accumulation. The best within-sector selection signal "
                 "measured in DCM (IC +0.032, t 9.6); list is sorted by it inside each "
                 "verdict."),
        "tv_cr": st.column_config.NumberColumn("₹ Cr/day", format="%.1f",
                                               help="60-session average traded value."),
        "why": st.column_config.TextColumn("why (measured)"),
    }
    t_buy, t_avoid, t_rest = st.tabs([
        f"🟢 BUY-LIST ({stocks['verdict'].str.startswith('BUY').sum()})",
        f"🔴 AVOID / SHORT ({(stocks['verdict'] == 'AVOID / SHORT').sum()})",
        f"⚪ watch / no edge ({stocks['verdict'].isin(['watch', 'no edge']).sum()})"])
    with t_buy:
        st.dataframe(stocks[stocks["verdict"].str.startswith("BUY")][cols], hide_index=True,
                     width="stretch", column_config=cfg)
    with t_avoid:
        st.dataframe(stocks[stocks["verdict"] == "AVOID / SHORT"][cols], hide_index=True,
                     width="stretch", column_config=cfg)
    with t_rest:
        st.dataframe(stocks[stocks["verdict"].isin(["watch", "no edge"])][cols],
                     hide_index=True, width="stretch", column_config=cfg)
    st.caption(
        (f"{hidden} non-F&O names hidden — turn on the cash toggle to list them. " if hidden
         else "") +
        "All edges are RELATIVE to the market, before costs (~0.3–0.5% round trip), over 5–10 "
        "sessions. Buy the list inside a sector you would hold anyway; it is a selection rule, "
        "not a market call. Short only F&O names. Sector map = today's (mild survivorship in "
        "the test).")
