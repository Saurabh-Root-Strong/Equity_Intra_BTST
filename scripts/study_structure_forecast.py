"""Does the option-position STRUCTURE call the next 60-90 minutes? (user, 4 Dec 2026)

The user's read: on 3 Dec the ranked blocks were nearly all call side, heavily weighted, and the
market fell. Idea: fingerprint the day's position structure at time t; when it looks like an
earlier day (e.g. 30 Nov) expect what followed then; as the positions change, the stance
changes. Target: the index 60-90 min later, even a 60-100 point Nifty move that way.

Data: Tradebot's archive (data/intraday/live: chain_snapshots ~30 s, nearest expiry, 1-min
candles), all four indices, every captured day. Decision times every 15 min 10:00-14:00 (so
t+90 <= 15:30). Ladder: strikes within +-1.5% of the day's open with both a call and a put.
Blocks: 15 min from 09:30 (the 09:15 block, overnight + opening noise, is left out, as on the
page). Everything at t uses readings up to t only.

Fingerprint at t (built from the completed blocks before t):
  callshare  share of |OI change| on the CALL side among the top-10 blocks by x (x = |OI
             change| / 90% point of every earlier strike-side-block today, as on the page)
  net        (put OI added - call OI added) / gross, whole ladder since 09:30 (textbook:
             put writing heavier = bullish)
  lean       the page's coloured words (call: premium up = up; put: premium up = down),
             weighted by |OI change|, top-10 blocks
  net60, callshare60   the same over the last 60 min only (the stance CHANGING)
Controls (the competing explanation: labels and writers follow price):
  mv    index move since the open, %      m60   index move over the last 60 min, %
Targets: r60, r90 (% move t -> t+60/90); touch up / down of 0.23% (~60 Nifty points at 26k)
and 0.38% (~100 points) within 90 min.

Tests: (1) rank IC of each feature with r60 / r90, raw and after taking out mv and m60, with a
day-cluster bootstrap; (2) the user's setup: strong call-heavy / put-heavy structure -> share
that touched 60 / 100 points the called way vs the other way; (3) 'looks like day X': k nearest
earlier days at the same time of day, walk-forward, sign hit rate and IC; (4) halves.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from study_trend_turns import IST, LIVE, SYMS, _ist  # noqa: E402

OUT = os.environ.get("SF_OUT", os.path.join(os.environ.get("TEMP", "."), "sf_panel.parquet"))
TIMES = [f"{h:02d}:{m:02d}" for h in range(10, 15) for m in (0, 15, 30, 45)
         if f"{h:02d}:{m:02d}" <= "14:00"]
BAND = 0.015
TOP = 10
X1, X2 = 0.0023, 0.0038


def load(day: str) -> dict:
    out = {}
    try:
        ch = pd.read_parquet(f"{LIVE}/{day}_chain_snapshots.parquet",
                             columns=["ts", "symbol", "strike", "side", "oi", "ltp"])
        cd = pd.read_parquet(f"{LIVE}/{day}_candles.parquet")
    except Exception:
        return out
    if ch.empty or cd.empty:
        return out
    ch["ts"] = _ist(ch["ts"])
    cd = cd[cd["resolution"] == "1min"].copy()
    cd["ts"] = _ist(cd["ts"])
    d0 = pd.Timestamp(day)
    lo, hi = d0 + pd.Timedelta("09:15:00"), d0 + pd.Timedelta("15:30:00")
    grid = pd.date_range(d0 + pd.Timedelta("09:16:00"), d0 + pd.Timedelta("15:29:00"), freq="1min")
    for sym, (code, _s) in SYMS.items():
        px = cd[(cd["symbol"] == sym) & (cd["ts"] >= lo) & (cd["ts"] < hi)]
        px = px.drop_duplicates("ts", keep="last").set_index("ts").sort_index()
        c = ch[(ch["symbol"] == sym) & (ch["ts"] >= lo) & (ch["ts"] < hi)]
        if len(px) < 300 or c["ts"].nunique() < 200:
            continue
        op = float(px["open"].iloc[0])
        close = px["close"].copy()
        close.index = close.index + pd.Timedelta("1min")      # known at the bar's end
        spot = close.reindex(grid, method="ffill")
        c = c.copy()
        c["m"] = c["ts"].dt.ceil("1min")
        c = c.sort_values("ts").drop_duplicates(["m", "strike", "side"], keep="last")
        oi = c.pivot_table(index="m", columns=["side", "strike"], values="oi", aggfunc="last")
        lt = c.pivot_table(index="m", columns=["side", "strike"], values="ltp", aggfunc="last")
        # a minute without a reading keeps the last one, but never for more than 5 minutes
        oi = oi.reindex(grid).ffill(limit=5)
        lt = lt.reindex(grid).ffill(limit=5)
        out[code] = dict(spot=spot, open=op, oi=oi, ltp=lt)
    return out


def rows_for(code: str, day: str, D: dict) -> list:
    spot, oi, lt, op = D["spot"], D["oi"], D["ltp"], D["open"]
    if not {"CE", "PE"} <= set(oi.columns.get_level_values(0)):
        return []
    ks = sorted(set(oi["CE"].columns) & set(oi["PE"].columns))
    ks = [k for k in ks if abs(k / op - 1) <= BAND]
    if len(ks) < 8:
        return []
    d0 = pd.Timestamp(day)
    edges = pd.date_range(d0 + pd.Timedelta("09:30:00"), d0 + pd.Timedelta("14:00:00"), freq="15min")
    # block cells: one per (block, side, strike) with |dOI| and lean
    cells = []
    for b0, b1 in zip(edges[:-1], edges[1:]):
        if b0 not in oi.index or b1 not in oi.index:
            continue
        for side in ("CE", "PE"):
            os_ = oi[side].reindex(columns=ks)
            ls_ = lt[side].reindex(columns=ks) if side in lt.columns.get_level_values(0) \
                else os_ * np.nan
            o0, o1 = os_.loc[b0], os_.loc[b1]
            p0, p1 = ls_.loc[b0], ls_.loc[b1]
            for k in ks:
                d = o1[k] - o0[k]
                if not np.isfinite(d):
                    continue
                dp = p1[k] - p0[k]
                lean = (np.sign(dp) if side == "CE" else -np.sign(dp)) if np.isfinite(dp) else 0.0
                cells.append((b0, b1, side, k, float(d), float(lean)))
    if not cells:
        return []
    C = pd.DataFrame(cells, columns=["b0", "b1", "side", "K", "d", "lean"])
    C["a"] = C["d"].abs()
    # x: |dOI| against the 90% point of every EARLIER block's cells today
    ratio = []
    for b, g in C.groupby("b0", sort=True):
        prev = C.loc[C["b0"] < b, "a"]
        q = prev.quantile(0.9) if len(prev) >= 2 * len(ks) else np.nan
        ratio.append(g["a"] / q if q and np.isfinite(q) and q > 0 else g["a"] * np.nan)
    C["x"] = pd.concat(ratio)
    s = spot.values
    idx = spot.index
    out = []
    for hm in TIMES:
        t = pd.Timestamp(f"{day} {hm}")
        if t not in idx or np.isnan(s[idx.get_loc(t)]):
            continue
        i = idx.get_loc(t)
        u = s[i]
        done = C[C["b1"] <= t]
        if done["b0"].nunique() < 2:
            continue

        def feats(g, by_x=True):
            if g.empty:
                return np.nan, np.nan
            r = g.dropna(subset=["x"]) if by_x else g
            if r.empty:
                r = g
            top = r.sort_values("x" if by_x and r["x"].notna().any() else "a",
                                ascending=False).head(TOP)
            tot = top["a"].sum()
            if tot <= 0:
                return np.nan, np.nan
            cs = top.loc[top["side"] == "CE", "a"].sum() / tot
            ln = (top["lean"] * top["a"]).sum() / tot
            return cs, ln

        def net(g):
            ce = g.loc[g["side"] == "CE", "d"].sum()
            pe = g.loc[g["side"] == "PE", "d"].sum()
            gross = g["a"].sum()
            return (pe - ce) / gross if gross > 0 else np.nan

        cs, ln = feats(done)
        last = done[done["b0"] >= t - pd.Timedelta("60min")]
        cs60, _ = feats(last, by_x=False)
        j60 = max(i - 60, 0)
        fut = s[i + 1:i + 91]
        if len(fut) < 85 or np.isnan(fut).all():
            continue
        u60, u90 = s[min(i + 60, len(s) - 1)], s[min(i + 90, len(s) - 1)]
        hi_, lo_ = np.nanmax(fut) / u - 1, np.nanmin(fut) / u - 1
        out.append(dict(
            code=code, day=day, t=hm, u=u,
            callshare=cs, lean=ln, net=net(done), net60=net(last), callshare60=cs60,
            mv=u / op - 1, m60=u / s[j60] - 1 if np.isfinite(s[j60]) else np.nan,
            r60=u60 / u - 1, r90=u90 / u - 1, up=hi_, dn=lo_,
            up1=hi_ >= X1, dn1=lo_ <= -X1, up2=hi_ >= X2, dn2=lo_ <= -X2))
    return out


def load_eqbtst(path) -> tuple:
    """This lane's own log (index_fno chain_<CODE>_<YYYYMMDD>.jsonl[.gz], ~30 s, NSE): the
    most-read expiry; the index level from the same readings."""
    from collections import Counter
    from pathlib import Path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from eqbtst import index_fno as f
    p = Path(path)
    code, ymd = p.name.split("_")[1], p.name.split("_")[2][:8]
    day = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
    rows = [r for r in f.im._load_jsonl(Path(str(p).replace(".gz", "")))]
    ex = Counter(r.get("e") for r in rows if r.get("e") and r.get("e") != "fut").most_common(1)
    if not ex:
        return code, day, None
    df = f.frame([r for r in rows if r.get("e") == ex[0][0]])
    del rows
    if df.empty or df["t"].nunique() < 200:
        return code, day, None
    d0 = pd.Timestamp(day)
    grid = pd.date_range(d0 + pd.Timedelta("09:16:00"), d0 + pd.Timedelta("15:29:00"), freq="1min")
    df["m"] = pd.to_datetime(df["t"]).dt.ceil("1min")
    df = df.sort_values("t").drop_duplicates(["m", "K", "side"], keep="last")
    u = df.groupby("m")["u"].last()
    first = df[pd.to_datetime(df["t"]) >= d0 + pd.Timedelta("09:15:00")]
    if first.empty:
        return code, day, None
    op = float(first["u"].iloc[0])
    spot = u.reindex(grid).ffill(limit=5)
    oi = df.pivot_table(index="m", columns=["side", "K"], values="oi", aggfunc="last")
    lt = df.pivot_table(index="m", columns=["side", "K"], values="ltp", aggfunc="last")
    return code, day, dict(spot=spot, open=op, oi=oi.reindex(grid).ffill(limit=5),
                           ltp=lt.reindex(grid).ffill(limit=5))


def build():
    if os.environ.get("SF_SRC") == "eqbtst":
        rows = []
        D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                         "index_fno")
        ps = sorted(glob.glob(os.path.join(D, "chain_*_2026*.jsonl*")))
        for n, p in enumerate(ps, 1):
            code, day, d = load_eqbtst(p)
            if d is not None:
                rows += rows_for(code, day, d)
            print(f"\r{n}/{len(ps)} {code} {day} rows {len(rows):,}", end="", flush=True)
        print()
        P = pd.DataFrame(rows)
        P.to_parquet(OUT)
        return P
    days = sorted({os.path.basename(p)[:10] for p in glob.glob(f"{LIVE}/*_chain_snapshots.parquet")})
    rows = []
    for n, day in enumerate(days, 1):
        D = load(day)
        for code, d in D.items():
            rows += rows_for(code, day, d)
        del D
        print(f"\r{n}/{len(days)} {day} rows {len(rows):,}", end="", flush=True)
    print()
    P = pd.DataFrame(rows)
    P.to_parquet(OUT)
    return P


# ── statistics ────────────────────────────────────────────────────────────────────────
RNG = np.random.default_rng(7)


def resid(P, col, ctrl=("mv", "m60")):
    """col with the controls taken out (OLS per index, ranks)."""
    out = pd.Series(np.nan, index=P.index)
    for _, g in P.groupby("code"):
        m = g[[col, *ctrl]].notna().all(axis=1)
        if m.sum() < 30:
            continue
        y = g.loc[m, col].rank().values
        X = np.c_[np.ones(m.sum()), g.loc[m, list(ctrl)].rank().values]
        w, *_ = np.linalg.lstsq(X, y, rcond=None)
        out.loc[g.index[m]] = y - X @ w
    return out


def ic_boot(P, a, b, B=500):
    m = P[a].notna() & P[b].notna()
    Q = P[m]
    r = Q[a].rank().corr(Q[b].rank())
    days = Q["day"].unique()
    grp = {d: g.index.values for d, g in Q.groupby("day")}
    bs = []
    for _ in range(B):
        pick = RNG.choice(days, len(days))
        ix = np.concatenate([grp[d] for d in pick])
        x, y = Q.loc[ix, a], Q.loc[ix, b]
        bs.append(x.rank().corr(y.rank()))
    se = float(np.nanstd(bs))
    return r, se, len(Q), len(days)


def report(P, title):
    print(f"\n=== {title}: rows {len(P):,} | index-days {P.groupby(['code', 'day']).ngroups} | "
          f"days {P['day'].nunique()} ===")
    for c in ("callshare", "net", "lean", "net60", "callshare60"):
        P[c + "_r"] = resid(P, c)
    for tgt in ("r60", "r90"):
        P[tgt + "_r"] = resid(P, tgt)
    print(f"{'feature':<13}{'IC r60':>10}{'IC r90':>10}{'  | after move-so-far + last 60m taken out':<10}")
    for c in ("callshare", "net", "lean", "net60", "callshare60", "mv", "m60"):
        cells = []
        for tgt in ("r60", "r90"):
            r, se, n, nd = ic_boot(P, c, tgt)
            cells.append(f"{r:+.3f}±{se:.3f}")
        if c in ("mv", "m60"):
            extra = ""
        else:
            rr = [ic_boot(P, c + "_r", t + "_r") for t in ("r60", "r90")]
            extra = "   " + "  ".join(f"{x[0]:+.3f}±{x[1]:.3f} (t {x[0] / x[1] if x[1] else 0:+.1f})"
                                     for x in rr)
        print(f"{c:<13}{cells[0]:>14}{cells[1]:>14}{extra}")


def setups(P, title):
    print(f"\n--- {title}: the user's setup, touch within 90 min (called way vs other way) ---")
    q = P.groupby("code")["callshare"].transform(lambda s: s.rank(pct=True))
    qn = P.groupby("code")["net"].transform(lambda s: s.rank(pct=True))
    rows = [("call-heavy top-10 (top 20%) -> DOWN", q >= 0.8, -1),
            ("put-heavy top-10 (bottom 20%) -> UP", q <= 0.2, +1),
            ("net call writing (net bottom 20%) -> DOWN", qn <= 0.2, -1),
            ("net put writing (net top 20%) -> UP", qn >= 0.8, +1),
            ("ALL rows (base)", pd.Series(True, index=P.index), +1)]
    for lab, m, sg in rows:
        g = P[m]
        if g.empty:
            continue
        w1 = (g["dn1"] if sg < 0 else g["up1"]).mean()
        o1 = (g["up1"] if sg < 0 else g["dn1"]).mean()
        w2 = (g["dn2"] if sg < 0 else g["up2"]).mean()
        o2 = (g["up2"] if sg < 0 else g["dn2"]).mean()
        hit = (np.sign(g["r90"]) == sg).mean()
        print(f"  {lab:<44} n {len(g):5d} days {g['day'].nunique():3d} | 60pt called {w1:.0%} vs "
              f"other {o1:.0%} | 100pt {w2:.0%} vs {o2:.0%} | r90 sign {hit:.0%} | "
              f"mean r90 called way {sg * g['r90'].mean() * 1e4:+.1f} bps")
    # same, but the market had NOT already moved that way (the competing explanation)
    print("  ...and with the index FLAT so far (|move since open| <= its median):")
    flat = P.groupby("code")["mv"].transform(lambda s: s.abs() <= s.abs().median())
    for lab, m, sg in rows[:4]:
        g = P[m & flat]
        if g.empty:
            continue
        w1 = (g["dn1"] if sg < 0 else g["up1"]).mean()
        o1 = (g["up1"] if sg < 0 else g["dn1"]).mean()
        print(f"  {lab:<44} n {len(g):5d} days {g['day'].nunique():3d} | 60pt called {w1:.0%} vs "
              f"other {o1:.0%} | r90 sign {(np.sign(g['r90']) == sg).mean():.0%}")


def analogue(P, k=10, feats=("callshare", "net", "lean", "net60", "callshare60", "mv", "m60"),
             min_days=20):
    """'looks like day X': k nearest rows at the same time of day on EARLIER days, same index."""
    preds = []
    for code, g in P.groupby("code"):
        g = g.dropna(subset=list(feats) + ["r90"])
        days = sorted(g["day"].unique())
        min_days = min(min_days, max(len(days) // 2, 8))
        for di, d in enumerate(days):
            if di < min_days:
                continue
            past = g[g["day"].isin(days[:di])]
            mu, sd = past[list(feats)].mean(), past[list(feats)].std().replace(0, 1)
            today = g[g["day"] == d]
            for _, r in today.iterrows():
                cand = past[past["t"] == r["t"]]
                if len(cand) < k:
                    continue
                z = ((cand[list(feats)] - mu) / sd).values
                z0 = ((r[list(feats)] - mu) / sd).values.astype(float)
                dist = np.sqrt(((z - z0) ** 2).sum(axis=1))
                nn = cand.iloc[np.argsort(dist)[:k]]
                preds.append(dict(code=code, day=d, t=r["t"], pred=nn["r90"].mean(),
                                  pred_sign=np.sign(nn["r90"]).mean(), r90=r["r90"],
                                  up1=r["up1"], dn1=r["dn1"], like=nn.iloc[0]["day"]))
    A = pd.DataFrame(preds)
    if A.empty:
        print("analogue: not enough days")
        return A
    r, se, n, nd = ic_boot(A, "pred", "r90")
    hit = (np.sign(A["pred"]) == np.sign(A["r90"])).mean()
    strong = A[A["pred_sign"].abs() >= 0.6]
    sh = (np.sign(strong["pred_sign"]) == np.sign(strong["r90"])).mean() if len(strong) else np.nan
    sw = np.where(strong["pred_sign"] > 0, strong["up1"], strong["dn1"]).mean() if len(strong) else np.nan
    so = np.where(strong["pred_sign"] > 0, strong["dn1"], strong["up1"]).mean() if len(strong) else np.nan
    print(f"\n--- 'looks like day X' (k={k}, walk-forward, earlier days only, same time of day) ---")
    print(f"  predictions {n:,} on {nd} days | IC pred vs r90 {r:+.3f}±{se:.3f} | sign hit {hit:.1%}")
    print(f"  neighbours agree >= 80% ({len(strong)} rows, {strong['day'].nunique()} days): sign hit "
          f"{sh:.1%} | 60pt called {sw:.0%} vs other {so:.0%}")
    return A


def main():
    P = pd.read_parquet(OUT) if os.path.exists(OUT) and "--rebuild" not in sys.argv else build()
    P = P.dropna(subset=["r60", "r90"]).reset_index(drop=True)
    print("rows per index:", P.groupby("code").size().to_dict(), "| days:", P["day"].nunique(),
          f"{P['day'].min()}..{P['day'].max()}")
    report(P.copy(), "ALL indices")
    report(P[P["code"] == "NIFTY"].copy().reset_index(drop=True), "NIFTY")
    setups(P.copy(), "ALL indices")
    setups(P[P["code"] == "NIFTY"].copy(), "NIFTY")
    days = sorted(P["day"].unique())
    h = days[len(days) // 2]
    for lab, Q in (("first half", P[P["day"] < h]), ("second half", P[P["day"] >= h])):
        report(Q.copy().reset_index(drop=True), lab)
    analogue(P)
    analogue(P[P["code"] == "NIFTY"])


if __name__ == "__main__":
    main()
