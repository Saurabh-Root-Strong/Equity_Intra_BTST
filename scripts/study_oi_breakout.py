"""OI-candle breakout -> does the index run 40-50 points?  (user, 10 Dec 2026)

User's read of the Index F&O strike charts (5-min candles of calls - puts OI change since
yesterday, per strike):
  A. 2-3 big same-colour candles in a row near the money, breaking the morning's range on that
     strike -> the index runs ~40-50 Nifty points the called way (put writing = up, call
     writing = down).
  B. same, but the run takes the strike's line across yesterday's level (0 = since-yesterday
     change flips sign).
  C. in a quiet / consolidating market, the strike where activity is concentrated (since the
     morning, or rising over the last 30 min) pulls the index toward it over the next hour and
     into the close. Max pain checked the same way.

Data: this lane's own logs, data/index_fno/chain_<CODE>_<YYYYMMDD>.jsonl[.gz] (Fyers import
22 Jun - 8 Dec + NSE live 9 Nov on), nearest-read expiry, ~1 reading a minute; index level 'u'
from the same readings. Everything at block end e uses readings up to e only; entry is taken at
e + 1 min (the feed lags).

The competing explanation (found every time so far): OI candles are drawn by the price move
itself (writers follow price). So each event is scored against ordinary blocks of the same
index whose last-15-min index move, aligned with the call, sits in the same decile.
Day-cluster bootstrap for every lift.
"""
import glob
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eqbtst import index_fno as f  # noqa: E402

OUT = os.environ.get("OB_OUT", os.path.join(os.environ.get("TEMP", "."), "ob_panel"))
BAND = 0.015
NEAR = 2            # strikes from the index counted as "near the money"
TS = (0.0010, 0.0015, 0.0020)   # 0.15% ~ 40 Nifty points at 26k
RNG = np.random.default_rng(7)


def load(p):
    p = Path(p)
    code, ymd = p.name.split("_")[1], p.name.split("_")[2][:8]
    day = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
    rows = list(f.im._load_jsonl(Path(str(p).replace(".gz", ""))))
    ex = Counter(r.get("e") for r in rows if r.get("e") and r.get("e") != "fut").most_common(1)
    if not ex:
        return code, day, None
    exp = ex[0][0]
    mp = pd.Series({pd.Timestamp(r["t"]).ceil("1min"): r.get("mp") for r in rows
                    if r.get("e") == exp and r.get("mp")}, dtype=float)
    df = f.frame([r for r in rows if r.get("e") == exp])
    del rows
    if df.empty or df["t"].nunique() < 200:
        return code, day, None
    d0 = pd.Timestamp(day)
    grid = pd.date_range(d0 + pd.Timedelta("09:16:00"), d0 + pd.Timedelta("15:30:00"), freq="1min")
    df["m"] = pd.to_datetime(df["t"]).dt.ceil("1min")
    df = df[(df["m"] >= grid[0]) & (df["m"] <= grid[-1])]
    df = df.sort_values("t").drop_duplicates(["m", "K", "side"], keep="last")
    if df.empty:
        return code, day, None
    u = df.groupby("m")["u"].last().reindex(grid).ffill(limit=5)
    op = float(u.dropna().iloc[0])
    ks = sorted(df["K"].unique())
    step = float(pd.Series(np.diff(ks)).mode().iloc[0]) if len(ks) > 2 else np.nan
    ks = [k for k in ks if abs(k / op - 1) <= BAND]
    df = df[df["K"].isin(ks)]
    doi = df.pivot_table(index="m", columns=["side", "K"], values="doi", aggfunc="last")
    oi = df.pivot_table(index="m", columns=["side", "K"], values="oi", aggfunc="last")
    doi, oi = doi.reindex(grid).ffill(limit=5), oi.reindex(grid).ffill(limit=5)
    if not {"CE", "PE"} <= set(doi.columns.get_level_values(0)):
        return code, day, None
    kk = sorted(set(doi["CE"].columns) & set(doi["PE"].columns))
    Y = doi["CE"][kk] - doi["PE"][kk]                       # the chart: calls - puts since yesterday
    G = oi["CE"][kk].abs() + oi["PE"][kk].abs()             # gross open interest, for activity
    return code, day, dict(u=u, Y=Y, G=G, step=step, open=op, exp=exp,
                           mp=mp.reindex(grid).ffill())


def outcomes(u, e, d):
    """Aligned outcomes from entry e+1min for call d (+1 up / -1 down)."""
    t0 = e + pd.Timedelta("1min")
    if t0 not in u.index or not np.isfinite(u.get(t0, np.nan)):
        return None
    s0 = u[t0]
    out = {}
    for h in (30, 60):
        path = u[t0:t0 + pd.Timedelta(minutes=h)].dropna()
        if len(path) < h * 0.7:
            return None
        r = d * (path / s0 - 1)
        out[f"r{h}"] = float(r.iloc[-1])
        out[f"mfe{h}"] = float(r.max())
        out[f"mae{h}"] = float(r.min())
        if h == 60:
            for T in TS:
                up = np.flatnonzero(r.values >= T)
                dn = np.flatnonzero(r.values <= -T)
                fu = up[0] if len(up) else 10 ** 6
                fd = dn[0] if len(dn) else 10 ** 6
                out[f"win{int(T * 1e4)}"] = float(fu < fd)
                out[f"loss{int(T * 1e4)}"] = float(fd < fu)
    cl = u.dropna()
    out["rcl"] = float(d * (cl.iloc[-1] / s0 - 1))
    return out


def scan(code, day, D):
    u, Y, step = D["u"], D["Y"], D["step"]
    d0 = pd.Timestamp(day)
    edges = pd.date_range(d0 + pd.Timedelta("09:20:00"), d0 + pd.Timedelta("15:25:00"), freq="5min")
    Ye = Y.reindex(edges)
    Ye = pd.concat([Y.iloc[[0]], Ye])                      # first reading = open of candle 1
    dY = Ye.diff().iloc[1:]                                # per-block candle body
    ev, base = [], []
    for i, e in enumerate(edges):
        if e < d0 + pd.Timedelta("09:35:00") or e > d0 + pd.Timedelta("14:25:00"):
            continue
        s = u.get(e, np.nan)
        s15 = u.get(e - pd.Timedelta("15min"), np.nan)
        if not (np.isfinite(s) and np.isfinite(s15)):
            continue
        m15 = s / s15 - 1
        tod = e.strftime("%H:%M")
        for dd in (1, -1):
            o = outcomes(u, e, dd)
            if o:
                base.append(dict(code=code, day=day, e=e, tod=tod, d=dd, m15a=dd * m15, **o))
        hist = dY.iloc[1:i - 2].abs().values.ravel()      # earlier blocks, not the first one
        hist = hist[np.isfinite(hist)]
        if len(hist) < 40:
            continue
        q80, q90 = np.quantile(hist, 0.8), np.quantile(hist, 0.9)
        near = [k for k in Y.columns if np.isfinite(step) and abs(k - s) <= NEAR * step + 1e-9]
        for n in (2, 3):
            if i - n < 0:
                continue
            for k in near:
                body = dY[k].iloc[i - n + 1:i + 1].values
                if not np.all(np.isfinite(body)) or len(body) < n:
                    continue
                sg = np.sign(body)
                if not (np.all(sg == sg[0]) and sg[0] != 0 and np.all(np.abs(body) >= q80)
                        and np.abs(body).sum() >= n * q90):
                    continue
                path_before = Ye[k].iloc[:i - n + 2].dropna()  # through the run's open
                yb = Ye[k].iloc[i + 1]
                brk = bool(len(path_before) and ((sg[0] > 0 and yb > path_before.max())
                                                 or (sg[0] < 0 and yb < path_before.min())))
                y0 = Ye[k].iloc[i - n + 1]
                cross = bool(np.isfinite(y0) and np.sign(y0) != np.sign(yb) and y0 != 0)
                dd = -int(sg[0])                           # writer read: puts added -> up
                o = outcomes(u, e, dd)
                if not o:
                    continue
                ev.append(dict(code=code, day=day, e=e, tod=tod, n=n, K=k, d=dd, brk=brk,
                               cross=cross, size=float(np.abs(body).sum() / q90),
                               m15a=dd * m15, exp_day=(D["exp"] == day), **o))
    return ev, base


def magnet(code, day, D):
    u, G, step, mp = D["u"], D["G"], D["step"], D["mp"]
    d0 = pd.Timestamp(day)
    out = []
    g0 = G.iloc[:5].bfill().iloc[0]
    for t in pd.date_range(d0 + pd.Timedelta("10:30:00"), d0 + pd.Timedelta("14:30:00"), freq="15min"):
        s = u.get(t, np.nan)
        w = u[t - pd.Timedelta("45min"):t].dropna()
        if not np.isfinite(s) or len(w) < 30 or not np.isfinite(step):
            continue
        rng45 = (w.max() - w.min()) / s
        act = (G.loc[t] - g0).abs()
        rise = (G.loc[t] - G.loc[t - pd.Timedelta("30min")]).abs()
        tg = {"act": act.idxmax() if act.notna().any() else np.nan,
              "rise": rise.idxmax() if rise.notna().any() else np.nan,
              "mp": mp.get(t, np.nan)}
        for name, K in tg.items():
            if not np.isfinite(K) or abs(K - s) <= 0.5 * step:
                continue
            dd = int(np.sign(K - s))
            o = outcomes(u, t, dd)
            if not o:
                continue
            out.append(dict(code=code, day=day, t=t, tgt=name, d=dd, dist=abs(K - s) / s,
                            rng45=rng45, toward_open=int(np.sign(D["open"] - s)) == dd, **o))
    return out


def build():
    ps = sorted(glob.glob(os.path.join(ROOT, "data", "index_fno", "chain_*_2026*.jsonl*")))
    ps = [p for p in ps if not (p.endswith(".jsonl") and os.path.exists(p + ".gz"))]
    E, B, M = [], [], []
    for n, p in enumerate(ps, 1):
        try:
            code, day, D = load(p)
        except Exception as x:                             # noqa: BLE001
            print(f"\n{p}: {x}")
            continue
        if D is not None:
            ev, base = scan(code, day, D)
            E += ev
            B += base
            M += magnet(code, day, D)
        print(f"\r{n}/{len(ps)} {Path(p).name[:30]} ev {len(E):,} base {len(B):,}", end="", flush=True)
    print()
    os.makedirs(OUT, exist_ok=True)
    for nm, x in (("ev", E), ("base", B), ("mag", M)):
        pd.DataFrame(x).to_parquet(os.path.join(OUT, f"{nm}.parquet"))


def boot(lift, days, nb=2000):
    g = pd.DataFrame({"l": lift, "d": days}).groupby("d")["l"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = RNG.integers(0, len(g), size=(nb, len(g)))
    bm = s[idx].sum(1) / c[idx].sum(1)
    return lift.mean(), bm.std(), len(g)


def report():
    E = pd.read_parquet(os.path.join(OUT, "ev.parquet"))
    B = pd.read_parquet(os.path.join(OUT, "base.parquet"))
    M = pd.read_parquet(os.path.join(OUT, "mag.parquet"))
    E["e"] = pd.to_datetime(E["e"])
    print(f"days {B['day'].nunique()} | index-days {B.groupby(['code', 'day']).ngroups} | "
          f"raw strike-events {len(E):,}")
    # one call per index-block: keep blocks whose near strikes agree; strongest strike's row
    E = E.sort_values("size", ascending=False)
    agree = E.groupby(["code", "day", "e", "n"])["d"].transform(lambda s: s.nunique() == 1)
    E = E[agree].drop_duplicates(["code", "day", "e", "n"])
    # no re-counting the same run block after block: 15 min gap per index & n
    keep = []
    for _, g in E.sort_values("e").groupby(["code", "day", "n"]):
        last = None
        for i, r in g.iterrows():
            if last is None or r["e"] - last >= pd.Timedelta("15min"):
                keep.append(i)
                last = r["e"]
    E = E.loc[keep]
    # baseline: same index, same aligned last-15-min move decile
    B["bin"] = B.groupby("code")["m15a"].transform(lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    edges = {c: np.quantile(g["m15a"], np.linspace(0, 1, 11)) for c, g in B.groupby("code")}
    E["bin"] = [int(np.clip(np.searchsorted(edges[c][1:-1], v, side="right"), 0, 9))
                for c, v in zip(E["code"], E["m15a"])]
    cols = ["r30", "r60", "rcl", "win15", "loss15", "win10", "loss10", "win20", "loss20", "mfe60", "mae60"]
    ref = B.groupby(["code", "bin"])[cols].mean()
    allref = B[B["d"] == 1][cols].mean() * 0  # unconditional aligned mean is ~0 by symmetry

    def show(sub, label):
        if len(sub) < 15:
            print(f"  {label:<44} n={len(sub):<4} (too few)")
            return
        r = ref.reindex(pd.MultiIndex.from_arrays([sub["code"], sub["bin"]])).values
        line = f"  {label:<44} n={len(sub):<4} days={sub['day'].nunique():<3} m15a {sub['m15a'].mean() * 1e4:+5.1f}bp |"
        for c in ("win15", "loss15", "r60", "rcl"):
            j = cols.index(c)
            lift = sub[c].values - r[:, j]
            m, se, _ = boot(lift, sub["day"].values)
            sc = 100 if c.startswith(("win", "loss")) else 1e4
            unit = "pp" if sc == 100 else "bp"
            print_val = sub[c].mean() * sc
            line += f" {c} {print_val:5.1f} (lift {m * sc:+5.1f}{unit} t{m / se if se else 0:+4.1f})"
        print(line)

    print("\nA/B. OI-candle runs near the money (call = writer read: puts added -> up).")
    print("     win15/loss15 = touched +0.15% / -0.15% first within 60 min (~40 Nifty pts); r60, rcl = aligned bp")
    print("     lift = vs ordinary blocks, same index, same aligned last-15-min move decile")
    for code in ["ALL", "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"]:
        S = E if code == "ALL" else E[E["code"] == code]
        print(f" {code}")
        for n in (2, 3):
            s = S[S["n"] == n]
            show(s, f"{n} candles, any")
            show(s[s["brk"]], f"{n} candles + breaks day's range")
            show(s[s["cross"]], f"{n} candles + crosses yesterday's level")
            show(s[s["brk"] & ~s["exp_day"]], f"{n} candles + break, not expiry day")
            show(s[s["brk"] & (s["size"] >= np.quantile(S["size"], 0.75))], f"{n} candles + break, biggest 25%")
    # reverse read: the 'buyer' read is just the sign flip, so a negative lift above = buyer read works
    print("\n  by time of day (ALL, 2 candles + break):")
    s = E[(E["n"] == 2) & E["brk"]]
    for lo, hi in (("09:35", "10:30"), ("10:30", "12:30"), ("12:30", "14:30")):
        show(s[(s["tod"] >= lo) & (s["tod"] < hi)], f"{lo}-{hi}")
    print("\n  halves (ALL, 2 candles + break):")
    dd = sorted(s["day"].unique())
    show(s[s["day"] < dd[len(dd) // 2]], "first half")
    show(s[s["day"] >= dd[len(dd) // 2]], "second half")

    print("\nC. Magnet: index drifts toward the activity strike? (aligned = toward the strike)")
    M["quiet"] = M.groupby("code")["rng45"].transform(lambda s: s <= s.median())
    for tg in ("act", "rise", "mp"):
        for q in (True, False):
            s = M[(M["tgt"] == tg) & (M["quiet"] == q)]
            for lab, ss in (("all", s), ("NOT toward open", s[~s["toward_open"]])):
                if len(ss) < 20:
                    continue
                parts = []
                for c in ("r60", "rcl", "win15", "loss15"):
                    m, se, nd = boot(ss[c].values, ss["day"].values)
                    sc = 100 if c.startswith(("win", "loss")) else 1e4
                    parts.append(f"{c} {m * sc:+6.1f} (t{m / se if se else 0:+4.1f})")
                print(f"  {tg:<5} {'quiet' if q else 'moving':<7} {lab:<16} n={len(ss):<5} days={ss['day'].nunique():<3} "
                      + " ".join(parts))
    print("  (r60/rcl in bp, win/loss in %; no edge = r ~ 0 and win ~ loss)")


if __name__ == "__main__":
    if "report" not in sys.argv:
        build()
    report()
