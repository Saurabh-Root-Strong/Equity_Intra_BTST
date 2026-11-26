"""Early-session OI positioning -> rest of the day (user, 23 Nov 2026).

Claim: when heavy call writing (or put writing) shows up in the first 15-30 minutes
(09:15-09:45), the index then makes a big move that way for the rest of the day (23 Nov:
call writers +101k at 25,700 09:30-09:45, Nifty then fell 25,929 -> 25,350).

Two separate questions, because size and direction behave differently in this data:
  DIRECTION  net = (puts added - calls added) / OI over strikes within 1.5% of the index,
             read at 09:30 / 09:45 / 10:00. Lore: + (puts written) = up, - (calls written)
             = down. Target: % move stamp -> close.
  SIZE       gross = sum |OI change| per strike / OI. Target: high-low range stamp -> close.
             The obvious rival: the early range itself (a wild open stays wild).
Inference over DAYS (the four indices of a day share one market): day-cluster bootstrap.
The momentum rival for direction: the move so far (09:16 -> stamp).

Data: Tradebot's archive (data/intraday/live), OI since the day's first reading (09:16).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from study_trend_turns import LIVE, load_day  # noqa: E402

OUT = os.environ.get("EO_OUT", os.path.join(os.environ.get("TEMP", "."), "eo_panel.parquet"))
STAMPS = ("09:30", "09:45", "10:00")
WIN = 0.015


def rows_for(code, day, D):
    spot, oi = D["spot"], D["oi"]
    if not {"CE", "PE"} <= set(oi.columns.get_level_values(0)):
        return []
    s = spot.dropna()
    if len(s) < 300:
        return []
    u0 = s.iloc[0]
    close = s.iloc[-1]
    base = oi.bfill().iloc[0]
    out = []
    for hm in STAMPS:
        t = pd.Timestamp(f"{day} {hm}")
        if t not in oi.index or t not in s.index:
            continue
        u = s.loc[t]
        ks = [k for k in sorted({k for _, k in oi.columns}) if abs(k / u - 1) <= WIN]
        if len(ks) < 4:
            continue
        ce_d = oi.loc[t, "CE"].reindex(ks) - base["CE"].reindex(ks)
        pe_d = oi.loc[t, "PE"].reindex(ks) - base["PE"].reindex(ks)
        tot = oi.loc[t, "CE"].reindex(ks).sum() + oi.loc[t, "PE"].reindex(ks).sum()
        if not tot or not np.isfinite(tot):
            continue
        aft = s[s.index >= t]
        early = s[s.index <= t]
        out.append(dict(
            code=code, day=day, stamp=hm,
            net=float((pe_d.sum() - ce_d.sum()) / tot * 100),
            gross=float((ce_d.abs().sum() + pe_d.abs().sum()) / tot * 100),
            ce_add=float(ce_d.sum() / tot * 100), pe_add=float(pe_d.sum() / tot * 100),
            mv=float((u / u0 - 1) * 100),
            rng0=float((early.max() - early.min()) / u0 * 100),
            r=float((close / u - 1) * 100),
            rng=float((aft.max() - aft.min()) / u * 100)))
    return out


def build():
    days = sorted({os.path.basename(f)[:10] for f in glob.glob(f"{LIVE}/*_chain_snapshots.parquet")})
    rows = []
    for n, day in enumerate(days, 1):
        D = load_day(day)
        for code, d in D.items():
            rows += rows_for(code, day, d)
        del D
        print(f"\r{n}/{len(days)} {day} rows {len(rows):,}", end="", flush=True)
    print()
    P = pd.DataFrame(rows)
    P.to_parquet(OUT)
    return P


def spear(x, y):
    return float(np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1])


def boot_t(P, fn, n=400, seed=3):
    rng = np.random.default_rng(seed)
    days = P["day"].unique()
    g = {d: P.index[P["day"] == d] for d in days}
    est = fn(P)
    bs = [fn(P.loc[np.concatenate([g[d] for d in rng.choice(days, len(days))])]) for _ in range(n)]
    se = np.nanstd(bs)
    return est, est / se if se else np.nan


def resid(y, X):
    X = np.c_[np.ones(len(X)), X]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return y - X @ b


def main():
    P = pd.read_parquet(OUT) if os.path.exists(OUT) and "--rebuild" not in sys.argv else build()
    P = P.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    print(f"rows {len(P):,} | days {P['day'].nunique()} | {sorted(P['code'].unique())}")
    for hm in STAMPS:
        Q = P[P["stamp"] == hm].reset_index(drop=True)
        print(f"\n=== read at {hm}  (n {len(Q)}, {Q['day'].nunique()} days)")
        # DIRECTION
        ic, t = boot_t(Q, lambda d: spear(d["net"], d["r"]))
        print(f"  direction: IC(net, move to close) {ic:+.3f} (t {t:+.2f})")
        ic2, t2 = boot_t(Q, lambda d: spear(resid(d["net"].values, d[["mv"]].values),
                                            resid(d["r"].values, d[["mv"]].values)))
        print(f"             same, move-so-far taken out {ic2:+.3f} (t {t2:+.2f})")
        ic3, t3 = boot_t(Q, lambda d: spear(d["mv"], d["r"]))
        print(f"             rival: IC(move so far, move to close) {ic3:+.3f} (t {t3:+.2f})")
        q = Q["net"].quantile([0.1, 0.9]).values
        lo, hi = Q[Q["net"] <= q[0]], Q[Q["net"] >= q[1]]
        print(f"  heaviest call writing (bottom 10% net, n {len(lo)}): to close {lo['r'].mean():+.2f}% "
              f"down on {(lo['r'] < 0).mean():.0%} | heaviest put writing (top 10%, n {len(hi)}): "
              f"{hi['r'].mean():+.2f}% up on {(hi['r'] > 0).mean():.0%} | all: down on {(Q['r'] < 0).mean():.0%}")
        # SIZE
        ics, ts = boot_t(Q, lambda d: spear(d["gross"], d["rng"]))
        print(f"  size: IC(gross OI change, range after) {ics:+.3f} (t {ts:+.2f})")
        icp, tp = boot_t(Q, lambda d: spear(resid(np.log(d["gross"].values + 1e-3), np.log(d[["rng0"]].values + 1e-3)),
                                            resid(np.log(d["rng"].values + 1e-3), np.log(d[["rng0"]].values + 1e-3))))
        print(f"        same, early range taken out {icp:+.3f} (t {tp:+.2f})")
        icr, tr = boot_t(Q, lambda d: spear(d["rng0"], d["rng"]))
        print(f"        rival: IC(early range, range after) {icr:+.3f} (t {tr:+.2f})")
        top = Q[Q["gross"] >= Q["gross"].quantile(0.9)]
        print(f"        top-10% gross: range after {top['rng'].mean():.2f}% vs all {Q['rng'].mean():.2f}%")
    # by index, 09:45
    print("\n=== by index, read at 09:45: IC(net, move to close) | IC(gross, range after | early range)")
    for code, Q in P[P["stamp"] == "09:45"].groupby("code"):
        Q = Q.reset_index(drop=True)
        a = spear(Q["net"], Q["r"])
        b = spear(resid(np.log(Q["gross"].values + 1e-3), np.log(Q[["rng0"]].values + 1e-3)),
                  resid(np.log(Q["rng"].values + 1e-3), np.log(Q[["rng0"]].values + 1e-3)))
        print(f"  {code:11s} n {len(Q):3d}  direction {a:+.3f}   size {b:+.3f}")


if __name__ == "__main__":
    main()
