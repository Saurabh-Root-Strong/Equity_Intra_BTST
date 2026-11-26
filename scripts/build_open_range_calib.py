"""Calibration for the Index F&O lane's opening-range alert (user, 23-26 Nov 2026).

The one robust intraday read in this data: a wide first stretch of the session is followed by
a wide rest of the day (study_early_oi.py: IC +0.39..+0.42, t 6.5-7.1), direction unknown.

Measured EXACTLY as the live page can measure it: the page's log has the index level about
once a minute and NSE's open, no day high/low. So here too: range so far = max/min of (the
open, 1-min closes up to t) — not candle highs, which would make live ratios look small.

Units: everything in ADR = the index's average daily high-low (% of close) over the 5 DCM
sessions BEFORE the day (the page reads the same DCM table), so a calmer or wilder month
rescales by itself.

Writes eqbtst/open_range_calib.json (tracked; the page reads it):
  normal[code][HH:MM]   median range-so-far / ADR at that time (5-min marks 09:20-15:25)
  table[HH:MM]          log(rest-of-day high-low / ADR) = a + b log(ratio), pooled over the
                        four indices; residual quantiles r50 / r80 (index_fno.or_predict)
  adr_fallback[code]    median ADR % (when DCM can't be read)
  oos                   the out-of-sample check (fit on the first half of days, judged on the
                        second): rank IC, q50/q80 coverage, pinball loss vs no-ratio baseline
Run: python scripts/build_open_range_calib.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, os.path.dirname(__file__))
from study_trend_turns import LIVE, SYMS, _ist  # noqa: E402
from eqbtst.index_fno import or_predict  # noqa: E402

OUT = ROOT / "eqbtst" / "open_range_calib.json"
TABLE_AT = ["09:30", "09:45", "10:00", "10:30", "11:00", "12:00", "13:00", "14:00"]
NORMAL_AT = [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in range(0, 60, 5)
             if "09:20" <= f"{h:02d}:{m:02d}" <= "15:25"]
ADR_N, ADR_MIN = 5, 3          # 5: OOS coverage 67-80% at q80 vs 49-65% with 20 (vol clusters)


def dcm_adr() -> dict:
    from eqbtst import data
    from eqbtst import index_fno as f
    out = {}
    with data._connect() as c:
        for code, nm in f.DCM_INDEX_NAME.items():
            d = c.execute("select trade_date, high_val, low_val, close_val from index_data "
                          "where index_name = ? order by trade_date", [nm]).df()
            d["trade_date"] = pd.to_datetime(d["trade_date"]).dt.date
            d = d[(d["high_val"] > 0) & (d["low_val"] > 0) & (d["close_val"] > 0)]
            d["r"] = (d["high_val"] - d["low_val"]) / d["close_val"] * 100
            d = d[(d["r"] > 0) & (d["r"] < 15)].drop_duplicates("trade_date", keep="last")
            # mean of the ADR_N sessions BEFORE each date (shifted: never includes the day itself)
            d["adr"] = d["r"].rolling(ADR_N, min_periods=ADR_MIN).mean().shift(1)
            out[code] = dict(zip(d["trade_date"], d["adr"]))
    return out


def day_paths(day: str) -> dict:
    try:
        cd = pd.read_parquet(f"{LIVE}/{day}_candles.parquet")
    except Exception:                                        # noqa: BLE001
        return {}
    cd = cd[cd["resolution"] == "1min"].copy()
    cd["ts"] = _ist(cd["ts"])
    d0 = pd.Timestamp(day)
    lo, hi = d0 + pd.Timedelta("09:15:00"), d0 + pd.Timedelta("15:30:00")
    out = {}
    for sym, (code, _) in SYMS.items():
        px = cd[(cd["symbol"] == sym) & (cd["ts"] >= lo) & (cd["ts"] < hi)]
        px = px.drop_duplicates("ts", keep="last").sort_values("ts")
        if len(px) < 330 or px["ts"].iloc[0] > lo + pd.Timedelta("2min"):
            continue                                         # short / late-starting day
        o = float(px["open"].iloc[0])
        s = pd.Series(px["close"].to_numpy(float), index=px["ts"] + pd.Timedelta("1min"))
        out[code] = (o, s)
    return out


def build_panel(adr: dict) -> pd.DataFrame:
    days = sorted({os.path.basename(p)[:10] for p in glob.glob(f"{LIVE}/*_candles.parquet")})
    recs = []
    for day in days:
        for code, (o, s) in day_paths(day).items():
            a = adr.get(code, {}).get(pd.Timestamp(day).date())
            if a is None or not np.isfinite(a) or a <= 0:
                continue
            cmax = np.maximum.accumulate(np.r_[o, s.to_numpy()])[1:]
            cmin = np.minimum.accumulate(np.r_[o, s.to_numpy()])[1:]
            for hm in sorted(set(NORMAL_AT) | set(TABLE_AT)):
                t = pd.Timestamp(f"{day} {hm}")
                i = s.index.searchsorted(t, side="right") - 1
                if i < 0:
                    continue
                u = s.iloc[i]
                rs = (cmax[i] - cmin[i]) / o * 100 / a
                aft = s.iloc[i:]
                ra = (aft.max() - aft.min()) / u * 100 / a
                recs.append(dict(day=day, code=code, t=hm, rs=rs, ra=ra, adr=a))
    return pd.DataFrame(recs)


def fit(P: pd.DataFrame) -> dict:
    normal = {c: {hm: float(g["rs"].median()) for hm, g in Pc.groupby("t")}
              for c, Pc in P.groupby("code")}
    P = P.assign(ratio=[r / normal[c][t] if normal[c].get(t) else np.nan
                        for r, c, t in zip(P["rs"], P["code"], P["t"])])
    # one smooth curve per time instead of ratio buckets (a 37-day top bucket put a wilder
    # open BELOW a calmer one): log(rest-of-day / ADR) = a + b log(ratio), quantiles from the
    # residuals; b floored at 0 so a wider open never forecasts a narrower day; the ratio
    # clamped to the 2.5-97.5% seen so a freak open is not extrapolated.
    table = {}
    for hm in TABLE_AT:
        g = P[(P["t"] == hm) & (P["ratio"] > 0) & (P["ra"] > 0)].dropna(subset=["ratio"])
        x, y = np.log(g["ratio"].to_numpy(float)), np.log(g["ra"].to_numpy(float))
        b, a = np.polyfit(x, y, 1)
        b = max(float(b), 0.0)
        a = float(np.mean(y - b * x))
        res = y - (a + b * x)
        table[hm] = dict(a=a, b=b, r50=float(np.quantile(res, 0.5)),
                         r80=float(np.quantile(res, 0.8)), n=int(len(g)),
                         x_lo=float(np.quantile(x, 0.025)), x_hi=float(np.quantile(x, 0.975)),
                         all50=float(g["ra"].quantile(0.5)), all80=float(g["ra"].quantile(0.8)))
    return dict(normal=normal, table=table)


def predict(cal: dict, code: str, hm: str, rs: float):
    from eqbtst.index_fno import or_predict
    return or_predict(cal, code, hm, rs)


def pinball(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def oos(P: pd.DataFrame) -> dict:
    days = sorted(P["day"].unique())
    cut = days[len(days) // 2]
    cal = fit(P[P["day"] < cut])
    test = P[(P["day"] >= cut) & P["t"].isin(TABLE_AT)]
    out = {}
    for hm, g in test.groupby("t"):
        pr = [predict(cal, c, hm, rs) for c, rs in zip(g["code"], g["rs"])]
        ok = [p is not None for p in pr]
        g = g[ok]
        pr = [p for p in pr if p is not None]
        if len(g) < 20:
            continue
        ratio = np.array([p[0] for p in pr])
        q50 = np.array([p[1] for p in pr])
        q80 = np.array([p[2] for p in pr])
        y = g["ra"].to_numpy(float)
        base50, base80 = cal["table"][hm]["all50"], cal["table"][hm]["all80"]
        # day-level IC: average the four indices of a day first (they share one market)
        dd = pd.DataFrame(dict(day=g["day"].values, x=ratio, y=y)).groupby("day").mean()
        ic = float(np.corrcoef(dd["x"].rank(), dd["y"].rank())[0, 1])
        out[hm] = dict(n=int(len(g)), days=int(len(dd)), ic_day=ic,
                       cover50=float(np.mean(y <= q50)), cover80=float(np.mean(y <= q80)),
                       pin50=pinball(y, q50, .5), pin50_base=pinball(y, base50, .5),
                       pin80=pinball(y, q80, .8), pin80_base=pinball(y, base80, .8))
    return dict(cut=cut, by_time=out)


def main():
    adr = dcm_adr()
    P = build_panel(adr)
    print(f"panel {len(P):,} rows, {P['day'].nunique()} days, {sorted(P['code'].unique())}")
    check = oos(P)
    print(f"out of sample: fit before {check['cut']}, judged on the days from it")
    for hm, r in check["by_time"].items():
        print(f"  {hm}: n {r['n']:3d} ({r['days']} days)  day-IC {r['ic_day']:+.2f}  "
              f"q50 covers {r['cover50']:.0%}  q80 covers {r['cover80']:.0%}  "
              f"pinball50 {r['pin50']:.3f} vs {r['pin50_base']:.3f}  "
              f"pinball80 {r['pin80']:.3f} vs {r['pin80_base']:.3f}")
    cal = fit(P)
    cal.update(adr_n=ADR_N, oos=check, days=int(P["day"].nunique()),
               first=str(P["day"].min()), last=str(P["day"].max()),
               adr_fallback={c: float(np.nanmedian(list(v.values()))) for c, v in adr.items()},
               method="range so far = max/min of (open, 1-min closes); units = ADR(5 DCM "
                      "sessions before the day); table pooled over 4 indices")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cal, indent=1, default=float), encoding="utf-8")
    print(f"wrote {OUT}")
    for hm in ("09:30", "09:45", "10:00"):
        tb = cal["table"][hm]
        print(f"  {hm}: n {tb['n']} slope {tb['b']:.2f} | rest of day / ADR at ratio 0.5, 1, "
              "2: " + ", ".join(
                  "{:.2f}/{:.2f}".format(*or_predict(cal, "NIFTY", hm, x * cal["normal"]["NIFTY"][hm])[1:])
                  for x in (0.5, 1, 2)) + "  (q50/q80)")


if __name__ == "__main__":
    main()
