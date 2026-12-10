"""
index_fno_fyers.py — import Tradebot's Fyers option-chain capture (Jun–Nov 2026, before this
page logged NSE's own chain from 9 Nov 2026) as Index F&O session logs, so those sessions
can be opened and studied on the page like any logged day.

    python -m eqbtst.index_fno_fyers import 2026-11-05 2026-11-06     # given days
    python -m eqbtst.index_fno_fyers import-range 2026-06-22 2026-11-06 [--force] [--no-score]
    python -m eqbtst.index_fno_fyers remove                           # delete every imported log

Live capture never uses this.

SOURCE  Tradebot/data/intraday/live/<day>_chain_snapshots.parquet (the VM's Fyers capture,
        pulled home by eod_sync) + <day>_candles.parquet (index level).

WHAT IS CONVERTED, AND HOW IT DIFFERS FROM NSE'S CHAIN (checked 6 Nov + 9 Dec 2026)
  * OI, change in OI and volume are SHARES in Fyers; divided by the lot (65 / 30 / 60 / 120
    all through Jun–Nov 2026: the GCD of every day's OI says so). Timestamps are UTC → IST.
    Snapshots before 09:15 are dropped: the 09:14 one carries the previous day's volume and
    rounded OI (the only non-whole-lot values from July on).
  * The chain is the NEAREST expiry only (Tradebot's expiry column is a 0 / 1 marker). Which
    expiry it is, is decided by matching the last snapshot's OI to NSE's bhavcopy for the
    nearest two listed expiries — the closer one wins; neither within IMPORT_MAX_OI_GAP → the
    index-day is skipped (an expiry-day afternoon can switch the feed to the next one).
  * One IV per strike (call = put) — Fyers' model, kept as the 'NSE IV' field; the page's own
    IV is recomputed from last prices (no bid/ask in Fyers' chain).
  * 51 strikes per snapshot (ATM ±25 on the listed gap; 17 before 22 Jun — not imported).
    Max pain and whole-chain PCR cover those strikes only.
  * Readings every ~30 s; thinned to one per IMPORT_THIN_S (NSE's own log reads ~once a
    minute), so a joined window or a block's wick means the same on both sources.
  * NO INDEX FUTURES. Fyers serves no intraday futures OI; Tradebot's futures_oi rows are NSE's
    per-UNDERLYING figure (options included: Nifty 11.6M vs 16.3M shares on the July future),
    and the futures chart is built on OI. Price alone would draw build-up / covering that was
    never seen, so nothing is written; the page says so on those days.

REFUSED (reported, nothing written)
  * days NSE did not trade (Saturday files exist: a frozen feed, 2 distinct chains all day);
  * index-days whose in-session OI is not whole lots on > IMPORT_MAX_BAD_LOTS of rows (22–30
    Jun Nifty: many strikes stuck at the previous day's rounded figure all session);
  * a day that already has a real NSE log (never overwritten; --force does not change that).

Every row carries "src": "fyers"; the page names the source on those days. After an import
the finished days' coverage and expiry lists are cached and the scorecard graded here, in
this process — the capture job would otherwise grade 100+ new index-days at its start-up,
inside the live app.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import index_fno as f

TRADEBOT_LIVE = Path(r"D:\Python Projects\Tradebot\data\intraday\live")
CODE = {"NSE:NIFTY50-INDEX": "NIFTY", "NSE:NIFTYBANK-INDEX": "BANKNIFTY",
        "NSE:FINNIFTY-INDEX": "FINNIFTY", "NSE:MIDCPNIFTY-INDEX": "MIDCPNIFTY"}
LOTS = dict(f.LOT_FALLBACK)
IMPORT_THIN_S = 55.0            # keep a reading only this long after the last one kept
IMPORT_MAX_BAD_LOTS = 0.01      # share of in-session OI values allowed off whole lots
IMPORT_MAX_OI_GAP = 15.0        # % the last snapshot's OI may sit off the bhavcopy's
REPORT_FILE = "import_fyers_report.json"


def _expiries(code: str, day: dt.date) -> list:
    """NSE's listed option expiries on `day`, nearest first (empty: NSE did not trade it)."""
    from . import data
    with data._connect() as c:
        r = c.execute("""select distinct expiry_date from fno_bhavcopy where trade_date = ?
                         and symbol = ? and instrument = 'OPTIDX' and expiry_date >= ?
                         order by 1""", [day, code, day]).fetchall()
    return [pd.Timestamp(x[0]).date() for x in r]


def _nearest_expiry(code: str, day: dt.date):
    e = _expiries(code, day)
    return e[0] if e else None


def _prev_day(code: str, day: dt.date):
    """The session before `day` in NSE's bhavcopy (None: none on file)."""
    from . import data
    with data._connect() as c:
        r = c.execute("""select max(trade_date) from fno_bhavcopy where trade_date < ?
                         and symbol = ? and instrument = 'OPTIDX'""", [day, code]).fetchone()
    return pd.Timestamp(r[0]).date() if r and r[0] else None


def _official(code: str, day: dt.date, expiry: dt.date) -> pd.DataFrame:
    from . import data
    with data._connect() as c:
        return c.execute("""select strike_price k, option_type s, open_interest oi, chg_in_oi doi
                            from fno_bhavcopy where trade_date = ? and symbol = ?
                            and instrument = 'OPTIDX' and expiry_date = ?""",
                         [day, code, expiry]).df()


def oi_gap(snap: pd.DataFrame, off: pd.DataFrame, base: bool = False) -> float | None:
    """% the snapshot's OI (shares, strikes in both) sits off the bhavcopy's for one expiry.
    base=True compares OI − change (yesterday's close as the feed counts it) instead."""
    if snap.empty or off is None or off.empty:
        return None
    v = snap["oi"] - snap["oich"] if base else snap["oi"]
    a = snap.assign(k=snap["strike"].astype(float), s=snap["side"], v=v).set_index(["k", "s"])["v"]
    b = off.assign(k=off["k"].astype(float)).set_index(["k", "s"])["oi"]
    both = a.index.intersection(b.index)
    tot = float(b.loc[both].sum())
    return round((float(a.loc[both].sum()) / tot - 1) * 100, 2) if tot > 0 else None


def pick_expiry(code: str, day: dt.date, first: pd.DataFrame, cands: list) -> tuple:
    """(expiry, gap %) — of the nearest two listed expiries, the one whose PREVIOUS session's
    official OI the first snapshot's OI − change matches best (yesterday's close, which the
    feed counts from — exact to rounding; the last snapshot vs the evening file is not a
    test: on expiry day OI collapses into the close, Nifty 27 Oct 2026 −67%).
    (None, gaps) when neither is within IMPORT_MAX_OI_GAP."""
    gaps = {}
    prev = _prev_day(code, day)
    for e in cands[:2]:
        if prev is None:
            break
        g = oi_gap(first, _official(code, prev, e), base=True)
        if g is not None:
            gaps[e] = g
    if not gaps:
        return (cands[0] if cands else None), None          # no bhavcopy rows to judge by
    e = min(gaps, key=lambda x: abs(gaps[x]))
    return (e, gaps[e]) if abs(gaps[e]) <= IMPORT_MAX_OI_GAP else (None, gaps)


def thin(stamps: list, every: float = IMPORT_THIN_S) -> list:
    """The stamps kept: the first, then each one at least `every` seconds after the last kept."""
    out, last = [], None
    for t in sorted(stamps):
        if last is None or (t - last).total_seconds() >= every:
            out.append(t)
            last = t
    return out


def _spot(cd: pd.DataFrame, sym: str) -> pd.DataFrame:
    """The index level over the day from Tradebot's candles: 1-second closes, else 1-minute."""
    s = cd[cd["symbol"] == sym]
    for res in ("1sec", "1min"):
        x = s[s["resolution"] == res]
        if len(x):
            return x.sort_values("t")[["t", "close"]]
    return pd.DataFrame(columns=["t", "close"])


def convert_day(day: dt.date, src: Path = TRADEBOT_LIVE) -> dict:
    """{"rows": {code: [rows]}, "report": {code: {...}}} in index_fno's log format. An index
    refused for the day has no rows entry and a 'skipped' reason in its report."""
    out, report = {}, {}
    p = src / f"{day}_chain_snapshots.parquet"
    if not p.exists():
        return {"rows": out, "report": {"*": {"skipped": "no chain file"}}}
    ch = pd.read_parquet(p)
    if ch.empty:
        return {"rows": out, "report": {"*": {"skipped": "empty chain file"}}}
    ch["t"] = ch["ts"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.floor("s")
    ch = ch[ch["t"].dt.date == day]                          # a file holds its own day only
    # two writers (VM + laptop) can store the same snapshot twice: the last one stands
    ch = ch.drop_duplicates(["symbol", "t", "strike", "side"], keep="last")
    cp = src / f"{day}_candles.parquet"
    cd = pd.read_parquet(cp) if cp.exists() else pd.DataFrame(
        columns=["ts", "symbol", "resolution", "close"])
    cd["t"] = pd.to_datetime(cd["ts"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    for sym, g in ch.groupby("symbol"):
        code = CODE.get(sym)
        if not code:
            continue
        lot = LOTS[code]
        rep = report.setdefault(code, {})
        cands = _expiries(code, day)
        if not cands:
            rep["skipped"] = "NSE did not trade this day (no bhavcopy) — a frozen feed"
            continue
        sess = g[(g["t"].dt.time >= dt.time(9, 15)) & (g["t"].dt.time <= dt.time(15, 30))]
        if sess.empty:
            rep["skipped"] = "no snapshot inside 09:15-15:30"
            continue
        live_oi = sess["oi"][sess["oi"] > 0]
        bad = float(((live_oi % lot) != 0).mean()) if len(live_oi) else 0.0
        rep["not_whole_lots_pct"] = round(bad * 100, 2)
        if bad > IMPORT_MAX_BAD_LOTS:
            rep["skipped"] = (f"{bad:.1%} of in-session OI is not whole lots of {lot}: strikes "
                              "stuck at the previous day's rounded figure")
            continue
        first = sess[sess["t"] == sess["t"].min()]
        expiry, gap = pick_expiry(code, day, first, cands)
        if expiry is None:
            rep["skipped"] = ("the chain's yesterday OI matches no listed expiry's bhavcopy: "
                              + json.dumps({str(k): v for k, v in (gap or {}).items()}))
            continue
        rep["expiry"], rep["base_vs_prev_official_pct"] = str(expiry), gap
        last = sess[sess["t"] == sess["t"].max()]
        # report only: live OI runs high vs the evening file, and collapses on expiry day
        rep["last_vs_official_pct"] = oi_gap(last, _official(code, day, expiry))
        if expiry != cands[0]:
            rep["note"] = f"feed served {expiry}, not the nearest {cands[0]}"
        spot = _spot(cd, sym)
        # the day's OPEN, as the live writer stores it: NSE's official index open (DCM's
        # end-of-day file), else the first 09:15 candle
        o, os_ = f._dcm_open(code, day), "nse-eod"
        if not o:
            c915 = spot[spot["t"] >= pd.Timestamp(f"{day} 09:15")]
            o, os_ = (float(c915["close"].iloc[0]), "candle") if len(c915) else (None, None)
        rows, last_fp = [], None
        kept = thin([pd.Timestamp(t) for t in sess["t"].unique()])
        by_t = dict(tuple(sess.groupby("t")))
        st_t, st_v = spot["t"].values, spot["close"].values
        for t in kept:
            j = np.searchsorted(st_t, np.datetime64(t), side="right") - 1
            u = float(st_v[j]) if j >= 0 else None
            if not u:
                continue
            x = by_t[t]
            ce, pe = {}, {}
            for r in x.itertuples():
                # oich is measured against Fyers' rounded 09:14 figure (not a whole lot):
                # rounding to whole contracts costs < 1 contract per strike
                v = (r.ltp if r.ltp > 0 else None, r.ltpch, r.oi / lot, float(round(r.oich / lot)),
                     r.volume / lot, r.iv if r.iv > 0 else None, None, None)
                (ce if r.side == "CE" else pe)[float(r.strike)] = v
            both = sorted(set(ce) & set(pe))
            if len(both) < f.MIN_STRIKES:
                continue
            tt = t.to_pydatetime()
            tot = [sum(v[2] for v in ce.values()), sum(v[4] for v in ce.values()),
                   sum(v[2] for v in pe.values()), sum(v[4] for v in pe.values())]
            chain = dict(ts=tt, spot=u, expiry=expiry, ce=ce, pe=pe, strikes=both, tot=tot,
                         mp=f.chain_mp(ce, pe, u), fetched=tt)
            row = f.compact(chain, anchor=o)
            if o:
                row["o"], row["os"] = o, os_
            row.update(f.model_iv(row, expiry, tt) or {"v": []})
            fp = f._fp(row)
            if fp == last_fp:                    # a frozen feed: the same chain again
                continue
            last_fp = fp
            row["src"] = "fyers"
            rows.append(row)
        if not rows:
            rep["skipped"] = "no usable snapshot (no index level / too few strikes)"
            continue
        out[code] = rows
        rep.update(rows=len(rows), first=rows[0]["t"][11:19], last=rows[-1]["t"][11:19])
        # the last row's change-on-the-day vs the official bhavcopy that evening, on the ladder
        off = _official(code, day, expiry)
        lce, lpe = f.row_sides(rows[-1])
        ks = f.window(sorted(set(lce) & set(lpe)), rows[-1]["a"], f.BAND)
        agree = []
        for q in off.itertuples():
            d = (lce if q.s == "CE" else lpe).get(float(q.k))
            if d and float(q.k) in ks and d["doi"] and q.doi:
                agree.append(np.sign(d["doi"]) == np.sign(q.doi))
        rep["sign_vs_official_pct"] = round(float(np.mean(agree)) * 100, 1) if agree else None
    return {"rows": out, "report": report}


def _has_nse(code: str, day: dt.date) -> bool:
    p = f._path("chain", code, day)
    if not (p.exists() or p.with_suffix(".jsonl.gz").exists()):
        return False
    return any(r.get("src") != "fyers" for r in f.im._load_jsonl(p))


def _write(code: str, day: dt.date, rows: list) -> Path:
    """gzip, read back before it replaces anything (as compress_old_logs does)."""
    p = f._path("chain", code, day)
    gz = p.with_suffix(".jsonl.gz")
    raw = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
    tmp = gz.with_suffix(".gz.tmp")
    with gzip.open(tmp, "wb") as fh:
        fh.write(raw)
    with gzip.open(tmp, "rb") as back:
        if back.read() != raw:
            tmp.unlink()
            raise OSError(f"read-back differs: {gz.name}")
    tmp.replace(gz)
    if p.exists():                                # an older plain import of the same day
        p.unlink()
    return gz


def import_days(days: list, force: bool = False, src: Path = TRADEBOT_LIVE,
                log=print) -> dict:
    """Convert and write each day. A day with a real NSE log is never touched; an earlier
    import is replaced only with force (so a re-run is cheap and changes nothing)."""
    rep = {}
    for day in days:
        t0 = time.time()
        res = convert_day(day, src)
        for code, rows in res["rows"].items():
            r = res["report"][code]
            if _has_nse(code, day):
                r["skipped"] = "a real NSE log exists for this day (never overwritten)"
                continue
            p = f._path("chain", code, day)
            if (p.exists() or p.with_suffix(".jsonl.gz").exists()) and not force:
                r["skipped"] = "already imported (use --force to redo)"
                continue
            f.DATA_DIR.mkdir(parents=True, exist_ok=True)
            _write(code, day, rows)
            r["written"] = True
            f._READ.pop(p, None)
            try:                                  # cache what the page asks of every day
                f.day_coverage(code, day)
                f.logged_expiries(code, day)
            except Exception as exc:                         # noqa: BLE001 - caches are extra
                r["cache_error"] = f"{type(exc).__name__}: {exc}"
        rep[str(day)] = res["report"]
        done = [c for c, x in res["report"].items() if x.get("written")]
        log(f"{day}  {time.time() - t0:5.1f}s  written: {', '.join(done) or '—'}"
            + "".join(f"\n    {c}: {x['skipped']}" for c, x in res["report"].items()
                      if x.get("skipped")))
    f._READ.clear()
    return rep


def import_range(a: dt.date, b: dt.date, force: bool = False, score: bool = True,
                 src: Path = TRADEBOT_LIVE, log=print) -> dict:
    """Every day from a to b that has a chain file; the report is saved next to the logs."""
    days = sorted(dt.date.fromisoformat(p.name[:10]) for p in src.glob("*_chain_snapshots.parquet")
                  if p.name[:10].count("-") == 2 and a.isoformat() <= p.name[:10] <= b.isoformat())
    rep = import_days(days, force=force, src=src, log=log)
    try:
        old = json.loads((f.DATA_DIR / REPORT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    old.update(rep)
    (f.DATA_DIR / REPORT_FILE).write_text(json.dumps(old, indent=1, sort_keys=True),
                                          encoding="utf-8")
    if score:
        # here, not in the capture job's start-up thread inside the live app
        from . import index_scorecard
        t0 = time.time()
        n = index_scorecard.score_all()
        log(f"scorecard: graded {n} day-expiry log(s) in {time.time() - t0:.0f}s")
    return rep


def remove() -> int:
    """Delete every log made only of imported rows. A log with any NSE row is left alone."""
    n = 0
    for p in list(f.DATA_DIR.glob("chain_*_????????.jsonl")) + list(
            f.DATA_DIR.glob("chain_*_????????.jsonl.gz")):
        rows = f.im._load_jsonl(p.with_suffix("") if p.suffix == ".gz" else p)
        if rows and all(r.get("src") == "fyers" for r in rows):
            p.unlink()
            n += 1
    f._READ.clear()
    return n


if __name__ == "__main__":
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    force = "--force" in sys.argv
    if len(sys.argv) > 1 and sys.argv[1] == "import":
        print(json.dumps(import_days([dt.date.fromisoformat(d) for d in args], force=force),
                         indent=1))
    elif len(sys.argv) > 1 and sys.argv[1] == "import-range" and len(args) == 2:
        import_range(dt.date.fromisoformat(args[0]), dt.date.fromisoformat(args[1]),
                     force=force, score="--no-score" not in sys.argv)
    elif len(sys.argv) > 1 and sys.argv[1] == "remove":
        print(f"removed {remove()} imported log file(s)")
    else:
        print(__doc__)
