"""Index Management: a bucket's options cut into the ATM side and the OTM side (user, 30 Dec 2026: 'for index
management as well'). It describes; the badge still follows ALL strikes (bucket_horizon.opt_reads).

Per STOCK, at the stock's own price: ATM = the listed strike nearest it and 1 either side, calls and puts; OTM = the next
2 calls above and the next 2 puts below. Then added over the bucket in rupees (contracts x lot x share price).

SOURCE. The OI log's per-contract record ('o': side, strike, expiry, …, change since yesterday's close), written about
every 10 minutes, so a window is measured between the two records nearest its ends; their real times are on the hover.
A contract missing from a record has not changed since yesterday (the writer skips zeros; the strikes of a record add up
to the stock's totals exactly, 0 of 75 stocks off on 30 Dec 2026). Each strike's open contracts = the archive's figure at
yesterday's close + that change.
"""
from __future__ import annotations

import datetime as dt
import time

import numpy as np
import pandas as pd

SIDE_LINE = 2.0         # a side's 'needs' = this x the total's. The two sides hold 34% of the option book, near the price, where
                        # most of the day's trading is. 30 Dec 2026, 8 days from Nov-Dec x 4 indices, the line set before any
                        # outcome was looked at: Neutral 10-25 in 100 (total 15-25); the badge has one of them on its side 83-96
                        # in 100, neither 3-16 (far and in-the-money strikes are in the total only)
RETRY_S = 60.0
OLD_MIN = 25            # a record older than this against the page's time says nothing about 'now'
SLACK = 0.5             # the record at the window's far end may miss it by at most half the window
_BASE: dict = {}
_FAILED = [0.0]
_DONE: dict = {}


def strike_base(symbols, day: dt.date) -> dict:
    """{symbol: {(leg, strike, expiry iso): shares open at the last archived close before `day`}}. {} when unread."""
    key = (day, tuple(sorted(symbols)))
    if key in _BASE:
        return _BASE[key]
    if time.time() - _FAILED[0] < RETRY_S:                   # a busy archive is not asked again at every redraw
        return {}
    out: dict = {}
    try:
        from . import data
        with data._connect() as c:
            prev = c.execute("select max(trade_date) from fno_bhavcopy where trade_date < ? and trade_date >= ?",
                             [day, day - dt.timedelta(days=12)]).fetchone()[0]
            if prev is None:
                return out
            df = c.execute(f"""select symbol, option_type, strike_price, expiry_date, sum(open_interest) oi
                from fno_bhavcopy where trade_date = ? and expiry_date >= ? and open_interest > 0
                  and instrument = 'OPTSTK' and symbol in ({','.join('?' * len(key[1]))}) group by 1, 2, 3, 4""",
                           [prev, day, *key[1]]).df()
        exp = pd.to_datetime(df["expiry_date"]).dt.strftime("%Y-%m-%d")
        for s, o, k, e, oi in zip(df["symbol"], df["option_type"], df["strike_price"], exp, df["oi"]):
            out.setdefault(s, {})[(str(o)[0], float(k), e)] = float(oi)
        if out:
            if len(_BASE) > 12:
                _BASE.clear()
            _BASE[key] = out
    except Exception:                                        # noqa: BLE001 - a busy archive: the cell shows the total alone
        _FAILED[0] = time.time()
        return {}
    return out


def records(tape: list | None) -> list:
    """[(time, log entry)] of the per-contract records, oldest first."""
    return [(pd.Timestamp(e["t"]).tz_localize(None), e) for e in tape or [] if e.get("o")]


def _pick(recs: list, target) -> int | None:
    return min(range(len(recs)), key=lambda i: abs(recs[i][0] - target)) if recs else None


def zones(strikes, spot: float) -> dict | None:
    """{('atm','C'): strikes, …} around the stock's price on ITS listed strikes; None without 3 either side."""
    ks = sorted(strikes)
    if len(ks) < 7 or not spot or not np.isfinite(spot):
        return None
    i = min(range(len(ks)), key=lambda j: (abs(ks[j] - spot), ks[j]))
    if i < 3 or i + 3 >= len(ks):
        return None
    atm = set(ks[i - 1:i + 2])
    return {("atm", "C"): atm, ("atm", "P"): atm, ("otm", "C"): set(ks[i + 2:i + 4]), ("otm", "P"): set(ks[i - 3:i - 1])}


def read(recs: list, base: dict, lots: dict, mem: list, now, mins: float | None) -> dict | None:
    """The bucket's two sides. mins = the window (None = since yesterday's close); lots =
    {stock: {expiry: lot}}, the page's own map: a month picked on the page is the only expiry in it.
    {atm: (puts − calls added, open), otm: …, c/p per side, t1, t0, mins, n, of} in ₹ Cr; None when not readable."""
    if not recs or not base or now is None:
        return None
    now = pd.Timestamp(now)
    recs = [r for r in recs if r[0] <= now]
    if not recs or now - recs[-1][0] > pd.Timedelta(minutes=OLD_MIN):
        return None
    t1, e1 = recs[-1]
    t0 = e0 = None
    if mins is not None:
        i = _pick(recs[:-1], t1 - pd.Timedelta(minutes=mins))
        if i is None:
            return None
        t0, e0 = recs[i]
        if abs((t1 - t0).total_seconds() / 60 - mins) > SLACK * mins:
            return None
    tot = {(z, x): 0.0 for z in ("atm", "otm") for x in ("C", "P", "oi")}
    n = 0
    for s in mem:
        rows, x, b, lot = e1["o"].get(s), (e1.get("x") or {}).get(s) or {}, base.get(s), lots.get(s) or {}
        if rows is None or not b or not x.get("S") or (e0 is not None and s not in e0["o"]):
            continue
        now_ = {(r[0], float(r[1]), r[2]): r[5] for r in rows}
        was = {(r[0], float(r[1]), r[2]): r[5] for r in e0["o"][s]} if e0 is not None else {}
        live = [q for q in {*b, *now_} if q[2] in lot]
        near = min((q[2] for q in live), default=None)
        z = zones({q[1] for q in live if q[2] == near}, float(x["S"]))
        if z is None:
            continue
        n += 1
        px = float(x["S"]) / 1e7
        for q in live:
            for side in ("atm", "otm"):
                if q[1] in z[side, q[0]]:
                    d = (now_.get(q, 0.0) - was.get(q, 0.0)) * lot[q[2]]
                    tot[side, q[0]] += d * px
                    tot[side, "oi"] += max(b.get(q, 0.0) + now_.get(q, 0.0) * lot[q[2]], 0.0) * px
    if not n or n < len(mem) / 2:
        return None
    out = {side: (tot[side, "P"] - tot[side, "C"], tot[side, "oi"]) for side in ("atm", "otm")}
    if not all(v[1] > 0 for v in out.values()):
        return None
    return {**out, "legs": tot, "t1": t1, "t0": t0, "mins": None if t0 is None else (t1 - t0).total_seconds() / 60,
            "n": n, "of": len(mem)}


def reader(tape: list | None, book: dict, mem: list, now, key: tuple):
    """mins -> read(), for one bucket of one page view. Kept until the log grows: the page redraws every 15 seconds."""
    recs = records(tape)
    if not recs or now is None:
        return lambda mins: None
    key = (*key, tuple(mem), recs[-1][0], len(recs))

    def get(mins):
        k = (*key, mins, pd.Timestamp(now) - recs[-1][0] > pd.Timedelta(minutes=OLD_MIN))
        if k not in _DONE:
            try:
                base = strike_base(mem, key[1])
                got = read(recs, base, {s: (v or {}).get("lots") for s, v in (book.get("last") or {}).items()}, mem, now, mins)
            except Exception:                                # noqa: BLE001 - the cell falls back to the total
                return None
            if not base:
                return None                                  # not kept: the archive may answer next time
            if len(_DONE) > 200:
                _DONE.clear()
            _DONE[k] = got
        return _DONE[k]
    return get
