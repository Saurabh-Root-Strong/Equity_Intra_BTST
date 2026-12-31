"""Likely range of the next morning, 09:15–10:30 — one line at the head of the horizon table, and of Index
Management's first bucket table (user, 30 Dec 2026: "most
probable range based on data in last 1-2 hr, tomorrow morning till 10:30").

    range = index now ± 1.15 × (median ATM IV of the last 2 hours ÷ √252), × 1.2 when a weekend or holiday lies between.

Shown from 14:00 (user, 30 Dec 2026), and again on the morning itself until 10:30, as it stood at the close before.

MEASURED 30 Dec 2026, 4 indices, 114 dates (22 Jun–29 Dec 2026), read at 14:30 / 15:00 / 15:15 / 15:30, target = the
furthest the index went from there, either way, by 10:30 next session. Re-fitted every 7 sessions, tested on the next 7
(65 dates): held 82 in 100 (± 4 over dates), 79–84 by the hour, Bank Nifty 79, Midcap 88. Without the 1.2, mornings
after a weekend held only 75. On the contract's last day it is too wide (92).
Read at 14:00 the same rule held 80 (Nifty 76, the others 80–83).
TWO WIDTHS, AND LIVE FROM 09:45 (user, 31 Dec 2026: "you give much wider range"). A morning's own high to low is
only about 30% of the 80-in-100 band, so the line leads with the narrower 0.70 band: half of mornings stay in it (48 / 51
by halves of the dates; 1.15: 80 / 84). From 09:45 the range is read again from the index now and the time left to
10:30 (live()); the yardstick is the option volatility, raised when the morning's own 5-minute swings are larger.
THE BASE is the index until the bell, then NSE's official close (user, 31 Dec 2026: 30 Dec closed 25,078.65, the 15:29
index was 25,148). 87 dates since the closing auction: both bases held 84; where the two were far apart 89 against 78
(9 cases, 5 dates: a lean). The next open keeps the auction's jump. Stored prints from 15:37 on equalled NSE's final
figure 272 times in 272.
Tried and left out, no better on unseen days: the range of the last 1 h, last 2 h or the day, the last 20 mornings' size.
It names NO side: puts − calls added in the last hour (total, ATM, OTM) picked the morning's side 46–52 in 100; the
index's own last 1–2 hours 50–53.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import close_range as cr
from . import fut_outlook as fo

FROM, TILL = dt.time(14, 0), dt.time(10, 30)
K80, K50, GAP_K = 1.15, 0.70, 1.2
# replayed on 115 mornings (Dec 2026): the narrow live band held 53 in 100, the wide one 84
LIVE_FROM, LIVE80, LIVE50 = dt.time(9, 45), 1.18, 0.78
USUAL = 0.36                                 # median reach up, and down, in the same unit
LOOK, MIN_BARS = pd.Timedelta(hours=2), 6    # of 5-minute IV reads
IV_AGE = pd.Timedelta(minutes=30)
FINAL = "15:37"                              # earliest stamp of a print that carries the official close
JUMP_OK = 0.02                               # further than this from the last reading = a bad print
_LAST: dict = {}                             # (index, session) -> its range from the official close


def next_session(day: dt.date) -> dt.date | None:
    from . import index_mgmt as im
    im._dcm()                                                # its holiday calendar
    for i in range(1, 15):
        d = day + dt.timedelta(days=i)
        if d.weekday() < 5 and im._sessions_after(day, d) >= 1:
            return d
    return None


def read(path: list, b: pd.DataFrame | None, day: dt.date, nxt: dt.date | None, t) -> dict:
    """{'u', 't', 'lo', 'hi', 'usual', 'iv', 'day'} for the morning of nxt; {'why', 'day'} when it cannot be said; {}
    before FROM. path = fm.index_path(), b = the options bars, both already cut at the ⏱ timer."""
    t = pd.Timestamp(t)
    if t.time() < FROM or nxt is None:
        return {}
    if not path or (t - path[-1][0]).total_seconds() / 60 >= fo.STALE_MIN:
        return {"why": "no fresh index reading", "day": nxt}
    t_u, u = path[-1]
    x = b[["bar", "atm_iv"]].dropna() if b is not None and "atm_iv" in b else pd.DataFrame({"bar": [], "atm_iv": []})
    x = x[(x["atm_iv"] >= cr.IV_OK[0]) & (x["atm_iv"] <= cr.IV_OK[1])]
    x = x[x["bar"] > t - LOOK] if len(x) else x
    if len(x) < MIN_BARS or x["bar"].iloc[-1] < t - IV_AGE:
        return {"why": "too few option volatility readings", "day": nxt}
    iv = float(x["atm_iv"].median())
    s = iv / 100 / np.sqrt(252) * (GAP_K if (nxt - day).days > 1 else 1.0)
    return {"u": u, "t": t_u, "lo": u * (1 - K80 * s), "hi": u * (1 + K80 * s), "lo5": u * (1 - K50 * s),
            "hi5": u * (1 + K50 * s), "usual": USUAL * s * u, "iv": iv, "day": nxt}


def official(code: str, day: dt.date) -> float | None:
    """The session's official close: the after-bell print, else DCM's row of that very date (never an older one)."""
    from . import index_fno as f
    try:
        L = f.load_close(code, day) or {}
        seen = [(str(x.get("t", "")), x.get(k)) for x, k in
                [(c, "u") for c in (L.get("chain") or {}).values()] + [(L.get("fut") or {}, "s")]]
        seen = [(t, float(v)) for t, v in seen if v and t[:10] == day.isoformat() and t[11:16] >= FINAL]
        if seen:
            return max(seen)[1]
    except (AttributeError, TypeError, ValueError):
        pass
    try:
        from . import data
        with data._connect() as c:
            r = c.execute("select close_val from index_data where trade_date = ? and index_name = ?",
                          [day, f.DCM_INDEX_NAME[code]]).fetchone()
        return float(r[0]) if r and r[0] else None
    except Exception:                                        # noqa: BLE001 - locked archive: the 15:29 index stays the base
        return None


def rebase(r: dict, close: float | None) -> dict:
    """The same width around the official close. Unchanged without one, or when it is too far off to be true."""
    if "lo" not in r or not close or not abs(close / r["u"] - 1) <= JUMP_OK:
        return r
    k = close / r["u"]
    return {**r, "u": close, "lo": r["lo"] * k, "hi": r["hi"] * k, "lo5": r["lo5"] * k, "hi5": r["hi5"] * k,
            "usual": r["usual"] * k, "bell": r["u"]}


def from_logs(code: str, day: dt.date, upto: str | None = None) -> tuple:
    """(index path, options bars) of a session, the same logs the Index F&O page reads, cut at `upto` ('HH:MM')."""
    from . import fno_master as fm
    from . import index_fno as f
    from . import opt_outlook as oo
    OL = oo.rows_for(code, day, oo.history(), upto)[1] or {}
    cut = lambda r: f.rewind(r, upto) if upto and r else r   # noqa: E731
    ch = cut(f.chain_log(code, day, OL["prim"])) if OL.get("prim") else []
    return fm.index_path(ch, cut(f.fut_log(code, day))), OL.get("b")


def for_buckets(code: str, day: dt.date, upto: str | None, now) -> dict:
    """Index Management's: the same range as on Index F&O. now = that page's last reading."""
    if now is None or TILL < pd.Timestamp(now).time() < FROM:
        return {}
    path, b = from_logs(code, day, upto)
    return for_page(code, day, path, b, max(pd.Timestamp(now), path[-1][0]) if path else now, upto)


def at_close(code: str, day: dt.date) -> dict:
    """The range for the morning of `day`, as it stood after the session before. {} when that one is not logged."""
    from . import index_mgmt as im
    im._dcm()
    prev = im._prev_session(day)
    if (code, prev) not in _LAST:
        path, b = from_logs(code, prev)
        r = read(path, b, prev, day, path[-1][0]) if path else {}
        r = rebase(r, official(code, prev) if prev >= cr.SINCE else None)
        if "bell" not in r:
            return r if "lo" in r else {}                    # not kept: a log or the close may still come in
        _LAST[(code, prev)] = r
    return _LAST[(code, prev)]


def live(r: dict, path: list, t) -> dict:
    """The range from the index now to 10:30. {} before 09:45, at 10:30, or when the morning's readings do not carry it."""
    t = pd.Timestamp(t)
    p = [(x, u) for x, u in path if x <= t]
    if "iv" not in r or not LIVE_FROM <= t.time() < TILL or not p or (t - p[-1][0]).total_seconds() / 60 >= fo.STALE_MIN:
        return {}
    b = pd.Series([u for _, u in p], index=pd.DatetimeIndex([x for x, _ in p])).resample("5min").ohlc().dropna()
    if len(b) < MIN_BARS - 1:                                # the log started late: too little of the morning seen
        return {}
    left = max((dt.datetime.combine(t.date(), TILL) - t).total_seconds() / 60, 5.0) / 5
    s = r["iv"] / 100 / np.sqrt(252) * np.sqrt(left / 75)
    own = np.sqrt((np.log(b["high"] / b["low"]) ** 2).mean() / (4 * np.log(2)) * left)     # Parkinson, from its 5-minute bars
    s = float(np.sqrt(s * own)) if own > s else float(s)
    t_u, u = p[-1]
    return {"u": u, "t": t_u, "lo": u * (1 - LIVE80 * s), "hi": u * (1 + LIVE80 * s), "lo5": u * (1 - LIVE50 * s),
            "hi5": u * (1 + LIVE50 * s), "iv": r["iv"], "day": r["day"], "live": True, "wild": bool(own > s)}


def for_page(code: str, day: dt.date, path: list, b, t, upto: str | None = None) -> dict:
    """What the table's head shows at t. upto = the ⏱ timer: as it stood then, so without the official close."""
    if pd.Timestamp(t).time() <= TILL:
        r = at_close(code, day)
        if "lo" in r:
            fresh = live(r, path, t)
            if fresh:
                return fresh
            us = [u for x, u in path if x.time() <= TILL]
            r = {**r, "now": True, "left": bool(us) and (max(us) > r["hi"] or min(us) < r["lo"])}
        return r
    if pd.Timestamp(t).time() < FROM:
        return {}
    r = read(path, b, day, next_session(day), t)
    return r if upto or day < cr.SINCE or "lo" not in r else rebase(r, official(code, day) if _over(day) else None)


def _over(day: dt.date) -> bool:
    now = dt.datetime.now()
    return day < now.date() or (day == now.date() and now.time() >= dt.time(15, 30))


def line(r: dict, index: str = "") -> str:
    """'Likely range next morning, till 10:30 (Thu 31 Dec): 24,943 – 25,214 50 in 100 · 24,856 – 25,301 80 in 100'; '' when there is nothing to say.
    index = its name, for a table that is not the index's own."""
    if not r:
        return ""
    name = f"{index + ' likely' if index else 'Likely'} range {'this' if r.get('now') else 'next'} morning, till {TILL:%H:%M} ({r['day']:%a %d %b})"
    if r.get("live"):
        name = f"{index + ' likely' if index else 'Likely'} range from now ({r['t']:%H:%M}) till {TILL:%H:%M}"
    if "why" in r:
        return f"{name}: not shown, {r['why']}"
    return (f"{name}: <b style='font-size:1.05rem;white-space:nowrap'>{r['lo5']:,.0f} – {r['hi5']:,.0f}</b> "
            f"<span style='opacity:.75;white-space:nowrap'>50 in 100</span> · <span style='white-space:nowrap'>{r['lo']:,.0f} – "
            f"{r['hi']:,.0f}</span> <span style='opacity:.75;white-space:nowrap'>80 in 100</span>"
            + (" · <b style='color:#ffb74d'>already went outside</b>" if r.get("left") else ""))


def head(r: dict, index: str = "") -> str:
    """The line with its hover box, for horizon_ladder.table(top_line=)."""
    from . import horizon_ladder as hl
    return hl.tip_box(line(r, index) + (hl.IC if "lo" in r else ""), card(r)) if r else ""


def card(r: dict) -> str:
    """Its hover box."""
    if "lo" not in r:
        return ""
    if r.get("live"):
        return (f"<div>From {r['u']:,.0f} at {r['t']:%H:%M}: until {TILL:%H:%M} the index stays in the first range about 50 times "
                "in 100, in the second about 80.</div><div>It narrows as the time left runs out.</div>"
                f"<div>From option volatility ({r['iv']:.1f}%) and this morning's own swings.</div><div>No side: up and down are equally likely.</div>")
    return (f"<div>Half of mornings stay in the first range, about 80 in 100 in the second.</div>"
            f"<div>Usual morning: up {r['usual']:,.0f} and down {r['usual']:,.0f} points from {r['u']:,.0f}.</div>"
            + (f"<div>From the official close {r['u']:,.2f} (the index was {r['bell']:,.2f} at {r['t']:%H:%M})" if "bell" in r
               else f"<div>From the index at {r['t']:%H:%M}") + f" and option volatility of the last 2 hours ({r['iv']:.1f}%).</div>"
            "<div>No side: calls and puts added in the last hour did not tell up or down.</div>")
