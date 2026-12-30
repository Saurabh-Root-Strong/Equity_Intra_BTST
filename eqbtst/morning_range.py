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
K80, GAP_K = 1.15, 1.2
USUAL = 0.36                                 # median reach up, and down, in the same unit
LOOK, MIN_BARS = pd.Timedelta(hours=2), 6    # of 5-minute IV reads
IV_AGE = pd.Timedelta(minutes=30)
_LAST: dict = {}                             # (index, session) -> its range as at the close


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
    return {"u": u, "t": t_u, "lo": u * (1 - K80 * s), "hi": u * (1 + K80 * s), "usual": USUAL * s * u, "iv": iv, "day": nxt}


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
    return for_page(code, day, path, b, max(pd.Timestamp(now), path[-1][0]) if path else now)


def at_close(code: str, day: dt.date) -> dict:
    """The range for the morning of `day`, as it stood at the end of the session before. {} when that one is not logged."""
    from . import index_mgmt as im
    im._dcm()
    prev = im._prev_session(day)
    if (code, prev) not in _LAST:
        path, b = from_logs(code, prev)
        r = read(path, b, prev, day, path[-1][0]) if path else {}
        if "lo" not in r:
            return {}                                        # not kept: the log may still be loading
        _LAST[(code, prev)] = r
    return _LAST[(code, prev)]


def for_page(code: str, day: dt.date, path: list, b, t) -> dict:
    """What the table's head shows at t."""
    if pd.Timestamp(t).time() <= TILL:
        r = at_close(code, day)
        if "lo" in r:
            us = [u for x, u in path if x.time() <= TILL]
            r = {**r, "now": True, "left": bool(us) and (max(us) > r["hi"] or min(us) < r["lo"])}
        return r
    return read(path, b, day, next_session(day), t) if pd.Timestamp(t).time() >= FROM else {}


def line(r: dict, index: str = "") -> str:
    """'Likely range next morning, till 10:30 (Thu 31 Dec): 24,932 – 25,364 · 80 in 100'; '' when there is nothing to say.
    index = its name, for a table that is not the index's own."""
    if not r:
        return ""
    name = f"{index + ' likely' if index else 'Likely'} range {'this' if r.get('now') else 'next'} morning, till {TILL:%H:%M} ({r['day']:%a %d %b})"
    if "why" in r:
        return f"{name}: not shown, {r['why']}"
    return (f"{name}: <b style='font-size:1.05rem;white-space:nowrap'>{r['lo']:,.0f} – {r['hi']:,.0f}</b> "
            f"<span style='opacity:.75;white-space:nowrap'>80 in 100</span>"
            + (" · <b style='color:#ffb74d'>already went outside</b>" if r.get("left") else ""))


def head(r: dict, index: str = "") -> str:
    """The line with its hover box, for horizon_ladder.table(top_line=)."""
    from . import horizon_ladder as hl
    return hl.tip_box(line(r, index) + (hl.IC if "lo" in r else ""), card(r)) if r else ""


def card(r: dict) -> str:
    """Its hover box."""
    if "lo" not in r:
        return ""
    return (f"<div>About 80 mornings in 100 stay inside; 1 in 5 goes outside.</div>"
            f"<div>Usual morning: up {r['usual']:,.0f} and down {r['usual']:,.0f} points from {r['u']:,.0f}.</div>"
            f"<div>From the index at {r['t']:%H:%M} and option volatility of the last 2 hours ({r['iv']:.1f}%).</div>"
            "<div>No side: calls and puts added in the last hour did not tell up or down.</div>")
