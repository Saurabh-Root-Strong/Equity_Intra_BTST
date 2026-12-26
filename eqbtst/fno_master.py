"""Shared parts of the Index F&O horizon table (eqbtst/horizon_ladder.py), also used by the bucket tables: the
futures and options rows paired by horizon, the index path of one log, the 'Since HH:MM' line, and the Entry zone /
Exit zone / SL (or Res / Sup) lines.

Until 26 Dec 2026 this file also drew its own box, '🧭 F&O trade horizon'. The user had it removed: the same rows are
in '🪜 Next 15 minutes to 1–2 days', which now carries the day-type line and the zones too. 'To expiry' (a range, not
a side) stays in the options outlook table.

MEASURED 21 Dec 2026: futures and options AGREEING added no edge — next 1–2 h both LONG → the index rose 39 in 100
(46 cases), both SHORT 37; tonight both LONG → next open higher 46 in 100 (71), both SHORT 46 (112); rest of day
47–49 on 24 dates.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from . import call_plan as cp
from . import fut_outlook as fo
from . import half_hour as hh
from . import oi_levels as lvl

ROWS = (  # trade horizon, futures row, options row
    ("Next 1–2 hours", "Next 1–2 hours", "Next 1–2 hours"),
    ("Rest of today", "Rest of today", "Rest of today"),
    ("Tonight → tomorrow's open (BTST)", "Tonight → tomorrow's open (BTST)", "Tonight → tomorrow's open (BTST)"),
    ("Next 1–2 days", "Next 1–2 days (DCM)", "Next 1–2 days (DCM)"),
)
# 5 columns that wrap: a zoomed browser (125–150%) made the shared 980 px floor wider than the box,
# so the table scrolled sideways and its right edge looked cut off (user, 22 Dec 2026)
MIN_PX = 720


def master(frows: list, orows: list) -> list:
    """[{h, fut, opt}] — the two tables' rows paired by trade horizon. Never raises."""
    fby = {r["h"]: r for r in frows or []}
    oby = {r["h"]: r for r in orows or []}
    return [{"h": name, "fut": fby.get(fk), "opt": oby.get(ok)}
            for name, fk, ok in ROWS]


LEVEL_ROWS = {hh.ROW: "1h", "Next 1–2 hours": "2h", "Rest of today": "close"}     # rows that carry zones


def level_lines(lv: dict | None, h: str | None, fz: dict | None = None) -> tuple:
    """(futures, options) Res / Sup lines for the Now cells of a row ('' for rows without levels).
    A failure never takes the table down."""
    if not h:
        return "", ""
    if lv and "err" in lv:
        return "", f"<div style='opacity:.6;font-size:0.76rem'>levels not read: {lv['err']}</div>"
    try:
        ol = lvl.opt_rs(lv, h)
    except Exception as exc:                                 # noqa: BLE001
        ol = f"<div style='opacity:.6;font-size:0.76rem'>levels not read: {type(exc).__name__}</div>"
    try:
        fl = lvl.fut_rs(fz, h, lv)
    except Exception as exc:                                 # noqa: BLE001
        fl = f"<div style='opacity:.6;font-size:0.76rem'>levels not read: {type(exc).__name__}</div>"
    return fl, ol


def index_path(chain: list | None, fut: list | None) -> list:
    """[(time, index level)] of the session from ONE log. The two logs hold the same index, but the
    futures log's clock runs ~30 s behind the options log's (22–23 Dec 2026: Bank Nifty up to 177 pts
    apart at 'the same' second, no bias), so a move is never taken from one log to the other. The
    options log is the denser one; the futures log is used when that one is missing, or stopped /
    started more than STALE_MIN minutes short of it."""
    def path(rows, key):
        out = []
        for r in rows or []:
            try:
                t, u = pd.Timestamp(r["t"]), float(r.get(key) or 0)
            except (KeyError, TypeError, ValueError):
                continue
            if u > 0 and dt.time(9, 15) <= t.time() <= dt.time(15, 30):      # NaN fails u > 0
                out.append((t, u))
        return sorted(out)
    c, f = path(chain, "u"), path(fut, "s")
    if not c or not f:
        return c or f
    lim = pd.Timedelta(minutes=fo.STALE_MIN)
    return f if f[-1][0] - c[-1][0] > lim or c[0][0] - f[0][0] > lim else c


def since_call(r: dict | None, path: list) -> dict | None:
    """The index from the moment the row's stance came on screen (the 'since HH:MM' of its Stance
    cell = when it was CONFIRMED, not backdated to its first read) to the last reading. None when the
    row has no call, a log gap runs now, or nothing was read within STALE_MIN before the call."""
    tr = (r or {}).get("track") or {}
    t0 = tr.get("since")
    if not (r or {}).get("stance") or t0 is None or tr.get("daily") or not path:
        return None
    before = [x for x in path if x[0] <= t0]
    # the two logs' clocks run ~30 s apart: a call on the session's first reading can predate the index log
    if not before and path[0][0] - t0 <= pd.Timedelta(minutes=2):
        before, path = path[:1], path[1:]
    if not before or t0 - before[-1][0] > pd.Timedelta(minutes=fo.STALE_MIN):
        return None
    u0 = before[-1][1]
    after = [x for x in path if x[0] > t0]
    t1, u1 = after[-1] if after else before[-1]
    mv = [u - u0 for _t, u in after] + [0.0]
    return {"t0": t0, "u0": u0, "t1": t1, "u1": u1, "pts": u1 - u0, "pct": (u1 / u0 - 1) * 100,
            "up": max(mv), "dn": min(mv), "stance": r["stance"]}


def since_html(r: dict | None, path: list) -> str:
    """'Since 10:20: ▼ 45 pts (−0.18%) · with the call' — the line under Res / Sup (user, 23 Dec 2026)."""
    m = since_call(r, path)
    if not m:
        return ""
    n = round(m["pts"])
    side = {"LONG": 1, "SHORT": -1}.get(m["stance"], 0)
    mv = (f"<b style='color:{'#a5d6a7' if n > 0 else '#ef9a9a'}'>{'▲' if n > 0 else '▼'} {abs(n):,} pts</b> "
          f"({m['pct']:+.2f}%)" if n else "<b>0 pts</b>")
    # under 0.02% (about 5 Nifty points) = no move either way, the line the stances themselves use
    word = "" if not n or not side or abs(m["pct"]) < fo.PX_MIN * 100 else (" · with the call" if n * side > 0 else " · against the call")
    tip = (f"Index {m['u0']:,.1f} when {m['stance']} came on screen at {m['t0']:%H:%M} → {m['u1']:,.1f} at "
           f"{m['t1']:%H:%M}. Furthest since then: ▲ {m['up']:,.0f} / ▼ {abs(m['dn']):,.0f} pts. Index points on both "
           "sides (like Res / Sup), not futures or premium points; costs not taken off. It restarts "
           "when the stance turns. What has happened, not what comes next.")
    return (f"<div title='{fo._tip(tip)}' style='cursor:help;margin-top:4px;font-size:0.82rem;line-height:1.45'>"
            f"Since {m['t0']:%H:%M}: {mv}{word}</div>")


def index_line(path: list) -> str:
    """'Index 25,436 at 12:42', the last line of the Now cell, right below 'Since …' — the level
    that line's points run to."""
    if not path:
        return ""
    t, u = path[-1]
    return (f"<div style='font-size:0.82rem;line-height:1.45'>Index <b>{u:,.0f}</b> "
            f"<span style='opacity:.7'>at {t:%H:%M}</span></div>")


def zone_lines(row: dict, key: str, live: str, plan: dict, path: list) -> str:
    """LONG / SHORT → Entry zone / Exit zone / SL set at the call; FLAT or no stance → `live`, the Res / Sup."""
    c = cp.call_of(row)
    return cp.html(plan.get(key), path, c[1], plan.get("early", False)) if c and plan.get(key) else live
