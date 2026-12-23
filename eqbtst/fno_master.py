"""F&O trade horizon — one master table: the futures table's STANCE and NOW columns next to the
options table's STANCE and NOW columns, one row per trade horizon, in its own box (user, 21 Dec
2026: "simply these columns of the future and option table … a separate block").

It reads the SAME rows the two tables show (fut_outlook.rows_for / opt_outlook.rows_for) and draws
the stance with the same builder (fut_outlook.stance_html), so a cell here is always the cell
above. History and verdicts stay in the two tables.

MEASURED 21 Dec 2026 (kept in the help): futures and options AGREEING added no edge — next 1–2 h
both LONG → the index rose 39 in 100 (46 cases), both SHORT 37; tonight both LONG → next open
higher 46 in 100 (71), both SHORT 46 (112); rest of day 47–49 on 24 dates. Two descriptions side
by side, not a stronger call.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from . import call_plan as cp
from . import fut_outlook as fo
from . import oi_levels as lvl
from . import opt_outlook as oo

ROWS = (  # trade horizon, futures row, options row
    ("Next 1–2 hours", "Next 1–2 hours", "Next 1–2 hours"),
    ("Rest of today", "Rest of today", "Rest of today"),
    ("Tonight → tomorrow's open (BTST)", "Tonight → tomorrow's open (BTST)", "Tonight → tomorrow's open (BTST)"),
    ("Next 1–2 days", "Next 1–2 days (DCM)", "Next 1–2 days (DCM)"),
    ("To expiry", None, "To expiry (range)"),
)
INFO = {
    "Next 1–2 hours": "Futures: last 60 min build-up / covering (price x OI). Options: last 60 min net flow "
                      "(who added or cut calls / puts, by OI x IV, ATM and OTM zones).",
    "Rest of today": "Futures: the day's futures vs yesterday (price x OI). Options: puts − calls added "
                     "since yesterday's close.",
    "Tonight → tomorrow's open (BTST)": "Futures: close-strength (where it closes in the day's range). "
                                        "Options: puts − calls added, held into the close.",
    "Next 1–2 days": "Both from DCM (last 5 sessions, EOD). Futures: DCM's futures word. Options: DCM's "
                     "'Options say' (Nifty weekly / the whole book). Neither calls the next 2 days (measured).",
    "To expiry": "Options only: the ATM straddle's range to expiry — a size, not a side.",
}
COL_W = (12, 20, 24, 20, 24)
# 5 columns that wrap: a zoomed browser (125–150%) made the shared 980 px floor wider than the box,
# so the table scrolled sideways and its right edge looked cut off (user, 22 Dec 2026)
MIN_PX = 720
HELP = ("The **Stance** and **Now** columns of the futures table and of the options table, side by side — "
        "the same cells, so read their history and verdict in those tables. **Measured 21 Dec 2026:** the "
        "two AGREEING added no edge (next 1–2 h both LONG 39 in 100, both SHORT 37; tonight both LONG 46, "
        "both SHORT 46) — two descriptions side by side, not a stronger call.")
_TIP = {"Stance": "The side the row's read points to now, since when, what it was before, turns today, "
                  "and the day bar by bar — the same cell as in the table above.",
        "Now": "The live read behind the stance, with its numbers — the same cell as in the table above."}


def master(frows: list, orows: list) -> list:
    """[{h, fut, opt}] — the two tables' rows paired by trade horizon. Never raises."""
    fby = {r["h"]: r for r in frows or []}
    oby = {r["h"]: r for r in orows or []}
    return [{"h": name, "fut": fby.get(fk) if fk else None, "opt": oby.get(ok) if ok else None}
            for name, fk, ok in ROWS]


LEVEL_ROWS = {"Next 1–2 hours": "2h", "Rest of today": "close"}     # rows whose Now cells carry Res / Sup


def _level(lv: dict | None, h: str | None, fz: dict | None = None) -> tuple:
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
    word = "" if not n or not side else (" · with the call" if n * side > 0 else " · against the call")
    tip = (f"Index {m['u0']:,.1f} when {m['stance']} came on screen at {m['t0']:%H:%M} → {m['u1']:,.1f} at "
           f"{m['t1']:%H:%M}. Furthest since then: ▲ {m['up']:,.0f} / ▼ {abs(m['dn']):,.0f} pts. Index points on both "
           "sides (like Res / Sup), not futures or premium points; costs not taken off. It restarts "
           "when the stance turns. What has happened, not what comes next.")
    return (f"<div title='{fo._tip(tip)}' style='cursor:help;margin-top:4px;font-size:0.82rem;line-height:1.45'>"
            f"Since {m['t0']:%H:%M}: {mv}{word}</div>")


INDEX_ROW = "Next 1–2 hours"                # the one row that shows the index level (user, 23 Dec 2026)


def index_line(path: list) -> str:
    """'Index 25,436 at 12:42', the last line of the Now cell, right below 'Since …' — the level
    that line's points run to."""
    if not path:
        return ""
    t, u = path[-1]
    return (f"<div style='font-size:0.82rem;line-height:1.45'>Index <b>{u:,.0f}</b> "
            f"<span style='opacity:.7'>at {t:%H:%M}</span></div>")


def _call_lines(row: dict, key: str, live: str, plan: dict, path: list) -> str:
    """What sits under a Now cell: LONG / SHORT → Entry zone / Exit zone / SL set at the call;
    FLAT or no stance → the live Res / Sup. Then the index move since the call."""
    c = cp.call_of(row)
    body = cp.html(plan.get(key), path, c[1], plan.get("early", False)) if c and plan.get(key) else live
    return body + since_html(row, path)


def _stance(r: dict | None, none_word: str) -> str:
    return fo.stance_html(r) if r else f"<span style='opacity:.55'>— {none_word}</span>"


def _now(r: dict | None) -> str:
    return r.get("now", "—") if r else "<span style='opacity:.55'>—</span>"


def render(st, code: str, day: dt.date, fut_rows: list | None, upto: str | None = None) -> None:
    """`fut_rows` come already cut by the page's ⏱ timer; `upto` ('HH:MM') cuts the options logs
    at the same minute, so both sides show the same moment."""
    from . import index_fno as f
    fh, oh = fo.history(), oo.history()
    frows = fo.rows_for(code, fut_rows or [], day, fh) if fut_rows else []
    orows, L = oo.rows_for(code, day, oh, upto)
    try:
        lv = lvl.for_page(code, day, L, upto)
    except Exception as exc:                                 # noqa: BLE001 - the table still draws
        lv = {"err": f"{type(exc).__name__}: {exc}"[:120]}
    try:
        fz = lvl.fut_zones(f.fut_clean(fut_rows or [], day), day)
    except Exception:                                        # noqa: BLE001
        fz = None
    try:
        ch = f.chain_log(code, day, L["prim"]) if L and L.get("prim") else []
        ch = f.rewind(ch, upto) if upto and ch else ch
        path = index_path(ch, fut_rows)
    except Exception:                                        # noqa: BLE001 - the table still draws
        ch, path = [], []
    over = bool(path) and path[-1][0].time() >= dt.time(15, 29)       # no entry / exit zones after the close

    def plan(r: dict | None, h: str) -> dict:
        try:
            return {} if over else cp.at_call(r, h, f.fut_clean(fut_rows or [], day), ch, (L or {}).get("b"),
                                              (L or {}).get("prim"), day)
        except Exception:                                    # noqa: BLE001 - falls back to Res / Sup
            return {}
    rows = master(frows, orows)
    st.markdown("**F&O trade horizon** — the futures and options tables' Stance and Now, side by side",
                help=HELP)
    td = fo._TD
    th = (f"background:{fo.HEADER_BG};color:#fff;font-weight:700;text-align:left;padding:7px 8px;"
          "border:1px solid #0e1117;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:help")
    head = (f"<tr><th rowspan='2' style='{th}' title='{fo._tip('How far ahead. Hover a horizon for what each side reads.')}'>"
            "Trade horizon</th>"
            f"<th colspan='2' style='{th};text-align:center'>FUTURES</th>"
            f"<th colspan='2' style='{th};text-align:center'>OPTIONS</th></tr><tr>"
            + "".join(f"<th style='{th}' title='{fo._tip(_TIP[h])}'>{h}</th>" for h in ("Stance", "Now") * 2)
            + "</tr>")
    cells = []
    for r in rows:
        nf = "options only" if r["h"] == "To expiry" else "no futures read"
        no = "no options read"
        fl, ol = _level(lv, LEVEL_ROWS.get(r["h"]), fz)
        if r["h"] in LEVEL_ROWS:                             # how far the index went since each call
            h = LEVEL_ROWS[r["h"]]
            fl = _call_lines(r["fut"], "fut", fl, plan(r["fut"], h), path)
            ol = _call_lines(r["opt"], "opt", ol, plan(r["opt"], h), path)
        if r["h"] == INDEX_ROW:
            fl, ol = fl + index_line(path), ol + index_line(path)
        cells.append(
            f"<tr><td style='{td};cursor:help' title='{fo._tip(INFO.get(r['h'], ''))}'><b>{r['h']}</b> "
            "<span style='opacity:.6'>ⓘ</span></td>"
            f"<td style='{td}'>{_stance(r['fut'], nf)}</td><td style='{td}'>{_now(r['fut'])}{fl}</td>"
            f"<td style='{td};border-left:2px solid #0288d1'>{_stance(r['opt'], no)}</td>"
            f"<td style='{td}'>{_now(r['opt'])}{ol}</td></tr>")
    st.markdown(
        "<div style='width:100%;overflow-x:auto'>"
        f"<table style='width:100%;min-width:{MIN_PX}px;table-layout:fixed;font-size:0.84rem;"
        "line-height:1.35;border-collapse:collapse'>"
        "<colgroup>" + "".join(f"<col style='width:{w}%'>" for w in COL_W) + "</colgroup>"
        + head + "".join(cells) + "</table></div>", unsafe_allow_html=True)
    if fh.get("busy") or oh.get("busy"):
        st.caption("⏳ a history is still building — rows fill in on the next refresh")
