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


def _stance(r: dict | None, none_word: str) -> str:
    return fo.stance_html(r) if r else f"<span style='opacity:.55'>— {none_word}</span>"


def _now(r: dict | None) -> str:
    return r.get("now", "—") if r else "<span style='opacity:.55'>—</span>"


def render(st, code: str, day: dt.date, fut_rows: list | None, upto: str | None = None) -> None:
    """`fut_rows` come already cut by the page's ⏱ timer; `upto` ('HH:MM') cuts the options logs
    at the same minute, so both sides show the same moment."""
    fh, oh = fo.history(), oo.history()
    frows = fo.rows_for(code, fut_rows or [], day, fh) if fut_rows else []
    orows, L = oo.rows_for(code, day, oh, upto)
    try:
        lv = lvl.for_page(code, day, L, upto)
    except Exception as exc:                                 # noqa: BLE001 - the table still draws
        lv = {"err": f"{type(exc).__name__}: {exc}"[:120]}
    try:
        from . import index_fno as f
        fz = lvl.fut_zones(f.fut_clean(fut_rows or [], day), day)
    except Exception:                                        # noqa: BLE001
        fz = None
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
