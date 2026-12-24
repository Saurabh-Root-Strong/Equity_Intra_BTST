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

import contextlib
import datetime as dt

import pandas as pd

from . import call_plan as cp
from . import day_cards as dc
from . import day_quiet as dq
from . import fut_outlook as fo
from . import half_hour as hh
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


LEVEL_ROWS = {"Next 1–2 hours": "2h", hh.ROW: "1h", "Rest of today": "close"}     # rows whose Now cells carry Res / Sup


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


SWITCH = "fno_half_hour"                     # the small switch in the 'Trade horizon' header cell
# Streamlit widgets cannot live inside an HTML table: the switch is laid over the space the cell keeps
# free under its words. The two header rows have a fixed height so that space never moves. (User, 24 Dec
# 2026: moved here from the 'Next 1–2 hours' cell.)
HEAD_PX = 40
SWITCH_CSS = ("<style>.st-key-fno_box{position:relative;z-index:3;container-type:inline-size}"
              # the hover cards may hang out below the table; only a page too narrow for it scrolls sideways
              f"@container (min-width:{MIN_PX}px){{.fnowrap{{overflow:visible!important}}}}"
              f".st-key-{SWITCH}{{position:absolute;top:{HEAD_PX + 6}px;left:8px;z-index:2;"
              "width:auto!important}"
              f".st-key-{SWITCH} label{{gap:4px;transform:scale(.82);transform-origin:left top}}"
              f".st-key-{SWITCH} p{{white-space:nowrap;color:#fff}}.st-key-{SWITCH} svg{{stroke:#fff}}"
              # a narrow page: the column has no room for the ? icon
              f"@container (max-width:930px){{.st-key-{SWITCH} [data-testid=stTooltipIcon]{{display:none}}}}</style>")


def _switch(st) -> bool:
    """Off by default; kept while the page is open, also across an index or lane change (Streamlit forgets
    a widget that one run did not draw)."""
    ss = getattr(st, "session_state", None)
    if ss is None or not hasattr(st, "toggle"):
        return False
    if SWITCH not in ss:
        ss[SWITCH] = bool(ss.get(SWITCH + "_kept", False))
    on = bool(st.toggle("30m–1h", key=SWITCH, help="Show the 'Next 30 min – 1 hour' row too: the same read, "
                                                   "against 30 minutes ago instead of 60."))
    ss[SWITCH + "_kept"] = on
    return on


def _horizon_cell(name: str, card: str | None) -> str:
    """The row's label; hovering it opens the worked-out card."""
    lab = f"<b>{name}</b> <span style='opacity:.6'>ⓘ</span>"
    if card is None:
        return lab
    up = " fnup" if name == dc.BTST else ""      # few rows below it: opens part-way up, else the box cuts it
    return f"<div class='fnc{up}' tabindex='0'>{lab}<div class='fncard'>{card}</div></div>"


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
    prim, bars60 = (L or {}).get("prim"), (L or {}).get("b")
    try:
        FL, clean = fo.live_read(fut_rows or [], day), f.fut_clean(fut_rows or [], day)
    except Exception:                                        # noqa: BLE001 - the table still draws
        FL, clean = {}, []

    def card(mins: int, ob) -> str | None:
        try:
            w, fl_, first, band = ((fo.B60, fo.OI_MIN, fo.FULL_HOUR, oo.NET_BAND) if mins == 60 else
                                   (hh.W, hh.OI_MIN, hh.FULL, hh.NET_BAND))
            months = hh.month_line(clean, FL, w, first, day)
            return hh.card(mins, hh.fut_checks(FL, w, fl_, first) + months, hh.opt_checks(ob, band, first))
        except Exception:                                    # noqa: BLE001 - falls back to the plain hover
            return None

    def day_card(fn, *a) -> str | None:
        try:
            return fn(FL, clean, bars60, *a)
        except Exception:                                    # noqa: BLE001 - falls back to the plain hover
            return None
    st.markdown("**F&O trade horizon** — the futures and options tables' Stance and Now, side by side",
                help=HELP)
    quiet = dq.line(code, day, path)
    if quiet:
        st.markdown(quiet, unsafe_allow_html=True)
    td = fo._TD
    th = (f"background:{fo.HEADER_BG};color:#fff;font-weight:700;text-align:left;padding:7px 8px;"
          f"height:{HEAD_PX}px;box-sizing:border-box;"
          "border:1px solid #0e1117;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:help")
    room = f";vertical-align:top;padding-top:{HEAD_PX // 2 - 4}px" if hasattr(st, "toggle") else ""   # the switch sits below
    head = (f"<tr><th rowspan='2' style='{th}{room}' title='{fo._tip('How far ahead. Hover a horizon for what each side reads.')}'>"
            "Trade horizon</th>"
            f"<th colspan='2' style='{th};text-align:center'>FUTURES</th>"
            f"<th colspan='2' style='{th};text-align:center'>OPTIONS</th></tr><tr>"
            + "".join(f"<th style='{th}' title='{fo._tip(_TIP[h])}'>{h}</th>" for h in ("Stance", "Now") * 2)
            + "</tr>")

    def _draw(rows: list, cards: dict) -> None:
        cells = []
        for r in rows:
            c = cards.get(r["h"])
            tip = "" if c else f" title='{fo._tip(INFO.get(r['h'], ''))}'"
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
                f"<tr><td style='{td};cursor:help'{tip}>{_horizon_cell(r['h'], c)}</td>"
                f"<td style='{td}'>{_stance(r['fut'], nf)}</td><td style='{td}'>{_now(r['fut'])}{fl}</td>"
                f"<td style='{td};border-left:2px solid #0288d1'>{_stance(r['opt'], no)}</td>"
                f"<td style='{td}'>{_now(r['opt'])}{ol}</td></tr>")
        st.markdown(
            SWITCH_CSS + hh.CSS + "<div class='fnowrap' style='width:100%;overflow-x:auto'>"
            f"<table style='width:100%;min-width:{MIN_PX}px;table-layout:fixed;font-size:0.84rem;"
            "line-height:1.35;border-collapse:collapse'>"
            "<colgroup>" + "".join(f"<col style='width:{w}%'>" for w in COL_W) + "</colgroup>"
            + head + "".join(cells) + "</table></div>", unsafe_allow_html=True)

    box = st.container(key="fno_box") if hasattr(st, "container") else contextlib.nullcontext()
    with box:
        half = _switch(st)
        cards = {INDEX_ROW: card(60, bars60), dc.TODAY: day_card(dc.today_card, day),
                 dc.BTST: day_card(dc.btst_card)}
        if half:
            try:
                ob = hh.opt_bars(ch, prim, day, oh.get("cal"))
            except Exception:                                # noqa: BLE001 - its row says it is not read
                ob = None
            rows.insert(1, {"h": hh.ROW, "fut": hh.fut_row(FL), "opt": hh.opt_row(ob, prim)})
            cards[hh.ROW] = card(30, ob)
        _draw(rows, cards)
    if fh.get("busy") or oh.get("busy"):
        st.caption("⏳ a history is still building — rows fill in on the next refresh")
