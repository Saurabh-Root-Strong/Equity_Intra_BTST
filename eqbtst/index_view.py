"""Index Management's two page-wide controls (user, 24 Dec 2026: "the time scroller and the expiry, as on
Index F&O Management"): ⏱ the page as it stood at a minute, and one stock F&O expiry instead of all months.

TIME    every log (prices, open interest, the index's own option chain) is cut at the minute BEFORE anything is
        computed, so nothing later leaks in. The same stamps and the same cut as Index F&O (index_fno.rewind), so
        14:40 there and 14:40 here are one moment.
EXPIRY  the log keeps futures / call / put OI per contract month. one_month() rewrites a reading so it holds that
        month only — in the layout every table and chart already reads — and month_base() does the same to
        yesterday's totals the percentages are taken against. No second arithmetic.
        Buyer / writer rupees are per month from 28 Dec 2026 (stock_option_flow's 'iv_by_exp'). For earlier
        sessions they are left out: rebuilding them from the 10-minute contract detail gave hourly changes that
        correlated only 0.76–0.84 with the logged read (3 sessions, 24 Dec 2026).

ONE MONTH IS NOT ROLL-IMMUNE. All months together, a position moved from December to January nets to zero;
one month alone shows December 'closing' and January 'building' with nobody changing their view.
"""
from __future__ import annotations

import datetime as dt

ALL = "all"
LEG_KEYS = (("F", "fut"), ("C", "ce"), ("P", "pe"))
ROLL_LEFT = 5             # sessions to the front expiry from which one month is mostly the roll


def _pair(x: dict, leg: str, e: str) -> list:
    v = (x.get(leg) or {}).get(e)
    return [v[0], v[1]] if v and len(v) > 1 and v[0] is not None and v[1] is not None else [0.0, 0.0]


def _month_quads(q: dict | None, F: dict, e: str) -> dict | None:
    """The buyer / writer read of one month: logged for every month but the front one, which is the rest."""
    if not q or not q.get("iv") or "iv_by_exp" not in q or not F:
        return None
    by = q["iv_by_exp"] or {}
    if e != min(F):
        zero = [[0, 0.0] for _ in q["iv"]["CE"]]
        return {"iv": by.get(e) or {"CE": zero, "PE": [list(z) for z in zero]}}
    return {"iv": {leg: [[a[0] - sum(m[leg][i][0] for m in by.values()),
                          round(a[1] - sum(m[leg][i][1] for m in by.values()), 2)]
                         for i, a in enumerate(q["iv"][leg])] for leg in ("CE", "PE")}}


def one_month(row: dict, e: str) -> dict:
    """One open-interest reading holding only the contracts of expiry `e` (iso). A stock without a futures
    contract of that month in the reading (far month not traded yet) is left out, as one NSE skipped."""
    d, x, q = {}, {}, {}
    for s, xs in (row.get("x") or {}).items():
        F = xs.get("F") or {}
        if e not in F:
            continue
        x[s] = {**{leg: ({e: xs[leg][e]} if e in (xs.get(leg) or {}) else {}) for leg, _ in LEG_KEYS},
                "S": xs.get("S")}
        d[s] = _pair(xs, "F", e) + _pair(xs, "C", e) + _pair(xs, "P", e)
        m = _month_quads((row.get("q") or {}).get(s), F, e)
        if m:
            q[s] = m
    out = {"t": row["t"], "d": d, "x": x, "ns": row.get("ns") or {}, "q": q}
    if row.get("o"):                                         # the per-contract record (bucket_sides), when it has one
        out["o"] = {s: [r for r in rows if r[2] == e] for s, rows in row["o"].items() if s in x}
    return out


_TAPES: dict = {}          # (code, day, expiry) -> [converted readings]; a live log only grows
TAPES_N = 6


def month_tape(code: str, day: dt.date, oi_tape: list, e: str) -> list:
    """one_month() of every reading, converted once: the live page redraws every 15 s and the timer only
    shortens the same log."""
    done = _TAPES.pop((code, day, e), [])
    n = min(len(done), len(oi_tape))
    if n and (done[0]["t"] != oi_tape[0]["t"] or done[n - 1]["t"] != oi_tape[n - 1]["t"]):
        done, n = [], 0                                      # another log (rewritten, merged): start again
    if len(oi_tape) > len(done):
        done = done + [one_month(r, e) for r in oi_tape[len(done):]]
    while len(_TAPES) >= TAPES_N:
        _TAPES.pop(next(iter(_TAPES)))
    _TAPES[(code, day, e)] = done
    return done[:len(oi_tape)]


def month_base(base: dict, e: str) -> dict:
    """Yesterday's end-of-day totals (shares) of one expiry, in _archive_oi_base's shape. The futures-by-
    expiry map stays whole: it is what proves the lot sizes."""
    k = dt.date.fromisoformat(e)
    return {s: dict(b, fut=(b.get("fut_by_exp") or {}).get(k, 0.0), ce=(b.get("ce_by_exp") or {}).get(k, 0.0),
                    pe=(b.get("pe_by_exp") or {}).get(k, 0.0)) for s, b in base.items()}


def month_deriv(deriv: dict, e: str) -> dict:
    """{stock: its latest reading} (fetch_deriv's shape) holding one expiry."""
    k, out = dt.date.fromisoformat(e), {}
    for s, d in deriv.items():
        x = d.get("by_exp") or {}
        if e not in (x.get("F") or {}):
            continue
        n = dict(d, expiries=[k], fut_prev={j: v for j, v in (d.get("fut_prev") or {}).items() if j == k},
                 by_exp={**{leg: ({e: x[leg][e]} if e in (x.get(leg) or {}) else {}) for leg, _ in LEG_KEYS},
                         "S": x.get("S")})
        for leg, name in LEG_KEYS:
            n[name + "_oi"], n[name + "_chg"] = _pair(x, leg, e)
        out[s] = n
    return out


def front_of(row: dict | None, day: dt.date) -> str | None:
    ex = expiries(row, day)
    return ex[0] if ex else None


def expiries(row: dict | None, day: dt.date) -> list:
    """The stock futures expiries still alive on `day` in one reading, nearest first (iso)."""
    return sorted({e for x in ((row or {}).get("x") or {}).values() for e in (x.get("F") or {})
                   if e >= day.isoformat()})


def fut_share(row: dict | None, e: str) -> float | None:
    """This month's part of all open futures contracts in one reading, 0–1."""
    one = tot = 0.0
    for x in ((row or {}).get("x") or {}).values():
        for k, v in (x.get("F") or {}).items():
            if v and v[0]:
                tot += v[0]
                one += v[0] if k == e else 0.0
    return one / tot if tot else None


def cut(rows: list, upto: str | None) -> list:
    from .index_fno import rewind
    return rewind(rows, upto) if upto else rows


# ── the controls ─────────────────────────────────────────────────────────────────────────────
NEARNESS = ("near month", "next month", "far month")


def exp_label(e: str, ex: list, left) -> str:
    if e == ALL:
        return "All months together (default)"
    n = left(dt.date.fromisoformat(e))
    word = NEARNESS[min(ex.index(e), 2)] if e in ex else "month"
    return (f"{dt.date.fromisoformat(e):%d %b %Y} · {word}"
            + ("" if n is None else " · expires this day" if n == 0 else f" · {n} session{'s' if n != 1 else ''} left"))


def controls(st, day: dt.date | None, tape: list, oi_tape: list, left) -> tuple:
    """(upto 'HH:MM' | None, expiry iso | None). `left(date)` = sessions from the day on screen to an expiry.
    Drawn outside the page's fragments, so moving one redraws the whole page at once."""
    from .index_fno import REWIND_STAMPS, rewind_step
    ss = st.session_state
    ex = expiries(oi_tape[-1] if oi_tape else None, day) if day else []
    if ss.get("im_expiry", ALL) not in [ALL, *ex]:
        ss["im_expiry"] = ALL                                # not a contract of the session now on screen
    e = st.selectbox(
        "Expiry", [ALL, *ex], key="im_expiry", format_func=lambda v: exp_label(v, ex, left),
        help="Which stock futures and options contracts the open-interest tables and charts count. ALL MONTHS "
             "(default) is the clean read: a position moved from one month to the next cancels out. One month "
             "alone also shows that roll — in the last week the near month 'closes' and the next 'builds' "
             "without anyone changing their view. Stock F&O is monthly, so there is no weekly expiry here "
             "(Index F&O's Nifty weekly is the index's own contract). Index points, returns and traded value "
             "are cash-market numbers and do not change.") or ALL
    last_hm = str(tape[-1].get("t", ""))[11:16] if tape else None
    if not last_hm:
        return None, None if e == ALL else e
    if ss.get("im_asof") not in REWIND_STAMPS:
        ss["im_asof"] = "latest"
    r0, r1, r2 = st.columns([0.5, 6, 0.5])
    if r0.button("◀", key="im_asof_back", help="5 minutes earlier"):
        ss["im_asof"] = rewind_step(ss["im_asof"], -1, last_hm)
    if r2.button("▶", key="im_asof_fwd", help="5 minutes later ('latest' at the end)"):
        ss["im_asof"] = rewind_step(ss["im_asof"], +1, last_hm)
    stamp = r1.select_slider(
        "⏱ Show the page as it stood at", REWIND_STAMPS, key="im_asof",
        help="Drag (or ◀ ▶) to a minute of the session: every number, table and chart below is rebuilt from the "
             "readings logged up to that minute only, as the page would have shown it then (with the live, "
             "provisional open interest it had). The same stamps as Index F&O Management. The time stays when you "
             "switch index or session. 'latest' = live / the full day.") or "latest"
    if stamp != "latest" and stamp >= last_hm:
        st.caption(f"⏱ The timer ({stamp}) is at or past the last reading ({last_hm}), so this is the latest "
                   "picture. Pull it back to rewind.")
        stamp = "latest"
    return (None if stamp == "latest" else stamp), (None if e == ALL else e)


def month_note(e: str, day: dt.date, front: str | None, share: float | None, left, has_quads: bool) -> str:
    """What one month changes on this page, said once above everything."""
    n = left(dt.date.fromisoformat(front)) if front else None
    t = (f"🗓️ **Only the {dt.date.fromisoformat(e):%d %b %Y} contracts are counted below**"
         + (f" ({share:.0%} of these stocks' open futures)" if share is not None else "")
         + " — futures, calls and puts, in every open-interest table and chart. Where a note says 'all months' or "
           "'every expiry', read this month.")
    if n is not None and n <= ROLL_LEFT:
        t += (f"\n\n⚠️ **Roll week** ({n} session{'s' if n != 1 else ''} to {dt.date.fromisoformat(front):%d %b}): "
              + ("positions here are being closed to move to the next month, so 'covering' and 'unwind' are mostly the calendar."
                 if e == front else "positions arrive here from the expiring month, so 'build-up' is mostly the calendar.")
              + " Use **All months** to read the side.")
    t += ("\n\nNot split by month: index points, returns and traded value (cash market); the yesterday / official-close "
          "boxes; the 'Next 1–2 days' row; and every measured result quoted here (all were measured on all months). "
          "'Options now' shows — because its yardstick is an all-months one.")
    if not has_quads:
        t += (" **Who is buying / writing options** was not logged per month before 28 Dec 2026, so those parts are "
              "blank for this session; calls and puts added are exact.")
    return t
