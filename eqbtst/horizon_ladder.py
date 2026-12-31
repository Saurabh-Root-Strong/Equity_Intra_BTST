"""Next 15 minutes to 1–2 days — six horizons inside the day, then Rest of today, Tonight (BTST) and Next 1–2
days (user, 26 Dec 2026), futures and options side by side: the stance, and where the index is now against where it was when that stance came on (user, 25 Dec 2026).

The page's only horizon table since 26 Dec 2026: the '🧭 F&O trade horizon' box above it was removed, and its day-type
line ('Day so far') and Entry zone / Exit zone / SL (Res / Sup when FLAT) moved here —
the zones on the hover card since the user found the cells too wordy (same day). The last three rows
ARE the futures and options outlook tables' rows (same objects, far_rows()); only their Now text is
shortened. The six short rows: a row looks back as far as it looks ahead: 15–30 min reads the last 15 minutes, 30 min–1 h the last 30,
1–2 h the last 60, 2–3 h the last 120, 3–4 h the last 180, 4–5 h the last 240. The three long rows start after one hour, reading
from the session's first bar until their window is full (else 3–4 h would first speak at 12:15, minutes
before its window runs past the close). Same rules as the outlook tables — price × OI, puts added −
calls added, a new side after 2 checks in a row — so its 1–2 h stance is the same one.

Every options row counts PUTS ADDED − CALLS ADDED since 30 Dec 2026 (user: "futures short, market down, but options
long or flat"). Until then the six short rows asked WHO traded (OI × IV): IV rises when the index falls, so calls added
on a fall read 'buyers' = LONG (eqbtst/opt_outlook.py). With Rest of today, opposite 19 in 100 now, 63 before: two
windows can still differ. The options row now mostly repeats the index, so futures and options agreeing is ONE signal.
How far the index has gone with / against a 1–2 h futures call says nothing about the next 30 or 60 minutes either.

The 'no side' lines depend only on the minutes looked back, so two rows making the same comparison can
never disagree: futures OI 0.1% of all OI per hour and price 0.02%; options NET_LINE.

MEASURED 25 Dec 2026 (4 indices; futures 29 dates, options 115; entry one check after the call; index move
in the call's direction at the far end of the window, 95% range over dates):
              FLAT in 100   turns a day   still standing when    hit in 100, average bp
              fut / opt     fut / opt     its window starts      futures                   options
  15–30 min   43 / 72       8.5 / 7.4     78 / 67                53, +1.2 [−0.2, +2.7]     50, −0.0 [−0.7, +0.6]
  30 min–1 h  37 / 72       6.4 / 6.1     45 / 33                50, +0.9 [−0.9, +2.9]     47, −1.5 [−2.6, −0.4]
  1–2 h       35 / 70       4.6 / 5.0     23 / 12                51, +1.8 [−1.5, +5.5]     49, +0.3 [−1.6, +2.2]
  2–3 h       29 / 67       3.3 / 4.1     10 / 6                 57, +2.3 [−5.6, +11.8]    46, −1.0 [−4.3, +2.3]
  3–4 h       25 / 64       3.0 / 3.7     9 / 4                  53, +1.2 [−9.2, +11.1]    48, −0.8 [−5.2, +3.7]
  4–5 h       22 / 61       2.6 / 3.5     10 / 4                 53, +6.0 [−11.5, +24.3]    47, −1.6 [−9.0, +5.7]
4–5 h (user, 25 Dec 2026) fits inside the day only until 11:15, and its 240 minutes are full only at 13:20: all
that time it reads 'since the open', the same data as 3–4 h. The table says so on the row.
Options re-measured 30 Dec 2026 with puts − calls added and each index's own line (oo.LINE_BY_INDEX; 115 dates; FLAT ·
turns a day · still standing · hit, bp):
  31 · 11.5 · 86 · 51, +0.3 [−0.2, +0.9] | 31 · 8.6 · 61 · 50, +0.4 [−0.5, +1.5] | 29 · 5.8 · 42 · 52, +1.1 [−0.5, +2.7]
  28 · 4.1 · 28 · 52, −0.5 [−4.1, +3.2] | 26 · 3.4 · 22 · 55, +4.9 [−0.5, +10.1] | 24 · 2.9 · 21 · 54, +5.5 [−1.8, +12.7]
  Every range holds zero. (The options columns above are the OLD rule.)
No edge in any row (a futures round trip costs about 3 bp). The longer the row, the less often its stance
is still there when its window begins — said on the page.
Rows agreeing (audit, 25 Dec 2026, 27 dates, 11 reads × 4 horizons, 2 of 44 outside chance = what chance gives):
all six futures rows the same way → the index went that way 51 / 54 / 51 / 52 in 100 over 30 / 60 / 120 min /
to the close; futures and options 1–2 h agreeing 56 / 59 / 57 / 55 (first half of the dates about 0 bp; 152
cases): a lean to re-test, not an edge. Trending or choppy day, old or fresh stance: nothing.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import call_plan as cp
from . import close_range as cr
from . import day_cards as dc
from . import day_quiet as dq
from . import fno_master as fm
from . import fut_outlook as fo
from . import half_hour as hh
from . import morning_range as mr
from . import oi_levels as lvl
from . import opt_lean as ol
from . import opt_outlook as oo


class Rung(NamedTuple):
    name: str
    w: int                                   # bars looked back
    mn: int                                  # bars needed before it speaks
    near: int                                # its window, minutes from now
    far: int
    kept: tuple                              # in 100: stance still standing at `near` (futures, options)


RUNGS = (Rung("Next 15–30 min", 3, 3, 15, 30, (78, 86)),
         Rung("Next 30 min – 1 hour", 6, 6, 30, 60, (45, 61)),
         Rung("Next 1–2 hours", 12, 12, 60, 120, (23, 42)),
         Rung("Next 2–3 hours", 24, 12, 120, 180, (10, 28)),
         Rung("Next 3–4 hours", 36, 12, 180, 240, (9, 22)),
         Rung("Next 4–5 hours", 48, 12, 240, 300, (10, 21)))
CLOSE = dt.time(15, 30)
SHUT, CLOSED = dt.time(15, 29), "market closed"
TAIL = 15                                    # minutes of the window that must fit before the close
NET_LINE = ((15, 30, 60, 120, 180, 240), (0.012, hh.NET_BAND, oo.NET_BAND, 0.05, 0.065, 0.075))
COL_W = (14, 19, 24, 19, 24)
HALF = sum(COL_W[:3])                        # % of the width where the options half starts


def oi_floor(mins):
    """The futures 'no side' line: 0.1% of all OI per hour looked back."""
    return fo.OI_MIN * mins / 60


def net_line(mins, scale: float = 1.0):
    """The options 'no side' line, as a share of the zones' OI. scale = the index's own (oo.LINE_BY_INDEX)."""
    return np.interp(mins, *NET_LINE) * scale


def _scale(b) -> float:
    return float(b["ls"].iloc[0]) if b is not None and len(b) and "ls" in b else 1.0


side_word = hh.side_word


def _split(r, day: bool, line: float) -> dict | None:
    """The options read cut into its ATM side and OTM side; None when a part of it is not known. Each side's share is of
    its OWN open contracts, so the total is their weighted average: it cannot take a side while both are Neutral."""
    try:
        k, z = "dd" if day else "d60", float(r["zoi"])
        d = {q: float(r[f"{q[0]}_{q[1]}_{k}"]) for q in oo.ZS}
        n = {q: float(r[f"{q[0]}_{q[1]}_oi"]) for q in oo.ZS}
        a, s, far = float(r["a"]), float(r["step"]), int(r["far"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (z > 0 and s > 0 and all(np.isfinite(x) for x in (*d.values(), *n.values(), a))):
        return None
    thin = not day and oo.NET_MIN / z > line                      # the day rows keep the plain line (the paper test's)
    out = {"d": d, "z": z, "a": a, "s": s, "far": far, "thin": thin, "line": oo.NET_MIN / z if thin else line}
    for name, c, p in (("atm", ("atm", "c"), ("atm", "p")), ("otm", ("oc", "c"), ("op", "p"))):
        own = n[c] + n[p]
        out[name] = (d[p] - d[c], own)
    return out


def side_text(net: float, own: float, line: float, thin: bool) -> str:
    """One side's 'calls ahead 2.5% · needs 1.2% · Bearish'; in contracts on a thin chain, like the total."""
    if own <= 0:
        return "no open contracts"
    if thin:
        who = "puts ahead" if net > 0 else "calls ahead" if net < 0 else "puts and calls even"
        return f"{who} {abs(net):,.0f} contracts · needs {np.ceil(line * own):,.0f} · {side_word(oo.side_of(net / own, line) or 0)}"
    return net_text(net / own, line)


def _strikes(q: dict, lo: int, hi: int) -> str:
    """'25,000 · 25,100 · 25,200', or 'first to last' when there are more than three."""
    at = [f"{q['a'] + i * q['s']:,.0f}" for i in range(lo, hi + 1)]
    return " · ".join(at) if len(at) < 4 else f"{at[0]} to {at[-1]}"


def _who(net: float) -> str:
    return "Puts ahead" if net > 0 else "Calls ahead" if net < 0 else "Even"


def _share(txt: str) -> str:
    """The cell's own percent, so that the box and the cell never show two numbers; '' on a thin chain."""
    m = re.search(r"ahead ([\d.]+%)", txt)
    return m[1] if m else ""


def split_lines(q: dict, v: float) -> list:
    """The options box's lines (the user's layout, 30 Dec 2026): 'ATM side (25,000 · 25,100 · 25,200): Calls +300 · Puts +100
    | Calls ahead +200 (3.3%) | Bearish'. The strikes are the ones around the index NOW, compared with themselves earlier."""
    d, far, out = q["d"], q["far"], []
    for name, k, at, c, p in (
            ("ATM side", "atm", _strikes(q, -1, 1), d["atm", "c"], d["atm", "p"]),
            ("OTM side", "otm", f"calls {_strikes(q, 2, far)}, puts {_strikes(q, -far, -2)}", d["oc", "c"], d["op", "p"])):
        net, own = q[k]
        sh = _share(side_text(net, own, q["line"], q["thin"])) if own > 0 else ""
        end = (f"{_who(net)} <b>{oo._k(abs(net))}</b>{f' ({sh})' if sh else ''} | {side_word(oo.side_of(net / own, q['line']) or 0)}"
               if own > 0 else "no open contracts")
        out.append(f"<span class='ldp'><b>{name}</b> ({at}):</span> <span class='ldp'>Calls {oo._k(c)} · Puts {oo._k(p)} | {end}</span>")
    net = q["atm"][0] + q["otm"][0]
    need = f"{oo.NET_MIN} contracts" if q["thin"] else f"{q['line'] * 100:.3g}%"
    sh = _share(net_text(v, q["line"], q["z"] if q["thin"] else None))
    out.append(f"<b>Total</b>: Calls {oo._k(d['atm', 'c'] + d['oc', 'c'])} · Puts {oo._k(d['atm', 'p'] + d['op', 'p'])} | {_who(net)} "
               f"<b>{oo._k(abs(net))}</b> ({f'{sh}, ' if sh else ''}needs {need}) | {side_word(oo.side_of(v, q['line']) or 0)}")
    return out


_DOT = "border-bottom:1px dotted #78909c"


def tip_box(txt: str, inner: str) -> str:
    """txt with a hover box (HTML) drawn by the page. The browser's own tooltip (title=) closes on any key press, so it could
    not be put in a screenshot (user, 30 Dec 2026). A click pins the box, a second click closes it."""
    if not inner:
        return txt
    return f"<div class='ldt'><details><summary>{txt}</summary></details><div class='ldtip'>{inner}</div></div>"


def opt_lines(r, day: bool, v: float, line: float) -> str:
    """The options cell's lines (user, 30 Dec 2026): ATM side and OTM side. The total that sets
    the stance is on hover; it shows in the cell only when the two sides cannot be read apart."""
    q = _split(r, day, line)
    if not q:
        return net_text(v, line, None if day else r.get("zoi"))
    rows = [("ATM side", side_text(*q["atm"], q["line"], q["thin"])), ("OTM side", side_text(*q["otm"], q["line"], q["thin"]))]
    short = lambda t: re.sub(r" · needs [^·]* · ", " | ", t)      # 'needs' is on hover (user, 30 Dec 2026: too much text)
    return "".join(f"<div><span{f' style={chr(39)}{_DOT}{chr(39)}' if n == 'OTM side' else ''}>{n} → {short(t)}</span></div>"
                   for n, t in rows)


def opt_sheet(b: pd.DataFrame | None, day: bool, w: int = 0, raw_late: bool = False, notes: list = ()) -> str:
    """The options box of any row on today's readings. day = against yesterday's close, else w checks back;
    raw_late = the Tonight row, which follows each check from 15:00."""
    col = "pcrd" if day else "pcr60"
    x = b if b is None or day else b[b["pcr60"].notna()]
    if x is None or not len(x):
        return "<div style='opacity:.7'>no options check yet</div>"
    t = pd.Timestamp(b.attrs.get("last_t") if b.attrs.get("last_t") is not None else b["bar"].iloc[-1])
    if day:
        lines, seen = np.full(len(x), oo.PCR_BAND), dc._seen(x)
    else:
        mins = x["mins"] if "mins" in x else (x["bar"] - x["bar0"]).dt.total_seconds() / 60
        lines, seen = np.asarray(net_line(mins, _scale(x)), float), oo.window_read(x)
    least = lines if day or "zoi" not in x else oo.least(lines, x["zoi"])
    sides = [oo.side_of(v, ln) if k else None for v, ln, k in zip(x[col], least, seen)]
    shown = dc._shown(list(x["bar"]), sides, t, raw_late)
    n = len(x) - 1
    r = x.iloc[n]
    q = _split(r, day, lines[n])
    total = lambda i: net_text(x[col].iloc[i], lines[i], None if day or "zoi" not in x else x["zoi"].iloc[i])      # noqa: E731
    top = (["No options reading now." if day else "No options reading near both ends."] if sides[n] is None else
           split_lines(q, r[col]) if q else [f"<b>Total</b>: {total(n)}"])
    ahead = lambda net, sd: (f"<span style='color:{hh._C[sd or 0]}'>{'puts' if net > 0 else 'calls' if net < 0 else 'even'} "      # noqa: E731
                             f"{oo._k(abs(net))}</span>")
    rows = []
    for i in range(n - 1, max(-1, n - 1 - hh.EARLIER), -1):
        ri, cells = x.iloc[i], ["—", "—", "not read"]
        if sides[i] is not None:
            qi = _split(ri, day, lines[i])
            if qi:
                cells[:2] = [ahead(net, oo.side_of(net / own, qi["line"])) if own > 0 else "—" for net, own in (qi["atm"], qi["otm"])]
                cells[2] = ahead(qi["atm"][0] + qi["otm"][0], sides[i])
            else:
                cells[2] = re.sub(r" · needs [^·]* · ", " | ", total(i))
        rows.append((hh._when(ri["bar"], t), *cells, hh._side_cell(shown[i])))
    when = (f"since yesterday's close (to {hh._when(r['bar'], t)})" if day else
            hh.span(r["bar0"] if "bar0" in x else r["bar"] - pd.Timedelta(minutes=w * fo.BAR), r["bar"], t, w))
    return hh.sheet("OPTIONS", when, top, ("Check", "ATM ahead", "OTM ahead", "Total ahead", "Stance shown"), rows,
                    ["The total sets the stance.",
                     hh.waits(sides[n], shown[n]), *notes])


def net_text(v: float, line: float, zoi: float | None = None) -> str:
    """'puts ahead 2.2% · needs 2.0% · Bullish': puts added minus calls added, against the no-side line (user, 30 Dec 2026: the
    longer wording was confusing; the four words are in the options outlook table). Two decimals where one would show the line."""
    if zoi and oo.NET_MIN / zoi > line:                          # a thin chain: the contracts decide, not the share
        who = "puts ahead" if v > 0 else "calls ahead" if v < 0 else "puts and calls even"
        return (f"{who} {abs(v) * zoi:,.0f} contracts · needs {oo.NET_MIN} · "
                f"{side_word(oo.side_of(v, oo.NET_MIN / zoi) or 0)}")
    x, y = abs(v) * 100, round(line * 100, 2)
    need = f"{y:.1f}" if round(y, 1) == y else f"{y:g}"
    k = 2 if f"{x:.1f}" == f"{y:.1f}" else 1
    while k < 5 and (round(x, k) >= y) != (abs(v) >= line):       # the number shown sits on its side of the line
        k += 1
    side = "puts ahead" if v > 0 else "calls ahead" if v < 0 else "puts and calls even"
    return f"{side} {x:.{k}f}% · needs {need}% · {side_word(oo.side_of(v, line) or 0)}"


# ── the reads ───────────────────────────────────────────────────────────────────────────────
def window(g: Rung, t) -> str:
    """The stretch of today the row talks about. When it starts after the close, or under TAIL minutes before it,
    the time left instead (user, 28 Dec 2026: 'instead of fade, just market closes in … minutes')."""
    end, t = pd.Timestamp.combine(t.date(), CLOSE), pd.Timestamp(t).floor("min")
    if t.time() >= SHUT:
        return CLOSED
    a, z = t + pd.Timedelta(minutes=g.near), t + pd.Timedelta(minutes=g.far)
    if end - a < pd.Timedelta(minutes=TAIL):
        return f"market closes in {int((end - t).total_seconds() // 60)} min"
    return f"{a:%H:%M}–{z:%H:%M}" if z <= end else f"{a:%H:%M} to the close"


def _blank(now: str) -> dict:
    return {"stance": None, "track": None, "now": now, "bar0": None}


def _row(sides: list, bars: list, t, now: str, bar0) -> dict:
    r = hh._row(now, sides, bars, t)
    if r["stance"] is None and sides[-1] is not None:
        r["now"] = "first check after a gap in the log is still running"
    return {**r, "bar0": bar0}


def _wait(first, g: Rung) -> str:
    return f"starts at {first + pd.Timedelta(minutes=g.mn * fo.BAR):%H:%M}"


def fut_read(L: dict | None, g: Rung) -> dict:
    """One row's futures half, from fut_outlook.live_read(). Never raises."""
    try:
        if not L or L.get("bars") is None or not len(L["bars"]):
            return _blank("no futures readings")
        x = hh.fut_sides(L["bars"], g.w, oi_floor, g.mn)
        if not len(x):
            b = L["bars"]
            read = b.loc[b["nfr"].fillna(0) > 0, "bar"] if "nfr" in b else b["bar"]
            return _blank(_wait(read.iloc[0], g) if len(read) else "no futures readings")
        sides, r = [hh._none(v) for v in x["side"]], x.iloc[-1]
        txt = ("no futures reading near both ends" if sides[-1] is None else
               f"{hh.state_words(r['state'], hh.month_split(L, r['bar0'], r['bar'])) or 'no clear side'}{fo.px_flat(r['dp'], r['p1'])} · futures {r['dp']:+,.0f} pts, "
               f"OI {r['doi']:+,.0f}")
        return _row(sides, list(x["bar"]), L["now"], txt, r["bar0"])
    except Exception as exc:                                 # noqa: BLE001 - the other cells still draw
        return _blank(f"not read: {type(exc).__name__}")


_BARS: dict = {}


def opt_bars(code: str, chain: list | None, prim: str | None, day: dt.date, cal: dict | None) -> dict:
    """{bars looked back: labelled checks} with the options table's own builder, same expiry. Kept until
    a new reading arrives: six windows over a full day's chain take about a second."""
    if not chain or not prim:
        return {}
    key = (code, day, prim, len(chain), chain[-1].get("t"))
    hit = _BARS.get(key)
    if hit is not None and hit[0] is cal:
        return hit[1]
    out = {}
    for g in RUNGS:
        x = oo.session_feats(chain, day, g.w, g.mn, oo.ZONE_GAP.get(code))
        if not x.empty:
            lt = x.attrs.get("last_t")
            x["dte"] = (dt.date.fromisoformat(prim) - day).days
            x["mins"] = (x["bar"] - x["bar0"]).dt.total_seconds() / 60
            x = oo.label(x, cal, mins=x["mins"].to_numpy())
            x["ls"] = oo.line_scale(code)
            x.attrs["last_t"] = lt
        out[g.w] = x
    if len(_BARS) > 8:
        _BARS.clear()
    _BARS[key] = (cal, out)
    return out


def frozen(r: dict, what: str, last_t, t) -> dict:
    """The half as it stands, or — when its own log stopped while the index runs on — no stance."""
    if not fo.frozen_note(what, last_t, t):
        return r
    was = f"; it read {r['stance']} then" if r["stance"] else ""
    return {**_blank(f"no {what} reading since {pd.Timestamp(last_t):%H:%M}{was}"), "stopped": True}


def opt_read(b: pd.DataFrame | None, g: Rung) -> dict:
    """One row's options half, from opt_bars(). Never raises."""
    try:
        if b is None or b.empty:
            return _blank("no options readings")
        x = b[b["pcr60"].notna()]
        if not len(x):
            return _blank(_wait(b["bar"].iloc[0], g))
        t = pd.Timestamp(b.attrs.get("last_t") if b.attrs.get("last_t") is not None else b["bar"].iloc[-1])
        zoi = x["zoi"] if "zoi" in x else np.full(len(x), np.nan)
        sides = [oo.side_of(v, ln) if k > 0 else None
                 for v, k, ln in zip(x["pcr60"], oo.window_read(x), oo.least(net_line(x["mins"], _scale(x)), zoi))]
        r = x.iloc[-1]
        ln = net_line(r["mins"], _scale(x))
        txt = ("no options reading near both ends" if sides[-1] is None else
               opt_lines(r, False, r["pcr60"], ln))
        return _row(sides, list(x["bar"]), t, txt, r["bar0"])
    except Exception as exc:                                 # noqa: BLE001
        return _blank(f"not read: {type(exc).__name__}")


# ── the three longer rows, the outlook tables' own ─────────────────────────────────────────
DAYS = "Next 1–2 days"


class Far(NamedTuple):
    name: str
    clock: str
    reads: str
    over: bool                               # the session is over: no turn can still be confirmed
    fut: dict
    opt: dict
    extra: str = ""                          # one more line under the row's name (HTML)


def far_rows(frows: list, orows: list, L: dict | None, b: pd.DataFrame | None, closes: pd.Series | None, path: list,
             t, closed: bool = False) -> list:
    """Rest of today, Tonight → tomorrow's open and Next 1–2 days: the stance and its track exactly as the
    futures and options outlook tables have them (L / b = those tables' reads), with a short Now line.
    closes = the index's official closes by session, for 'since' on the row that counts in sessions."""
    by = {m["h"]: m for m in fm.master(frows, orows)}
    shut = closed or t.time() >= SHUT
    last = b.iloc[-1] if b is not None and len(b) else None
    puts = None
    if last is not None and np.isfinite(last["pcrd"]):
        puts = opt_lines(last, True, last["pcrd"], oo.PCR_BAND)

    def half(name: str, side: str, now: str | None) -> dict:
        r = by[name][side]
        if not r:
            return _blank("no futures readings" if side == "fut" else "no options readings")
        r = {**r, "bar0": None}
        if r["stance"] and now:
            r["now"] = now
        elif not r["stance"] and r["now"] == "—":            # DCM's futures: loading, or the reason
            r["now"] = ("reading DCM's futures — fills in by itself" if "building" in str(r.get("hist"))
                        else r.get("hist") or "not read")
        r["now"] = r["now"].replace("on the next refresh", "by itself")
        tr = r.get("track") or {}
        if tr.get("daily"):
            r["moved"] = _daily_since(r, closes, path)
        elif r["stance"] and tr.get("since") is not None and fo.SIDE_NAME[tr["side"]] != r["stance"]:
            r["raw"] = True                  # BTST from 15:00: the check itself, ahead of the 10-minute rule
        return r
    today = tonight = None
    if L and np.isfinite(L.get("dp", np.nan)):
        m = L.get("months")
        ch = hh.month_split(L, None, m.index[-1]) if m is not None and len(m) else []
        today = (f"{hh.state_words(L['day_st'], ch) or 'no clear side'} · futures {L['dp']:+,.0f} pts, "
                 f"OI {L['do']:+,.0f} since yesterday")
    if L and np.isfinite(L.get("clr", np.nan)):
        tonight = (f"close-strength {L['clr']:.2f} = {fo.clr_band(L['clr'])}{fo._near_line(L['clr'])}"
                   + ("" if shut else " · if it closed now"))
    out = [Far(dc.TODAY, CLOSED if shut else f"{t:%H:%M} to the close", "reads since yesterday's close",
               shut, half(dc.TODAY, "fut", today), half(dc.TODAY, "opt", puts)),
           Far(dc.BTST, "to the next session's open", "futures: place in the day's range · options: OI since "
               "yesterday's close", shut, half(dc.BTST, "fut", tonight), half(dc.BTST, "opt", puts)),
           Far(DAYS, "the next 2 sessions", "reads the last 5 finished sessions (DCM) — today is not in it", False,
               half(DAYS, "fut", None), half(DAYS, "opt", None))]
    return out


def _daily_since(r: dict, closes: pd.Series | None, path: list) -> str:
    """'Since Mon 14 Dec close: ▼ 120 pts …' — from the close of the first session that read this side."""
    d0 = r["track"].get("since")
    if d0 is None or not r["stance"] or closes is None or not path or pd.Timestamp(d0) not in closes.index:
        return ""
    u0, (t1, u1) = float(closes.loc[pd.Timestamp(d0)]), path[-1]
    n, side = round(u1 - u0), {"LONG": 1, "SHORT": -1}.get(r["stance"], 0)
    word = "" if not n or not side or abs(u1 / u0 - 1) < fo.PX_MIN else (" · with the call" if n * side > 0 else " · against the call")
    mv = (f"<b style='color:{'#a5d6a7' if n > 0 else '#ef9a9a'}'>{'▲' if n > 0 else '▼'} {abs(n):,} pts</b> "
          f"({(u1 / u0 - 1) * 100:+.2f}%)" if n else "<b>0 pts</b>")
    return (f"<div style='margin-top:4px;font-size:0.82rem;line-height:1.45'>Since {d0:%a %d %b} close: {mv}{word}</div>"
            f"<div style='font-size:0.82rem;line-height:1.45'>Index {u0:,.0f} → <b>{u1:,.0f}</b> "
            f"<span style='opacity:.7'>at {t1:%H:%M}</span></div>")


def days_card() -> dict:
    """The Next 1–2 days boxes, one per half."""
    when = "last 5 finished sessions (DCM), today is not in it"
    return {"fut": hh.sheet("FUTURES", when, ["Price move × OI change over 5 sessions. Small moves = FLAT."], notes=[
                "Changes once a day. On earlier days the next 2 sessions rose after the same word 47–51 in 100: no edge."]),
            "opt": hh.sheet("OPTIONS", when, ["New positions that help the index up − those that push it down.",
                                              "+15% or more = Bullish, −15% or less = Bearish, between = Neutral."], notes=[
                "Nifty = its nearest weekly, the others = the whole book. Changes once a day. No edge: the next 2 days rose "
                "about as often as after any day."])}


# ── Entry zone / Exit zone / SL, Res / Sup ──────────────────────────────────────────────────
class Zoner:
    """The zone lines of one page view. Rows in fm.LEVEL_ROWS only: the zones are sized by the index's range over 1 h,
    2 h or to the close, and were measured there. A failure leaves a note or nothing, never a missing table."""

    def __init__(self, code: str, day: dt.date, fut_rows: list | None, chain: list, OL: dict | None, path: list,
                 upto: str | None):
        from . import index_fno as f
        self.day, self.chain, self.OL, self.path = day, chain, OL or {}, path
        self.over = bool(path) and path[-1][0].time() >= dt.time(15, 29)       # no trade left to plan
        self.fut, self.fz = [], None
        try:
            self.lv = lvl.for_page(code, day, OL, upto)
        except Exception as exc:                             # noqa: BLE001
            self.lv = {"err": f"{type(exc).__name__}: {exc}"[:120]}
        with contextlib.suppress(Exception):
            self.fut = f.fut_clean(fut_rows or [], day)
            self.fz = lvl.fut_zones(self.fut, day)

    def add(self, name: str, fr: dict, op: dict) -> tuple:
        """The two halves with their 'zones' HTML. A half whose log stopped gets none: its levels are old."""
        h = fm.LEVEL_ROWS.get(name)
        if not h or self.over:
            return fr, op
        out = []
        for r, key, live in zip((fr, op), ("fut", "opt"), fm.level_lines(self.lv, h, self.fz)):
            plan = {}
            with contextlib.suppress(Exception):             # falls back to Res / Sup
                plan = cp.at_call(r, h, self.fut, self.chain, self.OL.get("b"), self.OL.get("prim"), self.day)
            out.append(r if r.get("stopped") else {**r, "zones": fm.zone_lines(r, key, live, plan, self.path)})
        return out[0], out[1]


# ── the cells ───────────────────────────────────────────────────────────────────────────────
_SM = "font-size:0.76rem;opacity:.85;margin-top:3px;line-height:1.4"
CSS = ("<style>.st-key-ladder_box{position:relative;z-index:2;container-type:inline-size}"
       f"@container (min-width:{fm.MIN_PX}px){{.ldwrap{{overflow:visible!important}}}}"
       ".ldtab{position:relative}.ldc{cursor:help}"
       # every card opens at the same place, beside the first column: opening at its own row, the lower
       # rows' cards were cut off by the box
       f".ldc>.ldcard{{display:none;position:absolute;left:{COL_W[0]}%;top:0;z-index:60;width:740px;"
       "max-width:80%;box-sizing:border-box;padding:10px 12px;border-radius:6px;background:#1b2530;"
       "color:#f2f5f8;border:1px solid #5b6b7b;font-size:12px;line-height:1.4;white-space:normal;cursor:default}"
       # nine rows make the table taller than the screen: a card opens beside its own row, from the third row
       # on part-way or fully upward so the box does not cut them (26 Dec 2026)
       ".ldnear .ldc{position:relative}.ldnear .ldc>.ldcard{left:calc(100% + 10px);max-width:78cqw}"
       ".ldnear .ldup>.ldcard{top:auto;bottom:0}.ldnear .ldmid>.ldcard{bottom:-190px}"
       ".ldc:hover>.ldcard,.ldc:focus>.ldcard{display:block}"
       # tip_box: stays in its OWN half (user, 30 Dec 2026: a futures box over the options side hid it): under its row,
       # above it when the screen has no room below; when neither side has room it slides up until all of it shows.
       # Browsers without anchor positioning get the plain rule: the first rows open down, the others up.
       ".ldtab>table>tbody>tr{position:relative}.ldt summary{list-style:none;cursor:help}.ldt summary::-webkit-details-marker{display:none}"
       f".ldtip{{display:none;position:absolute;left:{COL_W[0]}%;top:calc(100% + 4px);z-index:70;width:max-content;max-width:{100 - HALF}%;"
       "box-sizing:border-box;padding:12px 18px;border-radius:8px;background:#1b2530;color:#f2f5f8;"
       "border:1px solid #5b6b7b;font-size:14px;line-height:1.5;white-space:normal;cursor:default}"
       ".ldtab td:nth-child(n+4) .ldtip{left:auto;right:0}.ldlow .ldtip{top:auto;bottom:calc(100% + 4px)}"
       ".ldtip>.ldz>div{display:flex;flex-wrap:wrap;gap:0 20px}.ldp{display:inline-block}"
       "@supports (anchor-scope:--a) and (position-area:bottom){"
       ".ldtab>table>tbody>tr{anchor-scope:--ldf,--ldo}.ldtab>table>tbody>tr>td:nth-child(2){anchor-name:--ldf}"
       ".ldtab>table>tbody>tr>td:nth-child(4){anchor-name:--ldo}"
       ".ldtab .ldtip,.ldtab .ldlow .ldtip{position:fixed;position-anchor:--ldf;position-area:bottom span-right;inset:4px 0 8px 0;"
       f"max-width:calc(anchor-size(width) * {(100 - HALF) / COL_W[1]:.3f});position-try-fallbacks:--ldup}}"
       ".ldtab td:nth-child(n+4) .ldtip{position-anchor:--ldo;left:0;right:0}"
       "@position-try --ldup{position-area:top span-right;inset:64px 0 4px 0}}"
       # the head line's box: under the line, over the futures side only
       f".ldtab .ldhead .ldtip{{position:absolute;inset:calc(100% + 4px) auto auto 0;max-width:{HALF}%;font-weight:400;text-align:left}}"
       ".ldt:hover>.ldtip,.ldt>details[open]~.ldtip{display:block}.ldt:hover>.ldtip{z-index:71}</style>")


IC = " <span style='opacity:.6'>ⓘ</span>"


LOW = " class='ldlow'"          # the 4th row on: without anchor positioning its hover boxes open upward


def _mins(m: int) -> str:
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m} min"


def track_tip(tr: dict | None) -> str:
    """'First read 11:10, confirmed 11:15. Turned 4× today …' — the stance cell's hover ('' for sessions rows)."""
    if not tr or tr.get("daily") or tr.get("since") is None:
        return ""
    a = tr.get("read_from")
    first = f"First read {a:%H:%M}, confirmed {tr['since']:%H:%M}. " if a is not None else ""
    return (f"{first}Turned {tr.get('flips', 0)}× today.<br><b>{fo.SETTLE} checks in a row</b> = the new side must show up twice, "
            f"one after the other, before the stance changes (a check every {fo.BAR} min).")


def light_box(r: dict, over: bool, box: str) -> str:
    """The hover box of a light, dashed badge opens with what the light colour means (user, 30 Dec 2026). It replaces the
    box's own 'Stance still …' note, which says the same. Any other badge: the box unchanged."""
    lite = fo.last_only(r, over)
    if not lite:
        return box
    bg_, fg = fo.LIGHT_CSS[lite]
    col = {"LONG": "green", "SHORT": "red", "FLAT": "grey"}
    box = re.sub(r"Stance still <b[^>]*>\w+</b>: a turn needs 2 checks in a row\.\s*", "", box)
    return (f"<div style='margin-bottom:8px'><span style='background:{bg_};color:{fg};font-weight:700;padding:1px 7px;"
            f"border-radius:4px;border:1px dashed {fg}'>Light {col[lite]}</span> = {lite} on the last check only, not confirmed. "
            f"It needs 2 checks in a row and none was left. Confirmed stance: <b>{r['stance']}</b>.</div>{box}")


def zones_part(r: dict) -> str:
    """One half's Entry zone / Exit zone / SL (Res / Sup when FLAT) for its hover box; '' = none."""
    return f"<div class='ldz'>{r['zones']}</div>" if r.get("zones") else ""


def stance_cell(r: dict, over: bool) -> str:
    """Badge, since, before, a turn not confirmed yet. First read / confirmed and the turns today are on hover, the
    day's strip is left to the outlook tables (user, 26 Dec 2026: too much text). over = the session is over."""
    if not r["stance"]:
        return f"— <div style='{_SM}'>{r['now']}</div>" + (fo._track_html(r.get("track"), None, True) if not over else "")
    tr = r.get("track")
    if r.get("raw"):                         # its 'since' / 'before' speak of the other, confirmed side
        out = (fo.stance_html({**r, "track": None}, True)
               + f"<div style='{_SM}'>from {fo.BTST_RAW} it follows each check; the 10-minute rule still reads "
               f"{fo.SIDE_NAME[tr['side']]} since {tr['since']:%H:%M}</div>")
    else:
        out = fo.stance_html(r, True, over)
    return out


def since_cell(r: dict, path: list, over: bool = False, box: str = "") -> str:
    """'Since 12:20: ▲ 45 pts … with the call', the two index levels, the read behind the stance (box = its hover box)."""
    if not r["stance"]:
        return "—"
    tr = r.get("track") or {}
    if tr.get("daily") or not tr or r.get("raw"):            # counts in sessions / has no 'since' of its own
        out = r.get("moved", "")
    else:
        m = fm.since_call(r, path)
        out = fm.since_html(r, path) or f"<div style='{_SM}'>index move not read</div>"
        if fo.last_only(r, over):            # a pale badge names another side: say whose 'since' this is
            out = out.replace(" the call</div>", f" the {r['stance']} call</div>")
        if m:
            out += (f"<div style='font-size:0.82rem;line-height:1.45'>Index {m['u0']:,.0f} → <b>{m['u1']:,.0f}</b> "
                    f"<span style='opacity:.7'>at {m['t1']:%H:%M}</span></div>")
    # the box sits outside the small see-through text: inside it would be see-through too, and under the next rows
    now = r["now"] if not box or _DOT in r["now"] else f"<span style='{_DOT}'>{r['now']}</span>"     # dotted = hover me
    out += tip_box(f"<div style='{_SM}'>{now}</div>", box)
    return out


def reads_text(g: Rung, bar0, t, same: bool = False) -> str:
    """What the row compares now with. same = the row above makes the same comparison: one signal, not two."""
    if bar0 is None or bar0 != bar0:
        return ""
    full = pd.Timedelta(minutes=g.w * fo.BAR)
    return (f"reads the last {_mins(g.w * fo.BAR)}" if pd.Timestamp(t).ceil(f"{fo.BAR}min") - bar0 >= full
            else f"reads since {bar0:%H:%M}" + (" — same data as the row above" if same else " (window not full yet)"))


def cards_of(g: Rung, L: dict | None, b: pd.DataFrame | None, oi: str = "") -> dict:
    """A short row's two hover boxes. oi = the OI lines under the futures checks."""
    kept = lambda k: (f"Stance held {g.near} min later: {g.kept[k]} in 100 · index then went its way: about 50 in 100.")      # noqa: E731
    return {"fut": hh.fut_checks(L, g.w, oi_floor, "00:00", g.mn, [oi, kept(0)]), "opt": opt_sheet(b, False, g.w, notes=[kept(1)])}


HELP = ("Each row looks back as far as it looks ahead: 15–30 min reads the last 15 minutes, 4–5 hours the last 4 "
        "hours. **Now / since** = how far the index has gone since that stance came on. **Entry zone / Exit zone / SL** "
        "are in the hover box of 30 min – 1 hour, 1–2 hours and Rest of today (hover the stance or the small line under the index price; a click keeps the box open): set when a LONG or SHORT comes on and stay until it turns; "
        "FLAT shows the live Res / Sup. They bound the loss, they do not make the call right. A **pale, dashed** stance = the last check of the day read that side once; a side counts after 2 checks in a row and the market closed first, so the confirmed one is written under it. Hover a stance for when it was first read and how often it turned. **Measured 25 Dec 2026: no "
        "row calls the direction** — the index went with the call 46–57 times in 100, never clear of chance on the "
        "right side. All six futures rows agreeing is no stronger: 51–54 in 100. A long row's stance often turns before its window even starts (3–4 hours: still standing 3 "
        "hours later 9 in 100 futures, 18 options). Early in the day the long rows all read since the open: "
        "'same data as the row above' = one signal, not two. 4–5 hours fits inside the day only until 11:15. **Market closes in … min** = the row's window starts after today's close or in its last 15 minutes: the stance is live, but it says nothing about trading time left today. **Rest of today, Tonight and Next 1–2 days** are the same stances as in the futures and options outlook tables above; their history is there, and so is the range to expiry."
        " **'rolling Dec to Jan'** instead of build-up / covering = most of the OI change is the near month closing while a later one opens; the stance is still the price's side."
        " **The options cell shows the ATM side and the OTM side** (each % is of its own open contracts; the total, which sets the stance, is on hover with the strikes and contracts): Nifty and Fin Nifty on round 100 strikes, Midcap on 50s (ATM ±1, OTM the next two), Bank Nifty on every 100 (OTM = 2–6 away). **Options = puts added minus calls added in every row** (since 30 Dec 2026; the short rows used option volatility before and read LONG on falls). It mostly repeats the index: futures and options agreeing is one signal, not two. 'Long build-up, short build-up, short covering, long unwinding' = open interest and the option's own price; they do not set the stance. **Likely close** (Rest of today) = the range the official close falls in 80 times in 100, from option volatility and the time left; strike chances are on hover. It names no side. Same measured answer: none calls the direction, and the day's last checks do not say where the next morning goes (47–54 in 100) (the Tonight edge has faded since Aug 2026).")


def table(rows: list, t, path: list, cards: dict, far: list = (), first: str = "Trade horizon",
          names: tuple = ("FUTURES", "OPTIONS"), bg: str = fo.HEADER_BG, shut: bool = False, top_line: str = "") -> str:
    """rows = [(Rung, futures half, options half)], far = far_rows() → the table's HTML (no newline: st.markdown).
    first / names / bg = the header's words and colour (Index Management draws one table per bucket); shut = the
    session is over although t is earlier (its log stopped); top_line = a line across the head (morning_range). cards = {row: {"fut": box, "opt": box, "name": box}}."""
    th = (f"background:{bg};color:#fff;font-weight:700;text-align:left;padding:7px 8px;"
          "border:1px solid #0e1117;white-space:nowrap;overflow:hidden;text-overflow:ellipsis")
    td = fo._TD
    head = (f"<tr class='ldhead'><th colspan='5' style='background:#1b2530;color:#f2f5f8;font-weight:400;font-size:0.9rem;"
            f"text-align:left;padding:8px;border:1px solid #0e1117'>{top_line}</th></tr>" if top_line else "")
    head += (f"<tr><th rowspan='2' style='{th}'>{first}</th>"
            + "".join(f"<th colspan='2' style='{th};text-align:center'>{n}</th>" for n in names) + "</tr><tr>"
            + "".join(f"<th style='{th}'>{h}</th>" for h in ("Stance", "Now / since") * 2) + "</tr>")
    body, above = [], None

    def line(name: str, clock: str, rd: str, over: bool, fr: dict, op: dict, top: str = "", up: str = "",
             extra: str = "", at: int = 0) -> str:
        if clock.startswith("market close"):
            clock = f"<b style='color:#ffb74d'>{clock}</b>"
        c = cards.get(name) or {}
        own = c.get("name")
        lab = (f"<b>{name}</b>{IC if own else ''}<div style='font-size:0.82rem;margin-top:3px'>"
               f"{clock}</div>" + (f"<div style='{_SM}'>{rd}</div>" if rd else "") + extra)
        lab = f"<div class='ldc{up}' tabindex='0'>{lab}<div class='ldcard'>{own}</div></div>" if own else lab
        fb, ob = (c.get(k, "") + hh.note(track_tip(r.get("track")) if r["stance"] and not r.get("raw") else "") + hh.signs(c.get(k, ""))
                  for k, r in (("fut", fr), ("opt", op)))
        fb, ob = light_box(fr, over, fb), light_box(op, over, ob)
        s = td + top
        return (f"<tr{LOW if at > 2 else ''}><td style='{s}'>{lab}</td><td style='{s}'>{tip_box(stance_cell(fr, over), fb)}</td>"
                f"<td style='{s}'>{since_cell(fr, path, over, fb)}</td>"
                f"<td style='{s};border-left:2px solid {bg}'>{tip_box(stance_cell(op, over), ob)}</td>"
                f"<td style='{s}'>{since_cell(op, path, over, ob)}</td></tr>")
    for i, (g, fr, op) in enumerate(rows):
        clock = CLOSED if shut else window(g, t)
        starts = (fr["bar0"], op["bar0"])
        rd = reads_text(g, starts[0] if starts[0] is not None else starts[1], t, starts == above)
        above = starts
        body.append(line(g.name, clock, rd, clock == CLOSED, fr, op, up=" ldup ldmid" if far and i > 1 else "",
                         at=i))
    for i, x in enumerate(far):
        body.append(line(x.name, x.clock, x.reads, x.over, x.fut, x.opt, "" if i else f";border-top:2px solid {bg}",
                         " ldup" if i else " ldup ldmid", x.extra, len(rows) + i))    # two rows lie below the first: opens part-way up
    return (CSS + f"<div class='ldwrap' style='width:100%;overflow-x:auto'><div class='ldtab{' ldnear' if far else ''}'>"
            f"<table style='width:100%;min-width:{fm.MIN_PX}px;table-layout:fixed;font-size:0.84rem;line-height:1.35;"
            "border-collapse:collapse'><colgroup>" + "".join(f"<col style='width:{w}%'>" for w in COL_W)
            + "</colgroup>" + head + "".join(body) + "</table></div></div>")


def render(st, code: str, day: dt.date, fut_rows: list | None, upto: str | None = None, above=None) -> None:
    """`fut_rows` come already cut by the page's ⏱ timer; `upto` ('HH:MM') cuts the options log there;
    `above()` draws the index price just above the table."""
    from . import index_fno as f

    def price() -> None:
        with contextlib.suppress(Exception):                 # the table draws without it
            if above:
                above()
    oh = oo.history()
    orows, OL = oo.rows_for(code, day, oh, upto)
    prim = (OL or {}).get("prim")
    ch = f.chain_log(code, day, prim) if prim else []
    ch = f.rewind(ch, upto) if upto and ch else ch
    path = fm.index_path(ch, fut_rows)
    L = fo.live_read(fut_rows, day) if fut_rows else {}
    if not path:
        price()
        st.caption("Nothing logged for this session yet — the first row starts about 09:35.")
        return
    ob = opt_bars(code, ch, prim, day, oh.get("cal"))
    # the page's clock = the newest reading of any log (16 Dec 2026: options log ended 15:24, futures 15:29)
    t = max(x for x in (path[-1][0], (L or {}).get("now"), (OL or {}).get("last_t")) if x is not None)
    wall = dt.datetime.now()
    closed = t.time() >= SHUT or (not upto and (day < wall.date() or (day == wall.date() and wall.time() >= CLOSE)))
    rows = []
    for g in RUNGS:
        b = ob.get(g.w)
        rows.append((g, frozen(fut_read(L, g), "futures", (L or {}).get("now"), t),
                     frozen(opt_read(b, g), "options", b.attrs.get("last_t") if b is not None else None, t)))
    zn = Zoner(code, day, fut_rows, ch, OL, path, upto)
    rows = [(g, *zn.add(g.name, a, b)) for g, a, b in rows]
    cards, months, tail = {}, [], ""
    with contextlib.suppress(Exception):                     # the cards still open without the OI lines
        months = fo.fill_months(f.fut_clean(fut_rows or [], day), day)
        tail = hh.peak_line(months) + hh.near_warning(months, code, day)
    for g, fr, op in rows:
        with contextlib.suppress(Exception):                 # no card = the plain label
            c = cards_of(g, L, ob.get(g.w), tail)
            cards[g.name] = {"fut": c["fut"] + zones_part(fr), "opt": c["opt"] + zones_part(op)}
    far, close = [], {}
    if not closed:
        with contextlib.suppress(Exception):                 # the row draws without its likely close
            close = cr.read(path, OL, day, t)
    try:
        fh, b60 = fo.history(), (OL or {}).get("b")
        eod = fh.get("eod")
        closes = eod[eod["code"] == code].set_index("d")["cl"] if eod is not None else None
        for x in far_rows(fo.rows_for(code, fut_rows, day, fh) if fut_rows else [], orows, L, b60, closes, path, t, closed):
            if x.name != DAYS:                               # end-of-day rows do not hang on today's feed
                x = x._replace(fut=frozen(x.fut, "futures", (L or {}).get("now"), t),
                               opt=frozen(x.opt, "options", (OL or {}).get("last_t"), t))
            a, b = zn.add(x.name, x.fut, x.opt)
            far.append(x._replace(fut=a, opt=b, extra=cr.line(close) if x.name == dc.TODAY else ""))
        no_edge = "It says where the day stands, not where it closes: no measured edge."
        for name, half, make in (
                (dc.TODAY, "fut", lambda: dc.fut_today(L, [tail, no_edge])),
                (dc.TODAY, "opt", lambda: opt_sheet(b60, True, notes=[no_edge])),
                (dc.BTST, "fut", lambda: dc.fut_btst(L, months)),
                (dc.BTST, "opt", lambda: opt_sheet(b60, True, raw_late=True, notes=[
                    f"From {fo.BTST_RAW} the stance follows each check. No measured edge."])),
                (DAYS, "fut", lambda: days_card()["fut"]), (DAYS, "opt", lambda: days_card()["opt"]),
                (dc.TODAY, "name", lambda: cr.card(close, ch[-1] if ch else None))):
            with contextlib.suppress(Exception):             # one box, not the table
                z = "".join(zones_part(x.fut if half == "fut" else x.opt) for x in far if x.name == name and half != "name")
                cards.setdefault(name, {})[half] = make() + z
    except Exception as exc:                                 # noqa: BLE001 - the six short rows still draw
        far = []
        st.caption(f"Rest of today, Tonight and Next 1–2 days not shown: {type(exc).__name__}")
    top = ""
    with contextlib.suppress(Exception):                     # the table draws without its head line
        top = mr.head(mr.for_page(code, day, path, (OL or {}).get("b"), t, upto))
    st.markdown(f"**Next 15 minutes to 1–2 days** · **{day:%a %d %b %Y}**, "
                + (f"as it stood at **{upto}**" if upto else f"as of **{t:%H:%M}**"), help=HELP)
    quiet = dq.line(code, day, path)                         # 'Day so far: TRENDING DOWN …'
    if quiet:
        st.markdown(quiet, unsafe_allow_html=True)
    with contextlib.suppress(Exception):                     # a warning is never worth the table
        from . import trend_check as tc
        warn = tc.line(code, day, prim, t)
        if warn:
            st.markdown(warn, help=tc.HELP)
        tc.record_soon(f._now())
    if hasattr(st, "columns"):                               # the price stays just above the table, the paper buttons beside it
        from . import paper_desk
        left, right = st.columns([1, 5])
        with left:
            price()
        with right:                                          # its own fragment: a click answers without redrawing the page
            f._own_fragment(st, lambda: paper_desk.render(st, code, day, ch[-1] if ch else None, fut_rows, rows, upto))
    else:
        price()
    with st.container(key="ladder_box") if hasattr(st, "container") else contextlib.nullcontext():
        st.markdown(table(rows, t, path, cards, far, shut=closed, top_line=top), unsafe_allow_html=True)
    note = fo.feed_note(t, day, dt.datetime.combine(day, dt.time.fromisoformat(upto)) if upto else None)
    if note:                                                 # both logs stopped: the whole table is old
        st.caption(note.replace("futures ", ""))
    if closed:
        st.caption("Market closed: the short rows and Rest of today show their last stances; Tonight and Next 1–2 days still look ahead. Move the ⏱ timer to see any earlier time.")
    redraw_when_loaded(st, lambda: loading(code, day))


def loading(code: str, day: dt.date) -> list:
    """What this table still waits for after a restart (read in the background)."""
    fh, oh = fo.history(), oo.history()
    return ([w for w, k in (("DCM's futures", "lean"), ("the usual day ranges", "intra")) if fh["busy"] and fh.get(k) is None]
            + (["the options' usual IV change (options stances may still move)"] if oh["busy"] and oh.get("cal") is None else [])
            + (["DCM's options"] if ol.get(code, day).get("busy") else []))


def redraw_when_loaded(st, what) -> None:
    """what() = names of the things still loading. Says what is still loading and redraws the page once it is there. A past session's page gets no new reading,
    so nothing else would redraw it: 'fills in on the next refresh' stood there until a click (26 Dec 2026)."""
    def note(left: list) -> None:
        st.caption("⏳ still loading: " + ", ".join(left) + " — fills in by itself")
    left = what()
    if not left:
        return
    if not hasattr(st, "fragment"):
        note(left)
        return

    @st.fragment(run_every="4s")
    def again():
        now_left = what()
        if len(now_left) < len(left):
            st.rerun()                                       # the whole page, once per thing that arrived
        note(now_left)
    again()
