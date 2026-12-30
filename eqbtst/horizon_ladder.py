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


def oi_floor(mins):
    """The futures 'no side' line: 0.1% of all OI per hour looked back."""
    return fo.OI_MIN * mins / 60


def net_line(mins, scale: float = 1.0):
    """The options 'no side' line, as a share of the zones' OI. scale = the index's own (oo.LINE_BY_INDEX)."""
    return np.interp(mins, *NET_LINE) * scale


def _scale(b) -> float:
    return float(b["ls"].iloc[0]) if b is not None and len(b) and "ls" in b else 1.0


def side_word(sd) -> str:
    """+1 / −1 / 0 → a coloured Bullish / Bearish / Neutral; '' when nothing was read."""
    word, col = {1: ("Bullish", "#a5d6a7"), -1: ("Bearish", "#ef9a9a"), 0: ("Neutral", "#cfd8dc")}.get(sd, ("", ""))
    return f"<b style='color:{col}'>{word}</b>" if word else ""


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


def split_tip(q: dict | None, v: float, since: str) -> str:
    """The hover of the options lines: the strikes and contracts behind the ATM side, the OTM side and the total. The
    strikes are the ones around the index NOW, compared with themselves earlier."""
    if not q:
        return ""
    d, a, s, far = q["d"], q["a"], q["s"], q["far"]
    at = lambda lo, hi: (" · " if hi - lo < 3 else " to ").join(                              # noqa: E731
        f"{a + i * s:,.0f}" for i in (range(lo, hi + 1) if hi - lo < 3 else (lo, hi)))
    who = lambda x: "puts ahead" if x > 0 else "calls ahead" if x < 0 else "even"            # noqa: E731
    need = f"{oo.NET_MIN} contracts" if q["thin"] else f"{q['line'] * 100:.3g}%"
    (na, oa), (no, oo_) = q["atm"], q["otm"]
    own = lambda n: f"{np.ceil(q['line'] * n):,.0f}" if q["thin"] else need                  # noqa: E731
    out = [f"New calls against new puts {since}.", "",
           f"ATM side ({at(-1, 1)}): calls {oo._k(d['atm', 'c'])}, puts {oo._k(d['atm', 'p'])} "
           f"= {who(na)} {oo._k(abs(na)).lstrip('+')} of {oa:,.0f} open, needs {own(oa)}",
           f"OTM side (calls {at(2, far)}, puts {at(-far, -2)}): calls {oo._k(d['oc', 'c'])}, puts {oo._k(d['op', 'p'])} "
           f"= {who(no)} {oo._k(abs(no)).lstrip('+')} of {oo_:,.0f} open, needs {own(oo_)}",
           f"Total: {who(v)} {oo._k(abs(na + no)).lstrip('+')} of {q['z']:,.0f} open = {abs(v) * 100:.2f}%, needs {need}: "
           + {1: "Bullish.", -1: "Bearish.", 0: "too small now, Neutral."}[oo.side_of(v, q["line"]) or 0]]
    if na * no < 0:
        out.append("The two sides pull opposite ways; the total decides.")
    return "\n".join([*out, "", "Each side's % is of its own open contracts. The total sets the stance, not one side alone.",
                      f"Only strikes every {s:,.0f} points count. They move with the index: ATM is now {a:,.0f}. "
                      "Minus = contracts closed.", *_RULE])


_RULE = ("Calls ahead past the line = SHORT, puts ahead past it = LONG, between = FLAT, after 2 checks in a row.",)
_DOT = "border-bottom:1px dotted #78909c"


def hover(txt: str, tip: str) -> str:
    return f"<span title='{fo._tip(tip)}' style='cursor:help;{_DOT}'>{txt}</span>" if tip else txt


def opt_lines(r, day: bool, v: float, line: float, since: str) -> str:
    """The options cell's lines (user, 30 Dec 2026): ATM side and OTM side. The total that sets
    the stance is on hover; it shows in the cell only when the two sides cannot be read apart."""
    q = _split(r, day, line)
    if not q:
        return net_text(v, line, None if day else r.get("zoi"))
    rows = [("ATM side", side_text(*q["atm"], q["line"], q["thin"])), ("OTM side", side_text(*q["otm"], q["line"], q["thin"]))]
    short = lambda t: re.sub(r" · needs [^·]* · ", " | ", t)      # 'needs' is on hover (user, 30 Dec 2026: too much text)
    return (f"<div title='{fo._tip(split_tip(q, v, since))}' style='cursor:help'>" + "".join(
        f"<div><span{f' style={chr(39)}{_DOT}{chr(39)}' if n == 'OTM side' else ''}>{n} → {short(t)}</span></div>"
        for n, t in rows) + "</div>")


def net_text(v: float, line: float, zoi: float | None = None) -> str:
    """'puts ahead 2.2% · needs 2.0% · Bullish': puts added minus calls added, against the no-side line (user, 30 Dec 2026: the
    longer wording was confusing; the four words are on the hover card). Two decimals where one would show the line."""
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
               opt_lines(r, False, r["pcr60"], ln, f"since {r['bar0']:%H:%M}"))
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
        puts = opt_lines(last, True, last["pcrd"], oo.PCR_BAND, "since yesterday's close")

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


def days_card() -> str:
    """The Next 1–2 days hover card: what each half reads, from the two tables' own notes."""
    def part(head: str, info: dict) -> str:
        return f"<div style='margin-top:6px'><b>{head}</b></div>" + "".join(
            f"<div><b>{k}:</b> {v}</div>" for k, v in info[fo_days][1])
    fo_days = "Next 1–2 days (DCM)"
    return ("<b>How this row is worked out</b> — from DCM's end-of-day data, once a day; it does not move while the "
            "market is open." + part("FUTURES", fo.ROW_INFO) + part("OPTIONS", oo.ROW_INFO))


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
       ".ldc:hover>.ldcard,.ldc:focus>.ldcard{display:block}</style>")


def _mins(m: int) -> str:
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m} min"


def track_tip(tr: dict | None) -> str:
    """'First read 11:10, confirmed 11:15. Turned 4× today …' — the stance cell's hover ('' for sessions rows)."""
    if not tr or tr.get("daily") or tr.get("since") is None:
        return ""
    a = tr.get("read_from")
    first = f"First read {a:%H:%M}, confirmed {tr['since']:%H:%M}. " if a is not None else ""
    return f"{first}Turned {tr.get('flips', 0)}× today (a turn counts after {fo.SETTLE * fo.BAR} min)."


def zones_part(fr: dict, op: dict) -> str:
    """The hover card's Entry zone / Exit zone / SL (Res / Sup when FLAT), futures beside options; '' = none."""
    if not fr.get("zones") and not op.get("zones"):
        return ""
    return ("<div style='display:flex;gap:24px;margin-top:4px'>" + "".join(
        f"<div style='flex:1'><b>ZONES · {w}</b>{r.get('zones') or '<div>—</div>'}</div>"
        for w, r in (("FUTURES", fr), ("OPTIONS", op))) + "</div>")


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
        tip = track_tip(tr)
        out = f"<div title='{fo._tip(tip)}' style='cursor:help'>{out}</div>" if tip else out
    return out


def since_cell(r: dict, path: list, over: bool = False) -> str:
    """'Since 12:20: ▲ 45 pts … with the call', the two index levels, the read behind the stance."""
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
    out += f"<div style='{_SM}'>{r['now']}</div>"
    return out


def reads_text(g: Rung, bar0, t, same: bool = False) -> str:
    """What the row compares now with. same = the row above makes the same comparison: one signal, not two."""
    if bar0 is None or bar0 != bar0:
        return ""
    full = pd.Timedelta(minutes=g.w * fo.BAR)
    return (f"reads the last {_mins(g.w * fo.BAR)}" if pd.Timestamp(t).ceil(f"{fo.BAR}min") - bar0 >= full
            else f"reads since {bar0:%H:%M}" + (" — same data as the row above" if same else " (window not full yet)"))


# The last checks of a day (15:25 / 15:30) against the index at 09:50 the next morning, measured from the evening:
# in 100, (futures, options). 30 Dec 2026, 4 indices, 22 Jun - 29 Dec (114 / 124 dates). User: "positions created in
# the last 1-2 hours say where the next morning goes": they do not. Nifty's own last hour over 18 months: 50.
MORNING = {3: (52, 46), 6: (54, 50), 12: (52, 50), 24: (49, 47)}
MORNING_FROM = dt.time(14, 30)


def morning_text(g: Rung, t) -> str:
    """The hover card's line on tomorrow morning, late in the day only."""
    k = MORNING.get(g.w)
    if k is None or t is None or pd.Timestamp(t).time() < MORNING_FROM:
        return ""
    return ("<div style='margin-top:6px'><b>Tomorrow morning?</b> On earlier days the index was on this row's closing side "
            f"at 09:50 the next day {k[0]} in 100 (futures) / {k[1]} (options): a coin flip. About half of "
            "that move comes in the opening gap.</div>")


def card(g: Rung, L: dict | None, b: pd.DataFrame | None, oi: str = "") -> str:
    """The hover card: the last checks, worked out. oi = the OI lines under the futures checks."""
    m, first = g.w * fo.BAR, "00:00"
    grow = (f" Until {m} minutes of trading exist it is compared with the day's first check." if g.mn < g.w else "")
    return (
        f"<b>How this row is worked out</b> — every 5 minutes, now against {m} minutes ago.{grow} Newest first; "
        "a 'now' line is the check still running, so it cannot turn the stance yet."
        "<div style='margin-top:6px'><b>FUTURES</b> · price up = LONG, price down = SHORT; OI change under "
        f"{oi_floor(m) * 100:g}% of all OI, or a price move under {fo.PX_MIN * 100:g}%, = FLAT.</div>" + hh.fut_checks(L, g.w, oi_floor, first, g.mn) + oi
        + "<div><b>OPTIONS</b> · puts added − calls added. Puts ahead = LONG (green), calls ahead = SHORT (red); closing "
        f"counts the other way. Net under {net_line(m, _scale(b)) * 100:g}% of the zones' OI = FLAT. The words (OI × the option's "
        "own price) do not set the stance.</div>" + hh.opt_checks(b, lambda mins: net_line(mins, _scale(b)), first)
        + f"<div style='opacity:.85'>On earlier days this row's stance was still standing {g.near} minutes later "
        f"{g.kept[0]} in 100 (futures) / {g.kept[1]} (options). It says what has happened, not what comes next: the "
        "index then went its way about 50 in 100.</div>")


HELP = ("Each row looks back as far as it looks ahead: 15–30 min reads the last 15 minutes, 4–5 hours the last 4 "
        "hours. **Now / since** = how far the index has gone since that stance came on. **Entry zone / Exit zone / SL** "
        "are on the hover card of 30 min – 1 hour, 1–2 hours and Rest of today: set when a LONG or SHORT comes on and stay until it turns; "
        "FLAT shows the live Res / Sup. They bound the loss, they do not make the call right. A **pale, dashed** stance = the last check of the day read that side once; a side counts after 2 checks in a row and the market closed first, so the confirmed one is written under it. Hover a stance for when it was first read and how often it turned. **Measured 25 Dec 2026: no "
        "row calls the direction** — the index went with the call 46–57 times in 100, never clear of chance on the "
        "right side. All six futures rows agreeing is no stronger: 51–54 in 100. A long row's stance often turns before its window even starts (3–4 hours: still standing 3 "
        "hours later 9 in 100 futures, 18 options). Early in the day the long rows all read since the open: "
        "'same data as the row above' = one signal, not two. 4–5 hours fits inside the day only until 11:15. **Market closes in … min** = the row's window starts after today's close or in its last 15 minutes: the stance is live, but it says nothing about trading time left today. **Rest of today, Tonight and Next 1–2 days** are the same stances as in the futures and options outlook tables above; their history is there, and so is the range to expiry."
        " **'rolling Dec to Jan'** instead of build-up / covering = most of the OI change is the near month closing while a later one opens; the stance is still the price's side."
        " **The options cell shows the ATM side and the OTM side** (each % is of its own open contracts; the total, which sets the stance, is on hover with the strikes and contracts): Nifty and Fin Nifty on round 100 strikes, Midcap on 50s (ATM ±1, OTM the next two), Bank Nifty on every 100 (OTM = 2–6 away). **Options = puts added minus calls added in every row** (since 30 Dec 2026; the short rows used option volatility before and read LONG on falls). It mostly repeats the index: futures and options agreeing is one signal, not two. 'Long build-up, short build-up, short covering, long unwinding' = open interest and the option's own price; they do not set the stance. **Likely close** (Rest of today) = the range the official close falls in 80 times in 100, from option volatility and the time left; strike chances are on hover. It names no side. Same measured answer: none calls the direction (the Tonight edge has faded since Aug 2026).")


def table(rows: list, t, path: list, cards: dict, far: list = (), first: str = "Trade horizon",
          names: tuple = ("FUTURES", "OPTIONS"), bg: str = fo.HEADER_BG, shut: bool = False) -> str:
    """rows = [(Rung, futures half, options half)], far = far_rows() → the table's HTML (no newline: st.markdown).
    first / names / bg = the header's words and colour (Index Management draws one table per bucket); shut = the
    session is over although t is earlier (its log stopped)."""
    th = (f"background:{bg};color:#fff;font-weight:700;text-align:left;padding:7px 8px;"
          "border:1px solid #0e1117;white-space:nowrap;overflow:hidden;text-overflow:ellipsis")
    td = fo._TD
    head = (f"<tr><th rowspan='2' style='{th}'>{first}</th>"
            + "".join(f"<th colspan='2' style='{th};text-align:center'>{n}</th>" for n in names) + "</tr><tr>"
            + "".join(f"<th style='{th}'>{h}</th>" for h in ("Stance", "Now / since") * 2) + "</tr>")
    body, above = [], None

    def line(name: str, clock: str, rd: str, over: bool, fr: dict, op: dict, top: str = "", up: str = "",
             extra: str = "") -> str:
        if clock.startswith("market close"):
            clock = f"<b style='color:#ffb74d'>{clock}</b>"
        lab = (f"<b>{name}</b> <span style='opacity:.6'>ⓘ</span><div style='font-size:0.82rem;margin-top:3px'>"
               f"{clock}</div>" + (f"<div style='{_SM}'>{rd}</div>" if rd else "") + extra)
        c = cards.get(name)
        lab = f"<div class='ldc{up}' tabindex='0'>{lab}<div class='ldcard'>{c}</div></div>" if c else lab
        s = td + top
        return (f"<tr><td style='{s}'>{lab}</td><td style='{s}'>{stance_cell(fr, over)}</td>"
                f"<td style='{s}'>{since_cell(fr, path, over)}</td>"
                f"<td style='{s};border-left:2px solid {bg}'>{stance_cell(op, over)}</td>"
                f"<td style='{s}'>{since_cell(op, path, over)}</td></tr>")
    for i, (g, fr, op) in enumerate(rows):
        clock = CLOSED if shut else window(g, t)
        starts = (fr["bar0"], op["bar0"])
        rd = reads_text(g, starts[0] if starts[0] is not None else starts[1], t, starts == above)
        above = starts
        body.append(line(g.name, clock, rd, clock == CLOSED, fr, op, up=" ldup ldmid" if far and i > 1 else ""))
    for i, x in enumerate(far):
        body.append(line(x.name, x.clock, x.reads, x.over, x.fut, x.opt, "" if i else f";border-top:2px solid {bg}",
                         " ldup" if i else " ldup ldmid", x.extra))    # two rows lie below the first: opens part-way up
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
            cards[g.name] = zones_part(fr, op) + card(g, L, ob.get(g.w), hh.month_line(months, L, g.w, "00:00", day, g.mn) + tail) + morning_text(g, t)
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
        for name, make in ((dc.TODAY, lambda: dc.today_card(L, months, b60, day, tail)),
                           (dc.BTST, lambda: dc.btst_card(L, months, b60)), (DAYS, days_card)):
            with contextlib.suppress(Exception):
                cards[name] = "".join(zones_part(x.fut, x.opt) for x in far if x.name == name) + make()
        with contextlib.suppress(Exception):
            cards[dc.TODAY] = cr.card(close, ch[-1] if ch else None) + cards.get(dc.TODAY, "")
    except Exception as exc:                                 # noqa: BLE001 - the six short rows still draw
        far = []
        st.caption(f"Rest of today, Tonight and Next 1–2 days not shown: {type(exc).__name__}")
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
        st.markdown(table(rows, t, path, cards, far, shut=closed), unsafe_allow_html=True)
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
