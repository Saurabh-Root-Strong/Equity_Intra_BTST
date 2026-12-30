"""One line above the trade horizon tables: what KIND of day is it so far? (user, 24 Dec 2026: "what the day
is in text, like quiet, trending, consolidation"; the first version only judged quiet, 11:00 – 14:00.)

At every finished 5-min bar from 10:20, on the index's own level, first rule that fits:
  ROUND TRIP          went at least half a usual day's range away from yesterday's close and is back near it
  TRENDING UP / DOWN  range not small, and at least 60% of it kept as a net move from the open
  VOLATILE            range 1.25 x usual or more without such a net move (both ways)
  QUIET               the day's range under 0.75 x usual AND the last hour's under 0.8 x
  CONSOLIDATION       the rest: moving sideways inside its range
Usual = median of the last 20 sessions at the same time of day. A new name counts after 3 bars in a row
(15 min), which gives about 3 changes a day (4 with 2 bars).

MEASURED 24 Dec 2026 (4 indices, 198 sessions Feb – Dec 2026, 5-min closes):
  STAY     of days with a name at that time, how many still had it at the close (per 100).
  after    direction: nothing usable. TRENDING UP was followed by −8 bp to the close at 12:00, TRENDING DOWN
           by −14 (t about 2, one falling stretch of market): the name describes, it does not call.
  QUIET    with both quiet signs the rest of the day stayed quiet (range under 0.7 x usual) 40 in 100, big
           (over 1.5 x) 7; with none 12 and 27. Volume, OI added, option volume added nothing.
  options  buying the ATM straddle at 11:00 – 13:00 and selling at 15:10 lost in every group (99 dates).
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import fut_outlook as fo

DAY_X, HOUR_X, WIDE_X = 0.75, 0.80, 1.25
NET = 0.60                                   # share of the day's range kept as a net move from the open
AWAY, NEAR = 0.50, 0.12                      # round trip: went this far / is back this near, in usual day ranges
HOLD = 3                                     # bars in a row before a new name counts
FROM = "10:20"                               # the first bar with a whole hour behind it
QUIET_FROM, QUIET_TO = "11:00", "14:00"      # where the quiet odds were measured
SESSIONS, NEED = 20, 10                      # sessions looked back, and the fewest usable ones
H = 60 // fo.BAR                             # bars in the last hour
KINDS = {"UP": ("▲ TRENDING UP", "#1e8e3e"), "DOWN": ("▼ TRENDING DOWN", "#d32f2f"), "BACK": ("↩ ROUND TRIP", "#6a1b9a"),
         "WIDE": ("⇅ VOLATILE, BOTH WAYS", "#c2410c"), "QUIET": ("QUIET", "#b26a00"), "CONS": ("■ CONSOLIDATION", "#5f6368")}
STAY = {"UP": (44, 49, 61, 71), "DOWN": (59, 69, 69, 76), "BACK": (13, 17, 23, 36), "WIDE": (34, 49, 57, 60),
        "QUIET": (34, 39, 45, 52), "CONS": (40, 46, 47, 55)}
STAY_AT = ("11:00", "12:00", "13:00", "14:00")


def spans(u: pd.DataFrame, seen: pd.DataFrame) -> tuple:
    """Bars (rows HH:MM) x sessions (columns) → (day's range so far, last hour's range), % of the level. NaN where
    the log started after 09:30 or has holes: a range with a hole in it reads too small, i.e. falsely quiet."""
    seen = seen.astype(float).where(u.notna(), 0.0)
    ok = (u.apply(lambda s: s.first_valid_index() or "99") <= "09:30") & (seen.expanding().mean() >= 0.85)
    day = (u.cummax() - u.cummin()) / u * 100
    hour = (u.rolling(H + 1).max() - u.rolling(H + 1).min()) / u * 100
    return day.where(ok), hour.where(ok & (seen.rolling(H).mean() >= 0.75))


def usual(hist: pd.DataFrame, code: str, day: dt.date) -> tuple | None:
    """(usual day's range so far, usual last hour) per bar and the usual FULL day's range, % of the level."""
    h = hist[(hist["code"] == code) & (hist["d"] < pd.Timestamp(day)) & (hist["hm"] >= "09:20")]
    h = h[h["d"].isin(np.sort(h["d"].unique())[-SESSIONS:])]
    if h.empty:
        return None
    u = h.pivot_table(index="hm", columns="d", values="u", aggfunc="last")
    d, r = spans(u, h.assign(k=h["nr"].fillna(0) > 0).pivot_table(index="hm", columns="d", values="k", aggfunc="last") > 0)
    med = lambda x: x.median(axis=1).where(x.notna().sum(axis=1) >= NEED)                     # noqa: E731
    full = d.loc[:, d.loc["15:00"].notna()].ffill().iloc[-1] if "15:00" in d.index else pd.Series(dtype=float)
    if len(full) < NEED:
        return None
    return med(d), med(r), float(full.median())


def kind(day_x: float, hour_x: float, u: float, op: float, hi: float, lo: float, pc: float | None, full: float) -> str | None:
    """The day's name at one bar; `full` = a usual day's range in points."""
    if not (np.isfinite(day_x) and np.isfinite(hour_x)):
        return None
    if pc and max(hi - pc, pc - lo) >= AWAY * full and abs(u - pc) <= NEAR * full:
        return "BACK"
    if day_x >= DAY_X and hi > lo and abs(u - op) >= NET * (hi - lo):
        return "UP" if u > op else "DOWN"
    if day_x >= WIDE_X:
        return "WIDE"
    return "QUIET" if day_x < DAY_X and hour_x < HOUR_X else "CONS"


def read(hist: pd.DataFrame | None, code: str, day: dt.date, path: list, prev: float | None = None) -> dict:
    """{'k': name, 'since', 'day', 'hour', …} or {'why': why nothing is said}. `path` = the session's (time,
    index level) up to the moment on screen; only finished 5-min bars count. `prev` = yesterday's close."""
    if not path:
        return {"why": "no index readings"}
    now = pd.Timestamp(path[-1][0])
    if f"{now:%H:%M}" < FROM:
        return {"why": f"too early to name the day (from {FROM})"}
    if hist is None or hist.empty:
        return {"why": "usual ranges still loading"}
    b = fo.day_bars([t for t, _u in path], [u for _t, u in path])
    b = b[b["bar"].map(lambda x: fo.complete(x, now)).astype(bool) & (b["bar"].dt.strftime("%H:%M") >= "09:20")]
    b = b.assign(hm=b["bar"].dt.strftime("%H:%M")).set_index("hm")
    use = usual(hist, code, day)
    if use is None:
        return {"why": "too few earlier sessions to compare with"}
    d, h = spans(b[["u"]], (b["nr"] > 0).to_frame("u"))
    dx, hx = d["u"] / use[0].reindex(b.index), h["u"] / use[1].reindex(b.index)
    op, hi, lo = float(path[0][1]), b["u"].cummax(), b["u"].cummin()
    at = [x for x in b.index if x >= FROM]
    raw = [kind(dx[x], hx[x], b.at[x, "u"], op, hi[x], lo[x], prev, use[2] / 100 * b.at[x, "u"]) for x in at]
    if not at or raw[-1] is None:
        return {"why": "gaps in the index log"}
    k = fo.settle(raw, HOLD)
    i = len(k) - 1
    while i > 0 and k[i - 1] == k[-1]:
        i -= 1
    u, x = float(path[-1][1]), at[-1]
    return {"k": k[-1], "raw": raw[-1], "since": at[i], "hm": x, "day": float(dx[x]), "hour": float(hx[x]), "u": u, "op": op,
            "prev": prev, "hi": max(float(hi[x]), u), "lo": min(float(lo[x]), u), "done": now.time() >= dt.time(15, 29)}


TIP = ("What kind of day it is so far, from the index's own moves; a new name counts after 15 minutes. "
       f"TRENDING UP / DOWN = at least {NET * 100:.0f}% of the day's range is kept as a move from the open. ROUND TRIP = went well "
       "away from yesterday's close and is back near it. VOLATILE = a wide day (1.25x usual or more) without such a move. "
       f"QUIET = the day's range under {DAY_X:g}x usual and the last hour under {HOUR_X:g}x. CONSOLIDATION = the rest, sideways. "
       f"Usual = the middle value of the last {SESSIONS} sessions at the same time. Kept to the close = how many of 100 such "
       "days still had the same name at the close (198 sessions, 4 indices). Measured: no name told which way the index "
       "went next, and buying the at-the-money call + put lost on average on quiet and on other days. It changes no stance.")


def _pct(a: float, b: float) -> str:
    return f"{(a / b - 1) * 100:+.2f}%".replace("-", "−")


def where(r: dict) -> str:
    """What happened, in words."""
    out = []
    if r["k"] == "BACK" and r["prev"]:
        up = r["hi"] - r["prev"] >= r["prev"] - r["lo"]
        out.append(f"went {'up' if up else 'down'} {_pct(r['hi'] if up else r['lo'], r['prev'])}, now {_pct(r['u'], r['prev'])} "
                   "from yesterday's close")
    else:
        if r["prev"]:
            out.append(f"{_pct(r['u'], r['prev'])} from yesterday's close")
        out.append(f"{_pct(r['u'], r['op'])} from the open")
        p = (r["u"] - r["lo"]) / (r["hi"] - r["lo"]) if r["hi"] > r["lo"] else .5
        out.append("near the day's high" if p >= .8 else "near the day's low" if p <= .2 else "inside the day's range")
    return ", ".join(out)


def html(r: dict, expiry: bool = False) -> str:
    """The line; `expiry` = an index option expires today: buying was not measured then."""
    box = f"<div title='{fo._tip(TIP)}' style='font-size:0.86rem;margin:0 0 8px;cursor:help'><b>Day {{}}:</b> "
    if "k" not in r:
        return f"{box.format('so far')}<span style='opacity:.65'>{r['why']}</span></div>"
    word, col = KINDS[r["k"]]
    act = "calm" if r["hour"] < HOUR_X else "active" if r["hour"] > WIDE_X else "normal"
    bits = [where(r), f"range <b>{r['day']:.1f}×</b> usual"]
    if not r["done"]:
        bits.append(f"last hour <b>{r['hour']:.1f}×</b> ({act})")
        n = [i for i, t in enumerate(STAY_AT) if r["hm"] >= t]
        if n and r["hm"] <= "15:00":
            bits.append(f"such days kept this name to the close {STAY[r['k']][n[-1]]} in 100")
        if r["k"] == r["raw"] == "QUIET" and QUIET_FROM <= r["hm"] <= QUIET_TO and not expiry:
            bits.append("<b>poor time to buy options</b>")
    return (f"{box.format('was' if r['done'] else 'so far')}<span style='background:{col};color:#fff;font-weight:700;padding:1px 8px;"
            f"border-radius:4px;white-space:nowrap'>{word}</span> since {r['since']} · " + " · ".join(bits)
            + " <span style='opacity:.6'>ⓘ</span></div>")


def line(code: str, day: dt.date, path: list) -> str:
    """The line for one index and moment. Never raises."""
    try:
        from . import index_fno as f
        exp = str(day) in {str(e)[:10] for e in f.logged_expiries(code, day)}
        return html(read(fo.history().get("intra"), code, day, path, f.prev_close(code, day)), exp)
    except Exception as exc:                                 # noqa: BLE001 - the tables below still draw
        return f"<div style='opacity:.6;font-size:0.8rem'>Day so far: not read ({type(exc).__name__})</div>"
