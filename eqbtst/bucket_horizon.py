"""Bucket trade horizon — the Index F&O page's 🧭 "F&O trade horizon" table, for the buckets an index
is made of (Nifty 50 = Top 10 / Next 10 / Rest 30), on the Index Management lane (user, 22 Dec 2026).

One table per bucket, the master table's shape: FUTURES Stance + Now, OPTIONS Stance + Now, one row
per trade horizon. The stance cell is fut_outlook.stance_html with fut_outlook.track (the same 10-min
confirmation, screen time, day ribbon), so a bucket cell reads exactly like an Index F&O cell.

WHAT EACH ROW READS (5-min bars, the bucket summed from its stocks — this page's own log)
  Next 1–2 hours   futures: the last 60 min of the bucket's stock futures — OI change in ₹ Cr (all
                   months) x the bucket's index-weighted futures price move → build-up / covering.
                   options: the last 60 min change of the buyer/writer read (bullish − bearish ₹ Cr,
                   option_positioning, OI x IV) as a share of the bucket's whole option book.
  Next 30 min – 1 hour (behind the 30m–1h switch, off by default, user 24 Dec 2026)
                   the same two reads against 30 minutes ago, with their own floors.
  Rest of today    futures: the day so far vs yesterday's close (same two numbers).
                   options: puts − calls added since yesterday (₹ notional), share of the book.
  Tonight (BTST)   futures: the bucket's close-strength (where its futures price sits in the day's
                   range). options: puts − calls added, held into the close.
  Next 1–2 days    DCM's per-stock 5-session words (the board's Fut 1–2d / Opt 1–2d), weighted by
                   index weight: a side needs NEXT_VOTE of the bucket's weight net on it.

Same arithmetic for history and live (bucket_bars); the reads are DESCRIPTIONS — see STUDY.

MEASURED 22 Dec 2026 (scratchpad bh/*.py; 41 logged sessions x 4 indices, 13 Oct–21 Dec 2026, buyer/
writer read from 3 Nov; bands set from the reads' spread BEFORE outcomes were looked at; checks every
15 min 10:15–14:30; outcome = the INDEX):
  * Live stock-futures OI almost never falls: covering / unwinding = 1.7% of 60-min reads, 0.7% of
    day reads (NSE's live count runs high). The futures 'state' is in effect the bucket's PRICE side.
  * Next 1–2 h: nothing. Every bucket read, futures or options, any bucket: the next 2 h's signed
    move inside noise (IC −0.03..+0.12); the index's own last hour reads as well (IC +0.15).
  * Rest of today: futures day read = the price so far (index's own move does the same). Options
    'calls added more' (SHORT) was followed by the index RISING to the close (−9..−18 bp signed) —
    calls are added on up days; this period drifted up. Not a call either way.
  * Tonight: close-strength / puts − calls at the close → next open: 24–64 days per cell, thin.
  * ONE LEAN: Top bucket LONG while the Rest bucket is SHORT (futures day read) → index to the close
    +44 bp, up 74 in 100 (324 checks, 36 index-days, 19 dates; date-clustered 90% range +3..+85);
    both halves (Oct–Nov +65, Dec +16) and all 4 indices positive; all checks +9 bp. About 40 cells
    were tested, one regime, 19 dates: a lean to WATCH, not an edge. Top SHORT / Rest LONG: +2 bp.
MEASURED 24 Dec 2026, the 30-min row (futures 41 dates, options 31, 4 indices, every size bucket; entry at
the reading after a confirmed turn; outcome = the INDEX; 90% ranges resample whole dates):
  * How long: median 20 min; 30 min or more 39 in 100 (futures) / 36 (options); an hour 12 / 8.
  * Direction: nothing. After 30 min futures +0.4 bp [-0.7, +1.5], with the call 52 in 100; options -0.4
    [-1.2, +0.4], 49. After 60 min +0.1 [-1.2, +1.5], 50; options +0.4 [-0.7, +1.5], 48. No bucket stood
    out, and LONG and SHORT changed sign between the two halves of the days.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import fut_outlook as fo
from . import half_hour as hh
from . import oi_levels as olv

BAR, B60 = fo.BAR, fo.B60
B30 = hh.W                       # bars in the 'Next 30 min – 1 hour' row's look-back
FULL_HOUR, BTST_RAW = fo.FULL_HOUR, fo.BTST_RAW
FULL_HALF = hh.FULL              # 09:45: the first check with 30 minutes of trading behind it
SESSION = (dt.time(9, 15), dt.time(15, 30))
# A bar counts as READ when the series' newest reading is at most STALE_MIN old at the bar's end — not
# only when a reading falls inside the bar. User, 22 Dec 2026: at 14:23 every row said "no reading in the
# last bar (log gap)" because ONE capture cycle took 6 min (14:14:45 → 14:20:54), leaving the 14:15–14:20
# bar empty. 43 logged sessions: readings every ~2.1 min; hiccups of 5–12 min (1–2 empty bars) on ~6
# sessions vs real outages of 24–148 min (Nov–early Dec). Two bars of tolerance passes every hiccup and
# still flags every outage within 10 min; a 60-min read on a value ≤10 min old is still that hour's read.
STALE_MIN = fo.STALE_MIN          # ONE knob for this table and the Index F&O page's

# Floors, set from the DISTRIBUTION of the reads on the logged sessions (22 Dec 2026, before any
# outcome was looked at): each leaves about a quarter of the checks FLAT, as the Index F&O floors do.
F60_OI = 0.0012           # 60-min futures OI change under 0.12% of the bucket's futures OI = no side
                          # (index_mgmt.BFUT_OI_FLOOR 0.03% per 15 min, x 4)
FDAY_OI = 0.001           # the day's futures OI change under 0.1% = no side (Index F&O: OI_MIN)
PX_FLOOR = 0.02           # futures price moved under 0.02 points of % = no side (index_mgmt.BFUT_PX_FLOOR)
O60_BAND = 0.001          # 60-min buyer/writer change under 0.1% of the option book = FLAT (25th pct)
ODAY_BAND = 0.006         # puts − calls added under 0.6% of the option book = FLAT (25th pct)
# The 30-min row's own floors (24 Dec 2026, 42 sessions, set from the SPREAD of the reads before any outcome
# was looked at). Half the window sees half the OI change and 0.66x the price move, so the hour's floors
# would leave it FLAT 42 in 100 (futures) / 31 (options); these give 22 / 24 against the hour's 20 / 24.
F30_OI = F60_OI / 2
PX30_FLOOR = 0.014
O30_BAND = 0.00075
NEXT_VOTE = 0.3           # DCM words: net weight share for a side (index_stance.OI_VOTE)
STUDY = {"sessions": 41, "from": "13 Oct", "to": "21 Dec 2026", "dates": 19, "idx_days": 36,
         "split_mean_bp": 44, "split_up": 74, "split_ci": (3, 85), "all_bp": 9, "rev_bp": 2, "cells": 40}
STATE_WORD = fo.STATE_WORD
STATE_SIDE = fo.STATE_SIDE


# ── one session → 5-min bucket bars ──────────────────────────────────────────────────────────
def _quorum(mem: list) -> int:
    from .index_mgmt import SERIES_QUORUM
    return max(1, int(np.ceil(len(mem) * SERIES_QUORUM)))


def _fut_parts(ser: dict, mem: list, weights: dict) -> dict:
    """Per reading: the bucket's futures OI change since yesterday (₹ Cr), its futures OI (₹ Cr)
    and its index-weighted futures move (% since yesterday) — bucket_fut_blocks' arithmetic."""
    if not ser or "oi" not in ser:
        return {}
    cols = [s for s in mem if s in ser["oi"].columns]
    need = _quorum(mem)
    if len(cols) < need:
        return {}
    oi, px = ser["oi"][cols], ser["px"][cols]
    ok = oi.notna().sum(axis=1) >= need
    w = pd.Series({s: float((weights or {}).get(s) or 0.0) for s in cols})
    if w.sum() <= 0:
        w[:] = 1.0
    den = px.notna().mul(w, axis=1).sum(axis=1).replace(0.0, np.nan)
    pxb = px.fillna(0.0).mul(w, axis=1).sum(axis=1) / den
    return {"lvl": oi.sum(axis=1, min_count=1)[ok], "gross": ser["gross"][cols].sum(axis=1, min_count=1)[ok],
            "px": pxb[ok]}


def option_book(book: dict, mem: list) -> float:
    """₹ Cr of every call and put open in the bucket's stocks at the last reading (contracts x lot x
    share price) — the yardstick the option reads are a share of."""
    tot = 0.0
    for s in mem:
        a = (book.get("last") or {}).get(s) or {}
        vs, lot, per = a.get("vs"), a.get("lot"), a.get("lots") or {}
        if vs:                       # each contract at its own expiry's lot (NSE lot revisions)
            for leg in ("C", "P"):
                for k, oi in (a.get(leg) or {}).items():
                    tot += oi * vs * (per.get(k, lot) / lot if lot else 1.0)
    return tot


def readings(book: dict, mem: list, weights: dict, tape: list | None = None) -> pd.DataFrame:
    """Per reading (union of the logs' times, each series carried forward): lvl, gross, px, cp,
    onet, ix — and which series were READ at that time (r_* = 1)."""
    from . import index_mgmt as im
    parts = dict(_fut_parts(book.get("ser") or {}, mem, weights))
    cp = im._bucket_sum(book.get("cp"), mem)
    if len(cp):
        parts["cp"] = cp
    net, _q = im._bucket_quad(book, mem)
    if net is not None and net.notna().any():
        parts["onet"] = net.dropna()
    if tape:
        ix = pd.Series({pd.Timestamp(e["t"]): float(e["last"]) for e in tape if e.get("last")})
        if len(ix):
            parts["ix"] = ix
    if not parts:
        return pd.DataFrame()
    fr = pd.concat({k: pd.Series(v, dtype=float) for k, v in parts.items()}, axis=1).sort_index()
    fr = fr[~fr.index.duplicated(keep="last")]
    if getattr(fr.index, "tz", None) is not None:
        fr.index = fr.index.tz_localize(None)
    tm = fr.index.time
    fr = fr[(tm >= SESSION[0]) & (tm <= SESSION[1])]
    for c in list(parts):
        fr[f"r_{c}"] = fr[c].notna().astype(float)
    return fr.ffill()


def bucket_bars(fr: pd.DataFrame) -> pd.DataFrame:
    """Readings → 5-min bars labelled by their END (fut_outlook.day_bars): the last value in the bar,
    carried over a bar with none; n_* = readings of that series in the STALE window ending at the
    bar's end (0 = a log gap: nothing read for STALE)."""
    if fr is None or fr.empty:
        return pd.DataFrame()
    vals = [c for c in fr.columns if not c.startswith("r_")]
    r = fr.resample(f"{BAR}min", label="right", closed="right")
    b = r[vals].last().ffill()
    ends = b.index.values
    for c in vals:
        if f"r_{c}" not in fr:
            b[f"n_{c}"] = 0.0
            continue
        tr = fr.index.values[fr[f"r_{c}"].to_numpy() > 0]          # sorted: fr is
        b[f"n_{c}"] = (np.searchsorted(tr, ends, side="right")
                       - np.searchsorted(tr, ends - np.timedelta64(STALE_MIN, "m"), side="right")).astype(float)
    if "px" in fr:                       # close-strength from EVERY reading, not bar ends
        p = fr["px"]
        clr = (p - p.cummin()) / (p.cummax() - p.cummin()).replace(0, np.nan)
        b["clr"] = clr.resample(f"{BAR}min", label="right", closed="right").last()
    b.index.name = "bar"
    b = b.reset_index()
    b["hm"] = b["bar"].dt.strftime("%H:%M")
    return add_reads(b)


def _fstate(dl, dp, g, floor: float, px_floor: float = PX_FLOOR):
    """₹ OI change x price move → LB / SB / SC / LU, '' = moved under the floors (FLAT), None = unknown."""
    out = []
    for a, p, gg in zip(dl, dp, g):
        if not (np.isfinite(a) and np.isfinite(p)):
            out.append(None)
        elif (np.isfinite(gg) and gg > 0 and abs(a) < floor * gg) or abs(p) < px_floor or a == 0:
            out.append("")
        else:
            out.append(("LB" if p > 0 else "SB") if a > 0 else ("SC" if p > 0 else "LU"))
    return out


def _side(x, band):
    if x is None or not np.isfinite(x):
        return None
    return 1 if x >= band else (-1 if x <= -band else 0)


STATE_COLS = ("f60", "f30", "fday")      # futures states: text or None


def add_reads(b: pd.DataFrame) -> pd.DataFrame:
    """The row reads per bar, from the past only (NaN / None where not readable)."""
    b = b.copy()
    nan = pd.Series(np.nan, index=b.index)
    seen = {c: b.get(f"n_{c}", nan).fillna(0) > 0 for c in ("lvl", "onet", "cp", "px")}
    if "lvl" in b:
        for key, n, floor, px_floor in (("f60", B60, F60_OI, PX_FLOOR), ("f30", B30, F30_OI, PX30_FLOOR)):
            dl, dp = b["lvl"] - b["lvl"].shift(n), b["px"] - b["px"].shift(n)
            ends = seen["lvl"] & seen["lvl"].shift(n, fill_value=False)
            st = _fstate(dl, dp, b["gross"], floor, px_floor)
            b[key] = [s if e else None for s, e in zip(st, ends)]
            b[f"{key}_dl"], b[f"{key}_dp"] = dl, dp
        b["fday"] = _fstate(b["lvl"], b["px"], b["gross"], FDAY_OI)
    else:
        b["f60"] = b["f30"] = b["fday"] = None
        b["f60_dl"] = b["f60_dp"] = b["f30_dl"] = b["f30_dp"] = np.nan
    if "clr" not in b:
        b["clr"] = np.nan
    for c in STATE_COLS:
        b[c] = b[c].astype(object)
    return b


def side_f(state) -> int | None:
    """A futures state → +1 / −1 / 0 (moved under the floors) / None (unknown)."""
    if state is None or (isinstance(state, float) and np.isnan(state)):
        return None
    return STATE_SIDE.get(state, 0)


def side_clr(x) -> int | None:
    if x is None or not np.isfinite(x):
        return None
    return {"strong": 1, "weak": -1, "mid": 0}[fo.clr_band(x)]


def opt_reads(b: pd.DataFrame, obook: float) -> pd.DataFrame:
    """Option shares of the book: o60 / o30 = 60- / 30-min buyer/writer change, oday = puts − calls added."""
    b = b.copy()
    for key, n in (("o60", B60), ("o30", B30)):
        if "onet" in b and obook > 0:
            ends = (b["n_onet"] > 0) & (b["n_onet"].shift(n, fill_value=0) > 0)
            b[key] = ((b["onet"] - b["onet"].shift(n)) / obook).where(ends)
        else:
            b[key] = np.nan
    b["oday"] = (-b["cp"] / obook) if "cp" in b and obook > 0 else np.nan
    return b


# ── the rows ─────────────────────────────────────────────────────────────────────────────────
ROWS = ("Next 1–2 hours", "Rest of today", "Tonight → tomorrow's open (BTST)", "Next 1–2 days (DCM)")
HALF = hh.ROW                            # 'Next 30 min – 1 hour', under the first row when its switch is on
# The two rows that look back a fixed time: reads, bars, first check, options line, and how each says it.
WINDOWS = {
    ROWS[0]: dict(f="f60", o="o60", n=B60, mins=60, first=FULL_HOUR, band=O60_BAND,
                  need="a whole hour", ends="the last hour"),
    HALF: dict(f="f30", o="o30", n=B30, mins=30, first=FULL_HALF, band=O30_BAND,
               need="30 minutes", ends="the last 30 minutes"),
}
ROLE = ("top", "next", "rest")          # a bucket's place in its index (Nifty Top 10 = Bank Top 2)
# A SECOND CUT, BY OWNER (Bank Nifty only, user 22 Dec 2026): the same members as private banks and
# government-owned (PSU) banks. The lists are DCM's (index_stance.PSU_BANKS / PVT_BANKS — called, never
# copied); a member in neither list is counted private, as DCM does, and the page names it.
OWNER_CODES = ("BANKNIFTY",)
PVT, PSU = "Private banks", "PSU banks"
OWNER_ROLE = {PVT: "pvt", PSU: "psu"}
ROLE_NAME = {"top": "top buckets, 4 indices", "next": "next buckets, 4 indices", "rest": "rest buckets, 4 indices",
             "pvt": "Bank Nifty private banks", "psu": "Bank Nifty PSU banks"}
CLR_SIDE = {"strong": 1, "weak": -1, "mid": 0}
OPT_WORD = {1: "🟢 helps the index up", -1: "🔴 pushes the index down", 0: "⚪ no clear side"}


def _rs(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{'+' if v >= 0 else '−'}₹{abs(v):,.0f} Cr"


def _pp(x: float, digits: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{digits}f}%".replace("-", "−")


# What the futures cell may SAY. Audit 22 Dec 2026 (scratchpad bh/audit_eod*.py): the live last reading
# vs NSE's end-of-day file, 41 sessions, 4 indices — stock futures OI CHANGE agreed in sign 61% (median
# error 177%; NSE's live count runs ~4% high on the level, which is the size of a day's change), the
# official file showed OI FALLING on 47% of stock-days, live on 8%. Bucket level: the build-up / covering
# word matched 54%, the LONG / SHORT side 92% (the side is the PRICE's). A volume-based correction did
# not help out of sample (sign 55%). So the cell names the price side and shows the live OI move as
# NSE's live count — never 'build-up' or 'covering', which the live feed cannot tell apart.
FUT_WORD = {"LB": "price up · live OI up", "SC": "price up · live OI down",
            "SB": "price down · live OI up", "LU": "price down · live OI down"}
FUT_OI_NOTE = ("Futures OI in these tables is NSE's live running count. Checked against NSE's end-of-day "
               "file (41 sessions, 4 indices): it runs high — stock futures OI fell on 47% of stock-days "
               "officially, 8% live — so build-up vs covering is NOT readable live (matched 54%). The "
               "futures side is the price's (matched the official 92%); the options numbers held up "
               "(calls − puts sign matched 94%).")


def _ftxt(state, dl=np.nan, dp=np.nan) -> str:
    """'🔴 price down · live OI up · futures −0.38%, OI +₹236 Cr'."""
    if side_f(state) is None:                    # None, or the NaN pandas makes of it in a text column
        return "not read (log gap)"
    word = (f"{'🟢' if STATE_SIDE[state] > 0 else '🔴'} {FUT_WORD[state]}" if state in FUT_WORD
            else "⚪ moved under the floors")
    nums = []
    if np.isfinite(dp):
        nums.append(f"futures {dp:+.2f}%".replace("-", "−"))
    if np.isfinite(dl):
        nums.append(f"OI {_rs(dl)}")
    return word + (" · " + ", ".join(nums) if nums else "")


def _drivers(book: dict, mem: list, t0, t1) -> str:
    """The two kinds of option trading that grew most between t0 and t1: 'PW+ ₹120 Cr · CB+ ₹40 Cr'."""
    from . import index_mgmt as im
    _net, quad = im._bucket_quad(book, mem)
    if quad is None or quad.empty:
        return ""
    q = quad.ffill()
    a, z = q[q.index <= t0], q[q.index <= t1]
    if a.empty or z.empty:
        return ""
    d = (z.iloc[-1] - a.iloc[-1]).dropna()
    d = d[d > 0].sort_values(ascending=False).head(2)
    return " · ".join(f"{im.CP_DRIVER[tuple(k.split('|'))]} ₹{v:,.0f} Cr" for k, v in d.items())


def _track(b: pd.DataFrame, mask, sides: list, now) -> dict | None:
    if not mask.any():
        return None
    return fo.track(list(b.loc[mask, "bar"]), [s for s, m in zip(sides, mask) if m], now)


NO_QUADS = "no buyer/writer read for this bucket yet"


def bucket_rows(b: pd.DataFrame, book: dict, mem: list, now, closed: bool,
                words: dict | None, hist: dict | None, role: str, expiry: bool = False,
                ended: str | None = None, half: bool = False) -> list:
    """[{h, fut: row, opt: row}] for one bucket — a row is fut_outlook's shape (stance, track,
    now, backed), so fut_outlook.stance_html draws it. `ended` = the time a finished session's
    log stopped short of the close (its reads are as of then). `half` = with the 30 min – 1 hour
    row, second. Never raises."""
    out = []
    hm = pd.Timestamp(now).strftime("%H:%M") if now is not None else ""
    last = b.iloc[-1] if len(b) else None
    seen_f = (b.get("n_lvl", pd.Series(0, index=b.index)).fillna(0) > 0) if len(b) else None
    seen_o = (b.get("n_onet", pd.Series(0, index=b.index)).fillna(0) > 0) if len(b) else None
    seen_c = (b.get("n_cp", pd.Series(0, index=b.index)).fillna(0) > 0) if len(b) else None
    seen_p = (b.get("n_px", pd.Series(0, index=b.index)).fillna(0) > 0) if len(b) else None

    def mk(stance_side, track, now_txt, key=None):
        r = {"now": now_txt, "track": track, "backed": ""}
        sd = stance_side
        if track and track.get("since") is not None and stance_side is not None and not track.get("daily"):
            sd = track["side"]                       # the CONFIRMED side (10-min rule)
        r["stance"] = None if sd is None else fo.SIDE_NAME[sd]
        if key and hist and track and track.get("since") is not None and not closed:
            r["track"] = dict(track, held=held_line(hist, key, role, hm, sd,
                                                    pd.Timestamp(now).normalize() if now is not None else None))
        return r

    for h in (ROWS[0], HALF, *ROWS[1:]) if half else ROWS:
        fut = opt = None
        try:
            if h in WINDOWS:
                W = WINDOWS[h]
                fk, ok, mins = W["f"], W["o"], W["mins"]
                early = f"{hm} — the {mins}-min read needs {W['need']} of trading (from {W['first']})"
                if last is None or "lvl" not in b:
                    fut = {"now": "no futures readings for this bucket", "stance": None}
                elif closed:
                    fut = {"now": "market closed", "stance": None}
                elif hm < W["first"]:
                    fut = {"now": early, "stance": None}
                else:
                    m = (b["hm"] >= W["first"]) & b["lvl"].notna()
                    sides = [side_f(s) if k else None for s, k in zip(b[fk], seen_f)]
                    fut = mk(side_f(last[fk]), _track(b, m, sides, now),
                             f"last {mins} min: {_ftxt(last[fk], last[fk + '_dl'], last[fk + '_dp'])}", fk)
                if closed:
                    opt = {"now": "market closed", "stance": None}
                elif last is None or "onet" not in b:
                    opt = {"now": NO_QUADS, "stance": None}
                elif hm < W["first"]:
                    opt = {"now": early, "stance": None}
                elif not np.isfinite(last.get(ok, np.nan)):
                    opt = {"now": f"no buyer/writer read at both ends of {W['ends']} (log gap)", "stance": None}
                else:
                    m = (b["hm"] >= W["first"]) & b[ok].notna()
                    sides = [_side(x, W["band"]) if k else None for x, k in zip(b[ok], seen_o)]
                    t1 = last["bar"]
                    drv = _drivers(book, mem, t1 - pd.Timedelta(minutes=mins), t1)
                    sd = _side(last[ok], W["band"])
                    opt = mk(sd, _track(b, m, sides, now),
                             f"last {mins} min: buyer/writer read "
                             f"{_rs(last['onet'] - b['onet'].shift(W['n']).iloc[-1])} "
                             f"({_pp(last[ok], 2)} of the option book) · {OPT_WORD.get(sd, '—')}"
                             + (f" · grew most: {drv}" if drv else ""), ok)
            elif h == ROWS[1]:
                if last is None or "lvl" not in b:
                    fut = {"now": "no futures readings for this bucket", "stance": None}
                else:
                    sides = [side_f(s) if k else None for s, k in zip(b["fday"], seen_f)]
                    base = last["gross"] - last["lvl"]
                    pct = f" ({last['lvl'] / base * 100:+.1f}% of yesterday's)".replace("-", "−") if base > 0 else ""
                    fut = mk(side_f(last["fday"]), _track(b, b["lvl"].notna(), sides, now),
                             f"{hm} since yesterday's close: {_ftxt(last['fday'], last['lvl'], last['px'])}{pct}"
                             + (" · closed" if closed else ""), None if closed else "fday")
                if last is None or "cp" not in b or not np.isfinite(last.get("oday", np.nan)):
                    opt = {"now": "no option readings for this bucket", "stance": None}
                else:
                    sides = [_side(x, ODAY_BAND) if k else None for x, k in zip(b["oday"], seen_c)]
                    sd = _side(last["oday"], ODAY_BAND)
                    bw = (f" · buyer/writer read {_rs(last['onet'])}" if "onet" in b and np.isfinite(last["onet"])
                          else "")
                    opt = mk(sd, _track(b, b["oday"].notna(), sides, now),
                             f"{hm} since yesterday's close: calls − puts added {_rs(last['cp'])} "
                             f"({_pp(-last['oday'])} of the option book) → "
                             + {1: "🟢 puts added more (support under)", -1: "🔴 calls added more (cap above)",
                                0: "⚪ about even"}[sd] + bw, None if closed else "oday")
            elif h == ROWS[2]:
                when = (f"when the log ended ({ended}, not the close)" if ended else
                        "at the close" if closed else f"if it closed now ({hm})")
                if last is None or not np.isfinite(last.get("clr", np.nan)):
                    fut = {"now": "no futures price readings", "stance": None}
                else:
                    sides = [side_clr(x) if k else None for x, k in zip(b["clr"], seen_p)]
                    band = fo.clr_band(last["clr"])
                    tail = "" if closed or hm >= BTST_RAW else " · read firms up after 15:00"
                    fut = mk(CLR_SIDE[band], _track(b, b["clr"].notna(), sides, now),
                             f"bucket futures close-strength {last['clr']:.2f} = {band} {when} · day "
                             + f"{last['px']:+.2f}%".replace("-", "−") + tail, None if closed else "clr")
                    if hm >= BTST_RAW:                 # from 15:00 the close's read itself (Index F&O)
                        fut["stance"] = fo.SIDE_NAME[CLR_SIDE[band]]
                if last is None or "cp" not in b or not np.isfinite(last.get("oday", np.nan)):
                    opt = {"now": "no option readings for this bucket", "stance": None}
                else:
                    sides = [_side(x, ODAY_BAND) if k else None for x, k in zip(b["oday"], seen_c)]
                    sd = _side(last["oday"], ODAY_BAND)
                    opt = mk(sd, _track(b, b["oday"].notna(), sides, now),
                             f"positions held {when}: puts − calls added {_pp(last['oday'])} of the option book · "
                             + {1: "🟢 puts more", -1: "🔴 calls more", 0: "⚪ about even"}[sd],
                             None if closed else "oday")
                    if hm >= BTST_RAW:
                        opt["stance"] = fo.SIDE_NAME[sd]
            else:
                fut, opt = dcm_cells(words, mem)
            if expiry and h != ROWS[3]:
                # stock F&O expiry day: the dying month's futures OI drains all session (it reads as
                # covering / unwinding) and the options settle — same rule as the page's option charts
                opt = {"now": "stock F&O expiry day — options settle today; not read", "stance": None}
                if fut and fut.get("stance"):
                    fut["now"] = fut.get("now", "") + " · ⚠ expiry day: the expiring month's OI drains"
        except Exception as exc:                             # noqa: BLE001 - one broken cell says why
            fut = fut or {"now": f"not read: {type(exc).__name__}", "stance": None}
            opt = opt or {"now": f"not read: {type(exc).__name__}", "stance": None}
        out.append({"h": h, "fut": fut, "opt": opt})
    return out


# ── next 1–2 days: DCM's per-stock words, weighted ────────────────────────────────────────────
def _word_side(cell) -> int | None:
    """The leading 1–2 day word of a board F&O cell ('🔴 down ┃ …') → +1 / −1 / 0, None = no read."""
    if not isinstance(cell, str) or not cell.strip() or cell.strip().startswith("—"):
        return None
    w = cell.split("┃")[0].strip()
    if w.startswith("🟢"):
        return 1
    if w.startswith("🔴"):
        return -1
    if w.startswith("⚪"):
        return 0
    return None


def vote(cells: dict, weights: dict, mem: list) -> dict:
    """Index-weighted tally of the members' words: {side, up, dn, flat, none, wu, wd, net, n}."""
    w = {s: float((weights or {}).get(s) or 0.0) for s in mem}
    if sum(w.values()) <= 0:
        w = {s: 1.0 for s in mem}
    tot = sum(w.values())
    up = [s for s in mem if _word_side(cells.get(s)) == 1]
    dn = [s for s in mem if _word_side(cells.get(s)) == -1]
    fl = [s for s in mem if _word_side(cells.get(s)) == 0]
    wu, wd = sum(w[s] for s in up) / tot, sum(w[s] for s in dn) / tot
    read = len(up) + len(dn) + len(fl)
    net = wu - wd
    side = None if read < _quorum(mem) else (1 if net >= NEXT_VOTE else (-1 if net <= -NEXT_VOTE else 0))
    return dict(side=side, up=up, dn=dn, flat=fl, none=len(mem) - read, wu=wu, wd=wd, net=net, n=read)


def _vote_txt(v: dict, up: str, dn: str, day) -> str:
    when = f"DCM to {pd.Timestamp(day):%a %d %b}: " if day is not None else ""
    big = lambda xs: ", ".join(xs[:3]) + ("…" if len(xs) > 3 else "")      # noqa: E731
    return (f"{when}🟢 {up} {len(v['up'])} ({v['wu'] * 100:.0f}% of weight{': ' + big(v['up']) if v['up'] else ''}) · "
            f"🔴 {dn} {len(v['dn'])} ({v['wd'] * 100:.0f}%{': ' + big(v['dn']) if v['dn'] else ''}) · "
            f"⚪ {len(v['flat'])}" + (f" · — {v['none']} unread" if v["none"] else "")
            + f" · net {v['net'] * 100:+.0f}% (a side needs ±{NEXT_VOTE * 100:.0f}%)".replace("-", "−"))


def dcm_cells(words: dict | None, mem: list) -> tuple:
    if not words or words.get("err") or words.get("busy"):
        why = ("reading DCM in the background…" if words and words.get("busy") else
               (words or {}).get("err") or "DCM not read")
        return {"now": why, "stance": None}, {"now": why, "stance": None}
    out = []
    for col, up, dn in ((words["fut"], "up", "down"), (words["opt"], "bullish", "bearish")):
        v = vote(col, words.get("weights") or {}, mem)
        out.append({"now": _vote_txt(v, up, dn, words.get("day")),
                    "stance": None if v["side"] is None else fo.SIDE_NAME[v["side"]], "track": None})
    return tuple(out)


# ── history: earlier sessions, same bars (background build, incremental on disk) ─────────────
import threading as _threading
import time as _time

HIST_COLS = ["code", "d", "role", "bucket", "bar", "hm", "f60", "f30", "fday", "clr", "o60", "o30", "oday",
             "n_lvl", "n_onet", "n_cp", "n_px", "ix"]
AUTO_BUILD = True
RETRY_S = 300
_H: dict = {"frame": None, "err": "", "t": 0.0, "day": None, "persist": None}
_H_LOCK = _threading.Lock()
_H_THREAD = "bucket-horizon-build"


def _cache_path():
    from .index_mgmt import DATA_DIR
    return DATA_DIR / "bucket_horizon_v5.parquet"    # v5: + 30-min reads; v4: each contract at its own lot; v3: read = newest reading <= STALE_MIN old; v2: + PSU / private


def session_frame(code: str, d: dt.date) -> pd.DataFrame:
    """One finished session, every bucket → bars with reads (history rows)."""
    import json
    from . import index_mgmt as im
    try:
        meta = json.loads((im.DATA_DIR / f"meta_{code}_{d:%Y%m%d}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return pd.DataFrame()
    book = im._past_book(code, d)
    if not book:
        return pd.DataFrame()
    tape = [e for e in im._load_jsonl(im._path("tape", code, d)) if e.get("last")]
    w, _wd = im._weights_for(code, d, meta)
    parts = []
    groups = [(bk, list(mem), ROLE[min(i, 2)]) for i, (bk, mem) in enumerate((meta.get("buckets") or {}).items())]
    allm = list(dict.fromkeys(x for _bk, mem, _r in groups for x in mem))
    own, _unk, _why = owner_split(code, allm)
    groups += [(bk, mem, OWNER_ROLE[bk]) for bk, mem in own.items()]
    for bk, mem, role in groups:
        b = bucket_bars(readings(book, list(mem), w or {}, tape))
        if b.empty:
            continue
        b = opt_reads(b, option_book(book, list(mem)))
        b["code"], b["d"], b["bucket"], b["role"] = code, pd.Timestamp(d), bk, role
        for c in HIST_COLS:
            if c not in b:
                b[c] = np.nan
        parts.append(b[HIST_COLS])
    if not parts:
        return pd.DataFrame()
    x = pd.concat(parts, ignore_index=True)
    for c in STATE_COLS:
        x[c] = [s if isinstance(s, str) else None for s in x[c]]
        x[c] = x[c].astype(object)
    return x


RETRY_DAYS = 10


def drop_unread(old: pd.DataFrame, today: dt.date) -> pd.DataFrame:
    """Leaves out recent sessions stored without one futures or option read, so they are built again.
    22 Dec 2026: Fin Nifty and Midcap were built before NSE's end-of-day file for the day was in, came
    out empty, and would have stayed empty for good."""
    if old.empty:
        return old
    read = (old[["n_lvl", "n_cp"]].fillna(0) > 0).any(axis=1).groupby([old["code"], old["d"]]).transform("any")
    recent = old["d"] >= pd.Timestamp(today) - pd.Timedelta(days=RETRY_DAYS)
    return old[read | ~recent]


def build_history(today: dt.date | None = None) -> pd.DataFrame:
    from . import index_mgmt as im
    today = today or im._now().date()
    path = _cache_path()
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=HIST_COLS)
    old = drop_unread(old, today)
    have = set() if old.empty else set(zip(old["code"], old["d"].dt.date))
    new = []
    for code in fo.CODES:
        for d in sorted(im._logged_days(code)):
            if d < today and d.weekday() < 5 and (code, d) not in have and im._log_size("oi", code, d) > 0:
                try:
                    x = session_frame(code, d)
                except Exception as exc:                     # noqa: BLE001 - one bad day
                    im._log_error("bucket_horizon", f"{code} {d}: {exc!r}")
                    continue
                if not x.empty:
                    new.append(x)
    if new:
        old = pd.concat([o for o in (old, *new) if not o.empty], ignore_index=True)
        for c in STATE_COLS:
            old[c] = [s if isinstance(s, str) else None for s in old[c]]
            old[c] = old[c].astype(object)
        tmp = path.with_suffix(".tmp")
        old.to_parquet(tmp)
        import os
        os.replace(tmp, path)
    return old


def _build() -> None:
    try:
        f = build_history()
        _H.update(frame=f, persist=persistence(f))
    except Exception as exc:                                 # noqa: BLE001
        _H["err"] = f"bucket history: {type(exc).__name__}: {exc}"[:200]
    _H["t"] = _time.time()


def history() -> dict:
    """{frame, persist, busy, err}; starts the background build when needed. Never blocks."""
    busy = any(th.name == _H_THREAD and th.is_alive() for th in _threading.enumerate())
    need = _H["frame"] is None or _H.get("day") != dt.date.today()
    if need and not busy and AUTO_BUILD and _time.time() - _H["t"] > (RETRY_S if _H["err"] else 0):
        with _H_LOCK:
            if not any(th.name == _H_THREAD and th.is_alive() for th in _threading.enumerate()):
                _H["err"], _H["day"] = "", dt.date.today()
                _threading.Thread(target=_build, name=_H_THREAD, daemon=True).start()
                busy = True
    return {**_H, "busy": busy}


RUN_KEYS = tuple(W[k] for W in WINDOWS.values() for k in ("f", "o"))


def _sides(g: pd.DataFrame, key: str) -> list:
    if key == "fday":
        return [side_f(s) if k > 0 else None for s, k in zip(g["fday"], g["n_lvl"].fillna(0))]
    if key == "clr":
        return [side_clr(x) if k > 0 else None for x, k in zip(g["clr"], g["n_px"].fillna(0))]
    if key == "oday":
        return [_side(x, ODAY_BAND) if k > 0 else None for x, k in zip(g["oday"], g["n_cp"].fillna(0))]
    for W in WINDOWS.values():
        m = (g["hm"] >= W["first"]).to_numpy()
        if key == W["f"]:
            return [side_f(s) if (k > 0 and mm) else None for s, k, mm in zip(g[key], g["n_lvl"].fillna(0), m)]
        if key == W["o"]:
            return [_side(x, W["band"]) if (k > 0 and mm and np.isfinite(x)) else None
                    for x, k, mm in zip(g[key], g["n_onet"].fillna(0), m)]
    return []


def persistence(h: pd.DataFrame) -> dict:
    """Earlier sessions, same rules: hold = per check the confirmed side and whether it was still
    the read at the session's last check; runs = minutes each finished confirmed 60- / 30-min
    stance lasted (the day's last run is cut by the close, left out)."""
    if h is None or h.empty:
        return {"hold": pd.DataFrame(), "runs": {}}
    rows, runs = [], {k: [] for k in RUN_KEYS}          # runs: (session, minutes)
    for (code, d, role), g in h.groupby(["code", "d", "role"], sort=False):
        g = g.sort_values("bar")
        hm = g["hm"].to_numpy()
        if hm[-1] < "15:20":                 # the log stopped early: no close to compare with
            continue
        for key in ("fday", "clr", "oday"):
            sides = _sides(g, key)
            final = next((x for x in reversed(sides) if x is not None), None)
            if final is None:
                continue
            for h_, c, raw in zip(hm, fo.settle(sides), sides):
                if key == "clr" and h_ >= BTST_RAW:
                    c = raw
                if c is not None:
                    rows.append((code, d, role, key, h_, c, c == final))
        for key in RUN_KEYS:
            conf = fo.settle(_sides(g, key))
            n_ = 0
            for i, c in enumerate(conf):
                n_ += 1
                if i + 1 < len(conf) and conf[i + 1] != c:
                    if c is not None:
                        runs[key].append((d, n_ * BAR))
                    n_ = 0
    return {"hold": pd.DataFrame(rows, columns=["code", "d", "role", "key", "hm", "side", "held"]),
            "runs": {k: pd.DataFrame(v, columns=["d", "mins"]) for k, v in runs.items()}}


def held_line(hist: dict, key: str, role: str, hm: str, side, day=None) -> str:
    """'on earlier days a SHORT read at 12:35 was still the read at the close 76 in 100 (49 sessions)'.
    Only sessions BEFORE `day` (a past session shown never sees its own future)."""
    ps = (hist or {}).get("persist") or {}
    D = pd.Timestamp(day) if day is not None else None
    if key in RUN_KEYS:
        r = (ps.get("runs") or {}).get(key)
        if r is None or not len(r):
            return ""
        r = (r[r["d"] < D] if D is not None else r)["mins"].to_numpy(float)
        if len(r) < 30:
            return ""
        return (f"on earlier days a confirmed stance here lasted {np.median(r):.0f} min (median); "
                + (f"{(r >= 30).mean() * 100:.0f} in 100 lasted 30 min or more, "
                   f"{(r >= 60).mean() * 100:.0f} an hour or more" if key in (WINDOWS[HALF]["f"], WINDOWS[HALF]["o"])
                   else f"{(r >= 60).mean() * 100:.0f} in 100 lasted an hour or more"))
    hold = ps.get("hold")
    if hold is None or hold.empty or side is None:
        return ""
    x0 = hold[(hold["key"] == key) & (hold["side"] == side)]
    if D is not None:
        x0 = x0[x0["d"] < D]
    for own in (True, False):
        xx = x0[x0["role"] == role] if own else x0
        for w in (0, 15):
            lo_ = (pd.Timestamp(f"2000-01-01 {hm}") - pd.Timedelta(minutes=w)).strftime("%H:%M")
            hi_ = (pd.Timestamp(f"2000-01-01 {hm}") + pd.Timedelta(minutes=w)).strftime("%H:%M")
            x = xx[(xx["hm"] >= lo_) & (xx["hm"] <= hi_)]
            per = x.groupby(["code", "d"])["held"].mean() if len(x) else pd.Series(dtype=float)
            if len(per) >= 20:
                scope = ROLE_NAME.get(role, role) if own else "all buckets"
                when = f"at {hm}" if w == 0 else f"around {hm}"
                return (f"on earlier days a {fo.SIDE_NAME[side]} read {when} was still the read at the close "
                        f"{per.mean() * 100:.0f} in 100 ({len(per)} sessions, {scope})")
    return "too few earlier days to say how often it held"


# ── DCM words (background read, cached per day) ──────────────────────────────────────────────
AUTO_READ = True
_W: dict = {}
_W_LOCK = _threading.Lock()


def _prev_busday(day: dt.date) -> dt.date:
    d = day - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def _read_words(day: dt.date) -> dict:
    """The board's per-stock DCM words for the last DCM session BEFORE `day` (as Index F&O's
    'Next 1–2 days (DCM)' rows: EOD data, never the session shown)."""
    try:
        from . import fno
        df, meta = fno.positioning(_prev_busday(day))
        if df is None or df.empty:
            return {"err": "DCM: " + ((meta or {}).get("reason") or "no F&O words")}
        fc = next((c for c in df.columns if str(c).startswith("Fut")), None)
        oc = next((c for c in df.columns if str(c).startswith("Opt")), None)
        return {"fut": df[fc].to_dict() if fc else {}, "opt": df[oc].to_dict() if oc else {},
                "day": (meta or {}).get("date_used")}
    except Exception as exc:                                 # noqa: BLE001
        return {"err": f"DCM not read: {type(exc).__name__}"}


def dcm_words(day: dt.date) -> dict:
    """Cached per day; read in a background thread (~10 s the first time). Never blocks."""
    hit = _W.get(day)
    if hit and (not hit["res"].get("err") or _time.time() - hit["t"] < RETRY_S):
        return hit["res"]
    name = f"bucket-dcm-{day}"
    if not AUTO_READ:
        _W[day] = {"res": _read_words(day), "t": _time.time()}
        return _W[day]["res"]
    with _W_LOCK:
        if not any(th.name == name and th.is_alive() for th in _threading.enumerate()):
            def run():
                _W[day] = {"res": _read_words(day), "t": _time.time()}
            _threading.Thread(target=run, name=name, daemon=True).start()
    return {"busy": True}


# ── Res / Sup zones in INDEX points ───────────────────────────────────────────────────────────
# User, 22 Dec 2026: the Index F&O master table's Res / Sup lines, on these bucket tables. A bucket is
# not traded, so its levels are put on the INDEX's price: every change between two readings is credited
# to the 0.1% band of the index price at that reading (oi_levels.fut_zones' method). Inputs that held up
# against NSE's end-of-day file only: OPTIONS = the bucket's stock calls / puts opened (sign matched 94%);
# FUTURES = the bucket's futures TRADED value — the live futures OI change is NSE's running count that
# runs high (matched 61%), so "where OI was built" cannot be read for stocks.
# MEASURED 22 Dec 2026 (scratchpad bh/zones*.py; 31 sessions reaching the close x 4 indices x every
# bucket, 13 Oct–22 Dec; checks every 15 min 10:00–14:30; each pick compared with every OTHER band the
# index had traded in that day at the same distance; 90% ranges resample whole dates):
#   reached in the next 2 h: calls-added band above −2.5 in 100 (−7.5..+2.7), puts-added band below
#   +1.9 (−4.3..+8.4), futures-traded above −2.5 / below +3.8 (−2.2..+9.6) — inside noise; to the close
#   the same. Once touched, the index ended THROUGH them 3–5 in 100 MORE often than any band (noise) —
#   they did not hold. The calls band and the puts band were the SAME band 62 in 100 checks: mostly
#   where the index spent its time. So: where the bucket's positions were made, not walls.
ZONE_STUDY = {"sessions": 31, "dates": "13 Oct–22 Dec", "calls": -2.5, "puts": 1.9, "fut_up": -2.5,
              "fut_dn": 3.8, "through": "3–5", "same": 62}
ZONE_SHARE = 0.02          # a band needs >= 2% of what the bucket added / traded today (a few lots is not a level)
ZONE_MIN_STEPS = 10        # readings needed before any band is named
ZONE_ROWS = {ROWS[0]: "2h", HALF: "1h", ROWS[1]: "close"}
_ZCOL = (("zce", "c"), ("zpe", "p"), ("zfv", "v"))


def _naive(ix: pd.Index) -> pd.DatetimeIndex:
    ix = pd.DatetimeIndex(ix)
    return ix.tz_localize(None) if ix.tz is not None else ix


def zone_rec(book: dict, mem: list, tape: list | None) -> dict | None:
    """The bucket's calls opened (c), puts opened (p) and futures traded (v), Rs Cr, per 0.1% band of
    the INDEX price: {'u', 't', 'w', 'rec': frame [band x c/p/v], 'tot': per column}. A step = one
    reading to the next, the bucket's NET change summed over its stocks (a stock's first reading adds
    nothing — its change since yesterday did not happen there), only increases counted. None when the
    index tape or the readings are too thin."""
    if not tape or not mem:
        return None
    ix = pd.Series({pd.Timestamp(e["t"]): float(e["last"]) for e in tape if e.get("last")}, dtype=float)
    if ix.empty:
        return None
    ix.index = _naive(ix.index)
    ix = ix.sort_index()
    ix = ix[~ix.index.duplicated(keep="last")]
    ix = ix[(ix.index.time >= SESSION[0]) & (ix.index.time <= SESSION[1]) & (ix > 0)]
    if ix.empty:
        return None
    parts = {}
    for key, col in _ZCOL:
        fr = book.get(key)
        if fr is None or not len(fr):
            continue
        cols = [s for s in mem if s in fr.columns]
        if not cols:
            continue
        x = fr[cols].copy()
        x.index = _naive(x.index)
        x = x[(x.index.time >= SESSION[0]) & (x.index.time <= SESSION[1])]
        parts[col] = x.diff().sum(axis=1, min_count=1).clip(lower=0)
    if not parts:
        return None
    D = pd.DataFrame(parts).iloc[1:]
    if len(D) < ZONE_MIN_STEPS:
        return None
    at = ix.reindex(ix.index.union(D.index)).ffill().reindex(D.index)
    ok = at.notna().to_numpy()
    if not ok.any():
        return None
    w = float(ix.iloc[0]) * olv.ZONE
    D = D[ok].fillna(0.0)
    rec = D.groupby(np.floor(at[ok].to_numpy() / w).astype(int)).sum()
    return {"u": float(ix.iloc[-1]), "t": ix.index[-1], "w": w, "rec": rec, "tot": D.sum()}


def _cr(v: float) -> str:
    return f"₹{v:,.1f} Cr" if v < 10 else f"₹{v:,.0f} Cr"


def _band(z: dict, col: str, above: bool, lo: float, hi: float, word: str) -> tuple | None:
    """(middle, where it came from, (low, high)) of the band above / below the index — inside [lo, hi] —
    with the most `col`; None when no band carries ZONE_SHARE of the day's total."""
    rec, w = z["rec"], z["w"]
    if col not in rec:
        return None
    zu = int(np.floor(z["u"] / w))
    q = rec.index.to_numpy()
    keep = ((q > zu) if above else (q < zu)) & ((q + 1) * w >= lo) & (q * w <= hi)
    s = rec[col][keep]
    tot = float(z["tot"].get(col, 0.0))
    if s.empty or tot <= 0 or float(s.max()) < ZONE_SHARE * tot:
        return None
    b = int(s.idxmax())
    v = float(s.loc[b])
    return ((b + 0.5) * w, f"{word} {_cr(v)} while the index traded here ({v / tot * 100:.0f}% of today's)",
            (b * w, (b + 1) * w))


def zone_levels(z: dict | None, h: str, r: dict | None) -> tuple:
    """((futures Res, Sup), (options Res, Sup)) for one row — each (level, source, (low, high)) or None.
    Futures: the bands above / below the index where the bucket's futures traded most; options: calls
    opened most above, puts opened most below — inside the row's index range (IV x time left, the Index
    F&O page's); none inside → that range's edge (oi_levels._edge). No range (no IV read) → ±1.5%."""
    rng = (r or {}).get("range", {}).get(h) if r and not r.get("closed") else None
    out = []
    for picks in ((("v", "futures traded"), ("v", "futures traded")), (("c", "calls opened"), ("p", "puts opened"))):
        pair = []
        for (col, word), top in zip(picks, (True, False)):
            x = None
            if z:
                u = z["u"]
                lo, hi = rng[:2] if rng else (u * (1 - olv.ZONE_SPAN), u * (1 + olv.ZONE_SPAN))
                x = _band(z, col, top, lo, hi, word)
            if x is None and rng:
                x = olv._edge(rng, top, f" (no {word.split()[0]} band inside)")
            pair.append(x)
        out.append(tuple(pair))
    return out[0], out[1]


def zone_tip(R, S, bk: str, h: str, r: dict | None, futures: bool) -> str:
    rng = (r or {}).get("range", {}).get(h) if r and not r.get("closed") else None
    span = ("" if not rng else
            f"{'Next 2 h' if h == '2h' and rng[2] >= olv.H_MIN else 'Next 1 h' if h == '1h' and rng[2] >= 60 else f'To the close ({rng[2]:.0f} min)'} index range "
            f"{rng[0]:,.0f} – {rng[1]:,.0f} (ATM IV {r['iv']:.1f}, the Index F&O page's). ")
    what = ("where this bucket's stock futures TRADED most (₹, all live months; NSE's live futures OI runs "
            "high, so where OI was built cannot be read for stocks)" if futures else
            "where this bucket's stock calls were opened most (Res, above) / puts opened most (Sup, below)")
    s = ZONE_STUDY
    pm = lambda v: f"{v:+.1f}".replace("-", "−")                         # noqa: E731
    return (olv._src(R, S) + f" {bk}: a band = the 0.1% slice of the INDEX price in which the change happened — "
            f"{what}. {span}Measured 22 Dec 2026, {s['sessions']} sessions x 4 indices x every bucket "
            f"({s['dates']}): vs any other band the index had traded in at the same distance, reached in the next "
            f"2 h: calls band {pm(s['calls'])} in 100, puts band {pm(s['puts'])}, futures band {pm(s['fut_up'])} "
            f"above / {pm(s['fut_dn'])} below — noise; once touched the index went THROUGH {s['through']} in 100 "
            f"more often. The calls and puts bands were the same band {s['same']} in 100 checks (where the index "
            "spent its time). Where positions were made — not support / resistance walls.")


def zone_lines(z: dict | None, h: str, r: dict | None, bk: str, options: bool = True) -> tuple:
    """(futures html, options html) Res / Sup lines for a Now cell ('' = nothing to show)."""
    (fR, fS), (oR, oS) = zone_levels(z, h, r)
    u = z["u"] if z else (r or {}).get("u")
    warn = "⚠ before 09:45: index IV still settling" if r and r.get("early") and r.get("range") else ""
    fl = olv._rs(fR, fS, u, zone_tip(fR, fS, bk, h, r, True), warn)
    ol = olv._rs(oR, oS, u, zone_tip(oR, oS, bk, h, r, False), warn) if options else ""
    return fl, ol


def index_read(code: str, day: dt.date, upto: str | None = None) -> dict | None:
    """The Index F&O page's index read (spot, ATM IV, range per horizon) — the bands' range. None when
    the index's option chain is not logged or not readable."""
    try:
        from . import opt_outlook as oo
        _rows, L = oo.rows_for(code, day, oo.history(), upto)
        return olv.for_page(code, day, L, upto)
    except Exception:                                        # noqa: BLE001 - levels fall back to ±1.5%
        return None


# ── Entry zone / Exit zone / SL of a bucket's call (user, 23 Dec 2026: "same index, since, entry exit
# zone apply in Index Management as well") — Index F&O's own lines (call_plan.zones / html) on the bucket's
# bands. LOCKED like there: bands, index range and index price are all cut at the minute the bucket's stance
# was confirmed, so the SL never slides away with the price.
# MEASURED (scratchpad bh/plan_study.py, this code on every confirmed bucket call before 15:00; 32 dates
# 15 Oct–22 Dec x 4 indices x every bucket; outcome = the index, 2 h or to the close; 90% ranges resample
# whole dates): 6,717 plans (many overlap: buckets of one index share its path). Median risk 27 bp vs room
# to the exit 19 bp — exits come first more often because they are nearer, not because the call is right.
PLAN_MEASURED = ("MEASURED 23 Dec 2026 on these bucket calls (32 dates, 4 indices, every bucket, about 6,700 plans, many "
                 "overlapping): no edge. Taken at the call price: exit zone first 47 in 100, SL first 28, neither in "
                 "time 25, average -0.4 bp before costs (range -1.5 to +0.8); the SL was the further one (typical "
                 "risk 27 bp for 19 bp of room). Waiting for the entry zone: filled 52 in 100, then SL first 67 and "
                 "exit zone 15, average -1.6 bp (-2.7 to -0.6) - worse than not waiting. It bounds the loss; "
                 "it does not make the call right.")

PLAN_MEASURED_1H = ("MEASURED 24 Dec 2026 on these 30-minute bucket calls (33 dates, 4 indices, every bucket, about 6,500 "
                    "plans, many overlapping), over the next hour: no edge. Taken at the call price: exit zone first 47 "
                    "in 100, SL first 24, neither in time 29, average +0.2 bp before costs (range -0.4 to +0.9); the SL "
                    "was the further one (typical risk 23 bp for 14 bp of room). Waiting for the entry zone: filled 49 "
                    "in 100, then SL first 57 and exit zone 17, average -0.4 bp (-1.0 to +0.2). It bounds the loss; it "
                    "does not make the call right.")


def upto_call(book: dict, tape: list | None, t0) -> tuple:
    """(book, tape) as they stood at t0 — only what zone_rec reads."""
    out = {}
    for key, _c in _ZCOL:
        fr = book.get(key)
        if fr is not None and len(fr):
            out[key] = fr[_naive(fr.index) <= t0]
    tp = []
    for e in tape or []:
        t = pd.Timestamp(e["t"])
        if (t.tz_localize(None) if t.tz is not None else t) <= t0:
            tp.append(e)
    return out, tp


class CallPlans:
    """Zones at a call time, for every bucket of one redraw: what depends on the time only (index range,
    log cuts) is read once per call time. `at(mem, t0, h, side)` → {'fut', 'opt', 'early'}."""

    def __init__(self, code: str, day: dt.date, book: dict, tape: list | None, path: list,
                 upto: str | None = None):
        self.book, self.tape, self.path = book, tape, path
        self._t: dict = {}
        self._z: dict = {}
        try:
            from . import index_fno as f
            from . import opt_outlook as oo
            _rows, L = oo.rows_for(code, day, oo.history(), upto)
            self.prim, self.bars = (L or {}).get("prim"), (L or {}).get("b")
            self.chain = f.chain_log(code, day, self.prim) if self.prim else []
        except Exception:                                    # noqa: BLE001 - bands within ±1.5% are left
            self.prim, self.bars, self.chain = None, None, []

    def _at(self, t0) -> tuple:
        if t0 not in self._t:
            from . import call_plan as cp
            b = self.bars[self.bars["bar"] <= t0] if self.bars is not None and len(self.bars) else None
            try:
                rd = olv.read(cp.cut(self.chain, t0), b, self.prim)
            except Exception:                                # noqa: BLE001
                rd = None
            if rd and t0 - rd["t"] > pd.Timedelta(minutes=STALE_MIN):
                rd = None                                    # that log had stopped: an old range is not this call's
            before = [u for t, u in self.path if t <= t0]
            self._t[t0] = (rd, *upto_call(self.book, self.tape, t0), before[-1] if before else None)
        return self._t[t0]

    def at(self, mem: list, t0, h: str, side: int) -> dict:
        from . import call_plan as cp
        rd, book, tape, u = self._at(t0)
        key = (tuple(mem), t0)
        if key not in self._z:
            z = zone_rec(book, mem, tape)
            # above / below = against the price the ✓ / ✗ marks and the points are read from (one log)
            self._z[key] = dict(z, u=u) if z and u else z
        fut, opt = zone_levels(self._z[key], h, rd)
        return {"fut": cp.zones(side, *fut), "opt": cp.zones(side, *opt), "early": bool(rd and rd.get("early"))}


def plan_html(cell: dict, k: str, h: str, mem: list, plans: CallPlans | None, bk: str) -> str:
    """The three lines for a LONG / SHORT cell; '' = no call, or zones not readable (Res / Sup stay)."""
    from . import call_plan as cp
    c = cp.call_of(cell)
    if c is None or plans is None or not plans.path:
        return ""
    try:
        side, t0 = c
        P = plans.at(mem, t0, h, side)
        what = ("where its stock futures TRADED most" if k == "fut" else
                "where its stock calls (above) / puts (below) were opened most")
        z = dict(P[k], src=f"{bk}, bands of the INDEX price {what} up to then. {P[k]['src']}")
        # call_plan's evidence is about the index's own futures / options calls: these are the buckets'
        said = PLAN_MEASURED_1H if h == ZONE_ROWS[HALF] else PLAN_MEASURED
        return cp.html(z, plans.path, t0, P["early"]).replace(olv._plain(cp.MEASURED), olv._plain(said))
    except Exception:                                        # noqa: BLE001 - Res / Sup are left
        return ""


def add_levels(rows: list, z: dict | None, r: dict | None, bk: str, expiry: bool,
               mem: list | None = None, plans: CallPlans | None = None) -> list:
    """Under the Now cells of the rows in ZONE_ROWS (in place): a LONG / SHORT →
    Entry zone / Exit zone / SL set at the call; FLAT or no stance → the live Res / Sup."""
    for row in rows:
        h = ZONE_ROWS.get(row["h"])
        if not h:
            continue
        try:
            fl, ol = zone_lines(z, h, r, bk, options=not expiry)
        except Exception as exc:                             # noqa: BLE001 - one bad cell, not the table
            fl = ol = f"<div style='opacity:.6;font-size:0.76rem'>levels not read: {type(exc).__name__}</div>"
        for k, html in (("fut", fl), ("opt", ol)):
            if row.get(k) is not None:
                html = plan_html(row[k], k, h, mem or [], plans, bk) or html
                row[k]["now"] = row[k].get("now", "") + html
    return rows


# ── the index since each call (user, 23 Dec 2026: Index F&O's "Since 10:20: ▼ 14 pts · with the call") ──
def since_path(code: str, day: dt.date, tape: list | None, now, upto: str | None = None) -> list:
    """[(time, index level)] behind the 'Since HH:MM' lines — the SAME log Index F&O measures from (the
    index's options log), so one start time gives one number on both pages; this page's own index tape
    only when that log is missing or fell short. Never a mix: the logs' clocks differ, and one move read
    from each differed by up to ~20 pts on Nifty / ~40 on Bank Nifty (14–23 Dec 2026).
    The stances are as of `now` (the last stock F&O reading): a path running more than STALE_MIN past it
    (that log stopped) is cut there; one ending more than STALE_MIN before it says nothing."""
    from . import fno_master as fm
    chain = []
    try:
        from . import index_fno as f
        from . import opt_outlook as oo
        _rows, L = oo.rows_for(code, day, oo.history(), upto)
        chain = f.chain_log(code, day, L["prim"]) if L and L.get("prim") else []
        chain = f.rewind(chain, upto) if upto else chain
    except Exception:                                        # noqa: BLE001 - the page's own tape is left
        chain = []
    own = []
    for e in tape or []:
        t = pd.Timestamp(e["t"])
        own.append({"t": t.tz_localize(None) if t.tz is not None else t, "s": e.get("last")})
    path = fm.index_path(chain, own)
    if not path or now is None:
        return path
    now, lim = pd.Timestamp(now), pd.Timedelta(minutes=STALE_MIN)
    if path[-1][0] > now + lim:
        path = [x for x in path if x[0] <= now]
    return path if path and path[-1][0] >= now - lim else []


def add_since(rows: list, path: list) -> list:
    """Index F&O's own line (fno_master.since_html) under the Now cells of the intraday rows (in
    place). It draws nothing for a row without a call: closed, a log gap, stock expiry day's options."""
    from . import fno_master as fm
    for row in rows:
        if row["h"] not in ZONE_ROWS:
            continue
        for k in ("fut", "opt"):
            if row.get(k) is None:
                continue
            try:
                html = fm.since_html(row[k], path)
            except Exception as exc:                         # noqa: BLE001 - one bad cell, not the table
                html = f"<div style='opacity:.6;font-size:0.76rem'>move not read: {type(exc).__name__}</div>"
            row[k]["now"] = row[k].get("now", "") + html
    return rows


def add_index(rows: list, path: list) -> list:
    """'Index 25,460 at 13:12', last line of the Next 1–2 hours Now cells, as on Index F&O (in place)."""
    from . import fno_master as fm
    for row in rows:
        if row["h"] == ROWS[0]:
            for k in ("fut", "opt"):
                if row.get(k) is not None:
                    row[k]["now"] = row[k].get("now", "") + fm.index_line(path)
    return rows


# ── page ─────────────────────────────────────────────────────────────────────────────────────
INFO = {
    "Next 1–2 hours": "Futures: the bucket's last 60 min — its index-weighted futures price move (the side) and "
                      "its stocks' futures OI change (₹ Cr, all months, NSE's live count — runs high, so not "
                      "build-up vs covering). Options: the last "
                      "60 min change of the buyer/writer read (bullish − bearish ₹ Cr, OI x IV) as a share of "
                      "the bucket's whole option book. From 10:15; a turn counts after 10 min.",
    HALF: "The row above with a 30-minute look-back (10:30 against 10:00), and lower 'no side' lines because half "
          "the time sees half the change: futures OI under "
          f"{F30_OI * 100:g}% of the bucket's futures OI or price under {PX30_FLOOR:g} points of % = FLAT, options "
          f"under {O30_BAND * 100:g}% of the option book = FLAT. From {FULL_HALF}; a turn counts after 10 min. "
          "Measured: a stance here lasted 20 min (median) and the index went with it about 50 in 100 — it says "
          "what happened, not what comes next.",
    "Rest of today": "Futures: the day so far vs yesterday's close (same two numbers). Options: calls − puts "
                     "added since yesterday's close (₹ notional) as a share of the option book — puts added "
                     "more → LONG (support under), calls more → SHORT (cap above).",
    "Tonight → tomorrow's open (BTST)": "Futures: close-strength of the bucket's futures price (where it sits "
                                        "in the day's range: under 1/3 weak → SHORT, 2/3+ strong → LONG). "
                                        "Options: puts − calls added, held into the close. From 15:00 the "
                                        "raw read (no 10-min wait).",
    "Next 1–2 days (DCM)": "DCM's 5-session words per stock (the board's Fut 1–2d / Opt 1–2d), last DCM "
                           "session before this one, tallied by index weight: a side needs a net "
                           f"±{NEXT_VOTE * 100:.0f}% of the bucket's weight.",
}
COL_W = (12, 20, 24, 20, 24)
HELP = (
    "The Index F&O page's **F&O trade horizon** table, one per bucket: what the bucket's stock "
    "futures and stock options show now, by horizon. The stance cell is built exactly as on Index F&O "
    "(a turn counts after 10 min, times are when the screen could first show it, the strip is the day "
    "bar by bar). Hover a horizon's name for the table it was worked out from. These are DESCRIPTIONS of what the bucket is doing — see the measured results "
    "below before trading a row.\n\n"
    "**Entry zone / Exit zone / SL** (LONG or SHORT, while the session runs): index levels fixed when that "
    "row's stance came on screen and kept until it turns. LONG: entry = the band below, exit = the band "
    "above, SL = below the entry zone; SHORT the other way round. FLAT shows the live Res / Sup. "
    "Measured on 32 dates (about 6,700 plans): no edge — at the call price the exit "
    "came first 47 in 100, the SL 28 (the exit is usually nearer), −0.4 bp on average before costs; WAITING for "
    "the entry zone did worse (then SL first 67, exit 15, −1.6 bp). Use it to size the loss, not as a reason to trade.\n\n"
    "**30m–1h switch** (in the first table's blue header): adds the 'Next 30 min – 1 hour' row to every table — the 1–2 hour read against 30 "
    "minutes ago instead of 60. It turns sooner, and is no better as a call: measured on 41 dates (options 31), a "
    "stance lasted 20 min (median), and the index went with it 52 in 100 after 30 min (futures) and 49 "
    "(options), about 0 bp on average.\n\n"
    "**Since HH:MM** = how far the INDEX (not the bucket) has moved since that row's stance came on screen, "
    "same log and arithmetic as Index F&O. 'With the call' = it moved the stance's way so far; it is what "
    "happened, not what comes next.\n\n"
    "**Live stock-futures OI is provisional**: NSE's live count runs HIGH (audited 22 Dec against NSE's "
    "end-of-day file, 41 sessions x 4 indices: the day's OI change agreed in sign on 61% of stocks; "
    "official OI fell on 47% of stock-days, live on 8%). So the futures cells name the PRICE side and "
    "show the live OI move — never 'build-up' or 'covering'. At bucket level the side matched the "
    "official 92%. Stock OPTIONS OI holds up: calls − puts added matched the official sign 94% at "
    "bucket level (per stock 90%, typical error 16–19%).\n\n"
    f"**Measured 22 Dec 2026** ({STUDY['sessions']} logged sessions x 4 indices, {STUDY['from']}–{STUDY['to']}; "
    "outcome = the index): next 1–2 h — nothing, every bucket, futures or options; rest of today — the "
    "futures read is the price so far, and options 'calls added more' was followed by the index RISING "
    "(calls are added on up days), so not a call either way; tonight — too few days. Live futures OI "
    "almost never falls (covering / unwinding under 2 in 100 reads), so the futures stance is in effect "
    "the bucket's price side. One lean, shown under the tables when it is on: Top LONG while Rest is "
    f"SHORT → index to the close +{STUDY['split_mean_bp']} bp, up {STUDY['split_up']} in 100 "
    f"({STUDY['dates']} dates) — a lean to watch, not an edge.")


SWITCH = "bucket_half_hour"              # one switch for every bucket table; the choice is shared with Index F&O's


def _switch(st) -> bool:
    """Off by default. Remembered across an index or lane change under the Index F&O switch's own key, so
    the row is on (or off) on both pages. `st` is the page's expander, not the streamlit module."""
    from . import fno_master as fm
    ss = getattr(st, "session_state", None)
    if not hasattr(st, "toggle"):
        return False
    if not hasattr(ss, "get"):               # an expander answers any name with a function
        import streamlit
        ss = streamlit.session_state
    kept = fm.SWITCH + "_kept"
    if SWITCH not in ss:
        ss[SWITCH] = bool(ss.get(kept, False))
    on = bool(st.toggle("30m–1h", key=SWITCH, help="Show the 'Next 30 min – 1 hour' row in every table below: the "
                                                   "same read, against 30 minutes ago instead of 60."))
    ss[kept] = on
    return on


def render(st, snap: dict, labels: list, buckets: dict) -> None:
    """One table per bucket, the Index F&O master table's look. Never raises into the page."""
    from . import index_mgmt as im
    hist = history()
    day = snap["day"]
    words = dcm_words(day)
    if isinstance(words, dict) and not words.get("err") and not words.get("busy"):
        words = dict(words, weights=snap.get("weights") or {})
    book = im._screen_book(snap)
    tape = [e for e in (snap.get("tape") or []) if e.get("last")]
    last_t = None
    try:
        last_t = max(pd.Timestamp(e["t"]) for e in (snap.get("oi_tape") or []) if e.get("t"))
    except ValueError:
        pass
    now = last_t
    upto = snap.get("rewound")                               # the page's ⏱ timer: every log here is cut there too
    wall = snap.get("view_now") or im._now()
    # CLOSED = the log reached the close, OR the session is over (a past day, or after 15:30 today).
    # Audit 22 Dec: 16 Dec's OI log stopped at 15:06 (8 Dec 15:18; Oct–Nov sessions as early as 10:52)
    # and the old rule — last reading >= 15:29 only — drew those days as LIVE at 15:06 forever.
    over = day < wall.date() or wall.time() >= dt.time(15, 30)
    closed = now is not None and (now.time() >= dt.time(15, 29) or over)
    # a log reaching 15:20 is the close for every read here (readings come every ~2 min; the history
    # uses the same line) — only a log that stopped before is named
    ended = f"{now:%H:%M}" if closed and now.time() < dt.time(15, 20) else None
    st.markdown("**Bucket trade horizon** — each bucket's futures and options, Stance and Now, "
                "by trade horizon", help=HELP)
    if ended:
        st.warning(f"This session's F&O log ended at **{ended}**, before the close — every read below is "
                   f"as of {ended}, not the close.")
    elif now is not None and not closed and day == wall.date():
        lag = (wall - now).total_seconds() / 60
        if lag > STALE_MIN:
            st.warning(f"Last F&O reading **{now:%H:%M}** — {lag:.0f} min ago. The capture may have stalled "
                       "(laptop sleep, NSE not answering): the reads below are as of then.")
    st.caption("ⓘ " + FUT_OI_NOTE)
    held_out = set(snap.get("withheld") or ())              # F&O ban / corporate action: off the charts too
    expiry = bool(snap.get("is_expiry"))
    # Res / Sup bands (in index points) only while the session runs — as on Index F&O, a closed row has none
    rix = None if closed else index_read(snap.get("code", ""), day, upto)
    try:                                                     # a finished day keeps its line: the move to the close
        path = since_path(snap.get("code", ""), day, tape, now, upto)
    except Exception:                                        # noqa: BLE001 - the tables draw without it
        path = []
    from . import day_quiet as dq
    quiet = dq.line(snap.get("code", ""), day, path)         # the index's day, as on Index F&O
    if quiet:
        st.markdown(quiet, unsafe_allow_html=True)
    plans = None if closed else CallPlans(snap.get("code", ""), day, book, tape, path, upto)
    drawn: list = []                                         # the tables so far
    half = False                                             # read off the switch in the FIRST table's header

    def one(bk: str, mem_all: list, role: str, header_bg: str = fo.HEADER_BG):
        nonlocal half
        from . import bucket_cards as bc
        # a box per table: the switch is laid over the first one's header, the hover cards over the next ones
        box = st.container(key=f"bucket_box_{len(drawn)}") if hasattr(st, "container") else st
        first = not drawn
        drawn.append(bk)
        if first:
            half = _switch(box)
        mem = [s_ for s_ in mem_all if s_ not in held_out]
        fr = readings(book, mem, snap.get("weights") or {}, tape)
        b = bucket_bars(fr)
        if not b.empty:
            b = opt_reads(b, option_book(book, mem))
        # 'on earlier days …' was counted on all months together: not said about one month
        rows = bucket_rows(b, book, mem, now, closed, words, None if snap.get("expiry") else hist, role,
                           expiry=expiry, ended=ended, half=half)
        if snap.get("expiry"):
            for r_ in rows:
                if (r_["opt"] or {}).get("now") == NO_QUADS:
                    r_["opt"]["now"] = "buyers and writers were not logged per month before 28 Dec 2026"
        if not closed:
            try:
                z = zone_rec(book, mem, tape)
            except Exception:                                # noqa: BLE001 - the table draws without bands
                z = None
            add_levels(rows, z, rix, bk, expiry, mem, plans)
        add_index(add_since(rows, path), path)
        _table(box, bk, mem, rows, header_bg, bc.cards(b, fr, book, mem, now, half, expiry), first)
        day_row = next(x for x in rows if x["h"] == ROWS[1])   # by name: the switch adds a row before it
        return (day_row["fut"] or {}).get("stance")

    allm = list(dict.fromkeys(x for bk in labels for x in (buckets.get(bk) or [])))
    own, unknown, why = owner_split(snap.get("code", ""), allm)
    if own:                                                      # Bank Nifty: owner cut FIRST, size buckets after
        st.markdown("**By owner — private banks vs PSU banks** (the same members, cut by who owns the bank)",
                    help=OWNER_HELP)
        summ = owner_summary(snap.get("stocks"), own, held_out)
        if summ:
            st.markdown(summ)
        if unknown:
            st.warning(f"Not in DCM's owner lists, counted as private: {', '.join(unknown)} — a new PSU entrant "
                       "must be added to index_stance.PSU_BANKS in Daily_Cash_Market.")
        osd = {OWNER_ROLE[bk]: one(bk, mem, OWNER_ROLE[bk], OWNER_BG) for bk, mem in own.items()}
        onote = owner_note(osd.get("pvt"), osd.get("psu"))
        if onote:
            st.info(onote)
        st.markdown("**By size — " + " · ".join(labels) + "** (the same members, cut by index weight)")
    elif why:
        st.caption(why)
    day_side: dict = {}
    for i, bk in enumerate(labels):
        day_side[ROLE[min(i, 2)]] = one(bk, list(buckets.get(bk) or []), ROLE[min(i, 2)])
    note = split_note(day_side.get("top"), day_side.get("rest"), labels)
    if note:
        st.info(note)
    if hist.get("busy"):
        st.caption("⏳ building the bucket history in the background (first time a few minutes) — the "
                   "'on earlier days' lines fill in on the next refresh")
    elif hist.get("err"):
        st.caption(f"⚠ {hist['err']}")


def _cell(r: dict) -> str:
    if not r.get("stance") and not r.get("track"):
        return "<span style='opacity:.55'>—</span>"
    return fo.stance_html(r)


def split_note(top: str | None, rest: str | None, labels: list) -> str:
    """The one measured lean: the top bucket's day futures read LONG while the rest bucket's is SHORT."""
    if not labels or len(labels) < 3:
        return ""
    t, r = labels[0], labels[-1]
    if top == "LONG" and rest == "SHORT":
        return (f"**{t} LONG while {r} SHORT** (rest of today, futures). On earlier sessions this split was "
                f"followed by the index rising to the close: +{STUDY['split_mean_bp']} bp on average, up "
                f"{STUDY['split_up']} in 100 ({STUDY['dates']} dates, {STUDY['from']}–{STUDY['to']}, every index). "
                f"Picked out of ~{STUDY['cells']} cells tested on one stretch of market — a lean to WATCH, not "
                "an edge; the heavyweights are carrying the index.")
    if top == "SHORT" and rest == "LONG":
        return (f"**{t} SHORT while {r} LONG** (rest of today, futures). Measured on earlier sessions: no "
                f"lean after this split (index to the close +{STUDY['rev_bp']} bp, about even).")
    return ""


OWNER_BG = "#5e35b1"       # the owner cut's headers: violet, so it is never mistaken for a size bucket
OWNER_HELP = (
    "Bank Nifty's members cut a second way: **private banks** and **PSU banks** (Government of India holds "
    "the majority). The lists are Daily_Cash_Market's own (index_stance), so this page and DCM's Index "
    "Performance page agree. AU Small Finance Bank counts private; a name in neither list is counted private "
    "and named in an orange line. Same rows and rules as the size tables below.\n\n"
    "Why it matters: PSU and private banks often move apart (policy news, government stake sales, PSU "
    "re-rating days), and the private side is ~3/4 of the index weight — a PSU rally can sit under a flat or "
    "falling Bank Nifty. DCM's end-of-day study (Bank Nifty 2022–26): the two on OPPOSITE sides 12% of days; "
    "the index then went with the private side 58%, with PSU 13% — and no split forecast the next 5–10 "
    "sessions (16 tests, best t 1.8). The intraday split is measured below the tables.")


def owner_split(code: str, members: list) -> tuple:
    """({PVT: [...], PSU: [...]}, names in neither list, why-not) — Bank Nifty only, DCM's lists."""
    if code not in OWNER_CODES or not members:
        return {}, [], ""
    try:
        from . import fno
        if fno._dcm() is None:                                   # puts DCM on sys.path
            return {}, [], "Private / PSU cut not shown: Daily_Cash_Market not importable (its owner lists live there)."
        from src.analytics import index_stance as xs
        psu_set, pvt_set = set(xs.PSU_BANKS), set(xs.PVT_BANKS)
    except Exception as exc:                                     # noqa: BLE001
        return {}, [], f"Private / PSU cut not shown: owner lists not read ({type(exc).__name__})."
    psu = [s for s in members if s in psu_set]
    pvt = [s for s in members if s not in psu_set]
    unknown = [s for s in members if s not in psu_set and s not in pvt_set]
    return {k: v for k, v in ((PVT, pvt), (PSU, psu)) if v}, unknown, ""


def owner_summary(stocks, own: dict, held_out: set) -> str:
    """'Private banks 9 · 76.9% of weight · −512.3 pts (61% of the move) · return −1.12% · up 1/9 ┃ PSU …'."""
    if stocks is None or not len(stocks) or "pts" not in stocks:
        return ""
    s = stocks.set_index("symbol")
    tot = float(s["pts"].sum()) if s["pts"].notna().any() else np.nan
    parts = []
    for bk, mem in own.items():
        m = [x for x in mem if x in s.index]
        if not m:
            continue
        g = s.loc[m]
        w = float(g["weight"].sum()) if "weight" in g else np.nan
        pts = float(g["pts"].sum())
        ret = float((g["pct"] * g["weight"]).sum() / w) if w and np.isfinite(w) else float(g["pct"].mean())
        moved = sum(abs(float(s.loc[[x for x in mm if x in s.index], "pts"].sum())) for mm in own.values())
        share = f" ({abs(pts) / moved * 100:.0f}% of the move)" if np.isfinite(tot) and moved > 0 else ""
        up = int((g["pct"] > 0).sum())
        off = [x for x in m if x in held_out]
        parts.append(f"**{bk}** {len(m)} · {w:.1f}% of weight · {pts:+,.1f} pts{share} · return "
                     f"{ret:+.2f}% · up {up}/{len(m)}".replace("-", "−")
                     + (f" · withheld: {', '.join(off)}" if off else ""))
    return " ┃ ".join(parts)


# Intraday split, measured 22 Dec 2026 (scratchpad bh/owner.py; Bank Nifty, 41 logged sessions 13 Oct –
# 21 Dec, 32 reaching the close; rest-of-today futures read, checks every 15 min 10:15–14:30). The two
# sat on opposite sides at 25% of checks. Day counts are tiny: these are what happened, not odds.
OWNER_STUDY = {
    ("LONG", "SHORT"): {"txt": "rising to the close +141 bp on average, up 91 in 100 checks — on only 7 days, "
                               "far too few to trust", "days": 7},
    ("SHORT", "LONG"): {"txt": "+3 bp to the close, about even (11 days) — the PSU side did not lead", "days": 11},
}
OWNER_CLOSE = (7, 8)        # split closes: Bank Nifty finished with the private side 7 of 8 days


def owner_note(pvt: str | None, psu: str | None) -> str:
    """The private / PSU split on the rest-of-today futures read, with what followed on earlier sessions."""
    if pvt is None or psu is None or pvt == psu or "FLAT" in (pvt, psu):
        return ""
    st_ = OWNER_STUDY.get((pvt, psu))
    tail = (f" On earlier sessions this split was followed by Bank Nifty {st_['txt']}." if st_ else "")
    return (f"**Private banks {pvt} while PSU banks {psu}** (rest of today, futures). The private side is ~3/4 "
            f"of the index weight: on split closes Bank Nifty finished with it {OWNER_CLOSE[0]} of {OWNER_CLOSE[1]} "
            f"days here (DCM end-of-day 2022–26: with private 58 in 100, with PSU 13).{tail} A description, "
            "not a call.")


def _table(st, bk: str, mem: list, rows: list, header_bg: str, cards: dict | None = None,
           switch: bool = False) -> None:
    """`cards` = bucket_cards.cards(): what hovering a row's name opens. `switch` = the 30m–1h switch sits
    in this table's first header cell, so its header rows keep a fixed height and leave room for it."""
    from . import bucket_cards as bc
    cards = cards or {}
    td = fo._TD
    th = (f"background:{header_bg};color:#fff;font-weight:700;text-align:left;padding:7px 8px;"
          "border:1px solid #0e1117;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:help")
    if switch:
        th += f";height:{bc.HEAD_PX}px;box-sizing:border-box"
    room = f";vertical-align:top;padding-top:{bc.HEAD_PX // 2 - 4}px" if switch else ""
    head = (f"<tr><th rowspan='2' style='{th}{room}' title='{fo._tip(', '.join(mem))}'>"
            f"{bk} · {len(mem)} stocks</th>"
            f"<th colspan='2' style='{th};text-align:center'>{bk.upper()} FUTURES</th>"
            f"<th colspan='2' style='{th};text-align:center'>{bk.upper()} OPTIONS</th></tr><tr>"
            + "".join(f"<th style='{th}'>{h}</th>" for h in ("Stance", "Now") * 2) + "</tr>")
    cells = []
    for r in rows:
        c = cards.get(r["h"])
        tip = "" if c else f" title='{fo._tip(INFO.get(r['h'], ''))}'"
        cells.append(
            f"<tr><td style='{td};cursor:help'{tip}>{bc.horizon_cell(r['h'], c)}</td>"
            f"<td style='{td}'>{_cell(r['fut'])}</td><td style='{td}'>{r['fut'].get('now', '—')}</td>"
            f"<td style='{td};border-left:2px solid {header_bg}'>{_cell(r['opt'])}</td>"
            f"<td style='{td}'>{r['opt'].get('now', '—')}</td></tr>")
    st.markdown(
        (bc.SWITCH_CSS + hh.CSS if switch else "")
        + "<div class='bhwrap' style='width:100%;overflow-x:auto;margin-bottom:14px'>"
        f"<table style='width:100%;min-width:{fo.TABLE_MIN_PX}px;table-layout:fixed;font-size:0.84rem;"
        "line-height:1.35;border-collapse:collapse'>"
        "<colgroup>" + "".join(f"<col style='width:{w}%'>" for w in COL_W) + "</colgroup>"
        + head + "".join(cells) + "</table></div>", unsafe_allow_html=True)
