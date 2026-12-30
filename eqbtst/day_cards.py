"""Futures hover boxes for Rest of today and Tonight (BTST) in the horizon table (user, 24 Dec 2026). Each repeats its
row's OWN rule, check by check, so its newest line is what the row shows:
  Rest of today    nearest contract's price and all live months' OI against yesterday's close
  Tonight          close-strength = (index − day low) ÷ (day high − day low)
The options box is horizon_ladder.opt_sheet, the same for every row.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import fut_outlook as fo
from . import half_hour as hh

TODAY = "Rest of today"
BTST = "Tonight → tomorrow's open (BTST)"
_CLR = {"strong": 1, "weak": -1, "mid": 0}


def _shown(bars: list, sides: list, t_now, raw_late: bool, clock: bool = False) -> list:
    """The stance on screen at each check; the BTST row follows the raw read from 15:00. The futures row
    goes by the reading's own time (`clock`: a 14:58 reading is not 15:00 yet), the options row by its bar."""
    out = hh._on_screen(bars, sides, t_now)
    return [s if raw_late and f"{min(b, t_now) if clock else b:%H:%M}" >= fo.BTST_RAW else o for b, s, o in zip(bars, sides, out)]


def _before(n: int) -> range:
    """The checks before the newest one, newest first."""
    return range(n - 2, max(-1, n - 2 - hh.EARLIER), -1)


def _seen(b: pd.DataFrame) -> list:
    return list(b["nr" if "nr" in b else "n"] > 0)


def fut_today(L: dict | None, notes: list = ()) -> str:
    b = (L or {}).get("bars")
    if b is None or not len(b) or not b["oit"].notna().any():
        return "<div style='opacity:.7'>no futures check yet</div>"
    t = L["now"]
    sides = [fo.STATE_SIDE.get(fo.st_of(x), 0) if k and np.isfinite(p) and np.isfinite(o) else None
             for x, k, p, o in zip(b["day_st"], _seen(b), b["dp"], b["do"])]
    shown = _shown(list(b["bar"]), sides, t, False)

    def parts(i: int) -> tuple:
        r = b.iloc[i]
        ch = hh.month_split(L, None, r["bar"])
        return r, ch, hh.state_words(r["day_st"], ch) or "no clear side"
    n = len(b) - 1
    r, ch, word = parts(n)
    lines = (["No futures reading now."] if sides[n] is None else
             [f"Price {r['fpx'] - r['dp']:,.1f} → {r['fpx']:,.1f} (<b>{r['dp']:+,.1f}</b>) | OI <b>{r['do']:+,.0f}</b> | {word} | "
              + hh.side_word(sides[n]), hh.split_txt(ch)])
    rows = []
    for i in _before(len(b)):
        r, _ch, word = parts(i)
        ok = sides[i] is not None
        rows.append((hh._when(r["bar"], t), f"{r['dp']:+,.1f}" if ok else "—", f"{r['do']:+,.0f}" if ok else "—",
                     f"<span style='color:{hh._C[sides[i]]}'>{word}</span>" if ok else "not read", hh._side_cell(shown[i])))
    return hh.sheet("FUTURES", f"since yesterday's close (to {hh._when(b['bar'].iloc[-1], t)})", lines,
                    ("Check", "Price", "OI", "Reading", "Stance shown"), rows, [hh.waits(sides[n], shown[n]), *notes])


def fut_btst(L: dict | None, rows: list | None) -> str:
    """Day low / high so far, the index and where it sits between them. Low and high come from every
    reading, as in the row itself."""
    b = (L or {}).get("bars")
    s = pd.Series({pd.Timestamp(r["t"]): float(r["s"]) for r in rows or [] if r.get("t") and r.get("s")}, dtype=float)
    if b is None or not len(b) or s.empty:
        return "<div style='opacity:.7'>no check yet</div>"
    s = s.sort_index()
    s = s[(s.index.time >= dt.time(9, 15)) & (s.index.time <= dt.time(15, 30))]
    lo, hi = s.cummin(), s.cummax()
    sides = [_CLR.get(fo.clr_band(x), 0) if k else None for x, k in zip(b["clr"], _seen(b))]
    shown = _shown(list(b["bar"]), sides, L["now"], True, clock=True)

    def parts(i: int) -> tuple:
        r = b.iloc[i]
        j = s.index.searchsorted(r["bar"], side="right") - 1
        return r, j, sides[i] is not None and np.isfinite(r["clr"]) and j >= 0
    t, n = L["now"], len(b) - 1
    r, j, ok = parts(n)
    lines = (["No reading now."] if not ok else
             [f"Index <b>{s.iloc[j]:,.0f}</b> · day low {lo.iloc[j]:,.0f}, day high {hi.iloc[j]:,.0f} | close-strength "
              f"<b>{r['clr']:.2f}</b> | {fo.clr_band(r['clr'])} | {hh.side_word(sides[n])}"])
    out = []
    for i in _before(len(b)):
        r, j, ok = parts(i)
        out.append((hh._when(r["bar"], t), *((f"{s.iloc[j]:,.0f}", f"{r['clr']:.2f}",
                    f"<span style='color:{hh._C[sides[i]]}'>{fo.clr_band(r['clr'])}</span>") if ok else ("—", "—", "not read")),
                    hh._side_cell(shown[i])))
    return hh.sheet("FUTURES", f"as if the market closed at {hh._when(b['bar'].iloc[-1], t)}", lines,
                    ("Check", "Index", "Close-strength", "Reading", "Stance shown"), out,
                    ["0 = at the day's low, 1 = at the high. Under 0.33 weak, 0.67 or more strong. OI is not used.",
                     hh.waits(sides[n], shown[n]), f"From {fo.BTST_RAW} the stance follows each check. Edge faded since August 2026."])
