"""Hover cards 'How this row is worked out' for Rest of today and Tonight (BTST) in the F&O trade horizon
table (user, 24 Dec 2026: the same table the two short rows have, on these two rows).

Each card repeats its row's OWN rule, check by check, so its newest line is what the row shows:
  Rest of today, futures    nearest contract's price and all live months' OI against yesterday's close
  Tonight, futures          close-strength = (index − day low) ÷ (day high − day low)
  both, options             puts added − calls added since yesterday's close, as a share of the zones' OI.
                            WHO added is listed but not used by this rule, so the colours follow the
                            rule: call OI added = red, put OI added = green, whoever added it.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import fut_outlook as fo
from . import half_hour as hh
from . import opt_outlook as oo

TODAY = "Rest of today"
BTST = "Tonight → tomorrow's open (BTST)"
_CLR = {"strong": 1, "weak": -1, "mid": 0}


def _shown(bars: list, sides: list, t_now, raw_late: bool, clock: bool = False) -> list:
    """The stance on screen at each check; the BTST row follows the raw read from 15:00. The futures row
    goes by the reading's own time (`clock`: a 14:58 reading is not 15:00 yet), the options row by its bar."""
    out = hh._on_screen(bars, sides, t_now)
    return [s if raw_late and f"{min(b, t_now) if clock else b:%H:%M}" >= fo.BTST_RAW else o for b, s, o in zip(bars, sides, out)]


def _newest(n: int) -> range:
    return range(n - 1, max(-1, n - 1 - hh.CHECKS), -1)


def _seen(b: pd.DataFrame) -> list:
    return list(b["nr" if "nr" in b else "n"] > 0)


def fut_today(L: dict | None) -> str:
    b = (L or {}).get("bars")
    if b is None or not len(b) or not b["oit"].notna().any():
        return "<div style='opacity:.7'>no futures check yet</div>"
    sides = [fo.STATE_SIDE.get(fo.st_of(x), 0) if k else None for x, k in zip(b["day_st"], _seen(b))]
    shown = _shown(list(b["bar"]), sides, L["now"], False)
    rows = []
    for i in _newest(len(b)):
        r = b.iloc[i]
        ok = sides[i] is not None and np.isfinite(r["dp"]) and np.isfinite(r["do"])
        ch = hh.month_split(L, None, r["bar"]) if ok else []
        word = hh.state_words(r["day_st"], ch) or "no clear side"
        rows.append((hh._when(r["bar"], L["now"]),
                     f"{r['fpx'] - r['dp']:,.1f} → {r['fpx']:,.1f} (<b>{r['dp']:+,.1f}</b>)" if ok else "—",
                     f"<b>{r['do']:+,.0f}</b>{hh.split_txt(ch)}" if ok else "—",
                     f"{word} → {hh._side_cell(sides[i])}" if ok else "not read", hh._side_cell(shown[i])))
    return hh._grid(("Check", "Futures: yesterday's close → now", "OI since yesterday", "Reading", "Stance shown"),
                    rows)


def month_today(rows: list | None, day: dt.date) -> str:
    """'OI by month since yesterday': the newest whole reading, contract by contract."""
    for r in reversed(rows or []):
        F = fo.live_months(r.get("F") or {}, day)
        if F and all(v and v[0] and v[1] and v[2] and v[3] is not None for v in F.values()):
            return hh.month_words([(f"{dt.date.fromisoformat(e):%b}", F[e][3]) for e in sorted(F)],
                                  f"{pd.Timestamp(r['t']):%H:%M} against yesterday's close")
    return ""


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
    out = []
    for i in _newest(len(b)):
        r = b.iloc[i]
        j = s.index.searchsorted(r["bar"], side="right") - 1
        ok = sides[i] is not None and np.isfinite(r["clr"]) and j >= 0
        out.append((hh._when(r["bar"], L["now"]),
                    *((f"{lo.iloc[j]:,.0f}", f"{hi.iloc[j]:,.0f}", f"{s.iloc[j]:,.0f}", f"<b>{r['clr']:.2f}</b>",
                       f"{fo.clr_band(r['clr'])} → {hh._side_cell(sides[i])}") if ok else ("—",) * 4 + ("not read",)),
                    hh._side_cell(shown[i])))
    return hh._grid(("Check", "Day low", "Day high", "Index", "Close-strength", "Reading", "Stance shown"), out)


def opt_day(b: pd.DataFrame | None, raw_late: bool) -> str:
    if b is None or not len(b):
        return "<div style='opacity:.7'>no options check yet</div>"
    t = pd.Timestamp(b.attrs.get("last_t") if b.attrs.get("last_t") is not None else b["bar"].iloc[-1])
    sides = [oo.side_of(v, oo.PCR_BAND) if k else None for v, k in zip(b["pcrd"], _seen(b))]
    shown = _shown(list(b["bar"]), sides, t, raw_late)
    rows = []
    for i in _newest(len(b)):
        r = b.iloc[i]
        cells = []
        for z, s in oo.ZS:
            d, st_ = r[f"{z}_{s}_dd"], r.get(f"{z}_{s}_sd")
            if not np.isfinite(d):
                cells.append("—")
                continue
            sg = int(np.sign(d)) * (1 if s == "p" else -1)
            cells.append(f"<span style='color:{hh._C[sg]}'>{(hh._WHO[st_] + ' ') if st_ in hh._WHO else ''}{oo._k(d)}</span>")
        net = f"<b>{r['pcrd'] * 100:+.1f}%</b>" if np.isfinite(r["pcrd"]) else "—"
        rows.append((hh._when(r["bar"], t), *cells, net, hh._side_cell(sides[i]), hh._side_cell(shown[i])))
    return hh._grid(("Check", *(oo.ZNAME[k] for k in oo.ZS), "Net", "Reading", "Stance shown"), rows)


_OPT_RULE = (f"<div><b>OPTIONS</b> · OI added since yesterday's close. More put OI added = LONG (green), more call OI "
             f"added = SHORT (red). Net = puts − calls; under {oo.PCR_BAND * 100:g}% of the zones' OI = FLAT. Buyers / writers "
             "are listed but this row's rule does not use them.</div>")


def today_card(L: dict | None, rows: list | None, b: pd.DataFrame | None, day: dt.date, oi: str = "") -> str:
    """oi = more OI lines under the futures checks (eqbtst/horizon_ladder.py)."""
    return ("<b>How this row is worked out</b> — every 5 minutes, now against <b>yesterday's close</b> (not today's "
            "open). Newest first; a 'now' line is the 5-minute check still running, so it cannot turn the stance yet."
            "<div style='margin-top:6px'><b>FUTURES</b> · price up = LONG, price down = SHORT; OI up = build-up, OI "
            f"down = covering / unwinding. OI change under {fo.OI_MIN * 100:g}% of all OI = FLAT.</div>"
            + fut_today(L) + month_today(rows, day) + oi + _OPT_RULE + opt_day(b, False)
            + "<div style='opacity:.85'><b>Stance shown</b> turns only after 2 checks in a row read the new side "
            "(10 min). It says where the day stands, not where it closes: measured, no edge to the close.</div>")


def btst_card(L: dict | None, rows: list | None, b: pd.DataFrame | None) -> str:
    return ("<b>How this row is worked out</b> — every 5 minutes, <b>as if the market closed at that check</b>. Newest "
            "first; a 'now' line is the 5-minute check still running."
            "<div style='margin-top:6px'><b>FUTURES</b> · close-strength = (index − day low) ÷ (day high − day low): "
            "0 = at the low, 1 = at the high. Under 0.33 weak = SHORT, 0.67 or more strong = LONG, between = FLAT. "
            "OI is not used.</div>" + fut_btst(L, rows) + _OPT_RULE + opt_day(b, True)
            + f"<div style='opacity:.85'><b>Stance shown</b> needs 2 checks in a row (10 min) until {fo.BTST_RAW}; from then "
            "it follows each check, because the close is what counts. Measured: the futures edge has faded since "
            "the closing auction began (Aug 2026), the options side never had one.</div>")
