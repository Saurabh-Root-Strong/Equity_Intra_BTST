"""Entry zone / Exit zone / SL of a LONG or SHORT call in the F&O trade horizon table (user, 23 Dec
2026: "make it simple way, like Zone to Entry Zone and Exit Zone accordingly").

LONG : entry zone = the Sup zone (a dip into it), exit zone = the Res zone, SL = below the entry zone.
SHORT: entry zone = the Res zone, exit zone = the Sup zone, SL = above the entry zone.
FLAT has no trade: the live Res / Sup lines stay.

LOCKED: the zones are the ones oi_levels gave at the minute the call came on screen, from readings up
to that minute only, and stay until the stance turns. The live Res / Sup follow the price (a broken
Sup is replaced by the next one below), so a stop read off them would slide away and never be hit.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import oi_levels as lvl

SIDE = {"LONG": 1, "SHORT": -1}
MEASURED = ("MEASURED 23 Dec 2026 on every logged LONG / SHORT call (27 sessions, 4 indices, about 1,600 plans): no "
            "edge, average -4 to +1.4 bp per trade before costs, every range spanning zero. Taken at the call price: exit "
            "zone first 37-51 in 100, SL first 19-28, neither in time 22-45. Waiting for the entry zone: filled "
            "about half the time, then SL first 56-62 in 100 and exit zone 8-17. It bounds the loss; it does "
            "not make the call right.")
TIP = ("Zones set when the call came and kept until the stance turns, so the SL does not slide away with the "
       "price. LONG: entry = the support zone, exit = the resistance zone, SL = below the entry zone; SHORT the "
       "other way round. + / − pts = index points from now to the zone's near edge. Index levels: "
       "futures trade at a gap to the index. ✓ = first time the index reached the zone, ✗ = SL hit; both come from readings about every "
       "minute or two — a quick touch between them is missed. ")


def cut(rows: list | None, t0: pd.Timestamp) -> list:
    """Readings up to the call (nothing later leaks into its zones)."""
    out = []
    for r in rows or []:
        try:
            if pd.Timestamp(r["t"]) <= t0:
                out.append(r)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def call_of(r: dict | None) -> tuple | None:
    """(side, call time) of a row that shows a LONG / SHORT with a known start today, else None."""
    tr = (r or {}).get("track") or {}
    sd = SIDE.get((r or {}).get("stance"))
    return None if not sd or tr.get("since") is None or tr.get("daily") else (sd, pd.Timestamp(tr["since"]))


def zones(side: int, R: tuple | None, S: tuple | None) -> dict:
    """{'side', 'entry', 'exit': (low, high) | None, 'sl': level | None, 'src'} from a (Res, Sup) pair."""
    en, ex = (S, R) if side > 0 else (R, S)
    e = en[2] if en else None
    src = " · ".join(f"{w} = {x[1]}." for w, x in (("Entry zone", en), ("Exit zone", ex)) if x)
    return {"side": side, "entry": e, "exit": ex[2] if ex else None,
            "sl": None if e is None else (e[0] if side > 0 else e[1]), "src": src}


def at_call(r: dict | None, h: str, fut: list | None, chain: list | None, bars, prim: str | None,
            day: dt.date) -> dict:
    """{'fut': zones, 'opt': zones} for ONE row's call, read as the page read them at that minute."""
    c = call_of(r)
    if c is None:
        return {}
    side, t0 = c
    b = bars[bars["bar"] <= t0] if bars is not None and len(bars) else None
    rd = lvl.read(cut(chain, t0), b, prim)
    fz = lvl.fut_zones(cut(fut, t0), day)
    return {"fut": zones(side, *lvl.fut_levels(fz, h, rd)), "opt": zones(side, *lvl.opt_levels(rd, h)),
            "early": bool(rd and rd["early"])}


def status(z: dict, path: list, t0: pd.Timestamp) -> dict:
    """When the index first reached the entry zone, the exit zone and the SL after the call (None = not
    yet), and the index now."""
    s, out = z["side"], {"entry": None, "exit": None, "sl": None, "u": path[-1][1] if path else None}
    near_e = None if z["entry"] is None else z["entry"][1 if s > 0 else 0]
    near_x = None if z["exit"] is None else z["exit"][0 if s > 0 else 1]
    for t, u in path:
        if t <= t0:
            continue
        if out["entry"] is None and near_e is not None and (near_e - u) * s >= 0:
            out["entry"] = t
        if out["exit"] is None and near_x is not None and (u - near_x) * s >= 0:
            out["exit"] = t
        if out["sl"] is None and z["sl"] is not None and (z["sl"] - u) * s > 0:
            out["sl"] = t
    return out


def _pts(level: float, u: float) -> str:
    d = round(level - u)
    return f" <b style='white-space:nowrap;font-size:0.76rem'>{'+' if d > 0 else '−'}{abs(d):,} pts</b>" if d else ""


def html(z: dict | None, path: list, t0: pd.Timestamp, early: bool = False) -> str:
    """Entry zone / Exit zone / SL — three short lines; where they came from → hover."""
    if not z:
        return ""
    box = "margin-top:6px;padding-top:5px;border-top:1px dashed #3a3f4b;font-size:0.82rem;line-height:1.45"
    if z["entry"] is None and z["exit"] is None:
        return f"<div style='{box};opacity:.7'>no entry / exit zones: too few readings at {t0:%H:%M}</div>"
    st, s = status(z, path, t0), z["side"]
    u = st["u"]

    def line(word, col, rng, near, hit, mark):
        if rng is None:
            return f"<div><span style='opacity:.6'>{word}: —</span></div>"
        inside = u is not None and rng[0] <= u <= rng[1]
        tag = " <span style='color:#ffcc80'>· here now</span>" if inside else (
            f" · {mark} {hit:%H:%M}" if hit is not None else _pts(near, u) if u is not None else "")
        return (f"<div><b style='color:{col}'>{word}:</b> <b style='white-space:nowrap'>{rng[0]:,.0f}–{rng[1]:,.0f}</b>"
                f"<span style='white-space:nowrap'>{tag}</span></div>")
    en, ex, sl = z["entry"], z["exit"], z["sl"]
    sl_tag = "" if sl is None else (f" · ✗ hit {st['sl']:%H:%M}" if st["sl"] is not None else
                                    _pts(sl, u) if u is not None else "")
    sl_line = "" if sl is None else (f"<div><b style='color:#ef9a9a'>SL:</b> {'below' if s > 0 else 'above'} "
                                     f"<b>{sl:,.0f}</b><span style='white-space:nowrap'>{sl_tag}</span></div>")
    tip = (f"Set at {t0:%H:%M}. {z['src']} " + ("Call came before 09:45: IV was still settling. " if early else "")
           + TIP + MEASURED)
    return (f"<div title='{lvl._plain(tip)}' style='cursor:help;{box}'>"
            + line("Entry zone", "#90caf9", en, None if en is None else en[1 if s > 0 else 0], st["entry"], "✓")
            + line("Exit zone", "#a5d6a7", ex, None if ex is None else ex[0 if s > 0 else 1], st["exit"], "✓")
            + sl_line + "</div>")

