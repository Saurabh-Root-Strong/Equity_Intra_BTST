"""Hover boxes, one per half (futures / options), for the bucket trade horizon tables on Index Management
(user, 24 Dec 2026: the same tables Index F&O's horizon rows have).

Each card repeats its row's OWN rule from bucket_horizon, check by check, on the same bars, floors and
clock, so its newest line is what the row shows. The bucket rules are not the Index F&O ones:
  short rows, futures  index-weighted futures price move x the stocks' live futures OI (₹ Cr)
  short rows, options  puts added minus calls added over the window, as a share of the bucket's whole option book
  Rest of today        both against yesterday's close; options = the same puts − calls
  Tonight (BTST)       close-strength of the bucket's own futures price; the same options read
Live stock futures OI cannot tell build-up from covering (audit above bucket_horizon.FUT_WORD), so the cards say
'price up · live OI up' as the table does, never 'build-up'.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bucket_horizon as bh
from . import fut_outlook as fo
from . import half_hour as hh
from . import horizon_ladder as hl

# each table's box makes its own layer; the hovered one comes to the front, over the next tables
BOX_CSS = ("<style>[class*='st-key-bucket_box_']{position:relative;z-index:3;container-type:inline-size}"
           "[class*='st-key-bucket_box_']:hover,[class*='st-key-bucket_box_']:focus-within{z-index:9}</style>")

_NONE = "<div style='opacity:.7'>no {} check yet</div>"


def shown(b: pd.DataFrame, mask, raw: list, seen, now, late: bool = False, raw_after_gap: bool = True) -> list:
    """The stance on screen at each bar, by bucket_rows' rule: the confirmed side; the raw one where a log
    gap broke the run (not on the six short rows: they wait for the check to finish), and on the BTST row (`late`) from 15:00 by the reading's own time; None = no read."""
    ix = [i for i, m in enumerate(mask) if m]
    conf = hh._on_screen([b["bar"].iloc[i] for i in ix], [raw[i] if seen[i] else None for i in ix], now) if ix else []
    out: list = [None] * len(b)
    for i, c in zip(ix, conf):
        use_raw = (c is None and raw_after_gap) or (late and f"{min(b['bar'].iloc[i], now):%H:%M}" >= fo.BTST_RAW)
        out[i] = None if raw[i] is None else raw[i] if use_raw else c
    return out


def _newest(b: pd.DataFrame, now, first: str = "") -> list:
    """Row numbers of the last checks, newest first; of bars still running only the last one, which is
    the one the table reads."""
    done = [i for i, (t, h) in enumerate(zip(b["bar"], b["hm"])) if h >= first and fo.complete(t, now)]
    run = [len(b) - 1] if len(b) and not fo.complete(b["bar"].iloc[-1], now) and b["hm"].iloc[-1] >= first else []
    return (done + run)[::-1][:hh.EARLIER + 1]


def _seen(b: pd.DataFrame, col: str) -> list:
    return list(b[col].fillna(0) > 0) if col in b else [False] * len(b)


def _pct(x: float) -> str:
    return f"{x:+.2f}%".replace("-", "−")


def _share(dl: float, gross: float) -> str:
    return f" ({_pct(dl / gross * 100)})" if np.isfinite(gross) and gross > 0 else ""


def _first(b: pd.DataFrame, k: str) -> str:
    """The row's first check of the day ('99:99' = not started)."""
    on = b[f"{k}_at"] >= 0
    return b.loc[on, "hm"].iloc[0] if on.any() else "99:99"


def _word(txt: str, side) -> str:
    return "not read" if side is None else f"<span style='color:{hh._C[side]}'>{txt}</span>"


def fut_window(b: pd.DataFrame, h: str, now, notes: list = ()) -> str:
    """The futures box of a short row, from bucket_horizon.WINDOWS[h]."""
    k = bh.WINDOWS[h]["f"]
    if not len(b) or "lvl" not in b:
        return _NONE.format("futures")
    raw = [bh.side_f(s) for s in b[k]]
    on = shown(b, b[f"{k}_at"] >= 0, raw, _seen(b, "n_lvl"), now, raw_after_gap=False)
    ix = _newest(b, now, _first(b, k))
    if not ix:
        return _NONE.format("futures")

    def parts(i: int) -> tuple:
        r, j = b.iloc[i], int(b[f"{k}_at"].iloc[i])
        m = (i - j) * bh.BAR
        return r, b.iloc[j], bh.why(r[k], r[f"{k}_dl"], r[f"{k}_dp"], r["gross"], bh.oi_line(m), bh.px_line(m))
    n = ix[0]
    r, a, word = parts(n)
    lines = (["No futures reading near both ends."] if raw[n] is None else
             [f"Price {_pct(a['px'])} → {_pct(r['px'])} (<b>{_pct(r[f'{k}_dp'])}</b>) | live OI <b>{bh._rs(r[f'{k}_dl'])}</b>"
              f"{_share(r[f'{k}_dl'], r['gross'])} | {word} | {hh.side_word(raw[n])}"])
    rows = []
    for i in ix[1:]:
        q, _a, word = parts(i)
        ok = raw[i] is not None
        rows.append((hh._when(q["bar"], now), _pct(q[f"{k}_dp"]) if ok else "—", bh._rs(q[f"{k}_dl"]) if ok else "—",
                     _word(word, raw[i]), hh._side_cell(on[i])))
    return hh.sheet("FUTURES", hh.span(a["bar"], r["bar"], now, bh.WINDOWS[h]["n"]), lines, _FUT, rows,
                    [_LIVE, hh.waits(raw[n], on[n]), *notes])


def _legs(book: dict, mem: list) -> list:
    """[calls, puts] added since yesterday's close, ₹ Cr per reading; empty in books cached before 22 Dec 2026."""
    from . import index_mgmt as im
    out = []
    for k in ("zce", "zpe"):
        s = im._bucket_sum(book.get(k), mem)
        out.append(s.tz_localize(None) if len(s) and getattr(s.index, "tz", None) is not None else s)
    return out


def _at(s: pd.Series, t) -> float:
    j = s.index.searchsorted(t, side="right") - 1 if len(s) else -1
    return s.iloc[j] if j >= 0 else np.nan


def _ahead(d: float, side) -> str:
    """'puts +₹12 Cr': which side added more, and by how much."""
    return f"<span style='color:{hh._C[side or 0]}'>{'puts' if d > 0 else 'calls' if d < 0 else 'even'} {bh._rs(abs(d))}</span>"


def _opt_lines(c: float, p: float, share: float, band: float, q: dict | None) -> tuple:
    """(lines, note) in the user's layout (30 Dec 2026): 'ATM side (…): Calls +₹3 Cr · Puts +₹1 Cr | Calls ahead +₹2 Cr
    (0.9%) | Bearish', the OTM side, the total that sets the stance. q = bucket_sides.read(), None = the total alone."""
    who = lambda d: "Puts ahead" if d > 0 else "Calls ahead" if d < 0 else "Even"            # noqa: E731

    def line(name: str, at: str, c_: float, p_: float, net: float, sh: float, bd: float, need: str = "") -> str:
        pct, word = bh._ahead(sh, bd).split(" | ")
        return (f"{f'<span class=ldp><b>{name}</b> ({at}):</span>' if at else f'<b>{name}</b>:'} <span{' class=ldp' if at else ''}>Calls {bh._rs(c_)} · Puts {bh._rs(p_)} | {who(net)} <b>{bh._rs(abs(net))}</b> "
                f"({pct.split()[-1] if net else '0%'}{need}) | {word}</span>")
    out, note = [], ""
    if q:
        bd = band * bh.bs.SIDE_LINE
        for k, name, at in (("atm", "ATM side", "each stock's nearest strike ±1"), ("otm", "OTM side", "next 2 calls above, 2 puts below")):
            net, own = q[k]
            out.append(line(name, at, q["legs"][k, "C"], q["legs"][k, "P"], net, net / own, bd))
        when = f"{q['t0']:%H:%M} → {q['t1']:%H:%M}" if q["t0"] is not None else f"up to {q['t1']:%H:%M}"
        note = f"ATM / OTM: strikes saved {when}, {q['n']} of {q['of']} stocks."
    net = p - c if np.isfinite(p - c) else share
    if np.isfinite(p - c):
        out.append(line("Total", "", c, p, net, share, band, f", needs {band * 100:.3g}%"))
    else:
        out.append(f"<b>Total</b> (all strikes): {bh._ahead(share, band)}")
    return out, note


def opt_window(b: pd.DataFrame, h: str, now, legs: list, sides_at=None, notes: list = ()) -> str:
    """The options box of a short row: calls and puts added over the window, and their difference."""
    k = bh.WINDOWS[h]["o"]
    if not len(b) or "cp" not in b or k not in b or not b["oday"].notna().any():
        return _NONE.format("options")
    mins = bh._mins(b[f"{k}_at"].to_numpy())
    band = bh.opt_line(mins)
    raw = [bh._side(x, w) for x, w in zip(b[k], band)]
    on = shown(b, b[f"{k}_at"] >= 0, raw, _seen(b, "n_cp"), now, raw_after_gap=False)
    ix = _newest(b, now, _first(b, k))
    if not ix:
        return _NONE.format("options")

    def parts(i: int) -> tuple:
        r, a = b.iloc[i], b.iloc[int(b[f"{k}_at"].iloc[i])]
        return r, a, *(_at(s, r["bar"]) - _at(s, a["bar"]) for s in legs)
    n, rows, extra = ix[0], [], ""
    r, a, c, p = parts(n)
    if raw[n] is None:
        lines = ["No options reading near both ends."]
    else:
        lines, extra = _opt_lines(c, p, r[k], band[n], sides_at(int(mins[n])) if sides_at else None)
    for i in ix[1:]:
        q, a_, c, p = parts(i)
        ok = raw[i] is not None
        rows.append((hh._when(q["bar"], now), *((bh._rs(c), bh._rs(p), _ahead(a_["cp"] - q["cp"], raw[i])) if ok else ("—", "—", "not read")),
                     hh._side_cell(on[i])))
    return hh.sheet("OPTIONS", hh.span(a["bar"], r["bar"], now, bh.WINDOWS[h]["n"]), lines, _OPT, rows,
                    [_ADDED, extra, hh.waits(raw[n], on[n]), *notes])


def fut_day(b: pd.DataFrame, now, notes: list = ()) -> str:
    if not len(b) or "lvl" not in b:
        return _NONE.format("futures")
    raw = [bh.side_f(s) for s in b["fday"]]
    on = shown(b, b["lvl"].notna(), raw, _seen(b, "n_lvl"), now)
    ix = _newest(b, now)
    if not ix:
        return _NONE.format("futures")
    why = lambda r: bh.why(r["fday"], r["lvl"], r["px"], r["gross"], bh.FDAY_OI, bh.PX_FLOOR)     # noqa: E731
    n = ix[0]
    r = b.iloc[n]
    lines = (["No futures reading now."] if raw[n] is None else
             [f"Price <b>{_pct(r['px'])}</b> | live OI <b>{bh._rs(r['lvl'])}</b>{_share(r['lvl'], r['gross'])} | {why(r)} | "
              + hh.side_word(raw[n])])
    rows = []
    for i in ix[1:]:
        q, ok = b.iloc[i], raw[i] is not None
        rows.append((hh._when(q["bar"], now), _pct(q["px"]) if ok else "—", bh._rs(q["lvl"]) if ok else "—", _word(why(q), raw[i]),
                     hh._side_cell(on[i])))
    return hh.sheet("FUTURES", f"since yesterday's close (to {hh._when(r['bar'], now)})", lines, _FUT, rows,
                    [_LIVE, hh.waits(raw[n], on[n]), *notes])


def fut_close(b: pd.DataFrame, fr: pd.DataFrame, now, notes: list = ()) -> str:
    """Day low / high so far of the bucket's futures price and where it stands between them; low and high
    come from every reading, as in the row."""
    if not len(b) or fr is None or "px" not in fr or not b["clr"].notna().any():
        return _NONE.format("futures")
    p = fr["px"].dropna()
    lo, hi = p.cummin(), p.cummax()
    raw = [bh.side_clr(x) for x in b["clr"]]
    on = shown(b, b["clr"].notna(), raw, _seen(b, "n_px"), now, late=True)
    ix = _newest(b, now)
    if not ix:
        return _NONE.format("futures")
    at = lambda i: p.index.searchsorted(b["bar"].iloc[i], side="right") - 1                  # noqa: E731
    n = ix[0]
    r, j = b.iloc[n], at(n)
    lines = (["No futures price reading now."] if raw[n] is None or j < 0 else
             [f"Price <b>{_pct(p.iloc[j])}</b> · day low {_pct(lo.iloc[j])}, day high {_pct(hi.iloc[j])} | close-strength "
              f"<b>{r['clr']:.2f}</b> | {fo.clr_band(r['clr'])} | {hh.side_word(raw[n])}"])
    rows = []
    for i in ix[1:]:
        q, j = b.iloc[i], at(i)
        ok = raw[i] is not None and j >= 0
        rows.append((hh._when(q["bar"], now), *((_pct(p.iloc[j]), f"{q['clr']:.2f}", _word(fo.clr_band(q["clr"]), raw[i])) if ok
                                                else ("—", "—", "not read")), hh._side_cell(on[i])))
    return hh.sheet("FUTURES", f"as if the market closed at {hh._when(r['bar'], now)}", lines,
                    ("Check", "Price", "Close-strength", "Reading", "Stance shown"), rows,
                    ["The bucket's futures price against yesterday's close. 0 = at the day's low, 1 = at the high. Under 0.33 weak, "
                     "0.67 or more strong. OI is not used.", hh.waits(raw[n], on[n]), *notes])


def opt_day(b: pd.DataFrame, legs: list, now, late: bool, sides_at=None, notes: list = ()) -> str:
    """Calls and puts added since yesterday's close, and their difference as a share of the option book."""
    if not len(b) or "cp" not in b or not b["oday"].notna().any():
        return _NONE.format("options")
    raw = [bh._side(x, bh.ODAY_BAND) for x in b["oday"]]
    on = shown(b, b["oday"].notna(), raw, _seen(b, "n_cp"), now, late=late)
    ix = _newest(b, now)
    if not ix:
        return _NONE.format("options")
    n, rows, extra = ix[0], [], ""
    r = b.iloc[n]
    if raw[n] is None:
        lines = ["No options reading now."]
    else:
        lines, extra = _opt_lines(*(_at(s, r["bar"]) for s in legs), r["oday"], bh.ODAY_BAND, sides_at(None) if sides_at else None)
    for i in ix[1:]:
        q = b.iloc[i]
        rows.append((hh._when(q["bar"], now), *((*(bh._rs(_at(s, q["bar"])) for s in legs), _ahead(-q["cp"], raw[i]))
                                                if raw[i] is not None else ("—", "—", "not read")), hh._side_cell(on[i])))
    return hh.sheet("OPTIONS", f"since yesterday's close (to {hh._when(r['bar'], now)})", lines, _OPT, rows,
                    [_ADDED, extra, hh.waits(raw[n], on[n]), *notes])


# ── the boxes, one per half (user, 30 Dec 2026) ─────────────────────────────────────────────
_FUT = ("Check", "Price", "Live OI", "Reading", "Stance shown")
_OPT = ("Check", "Calls", "Puts", "Total ahead", "Stance shown")
_LIVE = "NSE's live OI runs high: the side is the price's."
_ADDED = "₹ at share price. The total holds every strike and sets the stance."
_EXP = ("<div><b>OPTIONS</b> · not read today: stock F&O expiry day, the options settle.</div>")
_EXP_FUT = "Stock F&O expiry day: the expiring month's futures OI drains all day."


def days_card(r: dict) -> dict:
    """The DCM row: which stocks read which way."""
    foot = [f"Each stock's 1–2 day word, added up by index weight: a side needs {bh.NEXT_VOTE * 100:.0f}% net. Changes once a day."]
    return {k: hh.sheet(w, "last 5 finished sessions (DCM), today is not in it", [r[k].get("votes") or r[k]["now"]], notes=foot)
            for k, w in (("fut", "FUTURES"), ("opt", "OPTIONS"))}


_DONE: dict = {}                 # the F&O log gets a reading every ~2 min, the live page is drawn every 15 s


def cards(b: pd.DataFrame, fr: pd.DataFrame, book: dict, mem: list, now, rows: list, expiry: bool, key: tuple | None = None,
          sides_at=None) -> dict:
    """{row name: {"fut": box, "opt": box}}: the working, its zones, what earlier days did. A box that cannot be built is
    left out. key = what tells one F&O log and bucket from another (None = work it out
    anew): the working is kept until the log's next reading. sides_at = bucket_sides.reader()."""
    by = {r["h"]: r for r in rows}
    if key is not None:
        key = (*key, tuple(mem), now, len(b) if b is not None else 0, expiry)
    work = _DONE.get(key) if key is not None else None
    if work is None:
        work = _working(b, fr, book, mem, now, expiry, sides_at)
        if key is not None:
            if len(_DONE) > 24:
                _DONE.clear()
            _DONE[key] = work
    out = {}
    for h in bh.ORDER:
        try:
            r = by[h]
            made = days_card(r) if h == bh.ROWS[3] else work.get(h) or {}
            out[h] = {k: txt + hh.note(f"{r[k]['held'][:1].upper()}{r[k]['held'][1:]}." if r[k].get("held") else "") + hl.zones_part(r[k])
                      for k, txt in made.items()}
        except Exception:                                    # noqa: BLE001 - one row's boxes, not the table
            pass
    return out


def _working(b: pd.DataFrame, fr: pd.DataFrame, book: dict, mem: list, now, expiry: bool, sides_at=None) -> dict:
    if now is None or b is None or not len(b):
        return {}
    try:
        legs = _legs(book, mem)
    except Exception:                                        # noqa: BLE001 - the difference still draws
        legs = [pd.Series(dtype=float)] * 2
    gone = [_EXP_FUT] if expiry else []

    def kept(h: str, k: int) -> str:
        g = bh.WINDOWS[h]["rung"]
        return f"Stance held {g.near} min later: {g.kept[k]} in 100 · index then went its way: about 50 in 100."
    make = {}
    for h in bh.WINDOWS:
        make[h, "fut"] = lambda h=h: fut_window(b, h, now, [*gone, kept(h, 0)])
        make[h, "opt"] = lambda h=h: opt_window(b, h, now, legs, sides_at, [kept(h, 1)])
    no_edge = "It says where the day stands, not where it closes: no measured edge."
    late = f"From {fo.BTST_RAW} the stance follows each check. Too few days behind this row to say if it works."
    make[bh.ROWS[1], "fut"] = lambda: fut_day(b, now, [*gone, no_edge])
    make[bh.ROWS[1], "opt"] = lambda: opt_day(b, legs, now, False, sides_at, [no_edge])
    make[bh.ROWS[2], "fut"] = lambda: fut_close(b, fr, now, [late])
    make[bh.ROWS[2], "opt"] = lambda: opt_day(b, legs, now, True, sides_at, [late])
    out: dict = {}
    for (h, k), f in make.items():
        try:
            out.setdefault(h, {})[k] = _EXP if expiry and k == "opt" else f()
        except Exception:                                    # noqa: BLE001 - one box, not the table
            pass
    return out
