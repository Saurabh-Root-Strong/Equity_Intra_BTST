"""Hover cards 'How this row is worked out' for the bucket trade horizon tables on Index Management
(user, 24 Dec 2026: the same tables Index F&O's horizon rows have).

Each card repeats its row's OWN rule from bucket_horizon, check by check, on the same bars, floors and
clock, so its newest line is what the row shows. The bucket rules are not the Index F&O ones:
  short rows, futures  index-weighted futures price move x the stocks' live futures OI (₹ Cr)
  short rows, options  change of the buyer/writer read, as a share of the bucket's whole option book
  Rest of today        both against yesterday's close; options = puts − calls added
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
    done = [i for i, (t, h) in enumerate(zip(b["bar"], b["hm"])) if h >= first and t <= now + pd.Timedelta(minutes=1)]
    run = [len(b) - 1] if len(b) and b["bar"].iloc[-1] > now + pd.Timedelta(minutes=1) and b["hm"].iloc[-1] >= first else []
    return (done + run)[::-1][:hh.CHECKS]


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


def fut_window(b: pd.DataFrame, h: str, now) -> str:
    """The futures half of a short row, from bucket_horizon.WINDOWS[h]."""
    k = bh.WINDOWS[h]["f"]
    if not len(b) or "lvl" not in b:
        return _NONE.format("futures")
    raw = [bh.side_f(s) for s in b[k]]
    on = shown(b, b[f"{k}_at"] >= 0, raw, _seen(b, "n_lvl"), now, raw_after_gap=False)
    rows = []
    for i in _newest(b, now, _first(b, k)):
        r, j = b.iloc[i], int(b[f"{k}_at"].iloc[i])
        a, m = b.iloc[j], (i - j) * bh.BAR
        if raw[i] is None:
            rows.append((hh._when(r["bar"], now), a["hm"], "—", "—", "not read", hh._side_cell(on[i])))
            continue
        dl, dp = r[f"{k}_dl"], r[f"{k}_dp"]
        rows.append((hh._when(r["bar"], now), a["hm"], f"{_pct(a['px'])} → {_pct(r['px'])} (<b>{_pct(dp)}</b>)",
                     f"<b>{bh._rs(dl)}</b>{_share(dl, r['gross'])}",
                     f"{bh.why(r[k], dl, dp, r['gross'], bh.oi_line(m), bh.px_line(m))} → {hh._side_cell(raw[i])}", hh._side_cell(on[i])))
    return (hh._grid(("Check", "Against", "Futures price vs yesterday's close", "Live OI change", "Reading", "Stance shown"), rows)
            if rows else _NONE.format("futures"))


def _quad(book: dict, mem: list) -> tuple:
    """(kinds that help the index up, kinds that push it down, every kind), ₹ Cr since yesterday per reading —
    the two sums whose difference is the buyer/writer read the row uses."""
    from . import index_mgmt as im
    net, q = im._bucket_quad(book, mem)
    if net is None:
        return None, None, None
    if getattr(q.index, "tz", None) is not None:
        q = q.tz_localize(None)
        net = net.tz_localize(None)
    q = q[net.notna()]
    bull = [c for c in q.columns if c.split("|")[1] in im.OPT_BULL[c.split("|")[0]]]
    return (q[bull].sum(axis=1), q[[c for c in q.columns if c not in bull]].sum(axis=1),
            q.rename(columns={c: im.CP_DRIVER[tuple(c.split("|"))] for c in q.columns}).ffill())


def opt_window(b: pd.DataFrame, h: str, now, quad: tuple) -> str:
    """The options half of a short row: what the two sides added, their difference, and the kinds that grew most."""
    k = bh.WINDOWS[h]["o"]
    up, dn, kinds = quad
    if not len(b) or "onet" not in b or up is None or k not in b:
        return _NONE.format("options")
    raw = [bh._side(x, w) for x, w in zip(b[k], bh.opt_line(bh._mins(b[f"{k}_at"].to_numpy())))]
    on = shown(b, b[f"{k}_at"] >= 0, raw, _seen(b, "n_onet"), now, raw_after_gap=False)

    def added(s, i):
        z, a = (s.index.searchsorted(b["bar"].iloc[j], side="right") - 1 for j in (i, int(b[f"{k}_at"].iloc[i])))
        return s.iloc[z] - s.iloc[a] if z >= 0 and a >= 0 else np.nan
    rows = []
    for i in _newest(b, now, _first(b, k)):
        r, a = b.iloc[i], b.iloc[int(b[f"{k}_at"].iloc[i])]
        if raw[i] is None:
            rows.append((hh._when(r["bar"], now), a["hm"], *("—",) * 4, "not read", hh._side_cell(on[i])))
            continue
        d = added(kinds, i)
        d = d[d > 0].sort_values(ascending=False).head(2) if isinstance(d, pd.Series) else pd.Series(dtype=float)
        rows.append((hh._when(r["bar"], now), a["hm"], f"<span style='color:{hh._C[1]}'>{bh._rs(added(up, i))}</span>",
                     f"<span style='color:{hh._C[-1]}'>{bh._rs(added(dn, i))}</span>",
                     f"<b>{bh._rs(r['onet'] - a['onet'])}</b> ({bh._pp(r[k], 2)})",
                     " · ".join(f"{w} ₹{v:,.0f}" for w, v in d.items()) or "—", hh._side_cell(raw[i]), hh._side_cell(on[i])))
    return (hh._grid(("Check", "Against", "Helps up", "Pushes down", "Difference (of the book)", "Grew most, ₹ Cr", "Reading",
                      "Stance shown"), rows) if rows else _NONE.format("options"))


def fut_day(b: pd.DataFrame, now) -> str:
    if not len(b) or "lvl" not in b:
        return _NONE.format("futures")
    raw = [bh.side_f(s) for s in b["fday"]]
    on = shown(b, b["lvl"].notna(), raw, _seen(b, "n_lvl"), now)
    rows = []
    for i in _newest(b, now):
        r = b.iloc[i]
        if raw[i] is None:
            rows.append((hh._when(r["bar"], now), "—", "—", "not read", hh._side_cell(on[i])))
            continue
        rows.append((hh._when(r["bar"], now), f"<b>{_pct(r['px'])}</b>", f"<b>{bh._rs(r['lvl'])}</b>{_share(r['lvl'], r['gross'])}",
                     f"{bh.why(r['fday'], r['lvl'], r['px'], r['gross'], bh.FDAY_OI, bh.PX_FLOOR)} → {hh._side_cell(raw[i])}",
                     hh._side_cell(on[i])))
    return hh._grid(("Check", "Futures price vs yesterday's close", "Live OI since yesterday", "Reading", "Stance shown"), rows)


def fut_close(b: pd.DataFrame, fr: pd.DataFrame, now) -> str:
    """Day low / high so far of the bucket's futures price and where it stands between them; low and high
    come from every reading, as in the row."""
    if not len(b) or fr is None or "px" not in fr or not b["clr"].notna().any():
        return _NONE.format("futures")
    p = fr["px"].dropna()
    lo, hi = p.cummin(), p.cummax()
    raw = [bh.side_clr(x) for x in b["clr"]]
    on = shown(b, b["clr"].notna(), raw, _seen(b, "n_px"), now, late=True)
    rows = []
    for i in _newest(b, now):
        r = b.iloc[i]
        j = p.index.searchsorted(r["bar"], side="right") - 1
        if raw[i] is None or j < 0:
            rows.append((hh._when(r["bar"], now), *("—",) * 4, "not read", hh._side_cell(on[i])))
            continue
        rows.append((hh._when(r["bar"], now), _pct(lo.iloc[j]), _pct(hi.iloc[j]), _pct(p.iloc[j]), f"<b>{r['clr']:.2f}</b>",
                     f"{fo.clr_band(r['clr'])} → {hh._side_cell(raw[i])}", hh._side_cell(on[i])))
    return hh._grid(("Check", "Day low", "Day high", "Futures price", "Close-strength", "Reading", "Stance shown"), rows)


def opt_day(b: pd.DataFrame, book: dict, mem: list, now, late: bool) -> str:
    """Calls and puts added since yesterday's close, and their difference as a share of the option book."""
    from . import index_mgmt as im
    if not len(b) or "cp" not in b or not b["oday"].notna().any():
        return _NONE.format("options")
    raw = [bh._side(x, bh.ODAY_BAND) for x in b["oday"]]
    on = shown(b, b["oday"].notna(), raw, _seen(b, "n_cp"), now, late=late)
    legs = []
    for k in ("zce", "zpe"):                                 # absent in books cached before 22 Dec
        s = im._bucket_sum(book.get(k), mem)
        legs.append(s.tz_localize(None) if len(s) and getattr(s.index, "tz", None) is not None else s)

    def at(s, t):
        j = s.index.searchsorted(t, side="right") - 1 if len(s) else -1
        return s.iloc[j] if j >= 0 else np.nan
    rows = []
    for i in _newest(b, now):
        r = b.iloc[i]
        if raw[i] is None:
            rows.append((hh._when(r["bar"], now), *("—",) * 3, "not read", hh._side_cell(on[i])))
            continue
        c, p = (at(s, r["bar"]) for s in legs)
        word = {1: "puts added more", -1: "calls added more", 0: "about even"}[raw[i]]
        rows.append((hh._when(r["bar"], now), f"<span style='color:{hh._C[-1]}'>{bh._rs(c)}</span>",
                     f"<span style='color:{hh._C[1]}'>{bh._rs(p)}</span>", f"<b>{bh._rs(-r['cp'])}</b> ({bh._pp(r['oday'])})",
                     f"{word} → {hh._side_cell(raw[i])}", hh._side_cell(on[i])))
    return hh._grid(("Check", "Calls added", "Puts added", "Puts − calls (of the book)", "Reading", "Stance shown"), rows)


# ── the cards ────────────────────────────────────────────────────────────────────────────────
_NEW = "Newest first; a 'now' line is the 5-minute check still running, so it cannot turn the stance yet."
_TURN = "<b>Stance shown</b> turns only after 2 checks in a row read the new side (10 min). "
_LIVE = "OI is NSE's live count, which runs high: the side is the price's."
_EXP = ("<div><b>OPTIONS</b> · not read today: stock F&O expiry day, the options settle. The expiring month's futures OI "
        "also drains all day.</div>")


def _foot(txt: str) -> str:
    return f"<div style='opacity:.85'>{txt}</div>"


def _opt_day_rule() -> str:
    return ("<div><b>OPTIONS</b> · contracts opened since yesterday's close, in ₹ (at share price). More puts added = LONG, "
            f"more calls added = SHORT, whoever added them. Difference under {bh.ODAY_BAND * 100:g}% of the bucket's option book "
            "= FLAT.</div>")


def window_card(h: str, b, now, quad: tuple, expiry: bool) -> str:
    W = bh.WINDOWS[h]
    m, g = W["mins"], W["rung"]
    grow = f" Until {m} minutes of trading exist it is compared with the day's first check." if W["mn"] < W["n"] else ""
    return (f"<b>How this row is worked out</b> — every 5 minutes, now against {m} minutes ago.{grow} {_NEW}"
            "<div style='margin-top:6px'><b>FUTURES</b> · the bucket's stock futures, weighted as in the index: price up = LONG, "
            f"price down = SHORT. FLAT when the price moved under {bh.px_line(m):g} points of % or OI under {bh.oi_line(m) * 100:g}% of "
            f"the bucket's futures OI. {_LIVE}</div>" + fut_window(b, h, now)
            + (_EXP if expiry else
               f"<div><b>OPTIONS</b> · ₹ of option trading in {m} min by who made it (OI × IV). Helps up = calls bought, "
               "puts written; pushes down = calls written, puts bought (closing the other way round). Difference under "
               f"{bh.opt_line(m) * 100:g}% of the bucket's option book = FLAT. Grew most: C / P = call / put, B / W = buyers / writers, "
               "+ opened, − closed.</div>" + opt_window(b, h, now, quad))
            + _foot(_TURN + f"On earlier days a call here was still standing {g.near} minutes later {g.kept[0]} in 100 (futures) / "
                    f"{g.kept[1]} (options). It says what happened, not what comes next: the index then went its way about "
                    "50 in 100, in every bucket."))


def days_card(r: dict) -> str:
    """The DCM row: which stocks read which way."""
    said = lambda c: f"<div>{c.get('votes') or c['now']}</div>"                              # noqa: E731
    return ("<b>How this row is worked out</b> — DCM's 1–2 day word for each of the bucket's stocks (from the last 5 finished "
            "sessions), added up by index weight: a side needs a net "
            f"{bh.NEXT_VOTE * 100:.0f}% of the bucket's weight. Once a day; it does not move while the market is open."
            f"<div style='margin-top:6px'><b>FUTURES</b></div>{said(r['fut'])}<div style='margin-top:6px'><b>OPTIONS</b></div>{said(r['opt'])}")


def today_card(b, book: dict, mem: list, now, expiry: bool) -> str:
    return ("<b>How this row is worked out</b> — every 5 minutes, now against <b>yesterday's close</b> (not today's open). " + _NEW
            + "<div style='margin-top:6px'><b>FUTURES</b> · the bucket's stock futures, weighted as in the index: price up = LONG, "
            f"price down = SHORT. FLAT when the price is within {bh.PX_FLOOR:g} points of % or OI changed under {bh.FDAY_OI * 100:g}%. "
            f"{_LIVE}</div>" + fut_day(b, now)
            + (_EXP if expiry else _opt_day_rule() + opt_day(b, book, mem, now, False))
            + _foot(_TURN + "It says where the day stands, not where it closes: measured, no edge to the close."))


def btst_card(b, fr, book: dict, mem: list, now, expiry: bool) -> str:
    return ("<b>How this row is worked out</b> — every 5 minutes, <b>as if the market closed at that check</b>. Newest first; a "
            "'now' line is the 5-minute check still running."
            "<div style='margin-top:6px'><b>FUTURES</b> · close-strength = (price − day low) ÷ (day high − day low) of the bucket's "
            "own futures price (% vs yesterday's close): 0 = at the low, 1 = at the high. Under 0.33 weak = SHORT, 0.67 or more "
            "strong = LONG, between = FLAT. OI is not used.</div>" + fut_close(b, fr, now)
            + (_EXP if expiry else _opt_day_rule() + opt_day(b, book, mem, now, True))
            + _foot(f"<b>Stance shown</b> needs 2 checks in a row (10 min) until {fo.BTST_RAW}; from then it follows each check, "
                    "because the close is what counts. For the buckets this row has too few days behind it to say if it works."))


_DONE: dict = {}                 # the F&O log gets a reading every ~2 min, the live page is drawn every 15 s


def cards(b: pd.DataFrame, fr: pd.DataFrame, book: dict, mem: list, now, rows: list, expiry: bool, key: tuple | None = None) -> dict:
    """{row name: card}: its zones, the working, what earlier days did. A card that cannot be built is left out
    and its row keeps the plain label. key = what tells one F&O log and bucket from another (None = work it out
    anew): the working is kept until the log's next reading."""
    by = {r["h"]: r for r in rows}
    if key is not None:
        key = (*key, tuple(mem), now, len(b) if b is not None else 0, expiry)
    work = _DONE.get(key) if key is not None else None
    if work is None:
        work = _working(b, fr, book, mem, now, expiry)
        if key is not None:
            if len(_DONE) > 24:
                _DONE.clear()
            _DONE[key] = work
    out = {}
    for h, txt in {**work, bh.ROWS[3]: None}.items():
        try:
            r = by[h]
            held = "".join(_foot(f"{w}: {r[k]['held']}.") for k, w in (("fut", "Futures"), ("opt", "Options")) if r[k].get("held"))
            out[h] = hl.zones_part(r["fut"], r["opt"]) + (days_card(r) if txt is None else txt) + held
        except Exception:                                    # noqa: BLE001 - one card, not the table
            pass
    return out


def _working(b: pd.DataFrame, fr: pd.DataFrame, book: dict, mem: list, now, expiry: bool) -> dict:
    if now is None or b is None or not len(b):
        return {}
    try:
        quad = _quad(book, mem)
    except Exception:                                        # noqa: BLE001 - the futures halves still draw
        quad = (None, None, None)
    make = {h: lambda h=h: window_card(h, b, now, quad, expiry) for h in bh.WINDOWS}
    make[bh.ROWS[1]] = lambda: today_card(b, book, mem, now, expiry)
    make[bh.ROWS[2]] = lambda: btst_card(b, fr, book, mem, now, expiry)
    out = {}
    for h, f in make.items():
        try:
            out[h] = f()
        except Exception:                                    # noqa: BLE001 - one card, not the table
            pass
    return out
