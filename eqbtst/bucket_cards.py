"""Hover cards 'How this row is worked out' for the bucket trade horizon tables on Index Management
(user, 24 Dec 2026: the same tables Index F&O's horizon rows have), and where their switch sits.

Each card repeats its row's OWN rule from bucket_horizon, check by check, on the same bars, floors and
clock, so its newest line is what the row shows. The bucket rules are not the Index F&O ones:
  hour rows, futures   index-weighted futures price move x the stocks' live futures OI (₹ Cr)
  hour rows, options   change of the buyer/writer read, as a share of the bucket's whole option book
  Rest of today        both against yesterday's close; options = puts − calls added
  Tonight (BTST)       close-strength of the bucket's own futures price; the same options read
Live stock futures OI cannot tell build-up from covering (bucket_horizon.FUT_OI_NOTE), so the cards say
'price up · live OI up' as the table does, never 'build-up'.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bucket_horizon as bh
from . import fut_outlook as fo
from . import half_hour as hh

HEAD_PX = 40                     # fixed height of the header rows the switch is laid over
SWITCH_CSS = (
    # each table's box makes its own layer; the hovered one comes to the front, over the next tables
    "<style>[class*='st-key-bucket_box_']{position:relative;z-index:3;container-type:inline-size}"
    "[class*='st-key-bucket_box_']:hover,[class*='st-key-bucket_box_']:focus-within{z-index:9}"
    f"@container (min-width:{fo.TABLE_MIN_PX}px){{.bhwrap{{overflow:visible!important}}}}"
    # eight columns: wider than the Index F&O card, and words are never broken
    ".bhwrap .fnc>.fncard{width:700px;overflow-wrap:normal}"
    f".st-key-{bh.SWITCH}{{position:absolute;top:{HEAD_PX + 6}px;left:8px;z-index:2;width:auto!important}}"
    f".st-key-{bh.SWITCH} label{{gap:4px;transform:scale(.82);transform-origin:left top}}"
    f".st-key-{bh.SWITCH} p{{white-space:nowrap;color:#fff}}.st-key-{bh.SWITCH} svg{{stroke:#fff}}"
    f"@container (max-width:1080px){{.st-key-{bh.SWITCH} [data-testid=stTooltipIcon]{{display:none}}}}</style>")

_NONE = "<div style='opacity:.7'>no {} check yet</div>"


def shown(b: pd.DataFrame, mask, raw: list, seen, now, late: bool = False) -> list:
    """The stance on screen at each bar, by bucket_rows' rule: the confirmed side; the raw one where a log
    gap broke the run, and on the BTST row (`late`) from 15:00 by the reading's own time; None = no read."""
    ix = [i for i, m in enumerate(mask) if m]
    conf = hh._on_screen([b["bar"].iloc[i] for i in ix], [raw[i] if seen[i] else None for i in ix], now) if ix else []
    out: list = [None] * len(b)
    for i, c in zip(ix, conf):
        use_raw = c is None or (late and f"{min(b['bar'].iloc[i], now):%H:%M}" >= fo.BTST_RAW)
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


def _why(state, dl: float, dp: float, gross: float, floor: float, px_floor: float) -> str:
    """The reading in the table's own words; a FLAT one says which line it stayed under."""
    if state in bh.FUT_WORD:
        return bh.FUT_WORD[state]
    small = [w for w, k in (("price move", abs(dp) < px_floor),
                            ("OI change", dl == 0 or (gross > 0 and abs(dl) < floor * gross))) if k]
    return " and ".join(small) + " too small"


def _share(dl: float, gross: float) -> str:
    return f" ({_pct(dl / gross * 100)})" if np.isfinite(gross) and gross > 0 else ""


def fut_window(b: pd.DataFrame, h: str, now) -> str:
    """The futures half of an hour row, from bucket_horizon.WINDOWS[h]."""
    W = bh.WINDOWS[h]
    k, n = W["f"], W["n"]
    if not len(b) or "lvl" not in b:
        return _NONE.format("futures")
    floor, px_floor = (bh.F60_OI, bh.PX_FLOOR) if k == "f60" else (bh.F30_OI, bh.PX30_FLOOR)
    raw = [bh.side_f(s) for s in b[k]]
    on = shown(b, (b["hm"] >= W["first"]) & b["lvl"].notna(), raw, _seen(b, "n_lvl"), now)
    rows = []
    for i in _newest(b, now, W["first"]):
        r, a = b.iloc[i], b.iloc[i - n] if i >= n else None
        if raw[i] is None or a is None:
            rows.append((hh._when(r["bar"], now), "—" if a is None else a["hm"], "—", "—", "not read", hh._side_cell(on[i])))
            continue
        dl, dp = r[f"{k}_dl"], r[f"{k}_dp"]
        rows.append((hh._when(r["bar"], now), a["hm"], f"{_pct(a['px'])} → {_pct(r['px'])} (<b>{_pct(dp)}</b>)",
                     f"<b>{bh._rs(dl)}</b>{_share(dl, r['gross'])}",
                     f"{_why(r[k], dl, dp, r['gross'], floor, px_floor)} → {hh._side_cell(raw[i])}", hh._side_cell(on[i])))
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
    """The options half of an hour row: what the two sides added, their difference, and the kinds that grew most."""
    W = bh.WINDOWS[h]
    k, n, band = W["o"], W["n"], W["band"]
    up, dn, kinds = quad
    if not len(b) or "onet" not in b or up is None or k not in b:
        return _NONE.format("options")
    raw = [bh._side(x, band) for x in b[k]]
    on = shown(b, (b["hm"] >= W["first"]) & b[k].notna(), raw, _seen(b, "n_onet"), now)

    def added(s, i):
        z, a = (s.index.searchsorted(b["bar"].iloc[j], side="right") - 1 for j in (i, i - n))
        return s.iloc[z] - s.iloc[a] if z >= 0 and a >= 0 else np.nan
    rows = []
    for i in _newest(b, now, W["first"]):
        r, a = b.iloc[i], b.iloc[i - n] if i >= n else None
        if raw[i] is None or a is None:
            rows.append((hh._when(r["bar"], now), "—" if a is None else a["hm"], *("—",) * 4, "not read", hh._side_cell(on[i])))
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
                     f"{_why(r['fday'], r['lvl'], r['px'], r['gross'], bh.FDAY_OI, bh.PX_FLOOR)} → {hh._side_cell(raw[i])}",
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
    hour = W["mins"] == 60
    floor, px_floor = (bh.F60_OI, bh.PX_FLOOR) if hour else (bh.F30_OI, bh.PX30_FLOOR)
    ex = "10:30 is compared with 09:30" if hour else "10:30 is compared with 10:00"
    said = ("measured, no edge for the index in any bucket." if hour else
            "measured, the index went with it about 50 in 100, and a stance here lasted 20 min (median).")
    return (f"<b>How this row is worked out</b> — every 5 minutes, now against {W['mins']} minutes ago ({ex}). {_NEW}"
            "<div style='margin-top:6px'><b>FUTURES</b> · the bucket's stock futures, weighted as in the index: price up = LONG, "
            f"price down = SHORT. FLAT when the price moved under {px_floor:g} points of % or OI under {floor * 100:g}% of the "
            f"bucket's futures OI. {_LIVE}</div>" + fut_window(b, h, now)
            + (_EXP if expiry else
               f"<div><b>OPTIONS</b> · ₹ of option trading in {W['mins']} min by who made it (OI × IV). Helps up = calls bought, "
               "puts written; pushes down = calls written, puts bought (closing the other way round). Difference under "
               f"{W['band'] * 100:g}% of the bucket's option book = FLAT. Grew most: C / P = call / put, B / W = buyers / writers, "
               "+ opened, − closed.</div>" + opt_window(b, h, now, quad))
            + _foot(_TURN + "It says what happened, not what comes next: " + said))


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


def cards(b: pd.DataFrame, fr: pd.DataFrame, book: dict, mem: list, now, half: bool, expiry: bool) -> dict:
    """{row name: card}; a card that cannot be built is left out and its row keeps the plain hover."""
    if now is None or b is None or not len(b):
        return {}
    try:
        quad = _quad(book, mem)
    except Exception:                                        # noqa: BLE001 - the futures halves still draw
        quad = (None, None, None)
    make = {bh.ROWS[0]: lambda: window_card(bh.ROWS[0], b, now, quad, expiry),
            bh.ROWS[1]: lambda: today_card(b, book, mem, now, expiry),
            bh.ROWS[2]: lambda: btst_card(b, fr, book, mem, now, expiry)}
    if half:
        make[bh.HALF] = lambda: window_card(bh.HALF, b, now, quad, expiry)
    out = {}
    for h, f in make.items():
        try:
            out[h] = f()
        except Exception:                                    # noqa: BLE001 - one card, not the table
            pass
    return out


def horizon_cell(name: str, card: str | None) -> str:
    """The row's label; hovering it opens its card. The BTST card opens part-way up: few rows are below it."""
    lab = f"<b>{name}</b> <span style='opacity:.6'>ⓘ</span>"
    if not card:
        return lab
    up = " fnup" if name == bh.ROWS[2] else ""
    return f"<div class='fnc{up}' tabindex='0'>{lab}<div class='fncard'>{card}</div></div>"
