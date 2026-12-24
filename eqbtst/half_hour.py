"""Next 30 min – 1 hour: the row under 'Next 1–2 hours' in the F&O trade horizon table, behind a small
switch (user, 23 Dec 2026), plus the 'how it was worked out' hover card both rows carry.

Same rules as the 1–2 h row with a 30-minute look-back (10:30 against 10:00): price × OI for futures,
OI × IV by zone for options, a new side after 2 checks in a row. A half-length window sees smaller OI
changes, so its 'no side' lines are set to leave it FLAT about as often as the 1–2 h row.

MEASURED 23 Dec 2026 (4 indices; futures 27 sessions, options 113; entry at the reading after the turn):
  FLAT share      futures 22 in 100 at an OI floor of 0.05% (1–2 h row: 20 at 0.1%; 31 with 0.1% here);
                  options 70 at a 2% net line (1–2 h row: 68 at 3%; 80 with 3% here).
  how long        a confirmed stance lasted 25 min (median) on both sides; 30 min or more 40 in 100
                  (futures) / 43 (options); an hour or more 11 / 17. Turns a day 9.2 / 6.6 (1–2 h: 7.1 / 5.4).
  direction       NO EDGE. Index went with the call after 30 min: futures 53 in 100, +1.1 bp [−0.6, +2.8];
                  options 49, −0.8 [−1.6, +0.1]; after 60 min futures 51, +1.3 [−1.0, +3.5]; options 47,
                  −1.8 [−3.0, −0.6]. A futures round trip costs about 3 bp.
  IV yardstick    the usual 30-min IV change is 0.82 × the usual 60-min one, its wobble 0.69 ×.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import fut_outlook as fo
from . import opt_outlook as oo

ROW = "Next 30 min – 1 hour"
W = 30 // fo.BAR                             # bars looked back
FULL = "09:45"                               # the first check with 30 minutes of trading behind it
OI_MIN = fo.OI_MIN / 2
NET_BAND = 0.02
IV_DRIFT, IV_WOBBLE = 0.82, 0.69
HELD = ("on earlier days a confirmed stance here lasted 25 min (median); 40 in 100 lasted 30 min or more, "
        "11 an hour or more")
CHECKS = 5                                   # checks listed on the hover card


def fut_sides(b: pd.DataFrame | None, w: int = W, floor: float = OI_MIN) -> pd.DataFrame:
    """Per check of the w-bar read: bar, bar0 (compared with), p0, p1, dp, doi, state, side (None = not
    read near either end). Bars before the first full window are left out."""
    if b is None or not len(b) or "fpx" not in b or "oi" not in b:
        return pd.DataFrame()
    x = pd.DataFrame({"bar": b["bar"], "bar0": b["bar"].shift(w), "p0": b["fpx"].shift(w), "p1": b["fpx"]})
    x["dp"], x["doi"] = x["p1"] - x["p0"], b["oi"] - b["oi"].shift(w)
    small = x["doi"].abs() < np.maximum(floor * b["oi"].abs(), fo.OI_MIN_ABS)
    x["state"] = fo.oi_state(x["dp"], x["doi"].where(~small, 0.0))
    nf = b["nfr"].fillna(0) if "nfr" in b else pd.Series(1, index=b.index)
    ok = (nf > 0) & (nf.shift(w).fillna(0) > 0) & x["dp"].notna() & x["doi"].notna()
    x["side"] = pd.Series([fo.STATE_SIDE.get(fo.st_of(s), 0) if k else None for s, k in zip(x["state"], ok)],
                          index=x.index, dtype=object)
    return x[x["bar0"].notna()].reset_index(drop=True)


def _none(v):
    return None if v is None or v != v else int(v)


def _row(now: str, sides: list, bars: list, t_now, held: str = "") -> dict:
    tr = fo.track(bars, sides, t_now) if bars else None
    raw = sides[-1] if sides else None
    sd = tr["side"] if tr and tr.get("since") is not None and raw is not None else raw
    if tr and tr.get("since") is not None and held:
        tr["held"] = held
    return {"h": ROW, "now": now, "stance": None if sd is None else fo.SIDE_NAME[sd], "track": tr, "backed": ""}


def _blank(now: str) -> dict:
    return {"h": ROW, "now": now, "stance": None, "track": None, "backed": ""}


def fut_row(L: dict | None) -> dict:
    """The futures half, from fut_outlook.live_read(). Never raises."""
    try:
        if not L or L.get("bars") is None or not len(L["bars"]):
            return _blank("no futures readings for this session")
        t = L["now"]
        if t.time() >= dt.time(15, 29):
            return _blank("market closed")
        x = fut_sides(L["bars"])
        x = x[x["bar"].dt.strftime("%H:%M") >= FULL] if len(x) else x
        if not len(x):
            return _blank(f"{t:%H:%M} — needs 30 minutes of trading (from {FULL})")
        r = x.iloc[-1]
        sides = [_none(v) for v in x["side"]]
        if sides[-1] is None:
            txt = "last 30 min: — (no futures reading near both ends)"
        else:
            txt = (f"last 30 min: {fo._state_txt(fo.st_of(r['state']))} · futures {r['dp']:+,.1f} pts "
                   f"({r['dp'] / r['p0'] * 100:+.2f}%), OI {r['doi']:+,.0f}")
        return _row(txt, sides, list(x["bar"]), t, HELD)
    except Exception as exc:                                 # noqa: BLE001 - the table still draws
        return _blank(f"not read: {type(exc).__name__}")


def scaled_cal(cal: dict | None) -> dict:
    """The 60-min IV yardstick (usual change, usual wobble) brought to 30 minutes."""
    if not cal or "d60" not in cal:
        return cal or {}
    return {**cal, "d60": cal["d60"] * IV_DRIFT,
            "t60": {k: max(v * IV_WOBBLE, oo.IV_MIN) for k, v in cal.get("t60", {}).items()}}


def opt_bars(chain: list | None, prim: str | None, day: dt.date, cal: dict | None) -> pd.DataFrame:
    """The options table's own builder with a 30-min window, same expiry."""
    if not chain or not prim:
        return pd.DataFrame()
    x = oo.session_feats(chain, day, W)
    if x.empty:
        return x
    lt = x.attrs.get("last_t")
    x["dte"] = (dt.date.fromisoformat(prim) - day).days
    x = oo.label(x, scaled_cal(cal))
    x.attrs["last_t"] = lt
    return x


def opt_row(b: pd.DataFrame | None, prim: str | None) -> dict:
    """The options half, from opt_bars(). Never raises."""
    try:
        if b is None or b.empty:
            return _blank("no options readings for this session")
        t = pd.Timestamp(b.attrs.get("last_t") if b.attrs.get("last_t") is not None else b["bar"].iloc[-1])
        if t.time() >= dt.time(15, 29):
            return _blank("market closed")
        x = b[(b["hm"] >= FULL) & b["flow60"].notna()]
        if not len(x):
            return _blank(f"{t:%H:%M} — needs 30 minutes of trading (from {FULL})")
        r = x.iloc[-1]
        sides = [oo.side_of(v, NET_BAND) if k > 0 else None for v, k in zip(x["flow60"], x["nr"])]
        txt = (f"last 30 min: {oo.zone_text(r, '60')} · net "
               + oo._side_txt(r["flow60"], NET_BAND, "helps the index up", "pushes it down")
               + f" · expiry {dt.date.fromisoformat(prim):%d %b}")
        return _row(txt, sides, list(x["bar"]), t)
    except Exception as exc:                                 # noqa: BLE001
        return _blank(f"not read: {type(exc).__name__}")


# ── the hover card: the last checks, worked out ─────────────────────────────────────────────
CSS = ("<style>.fnc{position:relative;display:block;cursor:help}.fnc>.fncard{display:none;position:absolute;"
       "left:100%;top:0;z-index:60;width:600px;box-sizing:border-box;padding:10px 12px;border-radius:6px;"
       "background:#1b2530;color:#f2f5f8;border:1px solid #5b6b7b;font-size:12px;line-height:1.4;"
       "white-space:normal;cursor:default}.fnc.fnup>.fncard{top:-210px}.fnc:hover>.fncard,.fnc:focus>.fncard{display:block}</style>")
_C = {1: "#a5d6a7", -1: "#ef9a9a", 0: "#cfd8dc"}
_WHO = {"LB": "buyers", "SB": "writers", "SC": "writers", "LU": "buyers", "Q+": "quiet", "Q-": "quiet"}


def _side_cell(sd) -> str:
    return "not read" if sd is None else f"<b style='color:{_C[sd]}'>{fo.SIDE_NAME[sd]}</b>"


def _on_screen(bars: list, sides: list, t_now) -> list:
    """Per check, the stance the table showed then: the confirmed side; the check still running shows
    the last confirmed one."""
    nc = max(1, sum(1 for t in bars if t <= t_now + pd.Timedelta(minutes=1)))
    conf = fo.settle(sides[:nc])
    return conf + [conf[-1]] * (len(bars) - nc)


def _grid(head: tuple, rows: list) -> str:
    td = "padding:2px 6px;border:1px solid #3a4756;text-align:left;vertical-align:top"
    return ("<table style='width:100%;border-collapse:collapse;font-size:11.5px;margin:4px 0 8px'><tr>"
            + "".join(f"<th style='{td};background:#263442'>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td style='{td}'>{c}</td>" for c in r) + "</tr>" for r in rows)
            + "</table>")


def _when(bar, t_now) -> str:
    """A check's own time; the 5-min bar still running is shown at its last reading."""
    return f"{bar:%H:%M}" if bar <= t_now + pd.Timedelta(minutes=1) else f"now {t_now:%H:%M}"


def fut_checks(L: dict | None, w: int, floor: float, first: str) -> str:
    x = fut_sides((L or {}).get("bars"), w, floor)
    x = x[x["bar"].dt.strftime("%H:%M") >= first] if len(x) else x
    if not len(x):
        return "<div style='opacity:.7'>no futures check yet</div>"
    t, sides = L["now"], [_none(v) for v in x["side"]]
    shown = _on_screen(list(x["bar"]), sides, t)
    rows = []
    for i in range(len(x) - 1, max(-1, len(x) - 1 - CHECKS), -1):
        r = x.iloc[i]
        word = fo.STATE_WORD.get(fo.st_of(r["state"]), "no clear side")
        ok = sides[i] is not None
        rows.append((_when(r["bar"], t), f"{r['bar0']:%H:%M}",
                     f"{r['p0']:,.1f} → {r['p1']:,.1f} (<b>{r['dp']:+,.1f}</b>)" if ok else "—",
                     f"<b>{r['doi']:+,.0f}</b>" if ok else "—",
                     f"{word} → {_side_cell(sides[i])}" if ok else "not read", _side_cell(shown[i])))
    return _grid(("Check", "Against", "Futures price", "OI change", "Reading", "Stance shown"), rows)


def month_line(rows: list | None, L: dict | None, w: int, first: str, day: dt.date) -> str:
    """'By month … Dec −194 · Jan +2,545 · Feb +25 → closing in Dec, opening in Jan': the newest check's
    OI change contract by contract (user, 24 Dec 2026: the total hides closing in one month behind
    opening in another). `rows` = cleaned futures readings; the same two moments as the table's top line.
    '' when either moment is not read, or a contract is missing at one of them (its whole OI would pass
    for a build).

    MEASURED 24 Dec 2026 (28 sessions, 4 indices): no edge. Calls with the near month closing and later
    months opening went the call's way after 60 min 45 in 100 (30-min row) / 43 (hour row), all calls 49.
    Hidden closing (OI falls added up reading by reading) and OI change ÷ volume: 46–52 in 100 in every
    third, so neither is shown."""
    x = fut_sides((L or {}).get("bars"), w)
    x = x[x["bar"].dt.strftime("%H:%M") >= first] if len(x) else x
    if not len(x) or _none(x["side"].iloc[-1]) is None:
        return ""
    ends = {}
    for r in rows or []:
        F = fo.live_months(r.get("F") or {}, day)
        if not F or not all(v and v[0] and v[2] for v in F.values()):
            continue
        t = pd.Timestamp(r["t"])
        for k in ("bar0", "bar"):
            if t <= x[k].iloc[-1] and (k not in ends or t >= ends[k][0]):
                ends[k] = (t, F)
    if len(ends) < 2 or set(ends["bar0"][1]) != set(ends["bar"][1]):
        return ""
    a, b = ends["bar0"][1], ends["bar"][1]
    return month_words([(f"{dt.date.fromisoformat(e):%b}", b[e][2] - a[e][2]) for e in sorted(b)],
                       f"{_when(x['bar'].iloc[-1], L['now'])} against {x['bar0'].iloc[-1]:%H:%M}")


def month_words(ch: list, when: str) -> str:
    """[(month, OI change)] nearest first → the 'OI by month' line."""
    out = [m for m, d in ch if d <= -fo.OI_MIN_ABS]
    new = [m for m, d in ch if d >= fo.OI_MIN_ABS]
    word = (f"closing in {', '.join(out)}, opening in {', '.join(new)}" if out and new else
            "no month closing" if new else "no month opening" if out else "hardly any change")
    roll = " (part of it may be a roll to the later month)" if out and new and out[0] == ch[0][0] else ""
    cells = " · ".join(f"{m} <b style='color:#fff'>{d:+,.0f}</b>" for m, d in ch)
    return f"<div style='margin:-2px 0 8px'><b>OI by month</b>, {when}: {cells} → {word}{roll}</div>"


def opt_checks(b: pd.DataFrame | None, band: float, first: str) -> str:
    x = b[(b["hm"] >= first) & b["flow60"].notna()] if b is not None and len(b) else pd.DataFrame()
    if not len(x):
        return "<div style='opacity:.7'>no options check yet</div>"
    t = pd.Timestamp(b.attrs.get("last_t") if b.attrs.get("last_t") is not None else b["bar"].iloc[-1])
    sides = [oo.side_of(v, band) if k > 0 else None for v, k in zip(x["flow60"], x["nr"])]
    shown = _on_screen(list(x["bar"]), sides, t)
    rows = []
    for i in range(len(x) - 1, max(-1, len(x) - 1 - CHECKS), -1):
        r = x.iloc[i]
        cells = []
        for z, s in oo.ZS:
            st_, d = r.get(f"{z}_{s}_s60"), r[f"{z}_{s}_d60"]
            sg = oo.SGN.get((s, st_), 0)
            cells.append(f"<span style='color:{_C[sg]}'>{_WHO[st_]} {oo._k(d)}</span>" if st_ in _WHO else "—")
        rows.append((_when(r["bar"], t), *cells, f"<b>{r['flow60'] * 100:+.1f}%</b>", _side_cell(sides[i]),
                     _side_cell(shown[i])))
    return _grid(("Check", *(oo.ZNAME[k] for k in oo.ZS), "Net", "Reading", "Stance shown"), rows)


def card(mins: int, fut: str, opt: str) -> str:
    """The hover card's inside for the 60-min or the 30-min row."""
    hour = mins == 60
    floor, band = (fo.OI_MIN, oo.NET_BAND) if hour else (OI_MIN, NET_BAND)
    ex = "10:30 is compared with 09:30" if hour else "10:30 is compared with 10:00"
    return (
        f"<b>How this row is worked out</b> — every 5 minutes, now against {mins} minutes ago ({ex}). "
        "Newest first; a 'now' line is the 5-minute check still running, so it cannot turn the stance yet."
        f"<div style='margin-top:6px'><b>FUTURES</b> · price up = LONG, price down = SHORT; OI up = build-up, OI "
        f"down = covering / unwinding. OI change under {floor * 100:g}% of all OI = FLAT. The size of the price "
        "move is not judged.</div>" + fut
        + f"<div><b>OPTIONS</b> · OI change in {mins} min and who made it (OI × IV). Green helps the index up, red "
        f"pushes it down, grey takes no side. Net under {band * 100:g}% of the zones' OI = FLAT.</div>" + opt
        + "<div style='opacity:.85'><b>Stance shown</b> turns only after 2 checks in a row read the new side (10 min). "
        "It says what happened, not what comes next: measured, the index went with the call about 50 in 100"
        + ("." if hour else ", and a stance here lasted 25 min (median).") + "</div>")
