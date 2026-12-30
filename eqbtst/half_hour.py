"""Next 30 min – 1 hour: the row under 'Next 1–2 hours' in the F&O trade horizon table, behind a small
switch (user, 23 Dec 2026), plus the 'how it was worked out' hover card both rows carry.

Same rules as the 1–2 h row with a 30-minute look-back (10:30 against 10:00): price × OI for futures,
puts added − calls added for options (OI × IV until 30 Dec 2026, the options figures below), a new side after 2 checks in a row. A half-length window sees smaller OI
changes, so its 'no side' lines are set to leave it FLAT about as often as the 1–2 h row.

MEASURED 23 Dec 2026 (4 indices; futures 27 sessions, options 113; entry at the reading after the turn):
  FLAT share      futures 22 in 100 at an OI floor of 0.05% (1–2 h row: 20 at 0.1%; 31 with 0.1% here);
                  options 70 at a 2% net line (1–2 h row: 68 at 3%; 80 with 3% here).
                  Since 25 Dec 2026 a price move under 0.02% is FLAT too: 37 in 100 (33 without; 29 sessions),
                  turns a day 6.4 (6.3), index after 60 min 50 in 100, +0.9 bp [−0.9, +2.9].
  how long        a confirmed stance lasted 25 min (median; options 20); 30 min or more 40 in 100
                  (futures); an hour or more 11. Turns a day 9.2 / 6.1 (1–2 h: 7.1 / 5.4).
  direction       NO EDGE. Index went with the call after 30 min: futures 53 in 100, +1.1 bp [−0.6, +2.8];
                  options 48, −0.7 [−1.5, +0.1]; after 60 min futures 51, +1.3 [−1.0, +3.5]; options 47,
                  −1.5 [−2.6, −0.4]. A futures round trip costs about 3 bp.
  IV yardstick    half the usual 60-min IV change, √½ of its wobble (opt_outlook.label, mins=30). Until
                  25 Dec 2026 the change was taken at 0.82 ×, which left the afternoon −0.1 vol pts low
                  (towards 'writers'); the options figures above are re-measured with the right one.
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
HELD = ("on earlier days a confirmed stance here lasted 25 min (median); 40 in 100 lasted 30 min or more, "
        "11 an hour or more")


def fut_sides(b: pd.DataFrame | None, w: int = W, floor=OI_MIN, mn: int | None = None) -> pd.DataFrame:
    """Per check of the w-bar read: bar, bar0 (compared with), p0, p1, dp, doi, state, side (None = not
    read near either end). Bars before the first full window are left out.
    mn (eqbtst/horizon_ladder.py): it speaks mn bars after the first bar the futures were READ on, and a
    window not full yet starts there (22 Dec 2026: the 09:15 reading held no contract, and every window
    counted from it stayed unread for hours).
    floor = a share of all OI, or a function of the minutes looked back."""
    if b is None or not len(b) or "fpx" not in b or "oi" not in b:
        return pd.DataFrame()
    b = b.reset_index(drop=True)
    i = np.arange(len(b))
    nf = b["nfr"].fillna(0) if "nfr" in b else pd.Series(1, index=b.index)
    i0 = 0 if mn is None or not (nf > 0).any() else int((nf > 0).to_numpy().argmax())
    ok0 = i >= (w if mn is None else i0 + mn)
    at = np.maximum(i - w, i0)

    def then(col):
        return b[col].iloc[at].reset_index(drop=True).where(ok0)
    x = pd.DataFrame({"bar": b["bar"], "bar0": then("bar"), "p0": then("fpx"), "p1": b["fpx"]})
    x["dp"], x["doi"] = x["p1"] - x["p0"], b["oi"] - then("oi")
    if callable(floor):
        floor = floor((x["bar"] - x["bar0"]).dt.total_seconds() / 60)
    small = x["doi"].abs() < np.maximum(floor * b["oi"].abs(), fo.OI_MIN_ABS)
    x["state"] = fo.oi_state(x["dp"], x["doi"].where(~small, 0.0), px=x["p1"])
    ok = (nf > 0) & (nf.iloc[at].reset_index(drop=True).where(ok0, 0) > 0) & x["dp"].notna() & x["doi"].notna()
    x["side"] = pd.Series([fo.STATE_SIDE.get(fo.st_of(s), 0) if k else None for s, k in zip(x["state"], ok)],
                          index=x.index, dtype=object)
    return x[x["bar0"].notna()].reset_index(drop=True)


def _none(v):
    return None if v is None or v != v else int(v)


def _row(now: str, sides: list, bars: list, t_now, held: str = "") -> dict:
    tr = fo.track(bars, sides, t_now) if bars else None
    raw = sides[-1] if sides else None
    sd = tr.get("side") if tr and raw is not None else raw          # nothing complete since a log gap = None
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
            txt = (f"last 30 min: {fo._state_txt(fo.st_of(r['state']))}{fo.px_flat(r['dp'], r['p1'])} · futures {r['dp']:+,.1f} pts "
                   f"({r['dp'] / r['p0'] * 100:+.2f}%), OI {r['doi']:+,.0f}")
        return _row(txt, sides, list(x["bar"]), t, HELD)
    except Exception as exc:                                 # noqa: BLE001 - the table still draws
        return _blank(f"not read: {type(exc).__name__}")


def opt_bars(chain: list | None, prim: str | None, day: dt.date, cal: dict | None) -> pd.DataFrame:
    """The options table's own builder with a 30-min window, same expiry."""
    if not chain or not prim:
        return pd.DataFrame()
    x = oo.session_feats(chain, day, W)
    if x.empty:
        return x
    lt = x.attrs.get("last_t")
    x["dte"] = (dt.date.fromisoformat(prim) - day).days
    x = oo.label(x, cal, mins=fo.BAR * W)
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
        x = b[(b["hm"] >= FULL) & b["pcr60"].notna()]
        if not len(x):
            return _blank(f"{t:%H:%M} — needs 30 minutes of trading (from {FULL})")
        r = x.iloc[-1]
        sides = [oo.side_of(v, NET_BAND) if k > 0 else None for v, k in zip(x["pcr60"], oo.window_read(x))]
        txt = (f"last 30 min: {oo.zone_text(r, '60')} · puts − calls added "
               + oo._side_txt(r["pcr60"], NET_BAND, "puts added more", "calls added more")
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


def _side_cell(sd) -> str:
    return "not read" if sd is None else f"<b style='color:{_C[sd]}'>{fo.SIDE_NAME[sd]}</b>"


def _on_screen(bars: list, sides: list, t_now) -> list:
    """Per check, the stance the table showed then: the confirmed side; the check still running shows
    the last confirmed one."""
    nc = max(1, sum(1 for t in bars if fo.complete(t, t_now)))
    conf = fo.settle(sides[:nc])
    return conf + [conf[-1]] * (len(bars) - nc)


def _grid(head: tuple, rows: list) -> str:
    td = "padding:4px 11px;border:1px solid #3a4756;text-align:left;vertical-align:top"
    return ("<table style='width:100%;border-collapse:collapse;font-size:13.5px;margin:5px 0 8px'><tr>"
            + "".join(f"<th style='{td};background:#263442;overflow-wrap:normal'>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td style='{td}'>{c}</td>" for c in r) + "</tr>" for r in rows)
            + "</table>")


def _when(bar, t_now) -> str:
    """A check's own time; the 5-min bar still running is shown at its last reading."""
    return f"{bar:%H:%M}" if fo.complete(bar, t_now) else f"now {t_now:%H:%M}"


def month_split(L: dict | None, bar0, bar) -> list:
    """[(month, OI change)] nearest first, between two checks (bar0 = None: since yesterday's close); [] when unread."""
    m = (L or {}).get("months")
    if m is None or not len(m) or bar not in m.index or (bar0 is not None and bar0 not in m.index):
        return []
    a = pd.Series(L.get("months0") or {}, dtype=float) if bar0 is None else m.loc[bar0]
    d = (m.loc[bar] - a.reindex(m.columns)).sort_index()
    return [] if d.isna().any() else [(_month(e), float(v)) for e, v in d.items()]


def rolling_to(ch: list) -> str:
    """The month positions are moving to, '' when it is not mostly a roll. A roll closes the nearest month and opens
    a later one; it is named when that part is at least as large as the net change left over (28 Dec 2026: Bank Nifty
    Dec −82, Jan +102 = +20 read 'build-up')."""
    if len(ch) < 2:
        return ""
    later = sum(d for _m, d in ch[1:])
    moved = min(-ch[0][1], later)
    if moved < fo.OI_MIN_ABS or moved < abs(ch[0][1] + later):
        return ""
    return max(ch[1:], key=lambda x: x[1])[0]


def state_words(state, ch: list) -> str | None:
    """'long build-up', or 'price up · rolling Dec to Jan' when the OI change is mostly a roll; None = no side. The
    side itself is untouched: it is the price's."""
    st = fo.st_of(state)
    to = rolling_to(ch) if st else ""
    return f"price {'up' if fo.STATE_SIDE[st] > 0 else 'down'} · rolling {ch[0][0]} to {to}" if to else fo.STATE_WORD.get(st)


def split_txt(ch: list) -> str:
    """The small line under a total: 'Dec −82 · Jan +102'."""
    t = " · ".join(f"{m} {d:+,.0f}" for m, d in ch if round(d)).replace("-", "−")
    return f"<div style='font-size:12.5px;opacity:.85;white-space:nowrap'>{t}</div>" if t else ""


_SQ = {1: "#00e676", -1: "#ff1744", 0: "#8a939c"}


def side_word(sd) -> str:
    """+1 / −1 / 0 → a solid green / red / grey square and a coloured Bullish / Bearish / Neutral (user, 30 Dec 2026);
    '' when nothing was read."""
    word = {1: "Bullish", -1: "Bearish", 0: "Neutral"}.get(sd)
    return (f"<span style='display:inline-block;width:.8em;height:.8em;border-radius:2px;background:{_SQ[sd]};margin:0 .35em 0 .2em;"
            f"vertical-align:-.05em'></span><b style='color:{_C[sd]}'>{word}</b>") if word else ""


EARLIER = 4                  # checks listed under the newest one


def sheet(what: str, when: str, lines: list, head: tuple = (), earlier: list = (), notes: list = ()) -> str:
    """One half's hover box (user, 30 Dec 2026: too much text, and futures and options in one box): what was
    compared, the newest check in plain lines, the checks before it, small notes."""
    return (f"<div style='margin-bottom:6px;font-size:15px'><b>{what}</b> · {when}</div>" + "".join(f"<div style='margin-top:3px'>{x}</div>" for x in lines if x)
            + (f"<div style='margin-top:8px;opacity:.75'>Earlier checks</div>{_grid(head, earlier)}" if earlier else "")
            + "".join(x if x.startswith("<div") else "" for x in notes)
            + note(" ".join(x for x in notes if x and not x.startswith("<div"))))


def note(txt: str) -> str:
    return f"<div style='margin-top:4px;font-size:12.5px;opacity:.85'>{txt}</div>" if txt else ""


def signs(box: str) -> str:
    """The box's last line: what + and − mean (user, 30 Dec 2026). It names the numbers it is about, because 'Puts ahead
    +15.9k' is a gap, not positions added; '' when the box shows none of them."""
    what = "Calls / Puts" if "Calls " in box else "OI" if "OI <b>" in box else ""
    return note(f"{what}: <b>+</b> = positions added, <b>−</b> = positions closed.") if what else ""


def span(bar0, bar, t_now, w: int) -> str:
    """'last 15 min (15:15 → 15:30)'; while the window is still filling 'since 09:20 (1h 20m so far)'."""
    m = int((bar - bar0).total_seconds() // 60)
    long = f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m} min"
    if m < w * fo.BAR:
        return f"since {bar0:%H:%M} ({long} so far, to {_when(bar, t_now)})"
    return f"last {long} ({bar0:%H:%M} → {_when(bar, t_now)})"


def waits(read, stance) -> str:
    """Why the badge does not follow the newest check."""
    if read is None or stance is None or read == stance:
        return ""
    return f"Stance still {_side_cell(stance)}: a turn needs 2 checks in a row."


def fut_checks(L: dict | None, w: int, floor, first: str, mn: int | None = None, notes: list = ()) -> str:
    """The futures box of a row that looks back w checks."""
    x = fut_sides((L or {}).get("bars"), w, floor, mn)
    x = x[x["bar"].dt.strftime("%H:%M") >= first] if len(x) else x
    if not len(x):
        return "<div style='opacity:.7'>no futures check yet</div>"
    t, sides = L["now"], [_none(v) for v in x["side"]]
    shown = _on_screen(list(x["bar"]), sides, t)

    def parts(i: int) -> tuple:
        r = x.iloc[i]
        ch = month_split(L, r["bar0"], r["bar"])
        return r, ch, state_words(r["state"], ch) or ("price hardly moved" if fo.px_flat(r["dp"], r["p1"]) else "OI change too small")
    n = len(x) - 1
    r, ch, word = parts(n)
    lines = (["No futures reading near both ends."] if sides[n] is None else
             [f"Price {r['p0']:,.1f} → {r['p1']:,.1f} (<b>{r['dp']:+,.1f}</b>) | OI <b>{r['doi']:+,.0f}</b> | {word} | "
              + side_word(sides[n]), split_txt(ch)])
    rows = []
    for i in range(n - 1, max(-1, n - 1 - EARLIER), -1):
        r, _ch, word = parts(i)
        ok = sides[i] is not None
        rows.append((_when(r["bar"], t), f"{r['dp']:+,.1f}" if ok else "—", f"{r['doi']:+,.0f}" if ok else "—",
                     f"<span style='color:{_C[sides[i]]}'>{word}</span>" if ok else "not read", _side_cell(shown[i])))
    r = x.iloc[n]
    return sheet("FUTURES", span(r["bar0"], r["bar"], t, w), lines, ("Check", "Price", "OI", "Reading", "Stance shown"), rows,
                 [waits(sides[n], shown[n]), *notes])


# The nearest month closing while later ones open (user, 24 Dec 2026) is in the month split and in state_words.
# MEASURED 24 Dec 2026 (28 sessions, 4 indices): no edge. Calls with the near month closing and later months opening
# went the call's way after 60 min 45 in 100 (30-min row) / 43 (hour row), all calls 49.


PEAK_MIN = 0.005             # OI this far under the day's peak = positions closing (first 0.5% fall: 46 of 116
                             # sessions; the 15-min row said covering / unwinding then 38 times, 3-4 h only 7)
# NSE's live OI of the NEAREST month against its evening file, last 3-7 days before expiry: % too high (median,
# 7 days per index, 26 Dec 2026). Later months match. Never too low: live + / evening - on 19 of 81 index-days,
# the reverse on none. Fin Nifty matches (0.4%), so it has no line.
NEAR_HIGH = {"NIFTY": 9, "BANKNIFTY": 9, "MIDCPNIFTY": 17}
NEAR_DAYS = 7


def _month(e: str) -> str:
    return f"{dt.date.fromisoformat(e):%b}"


def peak_line(rows: list | None) -> str:
    """'OI since today's peak: all months at the peak now · Dec -4.6% since 13:15 …' (user, 26 Dec 2026: the
    long rows compare with the morning, so OI that rose until noon and then falls still reads as a plus
    there). `rows` = fut_outlook.fill_months(); 5-minute checks, like the tables. '' without two checks."""
    r = [x for x in rows or [] if x.get("F")]
    if not r:
        return ""
    ms, t = sorted(r[-1]["F"]), pd.DatetimeIndex([x["t"] for x in r])
    d = pd.DataFrame({m: [x["F"][m][2] for x in r] for m in ms}, index=t)
    d["px"] = [x["F"][ms[0]][0] for x in r]
    d = d.resample(f"{fo.BAR}min", label="right", closed="right").last().dropna()
    if len(d) < 2:
        return ""
    d["all"] = d[ms].sum(axis=1)

    def part(col: str, name: str) -> str:
        s = d[col]
        i = len(s) - 1 - int(s.to_numpy()[::-1].argmax())                 # the last time it stood at its peak
        fall, pct = s.iloc[i] - s.iloc[-1], 1 - s.iloc[-1] / s.iloc[i]
        if pct < fo.OI_MIN or fall < fo.OI_MIN_ABS:
            return f"{name} at today's peak now"
        since = f"{min(s.index[i], t[-1]):%H:%M}" + (" (first check)" if i == 0 else "")
        head = f"{name} <b style='color:#fff'>−{pct * 100:.1f}%</b> ({-fall:+,.0f}) since {since}"
        if pct < PEAK_MIN:
            return head + ", small"
        dp = d["px"].iloc[-1] - d["px"].iloc[i]
        later = sum(d[m].iloc[-1] - d[m].iloc[i] for m in ms[1:]) if col == ms[0] else 0
        word = (f"closing, or rolling to {_month(ms[1])}" if later >= fall / 2 else
                "positions closing" if fo.px_flat(dp, d["px"].iloc[-1]) else
                "short covering" if dp > 0 else "long unwinding")
        return f"{head}, price {dp:+,.0f} → <b style='color:#ffcc80'>{word}</b>"
    parts = [part("all", "all months" if len(ms) > 1 else _month(ms[0]))]
    if len(ms) > 1:
        parts.append(part(ms[0], _month(ms[0])))
    if all(x.endswith("at today's peak now") for x in parts):
        return "<div>OI is at today's peak now.</div>"
    return f"<div><b>OI since today's peak</b>: {' · '.join(parts)}</div>"


def near_warning(rows: list | None, code: str, day: dt.date) -> str:
    """In the nearest month's last week: its live OI reads too high. '' otherwise."""
    F = next((x["F"] for x in reversed(rows or []) if x.get("F")), None)
    if not F or code not in NEAR_HIGH:
        return ""
    n = (dt.date.fromisoformat(min(F)) - day).days
    if n > NEAR_DAYS:
        return ""
    return (f"<div style='color:#ffcc80'>⚠ {_month(min(F))} expires in {n} day{'s' if n != 1 else ''}: "
            f"NSE's live OI for it has read about {NEAR_HIGH[code]}% too high in this week against the evening file. "
            "A fall is real; a plus may not be.</div>")
