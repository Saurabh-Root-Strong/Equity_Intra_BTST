"""📏 Levels line for the F&O trade horizon table (user, 22 Dec 2026): how far the index can
go in the next 2 hours / by the close, and where options positions sit above and below.

MEASURED 22 Dec 2026 (this page's chain logs, 103 dates × 4 indices, 7,984 checks every 15 min
09:45–14:30, nearest expiry, 100-pt strikes within ±3%):
- RANGE (size works). σ = ATM IV × sqrt(minutes / (375 × 252)). 80% per-side multipliers:
  next 2 h top +0.64σ / bottom −0.71σ; to the close +0.67σ / −0.74σ. Fitted on the first half
  of the dates, each edge held 76–77 in 100 on the second half; both edges together 53–55.
  Down moves run bigger, so the bottom sits further away.
- DIRECTION does not move the range: futures long build-up → next 2 h up 17 / down 19 bp
  (median), short build-up 16 / 23, short covering 16 / 21; options puts − calls side the
  same. So the line always shows BOTH edges, whatever the stance.
- OI STRIKES are friction, not walls: the heaviest / freshest-built strike was reached 1–4 in
  100 LESS often than a plain strike at the same distance; once touched, 55–65 in 100 still
  ended through it — the same as a plain strike. Shown as where positions sit, never as a
  target. Earlier studies agree (EOD walls no better than an ATR band; walls follow price).

FUTURES ZONES (user, 22 Dec 2026: "on which level OI was heavily created or closed — might be
support or resistance"). MEASURED 22 Dec 2026, futures logs 9 Nov–22 Dec (26 sessions × 4
indices), 0.1% price zones, checks every 15 min 10:00–14:30: the zone where today's futures OI
was built most (any / short build-up / long build-up), closed most, or traded most —
  above spot: reached as often as a plain zone at the same distance, then went through as often;
  below spot: reached 11–14 in 100 MORE often in the next 2 h / to the close (CI just above 0,
    one side only, 26 days), the SAME for the volume zone — price returning to where it traded,
    not positions defending; once touched, through as often as a plain zone.
So the zones are shown as where positions were made — not support / resistance.
"""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd

# "1h" = the 30 min – 1 h row, measured 23 Dec 2026 on the same logs (8,486 checks): fitted on the first
# half of the dates each 80% edge held 74–76 in 100 on the second half, both together 50
K_UP = {"1h": 0.66, "2h": 0.64, "close": 0.67}
K_DN = {"1h": 0.72, "2h": 0.71, "close": 0.74}
# 90% edges (same data, full sample): the outer side of a range-edge ZONE. Fitted on the first half
# of the dates they held 87–90 in 100 on the second half.
K_UP90 = {"1h": 0.94, "2h": 0.86, "close": 0.92}
K_DN90 = {"1h": 1.00, "2h": 0.98, "close": 1.01}
PAST_EDGE, PAST_ZONE = 23, 12               # in 100: price got past the 80% edge / past the 90% edge
HELD_EDGE, HELD_BOTH = 77, 54               # in 100, walk-forward (second half of the dates)
H_MIN = 120
CAL_FROM = "09:45"                          # the calibration's first check
CLOSE = dt.time(15, 30)
GRID = 100                                  # strikes read (the calibration's grid)
SPAN = 0.03                                 # strikes within ±3% of spot
MOVE_MIN = 15                               # 'moved' / 'unwinding' compared with this long ago
UNWIND = 0.03                               # OI at the strike down ≥3% in 15 min = positions closing
ADD_MIN = 0.01                              # a 'fresh build' must be ≥1% of the side's OI read
STALE_MIN = 5                               # last reading this much before the shown minute = flagged
YEAR_MIN = 375 * 252
CE_OI, CE_DOI, PE_OI, PE_DOI = 3, 4, 11, 12     # row k = [K, ce×8, pe×8]; FIELDS ltp chg oi doi …


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _amt(x: float) -> str:
    a = abs(x)
    s = f"{a / 1e7:.2f}Cr" if a >= 1e7 else f"{a / 1e5:.1f}L" if a >= 1e5 else f"{a / 1e3:.1f}k" if a >= 1e3 else f"{a:.0f}"
    return ("+" if x > 0 else "−" if x < 0 else "") + s


def strikes(row: dict, u: float) -> dict:
    """{'call': {K: (oi, doi)} above spot, 'put': {K: (oi, doi)} below}, 100-pt strikes ±3%.
    A strike with no OI read is left out (never counted as zero)."""
    out = {"call": {}, "put": {}}
    for k in row.get("k") or []:
        K = _num(k[0]) if k else np.nan
        if not np.isfinite(K) or K % GRID or abs(K / u - 1) > SPAN:
            continue
        if K > u and len(k) > CE_DOI and np.isfinite(_num(k[CE_OI])):
            out["call"][K] = (_num(k[CE_OI]), _num(k[CE_DOI]))
        elif K < u and len(k) > PE_DOI and np.isfinite(_num(k[PE_OI])):
            out["put"][K] = (_num(k[PE_OI]), _num(k[PE_DOI]))
    return out


def walls(side: dict, total: float | None = None) -> dict:
    """{'heavy': K or None, 'fresh': K or None} — most OI held; most OI ADDED since yesterday
    (only an addition counts: a side where every strike is cutting has no fresh build)."""
    if not side:
        return {"heavy": None, "fresh": None}
    heavy = max(side, key=lambda K: side[K][0])
    # a handful of lots is not a build: ≥1% of the WHOLE side's OI (`total`, when side is a subset)
    floor = ADD_MIN * (total if total is not None else sum(v[0] for v in side.values()))
    adds = {K: v[1] for K, v in side.items() if np.isfinite(v[1]) and v[1] > 0 and v[1] >= floor}
    return {"heavy": heavy, "fresh": max(adds, key=adds.get) if adds else None}


def _spot(rows: list) -> tuple:
    for r in reversed(rows):
        u = _num(r.get("u"))
        if np.isfinite(u) and u > 0:
            return u, r
    return np.nan, None


def _before(rows: list, t: pd.Timestamp) -> dict | None:
    """The last reading at least MOVE_MIN minutes before t."""
    lim = t - pd.Timedelta(minutes=MOVE_MIN)
    for r in reversed(rows):
        if pd.Timestamp(r["t"]) <= lim:
            return r
    return None


def _iv(b: pd.DataFrame | None) -> float:
    """The latest finite ATM IV within the last 30 min of bars (a blank last bar is not 'no IV')."""
    if b is None or b.empty or "atm_iv" not in b:
        return np.nan
    x = b[["bar", "atm_iv"]].dropna()
    x = x[x["atm_iv"] > 0]
    if x.empty or x["bar"].iloc[-1] < b["bar"].iloc[-1] - pd.Timedelta(minutes=30):
        return np.nan
    return float(x["atm_iv"].iloc[-1])


def read(rows: list, b: pd.DataFrame | None, expiry: str | None = None, ref: str | None = None) -> dict | None:
    """Everything the line shows, from one expiry's readings already cut at the page's timer.
    None when there is nothing to read. Never raises on bad readings."""
    if not rows:
        return None
    u, last = _spot(rows)
    if last is None:
        return None
    t = pd.Timestamp(last["t"])
    left = (pd.Timestamp.combine(t.date(), CLOSE) - t).total_seconds() / 60
    iv = _iv(b)
    out = {"t": t, "u": u, "iv": iv, "left": left, "expiry": expiry, "closed": left <= 1,
           "early": f"{t:%H:%M}" < CAL_FROM, "range": {}, "stale": False}
    if ref and left > 1:                    # the shown minute ('HH:MM') runs ahead of the last reading
        rt = pd.Timestamp.combine(t.date(), dt.time.fromisoformat(ref))
        out["stale"] = (rt - t).total_seconds() / 60 >= STALE_MIN
    if not out["closed"] and np.isfinite(iv):
        for h, m in (("1h", min(60, left)), ("2h", min(H_MIN, left)), ("close", left)):
            s = iv / 100 * np.sqrt(m / YEAR_MIN)
            out["range"][h] = (u * (1 - K_DN[h] * s), u * (1 + K_UP[h] * s), m,
                               u * (1 - K_DN90[h] * s), u * (1 + K_UP90[h] * s))
    now = strikes(last, u)
    out["strikes"] = now
    prev_row = _before(rows, t)
    pu = _num(prev_row.get("u")) if prev_row else np.nan
    prev = strikes(prev_row, pu if np.isfinite(pu) and pu > 0 else u) if prev_row else None
    for side in ("call", "put"):
        w = walls(now[side])
        info = {**w, "oi": now[side].get(w["heavy"], (np.nan,))[0] if w["heavy"] else np.nan,
                "add": now[side].get(w["fresh"], (0, np.nan))[1] if w["fresh"] else np.nan,
                "moved": None, "unwind": None, "n": len(now[side])}
        if prev is not None and w["heavy"] is not None:
            pw = walls(prev[side])
            if pw["heavy"] is not None and pw["heavy"] != w["heavy"]:
                info["moved"] = (pw["heavy"], pd.Timestamp(prev_row["t"]))
            was = prev[side].get(w["heavy"])
            if was and was[0] > 0 and np.isfinite(info["oi"]):
                ch = info["oi"] / was[0] - 1
                if ch <= -UNWIND:
                    info["unwind"] = ch
        out[side] = info
    return out


ZONE = 0.001                                # futures price zone = 0.1% of the session's first spot
ZONE_SPAN = 0.015                           # zones within ±1.5% of spot
ZONE_MIN_READS = 30
ZONE_FLOOR = 0.001                          # a zone needs ≥0.1% of the futures OI built / closed
FUT_MIN_OI = 5000                           # futures OI under this = too thin (Fin Nifty ~250 contracts)
FUT_TIP = ("Measured 22 Dec 2026, futures logs 9 Nov–22 Dec (26 sessions × 4 indices): the zone where "
           "today's futures OI was built or closed most was NOT support / resistance — above spot it was "
           "reached and broken like any zone; below spot price came back to it a little more often, the "
           "same as to the busiest-volume zone (price returning to where it traded), then went through "
           "it as often as any zone. OI = all live months summed (the roll nets out); the expiring "
           "contract is left out on its expiry day. Live OI is provisional (NSE corrects it after the close).")


def fut_zones(rows: list, day: dt.date | None = None) -> dict | None:
    """Today's futures OI change credited to the 0.1% price zone it happened in.
    {'u', 'w', 't', 'oi', 'thin', 'rec': {zone: [built, closed, built while price fell]}, 'floor'};
    zones_in() picks per side the zone with the most built / closed inside a row's range.
    OI change = sum over contracts present in BOTH readings (a contract appearing later in the
    log — 09:15 often has one month only — is not a build). None when too few readings."""
    R = [r for r in rows or [] if r.get("F") and np.isfinite(_num(r.get("s"))) and _num(r.get("s")) > 0]
    if len(R) < ZONE_MIN_READS:
        return None
    R.sort(key=lambda r: str(r["t"]))
    day = day or pd.Timestamp(R[-1]["t"]).date()
    skip = {day.isoformat()}                                  # the expiring contract empties on its day
    s0 = _num(R[0]["s"])
    w = s0 * ZONE
    rec = {}
    for a, c in zip(R, R[1:]):
        d = 0.0
        for e in set(a["F"]) & set(c["F"]):
            x, y = a["F"][e], c["F"][e]
            if e in skip or not x or not y or len(x) < 3 or len(y) < 3:
                continue
            ox, oy = _num(x[2]), _num(y[2])
            if np.isfinite(ox) and np.isfinite(oy) and ox > 0 and oy > 0:
                d += oy - ox
        if d == 0:
            continue
        px, pc = _num(a["s"]), _num(c["s"])
        z = int(np.floor(pc / w))
        g = rec.setdefault(z, [0.0, 0.0, 0.0])                # built, closed, built while price fell
        if d > 0:
            g[0] += d
            g[2] += d if pc < px else 0.0
        else:
            g[1] -= d
    u = _num(R[-1]["s"])
    tot = sum(_num(v[2]) for e, v in R[-1]["F"].items()
              if e not in skip and v and len(v) > 2 and np.isfinite(_num(v[2])) and _num(v[2]) > 0)
    return {"u": u, "w": w, "t": pd.Timestamp(R[-1]["t"]), "oi": tot, "thin": tot < FUT_MIN_OI, "rec": rec,
            "floor": ZONE_FLOOR * tot if tot > 0 else np.inf}       # a few contracts is not a build


def zones_in(z: dict, lo: float | None = None, hi: float | None = None) -> dict:
    """{'above': {'built', 'closed'}, 'below': {...}}: the zone with the most OI built / closed on each
    side of spot, among zones inside [lo, hi] (the row's range) — or within ±1.5% when no range.
    built = (from, to, contracts, share built while price fell); closed = (from, to, contracts)."""
    u, w, rec = z["u"], z["w"], z["rec"]
    zu = int(np.floor(u / w))
    lo = u * (1 - ZONE_SPAN) if lo is None else lo
    hi = u * (1 + ZONE_SPAN) if hi is None else hi
    out = {}
    for side, keep in (("above", lambda q: q > zu), ("below", lambda q: q < zu)):
        zs = {q: v for q, v in rec.items() if keep(q) and (q + 1) * w >= lo and q * w <= hi}
        bq = max(zs, key=lambda q: zs[q][0]) if zs and max(v[0] for v in zs.values()) >= z["floor"] else None
        cq = max(zs, key=lambda q: zs[q][1]) if zs and max(v[1] for v in zs.values()) >= z["floor"] else None
        out[side] = {"built": None if bq is None else (bq * w, (bq + 1) * w, zs[bq][0], zs[bq][2] / zs[bq][0]),
                     "closed": None if cq is None else (cq * w, (cq + 1) * w, zs[cq][1])}
    return out


def _kind(fell: float) -> str:
    return "short build-up" if fell >= 0.6 else "long build-up" if fell <= 0.4 else "both sides"


def _zone_txt(x: tuple, u: float | None) -> str:
    lo, hi = x[2]
    inside = " <span style='color:#ffcc80'>· price in the zone now</span>" if u is not None and lo <= u <= hi else ""
    return f"zone {lo:,.0f}–{hi:,.0f}{inside}"


def _away(x: tuple, u: float | None, top: bool) -> str:
    """' +63 pts' (Res) / ' −14 pts' (Sup), short enough to stay on the level's line — the room from the index now to the level (user, 23 Dec 2026: is Res / Sup a
    target or a stop? → show the room on each side, so a poor-value entry is plain). '' when the price
    is unknown, inside the zone (the line says so already) or past the level."""
    if u is None or not np.isfinite(u) or x[2][0] <= u <= x[2][1]:
        return ""
    d = round((x[0] - u) if top else (u - x[0]))
    return f" <b style='white-space:nowrap;font-size:0.76rem'>{'+' if top else '−'}{d:,} pts</b>" if d > 0 else ""


ROOM_TIP = ("Not a target or a stop by itself. In a SHORT: Sup = where the fall may pause, above the Res zone = "
            "the idea is wrong; in a LONG the other way round. + / − pts = index points from now to the level; "
            "futures trade at a gap to the index. ")


def _edge(rng: tuple, top: bool, what: str) -> tuple:
    """A range edge as a level: the 80% edge, its zone out to the 90% edge."""
    if len(rng) < 5:                                        # no 90% edge given: a zero-width zone
        rng = (*rng[:3], rng[0], rng[1])
    if top:
        return (rng[1], f"range top{what} — above it ~{PAST_EDGE} in 100, above the zone ~{PAST_ZONE}",
                (rng[1], rng[4]))
    return (rng[0], f"range bottom{what} — below it ~{PAST_EDGE} in 100, below the zone ~{PAST_ZONE}",
            (rng[3], rng[0]))


def fut_levels(z: dict | None, h: str, r: dict | None = None) -> tuple:
    """(Res, Sup) for the FUTURES half: (level, where it came from, (zone low, zone high)) or None.
    Res = the 0.1% zone above spot, inside the row's range, where most futures OI was BUILT today
    (level = its middle); none → the range top (zone out to the 90% edge). Sup the same below.
    No range (closed / no IV) → zones within ±1.5%, no edge fallback."""
    rng = (r or {}).get("range", {}).get(h) if r and not r.get("closed") else None
    zz = zones_in(z, *(rng[:2] if rng else (None, None))) if z and not z.get("thin") else None
    out = []
    for side, top in (("above", True), ("below", False)):
        b = zz[side]["built"] if zz else None
        if b is not None:
            out.append(((b[0] + b[1]) / 2, f"futures OI built {_amt(b[2])} ({_kind(b[3])})", (b[0], b[1])))
        elif rng:
            out.append(_edge(rng, top, " (no futures build inside)"))
        else:
            out.append(None)
    return out[0], out[1]


def opt_levels(r: dict | None, h: str) -> tuple:
    """(Res, Sup) for the OPTIONS half. Res = the call strike above spot, inside the row's range,
    with the most OI ADDED since yesterday (≥1% of the side); none → the most OI HELD inside the
    range; none → the range top. Sup the same with puts below. Strike zone = strike ± ¼ of the
    strike gap (closes park ON strikes); a strike whose zone holds the price now is skipped.
    No range → the strikes within ±3%."""
    if not r or r.get("closed"):
        return None, None
    rng = r.get("range", {}).get(h)
    half = GRID / 4
    out = []
    for side, top, word in (("call", True, "calls"), ("put", False, "puts")):
        st_ = r.get("strikes", {}).get(side, {})
        u = r["u"]
        # a strike whose zone already holds the price is where the index IS, not a level ahead
        clear = (lambda K: K - half > u) if top else (lambda K: K + half < u)
        inside = {K: v for K, v in st_.items() if clear(K) and (not rng or rng[0] <= K <= rng[1])}
        w = walls(inside, total=sum(v[0] for v in st_.values()))
        if w["fresh"] is not None:
            K = w["fresh"]
            out.append((K, f"{word} added most {_amt(inside[K][1])}", (K - half, K + half)))
        elif w["heavy"] is not None:
            K = w["heavy"]
            out.append((K, f"{word} held most {_amt(inside[K][0]).lstrip('+')}", (K - half, K + half)))
        elif rng:
            out.append(_edge(rng, top, f" (no {word} strike ahead inside)"))
        else:
            out.append(None)
    return out[0], out[1]


def _strike_line(info: dict | None, side: str, rng: tuple | None) -> str:
    arrow, word = ("▲", "calls") if side == "call" else ("▼", "puts")
    if not info or info["heavy"] is None:
        return f"{arrow} {word}: none read"
    K = info["heavy"]
    s = f"{arrow} {word}: most held <b>{K:,.0f}</b> {_amt(info['oi']).lstrip('+')}"
    if rng is not None and not (rng[0] <= K <= rng[1]):
        s += " <span style='opacity:.7'>(beyond the range)</span>"
    if info["unwind"] is not None:
        s += f" ⚠ OI {info['unwind'] * 100:+.0f}% in {MOVE_MIN} min — closing"
    if info["moved"] is not None:
        s += f" · was {info['moved'][0]:,.0f} at {info['moved'][1]:%H:%M}"
    if info["fresh"] is None:
        s += " · no strike added 1%+"
    elif info["fresh"] != K:
        s += f" · most added <b>{info['fresh']:,.0f}</b> {_amt(info['add'])}"
    else:
        s += f" · also most added {_amt(info['add'])}"
    return s


TIP = ("Measured 22 Dec 2026, 103 dates × 4 indices: the strike with the most OI (or the most added "
       "since yesterday) was reached 1–4 in 100 LESS often than a plain strike at the same distance; once "
       "touched, 55–65 in 100 still ended through it — like any strike. Positions sit there; they do not "
       "stop or pull the index.")


def _range_tip(r: dict) -> str:
    return (f"Spot {r['u']:,.0f} at {r['t']:%H:%M}, ATM IV {r['iv']:.1f}. Range = IV × time left, 80% per "
            f"side, fitted on the first half of the dates: each edge held ~{HELD_EDGE} in 100 on the second "
            f"half, both together ~{HELD_BOTH}. Same both sides whatever the stance (the stance did not tilt "
            "up vs down moves). The bottom sits further: down moves run bigger.")


def _plain(x: str) -> str:
    """Hover text: no tags, no quote that would end the title attribute."""
    return re.sub("<[^>]+>", "", x).replace("'", "’").replace("&nbsp;", " ")


def _rs(R: tuple | None, S: tuple | None, u: float | None, tip: str, warn: str = "") -> str:
    """Just the two lines (user, 22 Dec 2026: 'only this is sufficient in the Now column'):
    Res: x (zone a–b) / Sup: y (zone c–d). Where each came from and what was measured → hover."""
    if not R and not S:
        return ""
    def lev(x, word, col, top):
        if not x:
            return f"<span style='opacity:.6'>{word}: —</span>"
        return f"<b style='color:{col}'>{word}: {x[0]:,.0f}</b> <span style='opacity:.85;font-size:0.76rem'>({_zone_txt(x, u)})</span>{_away(x, u, top)}"
    w = f"<div style='opacity:.7;font-size:0.74rem'>{warn}</div>" if warn else ""
    return (f"<div title='{_plain(ROOM_TIP + tip)}' style='cursor:help;margin-top:6px;padding-top:5px;"
            f"border-top:1px dashed #3a3f4b;font-size:0.82rem;line-height:1.45'>"
            f"<div>{lev(R, 'Res', '#ef9a9a', True)}</div><div>{lev(S, 'Sup', '#a5d6a7', False)}</div>{w}</div>")


def _src(R, S) -> str:
    return " · ".join(f"{w} = {x[1]}." for w, x in (("Res", R), ("Sup", S)) if x)


def fut_rs(z: dict | None, h: str, r: dict | None = None) -> str:
    """Res / Sup lines under the FUTURES Now cell ('' when closed or nothing to show)."""
    if r is not None and r.get("closed"):
        return ""
    R, S = fut_levels(z, h, r)
    tip = (_src(R, S) + " A futures zone = the 0.1% price band where today's futures OI was built most; "
           "where positions were made — price went through it like any level. " + FUT_TIP)
    return _rs(R, S, z["u"] if z else (r or {}).get("u"), tip)


def opt_rs(r: dict | None, h: str) -> str:
    """Res / Sup lines under the OPTIONS Now cell ('' when closed or nothing to show)."""
    if not r or r.get("closed"):
        return ""
    R, S = opt_levels(r, h)
    rg = r["range"].get(h)
    warn = []
    if r.get("stale"):
        warn.append(f"⚠ no reading since {r['t']:%H:%M}")
    if r["early"]:
        warn.append(f"⚠ before {CAL_FROM}: IV still settling")
    rng_txt = ""
    if rg:
        span = ("next 2 h" if h == "2h" and rg[2] >= H_MIN else "next 1 h" if h == "1h" and rg[2] >= 60
                else f"to the close ({rg[2]:.0f} min)")
        rng_txt = f"{span} range {rg[0]:,.0f} – {rg[1]:,.0f}. "
    tip = (_src(R, S) + " " + rng_txt + (_range_tip(r) + " " if rg else "No ATM IV in the last 30 min: no range. ")
           + "A strike zone = strike ± 25 pts (closes park on strikes). " + TIP + " Strikes now: "
           + _strike_line(r.get("call"), "call", rg[:2] if rg else None) + " | "
           + _strike_line(r.get("put"), "put", rg[:2] if rg else None))
    return _rs(R, S, r["u"], tip, " · ".join(warn))


def for_page(code: str, day: dt.date, L: dict | None, upto: str | None = None) -> dict | None:
    """read() for the page: the options table's chosen expiry, cut at the ⏱ timer."""
    if not L or not L.get("prim"):
        return None
    from . import index_fno as f
    rows = f.chain_log(code, day, L["prim"])
    if upto:
        rows = f.rewind(rows, upto)
    ref = upto if upto else (dt.datetime.now().strftime("%H:%M") if day == dt.date.today() else None)
    return read(rows, L.get("b"), L["prim"], ref)
