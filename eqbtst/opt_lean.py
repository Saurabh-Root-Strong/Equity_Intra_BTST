"""Options "Next 1–2 days" — DCM Index Performance's own "Options say" word for the index, read
from DCM (called, never ported — see eqbtst/fno.py), so this row and DCM's page agree.

What DCM reads: over the LAST 5 SESSIONS, option contracts whose new positions help the index up
against those pushing it down; net share ≥ +15% = BULLISH, ≤ −15% = BEARISH, between = BALANCED,
QUIET = too little changed hands. Nifty = its nearest WEEKLY; Bank / Fin / Midcap list no weekly,
so the whole options book. It is the last DCM session BEFORE the session shown (EOD data), like
the futures "Next 1–2 days (DCM)" row.

MEASURED 22 Dec 2026 — no 1–2 day edge, kept as a description:
  Bank / Fin / Midcap / Next 50 (DCM lean study, 2,187 days 2024–26): next 2 sessions rose
    bullish 56, bearish 55, balanced 54, quiet 53 in 100 vs 54 any day; best |t| 0.7. Bank Nifty
    alone: bearish 56 (196), bullish 54 (195). The word sits WITH the last 5 days' price 8 in 10
    times — it mostly re-states the recent move.
  Nifty weekly (study_rows, 1,175 days 2022–26): bullish 58 (384), bearish 51 (510), balanced 54
    vs 54; |t| ≤ 1.4 on non-overlapping halves, and gone in 2025–26 (bullish 53 / 48, bearish
    54 / 44). No edge.
What does work: the SIZE. The near ATM IV's 2-session move held the 2-day close 71 in 100
(Nifty weekly 71, Bank Nifty 71).
"""
from __future__ import annotations

import datetime as dt
import threading
import time

import numpy as np

ROW = "Next 1–2 days (DCM)"
BACK_DAYS = 7                  # calendar days back to find DCM's last options session
STALE_RETRY_S = 1800           # DCM a session behind → read again after this (its EOD may land)
ERR_RETRY_S = 300
AUTO_READ = True               # False (tests): read in the caller's thread, no background thread
_THREAD = "opt-lean-"
SIDE = {"bullish": 1, "bearish": -1, "balanced": 0, "quiet": 0}
CHIP = {"bullish": "🟢 ▲ BULLISH", "bearish": "🔴 ▼ BEARISH", "balanced": "⚪ ◆ BALANCED",
        "quiet": "⚪ QUIET (too little changed hands)"}
# Nifty is outside DCM's lean study (its weekly row is its short read): measured here 22 Dec 2026
NIFTY_STUDY = {"days": 1175, "years": "2022–26", "base": 54,
               "word": {"bullish": (58, 384), "bearish": (51, 510), "balanced": (54, 280)},
               "recent": "2025–26: bullish 53 / 48, bearish 54 / 44"}
INSIDE = 71                    # 2-session IV move held the 2-day close (both studies)

_C: dict = {}                  # (code, day) → {"res": dict, "t": time read}
_LOCK = threading.Lock()


def _prev_busday(day: dt.date) -> dt.date:
    d = day - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def compute(code: str, day: dt.date) -> dict:
    """DCM's options word for `code` on its last session before `day`. Never raises."""
    try:
        from . import fno
        if fno._dcm() is None:                                # puts DCM on sys.path
            return {"err": "DCM not readable"}
        import pandas as pd
        from src.analytics import options_stance as os_
        t, d = None, None
        for k in range(1, BACK_DAYS + 1):
            d = day - dt.timedelta(days=k)
            if d.weekday() >= 5:
                continue
            t = os_.contract_table(d, code, "OPTIDX")
            if t is not None and len(t) and "stance" in t:
                break
            t = None
        if t is None:
            return {"err": f"no DCM options read in the {BACK_DAYS} days before {day:%d %b}"}
        lf_path = os_.lean_file("OPTIDX")
        lf = pd.read_parquet(lf_path) if code != "NIFTY" and lf_path.exists() else None
        lr = os_.lean_read(d, code, "OPTIDX", t, lf)
        wk = t[t["slot"] == "week"]
        # DCM index_performance._options_words: the weekly's word, else the whole book's
        word = str(wk["stance"].iloc[0]) if len(wk) else str(lr.get("word", "no data"))
        r5 = lr.get("r5", np.nan)
        return {"d": d, "word": word, "weekly": (pd.Timestamp(wk["expiry"].iloc[0]).date() if len(wk) else None),
                "r5": r5, "rel": os_.lean_rel(word, r5), "move": lr.get("move", np.nan),
                "spot": lr.get("spot", np.nan), "up": lr.get("up", np.nan), "n": int(lr.get("n") or 0),
                "up_all": lr.get("up_all", np.nan), "t": lr.get("t", np.nan)}
    except Exception as exc:                                  # noqa: BLE001 - DCM locked / missing
        return {"err": f"{type(exc).__name__}: {exc}"[:160]}


def _run(code: str, day: dt.date) -> None:
    res = compute(code, day)
    _C[(code, day)] = {"res": res, "t": time.time()}


def get(code: str, day: dt.date) -> dict:
    """{res, t} when read, {"busy": True} while DCM is being read in the background (~7 s)."""
    hit = _C.get((code, day))
    name = f"{_THREAD}{code}-{day}"
    busy = any(th.name == name and th.is_alive() for th in threading.enumerate())
    if hit is not None:
        res, age = hit["res"], time.time() - hit["t"]
        stale = ("err" in res and age > ERR_RETRY_S) or (
            "d" in res and res["d"] < _prev_busday(day) and day >= dt.date.today() and age > STALE_RETRY_S)
        if not stale or busy:
            return hit
    if not AUTO_READ:
        _run(code, day)
        return _C[(code, day)]
    if not busy:
        with _LOCK:
            if not any(th.name == name and th.is_alive() for th in threading.enumerate()):
                threading.Thread(target=_run, args=(code, day), name=name, daemon=True).start()
    return hit if hit is not None else {"busy": True}


def stamp(code: str, day: dt.date) -> float:
    """Changes when a new read lands — part of the options rows' cache key."""
    hit = _C.get((code, day))
    return hit["t"] if hit else 0.0


def row(code: str, day: dt.date) -> dict:
    """The options table's 'Next 1–2 days (DCM)' row: {h, now, hist, size, kind, side, raw}."""
    out = {"h": ROW, "kind": "none", "side": 0, "raw": None, "size": "—", "hist": "—"}
    g = get(code, day)
    if g.get("busy"):
        out.update(now="reading DCM's options (first time ~7 s) — fills in on the next refresh", kind="few")
        return out
    r = g["res"]
    if "err" in r:
        out.update(now=f"DCM options not read: {r['err']}", kind="few")
        return out
    w = r["word"]
    what = (f"Nifty weekly (expiry {r['weekly']:%d %b})" if r.get("weekly") else "the whole options book")
    relw = {"with price": " — WITH the last 5 days' price", "against price": " — AGAINST the last 5 days' price",
            "price flat": " — price flat over 5 days"}.get(r["rel"], "")
    r5 = f" ({r['r5'] * 100:+.1f}%)" if r["rel"] in ("with price", "against price", "price flat") and np.isfinite(r["r5"]) else ""
    stale = " · ⚠ DCM a session behind — run its EOD update" if r["d"] < _prev_busday(day) else ""
    out["now"] = (f"last 5 sessions to {r['d']:%a %d %b}, {what}: {CHIP.get(w, w)}{relw}{r5}{stale}")
    if code == "NIFTY" or r.get("weekly"):
        s = NIFTY_STUDY
        up, n = s["word"].get(w, (None, 0))
        out["hist"] = ((f"next 2 days rose {up} in 100 ({n} days) · any day {s['base']} — Nifty weekly "
                        f"{s['years']}, |t| ≤ 1.4, {s['recent']}: no edge") if up is not None else
                       f"any day {s['base']} in 100 — no read for '{w}'")
    elif r["n"]:
        tt = f", t {r['t']:+.1f}" if np.isfinite(r["t"]) else ""
        out["hist"] = (f"next 2 days rose {r['up'] * 100:.0f} in 100 ({r['n']} cases) · any day "
                       f"{r['up_all'] * 100:.0f}{tt} — DCM's study, Bank / Fin / Midcap / Next 50 pooled: no edge")
    mv, sp = r.get("move", np.nan), r.get("spot", np.nan)
    if np.isfinite(mv) and np.isfinite(sp):
        out["size"] = (f"2-day range ±{mv * sp:,.0f} pts ({sp * (1 - mv):,.0f} – {sp * (1 + mv):,.0f}, "
                       f"near ATM IV) — held the 2-day close {INSIDE} in 100")
        out["kind"] = "size"
    out["raw"] = SIDE.get(w)
    return out
