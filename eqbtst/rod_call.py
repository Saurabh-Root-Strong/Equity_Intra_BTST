"""🕙 The 10:00 rest-of-day call — a PAPER forward test with a rule fixed in advance.

Why (22 Dec 2026): of every row on the F&O trade-horizon table, only the OPTIONS "Rest of today"
stance (puts − calls added since yesterday's close, the table's own confirmed rule) carried
anything to the close, and only when it was already confirmed at 10:00. One trade a day,
Jun–Dec 2026: NIFTY +7.7 bp (win 51 %, 98 days), BANKNIFTY +13.8 bp (win 66 %, 86 days); on
the two indices never looked at while finding it, FinNifty +7.8 and Midcap +3.4 bp. One
regime, ~50 combinations tried that session, three big days carry part of it: a CANDIDATE,
not an edge. The only honest test left is forward, on sessions after the rule was written.

The rule (RULE, frozen — tests/test_rod_call.py fails if it changes):
  * the call: the options rest-of-day stance, CONFIRMED (2 checks in a row) at the 10:00
    check, read from the chain logs cut at 10:00 — LONG / SHORT; FLAT or no read = no trade.
    Cut at 10:00, so the call is the same whenever it is computed (no lookahead);
  * entry: the index level of the last reading at or before 10:00:59 (within 3 min);
  * exit: the last reading at or before 15:25:59 — or the first reading 60 bp against the
    entry (disaster stop, filled at that reading's level, not at the stop);
  * score: signed index move, minus a futures round trip (COST_BP per index).
Forward days (from FORWARD_FROM, the first session after the rule was fixed) go to
data/index_fno/rod_calls.csv once the day is complete, and are never rewritten. Verdict after
JUDGE_AT forward sessions per index: average net > 0 → it held; ≤ 0 → drop it.
"""
from __future__ import annotations

import datetime as dt
import json
import threading

import numpy as np
import pandas as pd

_LOCK, _DONE = threading.Lock(), set()
RULE = {"call_at": "10:00", "entry_within_min": 3, "exit_at": "15:25", "stop_bp": 60.0,
        "read": "options rest-of-day stance (puts − calls added since yesterday's close), confirmed"}
RULE_VERSION = "rod-1 (22 Dec 2026)"
COST_BP = {"NIFTY": 2.5, "BANKNIFTY": 3.0, "FINNIFTY": 3.5, "MIDCPNIFTY": 4.0}
CODES = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
FORWARD_FROM = dt.date(2026, 12, 23)
JUDGE_AT = 40
WRITE = True                          # tests turn it off (conftest): they must not touch the real ledger
LEDGER = "rod_calls.csv"              # forward, append-only
REFERENCE = "rod_backtest.csv"        # the same code over the sessions before the rule (in-sample)
COLS = ["code", "d", "call", "entry_t", "entry_u", "exit_t", "exit_u", "exit_why", "gross_bp",
        "net_bp", "rule", "logged"]
SIDE = {1: "LONG", -1: "SHORT"}


def _hm_cut(rows: list, hm: str) -> list:
    from . import index_fno as f
    return f.rewind(rows, hm)


def _spot(rows: list) -> list:
    """[(timestamp, index level)] from a chain log, oldest first."""
    out = []
    for r in rows:
        u, t = r.get("u"), r.get("t")
        if u and t:
            out.append((pd.Timestamp(str(t)[:19]), float(u)))
    return out


_C: dict = {}


def call_of(code: str, day: dt.date, upto: str | None = None, cal: dict | None = None) -> dict:
    """Cached _call_of: a past session by (index, day, timer); today also by the minute, so a
    15-s redraw does not parse the logs again."""
    live = day >= dt.date.today()
    key = (code, day, upto, dt.datetime.now().strftime("%H:%M") if live else "", id(cal))
    hit = _C.get(key)
    if hit is None:
        if len(_C) > 64:
            _C.clear()
        hit = _C[key] = _call_of(code, day, upto, cal)
    return hit


def _call_of(code: str, day: dt.date, upto: str | None = None, cal: dict | None = None) -> dict:
    """{call: 1 / -1 / 0 / None, why, expiry, entry_t, entry_u, exit_t, exit_u, exit_why,
    gross_bp, net_bp, final}. `upto` = the page's ⏱ timer ('HH:MM'): nothing after it is read.
    Never raises."""
    from . import fut_outlook as fo
    from . import index_fno as f
    from . import opt_outlook as oo
    try:
        if upto is not None and upto < RULE["call_at"]:
            return {"call": None, "why": f"the call is made at {RULE['call_at']}", "final": False}
        full = {e: f.chain_log(code, day, e) for e in f.logged_expiries(code, day)}
        at10 = {e: r for e, r in ((e, _hm_cut(r, RULE["call_at"])) for e, r in full.items()) if r}
        if not at10:
            return {"call": None, "why": f"no options reading by {RULE['call_at']}", "final": True}
        L = oo.live_read(code, day, at10, cal, listed=True)      # rod-1 was written on every listed strike
        b = L.get("b")
        if b is None or b.empty:
            return {"call": None, "why": L.get("note") or "no options read", "final": True}
        sides = fo.settle([oo.side_of(v, oo.PCR_BAND) if k else None for v, k in zip(b["pcrd"], b["n"] > 0)])
        at = [s for s, hm in zip(sides, b["hm"]) if hm == RULE["call_at"]]
        side = at[0] if at else None
        prim = L["prim"]
        sp = _spot(at10[prim])
        t10 = pd.Timestamp(f"{day} {RULE['call_at']}")
        if not sp or (t10 + pd.Timedelta(seconds=59) - sp[-1][0]) > pd.Timedelta(minutes=RULE["entry_within_min"]):
            return {"call": None, "why": f"no index reading near {RULE['call_at']}", "expiry": prim, "final": True}
        if side not in (1, -1):
            why = "FLAT — no trade" if side == 0 else f"no confirmed read at {RULE['call_at']} — no trade"
            return {"call": 0 if side == 0 else None, "why": why, "expiry": prim, "final": True}
        e_t, e_u = sp[-1]
        rest = full[prim] if upto is None else _hm_cut(full[prim], upto)
        path = [(t, u) for t, u in _spot(_hm_cut(rest, RULE["exit_at"])) if t > e_t]
        x_t, x_u, why, final = e_t, e_u, "open", False
        for t, u in path:
            x_t, x_u = t, u
            if side * (u / e_u - 1) * 1e4 <= -RULE["stop_bp"]:
                why, final = "stop", True
                break
        else:
            # the log ran past the exit minute (a reading after 15:25:59): the last reading up
            # to then IS the 15:25 exit, even when NSE skipped 15:24-15:25 (21 Dec 2026, Nifty)
            past = any(t.time() > dt.time(15, 25, 59) for t, _u in _spot(rest[-5:]))
            if path and (past or path[-1][0].time() >= dt.time(15, 25)):
                why, final = "close", True
            elif upto is None and day < dt.date.today() and path:
                why, final = "close (log ended early)", True
        g = side * (x_u / e_u - 1) * 1e4
        return {"call": side, "why": SIDE[side], "expiry": prim, "entry_t": e_t, "entry_u": e_u,
                "exit_t": x_t, "exit_u": x_u, "exit_why": why, "gross_bp": g,
                "net_bp": g - COST_BP.get(code, 3.0), "final": final}
    except Exception as exc:                                 # noqa: BLE001 - never block the page
        return {"call": None, "why": f"not read: {type(exc).__name__}: {exc}", "final": False}


# ── ledgers ─────────────────────────────────────────────────────────────────────────────────
def _path(name: str):
    from . import index_fno as f
    return f.DATA_DIR / name


def load(name: str = LEDGER) -> pd.DataFrame:
    p = _path(name)
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    try:
        x = pd.read_csv(p, dtype={"code": str, "d": str})
    except Exception:                                        # noqa: BLE001 - a torn file reads as empty
        return pd.DataFrame(columns=COLS)
    return x


def _row(code: str, day: dt.date, c: dict) -> dict:
    return {"code": code, "d": day.isoformat(), "call": SIDE.get(c.get("call"), c.get("why", "")),
            "entry_t": str(c.get("entry_t", "") or ""), "entry_u": c.get("entry_u"),
            "exit_t": str(c.get("exit_t", "") or ""), "exit_u": c.get("exit_u"),
            "exit_why": c.get("exit_why", ""), "gross_bp": c.get("gross_bp"), "net_bp": c.get("net_bp"),
            "rule": RULE_VERSION, "logged": dt.datetime.now().isoformat(timespec="seconds")}


def record(code: str, day: dt.date, c: dict, name: str = LEDGER) -> bool:
    """Append a FINISHED day once. A day already in the ledger is never rewritten (the point of
    a forward test). Forward ledger: only days from FORWARD_FROM."""
    if not WRITE or not c.get("final") or (name == LEDGER and day < FORWARD_FROM):
        return False
    x = load(name)
    if ((x["code"] == code) & (x["d"] == day.isoformat())).any():
        return False
    p = _path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([_row(code, day, c)], columns=COLS)
    row.to_csv(p, mode="a", header=not p.exists() or p.stat().st_size == 0, index=False)
    return True


def catch_up(today: dt.date, cal: dict | None = None) -> int:
    """Write every finished forward day the page has not written yet (it may not have been
    opened that day) — computed from the logs, cut at 10:00, so it is the same call."""
    if today < FORWARD_FROM:
        return 0
    with _LOCK:                                              # the open box and catch_up_soon may meet
        return _catch_up(today, cal)


def catch_up_soon(now: dt.datetime, cal: dict | None) -> bool:
    """catch_up() in the background, once a day and once more after the close: the ledger does not
    wait for the box to be opened. Not before the options' usual IV change (`cal`) is loaded."""
    key = (now.date(), now.time() >= dt.time(15, 45))
    if cal is None or key in _DONE:
        return False
    _DONE.add(key)

    def run():
        try:
            catch_up(now.date(), cal)
        except Exception:                                    # noqa: BLE001 - tried again after the close / tomorrow
            _DONE.discard(key)
    threading.Thread(target=run, daemon=True, name="rod-call").start()
    return True


def _catch_up(today: dt.date, cal: dict | None) -> int:
    from . import index_fno as f
    n = 0
    have = load()
    done = set(zip(have["code"], have["d"]))
    for code in CODES:
        for d in f.logged_days(code):
            d = d if isinstance(d, dt.date) else pd.Timestamp(d).date()
            if d < FORWARD_FROM or d > today or (code, d.isoformat()) in done:
                continue
            n += record(code, d, call_of(code, d, cal=cal))
    return n


def score(x: pd.DataFrame, code: str) -> dict:
    """{n trades, days, avg net, win %, total, worst drawdown} of one index's traded days."""
    y = x[(x["code"] == code) & x["net_bp"].notna()].sort_values("d")
    if y.empty:
        return {"n": 0, "days": int((x["code"] == code).sum())}
    r = pd.to_numeric(y["net_bp"], errors="coerce").dropna()
    cum = r.cumsum()
    return {"n": len(r), "days": int((x["code"] == code).sum()), "avg": r.mean(),
            "win": 100 * (r > 0).mean(), "total": cum.iloc[-1], "dd": (cum - cum.cummax()).min(),
            "stops": int((y["exit_why"] == "stop").sum())}


def verdict(s: dict) -> str:
    if not s.get("n"):
        return "no forward trade yet"
    if s["n"] < JUDGE_AT:
        return f"{s['n']} / {JUDGE_AT} forward trades — too early to judge"
    return "✅ held forward — consider small real size" if s["avg"] > 0 else "❌ did not hold forward — drop it"


# ── page ────────────────────────────────────────────────────────────────────────────────────
def _cell(c: dict) -> str:
    if c.get("call") not in (1, -1):
        return f"<span style='opacity:.7'>{c.get('why', '—')}</span>"
    col = "#1e8e3e" if c["call"] > 0 else "#d32f2f"
    arrow = "▲" if c["call"] > 0 else "▼"
    stop = c["entry_u"] * (1 - c["call"] * RULE["stop_bp"] / 1e4)
    state = {"open": "open", "stop": "stopped out", "close": "closed at 15:25"}.get(c["exit_why"], c["exit_why"])
    return (f"<span style='background:{col};color:#fff;font-weight:700;padding:2px 8px;border-radius:4px'>"
            f"{arrow} {SIDE[c['call']]}</span> from {c['entry_u']:,.2f} ({c['entry_t']:%H:%M}) · stop {stop:,.2f}"
            f"<br>{state} {c['exit_u']:,.2f} ({c['exit_t']:%H:%M}) → <b>{c['gross_bp']:+.1f} bp</b>"
            f" ({c['exit_u'] - c['entry_u']:+,.1f} pts index) · net {c['net_bp']:+.1f} bp")


def _score_txt(s: dict) -> str:
    if not s.get("n"):
        return "—"
    return (f"{s['n']} trades · avg net {s['avg']:+.1f} bp · win {s['win']:.0f}% · total {s['total']:+.0f} bp · "
            f"worst drawdown {s['dd']:.0f} bp")


def headline(code: str, day: dt.date, upto: str | None = None) -> str:
    c = call_of(code, day, upto)
    if c.get("call") in (1, -1):
        return f"{SIDE[c['call']]} {c['gross_bp']:+.0f} bp"
    return "no trade" if c.get("call") == 0 or c.get("final") else "call at 10:00"


def render(st, code: str, day: dt.date, upto: str | None = None) -> None:
    from . import opt_outlook as oo
    cal = oo.history().get("cal")
    try:
        catch_up(dt.date.today(), cal)
    except Exception as exc:                                 # noqa: BLE001
        st.caption(f"Ledger not updated: {type(exc).__name__}: {exc}")
    st.markdown("**🕙 10:00 rest-of-day call — paper forward test** (rule fixed 22 Dec 2026, not a tip)",
                help=__doc__.split("The rule")[0].strip().replace("\n", " "))
    fwd, ref = load(), load(REFERENCE)
    rows = []
    for cd in ("NIFTY", "BANKNIFTY"):
        c = call_of(cd, day, upto, cal)
        sf, sr = score(fwd, cd), score(ref, cd)
        rows.append(f"<tr><td style='padding:6px 8px;vertical-align:top'><b>{cd}</b></td>"
                    f"<td style='padding:6px 8px;vertical-align:top'>{_cell(c)}</td>"
                    f"<td style='padding:6px 8px;vertical-align:top'>{_score_txt(sf)}<br>"
                    f"<span style='font-size:.75rem;opacity:.85'>{verdict(sf)}</span></td>"
                    f"<td style='padding:6px 8px;vertical-align:top;opacity:.8'>{_score_txt(sr)}</td></tr>")
    th = "background:#0288d1;color:#fff;text-align:left;padding:6px 8px"
    st.markdown(
        "<div style='width:100%;overflow-x:auto'><table style='width:100%;min-width:760px;font-size:.84rem;"
        "border-collapse:collapse;table-layout:fixed'><colgroup><col style='width:11%'><col style='width:37%'>"
        "<col style='width:30%'><col style='width:22%'></colgroup>"
        f"<tr><th style='{th}'>Index</th><th style='{th}'>Call · {day:%a %d %b}</th>"
        f"<th style='{th}'>Forward record (from {FORWARD_FROM:%d %b})</th>"
        f"<th style='{th}'>Backtest, same rule (in-sample)</th></tr>" + "".join(rows) + "</table></div>",
        unsafe_allow_html=True)
    st.caption(
        f"Rule: at {RULE['call_at']} take the options 'Rest of today' stance if CONFIRMED LONG / SHORT "
        f"(FLAT = no trade); enter at that reading's index level, exit at {RULE['exit_at']} or at the first "
        f"reading {RULE['stop_bp']:.0f} bp against (stop). Net = minus a futures round trip "
        f"({COST_BP['NIFTY']} bp Nifty, {COST_BP['BANKNIFTY']} bp Bank Nifty). Judged after {JUDGE_AT} forward "
        "trades: average net > 0 → it held; ≤ 0 → drop it. The backtest found it on Jun–Dec 2026 only, "
        "with about 50 combinations tried — the forward record is the one that counts.")


# ── reference (run once): `python -m eqbtst.rod_call reference` ────────────────────────────
def build_reference(until: dt.date = FORWARD_FROM) -> pd.DataFrame:
    from . import index_fno as f
    from . import opt_outlook as oo
    oo._STATE["day"] = dt.date.today()
    oo._build()
    cal = oo.history().get("cal")
    p = _path(REFERENCE)
    if p.exists():
        p.unlink()
    for code in CODES:
        for d in f.logged_days(code):
            d = d if isinstance(d, dt.date) else pd.Timestamp(d).date()
            if d < until and d.weekday() < 5:
                record(code, d, call_of(code, d, cal=cal), REFERENCE)
    return load(REFERENCE)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["reference"]:
        x = build_reference()
        print(json.dumps({c: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in score(x, c).items()}
                          for c in CODES}, indent=1))
