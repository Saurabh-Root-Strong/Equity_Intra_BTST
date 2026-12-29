"""One-click paper trades on the Index F&O horizon table (user, 29 Dec 2026: 'when I see SHORT or LONG in 3-4 rows, I
immediately click a button: future buy / sell, or the 3 nearest options').

NO REAL ORDER IS EVER SENT: this module only reads prices and appends lines to its own file.

  * price: asked from Fyers' option chain at the click (index, near-month futures and every option's bid / ask in one
    call); if Fyers does not answer, the page's own last reading, at most MAX_AGE_S old; else no trade;
  * buys pay the ask, sells get the bid. The futures quote has no bid / ask, so HALF_SPREAD_BP is charged each way;
  * an intraday book: a trade still open at SQUARE closes itself there, at that day's logged price. Worked out
    whenever the page is next opened, so a closed browser changes nothing;
  * each trade keeps the stance of the first three rows at the click: later that shows whether 'three rows agree'
    helped. On past sessions it did not (28 Dec 2026).

File: data/index_fno/paper_desk.jsonl, one 'open' and at most one 'close' line per trade (the first close wins).
"""
from __future__ import annotations

import datetime as dt
import json
import statistics
import threading

import pandas as pd

from . import index_fno as f

FILE = "paper_desk.jsonl"
OPEN_AT, LAST_ENTRY, SQUARE = dt.time(9, 15), dt.time(15, 20), dt.time(15, 25)
SETTLE_AFTER = dt.time(15, 27)               # readings stamped up to 15:25 are in the log by then
MAX_AGE_S = 120
DOUBLE_S = 5.0                               # the same click twice within this = a double click (an order takes ~2.5 s: 29 Dec 2026, two sells 2.6 s apart)
N_STRIKES, STEP = 3, 100                     # strikes in hundreds only (user, 29 Dec 2026)
GAP_N = 5
MAX_LOTS = 50
HALF_SPREAD_BP = {"NIFTY": 0.5, "BANKNIFTY": 0.5, "FINNIFTY": 3.0, "MIDCPNIFTY": 1.5}
# Charges. STT (Securities Transaction Tax) from 1 Apr 2026: futures 0.05%, option premium 0.15%, on the sell side.
# Exchange charge and stamp duty are the usual published rates; ₹20 per order brokerage.
BROKERAGE, GST, SEBI = 20.0, 0.18, 1e-6
RATE = {"FUT": {"stt": 0.0005, "exch": 0.0000183, "stamp": 0.00002},
        "OPT": {"stt": 0.0015, "exch": 0.0003553, "stamp": 0.00003}}
_LOCK = threading.Lock()


# ── the file ────────────────────────────────────────────────────────────────────────────────
def _file():
    return f.DATA_DIR / FILE


def _append(ev: dict) -> None:
    p = _file()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as h:
        h.write(json.dumps(ev, ensure_ascii=False) + "\n")


def trades() -> list:
    """Every trade, oldest first, its close (if any) folded in. A line that cannot be read is skipped."""
    out: dict = {}
    try:
        lines = _file().read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for ln in lines:
        try:
            ev = json.loads(ln)
            if ev["ev"] == "open":
                out.setdefault(ev["id"], {**ev, "x": None})
            elif ev["ev"] == "close" and ev["id"] in out and out[ev["id"]]["x"] is None:
                out[ev["id"]]["x"] = ev
        except (ValueError, KeyError, TypeError):
            continue
    return list(out.values())


# ── prices ──────────────────────────────────────────────────────────────────────────────────
def _num(x):
    return float(x) if isinstance(x, (int, float)) and x == x and x > 0 else None


def _sides(k) -> dict:
    """{'CE': (ltp, bid, ask), 'PE': …} of one logged strike row."""
    k = list(k) + [None] * (17 - len(k))
    return {"CE": (_num(k[1]), _num(k[7]), _num(k[8])), "PE": (_num(k[9]), _num(k[15]), _num(k[16]))}


def fut_px(code: str, day: dt.date, exp: str, at: dt.datetime, u=None):
    """(price, stamp) of a futures month from the log at or before `at`. With `u` (the index now): u + the middle of the
    last GAP_N gaps between future and index. NSE's futures come late and off the index's own second, so one reading alone
    is out by 4 points on Nifty and 14 on Bank Nifty; the middle of five by 2 and 6 (8 sessions to 29 Dec 2026)."""
    gaps, first = [], None
    for r in reversed(f.fut_log(code, day)):
        if str(r.get("t", "")) > at.isoformat():
            continue
        px, s = _num((r.get("F", {}).get(exp) or [None])[0]), _num(r.get("s"))
        if px and first is None:
            first = (px, dt.datetime.fromisoformat(r["t"]))
        if px and s:
            gaps.append(px - s)
        if first and (not u or len(gaps) >= GAP_N):
            break
    if first and u and gaps:
        return u + statistics.median(gaps), first[1]
    return first or (None, None)


def logged(code: str, day: dt.date, exp: str, at: dt.datetime) -> dict | None:
    """The options log's last reading at or before `at`: {t, u, k: {strike: sides}}."""
    for r in reversed(f._rows(f._path("chain", code, day))):
        if r.get("e") == exp and str(r.get("t", "")) <= at.isoformat():
            return {"t": dt.datetime.fromisoformat(r["t"]), "u": _num(r.get("u")),
                    "k": {float(k[0]): _sides(k) for k in r.get("k") or []}}
    return None


def ask_fyers(code: str, exp: str) -> dict | None:
    """The same shape, asked now, plus the near-month future {fp, fp_prev}. None = not asked or no usable answer."""
    from . import fyers_chain as fc
    try:
        e = dt.date.fromisoformat(exp)
        if fc.why_not():
            return None
        hit = fc._EXP.get(code)
        epoch = hit[1].get(e) if hit and hit[0] == f._now().date() else None
        j = fc._get(code, epoch or "")
        data = j.get("data") or {}
        if not epoch:                                        # Fyers answered with its nearest expiry and the list of all
            exps = fc.expiry_map(data)
            if exps and min(exps) != e:                      # expiry day: the table already reads the next one
                j = fc._get(code, exps[e])
                data = j.get("data") or {}
        if j.get("s") != "ok":
            return None
        out = {"t": f._now().replace(microsecond=0), "u": None, "k": {}, "fp": None, "fp_prev": None}
        for c in data.get("optionsChain") or []:
            side = c.get("option_type")
            if side in ("CE", "PE"):
                out["k"].setdefault(float(c["strike_price"]), {})[side] = tuple(fc._pos(c.get(x)) for x in ("ltp", "bid", "ask"))
            elif not side:
                out["u"], out["fp"] = fc._pos(c.get("ltp")), fc._pos(c.get("fp"))
                if out["fp"] and fc._f(c.get("fpch")) is not None:
                    out["fp_prev"] = out["fp"] - fc._f(c["fpch"])
        return out if out["u"] and out["k"] else None
    except Exception:                                        # noqa: BLE001 - the log answers instead
        return None


def deal(q: tuple, side: str) -> float | None:
    """What an order gets from (ltp, bid, ask): BUY pays the ask, SELL gets the bid."""
    return q[2] if side == "BUY" else q[1]


def fut_deal(code: str, px: float, side: str) -> float:
    return round(px * (1 + (1 if side == "BUY" else -1) * HALF_SPREAD_BP[code] / 1e4), 2)


def fill(code: str, inst: dict, side: str, now: dt.datetime) -> dict:
    """{px, u, t, src} for a market order now, or {why}."""
    q = ask_fyers(code, inst["chain"])
    src = "live"
    if q is None:
        q, src = logged(code, now.date(), inst["chain"], now), "last reading"
        if q is None or (now - q["t"]).total_seconds() > MAX_AGE_S:
            return {"why": "no price in the last 2 minutes"}
    if inst["kind"] == "FUT":
        px, prev = q.get("fp"), None
        if px:                                               # is Fyers' future the month asked for? same previous close
            for r in reversed(f.fut_log(code, now.date())):
                prev = _num((r.get("F", {}).get(inst["exp"]) or [None, None])[1])
                if prev:
                    break
            if not prev or not q.get("fp_prev") or abs(prev - q["fp_prev"]) > 0.1:
                px = None
        if not px:
            px, at = fut_px(code, now.date(), inst["exp"], now, q["u"])
            if not px or (now - at).total_seconds() > 3 * MAX_AGE_S:
                return {"why": "no recent futures price"}
        px = fut_deal(code, px, side)
    else:
        px = deal(q["k"].get(float(inst["k"]), {}).get(inst["kind"], (None,) * 3), side)
        if px is None:
            return {"why": "nobody is " + ("selling" if side == "BUY" else "buying") + " this option right now"}
    return {"px": px, "u": q["u"], "t": now.isoformat(timespec="seconds"), "src": src}


# ── orders ──────────────────────────────────────────────────────────────────────────────────
def shut_why(now: dt.datetime) -> str | None:
    if now.weekday() >= 5 or now.time() < OPEN_AT:
        return "the market is closed"
    if now.time() >= LAST_ENTRY:
        return "no new paper trades after 15:20 (open ones close at 15:25)"
    return None


def name(inst: dict) -> str:
    e = dt.date.fromisoformat(inst["exp"])
    return f"{e:%b} future" if inst["kind"] == "FUT" else f"{inst['k']:,.0f} {'Call' if inst['kind'] == 'CE' else 'Put'}"


def full(inst: dict) -> str:
    """With the expiry: the same strike of two expiries is two different trades."""
    return name(inst) if inst["kind"] == "FUT" else f"{dt.date.fromisoformat(inst['exp']):%d %b} {name(inst)}"


def place(code: str, day: dt.date, inst: dict, side: str, lots: int, lot: int, rows: list) -> str:
    """Opens a paper trade; the sentence for the page. `rows` = [[row, futures stance, options stance], …]."""
    now = f._now()
    why = shut_why(now) or (None if day == now.date() else "this page shows another day")
    if why:
        return f"Not placed: {why}."
    x = fill(code, inst, side, now)
    if "why" in x:
        return f"Not placed: {x['why']}."
    lots = max(1, min(MAX_LOTS, int(lots)))
    with _LOCK:
        for t in reversed(trades()):
            if (t["code"], t["inst"], t["side"]) == (code, inst, side) and abs((now - dt.datetime.fromisoformat(t["at"])).total_seconds()) <= DOUBLE_S:
                return "Same button twice within 5 seconds: counted once. For more, raise Lots."
        _append({"ev": "open", "id": f"{code}-{now:%Y%m%d-%H%M%S-%f}-{side}", "at": now.isoformat(), "code": code, "inst": inst, "side": side,
                 "lots": lots, "qty": lots * lot, "rows": rows, **x})
    return f"{'Bought' if side == 'BUY' else 'Sold'} {name(inst)} × {lots} lot{'s' if lots > 1 else ''} at {x['px']:,.2f}" + (
        "" if x["src"] == "live" else " (the page's last reading: Fyers did not answer)") + "."


def close(tid: str) -> str:
    t = next((t for t in trades() if t["id"] == tid), None)
    if t is None or t["x"]:
        return "Already closed."
    now = f._now()
    if t["t"][:10] != now.date().isoformat() or now.time() >= SQUARE:
        settle(now)
        return "This trade closes at its 15:25 price."
    x = fill(t["code"], t["inst"], "SELL" if t["side"] == "BUY" else "BUY", now)
    if "why" in x:
        v = value(t, now)                                    # an option nobody bids for is worth nothing: let it go at 0
        if not (t["side"] == "BUY" and t["inst"]["kind"] != "FUT" and "nobody" in x["why"] and v):
            return f"Not closed: {x['why']}. Try again."
        x = {"px": 0.0, "u": v["u"], "t": now.isoformat(timespec="seconds"), "src": "no bid"}
    with _LOCK:
        if any(a["id"] == tid and a["x"] for a in trades()):
            return "Already closed."
        _append({"ev": "close", "id": tid, "why": "you", **x})
    return f"Closed {name(t['inst'])} at {x['px']:,.2f}: {rupees(net(t, x['px']))} after charges."


def value(t: dict, at: dt.datetime) -> dict | None:
    """What closing the trade would get, from the logs at or before `at`: {px, u, t}. None = no reading since the entry."""
    code, inst, day = t["code"], t["inst"], dt.date.fromisoformat(t["t"][:10])
    q = logged(code, day, inst["chain"], at)
    out = "SELL" if t["side"] == "BUY" else "BUY"
    if q is None:
        return None
    if inst["kind"] == "FUT":
        px, _ = fut_px(code, day, inst["exp"], at, q["u"])
        px = fut_deal(code, px, out) if px else None
    else:
        s = q["k"].get(float(inst["k"]), {}).get(inst["kind"])
        if s is None:
            return None
        px = deal(s, out)
        if px is None:
            px = 0.0 if out == "SELL" else s[0]
    return None if px is None else {"px": px, "u": q["u"], "t": q["t"]}


def settle(now: dt.datetime) -> None:
    """Closes what 15:25 should have closed, at that day's last logged price up to 15:25."""
    for t in trades():
        day = dt.date.fromisoformat(t["t"][:10])
        if t["x"] or (day == now.date() and now.time() < SETTLE_AFTER) or day > now.date():
            continue
        end = dt.datetime.combine(day, SQUARE)
        v = value(t, end + dt.timedelta(seconds=59))
        if v is None:                                        # that day's log is gone or empty: no result, never a guess
            ev = {"px": None, "u": None, "t": end.isoformat(), "src": "no price"}
        else:
            late = v["t"] < end - dt.timedelta(minutes=10)
            ev = {"px": v["px"], "u": v["u"], "t": (v["t"] if late else end).isoformat(), "src": "log stopped early" if late else "log"}
        with _LOCK:
            if not any(a["id"] == t["id"] and a["x"] for a in trades()):
                _append({"ev": "close", "id": t["id"], "why": "15:25", **ev})


# ── money ───────────────────────────────────────────────────────────────────────────────────
def charges(kind: str, buy: float, sell: float, qty: int) -> float:
    r, b, s = RATE["FUT" if kind == "FUT" else "OPT"], buy * qty, sell * qty
    exch, sebi = r["exch"] * (b + s), SEBI * (b + s)
    return 2 * BROKERAGE + exch + sebi + GST * (2 * BROKERAGE + exch + sebi) + r["stt"] * s + r["stamp"] * b


def split(t: dict, px: float) -> str:
    """'+0.1 pts = +₹8 − ₹974 charges = −₹966' (user, 29 Dec 2026: 'why −966, even its on same price')."""
    pts = (px - t["px"]) * (1 if t["side"] == "BUY" else -1)
    gross = pts * t["qty"]
    return f"{pts:+,.1f} pts = {rupees(gross)} − ₹{gross - net(t, px):,.0f} charges = {tint(net(t, px))}"


def net(t: dict, px: float) -> float:
    """Rupees after charges if the trade closes at px."""
    buy, sell = (t["px"], px) if t["side"] == "BUY" else (px, t["px"])
    return (sell - buy) * t["qty"] - charges(t["inst"]["kind"], buy, sell, t["qty"])


def rupees(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}₹{abs(v):,.0f}"


def tint(v: float) -> str:
    return f":{'green' if v >= 0 else 'red'}[**{rupees(v)}**]"


# ── the page ────────────────────────────────────────────────────────────────────────────────
HELP = ("**Practice only: no real order is sent.** Buy pays the seller's price (ask), Sell gets the buyer's price (bid), asked live at the click. "
        "Profit and loss is after brokerage, taxes and charges (about).\n\n"
        "Trades still open at **15:25** close by themselves. No new trades after 15:20.\n\n"
        "Selling an option can lose far more than the price received, and needs a large margin in real trading.\n\n"
        "Each trade remembers what the first three rows said. On past sessions, rows agreeing with each other did not "
        "make the next move more likely; this record will show how it goes for you.")


def nearest(chain_row: dict) -> list:
    """[(strike, sides)] — the strikes in hundreds nearest to the index, low to high."""
    u = _num(chain_row.get("u"))
    if not u:
        return []
    ks = [k for k in chain_row.get("k") or [] if k[0] % STEP == 0]
    ks = sorted(ks, key=lambda k: abs(k[0] - u))[:N_STRIKES]
    return [(float(k[0]), _sides(k)) for k in sorted(ks, key=lambda k: k[0])]


def snap(rows: list) -> list:
    return [[g.name, a.get("stance"), b.get("stance")] for g, a, b in rows[:3]]


def said(rows: list) -> str:
    """'Fut S S S · Opt L – S': the first three rows at the click."""
    def one(i):
        return " ".join({"LONG": "L", "SHORT": "S", "FLAT": "F"}.get(r[i], "–") for r in rows)
    return f"Fut {one(1)} · Opt {one(2)}" if rows else "—"


def book(all_: list) -> pd.DataFrame:
    """The closed trades, newest first."""
    out = []
    for t in reversed(all_):
        if not t["x"]:
            continue
        x = t["x"]
        got = x["px"] is not None
        out.append({"Day": f"{dt.date.fromisoformat(t['t'][:10]):%d %b}", "Index": f.DISPLAY.get(t["code"], t["code"]),
                    "Trade": f"{'Buy' if t['side'] == 'BUY' else 'Sell'} {full(t['inst'])} × {t['lots']}",
                    "In": f"{t['t'][11:16]} · {t['px']:,.2f}", "Out": f"{x['t'][11:16]} · {x['px']:,.2f}" if got else "no price",
                    "Index points": round(x["u"] - t["u"], 1) if got and x.get("u") and t.get("u") else None,
                    "Net ₹": round(net(t, x["px"])) if got else None, "First 3 rows said": said(t.get("rows") or [])})
    return pd.DataFrame(out)


CSS = ("<style>.st-key-paper_desk{gap:.35rem}.st-key-paper_desk [data-testid=stVerticalBlock]{gap:.35rem}"
       ".st-key-paper_desk p,.st-key-paper_desk input{font-size:13px!important}"
       ".st-key-paper_desk [data-testid=stHorizontalBlock]{gap:.5rem}"
       ".st-key-paper_desk [data-testid=stButton] button{min-height:0;padding:1px 9px;line-height:1.4}"
       ".st-key-paper_desk [data-testid=stNumberInput] input{padding:2px 8px}"
       ".st-key-paper_desk [data-testid=stNumberInputContainer]{height:28px;max-width:130px}"
       ".st-key-paper_desk [data-testid=stAlertContainer]{padding:5px 10px}</style>")


def render(st, code: str, day: dt.date, chain_row: dict | None, fut_rows: list | None, rows: list, upto: str | None = None) -> None:
    """The desk in its own small-print box (user, 29 Dec 2026: 'so bigger text, make it small')."""
    with st.container(key="paper_desk"):
        st.markdown(CSS, unsafe_allow_html=True)
        _desk(st, code, day, chain_row, fut_rows, rows, upto)


def _desk(st, code: str, day: dt.date, chain_row: dict | None, fut_rows: list | None, rows: list, upto: str | None = None) -> None:
    """The order buttons, the open trades with a Close button each, and the record. chain_row = the table's own last options reading."""
    now = f._now()
    settle(now)
    msg = "pd_msg"

    def click(fn, *a):
        st.session_state[msg] = fn(*a)

    def order(inst, side, lot):
        click(place, code, day, inst, side, st.session_state.get(f"pd_lots_{code}") or 1, lot, snap(rows))
    why = ("move the ⏱ timer back to latest to trade" if upto else shut_why(now) or
           (None if day == now.date() else "no reading from today yet") or
           (None if chain_row and (now - dt.datetime.fromisoformat(chain_row["t"])).total_seconds() <= 300 else "waiting for a fresh price"))
    if why:
        st.caption(f"📝 Paper trade: {why}.")
    else:
        lot = f.LOT_FALLBACK[code]
        exp = str(chain_row["e"])[:10]
        st.markdown(f"**📝 Paper trade** · options of {dt.date.fromisoformat(exp):%d %b}" + (" (expires today)" if exp == day.isoformat() else ""), help=HELP)

        def pair(where, inst, px):
            box = where.container(horizontal=True, gap="small", vertical_alignment="center")
            box.markdown(f"**{name(inst)}** {px:,.2f}" if px else f"**{name(inst)}** —", width="content")
            for side, color in (("BUY", "green"), ("SELL", "red")):
                box.button(f":{color}[{side.title()}]", key=f"pd_{code}_{inst['kind']}_{inst['exp']}_{inst['k']}_{side}", on_click=order, args=(inst, side, lot))
        cols = st.columns(1 + N_STRIKES)
        last = next((r for r in reversed(fut_rows or []) if r.get("F")), None)
        exps = sorted(e for e, v in (last or {}).get("F", {}).items() if e >= day.isoformat() and v and _num(v[0]))
        if exps:
            px, _ = fut_px(code, day, exps[0], now, _num(chain_row.get("u")))
            pair(cols[0], {"kind": "FUT", "exp": exps[0], "k": None, "chain": exp}, px)
        cols[0].number_input(f"Lots (1 lot = {lot})", 1, MAX_LOTS, 1, key=f"pd_lots_{code}")
        for c, (k, s) in zip(cols[1:], nearest(chain_row)):
            for kind in ("CE", "PE"):
                pair(c, {"kind": kind, "exp": exp, "k": k, "chain": exp}, s[kind][0])
    said_ = st.session_state.pop(msg, None)
    if said_:
        (st.warning if said_.startswith("Not ") else st.success)(said_)

    all_ = trades()
    running = [t for t in all_ if not t["x"]]
    for t in running if not upto else []:
        v = value(t, now)
        a, b = st.columns([6, 1], vertical_alignment="center")
        a.markdown(f"{':green[**BOUGHT**]' if t['side'] == 'BUY' else ':red[**SOLD**]'} {f.DISPLAY.get(t['code'], t['code'])} **{full(t['inst'])}** × {t['lots']} · "
                   f"{t['t'][11:16]} at {t['px']:,.2f}" + (f" → {v['px']:,.2f} · {split(t, v['px'])}" if v else " · no price yet"))
        b.button("Close", key=f"pd_x_{t['id']}", on_click=click, args=(close, t["id"]))
    done = [t for t in all_ if t["x"] and t["x"]["px"] is not None]
    if not any(t["x"] for t in all_):
        return
    pl = [net(t, t["x"]["px"]) for t in done]
    today = [p for p, t in zip(pl, done) if t["t"][:10] == now.date().isoformat()]
    st.markdown((f"Closed today: {len(today)} · {tint(sum(today))} · " if today else "")
                + f"all {len(pl)} closed: {sum(p > 0 for p in pl)} made money · {tint(sum(pl))}")
    if st.toggle("Show closed paper trades", key="pd_book"):
        st.dataframe(book(all_), hide_index=True, width="stretch")
