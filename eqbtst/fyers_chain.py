"""
fyers_chain.py — Fyers' option chain as the Index F&O page's PRIMARY live feed (10 Dec 2026).

WHY. The user retired Tradebot as a Fyers consumer and moved the Intraday board to NSE, so the
login's whole 5,000/day Data budget is free for the four index chains. Fyers answers in well
under a second with the exchange's current numbers; NSE's chain refreshes about once a minute.

WHAT STAYS ON NSE (index_fno.py, unchanged):
  * index FUTURES — Fyers serves no intraday futures OI (checked on /quotes and on this chain);
  * the official 09:15 open (nse_open) and the 15:40 CORRECTED close (_save_close);
  * every poll outside 09:15-15:30, and every poll this module declines or fails — the writer
    then asks NSE in the same cycle, so a dead token or a Fyers outage costs one cycle, not the
    day. Rows carry "fs": "fyers" when Fyers served them; NSE rows carry no tag.

CONVERSION TO NSE'S UNITS (the log keeps one meaning whatever the source):
  * Fyers gives OI, change in OI and volume in SHARES; the log holds CONTRACTS. The lot is the
    greatest common divisor of the chain's previous-close OI (yesterday's official figures,
    always whole lots), cross-checked against today's OI: if more than 1% of today's OI is not
    whole lots (Fyers' pre-open rounding) the reading is refused.
  * 'change' is Fyers' ltpch (vs yesterday's close), as NSE's.
  * Totals: OI from Fyers' expiry-wide callOi / putOi, volume summed over the strikes fetched.
    Max pain: index_fno.chain_mp, the ATM ±MP_N listed strikes — this chain's window, and NSE's
    whole chain is cut to it, so a day mixing feeds has one max-pain definition.
    Volume totals are over the fetched strikes only (NSE's are whole-chain); nothing reads them.
  * Stamp: Fyers' chain carries none, so the row's time is the fetch time. A frozen feed (a
    holiday) is caught by the writer: Fyers rows are only logged once NSE's futures stamp is
    today's or the Fyers numbers have moved since the day's first reading.

BUDGET. Every call goes through live._fyers_get (counted in data/fyers_calls.json, paced under
5/s, the broker's daily-cap reply recognised). Declined — not sent — when: the feed is switched
off (EQBTST_FNO_FEED=nse), the token is dead, the broker's cap was hit today, this app has sent
config.FNO_FYERS_BUDGET calls today, or Fyers failed recently (back-off 60 s doubling to 10 min).
"""
from __future__ import annotations

import datetime as dt
import math
import os
import threading
import time
from functools import reduce

from . import config, live

OC_URL = "https://api-t1.fyers.in/data/options-chain-v3"
SYMBOL = {"NIFTY": "NSE:NIFTY50-INDEX", "BANKNIFTY": "NSE:NIFTYBANK-INDEX",
          "FINNIFTY": "NSE:FINNIFTY-INDEX", "MIDCPNIFTY": "NSE:MIDCPNIFTY-INDEX"}
STRIKECOUNT = 50          # listed strikes either side of ATM (Nifty ±2,500 pts, Midcap ±1,250)
MIN_TWO_SIDED = 17        # = index_fno.MIN_STRIKES
BAD_LOT_MAX = 0.25        # more OI values than this further than SNAP_SHARES off whole lots
                          # = wrong lot or garbage: the chain is refused
# Fyers ROUNDS some OI figures to the nearest 20 shares (10 Dec 2026, Nifty, vs NSE's file:
# 5,826,795 -> 5,826,800, 3,181,165 -> 3,181,160; prev_oi AND today's oi). That is at most 10
# shares off, under half of every index lot (30 / 60 / 65 / 120), so the nearest whole lot IS
# the exchange's figure: snapped exactly, not approximated.
SNAP_SHARES = 10
# A few figures are NOT whole lots at the exchange either: Nifty 29-Dec monthly 24000 / 25000 /
# 26000 (long-dated strikes still holding positions opened at the old 75 lot) — NSE's own chain
# serves 49,621.46 contracts there (x/13 fractions: 75/65 = 15/13). Fyers' shares are then
# 30-35 off a 65 lot, 2% of the chain. They go to the nearest whole lot (under half a contract
# from NSE's figure) rather than costing the whole chain.
MIN_LOT = 5
# from 09:16: before and AT the open Fyers still shows yesterday's cumulative volume (seen
# 10 Dec 09:12: 51M shares on one strike, oich 0) -- NSE serves the 09:15 minute
SESSION = (dt.time(9, 16), dt.time(15, 30))
BACKOFF = (60.0, 120.0, 300.0, 600.0)
FAST_EVERY = 30.0         # nearest expiry (and the expiry on screen) while Fyers serves
SLOW_FAST_EVERY = 60.0    # ... when the day's projected use would pass the budget


class FyersChainError(RuntimeError):
    """Fyers did not give a usable chain (the writer asks NSE instead). scope "all" = the
    broker itself (token, network, cap, error reply): every index backs off; scope "chain" =
    this one index-expiry's numbers were unusable: only it backs off."""
    def __init__(self, msg: str, scope: str = "all"):
        super().__init__(msg)
        self.scope = scope


_LOCK = threading.Lock()
_EXP: dict = {}           # code -> (day, {expiry date: epoch str})
_FAIL: dict = {"n": 0, "until": 0.0, "why": None}          # the broker as a whole
_KFAIL: dict = {}         # (code, expiry iso) -> {"n", "until", "why"}: one chain's numbers
_LAST: dict = {}          # code -> {"src": "fyers"|"nse", "at": iso, "why": str|None}


def _now() -> dt.datetime:
    return dt.datetime.now()


# ── when to ask ───────────────────────────────────────────────────────────────────────────
def why_not(now: dt.datetime | None = None) -> str | None:
    """Why Fyers will NOT be asked right now (None = it will). No network."""
    now = now or _now()
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return "under test"              # tests that want Fyers monkeypatch this function
    if config.FNO_FEED != "fyers":
        return "switched off (EQBTST_FNO_FEED)"
    if now.weekday() >= 5 or not (SESSION[0] <= now.time() <= SESSION[1]):
        return "outside 09:16-15:30 (NSE has the open and the corrected close)"
    tok = live.fyers_token_status()
    if not tok["usable"]:
        return "Fyers token not usable — run morning_token.bat"
    cap = live.data_quota_exhausted()
    if cap:
        return f"Fyers daily cap reached ({cap})"
    if live._calls_today() >= config.FNO_FYERS_BUDGET:
        return f"today's Fyers budget of {config.FNO_FYERS_BUDGET:,} calls is spent"
    with _LOCK:
        if time.time() < _FAIL["until"]:
            return f"backing off after: {_FAIL['why']}"
    return None


def fast_every(now: dt.datetime | None = None, n_fast: int = 4, n_slow: int = 5,
               slow_every: float = 180.0) -> float:
    """Seconds between nearest-expiry polls while Fyers serves: 30, or 60 when the calls left
    in the budget would not last to 15:30 at 30 (a late restart, a heavy morning)."""
    now = now or _now()
    end = dt.datetime.combine(now.date(), SESSION[1])
    mins = max(1.0, (end - now).total_seconds() / 60.0)
    left = config.FNO_FYERS_BUDGET - live._calls_today()
    need = mins * (n_fast * 60.0 / FAST_EVERY + n_slow * 60.0 / slow_every)
    return FAST_EVERY if left >= need else SLOW_FAST_EVERY


def _failed(why: str, key: tuple | None = None) -> None:
    with _LOCK:
        st = _FAIL if key is None else _KFAIL.setdefault(key, {"n": 0, "until": 0.0,
                                                               "why": None})
        st["n"] += 1
        st["until"] = time.time() + BACKOFF[min(st["n"], len(BACKOFF)) - 1]
        st["why"] = why


def _served(key: tuple | None = None) -> None:
    with _LOCK:
        _FAIL.update(n=0, until=0.0, why=None)
        if key is not None:
            _KFAIL.pop(key, None)


def blocked(code: str, expiry: dt.date) -> str | None:
    """This one chain is backing off after unusable numbers (others still use Fyers)."""
    with _LOCK:
        st = _KFAIL.get((code, expiry.isoformat()))
        if st and time.time() < st["until"]:
            return f"backing off after: {st['why']}"
    return None


def note(code: str, src: str, why: str | None = None) -> None:
    """Record which feed served the last chain read for `code` (the page shows it)."""
    with _LOCK:
        _LAST[code] = {"src": src, "at": _now().isoformat(timespec="seconds"), "why": why}


def status() -> dict:
    with _LOCK:
        return {"feed": config.FNO_FEED, "by_code": {k: dict(v) for k, v in _LAST.items()},
                "calls_today": live._calls_today(), "budget": config.FNO_FYERS_BUDGET}


# ── parsing ───────────────────────────────────────────────────────────────────────────────
def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _pos(v):
    x = _f(v)
    return x if x is not None and x > 0 else None


def expiry_map(data: dict) -> dict:
    """{expiry date: epoch string} from Fyers' expiryData (dates 'DD-MM-YYYY')."""
    out = {}
    for e in data.get("expiryData") or []:
        try:
            d = dt.datetime.strptime(str(e.get("date")), "%d-%m-%Y").date()
        except (TypeError, ValueError):
            continue
        if e.get("expiry") not in (None, ""):
            out[d] = str(e["expiry"])
    return out


LOT_DISTINCT = 20         # distinct values needed before the GCD alone is trusted


def lot_from(chain: list, known: int | None = None) -> int | None:
    """The lot in shares: greatest common divisor of the previous-close OI (the official
    close, always whole lots) and today's volume (whole lots by construction). A brand-new
    expiry has no previous OI, so today's OI stands in.

    A GCD can come out as a MULTIPLE of the lot when few distinct values happen to share a
    factor. Over LOT_DISTINCT+ distinct values (a real chain has ~200) that is not a real
    risk, so the GCD is the answer: it also follows an NSE lot revision by itself. Over fewer,
    the known lot is used whenever it divides the GCD. None below MIN_LOT."""
    def ints(key):
        return [int(round(v)) for v in (_f(c.get(key)) for c in chain) if v and v > 0]

    def judge(vals):
        if len(vals) < 5:
            return None
        g = reduce(math.gcd, vals)
        if g < MIN_LOT:
            return None
        if len(set(vals)) < LOT_DISTINCT and known and g % known == 0:
            return known
        return g
    # VOLUME FIRST. Fyers ROUNDS large OI figures, prev_oi included, at least before the
    # open (10 Dec 2026 09:12: 33 of 201 Nifty OI values off 65 — 5,826,800 — so the OI GCD
    # fell to 5). Traded volume is whole lots by construction (0 of 162 off). OI is only the
    # fallback for a chain with too little volume; the whole-lot check in parse() then
    # refuses a rounded-OI reading outright.
    return judge(ints("volume")) or judge(ints("prev_oi") or ints("oi"))


def parse(j: dict, code: str, expiry: dt.date, fetched: dt.datetime) -> dict:
    """One Fyers options-chain-v3 reply -> the dict index_fno.parse_chain returns (CONTRACTS,
    NSE field order: ltp, chg, oi, doi, vol, iv, bid, ask). Raises FyersChainError."""
    from . import index_fno as f                        # lazy: index_fno imports this module
    if not isinstance(j, dict) or j.get("s") != "ok":
        raise FyersChainError(str((j or {}).get("message") or j)[:200] if isinstance(j, dict)
                              else f"unexpected reply {str(j)[:120]}")
    data = j.get("data") or {}
    chain = data.get("optionsChain") or []
    under = [c for c in chain if _f(c.get("strike_price")) in (None, -1.0)
             or not c.get("option_type")]
    opts = [c for c in chain if c.get("option_type") in ("CE", "PE")
            and (_f(c.get("strike_price")) or 0) > 0]
    spot = _pos(under[0].get("ltp")) if under else None
    if not opts or not spot:
        raise FyersChainError(f"{code}: {len(opts)} contracts, spot {spot}", "chain")
    lot = lot_from(opts, known=f.LOT_FALLBACK.get(code))
    if not lot:
        raise FyersChainError(f"{code}: lot not provable from the chain", "chain")
    if lot <= 2 * SNAP_SHARES:
        raise FyersChainError(f"{code}: lot {lot} too small to undo Fyers' rounding", "chain")

    def off(v):
        r = v % lot
        return min(r, lot - r)
    oi_now = [v for v in (_f(c.get("oi")) for c in opts) if v and v > 0]
    bad = sum(1 for v in oi_now if off(v) > SNAP_SHARES) / max(1, len(oi_now))
    if bad > BAD_LOT_MAX:
        raise FyersChainError(f"{code}: {bad:.0%} of OI more than {SNAP_SHARES} shares off "
                              f"whole lots of {lot}", "chain")

    def snap(v):                                  # shares -> contracts (nearest whole lot)
        return None if v is None else float(round(v / lot))
    ce, pe = {}, {}
    for c in opts:
        K = float(_f(c["strike_price"]))
        oi = snap(_f(c.get("oi")))
        if oi is None:
            continue
        prev = snap(_f(c.get("prev_oi")))
        # change = today - yesterday, both snapped (Fyers' own oich carries both roundings)
        doi = oi - prev if prev is not None else snap(_f(c.get("oich")))
        vol = _f(c.get("volume"))
        row = (_pos(c.get("ltp")), _f(c.get("ltpch")), oi, doi,
               None if vol is None else vol / lot,
               _pos(c.get("iv")), _pos(c.get("bid")), _pos(c.get("ask")))
        (ce if c["option_type"] == "CE" else pe)[K] = row
    both = sorted(set(ce) & set(pe))
    if len(both) < MIN_TWO_SIDED:
        raise FyersChainError(f"{code}: {len(both)} two-sided strikes", "chain")
    c_oi, p_oi = _f(data.get("callOi")), _f(data.get("putOi"))
    tot = [float(round(c_oi / lot)) if c_oi else sum(v[2] or 0 for v in ce.values()),
           sum(v[4] or 0 for v in ce.values()),
           float(round(p_oi / lot)) if p_oi else sum(v[2] or 0 for v in pe.values()),
           sum(v[4] or 0 for v in pe.values())]
    return dict(ts=fetched.replace(microsecond=0), spot=spot, expiry=expiry, ce=ce, pe=pe,
                strikes=both, tot=tot,
                mp=f.chain_mp(ce, pe, spot),
                fetched=fetched, src="fyers", lot=lot)


# ── fetch ─────────────────────────────────────────────────────────────────────────────────
def _get(code: str, epoch: str) -> dict:
    try:
        return live._fyers_get(OC_URL, {"symbol": SYMBOL[code], "strikecount": STRIKECOUNT,
                                        "timestamp": epoch}, 10, "chain")
    except live.FyersCapped as exc:
        raise FyersChainError(f"capped: {exc}") from exc
    except Exception as exc:                                    # noqa: BLE001
        raise FyersChainError(f"{type(exc).__name__}: {exc}") from exc


def fetch(code: str, expiry: dt.date) -> dict:
    """One expiry's chain from Fyers, parsed. Raises FyersChainError (after recording the
    failure for the back-off) when it cannot; the caller then asks NSE."""
    if code not in SYMBOL:
        raise FyersChainError(f"no Fyers symbol for {code}", "chain")
    key = (code, expiry.isoformat())
    try:
        today = _now().date()
        with _LOCK:
            hit = _EXP.get(code)
        emap = hit[1] if hit and hit[0] == today else None
        if emap is None or expiry not in emap:
            # the nearest chain comes with Fyers' expiry list; it is the answer when the
            # nearest is what was asked for
            j = _get(code, "")
            data = (j or {}).get("data") or {} if isinstance(j, dict) else {}
            emap = expiry_map(data)
            if (j or {}).get("s") == "ok" and emap:
                with _LOCK:
                    _EXP[code] = (today, emap)
            if emap and min(emap) == expiry:
                out = parse(j, code, expiry, _now())
                _served(key)
                return out
            if (j or {}).get("s") != "ok":
                raise FyersChainError(str((j or {}).get("message") or "no chain")[:200])
            if expiry not in emap:
                # not listed at Fyers: not a Fyers failure, so no back-off
                raise FyersChainError(f"{code} {expiry} not in Fyers' expiry list", "none")
        j = _get(code, emap[expiry])
        out = parse(j, code, expiry, _now())
        _served(key)
        return out
    except FyersChainError as exc:
        if exc.scope == "all":
            _failed(str(exc)[:160])
        elif exc.scope == "chain":
            _failed(str(exc)[:160], key)
        raise


def usage(now: dt.datetime | None = None) -> dict:
    """Today's Fyers Data-API use for the page's meter. No network.

    `used` is this app's own count (data/fyers_calls.json, every process on this PC). Since
    10 Dec 2026 nothing else spends the login's budget (Tradebot has no token, the Intraday
    board is on NSE), so it IS the account's use — unless the broker says otherwise (capped)."""
    now = now or _now()
    b = live.budget_status()
    used, cap = int(b["ours"]), int(b["cap"])
    budget = int(config.FNO_FYERS_BUDGET)
    end = dt.datetime.combine(now.date(), SESSION[1])
    mins = max(0.0, (end - now).total_seconds() / 60.0) if now.weekday() < 5 else 0.0
    if now.time() < SESSION[0]:
        mins = (end - dt.datetime.combine(now.date(), SESSION[0])).total_seconds() / 60.0
    fast = fast_every(now) if mins else FAST_EVERY
    rate = 4 * 60.0 / fast + 5 * 60.0 / 180.0             # calls a minute while Fyers serves
    tok = live.fyers_token_status()
    return {"used": used, "cap": cap, "left": 0 if b["capped"] else max(0, cap - used),
            "budget": budget, "budget_left": max(0, budget - used),
            "capped": b["capped"], "cap_at": b.get("cap_at"), "by_kind": b["by_kind"],
            "projected": int(used + mins * rate), "every": fast,
            "token": tok["describe"], "token_ok": tok["usable"], "why_not": why_not(now)}
