"""
index_fno.py — Index F&O Management: the index option chain strike by strike, live.

Index Management (index_mgmt.py) answers "which weight bucket is moving the index". This lane
answers the options-desk question for the INDEX itself: on the 17 strikes around the money
(the ATM (At The Money) strike and 8 either side), what are calls and puts doing — open
interest, volume, implied volatility, premium — and how did that build through the session.

SOURCE: NSE'S OWN WEBSITE FEED, ZERO FYERS CALLS (same reason as index_mgmt)
    Probed live 6 Nov 2026, 15:37 (after the close):
      /api/option-chain-contract-info?symbol=NIFTY      expiry list (18 for Nifty) + strikes
      /api/option-chain-v3?type=Indices&symbol=NIFTY&expiry=09-Nov-2026
                                                       one expiry, EVERY listed strike (147 for
                                                       Nifty), both sides: lastPrice, change,
                                                       openInterest, changeinOpenInterest,
                                                       totalTradedVolume, impliedVolatility,
                                                       best bid / ask, + whole-chain totals
      …GetQuoteApi?functionName=getSymbolDerivativesData&symbol=NIFTY   index futures
    The old /api/option-chain-indices answers HTTP 404 — it is gone.

UNITS — CHECKED AGAINST THE BHAVCOPY, NOT ASSUMED
    openInterest and changeinOpenInterest are CONTRACTS. NIFTY 25000 CE 09-Nov-2026:
    live OI 176,995, change -7,011 -> yesterday 184,006 contracts x 65 = 11,960,390 shares =
    the 5 Nov bhavcopy exactly; the put at the same strike matched exactly too, and
    lastPrice - change = the bhavcopy close (35.90). Unlike the stock feed (which lists only
    contracts traded today) the index chain lists every strike, so  OI - change  is a
    complete yesterday. The lot is PROVEN per expiry from that ratio (_lot) and only falls
    back to a stated constant when no bhavcopy row exists (a brand-new expiry).

WHAT IS LOGGED
    data/index_fno/chain_{CODE}_{YYYYMMDD}.jsonl — one row per NSE refresh per expiry, the
    ATM strike and KEEP strikes either side (41 strikes), 8 numbers per side. The page shows
    8 either side; the extra 12 exist so a strike that comes INTO the window when the index
    moves already has its history from the open. fut_{CODE}_{YYYYMMDD}.jsonl — index futures.
    Logged only 09:15-15:30 and only when NSE's own timestamp moved (no duplicate rows).

WHAT THIS PAGE DOES NOT CLAIM — READ BEFORE ACTING ON A WORD
    1. No forecast. Tradebot's backtests on index option OI are null or negative: walls
       FOLLOW price, max pain does not pin (49% vs 50%), an OI surge precedes SMALLER moves,
       CE/PE crossovers are mildly contrarian at best. This is a map of positioning.
    2. "Long build / writing / short covering / long unwind" from PREMIUM change is what most
       sites print. On the stock archive that read was a price echo (same sign as the stock
       99% of the time) — a call's premium rises on any up-move whoever traded. The IV read
       (OI change vs NSE's own IV change since the first reading) is offered beside it; a
       rally lowers index IV across the chain (spot-vol), so on a strong up-day it leans
       "writers". Neither has been validated on index options.
    3. Live index-FUTURES open interest is not yet checked against the evening bhavcopy (the
       live STOCK-futures figure was found inflated). Option OI matched the bhavcopy exactly.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import random
import re
import sys
import threading
import time
import warnings
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from . import fyers_chain as fc
from . import fyers_login as flog
from . import index_mgmt as im

CODES = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
DISPLAY = im.DISPLAY
BAND = 8                 # strikes shown either side of ATM -> 17 strikes
KEEP = 20                # strikes LOGGED either side, so a strike entering the window has history
FIELDS = ("ltp", "chg", "oi", "doi", "vol", "iv", "bid", "ask")
NF = len(FIELDS)

CHAIN_EVERY = 60.0       # nearest expiry, and whatever expiry is on screen (NSE refreshes ~60 s)
OTHER_EVERY = 180.0      # the other captured expiries
FUT_EVERY = 60.0         # same beat as the nearest chain, so a block's last futures reading
                         # and last chain reading coincide; NSE refreshes the derivatives
                         # payload at least every ~80 s (Index Management, 13 Oct 2026), and
                         # at 120 s only 2-4 reads a day repeated the previous values. Cost:
                         # +2 requests/min over 4 indices (13 Nov 2026)
EXPIRIES_EVERY = 3600.0
IDLE_EVERY = 900.0       # outside market hours, only for an index someone is looking at
VIEW_TTL = 600.0
STALE_AFTER = 240.0
HEAL_AFTER = 300.0
MIN_STRIKES = 2 * BAND + 1
# STRIKE GAP. NSE lists Nifty / Fin Nifty every 50 points and Midcap Select every 25 near the
# money, but positions sit on the round hundreds. Measured on 130 sessions (May-Nov 2026,
# nearest expiry, strikes within 4% of the future, bhavcopy): 100-point strikes held 70% of
# Nifty OI on half the strikes (median OI per strike 3.71M vs 1.23M on the 50s in between),
# 81% on Fin Nifty (5,745 vs 1,380), 80% on Midcap (226k vs 16k — the 50s hold 90%). Bank
# Nifty is listed every 100 already. So the page shows a 100-point grid by default; the
# listed grid is one click away.
GRID_DEFAULT = {"NIFTY": 100, "BANKNIFTY": 100, "FINNIFTY": 100, "MIDCPNIFTY": 100}
LOG_GRID, LOG_GRID_N = 100, 20   # also log every 100-pt strike within 20 steps of ATM
# Used ONLY when no bhavcopy row can prove the lot (a brand-new expiry with no other expiry
# proven today); the page then says "assumed". Nov 2026 values.
LOT_FALLBACK = {"NIFTY": 65, "BANKNIFTY": 30, "FINNIFTY": 60, "MIDCPNIFTY": 120}
CAPTURE_END = dt.time(15, 50)   # the writer keeps polling past 15:30 to catch NSE's corrected close
CLOSE_FROM = dt.time(15, 35)    # a chain stamped after this is kept as the day's CLOSE snapshot
HOLIDAY_EVERY = 300.0           # NSE still serving an older day's chain after 09:20 = shut today
IV_BAND = 0.5            # vol points: an IV move smaller than this is "unclear"
OI_FLOOR = 0.02          # share of the strike's OI: a smaller change since first reading = "little change"

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "index_fno"
_CHAIN = "/api/option-chain-v3?type=Indices&symbol={sym}&expiry={exp}"
_INFO = "/api/option-chain-contract-info?symbol={sym}"

_now = im._now
_num = im._num
_ts = im._ts
in_session = im.in_session
market_window = im.market_window


# ── parsing ───────────────────────────────────────────────────────────────────────────
def _exp_str(e: dt.date) -> str:
    return e.strftime("%d-%b-%Y")


def _side(d) -> tuple | None:
    if not isinstance(d, dict):
        return None
    v = [_num(d.get(k)) for k in ("lastPrice", "change", "openInterest",
                                  "changeinOpenInterest", "totalTradedVolume",
                                  "impliedVolatility", "buyPrice1", "sellPrice1")]
    # zeros that mean "nothing": no trade -> ltp 0 and IV 0; empty book -> bid/ask 0
    for i in (0, 5, 6, 7):
        if v[i] is not None and v[i] <= 0:
            v[i] = None
    if v[2] is None:                 # a side with no OI figure is not a contract we can read
        return None
    return tuple(v)


def parse_expiries(j) -> list:
    out = []
    for s in (j or {}).get("expiryDates") or []:
        t = _ts(str(s) + " 00:00")
        if t:
            out.append(t.date())
    return sorted(set(out))


def max_pain(ce_oi: dict, pe_oi: dict) -> float | None:
    """The settlement strike at which option BUYERS would collect least (writers pay least),
    over every listed strike of the expiry. Ties -> the lower strike."""
    ks = sorted(set(ce_oi) | set(pe_oi))
    if not ks:
        return None
    K = np.array(ks, dtype=float)
    c = np.array([ce_oi.get(k) or 0.0 for k in ks])
    p = np.array([pe_oi.get(k) or 0.0 for k in ks])
    if c.sum() + p.sum() <= 0:
        return None
    S = K[:, None]
    pay = (np.clip(S - K[None, :], 0, None) * c[None, :]
           + np.clip(K[None, :] - S, 0, None) * p[None, :]).sum(axis=1)
    return float(K[int(np.argmin(pay))])


MP_N = 50                # max pain over this many LISTED strikes either side of the ATM


def chain_mp(ce: dict, pe: dict, spot: float | None) -> float | None:
    """Max pain over the ATM and MP_N listed strikes either side — the window Fyers' chain
    serves (options-chain-v3 is capped at 101 strikes). NSE's whole chain is cut to the same
    window so one day's max-pain line means one thing whichever feed served each reading
    (10 Dec 2026: Bank Nifty whole-chain 64,000 vs 64,200 over the window, same minute)."""
    ks = sorted(set(ce) & set(pe)) or sorted(set(ce) | set(pe))
    if spot and ks:
        keep = set(window(ks, pick_atm(ks, spot), MP_N))
        ce = {k: v for k, v in ce.items() if k in keep}
        pe = {k: v for k, v in pe.items() if k in keep}
    return max_pain({k: v[2] for k, v in ce.items()}, {k: v[2] for k, v in pe.items()})


def parse_chain(j, expiry: dt.date) -> dict:
    """One expiry of NSE's v3 chain -> dict. Raises im.NseError when unusable."""
    rec = (j or {}).get("records") or {}
    rows = rec.get("data") or []
    if not rows:
        raise im.NseError(f"empty chain for {expiry}")
    ce, pe = {}, {}
    for r in rows:
        K = _num(r.get("strikePrice"))
        if not K or K <= 0:
            continue
        # v3 answers one expiry, but be strict: a row from another expiry would mix series
        e = _ts(str(r.get("expiryDates") or r.get("expiryDate") or "") + " 00:00")
        if e and e.date() != expiry:
            continue
        a, b = _side(r.get("CE")), _side(r.get("PE"))
        if a:
            ce[K] = a
        if b:
            pe[K] = b
    spot = _num(rec.get("underlyingValue"))
    if not spot or spot <= 0:
        for r in rows:
            spot = _num((r.get("CE") or r.get("PE") or {}).get("underlyingValue"))
            if spot:
                break
    both = sorted(set(ce) & set(pe))
    if len(both) < MIN_STRIKES or not spot:
        raise im.NseError(f"chain {expiry}: {len(both)} two-sided strikes, spot {spot}")
    filt = (j or {}).get("filtered") or {}
    fc, fp = filt.get("CE") or {}, filt.get("PE") or {}
    tc = [_num(fc.get("totOI")), _num(fc.get("totVol")), _num(fp.get("totOI")),
          _num(fp.get("totVol"))]
    if tc[0] is None:                # totals missing: sum ourselves (same thing)
        tc = [sum(v[2] or 0 for v in ce.values()), sum(v[4] or 0 for v in ce.values()),
              sum(v[2] or 0 for v in pe.values()), sum(v[4] or 0 for v in pe.values())]
    return dict(ts=_ts(rec.get("timestamp")), spot=spot, expiry=expiry, ce=ce, pe=pe,
                strikes=both, tot=tc,
                mp=chain_mp(ce, pe, spot), fetched=_now())


def pick_atm(strikes, spot: float) -> float | None:
    """Listed two-sided strike nearest to spot; an exact half-way tie goes to the lower."""
    if not strikes or spot is None:
        return None
    return float(min(strikes, key=lambda k: (abs(k - spot), k)))


def window(strikes, atm: float, n: int = BAND) -> list:
    """`atm` and n listed strikes either side (fewer at the edge of the listed range).
    Uses the LISTED strikes, so Nifty's 50-pt grid near the money and 100-pt grid further
    out are both respected; nothing assumes a step."""
    ks = sorted(strikes)
    if atm not in ks:
        atm = pick_atm(ks, atm)
    if atm is None:
        return []
    i = ks.index(atm)
    return ks[max(0, i - n): i + n + 1]


def on_grid(k: float, step: float | None) -> bool:
    return not step or abs(k / step - round(k / step)) < 1e-9


def grid(strikes, step: float | None) -> list:
    """The listed strikes on a `step`-point grid (all of them when step is None, or when the
    grid would leave fewer than 3 — never an empty ladder)."""
    ks = sorted(strikes)
    g = [k for k in ks if on_grid(k, step)]
    return g if step and len(g) >= 3 else ks


def listed_step(strikes, atm) -> float | None:
    """NSE's strike spacing at the money (Nifty 50, Bank Nifty 100, Midcap 25)."""
    ks = sorted(strikes)
    if atm not in ks or len(ks) < 2:
        return None
    i = ks.index(atm)
    gaps = [b - a for a, b in zip(ks[max(0, i - 3):i + 3], ks[max(0, i - 3) + 1:i + 4])]
    return float(min(gaps)) if gaps else None


def compact(chain: dict, keep: int = KEEP, anchor: float | None = None) -> dict:
    """A chain as one log row, both sides inline: ATM and `keep` LISTED strikes either side,
    plus every 100-point strike within LOG_GRID_N steps of the ATM AND of the day's opening
    level `anchor` — the page's ladder is fixed at the 09:15 open, so its far strikes must
    stay in the log however far the index runs from there (Bank Nifty on a 200 gap reaches
    1,600 points from the open; a 1% move used to push that edge out of the log)."""
    atm = pick_atm(chain["strikes"], chain["spot"])
    reach = (LOG_GRID_N + 1) * LOG_GRID
    centres = [atm] + ([anchor] if anchor else [])
    ks = sorted(set(window(chain["strikes"], atm, keep))
                | {k for k in chain["strikes"] if on_grid(k, LOG_GRID)
                   and any(abs(k - c) <= reach for c in centres)})
    none = [None] * NF
    return {"t": im._iso(chain["ts"]), "f": im._iso(chain["fetched"]),
            "e": chain["expiry"].isoformat(), "u": chain["spot"], "a": atm,
            "mp": chain["mp"], "tc": chain["tot"],
            "k": [[k, *(chain["ce"].get(k) or none), *(chain["pe"].get(k) or none)]
                  for k in ks]}


PARITY_NEAR = 3          # strikes either side of ATM whose call - put sets the forward
MID_MAX_SPREAD = 0.05    # use the bid/ask mid when the spread is within 5% of it (or 2 ticks)
ITM_IV_GAP = 5.0         # vol points: an ITM-side IV further than this from the OTM side is stale


def _px(d: dict | None):
    """Best price for one side: the quote mid when the book is tight, else the last trade."""
    if not d:
        return None
    b, a, l = d.get("bid"), d.get("ask"), d.get("ltp")
    if b and a and a >= b and (a - b) <= max(0.10, MID_MAX_SPREAD * (a + b) / 2):
        return (a + b) / 2
    # A last price only counts once the contract has TRADED TODAY. 5 Nov 2026 (a +4% gap),
    # Fin Nifty 26100 call at 09:15: volume 0, 'last' Rs 1,345 with the index at 26,140 —
    # a price from an earlier session; its IV read 67% until the first trade at 09:28 (14%).
    if (d.get("vol") or 0) <= 0:
        return None
    return l


def model_iv(row: dict, expiry: dt.date, t: dt.datetime | None) -> dict:
    """Our own IV for every logged strike, both sides — {"F": forward, "v": [[K, ivc, ivp]]}.

    WHY NOT NSE'S impliedVolatility. NSE prices each option against the SPOT index. On
    6 Nov 2026 at the close, NSE's call IV sat 5-9 points BELOW its put IV at the same
    strike on every Nifty and Bank Nifty expiry (ATM Nifty 09-Nov: call 16.0, put 24.2) —
    impossible for one surface: put-call parity ties them. Two causes: the closing index is
    NSE's 15:00-15:30 average while premiums are last trades, and spot ignores the carry to
    expiry. Here the forward comes FROM the options (median of K + (C - P)e^rT over the ATM
    and 3 strikes either side), prices are quote mids when the book is tight, and time is
    the market's clock (sessions left + what is left of today). Measured on the same 6 Nov
    snapshots: call vs put IV at one strike within 0.3-0.8 points (Midcap Nov 2.1).
    Empty when there is no time left (an expiry after 15:30 on its day) or no parity."""
    if t is None:
        return {}
    T = im._trading_years(t, expiry)
    if T <= 0:
        return {}
    ce, pe = row_sides(row)
    ks = sorted(set(ce) & set(pe))
    a = row.get("a")
    if a not in ks:
        return {}
    i = ks.index(a)
    r = im.OPT_RATE
    fs = []
    for K in ks[max(0, i - PARITY_NEAR): i + PARITY_NEAR + 1]:
        c, p = _px(ce[K]), _px(pe[K])
        if c and p:
            fs.append(K + (c - p) * np.exp(r * T))
    u = row.get("u")
    if len(fs) < 3 or not u:
        return {}
    F = float(np.median(fs))
    if abs(F / u - 1) > 0.03:            # a forward 3% from spot is a broken quote, not carry
        return {}
    allk = sorted(set(ce) | set(pe))
    K = np.array(allk, float)
    C = np.array([_px(ce.get(k)) or np.nan for k in allk], float)
    P = np.array([_px(pe.get(k)) or np.nan for k in allk], float)
    n = len(K)
    ivc = im.implied_vol(C, np.full(n, F), K, np.full(n, T), np.ones(n, bool)) * 100
    ivp = im.implied_vol(P, np.full(n, F), K, np.full(n, T), np.zeros(n, bool)) * 100
    # The IN-THE-MONEY side trades rarely and its last price goes stale (5 Nov 2026: Fin Nifty
    # 27100 put traded once all day, IV 26.8 vs ~14 across the chain; Bank Nifty 57600 put
    # read 30.9 at the open while in the money). Parity says call and put IV at one strike
    # are equal, so the ITM side is kept only when the OTM side exists and agrees within
    # ITM_IV_GAP; the OTM side (the liquid one, and the smile's) is always kept.
    itm_call = K < F
    otm = np.where(itm_call, ivp, ivc)
    itm = np.where(itm_call, ivc, ivp)
    ok = np.isfinite(otm) & np.isfinite(itm) & (np.abs(itm - otm) <= ITM_IV_GAP)
    ivc = np.where(itm_call & ~ok, np.nan, ivc)
    ivp = np.where(~itm_call & ~ok, np.nan, ivp)
    rd = lambda x: None if not np.isfinite(x) else round(float(x), 2)  # noqa: E731
    return {"F": round(F, 2), "v": [[k, rd(c), rd(p)] for k, c, p in zip(allk, ivc, ivp)]}


def _fp(row: dict) -> int:
    """Fingerprint of the chain DATA (not the stamp): a refresh that changes nothing is not
    a new reading, and a feed whose numbers stop moving while the stamp ticks is frozen."""
    return hash(json.dumps(row.get("k"), separators=(",", ":")))


def parse_fut(j) -> dict:
    """Index futures from getSymbolDerivativesData: {expiry iso: [ltp, prev, oi, doi, vol]}."""
    rows = (j or {}).get("data") or []
    F, spot = {}, None
    for r in rows:
        if not str(r.get("instrumentType") or "").startswith("FUT"):
            continue
        e = _ts(str(r.get("expiryDate")) + " 00:00")
        if not e:
            continue
        F[e.date().isoformat()] = [_num(r.get("lastPrice")), _num(r.get("prevClose")),
                                   _num(r.get("openInterest")),
                                   _num(r.get("changeinOpenInterest")),
                                   _num(r.get("totalTradedVolume"))]
        spot = spot or _num(r.get("underlyingValue"))
    if not F:
        raise im.NseError("no index futures in the payload")
    return {"t": im._iso(_ts(j.get("timestamp"))), "f": im._iso(_now()), "s": spot,
            "F": dict(sorted(F.items()))}


# ── capture: one writer per machine (its own lock; index_mgmt's lock is separate) ─────────
_LOCK = threading.RLock()
_S: dict = {}
_CLIENT: list = [None]
_MINE = {"owner": False}
_GEN_ATTR = "_eqbtst_index_fno_gen"
_LOCK_STALE = 60.0
_HEAL = {"at": 0.0, "refresh_seen": 0.0}
_BEAT = [0.0]
# A Streamlit hot-reload leaves the OLD copy of this module alive wherever another module
# holds it (index_mgmt's `_fno`). Each copy's ensure_poller saw the other's thread as foreign
# and replaced it, so two copies of _S took turns writing. 10 Dec 2026 09:45:58: the copy that
# had sat idle 5 minutes woke, judged all four Fyers chains "frozen" on its own stale state,
# reset the NSE client and logged NSE's 09:44:49 reading after Fyers' 09:45:54 (time ran
# backwards in the log). Now the NEWEST copy owns the thread, and the last logged stamp per
# file and expiry lives on `sys`, shared by every copy.
_LOADED_AT = time.time()
if _LOADED_AT > getattr(sys, "_eqbtst_index_fno_newest", 0.0):
    sys._eqbtst_index_fno_newest = _LOADED_AT
_LOG_LAST: dict = sys.__dict__.setdefault("_eqbtst_fno_log_last", {})


def _client() -> im.NseClient:
    if _CLIENT[0] is None:
        _CLIENT[0] = im.NseClient(min_gap=0.4)
    return _CLIENT[0]


def _st(code: str) -> dict:
    with _LOCK:
        return _S.setdefault(code, dict(expiries=[], exp_at=0.0, exp_day=None, chain={},
                                        chain_at={}, last_t={}, fp={}, log_fp={},
                                        changed_at={}, nearest=None, fut=None, fut_at=0.0,
                                        fut_last_t=None, viewed=0.0, view_exp=None,
                                        err=None))


_APPEND = threading.RLock()


def capture_window(now: dt.datetime | None = None) -> bool:
    """Mon-Fri 09:00-15:50: full-speed polling. Past 15:30 only to catch NSE's corrected
    close (it appeared at 15:40 on 6 Nov 2026); nothing after 15:30 enters the session log."""
    now = now or _now()
    return now.weekday() < 5 and dt.time(9, 0) <= now.time() <= CAPTURE_END


def _path(kind: str, code: str, day: dt.date) -> Path:
    return DATA_DIR / f"{kind}_{code}_{day:%Y%m%d}.jsonl"


def _claim() -> bool:
    f = DATA_DIR / "poller.lock"
    me = os.getpid()
    try:
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("pid") != me and time.time() - float(j.get("beat", 0)) < _LOCK_STALE:
            _MINE["owner"] = False
            return False
    except (OSError, ValueError):
        pass
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"pid": me, "beat": time.time()}), encoding="utf-8")
        _MINE["owner"] = True
    except OSError:
        _MINE["owner"] = False
    return _MINE["owner"]


def _release() -> None:
    f = DATA_DIR / "poller.lock"
    try:
        if json.loads(f.read_text(encoding="utf-8")).get("pid") == os.getpid():
            f.unlink()
    except (OSError, ValueError):
        pass
    _MINE["owner"] = False


def _log_error(family: str, msg: str) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with (DATA_DIR / "errors.log").open("a", encoding="utf-8") as f:
            f.write(f"{_now():%Y-%m-%d %H:%M:%S} {family:7s} {msg}\n")
    except OSError:
        pass


def _last_logged(path: Path, expiry: str | None = None) -> dict | None:
    """The last row already in today's log (for one expiry), so a restarted writer neither
    logs the same refresh twice nor the same numbers under a new stamp."""
    last = None
    for r in im._load_jsonl(path):
        if (expiry is None or r.get("e") == expiry) and r.get("t"):
            last = r
    return last


DCM_INDEX_NAME = {"NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank",
                  "FINNIFTY": "Nifty Financial Services", "MIDCPNIFTY": "Nifty Midcap Select"}
_DCM_OPEN: dict = {}


def _dcm_open(code: str, day: dt.date) -> float | None:
    """DCM's end-of-day official index open (index_data), for finished days."""
    key = (code, day)
    if key in _DCM_OPEN:
        return _DCM_OPEN[key]
    v = None
    try:
        from . import data
        with data._connect() as c:
            r = c.execute("select open_val from index_data where trade_date = ? and index_name = ?",
                          [day, DCM_INDEX_NAME[code]]).fetchone()
        v = float(r[0]) if r and r[0] else None
    except Exception:                                        # noqa: BLE001
        return None                                          # locked archive: ask again later
    _DCM_OPEN[key] = v
    return v


_PREV: dict = {}


def prev_close(code: str, day: dt.date) -> float | None:
    """The index's previous session close — the base NSE and every broker use for '+/− today'.
    Index Management's same-day NSE read first (NSE's own previousClose, 11 Nov 2026: 25,044.65),
    then DCM's end-of-day row for `day`, then DCM's last close before `day` (a holiday in
    between is skipped by construction: 10 Nov 2026 was shut)."""
    try:
        j = json.loads((im.DATA_DIR / f"latest_{code}.json").read_text(encoding="utf-8"))
        c = j.get("cash") or {}
        t = dt.datetime.fromisoformat(c["ts"]) if c.get("ts") else None
        pv = (c.get("index") or {}).get("prev")
        if t and t.date() == day and pv and pv > 0:
            return float(pv)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    key = (code, day)
    if key in _PREV:
        return _PREV[key]
    v = None
    try:
        from . import data
        with data._connect() as c:
            r = c.execute("select prev_close from index_data where trade_date = ? and "
                          "index_name = ?", [day, DCM_INDEX_NAME[code]]).fetchone()
            if not (r and r[0]):
                r = c.execute("select close_val from index_data where trade_date < ? and "
                              "index_name = ? order by trade_date desc limit 1",
                              [day, DCM_INDEX_NAME[code]]).fetchone()
        v = float(r[0]) if r and r[0] else None
    except Exception:                                        # noqa: BLE001
        return None                                          # locked archive: ask again later
    _PREV[key] = v
    return v


def day_open(code: str, day: dt.date, rows: list) -> tuple:
    """(opening level, source text) — the 09:15 point the page fixes the ladder and buckets
    on. NSE's official open first (stored in the log rows by the writer, or DCM's end-of-day
    file for a finished day, or Index Management's same-day read); the first logged reading
    only when it is from the open itself (by 09:20); otherwise unknown — never a late
    reading passed off as the open (capture has started at 09:56 and 11:00 on past days)."""
    for r in reversed(rows or []):
        if r.get("o") and r.get("os") in ("nse", "nse-eod"):
            return float(r["o"]), "NSE official open"
    v = _dcm_open(code, day)
    if v:
        return v, "NSE official open (end-of-day file)"
    v = None
    try:
        j = json.loads((im.DATA_DIR / f"latest_{code}.json").read_text(encoding="utf-8"))
        c = j.get("cash") or {}
        t = dt.datetime.fromisoformat(c["ts"]) if c.get("ts") else None
        o = (c.get("index") or {}).get("open")
        if t and t.date() == day and t.time() >= OPEN_FROM and o and o > 0:
            v = float(o)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if v:
        return v, "NSE official open"
    if rows and rows[0].get("u") and rows[0]["t"][11:16] <= "09:20":
        return float(rows[0]["u"]), f"first reading {rows[0]['t'][11:19]} (official open not read)"
    return None, ("capture started " + rows[0]["t"][11:16] + " — opening level unknown"
                  if rows else "no reading from the open")


def captured_expiries(expiries: list, today: dt.date) -> list:
    """Nearest, next, and the nearest MONTHLY expiry (for Nifty the weekly is nearest, so
    that is three; for Bank / Fin / Midcap, monthly-only since Nov 2024, it is two)."""
    live = [e for e in expiries if e >= today]
    out = live[:2]
    monthly = [e for e in live if is_monthly(e, expiries)]
    if monthly and monthly[0] not in out:
        out.append(monthly[0])
    return out


def is_monthly(e: dt.date, expiries: list) -> bool:
    """Last listed expiry of its month. From NSE's own list, never from a weekday rule:
    holidays move expiries (09-Nov-2026 is a Monday)."""
    return not any(x > e and (x.year, x.month) == (e.year, e.month) for x in expiries)


def poll_expiries(code: str, client=None) -> list:
    s = _st(code)
    try:
        ex = parse_expiries((client or _client()).get(_INFO.format(sym=code)))
        if ex:
            with _LOCK:
                s["expiries"], s["exp_at"], s["exp_day"] = ex, time.time(), _now().date()
    except Exception as exc:                                 # noqa: BLE001
        s["exp_at"] = time.time() - EXPIRIES_EVERY + 120     # retry in 2 minutes
        s["err"] = f"expiries: {exc}"
    return s["expiries"]


OPEN_FROM = dt.time(9, 16)    # NSE's index 'open' is settled by then (the 09:15 print)
OPEN_RETRY = 60.0


def nse_open(code: str, day: dt.date, client=None) -> float | None:
    """NSE's OFFICIAL index open for `day` (the 09:15 print from the pre-open auction).
    Zero calls when Index Management's writer already holds a same-day read; otherwise one
    call to NSE's index feed. None before 09:16 or when the read is not today's."""
    try:
        j = json.loads((im.DATA_DIR / f"latest_{code}.json").read_text(encoding="utf-8"))
        c = j.get("cash") or {}
        t = dt.datetime.fromisoformat(c["ts"]) if c.get("ts") else None
        o = (c.get("index") or {}).get("open")
        if t and t.date() == day and t.time() >= OPEN_FROM and o and o > 0:
            return float(o)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        c = im.fetch_cash(code, client or _client())
        t, o = c.get("ts"), (c.get("index") or {}).get("open")
        if t and t.date() == day and t.time() >= OPEN_FROM and o and o > 0:
            return float(o)
    except Exception as exc:                                 # noqa: BLE001
        _log_error("open", f"{code}: {exc}")
    return None


def _day_open_writer(code: str, now: dt.datetime) -> float | None:
    s = _st(code)
    o = s.get("open") or {}
    if o.get("day") == now.date():
        return o.get("o")
    if not in_session(now) or now.time() < OPEN_FROM:
        return None
    if time.time() - s.get("open_tried", 0.0) < OPEN_RETRY:
        return None
    s["open_tried"] = time.time()
    v = nse_open(code, now.date())
    if v:
        s["open"] = {"day": now.date(), "o": v}
    return v


def _chain_read(code: str, expiry: dt.date, client=None) -> dict:
    """One expiry's chain: Fyers while it serves (fyers_chain — 09:15-15:30, token alive,
    budget left), else NSE in the same call. Same dict either way; Fyers' carries src."""
    why = ("NSE client given" if client is not None
           else fc.why_not() or fc.blocked(code, expiry))
    if why is None:
        try:
            ch = fc.fetch(code, expiry)
            fc.note(code, "fyers")
            return ch
        except fc.FyersChainError as exc:
            why = f"Fyers failed: {exc}"
            _log_error("fyers", f"{code} {expiry}: {exc}")
    ch = parse_chain((client or _client()).get(_CHAIN.format(sym=code, exp=_exp_str(expiry))),
                     expiry)
    fc.note(code, "nse", why)
    return ch


def _fyers_trading(s: dict, key: str, fp: int, today: dt.date) -> bool:
    """May a Fyers row be logged? Its stamp is the fetch time, so a holiday's frozen chain
    would look live. Yes once NSE's futures stamp is today's, or once the Fyers numbers for
    this expiry have moved since the day's first Fyers reading (NSE itself down)."""
    if ((s.get("fut") or {}).get("t") or "")[:10] == today.isoformat():
        return True
    seen = s.setdefault("fy_seen", {})
    k = (today.isoformat(), key)
    if k not in seen:
        seen[k] = {"fp": fp, "moved": False}
    elif seen[k]["fp"] != fp:
        seen[k]["moved"] = True
    return seen[k]["moved"]


def poll_chain(code: str, expiry: dt.date, client=None) -> bool:
    s = _st(code)
    key = expiry.isoformat()
    s["chain_at"][key] = time.time()
    try:
        ch = _chain_read(code, expiry, client)
    except Exception as exc:                                 # noqa: BLE001
        s["err"] = f"chain {key}: {exc}"
        # once per expiry per hour: a far expiry NSE serves nearly empty (Fin Nifty Dec on
        # 9 Nov 2026: one two-sided strike) failed every 3 minutes and buried real errors
        last = s.setdefault("err_logged", {}).get(key, 0.0)
        if time.time() - last >= 3600:
            s["err_logged"][key] = time.time()
            _log_error("chain", f"{code} {key}: {exc}")
        return False
    ts = ch["ts"] or ch["fetched"]
    day_open = _day_open_writer(code, _now()) if ts.date() == _now().date() else None
    row = compact(ch, anchor=day_open)
    if ch.get("src") == "fyers":
        row["fs"] = "fyers"          # served by Fyers (live feed; "src" marks IMPORTED days)
    if day_open:
        row["o"], row["os"] = day_open, "nse"
    try:
        # {"v": []} when the model found no forward: the row still counts as MODEL-sourced,
        # so its IV is blank rather than silently NSE's (stale at a gap open)
        row.update(model_iv(row, expiry, ts) or {"v": []})
    except Exception as exc:                                 # noqa: BLE001
        _log_error("iv", f"{code} {key}: {type(exc).__name__}: {exc}")
    fp = _fp(row)
    now_t = time.time()
    with _APPEND:                    # page thread and writer thread can both poll
        if s["fp"].get(key) != fp:
            s["fp"][key], s["changed_at"][key] = fp, now_t
        row["c"] = dt.datetime.fromtimestamp(s["changed_at"].get(key, now_t)).isoformat(
            timespec="seconds")
        with _LOCK:
            s["chain"][key] = row
            s["err"] = None
        today = _now().date()
        if in_session(ts) and ts.date() == today:
            p = _path("chain", code, ts.date())
            if key not in s["last_t"]:
                last = _last_logged(p, key)
                s["last_t"][key] = last.get("t") if last else None
                s["log_fp"][key] = _fp(last) if last else None
            # a new reading = NSE's numbers moved (never just its clock), not older than the last
            # row in the file — whichever module copy wrote it (_LOG_LAST). A Fyers -> NSE
            # fallback therefore waits until NSE's stamp (1-2 min behind) passes Fyers' last
            # fetch time: an older reading after a newer one would run the chart backwards.
            floor = max(s["last_t"][key] or "", _LOG_LAST.get((str(p), key)) or "")
            if row["t"] and s["log_fp"].get(key) != fp and row["t"] >= floor and (
                    row.get("fs") != "fyers" or _fyers_trading(s, key, fp, today)):
                im._append(p, row)
                s["last_t"][key], s["log_fp"][key] = row["t"], fp
                _LOG_LAST[(str(p), key)] = row["t"]
        elif ts.date() == today and CLOSE_FROM <= ts.time() <= dt.time(16, 30):
            _save_close(code, key, row)
    _save_latest(code)
    return True


def _close_path(code: str, day: dt.date) -> Path:
    return DATA_DIR / f"close_{code}_{day:%Y%m%d}.json"


def _save_close(code: str, key: str, row: dict) -> None:
    """NSE CORRECTS open interest after the bell. 6 Nov 2026, Nifty 09-Nov chain: whole-chain
    call OI 2,296,445 at 15:37 -> 2,235,879 at 15:40 (-2.6%), puts -2.2%; the 25000 call
    176,995 -> 170,238. The 15:40 figures matched the bhavcopy EXACTLY (every strike, OI and
    volume). Index FUTURES were worse: Nifty Nov +8,927 contracts on the day at 15:37,
    -8,509 official — the opposite sign. So the session log (09:15-15:30) never holds the
    true close; this file does WHEN the correction is in by the last poll — later checks (30 Nov
    2026) found the 15:40 row uncorrected on more than half the days, futures and options —
    so reconcile() grades the log against the evening bhavcopy, not against this file."""
    p = _close_path(code, dt.date.fromisoformat(row["t"][:10]))
    try:
        cur = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cur = {}
    old = (cur.get("chain") or {}).get(key) if key != "fut" else cur.get("fut")
    if old and old.get("t", "") > row.get("t", ""):
        return
    if key == "fut":
        cur["fut"] = row
    else:
        cur.setdefault("chain", {})[key] = row
    im._write_json(p, cur)


def load_close(code: str, day: dt.date) -> dict:
    try:
        return json.loads(_close_path(code, day).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


RECONCILE_FILE = "reconcile.jsonl"
RECONCILE_MIN_END = dt.time(15, 20)     # a log ending earlier is not scored (laptop slept)
RECONCILE_V = 2          # 1 = graded on NSE's 15:40 row (often uncorrected); 2 = evening file
RECONCILE_DAYS = 60      # how far back an unscored day is still picked up
RECONCILE_EVERY = 1800.0 # the page looks again for a late evening file this often
RECONCILE_CAP = 8        # index-days scored per call: it runs on page draws and capture start-up
TIE_MIN, TIE_SHARE = 5, 0.90


def opt_official(code: str, day: dt.date) -> dict:
    """{expiry iso: {(strike, 'CE'|'PE'): (OI, change)}} in SHARES from the evening bhavcopy;
    {} when it is not in (or the database is busy): ask again later, never score without it."""
    out: dict = {}
    try:
        from . import data
        with data._connect() as c:
            d = c.execute("""select expiry_date e, strike_price k, option_type s,
                             open_interest oi, chg_in_oi doi from fno_bhavcopy
                             where trade_date = ? and symbol = ? and instrument = 'OPTIDX'""",
                          [day, code]).df()
        for r in d.itertuples():
            if pd.notna(r.oi) and pd.notna(r.doi):
                out.setdefault(pd.Timestamp(r.e).date().isoformat(), {})[
                    (float(r.k), str(r.s))] = (float(r.oi), float(r.doi))
    except Exception:                                        # noqa: BLE001
        return {}
    return out


def opt_tie(live: dict, off: dict) -> dict:
    """{(K, side): (official OI, official change)} in CONTRACTS, only for strikes that TIE:
    official OI − change == lot × (live OI − change) exactly, both being yesterday's close.
    The lot is the one nearly all strikes give (≥ TIE_SHARE of at least TIE_MIN); when they
    do not agree the file is not this session's and nothing is returned. 5-27 Nov 2026:
    10,838 of 10,850 strikes tie exactly; the rest are dropped one by one."""
    base = {}
    for side, d in zip(("CE", "PE"), row_sides(live)):
        for K, v in d.items():
            if v.get("oi") is not None and v.get("doi") is not None and (float(K), side) in off:
                base[(float(K), side)] = v["oi"] - v["doi"]
    sh = {k: off[k][0] - off[k][1] for k in base}
    lots = pd.Series([sh[k] / b for k, b in base.items() if b > 0 and sh[k] > 0],
                     dtype=float)
    lots = lots[(lots - lots.round()).abs() < 1e-9].round()
    n = sum(b > 0 for b in base.values())
    if lots.empty or n < TIE_MIN:
        return {}
    lot = float(lots.mode().iloc[0])
    if lot < 1 or (lots == lot).sum() < TIE_SHARE * n:
        return {}
    return {k: (off[k][0] / lot, off[k][1] / lot) for k, b in base.items()
            if abs(sh[k] - lot * b) < 0.5}


def reconcile_day(code: str, day: dt.date) -> list | None:
    """Last in-session reading vs the evening file, per logged expiry. None = the file is not
    in yet (ask again); [] = nothing to score (the log stops before 15:20, or nothing ties).

    Per expiry, over the live ATM and 8 strikes either side, both sides:
      sign  = share of strike-sides whose change-on-the-day had the SAME SIGN live and
              official (both non-zero) — what every 'build / unwind' word rests on
      err   = median |live change - official change| as % of official OI
      bias  = whole-band live OI / official OI - 1, calls and puts separately"""
    off = opt_official(code, day)
    if not off:
        return None
    out = []
    for e in logged_expiries(code, day):
        rows = chain_log(code, day, e)
        if not rows or rows[-1]["t"][11:16] < RECONCILE_MIN_END.strftime("%H:%M"):
            continue
        if rows[-1].get("src") == "fyers":       # an imported day: another feed's live OI,
            continue                             # kept out of NSE's live-vs-official record
        live = rows[-1]
        tied = opt_tie(live, off.get(e) or {})
        if not tied:
            continue
        lce, lpe = row_sides(live)
        ks = window(sorted(set(lce) & set(lpe)), live.get("a"), BAND)
        agree, errs = [], []
        rec = {"v": RECONCILE_V, "ref": "bhavcopy", "day": day.isoformat(), "code": code,
               "e": e, "live_t": live["t"]}
        for side, L in (("CE", lce), ("PE", lpe)):
            lo = co = 0.0
            for K in ks:
                l, c = L.get(K), tied.get((float(K), side))
                if not l or c is None:
                    continue
                lo += l["oi"]
                co += c[0]
                if l["doi"] and c[1]:
                    agree.append(np.sign(l["doi"]) == np.sign(c[1]))
                if c[0]:
                    errs.append(abs(l["doi"] - c[1]) / c[0] * 100)
            rec[f"bias_{side}"] = round((lo / co - 1) * 100, 2) if co else None
        rec["sign"] = round(float(np.mean(agree)) * 100, 1) if agree else None
        rec["err"] = round(float(np.median(errs)), 2) if errs else None
        rec["n"] = len(agree)
        out.append(rec)
    return out


def reconcile(days_back: int = RECONCILE_DAYS, today: dt.date | None = None) -> int:
    """Score every finished day not yet scored against the evening file. A day whose file is
    not in is left for the next call; version-1 rows do not count as scored. At most
    RECONCILE_CAP index-days a call, so a re-grade of history never holds up the capture."""
    today = today or _now().date()
    p = DATA_DIR / RECONCILE_FILE
    done = {(r.get("day"), r.get("code")) for r in im._load_jsonl(p)
            if r.get("v") == RECONCILE_V}
    n = 0
    for code in CODES:
        for day in logged_days(code):
            if n >= RECONCILE_CAP:
                return n
            if day > today or (day == today and _now().time() < dt.time(16, 0)):
                continue
            if (today - day).days > days_back or (day.isoformat(), code) in done:
                continue
            recs = reconcile_day(code, day)
            if recs is None:
                continue
            for r in recs or [{"v": RECONCILE_V, "day": day.isoformat(), "code": code,
                               "e": None}]:
                im._append(p, r)
            n += 1
    return n


def reconcile_summary(code: str, n: int = 10, before: dt.date | None = None) -> dict | None:
    """Mean scores over the last n scored days BEFORE `before` (the day on screen: a past day
    must not be shown what later days taught), nearest expiry of each day."""
    last = {}                                   # two processes may score a day twice
    for r in im._load_jsonl(DATA_DIR / RECONCILE_FILE):
        if r.get("v") == RECONCILE_V and r.get("code") == code and r.get("e") and \
                (before is None or r["day"] < before.isoformat()):
            last[(r["day"], r["e"])] = r
    if not last:
        return None
    days = sorted({d for d, _ in last})[-n:]
    opt = [last[min(k for k in last if k[0] == d)] for d in days]
    mean = lambda xs: round(float(np.mean(xs)), 1) if xs else None  # noqa: E731
    col = lambda c: mean([r[c] for r in opt if r.get(c) is not None])  # noqa: E731
    return dict(days=len(days), first=days[0], last=days[-1], sign=col("sign"),
                err=col("err"), bias_ce=col("bias_CE"), bias_pe=col("bias_PE"))


def poll_fut(code: str, client=None) -> bool:
    s = _st(code)
    s["fut_at"] = time.time()
    try:
        row = parse_fut((client or _client()).get(im._DERIV + quote(code, safe="")))
    except Exception as exc:                                 # noqa: BLE001
        _log_error("fut", f"{code}: {exc}")
        return False
    with _LOCK:
        s["fut"] = row
    t = dt.datetime.fromisoformat(row["t"]) if row["t"] else None
    with _APPEND:
        if t and in_session(t) and t.date() == _now().date():
            p = _path("fut", code, t.date())
            if s["fut_last_t"] is None:
                last = _last_logged(p)
                s["fut_last_t"] = last.get("t") if last else None
            if s["fut_last_t"] is None or row["t"] > s["fut_last_t"]:
                im._append(p, row)
                s["fut_last_t"] = row["t"]
        elif t and t.date() == _now().date() and CLOSE_FROM <= t.time() <= dt.time(16, 30):
            _save_close(code, "fut", row)
    _save_latest(code)
    return True


def _save_latest(code: str) -> None:
    s = _st(code)
    with _LOCK:
        out = dict(expiries=[e.isoformat() for e in s["expiries"]], chain=dict(s["chain"]),
                   fut=s["fut"], err=s["err"], written=_now().isoformat(timespec="seconds"))
    im._write_json(DATA_DIR / f"latest_{code}.json", out)


def _heartbeat() -> None:
    if time.time() - _BEAT[0] < 20:
        return
    _BEAT[0] = time.time()
    out = {"written": _now().isoformat(timespec="seconds"), "writer_pid": os.getpid(),
           "indices": {}, "feed": fc.status()}
    with _LOCK:
        for code, s in _S.items():
            out["indices"][code] = dict(
                expiries=[e.isoformat() for e in captured_expiries(s["expiries"],
                                                                   _now().date())],
                chain_stamps={k: v.get("t") for k, v in s["chain"].items()},
                fut_stamp=(s["fut"] or {}).get("t"), error=s["err"])
    im._write_json(DATA_DIR / "status.json", out)


def request_refresh() -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "refresh.request").write_text(str(time.time()), encoding="utf-8")
    except OSError:
        pass
    _READ.clear()


def _reset_client(why: str) -> None:
    _CLIENT[0] = im.NseClient(min_gap=0.4)
    with _LOCK:
        for s in _S.values():
            s["chain_at"].clear()
            s["fut_at"] = 0.0
    _log_error("reset", why)


def _maybe_heal() -> None:
    try:
        m = (DATA_DIR / "refresh.request").stat().st_mtime
    except OSError:
        m = 0.0
    if m > _HEAL["refresh_seen"]:
        _HEAL["refresh_seen"] = m
        if m > time.time() - 600:
            _reset_client("refresh button")
            return
    now = _now()
    if time.time() - _HEAL["at"] < 120 or not in_session(now):
        return
    # Judged on each index's NEAREST expiry only — the one polled every minute. (The first
    # version looked at every chain held in memory: an expiry viewed once and then left,
    # or yesterday's expired contract, goes 'stale' by design and reset the NSE session
    # every 2 minutes all day.) Stale = NSE's numbers have not changed for HEAL_AFTER, or
    # the last successful read is that old — a frozen feed with a ticking clock counts.
    stale, fy_frozen = [], []
    with _LOCK:
        for code, s in _S.items():
            k = s.get("nearest")
            row = s["chain"].get(k) if k else None
            # only chains THIS state is polling: a copy that sat idle (a superseded module
            # after a hot-reload, or a writer that just took the lock) holds old rows whose
            # age says nothing about the feed
            if not row or time.time() - s["chain_at"].get(k, 0.0) > 3 * CHAIN_EVERY:
                continue
            f = row.get("f")
            changed = s["changed_at"].get(k)
            read_age = (now - dt.datetime.fromisoformat(f)).total_seconds() if f else 0.0
            same_for = time.time() - changed if changed else 0.0
            if max(read_age, same_for) > HEAL_AFTER:
                stale.append(f"{code} {k}")
                if row.get("fs") == "fyers" and same_for > HEAL_AFTER:
                    fy_frozen.append((code, k))
    for code, k in fy_frozen:
        # Fyers answering "ok" with numbers that no longer move: hand THIS chain to NSE (its
        # back-off retries Fyers after 1, 2, 5, 10 minutes)
        fc._failed("Fyers chain numbers frozen", (code, k))
        _log_error("fyers", f"frozen: {code} {k}")
    if stale:
        _HEAL["at"] = time.time()
        _reset_client("chain stale or frozen: " + ", ".join(stale[:4]))


def _due(at: float, every: float) -> bool:
    return time.time() - at >= every


def _cycle() -> None:
    """One pass of the writer: expiries hourly, chains and futures on their cadence."""
    now = _now()
    live = capture_window(now)
    today = now.date()
    # Fyers serving: nearest every 30 s (60 s if the budget would not last); else NSE's 60 s
    fast_every = fc.fast_every(now) if live and fc.why_not(now) is None else CHAIN_EVERY
    for code in CODES:
        s = _st(code)
        viewing, view_exp = _viewing(code)
        if not live and not viewing:
            continue
        if _due(s["exp_at"], EXPIRIES_EVERY) or s["exp_day"] != today or not s["expiries"]:
            poll_expiries(code)
        targets = captured_expiries(s["expiries"], today)
        keep = {e.isoformat() for e in s["expiries"] if e >= today}
        with _LOCK:                      # expired / no-longer-listed chains leave memory
            for k in [k for k in s["chain"] if k not in keep]:
                s["chain"].pop(k, None)
        s["nearest"] = targets[0].isoformat() if targets else None
        # A weekday holiday: NSE keeps serving the last session's chain all day. After
        # 09:20, a nearest-expiry stamp from an earlier date means shut -> every 5 minutes.
        near = s["chain"].get(s["nearest"]) if s["nearest"] else None
        fut_t = (s.get("fut") or {}).get("t") or ""
        # (a Fyers chain row is stamped at fetch time, so NSE's futures stamp says it too)
        shut = bool(live and now.time() >= dt.time(9, 20) and (
            (near and near.get("t") and near["t"][:10] < today.isoformat())
            or (fut_t and fut_t[:10] < today.isoformat())))
        if (viewing and view_exp and view_exp not in targets
                and view_exp in s["expiries"] and view_exp >= today):
            targets.append(view_exp)
        for i, e in enumerate(targets):
            fast = i == 0 or (viewing and e == view_exp)
            every = ((HOLIDAY_EVERY if shut else fast_every if fast else OTHER_EVERY)
                     if live else IDLE_EVERY)
            if _due(s["chain_at"].get(e.isoformat(), 0.0), every):
                poll_chain(code, e)
        if _due(s["fut_at"], (HOLIDAY_EVERY if shut else FUT_EVERY) if live else IDLE_EVERY):
            poll_fut(code)


def _loop(gen: float) -> None:
    while getattr(sys, _GEN_ATTR, None) == gen:
        try:
            if _claim():
                _heartbeat()
                _maybe_heal()
                _cycle()
                # alerts that reach the user with the page closed (index_alerts): only the
                # writer scans, rate-limited inside, and it never raises into capture
                from . import index_alerts
                index_alerts.tick()
                # the Intraday board's REAL volume on NSE: one bulk quote a minute, written by
                # this always-on writer whether or not the board is open (nse_tape)
                from . import nse_tape
                nse_tape.tick()
        except Exception as exc:                             # noqa: BLE001
            _log_error("loop", f"{type(exc).__name__}: {exc}")
        time.sleep(3.0 + random.random())


def ensure_poller() -> None:
    """Start the single background capture thread (idempotent; a hot-reload replaces it)."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return                           # never poll NSE or take the live lock from a test
    with _LOCK:
        t = getattr(sys, "_eqbtst_index_fno_thread", None)
        if _LOADED_AT < getattr(sys, "_eqbtst_index_fno_newest", 0.0):
            return                       # a superseded copy (see _LOADED_AT): never steal
        if t is not None and t.is_alive() and getattr(t, "_owner", None) is _S:
            return
        try:
            _HEAL["refresh_seen"] = (DATA_DIR / "refresh.request").stat().st_mtime
        except OSError:
            pass
        gen = time.time()
        setattr(sys, _GEN_ATTR, gen)
        t = threading.Thread(target=_loop, args=(gen,), daemon=True, name="eqbtst-index-fno")
        t._owner = _S
        sys._eqbtst_index_fno_thread = t
        t.start()


def stop_poller() -> None:
    setattr(sys, _GEN_ATTR, None)
    time.sleep(0.1)
    _release()


VIEW_WRITE_EVERY = 20.0


def touch(code: str, expiry: dt.date | None = None) -> None:
    """Mark an index (and expiry) as on screen. Also written to view_{code}.json: the writer
    may be ANOTHER process (the scheduled capture, or the dashboard while a second one
    reads), and only a file tells it what someone is looking at -- without it an off-hours
    page, or an expiry outside the captured three, was never fetched."""
    s = _st(code)
    s["viewed"] = time.time()
    if expiry is not None:
        s["view_exp"] = expiry
    if (time.time() - s.get("view_written", 0.0) >= VIEW_WRITE_EVERY
            or s.get("view_written_exp") != s["view_exp"]):
        s["view_written"], s["view_written_exp"] = time.time(), s["view_exp"]
        im._write_json(DATA_DIR / f"view_{code}.json",
                       {"at": time.time(), "exp": im._iso(s["view_exp"])})


def _viewing(code: str) -> tuple:
    """(on screen in ANY process within VIEW_TTL, the expiry on screen or None)."""
    s = _st(code)
    at, exp = s["viewed"], s["view_exp"]
    try:
        j = json.loads((DATA_DIR / f"view_{code}.json").read_text(encoding="utf-8"))
        if float(j.get("at", 0)) > at:
            at = float(j["at"])
            exp = dt.date.fromisoformat(j["exp"]) if j.get("exp") else exp
    except (OSError, ValueError, TypeError):
        pass
    return time.time() - at < VIEW_TTL, exp


# ── reading (any process; the page reads files, so writer and reader share one path) ──────
_READ: dict = {}      # path -> (mtime, size, rows); most recently used LAST, at most READ_KEEP
# A parsed day of one index is ~17-26 MB (18 Nov 2026: 85 MB for the four); unbounded, every
# session the picker opened stayed in memory and the 8055 page reached 1.8-2.1 GB on a 7 GB
# laptop. Eight files = today's four indices plus one other day; older ones are re-read
# (~0.5 s) when opened again.
READ_KEEP = 8


def _rows(path: Path) -> list:
    """jsonl rows with an mtime/size cache: the page redraws every 15 s and today's file
    only grows, so an unchanged file is not parsed again."""
    try:
        st_ = path.stat() if path.exists() else path.with_suffix(".jsonl.gz").stat()
        sig = (st_.st_mtime, st_.st_size)
    except OSError:
        return []
    hit = _READ.pop(path, None)
    if hit and hit[0] == sig:
        _READ[path] = hit                        # re-insert: now the most recently used
        return hit[1]
    rows = im._load_jsonl(path)
    _READ[path] = (sig, rows)
    while len(_READ) > READ_KEEP:                # drop the least recently used
        try:                                     # page sessions run on their own threads
            _READ.pop(next(iter(_READ)), None)
        except (RuntimeError, StopIteration):
            break
    return rows


def load_latest(code: str) -> dict:
    try:
        return json.loads((DATA_DIR / f"latest_{code}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def chain_log(code: str, day: dt.date, expiry: str) -> list:
    """One expiry's readings, oldest first, one row per NSE stamp (the last one wins). Two
    writers can overlap for a few seconds when a stale lock is taken over; this keeps a
    doubled row from doubling a block or a chart step."""
    by_t = {}
    for r in _rows(_path("chain", code, day)):
        if r.get("e") == expiry and r.get("t"):
            by_t[r["t"]] = r
    return [by_t[t] for t in sorted(by_t)]


def fut_log(code: str, day: dt.date) -> list:
    return _rows(_path("fut", code, day))


def logged_days(code: str) -> list:
    import re
    out = set()
    for f in DATA_DIR.glob(f"chain_{code}_*.jsonl*"):
        m = re.search(r"_(\d{8})\.jsonl", f.name)
        if m:
            out.add(dt.datetime.strptime(m.group(1), "%Y%m%d").date())
    return sorted(out, reverse=True)


# ── how much of a session the log holds ──────────────────────────────────────────────────
COVER_OPEN, COVER_CLOSE = dt.time(9, 15), dt.time(15, 30)
COVER_TOL = 180.0        # a reading stands for 3 min: the nearest chain steps 60-120 s in a healthy log
COVER_HOLE = 300.0       # a silence this long is named on the page
_COVER: dict = {}        # "CODE_YYYYMMDD" -> {"sig": [...], ...}; finished days, kept on disk


def session_coverage(stamps: list, day: dt.date, upto: dt.datetime | None = None,
                     tol: float = COVER_TOL) -> dict:
    """Share of the 09:15-15:30 session the readings cover. Every silence longer than `tol`
    (between two readings, from the open to the first, from the last to the close) loses
    its length less `tol`. `upto` grades a session still running against the time elapsed.
    Returns {pct, n, first, last, holes:[[HH:MM, HH:MM, minutes]]}; pct is None before the open."""
    a = dt.datetime.combine(day, COVER_OPEN)
    b = dt.datetime.combine(day, COVER_CLOSE)
    if upto is not None:
        b = min(b, upto)
    out = {"pct": None, "n": 0, "first": None, "last": None, "holes": []}
    span = (b - a).total_seconds()
    if span <= 0:
        return out
    ts = []
    for t in sorted(set(stamps)):
        try:
            x = dt.datetime.fromisoformat(str(t)[:19])
        except ValueError:
            continue
        if x.date() == day and a <= x <= b:
            ts.append(x)
    out["n"] = len(ts)
    if not ts:
        out["pct"] = 0.0
        out["holes"] = [[f"{a:%H:%M}", f"{b:%H:%M}", round(span / 60)]]
        return out
    out["first"], out["last"] = f"{ts[0]:%H:%M}", f"{ts[-1]:%H:%M}"
    lost = 0.0
    edges = [a] + ts + [b]
    runs = []                    # [start, end]; silences split by one lone reading are one stretch
    for x, y in zip(edges, edges[1:]):
        gap = (y - x).total_seconds()
        if gap > tol:
            lost += gap - tol
            if gap >= COVER_HOLE:
                if runs and runs[-1][1] == x:
                    runs[-1][1] = y
                else:
                    runs.append([x, y])
    out["holes"] = [[f"{x:%H:%M}", f"{y:%H:%M}", round((y - x).total_seconds() / 60)]
                    for x, y in runs]
    out["pct"] = round(100.0 * max(0.0, 1.0 - lost / span), 1)
    return out


def _densest_stamps(rows: list) -> list:
    by: dict = {}
    for r in rows:
        if r.get("e") and r.get("t"):
            by.setdefault(r["e"], set()).add(r["t"])
    return sorted(max(by.values(), key=len)) if by else []


def day_coverage(code: str, day: dt.date, now: dt.datetime | None = None) -> dict:
    """Coverage of one logged session, graded on its most-read expiry (the nearest one,
    polled every 60 s). A finished day is worked out once and kept in coverage.json, so
    the session list does not re-read every old log; today is graded against the clock."""
    now = now or _now()
    path = _path("chain", code, day)
    if day >= now.date():
        return session_coverage(_densest_stamps(_rows(path)), day, upto=now)
    try:
        f = path if path.exists() else path.with_suffix(".jsonl.gz")
        st_ = f.stat()
        sig = [f.name, st_.st_size]
    except OSError:
        return session_coverage([], day)
    key = f"{code}_{day:%Y%m%d}"
    store = DATA_DIR / "coverage.json"
    if not _COVER:
        try:
            _COVER.update(json.loads(store.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    hit = _COVER.get(key)
    if not (hit and hit.get("sig") == sig):
        # another process (index_fno_fyers' import) may have graded it since this one
        # loaded the store: read it again before parsing a whole log
        try:
            disk = json.loads(store.read_text(encoding="utf-8"))
            if key in disk:
                _COVER[key] = hit = disk[key]
        except (OSError, ValueError):
            pass
    if hit and hit.get("sig") == sig and hit.get("tol") == COVER_TOL and "src" in hit:
        return hit
    rows = im._load_jsonl(path)
    cov = session_coverage(_densest_stamps(rows), day)
    cov["sig"], cov["tol"] = sig, COVER_TOL
    # 'fyers' = a day imported from Tradebot's capture (index_fno_fyers), named in the list
    cov["src"] = "fyers" if rows and all(r.get("src") == "fyers" for r in rows) else "nse"
    _COVER[key] = cov
    try:
        tmp = store.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(_COVER), encoding="utf-8")
        os.replace(tmp, store)
    except OSError:
        pass
    return cov


def coverage_note(cov: dict, live: bool = False) -> str:
    """One line under the session picker: what share is there and which stretches are not."""
    if cov.get("pct") is None:
        return ""
    holes = sorted(cov.get("holes") or [], key=lambda h: -h[2])
    head = (f"📼 Captured **{cov['pct']:.0f}%** of the session{' so far' if live else ''} "
            f"— {cov['n']} readings of the nearest expiry"
            + (f", {cov['first']} to {cov['last']}" if cov.get("first") else ""))
    if not holes:
        return head + ". No silence of 5 minutes or more."
    txt = ", ".join(f"{h[0]}–{h[1]} ({h[2]} min)" for h in holes[:5])
    more = f" and {len(holes) - 5} more" if len(holes) > 5 else ""
    return (head + f". **Not captured:** {txt}{more}. A block that falls in such a stretch "
            "shows the whole silence as one step — its change is real but its timing inside "
            "the gap is unknown.")


_EXPS: dict = {}         # path -> (mtime, size, sorted expiries)
_EXPS_DISK: dict = {}    # "CODE_YYYYMMDD" -> {"sig": [name, size], "e": [...]}; finished days
EXPS_FILE = "expiries.json"


def logged_expiries(code: str, day: dt.date) -> list:
    """The expiries a day's log holds. Cached by the file's mtime/size: prev_expiry asks this
    of EVERY logged day on each redraw, and through _rows (8 files kept) a monthly cycle's
    ~20 logs would be parsed again every 15 s."""
    path = _path("chain", code, day)
    try:
        st_ = path.stat() if path.exists() else path.with_suffix(".jsonl.gz").stat()
        sig = (st_.st_mtime, st_.st_size)
    except OSError:
        return []
    hit = _EXPS.get(path)
    if hit and hit[0] == sig:
        return hit[1]
    # finished days also on disk (expiries.json): ~110 imported sessions a code made every
    # restart re-parse each old log here — prev_expiry / opt_sessions ask of EVERY day
    past = day < _now().date()
    key, dsig = f"{code}_{day:%Y%m%d}", [path.name, sig[1]]
    if past:
        if _EXPS_DISK.get("_dir") != str(DATA_DIR):     # another folder (tests): its own file
            _EXPS_DISK.clear()
            try:
                _EXPS_DISK.update(json.loads((DATA_DIR / EXPS_FILE).read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
            _EXPS_DISK["_dir"] = str(DATA_DIR)
        d = _EXPS_DISK.get(key)
        if not (d and d.get("sig") == dsig):         # written since by another process?
            try:
                d = json.loads((DATA_DIR / EXPS_FILE).read_text(encoding="utf-8")).get(key)
                if d:
                    _EXPS_DISK[key] = d
            except (OSError, ValueError):
                d = None
        if d and d.get("sig") == dsig:
            _EXPS[path] = (sig, d["e"])
            return d["e"]
    rows = _rows(path) if day == _now().date() else im._load_jsonl(path)
    out = sorted({r.get("e") for r in rows if r.get("e")})
    _EXPS[path] = (sig, out)
    if past and out:
        _EXPS_DISK[key] = {"sig": dsig, "e": out}
        try:
            tmp = (DATA_DIR / EXPS_FILE).with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(_EXPS_DISK), encoding="utf-8")
            os.replace(tmp, DATA_DIR / EXPS_FILE)
        except OSError:
            pass
    return out


def compress_old_logs(today: dt.date | None = None) -> int:
    """gzip finished days (verified read-back before the plain file goes)."""
    import gzip
    import re
    today = today or _now().date()
    n = 0
    for f in DATA_DIR.glob("*_????????.jsonl"):
        m = re.search(r"_(\d{8})\.jsonl$", f.name)
        if not m or dt.datetime.strptime(m.group(1), "%Y%m%d").date() >= today:
            continue
        gz = f.with_suffix(".jsonl.gz")
        try:
            raw = f.read_bytes()
            with gzip.open(gz, "wb") as out:
                out.write(raw)
            with gzip.open(gz, "rb") as back:
                if back.read() != raw:
                    gz.unlink()
                    continue
            f.unlink()
            n += 1
        except OSError:
            continue
    return n


# ── analytics ─────────────────────────────────────────────────────────────────────────
BASE_RUN = 5              # readings in a row a 'yesterday OI' must hold to be believed


def settle_base(seq) -> float | None:
    """Yesterday's OI out of one strike-side's (OI − change) readings, oldest first. It is one
    number, but NSE can serve two versions of it at the open (1 Dec 2026, 09:19-09:24, all four
    indices: the 26,000 call flipped 273,238 / 159,464 four times). The most recent value that
    held BASE_RUN readings in a row; until one has, the most frequent (ties: the newest); None
    (leave the readings alone) when no value repeats."""
    v = [round(x, 3) for x in seq if x is not None and x == x]    # 70,772.3076923 is one value
    if not v:
        return None
    run, best = 0, None
    for i, x in enumerate(v):
        run = run + 1 if i and x == v[i - 1] else 1
        if run >= BASE_RUN:
            best = x
    if best is not None:
        return best
    n: dict = {}
    for i, x in enumerate(v):
        n[x] = (n.get(x, (0, 0))[0] + 1, i)
    x = max(n, key=lambda k: n[k])
    return x if n[x][0] > 1 or len(n) == 1 else None      # nothing ever repeated: unknown


FLIP_SHARE = 0.20         # of the strike-sides must show two figures: then it is the FEED


def settle_all(seqs: dict) -> dict:
    """{key: yesterday's OI, or None = leave alone} for a whole chain. Two figures on much of
    the chain is NSE serving two versions (settle_base). On a few strikes alone it is not: a
    NEWLY LISTED strike is served with no OI change, so its 'yesterday' tracks its OI — checked
    against the evening files (9-30 Nov 2026) the truth there is 0, and believing the newest
    held figure was wrong 22 times of 31. Such a strike gets 0 if 0 was ever served, else it
    is left as NSE gives it."""
    s = {k: [round(x, 3) for x in v if x is not None and x == x] for k, v in seqs.items()}
    many = {k for k, v in s.items() if len(set(v)) > 1}
    flip = len(many) > FLIP_SHARE * max(sum(bool(v) for v in s.values()), 1)
    return {k: (None if not v else v[-1] if k not in many else settle_base(v) if flip
                else 0.0 if 0.0 in v else None) for k, v in s.items()}


_TRUTH: dict = {}


def base_truth(code: str, day: dt.date, expiry: str) -> dict:
    """{(K, side): yesterday's official OI in contracts} from the PREVIOUS session's evening
    file; {} until it is in. A found file is kept, a miss is asked again after 30 minutes."""
    key = (code, day, expiry)
    hit = _TRUTH.get(key)
    if hit and (hit[0] or time.time() - hit[1] < 1800):
        return hit[0]
    out: dict = {}
    try:
        ps = prev_session(code, day)
        lot = LOT_FALLBACK.get(code)
        if ps and lot:
            out = {k: v[0] / lot for k, v in (opt_official(code, ps).get(expiry) or {}).items()}
    except Exception:                                        # noqa: BLE001
        out = {}
    _TRUTH[key] = (out, time.time())
    return out


def session_bases(rows: list, truth: dict | None = None) -> tuple:
    """({(K, side): yesterday's OI}, unsettled). Point in time: only `rows`. An official
    figure is used only when it EQUALS a value NSE served for that strike, and only when that
    is so for TIE_SHARE of the strikes (else it is another session's file). unsettled = more
    than a fifth of the strike-sides changed their figure within the last BASE_RUN readings."""
    seq: dict = {}
    for r in rows or []:
        for k in r.get("k") or []:
            if len(k) < 1 + 2 * NF:
                continue
            for side, off in (("CE", 1), ("PE", 1 + NF)):
                oi, doi = k[off + 2], k[off + 3]
                if oi is not None and doi is not None:
                    seq.setdefault((float(k[0]), side), []).append(oi - doi)
    base = settle_all(seq)
    if truth:
        chk = [k for k in seq if k in truth and truth[k] > 0]
        hit = [k for k in chk if any(abs(x - truth[k]) < 0.5 for x in seq[k])]
        if len(chk) >= TIE_MIN and len(hit) >= TIE_SHARE * len(chk):
            base.update({k: next(x for x in seq[k] if abs(x - truth[k]) < 0.5) for k in hit})
            return base, False
    moved = [len({round(x, 3) for x in v[-BASE_RUN:]}) > 1 for v in seq.values()]
    return base, bool(moved) and sum(moved) > FLIP_SHARE * len(moved)


def rebase_row(row: dict | None, base: dict) -> dict | None:
    """The row with every OI change counted from `base` (a copy when anything differs)."""
    if not row or not base:
        return row
    ks, dirty = [], False
    for k in row.get("k") or []:
        k2 = k
        if len(k) >= 1 + 2 * NF:
            for side, off in (("CE", 1), ("PE", 1 + NF)):
                oi, doi, b = k[off + 2], k[off + 3], base.get((float(k[0]), side))
                if oi is not None and doi is not None and b is not None and \
                        abs(oi - doi - b) > 0.5:
                    k2 = list(k2)
                    k2[off + 3] = oi - b
                    dirty = True
        ks.append(k2)
    return dict(row, k=ks) if dirty else row


def steady_rows(rows: list, truth: dict | None = None) -> tuple:
    """(rows on one 'yesterday's OI' per strike, bases, unsettled)."""
    base, unsettled = session_bases(rows, truth)
    return [rebase_row(r, base) for r in rows or []], base, unsettled


def frame(rows: list) -> pd.DataFrame:
    """Log rows -> long frame: t, u (spot), a (row ATM), K, side, *FIELDS."""
    recs = []
    for r in rows:
        try:
            t = pd.Timestamp(r["t"])
        except Exception:                                    # noqa: BLE001
            continue
        u, a = r.get("u"), r.get("a")
        mv = {float(x[0]): (x[1], x[2]) for x in r.get("v") or [] if len(x) >= 3}
        has = "v" in r
        for k in r.get("k") or []:
            if len(k) < 1 + 2 * NF:
                continue
            K = float(k[0])
            for j, (side, off) in enumerate((("CE", 1), ("PE", 1 + NF))):
                v = k[off:off + NF]
                if v[2] is None:
                    continue
                ivm = mv.get(K, (None, None))[j] if has else v[5]
                recs.append((t, u, a, K, side, *v, ivm))
    df = pd.DataFrame(recs, columns=["t", "u", "a", "K", "side", *FIELDS, "IV"])
    for c in (*FIELDS, "IV"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # one 'yesterday's OI' per strike-side, whoever built the rows (see settle_base)
    b = (df["oi"] - df["doi"]).round(3)
    many = b.groupby([df["side"], df["K"]]).transform("nunique") > 1
    if many.any():
        w = df.assign(b=b).sort_values("t", kind="stable")
        pick = settle_all({k: g["b"].tolist() for k, g in w.groupby(["side", "K"])})
        for k, g in w[many.reindex(w.index)].groupby(["side", "K"]):
            x = pick[k]
            if x is None:
                continue
            ok = g["b"].notna()
            df.loc[g.index[ok], "doi"] = g.loc[ok, "oi"] - x
    return df


def row_sides(row: dict) -> tuple:
    """A compact log row -> ({K: dict(field=value)} for CE, same for PE). Each side also gets
    'miv' (our parity-forward IV) when the row carries it, and 'IV' = the IV every reader
    should use: ours if this row has the model at all, else NSE's (rows logged before the
    model existed). Never a mix within one row, so a change in IV compares like with like
    when both rows share the source (see iv_source)."""
    ce, pe = {}, {}
    mv = {float(x[0]): (x[1], x[2]) for x in row.get("v") or [] if len(x) >= 3}
    has = "v" in row
    for k in row.get("k") or []:
        if len(k) < 1 + 2 * NF:
            continue
        a, b = k[1:1 + NF], k[1 + NF:1 + 2 * NF]
        K = float(k[0])
        m = mv.get(K, (None, None))
        if a[2] is not None:
            ce[K] = dict(zip(FIELDS, a), miv=m[0])
            ce[K]["IV"] = m[0] if has else ce[K]["iv"]
        if b[2] is not None:
            pe[K] = dict(zip(FIELDS, b), miv=m[1])
            pe[K]["IV"] = m[1] if has else pe[K]["iv"]
    return ce, pe


def iv_source(row: dict | None) -> str:
    return "model" if row and "v" in row else "nse"


BASE_SCAN = 150          # readings scanned for each strike's first valid IV (~75-150 min)


def baseline_iv(rows: list, strikes=None, step: float | None = None) -> dict:
    """{"CE": {K: iv}, "PE": {K: iv}, "atm": iv} — each strike's FIRST reading of the day that
    has an IV, not simply the day's first reading. At a gap open the first readings carry no
    IV on illiquid strikes (no trade yet: 5 Nov 2026, Fin Nifty ATM untraded until 09:28), so
    'change since the first reading' would be blank all day. Model and NSE-sourced rows are
    never mixed: only rows of the same source as the LAST row count."""
    out = {"CE": {}, "PE": {}, "atm": None}
    if not rows:
        return out
    src = iv_source(rows[-1])
    want = set(strikes) if strikes is not None else None
    for r in rows[:BASE_SCAN]:
        if iv_source(r) != src:
            continue
        ce, pe = row_sides(r)
        for side, d in (("CE", ce), ("PE", pe)):
            for K, x in d.items():
                if x.get("IV") and K not in out[side] and (want is None or K in want):
                    out[side][K] = x["IV"]
        if out["atm"] is None:
            a = grid_atm(r, step)
            ivs = [x for x in ((ce.get(a) or {}).get("IV"), (pe.get(a) or {}).get("IV")) if x]
            if ivs:
                out["atm"] = float(np.mean(ivs))
        if want is not None and out["atm"] is not None and all(
                K in out["CE"] and K in out["PE"] for K in want):
            break
    return out


def premium_read(side: str, chg, doi) -> str | None:
    """What most sites print: premium change x OI change (vs yesterday's close)."""
    if chg is None or doi is None or doi == 0 or chg == 0:
        return None
    if doi > 0:
        q = "long build" if chg > 0 else "writing"
    else:
        q = "short covering" if chg > 0 else "long unwind"
    return q


_BULL = {"CE": ("long build", "short covering", "buyers adding", "writers covering"),
         "PE": ("writing", "long unwind", "writers adding", "buyers exiting")}


def iv_read(d_oi, d_iv, oi_now, band: float = IV_BAND, floor: float = OI_FLOOR) -> str | None:
    """OI change vs NSE's IV change, both since the first reading today. More contracts AND
    richer volatility = someone paying up (buyers); more contracts at cheaper volatility =
    someone supplying (writers). A move inside the band is not called."""
    if d_oi is None or d_iv is None or not oi_now or np.isnan(d_oi) or np.isnan(d_iv):
        return None
    if abs(d_oi) < floor * max(oi_now, 1.0):
        return "little change"
    if abs(d_iv) < band:
        return "unclear"
    if d_oi > 0:
        return "buyers adding" if d_iv > 0 else "writers adding"
    return "writers covering" if d_iv > 0 else "buyers exiting"


def lean(side: str, word: str | None) -> str:
    if not word or word in ("little change", "unclear"):
        return "⚪"
    if side == "CE":
        return "🟢" if word in _BULL["CE"] else "🔴"
    return "🟢" if word in _BULL["PE"] else "🔴"


def ladder(latest: dict, first: dict | None, strikes: list, mode: str = "iv",
           atm=None, base: dict | None = None) -> pd.DataFrame:
    """The 17-strike table: calls left, strike, puts right. Numeric columns are float (a
    missing value is NaN, never None — None printed as the word 'None' on the page).
    `base` = baseline_iv(): each strike's first valid IV; without it, the first row's."""
    ce, pe = row_sides(latest)
    ce0, pe0 = row_sides(first) if first else ({}, {})
    same_src = first is not None and iv_source(first) == iv_source(latest)
    ivb = base
    if ivb is None and same_src:
        ivb = {"CE": {k: v["IV"] for k, v in ce0.items() if v.get("IV")},
               "PE": {k: v["IV"] for k, v in pe0.items() if v.get("IV")}}
    ivb = ivb or {"CE": {}, "PE": {}}
    atm = latest.get("a") if atm is None else atm
    out = []
    for K in strikes:
        rec = {"Strike": K, "atm": K == atm}
        for side, cur, base in (("CE", ce, ce0), ("PE", pe, pe0)):
            d = cur.get(K) or {}
            b = base.get(K) or {}
            ltp, chg = d.get("ltp"), d.get("chg")
            prev = (ltp - chg) if ltp is not None and chg is not None else None
            b_iv = ivb[side].get(K)
            div = (d["IV"] - b_iv) if d.get("IV") and b_iv else None
            d_oi = (d["oi"] - b["oi"]) if d.get("oi") is not None and b.get("oi") is not None \
                else None
            if mode == "iv":
                w = iv_read(d_oi, div, d.get("oi"))
            else:                    # no trade today = the premium change is not today's
                w = premium_read(side, chg, d.get("doi")) if (d.get("vol") or 0) > 0 else None
            rec.update({
                f"{side} read": (f"{lean(side, w)} {w}" if w else "—"),
                f"{side} ΔOI": d.get("doi"), f"{side} OI": d.get("oi"),
                f"{side} ΔOI since first": d_oi,
                f"{side} Volume": d.get("vol"), f"{side} IV": d.get("IV"),
                f"{side} ΔIV": div, f"{side} LTP": ltp,
                f"{side} Chg %": (chg / prev * 100) if prev and prev > 0 else None})
        out.append(rec)
    df = pd.DataFrame(out)
    for c in df.columns:
        if c not in ("Strike", "atm") and not c.endswith("read"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def walls(latest: dict, strikes: list | None = None) -> dict:
    ce, pe = row_sides(latest)
    if strikes is not None:
        ce = {k: v for k, v in ce.items() if k in strikes}
        pe = {k: v for k, v in pe.items() if k in strikes}
    top = lambda d, f: max(d, key=lambda k: d[k].get(f) or 0) if d else None  # noqa: E731
    return dict(ce_oi=top(ce, "oi"), pe_oi=top(pe, "oi"),
                ce_add=top(ce, "doi"), pe_add=top(pe, "doi"))


def grid_atm(row: dict | None, step: float | None):
    """ATM on the chosen strike grid: the grid strike nearest the index, from strikes that
    have both a call and a put in this row. step None = NSE's listed ATM (row['a'])."""
    if not row:
        return None
    if not step:
        return row.get("a")
    ce, pe = row_sides(row)
    return pick_atm(grid(set(ce) & set(pe), step), row.get("u"))


def headline(latest: dict, first: dict | None, strikes: list, step: float | None = None) -> dict:
    """Header numbers for the selected expiry (ATM on the chosen strike grid)."""
    ce, pe = row_sides(latest)
    atm, u = grid_atm(latest, step), latest.get("u")
    c, p = ce.get(atm) or {}, pe.get(atm) or {}
    cp, pp = _px(c), _px(p)
    straddle = (cp + pp) if cp and pp else None
    # the model's forward (median over 7 strikes) when the row has it, else this strike's
    fwd = latest.get("F") or ((atm + cp - pp) if straddle else None)
    ivs = [x for x in (c.get("IV"), p.get("IV")) if x]
    atm_iv = float(np.mean(ivs)) if ivs else None
    atm_iv0 = None
    if first and iv_source(first) == iv_source(latest):
        c0, p0 = row_sides(first)
        a0 = grid_atm(first, step)
        iv0 = [x for x in ((c0.get(a0) or {}).get("IV"), (p0.get(a0) or {}).get("IV")) if x]
        atm_iv0 = float(np.mean(iv0)) if iv0 else None
    band_ce = sum((ce.get(k) or {}).get("oi") or 0 for k in strikes)
    band_pe = sum((pe.get(k) or {}).get("oi") or 0 for k in strikes)
    tc = latest.get("tc") or [None] * 4
    ks = sorted(strikes)
    skew = None
    if len(ks) >= 9 and atm in ks:
        i = ks.index(atm)
        lo, hi = ks[max(0, i - 4)], ks[min(len(ks) - 1, i + 4)]
        pv, cv = (pe.get(lo) or {}).get("IV"), (ce.get(hi) or {}).get("IV")
        skew = (pv - cv) if pv and cv else None
    return dict(
        spot=u, atm=atm, straddle=straddle, move_pct=(straddle / u * 100) if straddle and u else None,
        fwd=fwd, atm_iv=atm_iv, atm_iv0=atm_iv0, skew=skew,
        pcr_band=(band_pe / band_ce) if band_ce else None,
        pcr_all=(tc[2] / tc[0]) if tc[0] and tc[2] is not None else None,
        mp=latest.get("mp"), **walls(latest, strikes))


SERIES_QUORUM = 0.9      # share of the window's strikes a reading needs to be plotted


def session_series(df: pd.DataFrame, rows: list, strikes: list, lot: int | None,
                   base: str = "yday", step: float | None = None) -> pd.DataFrame:
    """Per reading, over the SAME strikes all session (the window on screen), so a line moves
    only when positions move — not when the ATM drifts and different strikes enter the sum.

    base 'yday': OI change since yesterday's close (NSE's changeinOpenInterest).
    base 'first': OI change since today's first reading of that strike.
    ₹ Cr = contracts x lot x spot at that reading / 1e7 (exposure, not premium)."""
    if df.empty:
        return pd.DataFrame()
    w = df[df["K"].isin(strikes)].copy()
    if base == "first":
        first_oi = w.sort_values("t").groupby(["side", "K"])["oi"].transform("first")
        w["chg_"] = w["oi"] - first_oi
    else:
        w["chg_"] = w["doi"]
    need = SERIES_QUORUM * len(strikes)
    g = w.groupby(["t", "side"])
    n = g["K"].nunique().unstack()
    s = g["chg_"].sum().unstack()
    oi = g["oi"].sum().unstack()
    for c in ("CE", "PE"):
        for x in (n, s, oi):
            if c not in x:
                x[c] = np.nan
    ok = (n["CE"] >= need) & (n["PE"] >= need)
    spot = df.groupby("t")["u"].first()
    # ONE index level for the whole session (the first reading's): with the live level a
    # 1% index move alone moved every ₹ line 1% with no position changing
    s0 = spot.dropna().iloc[0] if spot.notna().any() else None
    mult = (lot * s0 / 1e7) if lot and s0 else 1.0
    out = pd.DataFrame({
        "spot": spot,
        "calls": (s["CE"] * mult).where(ok), "puts": (s["PE"] * mult).where(ok),
        "pcr_band": (oi["PE"] / oi["CE"]).where(ok)})
    out["calls − puts"] = out["calls"] - out["puts"]
    meta = {pd.Timestamp(r["t"]): r for r in rows if r.get("t")}
    tc = pd.Series({t: (r.get("tc") or [None] * 4) for t, r in meta.items()}, dtype=object)
    out["pcr_all"] = [((tc[t][2] / tc[t][0]) if t in tc and tc[t][0] and tc[t][2] is not None
                       else np.nan) for t in out.index]
    out["max pain"] = [meta[t].get("mp") if t in meta else np.nan for t in out.index]
    # ATM straddle and ATM IV at EACH reading's own ATM (what a desk calls "the ATM"), on the
    # chosen strike grid
    if step:
        G = np.array(sorted({k for k in df["K"].unique() if on_grid(k, step)}), float)
        if len(G):
            uu = df["u"].to_numpy(float)
            idx = np.abs(G[None, :] - uu[:, None]).argmin(axis=1)
            ga = G[idx]
            a = df[df["K"].to_numpy(float) == ga]
        else:
            a = df[df["K"] == df["a"]]
    else:
        a = df[df["K"] == df["a"]]
    a = a.assign(px=[(bb + aa) / 2 if (bb and aa and aa >= bb and
                                        (aa - bb) <= max(0.10, MID_MAX_SPREAD * (aa + bb) / 2))
                     else l for bb, aa, l in zip(a["bid"].fillna(0), a["ask"].fillna(0),
                                                  a["ltp"])])
    piv = a.pivot_table(index="t", columns="side", values=["px", "IV"], aggfunc="first")
    if ("px", "CE") in piv and ("px", "PE") in piv:
        out["straddle"] = piv[("px", "CE")] + piv[("px", "PE")]
    else:
        out["straddle"] = np.nan
    ivc = [piv[("IV", c)] for c in ("CE", "PE") if ("IV", c) in piv]
    out["atm iv"] = pd.concat(ivc, axis=1).mean(axis=1) if ivc else np.nan
    return out.sort_index()


# ── strike buckets: Best / Better / Good (user, 7 Nov 2026) ──────────────────────────────
# The Index Management idea (Top 10 / Next 10 / Rest 30) applied to strikes, by DISTANCE FROM
# THE MONEY on the ladder on screen: of the 16 strikes around ATM, the nearest 3 either side
# are Best (with ATM itself), the next 2 either side Better, the outer 3 either side Good.
# Steps are counted on the chosen strike gap (100 pts by default), so Best = ATM +-300 on
# Nifty. Wider ladders put everything past step 5 in Good.
BUCKETS = (("Best", 0, 3), ("Better", 4, 5), ("Good", 6, 10 ** 6))
BUCKET_NAMES = tuple(b[0] for b in BUCKETS)
BUCKET_COLOR = {"Best": "#f5b041", "Better": "#3a8dde", "Good": "#9aa4b2"}
BUCKET_LEAN_BAND = 0.10  # calls vs puts added within 10% of each other = "balanced"


AUTO_GAPS = (100, 200)   # round grids the 'auto' gap chooses from (200 x 8 stays inside the log)
AUTO_SCAN = 30           # readings scanned from the open for a computable straddle


def straddle_move(row: dict | None) -> float | None:
    """ATM straddle on the 100-pt grid as % of the index, or None when either side has not
    traded today (14% of Fin Nifty mornings at 09:20 in the archive)."""
    if not row or not row.get("u"):
        return None
    ce, pe = row_sides(row)
    a = pick_atm(grid(set(ce) & set(pe), 100), row["u"])
    c, p = _px(ce.get(a)), _px(pe.get(a))
    return (c + p) / row["u"] * 100 if c and p else None


def auto_gap(rows: list, latest: dict | None = None) -> tuple:
    """(gap, expected move %, why). 100 points — where Nifty / Fin / Midcap OI sits — unless 8
    strikes of 100 do not reach the move the ATM straddle prices; then 200.

    Measured on 87 sessions (Tradebot archive, 09:20): with 100 points the whole 17-strike
    ladder sat INSIDE the priced move on Bank Nifty from 3 sessions to expiry (Good reached
    0.5-1.0x the straddle's move, Best 0.2-0.4x), so its 'Good' bucket was not the wings. The
    rule keeps 100 for Nifty, Fin and Midcap at every expiry and moves Bank Nifty to 200 only
    there. Decided from the session's FIRST computable straddle, so the buckets never change
    mid-session; 100 when none is computable."""
    for r in (rows or [])[:AUTO_SCAN] or ([latest] if latest else []):
        em = straddle_move(r)
        if em:
            u = r["u"]
            for g in AUTO_GAPS:
                if BAND * g / u * 100 >= em:
                    return g, em, f"8 × {g} pts reaches the ±{em:.2f}% the straddle prices"
            g = AUTO_GAPS[-1]
            return g, em, f"widest allowed; the straddle prices ±{em:.2f}%"
    return AUTO_GAPS[0], None, "no straddle computable yet (ATM untraded) — 100 by default"


def bucket_map(strikes: list, center) -> dict:
    """{K: bucket} by steps from `center` (the ladder's middle strike). Membership is fixed for
    the session by the ladder, like the strike lines: a wall moving from Good to Best as the
    index drifts would otherwise move a bucket's line with no position changing."""
    ks = sorted(strikes)
    if not ks:
        return {}
    c = center if center in ks else pick_atm(ks, center if center is not None else ks[len(ks) // 2])
    i = ks.index(c)
    out = {}
    for j, K in enumerate(ks):
        d = abs(j - i)
        out[K] = next(name for name, lo, hi in BUCKETS if lo <= d <= hi)
    return out


DRILL_CUSHION = 2   # strikes the Best drill keeps beyond the strike nearest the day's extreme


def drill_strikes(bmap: dict, pick: str, levels) -> tuple:
    """(strikes, added) for the bucket drill-down. The buckets stay fixed at the 09:15 open
    (bucket_map), but the Best drill-down always keeps DRILL_CUSHION ladder strikes beyond the
    strike nearest the day's low (and high), adding them from Better / Good when Best runs out
    (user, 23 Nov 2026: Nifty centre 25,900, Best 25,600-26,200, index 25,360 — the money was
    in strikes the drill did not show; and near 25,700, one strike inside the edge, the drill
    showed only 25,600 under the money).

    So it fires BEFORE the edge breaks: a low nearest 25,700 adds 25,500 / 25,400; a low of
    25,760 (nearest 25,800, two Best strikes below) adds nothing. When it fires, the whole
    Better run on that side comes in at least. A low midway between two strikes counts the
    outer one as nearest (more cushion). `levels` = the index readings so far (rewound with
    the timer): the day's low / high decide it, so a strike once added stays for the session
    — no flicker as the index wobbles near the edge. Both sides when the day reached both.
    Never past the ladder (strikes outside it have no states). Other buckets: unchanged."""
    ks = sorted(k for k, b in bmap.items() if b == pick)
    if pick != "Best" or not ks:
        return ks, []
    lv = pd.to_numeric(pd.Series(list(levels) if levels is not None else [], dtype=object),
                       errors="coerce")
    lv = lv[np.isfinite(lv)]
    if lv.empty:
        return ks, []
    lo, hi = float(lv.min()), float(lv.max())
    ladder = sorted(bmap)
    add = []
    # low side: ties go to the LOWER strike; high side: to the HIGHER
    i = ladder.index(min(ladder, key=lambda k: (abs(k - lo), k)))
    floor_k = ladder[max(0, i - DRILL_CUSHION)]
    if floor_k < ks[0]:
        floor_k = min([floor_k] + [k for k in ladder if k < ks[0] and bmap[k] == "Better"])
        add += [k for k in ladder if floor_k <= k < ks[0]]
    j = ladder.index(min(ladder, key=lambda k: (abs(k - hi), -k)))
    cap_k = ladder[min(len(ladder) - 1, j + DRILL_CUSHION)]
    if cap_k > ks[-1]:
        cap_k = max([cap_k] + [k for k in ladder if k > ks[-1] and bmap[k] == "Better"])
        add += [k for k in ladder if ks[-1] < k <= cap_k]
    add = sorted(set(add))
    return sorted(set(ks) | set(add)), add


def _lean(calls_add, puts_add) -> str:
    """Which side added more contracts today. Words, not arrows: index option writers
    dominate, so 'put side heavier' is usually read as support, but Tradebot's tests found
    no edge in any of it (walls follow price; crossovers mildly contrarian)."""
    if calls_add is None or puts_add is None or (not calls_add and not puts_add):
        return "—"
    big = max(abs(calls_add), abs(puts_add))
    if big and abs(calls_add - puts_add) <= BUCKET_LEAN_BAND * big:
        return "⚪ balanced"
    return "🟢 put side heavier" if puts_add > calls_add else "🔴 call side heavier"


def _ranges(ks: list, center) -> str:
    """'24,000–24,100 · 24,900–25,000 (4)': a bucket away from the money is two runs of
    strikes, one below and one above it; one 'low–high' would claim the strikes between."""
    lo = [k for k in ks if center is not None and k < center]
    hi = [k for k in ks if center is None or k >= center]
    part = lambda xs: (f"{xs[0]:,.0f}" if len(xs) == 1 else f"{xs[0]:,.0f}–{xs[-1]:,.0f}")  # noqa: E731
    runs = [part(x) for x in (lo, hi) if x]
    if len(runs) == 2 and lo[-1] < center <= hi[0] and (center in ks):
        runs = [part(sorted(ks))]                  # one unbroken run through the money
    return " · ".join(runs) + f" ({len(ks)})"


def spot_vs_buckets(spot, bmap: dict) -> dict:
    """{bucket: 'where the index is from this bucket'} for the table's index column.

    The buckets are fixed at the 09:15 open; the index is not. Exactly one bucket is 'here' —
    the one holding the ladder strike NEAREST the index (so the half-way point between two
    buckets is never claimed by both). The others say how far the index must travel to reach
    their nearest strike. Past the outermost strike by more than half a step, no bucket holds
    it and Good says so: the morning ladder no longer covers the money."""
    ks = sorted(bmap)
    if not ks or spot is None or not np.isfinite(spot):
        return {b: "—" for b in set(bmap.values())}
    steps = np.diff(ks)
    half = (float(steps[steps > 0].min()) if (steps > 0).any() else 0.0) / 2
    near = min(ks, key=lambda k: (abs(k - spot), k))
    off = spot < ks[0] - half or spot > ks[-1] + half
    here = None if off else bmap[near]
    out = {}
    for name in BUCKET_NAMES:
        mine = [k for k in ks if bmap[k] == name]
        if not mine:
            continue
        if name == here:
            out[name] = "◀ index here"
            continue
        k = min(mine, key=lambda x: (abs(x - spot), x))
        d = k - spot
        txt = f"{abs(d):,.0f} pts {'up' if d > 0 else 'down'} to {k:,.0f} ({abs(d) / spot * 100:.1f}%)"
        if off and name == "Good":
            txt = (f"⚠ index past the ladder — {abs(d):,.0f} pts "
                   f"{'above' if d < 0 else 'below'} {k:,.0f}")
        out[name] = txt
    return out


def bucket_table(latest: dict, first: dict | None, bmap: dict, lot: int | None) -> pd.DataFrame:
    """One row per bucket: OI, change today and since the first reading, PCR, volume, ₹."""
    ce, pe = row_sides(latest)
    best = sorted(k for k, b in bmap.items() if b == "Best")
    center_k = best[len(best) // 2] if best else None
    ce0, pe0 = row_sides(first) if first else ({}, {})
    # the FIRST reading's index level, as bucket_series / session_series use: with the live
    # level the table's ₹ and the line's last point disagreed by the day's index move
    # (5 Nov Nifty Best -78,435 vs -77,744 Cr)
    u = (first or {}).get("u") or latest.get("u")
    where = spot_vs_buckets(latest.get("u"), bmap)
    now_u = latest.get("u")
    rows = []
    for name in BUCKET_NAMES:
        ks = sorted(k for k, b in bmap.items() if b == name)
        if not ks:
            continue
        def tot(d, f, keys=ks):
            vals = [(d.get(k) or {}).get(f) for k in keys]
            vals = [v for v in vals if v is not None]
            return float(sum(vals)) if vals else None
        coi, poi = tot(ce, "oi"), tot(pe, "oi")
        cd, pd_ = tot(ce, "doi"), tot(pe, "doi")
        c0, p0 = tot(ce0, "oi"), tot(pe0, "oi")
        net_cr = ((cd - pd_) * lot * u / 1e7) if lot and u and cd is not None and pd_ is not None \
            else None
        rows.append({
            "Bucket": name, "Strikes": _ranges(ks, center_k),
            "Index now": (f"{now_u:,.2f} · {where.get(name, '—')}" if now_u else "—"),
            "Call OI": coi, "Put OI": poi,
            "PCR": (poi / coi) if coi else None,
            "PCR yday": ((poi - pd_) / (coi - cd)) if coi and cd is not None and pd_ is not None
            and coi - cd else None,
            "Call ΔOI": cd, "Put ΔOI": pd_,
            "Call ΔOI since first": (coi - c0) if first and coi is not None and c0 is not None else None,
            "Put ΔOI since first": (poi - p0) if first and poi is not None and p0 is not None else None,
            "Call volume": tot(ce, "vol"), "Put volume": tot(pe, "vol"),
            "Calls − puts ₹ Cr": net_cr,
            "Today": _lean(cd, pd_)})
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c not in ("Bucket", "Strikes", "Index now", "Today"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


# ── bucket drill-down: what each strike's calls and puts are doing ─────────────────────
_BULL_STATES = {"CE": ("Long build-up", "Short covering"),
                "PE": ("Short build-up", "Long unwinding")}
STATE_NAME = {"long build": "Long build-up", "writing": "Short build-up",
              "short covering": "Short covering", "long unwind": "Long unwinding"}
_IV_WORD = {"buyers adding": "long build", "writers adding": "writing",
            "writers covering": "short covering", "buyers exiting": "long unwind"}
SHORT_WORD = {"Buyers in": "B+", "Writers in": "W+", "Writers out": "W−", "Buyers out": "B−",
              "·": "·", "?": "?"}
PLAIN_STATE = {"Long build-up": "Buyers in", "Short build-up": "Writers in",
               "Short covering": "Writers out", "Long unwinding": "Buyers out",
               "Quiet": "·", "Unclear": "?"}
STATE_CODE = {"Long build-up": "LB", "Short build-up": "SB", "Short covering": "SC",
              "Long unwinding": "LU", "Quiet": "·", "Unclear": "?"}
BLOCK_FLOOR = 0.005      # in a block, an OI change under 0.5% of the strike's OI = quiet
BLOCK_IV_BAND = 0.25     # in a block, a skew-adjusted IV move under this = unclear (vol points)
DRILL_BY = ("premium", "IV")


def iv_pressure(df: pd.DataFrame) -> pd.Series:
    """Per log row: the strike's IV change since its previous reading, with the part the index
    move explains taken out (vol points). Index -> {(t, K, side): value}.

    A fixed strike's IV moves when the index moves even if nobody trades it: the strike slides
    along the smile (index down -> the strike is now relatively higher -> lower IV for a
    downward-sloping smile). Sticky-moneyness: dIV_expected = -slope * dS, slope = dIV/dK of
    the same reading's smile (mean of call and put IV per strike, central differences across
    every logged strike). What is left is pressure: buyers paying up (+) or writers selling
    vol (-). MEASURED (Tradebot archive Jun-Nov 2026, non-expiry days, Best bucket, 15-min
    blocks): it REVERSES next block (rank -0.09 Nifty .. -0.27 Midcap, t -5.7 .. -25), so a
    single block's value is mostly last-trade bounce, not flow. The 9 Nov 'persists on Nifty'
    reading was an expiry-day artefact (whole surface drifting up) and is retracted."""
    if df.empty or "IV" not in df:
        return pd.Series(dtype=float)
    sm = df.groupby(["t", "K"])["IV"].mean().dropna().reset_index().sort_values(["t", "K"])
    parts = []
    for t, g in sm.groupby("t"):
        if len(g) >= 3:
            parts.append(pd.DataFrame({"t": t, "K": g["K"].values,
                                       "slope": np.gradient(g["IV"].values, g["K"].values)}))
    w = df[["t", "K", "side", "IV", "u"]].copy()
    w = w.merge(pd.concat(parts) if parts else pd.DataFrame(columns=["t", "K", "slope"]),
                on=["t", "K"], how="left").sort_values(["side", "K", "t"])
    grp = w.groupby(["side", "K"])
    w["p"] = grp["IV"].diff() + grp["slope"].shift() * grp["u"].diff()
    return w.set_index(["t", "K", "side"])["p"]


def build_state(side: str, d_oi, d_x, oi_now, by: str = "premium",
                floor: float = OI_FLOOR, band: float = IV_BAND) -> tuple:
    """(state, lean) for one strike and side over one stretch of time.

    by='premium' - the sites' reading: OI change x premium change.
        OI up + premium up = Long build-up      OI up + premium down = Short build-up
        OI down + premium up = Short covering   OI down + premium down = Long unwinding
    by='IV' - the same four, with the option's IV change in place of its premium. A
        premium mostly moves with the index (delta) and decays with time (theta, steepest on
        expiry day), so the premium reading largely restates where the index went; IV is what
        is left once both are taken out — paid up = buyers, cheapened = writers.
    lean: +1 bullish for the index, -1 bearish, 0 none. Calls: long build-up / short
    covering = bullish. Puts: the mirror (put writing = bullish, put buying = bearish)."""
    vals = (d_oi, d_x, oi_now)
    if any(v is None for v in vals) or any(isinstance(v, float) and np.isnan(v) for v in vals):
        return None, 0
    if not oi_now or abs(d_oi) < floor * max(float(oi_now), 1.0):
        return "Quiet", 0
    if (by == "IV" and abs(d_x) < band) or d_x == 0:
        return "Unclear", 0
    key = (("long build" if d_x > 0 else "writing") if d_oi > 0
           else ("short covering" if d_x > 0 else "long unwind"))
    return STATE_NAME[key], (1 if key in _BULL[side] else -1)


def strike_states(df: pd.DataFrame, strikes: list, minutes: int = 15,
                  by: str = "premium", anchor=None) -> pd.DataFrame:
    """Per strike, side and block: OI change, premium change, IV change and the state.

    Each block runs from the previous block's last reading to its own last reading. The
    first block runs from YESTERDAY's close for OI (OI - change) and premium (last - change),
    so the opening rush is in it; IV has no close of yesterday, so its first block starts at
    the first reading. Blocks of OI change sum exactly to the day's change. `anchor` = count
    the blocks BACK from that time instead of forward from 09:15 (see block_start)."""
    cols = ["block", "t", "K", "side", "oi", "d_oi", "d_px", "d_iv", "vol", "fresh",
            "state", "lean"]
    w = df[df["K"].isin(strikes)].dropna(subset=["oi"]).sort_values("t")
    if w.empty:
        return pd.DataFrame(columns=cols)
    # the smile fit runs per reading: only when IV is the judge (premium mode stays cheap)
    press = iv_pressure(df) if by == "IV" else pd.Series(dtype=float)
    # the session's first block: 09:15's when counted forward, the earliest reading's when
    # counted back (its start may fall before 09:15 — it still begins at the open)
    first_blk = (block_start(w["t"].iloc[:1], minutes, anchor).iloc[0] if anchor is not None
                 else None)
    out = []
    for (side, K), g in w.groupby(["side", "K"]):
        g = g.reset_index(drop=True)
        g["block"] = block_start(g["t"], minutes, anchor).values
        g["ivp"] = press.reindex(list(zip(g["t"], g["K"], g["side"]))).values \
            if len(press) else np.nan
        dv = g["vol"].diff()
        dv[dv < 0] = np.nan
        if first_blk is None:
            first_blk = g["t"].iloc[0].normalize() + pd.Timedelta(
                hours=SESSION_OPEN.hour, minutes=SESSION_OPEN.minute)
        # NSE volume is cumulative from 09:15: the first reading's count belongs to the
        # first block only when that reading is inside the session's first block
        dv.iloc[0] = g["vol"].iloc[0] if g["block"].iloc[0] == first_blk else np.nan
        g["dv"] = dv
        bvol = g.groupby("block")["dv"].sum(min_count=1)
        bivp = g.groupby("block")["ivp"].sum(min_count=1)
        last = g.groupby("block").tail(1).set_index("block")
        oi0 = g["oi"].iloc[0] - (g["doi"].iloc[0] if pd.notna(g["doi"].iloc[0]) else 0.0)
        c0 = g["chg"].iloc[0]
        px0 = g["ltp"].iloc[0] - c0 if pd.notna(c0) and pd.notna(g["ltp"].iloc[0]) else np.nan
        d_oi = last["oi"].diff()
        d_oi.iloc[0] = last["oi"].iloc[0] - oi0
        d_px = last["ltp"].diff()
        d_px.iloc[0] = last["ltp"].iloc[0] - px0
        for b in last.index:
            div = bivp.get(b, np.nan)                      # skew-adjusted IV change
            dx = div if by == "IV" else d_px[b]
            stt, ln = build_state(side, d_oi[b], dx, last["oi"][b], by, BLOCK_FLOOR,
                                  BLOCK_IV_BAND)
            v = bvol.get(b, np.nan)
            fr = (d_oi[b] / v) if pd.notna(v) and v > 0 and pd.notna(d_oi[b]) else np.nan
            out.append((b, last["t"][b], K, side, last["oi"][b], d_oi[b], d_px[b], div,
                        v, fr, stt, ln))
    return pd.DataFrame(out, columns=cols)


def bull_bear(states: pd.DataFrame) -> pd.DataFrame:
    """Per block: contracts on the bullish side minus contracts on the bearish side, each
    strike-side weighted by the size of its OI change. A Quiet / Unclear cell counts zero."""
    if states.empty:
        return pd.DataFrame(columns=["block", "bull", "bear", "net"])
    s = states.assign(w=states["d_oi"].abs().fillna(0.0))
    g = s.groupby("block").apply(
        lambda x: pd.Series({"bull": float(x.loc[x["lean"] > 0, "w"].sum()),
                             "bear": float(x.loc[x["lean"] < 0, "w"].sum())}),
        include_groups=False).reset_index()
    g["net"] = g["bull"] - g["bear"]
    return g


WHO_COLORS = {"Buyers in": "#2e86de", "Buyers out": "#9cc8f0",
              "Writers in": "#e67e22", "Writers out": "#f5c89a"}


def day_flow(states: pd.DataFrame) -> pd.DataFrame:
    """Per strike, side and who: contracts (absolute OI change) added up over the blocks.
    'signed' = + for contracts that help the index up, − for those that push it down.
    Quiet / unclear blocks are left out (nobody can be named for them)."""
    s = states[states["state"].isin(STATE_NAME.values())].copy()
    if s.empty:
        return pd.DataFrame(columns=["K", "side", "word", "v", "signed", "effect", "rank"])
    s["word"] = s["state"].map(PLAIN_STATE)
    s["v"] = s["d_oi"].abs()
    s["signed"] = s["v"] * s["lean"]
    g = s.groupby(["K", "side", "word"]).agg(v=("v", "sum"), signed=("signed", "sum")).reset_index()
    g["effect"] = np.where(g["signed"] > 0, "helps UP", "pushes DOWN")
    g["rank"] = g["word"].map({w: i for i, w in enumerate(WHO_COLORS)})
    return g


ALERT_X = 4.0            # a block's OI change this many times the ladder's BIG blocks so far
ALERT_Q = 0.90           # ... 'big' = the 90th percentile of |OI change| over all cells before it
#                          (the median was ~30 contracts on Bank Nifty — most cells are near
#                          zero — so 4x the median flagged 32 blocks on 11 Nov 2026)
ALERT_MIN_SHARE = 0.01   # ... and at least 1% of that side's OI on the ladder (a wing strike's
#                          tiny OI can be 10x its own nothing and still be nothing)
ALERT_MIN_CELLS = 20     # strike-side-blocks the 'typical' must rest on (one full block of 17 = 34)
ALERT_GAP_X = 2.0        # a block whose last reading is 2+ blocks after the previous one absorbed
#                          a capture gap: its change is not one block's, never flagged
ALERT_SHOW = 8
TOP_SHOW = 5              # a quiet day: the biggest blocks so far, though none is unusual
TOP_MIN_ABS = 100         # contracts: smaller ones are not listed (Fin Nifty's '+16')


TOP_N = (5, 10, 20, 50)    # the ranked list's lengths (user, 2 Dec 2026)
# the rank before each line: blue (green / red already mean up / down on this page), bold,
# a fixed width so 1 and 50 line up, a gap before the time (user, 2 Dec 2026)
RANK_STYLE = ("color:#4da3ff;font-weight:700;display:inline-block;min-width:3.2em;"
              "font-variant-numeric:tabular-nums")
RANK_BY = {"x": "most unusual for its time (×)", "oi": "most contracts"}
RANK_SIDE = {"both": "both", "CE": "calls", "PE": "puts"}   # user, 3 Dec 2026: a quiet put day
SESSION_CLOSE = dt.time(15, 30)


def session_hour(block) -> int:
    """0 = 09:15-10:15 ... 6 = 15:15-15:30: hours counted from the open, like the blocks
    (every block size — 5, 15, 30, 60 min — fits whole inside one of them)."""
    b = pd.Timestamp(block)
    return int((b - b.normalize() - pd.Timedelta(hours=SESSION_OPEN.hour,
                                                  minutes=SESSION_OPEN.minute))
               // pd.Timedelta(hours=1))


def hour_label(h: int) -> str:
    d0 = dt.date(2000, 1, 1)
    a = dt.datetime.combine(d0, SESSION_OPEN) + dt.timedelta(hours=int(h))
    b = min(a + dt.timedelta(hours=1), dt.datetime.combine(d0, SESSION_CLOSE))
    return f"{a:%H:%M}–{b:%H:%M}" + (" (15 min)" if b - a == dt.timedelta(minutes=15) else "")


def ranked_blocks(states: pd.DataFrame, minutes: int, by: str = "x", hour: int | None = None,
                  n: int | None = None) -> pd.DataFrame:
    """Every block of the day ranked, best first, with an `hour` column (session_hour).
    by="x": the ⚡ measure (× the day's big blocks so far) — 'unusual for its time'; a block
    with no yardstick yet (the day's second) cannot be ranked so. by="oi": |OI change| in
    contracts — that second block counts (ratio NaN). Never ranked either way: the first
    block (it holds the change since yesterday's close) and a block after a hole in the log
    (several blocks' change). Under TOP_MIN_ABS contracts never listed. Ties: newer first."""
    al = unusual_blocks(states, minutes, x=0.0, min_share=0.0, keep_thin=by == "oi")
    al = al[al["d_oi"].abs() >= TOP_MIN_ABS].copy()
    al["hour"] = [session_hour(b) for b in al["block"]]
    if hour is not None:
        al = al[al["hour"] == hour]
    if by == "oi":
        al = (al.assign(_a=al["d_oi"].abs())
              .sort_values(["_a", "block"], ascending=[False, False]).drop(columns="_a"))
    else:
        al = al.dropna(subset=["ratio"]).sort_values(["ratio", "block"], ascending=[False, False])
    al = al.reset_index(drop=True)
    return al if n is None else al.head(n)


def top_blocks(states: pd.DataFrame, minutes: int, n: int = TOP_SHOW) -> pd.DataFrame:
    """The day's `n` most unusual blocks (see ranked_blocks, by="x")."""
    return ranked_blocks(states, minutes, "x", n=n)


def unusual_blocks(states: pd.DataFrame, minutes: int, x: float = ALERT_X,
                   min_share: float = ALERT_MIN_SHARE, keep_thin: bool = False) -> pd.DataFrame:
    """Blocks where one strike-side's OI change dwarfs the day so far: ≥ `x` times the
    90th-percentile |OI change| over EVERY strike-side-block before it (the whole ladder,
    not the strike's own past — a strike that was dead all morning has no 'own typical'),
    and at least `min_share` of that side's OI on the ladder.

    The first block is never judged and never in the baseline: it counts from yesterday's
    close, so the overnight change sits in it. A block after a hole in the log is skipped
    (its change belongs to several blocks). The newest block is judged on what it holds so
    far. `undone` = the next block took back at least half of it (NSE's live OI is
    provisional; a print that reverses was a correction, not a position).
    keep_thin: also return the blocks whose yardstick is too thin to judge, with ratio and
    typical NaN and no bar (the ranked list by contracts only)."""
    cols = ["block", "t", "K", "side", "d_oi", "state", "lean", "ratio", "typical", "share",
            "gap", "undone"]
    if states.empty:
        return pd.DataFrame(columns=cols)
    s = states.dropna(subset=["d_oi", "oi"]).copy()
    if s.empty:
        return pd.DataFrame(columns=cols)
    s["a"] = s["d_oi"].abs()
    first_blk = s["block"].min()
    side_oi = (s.sort_values("t").groupby(["side", "K"])["oi"].last()
               .groupby(level=0).sum())
    s = s.sort_values(["side", "K", "block"])
    g = s.groupby(["side", "K"])
    s["prev_t"] = g["t"].shift()
    s["next_d"] = g["d_oi"].shift(-1)
    out = []
    for b in sorted(s["block"].unique()):
        if b == first_blk:
            continue
        base = s.loc[(s["block"] < b) & (s["block"] != first_blk), "a"]
        thin = len(base) < ALERT_MIN_CELLS
        if thin and not keep_thin:
            continue
        typ = np.nan if thin else max(float(base.quantile(ALERT_Q)), 1.0)
        for _, r in s[s["block"] == b].iterrows():
            floor_ = min_share * float(side_oi.get(r["side"], 0.0))
            if r["a"] <= 0 or (not thin and (r["a"] < x * typ or r["a"] < floor_)):
                continue
            gap = (pd.notna(r["prev_t"]) and
                   (r["t"] - r["prev_t"]) > pd.Timedelta(minutes=ALERT_GAP_X * minutes))
            if gap:
                continue
            undone = bool(pd.notna(r["next_d"]) and np.sign(r["next_d"]) == -np.sign(r["d_oi"])
                          and abs(r["next_d"]) >= 0.5 * r["a"])
            share = r["a"] / side_oi[r["side"]] if side_oi.get(r["side"]) else np.nan
            out.append((b, r["t"], r["K"], r["side"], r["d_oi"], r["state"], r["lean"],
                        np.nan if thin else r["a"] / typ, typ, share, False, undone))
    return pd.DataFrame(out, columns=cols)


EV_CUTS = (-2, -1, 1, 2)   # the block is re-cut this many minutes earlier / later
EV_IV, EV_IV_EXP = 0.25, 0.50      # vol pts the strike's IV must move the label's way
EV_EXP_UNTIL = dt.time(14, 0)      # expiry day: later, IV is not evidence of anything
EV_HOLE = 5                        # min: a block edge with no reading this near is a hole


def evidence(df: pd.DataFrame, cells: pd.DataFrame, minutes: int, expiry_day: bool,
             anchor=None, upto=None, guess: bool = False) -> list:
    """What is known about each strike-side block, and whether it supports naming WHO.

    OI and premium cannot say it: every new contract has a buyer and a writer, and a premium
    mostly follows the index (94% of cells, 13 sessions to 1 Dec 2026). So the four words are
    an inference, kept only when all of this holds (else None and the reason):
      the block is over, with a reading near both edges;
      the OI change is not churn (≥ CHURN_FRESH of what was traded);
      the strike's own IV moved the label's way by EV_IV (expiry day EV_IV_EXP, before 14:00);
      the label is the same when the block is cut 1 and 2 minutes earlier and later — on
      1 Dec 2026 a cut 1 minute later turned 'call writers in +112,784' into call buyers.
    Returns [{d_px, div, vol, state (confirmed or None), why}] in the order of `cells`; with
    guess=True also the most probable reading and the numbers behind it (see probable)."""
    out, cache = [], {}
    if cells.empty:
        return out
    w = df if upto is None else df[df["t"] <= upto]
    need = set(zip(cells["K"], cells["side"]))
    if guess:                                        # the ATM strikes and the other side too
        need = set(zip(w["K"], w["side"]))
        Ks = np.array(sorted(w["K"].unique()), dtype=float)
        spot = w.dropna(subset=["u"]).groupby("t")["u"].first().sort_index()
        su, sv = spot.index.values.astype("datetime64[ns]"), spot.to_numpy(float)
    for (side, K), g in w.groupby(["side", "K"]):
        if (K, side) in need:
            g = g.sort_values("t").dropna(subset=["oi"])
            cache[(K, side)] = (g["t"].values.astype("datetime64[ns]"),
                                g[["oi", "ltp", "IV", "vol"]].to_numpy(float))
    T = w["t"].max() if len(w) else pd.NaT
    m, one = pd.Timedelta(minutes=minutes), pd.Timedelta(minutes=1)
    how = "left" if anchor is None else "right"     # [start, end) forward, (start, end] back
    for r in cells.itertuples():
        e = dict(d_px=np.nan, div=np.nan, vol=np.nan, state=None, why="")
        out.append(e)
        tv = cache.get((r.K, r.side))
        a, b = pd.Timestamp(r.block), pd.Timestamp(r.block) + m
        if tv is None or not len(tv[0]):
            e["why"] = "no readings"
            continue
        t, v = tv

        def at(x):
            i = int(np.searchsorted(t, np.datetime64(x), side=how)) - 1
            return (None, None) if i < 0 else (v[i], (x - pd.Timestamp(t[i])) / one)
        (v0, g0), (v1, g1) = at(a), at(b)
        if v0 is None or v1 is None:
            e["why"] = "the session's first block (counts from yesterday)"
            continue
        e["d_px"], e["div"], e["vol"] = v1[1] - v0[1], v1[2] - v0[2], v1[3] - v0[3]
        st0 = build_state(r.side, v1[0] - v0[0], v1[1] - v0[1], v1[0], "premium", BLOCK_FLOOR)[0]
        close = a.normalize() + pd.Timedelta(hours=15, minutes=30)
        late = b + one * max(EV_CUTS)
        if st0 not in STATE_NAME.values():
            e["why"] = "OI or premium hardly moved"
        elif T < min(late, close - one * 2):
            e["why"] = "too early: the block must end and 2 more minutes pass"
        elif g0 > EV_HOLE or (g1 > EV_HOLE and b <= close):
            e["why"] = "a hole in the log at the block's edge"
        elif not e["vol"] > 0 or abs(v1[0] - v0[0]) < CHURN_FRESH * e["vol"]:
            e["why"] = "churn: almost nothing of what was traded stayed as OI"
        elif expiry_day and b.time() > EV_EXP_UNTIL:
            e["why"] = "expiry day after 14:00: IV proves nothing"
        elif not np.isfinite(e["div"]):
            e["why"] = "no IV to check"
        else:
            need_iv = EV_IV_EXP if expiry_day else EV_IV
            up = st0 in ("Long build-up", "Short covering")
            if abs(e["div"]) < need_iv:
                e["why"] = f"IV moved under {need_iv:g}: the premium move is just the index"
            elif (e["div"] > 0) != up:
                e["why"] = "IV says the opposite"
            else:
                for c in EV_CUTS:
                    (x0, _), (x1, _) = at(a + one * c), at(b + one * c)
                    sc = None if x0 is None or x1 is None else build_state(
                        r.side, x1[0] - x0[0], x1[1] - x0[1], x1[0], "premium", BLOCK_FLOOR)[0]
                    if sc != st0:
                        e["why"] = f"changes when the block is cut {abs(c)} min " + (
                            "earlier" if c < 0 else "later")
                        break
                else:
                    e["state"] = st0
        if guess:
            def d_iv(key):
                q = cache.get(key)
                if q is None or not len(q[0]):
                    return np.nan
                i, j = (int(np.searchsorted(q[0], np.datetime64(x), side=how)) - 1
                        for x in (a, b))
                return float(q[1][j][2] - q[1][i][2]) if i >= 0 else np.nan
            cuts = []
            for c in (0, *EV_CUTS):
                (x0, _), (x1, _) = at(a + one * c), at(b + one * c)
                cuts.append((np.nan, np.nan) if x0 is None or x1 is None else
                            (float(x1[2] - x0[2]), float(x1[0] - x0[0])))
            e["doi"] = float(v1[0] - v0[0])
            e.update(probable(e["doi"], cuts, e, d_iv((r.K, "PE" if r.side == "CE" else "CE")),
                              expiry_day))
            i, j = (int(np.searchsorted(su, np.datetime64(x), side=how)) - 1 for x in (a, b))
            u0, u1 = (sv[i], sv[j]) if i >= 0 else (np.nan, np.nan)
            near = Ks[np.argsort(np.abs(Ks - u0))[:2]] if np.isfinite(u0) else []
            z = [x for x in (d_iv((k, sd)) for k in near for sd in ("CE", "PE"))
                 if np.isfinite(x)]
            e.update(px=(v0[1], v1[1]), iv=(v0[2], v1[2]), d_u=float(u1 - u0),
                     atm=float(np.mean(z)) if z else np.nan)
    return out


PROB_IV = 0.05            # vol pts: under this the IV sign survives 56% of re-cuts = noise


def probable(d_oi: float, cuts: list, ev: dict, other_iv: float, expiry_day: bool) -> dict:
    """The MOST PROBABLE reading, always, with what it is worth (user, 1 Dec 2026: 'better to
    say something'). {guess, strength, votes, basis}. `cuts` = [(IV change, OI change)] of the
    block as shown, then of its re-cuts (EV_CUTS).

    Opened / closed is a fact (the OI sign). Buyers or writers: did the option get dearer or
    cheaper for its risk — the sign of its IV, by majority of the block and its re-cuts. IV,
    not premium, because a premium mostly follows the index. NOT VALIDATED: summed over 15-min
    blocks (78 non-expiry sessions to Nov 2026) its side matched the Clients' net side in NSE's
    participant file on 45-46% of days against 43-48% by chance, and that file cannot say who
    started a trade. With the IV shifted in time 59-81% of the 'strong' labels still appear.

    strong = evidence() confirmed it. fair = IV moved enough, 4 of the 5 cuts agree, the OI
    sign holds in all of them, nothing else disqualifies the block. weak = the rest. No hit
    rate per strength: nobody publishes who traded one strike in one block."""
    none = dict(guess=None, strength="", votes=(0, 0), basis="")
    if not d_oi or not np.isfinite(d_oi):
        return none
    sg = [np.sign(round(x, 4)) for x, _ in cuts if np.isfinite(x)]
    sg = [x for x in sg if x]
    if ev["state"]:
        up, basis = ev["state"] in ("Long build-up", "Short covering"), "IV"
    elif sg:
        first = np.sign(round(cuts[0][0], 4)) if np.isfinite(cuts[0][0]) else 0
        up, basis = (sum(sg) or first or sg[0]) > 0, "IV"
    elif np.isfinite(other_iv) and round(other_iv, 4):
        up, basis = other_iv > 0, "other side"
    elif np.isfinite(ev["d_px"]) and ev["d_px"]:
        up, basis = ev["d_px"] > 0, "premium"
    else:
        return none
    word = (("Long build-up" if up else "Short build-up") if d_oi > 0 else
            ("Short covering" if up else "Long unwinding"))
    n = sum((x > 0) == up for x in sg) if basis == "IV" else 0
    oi_ok = all(np.isfinite(o) and np.sign(o) == np.sign(d_oi) for _, o in cuts)
    need = EV_IV_EXP if expiry_day else EV_IV
    soft = ev["why"].startswith(("IV says", "changes when"))
    if ev["state"]:
        s = "strong"
    elif (basis == "IV" and soft and n >= 4 and oi_ok and np.isfinite(ev["div"])
          and abs(ev["div"]) >= need and (ev["div"] > 0) == up):
        s = "fair"
    else:
        s = "weak"
    return dict(guess=word, strength=s, votes=(n, len(cuts)), basis=basis)


TIP_CSS = """<style>
.ifl{position:relative;display:block}
.ifh{border-bottom:1px dotted #8b98a5;cursor:help}
.ifh>.ift{display:none;position:absolute;left:0;top:100%;z-index:9999;max-width:640px;
padding:8px 12px;border-radius:6px;background:#22303f;color:#f2f5f8;font-size:13px;
font-weight:400;line-height:1.45;border:1px solid #5b6b7b;white-space:normal}
.ifh:hover>.ift,.ifh:focus>.ift{display:block}
</style>"""


def _tip(text: str, tip: str, on: bool) -> str:
    """Text with a hover box (focusable: a tap works too). Plain text when `on` is False
    (notifications)."""
    if not on or not tip:
        return text
    tip = tip.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<span class="ifh" tabindex="0">{text}<span class="ift">{tip}</span></span>'


def tip_line(st, ln: str) -> None:
    """One alert line with its hover boxes (they open under the whole line). The page draws
    TIP_CSS once per box: a <style> on the line itself would stop its markdown."""
    st.markdown(f'<span class="ifl">{ln}</span>' if 'class="ifh"' in ln else ln,
                unsafe_allow_html=True)


def ev_tips(side: str, ev: dict) -> dict:
    """{px, iv, vol, who}: what each number of the line says, in plain words."""
    nm, t = "call" if side == "CE" else "put", {}
    fin = lambda x: x is not None and np.isfinite(x)  # noqa: E731
    px, iv, du, atm = (ev.get(k) for k in ("px", "iv", "d_u", "atm"))
    if px and all(map(fin, px)):
        s = f"This {nm} went from {px[0]:,.2f} to {px[1]:,.2f} in the block."
        if fin(du):
            s += f" The index moved {du:+,.1f} points"
            d = np.sign(du) * (1 if side == "CE" else -1) * np.sign(px[1] - px[0])
            s += (", which by itself moves this premium that way. So the premium alone does "
                  "not say who traded." if d > 0 else
                  ", which by itself moves this premium the OTHER way. Something besides the "
                  "index moved it: demand, supply, or time value running out." if d < 0 else ".")
        t["px"] = s
    if iv and all(map(fin, iv)):
        d = iv[1] - iv[0]
        s = (f"IV is the price with the index move taken out. It went from {iv[0]:.2f} to "
             f"{iv[1]:.2f}: ")
        s += (f"under {PROB_IV} is noise, close to a coin flip." if abs(d) < PROB_IV else
              "dearer, which points to buyers pushing (or writers buying back)." if d > 0 else
              "cheaper, which points to writers pushing (or buyers selling out).")
        if fin(atm):
            s += f" At-the-money IV moved {atm:+.2f} in the same minutes, so "
            s += ("this strike moved with the whole chain, which is less telling."
                  if abs(d - atm) < EV_IV else f"this strike moved {abs(d - atm):.2f} points "
                  f"{'above' if d > atm else 'below'} the chain.")
        if ev["why"].startswith("expiry day after"):
            s += (" On expiry afternoon almost no time value is left and IV jumps on one tick: "
                  "a weak hint only.")
        t["iv"] = s
    if fin(ev.get("vol")) and ev["vol"] > 0 and fin(ev.get("doi")):
        sh = abs(ev["doi"]) / ev["vol"]
        t["vol"] = (f"{ev['vol']:,.0f} contracts traded and OI changed by {abs(ev['doi']):,.0f} "
                    f"({sh:.1%} of it). The rest changed hands, or was opened and closed inside "
                    "the block. Volume cannot separate big from small players: of index-option "
                    "volume about 53% is prop desks, 40% clients and 7% FII (Jun-Nov 2026).")
    if ev.get("guess"):
        n, m = ev["votes"]
        g = PLAIN_STATE[ev["guess"]].lower()
        s = f"Contracts were {'OPENED' if ev['doi'] > 0 else 'CLOSED'}: the OI says so. "
        s += {"IV": f"Buyers or writers comes from IV: in {n} of {m} cuts of the block (as "
                    f"shown, and 1 and 2 minutes earlier and later) it says {g}. ",
              "other side": "This option's own IV gives no sign, so the IV of the other side "
                            "at the same strike was used. ",
              "premium": "No IV to use, so this is the premium alone, which mostly follows the "
                         "index. "}[ev["basis"]]
        s += {"strong": "Strong: every check passed. ",
              "fair": f"Fair: the IV is clear, but {_why(ev)}. ",
              "weak": f"Weak: {_why(ev)}. "}[ev["strength"]]
        up = textbook_lean(side, ev["guess"]) > 0
        t["who"] = s + ("How far to trust the word: added up over the day, this rule matched "
                        "the Clients' side in NSE's evening file on 45-46% of 78 days, where "
                        "chance alone gives 43-48%. Buyers or writers is close to a coin flip, "
                        "even when it says Strong. "
                        f"{'Green' if up else 'Red'} is only what the word means by the "
                        f"textbook ({'up' if up else 'down'} for the index: call buying, put "
                        "writing and their unwinding are read as up). After a flagged block the "
                        "index went that way 46-50% of the time: a colour to read the word by, "
                        "not a forecast.")
    return t


def _why(ev: dict) -> str:
    """The reason, worded for a line that does name somebody."""
    w = ev["why"] or "nothing confirms it"
    if ev.get("strength") == "weak" and w.startswith(("IV says", "changes when")):
        # IV is clear enough in size, so what makes it weak is the re-cuts
        n, m = ev["votes"]
        return ("no usable IV on this option" if ev["basis"] != "IV" else
                f"only {n} of {m} cuts of the block agree" if n < 4 else
                "the OI change itself flips when the block is re-cut")
    return {"IV says the opposite": "the premium moved the other way"}.get(w, w).replace(
        "changes when", "the premium word changes when").replace(
        "expiry day after 14:00: IV proves nothing", "expiry day after 14:00, IV proves little")


def event_text(side: str, d_oi: float, ev: dict | None, tips: bool = False) -> str:
    """'call OI +112,784 · premium −23.20 · IV −0.75 · 591,715 traded → call writers in'.
    Facts first, then the reading. tips=True adds the hover boxes (page only), which say what
    the reading is worth."""
    nm = "call" if side == "CE" else "put"
    s = f"{nm} OI {d_oi:+,.0f}"
    if not ev:
        return s + " → can't tell who"
    tp = ev_tips(side, ev) if tips else {}
    if np.isfinite(ev["d_px"]):
        s += " · " + _tip(f"premium {ev['d_px']:+,.2f}", tp.get("px", ""), tips)
    if np.isfinite(ev["div"]):
        s += " · " + _tip(f"IV {ev['div']:+.2f}", tp.get("iv", ""), tips)
    if np.isfinite(ev["vol"]) and ev["vol"] > 0:
        s += " · " + _tip(f"{ev['vol']:,.0f} traded", tp.get("vol", ""), tips)
    if not ev.get("guess"):
        return s + f" → can't tell who: {ev['why'] or 'nothing to read it from'}"
    # Off the line (user, 1 Dec 2026: 'comment out these words'); the hover still says how the
    # word was reached and what it is worth. To bring it back, use the two commented pieces.
    # worth = {"strong": "strong: IV agrees, holds when re-cut",
    #          "fair": f"fair: IV is clear, but {_why(ev)}",
    #          "weak": f"weak: {_why(ev)}"}[ev["strength"]]
    # f"most probable: {nm} {PLAIN_STATE[ev['guess']].lower()} ({worth})"
    word = f"{nm} {PLAIN_STATE[ev['guess']].lower()}"
    if tips:                     # the page only: the textbook colour (user, 2 Dec 2026)
        up = textbook_lean(side, ev["guess"]) > 0
        word = (f'<span style="color:{LEAN_COLOR[up]};font-weight:600">'
                f'{"▲" if up else "▼"} {word}</span>')
    return s + " → " + _tip(word, tp.get("who", ""), tips)


LEAN_COLOR = {True: "#21c354", False: "#ff4b4b"}


def textbook_lean(side: str, state: str) -> int:
    """+1 / -1: what the word means for the index BY THE TEXTBOOK — call buying, call
    covering, put writing, put unwinding = up. Shown as colour for reading the word, never as
    a call: after a flagged block the index went that way 46-50% of the time (103 sessions)."""
    up = state in ("Long build-up", "Short covering")
    return 1 if up == (side == "CE") else -1


def taken_back(df: pd.DataFrame, K: float, side: str, t, d_oi: float,
               within: int = 60) -> dict | None:
    """Was a block's OI change undone? {t: when half of it was first gone (within `within`
    minutes) or None, t0: when all of it was first gone (any time) or None, left: share of the
    change still standing at the last reading (can be < 0 or > 1), d_oi}. Only OI after `t`.
    NSE's OI is one net number per strike: this says how much of the CHANGE still stands, not
    whose contracts closed."""
    g = df[(df["K"] == K) & (df["side"] == side)].dropna(subset=["oi"]).sort_values("t")
    t = pd.Timestamp(t)
    a, z = g[g["t"] <= t], g[g["t"] > t]
    if a.empty or z.empty or not d_oi:
        return None
    left = 1 + (z["oi"] - a["oi"].iloc[-1]) / d_oi
    half = z["t"][(left <= 0.5) & (z["t"] <= t + pd.Timedelta(minutes=within))]
    full = z["t"][left <= 0]
    return dict(t=half.iloc[0] if len(half) else None, t0=full.iloc[0] if len(full) else None,
                left=float(left.iloc[-1]), d_oi=float(d_oi), end=float(a["oi"].iloc[-1]),
                now=float(z["oi"].iloc[-1]), tn=z["t"].iloc[-1])


def back_tip(tb: dict | None, side: str) -> str:
    """The hover for back_note, in plain words with the strike's own numbers (user, 3 Dec
    2026). '' for an old record without them."""
    if not tb or tb.get("end") is None or not tb.get("d_oi"):
        return ""
    nm = "call" if side == "CE" else "put"
    d, end, now, left = tb["d_oi"], tb["end"], tb["now"], tb["left"]
    a, pre, since = abs(d), end - d, now - end
    hm = lambda x: pd.Timestamp(x).strftime("%H:%M")  # noqa: E731
    if d > 0:
        s = (f"In this block the strike's open {nm}s went up by {a:,.0f} ({pre:,.0f} → "
             f"{end:,.0f}): {a:,.0f} new contracts were opened. Now, at {hm(tb['tn'])}, there "
             f"are {now:,.0f} ({since:+,.0f} since the block ended). ")
        if left >= 1.5:
            s += f"More were opened after it: {since:,.0f} on top of the block's {a:,.0f}."
        elif left <= 0:
            s += (f"So all {a:,.0f} have closed again"
                  + (f" by {hm(tb['t0'])}" if tb.get("t0") is not None else "")
                  + (f", and {-left * a:,.0f} more besides: fewer open {nm}s now than before "
                     "the block." if left < -0.05 else "."))
        elif left < 1:
            s += (f"So {left * a:,.0f} of the {a:,.0f} still stand ({left:.0%}) and "
                  f"{(1 - left) * a:,.0f} have closed again.")
        else:
            s += f"So all {a:,.0f} still stand, and {since:,.0f} more were opened."
    else:
        s = (f"In this block the strike's open {nm}s went down by {a:,.0f} ({pre:,.0f} → "
             f"{end:,.0f}): {a:,.0f} contracts were closed. Now, at {hm(tb['tn'])}, there are "
             f"{now:,.0f} ({since:+,.0f} since the block ended). ")
        if left >= 1.5:
            s += f"Closing went on after it: {-since:,.0f} more closed."
        elif left <= 0:
            s += (f"So new contracts replaced all {a:,.0f}"
                  + (f" by {hm(tb['t0'])}" if tb.get("t0") is not None else "")
                  + (f", and {-left * a:,.0f} more were opened on top: more open {nm}s now than "
                     "before the block." if left < -0.05 else "."))
        elif left < 1:
            s += (f"So {(1 - left) * a:,.0f} of them have been replaced by new contracts and "
                  f"{left * a:,.0f} are still closed ({left:.0%}).")
        else:
            s += f"So none were replaced, and {-since:,.0f} more closed."
    return s + (" NSE gives one total per strike: this shows how that total moved, not "
                "whether the same traders came back or left.")


NOTE_ORANGE = "#ffbd45"   # Streamlit's dark-theme orange text, for notes that carry a hover


def _notes(notes: list) -> str:
    """' · ' + the line's notes in orange: markdown's :orange[] unless one carries a hover
    box (HTML inside :orange[] is not safe), then the same colour as a span."""
    if not notes:
        return ""
    j = " · ".join(notes)
    return (f' · <span style="color:{NOTE_ORANGE}">{j}</span>' if 'class="ifh"' in j
            else f" · :orange[{j}]")


def back_note(tb: dict | None) -> str:
    """What became of a block's OI change since it ended, in contracts (user, 3 Dec 2026: '0%
    there now' hid a closing block refilled and then built 25,242 BEYOND where it started).
    An opening block (+) can be partly or wholly closed again, or grow on; a closing block (−)
    can be refilled — partly, back to where it started, or past it — or go on closing.
    Empty while it mostly stands (75-150% left) and half was never gone."""
    if not tb:
        return ""
    d = tb.get("d_oi")
    left = tb["left"]
    if d is None:                                         # an old record: share only
        return (f"{max(left, 0):.0%} of it still there" if left < 0.75 else "")
    hm = lambda x: pd.Timestamp(x).strftime("%H:%M")      # noqa: E731
    a, since, opened = abs(d), (left - 1) * d, d > 0
    if tb["t"] is None and 0.75 <= left < 1.5:
        return ""
    if left >= 1.5:                                       # it went on, the same way
        s = (f"built again: {since:+,.0f} more since" if opened else
             f"closing went on: {since:+,.0f} more since")
        return (f"half of it was gone by {hm(tb['t'])}, " if tb["t"] is not None and opened
                else f"half refilled by {hm(tb['t'])}, " if tb["t"] is not None else "") + s
    if left <= 0:                                         # all of it undone
        when = f" by {hm(tb['t0'])}" if tb.get("t0") is not None else ""
        beyond = -left * a
        if opened:
            return (f"all of it closed again{when}"
                    + (f" · OI now {beyond:,.0f} below where it started" if left < -0.05 else ""))
        return (f"refilled{when}"
                + (f" · now {beyond:+,.0f} above where it started" if left < -0.05
                   else " · back where it started"))
    pre = (f"half of it was gone by {hm(tb['t'])} · " if opened else
           f"half refilled by {hm(tb['t'])} · ") if tb["t"] is not None else ""
    return pre + (f"{since:+,.0f} since · {left * a:,.0f} of it still there ({left:.0%})"
                  if opened else
                  f"{since:+,.0f} since · {left * a:,.0f} still closed ({left:.0%})")


def expiry_note(d_oi: float) -> str:
    """A CLOSING block on expiry day may be settlement; an OPENING one is not (1 Dec 2026:
    'positions settling' was printed on +112,784 new contracts)."""
    return ("expiry day: closing — may be settlement" if d_oi < 0 else
            "expiry day: opened on the contract's last day")


def alert_lines(al: pd.DataFrame, center, running_block=None, expiry_day: bool = False,
                minutes: int | None = None, df: pd.DataFrame | None = None,
                tips: bool = False, ranked: bool = False) -> list:
    """One plain line per unusual block, newest first (ranked=True: in the order given,
    numbered #1, #2 ...): what changed, how unusual, and the most
    probable 'who' with what it is worth. No arrow: over 103 sessions the index went the arrow's way 79-84%
    of the time BEFORE the block and 46-50% after it (1 Dec 2026).
    `running_block` = the block still being filled (live session only)."""
    lines = []
    srt = al if ranked else al.sort_values(["block", "ratio"], ascending=[False, False])
    evs = evidence(df, srt, minutes, expiry_day, guess=True) if df is not None and minutes else \
        [None] * len(srt)
    for i, ((_, r), ev) in enumerate(zip(srt.iterrows(), evs), 1):
        blk = (block_span([r["block"]], minutes).iloc[0] if minutes
               else pd.Timestamp(r["block"]).strftime("%H:%M"))
        k = f"{r['K']:,.0f}" + (" ★" if r["K"] == center else "")
        tb = taken_back(df, r["K"], r["side"], r["t"], r["d_oi"]) if df is not None else None
        notes = []
        if running_block is not None and r["block"] == running_block:
            notes.append("block still running")
        if r["undone"]:
            notes.append("half taken back next block")
        elif back_note(tb):
            notes.append(_tip(back_note(tb), back_tip(tb, r["side"]), tips))
        if expiry_day and pd.Timestamp(r["block"]).time() >= dt.time(14, 0):
            notes.append(expiry_note(r["d_oi"]))
        if pd.isna(r["ratio"]):
            xs = "no × yet (too few earlier blocks to measure it against)"
        else:   # under the bar one decimal: a ranking of '2×, 2×, 2×' hides its own order
            xs = (f"{r['ratio']:.0f}" if r["ratio"] >= ALERT_X else f"{r['ratio']:.1f}") + \
                f"× the day's big blocks so far ({r['typical']:,.0f})"
        lines.append(
            ("▪ " if not ranked else
             f'<span style="{RANK_STYLE}">{int(r["rank"]) if "rank" in r else i} →</span> ')
            + f"**{blk} · {k} · {event_text(r['side'], r['d_oi'], ev, tips).replace(' · ', '** · ', 1)}"
            f" — {xs}"
            + (f", {r['share']:.1%} of the ladder's {'call' if r['side'] == 'CE' else 'put'} OI"
               if pd.notna(r["share"]) else "")
            + _notes(notes))
        if lines[-1].count("**") % 2:                # no ' · ' in the text: close the bold
            lines[-1] = lines[-1].replace(" → ", "** → ", 1)
    return lines


CHECK_BAND = 0.5          # vol pts: a strike's IV move vs the chain's under this = can't tell
CHECK_NOISE_X = 3.0       # ... and never under 3x the strike's own reading-to-reading wobble
CHECK_MIN_VOL = 10_000    # contracts today: thinner strikes' IV is quote noise (Fin Nifty 11 Nov
                          # 2026: 46-1,667 contracts, IV vs chain zig-zagging +0.7/+1.3/-0.75/+1.5)
CHURN_FRESH = 0.02        # |OI change| under 2% of the day's volume = churn, label is weak
CHAIN_MONEYNESS = 0.05    # strikes within ±5% of the index set the chain-wide IV move


_PREV_SESSION: dict = {}


def prev_session(code: str, day: dt.date) -> dt.date | None:
    """The last trading session before `day` per DCM's index archive (None if unknown)."""
    if (code, day) in _PREV_SESSION:
        return _PREV_SESSION[(code, day)]
    try:
        from . import data
        with data._connect() as c:
            r = c.execute("select max(trade_date) from index_data where trade_date < ? and "
                          "index_name = ?", [day, DCM_INDEX_NAME[code]]).fetchone()
        v = r[0] if r and r[0] else None
    except Exception:                                        # noqa: BLE001
        return None                                          # locked archive: ask again later
    _PREV_SESSION[(code, day)] = v
    return v


def close_label(code: str, day: dt.date) -> str:
    """The close a session's 'yesterday' OI is counted from, named: 'Mon 07 Dec close (15:30)'
    for day = Tue 08 Dec (user, 11 Dec 2026: 'the close before 08 Dec' made one work it out).
    The last session before `day` per DCM's archive (a holiday skipped); unreadable archive →
    the weekday before."""
    try:
        p = prev_session(code, day)
    except Exception:                                        # noqa: BLE001
        p = None
    if p is None:
        p = (pd.Timestamp(day) - pd.offsets.BDay(1)).date()
    p = pd.Timestamp(p).date()
    return f"{p:%a %d %b} close (15:30)"


# ── biggest since the last expiry (user, 18 Nov 2026) ──────────────────────────────────────
# The day alert above judges a block against TODAY only. This one asks the cycle question:
# is this block's OI change bigger than every block on these strikes since the last expiry —
# every earlier session of the cycle and today's earlier blocks? Per side (calls / puts).
_CYCLE: dict = {}        # "CODE_YYYYMMDD_EXP_MINS_strikes" -> per-side max; finished days, on disk


def judgeable(states: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """The strike-side-blocks a size alert may judge or measure against, with |OI change| in
    'a': not the session's first block (it counts from yesterday's close, the overnight change
    and NSE's 15:40 correction sit in it), not a block right after a hole in the log (its
    change belongs to several blocks), and not a block the NEXT block took straight back (80-125% of
    it, opposite sign: a provisional print NSE corrected). The newest
    block has no next one yet and is judged on what it holds."""
    s = states.dropna(subset=["d_oi"]).copy()
    if s.empty:
        return s.assign(a=pd.Series(dtype=float))
    s["a"] = s["d_oi"].abs()
    s = s.sort_values(["side", "K", "block"])
    g = s.groupby(["side", "K"])
    prev_t = g["t"].shift()
    gap = prev_t.notna() & ((s["t"] - prev_t) > pd.Timedelta(minutes=ALERT_GAP_X * minutes))
    nxt = g["d_oi"].shift(-1)
    # a near-EXACT take-back (80-125% of it, opposite sign) is the mark of a print NSE
    # corrected; 'writers in +45k, then writers out -60k' is two real moves and stays
    ratio_ = nxt.abs() / s["a"].where(s["a"] > 0)
    undone = (nxt.notna() & (np.sign(nxt) == -np.sign(s["d_oi"]))
              & (ratio_ >= 0.8) & (ratio_ <= 1.25))
    return s[(s["block"] != s["block"].min()) & ~gap & ~undone & (s["a"] > 0)]


def side_max(states: pd.DataFrame, minutes: int, day: dt.date | None = None) -> dict:
    """{side: the session's biggest judgeable block} — day, block, K, d_oi, a, state, lean."""
    j = judgeable(states, minutes)
    out = {}
    for side, g in j.groupby("side"):
        r = g.loc[g["a"].idxmax()]
        out[side] = dict(day=str(day or pd.Timestamp(r["block"]).date()),
                         block=pd.Timestamp(r["block"]).strftime("%H:%M"), K=float(r["K"]),
                         d_oi=float(r["d_oi"]), a=float(r["a"]), state=str(r["state"]),
                         lean=float(r["lean"]))
    return out


def cycle_records(today: pd.DataFrame, prior: dict, minutes: int) -> pd.DataFrame:
    """Today's blocks that beat EVERYTHING before them in the cycle, per side: the biggest
    |OI change| of the earlier sessions (`prior`, {side: {...a...}}) and of today's earlier
    blocks. Causal: a block is judged only on what came before it, so two records can land
    on one day (the second beat the first). `beat` = the record it broke."""
    cols = ["block", "t", "K", "side", "d_oi", "state", "lean", "a", "beat"]
    j = judgeable(today, minutes)
    out = []
    for side, g in j.groupby("side"):
        best = dict(prior.get(side) or {})
        for b in sorted(g["block"].unique()):
            cell = g[g["block"] == b]
            r = cell.loc[cell["a"].idxmax()]
            if r["a"] > float(best.get("a", 0.0)):
                if best:                       # nothing to beat = no record (first day)
                    out.append((b, r["t"], r["K"], side, r["d_oi"], r["state"], r["lean"],
                                r["a"], dict(best)))
                best = dict(day=str(pd.Timestamp(b).date()),
                            block=pd.Timestamp(b).strftime("%H:%M"), K=float(r["K"]),
                            d_oi=float(r["d_oi"]), a=float(r["a"]), state=str(r["state"]),
                            lean=float(r["lean"]))
    return pd.DataFrame(out, columns=cols)


def prev_expiry(code: str, day: dt.date) -> dt.date | None:
    """The latest expiry BEFORE `day` among every expiry the logs ever listed for this index
    (holiday-shifted ones included: Nifty's 9 Nov 2026 was a Monday). None when the log
    started inside the cycle (Bank Nifty's October monthly predates the log)."""
    seen = set()
    for d in logged_days(code):
        if d <= day:
            for e in logged_expiries(code, d):
                try:
                    seen.add(dt.date.fromisoformat(str(e)[:10]))
                except ValueError:
                    pass
    before = [e for e in seen if e < day]
    return max(before) if before else None


_TDAYS: dict = {}


def trading_days(code: str, a: dt.date, b: dt.date) -> list | None:
    """Sessions strictly between a and b per DCM's index archive (None if unreadable).
    Remembered per (code, a, b) for the process: asked on every redraw."""
    if (code, a, b) in _TDAYS:
        return _TDAYS[(code, a, b)]
    try:
        from . import data
        with data._connect() as c:
            rows = c.execute("select distinct trade_date from index_data where trade_date > ? "
                             "and trade_date < ? and index_name = ? order by 1",
                             [a, b, DCM_INDEX_NAME[code]]).fetchall()
        out = [r[0] if isinstance(r[0], dt.date) else dt.date.fromisoformat(str(r[0])[:10])
               for r in rows]
    except Exception:                                        # noqa: BLE001
        return None                                          # locked archive: ask again later
    _TDAYS[(code, a, b)] = out
    return out


def day_ladder(df: pd.DataFrame, step: float, band: int = BAND) -> list:
    """The session's own ladder: `band` strikes either side of the listed strike nearest its
    FIRST reading, on the `step` grid. A past session is measured near ITS money — on
    today's strikes a day when the index stood 1,000 points away would look quiet and make
    records cheap (Bank Nifty 18 Nov 2026: 7-day call record 3,381 on today's strikes)."""
    u = df["u"].dropna()
    if u.empty or not step:
        return []
    listed = sorted(set(df["K"].dropna()))
    c = min(listed, key=lambda k: abs(k - u.iloc[0])) if listed else round(u.iloc[0] / step) * step
    c = round(c / step) * step
    want = [c + i * step for i in range(-band, band + 1)]
    have = set(listed)
    return [k for k in want if k in have]


def _cyc_key(code: str, day: dt.date, expiry: str, step: float, minutes: int) -> str:
    return f"v2_{code}_{day:%Y%m%d}_{expiry}_{minutes}_step{step:g}_b{BAND}"   # v2: take-backs out


def day_side_max(code: str, day: dt.date, expiry: str, step: float, minutes: int) -> dict:
    """side_max for a FINISHED logged session of one expiry on its own ladder (day_ladder),
    cached on disk by the log file's name and size (a re-written log is measured again)."""
    path = _path("chain", code, day)
    f = path if path.exists() else path.with_suffix(".jsonl.gz")
    try:
        sig = [f.name, f.stat().st_size]
    except OSError:
        return {}
    key = _cyc_key(code, day, expiry, step, minutes)
    store = DATA_DIR / "cycle_max.json"
    if not _CYCLE:
        try:
            _CYCLE.update(json.loads(store.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    hit = _CYCLE.get(key)
    if hit and hit.get("sig") == sig and "n" in hit:          # n: readings (stage_prior)
        return hit["max"]
    # read ONCE, uncached, and let go: _rows keeps every parsed log in memory, and a monthly
    # cycle is up to ~20 logs (18 Nov 2026: MemoryError on a laptop with 0.8 GB free)
    import gc
    by_t = {}
    for r in im._load_jsonl(path):
        if r.get("e") == expiry and r.get("t"):
            by_t[r["t"]] = r
    rows = [by_t[t] for t in sorted(by_t)]
    del by_t
    n = len(rows)
    mx = {}
    if rows:
        df = frame(rows)
        del rows
        ks = day_ladder(df, step)
        if ks:
            mx = side_max(strike_states(df[df["K"].isin(ks)], ks, minutes), minutes, day)
        del df
    gc.collect()
    _CYCLE[key] = {"sig": sig, "max": mx, "n": n}
    try:
        tmp = store.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(_CYCLE), encoding="utf-8")
        os.replace(tmp, store)
    except OSError:
        pass
    return mx


def cycle_prior(code: str, day: dt.date, expiry: str, step: float, minutes: int) -> dict:
    """The cycle so far, before `day`: {start, prev_exp, logged:[dates], missing:[dates],
    max:{side: record}}. The cycle opens the session after the previous expiry; when that
    expiry predates the log, it opens at the log's first day (start_is_log=True)."""
    pe = prev_expiry(code, day)
    days = [d for d in logged_days(code) if d < day and (pe is None or d > pe)]
    sess = trading_days(code, pe, day) if pe else None
    missing = [d for d in (sess or []) if d not in days]
    best: dict = {}
    for d in sorted(days):
        for side, r in day_side_max(code, d, expiry, step, minutes).items():
            if r and r.get("a", 0) > best.get(side, {}).get("a", 0):
                best[side] = r
    return dict(prev_exp=pe, logged=sorted(days), missing=missing, max=best,
                start_is_log=pe is None)


# ── weekly series: the same STAGE of earlier weeks (user, 2 Dec 2026) ───────────────────────
# A weekly cycle is 4-5 sessions and OI activity grows every day toward expiry (Nifty's biggest
# 5-min block, median: 15,848 on the cycle's first session, 30,098 / 62,149 / 184,674 on the
# next three). So 'bigger than every earlier block of this cycle' fired on 88-100% of Nifty's
# second and third sessions, and on the first session there was nothing at all to compare.
# A weekly contract is therefore judged against the SAME STAGE of earlier weeks — sessions
# left to expiry, so a holiday week's expiry day still meets expiry days — on each week's own
# ladder. Checked before building: '5x the strike's own OI' never happened once in the log,
# and the monthly contract is another contract, read only every ~3 minutes.
STAGE_WEEKS = 4           # earlier expiries looked at
STAGE_MIN = 2             # comparable sessions needed, else no record (and the page says so)
STAGE_MIN_READINGS = 250  # a session read less than this is partial (30 Nov 2026: 89 readings)
WEEKLY_GAP = 10           # days between two expiries up to this = a weekly series


def day_readings(code: str, day: dt.date, expiry: str, step: float, minutes: int) -> int:
    """How many readings of `expiry` the session's log holds (via day_side_max's cache)."""
    day_side_max(code, day, expiry, step, minutes)
    return int((_CYCLE.get(_cyc_key(code, day, expiry, step, minutes)) or {}).get("n") or 0)


def stage_prior(code: str, day: dt.date, expiry: str, step: float, minutes: int) -> dict | None:
    """None unless the contract is a WEEKLY one. Else {left, weeks:[sessions compared],
    later:[those of them a session nearer expiry], skipped:[(expiry, why)], max:{side:
    record}}: the biggest block per side on the session with the same number of sessions left
    to its own expiry, in each of the last STAGE_WEEKS weeks logged in full. When that session
    is missing, the week's NEXT session stands in (1 Dec 2026: holiday weeks and laptop sleep
    left only 1 of 4 first sessions): busier, so harder to beat — records only get rarer,
    never easier. Never an EARLIER session. Point in time: only sessions before `day`."""
    from .index_mgmt import _sessions_after
    try:
        e = dt.date.fromisoformat(str(expiry)[:10])
    except ValueError:
        return None
    pe = prev_expiry(code, day)
    if pe is None or (e - pe).days > WEEKLY_GAP:
        return None
    left = _sessions_after(day, e)
    days = [d for d in logged_days(code) if d < day]
    near = {d: (logged_expiries(code, d) or [None])[0] for d in days}
    earlier = sorted({x for x in near.values() if x and x <= pe.isoformat()}, reverse=True)
    weeks, later, skipped, best = [], [], [], {}
    for E in earlier[:STAGE_WEEKS]:
        Ed = dt.date.fromisoformat(E)
        at = {_sessions_after(d, Ed): d for d in days if near[d] == E and d <= Ed}
        why = "not logged"
        for lf in (left, left - 1):
            d = at.get(lf)
            if d is None or lf < 0:
                continue
            mx = day_side_max(code, d, E, step, minutes)
            if day_readings(code, d, E, step, minutes) >= STAGE_MIN_READINGS:
                break
            why, d = f"{d:%a %d %b} only partly logged", None
        if d is None or lf < 0:
            skipped.append((E, why))
            continue
        weeks.append(d)
        if lf != left:
            later.append(d)
        for side, r in mx.items():
            if r and r.get("a", 0) > best.get(side, {}).get("a", 0):
                best[side] = r
    return dict(left=left, weeks=sorted(weeks), later=sorted(later), skipped=skipped, max=best)


def stage_name(left: int) -> str:
    return {0: "expiry day", 1: "the day before expiry"}.get(
        left, f"{left} sessions before expiry")


# ── wrong-side strikes (user, 19 Nov 2026) ───────────────────────────────────────────────
# A strike ABOVE the index normally shows calls heavier (the call is out of the money); puts
# heavier there = put writing at an in-the-money put or call writers leaving. Mirror below.
# The user's read: big players expect the index to get there. Tested before it was built
# (scripts/study_strike_anomaly*.py, 92 days of Tradebot's archive + the lane's 8): such
# strikes were reached LESS often than ordinary strikes at the same distance and time
# (-2.1 pts, t -1.5); the raw rate looks double because the pattern turns up on days already
# moving toward the strike. So the page DESCRIBES it and the scorecard grades it live.
WS_DMIN, WS_DMAX = 0.0020, 0.0120   # strike distance from the index (the study's window)
WS_TILT = 0.20                      # wrong-way net / (|calls Δ| + |puts Δ|): clearly tilted
WS_HOLD = 10                        # minutes the pattern must hold before it is named
WS_FROM = dt.time(9, 30)            # NSE's change in OI is unsettled in the first minutes
WS_GAP = 5                          # minutes without a reading that break a run (unseen)
WS_CHAIN = 0.75                     # share of the ladder leaning one way = the whole chain


# ── day size from the opening range (user, 23-26 Nov 2026) ───────────────────────────────
# The one robust intraday read here: a wide first stretch is followed by a wide rest of day
# (scripts/study_early_oi.py IC +0.4, t 7; option writing added nothing, direction none).
# Calibrated by scripts/build_open_range_calib.py on Tradebot's 1-min archive, measured the
# way this page can measure it (the open + ~1-min readings, no day high/low), in units of
# the index's 5-session ADR from DCM (out of sample: day-IC +0.45..+0.59; the 80% line held
# on 67-80% of unseen days — it runs a little narrow and the page says so).
OR_FILE = "open_range_calib.json"
_OR_CAL: dict = {}
_ADR: dict = {}
OR_ADR_TTL = 1800            # s: DCM syncs after the close; re-ask, don't pin a stale answer


def or_calib() -> dict | None:
    # beside the code, tracked: a small fitted model, not captured data (data/ is ignored)
    p = Path(__file__).resolve().parent / OR_FILE
    try:
        sig = p.stat().st_mtime
    except OSError:
        return None
    if _OR_CAL.get("sig") != sig:
        try:
            _OR_CAL.update(sig=sig, cal=json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None
    return _OR_CAL.get("cal")


def or_predict(cal: dict, code: str, hm: str, rs: float):
    """(ratio, q50, q80): the range so far `rs` (ADR units) at `hm` against a normal day at
    that time, and the rest of day's high-low (ADR units) a typical / 1-in-5 day then made.
    None when the calibration has no such time; q50/q80 None when `hm` has no curve."""
    nm = ((cal or {}).get("normal") or {}).get(code, {}).get(hm)
    if not nm:
        return None
    ratio = rs / nm
    tb = (cal.get("table") or {}).get(hm)
    if not tb:
        return ratio, None, None
    x = tb["x_lo"] if ratio <= 0 else min(max(float(np.log(ratio)), tb["x_lo"]), tb["x_hi"])
    m = tb["a"] + tb["b"] * x
    return ratio, float(np.exp(m + tb["r50"])), float(np.exp(m + tb["r80"]))


def or_forward(cal: dict, code: str, hm: str, rs: float):
    """or_predict at any minute: the rest-of-day quantiles interpolated in time between the
    calibrated marks (09:30 ... 14:00), and run down to 0 at 15:30 after the last one."""
    keys = sorted((cal or {}).get("table") or {})
    norm = ((cal or {}).get("normal") or {}).get(code, {})
    if not keys or not norm:
        return None
    nk = sorted(norm)
    hm_n = max((k for k in nk if k <= hm), default=nk[0])   # nearest calibrated time at/before
    base = or_predict(cal, code, hm_n, rs)
    if base is None:
        return None
    ratio = base[0]
    mins = lambda s: int(s[:2]) * 60 + int(s[3:5])          # noqa: E731
    t = mins(hm)

    def at(k):
        p = or_predict(cal, code, k, ratio * norm.get(k, norm[hm_n]))
        return (p[1], p[2]) if p and p[1] is not None else None

    if t <= mins(keys[0]):
        q = at(keys[0])
    elif t >= mins(keys[-1]):
        q0 = at(keys[-1])
        w = max(0.0, (mins("15:30") - t) / (mins("15:30") - mins(keys[-1])))
        q = (q0[0] * w, q0[1] * w) if q0 else None
    else:
        k1 = max(k for k in keys if mins(k) <= t)
        k2 = min(k for k in keys if mins(k) > t)
        a, b = at(k1), at(k2)
        w = (t - mins(k1)) / (mins(k2) - mins(k1))
        q = (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w) if a and b else None
    return (ratio, *q) if q else (ratio, None, None)


def recent_adr(code: str, day: dt.date, n: int = 5) -> dict | None:
    """The index's average daily high-low (% of close) over the `n` DCM sessions BEFORE
    `day`: {adr, n, last}. None when DCM can't be read or has under 3 sessions."""
    key = (code, day, n)
    hit = _ADR.get(key)
    if hit and time.time() - hit[1] < OR_ADR_TTL:
        return hit[0]
    try:
        from . import data
        with data._connect() as c:
            got = c.execute(
                "select trade_date, high_val, low_val, close_val from index_data "
                "where index_name = ? and trade_date < ? and high_val > 0 and low_val > 0 "
                "and close_val > 0 order by trade_date desc limit ?",
                [DCM_INDEX_NAME[code], day, n + 5]).fetchall()
    except Exception:                                        # noqa: BLE001 - locked / absent
        return None
    seen, vals, last = set(), [], None
    for d, h, l_, c_ in got:
        d = d if isinstance(d, dt.date) else dt.date.fromisoformat(str(d)[:10])
        d = d.date() if isinstance(d, dt.datetime) else d
        r = (h - l_) / c_ * 100
        if d in seen or not 0 < r < 15:                      # duplicate row / junk print
            continue
        seen.add(d)
        vals.append(r)
        last = last or d
        if len(vals) == n:
            break
    out = dict(adr=float(np.mean(vals)), n=len(vals), last=last) if len(vals) >= 3 else None
    _ADR[key] = (out, time.time())
    return out


def open_range_read(code: str, rows: list, cal: dict | None, adr: dict | None) -> dict | None:
    """The day's high-low since the open from the log rows (the open + every reading up to
    the last one; rewound rows = that moment), against a normal day at that time, and what
    the rest of day then typically adds. None before 09:20 or without inputs."""
    if not rows or not cal or not adr or not adr.get("adr"):
        return None
    day = str(rows[-1].get("t", ""))[:10]
    pts, o = [], None
    for r in rows:
        t = str(r.get("t", ""))
        if t[:10] != day or not "09:15" <= t[11:16] <= "15:30":
            continue
        if r.get("u"):
            pts.append((t, float(r["u"])))
        if o is None and r.get("o"):
            o = float(r["o"])
    if not pts:
        return None
    o = o or pts[0][1]
    us = [u for _, u in pts]
    hi, lo = max(max(us), o), min(min(us), o)
    t_last = pd.Timestamp(pts[-1][0])
    if t_last.time() < dt.time(9, 20):
        return None
    hm = t_last.floor("5min").strftime("%H:%M")
    rs = (hi - lo) / o * 100 / adr["adr"]
    fw = or_forward(cal, code, hm, rs)
    if fw is None:
        return None
    u = us[-1]
    unit = adr["adr"] / 100 * u
    return dict(hm=hm, t=t_last, o=o, hi=hi, lo=lo, u=u, rng=hi - lo,
                rng_pct=(hi - lo) / o * 100, rs=rs, ratio=fw[0], adr=adr["adr"],
                adr_pts=unit, q50=fw[1] * unit if fw[1] is not None else None,
                q80=fw[2] * unit if fw[2] is not None else None,
                late=pd.Timestamp(pts[0][0]).time() > dt.time(9, 20),
                first=pd.Timestamp(pts[0][0]), mv=(u / o - 1) * 100)


def or_word(ratio: float, hm: str = "09:45") -> str:
    """Before 11:00 the range is the OPEN and the words forecast; later it is most of the day
    and they only describe it (at 15:25 'a wild open' would be the wrong story)."""
    if hm >= "11:00":
        return ("a quiet day so far" if ratio < 0.75 else "an ordinary day so far"
                if ratio < 1.25 else "a busy day so far" if ratio < 1.75 else
                "a wild day so far")
    return ("quiet open → a narrower day than usual is likely" if ratio < 0.75 else
            "an ordinary open" if ratio < 1.25 else
            "a busy open → a wider day than usual is likely" if ratio < 1.75 else
            "a wild open → a wide day is likely")


OR_FOLLOW = 0.10            # % from the open before 'writers on the side it is moving' is said


def _lakh(x: float) -> str:
    return f"{x / 1e5:+.1f}L"


def _hours_left(t) -> float:
    return max(0.0, (pd.Timestamp(t).normalize() + pd.Timedelta("15:30:00")
                     - pd.Timestamp(t)) / pd.Timedelta(hours=1))


def sgn_mv(above: bool) -> int:
    """+1 when an index rise is a move TOWARD the strike."""
    return 1 if above else -1


def wrong_side(df: pd.DataFrame, strikes: list, samples: bool = False) -> dict:
    """Wrong-side strikes of one session, point in time, from the chain log frame `df`
    (OI change since yesterday's close, the screen's bars). A strike is flagged at a reading
    when it sits 0.2-1.2% from the index, the index has not reached it since the open,
    calls - puts leans the wrong way by WS_TILT of its gross, and the lean is at least the
    ladder's median |calls - puts| at that reading (not a crumb). It is NAMED once that held
    WS_HOLD minutes with no reading gap over WS_GAP. One event per strike per day (its first).

    Returns {events: DataFrame, chain: {puts, calls, n} at the last reading}. Each event:
    K, where (above/below), heavy (puts/calls), since / confirmed (times), u_since,
    pts (distance at 'since'), dist / hl / mv (distance %, hours left, % move so far toward
    the strike, at 'confirmed'), net_now, on_now, last_on, reached (time or None), to_go.
    samples=True adds 'samples': the ordinary strikes the scorecard measures events against."""
    out = dict(events=pd.DataFrame(), chain=None, samples=pd.DataFrame())
    if df is None or df.empty or not strikes or "doi" not in df.columns:
        return out
    ks = sorted({float(k) for k in strikes})
    u = df.groupby("t")["u"].first().dropna().sort_index()
    u = u[u > 0]
    if len(u) < 2:
        return out
    d = df[df["K"].isin(ks)]
    piv = d.pivot_table(index="t", columns=["side", "K"], values="doi", aggfunc="last")
    if piv.empty or not {"CE", "PE"} <= set(piv.columns.get_level_values(0)):
        return out
    ce = piv["CE"].reindex(columns=ks).reindex(u.index).ffill()
    pe = piv["PE"].reindex(columns=ks).reindex(u.index).ffill()
    C, P = ce.to_numpy(float), pe.to_numpy(float)
    U, T = u.to_numpy(float), u.index
    Kr = np.array(ks)[None, :]
    dist = (Kr - U[:, None]) / U[:, None]
    up = dist > 0
    net = C - P
    wrong = np.where(up, -net, net)
    gross = np.abs(C) + np.abs(P)
    with np.errstate(invalid="ignore", divide="ignore"):
        tilt = np.where(gross > 0, wrong / gross, np.nan)
    with warnings.catch_warnings():                          # an all-empty reading
        warnings.simplefilter("ignore", RuntimeWarning)
        typ = np.nanmedian(np.abs(net), axis=1)
    hi, lo = np.maximum.accumulate(U), np.minimum.accumulate(U)
    reached = np.where(up, hi[:, None] >= Kr, lo[:, None] <= Kr)
    in_win = (np.abs(dist) >= WS_DMIN) & (np.abs(dist) <= WS_DMAX)
    ok_t = np.array([t.time() >= WS_FROM for t in T])[:, None]
    with np.errstate(invalid="ignore"):
        flag = (ok_t & in_win & ~reached & (tilt >= WS_TILT)
                & (wrong >= typ[:, None]) & (typ[:, None] > 0))   # NaN compares False
    gap = np.r_[False, np.diff(T.values) > np.timedelta64(WS_GAP, "m")]
    hold = pd.Timedelta(minutes=WS_HOLD)
    ev = []
    for j, k in enumerate(ks):
        start = conf = None
        for i in range(len(T)):
            if flag[i, j]:
                if start is None or gap[i]:
                    start = i
                if T[i] - T[start] >= hold:
                    conf = i
                    break
            else:
                start = None
        if conf is None:
            continue
        above = bool(up[conf, j])
        hit = np.flatnonzero(reached[conf:, j])
        r_i = conf + int(hit[0]) if hit.size else None
        on = np.flatnonzero(flag[:, j])
        ev.append(dict(
            K=k, where="above" if above else "below", heavy="puts" if above else "calls",
            since=T[start], confirmed=T[conf], u_since=float(U[start]),
            pts=float(abs(k - U[start])), dist=float(abs(dist[conf, j])),
            hl=_hours_left(T[conf]), mv=float(sgn_mv(above) * (U[conf] / U[0] - 1) * 100),
            net_now=float(net[-1, j]) if np.isfinite(net[-1, j]) else None,
            on_now=bool(flag[-1, j]), last_on=T[on[-1]],
            reached=T[r_i] if r_i is not None else None, to_go=float(abs(k - U[-1]))))
    out["events"] = pd.DataFrame(ev)
    if samples:
        # the yardstick: ORDINARY strikes (in the window, not reached, not flagged) every
        # 15 min 09:45-14:30, with the same covariates. The scorecard predicts an event's
        # reach chance from these (distance, hours left, move so far toward the strike).
        recs = []
        day0 = T[0].normalize()
        for m in pd.date_range(day0 + pd.Timedelta("09:45:00"), day0 + pd.Timedelta("14:30:00"),
                               freq="15min"):
            i = T.searchsorted(m, side="right") - 1
            if i < 0 or m - T[i] > pd.Timedelta(minutes=WS_GAP):
                continue
            for j in np.flatnonzero(in_win[i] & ~reached[i] & ~flag[i]):
                above = bool(up[i, j])
                recs.append(dict(t=T[i], K=ks[j], where="above" if above else "below",
                                 dist=float(abs(dist[i, j])), hl=_hours_left(T[i]),
                                 mv=float(sgn_mv(above) * (U[i] / U[0] - 1) * 100),
                                 touch=bool(reached[-1, j])))
        out["samples"] = pd.DataFrame(recs)
    last = net[-1][np.isfinite(net[-1])]
    if last.size:
        out["chain"] = dict(puts=float((last < 0).mean()), calls=float((last > 0).mean()),
                            n=int(last.size))
    return out


def close_base(code: str, day: dt.date, expiry: str) -> dict | None:
    """The PREVIOUS SESSION's close snapshot of this expiry (with our model IV), else None.

    Only that one session: the premium label counts from yesterday's close, so a base two
    sessions old (laptop off at yesterday's close, or yesterday's snapshot without IV) would
    compare different stretches of time. Weekends and holidays are skipped by looking back
    up to 7 days for the newest snapshot (10 Nov 2026 was shut); when DCM knows the previous
    session and the snapshot is not from it, there is no base."""
    for back in range(1, 8):
        d = day - dt.timedelta(days=back)
        c = load_close(code, d)
        if not c:
            continue
        ps = prev_session(code, day)
        if ps is not None and ps != d:
            return None
        r = (c.get("chain") or {}).get(expiry)
        return r if r and r.get("v") else None
    return None


def _smile_slope(row: dict) -> dict:
    """{K: dIV/dK} from one reading's smile (mean of call and put IV per strike)."""
    ce, pe = row_sides(row)
    iv = {}
    for K in set(ce) | set(pe):
        vals = [x for x in ((ce.get(K) or {}).get("IV"), (pe.get(K) or {}).get("IV")) if x]
        if vals:
            iv[K] = float(np.mean(vals))
    ks = sorted(iv)
    if len(ks) < 3:
        return {}
    return dict(zip(ks, np.gradient([iv[k] for k in ks], ks)))


def day_check(df: pd.DataFrame, latest: dict, base_row: dict | None) -> dict:
    """Per strike and side: the day's IV move with the index's effect taken out, and the
    same measured against the rest of the chain.

      own = IV now - IV at the base + slope x (index now - index at the base)
            (the slope term removes the strike's slide along the smile: sticky-moneyness)
      rel = own - median(own) over strikes within ±5% of the index
            (the chain-wide move — index IV usually falls in a rally and rises in a fall —
            is the market's, not this strike's: without it a +1% day stamps 'writers' on
            every strike)
    Base = yesterday's close snapshot of this expiry when there is one, else each strike's
    first reading today with an IV. Returns {"by": {(side, K): (own, rel)}, "common": x,
    "base": "close" | "first"}."""
    out = {"by": {}, "common": None, "base": None}
    u1 = latest.get("u")
    if not u1:
        return out
    # the index move that slides a strike along the smile is the move of the FORWARD the IVs
    # were solved on. Yesterday's close row carries NSE's closing index (a 15:00-15:30
    # average) next to last-trade premiums: spot said +236 since the 9 Nov close, the
    # options' forward +279 (11 Nov 2026, Nifty; Bank +1,156 vs +1,238)
    use_f = bool(base_row and base_row.get("F") and latest.get("F"))
    x1 = latest["F"] if use_f else u1
    ce1, pe1 = row_sides(latest)
    sl1 = _smile_slope(latest)
    base = {}
    if base_row and base_row.get("u"):
        ce0, pe0 = row_sides(base_row)
        sl0 = _smile_slope(base_row)
        for side, d in (("CE", ce0), ("PE", pe0)):
            for K, x in d.items():
                if x.get("IV"):
                    base[(side, K)] = (x["IV"], base_row["F"] if use_f else base_row["u"],
                                       sl0.get(K))
        out["base"] = "close"
    elif not df.empty:
        f0 = df.dropna(subset=["IV", "u"]).sort_values("t").groupby(["side", "K"]).first()
        for (side, K), r in f0.iterrows():
            base[(side, K)] = (r["IV"], r["u"], None)
        out["base"] = "first"
    own = {}
    for side, d in (("CE", ce1), ("PE", pe1)):
        for K, x in d.items():
            b = base.get((side, K))
            if not b or not x.get("IV"):
                continue
            s1, s0 = sl1.get(K), b[2]
            sl = np.nanmean([v for v in (s1, s0) if v is not None]) if (s1 is not None or
                                                                          s0 is not None) else 0.0
            own[(side, K)] = x["IV"] - b[0] + sl * (x1 - b[1])
    near = [v for (side, K), v in own.items() if abs(K / u1 - 1) <= CHAIN_MONEYNESS]
    if near:
        out["common"] = float(np.median(near))
        out["by"] = {k: (v, v - out["common"]) for k, v in own.items()}
    # each strike's own noise: how much its IV wobbles from one reading to the next (robust
    # spread of the per-reading pressure). A thin strike (Fin Nifty wings: day moves of 2-26
    # pts that were noise, 5-11 Nov 2026) must move 3x its wobble before anything is called.
    out["band"] = {}
    if not df.empty:
        pr = iv_pressure(df)
        if len(pr):
            pr = pr.dropna().reset_index()
            for (side, K), g in pr.groupby(["side", "K"]):
                x = g["p"].to_numpy()
                if len(x) >= 10:
                    mad = 1.4826 * float(np.median(np.abs(x - np.median(x))))
                    out["band"][(side, K)] = max(CHECK_BAND, CHECK_NOISE_X * mad)
    return out


def check_label(state: str | None, doi, vol, rel, expiry_day: bool,
                band: float = CHECK_BAND) -> tuple:
    """(verdict text, state the IV evidence supports or None) for one strike-side's
    premium-based label.

    OI up: buyers paying up lift the strike's IV against the chain, writers selling press it.
    OI down: shorts buying back lift it (covering), longs selling out press it (unwinding)."""
    if state not in STATE_NAME.values():
        return "—", None
    if expiry_day:
        return "— not checked (expiry day)", None
    if rel is None or (isinstance(rel, float) and np.isnan(rel)):
        return "— no IV to check", None
    if not vol or vol < CHECK_MIN_VOL:
        return f"— too thin to check ({(vol or 0):,.0f} traded)", None
    if doi is not None and abs(doi) < CHURN_FRESH * vol:
        return f"≈ churn ({abs(doi) / vol:.1%} of volume)", None
    opening = state in ("Long build-up", "Short build-up")
    if abs(rel) < band:
        return ("≈ index move only" if band <= CHECK_BAND + 1e-9
                else f"≈ inside this strike's noise (±{band:.1f})"), None
    iv_state = (("Long build-up" if rel > 0 else "Short build-up") if opening
                else ("Short covering" if rel > 0 else "Long unwinding"))
    if iv_state == state:
        return f"✅ confirmed (IV {rel:+.1f} vs chain)", iv_state
    return f"⚠️ IV says {PLAIN_STATE[iv_state]} ({rel:+.1f})", iv_state


def net_driver(states: pd.DataFrame) -> pd.DataFrame:
    """Per strike and block: calls − puts OI change since yesterday's close at the block's end
    (`level`), the block's step (`step` = calls' change − puts' change), and WHO drove the
    step: the side that moved more contracts, with its state and what that does to the index.

    A rising calls − puts line is NOT bullish by itself: it rises on call buying (bullish),
    call writing (bearish), put long unwinding (bullish) or put short covering (bearish) — so
    the driver, not the slope, carries the meaning. `lean` = sign of both sides' bullish minus
    bearish contracts; `code` names the bigger mover. A side with no reading in a block counts
    zero; a tie goes to the calls."""
    cols = ["K", "block", "level", "step", "dC", "dP", "side", "state", "lean", "code",
            "c_state", "p_state", "bull", "moved"]
    if states.empty:
        return pd.DataFrame(columns=cols)
    w = states.pivot_table(index=["K", "block"], columns="side",
                           values="d_oi", aggfunc="sum").reindex(columns=["CE", "PE"])
    st_ = states.set_index(["K", "block", "side"])
    out = []
    for K, g in w.groupby(level=0):
        g = g.droplevel(0).sort_index()
        dc, dp = g["CE"].fillna(0.0), g["PE"].fillna(0.0)
        level = (dc - dp).cumsum()
        for b in g.index:
            def look(sd, col, default=None):
                try:
                    v = st_.loc[(K, b, sd), col]
                    return v.iloc[0] if isinstance(v, pd.Series) else v
                except KeyError:
                    return default
            cs, ps = look("CE", "state"), look("PE", "state")
            side = "CE" if abs(dc[b]) >= abs(dp[b]) else "PE"
            state = cs if side == "CE" else ps
            # colour = BOTH sides together (bullish minus bearish contracts at this strike in
            # this block): the bigger mover alone would hide a big opposite move on the other
            # side. The label still names the bigger mover.
            lc, lp = (look("CE", "lean", 0) or 0), (look("PE", "lean", 0) or 0)
            lean = int(np.sign(lc * abs(dc[b]) + lp * abs(dp[b])))
            word = PLAIN_STATE.get(state, "") if state else ""
            code = (("C" if side == "CE" else "P") + SHORT_WORD.get(word, "")
                    if state in STATE_NAME.values() else "")
            # bull = bullish minus bearish contracts (the colour's tally, kept so a day can
            # be added up: the net's dot in 'OI ± today'); moved = contracts either side
            out.append((K, b, level[b], dc[b] - dp[b], dc[b], dp[b], side,
                        state, lean, code, cs, ps,
                        float(lc * abs(dc[b]) + lp * abs(dp[b])),
                        float(abs(dc[b]) + abs(dp[b]))))
    return pd.DataFrame(out, columns=cols)


def _strike_says(lc: int, lp: int, sc: str | None = None, sp: str | None = None) -> str:
    """One verdict per strike from its call and put states. Same state on BOTH sides is its
    own read, not 'mixed': writers on both sides = a straddle being sold (a range expected;
    9 Nov 2026 expiry day: every Best strike), buyers on both sides = a move expected."""
    if sc and sc == sp:
        both = {"Short build-up": "⚪ writers on both sides (range expected)",
                "Long build-up": "⚪ buyers on both sides (move expected)",
                "Short covering": "⚪ writers exiting both sides",
                "Long unwinding": "⚪ buyers exiting both sides"}
        if sc in both:
            return both[sc]
    t = lc + lp
    if t >= 2:
        return "🟢 bullish (both sides)"
    if t <= -2:
        return "🔴 bearish (both sides)"
    if t == 1:
        return "🟢 leaning bullish"
    if t == -1:
        return "🔴 leaning bearish"
    return "⚪ mixed" if lc or lp else "⚪ quiet"


def drill_table(latest: dict, df: pd.DataFrame, ks: list, center, by: str = "premium",
                spot=None, check: dict | None = None, expiry_day: bool = False) -> pd.DataFrame:
    """One row per strike of the bucket (low to high, as the grids below it): today's call and put state, judged
    since yesterday's close (premium) or since each strike's first IV of the day (IV)."""
    ce, pe = row_sides(latest)
    cum_iv = {}
    if by == "IV" and not df.empty:
        pr = iv_pressure(df)
        if len(pr):
            pr = pr.reset_index()
            pr = pr[pr["K"].isin(ks)]
            cum_iv = pr.groupby(["side", "K"])["p"].sum(min_count=1).to_dict()
    near = min(ks, key=lambda k: (abs(k - spot), k)) if spot and ks else None
    rows = []
    for K in sorted(ks):
        rec = {"Strike": f"{K:,.0f}" + (" ★" if K == center else "")
               + (" ◀ index" if K == near else "")}
        leans, states, cleans, cstates = [], [], [], []
        for side, d, nm in (("CE", ce, "Call"), ("PE", pe, "Put")):
            x = d.get(K) or {}
            oi, doi = x.get("oi"), x.get("doi")
            if by == "IV":
                dx = cum_iv.get((side, K))
                dx = None if dx is None or (isinstance(dx, float) and np.isnan(dx)) else dx
            else:
                dx = x.get("chg")
            stt, ln = build_state(side, doi, dx, oi, by)
            leans.append(ln)
            states.append(stt)
            rec[f"{nm} OI"] = oi
            rec[f"{nm} ΔOI"] = doi
            rec[f"{nm} {'Δ premium' if by != 'IV' else 'Δ IV'}"] = dx
            vol = x.get("vol")
            rec[f"{nm} volume"] = vol
            rec[f"{nm} fresh %"] = (100.0 * doi / vol) if vol and doi is not None else None
            word = PLAIN_STATE[stt] if stt in STATE_NAME.values() else stt
            rec[f"{nm} state"] = ("—" if stt is None else
                                  ("🟢 " if ln > 0 else "🔴 " if ln < 0 else "⚪ ") + word)
            if check is not None:
                rel = (check.get("by", {}).get((side, K)) or (None, None))[1]
                verdict, ivs = check_label(stt, doi, vol, rel, expiry_day,
                                           check.get("band", {}).get((side, K), CHECK_BAND))
                rec[f"{nm} IV vs chain"] = rel
                rec[f"{nm} check"] = verdict
                cst = stt if verdict.startswith("✅") else ivs if verdict.startswith("⚠") else None
                cstates.append(cst)
                cleans.append(0 if cst is None else (1 if cst in _BULL_STATES[side] else -1))
        c, p_ = rec["Call ΔOI"], rec["Put ΔOI"]
        rec["Calls − puts ΔOI"] = (c - p_) if c is not None and p_ is not None else None
        rec["Strike says"] = _strike_says(*leans, *states)
        if check is not None:
            v = _strike_says(*cleans, *cstates)
            rec["Strike says (checked)"] = "⚪ nothing confirmed" if v == "⚪ quiet" else v
        rows.append(rec)
    out = pd.DataFrame(rows)
    for c in out.columns:
        if c != "Strike" and not c.endswith(("state", "says", "check", "(checked)")):
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    return out


def bucket_series(df: pd.DataFrame, bmap: dict, lot: int | None,
                  base: str = "yday") -> pd.DataFrame:
    """Long frame per reading x bucket: calls / puts OI change (₹ Cr at the first reading's
    index level, or contracts without a lot), calls - puts, PCR, and call / put OI. A reading
    counts for a bucket only when 90% of its strikes are in it (as session_series)."""
    if df.empty or not bmap:
        return pd.DataFrame()
    w = df[df["K"].isin(list(bmap))].copy()
    if w.empty:
        return pd.DataFrame()
    w["bucket"] = w["K"].map(bmap)
    if base == "first":
        w = w.sort_values("t")
        w["chg_"] = w["oi"] - w.groupby(["side", "K"])["oi"].transform("first")
    else:
        w["chg_"] = w["doi"]
    spot = df.groupby("t")["u"].first().dropna()
    mult = (lot * spot.iloc[0] / 1e7) if lot and len(spot) else 1.0
    size = pd.Series(bmap).value_counts()
    g = w.groupby(["t", "bucket", "side"]).agg(n=("K", "nunique"), chg=("chg_", "sum"),
                                                oi=("oi", "sum")).unstack("side")
    out = pd.DataFrame(index=g.index)
    for side, nm in (("CE", "calls"), ("PE", "puts")):
        if ("chg", side) not in g:
            return pd.DataFrame()
        need = SERIES_QUORUM * pd.Series([size[b] for b in g.index.get_level_values("bucket")],
                                         index=g.index)
        ok = g[("n", side)] >= need
        out[nm] = (g[("chg", side)] * mult).where(ok)
        out[f"{nm} OI"] = g[("oi", side)].where(ok)
    out["calls − puts"] = out["calls"] - out["puts"]
    out["PCR"] = out["puts OI"] / out["calls OI"]
    return out.reset_index()


METRICS = {
    "OI change since yesterday": ("doi", "contracts", "+,.0f"),
    "Open interest": ("oi", "contracts", ",.0f"),
    "Volume per block": ("vol5", "contracts", ",.0f"),
    "Implied volatility": ("IV", "IV %", ".2f"),
    "Premium (last price)": ("ltp", "₹", ",.2f"),
}


BLOCKS = (5, 15, 30, 60)          # minutes; every block counted from 09:15 (NSE's hourly candles)
SESSION_OPEN = dt.time(9, 15)


def block_start(t, minutes: int, anchor=None) -> pd.Series:
    """Start of the session block each time falls in, counted from 09:15: an hour block is
    09:15-10:15, 10:15-11:15 ... 14:15-15:15, 15:15-15:30 (as NSE / chart sites draw hourly
    candles). Clock-hour blocks (09:00-10:00) would give the first hour only 45 minutes."""
    t = pd.Series(pd.to_datetime(t)).reset_index(drop=True)
    m = pd.Timedelta(minutes=minutes)
    if anchor is not None:
        # COUNTED BACK from `anchor` (the latest reading): blocks are (anchor − k·m, anchor −
        # (k−1)·m], so the newest block is always a full one ending now. Still keyed by START.
        a = pd.Timestamp(anchor)
        k = ((a - t) // m) + 1
        return a - k * m
    anchor = t.dt.normalize() + pd.Timedelta(hours=SESSION_OPEN.hour, minutes=SESSION_OPEN.minute)
    return anchor + ((t - anchor) // m) * m


def block_span(block, minutes: int, first=None, running=None) -> pd.Series:
    """'13:15–13:30' for each block start (the column label is the START, as a candle's).
    The first block adds 'from yesterday's close' (its OI and premium count from there);
    the block still being filled adds 'so far'. Blocks never run past 15:30."""
    b = pd.Series(pd.to_datetime(block)).reset_index(drop=True)
    end = b + pd.Timedelta(minutes=minutes)
    close = b.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    end = end.where(end <= close, close)
    out = b.dt.strftime("%H:%M") + "–" + end.dt.strftime("%H:%M")
    if first is not None:
        out = out.where(b != pd.Timestamp(first), out + " · from yesterday's close")
    if running is not None:
        out = out.where(b != pd.Timestamp(running), out + " · so far")
    return out


def strike_panels(df: pd.DataFrame, strikes: list, metric: str,
                  minutes: int | None = None) -> pd.DataFrame:
    """Long frame for the small-multiples grid: t, K, side, v.

    minutes=None: every reading. Otherwise one point per block:
      levels (OI, OI change, IV, premium) - the LAST reading in the block, plotted at that
        reading's own time (the block still running ends at 'now', not in the future);
      volume - contracts traded IN the block (bars at the block's start), default 5 min."""
    col = METRICS[metric][0]
    w = df[df["K"].isin(strikes)]
    if w.empty:
        return pd.DataFrame(columns=["t", "K", "side", "v"])
    if col == "vol5":
        m = minutes or 5
        w = w.sort_values("t")
        parts = []
        for (side, K), g in w.groupby(["side", "K"]):
            v = g.set_index("t")["vol"]
            step = v.diff()
            step[step < 0] = np.nan          # NSE resets / a bad print: not negative volume
            if len(v):
                # NSE's volume is cumulative from 09:15, so the first reading's own count is
                # trading between 09:15 and that reading: it belongs to one block only when the
                # reading is inside the session's FIRST block. A late start (laptop woke at
                # 10:40) would otherwise pile the whole morning into one bar.
                b0 = block_start([v.index[0]], m).iloc[0]
                first_block = b0 == b0.normalize() + pd.Timedelta(
                    hours=SESSION_OPEN.hour, minutes=SESSION_OPEN.minute)
                step.iloc[0] = v.iloc[0] if first_block and pd.notna(v.iloc[0]) else np.nan
            b = step.groupby(block_start(step.index, m).values).sum(min_count=1)
            parts.append(pd.DataFrame({"t": b.index, "K": K, "side": side, "v": b.values}))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["t", "K", "side", "v"])
    out = w[["t", "K", "side", col]].rename(columns={col: "v"})
    if minutes:
        out = out.dropna(subset=["v"]).sort_values("t").reset_index(drop=True)
        out = out.groupby(["side", "K", block_start(out["t"], minutes)]).tail(1)
    return out.reset_index(drop=True)


def oi_blocks(df: pd.DataFrame, strikes: list, minutes: int = 15) -> pd.DataFrame:
    """Per strike, side and block: contracts opened (+) or closed (-) in that block. The first
    block is measured from YESTERDAY's close (OI - change at the first reading), so the opening
    rush is in it; after that, from the previous block's last reading. Blocks sum exactly to
    the day's change at the last reading."""
    w = df[df["K"].isin(strikes)].sort_values("t")
    out = []
    for (side, K), g in w.groupby(["side", "K"]):
        g = g.dropna(subset=["oi"])
        if g.empty:
            continue
        prev0 = g["oi"].iloc[0] - (g["doi"].iloc[0] or 0.0)
        last = g.groupby(block_start(g["t"], minutes).values)["oi"].last().dropna()
        chg = last.diff()
        chg.iloc[0] = last.iloc[0] - prev0
        out.append(pd.DataFrame({"block": chg.index, "K": K, "side": side, "chg": chg.values}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["block", "K", "side", "chg"])


def fut_series(rows: list) -> pd.DataFrame:
    """Near-month index future through the session (next month on its expiry day)."""
    recs = []
    for r in rows:
        try:
            t = pd.Timestamp(r["t"])
        except Exception:                                    # noqa: BLE001
            continue
        F = r.get("F") or {}
        live = [k for k in sorted(F) if dt.date.fromisoformat(k) > t.date()] or sorted(F)
        if not live:
            continue
        ltp, prev, oi, doi, vol = (F[live[0]] + [None] * 5)[:5]
        s = r.get("s")
        recs.append(dict(t=t, expiry=live[0], ltp=ltp, prev=prev, oi=oi, doi=doi, vol=vol,
                         spot=s))
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    df = df.set_index("t").sort_index()
    df["fut %"] = (df["ltp"] / df["prev"] - 1) * 100
    df["premium bps"] = (df["ltp"] / df["spot"] - 1) * 1e4
    df["oi %"] = df["doi"] / (df["oi"] - df["doi"]) * 100
    return df


def fut_word(chg, doi) -> str | None:
    if chg is None or doi is None or chg == 0 or doi == 0:
        return None
    return ("long build" if chg > 0 else "short build") if doi > 0 else \
        ("short covering" if chg > 0 else "long unwind")


FUT_BLOCK_FLOOR = 0.001   # |OI change| in a block under 0.1% of the contract's OI = quiet
                          # (Nifty Nov-2026: median 15-min block 240-600 of ~186k = 0.13-0.32%)
FUT_BLOCK_MIN = 100       # ... and never under 100 contracts: the far month holds a few
                          # thousand, where 0.1% is 3 contracts and every block 'builds'
FUT_PX_FLOOR = 0.0002     # |price change| under 0.02% (5 pts on 25,000) = flat: OI alone can't say
FUT_ROLL_SESSIONS = 5     # within this many sessions of expiry, near-out / next-in = the roll
FUT_STATE_LEAN = {"Long build-up": 1, "Short covering": 1, "Short build-up": -1,
                  "Long unwinding": -1, "Quiet": 0, "Unclear": 0, "Roll": 0,
                  "Roll / settle": 0}
FUT_STATE_SHORT = {"Long build-up": "LB", "Short covering": "SC", "Short build-up": "SB",
                   "Long unwinding": "LU", "Quiet": "·", "Unclear": "?", "Roll": "roll",
                   "Roll / settle": "set"}


def in_roll(day: dt.date, near: str) -> bool:
    """Is the nearest futures month in its roll window, EXPIRY DAY INCLUDED? (0 sessions left
    was read as 'unknown' and became 99: on 23 Nov 2026 no block was marked.)"""
    exp = dt.date.fromisoformat(near)
    if exp < day:                               # a dead contract still in the feed
        return False
    n = sessions_left(day, exp)
    return n is not None and n <= FUT_ROLL_SESSIONS


def fut_block_state(d_px, d_oi, px, oi, oi_floor: float = FUT_BLOCK_FLOOR,
                    px_floor: float = FUT_PX_FLOOR) -> str:
    """Futures 'who did what' in one block from price change × OI change, the standard
    four words. Futures have one position per contract — no buyers/writers split — so a
    block says long/short build-up or covering/unwinding, not call/put anything."""
    if d_px is None or d_oi is None or pd.isna(d_px) or pd.isna(d_oi) or not oi or not px:
        return "Unclear"
    if abs(d_oi) < max(oi_floor * oi, FUT_BLOCK_MIN):
        return "Quiet"
    if abs(d_px) < px_floor * px:
        return "Unclear"
    return (("Long build-up" if d_px > 0 else "Short build-up") if d_oi > 0 else
            ("Short covering" if d_px > 0 else "Long unwinding"))


FUT_TAIL_HOLE = 5.0       # minutes of a block's end missing before the next block's first
                          # reading: the step between them is the hole's, not one block's
FUT_SPIKE = 0.25          # a one-reading jump this big that the next reading takes back


def fut_clean(rows: list, day: dt.date | None = None) -> list:
    """The futures log without the readings that cannot be true. Never raises.

    A row goes when its time cannot be read or it belongs to another day. ONE contract's
    values in a row are blanked (the other contracts stay) when
      price or OI is missing, not a number or not above zero;
      OI − change is not yesterday's close (settle_base) and the odd figure is a one-off on
      this contract alone. NSE serving ANOTHER VERSION of yesterday's OI (it recurs, or every
      contract of the reading is off) is recounted instead. A missing change is filled;
      OI jumps by FUT_SPIKE and the very next reading takes the whole jump back. (Today's
      last reading has no next one yet, so it can only be caught by the rules above.)"""
    out = []
    for r in rows or []:
        try:
            t = pd.Timestamp(r["t"])
            if pd.isna(t) or (day is not None and t.date() != day):
                continue
            t = t.tz_localize(None) if t.tzinfo else t
        except Exception:                                    # noqa: BLE001 - unreadable time
            continue
        F = {}
        for e, v in (r.get("F") or {}).items():
            vals = []
            for x in (list(v or []) + [None] * 5)[:5]:
                try:
                    x = None if x is None or isinstance(x, bool) else float(x)
                except (TypeError, ValueError):
                    x = None
                vals.append(x if x is not None and np.isfinite(x) else None)
            try:
                dt.date.fromisoformat(e)
            except (TypeError, ValueError):
                continue
            ltp, _, oi, _, _ = vals
            F[e] = vals if ltp and oi and ltp > 0 and oi > 0 else [None] * 5
        out.append((t, dict(r, t=t.isoformat(), F=F)))
    out = [r for _, r in sorted(out, key=lambda x: x[0])]
    # NSE can serve another version of yesterday's OI for a few readings (1 Dec 2026 open): the
    # OI itself is right there, only the change is not — such a reading is RECOUNTED, not lost.
    # Its mark: the same other figure comes back, or EVERY contract of the reading is off.
    bases = {e: settle_base([round(r["F"][e][2] - r["F"][e][3], 3) for r in out
                             if (r["F"].get(e) or [None] * 5)[2] and r["F"][e][3] is not None])
             for e in {e for r in out for e in r["F"]}}

    def _off(r, e):
        v = r["F"].get(e)
        return bool(v and v[2] and v[3] is not None and bases[e] is not None
                    and abs(v[2] - v[3] - bases[e]) > 0.5)
    whole = {id(r) for r in out
             if sum(bool(v and v[2]) for v in r["F"].values()) >= 2
             and all(_off(r, e) for e, v in r["F"].items() if v and v[2])}
    for e, base in bases.items():
        seen: dict = {}
        for r in out:
            if _off(r, e):
                x = round(r["F"][e][2] - r["F"][e][3], 3)
                seen[x] = seen.get(x, 0) + 1
        kept = []
        for r in out:
            v = r["F"].get(e)
            if not v or not v[2]:
                continue
            if v[3] is None:
                v[3] = v[2] - base if base is not None else None
            elif _off(r, e):
                if id(r) in whole or seen.get(round(v[2] - v[3], 3), 0) >= 2:
                    v[3] = v[2] - base
                else:
                    r["F"][e] = [None] * 5
                    continue
            kept.append(r)
        oi = [r["F"][e][2] for r in kept]
        for i in range(1, len(kept) - 1):
            a, x, b = oi[i - 1], oi[i], oi[i + 1]
            if abs(x - a) > max(FUT_SPIKE * a, FUT_BLOCK_MIN) and abs(b - a) <= 0.05 * a:
                kept[i]["F"][e] = [None] * 5
    return out


def fut_blocks(rows: list, minutes: int = 15, day: dt.date | None = None) -> pd.DataFrame:
    """Index futures per expiry and block: last reading of each block, price / OI / basis
    change in the block, volume traded in it, the state. The first block counts from
    yesterday's close (prev close, OI − change) like the option cells; later blocks are
    last-reading-to-last-reading, so block OI changes sum to the day's change. In the roll
    window (≤ FUT_ROLL_SESSIONS to the near expiry) a block where the near month LOSES OI
    while the next month GAINS it is marked 'Roll' on both — positions moving, not a view.
    On EXPIRY DAY the expiring month's closing blocks are 'Roll / settle' whatever the next
    month does (the contract ends today: closing it is no view), and the next month keeps its
    own states — nearly every block would meet the roll rule (Nifty 25 of 25 on 23 Nov 2026)
    and painting it all blue would hide the one contract worth reading that day.

    After a HOLE — the log started after the first block, whole blocks are missing, or the
    previous block's last FUT_TAIL_HOLE minutes are — the step into the block is not one
    block's work (19 Nov 2026 cut at 12:40: a whole morning drawn as one 'LB +3k'). Such a
    block (hole=True) keeps the whole step in d_oi / d_px, so the sum still holds, but its
    state, d_oi_in, d_px_in, vol and d_prem are only what was SEEN inside the block (first to
    last reading); with a single reading the state is Unclear."""
    cols = ["block", "t", "expiry", "px", "d_px", "oi", "d_oi", "vol", "prem", "d_prem",
            "state", "lean", "near", "hole", "d_oi_in", "d_px_in", "t_in", "n_in",
            "px_hi", "px_lo", "px_first", "oi_hi", "oi_lo"]
    recs = []
    for r in fut_clean(rows, day):
        for e, (ltp, prev, oi, doi, vol) in r["F"].items():
            if ltp is None or oi is None:
                continue
            sp = r.get("s")
            recs.append(dict(t=pd.Timestamp(r["t"]), expiry=e, ltp=ltp, prev=prev, oi=oi,
                             doi=doi or 0.0, vol=vol,
                             prem=(ltp / sp - 1) * 1e4 if sp else np.nan))
    if not recs:
        return pd.DataFrame(columns=cols)
    w = pd.DataFrame(recs).sort_values("t", kind="stable")
    w["vol"] = pd.to_numeric(w["vol"], errors="coerce")
    w["prev"] = pd.to_numeric(w["prev"], errors="coerce")
    day = day or w["t"].iloc[0].date()
    open_b = pd.Timestamp(dt.datetime.combine(day, SESSION_OPEN))
    step = pd.Timedelta(minutes=minutes)
    exps = sorted(w["expiry"].unique())
    near = exps[0]
    out = []
    for e, g in w.groupby("expiry"):
        g = g.reset_index(drop=True)
        g["block"] = block_start(g["t"], minutes).values
        gb = g.groupby("block")
        head, last = gb.head(1).set_index("block"), gb.tail(1).set_index("block")
        n_in = gb.size()
        # the block's highest / lowest READING (~1 min snapshots, not exchange ticks): the
        # candle view's wicks
        px_hi, px_lo, oi_hi, oi_lo = (gb["ltp"].max(), gb["ltp"].min(), gb["oi"].max(),
                                      gb["oi"].min())
        # seen inside the block (first to last reading): what a block after a HOLE gets
        bvol = gb["vol"].max() - gb["vol"].min()
        # an ordinary block: last reading to last reading, like its OI — first-to-last
        # dropped the trades between the previous block's last reading and this one's first
        # (~1 minute of every block; user, 18 Dec 2026, volume strip)
        vol_ll = last["vol"].diff()
        vol_ll[vol_ll < 0] = np.nan                  # a feed reset is not negative volume
        # first block's volume = the whole cumulative count at its last reading
        if last.index[0] <= open_b:
            bvol.iloc[0] = last["vol"].iloc[0] if pd.notna(last["vol"].iloc[0]) else np.nan
            vol_ll.iloc[0] = bvol.iloc[0]
        d_oi = last["oi"].diff()
        d_oi.iloc[0] = last["doi"].iloc[0]                      # vs yesterday's close
        d_px = last["ltp"].diff()
        d_px.iloc[0] = (last["ltp"].iloc[0] - last["prev"].iloc[0]
                        if pd.notna(last["prev"].iloc[0]) else np.nan)
        d_pr = last["prem"].diff()
        prev_b = None
        for b in last.index:
            hole = (b > open_b if prev_b is None else
                    b - prev_b > step or
                    prev_b + step - last["t"][prev_b] > pd.Timedelta(minutes=FUT_TAIL_HOLE))
            if hole:
                oi_in = last["oi"][b] - head["oi"][b]
                px_in = last["ltp"][b] - head["ltp"][b]
                pr = last["prem"][b] - head["prem"][b]
                stt = (fut_block_state(px_in, oi_in, last["ltp"][b], last["oi"][b])
                       if n_in[b] > 1 else "Unclear")
            else:
                oi_in, px_in, pr = d_oi[b], d_px[b], d_pr.get(b, np.nan)
                stt = fut_block_state(px_in, oi_in, last["ltp"][b], last["oi"][b])
            v_b = bvol.get(b, np.nan) if hole else vol_ll.get(b, np.nan)
            out.append((b, last["t"][b], e, last["ltp"][b], d_px[b], last["oi"][b], d_oi[b],
                        v_b, last["prem"][b], pr, stt, FUT_STATE_LEAN[stt],
                        e == near, bool(hole), oi_in, px_in, head["t"][b], int(n_in[b]),
                        px_hi[b], px_lo[b], head["ltp"][b], oi_hi[b], oi_lo[b]))
            prev_b = b
    fb = pd.DataFrame(out, columns=cols)
    if near == day.isoformat():
        m = (fb["expiry"] == near) & (fb["d_oi_in"] < 0) & \
            (fb["d_oi_in"].abs() >= FUT_BLOCK_FLOOR * fb["oi"]) & (fb["state"] != "Quiet")
        fb.loc[m, ["state", "lean"]] = ["Roll / settle", 0]
    elif len(exps) > 1 and in_roll(day, near):
        nxt = exps[1]
        for b in fb["block"].unique():
            a = fb[(fb["block"] == b) & (fb["expiry"] == near)]
            c = fb[(fb["block"] == b) & (fb["expiry"] == nxt)]
            if len(a) and len(c) and a["d_oi_in"].iloc[0] < 0 < c["d_oi_in"].iloc[0] and \
                    abs(a["d_oi_in"].iloc[0]) >= FUT_BLOCK_FLOOR * a["oi"].iloc[0]:
                fb.loc[(fb["block"] == b) & (fb["expiry"].isin([near, nxt])),
                       ["state", "lean"]] = ["Roll", 0]
    return fb


# ── lot size: proven from the bhavcopy, never guessed silently ─────────────────────────────
_LOTS: dict = {}          # key -> (lot, how, checked_at); a proof is kept all day
LOT_RETRY_S = 600.0       # an unproven lot is asked again after this long


def _lot(code: str, expiry: str, latest: dict, day: dt.date) -> tuple:
    """(lot, how). Proof: for every strike in the row with yesterday >= 100 contracts,
    bhavcopy OI (shares) / (live OI - change) must be the SAME whole number.

    Unproven results (archive locked by a DCM write, a pre-open chain whose 'change' is
    against the day before, a brand-new expiry) are retried every 10 minutes, never kept
    for the day."""
    key = (code, expiry, day)
    hit = _LOTS.get(key)
    if hit and (hit[1].startswith("proven") or time.time() - hit[2] < LOT_RETRY_S):
        return hit[0], hit[1]
    lot, how = None, None
    try:
        from . import data
        ce, pe = row_sides(latest)
        with data._connect() as c:
            prev = c.execute("select max(trade_date) from fno_bhavcopy where trade_date < ? "
                             "and symbol = ? and instrument = 'OPTIDX'", [day, code]).fetchone()[0]
            df = c.execute("""select strike_price k, option_type s, open_interest oi
                              from fno_bhavcopy where trade_date = ? and symbol = ?
                              and instrument = 'OPTIDX' and expiry_date = ?""",
                           [prev, code, dt.date.fromisoformat(expiry)]).df() if prev else None
        if df is not None and len(df):
            ratios = []
            for r in df.itertuples():
                d = (ce if r.s == "CE" else pe).get(float(r.k))
                if not d or d.get("doi") is None:
                    continue
                p = d["oi"] - d["doi"]
                if p >= 100:
                    ratios.append(r.oi / p)
            if len(ratios) >= 5:
                q = np.round(np.array(ratios))
                if np.all(np.abs(np.array(ratios) - q) < 1e-6) and len(set(q)) == 1 and q[0] > 0:
                    lot, how = int(q[0]), f"proven on {len(ratios)} strikes vs {prev:%d %b}"
    except Exception:                                        # noqa: BLE001
        pass
    if lot is None:
        other = [v for (c_, e_, d_), v in _LOTS.items()
                 if c_ == code and d_ == day and v[1].startswith("proven")]
        if other:
            lot, how = other[0][0], "same as this index's other expiry (proven)"
        elif code in LOT_FALLBACK:
            lot, how = LOT_FALLBACK[code], "assumed — no bhavcopy row could prove it"
        else:
            how = "unknown"
    _LOTS[key] = (lot, how, time.time())
    return lot, how


def sessions_left(day: dt.date, expiry: dt.date) -> int | None:
    im._dcm()                                    # puts DCM on the path for its calendar
    n = im._sessions_left(day, expiry)
    if n is None:
        n = int(np.busday_count(day + dt.timedelta(days=1), expiry + dt.timedelta(days=1)))
    return n


# ── page ──────────────────────────────────────────────────────────────────────────────
CE_COLOR, PE_COLOR = "#ef6c57", "#2bb673"

HELP = """
**What this page is.** NSE's live option chain for one index and one expiry, cut to the
**ATM (At The Money)** strike — the listed strike nearest the index — and **8 strikes either
side (17 strikes)**. Every NSE refresh (about once a minute) is logged from 09:15, so each
strike has its own history for the session: calls and puts, **OI (Open Interest)**, volume,
**IV (Implied Volatility)** and premium.

**Units.** OI and volume are **contracts**, as NSE prints them (checked: live OI × lot =
the bhavcopy exactly). Session totals are also shown in **₹ crore of exposure** = contracts ×
lot × index level at the day's first reading — the size of the position, not the premium.

**Live OI is provisional.** NSE corrects open interest after the bell (6 Nov 2026: whole Nifty
weekly chain −2.6% calls / −2.2% puts at 15:40; Nifty futures' change on the day flipped from
+8,927 to −8,509). When NSE has corrected them the figures equal the bhavcopy exactly, but a
15:40 stamp does not prove it: on many days the correction comes later. The page keeps the
after-bell print, but calls nothing official and scores nothing except against the evening
bhavcopy — the live log's score sits under the strike table.

**IV is computed here**, not taken from NSE: Black-76 against the forward implied by the
options' own put-call parity, from quote mids, on the market's clock. NSE's figure prices
against spot and disagreed between call and put at the same strike by 3-9 points on 6 Nov.

**The two reads in the table.**
- *IV read (default)*: OI change and IV change, both **since this morning's first reading**.
  More contracts at a richer IV = buyers paying up; more contracts at a cheaper IV = writers
  supplying. A rally lowers index IV across the chain, so on a strong up-day this leans
  "writers" — read it strike against strike, not as an absolute.
- *Premium read (as most sites)*: premium change × OI change vs yesterday. On the stock
  archive this was a price echo — a call's premium rises on any up-move.

**Colours.** 🟢 = the bullish reading of that side (call buying / call shorts covering; put
writing / put buyers leaving), 🔴 = the bearish one, ⚪ = not called.

**Nothing here forecasts.** Tradebot's tests on index option OI: walls follow price, max pain
does not pin (49% vs 50%), an OI surge precedes *smaller* moves, call/put crossovers are at
best mildly contrarian. Use it to see who is positioned where, not which way the index goes.

**The futures row under the index bars** reads the index futures block by block in the same clock: long build-up / short build-up / short covering / long unwinding from price × OI, one row per listed expiry, with volume and the futures premium in the tooltip. Its OI is NSE's live running estimate, which has had the wrong sign at the close on some days — a hint beside the option grids, not a count.

**The % next to each session is how much of it the log holds.** The capture reads NSE about once a minute; when the dashboard was off or NSE did not answer, there is a silence. Every silence longer than 3 minutes is counted as missing, and the ones of 5 minutes or more are listed under the session box. Inside such a stretch the grids still add up (OI change is first-to-last), but they cannot say when in the gap it happened.

**The ⏱ timer rewinds the whole page.** Drag the slider (or ◀ ▶, 5 minutes a step) to a minute of the session and everything below is rebuilt from the readings logged up to that minute only — metrics, ladder, buckets, both block grids, alerts, futures. It shows what the page showed then, with the provisional OI it had then; nothing later leaks in. Works on today and on any logged session.

**The scorecard (bottom of the page) keeps the page honest.** Every finished session is
re-read at eight fixed times from its own log — only what was known then — and stored next
to what the index did in the next 30 and 60 minutes and to the close. Seven readings were
named before any grade was looked at. It stays locked until 40 sessions per index; a hit
rate on fewer days is a coin's recent streak.
"""

TIP = {
    "Strike": "Strike price. ★ marks the ATM (At The Money) strike — the strike on the chosen "
              "strike gap nearest the index right now. Example: Nifty 24,938 → ATM 24,900 on "
              "the 100-point gap, 24,950 on NSE's listed 50-point gap.",
    "read": "One-word reading of this strike (see 'Read' switch above the table). Example: "
            "a put with 'writers adding' = more puts sold at a cheaper IV since the morning "
            "— someone is willing to be long the index below that strike. 🟢 bullish reading "
            "of that side, 🔴 bearish, ⚪ not called.",
    "ΔOI": "Change in open interest since YESTERDAY's close, in contracts (NSE's own figure). "
           "Example: +64,000 on the 25,000 put = 64,000 put contracts opened today.",
    "OI": "Open interest now, contracts. Example: 1,77,000 calls open at 25,000.",
    "ΔOI since first": "Change in open interest since TODAY's first logged reading (09:15 if "
                       "the log started then). This is what the IV read uses.",
    "Volume": "Contracts traded today so far. Example: 71,73,879 on the ATM call the day "
              "before expiry — volume many times OI is normal that close to expiry.",
    "IV": "Implied volatility %, computed here (Black-76) against the forward implied by the "
          "options themselves (put-call parity), from the bid/ask mid when the quote is tight, "
          "on the market's clock. NOT NSE's figure: NSE prices against spot and on 6 Nov put "
          "its call IV 5-9 points below its put IV at the same strike. Blank = no price gives "
          "an IV (stale print at or below intrinsic value). Example: 18.1 = priced for ~18% "
          "annualised moves.",
    "ΔIV": "IV now minus IV at today's first reading, vol points. Example: −1.5 = the option "
           "got 1.5 points cheaper in volatility terms since the morning.",
    "LTP": "Last traded premium, ₹. It is the LAST TRADE — on a strike that has not traded "
           "for a while it is old.",
    "Chg %": "Premium change vs yesterday's 'close' — NSE's close for an option is its LAST "
             "TRADE, which can be stale (5 Nov 2026: Nifty 25000 call 'close' ₹35.90 while "
             "NSE's own settlement value was ₹5.55). Example: +364% on an ATM call after a "
             "+400 pt day the session before expiry.",
}


def _fmt_n(v, f="{:,.0f}"):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


def _ladder_view(st, tab: pd.DataFrame, latest: dict, mode: str) -> None:
    if tab.empty:
        st.info("No strikes to show.")
        return
    w = walls(latest, list(tab["Strike"]))
    cols_ce = ["CE read", "CE ΔOI", "CE OI", "CE ΔOI since first", "CE Volume", "CE ΔIV",
               "CE IV", "CE Chg %", "CE LTP"]
    cols_pe = [c.replace("CE", "PE") for c in reversed(cols_ce)]
    view = tab.copy()
    view["Strike"] = [f"★ {k:,.0f}" if a else f"{k:,.0f}" for k, a in zip(view["Strike"], view["atm"])]
    view = view[cols_ce + ["Strike"] + (["Bucket"] if "Bucket" in view else []) + cols_pe]

    def _row_style(r):
        atm = str(r["Strike"]).startswith("★")
        return ["background-color: rgba(255,200,0,0.13)" if atm else "" for _ in r]

    sty = view.style.apply(_row_style, axis=1)
    for side, key in (("CE", "ce_oi"), ("PE", "pe_oi")):
        k = w.get(key)
        if k is not None:
            mask = tab["Strike"] == k
            sty = sty.apply(lambda c, m=mask: ["font-weight: 700; color: #f5b041" if x else ""
                                                for x in m], subset=[f"{side} OI"], axis=0)
    for c in ("CE ΔOI", "PE ΔOI", "CE ΔOI since first", "PE ΔOI since first", "CE ΔIV",
              "PE ΔIV", "CE Chg %", "PE Chg %"):
        sty = sty.map(lambda v: ("color: #2bb673" if isinstance(v, (int, float)) and v > 0
                                 else "color: #ef6c57" if isinstance(v, (int, float)) and v < 0
                                 else ""), subset=[c])
    fmt = {}
    for side in ("CE", "PE"):
        fmt.update({f"{side} ΔOI": "{:+,.0f}", f"{side} OI": "{:,.0f}",
                    f"{side} ΔOI since first": "{:+,.0f}", f"{side} Volume": "{:,.0f}",
                    f"{side} ΔIV": "{:+.2f}", f"{side} IV": "{:.2f}",
                    f"{side} Chg %": "{:+.1f}", f"{side} LTP": "{:,.2f}"})
    sty = sty.format(fmt, na_rep="—")
    cc = st.column_config
    cfg = {"Strike": cc.TextColumn("Strike", help=TIP["Strike"]),
           "Bucket": cc.TextColumn("Bucket", help=TIP_BUCKET["Bucket"])}
    for side in ("CE", "PE"):
        nm = "Call" if side == "CE" else "Put"
        for c, tip in (("read", "read"), ("ΔOI", "ΔOI"), ("OI", "OI"),
                       ("ΔOI since first", "ΔOI since first"), ("Volume", "Volume"),
                       ("IV", "IV"), ("ΔIV", "ΔIV"), ("LTP", "LTP"), ("Chg %", "Chg %")):
            cfg[f"{side} {c}"] = cc.Column(f"{side} {c}", help=f"{nm}s — " + TIP[tip])
    st.dataframe(sty, column_config=cfg, hide_index=True, width="stretch",
                 height=38 + 35 * len(view))
    st.caption(f"Read: **{'IV read' if mode == 'iv' else 'premium read'}**. Bold amber OI = "
               f"largest open interest in these {len(tab)} strikes on that side (the 'wall' — walls "
               "follow price in Tradebot's tests; context, not a level to trade).")


TIP_BUCKET = {
    "Bucket": "Strikes grouped by distance from the money on the ladder above: Best = ATM "
              "(At The Money) and 3 strikes either side, Better = the next 2 either side, "
              "Good = the outer 3 either side. Example on Nifty with ATM 25,000 and a 100-point "
              "gap: Best 24,700-25,300, Better 24,500-24,600 and 25,400-25,500, Good the rest.",
    "Strikes": "Lowest–highest strike in the bucket (how many strikes).",
    "Call OI": "Call open interest summed over the bucket's strikes, contracts.",
    "Put OI": "Put open interest summed over the bucket's strikes, contracts.",
    "PCR": "PCR (Put-Call Ratio) = put OI ÷ call OI in this bucket now. Example: 1.40 = 40% "
           "more puts than calls open here.",
    "PCR yday": "The same ratio at yesterday's close (OI − today's change), same strikes. On a "
                "big-move day these strikes sat somewhere else relative to the index yesterday: "
                "5 Nov 2026, Nifty +2.3%, today's Best strikes (24,200-24,800) were far above "
                "the market at the 4 Nov close, few puts open there — PCR 0.03 then, 0.85 now.",
    "Call ΔOI": "Calls opened (+) or closed (−) in this bucket today vs yesterday's close, "
                "contracts.",
    "Put ΔOI": "Puts opened (+) or closed (−) in this bucket today, contracts.",
    "Call ΔOI since first": "Calls opened or closed since today's first logged reading.",
    "Put ΔOI since first": "Puts opened or closed since today's first logged reading.",
    "Index now": "The index level at the latest reading and where it sits against this "
                 "bucket. The buckets are fixed at the 09:15 open, the index moves: '◀ index "
                 "here' marks the bucket holding the strike nearest the index; the others show "
                 "how far the index must travel to reach their nearest strike.",
    "Call volume": "Call contracts traded today in this bucket.",
    "Put volume": "Put contracts traded today in this bucket.",
    "Calls − puts ₹ Cr": "Calls added minus puts added today, as ₹ crore of exposure "
                         "(contracts × lot × index level). Positive = call side added more.",
    "Today": "Which side added more contracts today (within 10% = balanced). Put side "
             "heavier is usually read as support because index writers dominate — but it is a "
             "MIRROR of the move, not a forecast: on 87 sessions the bucket PCR rose with the "
             "index in the same 15-30 minutes and said nothing about the next.",
}


DRILL_COLORS = {"bullish · new positions": "#1f9d55", "bullish · exits": "#8fd8a8",
                "bearish · new positions": "#d64545", "bearish · exits": "#f2a7a7",
                "quiet / unclear": "#3a3f47"}


def _drill_cat(state, lean) -> str:
    if not lean:
        return "quiet / unclear"
    new = state in ("Long build-up", "Short build-up")
    return f"{'bullish' if lean > 0 else 'bearish'} · {'new positions' if new else 'exits'}"


def _state_grid(st, d: pd.DataFrame, order: list, x_enc, n: int, y_w: int, height: int) -> None:
    """One CALLS or PUTS grid: strike rows x block columns, coloured by effect on the index,
    the state's word or code in the cell."""
    import altair as alt
    base = alt.Chart(d).encode(
        x=x_enc, y=alt.Y("strike:N", sort=order, title=None,
                         axis=alt.Axis(labelFontSize=12, labelFontWeight="bold",
                                       labelOverlap=False, minExtent=y_w, maxExtent=y_w)))
    if "sure" not in d:
        d["sure"], d["proof"] = True, ""
    rect = base.mark_rect(stroke="#0e1117", strokeWidth=1).encode(
        opacity=alt.condition("datum.sure", alt.value(1.0), alt.value(0.35)),
        color=alt.Color("effect:N", title=None,
                        scale=alt.Scale(domain=["helps the index UP", "pushes the index DOWN",
                                                "no clear effect"],
                                        range=["#1f9d55", "#d64545", "#3a3f47"]),
                        legend=None),
        tooltip=[alt.Tooltip("span:N", title="block"),
                 alt.Tooltip("strike:N"), alt.Tooltip("word:N", title="premium reading"),
                 alt.Tooltip("proof:N", title="who?"),
                 alt.Tooltip("d_oi:Q", title="OI change (contracts)", format="+,.0f"),
                 alt.Tooltip("d_px:Q", title="premium change ₹", format="+,.2f"),
                 alt.Tooltip("d_iv:Q", title="IV pressure (pts)", format="+,.2f"),
                 alt.Tooltip("vol:Q", title="volume", format=",.0f"),
                 alt.Tooltip("fresh:Q", title="fresh (OI change ÷ volume)", format="+.1%")])
    txt = base.mark_text(fontSize=12 if n <= 14 else 11, fontWeight="bold",
                         color="#ffffff").encode(text="cell:N")
    _show_chart(st, (rect + txt).properties(height=height), width="stretch")


def add_proof(d: pd.DataFrame, df: pd.DataFrame, mins: int, expiry_day: bool, by: str,
              anchor=None) -> pd.DataFrame:
    """Grid cells with sure / proof (see evidence). The IV reading is its own judge: not faded."""
    d = d.copy()
    if by != "premium" or d.empty:
        return d.assign(sure=True, proof="")
    ev = evidence(df, d, mins, expiry_day, anchor)
    d["sure"] = [e["state"] is not None and e["state"] == x for e, x in zip(ev, d["state"])]
    d["proof"] = ["IV agrees, holds when re-cut (inference)" if ok else
                  f"can't tell: {e['why'] or 'reading differs'}" for ok, e in zip(d["sure"], ev)]
    return d


def _backward_grids(st, df: pd.DataFrame, ks: list, mins: int, by: str, center,
                    order: list, pick: str, y_w: int, klab=None, expiry_day: bool = False) -> None:
    """The same CALLS / PUTS grids with the blocks COUNTED BACK from the latest reading:
    the newest column is always a full block ending now ('the last 15 minutes'), the
    earliest one is whatever is left after 09:15 (plus the overnight change). Labelled by
    END time. The user wants both pictures to judge, after the close, which reads better."""
    import altair as alt
    if df.empty:
        return
    box, op = _lazy(st, "🔁 Same grids counted BACK from the latest reading", "if_lazy_back")
    if not op:                                               # shut = not built (user, 29 Dec 2026: page load)
        return
    anchor = df["t"].max()
    stb = strike_states(df, ks, mins, by, anchor)
    if stb.empty:
        return
    span = "1 hr" if mins == 60 else f"{mins} min"
    stb = add_proof(stb, df, mins, bool(expiry_day), by, anchor)
    stb["word"] = stb["state"].map(PLAIN_STATE).fillna("")
    klab = klab or (lambda k: f"{k:,.0f}" + (" ★" if k == center else ""))  # noqa: E731
    stb["strike"] = [klab(k) for k in stb["K"]]
    stb["effect"] = np.where(stb["lean"] > 0, "helps the index UP",
                             np.where(stb["lean"] < 0, "pushes the index DOWN",
                                      "no clear effect"))
    b = pd.to_datetime(stb["block"])
    end = (b + pd.Timedelta(minutes=mins)).where(b + pd.Timedelta(minutes=mins) <= anchor,
                                                 anchor)
    stb["blk"] = end.dt.strftime("%H:%M")
    first_b = b.min()
    start_txt = b.dt.strftime("%H:%M").where(b >= b.dt.normalize() + pd.Timedelta(
        hours=SESSION_OPEN.hour, minutes=SESSION_OPEN.minute), "09:15")
    stb["span"] = (start_txt + "–" + end.dt.strftime("%H:%M")).where(
        b != first_b, start_txt + "–" + end.dt.strftime("%H:%M") + " · from yesterday's close")
    blocks = [x.strftime("%H:%M") for x in
              pd.date_range(end.min(), end.max(), freq=f"{mins}min")]
    if blocks and blocks[-1] != stb["blk"].max():
        blocks.append(stb["blk"].max())
    n = len(blocks)
    stb["cell"] = (stb["word"] if n <= 14 else
                   stb["word"].map(SHORT_WORD).fillna("") if n <= 80 else "")
    # collapsed by default (user, 13 Nov 2026): a second pair of grids doubles the page
    with box:
        st.markdown(f"**{span} blocks ending at {anchor:%H:%M}** (the right-most column is 'the last {span}')")
        st.caption(f"{pick}: each column is labelled by the time it ENDS; the forward grids "
                   "above are labelled by the start.")
        x_enc = alt.X("blk:O", title=None, sort=blocks, scale=alt.Scale(domain=blocks),
                      axis=alt.Axis(labelAngle=0, labelFontSize=9, labelOverlap=True))
        for side, title in (("CE", "CALLS (back from now)"), ("PE", "PUTS (back from now)")):
            st.markdown(f"**{title}**")
            _state_grid(st, stb[stb["side"] == side], order, x_enc, n, y_w, 40 * len(ks))
        st.caption(
            "Same cells, other clock: the blocks are cut back from the latest reading instead "
            "of forward from 09:15, so the newest column is always a whole block and the "
            "columns shift as readings arrive. At the close the two cuts land within a minute "
            "of each other and show the same picture (92-100% of cells on 11/13 Nov); MID-block "
            "they agree on only half the cells — so compare them during the session, or pull "
            "the ⏱ timer to a minute inside a block. Alerts, bars and lines use the 09:15 "
            "count only.")


def _alerts(st, code: str, stt_all: pd.DataFrame, mins: int, center, bmap: dict,
            latest: dict, al: pd.DataFrame | None = None,
            df: pd.DataFrame | None = None, rank: bool = True) -> pd.DataFrame:
    """⚡ Unusual blocks on the whole ladder, newest first; a toast for each new one while
    the session is live. Returns the flagged rows (K, side, block, ...). rank=False leaves
    the 📊 expander to the caller (the page draws it, and 🏆, above ⚡: user, 4 Dec 2026)."""
    if al is None:
        al = unusual_blocks(stt_all, mins)
    span = "1 hr" if mins == 60 else f"{mins} min"
    n_blk = stt_all["block"].nunique()
    if al.empty:
        if n_blk < 3:
            st.caption(f"⚡ Unusual-block alerts start from the third {span} block (the "
                       "first holds the overnight change; the second is the first yardstick).")
        else:
            note = (f"no {span} block is ≥ {ALERT_X:.0f}× the day's big blocks so far on any "
                    f"of the {len(bmap)} strikes, so nothing is flagged and no alert went out")
            if ranked_blocks(stt_all, mins, "oi").empty:
                st.caption(f"⚡ No unusual block yet today — {note}; no block of "
                           f"{TOP_MIN_ABS}+ contracts to list either.")
                return al
            # a dropdown, closed: a quiet day has nothing flagged (user, 10 Dec 2026). The
            # label stays fixed so Streamlit keeps it open across reruns once opened.
            def _quiet_section():
                box, op = _lazy(st, "⚡ No unusual block yet today — rank the day's blocks (top 5 / 10 / 20 / 50)",
                                f"if_lazy_quiet_{code}")
                if op:
                    with box:
                        _top_box(st, code, stt_all, mins, center, bmap, latest, df, note)
            _own_fragment(st, _quiet_section)
        return al
    # a flagged day: no separate ⚡ list — it repeated lines the 📊 ranking already shows
    # (user, 5 Dec 2026); the ranking marks them ⚡ and carries the rule
    if rank:
        _rank_expander(st, code, stt_all, mins, center, bmap, latest, al, df)
    # pop-ups come from the 🔔 strip (index_alerts: every alert kind, one record shared with
    # the Windows notifications) — a second toast here would double the ⚡ ones
    return al


def _rank_expander(st, code: str, stt_all: pd.DataFrame, mins: int, center, bmap: dict,
                   latest: dict, al: pd.DataFrame | None, df: pd.DataFrame | None,
                   top=None) -> bool:
    """📊 the ranking, on a FLAGGED day only (a quiet day shows it inside the ⚡ spot
    instead) and only when there is a 100+ contract block to rank. The flagged blocks are
    marked ⚡ in it: the page has no second ⚡ list (user, 5 Dec 2026). `top` = drawn first
    inside the box (the 🏆 cycle record, user 22 Dec 2026). True when the box was drawn — the
    caller then must not draw `top` again; False (quiet day) = the caller draws it alone."""
    if al is None:
        al = unusual_blocks(stt_all, mins)
    if al.empty or ranked_blocks(stt_all, mins, "oi").empty:
        return False
    flagged = {(float(k), s, pd.Timestamp(b)) for k, s, b in zip(al["K"], al["side"], al["block"])}
    # the count stands beside the box, not in its title: a title that changes is a new, shut box
    st.caption(f"⚡ {len(al)} unusual today")

    def _rank_section():
        box, op = _lazy(st, "📊 Rank every block today — top 5 / 10 / 20 / 50, whole day or hour by hour · 🏆 cycle record",
                        f"if_lazy_rank_{code}")
        if not op:                                           # shut = not built (user, 29 Dec 2026: page load)
            return
        with box:
                if top is not None:
                    top()
                _top_box(st, code, stt_all, mins, center, bmap, latest, df, flagged=flagged)
                st.caption(
                    f"⚡ = unusual: one strike-side's OI change ≥ {ALERT_X:.0f}× the day's big blocks so "
                    f"far (the {ALERT_Q:.0%} point of |OI change| over every strike, side and block "
                    f"before it) and ≥ {ALERT_MIN_SHARE:.0%} of that side's OI on the ladder; the same "
                    "rule sends the 🔔 alerts. A ⚡ block outside the top you picked is not shown: pick a "
                    "bigger top. Live OI is provisional: 'half taken back next block' marks a print "
                    "that reversed. Size is not direction — Tradebot's archive found an OI surge "
                    "precedes SMALLER moves.")
    _own_fragment(st, _rank_section)
    return True


def _running_block(st, stt_all: pd.DataFrame, latest: dict, mins: int):
    """The block still being filled (live session, as of the ⏱ view), else None."""
    now = _view_now(st)
    live = (str(latest.get("t", ""))[:10] == now.date().isoformat()
            and SESSION_OPEN <= now.time() <= dt.time(15, 31))
    last = stt_all["block"].max()
    return last if live and now < last + pd.Timedelta(minutes=mins) else None


def _pick(st, where, kind: str, key: str, label: str, opts: list, default, **kw):
    """A segmented control / selectbox whose remembered value may have left the options
    (another session, index or ranking): forget it rather than let Streamlit error."""
    if st.session_state.get(key, default) not in opts:
        st.session_state.pop(key, None)
    if kind == "seg":                  # `where` draws it (a column: no session_state)
        return where.segmented_control(label, opts, default=default, key=key, **kw)
    return where.selectbox(label, opts, index=opts.index(default), key=key, **kw)


def _top_box(st, code: str, stt_all: pd.DataFrame, mins: int, center, bmap: dict,
             latest: dict, df: pd.DataFrame | None, quiet_note: str | None = None,
             flagged: set | None = None) -> None:
    """The day's blocks ranked (user, 2 Dec 2026): top 5/10/20/50, by × or by contracts,
    for the whole day, hour by hour, or one hour; both sides, calls or puts (default both).
    Calls and puts in a block share one yardstick, so a side keeps its order. quiet_note = nothing was flagged today
    (the box stands in for the ⚡ list)."""
    span = "1 hr" if mins == 60 else f"{mins} min"
    expiry_day = str(latest.get("e", ""))[:10] == str(latest.get("t", ""))[:10]
    running = _running_block(st, stt_all, latest, mins)
    c1, c2, c3, c4 = st.columns([2, 3, 2, 2])
    n = _pick(st, c1, "seg", f"if_top_n_{code}", "Show top", list(TOP_N), TOP_SHOW) or TOP_SHOW
    by = _pick(st, c2, "seg", f"if_top_by_{code}", "Rank by", list(RANK_BY), "x",
               format_func=RANK_BY.get,
               help="× = the block's OI change against the 90% point of every block before it "
                    "today: the alert's measure, fair to a quiet afternoon. Contracts = the raw "
                    "OI change: favours the busy open and the expiry afternoon.") or "x"
    side = _pick(st, c3, "seg", f"if_top_side_{code}", "Side", list(RANK_SIDE), "both",
                 format_func=RANK_SIDE.get,
                 help="Calls or puts alone: the same ranking with the other side taken out "
                      "(one yardstick for both, so the order does not change). 1 = that "
                      "side's top.") or "both"
    allr = ranked_blocks(stt_all, mins, by)
    if side != "both":
        allr = allr[allr["side"] == side].reset_index(drop=True)
    hours = sorted(set(allr["hour"]), reverse=True)
    hsel = _pick(st, c4, "box", f"if_top_h_{code}", "Hours", ["day", "each"] + hours, "day",
                 format_func=lambda h: ("Whole day" if h == "day" else "Hour by hour"
                                        if h == "each" else hour_label(h)))
    sw = {"both": "", "CE": "call ", "PE": "put "}[side]
    what = (f"most unusual {span} {sw}blocks" if by == "x" else
            f"biggest {span} {sw}blocks by contracts")
    if allr.empty:                             # e.g. puts alone, early in the day
        st.markdown(f"**{'⚡ No unusual block yet today — ' if quiet_note else '📊 '}"
                    f"no {span} {sw}block of {TOP_MIN_ABS}+ contracts ranked yet today**")
        st.caption("Pick another side, or wait for a few more blocks.")
        return

    def show(rows: pd.DataFrame) -> None:
        # the top N are picked by rank, then listed newest first like every other list on the
        # page (user, 2 Dec 2026); #k keeps each one's rank
        rows = (rows.assign(rank=range(1, len(rows) + 1))
                .sort_values(["block", "rank"], ascending=[False, True]))
        lines = alert_lines(rows, center, running, expiry_day, mins, df, True, ranked=True)
        for ln, k, sd, b in zip(lines, rows["K"], rows["side"], rows["block"]):
            mark = "⚡ " if flagged and (float(k), sd, pd.Timestamp(b)) in flagged else ""
            tip_line(st, mark + ln + (f" · :gray[{bmap[k]}]" if k in bmap else ""))

    head = "⚡ No unusual block yet today — " if quiet_note else ""
    if hsel == "day":
        rows = allr.head(n)
        title = f"the {len(rows)} {what} so far"
    elif hsel == "each":
        title = f"the {what}, top {n} in each hour"
    else:
        rows = allr[allr["hour"] == hsel].head(n)
        title = f"the {len(rows)} {what} in {hour_label(hsel)}"
    st.markdown(f"**{head or '📊 '}{title if head else title[0].upper() + title[1:]}**"
                + (f" · :gray[none reaches {ALERT_X:.0f}×]" if quiet_note else ""))
    st.markdown(TIP_CSS, unsafe_allow_html=True)
    if hsel == "each":
        for h in hours:                        # newest hour first; headings, not expanders
            g = allr[allr["hour"] == h]        # (this box may sit inside one)
            st.markdown(f"**{hour_label(h)}** · :gray[top {min(n, len(g))} of {len(g)}"
                        + (" · hour still running" if running is not None
                           and session_hour(running) == h else "") + "]")
            show(g.head(n))
    else:
        show(rows)
        if len(allr if hsel == "day" else allr[allr["hour"] == hsel]) > len(rows):
            st.caption(f":gray[{len(allr if hsel == 'day' else allr[allr['hour'] == hsel]) - len(rows)}"
                       " more ranked below these — pick a bigger top.]")
    # the first block is never ranked: say what it held, so the open is not invisible
    first = stt_all[stt_all["block"] == stt_all["block"].min()].dropna(subset=["d_oi"])
    if side != "both":
        first = first[first["side"] == side]
    fb = first.iloc[int(np.argmax(first["d_oi"].abs().to_numpy()))] if not first.empty else None
    first_txt = ""
    if fb is not None and hsel in ("day", "each", 0) and abs(fb["d_oi"]) >= TOP_MIN_ABS:
        first_txt = (f" The first block ({block_span([fb['block']], mins).iloc[0]}) is never "
                     "ranked: it holds the change since yesterday's close, overnight included "
                     f"(its biggest: {fb['K']:,.0f} {'call' if fb['side'] == 'CE' else 'put'} "
                     f"{fb['d_oi']:+,.0f}).")
    rule = ("× ranks each block against the 90% point of every strike's |OI change| in every "
            "block BEFORE it today, so the same size counts for more in a quiet hour than in "
            "the opening rush; the day's second block has no yardstick yet and is not ranked "
            "by ×." if by == "x" else
            "Ranked by the raw OI change in contracts; the × after it is still the alert's "
            "measure. Busy hours — the open, an expiry afternoon — fill this list.")
    st.caption((f"Listed for a quiet day: {quiet_note}. " if quiet_note else "")
               + f"Newest first; the number before → is the rank, 1 = the top of the {'whole day' if hsel == 'day' else 'hour'}"
               " (ties go to the newer block)"
               + (f", among {RANK_SIDE[side]} only" if side != "both" else "") + ". "
               + f"{rule} Hours run from the open: 09:15–10:15 … 15:15–15:30 (15 "
               "min). A block after a hole in the log is left out; a running block is judged "
               f"on what it holds so far; blocks under {TOP_MIN_ABS} contracts are not listed."
               + first_txt + " " + WHO_NOTE)


WHO_NOTE = ("**Who traded is not in NSE's data.** Every contract has a buyer and a writer; "
            "the word after → is an inference, not a fact. Opened or closed comes from the OI; buyers or "
            "writers from the option's IV (dearer = buyers pushing, cheaper = writers). "
            "Hover it for how it was reached and how weak it is, and the other dotted words for "
            "their numbers. Never a forecast: "
            "over 103 sessions the index moved the old arrow's way 46-50% of the time after a "
            "flagged block.")


def _who(state: str, side: str) -> str:
    word = PLAIN_STATE.get(state) if state in STATE_NAME.values() else None
    return ((("call " if side == "CE" else "put ") + word.lower()) if word else
            ("call" if side == "CE" else "put") + " OI moved, side unclear")


def wrong_side_lines(code: str, ws: dict, expiry_day: bool) -> tuple:
    """(heading, bullet lines, footnote) for the page. Pure."""
    nm = DISPLAY.get(code, code)
    ev = ws.get("events")
    ch = ws.get("chain") or {}
    rule = (f"puts heavier at a strike ABOVE {nm} or calls heavier BELOW it, a strike the "
            f"index has not reached today, held {WS_HOLD}+ min (OI change since yesterday)")
    if ev is None or ev.empty:
        return f"↗ **Wrong-side strikes:** none today — {rule}.", [], ""
    hm = lambda t: pd.Timestamp(t).strftime("%H:%M")  # noqa: E731
    out = []
    for r in ev.sort_values("since").itertuples():
        side = "below" if r.where == "above" else "above"
        s = (f"**{r.K:,.0f}** {r.heavy} heavier since {hm(r.since)} — {nm} was "
             f"{r.u_since:,.0f}, {r.pts:,.0f} pts {side}")
        if r.net_now is not None:
            s += f" · calls − puts now {r.net_now:+,.0f}"
        if r.reached is not None and pd.notna(r.reached):
            s += f" · ✅ **reached {hm(r.reached)}**"
        elif r.on_now:
            s += f" · still on · {r.to_go:,.0f} pts to go"
        else:
            s += f" · lean faded after {hm(r.last_on)} · {r.to_go:,.0f} pts to go"
        out.append(s)
    note = []
    lean = max(("puts", ch.get("puts") or 0), ("calls", ch.get("calls") or 0), key=lambda x: x[1])
    if ch and lean[1] >= WS_CHAIN and (ev["heavy"] == lean[0]).any():
        note.append(f":orange[Whole ladder {lean[0]} heavier ({lean[1] * ch['n']:.0f} of "
                    f"{ch['n']} strikes): the day's trend, not one strike's message.]")
    if expiry_day:
        note.append(":gray[Expiry day of this contract: OI is mostly positions being closed — "
                    "read it even less.]")
    return f"↗ **Wrong-side strikes** — {rule}:", out, " ".join(note)


def _timer_upto(st) -> tuple:
    """(upto 'HH:MM' | None, now) from the page's ⏱ timer: the outlook boxes read their own logs,
    so they must be cut at the same minute as the rest of the page (21 Dec 2026: rewound to 12:10,
    the options outlook still showed the 15:30 close)."""
    try:
        v = st.session_state.get("if_view_now")
    except Exception:                                        # noqa: BLE001 - AppTest / no state
        v = None
    return (f"{v:%H:%M}" if v else None), (v or _now())


def _fut_outlook_box(st, code: str, latest: dict, fut_rows: list | None) -> None:
    """📊 the futures outlook by horizon (fut_outlook) — its own box, apart from the futures OI
    charts (user, 21 Dec 2026). Own fragment; never blocks the page."""
    if not fut_rows:
        return
    def _fut_ol_section():                                      # shut = not worked out (user, 29 Dec 2026: page load)
        box, op = _lazy(st, "📊 Index futures — outlook by horizon (what the futures show now)", f"if_lazy_fut_ol_{code}")
        if not op:
            return
        with box:
            try:
                from . import fut_outlook
                fut_outlook.render(st, code, fut_rows,      # fut_rows: already cut by the timer
                                   dt.date.fromisoformat(str(latest.get("t", ""))[:10]),
                                   now=_timer_upto(st)[1])
            except Exception as exc:                         # noqa: BLE001 - never block the page
                st.caption(f"Futures outlook not shown: {type(exc).__name__}: {exc}")
    _own_fragment(st, _fut_ol_section)


def _opt_outlook_box(st, code: str, latest: dict) -> None:
    """🧾 the options twin of the futures outlook (opt_outlook): who buys / writes by zone, per
    horizon. Its own fragment; never blocks the page."""
    def _opt_section():                                      # shut = not worked out (user, 29 Dec 2026: page load)
        box, op = _lazy(st, "🧾 Index options — outlook by horizon (who is buying / writing, by expiry)", f"if_lazy_opt_ol_{code}")
        if not op:
            return
        with box:
            try:
                from . import opt_outlook
                upto, now = _timer_upto(st)
                opt_outlook.render(st, code, dt.date.fromisoformat(str(latest.get("t", ""))[:10]),
                                   latest.get("t"), upto=upto, now=now)
            except Exception as exc:                         # noqa: BLE001 - never block the page
                st.caption(f"Options outlook not shown: {type(exc).__name__}: {exc}")
    _own_fragment(st, _opt_section)


def _ladder_box(st, code: str, latest: dict, fut_rows: list | None) -> None:
    """🪜 Next 15 minutes to 1–2 days (horizon_ladder): nine horizons, stance and the index since each call.
    Its own box and fragment; never blocks the page."""
    with st.expander("🪜 Next 15 minutes to 1–2 days — futures and options stance", expanded=True):
        def _ladder_section():
            try:
                from . import horizon_ladder
                horizon_ladder.render(st, code, dt.date.fromisoformat(str(latest.get("t", ""))[:10]), fut_rows,
                                      upto=_timer_upto(st)[0], above=lambda: _index_metric(st, code, latest))
            except Exception as exc:                         # noqa: BLE001 - never block the page
                st.caption(f"15 minutes to 1–2 days not shown: {type(exc).__name__}: {exc}")
        _own_fragment(st, _ladder_section)


def _rod_record() -> None:
    try:
        from . import opt_outlook, rod_call
        rod_call.catch_up_soon(_now(), opt_outlook.history().get("cal"))
    except Exception as exc:                                 # noqa: BLE001 - never block the page
        _log_error("rod", f"{type(exc).__name__}: {exc}")


def _rod_box(st, code: str, latest: dict) -> None:
    """🕙 the 10:00 rest-of-day call — paper forward test, rule fixed 22 Dec 2026 (rod_call).
    Fixed label: a label carrying the live P&L would be a new, closed box every minute."""
    def _rod_section():                                      # shut = not worked out (user, 29 Dec 2026: page load)
        box, op = _lazy(st, "🕙 10:00 rest-of-day call — paper forward test (Nifty, Bank Nifty)", f"if_lazy_rod_ol_{code}")
        if not op:
            _rod_record()                                    # its forward ledger is written shut or open
            return
        with box:
            try:
                from . import rod_call
                rod_call.render(st, code, dt.date.fromisoformat(str(latest.get("t", ""))[:10]),
                                upto=_timer_upto(st)[0])
            except Exception as exc:                         # noqa: BLE001 - never block the page
                st.caption(f"10:00 call not shown: {type(exc).__name__}: {exc}")
    _own_fragment(st, _rod_section)


def _wrong_side(st, code: str, df: pd.DataFrame, strikes: list, expiry_day: bool) -> None:
    ws = wrong_side(df, strikes)
    head, lines, note = wrong_side_lines(code, ws, expiry_day)
    if not lines:
        st.caption(head)
        return
    st.markdown(head + "\n" + "\n".join(f"- {s}" for s in lines) + (f"\n\n{note}" if note else ""))
    st.caption(
        "Tested before it was built (19 Nov 2026, 92 days of Tradebot's chain archive, four "
        "indices): strikes showing this were reached **less** often than ordinary strikes at "
        "the same distance and time of day (−2.1 pts, t −1.5). The raw rate looks double "
        "(Nifty 100-200 pts away: 17.9% vs 8.0%) only because the pattern turns up on days "
        "already moving toward the strike — writers cover as the index comes. A description "
        "of positioning, not a target. The scorecard below grades it live.")


def day_size_lines(code: str, rd: dict, cal: dict, adr: dict, expiry_day: bool,
                   writing: tuple | None = None, gap: float | None = None,
                   then: dict | None = None) -> tuple:
    """(lines, caption) for the day-size note. Pure."""
    nm = DISPLAY.get(code, code)
    out = [f"🌡 **Day size so far** — {nm} high-low since the open **{rd['rng']:,.0f} pts** "
           f"({rd['rng_pct']:.2f}%) by {rd['hm']} = **{rd['ratio']:.1f}× a normal day at "
           f"{rd['hm']}**: {or_word(rd['ratio'], rd['hm'])}."]
    if rd.get("q50") is not None and rd["hm"] < "15:25":
        out.append(f"Rest of the day from here: typically **{rd['q50']:,.0f} pts** high-low, "
                   f"1 day in 5 **{rd['q80']:,.0f}+ pts**. **Direction: not in this data** — "
                   "this says how far, not which way.")
    if writing is not None:
        c_, p_ = writing
        heavy = "calls" if c_ > p_ else "puts" if p_ > c_ else None
        follow = abs(rd["mv"]) >= OR_FOLLOW and (
            (heavy == "calls" and rd["mv"] < 0) or (heavy == "puts" and rd["mv"] > 0))
        out.append(f"Option OI added so far (strikes within 1.5%): calls {_lakh(c_)}, puts "
                   f"{_lakh(p_)}, with {nm} {rd['mv']:+.2f}% from the open"
                   + (" — writers selling on the side the index is already moving" if follow
                      else "")
                   + ". Tested on 94 days: it added nothing beyond the move so far.")
    if gap is not None:
        out.append(f"Gap at the open {gap:+.2f}% ({abs(gap) / rd['adr']:.1f} ADR) — the range "
                   "counts from the open, so the gap is not in it.")
    if then:
        out.append(f"At {then['hm']} it read **{then['ratio']:.1f}×** → typical "
                   f"{then['q50']:,.0f} pts, 1 in 5 {then['q80']:,.0f}+; the rest of the day "
                   f"then made **{then['act']:,.0f} pts**.")
    flags = []
    if rd.get("late"):
        flags.append(f"capture began {rd['first']:%H:%M} — a swing before that is missed, the "
                     "range may be understated")
    if expiry_day:
        flags.append("expiry day of this contract (the calibration mixes expiry and other days)")
    if not adr.get("n"):
        flags.append("DCM unreadable — ADR from the calibration's typical value")
    elif adr.get("last") and (rd["t"].date() - adr["last"]).days > 6:
        flags.append(f"DCM's latest session is {adr['last']:%d %b} — the ADR may be stale")
    if flags:
        out.append(":orange[" + " · ".join(flags) + "]")
    oos = (cal.get("oos") or {}).get("by_time") or {}
    k = min(oos, key=lambda s: abs(int(s[:2]) * 60 + int(s[3:]) -
                                   int(rd["hm"][:2]) * 60 - int(rd["hm"][3:]))) if oos else None
    o = oos.get(k) or {}
    cap = (f"How: the high-low since NSE's open from this page's ~1-min readings, against a "
           f"normal day at the same time (median over {cal.get('days', '?')} days of Tradebot's "
           f"1-min archive, {cal.get('first', '?')} to {cal.get('last', '?')}, four indices), in "
           f"units of the last {adr.get('n') or cal.get('adr_n', 5)} sessions' average daily "
           f"range (ADR {rd['adr']:.2f}% ≈ {rd['adr_pts']:,.0f} pts).")
    if o:
        cap += (f" Out of sample ({o['days']} later days, read near {k}): wider opens did make "
                f"wider rest-of-days (rank {o['ic_day']:+.2f}), but the typical line covered "
                f"{o['cover50']:.0%} of days and the 1-in-5 line {o['cover80']:.0%} (should be "
                "50% / 80%) — read both as floors.")
    return out, cap


def _rec_where(r: dict, today: dt.date) -> str:
    d = dt.date.fromisoformat(r["day"])
    when = "earlier today" if d == today else f"{d:%a %d %b}"
    return f"{when} {r['block']} · {r['K']:,.0f} {'call' if r.get('side', 'CE') == 'CE' else 'put'}"


def _record_lines(st, rec, stt_all, mins, center, df, day, expiry_day, running, what) -> None:
    """The 🏆 lines, newest record per side first; the ones broken since folded away."""
    lines, older = [], []
    rec = rec.sort_values("block", ascending=False)
    evs = (evidence(df, rec, mins, expiry_day, guess=True) if df is not None
           else [None] * len(rec))
    for (_, r), ev in zip(rec.iterrows(), evs):
        k = f"{r['K']:,.0f}" + (" ★" if r["K"] == center else "")
        b = dict(r["beat"], side=r["side"])
        ratio = r["a"] / b["a"] if b.get("a") else np.nan
        notes = []
        if r["block"] == stt_all["block"].max() and running is not None:
            notes.append("block still running — may shrink or be taken back")
        elif df is not None:
            tb = taken_back(df, r["K"], r["side"], r["t"], r["d_oi"])
            if back_note(tb):
                notes.append(_tip(back_note(tb), back_tip(tb, r["side"]), True))
        if expiry_day:
            notes.append(expiry_note(r["d_oi"]))
        ln = (f"▪ **{block_span([r['block']], mins).iloc[0]} · {k}** · "
              f"{event_text(r['side'], r['d_oi'], ev, True)} — biggest "
              f"{'call' if r['side'] == 'CE' else 'put'} block {what}"
              f" ({ratio:.1f}× the previous record {b['d_oi']:+,.0f}, {_rec_where(b, day)})"
              + _notes(notes))
        (older if r["side"] in {x[0] for x in lines} else lines).append((r["side"], ln))
    st.markdown(TIP_CSS, unsafe_allow_html=True)
    for _, ln in lines:
        tip_line(st, ln)
    if older:
        with st.expander(f"{len(older)} earlier record(s) today, since broken"):
            for _, ln in older:
                tip_line(st, ln)


def _stage_alerts(st, code, stt_all, mins, center, strikes, latest, df, sp, day, exp, span,
                  step) -> None:
    """🏆 for a WEEKLY contract: biggest for this stage of the week (see stage_prior)."""
    try:
        ctr = f"{dt.date.fromisoformat(exp):%d %b}"
    except ValueError:
        ctr = exp
    stage = stage_name(sp["left"])
    wk = ", ".join(format(d, "%a %d %b") + ("†" if d in sp.get("later", []) else "")
                   for d in sp["weeks"])
    star = (" † = that week's session at this stage is not in the log, so its next session "
            "stands in: busier, so harder to beat." if sp.get("later") else "")
    skip = "; ".join(f"{dt.date.fromisoformat(E):%d %b} expiry: {why}"
                     for E, why in sp["skipped"])
    rule = (f"Each block is set against the biggest {span} block, per side, on the session "
            f"that stood at the same stage ({stage}) in each of the last {STAGE_WEEKS} weeks "
            "logged in full, and against today's earlier blocks. A weekly cycle is too short "
            "for 'since the last expiry': activity grows every day toward expiry, so that "
            "rule fired on 88-100% of Nifty's second and third sessions. Each earlier week is "
            f"measured on its own {len(strikes)} strikes near its own price; partly logged "
            "sessions are left out (they would make records easy). Size is not direction.")
    if len(sp["weeks"]) < STAGE_MIN:
        st.caption(f"🏆 **Biggest for this stage of the week — {ctr} contract, {stage}**: "
                   f"needs {STAGE_MIN} earlier weeks at the same stage in full; the log has "
                   f"{len(sp['weeks'])}" + (f" ({wk})" if wk else "")
                   + (f" — {skip}" if skip else "") + ". " + rule + star)
        return
    rec = cycle_records(stt_all, sp["max"], mins)
    now = _view_now(st)
    running = (stt_all["block"].max() if day == now.date()
               and now < stt_all["block"].max() + pd.Timedelta(minutes=mins) else None)
    for side in ("CE", "PE"):
        if side in sp["max"]:
            sp["max"][side]["side"] = side
    expiry_day = exp == day.isoformat()
    with st.container(border=True):
        st.markdown(f"**🏆 Biggest for this stage of the week — {ctr} contract, {stage} · "
                    f"against {len(sp['weeks'])} earlier weeks ({wk})** · {len(strikes)} "
                    f"strikes, {span} blocks · "
                    + (f"{len(rec)} record{'s' if len(rec) > 1 else ''} today" if len(rec)
                       else "no record today yet"))
        if rec.empty:
            parts = []
            for side, nm in (("CE", "calls"), ("PE", "puts")):
                r = sp["max"].get(side)
                if r:
                    parts.append(f"{nm} **{r['d_oi']:+,.0f}** ({_rec_where(r, day)})")
            st.markdown(f"Nothing today beats the biggest block of the earlier weeks at this "
                        f"stage yet — " + " · ".join(parts) + ".")
        _record_lines(st, rec, stt_all, mins, center, df, day, expiry_day, running,
                      f"for {stage} in {len(sp['weeks']) + 1} weeks")
        st.caption(rule + star + (f" Left out: {skip}." if skip else "") + " " + WHO_NOTE)


def _cycle_alerts(st, code: str, stt_all: pd.DataFrame, mins: int, center, strikes: list,
                  latest: dict, df: pd.DataFrame | None = None) -> None:
    """🏆 Biggest since the last expiry: today's blocks that beat every block on these
    strikes since the cycle opened (earlier sessions + today's earlier blocks), per side."""
    try:
        day = dt.date.fromisoformat(str(latest.get("t", ""))[:10])
    except ValueError:
        return
    exp = str(latest.get("e", ""))[:10]
    if not exp or stt_all.empty:
        return
    span = "1 hr" if mins == 60 else f"{mins} min"
    ks_ = sorted(strikes)
    step = float(pd.Series(np.diff(ks_)).mode().iloc[0]) if len(ks_) > 1 else 0.0
    sp = stage_prior(code, day, exp, step, mins)
    if sp is not None:
        return _stage_alerts(st, code, stt_all, mins, center, strikes, latest, df, sp, day,
                             exp, span, step)
    cp = cycle_prior(code, day, exp, step, mins)
    pe = cp["prev_exp"]
    # WORDING (user, 20 Nov 2026): 'since the 17 Nov expiry' read as the contract itself
    # while the screen shows the 23 Nov one. Name the CONTRACT ON SCREEN and the cycle's
    # first session; the previous expiry is only why the count starts there.
    try:
        ctr = f"{dt.date.fromisoformat(exp):%d %b}"
    except ValueError:
        ctr = exp
    # only what is LOGGED can be claimed: with the cycle's first day missing the count starts
    # on the first logged one (1 Dec 2026: 'since Wed 25 Nov', which the laptop never saw)
    start = min(cp["logged"]) if cp["logged"] else day
    late = [d for d in cp["missing"] if d < start]
    why = (f"the first {'logged ' if late else ''}session after the {pe:%d %b} expiry" if pe else
           "the log's first day — the cycle began earlier")
    since = f"since {start:%a %d %b}"
    if not cp["logged"]:
        first_day = pe and not cp["missing"]
        st.caption(f"🏆 **Biggest of the cycle — {ctr} contract**: "
                   + ("today is the first session after the "
                      f"{pe:%d %b} expiry: the contract traded before, but as the next one "
                      "out, quieter and read only every ~3 minutes, so those days are not "
                      "compared" if first_day else "no earlier session of this cycle is in the log")
                   + "; the day alert above is the whole story today. From the next session "
                   "on, a block bigger than every earlier block of the cycle is flagged here.")
        return
    rec = cycle_records(stt_all, cp["max"], mins)
    now = _view_now(st)
    running = (stt_all["block"].max() if day == now.date()
               and now < stt_all["block"].max() + pd.Timedelta(minutes=mins) else None)
    for side in ("CE", "PE"):
        if side in cp["max"]:
            cp["max"][side]["side"] = side
    expiry_day = exp == day.isoformat()
    n_s = len(cp["logged"]) + 1
    days_ = [f"{d:%a %d}" for d in cp["logged"]] + ["today"]
    sess = ", ".join(days_) if len(days_) <= 5 else f"{days_[0]} … today"
    with st.container(border=True):
        st.markdown(f"**🏆 Biggest of the cycle — {ctr} contract, {since}"
                    + (" (log start)" if not pe else "")
                    + (f" ({', '.join(format(d, '%d %b') for d in late)} not logged)" if late
                       else "")
                    + f" · {n_s} sessions ({sess})** · {len(strikes)} strikes, {span} blocks "
                    f"({len(rec)})"
                    + (" · :orange[expiry day — the cycle's last session]" if expiry_day else ""))
        if rec.empty:
            parts = []
            for side, nm in (("CE", "calls"), ("PE", "puts")):
                r = cp["max"].get(side)
                if r:
                    parts.append(f"{nm} **{r['d_oi']:+,.0f}** ({_rec_where(r, day)})")
            st.markdown("Nothing today beats the cycle's biggest block yet — "
                        + " · ".join(parts) + ".")
        _record_lines(st, rec, stt_all, mins, center, df, day, expiry_day, running, since)
        miss = (f" Not in the log: {', '.join(format(d, '%a %d %b') for d in cp['missing'])} — "
                "a bigger block on a missing day would not be known." if cp["missing"] else "")
        st.caption(
            f"A block is flagged when one strike-side's OI change is bigger than every {span} "
            f"block on the same side and these {len(strikes)} strikes {since} ({why}) "
            f"of the {ctr} contract: the earlier sessions "
            f"({', '.join(format(d, '%a %d') for d in cp['logged'])}) and today's earlier "
            "blocks. The cycle = the sessions since the index's previous expiry, when this "
            "became the live contract to watch. Calls and puts keep separate records; each record is "
            "judged only on what came before it. Same rules as the day alert: each session's "
            "first block (the overnight change) and a block after a hole in the log are left "
            f"out. Each earlier session is measured on ITS OWN {len(strikes)} strikes around its "
            "first reading (near the money that day), today on today's; the expiry on screen. "
            "OI activity grows toward expiry, so records cluster in the last sessions, and big "
            "CLOSING blocks there are often rollover, not a view. Size is not direction."
            + (" **Records come easily on expiry day**: 26 five-minute records in 7 expiry "
               "index-days against 31 in 45 others (to 1 Dec 2026)." if expiry_day else "")
            + " " + WHO_NOTE + miss)


def _fut_strip(st, code: str, fut_rows: list, mins: int, x_enc, blocks: list, n: int,
               y_w: int, first_b, running_b, day: dt.date) -> None:
    """INDEX FUTURES — who did what, block by block: one row per listed expiry on the same
    time axis as the option grids. Live futures OI is NSE's running estimate — see caption."""
    import altair as alt
    if not fut_rows:
        st.caption("**INDEX FUTURES** — no futures readings logged for this session (the "
                   "futures log started 9 Nov 2026).")
        return
    fb = fut_blocks(fut_rows, mins, day)
    if fb.empty:
        return
    fb["blk"] = pd.to_datetime(fb["block"]).dt.strftime("%H:%M")
    fb = fb[fb["blk"].isin(blocks)].copy()
    if fb.empty:
        return
    fb["span"] = block_span(fb["block"], mins,
                            first_b if not fb["hole"].iloc[0] else None, running_b).values
    fb.loc[fb["hole"], "span"] += " · after a hole: seen from " + \
        pd.to_datetime(fb.loc[fb["hole"], "t_in"]).dt.strftime("%H:%M")
    fb["effect"] = np.where(fb["lean"] > 0, "helps the index UP",
                            np.where(fb["lean"] < 0, "pushes the index DOWN", "no clear effect"))
    fb["cell"] = fb["state"] if n <= 14 else fb["state"].map(FUT_STATE_SHORT) if n <= 80 else ""

    def _lbl(e):
        d = dt.date.fromisoformat(e)
        return f"{d:%d %b}" + (" (expires today)" if d == day else "")
    fb["row"] = [_lbl(e) for e in fb["expiry"]]
    order = [_lbl(e) for e in sorted(fb["expiry"].unique())]
    st.markdown("**INDEX FUTURES** — who did what, block by block (near month first)")
    base = alt.Chart(fb).encode(
        x=x_enc, y=alt.Y("row:N", sort=order, title=None,
                         axis=alt.Axis(labelFontSize=11, labelFontWeight="bold",
                                       minExtent=y_w, maxExtent=y_w)),
        tooltip=[alt.Tooltip("span:N", title="block"), alt.Tooltip("row:N", title="expiry"),
                 alt.Tooltip("state:N", title="state"), alt.Tooltip("effect:N", title="effect"),
                 alt.Tooltip("px:Q", title="futures", format=",.1f"),
                 alt.Tooltip("d_px_in:Q", title="price change", format="+,.1f"),
                 alt.Tooltip("d_oi_in:Q", title="OI change (live)", format="+,.0f"),
                 alt.Tooltip("oi:Q", title="OI at block end", format=",.0f"),
                 alt.Tooltip("vol:Q", title="volume in block", format=",.0f"),
                 alt.Tooltip("prem:Q", title="premium over index, bps", format="+,.0f"),
                 alt.Tooltip("d_prem:Q", title="premium change, bps", format="+,.0f")])
    rect = base.mark_rect(stroke="#0e1117", strokeWidth=1.5).encode(
        color=alt.Color("lean:Q", legend=None,
                        scale=alt.Scale(domain=[-1, 0, 1],
                                        range=["#d64545", "#3a3f4b", "#1f9d55"])))
    text = base.mark_text(fontSize=11 if n <= 14 else 10, fontWeight="bold",
                          color="white").encode(text="cell:N")
    _show_chart(st, (rect + text).properties(height=40 * len(order)), width="stretch")
    with _fold(st, "ℹ️ How to read the futures row — build-up / covering, '·', '?', roll"):
        st.caption(
        "Futures carry one position per contract — no buyers/writers split — so a block says "
        "**long build-up** (price up, OI up) · **short build-up** (price down, OI up) · "
        "**short covering** (price up, OI down) · **long unwinding** (price down, OI down); "
        f"'·' = OI moved under 0.1% / {FUT_BLOCK_MIN} contracts, '?' = price flat. Hover for price, OI, volume and the "
        "futures premium over the index (a premium that widens as price rises is paid-up "
        "long demand; it does not depend on the OI estimate). **Live futures OI is NSE's "
        "running estimate and is the weak link**, above all on the nearest contract — its "
        "record so far is printed under the chart below. Green / red is the block's PRICE "
        "direction; OI only decides build-up or covering. A block after a hole in the log is "
        "judged on the part that was seen. "
        "Read the futures row as a hint next to the option grids, not as a count. In the "
        f"{FUT_ROLL_SESSIONS} sessions before expiry day a block where the near month loses OI "
        "while the next month gains it is marked **roll** on both — positions moving, not a "
        "view. On expiry day only the expiring month is marked (**roll / settle**, 'set'); the "
        "next month keeps its own colours and can include positions moved into it.")


# ── futures OI through the day: the line, coloured by who did what ──────────────────────
FUT_PATH_COLORS = {"Long build-up": "#22b864", "Short covering": "#8fdcae",
                   "Short build-up": "#e04848", "Long unwinding": "#f29a8c",
                   "Roll": "#5b8def", "Roll / settle": "#5b8def", "Quiet": "#8a93a3", "Unclear": "#8a93a3",
                   "gap in the log": "#4a505a"}
FUT_PATH_LABELS = 3       # biggest moves labelled per contract, at least 2 blocks apart
FUT_THIN_OI = 2_000       # a contract under this many contracts is too thin to read
FUT_HOLE_KIND = "gap in the log"
FUT_MISS_SHARE = 0.5      # live missed by half the day's change or more: say so, right sign or not
FUT_OFF_VIEW = 0.5        # official close drawn to scale only within half the line's own range
_FUT_OFF: dict = {}       # (code, day) -> ({expiry: (oi_shares, chg_shares)}, fetched_at)
_FUT_TRACK: dict = {}     # (code, day) -> [(rank, live_day, official_day)] for finished days


def _kc(v) -> str:
    """+12k / −1.2L / +340 for contract counts on a label."""
    a = abs(v)
    s = (f"{v / 1e5:+.1f}L" if a >= 1e5 else f"{v / 1e3:+.0f}k" if a >= 1e3 else f"{v:+.0f}")
    return s.replace("-", "−")


def fut_path(fb: pd.DataFrame, expiry: str, mins: int) -> pd.DataFrame:
    """One futures contract's blocks as line segments. level = live OI change since
    yesterday's close at the block's last reading (the segments sum to it); each segment runs
    from the previous level to this one and carries this block's state. A hole in the log
    (see fut_blocks) is its OWN dashed segment, never labelled and never given a state: what
    happened in it is known only as a total. The block after it then starts where the log
    resumed; with one reading there is nothing to see and only the hole is drawn. Up to
    FUT_PATH_LABELS of the biggest signal blocks get a 'LB +12k' label, 2 blocks apart."""
    g = fb[fb["expiry"] == expiry].sort_values("block")
    if g.empty:
        return g.copy()
    step = pd.Timedelta(minutes=mins)
    origin = pd.Timestamp(g["block"].iloc[0]).normalize() + pd.Timedelta(
        hours=SESSION_OPEN.hour, minutes=SESSION_OPEN.minute) - step
    recs, level, at, px = [], 0.0, None, np.nan
    for r in g.to_dict("records"):
        b = pd.Timestamp(r["block"])
        d_all = float(r["d_oi"]) if pd.notna(r["d_oi"]) else 0.0
        if at is None:
            at = origin if r["hole"] else b - step
        seen = r["n_in"] > 1
        if r["hole"]:
            d_in = float(r["d_oi_in"]) if seen else 0.0
            end = b - step if seen else b
            recs.append(dict(r, t=end, t0=at, y0=level, level=level + d_all - d_in,
                             d_oi=d_all - d_in, d_px=np.nan, vol=np.nan, lean=0,
                             state="not seen (hole)", kind=FUT_HOLE_KIND, px0=px,
                             px=r["px"] - r["d_px_in"] if seen else r["px"],
                             oi=r["oi"] - d_in))
            level, at, px = level + d_all - d_in, end, recs[-1]["px"]
            if not seen:
                continue
            d_all = d_in
        recs.append(dict(r, t=b, t0=at, y0=level, level=level + d_all, d_oi=d_all,
                         d_px=r["d_px_in"], kind=r["state"], px0=px))
        level, at, px = level + d_all, b, r["px"]
    p = pd.DataFrame(recs)
    p["lab"] = ""
    sig = p[p["kind"].isin(["Long build-up", "Short build-up", "Short covering",
                            "Long unwinding"])]
    if len(sig):
        top = sig["d_oi"].abs().max()
        picked = []
        for ix, r in sig.assign(a=sig["d_oi"].abs()).sort_values("a", ascending=False).iterrows():
            if len(picked) == FUT_PATH_LABELS or r["a"] < 0.25 * top:
                break
            if all(abs((r["t"] - q).total_seconds()) > 2 * mins * 60 for q in picked):
                picked.append(r["t"])
                p.at[ix, "lab"] = f"{FUT_STATE_SHORT[r['state']]} {_kc(r['d_oi'])}"
    p["up"] = p["d_oi"] >= 0
    return p


def fut_official(code: str, day: dt.date) -> dict:
    """{expiry iso: (open_interest, chg_in_oi)} for index futures from the evening bhavcopy,
    in SHARES; {} until it is ingested. A found day is kept; a miss is asked again after
    30 minutes (today's file lands in the evening)."""
    key = (code, day)
    hit = _FUT_OFF.get(key)
    if hit and (hit[0] or time.time() - hit[1] < 1800):
        return hit[0]
    out = {}
    try:
        from . import data
        with data._connect() as c:
            d = c.execute("""select expiry_date e, open_interest oi, chg_in_oi doi
                             from fno_bhavcopy where trade_date = ? and symbol = ?
                             and instrument = 'FUTIDX'""", [day, code]).df()
        for _, r in d.iterrows():
            if pd.notna(r["oi"]):
                out[pd.Timestamp(r["e"]).date().isoformat()] = (
                    float(r["oi"]), float(r["doi"]) if pd.notna(r["doi"]) else np.nan)
    except Exception:                                        # noqa: BLE001 - no DB = no marker
        out = {}
    _FUT_OFF[key] = (out, time.time())
    return out


def fut_lots(rows: list, off: dict) -> dict:
    """{expiry: lot} for the contracts whose evening file TIES to this log. Yesterday's close
    OI is known both ways — live OI − change (contracts) and official OI − change (shares) —
    and their ratio must be a whole number exactly (error 0 on every index-day, 9-27 Nov
    2026). That proves the lot AND that the file is this session's: a file from another day
    does not tie. Per contract, because NSE's lot revisions start with new expiries. A
    contract too small to prove (< 100) borrows the others' lot when they all agree."""
    base: dict = {}
    for r in fut_clean(rows):
        for e, v in r["F"].items():
            if e not in base and v[2] and v[3] is not None:
                base[e] = v[2] - v[3]
    lots, small = {}, []
    for e, b in base.items():
        if e not in off or pd.isna(off[e][1]):
            continue
        if b < 100:
            small.append(e)
            continue
        shares = off[e][0] - off[e][1]
        lot = int(round(shares / b))
        if lot >= 1 and abs(shares - lot * b) < 0.5:
            lots[e] = lot
    if small and len(set(lots.values())) == 1:
        lots.update({e: next(iter(lots.values())) for e in small})
    return lots


def fut_official_day(code: str, day: dt.date, rows: list) -> dict:
    """{expiry: (official OI, official day change)} in CONTRACTS; only contracts that tie."""
    off = fut_official(code, day) if rows else {}
    lots = fut_lots(rows, off) if off else {}
    return {e: (off[e][0] / k, off[e][1] / k) for e, k in lots.items()}


def official_ok(st, code: str) -> bool:
    """May the page show what was only known AFTER the session? Only with the ⏱ timer on
    'latest'. Any stamp — 15:25 and 15:30 included, where the readings already reach the
    end of the log — means 'as it stood then', and the evening file did not exist then."""
    try:
        ss = st.session_state
        return not ss.get("if_view_now") and ss.get(f"if_asof_{code}", "latest") == "latest"
    except Exception:                                        # noqa: BLE001 - AppTest / no state
        return True


def fut_verdict(live: float, of: float, oi: float) -> str:
    """How far the live day change was from the official one: 'wrong' (opposite sign),
    'missed' (right sign or none, but off by FUT_MISS_SHARE of the bigger of the two —
    20 Nov 2026: −2,878 live, −31,584 official) or 'near'. A miss under the block floor
    (0.1% of OI / 100 contracts) is noise whatever its sign."""
    floor = max(FUT_BLOCK_MIN, FUT_BLOCK_FLOOR * (oi or 0))
    miss = abs(of - live)
    if miss < floor or max(abs(of), abs(live)) < floor:
        return "near"
    if np.sign(of) * np.sign(live) < 0 and abs(of) >= floor:
        return "wrong"
    return "missed" if miss >= FUT_MISS_SHARE * max(abs(of), abs(live)) else "near"


def fut_after_bell(row: dict, off: dict) -> tuple:
    """(row, status) for the Index futures table. NSE's after-bell print is NOT the official
    close by its clock: stamped 15:40 it still equalled the evening file on only 5 of 11
    Nifty and 2 of 11 Bank Nifty days (9-27 Nov 2026). So:
      official   — every contract's OI and change come from the evening file
      part       — some do, the rest are NSE's print
      unchecked  — stamped after 15:35, no evening file that ties
      live       — a session reading"""
    F = row.get("F") or {}
    have = [e for e in F if e in off and F[e]]
    if have:
        F2 = {e: ([*list(v)[:2], off[e][0], off[e][1], *list(v)[4:]] if e in have else v)
              for e, v in F.items()}
        return dict(row, F=F2), ("official" if len(have) == len(F) else "part")
    late = str(row.get("t", ""))[11:16] >= CLOSE_FROM.strftime("%H:%M")
    return row, ("unchecked" if late else "live")


def _fut_day_pairs(code: str, day: dt.date) -> list:
    """[(rank, live_day, official_day)] in contracts, rank 0 = nearest expiry. Finished
    days only (cached); [] when either side is missing, the file does not tie, or the log
    stops before 15:20 (its last reading is not the day's live figure)."""
    key = (code, day)
    if key in _FUT_TRACK:
        return _FUT_TRACK[key]
    rows = fut_clean(fut_log(code, day), day)
    out = []
    if rows and rows[-1]["t"][11:16] >= RECONCILE_MIN_END.strftime("%H:%M"):
        off = fut_official_day(code, day, rows)
        fb = fut_blocks(rows, 15, day) if off else pd.DataFrame(columns=["expiry"])
        for rank, e in enumerate(sorted(fb["expiry"].unique())[:2]):
            if e in off:
                out.append((rank, float(fb.loc[fb["expiry"] == e, "d_oi"].sum()), off[e][1]))
    if out or (_now().date() - day).days > 5:        # a recent miss may be a late bhavcopy
        _FUT_TRACK[key] = out
    return out


def fut_track(code: str, before: dt.date, n: int = 20) -> dict:
    """How the live day change has ended against the official one, per rank, over the last
    `n` logged sessions before `before` (point-in-time: never the day on screen).
    {rank: {n, agree, gap_med, live_med}}; gap = official − live."""
    acc: dict = {}
    days = [d for d in logged_days(code) if d < before][:n]
    for d in days:
        for rank, lv, of in _fut_day_pairs(code, d):
            acc.setdefault(rank, []).append((lv, of))
    out = {}
    for rank, pr in acc.items():
        a = np.array(pr, dtype=float)
        out[rank] = dict(n=len(a), agree=int((np.sign(a[:, 0]) == np.sign(a[:, 1])).sum()),
                         gap_med=float(np.median(a[:, 1] - a[:, 0])),
                         live_med=float(np.median(np.abs(a[:, 0]))))
    return out


FUT_Y_W = 62              # both panels' y-axis width, so their clocks line up
FUT_AX_FONT = 12          # axis labels: 10 was hard to read on a laptop (user, 6 Dec 2026)
FUT_AX_COLOR = "#d7dbe2"
FUT_GRID = 0.2            # grid opacity: price levels readable across the panel
FUT_OI_H, FUT_OI_H_C = 210, 300   # OI panel height: line / candles
FUT_PX_H = 200            # price panel height (70 squashed a 1.5% day into a flat line)


def _fut_price_panel(g: pd.DataFrame, xs, x_axis, prev_px, tip, bounds=None):
    """The futures price under the OI line, on the same clock and y-axis width. Each block's
    piece wears the OI line's colour, so 'price up + OI up = long build-up' reads straight
    down the page. Scale fitted to the session's own range (the first block starts at its
    own price, so an opening gap does not flatten the day); yesterday's close as a dashed
    line only when it sits near that range; high / low / last printed on their points."""
    import altair as alt
    p = g[~((g["kind"] == FUT_HOLE_KIND) & g["px0"].isna())].reset_index(drop=True)
    if p.empty:                                          # one reading after a late start
        p = g.reset_index(drop=True)
    p["px0"] = p["px0"].fillna(p["px"] - p["d_px"].where(p["hole"])).fillna(p["px"])
    lo, hi = float(p["px"].min()), float(p["px"].max())
    rng = max(hi - lo, hi * 0.0005)                      # a flat day still gets some room
    d_lo, d_hi = lo - rng * 0.12, hi + rng * 0.22         # headroom for the tags
    show_prev = prev_px is not None and d_lo - rng * 0.5 <= prev_px <= d_hi + rng * 0.5
    if show_prev:
        d_lo, d_hi = min(d_lo, prev_px - rng * 0.05), max(d_hi, prev_px + rng * 0.05)
    # the price keeps the top share; the block's traded volume is a strip below (18 Dec)
    ysc = alt.Scale(domain=[d_lo, d_hi], nice=False, zero=False,
                    range=[{"expr": f"height * {DRV_PLOT_SHARE:g}"}, 0])
    y_ax = alt.Axis(format=",.0f", labelFontSize=FUT_AX_FONT, labelColor=FUT_AX_COLOR,
                    tickCount=6, minExtent=FUT_Y_W, maxExtent=FUT_Y_W, grid=True,
                    gridOpacity=FUT_GRID)
    x = alt.X("t:T", title=None, axis=x_axis, scale=xs)
    p["v_tot"] = pd.to_numeric(p["vol"], errors="coerce") if "vol" in p else np.nan
    i_hi, i_lo, i_last = p["px"].idxmax(), p["px"].idxmin(), p.index[-1]
    p["tag"] = ""
    p.loc[i_lo, "tag"] = f"low {p.loc[i_lo, 'px']:,.0f}"
    p.loc[i_hi, "tag"] = f"high {p.loc[i_hi, 'px']:,.0f}"
    if all(i_last - i > 2 for i in (i_hi, i_lo)):       # else the two tags overprint
        p.loc[i_last, "tag"] = f"{p.loc[i_last, 'px']:,.0f}"
    p["tag_up"] = p.index != i_lo
    halo = alt.Chart().mark_rule(strokeWidth=6, color="#0e1117", opacity=0.8).encode(
        x=alt.X("t0:T", title=None, axis=x_axis, scale=xs), x2="t:T",
        y=alt.Y("px0:Q", title=None, scale=ysc, axis=y_ax), y2="px:Q")
    seg = alt.Chart().mark_rule(strokeWidth=2.5, strokeCap="round").encode(
        x=alt.X("t0:T", title=None, axis=x_axis, scale=xs), x2="t:T",
        y=alt.Y("px0:Q", title=None, scale=ysc, axis=y_ax), y2="px:Q", tooltip=tip,
        color=alt.Color("kind:N", legend=None,
                        scale=alt.Scale(domain=list(FUT_PATH_COLORS),
                                        range=list(FUT_PATH_COLORS.values()))),
        strokeDash=alt.condition("datum.kind == 'gap in the log'", alt.value([4, 4]),
                                 alt.value([1, 0])))
    pts = (alt.Chart().transform_filter("datum.tag != ''")
           .mark_circle(size=45, color="#ffd54f", stroke="#0e1117", strokeWidth=1)
           .encode(x=x, y=alt.Y("px:Q", scale=ysc, axis=y_ax), tooltip=tip))
    t_up = (alt.Chart().transform_filter("datum.tag != '' && datum.tag_up")
            .mark_text(dy=-10, fontSize=11, fontWeight="bold", color="#ffd54f")
            .encode(x=x, y=alt.Y("px:Q", scale=ysc, axis=y_ax), text="tag:N"))
    t_dn = (alt.Chart().transform_filter("datum.tag != '' && !datum.tag_up")
            .mark_text(dy=12, fontSize=11, fontWeight="bold", color="#ffd54f")
            .encode(x=x, y=alt.Y("px:Q", scale=ysc, axis=y_ax), text="tag:N"))
    layers = [halo, seg, pts, t_up, t_dn]
    if show_prev:
        pv = pd.DataFrame([dict(t=p["t"].iloc[0], px=prev_px,
                                tag=f"prev close {prev_px:,.0f}")])
        layers.insert(0, alt.Chart(pv).mark_rule(color="#8a93a3", strokeDash=[3, 3])
                      .encode(y=alt.Y("px:Q", scale=ysc, axis=y_ax)))
        layers.insert(1, alt.Chart(pv).mark_text(align="left", dx=2, dy=-6, fontSize=10,
                                                 color="#8a93a3")
                      .encode(x=x, y=alt.Y("px:Q", scale=ysc, axis=y_ax), text="tag:N"))
    layers += _crosshair(xs, x_axis, "px", ysc, y_ax, ",.1f", tip=tip)
    dr = _day_rules(bounds, xs, x_axis)
    if dr is not None:
        layers.insert(0, dr)
    if p["v_tot"].notna().any():
        # under the line, each block's bar in its piece's colour (the OI state)
        inner = alt.layer(*layers)
        vcol = alt.Color("kind:N", legend=None,
                         scale=alt.Scale(domain=list(FUT_PATH_COLORS),
                                         range=list(FUT_PATH_COLORS.values())))
        return (alt.layer(_vol_layer("t0", "t", xs, x_axis, vcol, tip), inner, data=p)
                .resolve_scale(y="independent").properties(height=FUT_PX_H))
    return alt.layer(*layers, data=p).properties(height=FUT_PX_H)


# ── the same two panels as candles (user, 6 Dec 2026) ─────────────────────────────────────
FUT_STYLES = ("Candles", "Line")
FUT_CANDLE_W = 0.40       # half a candle's width, as a share of the block
FUT_PX_H_C = 330          # candles need more height than a line to show their wicks
# Wall view (user, 13 Dec 2026): both contracts side by side over the whole window (in the
# browser only since 16 Dec — see WALL_CSS)
FUT_WALL_LABEL = "Wall view: fill the screen, contracts side by side"


def _fut_wall_box(st, key: str):
    """Where the contract columns go: the Wall view box (see _wall_box)."""
    box, _ = _wall_box(st, key, label=FUT_WALL_LABEL)
    return box if hasattr(box, "columns") else st
# the index line inside the per-strike panels: a soft pale gold (user, 13 Dec 2026: the
# strong #ffd54f yellow shouted over the candles); still apart from the amber EOD jumps
IX_LINE_COLOR = "#e6d8a8"
FUT_UP, FUT_DN, FUT_FLAT = "#22b864", "#e04848", "#8a93a3"
FUT_DOJI = 0.004          # a body thinner than this share of the panel's range is drawn this thick


try:                                   # the lock Streamlit holds around Altair's global switches
    from streamlit.elements.vega_charts import _altair_globals_lock as _STABLE_LOCK
except Exception:                      # noqa: BLE001 - another Streamlit: our own lock
    _STABLE_LOCK = threading.Lock()


DRAW_LOG = DATA_DIR / "draw_times.log"    # how long each draw / section redraw took


def _log_draw(what: str, secs: float) -> None:
    """One line a draw in data/index_fno/draw_times.log (user, 16 Dec 2026: 'Wall view takes
    much time to open' — the browser's wait, measured where the test harness can't: it runs
    no partial fragments). Kept under ~200 KB; never raises."""
    if os.environ.get("PYTEST_CURRENT_TEST"):               # a test run is not the user's page
        return
    try:
        if DRAW_LOG.exists() and DRAW_LOG.stat().st_size > 200_000:
            DRAW_LOG.replace(DRAW_LOG.with_suffix(".log.1"))
        with open(DRAW_LOG, "a", encoding="utf-8") as fh:
            fh.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {what} {secs:.2f}s\n")
    except Exception:                                        # noqa: BLE001 - a log only
        pass


def _own_fragment(st, fn) -> None:
    """Run `fn` as its OWN fragment (user, 16 Dec 2026: 'why does Wall view take time'): the
    page is one fragment around the whole draw (~several seconds, every section), so a
    layout switch inside a section — Wall view, Chart type, Candles / Line, Window, Time
    block — redrew the WHOLE page. As a nested fragment its widgets rerun only `fn`, from
    the data of the last full draw (a new reading still redraws everything). A stand-in
    without st.fragment (tests) just calls it; an error inside stays inside."""
    def body():
        t0 = time.perf_counter()
        try:
            fn()
        except Exception as exc:                             # noqa: BLE001 - never lose the page
            st.caption(f"Section not shown: {type(exc).__name__}: {exc}")
        _log_draw(getattr(fn, "__name__", "section"), time.perf_counter() - t0)
    if hasattr(st, "fragment"):
        try:
            st.fragment(body)()
            return
        except Exception:                                    # noqa: BLE001 - no fragment here
            pass
    body()


def _lazy(st, label: str, key: str):
    """Keep `label` FIXED (no counts / times): Streamlit names the expander from it too, so
    a changing label is a new, closed box.

    (container, open) for a section held in a CLOSED dropdown that costs nothing until
    opened (user, 16 Dec 2026: 'sections I don't watch — make the page load faster, without
    losing them'). Streamlit's expander still RUNS everything inside it while closed; with
    on_change='rerun' it reports .open, so the caller computes and draws only when True.
    The open state is kept under `key` across readings and R. Falls back to (a plain
    container, True) where the expander has no state tracking (older Streamlit, test
    stand-ins, a nested spot): the section is then drawn exactly as before."""
    try:
        ex = st.expander(label, expanded=False, key=key, on_change="rerun")
        op = getattr(ex, "open", None)
        return ex, (True if op is None else bool(op))
    except Exception:                                        # noqa: BLE001 - never lose it
        return (st.container() if hasattr(st, "container") else contextlib.nullcontext()), True


def _fold(st, label: str):
    """A collapsed st.expander for a long how-to-read text (user, 15 Dec 2026: 'in expander
    drop down'); a plain container where an expander can't go (inside another expander, or a
    test stand-in without one)."""
    try:
        return st.expander(label, expanded=False)
    except Exception:                                        # noqa: BLE001 - nested / stub
        return st.container() if hasattr(st, "container") else contextlib.nullcontext()


def _content_tagged(data):
    """A DataFrame with one extra, unused column whose NAME carries a hash of the values.

    Why (15 Dec 2026, user: '-26 is not updating'): Streamlit 1.57's browser side swaps a
    dataset in only when its 'hash' differs — and that hash is the row/column counts, the
    byte size and the column NAMES, never the values. A one-row title '(−26.15)' →
    '(−31.40)' (same length) or an in-progress candle whose close moved kept the same hash,
    so the chart sat on the old numbers. The tag column changes the names whenever the
    values change; no mark reads it, so the spec text (and the hover) stays put."""
    import zlib
    if not isinstance(data, pd.DataFrame) or data.empty:
        return data
    try:
        h = pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes()
    except Exception:                                        # noqa: BLE001 - unhashable cells
        h = data.to_csv(index=False).encode("utf-8", "replace")
    tag = f"_v{zlib.crc32(h + '|'.join(map(str, data.columns)).encode()):08x}"
    return data.assign(**{tag: 0})


def stable_spec(chart, prefix: str = "ds") -> dict:
    """An Altair chart as a Vega-Lite dict whose datasets are named by POSITION (ds0, ds1 ...),
    not by a hash of their contents as st.altair_chart names them.

    Why (8 Dec 2026, user: 'cross bar is not working properly'): the browser rebuilds a chart
    from scratch whenever its spec TEXT changes, and only swaps the data in place when the
    text is the same (Streamlit 1.57 useVegaEmbed: createView on spec change, updateView on
    data change). With hash names every new reading — about once a minute live — changed the
    text, so every chart on the page was torn down and rebuilt: the crosshair and tooltip
    vanished under a still pointer and hover lagged while ~60 charts rebuilt. With position
    names the text holds between readings and the view (and the hover on it) survives.
    The rest mirrors Streamlit's own conversion (theme 'none' while converting)."""
    import altair as alt
    from streamlit import dataframe_util
    store: dict = {}
    seen: list = []

    def _tf(data, **_):
        b = dataframe_util.convert_anything_to_arrow_bytes(_content_tagged(data))
        for name, bb in seen:
            if bb == b:
                return {"name": name}
        name = f"{prefix}{len(seen)}"
        seen.append((name, b))
        store[name] = b
        return {"name": name}

    alt.data_transformers.register("eqbtst_stable", _tf)
    theme = alt.theme if hasattr(alt, "theme") else alt.themes
    with _STABLE_LOCK:
        ctx = theme.enable("none") if theme.active == "default" else contextlib.nullcontext()
        with ctx, alt.data_transformers.enable("eqbtst_stable"):
            # no JSON-schema validation here (user, 16 Dec 2026: Wall view slow): it was ~65%
            # of a chart's build (0.3 s a panel) and changes nothing in the output. The test
            # stand-ins still call the validating to_dict(), so a bad spec fails a test.
            spec = chart.to_dict(validate=False)
    spec["datasets"] = store
    return spec


# the session + expiry on screen, per script-run thread (each browser tab runs its own):
# _show_chart adds it to every chart key, so picking another date or expiry builds FRESH
# charts instead of the browser patching the old day's chart in place — a past date's price
# panel came up empty with the axes of the new day (user, 9 Dec 2026)
_CHART_SALT = threading.local()


def chart_salt(day=None, expiry=None) -> str:
    """Set (with day) or read the chart-key suffix for this run."""
    if day is not None:
        _CHART_SALT.v = f"{day}_{expiry or ''}"
    return getattr(_CHART_SALT, "v", "")


def _show_chart(st, chart, **kw):
    """st.altair_chart with a spec that stays the same text between readings (see
    stable_spec), so a new reading updates the chart's data in place instead of rebuilding
    it — the crosshair, tooltip and hover survive. A stand-in without vega_lite_chart (tests)
    gets the chart itself. no_legend=True drops every legend (see _drop_legends)."""
    no_legend = kw.pop("no_legend", False)
    if kw.get("key") and chart_salt():
        kw["key"] = f"{kw['key']}@{chart_salt()}"
    if not hasattr(st, "vega_lite_chart"):
        return st.altair_chart(chart, **kw)
    try:
        spec = stable_spec(chart)
    except Exception:                                        # noqa: BLE001 - never lose the chart
        return st.altair_chart(chart, **kw)
    if no_legend:
        _drop_legends(spec)
    return st.vega_lite_chart(spec, **kw)


def _show_panel(st, cache: dict, shape, make, sub: pd.DataFrame, title: str,
                no_legend: bool = False, extra: tuple = (), **kw):
    """One strike panel of a grid, its spec made from a TEMPLATE: the first panel of each
    shape is converted by Altair (make() -> chart), the rest copy that spec and swap only
    their own data and title.

    Why (user, 16 Dec 2026: 'Wall view takes much time to open'): every panel ran
    alt.layer / .properties / .configure_* + to_dict, and Altair deep-copies the whole
    layered chart (~10 layers, ~10-row tooltips) at each of those steps — ~80% of the strike
    grid's time, the same work 17 times over. shape = whatever makes two panels' charts
    differ apart from data and title. extra = the panel's OTHER own data frames (the ★ / ◀
    title row): found in the template by content and swapped too; not found = that shape is
    built in full every time. A stand-in without vega_lite_chart (tests) gets the Altair
    chart itself."""
    if not hasattr(st, "vega_lite_chart"):
        return _show_chart(st, make(), no_legend=no_legend, **kw)
    try:
        from streamlit import dataframe_util

        def arrow(d):
            return dataframe_util.convert_anything_to_arrow_bytes(_content_tagged(d))
        if cache.get(shape) is None:
            spec = stable_spec(make())
            if no_legend:
                _drop_legends(spec)
            names = [spec["data"]["name"]]
            for d in extra:
                b = arrow(d)
                names.append(next((n for n, v in spec["datasets"].items()
                                   if v == b and n not in names), None))
            cache[shape] = (spec, names) if None not in names else None
            new = spec
        else:
            spec, names = cache[shape]
            new = dict(spec)
            new["datasets"] = {**spec["datasets"],
                               **{n: arrow(d) for n, d in zip(names, (sub, *extra))}}
            new["title"] = {**spec["title"], "text": title}
    except Exception:                                        # noqa: BLE001 - never lose the chart
        return _show_chart(st, make(), no_legend=no_legend, **kw)
    if kw.get("key") and chart_salt():
        kw["key"] = f"{kw['key']}@{chart_salt()}"
    return st.vega_lite_chart(new, **kw)


def _layer_frames(chart) -> tuple:
    """The data frames a (layered) Altair chart carries itself, in order, each once — the
    ★ / ◀ title layers' row, for _show_panel to swap. () for None."""
    out: list = []

    def walk(c):
        d = getattr(c, "data", None)
        if isinstance(d, pd.DataFrame) and not any(d is o for o in out):
            out.append(d)
        for sub_ in (getattr(c, "layer", None) or []):
            walk(sub_)
    if chart is not None:
        walk(chart)
    return tuple(out)


def _drop_legends(spec) -> None:
    """Set legend: null on every colour / fill / stroke / shape / size / opacity / dash
    encoding in a Vega-Lite dict, in place. An encoding's own legend (alt.Legend(orient=
    'bottom')) wins over config.legend.disable, so the config switch alone left the legend on
    (Wall view, 13 Dec 2026)."""
    chans = {"color", "fill", "stroke", "shape", "size", "opacity", "fillOpacity",
             "strokeOpacity", "strokeDash", "strokeWidth"}
    if isinstance(spec, dict):
        for k, v in spec.items():
            if k == "datasets":
                continue
            if k == "encoding" and isinstance(v, dict):
                for c, e in v.items():
                    if not (c in chans and isinstance(e, dict)):
                        continue
                    if "field" in e:
                        e["legend"] = None
                    if isinstance(e.get("condition"), dict) and "field" in e["condition"]:
                        e["condition"]["legend"] = None
            else:
                _drop_legends(v)
    elif isinstance(spec, list):
        for v in spec:
            _drop_legends(v)


def hover_sel():
    """The crosshair's selection: the block under the pointer, keyed on its time as a number
    (hk), so two charts sharing it (the index panel + the strike grid) mark the same block."""
    import altair as alt
    return alt.selection_point(on="pointermove", fields=["hk"], empty=False,
                               clear="pointerout")


def _crosshair(xs, x_axis, y_field: str, ysc, y_ax, fmt: str = ",.0f", data=None,
               tip=None, when: str | None = None, by: str | None = None, sel=None,
               keep: str | None = None) -> list:
    """Crosshair layers: dashed vertical + horizontal rules through the block under the
    pointer, its time and value read out in the panel's top-right corner (never beside the
    pointer: see the label below). The selection is on the block's time, so
    in a facet every panel follows the same block.

    HOVER BANDS, not `nearest` (8 Dec 2026, user: 'not able to hover on the latest candles').
    nearest=True by x only fed Vega a voronoi of points that all sit on ONE line (y = 0);
    d3-delaunay jitters collinear points by ~1e-8 and re-triangulates, and that left the
    RIGHT END of each panel with no cell at all: on the real 8 Dec page the crosshair and
    tooltip were dead from 13:00 in the 2-session view and from 15:00 on Today, while earlier
    blocks worked. Now every block owns a transparent full-height band from the midpoint to
    the previous block to the midpoint to the next (window over t, per `by` = the facet
    field), laid ON TOP of everything: the pointer anywhere in the panel is in exactly one
    band — no geometry library, no dead zone, and the band carries the block's full tooltip
    (the candles' own tooltips sit under it, as they did under the voronoi).
    The selection is keyed on hk = the block time as a NUMBER, so the rules' match never
    depends on Date objects being the same object. The rules and label are drawn BEFORE the
    band: under the pointer they would otherwise steal it (pointerout → flicker)."""
    import altair as alt
    C0 = (lambda: alt.Chart(data)) if data is not None else alt.Chart  # noqa: E731
    # keep = a filter: rows that are not blocks (a joined view's night links, now zero-width
    # at the day boundary) would split the last block's band and steal its hover
    C = (lambda: C0().transform_filter(keep)) if keep else C0  # noqa: E731
    # sel given = shared with another chart's crosshair
    sel = sel if sel is not None else hover_sel()
    x = alt.X("t:T", title=None, axis=x_axis, scale=xs)
    y = alt.Y(f"{y_field}:Q", title=None, scale=ysc, axis=y_ax)
    hk = "time(datum.t)"
    band = (C().transform_calculate(hk=hk)
            .transform_window(prev="lag(hk)", next="lead(hk)", sort=[{"field": "hk"}],
                              groupby=[by] if by else alt.Undefined)
            .transform_calculate(
                hx0=("isValid(datum.prev) ? (datum.prev + datum.hk) / 2 : "
                     "(isValid(datum.next) ? datum.hk - (datum.next - datum.hk) / 2 "
                     ": datum.hk - 150000)"),
                hx1=("isValid(datum.next) ? (datum.next + datum.hk) / 2 : "
                     "(isValid(datum.prev) ? datum.hk + (datum.hk - datum.prev) / 2 "
                     ": datum.hk + 150000)"))
            .mark_rect(fill="transparent", strokeWidth=0, clip=True)
            .encode(x=alt.X("hx0:T", title=None, axis=x_axis, scale=xs), x2="hx1:T",
                    tooltip=tip if tip else alt.Undefined)
            .add_params(sel))
    rule_style = dict(color="#cfd5df", strokeDash=[3, 3], strokeWidth=1, opacity=0.9)
    v = (C().transform_calculate(hk=hk).transform_filter(sel)
         .mark_rule(**rule_style).encode(x=x))
    h = (C().transform_calculate(hk=hk).transform_filter(sel)
         .mark_rule(**rule_style).encode(y=y))
    lbl = (C().transform_calculate(hk=hk).transform_filter(sel)
           .transform_calculate(xl=(f"datum['{when}']" if when else
                                    "timeFormat(toDate(datum.t), '%H:%M')")
                                   + f" + '  ' + format(datum['{y_field}'], '{fmt}')")
           # a fixed read-out in the panel's TOP-RIGHT corner, inside the plot. Beside the
           # pointer (as before) it ran past the right edge on the last blocks; Vega then
           # resized the panel to fit it, the panel moved under the pointer, the hover
           # cleared, the label went, the panel snapped back — a loop that made the right
           # end of every panel un-hoverable (8 Dec 2026: from 13:00 on the 2-session view,
           # where the label is longer, and from 15:00 on Today).
           .mark_text(align="right", baseline="top", dx=-4, dy=3, fontSize=12,
                      fontWeight="bold", color="#ffffff")
           .encode(x=alt.value("width"), y=alt.value(0), text="xl:N"))
    return [v, h, lbl, band]


def fut_candles(g: pd.DataFrame, mins: int, running_b=None) -> pd.DataFrame:
    """Candle fields on fut_path's rows. One candle per block, centred on the block's own
    vertex of the OI line (its start time, as chart sites label a candle by its open).
      PRICE: open = the previous block's last reading, so the body is exactly the block's price
      move and its colour agrees with the OI state above it (green body under long build /
      short covering, red under short build / long unwinding). The day's first block and a
      block after a hole open at their own first reading — yesterday's close stays a dashed
      line, so the opening gap shows as a gap. The first block's STATE still counts from
      yesterday's close (as the line's does), so its colour can disagree with its body.
      WICKS = the highest / lowest ~1 minute READING (FUT_EVERY) in the block, not the exchange's tick
      high / low: a spike between two readings is not seen, so wicks run short, never long.
      OI: open = the previous level, close = this one; wicks from the readings likewise.
    A hole piece gets no candle (cand False; drawn as a dashed link). The running block is
    'forming' (drawn faint: its close is not its close yet)."""
    c = g.copy().reset_index(drop=True)
    for k in ("px_hi", "px_lo", "px_first", "oi_hi", "oi_lo"):
        if k not in c:
            c[k] = np.nan
    cand = (c["kind"] != FUT_HOLE_KIND).to_numpy()
    op = c["px0"].where(c["px0"].notna(), c["px_first"]).fillna(c["px"])
    c["c_open"] = op
    c["c_hi"] = np.fmax(np.fmax(c["px_hi"], op), c["px"])
    c["c_lo"] = np.fmin(np.fmin(c["px_lo"], op), c["px"])
    c["o_hi"] = np.fmax(np.fmax(c["level"] + c["oi_hi"] - c["oi"], c["y0"]), c["level"])
    c["o_lo"] = np.fmin(np.fmin(c["level"] + c["oi_lo"] - c["oi"], c["y0"]), c["level"])
    for k in ("c_open", "c_hi", "c_lo", "o_hi", "o_lo"):
        c.loc[~cand, k] = np.nan
    rng = float(np.nanmax(c["c_hi"]) - np.nanmin(c["c_lo"])) if cand.any() else 0.0
    eps = max(rng, float(c["px"].max() or 1) * 0.0005) * FUT_DOJI / 2
    lo_b, hi_b = np.fmin(op, c["px"]), np.fmax(op, c["px"])
    thin = (hi_b - lo_b) < 2 * eps
    mid = (lo_b + hi_b) / 2
    c["b_lo"] = np.where(thin, mid - eps, lo_b)
    c["b_hi"] = np.where(thin, mid + eps, hi_b)
    c["pc"] = np.where(c["px"] > op, FUT_UP, np.where(c["px"] < op, FUT_DN, FUT_FLAT))
    c["dir"] = np.where(c["px"] > op, "up", np.where(c["px"] < op, "down", "flat"))
    half = pd.Timedelta(minutes=mins) * FUT_CANDLE_W
    c["xa"], c["xb"] = c["t"] - half, c["t"] + half
    try:
        c["forming"] = (pd.to_datetime(c["block"]) == pd.Timestamp(running_b)).to_numpy() \
            if running_b is not None else False
    except Exception:                                        # noqa: BLE001 - odd marker = none
        c["forming"] = False
    c["cand"] = cand
    return c


def _candle_tip(tip: list) -> list:
    """The price candle's tooltip. The compact futures tip (it has t_px) goes as it is — no
    O·H·L·C line (user, 14 Dec 2026: read at a glance; the candle itself shows them); an
    older tip gets the price candle's rows."""
    import altair as alt

    def fld(t):
        try:
            return t.to_dict().get("field", "")
        except Exception:                                    # noqa: BLE001
            return ""
    if any(fld(t) == "t_px" for t in tip):
        return [t for t in tip if fld(t) != "t_ohlc"]
    return tip + [alt.Tooltip("c_open:Q", title="open (price)", format=",.1f"),
                  alt.Tooltip("c_hi:Q", title="high (highest reading)", format=",.1f"),
                  alt.Tooltip("c_lo:Q", title="low (lowest reading)", format=",.1f"),
                  alt.Tooltip("dir:N", title="candle"),
                  alt.Tooltip("n_in:Q", title="readings in the block", format=",.0f")]


def fut_pohlc_text(c: pd.DataFrame) -> list:
    """The price candle's open · high · low · close (+ readings) on one line."""
    def f1(v):
        return "—" if v is None or pd.isna(v) else f"{float(v):,.1f}"
    out = []
    for r in c.to_dict("records"):
        n = r.get("n_in")
        out.append(" · ".join(f1(r.get(k)) for k in ("c_open", "c_hi", "c_lo", "px"))
                   + ("" if n is None or pd.isna(n) else
                      f"  ({int(n)} reading{'s' if int(n) != 1 else ''})"))
    return out


def _fut_oi_candles(c: pd.DataFrame, xs, x_axis, ysc, y_ax, tip) -> list:
    """The OI panel's candle layers: a hole as a dashed link, then each block's wick and body
    in its state colour — FILLED when OI was added (build-up), HOLLOW when it was closed
    (covering / unwinding), so the two greens and two reds also differ by shape."""
    import altair as alt
    col = alt.Color("kind:N", legend=None, scale=alt.Scale(
        domain=list(FUT_PATH_COLORS), range=list(FUT_PATH_COLORS.values())))
    op = alt.condition("datum.forming", alt.value(0.45), alt.value(1.0))
    xt = alt.X("t:T", title=None, axis=x_axis, scale=xs)
    hole = (alt.Chart().transform_filter(f"datum.kind == '{FUT_HOLE_KIND}'")
            .mark_rule(strokeWidth=2, strokeDash=[4, 4], color="#6b7280")
            .encode(x=alt.X("t0:T", title=None, axis=x_axis, scale=xs), x2="t:T",
                    y=alt.Y("y0:Q", title=None, scale=ysc, axis=y_ax), y2="level:Q",
                    tooltip=tip))
    wick = (alt.Chart().transform_filter("datum.cand").mark_rule(strokeWidth=1.5)
            .encode(x=xt, y=alt.Y("o_lo:Q", title=None, scale=ysc, axis=y_ax), y2="o_hi:Q",
                    color=col, opacity=op, tooltip=tip))
    y_b = alt.Y("y0:Q", title=None, scale=ysc, axis=y_ax)
    xa = alt.X("xa:T", title=None, axis=x_axis, scale=xs)
    full = (alt.Chart().transform_filter("datum.cand && datum.up")
            .mark_bar(strokeWidth=1).encode(x=xa, x2="xb:T", y=y_b, y2="level:Q", color=col,
                                            stroke=col, opacity=op, tooltip=tip))
    hollow = (alt.Chart().transform_filter("datum.cand && !datum.up")
              .mark_bar(fill="#0e1117", strokeWidth=1.6)
              .encode(x=xa, x2="xb:T", y=y_b, y2="level:Q", stroke=col, opacity=op,
                      tooltip=tip))
    return [hole, wick, full, hollow]


def _fut_candle_panel(c: pd.DataFrame, xs, x_axis, prev_px, tip, bounds=None):
    """The futures price as candles on the OI panel's clock: green = the block closed above
    its open, red = below, grey = unchanged; wicks = the block's highest / lowest reading.
    Tags on the session's highest and lowest reading and the last close; yesterday's close
    dashed when it sits near the range; a hole as a dashed grey link."""
    import altair as alt
    k = c[c["cand"]].reset_index(drop=True)
    if k.empty:
        return None
    k["v_tot"] = pd.to_numeric(k["vol"], errors="coerce") if "vol" in k else np.nan
    lo, hi = float(k["c_lo"].min()), float(k["c_hi"].max())
    rng = max(hi - lo, hi * 0.0005)
    d_lo, d_hi = lo - rng * 0.14, hi + rng * 0.22
    show_prev = prev_px is not None and d_lo - rng * 0.5 <= prev_px <= d_hi + rng * 0.5
    if show_prev:
        d_lo, d_hi = min(d_lo, prev_px - rng * 0.05), max(d_hi, prev_px + rng * 0.05)
    # the price keeps the top share; the block's traded volume is a strip below (18 Dec)
    ysc = alt.Scale(domain=[d_lo, d_hi], nice=False, zero=False,
                    range=[{"expr": f"height * {DRV_PLOT_SHARE:g}"}, 0])
    y_ax = alt.Axis(format=",.0f", labelFontSize=FUT_AX_FONT, labelColor=FUT_AX_COLOR,
                    tickCount=6, minExtent=FUT_Y_W, maxExtent=FUT_Y_W, grid=True,
                    gridOpacity=FUT_GRID)
    xt = alt.X("t:T", title=None, axis=x_axis, scale=xs)
    col = alt.Color("pc:N", scale=None, legend=None)
    op = alt.condition("datum.forming", alt.value(0.45), alt.value(1.0))
    tipc = _candle_tip(tip)
    wick = alt.Chart(k).mark_rule(strokeWidth=1.5).encode(
        x=xt, y=alt.Y("c_lo:Q", title=None, scale=ysc, axis=y_ax), y2="c_hi:Q", color=col,
        opacity=op, tooltip=tipc)
    body = alt.Chart(k).mark_bar().encode(
        x=alt.X("xa:T", title=None, axis=x_axis, scale=xs), x2="xb:T",
        y=alt.Y("b_lo:Q", title=None, scale=ysc, axis=y_ax), y2="b_hi:Q", color=col,
        opacity=op, tooltip=tipc)
    layers = [wick, body]
    h = c[(c["kind"] == FUT_HOLE_KIND) & c["px0"].notna()]
    if len(h):
        layers.insert(0, alt.Chart(h).mark_rule(strokeWidth=1.5, strokeDash=[4, 4],
                                                color="#6b7280")
                      .encode(x=alt.X("t0:T", title=None, axis=x_axis, scale=xs), x2="t:T",
                              y=alt.Y("px0:Q", title=None, scale=ysc, axis=y_ax), y2="px:Q"))
    i_hi, i_lo, i_last = k["c_hi"].idxmax(), k["c_lo"].idxmin(), k.index[-1]
    tags = [dict(t=k.at[i_hi, "t"], y=k.at[i_hi, "c_hi"], tag=f"high {k.at[i_hi, 'c_hi']:,.0f}",
                 dy=-9),
            dict(t=k.at[i_lo, "t"], y=k.at[i_lo, "c_lo"], tag=f"low {k.at[i_lo, 'c_lo']:,.0f}",
                 dy=11)]
    if all(i_last - i > 2 for i in (i_hi, i_lo)):            # else the tags overprint
        tags.append(dict(t=k.at[i_last, "t"] + (k.at[i_last, "xb"] - k.at[i_last, "t"]) * 1.4,
                         y=k.at[i_last, "px"], tag=f"{k.at[i_last, 'px']:,.0f}", dy=0))
    tg = pd.DataFrame(tags)
    for dy, sub in tg.groupby("dy"):
        layers.append(alt.Chart(sub).mark_text(dy=dy, fontSize=12, fontWeight="bold",
                                               color="#ffd54f",
                                               align="left" if dy == 0 else "center")
                      .encode(x=xt, y=alt.Y("y:Q", scale=ysc, axis=y_ax), text="tag:N"))
    if show_prev:
        pv = pd.DataFrame([dict(t=k["t"].iloc[0], px=prev_px, tag=f"prev close {prev_px:,.0f}")])
        layers.insert(0, alt.Chart(pv).mark_rule(color="#8a93a3", strokeDash=[3, 3])
                      .encode(y=alt.Y("px:Q", scale=ysc, axis=y_ax)))
        layers.insert(1, alt.Chart(pv).mark_text(align="left", dx=2, dy=-6, fontSize=10,
                                                 color="#8a93a3")
                      .encode(x=xt, y=alt.Y("px:Q", scale=ysc, axis=y_ax), text="tag:N"))
    layers += _crosshair(xs, x_axis, "px", ysc, y_ax, ",.1f", data=k, tip=tipc)
    dr = _day_rules(bounds, xs, x_axis)
    if dr is not None:
        layers.insert(0, dr)
    ch = alt.layer(*layers)
    if k["v_tot"].notna().any():
        # under the candles, coloured like them (green = the block closed up)
        ch = alt.layer(_vol_layer("xa", "xb", xs, x_axis, col, tipc, data=k),
                       ch).resolve_scale(y="independent")
    return ch.properties(height=FUT_PX_H_C)


def roll_share(near_chg, next_chg, floor: float) -> float | None:
    """The MOST of the next month's rise that could be positions moved over from the expiring
    one: what left / what came in, capped at 1. None unless both moves are real. An upper
    bound, not an estimate — OI cannot tell a moved position from a new one."""
    if near_chg is None or next_chg is None or pd.isna(near_chg) or pd.isna(next_chg):
        return None
    if -near_chg < floor or next_chg < floor:
        return None
    return float(min(1.0, -near_chg / next_chg))


def _fut_y_domain(g: pd.DataFrame) -> tuple:
    """The OI line's own scale: its range and zero, with headroom for the labels."""
    lo = float(np.nanmin([g["level"].min(), g["y0"].min(), 0.0,
                          g["o_lo"].min() if "o_lo" in g else np.nan]))
    hi = float(np.nanmax([g["level"].max(), g["y0"].max(), 0.0,
                          g["o_hi"].max() if "o_hi" in g else np.nan]))
    pad = max(hi - lo, 1.0) * 0.18
    return lo - pad, hi + pad


def fut_marker(of: float, dom: tuple) -> tuple:
    """(y, label, domain, on_scale) of the official-close marker. To scale when it sits near
    the line (the scale stretches a little); else pinned to the edge with an arrow — drawn to
    scale it took three quarters of the panel and flattened the day (19 Nov 2026)."""
    lo, hi = dom
    room = (hi - lo) * FUT_OFF_VIEW
    pad = (hi - lo) * 0.12
    if lo - room <= of <= hi + room:
        return of, f"official {_kc(of)}", (min(lo, of - pad), max(hi, of + pad)), True
    up = of > hi
    return ((hi - pad * 0.4) if up else (lo + pad * 0.4),
            f"{'▲' if up else '▼'} official {_kc(of)} (off this scale)", dom, False)


def _fut_chart(st, code: str, fut_rows: list, mins: int, running_b, day: dt.date,
               style: str = "Line") -> None:
    """INDEX FUTURES — OI through the day, one panel per contract (the two nearest): the
    live OI change since yesterday as a line, each block's piece coloured by long build-up /
    short build-up / short covering / long unwinding, the futures price under it, the
    official close (timer on 'latest' and an evening file that ties) as a marker, and how
    the live line has ended against the official one on earlier sessions."""
    import altair as alt
    fut_rows = fut_clean(fut_rows, day)
    if not fut_rows:
        return
    fb = fut_blocks(fut_rows, mins, day)
    if fb.empty:
        return
    exps = sorted(fb["expiry"].unique())[:2]
    last_t = pd.to_datetime(fb["t"]).max()
    whole = last_t.time() >= RECONCILE_MIN_END       # the log reaches the close: comparable
    may = official_ok(st, code)
    off = fut_official_day(code, day, fut_rows) if may else {}
    track = fut_track(code, day)
    lo = pd.Timestamp(dt.datetime.combine(day, dt.time(9, 15))) - pd.Timedelta(minutes=mins)
    end = max(hour_end(pd.to_datetime(fb["block"]).max()), lo + pd.Timedelta(hours=1))
    # room on the right for the last labels: a label spilling over the edge makes Vega shrink
    # THAT panel only, and the two clocks stop lining up (seen on a render, 30 Nov 2026)
    hi = end + (end - lo) * 0.09
    dom = [alt.DateTime(year=x.year, month=x.month, date=x.day, hours=x.hour,
                        minutes=x.minute) for x in (lo, hi)]
    x_axis = alt.Axis(format="%H:%M", labelFontSize=FUT_AX_FONT, labelAngle=0,
                      labelColor=FUT_AX_COLOR, grid=True, gridOpacity=FUT_GRID, tickSize=5,
                      labelPadding=4,
                      values=_clock_ticks([lo + pd.Timedelta(minutes=mins), end], mins, 8)
                      or alt.Undefined)
    xs = alt.Scale(domain=dom)
    rolling = len(exps) > 1 and in_roll(day, exps[0])
    unit = "candle" if style == "Candles" else "block"      # user, 11 Dec 2026
    try:
        since = close_label(code, day)
    except Exception:                                        # noqa: BLE001 - words only
        since = "yesterday's close"
    # both legs from the same source: the evening file only when it has both
    both = rolling and all(x in off for x in exps)
    leg = {x: off[x][1] if both else float(fb.loc[fb["expiry"] == x, "d_oi"].sum())
           for x in exps}
    holder = _fut_wall_box(st, f"fut_{code}_{style}_today")
    cols = holder.columns(len(exps))
    for i, (e, col) in enumerate(zip(exps, cols)):
        g = fut_path(fb, e, mins)
        if g.empty:
            continue
        ed = dt.date.fromisoformat(e)
        g["span"] = block_span(g["block"], mins,
                               g["block"].min() if not g["hole"].iloc[0] else None,
                               running_b).values
        seen_from = pd.to_datetime(g["t_in"]).dt.strftime("%H:%M")
        is_hole = g["kind"] == FUT_HOLE_KIND
        g.loc[g["hole"] & ~is_hole, "span"] += " · seen from " + seen_from
        g.loc[is_hole, "span"] = "hole in the log, up to " + seen_from
        g["effect"] = np.where(g["lean"] > 0, "price up", np.where(g["lean"] < 0, "price down",
                                                                   "—"))
        try:
            # no 'since …' here (user, 14 Dec 2026): the row's title already says 'today', and
            # the heading says 'since yesterday'; the close is named on the OI at end line
            g["t_day"] = fut_day_text(g).values
        except Exception:                                    # noqa: BLE001 - the line is extra
            g["t_day"] = "—"
        try:
            cyc = fut_cycle_shift(code, day, fut_rows, e)
        except Exception:                                    # noqa: BLE001 - the line is extra
            cyc = None
        g = fut_tip_cols(g, unit, since, cyc)
        g = _fut_mkt(g, code, e, {day.isoformat(): fut_rows}, mins, day,
                     cyc[3] if cyc else prev_session(code, day),
                     f"{cyc[1]}" if cyc else since)
        last = g.iloc[-1]
        oi_prev = last["oi"] - last["level"]
        pct = last["level"] / oi_prev * 100 if oi_prev else np.nan
        prev_px = next((v[1] for r in fut_rows for k, v in (r.get("F") or {}).items()
                        if k == e and v and len(v) > 1 and v[1]), None)
        px_pct = (last["px"] / prev_px - 1) * 100 if prev_px else np.nan
        floor = max(FUT_BLOCK_MIN, FUT_BLOCK_FLOOR * last["oi"])
        of_day = off[e][1] if e in off else None
        # the word rests on the OI change's sign: the official one when it is known; live only
        # on the next month, never on the nearest contract (its live sign is often wrong)
        src = of_day if of_day is not None else last["level"] if i else None
        if ed == day:
            src = None                   # closing a contract that ends today is not a view
        moved = (roll_share(leg[exps[0]], leg[e], floor) if rolling and i == 1 else None)
        word = (fut_word(px_pct, src) if pd.notna(px_pct) and src is not None
                and abs(src) >= floor and abs(px_pct) >= FUT_PX_FLOOR * 100 else None)
        thin = last["oi"] < FUT_THIN_OI or (g["state"].isin(["Quiet", "Unclear"]).mean() >= 0.9)
        with col:
            head = (f"**{ed:%d %b} futures**" + (" · :orange[expires today]" if ed == day else "")
                    + (f" · **official OI {of_day:+,.0f}** (live {last['level']:+,.0f})"
                       if of_day is not None else
                       f" · live OI {last['level']:+,.0f} since yesterday"
                       + (f" ({pct:+.1f}%)" if pd.notna(pct) else ""))
                    + (f" · price {px_pct:+.2f}%" if pd.notna(px_pct) else "")
                    + (f" · {'official' if of_day is not None else 'live'} reads **{word}**"
                       if word else "")
                    + (" :orange[(part may be rolled in)]" if word and moved else "")
                    + (" · :orange[closing / settling — no build or covering read]"
                       if ed == day else
                       " · :orange[build or covering not known until the evening file]"
                       if of_day is None and i == 0 else ""))
            st.markdown(head)
            candles = style == "Candles"
            tip = fut_tip(unit, candles, DISPLAY.get(code, code), third_titles(g))
            x = alt.X("t:T", title=None, axis=x_axis, scale=xs)
            if candles:
                g = fut_candles(g, mins, running_b)
                g["t_ohlc"], g["t_pohlc"] = fut_ohlc_text(g), fut_pohlc_text(g)
            dom_y = _fut_y_domain(g)
            mark = fut_marker(of_day, dom_y) if of_day is not None and whole else None
            ysc = alt.Scale(domain=list(mark[2] if mark else dom_y), nice=False, zero=False)
            y_ax = alt.Axis(format="~s", labelFontSize=FUT_AX_FONT, labelColor=FUT_AX_COLOR,
                            tickCount=6, grid=True, gridOpacity=FUT_GRID, minExtent=FUT_Y_W,
                            maxExtent=FUT_Y_W)
            y = alt.Y("level:Q", title=None, scale=ysc, axis=y_ax)
            seg = alt.Chart().mark_rule(strokeWidth=3, strokeCap="round").encode(
                x=alt.X("t0:T", title=None, axis=x_axis, scale=xs), x2="t:T",
                y=alt.Y("y0:Q", title=None, scale=ysc, axis=y_ax), y2="level:Q", tooltip=tip,
                color=alt.Color("kind:N", title=None,
                                scale=alt.Scale(domain=list(FUT_PATH_COLORS),
                                                range=list(FUT_PATH_COLORS.values())),
                                legend=None),
                strokeDash=alt.condition("datum.kind == 'gap in the log'", alt.value([4, 4]),
                                         alt.value([1, 0])))
            dots = (alt.Chart().transform_filter("datum.lab != ''")
                    .mark_circle(size=70, color="#f2f4f7", stroke="#0e1117", strokeWidth=1.5)
                    .encode(x=x, y=y, tooltip=tip))
            lab_up = (alt.Chart().transform_filter("datum.lab != '' && datum.up")
                      .mark_text(dy=-15, fontSize=11, fontWeight="bold", color="#f2f4f7")
                      .encode(x=x, y=y, text="lab:N"))
            lab_dn = (alt.Chart().transform_filter("datum.lab != '' && !datum.up")
                      .mark_text(dy=17, fontSize=11, fontWeight="bold", color="#f2f4f7")
                      .encode(x=x, y=y, text="lab:N"))
            zero = alt.Chart().mark_rule(color="#555", strokeDash=[3, 3]).encode(
                y=alt.datum(0))
            layers = ([zero, *_fut_oi_candles(g, xs, x_axis, ysc, y_ax, tip), dots, lab_up,
                       lab_dn] if candles else [zero, seg, dots, lab_up, lab_dn])
            tip_h = tip                      # the O·H·L·C line is in tip (Candles)
            layers += _crosshair(xs, x_axis, "level", ysc, y_ax, "+,.0f", tip=tip_h)
            if mark:
                # where NSE's official count put the day: same x as the last block
                om = pd.DataFrame([dict(t=last["t"], level=mark[0], of=of_day, lab=mark[1])])
                layers += [alt.Chart(om).mark_point(shape="diamond", size=120, filled=not mark[3],
                                                    color="#ffd54f", strokeWidth=2)
                           .encode(x=x, y=y, tooltip=[alt.Tooltip("of:Q",
                                                                  title="official day change",
                                                                  format="+,.0f")]),
                           alt.Chart(om).mark_text(dx=-10, dy=18 if mark[3] else 0, align="right", fontSize=11,
                                                   fontWeight="bold", color="#ffd54f")
                           .encode(x=x, y=y, text="lab:N")]
            # keyed by style: a new key = a fresh chart in the browser (the Candles / Line
            # switch did not repaint the old one, 6 Dec 2026)
            ck = f"fut_{code}_{e}_{style}"
            _show_chart(st, alt.layer(*layers, data=g).properties(
                height=FUT_OI_H_C if candles else FUT_OI_H),
                            width="stretch", key=ck + "_oi")
            pxc = _fut_candle_panel(g, xs, x_axis, prev_px, tip) if candles else None
            pxc = pxc if pxc is not None else _fut_price_panel(g, xs, x_axis, prev_px, tip)
            _show_chart(st, pxc,
                        width="stretch", key=ck + "_px")
            notes = []
            if of_day is not None and not whole:
                notes.append(f"Official day change (evening file): **{of_day:+,.0f}**. The log "
                             f"stops at {last_t:%H:%M}, so the live line is not comparable.")
            elif of_day is not None:
                v = fut_verdict(last["level"], of_day, last["oi"])
                notes.append(
                    f"Official close (evening file): **{of_day:+,.0f}** vs live "
                    f"{last['level']:+,.0f}"
                    + (" — :red[opposite sign: the live line's story was wrong that day]."
                       if v == "wrong" else
                       f" — :orange[live missed by {abs(of_day - last['level']):,.0f}: its size "
                       "cannot be trusted that day]." if v == "missed" else "."))
            elif may and fut_official(code, day):
                notes.append("This contract's evening-file figure does not tie to the log's "
                             "own yesterday close, so it is not used.")
            elif may and whole and day < _now().date():
                notes.append("No official figure for this day in the evening file.")
            elif may and whole:
                notes.append("The official figure arrives with the evening file.")
            tr = track.get(i)
            if tr and tr["n"] >= 3:
                notes.append(
                    f"{'Nearest' if i == 0 else 'Next'} contract, the {tr['n']} logged "
                    f"sessions before this one: live ended on the official side "
                    f"{tr['agree']} of {tr['n']}; official minus live, median "
                    f"{tr['gap_med']:+,.0f} (typical live day change {tr['live_med']:,.0f}).")
            elif i == 0:
                notes.append("Too few earlier sessions to say how far live OI can be trusted.")
            if moved:
                notes.append(
                    f":orange[{dt.date.fromisoformat(exps[0]):%d %b} lost "
                    f"{-leg[exps[0]]:,.0f} while this contract gained {leg[e]:,.0f} "
                    f"({'evening file' if both else 'live, which tends to understate the loss'}"
                    f"): up to {moved * 100:.0f}% of the rise could be positions moved over. "
                    "OI cannot tell moved from new, so the colours here are not a clean view.]")
            if i == 0 and ed != day and rolling:
                notes.append(":orange[Roll week: positions are moving to the next month. The "
                             "nearest contract's live OI can be far off here.]")
            if ed == day:
                notes.append("Expires today: OI falls as positions close or settle — "
                             "that is the calendar, not a view.")
            if thin:
                notes.append("Thin contract — most blocks quiet; little to read.")
            if notes:
                st.caption(" ".join(notes))
    if style == "Candles":
        st.caption(
            f"**Candles: one per {mins} min block**, sitting on the block's start time. "
            "**Price** (lower panel): green = closed above its open, red = below, grey = "
            "unchanged. Open = the previous block's last reading, so the body is exactly the "
            "block's price move and agrees with the OI colour above it; the day's first block "
            "and a block after a hole open at their own first reading (the opening gap shows "
            "against yesterday's dashed close). **Wicks = the highest / lowest ~1 minute "
            "reading in the block, NOT the exchange's tick high / low** — a spike between two "
            "readings is missed, so a wick can only run short, never too long; 'high' / 'low' "
            "tags are the day's highest / lowest reading. **OI** (upper panel): each candle runs "
            "from the previous level to this one in the block's colour — **filled = OI added** "
            "(long / short build-up), **hollow = OI closed** (short covering / long "
            "unwinding); its wicks are the OI swings seen inside the block (built then "
            "closed, or the reverse, shows as a long wick with a small body). Unlike the price "
            "wicks, an OI wick CAN run too long: live futures OI is provisional and runs high "
            "against NSE's evening count, so a one-reading OI wick may be a print, not a "
            "position. A faint candle "
            "= the block still running. Dashed grey = a hole in the log: its total is known, "
            "its path is not, so no candle. Candle patterns here are drawn from snapshots and "
            "a ~1 minute sample — read structure (who added, who closed, where price "
            "rejected), not textbook pattern names; nothing on this panel was tested as a "
            "forecast.")
    st.caption(
        "The line = the contract's **live OI change since yesterday's close** at the end of "
        "each block; the panel under it = the futures price on the same clock, each block in the "
        "same colour, with the highest / lowest / last block-end price (not the day's "
        "high / low) and yesterday's close (dashed, when it is near that range). Each piece of the line is one block, coloured by price × "
        "OI in that block: **long build-up** (price ↑ OI ↑, dark "
        "green) · **short covering** (price ↑ OI ↓, light green) · **short build-up** (price ↓ "
        "OI ↑, dark red) · **long unwinding** (price ↓ OI ↓, light red) · **roll** (blue: near "
        "month out, next month in, the 5 sessions before expiry; on expiry day only the expiring "
        "month, as 'roll / settle') · grey = quiet or price flat · dashed = "
        "hole in the log. Labels = the three biggest blocks (LB/SB/SC/LU + contracts). A rising "
        "line is not bullish by itself: dark red rising = shorts being added. **Green / red is "
        "the PRICE direction of the block; OI only decides build-up or covering.** A hole in "
        "the log (or a late start) is its own dashed piece: its total is known, not who did it. "
        "A one-off reading that breaks OI − change = yesterday's close is dropped. **Trust**: live "
        "futures OI is NSE's running estimate; the note under each panel says how it has ended "
        "against the official count on the sessions BEFORE this one. Only the end of the day "
        "can be checked, so neither the level nor the shape of the line is proven. The diamond "
        "= the official count (▲▼ = outside this scale). It shows only with the timer on "
        "'latest': at any earlier minute nobody knew it. The price does not depend on OI.")


# ── the futures chart over several sessions (user, 8 Dec 2026) ────────────────────────────
FUT_WINDOWS = ("Today", "2 sessions", "3 sessions", "5 sessions", "This cycle")
FUT_WIN_N = {"2 sessions": 2, "3 sessions": 3, "5 sessions": 5}
FUT_EOD_KIND = "EOD (overnight)"
FUT_EOD_COLOR = "#ffb74d"
SYN0 = pd.Timestamp("2000-01-03 09:15")      # the joined axis' clock (see fut_window)
SESSION_MIN = 375                            # 09:15-15:30
_FUT_DAY_CACHE: dict = {}                    # (code, day) -> cleaned rows, past days only


def fut_win_mins(window: str, mins: int) -> int:
    """Block size for a window: more sessions, coarser blocks, so the panel stays ~60-150
    candles (5 min over 5 sessions = 375 candles: unreadable). Never finer than the page's."""
    want = {"Today": mins, "2 sessions": 15, "3 sessions": 15, "5 sessions": 30,
            "This cycle": 60}.get(window, mins)
    return max(mins, want)


BLK_AUTO = "auto"
# EVERY Time block starts at 5 min (user, 10 Dec 2026): the page's own block (grids, heatmap,
# ranked blocks, alerts box), the drill-down table, and each chart's 'auto' on Today — 'auto'
# copies the page's block. Fyers reads the nearest chain every 30 s, so a 5-min block holds
# ~10 readings (~5 when NSE stands in). Windows of 2+ sessions keep coarsening by themselves
# under 'auto' (window_mins), and sizes over WIN_MAX_BLOCKS per panel are never offered.
BLOCK_DEFAULT = 5
WIN_MAX_BLOCKS = 400          # blocks per panel a block size may give (5 min x 5 sessions = 375)


def blk_options(n_sessions: int) -> list:
    """The chart's own Time block choices: 'auto' + the sizes that keep a panel at most
    WIN_MAX_BLOCKS blocks (a 15-session cycle at 5 min = 1,125 candles x 17 strikes: the
    browser stalls and nothing reads)."""
    n = max(1, int(n_sessions))
    return [BLK_AUTO] + [m for m in BLOCKS if n * SESSION_MIN / m <= WIN_MAX_BLOCKS]


def blk_resolve(choice, auto: int) -> int:
    """The block size a choice means: 'auto' (or nothing) = `auto`."""
    return int(auto) if choice in (None, BLK_AUTO) else int(choice)


def running_at(last_t, running_b, mins: int, page_mins: int):
    """The block still filling on a chart's own block size: the page's running block holds
    only on the page's size; on another, it is the block the latest reading falls in. None
    when the session is not running (or no reading)."""
    if running_b is None or last_t is None:
        return None
    if int(mins) == int(page_mins):
        return running_b
    return block_start(pd.Series([pd.Timestamp(last_t)]), int(mins)).iloc[0]


def _blk_pick(st, where, key: str, auto: int, n_sessions: int) -> int:
    """A chart's own Time block, beside its Window switch, remembered per window (key); 'auto'
    = the size the window picks by itself (Today: the page's Time block)."""
    lab = lambda m: "1 hr" if m == 60 else f"{m} min"         # noqa: E731
    try:
        v = _pick(st, where, "seg", key, "Time block", blk_options(n_sessions), BLK_AUTO,
                  format_func=lambda x: f"auto · {lab(auto)}" if x == BLK_AUTO else lab(x),
                  help="auto = the size this window picks by itself (Today: the page's Time "
                       "block; more sessions → coarser). Pick one to override it for this "
                       "chart only — the grids above keep the page's. Blocks count from 09:15 "
                       "each session. Sizes that would draw over "
                       f"{WIN_MAX_BLOCKS} blocks per panel are not offered.")
    except Exception:                                        # noqa: BLE001 - stub / no widgets
        v = BLK_AUTO
    return blk_resolve(v, auto)


def _fut_day_rows(code: str, d: dt.date, today_rows: list | None, day: dt.date) -> list:
    """A session's cleaned futures log; the day on screen uses the page's own rows (they may
    be rewound by the ⏱ timer). Finished sessions are cached: their log no longer changes."""
    if d == day and today_rows is not None:
        return fut_clean(today_rows, d)
    if d < _now().date() and (code, d) in _FUT_DAY_CACHE:
        return _FUT_DAY_CACHE[(code, d)]
    rows = fut_clean(fut_log(code, d), d)
    if d < _now().date():
        _FUT_DAY_CACHE[(code, d)] = rows
    return rows


def _near_expiry(rows: list, d: dt.date) -> str | None:
    """The nearest contract still alive on that session, from its first reading."""
    for r in rows:
        ks = sorted(k for k in (r.get("F") or {}) if k >= d.isoformat())
        if ks:
            return ks[0]
    return None


def fut_sessions(code: str, day: dt.date, window: str, today_rows: list | None = None) -> list:
    """[(session, cleaned rows)] oldest first, ending on `day`, sessions with a futures log only.
    'This cycle' = the sessions on which today's nearest contract was ALREADY the nearest (the
    day after the previous month's expiry onward) — the futures cycle is MONTHLY, ~20
    sessions; the weekly expiries are Nifty's options, not its futures. A session not logged
    is simply missing: the overnight link then spans it, and says so."""
    days = sorted(d for d in logged_days(code) if d <= day)
    if day not in days:
        days.append(day)
    out = []
    for d in reversed(days):                                  # newest first, stop early
        rows = _fut_day_rows(code, d, today_rows, day)
        if not rows:
            continue
        out.append((d, rows))
        if window in FUT_WIN_N and len(out) >= FUT_WIN_N[window]:
            break
        if window == "This cycle":
            if not out or _near_expiry(rows, d) != _near_expiry(out[0][1], out[0][0]):
                out.pop()                                     # previous month's cycle
                break
        if window == "Today":
            break
    return list(reversed(out))


def syn_slot(mins: int) -> int:
    """Minutes one session takes on the joined axis: its whole blocks, nothing more (user, 12
    Dec 2026: the 3 empty blocks a night used to take made the candles and the index line
    break each day). The next session's first block then opens where this one's last block
    sits (09:15 + n×mins), so the night is a VERTICAL jump — the EOD correction — at the day
    boundary, not a dotted stretch; a day boundary is a light vertical rule (day_bounds)."""
    m = max(1, int(mins))
    return -(-SESSION_MIN // m) * m


def day_bounds(n: int, mins: int) -> list:
    """The joined axis' day boundaries: halfway between one session's last block and the next
    one's first (candles sit on their block's start time)."""
    slot = syn_slot(mins)
    return [SYN0 + pd.Timedelta(minutes=i * slot - mins / 2) for i in range(1, max(0, n))]


def _day_rules(bounds: list | None, xs, x_axis):
    """Light vertical lines at the day boundaries of a joined chart (None when there are
    none); drawn first, under everything, with no tooltip."""
    import altair as alt
    if not bounds:
        return None
    return (alt.Chart(pd.DataFrame({"tb": list(bounds)}))
            .mark_rule(color="#9aa3b2", opacity=0.28, strokeWidth=1)
            .encode(x=alt.X("tb:T", title=None, axis=x_axis, scale=xs)))


def _syn(ts, idx: int, d: dt.date, slot: int) -> pd.Timestamp:
    """A real time on session `idx` → the joined axis: sessions side by side, nights cut out."""
    open_ = pd.Timestamp(dt.datetime.combine(d, SESSION_OPEN))
    return SYN0 + pd.Timedelta(minutes=idx * slot) + (pd.Timestamp(ts) - open_)


def fut_window(sessions: list, e: str, mins: int, running_b=None) -> tuple:
    """One contract over several sessions, joined: (blocks, eod_links, anchor).

    blocks = fut_path rows of every session with
      level / y0 shifted to OI change since the close BEFORE the window's first session (the
        anchor = that session's 'yesterday's OI', OI − change in its first reading);
      t / t0 / xa / xb moved onto the joined axis (session i starts at SYN0 + i × slot);
      d_level = the day's own change since its yesterday (what the Today view shows); day, hm.
    eod_links = one row per night between two shown sessions: from the last live reading's
      level to the next session's start (its official 'yesterday's OI' − anchor). Futures do
      not trade after 15:30, so this jump is NSE's official count replacing the live running
      estimate (live near-month OI ran HIGH every session, 19 Nov 2026), plus whatever the log
      missed after its last reading / on sessions not logged — never 'positions closed at
      settlement' on its own.
    A session where the contract has no readings, or no yesterday's OI, is skipped; the next
    link then spans it."""
    slot = syn_slot(mins)
    parts, links, anchor, prev = [], [], None, None
    for idx, (d, rows) in enumerate(sessions):
        base = next((v[2] - v[3] for r in rows for k, v in r["F"].items()
                     if k == e and v and v[2] is not None and v[3] is not None), None)
        if base is None:
            continue
        fb = fut_blocks(rows, mins, d)
        g = fut_path(fb, e, mins) if not fb.empty else pd.DataFrame()
        if g.empty:
            continue
        last_read = pd.to_datetime(fb.loc[fb["expiry"] == e, "t"]).max()
        if anchor is None:
            anchor = base
        shift = base - anchor
        g = g.copy()
        g["day"] = d.isoformat()
        g["d_level"] = g["level"]
        g["level"] = g["level"] + shift
        g["y0"] = g["y0"] + shift
        g["span"] = (f"{d:%a %d %b} · " + block_span(
            g["block"], mins, g["block"].min() if not g["hole"].iloc[0] else None,
            running_b if d == sessions[-1][0] else None).astype(str)).values
        g.loc[g["kind"] == FUT_HOLE_KIND, "span"] = f"{d:%a %d %b} · hole in the log"
        g["hm"] = [f"{d:%d %b} {pd.Timestamp(b):%H:%M}" for b in g["block"]]
        g["t"] = [_syn(x, idx, d, slot) for x in g["t"]]
        g["t0"] = [_syn(x, idx, d, slot) for x in g["t0"]]
        if prev is not None:
            p_d, p_last, p_read = prev
            live_end = float(p_last["oi"])
            miss = int(np.busday_count(p_d + dt.timedelta(days=1), d))
            gap_txt = (f"{miss} weekday(s) in between not logged (or holidays) · "
                       if miss > 0 else "")
            end_hm = pd.Timestamp(p_read).strftime("%H:%M")
            late = end_hm < RECONCILE_MIN_END.strftime("%H:%M")
            links.append(dict(
                t0=p_last["t"], t=g["t0"].iloc[0], y0=float(p_last["level"]),
                level=float(shift), d_oi=base - live_end,
                lab=f"EOD {_kc(base - live_end)}", day=d.isoformat(),
                span=(f"{p_d:%a %d %b} last reading {end_hm} → {d:%a %d %b} open"),
                note=(gap_txt + ("the log stopped early: real trading after it is in this "
                                 "jump too · " if late else "")
                      + "official close count minus the last live reading — the live "
                        "estimate corrected, not trading")))
        prev = (d, g.iloc[-1], last_read)
        parts.append(g)
    if not parts:
        return pd.DataFrame(), pd.DataFrame(), None
    w = pd.concat(parts, ignore_index=True)
    # labels: the window's biggest blocks only (each session's own 3 would crowd the panel)
    w["lab"] = ""
    sig = w[w["kind"].isin(["Long build-up", "Short build-up", "Short covering",
                            "Long unwinding"])]
    if len(sig):
        top = sig["d_oi"].abs().nlargest(FUT_PATH_LABELS)
        for ix in top.index:
            if abs(w.at[ix, "d_oi"]) >= 0.25 * top.iloc[0]:
                w.at[ix, "lab"] = f"{FUT_STATE_SHORT[w.at[ix, 'state']]} {_kc(w.at[ix, 'd_oi'])}"
    w["up"] = w["d_oi"] >= 0
    return w, pd.DataFrame(links), anchor


def fut_day_text(g: pd.DataFrame, since: str | None = None) -> pd.Series:
    """Per futures block: the contract's OI added or cut on the block's OWN day, from that
    day's 'yesterday' to the block's end, with % of yesterday's OI — the options' 'OI ± today'
    row: '🔴 +592 (+0.3%) · bearish'. d_level (fut_window) is the day's own change; a Today
    frame has only level, which is the same thing there. A block of an EARLIER session of a
    joined window names its day first ('Thu 10 Dec · …'); `since` (the Today view) closes the
    line with the close it counts from.
    The dot is the day's POSITION so far, not the sign (user, 13 Dec 2026, as the options'
    net): every block's |OI change| counted bullish (long build-up / short covering) or
    bearish (short build-up / long unwinding), from the day's first block to this one. 🟢
    bullish, 🔴 bearish, ⚪ mixed (under 10% lean one way). No dot without states (lean)."""
    if g.empty:
        return pd.Series(dtype=object)
    v = pd.to_numeric(g["d_level"] if "d_level" in g else g["level"], errors="coerce")
    oi = pd.to_numeric(g["oi"], errors="coerce") if "oi" in g else pd.Series(np.nan, index=g.index)
    base = oi - v
    pct = (v / base).where(base > 0)
    newest = g["day"].astype(str).max() if "day" in g else None
    if "lean" in g and "d_oi" in g:
        keys = g["day"].astype(str) if "day" in g else pd.Series("", index=g.index)
        a = pd.to_numeric(g["d_oi"], errors="coerce").abs().fillna(0.0)
        if "kind" in g:
            a = a.where(g["kind"] != FUT_HOLE_KIND, 0.0)
        ln = pd.to_numeric(g["lean"], errors="coerce").fillna(0.0)
        bsum = (ln * a).groupby(keys).cumsum()
        msum = a.where(ln != 0, 0.0).groupby(keys).cumsum()
    else:
        bsum = msum = pd.Series(np.nan, index=g.index)
    out = []
    for i in range(len(g)):
        x, p = v.iloc[i], pct.iloc[i]
        if pd.isna(x):
            out.append("—")
            continue
        s = f"{x:+,.0f}".replace("-", "−") + (f" ({p:+.1%})".replace("-", "−")
                                              if pd.notna(p) else "")
        b, m = bsum.iloc[i], msum.iloc[i]
        if pd.notna(b) and pd.notna(m) and m > 0:
            s = ("⚪ " + s + " · mixed" if abs(b) < 0.1 * m else
                 "🟢 " + s + " · bullish" if b > 0 else "🔴 " + s + " · bearish")
        d = str(g["day"].iloc[i]) if newest is not None else ""
        if newest is not None and d != newest and d not in ("", "nan", "None"):
            s = f"{pd.Timestamp(d):%a %d %b} · " + s
        if since:
            s += f" · since {since}"
        out.append(s)
    return pd.Series(out, index=g.index)


def _fsg(v) -> str:
    """+1,234 / −1,234 / '—' for a futures count."""
    return "—" if v is None or pd.isna(v) else f"{float(v):+,.0f}".replace("-", "−")


def fut_tip_cols(g: pd.DataFrame, unit: str, since: str, cyc: tuple | None = None,
                 day_close: dict | None = None) -> pd.DataFrame:
    """The futures tooltip as the options' compact lines (user, 14 Dec 2026):
      t_eff  'Short build-up · price down'
      t_lvl  '+X since <close> (cycle start) · +274 this candle' — cyc = (shift, label,
             note) puts Today's line on the cycle's count (level + shift); else since `since`
      t_px   '26,030.4 · −11.6 in candle'
      t_oi   '181,398 contracts open · +843 today' — OI is the
             contract's TOTAL open positions at the reading (everything opened since it was
             listed and not yet closed), not a change from any date (user, 14 Dec 2026: 'from
             which date?'); the second number is the same total at the close the day counts
             from is not shown (user, 14 Dec 2026); day_close is kept for callers, unused
    (t_day = fut_day_text, t_ohlc = fut_ohlc_text after the candles are cut)."""
    c = g.copy()
    st_ = c["state"].astype(str) if "state" in c else pd.Series("", index=c.index)
    eff = c["effect"].astype(str) if "effect" in c else pd.Series("—", index=c.index)
    c["t_eff"] = [a if b in ("—", "", "nan") else f"{a} · {b}" for a, b in zip(st_, eff)]
    lv = pd.to_numeric(c["level"], errors="coerce")
    if cyc is not None:
        lv, lab = lv + cyc[0], f"{cyc[1]} ({cyc[2]})"
    else:
        lab = since
    d = pd.to_numeric(c["d_oi"], errors="coerce") if "d_oi" in c else pd.Series(np.nan, index=c.index)
    c["t_lvl"] = [f"{_fsg(a)} since {lab} · {_fsg(b)} this {unit}" for a, b in zip(lv, d)]
    px = pd.to_numeric(c["px"], errors="coerce") if "px" in c else pd.Series(np.nan, index=c.index)
    dp = pd.to_numeric(c["d_px"], errors="coerce") if "d_px" in c else pd.Series(np.nan, index=c.index)
    oi = pd.to_numeric(c["oi"], errors="coerce") if "oi" in c else pd.Series(np.nan, index=c.index)
    dl = pd.to_numeric(c["d_level"] if "d_level" in c else c["level"], errors="coerce")
    days = c["day"].astype(str) if "day" in c else pd.Series("", index=c.index)
    t_oi = []
    for o, x, d_ in zip(oi, dl, days):
        if pd.isna(o):
            t_oi.append("—")
            continue
        # no '(180,555 at Fri 11 Dec close)' (user, 14 Dec 2026): total + today's change only
        t_oi.append(f"{o:,.0f} contracts open"
                    + ("" if pd.isna(x) else f" · {_fsg(x)} today"))
    c["t_oi"] = t_oi
    c["t_px"] = [("—" if pd.isna(a) else f"{a:,.1f}")
                 + ("" if pd.isna(b) else f" · {b:+,.1f} in {unit}".replace("-", "−"))
                 for a, b in zip(px, dp)]
    return c


def fut_ohlc_text(c: pd.DataFrame) -> list:
    """Candles: the OI candle's open · high · low · close (+ readings) on one line."""
    def n_txt(n):
        return "" if n is None or pd.isna(n) else f"  ({int(n)} reading{'s' if int(n) != 1 else ''})"
    return [" · ".join(_fsg(r.get(k)) for k in ("y0", "o_hi", "o_lo", "level"))
            + n_txt(r.get("n_in")) for r in c.to_dict("records")]


def fut_tip(unit: str, candles: bool, ix_name: str = "index", thirds: list | None = None
            ) -> list:
    """The futures tooltip fields, options-style (+ the index over the same span and the
    contract's listing, user 14 Dec 2026)."""
    import altair as alt
    return ([alt.Tooltip("span:N", title=unit), alt.Tooltip("t_eff:N", title="state"),
             alt.Tooltip("t_lvl:N", title="OI change"),
             alt.Tooltip("t_mkt:N", title=f"{ix_name}, same span"),
             alt.Tooltip("t_day:N", title=f"OI ± today, up to this {unit}")]
            # no candle O·H·L·C line (user, 14 Dec 2026: read at a glance; the candle shows it)
            + [alt.Tooltip("t_oi:N", title=f"total OI at {unit} end"),
               alt.Tooltip("t_lst:N", title="contract listed (OI from 0)"),
               alt.Tooltip("t_l1:N", title=(thirds or ["1st third"] * 3)[0]),
               alt.Tooltip("t_l2:N", title=(thirds or [None, "2nd third", None])[1]),
               alt.Tooltip("t_l3:N", title=(thirds or [None, None, "last third"])[2]),
               alt.Tooltip("t_px:N", title="futures price"),
               alt.Tooltip("vol:Q", title=f"volume in {unit}", format=",.0f")])


_IX_CLOSE: dict = {}
_FUT_LISTED: dict = {}


def ix_close(code: str, d) -> float | None:
    """The index's official close on session d (DCM's index_data), remembered per process."""
    if d is None:
        return None
    d = pd.Timestamp(d).date()
    if (code, d) in _IX_CLOSE:
        return _IX_CLOSE[(code, d)]
    try:
        from . import data
        with data._connect() as c:
            r = c.execute("select close_val from index_data where trade_date = ? and "
                          "index_name = ?", [d, DCM_INDEX_NAME[code]]).fetchone()
        v = float(r[0]) if r and r[0] else None
    except Exception:                                        # noqa: BLE001 - locked: ask again
        return None
    _IX_CLOSE[(code, d)] = v
    return v


def fut_listed(code: str, e: str) -> dt.date | None:
    """The first session a futures contract traded (its listing: OI starts at 0 there), per
    DCM's F&O bhavcopy. Nifty's 29 Dec 2026 contract: Wed 30 Sep 2026."""
    if (code, e) in _FUT_LISTED:
        return _FUT_LISTED[(code, e)]
    try:
        from . import data
        with data._connect() as c:
            r = c.execute("select min(trade_date) from fno_bhavcopy where instrument = "
                          "'FUTIDX' and symbol = ? and expiry_date = ?", [code, e]).fetchone()
        v = pd.Timestamp(r[0]).date() if r and r[0] else None
    except Exception:                                        # noqa: BLE001 - locked: ask again
        return None
    if v is not None:
        _FUT_LISTED[(code, e)] = v
    return v


def fut_spot(g: pd.DataFrame, rows_by_day: dict, mins: int, day=None) -> pd.Series:
    """The index level (the log's 's') at each block's end: the last reading inside the block
    (g's real 'block' start + mins), per its day ('day' column, else `day`). NaN where the log
    has no index reading in the block."""
    import bisect
    pts: dict = {}
    for d, rows in (rows_by_day or {}).items():
        xs = sorted((pd.Timestamp(r["t"]), float(r["s"])) for r in rows or []
                    if r.get("s") not in (None, "") and pd.notna(r.get("s")))
        pts[str(d)] = ([x[0] for x in xs], [x[1] for x in xs])
    days = (g["day"].astype(str) if "day" in g else
            pd.Series(str(day), index=g.index))
    out = []
    for b, d in zip(g["block"], days):
        ts, vs = pts.get(d, ([], []))
        if pd.isna(b) or not ts:
            out.append(np.nan)
            continue
        i = bisect.bisect_left(ts, pd.Timestamp(b) + pd.Timedelta(minutes=mins)) - 1
        out.append(vs[i] if i >= 0 and ts[i] >= pd.Timestamp(b) else np.nan)
    return pd.Series(out, index=g.index, dtype=float)


def _ix_move(now, base) -> str:
    """'+123.4 pts (+0.48%)' / '—'."""
    if now is None or base is None or pd.isna(now) or pd.isna(base) or not base:
        return "—"
    v = float(now) - float(base)
    return f"{v:+,.1f} pts ({v / float(base):+.2%})".replace("-", "−")


def fut_market_cols(g: pd.DataFrame, spot: pd.Series, ix_name: str, base_px, base_lab: str,
                    listed=None, list_px=None) -> pd.DataFrame:
    """Two tooltip lines on the index (user, 14 Dec 2026: 'how much did the index react'):
      t_mkt  the index over the SAME span as the 'OI change' line: '+123.4 pts (+0.48%) since
             Wed 25 Nov close (15:30) · 25,931.7 at candle end'
      t_lst  the contract's listing (its OI started at 0 then) and the index since the close
             before it: 'Wed 30 Sep 2026 · Nifty 50 +412.0 pts (+1.62%) since'."""
    c = g.copy()
    c["t_mkt"] = [("—" if pd.isna(x) else
                   f"{_ix_move(x, base_px)} since {base_lab} · {x:,.1f} at end")
                  if base_px else ("—" if pd.isna(x) else f"{x:,.1f} at end")
                  for x in spot]
    if listed is not None:
        c["t_lst"] = [f"{listed:%a %d %b %Y} (OI started at 0)"
                      + ("" if pd.isna(x) or not list_px else
                         f" · {ix_name} {_ix_move(x, list_px)} since")
                      for x in spot]
    else:
        c["t_lst"] = "—"
    return c


_FUT_LIFE: dict = {}


def fut_life(code: str, e: str, before: dt.date) -> dict | None:
    """A futures contract's archived life up to (not incl.) `before`, from DCM: sessions,
    official OI at each close (SHARES — the bhavcopy's unit; 65 a lot for Nifty, Dec 2026),
    the index close each session, the index close before the listing, and the previous
    contract's expiry (its roll week). None when the archive can't be read."""
    k = (code, e, before)
    if k in _FUT_LIFE:
        return _FUT_LIFE[k]
    try:
        from . import data
        with data._connect() as c:
            rs = c.execute(
                "select f.trade_date, f.open_interest, i.close_val from fno_bhavcopy f "
                "left join index_data i on i.trade_date = f.trade_date and i.index_name = ? "
                "where f.instrument = 'FUTIDX' and f.symbol = ? and f.expiry_date = ? "
                "and f.trade_date < ? order by 1",
                [DCM_INDEX_NAME[code], code, e, before]).fetchall()
            pe = c.execute("select max(expiry_date) from fno_bhavcopy where instrument = "
                           "'FUTIDX' and symbol = ? and expiry_date < ?", [code, e]).fetchone()
    except Exception:                                        # noqa: BLE001 - locked: ask again
        return None
    if not rs:
        return None
    dates = [pd.Timestamp(r[0]).date() for r in rs]
    oi = pd.Series([r[1] for r in rs], dtype=float).ffill().fillna(0.0).tolist()
    px = pd.Series([r[2] for r in rs], dtype=float).ffill().tolist()
    out = dict(dates=dates, oi=oi, px=px,
               base_px=ix_close(code, prev_session(code, dates[0])),
               prev_e=pd.Timestamp(pe[0]).date() if pe and pe[0] else None)
    if len(_FUT_LIFE) > 64:
        _FUT_LIFE.clear()
    _FUT_LIFE[k] = out
    return out


def _life_word(d_oi: float, oi_ref: float, d_px: float, px0: float) -> str:
    """What a stretch's OI + index move usually means: OI up & index up = long build-up, OI up
    & down = short build-up, OI down & up = short covering, OI down & down = long unwinding;
    'index flat' under 0.3%, 'OI flat' under 1% of the OI."""
    if not px0 or pd.isna(d_px) or pd.isna(d_oi):
        return ""
    if abs(d_oi) < 0.01 * max(oi_ref, 1.0):
        return "OI flat"
    if abs(d_px) < 0.003 * px0:
        return "OI " + ("added" if d_oi > 0 else "cut") + ", index flat"
    return ("long build-up" if d_oi > 0 and d_px > 0 else "short build-up" if d_oi > 0 else
            "short covering" if d_px > 0 else "long unwinding")


FUT_LEAD_MONTHS = 1      # the build-up window opens this many months before the contract's
                         # own cycle (user, 14 Dec 2026: positions start forming about a month
                         # ahead; before that the OI is a thin trickle — noise)


def fut_window_start(life: dict) -> dt.date | None:
    """Where the contract's build-up window opens: the previous contract's expiry (its own
    cycle's start) − FUT_LEAD_MONTHS. 29 Dec 2026: 23 Nov − 1 month = 23 Oct. No previous
    contract in the archive: the listing."""
    pe_ = life.get("prev_e")
    if not pe_:
        return life["dates"][0] if life.get("dates") else None
    return (pd.Timestamp(pe_) - pd.DateOffset(months=FUT_LEAD_MONTHS)).date()


def fut_thirds(life: dict, oi_now: float, px_now: float, lot: float, roll_n: int = 5,
               start: dt.date | None = None) -> list:
    """The contract's life in three equal runs of sessions (user, 14 Dec 2026: 'when was the
    OI built, and what did the index do then'), the last one ending at the candle: [(text) ×3]
    'Wed 30 Sep – Thu 22 Oct (17) · OI +97,310 · Nifty +412.5 pts (+1.82%) · long build-up'.
    OI in contracts (shares ÷ lot). Sessions = archived ones + the candle's own (live). Under
    3 sessions: one run each, the rest '—'. A run holding the previous contract's last
    `roll_n` sessions says 'roll': part of its OI moved over from that contract (not new
    positions). Each run = (date range, line): the range goes in the tooltip's title (user,
    14 Dec 2026: '1st third (Fri 23 Oct – Sun 08 Nov)')."""
    dates = list(life["dates"]) + [None]                     # None = the candle's session
    oi = [x / lot for x in life["oi"]] + [oi_now]
    px = list(life["px"]) + [px_now]
    # the window: from `start` (the first session on / after it) to the candle; the OI and
    # the index before it are the run's starting point, not part of it
    s0 = 0
    if start is not None:
        s0 = next((i for i, d in enumerate(life["dates"]) if d >= start), len(life["dates"]))
    n = len(dates) - s0
    parts = [p + s0 for p in np.array_split(np.arange(n), min(3, n)) if len(p)]
    roll = set()
    pe_ = life.get("prev_e")
    if pe_ and any(d >= pe_ for d in life["dates"]):         # that expiry has passed
        upto = [i for i, d in enumerate(life["dates"]) if d <= pe_]
        roll = set(upto[-roll_n:])
    out = []
    for p in parts:
        i0, i1 = int(p[0]), int(p[-1])
        oi0 = oi[i0 - 1] if i0 > 0 else 0.0
        px0 = px[i0 - 1] if i0 > 0 else life.get("base_px")
        d_oi = (oi[i1] - oi0) if pd.notna(oi[i1]) else np.nan
        d_px = (px[i1] - px0) if (px0 and pd.notna(px[i1])) else np.nan
        a = f"{dates[i0]:%a %d %b}" if dates[i0] else "today"
        b = f"{dates[i1]:%a %d %b}" if dates[i1] else "now"
        rng = f"{a} – {b}" if i1 > i0 else a
        k_ = i1 - i0 + 1
        txt = f"{k_} session{'s' if k_ != 1 else ''}"
        txt += " · OI " + ("—" if pd.isna(d_oi) else _fsg(d_oi))
        txt += " · " + (_ix_move(px[i1], px0) if px0 else "—")
        w = _life_word(d_oi, max(oi[i1] if pd.notna(oi[i1]) else 0.0, 1.0), d_px, px0)
        if w:
            dot = ("🟢 " if w in ("long build-up", "short covering") else
                   "🔴 " if w in ("short build-up", "long unwinding") else "⚪ ")
            txt += " · " + dot + w
        if roll & set(range(i0, i1 + 1)):
            txt += f" · roll ({life['prev_e']:%d %b} expiry)"
        out.append((rng, txt))
    return out + [("", "—")] * (3 - len(out))


def fut_life_cols(g: pd.DataFrame, code: str, e: str, spot: pd.Series, ix_name: str,
                  day=None) -> pd.DataFrame:
    """t_lst + t_l1..t_l3 per candle: the listing line and the three runs, each candle's
    last run ending at that candle (its live OI and index). The lot (shares a contract) is the
    archive's OI at the close the candle's day counts from ÷ the log's official figure for it
    (oi − the day's change); off by over 2% from a whole number → no OI split ('—')."""
    c = g.copy()
    c["t_lst"], c["t_l1"], c["t_l2"], c["t_l3"] = "—", "—", "—", "—"
    c["t_r1"], c["t_r2"], c["t_r3"] = "", "", ""
    days = c["day"].astype(str) if "day" in c else pd.Series(str(day), index=c.index)
    oi = pd.to_numeric(c["oi"], errors="coerce")
    dl = pd.to_numeric(c["d_level"] if "d_level" in c else c["level"], errors="coerce")
    cache: dict = {}
    for i, (d_, o, x, sp) in enumerate(zip(days, oi, dl, spot)):
        if d_ not in cache:
            try:
                life = fut_life(code, e, dt.date.fromisoformat(d_))
            except Exception:                                # noqa: BLE001
                life = None
            lot = None
            if life and pd.notna(o) and pd.notna(x) and (o - x) > 0:
                r = life["oi"][-1] / (o - x)
                lot = round(r) if r >= 1 and abs(r - round(r)) <= 0.02 * r else None
            cache[d_] = (life, lot)
        life, lot = cache[d_]
        if not life:
            continue
        n = len(life["dates"]) + 1
        bp = life.get("base_px")
        ws = fut_window_start(life)
        before = [k for k, d in enumerate(life["dates"]) if ws and d < ws]
        carried = ""
        if lot and before and ws <= life["dates"][-1]:
            carried = (f" · {life['oi'][before[-1]] / lot:,.0f} open before "
                       f"{life['dates'][before[-1] + 1]:%a %d %b}")
        c.iat[i, c.columns.get_loc("t_lst")] = (
            f"{life['dates'][0]:%a %d %b %Y} · {n} sessions" + carried
            + ("" if pd.isna(sp) or not bp else f" · {ix_name} {_ix_move(sp, bp)} since"))
        if not lot:
            continue
        try:
            cand_day = dt.date.fromisoformat(d_)
        except ValueError:
            cand_day = None
        if ws and cand_day and ws > cand_day:
            # its window has not opened yet (23 Feb 2027 seen on 14 Dec: opens 25 Dec)
            c.iat[i, c.columns.get_loc("t_l1")] = (f"window opens {ws:%a %d %b} "
                                                   f"({FUT_LEAD_MONTHS} month before its cycle)")
            continue
        t3 = fut_thirds(life, o, sp, lot, start=ws)
        for j in range(3):
            c.iat[i, c.columns.get_loc(f"t_r{j + 1}")] = t3[j][0]
            c.iat[i, c.columns.get_loc(f"t_l{j + 1}")] = t3[j][1]
    # the titles carry the NEWEST candle's ranges (third_titles); a candle whose own ranges
    # differ (an earlier day of a joined window) says its dates in the line itself
    for j in (1, 2, 3):
        r_, l_ = f"t_r{j}", f"t_l{j}"
        last = c[r_].iloc[-1] if len(c) else ""
        diff = (c[r_] != last) & (c[r_] != "")
        c.loc[diff, l_] = c.loc[diff, r_] + " · " + c.loc[diff, l_]
    return c


def third_titles(g: pd.DataFrame) -> list:
    """The three runs' tooltip titles with the newest candle's date ranges:
    '1st third (Fri 23 Oct – Sun 08 Nov)'; a run with no range keeps the bare name."""
    out = []
    for j, nm in enumerate(("1st third", "2nd third", "last third"), 1):
        r_ = str(g[f"t_r{j}"].iloc[-1]) if f"t_r{j}" in g and len(g) else ""
        out.append(f"{nm} ({r_})" if r_ else nm)
    return out


def _fut_mkt(g, code: str, e: str, rows_by_day: dict, mins: int, day, base_d, base_lab):
    """fut_market_cols with the archive lookups; never raises (the lines are extra)."""
    try:
        ixn = DISPLAY.get(code, code)
        sp = fut_spot(g, rows_by_day, mins, day)
        g = fut_market_cols(g, sp, ixn, ix_close(code, base_d), base_lab)
    except Exception:                                        # noqa: BLE001
        return g.assign(t_mkt="—", t_lst="—", t_l1="—", t_l2="—", t_l3="—",
                        t_r1="", t_r2="", t_r3="")
    try:
        return fut_life_cols(g, code, e, sp, ixn, day)
    except Exception:                                        # noqa: BLE001 - the lines are extra
        return g.assign(t_lst="—", t_l1="—", t_l2="—", t_l3="—", t_r1="", t_r2="", t_r3="")


def fut_cycle_shift(code: str, day: dt.date, today_rows: list, e: str) -> tuple | None:
    """(shift, label, note, close date): Today's 'since yesterday' OI line + shift = OI since the close
    before the near month's cycle started — what 'This cycle' draws (fut_window's anchor:
    the first cycle session's official 'yesterday's OI'). note = 'cycle start' for the near
    contract; 'the near month's cycle start' for a later one (its own cycle has not begun).
    None when today is the cycle's first session or a contract has no base."""
    def base(rows):
        return next((v[2] - v[3] for r in rows for k, v in (r.get("F") or {}).items()
                     if k == e and v and len(v) > 3 and v[2] is not None
                     and v[3] is not None), None)
    sess = fut_sessions(code, day, "This cycle", today_rows)
    if len(sess) < 2 or sess[-1][0] != day:
        return None
    b_now = base(sess[-1][1])
    if b_now is None:
        return None
    near = _near_expiry(sess[-1][1], day)
    for d, rows in sess[:-1]:
        b0 = base(rows)
        if b0 is None:
            continue
        note = "cycle start" if e == near else "near month's cycle start"
        # the log may miss the cycle's first sessions (Dec 2026: the Nov contract expired
        # 23 Nov, 25 Nov not logged → the count starts at the 25 Nov close): then it is the
        # 'first logged day' — short words (user, 14 Dec 2026)
        try:
            before = sorted((x for x in logged_days(code) if x < sess[0][0]), reverse=True)
            pe = None
            for x in before[:10]:                            # the last logged futures day
                r_ = _fut_day_rows(code, x, None, day)
                if r_:
                    pe = _near_expiry(r_, x)
                    break
            before = before if pe else []
            p = prev_session(code, d)
            if (pe and p and pd.Timestamp(p).date() > dt.date.fromisoformat(pe)) or not before:
                note = "first logged day"
        except Exception:                                    # noqa: BLE001 - words only
            p = None
        try:
            p = pd.Timestamp(p or prev_session(code, d)).date()
        except Exception:                                    # noqa: BLE001
            p = None
        return (b_now - b0, close_label(code, d), note, p)
    return None


# ── any futures contract, any of its sessions (user, 11 Dec 2026) ─────────────────────────
def fut_cycles(code: str, day: dt.date, today_rows: list | None = None) -> list:
    """Every futures contract the log holds up to `day`, newest first, upcoming ones included:
    [{e, sessions, start, prev, upcoming, partial, monthly}] — expiry_cycles' shape, so
    cycle_label reads it. Index futures are MONTHLY, three listed (near / next / far), and the
    log keeps all three: 29 Dec has readings from 9 Nov (as the next month) though its own
    cycle starts after 23 Nov. sessions = logged sessions where the contract has a usable
    'yesterday's OI' (fut_window skips the others), up to its expiry and `day`. start = first
    session of its OWN cycle (after the previous contract's expiry); earlier ones = 'before'.
    partial = no earlier contract in the log (it started inside this cycle)."""
    by: dict = {}
    for d in sorted(x for x in logged_days(code) if x <= day):
        try:
            rows = _fut_day_rows(code, d, today_rows, day)
        except Exception:                                    # noqa: BLE001 - a bad file skips
            continue
        ks = {k for r in rows for k, v in (r.get("F") or {}).items()
              if v and len(v) > 3 and v[2] is not None and v[3] is not None}
        for k in ks:
            by.setdefault(str(k)[:10], []).append(d)
    allx = sorted(by)
    out = []
    for i, e in enumerate(allx):
        try:
            ed = dt.date.fromisoformat(e)
            pe = dt.date.fromisoformat(allx[i - 1]) if i else None
        except ValueError:
            continue
        ss = sorted(d for d in set(by[e]) if d <= ed)
        if not ss:
            continue
        start = next((j for j, d in enumerate(ss) if pe is None or d > pe), len(ss))
        out.append(dict(e=e, sessions=ss, start=start, prev=pe,
                        upcoming=start == len(ss) and ed > day, partial=pe is None,
                        monthly=True))
    return out[::-1]


def _fut_cycle(st, code: str, day: dt.date, today_rows: list, page_mins: int, running_b,
               style: str, blk_where=None) -> None:
    """Futures Window = Pick a cycle: a box of every contract in the log (expired, running,
    upcoming), then which of its sessions, drawn as the joined windows — one contract, full
    width (user, 11 Dec 2026)."""
    page_day, day = day, cycle_day(code, day)
    cyc = fut_cycles(code, day, today_rows if day == page_day else None)
    if not cyc:
        st.caption("No futures contract in this index's log yet.")
        return
    labs = {c["e"]: cycle_label(c, day) for c in cyc}
    near = _near_expiry(today_rows or [], page_day) if today_rows else None
    run = next((c["e"] for c in cyc if c["start"] < len(c["sessions"])
                and c["sessions"][-1] == day), None)
    e0 = near if near in labs else run if run in labs else cyc[0]["e"]
    try:
        cc, cs = st.columns([2, 3])
    except Exception:                                        # noqa: BLE001 - stub / no columns
        cc = cs = st
    try:
        e = _pick(st, cc, "select", f"if_fut_cyc_{code}", "Contract (expiry)", list(labs), e0,
                  format_func=labs.get,
                  help="Every index futures contract this log holds, newest first — upcoming "
                       "ones too. Index futures are MONTHLY (three listed: near, next, far), "
                       "so a contract's own cycle = the ~20 sessions after the previous "
                       "month's expiry. The log keeps all three, so a later month shows the "
                       "sessions logged while it was the next / far month ('+N before'). The "
                       "futures log starts 9 Nov 2026.") or e0
    except Exception:                                        # noqa: BLE001 - stub / no widgets
        e = e0
    if e not in labs:                                        # remembered from another index
        e = e0
    cy = next(c for c in cyc if c["e"] == e)
    ss, k0 = cy["sessions"], min(cy.get("start", 0), len(cy["sessions"]))
    d0 = ss[k0] if k0 < len(ss) else ss[0]
    lab = (lambda d: f"S{ss.index(d) - k0 + 1} · {d:%a %d %b}" if ss.index(d) >= k0
           else f"before · {d:%a %d %b}")
    sess = [d for d in ss if d >= d0]
    if len(ss) > 1:
        try:
            a, b = cs.select_slider(
                "Sessions", options=ss, value=(d0, ss[-1]),
                key=f"if_fut_cycs_{code}_{e}_{len(ss)}_{k0}_{ss[-1]:%Y%m%d}",
                format_func=lab,
                help="Drag both ends: one session, a few, or all. S1 = the first logged "
                     "session of this contract's own month (after the previous month's "
                     "expiry). 'before' = sessions logged while it was the next or far month "
                     "— an upcoming contract has only these. Over ~6 sessions the blocks "
                     "coarsen by themselves (Time block → auto).")
            sess = [d for d in ss if min(a, b) <= d <= max(a, b)]
        except Exception:                                    # noqa: BLE001 - stub / no widgets
            pass
    sess = sess or list(ss)
    _past_page_note(st, sess[-1], page_day)
    if cy.get("upcoming"):
        st.caption(f"⏭ **Upcoming contract** — its own month starts after {cy['prev']:%d %b}; "
                   "these sessions are from while it was the next / far month (thin OI, "
                   "so small moves look big in %)." if cy.get("prev") else
                   "⏭ **Upcoming contract**")
    lo = (cy["prev"] if cy.get("prev") and k0 < len(ss) and sess[0] == ss[k0]
          else sess[0] - dt.timedelta(days=1))
    try:
        cal = trading_days(code, lo, sess[-1] + dt.timedelta(days=1))
    except Exception:                                        # noqa: BLE001 - extra, never block
        cal = None
    miss = [d for d in (cal or []) if d not in ss]
    if miss:
        st.caption(f"Not in the log in this range ({len(miss)} of {len(cal)} sessions): "
                   + ", ".join(f"{d:%a %d %b}" for d in miss)
                   + " — the overnight link spans them.")
    # past the page's session: every day from the log (the page's rows may be rewound)
    own = today_rows if sess[-1] <= page_day else None
    rows = [(d, _fut_day_rows(code, d, own, page_day)) for d in sess]
    rows = [(d, r) for d, r in rows if r]
    _fut_window_chart(st, code, page_day, today_rows, page_mins, running_b, style, DRV_PICK,
                      blk_where=blk_where, sess=rows, only=e)


def _syn_axis(sessions: list, mins: int):
    """The joined axis: one labelled tick per session start ('Mon 08 Dec'), plus 12:15 when
    three sessions or fewer. The label is looked up by the tick's offset from SYN0 (Vega's
    datetime() is local time, as the data's naive stamps are)."""
    import altair as alt
    slot = syn_slot(mins)
    many = len(sessions) > 5          # a cycle (~21 sessions): short names, drop the overlaps
    names = [f"{d:%d %b}" if many else f"{d:%a %d %b}" for d, _ in sessions]
    vals = []
    for i in range(len(sessions)):
        s = SYN0 + pd.Timedelta(minutes=i * slot)
        vals.append(s)
        if len(sessions) <= 3:
            vals.append(s + pd.Timedelta(minutes=180))
    dts = [alt.DateTime(year=v.year, month=v.month, date=v.day, hours=v.hour, minutes=v.minute)
           for v in vals]
    ms = slot * 60000
    expr = (f"(datum.value - datetime(2000, 0, 3, 9, 15)) % {ms} < 60000 ? "
            f"{json.dumps(names)}[floor((datum.value - datetime(2000, 0, 3, 9, 15)) / {ms})]"
            " : '12:15'")
    return alt.Axis(labelExpr=expr, values=dts, labelFontSize=FUT_AX_FONT, labelAngle=0,
                    labelColor=FUT_AX_COLOR, grid=True, gridOpacity=FUT_GRID, tickSize=5,
                    labelPadding=4, labelOverlap="greedy" if many else False)


def _fut_window_chart(st, code: str, day: dt.date, today_rows: list, page_mins: int,
                      running_b, style: str, window: str, blk_where=None,
                      sess: list | None = None, only: str | None = None) -> None:
    """The futures panels over several sessions (see fut_window). Today's view is untouched.
    blk_where = where the chart's own Time block picker goes (None: the window's auto size).
    sess / only = Pick a cycle's choice: these [(session, rows)] and this one contract."""
    import altair as alt
    picked = window == DRV_PICK
    if sess is None:
        sess = fut_sessions(code, day, window, today_rows)
    mins = fut_win_mins(_cycle_auto_window(len(sess)) if picked else window, page_mins)
    if blk_where is not None:
        mins = _blk_pick(st, blk_where, f"if_fut_blk_{code}_{window}", mins, len(sess))
    if len(sess) < (1 if picked else 2):
        st.caption(f"Only {len(sess)} session with a futures log in this window — "
                   "showing nothing more than Today would.")
        return
    near = _near_expiry(sess[-1][1], sess[-1][0])
    exps = ([only] if only else
            sorted({k for r in sess[-1][1] for k in r["F"] if k >= sess[-1][0].isoformat()})[:2])
    if not exps:
        return
    unit = "candle" if style == "Candles" else "block"      # user, 11 Dec 2026
    candles = style == "Candles"
    slot = syn_slot(mins)
    x_axis = _syn_axis(sess, mins)
    lo = SYN0 - pd.Timedelta(minutes=2 * mins)
    hi = SYN0 + pd.Timedelta(minutes=(len(sess) - 1) * slot + SESSION_MIN + 2 * mins)
    xs = alt.Scale(domain=[alt.DateTime(year=v.year, month=v.month, date=v.day, hours=v.hour,
                                        minutes=v.minute) for v in (lo, hi)])
    bounds = day_bounds(len(sess), mins)
    # the still-running block, on THIS window's block size (the page's running_b is 5 min)
    rb = None
    if running_b is not None and sess[-1][0] == day:
        rb = block_start(pd.Series([pd.Timestamp(sess[-1][1][-1]["t"])]), mins).iloc[0]
    holder = _fut_wall_box(st, f"futw_{code}_{style}_{window}")
    cols = holder.columns(len(exps))
    for i, (e, col) in enumerate(zip(exps, cols)):
        g, links, anchor = fut_window(sess, e, mins, rb)
        running_b = rb
        if g.empty:
            continue
        g["effect"] = np.where(g["lean"] > 0, "price up", np.where(g["lean"] < 0, "price down",
                                                                   "—"))
        first_d = dt.date.fromisoformat(g["day"].iloc[0])
        last = g.iloc[-1]
        eod_sum = float(links["d_oi"].sum()) if len(links) else 0.0
        prev_px = next((v[1] for d, rows in sess if d == first_d for r in rows
                        for k, v in r["F"].items() if k == e and v and v[1]), None)
        px_pct = (last["px"] / prev_px - 1) * 100 if prev_px else np.nan
        since = close_label(code, first_d)
        try:
            g["t_day"] = fut_day_text(g).values
        except Exception:                                    # noqa: BLE001 - the line is extra
            g["t_day"] = "—"
        g = fut_tip_cols(g, unit, since)
        g = _fut_mkt(g, code, e, {d_.isoformat(): r_ for d_, r_ in sess}, mins, None,
                     prev_session(code, first_d), since)
        with col:
            st.markdown(
                f"**{dt.date.fromisoformat(e):%d %b} futures** · live OI change since "
                f"{since}: **{last['level']:+,.0f}**"
                + (f" ({last['level'] / anchor * 100:+.1f}%)" if anchor else "")
                + f" · of it overnight EOD corrections **{eod_sum:+,.0f}**"
                + (f" · price {px_pct:+.2f}%" if pd.notna(px_pct) else "")
                + (" · :orange[this cycle's nearest]" if e == near and window == "This cycle"
                   else ""))
            tip = fut_tip(unit, candles, DISPLAY.get(code, code), third_titles(g))
            if candles:
                g = fut_candles(g, mins, running_b)
                g["t_ohlc"], g["t_pohlc"] = fut_ohlc_text(g), fut_pohlc_text(g)
            dom_y = _fut_y_domain(g)
            ysc = alt.Scale(domain=list(dom_y), nice=False, zero=False)
            y_ax = alt.Axis(format="~s", labelFontSize=FUT_AX_FONT, labelColor=FUT_AX_COLOR,
                            tickCount=6, grid=True, gridOpacity=FUT_GRID, minExtent=FUT_Y_W,
                            maxExtent=FUT_Y_W)
            x = alt.X("t:T", title=None, axis=x_axis, scale=xs)
            y = alt.Y("level:Q", title=None, scale=ysc, axis=y_ax)
            seg = alt.Chart().mark_rule(strokeWidth=3, strokeCap="round").encode(
                x=alt.X("t0:T", title=None, axis=x_axis, scale=xs), x2="t:T",
                y=alt.Y("y0:Q", title=None, scale=ysc, axis=y_ax), y2="level:Q", tooltip=tip,
                color=alt.Color("kind:N", title=None, legend=None,
                                scale=alt.Scale(domain=list(FUT_PATH_COLORS),
                                                range=list(FUT_PATH_COLORS.values()))),
                strokeDash=alt.condition("datum.kind == 'gap in the log'", alt.value([4, 4]),
                                         alt.value([1, 0])))
            dots = (alt.Chart().transform_filter("datum.lab != ''")
                    .mark_circle(size=70, color="#f2f4f7", stroke="#0e1117", strokeWidth=1.5)
                    .encode(x=x, y=y, tooltip=tip))
            lab_up = (alt.Chart().transform_filter("datum.lab != '' && datum.up")
                      .mark_text(dy=-15, fontSize=11, fontWeight="bold", color="#f2f4f7")
                      .encode(x=x, y=y, text="lab:N"))
            lab_dn = (alt.Chart().transform_filter("datum.lab != '' && !datum.up")
                      .mark_text(dy=17, fontSize=11, fontWeight="bold", color="#f2f4f7")
                      .encode(x=x, y=y, text="lab:N"))
            zero = alt.Chart().mark_rule(color="#555", strokeDash=[3, 3]).encode(y=alt.datum(0))
            layers = ([zero, *_fut_oi_candles(g, xs, x_axis, ysc, y_ax, tip), dots, lab_up,
                       lab_dn] if candles else [zero, seg, dots, lab_up, lab_dn])
            if len(links):
                ltip = [alt.Tooltip("span:N", title="overnight"),
                        alt.Tooltip("d_oi:Q", title="official close − last live reading",
                                    format="+,.0f"),
                        alt.Tooltip("note:N", title="what it is")]
                layers += [
                    alt.Chart(links).mark_rule(strokeWidth=2.5, strokeDash=[5, 3],
                                               color=FUT_EOD_COLOR)
                    .encode(x=alt.X("t0:T", title=None, axis=x_axis, scale=xs), x2="t:T",
                            y=alt.Y("y0:Q", title=None, scale=ysc, axis=y_ax), y2="level:Q",
                            tooltip=ltip),
                    alt.Chart(links).transform_calculate(
                        ym="(datum.y0 + datum.level) / 2")
                    .mark_text(fontSize=11, fontWeight="bold", color=FUT_EOD_COLOR, dx=4,
                               align="left")
                    .encode(x=alt.X("t:T", title=None, axis=x_axis, scale=xs),
                            y=alt.Y("ym:Q", title=None, scale=ysc, axis=y_ax), text="lab:N",
                            tooltip=ltip)]
            tip_h = tip                      # the O·H·L·C line is in tip (Candles)
            layers += _crosshair(xs, x_axis, "level", ysc, y_ax, "+,.0f", tip=tip_h, when="hm")
            dr = _day_rules(bounds, xs, x_axis)
            if dr is not None:
                layers.insert(0, dr)
            ck = f"futw_{code}_{e}_{style}_{window}"
            if picked:                                       # the chosen range redraws fresh
                ck += f"_{sess[0][0]:%Y%m%d}_{sess[-1][0]:%Y%m%d}"
            _show_chart(st, alt.layer(*layers, data=g).properties(
                height=FUT_OI_H_C if candles else FUT_OI_H),
                width="stretch", key=ck + "_oi")
            pxc = _fut_candle_panel(g, xs, x_axis, prev_px, tip, bounds) if candles else None
            pxc = (pxc if pxc is not None else
                   _fut_price_panel(g, xs, x_axis, prev_px, tip, bounds))
            _show_chart(st, pxc,
                        width="stretch", key=ck + "_px")
    told = [d for d, _ in sess]
    st.caption(
        (f"**{len(sess)} session{'s' if len(sess) != 1 else ''} of the "
         f"{dt.date.fromisoformat(exps[0]):%d %b %Y} contract "
         f"{'joined' if len(sess) > 1 else 'shown'}**" if picked else
         f"**{len(sess)} sessions joined**")
        + f" ({told[0]:%d %b} – {told[-1]:%d %b}), "
        f"{'1 hr' if mins == 60 else f'{mins} min'} blocks, nights cut out. The OI line "
        f"counts from {close_label(code, told[0])} (that session's 'yesterday's OI'), so it "
        "carries on from day to day. "
        "**Amber dashed = the overnight jump**: the next session's official 'yesterday's OI' "
        "minus the last live reading. Futures do not trade after 15:30, so it is NSE's "
        "official count replacing the live running estimate — live near-month OI has ended "
        "ABOVE the official count on most sessions — plus anything the log missed (a log that "
        "stopped early, a session not logged). It is not '200 positions closed at "
        "settlement'; the positions really closed are in the blocks. Each day's own change "
        "since its yesterday is in the tooltip."
        + (" The futures cycle is monthly (~20 sessions): 'This cycle' = since the previous "
           "month's expiry, as far back as the log goes." if window == "This cycle" else "")
        + (f" The log starts {told[0]:%d %b}." if window == "This cycle" and
           told[0] == min(logged_days(code) or [told[0]]) else ""))


def _expiry_ctx(st) -> dict | None:
    """What render_page left for the second expiry box (choices, labels, the top box's key)."""
    try:
        c = st.session_state.get("if_exp_ctx")
    except Exception:                                        # noqa: BLE001
        return None
    return c if c and c.get("choices") else None


def _index_expiry_row(st, code: str, latest: dict, ectx: dict | None, sfx: str) -> None:
    """The live index level + the expiry box, side by side. Drawn between the CALLS and PUTS
    grids and again just above the 📊 ranking (user, 4 Dec 2026); `sfx` keeps each box's
    widget key apart."""
    c_idx, c_exp, _ = st.columns([1.1, 1.7, 2.2], vertical_alignment="center")
    _expiry_twin(st, c_exp, ectx, sfx)
    _index_metric(c_idx, code, latest)


def _index_metric(where, code: str, latest: dict) -> None:
    """The index level with its change vs the previous close, drawn into `where`: beside the expiry
    boxes and just above the 🪜 horizon table (user, 28 Dec 2026)."""
    if not latest.get("u"):
        return
    o, now_u = latest.get("o"), latest["u"]
    try:
        pc = prev_close(code, dt.date.fromisoformat(str(latest.get("t", ""))[:10]))
    except ValueError:
        pc = None
    where.metric(DISPLAY.get(code, code), f"{now_u:,.2f}",
                 (f"{now_u - pc:+,.2f} ({(now_u / pc - 1) * 100:+.2f}%)" if pc else None),
                 help=f"NSE's index level at {str(latest.get('t', ''))[11:19]}"
                      + (f". Change vs the previous close {pc:,.2f} (as NSE and "
                         "brokers show it)" if pc else "")
                      + (f" · {now_u - o:+,.2f} ({(now_u / o - 1) * 100:+.2f}%) from "
                         f"the 09:15 open {o:,.2f}" if o else ""))


def _expiry_twin(st, where, ctx: dict | None, sfx: str = "_twin") -> None:
    """A second expiry box (between the CALLS and PUTS grids, and above the 📊 ranking). It
    mirrors the one at the top of the page: picking here hands the choice to the top box and
    redraws the whole page (the expiry is chosen outside the 15-second fragment, so a
    fragment redraw is not enough)."""
    if not ctx:
        return
    ss = st.session_state
    key = ctx["key"] + sfx

    def _picked():
        ss["if_exp_pending"] = (ctx["key"], ss.get(key))

    if ss.get(key) != ctx["exp"] and not ss.get("if_exp_pending"):
        ss[key] = ctx["exp"]                    # follow the top box
    where.selectbox("Expiry (changes the whole page)", ctx["choices"], key=key,
                    format_func=ctx["label"], on_change=_picked,
                    help="Same choice as the Expiry box at the top. Every section of the page "
                         "— metrics, ladder, buckets, both grids, alerts — is drawn for this "
                         "expiry. The futures row is not: futures have their own months.")


def _bucket_drill(st, code: str, pick: str, latest: dict, df: pd.DataFrame, bmap: dict,
                  center, clicked: bool, fut_rows: list | None = None,
                  fixed: bool = True) -> None:
    """The strikes of one bucket, one by one: today's state per call and put, the state block
    by block through the session, each strike's call vs put OI change, and the bucket's
    bullish-minus-bearish contracts per block."""
    import altair as alt
    lvls = (list(df["u"]) if df is not None and "u" in getattr(df, "columns", ()) else []) \
        + [latest.get("u")]
    # Live ATM re-centres the ladder on the index every refresh, so the index is always in
    # Best and the day's range says nothing about this ladder: fixed (09:15) ladders only
    ks, added = drill_strikes(bmap, pick, lvls if fixed else [])
    if not ks:
        return
    base_n = len(ks) - len(added)
    if added:
        # the titles below name what is shown: 'Best + 3 toward the index'
        pick = f"{pick} + {len(added)} toward the index"
    with st.container(border=True):
        st.markdown(f"#### 🔎 {pick} — {len(ks)} strikes, one by one"
                    + ("" if clicked else " · :gray[click a row in the table to open Better or Good]"))
        if added:
            dn = [k for k in added if k < min(k2 for k2 in ks if k2 not in added)]
            up = [k for k in added if k not in dn]
            where = " and ".join(
                f"{'below' if side is dn else 'above'} ({_ranges(side, None).rsplit(' (', 1)[0]})"
                for side in (dn, up) if side)
            with _fold(st, f"➕ {len(added)} ladder strike{'s' if len(added) > 1 else ''} "
                           f"added {where} — why"):
                st.info(f"Today's range ({np.nanmin(pd.to_numeric(pd.Series(lvls), errors='coerce')):,.0f}–"
                        f"{np.nanmax(pd.to_numeric(pd.Series(lvls), errors='coerce')):,.0f}) took the "
                        f"index to within {DRILL_CUSHION} strikes of the Best edge, so "
                        f"{len(added)} ladder strike{'s' if len(added) > 1 else ''} "
                        f"{'are' if len(added) > 1 else 'is'} added {where}: the {base_n} Best "
                        f"strikes plus these, always {DRILL_CUSHION} strikes beyond the one nearest "
                        "the day's low / high. Buckets "
                        "themselves stay fixed at the open (the table above and the PCR lines do "
                        "not change); added strikes stay for the rest of the session.")
        c1, c2 = st.columns([1, 1])
        by = c1.segmented_control(
            "Judge by", list(DRILL_BY), default="premium", key=f"if_dby_{code}",
            format_func=lambda x: ("premium (as sites do)" if x == "premium"
                                   else "IV pressure (experimental)"),
            help="Premium: OI change x premium change - the usual long build-up / short "
                 "build-up / short covering / long unwinding. It mostly restates the index "
                 "move (a call's premium rises when the index rises) and time decay. IV "
                 "pressure: the strike's IV change with the index-move slide along the smile "
                 "taken out — buyers paying up lift it, writers selling vol press it. OI up + "
                 "IV pressure up = buying; OI up + IV pressure down = writing.") or "premium"
        mins = c2.segmented_control("Time block", list(BLOCKS), default=BLOCK_DEFAULT,
                                    key=f"if_dblk_{code}",
                                    format_func=lambda x: "1 hr" if x == 60 else f"{x} min"
                                    ) or BLOCK_DEFAULT
        if by == "IV" and str(latest.get("e", ""))[:10] == str(latest.get("t", ""))[:10]:
            # 9 Nov 2026 (Nifty weekly expiry): with hours left IV jumps on any tick — the
            # 25,400 call showed +200 vol points of 'pressure' by 15:29. Not a read.
            st.warning("**Expiry day of this contract** — with hours to go its IV jumps on "
                       "every tick (9 Nov: +200 vol points on one strike), so IV pressure is "
                       "not read today. Showing the premium reading instead.")
            by = "premium"
        expiry_day = str(latest.get("e", ""))[:10] == str(latest.get("t", ""))[:10]
        # the table in a closed dropdown (user, 30 Dec 2026). The two buttons stay outside: they also drive the
        # futures row, the grids and the ranking below, and a button that is not drawn loses its pick
        def _strike_table_section():
            box, op = _lazy(st, "📋 Strike table — who is in calls and puts at each strike", f"if_lazy_table_{code}")
            if not op:
                return
            with box:
                chk = None
                if by == "premium":
                    try:
                        dday = dt.date.fromisoformat(str(latest.get("t", ""))[:10])
                        chk = day_check(df, latest, close_base(code, dday, str(latest.get("e", ""))[:10]))
                    except ValueError:
                        chk = None
                tab = drill_table(latest, df, ks, center, by, latest.get("u"), chk, expiry_day)
                dx = "Δ premium" if by != "IV" else "Δ IV"
                cc = st.column_config
                cfg = {}
                for nm in ("Call", "Put"):
                    cfg[f"{nm} OI"] = cc.NumberColumn(f"{nm} OI", format="%,.0f")
                    cfg[f"{nm} ΔOI"] = cc.NumberColumn(f"{nm} ΔOI", format="%+,.0f",
                                                       help="Contracts added (+) or cut (−) since "
                                                            "yesterday's close.")
                    cfg[f"{nm} {dx}"] = cc.NumberColumn(
                        f"{nm} {dx}", format="%+,.2f",
                        help=("Premium change since yesterday's close (₹)." if by != "IV" else
                              "IV pressure since the first reading: the strike's IV change minus "
                              "what the index move alone explains (slide along the smile). Vol "
                              f"points; under {IV_BAND} = unclear."))
                    cfg[f"{nm} volume"] = cc.NumberColumn(f"{nm} volume", format="%,.0f",
                                                          help="Contracts traded today.")
                    cfg[f"{nm} fresh %"] = cc.NumberColumn(
                        f"{nm} fresh %", format="%+.1f%%",
                        help="OI change ÷ volume. Near ±100% = nearly every trade opened (+) or "
                             "closed (−) a position: positional money. Near 0% = heavy trading that "
                             "left positions unchanged: intraday churn, the state means little.")
                cfg["Calls − puts ΔOI"] = cc.NumberColumn("Calls − puts ΔOI", format="%+,.0f")
                for nm in ("Call", "Put"):
                    cfg[f"{nm} IV vs chain"] = cc.NumberColumn(
                        f"{nm} IV vs chain", format="%+.1f",
                        help="This strike's IV move today minus the whole chain's (vol points), with "
                             "the index move's effect taken out. + = paid up here more than elsewhere "
                             "(buyers), − = sold here more than elsewhere (writers).")
                    cfg[f"{nm} check"] = cc.TextColumn(
                        f"{nm} check",
                        help="Does the IV agree with the premium label? ✅ confirmed · ⚠️ IV points the "
                             f"other way · ≈ IV moved under {CHECK_BAND} pts vs the chain (the premium "
                             "move is just the index) · churn = OI change under "
                             f"{CHURN_FRESH:.0%} of the volume.")
                cfg["Strike says (checked)"] = cc.TextColumn(
                    "Strike says (checked)",
                    help="The verdict again, counting only sides whose label the IV confirmed (or "
                         "using the IV's reading where it disagreed). Index-move-only sides count zero.")
                if chk is not None and not tab.empty:
                    # most decision-useful first: strike, verdicts, then the numbers
                    lead = [c for c in ("Strike", "Call state", "Call check", "Put state", "Put check",
                                        "Strike says", "Strike says (checked)") if c in tab.columns]
                    tab = tab[lead + [c for c in tab.columns if c not in lead]]
                st.dataframe(tab, column_config=cfg, hide_index=True, width="stretch")
                with _fold(st, "ℹ️ How to read this table — states, dots, the IV check"):
                    if chk is not None:
                        if expiry_day:
                            st.caption("Expiry day of this contract: IV is not used for the check today.")
                        elif chk.get("common") is not None:
                            cm = chk["common"]
                            st.caption(
                                f"**The check** — IV since {'yesterday’s close' if chk['base'] == 'close' else 'the first reading today'}"
                                f", index effect removed. Whole chain (strikes within ±5%): **{cm:+.1f} vol "
                                "pts** — "
                                + ("options got cheaper everywhere (sellers in charge market-wide)" if cm < -CHECK_BAND
                                   else "options got dearer everywhere (buyers in charge market-wide)" if cm > CHECK_BAND
                                   else "about flat")
                                + ". Each strike is judged AGAINST that: ✅ when its own IV move agrees "
                                "with the premium label, ⚠️ when it points the other way, ≈ when the premium "
                                "label is just the index move. **One IV per strike:** put-call parity ties a "
                                "strike's call and put to the same volatility, so IV says vol was bought or "
                                "sold AT that strike, not through which side — it is pinned on the side whose "
                                "OI grew (11 Nov Bank Nifty 60,600: call +1.0, put +1.1). A consistency check "
                                "on the day's numbers, not a sight of the trades (NSE's chain does not show "
                                "who hit whom).")
                    st.caption("**Calls:** long build-up / short covering = 🟢 bullish, short build-up "
                               "(call writing) / long unwinding = 🔴 bearish. **Puts:** the mirror — put "
                               "writing (short build-up) and put long unwinding are 🟢, put buying (long "
                               "build-up) and put short covering are 🔴. An OI change under "
                               f"{OI_FLOOR:.0%} of the strike's OI = quiet. ★ = the morning's centre strike, "
                               "◀ index = strike nearest the index now.")
        _own_fragment(st, _strike_table_section)

        # states for the WHOLE ladder once (the IV fit runs per reading, not per strike):
        # the alert judges every strike against the ladder's day; the grids show the bucket
        stt_all = strike_states(df, sorted(bmap), mins, by)
        stt = stt_all[stt_all["K"].isin(ks)].reset_index(drop=True)
        if stt.empty:
            st.caption("The block picture appears once a few readings are logged.")
            return
        # found now (the grid marks its cells with ⚡), SHOWN after the tug-of-war bars, where
        # the user reads the day's flow before the per-strike lines (13 Nov 2026)
        al = unusual_blocks(stt_all, mins)
        flagged = set(zip(al["K"], al["side"], al["block"])) if not al.empty else set()
        stt = add_proof(stt, df, mins, expiry_day, by)
        stt["word"] = stt["state"].map(PLAIN_STATE).fillna("")
        # ◀ on the strike nearest the index in EVERY view (grids, day totals, panels, table),
        # so with strikes added toward the index the eye finds the money in each one (user,
        # 23 Nov 2026); one label function, so the grid rows and their sort order never drift
        _, tags = price_note(code, latest, ks, _view_now(st),
                             bool(st.session_state.get("if_view_now"))
                             if hasattr(st, "session_state") else False)
        near_k = next((k for k in tags if k not in _TAG_KEYS), None)
        klab = lambda k: f"{k:,.0f}" + (" ★" if k == center else "") + (" ◀" if k == near_k else "")  # noqa: E731
        stt["strike"] = [klab(k) for k in stt["K"]]
        # lowest strike on top, like the line panels (user, 13 Nov 2026)
        order = [klab(k) for k in sorted(ks)]
        stt["panel"] = stt["side"].map({"CE": "CALLS", "PE": "PUTS"})
        span = "1 hr" if mins == 60 else f"{mins} min"

        # 1) BLOCK BY BLOCK — the main view: index move on top, then calls, then puts, each
        # the full page width so the cells are wide enough for words
        stt["effect"] = np.where(stt["lean"] > 0, "helps the index UP",
                                 np.where(stt["lean"] < 0, "pushes the index DOWN",
                                          "no clear effect"))
        stt["blk"] = pd.to_datetime(stt["block"]).dt.strftime("%H:%M")
        # the block a cell covers, for every tooltip: '13:15–13:30', the first one 'from
        # yesterday's close', the one still filling 'so far' (user asked 13 Nov 2026)
        first_b, last_b = stt["block"].min(), stt["block"].max()
        now_ = _view_now(st)
        running_b = (last_b if str(latest.get("t", ""))[:10] == now_.date().isoformat()
                     and now_ < last_b + pd.Timedelta(minutes=mins) else None)
        stt["span"] = block_span(stt["block"], mins, first_b, running_b).values
        # EVERY block between the first and the last, so a capture gap (laptop asleep) shows
        # as empty columns — an ordinal axis otherwise closes it up silently, and the block
        # after it, which absorbs the whole gap's change, looks like one ordinary block
        b_ts = pd.to_datetime(stt["block"])
        blocks = [x.strftime("%H:%M") for x in
                  pd.date_range(b_ts.min(), b_ts.max(), freq=f"{mins}min")]
        n = len(blocks)
        # what fits in a cell on a laptop-wide page: full words up to ~14 columns (30-min /
        # 1-hr blocks; at 15-min, 25 columns, 'Writers out' ran into its neighbours — 11 Nov
        # 2026), short codes up to ~80 (5-min), colour only beyond
        stt["cell"] = (stt["word"] if n <= 14 else
                       stt["word"].map(SHORT_WORD).fillna("") if n <= 80 else "")
        if flagged:
            hot = [(k, sd, b) in flagged for k, sd, b in zip(stt["K"], stt["side"], stt["block"])]
            stt["cell"] = np.where(hot, "⚡" + stt["cell"].astype(str), stt["cell"])
        st.markdown(f"**Who did what, block by block** — {pick}, {span} blocks from 09:15")
        x_enc = alt.X("blk:O", title=None, sort=blocks, scale=alt.Scale(domain=blocks),
                      axis=alt.Axis(labelAngle=0, labelFontSize=9, labelOverlap=True))
        Y_W = 86          # same label gutter on all charts; fits "25,900 ★ ◀" (23 Nov 2026)
        u = df.groupby("t")["u"].first().dropna()
        ub = u.groupby(block_start(pd.Series(u.index), mins).values).last()
        mv = ub.diff()
        if len(ub):
            # the cells' first block counts OI and premium from yesterday's close, so the
            # gap is in it: the index bar must count from there too, or a gap-up morning
            # shows green cells over a flat bar
            try:
                pc0 = prev_close(code, dt.date.fromisoformat(str(latest.get("t", ""))[:10]))
            except ValueError:
                pc0 = None
            mv.iloc[0] = ub.iloc[0] - (pc0 or latest.get("o") or u.iloc[0])
        idx = pd.DataFrame({"blk": pd.to_datetime(ub.index).strftime("%H:%M"), "pts": mv.values,
                            "u": ub.values,
                            "span": block_span(ub.index, mins, first_b, running_b).values})
        idx = idx[idx["blk"].isin(blocks)]
        idx["dir"] = np.where(idx["pts"] >= 0, "index up", "index down")
        # titles and legend live OUTSIDE the charts: Streamlit fits a chart's title + legend
        # inside its height, which crushed the index bars to nothing and the put rows to half
        # height (11 Nov 2026)
        # HELD in a closed dropdown (user, 16 Dec 2026: not watched); nothing in it runs
        # until opened. It only draws: the futures row and grids below take nothing from it.
        box, op = _lazy(st, "📊 INDEX — points moved in each block, and the level",
                        f"if_lazy_ixbars_{code}")
        if op:
            with box:
                nm = DISPLAY.get(code, code)
                st.markdown("**INDEX** — bars: points moved in each block &nbsp; "
                            f"<span style='color:#ffd54f'>●</span>── {nm} level at each block's end",
                            unsafe_allow_html=True)
                # The first bar holds the overnight gap (13 Nov 2026: −155 on a day whose blocks
                # moved 5-40 points), so left on one scale it crushed every session bar to a sliver
                # (user: "looks very narrow"). Scale on the SESSION blocks, clip the gap bar to the
                # frame and print its value on it; every bar gets its number when the columns allow.
                intra = idx["pts"].iloc[1:].abs().max() if len(idx) > 1 else np.nan
                lim = max(float(np.nan_to_num(intra, nan=0.0)), 10.0) * 1.15
                idx["clip"] = idx["pts"].clip(-lim, lim)
                idx["lbl"] = [f"{v:+,.0f}" for v in idx["pts"]]
                if len(idx) and abs(idx["pts"].iloc[0]) > lim:
                    idx.loc[idx.index[0], "lbl"] = f"gap {idx['pts'].iloc[0]:+,.0f}"
                bars = alt.Chart(idx).mark_bar(clip=True).encode(
                    x=x_enc.axis(None),
                    y=alt.Y("clip:Q", title="index pts", scale=alt.Scale(domain=[-lim, lim]),
                            axis=alt.Axis(format="+,.0f", minExtent=Y_W, maxExtent=Y_W, tickCount=5)),
                    color=alt.Color("dir:N", legend=None,
                                    scale=alt.Scale(domain=["index up", "index down"],
                                                    range=["#1f9d55", "#d64545"])),
                    tooltip=[alt.Tooltip("span:N", title="block"),
                             alt.Tooltip("pts:Q", title="index move", format="+,.1f")])
                layers = [bars]
                if n <= 30:                                    # labels are legible to ~30 columns
                    txt = dict(fontSize=10, fontWeight="bold", color="#e6e6e6")
                    layers.append(alt.Chart(idx[idx["pts"] >= 0]).mark_text(
                        baseline="bottom", dy=-3, **txt).encode(x=x_enc, y="clip:Q", text="lbl:N"))
                    layers.append(alt.Chart(idx[idx["pts"] < 0]).mark_text(
                        baseline="top", dy=3, **txt).encode(x=x_enc, y="clip:Q", text="lbl:N"))
                lv = idx.dropna(subset=["u"]).copy()
                if len(lv) > 1:
                    # The level on its OWN scale, with no axis: a right-hand axis would narrow the plot
                    # and the bars would stop lining up with the grid columns below. The day's high,
                    # low and latest level are printed on their dots instead. The scale is padded so
                    # the line floats in the band's upper part, clear of the zero line.
                    lo, hi = float(lv["u"].min()), float(lv["u"].max())
                    rng = max(hi - lo, 1.0)
                    lsc = alt.Scale(domain=[lo - rng * 1.1, hi + rng * 0.25], nice=False, zero=False)
                    y_u = alt.Y("u:Q", scale=lsc, axis=None, title=None)
                    i_hi, i_lo, i_last = lv["u"].idxmax(), lv["u"].idxmin(), lv.index[-1]
                    lv["tag"] = ""
                    lv.loc[i_lo, "tag"] = f"low {lv.loc[i_lo, 'u']:,.0f}"
                    lv.loc[i_hi, "tag"] = f"high {lv.loc[i_hi, 'u']:,.0f}"
                    if i_last not in (i_hi, i_lo):
                        lv.loc[i_last, "tag"] = f"{lv.loc[i_last, 'u']:,.0f}"
                    tip = [alt.Tooltip("span:N", title="block"),
                           alt.Tooltip("u:Q", title=f"{nm} at the block's last reading", format=",.2f"),
                           alt.Tooltip("pts:Q", title="move in the block", format="+,.1f")]
                    x_ax = x_enc.axis(None)
                    lvl = alt.layer(
                        alt.Chart(lv).mark_line(color="#0e1117", strokeWidth=5, opacity=0.7)
                        .encode(x=x_ax, y=y_u),
                        alt.Chart(lv).mark_line(color="#ffffff", strokeWidth=2).encode(x=x_ax, y=y_u),
                        alt.Chart(lv).mark_point(filled=True, size=40, color="#ffd54f", stroke="#0e1117",
                                                 strokeWidth=1, opacity=1)
                        .encode(x=x_ax, y=y_u, tooltip=tip),
                        alt.Chart(lv[lv["tag"] != ""]).mark_text(
                            dy=-11, fontSize=11, fontWeight="bold", color="#ffd54f")
                        .encode(x=x_ax, y=y_u, text="tag:N"))
                    chart = alt.layer(alt.layer(*layers), lvl).resolve_scale(y="independent")
                else:
                    chart = alt.layer(*layers)
                _show_chart(st, chart.properties(height=220), width="stretch")
                if len(idx) and abs(idx["pts"].iloc[0]) > lim:
                    st.caption(f"The first bar counts from yesterday's close (the gap, "
                               f"{idx['pts'].iloc[0]:+,.0f}) and is cut to the session's scale so the "
                               "other bars stay readable — hover it for the full number.")
        def _fut_row_section():                              # closed dropdown (user, 30 Dec 2026)
            box, op = _lazy(st, "🟩🟥 Index futures — who did what, block by block", f"if_lazy_futrow_{code}")
            if not op:
                return
            with box:
                try:
                    _fut_strip(st, code, fut_rows or [], mins, x_enc, blocks, n, Y_W, first_b,
                               running_b, dt.date.fromisoformat(str(latest.get("t", ""))[:10]))
                except Exception as exc:                     # noqa: BLE001 - never block the grids
                    st.caption(f"Futures row not shown: {type(exc).__name__}: {exc}")
        _own_fragment(st, _fut_row_section)
        if not fut_rows and (latest or {}).get("src") == "fyers":
            st.caption("📈 Index futures: not available for this imported session — the "
                       "source (Tradebot's Fyers capture) has futures prices but no intraday "
                       "futures OI, and drawing build-up / covering without it would invent it.")
        if fut_rows:
            # its own fragment: Window / Chart / Wall view redraw only this chart; shut = not built
            # (user, 29 Dec 2026: page load)
            def _fut_section():
                box, op = _lazy(st, "📈 Index futures — OI through the day (build-up · covering · unwinding)",
                                f"if_lazy_fut_{code}")
                if not op:
                    return
                with box:
                    try:
                        st.markdown("Session:" + session_tag(latest, fut_rows)[2:])
                        sty = _pick(st, st, "seg", f"if_fut_style_{code}", "Chart",
                                    list(FUT_STYLES), FUT_STYLES[0],
                                    help="Candles = one candle per block for price and for OI "
                                         "(wicks from the ~1 minute readings). Line = the OI "
                                         "change as a coloured line, price as a line.") \
                            or FUT_STYLES[0]
                        cw, cb = st.columns([3, 2])
                        win = _pick(st, cw, "seg", f"if_fut_win_{code}", "Window",
                                    list(DRV_WINDOWS), FUT_WINDOWS[0],
                                    help="Today = this session from 09:15. 2 / 3 / 5 sessions or "
                                         "this contract cycle = the sessions joined side by side, "
                                         "OI counted from the close before the first one; the "
                                         "amber dashed jump between two sessions = NSE's official "
                                         "close count replacing the live estimate overnight. Pick "
                                         "a cycle = any monthly contract in the log (expired, "
                                         "running, upcoming), then one, some or all of its "
                                         "sessions.") \
                            or FUT_WINDOWS[0]
                        f_day = dt.date.fromisoformat(str(latest.get("t", ""))[:10])
                        if win == "Today":
                            fm = _blk_pick(st, cb, f"if_fut_blk_{code}_Today", mins, 1)
                            _fut_chart(st, code, fut_rows, fm,
                                       running_at(fut_rows[-1].get("t"), running_b, fm, mins),
                                       f_day, sty)
                        elif win == DRV_PICK:
                            _fut_cycle(st, code, f_day, fut_rows, mins, running_b, sty,
                                       blk_where=cb)
                        else:
                            _fut_window_chart(st, code, f_day, fut_rows, mins, running_b, sty, win,
                                              blk_where=cb)
                    except Exception as exc:                     # noqa: BLE001 - never block the grids
                        st.caption(f"Futures chart not shown: {type(exc).__name__}: {exc}")
            _own_fragment(st, _fut_section)
        ectx = _expiry_ctx(st)
        # CALLS / PUTS grids in a dropdown, closed (user, 10 Dec 2026); fixed label so an
        # opened one stays open across reruns. The index + expiry row between them has a
        # twin above the 📊 ranking, so closing this hides no control.
        # lazy (user, 16 Dec 2026): a closed box no longer builds the two grids. The expiry
        # twin inside re-syncs from the top box whenever it is drawn, so skipping it while
        # shut cannot leave it stale; the twin above the 📊 ranking stays.
        gbox, gop = _lazy(st, "🟩🟥 CALLS / PUTS grids — who moved each strike, block by block",
                          f"if_lazy_grids_{code}")
        if gop:
            with gbox:
                for side, title in (("CE", "CALLS"), ("PE", "PUTS")):
                    d = stt[stt["side"] == side]
                    if side == "PE":
                        # the index level between the two grids: calls above it, puts below
                        _index_expiry_row(st, code, latest, ectx, "_twin")
                    st.markdown(f"**{title}**" + (f" · expiry {ectx['label'](ectx['exp'])}"
                                                  if ectx else ""))
                    _state_grid(st, d, order, x_enc, n, Y_W, 40 * len(ks))
                st.markdown(":green-background[ helps the index UP ] &nbsp; "
                            ":red-background[ pushes the index DOWN ] &nbsp; "
                            ":gray-background[ no clear effect ] &nbsp; **faded = can't tell who** "
                            "(most cells: the colour is then only the premium, i.e. the index)")
                st.caption(
                    "**Buyers in** = new longs (they paid) · **Writers in** = new shorts (they sold the "
                    "option) · **Writers out** = shorts buying back · **Buyers out** = longs selling."
                    + (" Codes: **B+** buyers in · **W+** writers in · **W−** writers out · "
                       "**B−** buyers out." if 14 < n <= 80 else "")
                    + " **Green = helps the index up** (calls: buyers in, writers out; puts: writers "
                    "in, buyers out). '·' = quiet, '?' = unclear. Hover a cell for the numbers. A "
                    "column that turns the index bar's colour on both sides is mostly the candle "
                    f"showing through. **A column is labelled by its start**, like a candle: '13:15' "
                    f"= 13:15–{(dt.datetime(2000, 1, 1, 13, 15) + dt.timedelta(minutes=mins)):%H:%M}, "
                    "the change between the last reading before 13:15 and the last reading in it. "
                    "The 09:15 column counts from yesterday's close; the newest column is 'so far'.")
        _backward_grids(st, df, ks, mins, by, center, order, pick, Y_W, klab, expiry_day)

        # 2) the day added up, per strike
        def _totals_section():
            box, op = _lazy(st, "🧮 Day total per strike and tug of war — who did what, added up", f"if_lazy_totals_{code}")
            if not op:                                       # shut = not built (user, 29 Dec 2026: page load)
                return
            with box:
                st.markdown(f"**Day total per strike** — {pick}")
                # 1) THE DAY IN ONE PICTURE: per strike and side, today's contracts split by who did it
                flow = day_flow(stt)
                if not flow.empty:
                    flow["strike"] = [klab(k) for k in flow["K"]]
                    flow["panel"] = flow["side"].map({"CE": "CALLS", "PE": "PUTS"})
                    net = (flow.groupby(["panel", "strike"])
                           .agg(total=("v", "sum"), net=("signed", "sum")).reset_index())
                    net["lab"] = [("🟢 " if n > 0 else "🔴 " if n < 0 else "⚪ ") + f"net {n:+,.0f}"
                                  for n in net["net"]]
                    # one data frame for every layer (Altair facets need it): the label rides on the
                    # first row of each strike-side
                    flow = flow.merge(net, on=["panel", "strike"], how="left")
                    flow["first"] = ~flow.duplicated(["panel", "strike"])
                    y_enc = alt.Y("strike:N", sort=order, title=None,
                                  axis=alt.Axis(labelFontSize=11, labelFontWeight="bold"))
                    bars = (alt.Chart().mark_bar().encode(
                        y=y_enc, x=alt.X("v:Q", title="contracts", stack="zero",
                                         axis=alt.Axis(format="~s")),
                        color=alt.Color("word:N", title=None,
                                        scale=alt.Scale(domain=list(WHO_COLORS),
                                                        range=list(WHO_COLORS.values())),
                                        legend=alt.Legend(orient="bottom")),
                        order=alt.Order("rank:Q"),
                        tooltip=[alt.Tooltip("panel:N", title="side"), alt.Tooltip("strike:N"),
                                 alt.Tooltip("word:N", title="who"),
                                 alt.Tooltip("v:Q", title="contracts", format=",.0f"),
                                 alt.Tooltip("effect:N", title="for the index")]))
                    labels = (alt.Chart().mark_text(align="left", dx=4, fontSize=10, color="#d0d4da")
                              .transform_filter("datum.first")
                              .encode(y=y_enc, x="total:Q", text="lab:N"))
                    ch = (alt.layer(bars, labels, data=flow).properties(height=34 * len(ks), width=430)
                          .facet(column=alt.Column("panel:N", title=None, sort=["CALLS", "PUTS"],
                                                   header=alt.Header(labelFontSize=13,
                                                                     labelFontWeight="bold"))))
                    _show_chart(st, ch)
                    st.caption(
                        "Each bar = the contracts that changed hands into or out of positions at that "
                        "strike today, split by who: **Buyers in** (new longs) · **Writers in** (new "
                        "shorts — they sold the option) · **Writers out** (shorts buying back) · "
                        "**Buyers out** (longs selling). **Net** = contracts that help the index UP minus "
                        "those that push it DOWN — calls: buyers in + writers out are up; puts: the "
                        "mirror, writers in + buyers out are up.")

                bb = bull_bear(stt)
                if not bb.empty:
                    bb["blk"] = pd.to_datetime(bb["block"]).dt.strftime("%H:%M")
                    bb["span"] = block_span(bb["block"], mins, first_b, running_b).values
                    long = pd.concat([
                        bb.assign(kind="bullish contracts", v=bb["bull"]),
                        bb.assign(kind="bearish contracts", v=-bb["bear"])])
                    last = bb.iloc[-1]
                    st.markdown(f"**Tug of war in {pick}: bullish vs bearish contracts per block**")
                    bars = (alt.Chart(long).mark_bar(opacity=0.85).encode(
                        x=x_enc, y=alt.Y("v:Q", title="contracts", axis=alt.Axis(format="~s")),
                        color=alt.Color("kind:N", title=None,
                                        scale=alt.Scale(domain=["bullish contracts", "bearish contracts"],
                                                        range=["#1f9d55", "#d64545"]),
                                        legend=alt.Legend(orient="bottom")),
                        tooltip=[alt.Tooltip("span:N", title="block"),
                                 alt.Tooltip("bull:Q", title="bullish contracts", format=",.0f"),
                                 alt.Tooltip("bear:Q", title="bearish contracts", format=",.0f"),
                                 alt.Tooltip("net:Q", title="net (bullish − bearish)", format="+,.0f")]))
                    net = (alt.Chart(bb).mark_tick(color="#ffffff", thickness=3, size=28)
                           .encode(x=x_enc, y="net:Q",
                                   tooltip=[alt.Tooltip("net:Q", title="net", format="+,.0f")]))
                    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#888").encode(y="y:Q")
                    _show_chart(st, (bars + zero + net).properties(height=200), width="stretch")
                    st.caption(
                        "Every strike's OI change in the block, sorted by what it does to the index: "
                        "**green up** = call buyers in, call writers out, put writers in, put buyers out; "
                        "**red down** = call writers in, call buyers out, put buyers in, put writers "
                        f"out. White tick = the difference. Last block ({last['blk']}): "
                        f"{last['bull']:,.0f} bullish vs {last['bear']:,.0f} bearish contracts. "
                        "These colours come from the premium, which mostly follows the index: they "
                        "restate where the index went in the block, not who is winning.")
        _own_fragment(st, _totals_section)

        # 📊 ranking and 🏆 record above ⚡ unusual blocks, the index + expiry row above
        # them all (user, 4 Dec 2026)
        _index_expiry_row(st, code, latest, _expiry_ctx(st), "_twin_alerts")
        def _cycle():
            try:
                _cycle_alerts(st, code, stt_all, mins, center, sorted(bmap), latest, df)
            except Exception as exc:                         # noqa: BLE001 - never block the page
                st.caption(f"🏆 Cycle record not shown: {type(exc).__name__}: {exc}")
        # the 🏆 cycle record sits INSIDE the 📊 rank box, at its top (user, 22 Dec 2026); on a
        # quiet day there is no rank box, so it stands alone where it was
        if not _rank_expander(st, code, stt_all, mins, center, bmap, latest, al, df, top=_cycle):
            def _cycle_section():
                box, op = _lazy(st, "🏆 Biggest blocks since the last expiry — cycle record", f"if_lazy_cycle_{code}")
                if op:
                    with box:
                        _cycle()
            _own_fragment(st, _cycle_section)
        # futures then options outlook, each its own box, under the 🏆 same-stage record (user, 21 Dec 2026)
        _fut_outlook_box(st, code, latest, fut_rows)
        _opt_outlook_box(st, code, latest)
        # nine horizons, right under the options one; it replaced the 🧭 F&O trade horizon box (user, 26 Dec 2026)
        _ladder_box(st, code, latest, fut_rows)
        # the 10:00 rest-of-day paper call, right under the horizon table (user, 22 Dec 2026)
        _rod_box(st, code, latest)
        _alerts(st, code, stt_all, mins, center, bmap, latest, al, df, rank=False)
        try:
            _wrong_side(st, code, df, sorted(bmap), expiry_day)
        except Exception as exc:                             # noqa: BLE001 - never block the page
            st.caption(f"↗ Wrong-side strikes not shown: {type(exc).__name__}: {exc}")
        # the index's prev close, open and where it is now, on both per-strike headings, and
        # the strike nearest it tagged in their panel titles (user, 18 Nov 2026)
        px, tags = price_note(code, latest, ks, now_,
                              bool(st.session_state.get("if_view_now"))
                              if hasattr(st, "session_state") else False)
        px = session_tag(latest) + px             # which day + expiry, on every heading
        # its own fragment: its switches redraw only the panels, not the whole page
        def _drv_section():
            box, op = _lazy(st, "🕯 Each strike — calls − puts OI change, and who moved it", f"if_lazy_drv_{code}")
            if op:                                           # shut = not built: it was a third of the page's load
                with box:
                    _drv_panels()

        def _drv_panels():
            try:
                dcw, dcb = st.columns([3, 2])
            except Exception:                                    # noqa: BLE001 - stub / no columns
                dcw = dcb = st
            try:
                dwin = _pick(st, dcw, "seg", f"if_drv_win_{code}", "Window", list(DRV_WINDOWS),
                             FUT_WINDOWS[0],
                             help="Today = this session. 2 / 3 / 5 sessions or this expiry's "
                                  "cycle = the sessions joined, each strike's calls − puts counted "
                                  "from the close before the first one; amber dashed = the "
                                  "overnight jump (NSE's official count replacing the live "
                                  "estimate). Pick a cycle = any expiry cycle in the log, then "
                                  "one, some or all of its sessions.") or FUT_WINDOWS[0]
            except Exception:                                    # noqa: BLE001 - stub / no widgets
                dwin = FUT_WINDOWS[0]
            if dwin == "Today":
                try:
                    _today_since = close_label(code, pd.Timestamp(df["t"].max()).date())
                except Exception:                                # noqa: BLE001 - words only
                    _today_since = "yesterday"
                dm = _blk_pick(st, dcb, f"if_drv_blk_{code}_Today", mins, 1)

                def _cyc(nd_):                                   # calls − puts since the cycle start
                    try:
                        return add_cycle_level(nd_, code, pd.Timestamp(df["t"].max()).date(),
                                               str(latest.get("e", ""))[:10], ks, df)
                    except Exception:                            # noqa: BLE001 - tooltip extra only
                        return nd_
                if dm == mins:
                    _driver_panels(st, _cyc(net_driver(stt)), ks, center, mins, blocks, span,
                                   {(k, b) for k, _, b in flagged}, running_b, px, tags, df, stt,
                                   ix_name=DISPLAY.get(code, code),
                                   since=_today_since)
                else:
                    # the chart's own block size: states re-cut for these strikes only; ⚡ marks
                    # stay with the page's size (they judge the whole ladder at that size)
                    sd = strike_states(df, ks, dm, by)
                    sd = add_proof(sd, df, dm, expiry_day, by) if not sd.empty else sd
                    _driver_panels(st, _cyc(net_driver(sd)), ks, center, dm, [],
                                   "1 hr" if dm == 60 else f"{dm} min", set(),
                                   running_at(df["t"].max() if len(df) else None, running_b, dm,
                                              mins), px, tags, df, sd,
                                   ix_name=DISPLAY.get(code, code),
                                   since=_today_since)
                    st.caption("⚡ unusual marks show only on the page's own Time block "
                               f"({span}); the grids above keep it too.")
            elif dwin == DRV_PICK:
                _driver_cycle(st, code, latest, df, ks, center, mins, running_b, px, tags,
                              blk_where=dcb)
            else:
                _driver_window(st, code, latest, df, ks, center, mins, running_b, px, tags, dwin,
                               blk_where=dcb)
        _own_fragment(st, _drv_section)

        def _net_section():                                  # closed dropdown (user, 30 Dec 2026)
            box, op = _lazy(st, "📊 Each strike — calls − puts OI change, small charts", f"if_lazy_net_{code}")
            if not op:
                return
            with box:
                net = strike_panels(df, ks, "OI change since yesterday", mins)
                if net.empty:
                    st.caption("The charts appear once a few readings are logged.")
                    return
                net = (net.pivot_table(index=["t", "K"], columns="side", values="v")
                       .reindex(columns=["CE", "PE"]))
                net = (net["CE"] - net["PE"]).rename("v").reset_index().dropna()
                net["side"] = "CE"                           # one line per panel
                st.markdown("**Each strike — calls − puts OI change** (above 0 = more calls added)" + px)
                _net_panels(st, net, ks, center, mins, tags)
        _own_fragment(st, _net_section)
        st.caption(
            "⚠️ **Buying or writing — what this data can and cannot tell.** **Premium:** on 9 "
            "Nov 2026 the colour matched the SAME block's index move 91% (Nifty) / 97% (Bank) "
            "— it re-describes the candle. **IV pressure** was tested on Tradebot's archive "
            "(Jun–Nov 2026, 55-86 non-expiry days per index, Best bucket, 15-min blocks): a "
            "block's IV pressure is followed by the OPPOSITE in the next block (rank −0.09 "
            "Nifty, −0.15 Bank, −0.25 Fin, −0.27 Midcap; t −5.7 to −25) — real buying or writing "
            "would carry on, so most of a block's IV move is measurement noise (last-trade "
            "bounce). Read only large, repeated moves. **Trade side** (last price at the ask vs "
            "the bid) was also tested and dropped: no persistence, no agreement with IV. Who "
            "really bought or wrote needs trade-by-trade data, which NSE's chain does not "
            "give. The bucket's bullish − bearish net did NOT forecast the next block on any "
            "index (t −1.4 to +1.5). **Fresh %** (OI change ÷ volume) is the solid number: "
            "only 7-24% of a block's volume becomes positions — the rest is intraday churn. "
            "Description of positioning, not a signal.")


def session_tag(latest: dict, fut_rows: list | None = None) -> str:
    """' · Fri 27 Nov 2026 · options expiry 01 Dec' for the section headings, so a chart says
    which session and expiry it shows (user, 8 Dec 2026: picked 27 Nov, could not tell). With
    fut_rows: the futures heading instead, naming the monthly contracts and, when the option
    expiry on screen is a weekly, that index futures have no weekly (empty when no date)."""
    try:
        day = dt.date.fromisoformat(str(latest.get("t", ""))[:10])
    except ValueError:
        return ""
    try:
        exp = dt.date.fromisoformat(str(latest.get("e", ""))[:10])
    except ValueError:
        exp = None
    out = f" · **{day:%a %d %b %Y}**"
    if fut_rows is None:
        return out + (f" · options expiry **{exp:%d %b}**" if exp else "")
    futs = sorted({e for r in fut_rows for e in (r.get("F") or {})})
    if futs:
        out += " · contracts " + ", ".join(
            f"{dt.date.fromisoformat(e):%d %b}" for e in futs[:2])
    if exp and futs and exp.isoformat() not in futs:
        out += (f" · options expiry {exp:%d %b} is a weekly — index futures are monthly "
                "only, so they show the nearest months")
    return out


def price_note(code: str, latest: dict, ks: list, now, rewound: bool = False) -> tuple:
    """(heading text, {strike: tag}) for the per-strike panels: the index's previous close,
    open and latest level, the latest coloured green above the previous close and red below,
    and ' ◀ now' on the strike nearest the latest level (none when the index left the
    ladder). ★ on the panels is the morning centre, the strike nearest the open."""
    o_, u_ = latest.get("o"), latest.get("u")
    if not u_:
        return "", {}
    nm_ = DISPLAY.get(code, code)
    # 'now' only while the reading is fresh (block boundaries made the running-block test say
    # 'last' on a live page); past days and stale logs say when it was
    try:
        fresh_ = abs(now - pd.Timestamp(latest.get("t"))) <= pd.Timedelta(minutes=5)
    except (TypeError, ValueError):
        fresh_ = False
    # rewound with the timer: the reading is 'fresh' against the rewound clock, but it is
    # not now — say when it was
    when = (f"at {str(latest.get('t', ''))[11:16]}" if rewound else
            "now" if fresh_ else f"last {str(latest.get('t', ''))[11:16]}")
    # change counted from the PREVIOUS close, like the bars (OI since yesterday) and the index
    # metric / brokers
    try:
        day_ = dt.date.fromisoformat(str(latest.get("t", ""))[:10])
    except ValueError:
        day_ = None
    pc_ = prev_close(code, day_) if day_ else None
    if not o_ and day_:
        # after the bell the latest reading is NSE's 15:40 corrected close, which carries no
        # open (18 Nov 2026: 'open' vanished from the heading): the session log's, then DCM's
        try:
            o_ = next((r["o"] for r in chain_log(code, day_, str(latest.get("e", ""))[:10])
                       if r.get("o")), None) or _dcm_open(code, day_)
        except Exception:                                    # noqa: BLE001
            o_ = None
    px = f" · **{nm_}** prev close **{pc_:,.2f}**" if pc_ else f" · **{nm_}**"
    px += f" · open **{o_:,.2f}**" if o_ else ""
    base_ = pc_ or o_
    chg_ = (u_ - base_) if base_ else 0.0
    col_ = "green" if chg_ > 0 else "red" if chg_ < 0 else "gray"
    tail_ = (f" ({chg_:+,.2f}, {(u_ / pc_ - 1) * 100:+.2f}%)" if pc_ else
             f" ({chg_:+,.2f} from the open)" if o_ else "")
    tag_ = "now" if when == "now" else "last" if when.startswith("last") else when
    px += (f" · {when} :{col_}[**{u_:,.2f}**{tail_}] &nbsp; ★ nearest the open · "
           f"◀ nearest the {'current' if tag_ == 'now' else 'latest'} level")
    # the index's level on the two marked panels' titles (user, 15 Dec 2026): ◀ = where it
    # is (and its change since the previous close), ★ = where it opened (and the gap) —
    # "_open" is not a strike: the titles add it after the ★ (see _star_tag)
    tags: dict = {}
    if ks:
        k_now = min(ks, key=lambda k: abs(k - u_))
        step_ = (sorted(ks)[1] - sorted(ks)[0]) if len(ks) > 1 else 0
        if not step_ or abs(k_now - u_) <= step_:
            tags[k_now] = f" ◀ {tag_} {u_:,.2f}"
            if base_:
                # the ◀ panel's change: from YESTERDAY'S CLOSE, as the heading and brokers
                # count it (user, 15 Dec 2026); the open only when the close is unknown
                tags[NOW_D] = chg_
    if o_:
        # the ★ panel: the open level only — no gap figure (user, 15 Dec 2026)
        tags[OPEN_TAG] = f" open {o_:,.2f}"
    return px, tags


OPEN_TAG = "_open"             # price_note's tags key for the ★ panel's opening level
NOW_D, OPEN_D = "_now_d", "_open_d"     # ... and the two changes, coloured in the titles
_TAG_KEYS = (OPEN_TAG, NOW_D, OPEN_D)
UP_TXT, DN_TXT, TITLE_TXT = "#22b864", "#e04848", "#e8eaed"


def _star_segs(k, center, tags: dict) -> list:
    """A strike panel's title as (text, colour) pieces: '25,900', ' ◀ now 25,856.45',
    ' (−75.05)' in red / green (the change since YESTERDAY'S close), and on the open's strike
    ' ★ open 26,017.20' (OPEN_D, a gap figure, only if a caller sets it). colour None = the
    title's own."""
    def d(v):
        return [] if v is None or pd.isna(v) else [
            (f" ({v:+,.2f})".replace("-", "−"), UP_TXT if v > 0 else DN_TXT if v < 0 else None)]
    segs = [(f"{k:,.0f}", None)]
    if k == center:
        segs.append((" ★" + tags.get(OPEN_TAG, ""), None))
        if tags.get(OPEN_TAG):
            segs += d(tags.get(OPEN_D))
    if tags.get(k):
        segs.append((tags[k], None))
        segs += d(tags.get(NOW_D))
    return segs


def _txt_w(s: str, size: float = 12) -> float:
    """Rough px width of bold text at `size` (Source Sans-like): to lay title pieces side by
    side — Vega cannot measure text. Off by a few px at most on a title."""
    w = 0.0
    for ch in s:
        w += (0.25 if ch in " ,.:'" else 0.51 if ch.isdigit() else
              0.53 if ch in "+−-" else 0.85 if ch in "★◀" else 0.48)
    return w * size


def _star_tag(k, center, tags: dict) -> str:
    """A strike panel's title marks as plain text (the pieces of _star_segs joined):
    ' ★ open 26,017.20 +85.70' / ' ◀ now 25,861.95 −155.25'."""
    return "".join(t for t, _ in _star_segs(k, center, tags))[len(f"{k:,.0f}"):]


def _title_layers(segs: list, size: int = 12, d_size: int = 14, gap: float = 5.0):
    """The title above the plot as TWO text marks: the words (all pieces but the last
    coloured one, joined) right-aligned, and the coloured change '(−79.70)' a little bigger
    (d_size), left-aligned a fixed `gap` px after them — so the gap never depends on guessing
    the text's width (the browser's font is narrower than any estimate: 15 Dec 2026 the pieces
    ran into each other); the estimate (_txt_w) only centres the pair. The words come from the
    DATA, so the chart's spec text stays the same when the index moves — a changed spec
    rebuilds the chart and drops the hover (see stable_spec). None when no piece has a colour
    (the plain Vega title does)."""
    import altair as alt
    ci = [i for i, (_, c) in enumerate(segs) if c]
    if not ci:
        return None
    j = ci[-1]
    main = "".join(t for i, (t, _) in enumerate(segs) if i != j).strip()
    dl, col = segs[j][0].strip(), segs[j][1]
    wm, wd = _txt_w(main, size), _txt_w(dl, d_size)
    row = pd.DataFrame([dict(m=main, dl=dl, col=col, off=(wm - wd - gap) / 2)])
    base = alt.Chart(row)
    words = (base.mark_text(align="right", baseline="bottom", fontSize=size, fontWeight="bold",
                            color=TITLE_TXT)
             .encode(text="m:N", x=alt.value({"expr": "width / 2 + datum.off"}),
                     y=alt.value(-6)))
    chg = (base.mark_text(align="left", baseline="bottom", fontSize=d_size, fontWeight="bold")
           .encode(text="dl:N", color=alt.Color("col:N", scale=None, legend=None),
                   x=alt.value({"expr": f"width / 2 + datum.off + {gap:g}"}),
                   y=alt.value(-6)))
    return alt.layer(words, chg)


def hour_end(t) -> pd.Timestamp:
    """The next hour mark on the 09:15 clock after block `t` (10:15, 11:15 ... capped 15:30):
    a live time axis ends THERE, not at the last block, so its spec text holds for an hour
    instead of changing every block — a changed spec rebuilds the chart in the browser and
    drops the crosshair under the pointer (see stable_spec; user, 8 Dec 2026)."""
    t = pd.Timestamp(t)
    open_ = t.normalize() + pd.Timedelta(hours=9, minutes=15)
    close = t.normalize() + pd.Timedelta(hours=15, minutes=30)
    k = max(0, int((t - open_) // pd.Timedelta(hours=1))) + 1
    return min(open_ + k * pd.Timedelta(hours=1), close)


def _clock_ticks(times, minutes: int, most: int) -> list:
    """Axis ticks for a time panel: block starts counted from 09:15 (09:15, 09:30 ...), every
    k-th one so that at most `most` labels are drawn. Local wall-clock DateTimes — the rows
    are naive timestamps, so epoch numbers would shift by the UTC offset."""
    import altair as alt
    ts = pd.to_datetime(pd.Series(list(times))).dropna()
    if ts.empty:
        return []
    day = ts.min().normalize()
    lo = max(ts.min(), day + pd.Timedelta(hours=9, minutes=15))
    first = day + pd.Timedelta(hours=9, minutes=15)
    n0 = int((lo - first) / pd.Timedelta(minutes=minutes))
    marks = []
    x = first + n0 * pd.Timedelta(minutes=minutes)
    while x <= ts.max():
        marks.append(x)
        x += pd.Timedelta(minutes=minutes)
    step = max(1, -(-len(marks) // max(most, 1)))
    return [alt.DateTime(year=int(m.year), month=int(m.month), date=int(m.day),
                         hours=int(m.hour), minutes=int(m.minute)) for m in marks[::step]]


def _net_panels(st, long: pd.DataFrame, strikes: list, center, minutes,
                tags: dict | None = None) -> None:
    import altair as alt
    tags = tags or {}
    lab = lambda k: f"{k:,.0f}" + _star_tag(k, center, tags)  # noqa: E731
    long = long.copy()
    long["strike"] = [lab(k) for k in long["K"]]
    order = [lab(k) for k in sorted(strikes)]
    long["sign"] = np.where(long["v"] >= 0, "calls heavier", "puts heavier")
    area = (alt.Chart(long).mark_bar(opacity=0.85)
            .encode(x=alt.X("t:T", title=None,
                            axis=alt.Axis(format="%H:%M", labelFontSize=9, labelAngle=0,
                                          labelColor="#c9ced6", grid=True, gridOpacity=0.12,
                                          values=_clock_ticks(long["t"], 60, 7) or alt.Undefined)),
                    y=alt.Y("v:Q", title=None, axis=alt.Axis(labelFontSize=9, format="~s")),
                    color=alt.condition("datum.v >= 0", alt.value(CE_COLOR), alt.value(PE_COLOR)),
                    tooltip=[alt.Tooltip("t:T", title="time", format="%H:%M"),
                             alt.Tooltip("K:Q", title="strike", format=",.0f"),
                             alt.Tooltip("v:Q", title="calls − puts", format="+,.0f")]))
    zero = alt.Chart().mark_rule(color="#888").encode(y=alt.datum(0))
    ch = (alt.layer(area, zero, data=long).properties(width=230, height=110)
          .facet(facet=alt.Facet("strike:N", sort=order, title=None,
                                 header=alt.Header(labelFontSize=11, labelFontWeight="bold")),
                 columns=4)
          .resolve_scale(y="independent").resolve_axis(x="independent"))
    _show_chart(st, ch)



def strike_net_wicks(df: pd.DataFrame, nd: pd.DataFrame) -> pd.DataFrame:
    """[K, block, n_hi, n_lo, n_read]: the highest / lowest calls − puts OI change (since
    yesterday) seen at any READING inside each of net_driver's blocks — the per-strike candles'
    wicks — and how many readings that was (a wick from 1-2 readings says little).
    A reading belongs to the latest block that starts at or before it (merge_asof), so this
    holds whether the blocks were counted forward from 09:15 or back from the latest reading.
    Only readings with both sides count (one side missing is not a net figure)."""
    out_cols = ["K", "block", "n_hi", "n_lo", "n_read"]
    if df is None or df.empty or nd.empty or "doi" not in df:
        return pd.DataFrame(columns=out_cols)
    w = (df[df["K"].isin(nd["K"].unique())]
         .pivot_table(index=["t", "K"], columns="side", values="doi", aggfunc="last")
         .reindex(columns=["CE", "PE"]).dropna())
    if w.empty:
        return pd.DataFrame(columns=out_cols)
    r = (w["CE"] - w["PE"]).rename("v").reset_index()
    r["t"] = pd.to_datetime(r["t"])
    b = nd[["K", "block"]].drop_duplicates().copy()
    b["t"] = pd.to_datetime(b["block"])
    r["K"], b["K"] = r["K"].astype(float), b["K"].astype(float)
    m = pd.merge_asof(r.sort_values("t"), b.sort_values("t"), on="t", by="K",
                      direction="backward").dropna(subset=["block"])
    agg = m.groupby(["K", "block"])["v"].agg(n_hi="max", n_lo="min",
                                             n_read="size").reset_index()
    return agg[out_cols]


DRV_SIDE_COLS = {"proof": "why", "d_px": "dpx", "d_iv": "div", "vol": "vol", "fresh": "fresh",
                 "oi": "oi"}


def driver_details(nd: pd.DataFrame, states: pd.DataFrame | None) -> pd.DataFrame:
    """The grid cell's details for BOTH sides on each per-strike block, so hovering a candle
    shows what hovering the CALLS and PUTS grid cells shows: c_why (the grid's 'who?' line),
    c_dpx (premium change ₹), c_div (IV pressure), c_vol, c_fresh, c_oi — and p_* for puts.
    A side with no reading in the block stays blank (NaN / '—'), never zero: no reading is
    not 'nothing traded'."""
    c = nd.copy()
    new = [f"{s}_{v}" for s in ("c", "p") for v in DRV_SIDE_COLS.values()]
    if states is None or states.empty:
        for k in new:
            c[k] = "—" if k.endswith("_why") else np.nan
        return c
    s = states.copy()
    for col in DRV_SIDE_COLS:
        if col not in s:
            s[col] = "" if col == "proof" else np.nan
    s["K"] = s["K"].astype(float)
    c["_K"] = c["K"].astype(float)
    for side, pre in (("CE", "c"), ("PE", "p")):
        w = (s[s["side"] == side][["K", "block", *DRV_SIDE_COLS]]
             .drop_duplicates(["K", "block"], keep="last")
             .rename(columns={"K": "_K", **{k: f"{pre}_{v}" for k, v in DRV_SIDE_COLS.items()}}))
        c = c.drop(columns=[x for x in w.columns if x not in ("_K", "block") and x in c])
        c = c.merge(w, on=["_K", "block"], how="left")
        c[f"{pre}_why"] = c[f"{pre}_why"].replace("", np.nan).fillna("—")
    return c.drop(columns="_K")


def day_oi_text(nd: pd.DataFrame) -> pd.Series:
    """Per block: calls and puts OI added (+) or cut (−) on the block's OWN day, from that
    day's 'yesterday' (official close) to the block's end, with % of yesterday's OI:
      'net +28.5k (calls heavier) · calls +16.8k (+9%) · puts −11.7k (−5%)'
    Blocks of OI change sum exactly to the day's change (strike_states), so it is the dC / dP
    running sum per strike per day; nd must be in time order within each strike. An overnight
    link is not a session ('—', and it adds nothing to the next day). % only where the day's
    base is known and positive (a strike listed today has no yesterday). Needs c_oi / p_oi
    (driver_details) for the %; without them the counts alone."""
    if nd.empty:
        return pd.Series(dtype=object)
    eod = nd["eod"].astype(bool) if "eod" in nd else pd.Series(False, index=nd.index)
    keys = [nd["K"].astype(float)] + ([nd["day"].astype(str)] if "day" in nd else [])
    live = ~eod
    cum, pct = {}, {}
    for side, d_col, o_col in (("c", "dC", "c_oi"), ("p", "dP", "p_oi")):
        dv = pd.to_numeric(nd[d_col], errors="coerce").where(live, 0.0).fillna(0.0)
        cum[side] = dv.groupby(keys).cumsum()
        if o_col in nd:
            # yesterday's OI = OI at a block end − the day's change so far; constant per day,
            # so a block with no reading on this side still gets the day's base
            base = (pd.to_numeric(nd[o_col], errors="coerce") - cum[side]).where(live)
            base = base.groupby(keys).transform("first")
            pct[side] = (cum[side] / base).where(base > 0)
        else:
            pct[side] = pd.Series(np.nan, index=nd.index)

    def one(v, p):
        s = _kfmt(v) or "+0"
        # calls / puts: no dot (user, 13 Dec 2026: colour on the net only); the sign says it
        return s + (f" ({p:+.0%})".replace("-", "−") if pd.notna(p) else "")

    # net = calls' change − puts' change. Its SIGN only says which side added more, so the
    # dot is not the sign (user, 13 Dec 2026: calls 🟢 + puts 🟢 then net 🔴 read as a
    # contradiction) but the POSITION (user, 13 Dec 2026): the candles' own colour rule added
    # up from the day's first block to this one — each block's bullish minus bearish
    # contracts at the strike, both sides, by who did it (put writing / call buying /
    # call short covering / put long unwinding = bullish; the mirror = bearish). 🟢 bullish,
    # 🔴 bearish, ⚪ mixed (under 10% of the contracts moved lean one way) or no reading.
    if "bull" in nd and "moved" in nd:
        bsum = (pd.to_numeric(nd["bull"], errors="coerce").where(live, 0.0).fillna(0.0)
                .groupby(keys).cumsum())
        msum = (pd.to_numeric(nd["moved"], errors="coerce").where(live, 0.0).fillna(0.0)
                .groupby(keys).cumsum())
    else:
        bsum = msum = pd.Series(np.nan, index=nd.index)

    net_text = _net_dot_text

    # the row is titled 'today' (user, 11 Dec 2026): a block of an EARLIER session of a
    # joined window names its own day first, so 'today' never passes for the latest session
    pre = [""] * len(nd)
    if "day" in nd and len(nd):
        dd = nd["day"].astype(str)
        newest = dd.max()
        pre = [("" if x == newest else
                f"{pd.Timestamp(x):%a %d %b} · " if x not in ("", "nan", "None") else "")
               for x in dd]
    out = [("—" if eod.iloc[i] else
            # net first, then calls, puts (user, 15 Dec 2026: the net is the answer)
            pre[i] +
            f"net {net_text(cum['c'].iloc[i] - cum['p'].iloc[i], bsum.iloc[i], msum.iloc[i])} · "
            f"calls {one(cum['c'].iloc[i], pct['c'].iloc[i])} · "
            f"puts {one(cum['p'].iloc[i], pct['p'].iloc[i])}")
           for i in range(len(nd))]
    return pd.Series(out, index=nd.index)


def _net_dot_text(v, b, m) -> str:
    """'🟢 −49.0k (puts heavier · bullish)': v = calls − puts; the dot is the POSITION, not
    the sign (user, 13 Dec 2026) — b = bullish minus bearish contracts by who did it, m =
    contracts moved, both added up over the stretch; ⚪ mixed under a 10% lean; no dot
    without a tally."""
    s_ = _kfmt(v) or "+0"
    side_ = ("even" if pd.isna(v) or abs(v) < 0.5 else
             "calls heavier" if v > 0 else "puts heavier")
    if pd.isna(b) or pd.isna(m) or m <= 0:
        return f"{s_} ({side_})"
    if abs(b) < 0.1 * m:
        return f"⚪ {s_} ({side_} · mixed)"
    return (f"🟢 {s_} ({side_} · bullish)" if b > 0 else
            f"🔴 {s_} ({side_} · bearish)")


def total_oi_text(nd: pd.DataFrame) -> list:
    """Per block, open interest in contracts at the block's end (c_oi / p_oi from
    driver_details), net first (user, 16 Dec 2026):
      'net 🟢 −4.5k (puts heavier · bullish) · calls 29.9k · puts 34.4k'
    net = calls − puts. The dot is the SIGN here (user, 16 Dec 2026), unlike the 'OI ±
    today' dot: the whole open position is mostly writers', so puts heavier = support under
    the strike = 🟢 bullish, calls heavier = a cap = 🔴 bearish; ⚪ mixed when the net is
    under 10% of calls + puts. A reading of where the open position sits, not a forecast.
    '—' on a night link or with no reading."""
    eod = nd["eod"].astype(bool) if "eod" in nd else pd.Series(False, index=nd.index)
    nan = pd.Series(np.nan, index=nd.index)
    c = pd.to_numeric(nd["c_oi"], errors="coerce") if "c_oi" in nd else nan
    p = pd.to_numeric(nd["p_oi"], errors="coerce") if "p_oi" in nd else nan

    def one(v):
        return _kfmt(v).lstrip("+") if pd.notna(v) else "—"

    out = []
    for e, cv, pv in zip(eod, c, p):
        if e or (pd.isna(cv) and pd.isna(pv)):
            out.append("—")
            continue
        cv0, pv0 = (0.0 if pd.isna(cv) else cv), (0.0 if pd.isna(pv) else pv)
        net, tot = cv0 - pv0, cv0 + pv0
        s_ = _kfmt(net) or "+0"
        if pd.isna(cv) or pd.isna(pv) or tot <= 0:
            side = "calls only" if pd.notna(cv) else "puts only"
            txt = f"{s_} ({side})"
        elif abs(net) < 0.1 * tot:
            txt = f"⚪ {s_} ({'calls' if net > 0 else 'puts'} heavier · mixed)" if net \
                else f"⚪ {s_} (even · mixed)"
        elif net > 0:
            txt = f"🔴 {s_} (calls heavier · bearish)"
        else:
            txt = f"🟢 {s_} (puts heavier · bullish)"
        out.append(f"net {txt} · calls {one(cv)} · puts {one(pv)}")
    return out


def _kfmt(v, dec: int = 1) -> str:
    """Compact signed count: 25,722 → −25.7k, 141,266 → 1.41L (lakh), 980 → +980; NaN → ''."""
    if v is None or pd.isna(v):
        return ""
    a, s = abs(float(v)), ("−" if v < 0 else "+")
    if a >= 1e5:
        return f"{s}{a / 1e5:.2f}L"
    if a >= 1e3:
        return f"{s}{a / 1e3:.{dec}f}k"
    return f"{s}{a:.0f}"


WHY_SHORT = (("IV agrees", "✓ IV confirms"),
             ("IV moved under", "IV flat, just the index"),
             ("IV says the opposite", "IV disagrees"),
             ("OI or premium hardly moved", "move too small"),
             ("too early", "still settling"),
             ("a hole in the log", "log gap"),
             ("churn", "churn, not held"),
             ("expiry day after 14:00", "expiry after 14:00"),
             ("no IV to check", "no IV"),
             ("the session's first block", "first block"),
             ("no readings", "no readings"))


def _why_short(p) -> str:
    """The grid's 'who?' proof in a few words: '✓ IV confirms', or why it can't tell."""
    if not isinstance(p, str) or p in ("", "—"):
        return ""
    for k, v in WHY_SHORT:
        if k in p:
            return v
    m = re.search(r"cut (\d+) min (earlier|later)", p)
    if m:
        return f"flips if cut {m.group(1)} min {m.group(2)}"
    return p.removeprefix("can't tell: ")[:40]


def driver_tip_text(nd: pd.DataFrame, candles: bool, since: str = "yesterday",
                    unit: str = "block") -> pd.DataFrame:
    """The per-strike tooltip as ~7 short lines instead of 27 fields:
      block   12:35–12:40 · 25,700 ★
      calls − puts   −92.6k since yesterday · −39.0k this block
      candle O·H·L·C −53.6k · −53.6k · −92.6k · −92.6k          (candles only)
      CALLS   Writers out · OI −25.7k · ₹ +7.45 · vol 1.41L · fresh −18%
      PUTS    Writers in · OI +13.3k · ₹ −3.35 · vol 1.50L · fresh +9%
      who?    both: IV flat, just the index
    IV pressure joins a side's line only when there is one (IV mode); a side with no reading
    says so instead of showing zeros."""
    c = nd.copy()
    g = lambda r, k: r[k] if k in r else np.nan              # noqa: E731

    def side(r, pre, d_col):
        if pd.isna(g(r, f"{pre}_vol")) and pd.isna(g(r, f"{pre}_dpx")):
            return f"no reading in this {unit}"
        word = g(r, f"{pre}_who")
        if not isinstance(word, str):                        # the panel sets *_who; else state
            st_ = g(r, f"{pre}_state")
            word = PLAIN_STATE.get(st_, "") if isinstance(st_, str) else ""
        parts = [word if isinstance(word, str) and word not in ("", "—") else "quiet",
                 f"OI {_kfmt(g(r, d_col))}"]
        if pd.notna(g(r, f"{pre}_dpx")):
            parts.append(f"₹ {g(r, f'{pre}_dpx'):+.2f}".replace("-", "−"))
        if pd.notna(g(r, f"{pre}_div")):
            parts.append(f"IV {g(r, f'{pre}_div'):+.2f}".replace("-", "−"))
        if pd.notna(g(r, f"{pre}_vol")):
            parts.append(f"vol {_kfmt(g(r, f'{pre}_vol')).lstrip('+')}")
        if pd.notna(g(r, f"{pre}_fresh")):
            parts.append(f"fresh {g(r, f'{pre}_fresh'):+.0%}".replace("-", "−"))
        return " · ".join(parts)

    rows = c.to_dict("records")
    c["t_head"] = [f"{r.get('span', '')} · {r.get('strike', '')}" for r in rows]
    # Today view (user, 13 Dec 2026): 'since yesterday' repeated the 'OI ± today' row's net,
    # so calls − puts counts from the CYCLE's start there (cyc_level / cyc_since, see
    # add_cycle_level); joined windows already count from their first session's close
    def net_line(r):
        cl = r.get("cyc_level")
        if cl is not None and pd.notna(cl) and r.get("cyc_since"):
            return (f"{_kfmt(cl)} since {r['cyc_since']} (cycle start) · "
                    f"{_kfmt(r['step'])} this {unit}")
        return f"{_kfmt(r['level'])} since {since} · {_kfmt(r['step'])} this {unit}"
    c["t_net"] = [net_line(r) for r in rows]
    c["t_calls"] = [side(r, "c", "dC") for r in rows]
    c["t_puts"] = [side(r, "p", "dP") for r in rows]
    who = []
    for r in rows:
        a, b = _why_short(g(r, "c_why")), _why_short(g(r, "p_why"))
        who.append(f"both: {a}" if a and a == b else
                   " · ".join(x for x in (a and f"calls: {a}", b and f"puts: {b}") if x) or "—")
    c["t_who"] = who
    if candles:
        # with the reading count: O=H and L=C can be a one-way slide over many readings
        # (25,700, 7 Dec 12:35: six readings, each lower) or just too few readings to swing
        def n_txt(n):
            return "" if n is None or pd.isna(n) else (
                f"  ({int(n)} reading{'s' if int(n) != 1 else ''})")
        c["t_ohlc"] = [" · ".join(_kfmt(r.get(k)) or "—" for k in ("y0", "w_hi", "w_lo", "level"))
                       + n_txt(r.get("n_read")) for r in rows]
    return c


def index_blocks(df: pd.DataFrame | None, mins: int, running=None) -> pd.DataFrame:
    """The index itself, block by block, from the chain readings' spot (u): one candle per
    block on the SAME clock as the per-strike panels (block start = x). open = the previous
    block's close (the first block: its own first reading — yesterday's close is a dashed
    rule, so the opening gap shows as a gap), high / low = the highest / lowest READING in
    the block (~1 minute apart: a spike between two readings is not seen), close = the last
    reading. Columns: block, o, h, l, c, n (readings), up, forming, b_lo / b_hi (a flat body
    keeps a thin visible thickness), xa / xb (the body's edges)."""
    cols = ["block", "o", "h", "l", "c", "n", "dir", "forming", "b_lo", "b_hi", "xa", "xb"]
    if df is None or df.empty or "u" not in df or "t" not in df:
        return pd.DataFrame(columns=cols)
    u = df.groupby("t")["u"].first().dropna().sort_index()
    if u.empty:
        return pd.DataFrame(columns=cols)
    tt = pd.to_datetime(pd.Series(u.index))
    b = block_start(tt, mins).values
    g = pd.DataFrame({"block": b, "u": u.values}).groupby("block", sort=True)["u"]
    out = pd.DataFrame({"first": g.first(), "h": g.max(), "l": g.min(), "c": g.last(),
                        "n": g.size()}).reset_index()
    out["o"] = out["c"].shift().fillna(out["first"])
    out["h"] = np.fmax(out["h"], out["o"])
    out["l"] = np.fmin(out["l"], out["o"])
    out["dir"] = np.where(out["c"] > out["o"], "up",
                          np.where(out["c"] < out["o"], "down", "flat"))
    rng = float(out["h"].max() - out["l"].min()) or 1.0
    eps = rng * FUT_DOJI / 2
    lo_b, hi_b = np.fmin(out["o"], out["c"]), np.fmax(out["o"], out["c"])
    thin = (hi_b - lo_b) < 2 * eps
    mid = (lo_b + hi_b) / 2
    out["b_lo"] = np.where(thin, mid - eps, lo_b)
    out["b_hi"] = np.where(thin, mid + eps, hi_b)
    out["forming"] = (pd.to_datetime(out["block"]) == pd.Timestamp(running)) \
        if running is not None else False
    half = pd.Timedelta(minutes=mins) * FUT_CANDLE_W
    out["block"] = pd.to_datetime(out["block"])
    out["xa"], out["xb"] = out["block"] - half, out["block"] + half
    return out[cols]


def index_window_blocks(reads: pd.DataFrame | None, sessions: list, mins: int,
                        running=None) -> pd.DataFrame:
    """index_blocks for every session of a joined window, placed on the joined axis (see
    _syn): t, span / hm with the date, day. Each session's first candle opens at its own first
    reading, so the overnight gap shows as a gap between two sessions."""
    if reads is None or reads.empty or "t" not in reads:
        return pd.DataFrame()
    slot = syn_slot(mins)
    tt = pd.to_datetime(reads["t"])
    parts = []
    for idx, d in enumerate(sessions):
        sub = reads[tt.dt.date == d]
        ib = index_blocks(sub, mins, running if d == sessions[-1] else None)
        if ib.empty:
            continue
        ib["t"] = [_syn(b, idx, d, slot) for b in ib["block"]]
        half = pd.Timedelta(minutes=mins) * FUT_CANDLE_W
        ib["xa"], ib["xb"] = ib["t"] - half, ib["t"] + half
        ib["span"] = (f"{d:%a %d %b} · "
                      + block_span(ib["block"], mins, ib["block"].min(),
                                   running if d == sessions[-1] else None).astype(str)).values
        ib["hm"] = [f"{d:%d %b} {pd.Timestamp(b):%H:%M}" for b in ib["block"]]
        ib["day"] = d.isoformat()
        parts.append(ib)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _driver_candles(nd: pd.DataFrame, wicks: pd.DataFrame, mins: int,
                    running=None) -> pd.DataFrame:
    """Candle fields on the per-strike frame: open = the previous block's level (y0), close =
    this one, wicks = the swing seen in the readings (never inside the body). A flat body
    keeps a thin visible thickness (per strike's own range: panels have their own scale)."""
    c = nd.copy()
    if len(wicks):
        k = wicks.copy()
        k["K"] = k["K"].astype(float)
        c["_K"] = c["K"].astype(float)
        c = c.merge(k.rename(columns={"K": "_K"}), on=["_K", "block"], how="left") \
            .drop(columns="_K")
    else:
        c["n_hi"], c["n_lo"], c["n_read"] = np.nan, np.nan, np.nan
    if "d_level" in c:
        # joined sessions (strike_window): the line carries on from the window's first close
        # (level = the day's own count + a per-session shift) but the readings count from
        # THAT day's yesterday — shift the wicks the same, or day 2's wicks hung a whole
        # shift away from their bodies (8 Dec 2026: 25,700 +142k above every candle)
        off = (c["level"] - c["d_level"]).fillna(0.0)
        c["n_hi"], c["n_lo"] = c["n_hi"] + off, c["n_lo"] + off
    c["w_hi"] = np.fmax(np.fmax(c["n_hi"], c["y0"]), c["level"])
    c["w_lo"] = np.fmin(np.fmin(c["n_lo"], c["y0"]), c["level"])
    rng = c.groupby("K")["w_hi"].transform("max") - c.groupby("K")["w_lo"].transform("min")
    eps = rng.clip(lower=1.0) * FUT_DOJI / 2
    lo_b, hi_b = np.fmin(c["y0"], c["level"]), np.fmax(c["y0"], c["level"])
    thin = (hi_b - lo_b) < 2 * eps
    mid = (lo_b + hi_b) / 2
    c["b_lo"] = np.where(thin, mid - eps, lo_b)
    c["b_hi"] = np.where(thin, mid + eps, hi_b)
    half = pd.Timedelta(minutes=mins) * FUT_CANDLE_W
    c["xa"], c["xb"] = c["t"] - half, c["t"] + half
    try:
        c["forming"] = (pd.to_datetime(c["block"]) == pd.Timestamp(running)).to_numpy() \
            if running is not None else False
    except Exception:                                        # noqa: BLE001 - odd marker = none
        c["forming"] = False
    c["cand"] = ~c["effect"].isin(["gap in the log", DRV_EOD])
    return c


# ── the per-strike panels over several sessions (user, 8 Dec 2026) ──────────────────────
DRV_EOD = "overnight (EOD count)"
_OPT_DAY_CACHE: dict = {}         # (code, day, expiry) -> frame, finished sessions only
_OPT_STATE_CACHE: dict = {}       # (code, day, expiry, mins, strikes) -> (states, nd, ends)


def opt_sessions(code: str, day: dt.date, expiry: str, window: str) -> list:
    """Sessions (oldest first, ending on `day`) whose chain log holds THIS expiry.
    'This cycle' = since the previous expiry of the index (a weekly cycle is ~5 sessions);
    the other windows = the last N such sessions."""
    days = sorted({d for d in logged_days(code) if d <= day} | {day})
    days = [d for d in days if d == day or expiry in logged_expiries(code, d)]
    if window in FUT_WIN_N:
        return days[-FUT_WIN_N[window]:]
    if window == "This cycle":
        try:
            pe = prev_expiry(code, dt.date.fromisoformat(expiry))
        except ValueError:
            pe = None
        return [d for d in days if pe is None or d > pe]
    return [day]


# ── any expiry cycle, any of its sessions (user, 10 Dec 2026) ───────────────────────────────
DRV_PICK = "Pick a cycle"
DRV_WINDOWS = FUT_WINDOWS + (DRV_PICK,)      # per-strike panels and futures (monthly cycles)


def expiry_cycles(code: str, day: dt.date) -> list:
    """Every expiry the log holds up to `day`, newest first, upcoming ones included (user,
    10 Dec 2026): [{e, sessions, start, upcoming, partial, prev, monthly}].

    sessions = EVERY logged session holding that expiry, up to its expiry day (and `day`):
    NSE's live log keeps the nearest, the next and the month-end contracts, so 22 Dec has
    readings from 9 Dec on and 29 Dec from 26 Nov, long before their own cycles start.
    start = index in sessions of the first one of its OWN cycle (after the previous expiry
    the logs list); the ones before it were logged while it was a later contract. Keeping
    them means a contract never loses days when it turns into the nearest (22 Dec's 9-15
    Dec stay when the 15 Dec cycle ends). upcoming = its cycle has not started by `day`.
    partial = no earlier expiry in the log: the log started inside this cycle. monthly =
    the last expiry of its month among every one the logs list. The Fyers import (Jun-Nov)
    kept the nearest only, so its cycles have no earlier sessions."""
    by_e: dict = {}
    for d in sorted(x for x in logged_days(code) if x <= day):
        for e in logged_expiries(code, d):
            try:
                by_e.setdefault(dt.date.fromisoformat(str(e)[:10]), []).append(d)
            except ValueError:
                pass
    allx = sorted(by_e)
    out = []
    for i, ed in enumerate(allx):
        pe = allx[i - 1] if i else None
        ss = sorted(d for d in set(by_e[ed]) if d <= ed)
        if not ss:
            continue
        start = next((j for j, d in enumerate(ss) if pe is None or d > pe), len(ss))
        # monthly / weekly from EVERY expiry listed (far months included): judged on the
        # cycles alone, 15 Dec looked like December's last when 22 / 29 Dec had none yet
        out.append(dict(e=ed.isoformat(), sessions=ss, start=start, prev=pe,
                        upcoming=start == len(ss) and ed > day, partial=pe is None,
                        monthly=is_monthly(ed, allx)))
    return out[::-1]


def cycle_day(code: str, page_day: dt.date) -> dt.date:
    """The day Pick a cycle counts up to: the newest logged session, also when the page's
    Session box is on an older one. Cut off at the page's session, 22 Dec read 'upcoming'
    with no session of its own while its 16-18 Dec sat in the log (user, 19 Dec 2026)."""
    return max([page_day, *logged_days(code)])


def _past_page_note(st, last: dt.date, page_day: dt.date) -> None:
    """Say it when the picked sessions run past the session the rest of the page shows."""
    if last > page_day:
        st.caption(f"↪ These sessions run to **{last:%a %d %b}**; the rest of the page is on "
                   f"**{page_day:%a %d %b}** (the Session box at the top).")


def _span(ss: list) -> str:
    return f"{ss[0]:%d %b}" if len(ss) == 1 else f"{ss[0]:%d %b}–{ss[-1]:%d %b}"


def cycle_label(c: dict, day: dt.date) -> str:
    """The cycle box's line, e.g. '22 Dec 2026 · weekly · upcoming · 2 sessions logged 09
    Dec–10 Dec' or '15 Dec 2026 · weekly · running · 2 sessions 09 Dec–10 Dec (+5 before)'."""
    ed = dt.date.fromisoformat(c["e"])
    ss, k = c["sessions"], c.get("start", 0)
    own, pre = ss[k:], ss[:k]
    kind = "monthly" if c.get("monthly") else "weekly"
    pl = lambda n: f"{n} session{'s' if n != 1 else ''}"          # noqa: E731
    head = f"{ed:%d %b %Y} · {kind}"
    if not own:
        return (head + (" · upcoming" if c.get("upcoming") else " · own cycle not logged")
                + f" · {pl(len(pre))} logged {_span(pre)}")
    return (head + (" · running" if ed >= day and own[-1] == day else "")
            + f" · {pl(len(own))} {_span(own)}"
            + (f" (+{len(pre)} before)" if pre else "")
            + (" · log starts mid-cycle" if c.get("partial") else ""))


def cycle_ladder(df: pd.DataFrame | None, n: int, step: float | None = None) -> tuple:
    """(strikes, centre, last level) for a past cycle: the n listed strikes with both a call
    and a put nearest the index's LAST reading of the session — today's ladder would sit
    hundreds of points away from where an old cycle traded. centre (★) = the strike nearest
    the session's FIRST reading, as on the page."""
    if df is None or df.empty or "u" not in df:
        return [], None, None
    u = df["u"].dropna()
    if u.empty:
        return [], None, None
    sides = df.dropna(subset=["oi"]).groupby("K")["side"].nunique()
    both = sorted(float(k) for k, v in sides.items() if v == 2)
    if not both:
        return [], None, None
    last = float(u.iloc[-1])
    # on the page's gap (Nifty's 100s, where the OI sits — not the listed 50s): grid()
    # falls back to every listed strike when fewer than 3 sit on that grid
    both = grid(both, step)
    ks = sorted(sorted(both, key=lambda k: (abs(k - last), k))[:max(n, 1)])
    centre = min(ks, key=lambda k: abs(k - float(u.iloc[0])))
    return ks, centre, last


def page_gap(ks: list, code: str) -> float:
    """The gap of the ladder on screen (its smallest step), else the index's default grid."""
    d = sorted({float(k) for k in ks or []})
    gaps = [b - a for a, b in zip(d, d[1:]) if b > a]
    return float(min(gaps)) if gaps else float(GRID_DEFAULT.get(code, 100))


CYC_GAP_PAGE = "page"


def cycle_gap_options(listed: float | None) -> list:
    """Strike gaps the cycle box offers: the page's, the listed grid, and the round grids
    wider than the listed one (Bank Nifty is listed every 100: no 50 / 100)."""
    return [CYC_GAP_PAGE, "listed"] + [g for g in (50, 100, 200, 500)
                                       if not listed or g > listed]


def _cycle_auto_window(n: int) -> str:
    """The window whose automatic block size fits n joined sessions."""
    return ("Today" if n <= 1 else "3 sessions" if n <= 3 else "5 sessions" if n <= 6
            else "This cycle")


def _driver_cycle(st, code: str, latest: dict, df: pd.DataFrame, ks: list, center,
                  page_mins: int, running_b, px: str, tags: dict, blk_where=None) -> None:
    """Window = Pick a cycle: a box of every expiry in the log (upcoming ones included), then
    which of its sessions (one, a few, all), drawn like the joined windows (user, 10 Dec
    2026)."""
    try:
        day = dt.date.fromisoformat(str(latest.get("t", ""))[:10])
    except ValueError:
        return
    page_day, day = day, cycle_day(code, day)
    cyc = expiry_cycles(code, day)
    if not cyc:
        st.caption("No expiry cycle in this index's log yet.")
        return
    labs = {c["e"]: cycle_label(c, day) for c in cyc}
    page_e = str(latest.get("e", ""))[:10]
    try:
        cc, cg, cs = st.columns([2, 1.3, 2.7])
    except Exception:                                        # noqa: BLE001 - stub / no columns
        cc = cg = cs = st
    try:
        e = _pick(st, cc, "select", f"if_drv_cyc_{code}", "Cycle (expiry)", list(labs),
                  page_e if page_e in labs else cyc[0]["e"], format_func=labs.get,
                  help="Every expiry this index's log holds, newest first — upcoming ones "
                       "too. A cycle = the sessions after the previous expiry up to this "
                       "one's expiry day: Nifty's weekly ~5 (fewer in a holiday week), "
                       "Bank / Fin / Midcap monthly ~20. The log keeps the nearest, the next "
                       "and the month-end contracts, so an UPCOMING expiry shows the sessions "
                       "logged so far while it was a later contract ('+N before' on the "
                       "others). Expiries NSE lists but the log does not keep (e.g. a weekly "
                       "two weeks out) have no readings and are not offered. Sessions the "
                       "log missed are not in the count.") or cyc[0]["e"]
    except Exception:                                        # noqa: BLE001 - stub / no widgets
        e = page_e if page_e in labs else cyc[0]["e"]
    if e not in labs:
        e = cyc[0]["e"]
    cy = next(c for c in cyc if c["e"] == e)
    ss, k0 = cy["sessions"], min(cy.get("start", 0), len(cy["sessions"]))
    # default: the cycle's own sessions; an upcoming contract (none yet): all it has
    d0 = ss[k0] if k0 < len(ss) else ss[0]
    lab = (lambda d: f"S{ss.index(d) - k0 + 1} · {d:%a %d %b}" if ss.index(d) >= k0
           else f"before · {d:%a %d %b}")
    sess = [d for d in ss if d >= d0]
    if len(ss) > 1:
        try:
            a, b = cs.select_slider(
                "Sessions", options=ss, value=(d0, ss[-1]),
                # count, cycle start and last day in the key: a running cycle gains sessions,
                # and a remembered range must never point outside the options
                key=f"if_drv_cycs_{code}_{e}_{len(ss)}_{k0}_{ss[-1]:%Y%m%d}",
                format_func=lab,
                help="Drag both ends: one session (both on the same day), a few, or all. "
                     "S1 = the first logged session of this expiry's own cycle (after the "
                     "previous expiry). 'before' = sessions logged while it was still a "
                     "later contract (the log keeps the nearest, the next and the month-end "
                     "expiries) — an upcoming expiry has only these.")
            sess = [d for d in ss if min(a, b) <= d <= max(a, b)]
        except Exception:                                    # noqa: BLE001 - stub / no widgets
            pass
    sess = sess or list(ss)
    _past_page_note(st, sess[-1], page_day)
    if cy.get("upcoming"):
        st.caption(f"⏭ **Upcoming expiry** — its own cycle starts after "
                   f"{cy['prev']:%d %b}" if cy.get("prev") else "⏭ **Upcoming expiry**")
    # sessions the log missed in the range shown, by DCM's calendar (None: unreadable →
    # quiet). From the previous expiry when the range starts at the cycle's S1.
    lo = (cy["prev"] if cy.get("prev") and k0 < len(ss) and sess[0] == ss[k0]
          else sess[0] - dt.timedelta(days=1))
    try:
        cal = trading_days(code, lo, sess[-1] + dt.timedelta(days=1))
    except Exception:                                        # noqa: BLE001 - extra, never block
        cal = None
    miss = [d for d in (cal or []) if d not in ss]
    if miss:
        st.caption(f"Not in the log in this range ({len(miss)} of {len(cal)} sessions): "
                   + ", ".join(f"{d:%a %d %b}" for d in miss)
                   + " — the overnight link spans them.")
    sess = sess or list(ss)
    # the strike gap (user, 11 Dec 2026: an old cycle came out on Nifty's listed 50s): by
    # default the page's own gap (100 = where the OI sits); the listed grid or a round one
    # on request. The options follow THIS cycle's listed spacing at its money.
    pg = page_gap(ks, code)
    fr = _opt_day_frame(code, sess[-1], e,
                        df if (e == page_e and sess[-1] == page_day) else None, page_day)
    listed = None
    try:
        lb = sorted(float(k) for k, v in fr.dropna(subset=["oi"]).groupby("K")["side"]
                    .nunique().items() if v == 2) if fr is not None and len(fr) else []
        lu = fr["u"].dropna() if fr is not None and "u" in fr else pd.Series(dtype=float)
        listed = listed_step(lb, pick_atm(lb, float(lu.iloc[-1]))) if lb and len(lu) else None
    except Exception:                                        # noqa: BLE001 - spacing is extra
        listed = None
    gopts = cycle_gap_options(listed)
    try:
        gsel = _pick(st, cg, "seg", f"if_drv_cycgap_{code}", "Strike gap", gopts, CYC_GAP_PAGE,
                     format_func=lambda g: f"page ({pg:g})" if g == CYC_GAP_PAGE else
                     (f"listed ({listed:g})" if listed else "listed") if g == "listed"
                     else f"{g:g}",
                     help="Which strikes the panels show for this cycle. page (default) = the "
                          "gap of the ladder on screen — 100 points for Nifty: positions sit "
                          "on the round hundreds (70% of Nifty's OI on half the strikes, 130 "
                          "sessions). listed = every listed strike (Nifty's 50s near the "
                          "money). The same number of strikes either way, centred on the "
                          "index at the last reading of the last session picked.") \
            or CYC_GAP_PAGE
    except Exception:                                        # noqa: BLE001 - stub / no widgets
        gsel = CYC_GAP_PAGE
    gsel = gsel if gsel in gopts else CYC_GAP_PAGE
    step = pg if gsel == CYC_GAP_PAGE else None if gsel == "listed" else float(gsel)
    if e == page_e and gsel == CYC_GAP_PAGE and sess[-1] <= page_day:
        # the expiry on screen on the page's gap: the page's own ladder, ★ and ◀ now
        kk, cen, tg, head = ks, center, tags, px
        if sess[-1] != page_day:
            tg = {}                                          # '◀ now' is today's
    else:
        kk, cen, last = cycle_ladder(fr, len(ks) or 7, step)
        if not kk:
            st.caption(f"No strike with both a call and a put in the {e} log of "
                       f"{sess[-1]:%d %b}.")
            return
        nm = DISPLAY.get(code, code)
        k_last = min(kk, key=lambda k: abs(k - last))
        tg = {k_last: f" ◀ {sess[-1]:%d %b} close"}
        g_now = page_gap(kk, code) if len(kk) > 1 else step
        head = (f" · cycle **{dt.date.fromisoformat(e):%d %b %Y}** · {nm} "
                f"{last:,.2f} at the last reading of {sess[-1]:%a %d %b}"
                + (f" · strikes {g_now:g} pts apart" if g_now else ""))
    _driver_window(st, code, latest, df, kk, cen, page_mins, running_b, head, tg, DRV_PICK,
                   blk_where=blk_where, sess=sess, expiry=e)


def _opt_day_frame(code: str, d: dt.date, expiry: str, today_df, day: dt.date):
    if d == day and today_df is not None:
        return today_df
    key = (code, d, expiry)
    if d < _now().date() and key in _OPT_DAY_CACHE:
        return _OPT_DAY_CACHE[key]
    df = frame(chain_log(code, d, expiry))
    if d < _now().date():
        if len(_OPT_DAY_CACHE) > 24:
            _OPT_DAY_CACHE.clear()
        _OPT_DAY_CACHE[key] = df
    return df


def _net_ends(df: pd.DataFrame, ks: list) -> dict:
    """{K: (calls − puts yesterday's OI, calls − puts OI at the last both-sided reading,
    the same per side)} from a session's readings."""
    out = {}
    w = df[df["K"].isin(ks)].dropna(subset=["oi", "doi"])
    if w.empty:
        return out
    for K, g in w.groupby("K"):
        p = g.pivot_table(index="t", columns="side", values=["oi", "doi"], aggfunc="last")
        if ("oi", "CE") not in p or ("oi", "PE") not in p:
            continue
        p = p.dropna()
        if p.empty:
            continue
        f0, f1 = p.iloc[0], p.iloc[-1]
        base_c = f0[("oi", "CE")] - f0[("doi", "CE")]
        base_p = f0[("oi", "PE")] - f0[("doi", "PE")]
        out[float(K)] = dict(base=base_c - base_p, end=f1[("oi", "CE")] - f1[("oi", "PE")],
                             base_c=base_c, base_p=base_p, end_c=f1[("oi", "CE")],
                             end_p=f1[("oi", "PE")])
    return out


def add_cycle_level(nd: pd.DataFrame, code: str, day: dt.date, expiry: str, ks: list,
                    today_df) -> pd.DataFrame:
    """Today's per-strike rows + cyc_level = calls − puts counted from the close before the
    expiry cycle's first logged session (what 'This cycle' draws), and cyc_since = that close
    ('Tue 08 Dec close (15:30)'). level counts from yesterday's official close, so
      cyc_level = level + (yesterday's official calls − puts − the cycle start's)
    both official 'yesterday' figures (oi − change in OI) from the logs. A strike missing
    from the cycle's first session counts from its own first logged session (its own label);
    a strike in no earlier session, an upcoming cycle (today before its start) or no log:
    no cyc_level, and the tooltip keeps 'since yesterday'. On the cycle's first session the
    two are the same close — the label still says it is the cycle start."""
    out = nd.copy()
    out["cyc_level"], out["cyc_since"] = np.nan, ""
    if nd.empty or today_df is None or len(today_df) == 0 or not expiry:
        return out
    try:
        sess = opt_sessions(code, day, expiry, "This cycle")
    except Exception:                                        # noqa: BLE001 - extra line only
        return out
    if not sess or sess[-1] != day:
        return out                                           # cycle not started yet
    now_ = _net_ends(today_df, ks)
    first: dict = {}                                         # K -> (session, base)
    for d in sess[:-1]:
        need = [k for k in now_ if k not in first]
        if not need:
            break
        try:
            e0 = _net_ends(_opt_day_frame(code, d, expiry, today_df, day), need)
        except Exception:                                    # noqa: BLE001 - a missing log
            continue
        for k, v in e0.items():
            first.setdefault(float(k), (d, v["base"]))
    if len(sess) == 1:                                       # today IS the cycle's first session
        first = {k: (day, v["base"]) for k, v in now_.items()}
    labels: dict = {}
    for i, r in out.iterrows():
        k = float(r["K"])
        if k not in first or k not in now_:
            continue
        d0, b0 = first[k]
        if d0 not in labels:
            try:
                labels[d0] = close_label(code, d0)
            except Exception:                                # noqa: BLE001 - words only
                labels[d0] = f"{d0:%a %d %b} open"
        out.at[i, "cyc_level"] = float(r["level"]) + (now_[k]["base"] - b0)
        out.at[i, "cyc_since"] = labels[d0]
    return out


def strike_window(code: str, day: dt.date, expiry: str, ks: list, mins: int, sessions: list,
                  today_df=None, running=None) -> tuple:
    """Per strike, calls − puts over several sessions joined: (nd, states, reads).

    nd = net_driver rows of every session, with level / y0 counted from the close before the
    strike's first session in the window (that session's 'yesterday's OI'), t / t0 on the
    joined axis (see _syn), span / hm with the date, eod = False; plus one eod = True row per
    strike per night: from the last live calls − puts to the next session's official
    'yesterday' figure — NSE's count replacing the live estimate (live option OI ran ~13%
    high on Nifty's nearest expiry, 30 Nov 2026), not trading. A strike not in a session's
    log skips that session (the next night link spans it). states / reads = every session's
    strike_states and readings stacked, for the tooltips and the wicks."""
    slot = syn_slot(mins)
    parts, sts, rds = [], [], []
    anchor, last = {}, {}                       # K -> anchor base; K -> (t, level, ends, day)
    for idx, d in enumerate(sessions):
        df = _opt_day_frame(code, d, expiry, today_df, day)
        if df is None or df.empty:
            continue
        ck = (code, d, expiry, mins, tuple(ks))
        # the page's own readings may be rewound by the ⏱ timer: never in or from the cache
        done = d < _now().date() and not (d == day and today_df is not None)
        if done and ck in _OPT_STATE_CACHE:
            stt, nd, ends = _OPT_STATE_CACHE[ck]     # a finished session never changes
        else:
            stt = strike_states(df, ks, mins, "premium")
            if stt.empty:
                continue
            stt = add_proof(stt, df, mins, expiry == d.isoformat(), "premium")
            nd, ends = net_driver(stt), _net_ends(df, ks)
            if done:
                if len(_OPT_STATE_CACHE) > 64:
                    _OPT_STATE_CACHE.clear()
                _OPT_STATE_CACHE[ck] = (stt, nd, ends)
        nd = nd[nd["K"].astype(float).isin(list(ends))].copy()
        if nd.empty:
            continue
        nd["K"] = nd["K"].astype(float)
        nd = nd.sort_values(["K", "block"])
        nd["day"] = d.isoformat()
        nd["d_level"] = nd["level"]
        nd["eod"] = False
        rb = running if d == sessions[-1] else None
        out = []
        for K, g in nd.groupby("K"):
            e = ends[K]
            anchor.setdefault(K, e["base"])
            shift = e["base"] - anchor[K]
            g = g.copy()
            g["level"] = g["level"] + shift
            t = [_syn(b, idx, d, slot) for b in g["block"]]
            g["t"] = t
            g["t0"] = [t[0] - pd.Timedelta(minutes=mins)] + t[:-1]
            g["y0"] = [shift] + list(g["level"].iloc[:-1])
            if K in last:
                pt, plev, pe, pd_ = last[K]
                corr = e["base"] - pe["end"]
                miss = int(np.busday_count(pd_ + dt.timedelta(days=1), d))
                out.append(dict(
                    K=K, block=pd.NaT, t0=pt, t=g["t0"].iloc[0], y0=plev, level=shift,
                    step=corr, dC=e["base_c"] - pe["end_c"], dP=e["base_p"] - pe["end_p"],
                    side="", state=None, lean=0, code="", c_state=None, p_state=None,
                    day=d.isoformat(), d_level=np.nan, eod=True,
                    span=f"{pd_:%a %d %b} last reading → {d:%a %d %b} open",
                    hm=f"{d:%d %b} night", eodlab=f"EOD {_kc(corr)}",
                    eodnote=((f"{miss} weekday(s) between not logged (or holidays) · "
                              if miss > 0 else "")
                             + "official close count minus the last live reading — NSE's "
                               "count replacing the live estimate, not trading")))
            g["span"] = (f"{d:%a %d %b} · "
                         + block_span(g["block"], mins, g["block"].min(), rb).astype(str)).values
            g["hm"] = [f"{d:%d %b} {pd.Timestamp(b):%H:%M}" for b in g["block"]]
            g["eodlab"], g["eodnote"] = "", ""
            last[K] = (g["t"].iloc[-1], float(g["level"].iloc[-1]), e, d)
            out.append(g)
        parts.append(pd.concat([pd.DataFrame([o]) if isinstance(o, dict) else o for o in out],
                               ignore_index=True))
        sts.append(stt)
        rds.append(df[df["K"].isin(ks)])
    if not parts:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    nd = pd.concat(parts, ignore_index=True)
    return nd, pd.concat(sts, ignore_index=True), pd.concat(rds, ignore_index=True)


def _driver_window(st, code: str, latest: dict, df: pd.DataFrame, ks: list, center,
                   page_mins: int, running_b, px: str, tags: dict, window: str,
                   blk_where=None, sess: list | None = None,
                   expiry: str | None = None) -> None:
    """The per-strike panels over several sessions of the expiry on screen. blk_where = where
    the chart's own Time block picker goes (None: the window's auto size). sess / expiry =
    Pick a cycle's choice (any cycle in the log, one session or more)."""
    page_e = str(latest.get("e", ""))[:10]
    expiry = expiry or page_e
    try:
        day = dt.date.fromisoformat(str(latest.get("t", ""))[:10])
    except ValueError:
        return
    picked = window == DRV_PICK
    if sess is None:
        sess = opt_sessions(code, day, expiry, window)
    # a weekly cycle is ~5 sessions: 30 min blocks, as '5 sessions'; a monthly one 1 hr
    auto_w = (_cycle_auto_window(len(sess)) if picked else
              "5 sessions" if window == "This cycle" and len(sess) <= 6 else window)
    mins = fut_win_mins(auto_w, page_mins)
    if blk_where is not None:
        mins = _blk_pick(st, blk_where, f"if_drv_blk_{code}_{window}", mins, len(sess))
    if len(sess) < (1 if picked else 2):
        st.markdown("**Each strike — calls − puts OI change, and who moved it**" + px)
        st.caption(f"Only {len(sess)} logged session of the {expiry} expiry in this window — "
                   "pick Today, or a longer window.")
        return
    # the page's readings belong to the expiry on screen only: another cycle's sessions,
    # today's included, are read from its own log, and have no running block on this page
    # (sessions past the page's: all from the log — the page's readings may be rewound)
    same = expiry == page_e and sess[-1] <= day
    rb = None
    if same and running_b is not None and sess[-1] == day and len(df):
        rb = block_start(pd.Series([pd.Timestamp(df["t"].max())]), mins).iloc[0]
    nd, states, reads = strike_window(code, day, expiry, ks, mins, sess,
                                      df if same else None, rb)
    if nd.empty:
        st.caption("No strike of this ladder in the earlier sessions' logs.")
        return
    slot = syn_slot(mins)
    lo = SYN0 - pd.Timedelta(minutes=2 * mins)
    hi = SYN0 + pd.Timedelta(minutes=(len(sess) - 1) * slot + SESSION_MIN + 2 * mins)
    import altair as alt
    xs = alt.Scale(domain=[alt.DateTime(year=v.year, month=v.month, date=v.day, hours=v.hour,
                                        minutes=v.minute) for v in (lo, hi)])
    x_axis = _syn_axis([(d, None) for d in sess], mins)
    since = close_label(code, sess[0])
    span = f"{mins} min" if mins < 60 else "1 hr"
    try:
        ix = index_window_blocks(reads, sess, mins, rb)
    except Exception:                                        # noqa: BLE001 - the line is extra
        ix = None
    _driver_panels(st, nd, ks, center, mins, [], span, set(), rb, px, tags, reads, states,
                   win=dict(xs=xs, x_axis=x_axis, window=window, since=since, ix=ix,
                            bounds=day_bounds(len(sess), mins)),
                   ix_name=DISPLAY.get(code, code))
    st.caption(
        f"**{len(sess)} session{'s' if len(sess) != 1 else ''} of the {expiry} expiry "
        f"{'joined' if len(sess) > 1 else 'shown'}** ({sess[0]:%d %b} – "
        f"{sess[-1]:%d %b}), {span} blocks, nights cut out. Each strike's line counts calls − "
        f"puts from {since} (each strike from its own first session in the window), so it "
        "carries on day to day. **Amber dashed = overnight**: the next session's official "
        "'yesterday' calls − puts minus the last live reading. Options do not trade after "
        "15:30: it is NSE's count replacing the live estimate (live option OI has run HIGH on "
        "the nearest expiry), plus anything the log missed — not positions closed at night. "
        + ("Strikes = the ladder on screen today; on earlier sessions they sat elsewhere "
           "against the index." if same else
           f"Strikes = the {len(ks)} with both a call and a put nearest the index at the last "
           f"reading of {sess[-1]:%d %b} (this cycle's money, not today's ladder).")
        + (" 'This cycle' = since the index's previous expiry." if window == "This cycle"
           else "")
        + (" ⚡ unusual marks are today-only and not shown here." ))


DRV_Y_W, DRV_Y_W_R = 46, 52          # strike panels' left (OI) / right (index) axis widths
# strike panel heights, both views (user, 16 Dec 2026: 'vertically a little squeezed'; were
# 260 / 210 with a legend under each — the legend is now one key by the Wall view button)
DRV_H_C, DRV_H_L = 340, 280
# VOLUME UNDER EACH STRIKE PANEL (user, 18 Dec 2026): the OI / PCR marks keep the top 80% of
# the plot, the block's calls + puts traded volume is a bar strip in the bottom 18% — one
# panel, one hover, the same time axis. Scaled to the panel's own biggest block (a strike
# near the money trades 10x a far one; a shared scale would flatten the far ones).
DRV_PLOT_SHARE, DRV_VOL_SHARE = 0.80, 0.18


def _vfmt(v) -> str:
    """Unsigned compact count for volume: 1,234 → 1.2k, 141,266 → 1.41L; NaN → '—'."""
    return "—" if v is None or pd.isna(v) else _kfmt(abs(float(v))).lstrip("+")


def add_block_volume(nd: pd.DataFrame) -> pd.DataFrame:
    """v_tot (calls + puts contracts traded in the block, from c_vol / p_vol) and its hover
    text t_vol. A side with no reading counts as unknown, not zero: both unknown = no bar;
    an overnight link is not a block (no bar)."""
    c = nd.copy()
    cv = pd.to_numeric(c["c_vol"], errors="coerce") if "c_vol" in c else pd.Series(np.nan, index=c.index)
    pv = pd.to_numeric(c["p_vol"], errors="coerce") if "p_vol" in c else pd.Series(np.nan, index=c.index)
    tot = cv.fillna(0.0) + pv.fillna(0.0)
    tot[cv.isna() & pv.isna()] = np.nan
    if "eod" in c:
        tot[c["eod"].astype(bool)] = np.nan
    c["v_tot"] = tot
    c["t_vol"] = [("—" if pd.isna(t) else f"{_vfmt(t)} · calls {_vfmt(a)} · puts {_vfmt(b)}")
                  for t, a, b in zip(tot, cv, pv)]
    return c


def _vol_layer(x_lo: str, x_hi: str, xs_d, x_axis, color, tip, data=None):
    """The volume strip: bars from 0 up to the block's volume ÷ the panel's biggest, in the
    plot's bottom DRV_VOL_SHARE (its own hidden y scale; the spec text is the same for every
    strike, the data does the scaling)."""
    import altair as alt
    vs = alt.Scale(domain=[0, 1], range=[{"expr": "height"},
                                         {"expr": f"height * {1 - DRV_VOL_SHARE:g}"}])
    return ((alt.Chart() if data is None else alt.Chart(data))
            .transform_filter("isValid(datum.v_tot) && datum.v_tot > 0")
            .transform_joinaggregate(v_max="max(v_tot)")
            .transform_calculate(v_n="datum.v_tot / datum.v_max")
            .mark_bar(opacity=0.5)
            .encode(x=alt.X(f"{x_lo}:T", title=None, axis=x_axis, scale=xs_d), x2=f"{x_hi}:T",
                    y=alt.Y("v_n:Q", title=None, scale=vs, axis=None), y2=alt.datum(0),
                    color=color, tooltip=tip))

# WALL VIEW (user, 12 Dec 2026: "full screen opens one chart — open at least four and
# scroll to the rest"). Streamlit's full screen enlarges ONE element and has no full-screen
# container, so the grid's own container is pinned over the whole window instead: same
# charts, same hover, 2 a row, the page scrolls inside it; the button stays on top (sticky).
# IN THE BROWSER ONLY (user, 16 Dec 2026: 'still so much time when I turn it on'): it was a
# Streamlit toggle, and a toggle reruns Python — Streamlit never lets that rerun cut into a
# running redraw, so the click waited behind the page's full redraw on each new reading
# (6-30 s, once 116 s in draw_times.log) before the 2-3 s section redraw even began. Now a
# plain button sets a class on the page's <body> (kept per tab in sessionStorage, so new
# readings and reloads keep it) and CSS pins the box: no Python, opens at once. Charts keep
# their normal height and legend (the browser only widens them); Esc or the button closes.
WALL_CSS = """<style>
body.{c} .st-key-{k} {{position:fixed !important; inset:0; z-index:1000100; background:#0e1117;
  overflow-y:auto; overflow-x:hidden; padding:8px 28px 24px 28px; width:100vw !important;
  max-width:100vw !important;}}
body.{c} .st-key-{k} > div:first-child {{position:sticky; top:0; z-index:5;
  background:#0e1117; padding:6px 0 4px 0;}}
/* the hover box (vega-tooltip, z-index 1000) sat UNDER the pinned grid: lift it above */
body.{c} #vg-tooltip-element, body.{c} .vg-tooltip {{z-index:1000300 !important;}}
.ifw-bar {{display:flex; flex-wrap:wrap; align-items:center; gap:4px 0;}}
.ifw-key {{font-size:0.85rem; color:#c9ced6; margin-left:14px; white-space:nowrap;}}
.ifw-key i {{display:inline-block; width:16px; height:0; border-top:3px solid;
  vertical-align:middle; margin-right:5px;}}
.ifw-btn {{background:transparent; color:inherit; font:inherit; font-size:0.95rem;
  border:1px solid rgba(250,250,250,0.2); border-radius:0.5rem; padding:0.3rem 0.8rem;
  cursor:pointer;}}
.ifw-btn:hover {{border-color:#ff4b4b; color:#ff4b4b;}}
.ifw-btn .ifw-off {{display:none;}}
body.{c} .ifw-for-{c} {{background:#ff4b4b; border-color:#ff4b4b; color:#fff;}}
body.{c} .ifw-for-{c} .ifw-on {{display:none;}}
body.{c} .ifw-for-{c} .ifw-off {{display:inline;}}
</style>"""

# one page-wide click / Esc handler (installed once a page load), and this box's class put
# back from sessionStorage when the element mounts (a reload, a new tab state)
WALL_JS = """<script>
(function () {{
  var B = document.body;
  if (!window.__ifwInit) {{
    window.__ifwInit = 1;
    var save = function (c, on) {{
      try {{ on ? sessionStorage.setItem(c, "1") : sessionStorage.removeItem(c); }} catch (e) {{}}
    }};
    document.addEventListener("click", function (e) {{
      var b = e.target.closest && e.target.closest(".ifw-btn");
      if (!b) return;
      var f = Array.prototype.slice.call(b.classList).filter(function (x) {{
        return x.indexOf("ifw-for-") === 0; }})[0];
      if (!f) return;
      var c = f.slice(8);
      var on = !B.classList.contains(c);
      Array.prototype.slice.call(B.classList).forEach(function (x) {{
        if (x.indexOf("ifw-") === 0 && x !== c) {{ B.classList.remove(x); save(x, false); }}
      }});
      B.classList.toggle(c, on); save(c, on);
    }});
    document.addEventListener("keydown", function (e) {{
      if (e.key !== "Escape") return;
      Array.prototype.slice.call(B.classList).forEach(function (x) {{
        if (x.indexOf("ifw-") === 0) {{ B.classList.remove(x); save(x, false); }}
      }});
    }});
  }}
  try {{ if (sessionStorage.getItem("{c}")) B.classList.add("{c}"); }} catch (e) {{}}
}})();
</script>"""


def _wall_key(items) -> str:
    """The grid's ONE colour key as html (user, 16 Dec 2026: the legend under every panel
    took the plot's room): (label, colour[, dashed]) items."""
    import html as _h
    return "".join(
        f'<span class="ifw-key"><i style="border-top-color:{c};'
        f'{"border-top-style:dashed;" if d else ""}"></i>{_h.escape(t)}</span>'
        for t, c, *rest in items for d in [bool(rest and rest[0])])


def _wall_box(st, base_key: str,
              label: str = "Wall view: fill the screen, 2 strikes a row, scroll for the rest",
              legend=()):
    """(container, False) for a grid: the grid goes in the container, and a button at its
    top pins it over the window IN THE BROWSER (see WALL_CSS) — Python never knows, hence
    False, and the charts are drawn the same either way. A stand-in without containers / html
    (tests) gets (nullcontext, False)."""
    if not (hasattr(st, "container") and hasattr(st, "html")):
        return contextlib.nullcontext(), False
    k = re.sub(r"[^A-Za-z0-9_-]", "_", f"{base_key}_wall_{chart_salt()}")
    # the body class outlives a new date / expiry (no salt): Wall view stays as it was
    c = "ifw-" + re.sub(r"[^A-Za-z0-9_-]", "_", base_key)
    try:
        box = st.container(key=f"{k}_box")
        with box:
            st.html(WALL_CSS.format(k=f"{k}_box", c=c) + '<div class="ifw-bar">'
                    + f'<button class="ifw-btn ifw-for-{c}" title="Opens at once, in the '
                      'browser. Stays on through new readings; Esc or this button closes it. '
                      'F11 hides the browser\'s bars too.">'
                      f'<span class="ifw-on">⛶ {label}</span>'
                      '<span class="ifw-off">✕ Close Wall view (Esc)</span></button>'
                    + _wall_key(legend) + "</div>" + WALL_JS.format(c=c),
                    unsafe_allow_javascript=True)
        return box, False
    except Exception:                                        # noqa: BLE001 - never lose the grid
        return contextlib.nullcontext(), False


def _driver_panels(st, nd: pd.DataFrame, ks: list, center, mins: int, blocks: list,
                   span: str, flagged: set | None = None, running=None, px: str = "",
                   tags: dict | None = None, reads: pd.DataFrame | None = None,
                   states: pd.DataFrame | None = None, win: dict | None = None,
                   ix_name: str = "index", since: str | None = None) -> None:
    """Calls − puts OI change per strike. Each block is one SEGMENT of the line, coloured by
    what that block's change did to the index (both sides counted); only the three biggest
    moves per strike are labelled with who drove them.
    win = several sessions joined (strike_window's nd: t / t0 / y0 / span / hm given, eod
    rows = the overnight links) with its axis: {x_axis, xs, window, since}."""
    import altair as alt
    tags = tags or {}
    # OI based (the change, who moved it) or PCR based (put OI ÷ call OI) — user, 16 Dec 2026
    try:
        kind = _pick(st, st, "seg", "if_drv_kind", "Chart type", list(DRV_KINDS),
                     DRV_KINDS[0],
                     help="OI based = calls − puts OI CHANGE per strike and who moved it. "
                          "PCR based = put OI ÷ call OI per strike (the open position), "
                          "plus the whole ladder. Same windows, candles / line, overnight "
                          "links and index line.") or DRV_KINDS[0]
    except Exception:                                        # noqa: BLE001 - stub / no widgets
        kind = DRV_KINDS[0]
    pcr = kind == DRV_KINDS[1]
    if not pcr:
        st.markdown(f"**Each strike — calls − puts OI change, and who moved it** ({span} "
                    "blocks)" + px)
    if nd.empty:
        st.caption("Not enough logged readings yet.")
        return
    try:
        style = _pick(st, st, "seg", "if_drv_style", "Chart", list(FUT_STYLES), FUT_STYLES[0],
                      help="Candles = one candle per block per strike (wicks from the "
                           "readings: ~1 min for the nearest expiry and the one on "
                           "screen, 3 min for others). Line = the coloured line.") or FUT_STYLES[0]
    except Exception:                                        # noqa: BLE001 - stub / no widgets
        style = "Line"
    candles = style == "Candles"
    if win is None:
        nd = nd.sort_values(["K", "block"]).copy()
        nd["t"] = pd.to_datetime(nd["block"])
        nd["eod"] = False
    else:
        nd = nd.sort_values(["K", "t"]).reset_index(drop=True)
    eod = nd["eod"].astype(bool)
    lab = lambda k: f"{k:,.0f}" + _star_tag(k, center, tags)  # noqa: E731
    nd["strike"] = [lab(k) for k in nd["K"]]
    # lowest strike first, reading left-to-right / top-to-bottom like a price axis
    order = [lab(k) for k in sorted(ks)]
    g = nd.groupby("K")
    # each segment runs from the previous block's level to this block's; the first starts
    # at 0 one block earlier (the count is since yesterday's close)
    if win is None:
        nd["t0"] = g["t"].shift().fillna(nd["t"] - pd.Timedelta(minutes=mins))
        nd["y0"] = g["level"].shift().fillna(0.0)
    gap = ((nd["t"] - nd["t0"]) > pd.Timedelta(minutes=mins)) & ~eod
    # an overnight link is not a block: never the strike's 'biggest move', never labelled
    nd["absstep"] = nd["step"].abs().where(~eod, 0.0)
    # colour only the moves that matter (≥10% of the strike's biggest block): a colour flip
    # on every few-hundred-contract wiggle striped the whole line (11 Nov 2026)
    sig = nd["absstep"] >= 0.10 * nd.groupby("K")["absstep"].transform("max")
    nd["effect"] = np.where(gap, "gap in the log",
                            np.where(~sig, "small move",
                                     np.where(nd["lean"] > 0, "helps the index UP",
                                              np.where(nd["lean"] < 0, "pushes the index DOWN",
                                                       "no clear effect"))))
    nd.loc[eod, "effect"] = DRV_EOD
    nd["blk"] = nd["t"].dt.strftime("%H:%M")
    if win is None:
        nd["span"] = block_span(nd["t"], mins, nd["t"].min(), running).values
    if pcr:
        _pcr_panels(st, nd, ks, center, mins, span, running, px, tags, reads, win, ix_name,
                    candles, style, states,
                    win["since"] if win else (since or "yesterday"))
        return
    nd["c_who"] =[PLAIN_STATE.get(x, "—") if isinstance(x, str) else "—" for x in nd["c_state"]]
    nd["p_who"] = [PLAIN_STATE.get(x, "—") if isinstance(x, str) else "—" for x in nd["p_state"]]

    def k_(v):
        a = abs(v)
        return (f"{v / 1e5:+.1f}L" if a >= 1e5 else f"{v / 1e3:+.0f}k" if a >= 1e3
                else f"{v:+.0f}")
    # label up to 3 of the biggest moves per strike, at least 2 blocks apart (labels crowded
    # each other at the open), each saying what the DRIVER did in its own contracts:
    # 'PW+ 29k' = put writers added 29,000 (not the line's −29k step)
    nd["drv"] = np.where(nd["side"] == "CE", nd["dC"], nd["dP"]).astype(float)
    big = nd["absstep"] >= 0.25 * nd.groupby("K")["absstep"].transform("max")
    nd["lab"] = ""
    for K, gk in nd[big & (nd["code"] != "") & ~gap].groupby("K"):
        picked = []
        for ix, r in gk.sort_values("absstep", ascending=False).iterrows():
            if len(picked) == 3:
                break
            if all(abs((r["t"] - q).total_seconds()) > 2 * mins * 60 for q in picked):
                picked.append(r["t"])
                nd.at[ix, "lab"] = r["code"] + " " + k_(abs(r["drv"])).lstrip("+")
    # an unusual block (see unusual_blocks) is always labelled, with a ⚡
    if flagged:
        for ix, r in nd.iterrows():
            if (r["K"], r["block"]) in flagged and r["code"]:
                nd.at[ix, "lab"] = "⚡" + (r["lab"] or r["code"] + " " + k_(abs(r["drv"])).lstrip("+"))
    nd["up"] = nd["step"] >= 0
    if candles:
        try:
            nd = _driver_candles(nd, strike_net_wicks(reads, nd[~eod]), mins, running)
        except Exception:                                    # noqa: BLE001 - no wicks = body only
            nd = _driver_candles(nd, pd.DataFrame(columns=["K", "block", "n_hi", "n_lo",
                                                          "n_read"]),
                                 mins, running)
    step_ = pd.Timedelta(minutes=mins)
    if win is not None:
        xs_d, x_axis = win["xs"], win["x_axis"]
    else:
        # the axis runs to the next hour mark, not the last block: the spec text then holds
        # for the hour and a new reading updates the chart in place (see hour_end)
        t_end = max(hour_end(nd["t"].max()), nd["t"].max() + step_)
        xs_d = alt.Scale(domain=[alt.DateTime(year=v.year, month=v.month, date=v.day,
                                              hours=v.hour, minutes=v.minute)
                                 for v in (nd["t"].min() - step_,
                                           t_end + min(step_, pd.Timedelta(minutes=15)))])
        # block starts as on the grids above (09:15, 09:30 ...), thinned to ~13 labels a panel
        x_axis = alt.Axis(format="%H:%M", labelFontSize=11 if candles else 10, labelAngle=0,
                          labelColor=FUT_AX_COLOR if candles else "#c9ced6", grid=True,
                          gridOpacity=FUT_GRID if candles else 0.12, tickSize=4,
                          values=_clock_ticks([nd["t"].min(), t_end], mins,
                                              9 if candles else 13)
                          or alt.Undefined)
    x = alt.X("t:T", title=None, axis=x_axis, scale=xs_d)
    # the index itself in every panel, on its own right-hand axis (user, 9 Dec 2026): each
    # block's last reading, on the same block clock (joined views: the window's index rows)
    try:
        ixb = win.get("ix") if win is not None else index_blocks(reads, mins, running)
        if ixb is not None and len(ixb):
            ixb = ixb.copy()
            if "t" not in ixb:
                ixb["t"] = pd.to_datetime(ixb["block"])
            ixb = ixb.drop_duplicates("t").set_index("t")
            nd["ix"] = nd["t"].map(ixb["c"]).astype(float)
            nd.loc[eod, "ix"] = np.nan                  # a night link is not a block
    except Exception:                                        # noqa: BLE001 - the line is extra
        pass
    has_ix = "ix" in nd and nd["ix"].notna().any()
    try:
        nd = driver_details(nd, states)
    except Exception:                                        # noqa: BLE001 - details are extra
        nd = driver_details(nd, None)
    # one compact line per idea (27 rows was a wall, 7 Dec 2026): see driver_tip_text
    # Candles: the tooltip says "candle" (user, 11 Dec 2026: clearer than "block" on a
    # candle chart); Line keeps "block" (no candles on screen). The page's Time block
    # picker, grids and alerts keep "block".
    unit = "candle" if candles else "block"
    nd = driver_tip_text(nd, candles, win["since"] if win else (since or "yesterday"), unit)
    try:                                                     # user, 11 Dec 2026
        nd["t_day"] = day_oi_text(nd).values
    except Exception:                                        # noqa: BLE001 - the line is extra
        nd["t_day"] = "—"
    if eod.any():
        # the night links say what they are, in the same tooltip rows
        nd.loc[eod, "t_head"] = nd.loc[eod, "span"] + " · " + nd.loc[eod, "strike"]
        nd.loc[eod, "t_net"] = [f"{_kfmt(v)} overnight: official close − last live reading"
                                for v in nd.loc[eod, "step"]]
        nd.loc[eod, "t_calls"] = [f"OI {_kfmt(v)} overnight" for v in nd.loc[eod, "dC"]]
        nd.loc[eod, "t_puts"] = [f"OI {_kfmt(v)} overnight" for v in nd.loc[eod, "dP"]]
        nd.loc[eod, "t_who"] = nd.loc[eod, "eodnote"]
        if "t_ohlc" in nd:
            nd.loc[eod, "t_ohlc"] = "—"
    tip = [alt.Tooltip("t_head:N", title=unit),
           alt.Tooltip("effect:N", title="effect"),
           alt.Tooltip("t_net:N", title="calls − puts"),
           alt.Tooltip("t_day:N", title=f"OI ± today, up to this {unit}")]
    # no candle O·H·L·C row (user, 15 Dec 2026: the candle itself shows it)
    tip += [alt.Tooltip("t_calls:N", title="CALLS"), alt.Tooltip("t_puts:N", title="PUTS"),
            alt.Tooltip("t_who:N", title="who? (can't tell unless ✓)")]
    if has_ix:
        tip.append(alt.Tooltip("ix:Q", title=f"{ix_name} ({unit} end)", format=",.2f"))
    # total OI at the strike, last row (user, 16 Dec 2026: the chart is the CHANGE in OI;
    # the total itself was nowhere). Contracts at the block's end; a night link has none.
    nd["t_tot"] = total_oi_text(nd)
    tip.append(alt.Tooltip("t_tot:N", title=f"total OI ({unit} end)"))
    nd = add_block_volume(nd)
    tip.append(alt.Tooltip("t_vol:N", title=f"volume this {unit} (bar below)"))
    # headroom for the labels; the top DRV_PLOT_SHARE of the plot (volume strip below)
    ysc = alt.Scale(zero=False, nice=True, padding=22,
                    range=[{"expr": f"height * {DRV_PLOT_SHARE:g}"}, 0])
    y_ax_l = alt.Axis(format="~s", labelFontSize=10)
    y = alt.Y("level:Q", title=None, scale=ysc, axis=y_ax_l)
    seg = alt.Chart().mark_rule(strokeWidth=3, strokeCap="round").encode(
        x=alt.X("t0:T", title=None, axis=x_axis, scale=xs_d), x2="t:T",
        y=alt.Y("y0:Q", title=None, scale=ysc), y2="level:Q",
        tooltip=tip,
        color=(seg_col := alt.Color(
            "effect:N", title=None,
            scale=alt.Scale(domain=["helps the index UP", "pushes the index DOWN",
                                    "small move", "no clear effect",
                                    "gap in the log"] + ([DRV_EOD] if win else []),
                            range=["#22b864", "#e04848", "#8a93a3", "#8a93a3",
                                   "#4a505a"] + ([FUT_EOD_COLOR] if win else [])),
            legend=alt.Legend(orient="bottom"))),
        strokeDash=alt.condition("datum.effect == 'gap in the log' || datum.eod",
                                 alt.value([4, 4]), alt.value([1, 0])))
    end = (alt.Chart().transform_filter("datum.lab != ''")
           .mark_circle(size=70, color="#f2f4f7", stroke="#0e1117", strokeWidth=1.5)
           .encode(x=x, y=y, tooltip=tip))
    lab_up = (alt.Chart().transform_filter("datum.lab != '' && datum.up")
              .mark_text(dy=-15, fontSize=11, fontWeight="bold", color="#f2f4f7")
              .encode(x=x, y=y, text="lab:N"))
    lab_dn = (alt.Chart().transform_filter("datum.lab != '' && !datum.up")
              .mark_text(dy=17, fontSize=11, fontWeight="bold", color="#f2f4f7")
              .encode(x=x, y=y, text="lab:N"))
    zero = alt.Chart().mark_rule(color="#555", strokeDash=[3, 3]).encode(y=alt.datum(0))
    body_layers = [seg]
    if candles:
        y_ax_c = alt.Axis(format="~s", labelFontSize=FUT_AX_FONT, labelColor=FUT_AX_COLOR,
                          tickCount=6, grid=True, gridOpacity=FUT_GRID)
        y = alt.Y("level:Q", title=None, scale=ysc, axis=y_ax_c)
        col = alt.Color("effect:N", title=None, scale=alt.Scale(
            domain=["helps the index UP", "pushes the index DOWN", "small move",
                    "no clear effect", "gap in the log"] + ([DRV_EOD] if win else []),
            range=["#22b864", "#e04848", "#8a93a3", "#8a93a3", "#6b7280"]
            + ([FUT_EOD_COLOR] if win else [])),
            legend=alt.Legend(orient="bottom"))
        op = alt.condition("datum.forming", alt.value(0.45), alt.value(1.0))
        hole = (alt.Chart().transform_filter("!datum.cand")
                .mark_rule(strokeWidth=2, strokeDash=[4, 4])
                .encode(x=alt.X("t0:T", title=None, axis=x_axis, scale=xs_d), x2="t:T",
                        y=alt.Y("y0:Q", title=None, scale=ysc, axis=y_ax_c), y2="level:Q",
                        color=col, tooltip=tip))
        wick = (alt.Chart().transform_filter("datum.cand").mark_rule(strokeWidth=1.5)
                .encode(x=x, y=alt.Y("w_lo:Q", title=None, scale=ysc, axis=y_ax_c),
                        y2="w_hi:Q", color=col, opacity=op, tooltip=tip))
        body = (alt.Chart().transform_filter("datum.cand").mark_bar()
                .encode(x=alt.X("xa:T", title=None, axis=x_axis, scale=xs_d), x2="xb:T",
                        y=alt.Y("b_lo:Q", title=None, scale=ysc, axis=y_ax_c), y2="b_hi:Q",
                        color=col, opacity=op, tooltip=tip))
        body_layers = [hole, wick, body]
        end = end.encode(y=y)
        lab_up, lab_dn = lab_up.encode(y=y), lab_dn.encode(y=y)
    hair = _crosshair(xs_d, x_axis, "level", ysc, y_ax_c if candles else y_ax_l, "+,.0f",
                      tip=tip, when="hm" if win else None, by="strike",
                      keep="!datum.eod" if win else None)
    extra = []
    if win is not None:
        extra = [alt.Chart().transform_filter("datum.eod")
                 .transform_calculate(ym="(datum.y0 + datum.level) / 2")
                 .mark_text(fontSize=10, fontWeight="bold", color=FUT_EOD_COLOR, dx=3,
                            align="left")
                 .encode(x=x, y=alt.Y("ym:Q", title=None, scale=ysc), text="eodlab:N",
                         tooltip=tip)]
    dr = _day_rules(win.get("bounds") if win else None, xs_d, x_axis)
    inner = alt.layer(*([dr] if dr is not None else []), zero, *body_layers, end, lab_up,
                      lab_dn, *extra, *hair)
    if nd["v_tot"].notna().any():
        vol = (_vol_layer("xa", "xb", xs_d, x_axis, col, tip) if candles
               else _vol_layer("t0", "t", xs_d, x_axis, seg_col, tip))
        inner = alt.layer(vol, inner).resolve_scale(y="independent")
    if has_ix:
        # under the candles (the hover bands stay on top), its own scale on the right;
        # straight block-to-block segments (a smoothed curve invents moves between readings).
        # ONE line across a joined window (user, 12 Dec 2026): the sessions now sit back to
        # back, so the overnight gap is one steep segment from the close to the next open
        ix_line = (alt.Chart().transform_filter("isValid(datum.ix)")
                   .mark_line(color=IX_LINE_COLOR, strokeWidth=1.2, opacity=0.55)
                   .encode(x=x, y=alt.Y("ix:Q", title=None,
                                        scale=alt.Scale(zero=False, nice=True, padding=10,
                                                        range=[{"expr": f"height * {DRV_PLOT_SHARE:g}"},
                                                               0]),
                                        axis=alt.Axis(orient="right", format=",.0f",
                                                      labelColor=IX_LINE_COLOR,
                                                      labelFontSize=10, tickCount=5,
                                                      grid=False))))
        inner = alt.layer(ix_line, inner).resolve_scale(y="independent")
    # ONE CHART PER STRIKE, two a row, each fitted to its column (user, 12 Dec 2026): the
    # facet had a fixed 560 px a panel (~1,350 px for two with their axes) — Vega cannot fit a
    # facet to its container, so it ran past the page's edge and full screen showed the
    # overflow with a scroll bar. A single chart is fitted with its axes inside; fixed axis
    # widths keep a block at the same x in both columns, and the x scale is the window's own
    # domain in every panel. Full screen now enlarges one strike. (The crosshair follows the
    # pointer per panel: a hover cannot cross charts.)
    shown = [s_ for s_ in order if (nd["strike"] == s_).any()]
    base_key = f"drv_{style}" + (f"_{win['window']}" if win else "")
    box, _ = _wall_box(st, base_key, legend=[
        ("helps the index UP", "#22b864"), ("pushes the index DOWN", "#e04848"),
        ("small move / no clear effect", "#8a93a3"),
        ("gap in the log", "#6b7280" if candles else "#4a505a", True)]
        + ([(DRV_EOD, FUT_EOD_COLOR, True)] if win else [])
        + ([(f"{ix_name} (right axis)", IX_LINE_COLOR)] if has_ix else [])
        + [("volume: bars at the foot, each panel's own scale", "#8a93a3")])
    hgt = DRV_H_C if candles else DRV_H_L
    specs: dict = {}                                         # one Altair conversion a shape
    with box:
        for r0 in range(0, len(shown), 2):
            try:
                row = st.columns(2)
            except Exception:                                # noqa: BLE001 - stub / no columns
                row = [contextlib.nullcontext(), contextlib.nullcontext()]
            for j, s_ in enumerate(shown[r0:r0 + 2]):
                sub = nd[nd["strike"] == s_]
                K_ = float(sub["K"].iloc[0])
                # the ★ / ◀ panels: their title in coloured pieces drawn from data (the
                # change in red / green right after the level); the Vega title keeps the room
                hl = _title_layers(_star_segs(K_, center, tags))
                hd = _layer_frames(hl)

                def make(sub=sub, s_=s_, hl=hl):
                    body = inner if hl is None else alt.layer(inner, hl)
                    return (body.properties(
                        data=sub, height=hgt,
                        title=alt.TitleParams(s_ if hl is None else "\u00a0", fontSize=12,
                                              fontWeight="bold", anchor="middle"))
                        .configure_axisLeft(minExtent=DRV_Y_W, maxExtent=DRV_Y_W)
                        .configure_axisRight(minExtent=DRV_Y_W_R, maxExtent=DRV_Y_W_R))
                # keyed by style: a new key = a fresh chart in the browser (the Candles / Line
                # switch did not repaint the old one, 6 Dec 2026); and by strike
                with row[j]:
                    # no legend a panel (user, 16 Dec 2026): the room goes to the plot; the
                    # grid's one colour key sits by the Wall view button. A ★ / ◀ panel has
                    # its own title layers: its own shape (see _show_panel)
                    _show_panel(st, specs, "plain" if hl is None else "hl", make, sub, s_,
                                no_legend=True, extra=hd, width="stretch",
                                key=f"{base_key}_{K_:g}")
    if candles:
        st.caption(
            f"**Candles: one per {span} block per strike.** Each candle runs from where calls − "
            "puts stood at the end of the previous block (open) to where it stood at the end "
            "of this one (close): a candle rising = more calls added than puts in the block, "
            "falling = more puts. **Colour is NOT up / down here** — as on the line, it is what "
            "the block did to the index, both sides counted: 🟢 helps it up, 🔴 pushes it "
            "down, grey = a small move. So a red candle rising = call writing; a green candle "
            "falling = put writing. **Wicks = the highest / lowest calls − puts seen at any "
            "reading in the block** (only readings with both sides; ~1 minute apart for the "
            "nearest expiry and the one on screen, 3 minutes for other expiries — hover shows "
            "how many readings a candle has). **No wick (open = high, low = close) over many "
            "readings = a one-way slide**, every reading further than the last (25,700 on "
            "7 Dec, 12:35-12:40: six readings, each lower); over 1-2 readings it only means "
            "too few to see a swing. A long wick with a "
            "small body = contracts added and taken back inside the block — churn, not a "
            "position — **or a provisional print**: live OI is corrected by NSE, and on 15 "
            "sessions (Nifty + Bank Nifty, ATM±8) about 1 visible wick in 5 came from a single "
            "reading that snapped straight back (audit, 7 Dec 2026). So a wick can run short (a "
            "swing between readings is not seen) AND long (one bad print); trust a wick built "
            "over several readings, not one. "
            "Faint = the block still running; dashed = a hole in the log (total known, path "
            "not). Labels as on the line: who drove the biggest moves.")
    st.caption(
        "The line = calls' OI change minus puts' since yesterday's close (above the dashed 0 = "
        "more calls added than puts). **Each piece of the line is one block, coloured by what "
        "that block did to the index**, both sides counted: 🟢 more contracts helping it up "
        "(call buyers in, call writers out, put writers in, put buyers out), 🔴 more pushing "
        "it down; grey = a small move (under 10% of the strike's biggest). A rise is not "
        "bullish by itself — a red rise is call writing. Up to three big moves per strike "
        "are labelled with who drove them and how many contracts THEY added or cut: C/P = "
        "calls/puts, then B+ buyers in · W+ writers in · W− writers out · B− buyers out "
        "(PW+ 29k = put writers added 29,000, which pulls the line down). Hover any piece "
        "for both sides. Own scale per panel; the clock under each panel marks block starts, "
        "the same times as the grids above: the dot over 10:00 is where the line stood at the END of the 10:00 block.")



# ── PCR based chart type (user, 16 Dec 2026) ─────────────────────────────────────────────
# Same panels, windows, candles / line, overnight links and index line as the OI chart;
# the value is the strike's PUT OI ÷ CALL OI (the open position, not the change), plus one
# panel for the whole ladder on screen (sum of puts ÷ sum of calls).
DRV_KINDS = ("OI based", "PCR based")
PCR_ALL = -1.0              # the pseudo-strike of the 'all strikes' panel
PCR_MIN_OI = 100            # contracts a side: under it the ratio is noise (a strike barely
                            # open on one side reads 0.01 or 80) and is left blank
PCR_BULL, PCR_BEAR = 11 / 9, 9 / 11   # = the total-OI row's 10% rule: |C − P| < 10% of C + P
PCR_UP, PCR_DN = "PCR up · puts gaining", "PCR down · calls gaining"


def pcr_of(p, c):
    """put OI ÷ call OI, NaN when either side is under PCR_MIN_OI (or missing)."""
    p = pd.to_numeric(pd.Series(p), errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(pd.Series(c), errors="coerce").to_numpy(dtype=float)
    ok = (c >= PCR_MIN_OI) & (p >= PCR_MIN_OI)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, p / np.where(ok, c, 1.0), np.nan)


def pcr_word(r) -> str:
    """'🟢 1.31 (puts heavier · bullish)' — the open position mostly writers': puts heavier
    = support under the strike, calls heavier = a cap; ⚪ inside 9/11 .. 11/9 (the total-OI
    row's 10% rule). A reading of where the position sits, not a forecast."""
    if r is None or pd.isna(r):
        return "—"
    if r >= PCR_BULL:
        return f"🟢 {r:.2f} (puts heavier · bullish)"
    if r <= PCR_BEAR:
        return f"🔴 {r:.2f} (calls heavier · bearish)"
    return f"⚪ {r:.2f} ({'puts' if r > 1 else 'calls'} heavier · mixed)" if r != 1 \
        else f"⚪ {r:.2f} (even · mixed)"


def _mode(s: pd.Series):
    s = s.dropna()
    return float(s.round(3).mode().iloc[-1]) if len(s) else np.nan


def pcr_frame(nd: pd.DataFrame, reads: pd.DataFrame | None, mins: int) -> tuple:
    """(frame, wicks) for the PCR panels from the OI chart's block skeleton (nd: K, block, t,
    t0, eod [, day, span, hm]) and the readings (t, K, side, oi, doi).

    Per strike and block: close = PCR at the block's last reading with both sides, wicks =
    highest / lowest PCR at any reading in the block, c_oi / p_oi = OI at that reading. Open =
    the previous block's close; a session's first block opens at YESTERDAY'S official PCR
    (each side's OI − change, the most common figure the day served: NSE serves two versions
    early, see settle_all). A night link runs from the last live PCR to the next session's
    official one. A block whose PCR is blank (a side under PCR_MIN_OI) is a hole, the line
    picks up at the next one. PCR_ALL = the ladder: sums over the strikes at readings that
    hold every strike of that session (a reading missing one would jump)."""
    out_cols = ["K", "block", "n_hi", "n_lo", "n_read"]
    if reads is None or len(reads) == 0 or nd.empty or "oi" not in reads:
        return pd.DataFrame(), pd.DataFrame(columns=out_cols)
    ks = nd["K"].astype(float).unique()
    r = reads[reads["K"].astype(float).isin(ks)].copy()
    r["K"], r["t"] = r["K"].astype(float), pd.to_datetime(r["t"])
    w = r.pivot_table(index=["t", "K"], columns="side", values=["oi", "doi"], aggfunc="last")
    w.columns = [f"{'c' if s == 'CE' else 'p'}_{v}" for v, s in w.columns]
    for c in ("c_oi", "p_oi", "c_doi", "p_doi"):
        if c not in w:
            w[c] = np.nan
    w = w.dropna(subset=["c_oi", "p_oi"]).reset_index()
    if w.empty:
        return pd.DataFrame(), pd.DataFrame(columns=out_cols)
    w["date"] = w["t"].dt.date.astype(str)
    w["c_b"], w["p_b"] = w["c_oi"] - w["c_doi"], w["p_oi"] - w["p_doi"]
    base = w.groupby(["K", "date"]).agg(c_b=("c_b", _mode), p_b=("p_b", _mode))
    # the ladder: only readings holding every strike that session holds
    n_k = w.groupby(["date", "t"])["K"].transform("size")
    full = w[n_k == w.assign(n=n_k).groupby("date")["n"].transform("max")]
    a = full.groupby(["date", "t"])[["c_oi", "p_oi"]].sum().reset_index()
    a["K"] = PCR_ALL
    ab = (base.reset_index().merge(full[["K", "date"]].drop_duplicates(), on=["K", "date"])
          .groupby("date")[["c_b", "p_b"]].sum(min_count=1))
    ab.index = pd.MultiIndex.from_product([[PCR_ALL], ab.index], names=["K", "date"])
    base = pd.concat([base, ab])
    base["v"] = pcr_of(base["p_b"], base["c_b"])
    w = pd.concat([w[["t", "K", "date", "c_oi", "p_oi"]], a], ignore_index=True)
    w["v"] = pcr_of(w["p_oi"], w["c_oi"])
    w = w.dropna(subset=["v"])
    # the skeleton: the strikes' own rows, and the ladder on the union of their block times
    keep = [c for c in ("K", "block", "t", "t0", "eod", "day", "span", "hm") if c in nd]
    sk = nd[keep].copy()
    sk["K"] = sk["K"].astype(float)
    allk = sk.drop_duplicates(["t", "eod"]).copy()
    allk["K"] = PCR_ALL
    sk = pd.concat([sk, allk], ignore_index=True)
    sk["eod"] = sk["eod"].astype(bool)
    if "day" not in sk:
        sk["day"] = pd.to_datetime(sk["block"]).dt.date.astype(str)
    b = sk[~sk["eod"]][["K", "block"]].drop_duplicates().copy()
    b["t"] = pd.to_datetime(b["block"])
    m = pd.merge_asof(w.sort_values("t"), b.sort_values("t"), on="t", by="K",
                      direction="backward").dropna(subset=["block"])
    m = m.sort_values("t")
    agg = m.groupby(["K", "block"]).agg(close=("v", "last"), n_hi=("v", "max"),
                                         n_lo=("v", "min"), n_read=("v", "size"),
                                         c_oi=("c_oi", "last"), p_oi=("p_oi", "last"))
    agg = agg.reset_index()
    f_ = sk.merge(agg[["K", "block", "close", "c_oi", "p_oi"]], on=["K", "block"], how="left")
    # by session, the night link first in its (next) session: it shares its time with the
    # previous session's last block, so a sort on time alone put it before that block
    f_ = f_.sort_values(["K", "day", "eod", "t"], ascending=[True, True, False, True]) \
        .reset_index(drop=True)
    bv = base["v"].to_dict()
    y0, lev, bas = [], [], []
    for K, g in f_.groupby("K", sort=False):
        prev = np.nan
        for _, row in g.iterrows():
            bday = bv.get((K, str(row["day"])), np.nan)
            if row["eod"]:
                y0.append(prev)
                lev.append(bday)
                bas.append(bday)
                prev = bday if pd.notna(bday) else prev
                continue
            o = prev if pd.notna(prev) else bday
            y0.append(o)
            lev.append(row["close"])
            bas.append(bday)
            if pd.notna(row["close"]):
                prev = row["close"]
    f_["y0"], f_["level"], f_["base"] = y0, lev, bas
    f_["step"] = f_["level"] - f_["y0"]
    kd = list(zip(f_["K"], f_["day"].astype(str)))
    f_["c_base"] = [base["c_b"].get(k, np.nan) for k in kd]
    f_["p_base"] = [base["p_b"].get(k, np.nan) for k in kd]
    return f_, agg[out_cols]


def pcr_effect(f_: pd.DataFrame, mins: int) -> pd.Series:
    """The colour: PCR up (puts gaining) green, down (calls gaining) red, grey when the step
    is under 10% of the strike's biggest; a hole in the log dashed, a night link amber."""
    eod = f_["eod"].astype(bool)
    gap = ((pd.to_datetime(f_["t"]) - pd.to_datetime(f_["t0"])) > pd.Timedelta(minutes=mins)) \
        & ~eod
    st_ = f_["step"].abs().where(~eod)
    big = st_.groupby(f_["K"]).transform("max")
    sig = st_ >= 0.10 * big
    eff = np.where(gap | f_["level"].isna() | f_["y0"].isna(), "gap in the log",
                   np.where(~sig, "small move",
                            np.where(f_["step"] > 0, PCR_UP,
                                     np.where(f_["step"] < 0, PCR_DN, "small move"))))
    return pd.Series(np.where(eod, DRV_EOD, eff), index=f_.index)


def pcr_tip_text(f_: pd.DataFrame, unit: str) -> pd.DataFrame:
    """The PCR tooltip rows: t_pcr (level, dot, this block's change), t_today (from
    yesterday's official PCR), t_tot (OI at the block end, net first), t_read."""
    c = f_.copy()
    eod = c["eod"].astype(bool)
    c["t_head"] = c["span"].astype(str) + " · " + c["strike"].astype(str)
    mn = lambda x: f"{x:+.2f}".replace("-", "−")  # noqa: E731
    c["t_pcr"] = [("—" if pd.isna(v) else f"{pcr_word(v)} · {mn(s)} this {unit}"
                   if pd.notna(s) else pcr_word(v)) for v, s in zip(c["level"], c["step"])]
    c["t_today"] = [("—" if pd.isna(b) or pd.isna(v) else
                     f"{b:.2f} at yesterday's close → {v:.2f} ({mn(v - b)})")
                    for b, v in zip(c["base"], c["level"])]
    c["t_tot"] = total_oi_text(c)
    c["t_read"] = [f"{int(n)} reading{'s' if n != 1 else ''}" if pd.notna(n) else "—"
                   for n in c.get("n_read", pd.Series(np.nan, index=c.index))]
    if eod.any():
        c.loc[eod, "t_pcr"] = [
            (f"{mn(s)} overnight: official close {v:.2f} − last live {o:.2f}"
             if pd.notna(s) else "—")
            for s, v, o in zip(c.loc[eod, "step"], c.loc[eod, "level"], c.loc[eod, "y0"])]
        c.loc[eod, "t_today"] = "NSE's count replacing the live estimate, not trading"
        c.loc[eod, "t_read"] = "—"
    return c


def _pcr_row_key(df: pd.DataFrame) -> list:
    """A join key that also names the night links (their block is empty): 'b|<block>' or
    'e|<day>' — strike apart."""
    return [(float(k), f"e|{d}" if e else f"b|{pd.Timestamp(b).isoformat()}")
            for k, b, e, d in zip(df["K"], df["block"], df["eod"].astype(bool),
                                  df["day"].astype(str))]


def pcr_oi_rows(f_: pd.DataFrame, nd: pd.DataFrame, states, candles: bool, since: str,
                unit: str) -> pd.DataFrame:
    """The OI chart's own hover rows on the PCR frame (user, 16 Dec 2026: 'tooltip for PCR
    as we developed it on OI'): t_day 'OI ± today', t_calls / t_puts (who, OI, ₹, IV, vol,
    fresh), t_who — built by the same functions as the OI chart, so a strike's numbers match
    it exactly. Night links read as there. The ladder (PCR_ALL) has no single 'who': its rows
    are the summed counts (OI change today from each side's official base, OI change this
    block) and 'sum of the strikes'."""
    c = f_.copy()
    for col in ("t_day", "t_calls", "t_puts", "t_who"):
        c[col] = "—"
    try:
        od = nd.copy()
        if "day" not in od:
            od["day"] = pd.to_datetime(od["block"]).dt.date.astype(str)
        if "strike" not in od:
            od["strike"] = [f"{k:,.0f}" for k in od["K"]]
        if "span" not in od:
            od["span"] = ""
        try:
            od = driver_details(od, states)
        except Exception:                                    # noqa: BLE001 - details are extra
            od = driver_details(od, None)
        od = driver_tip_text(od, candles, since, unit)
        od["t_day"] = day_oi_text(od).values
        oe = od["eod"].astype(bool)
        if oe.any():
            od.loc[oe, "t_calls"] = [f"OI {_kfmt(v)} overnight" for v in od.loc[oe, "dC"]]
            od.loc[oe, "t_puts"] = [f"OI {_kfmt(v)} overnight" for v in od.loc[oe, "dP"]]
            od.loc[oe, "t_who"] = od.loc[oe, "eodnote"] if "eodnote" in od else "—"
            od.loc[oe, "t_day"] = "—"
        m = dict(zip(_pcr_row_key(od), od[["t_day", "t_calls", "t_puts", "t_who"]]
                     .to_dict("records")))
        for i, k in zip(c.index, _pcr_row_key(c)):
            if k in m:
                for col, v in m[k].items():
                    c.at[i, col] = v
        # the block's traded volume, for the strip under the panel (user, 18 Dec 2026)
        vk = [x for x in ("c_vol", "p_vol") if x in od]
        if vk:
            vm = dict(zip(_pcr_row_key(od), od[vk].to_dict("records")))
            for x in vk:
                c[x] = np.nan
            for i, k in zip(c.index, _pcr_row_key(c)):
                if k in vm:
                    for col, v in vm[k].items():
                        c.at[i, col] = v
    except Exception:                                        # noqa: BLE001 - rows are extra
        pass
    if "c_vol" in c and (c["K"] == PCR_ALL).any():
        # the ladder's bar = the strikes' bars summed, block by block
        sk = pd.Series([k[1] for k in _pcr_row_key(c)], index=c.index)
        one_k = c["K"] != PCR_ALL
        a_ = ~one_k
        for x in ("c_vol", "p_vol"):
            if x in c:
                tot = pd.to_numeric(c.loc[one_k, x], errors="coerce").groupby(
                    sk[one_k]).sum(min_count=1)
                c.loc[a_, x] = sk[a_].map(tot).values
    a = c["K"] == PCR_ALL
    if a.any():
        z = c[a].copy()
        live = ~z["eod"].astype(bool)
        dc, dp = z["c_oi"] - z["c_base"], z["p_oi"] - z["p_base"]

        def one(v, b):
            if pd.isna(v):
                return "—"
            return (_kfmt(v) or "+0") + (f" ({v / b:+.0%})".replace("-", "−")
                                         if pd.notna(b) and b > 0 else "")
        z["t_day"] = [("—" if not lv or pd.isna(x) or pd.isna(y) else
                       f"net {_kfmt(x - y) or '+0'} · calls {one(x, cb)} · puts {one(y, pb)}")
                      for lv, x, y, cb, pb in zip(live, dc, dp, z["c_base"], z["p_base"])]
        # this block's change: the previous block's end in the same session (its first
        # block: the session's official base)
        zl = z[live].copy()
        for side_, col in (("c", "t_calls"), ("p", "t_puts")):
            prev = zl.groupby("day")[f"{side_}_oi"].shift()
            prev = prev.fillna(zl[f"{side_}_base"])
            d_ = zl[f"{side_}_oi"] - prev
            z.loc[zl.index, col] = [("—" if pd.isna(v) else f"OI {_kfmt(v) or '+0'} this "
                                     f"{unit} · {_kfmt(o).lstrip('+')} open")
                                    for v, o in zip(d_, zl[f"{side_}_oi"])]
        z.loc[live, "t_who"] = "sum of the strikes — see each strike for who"
        ze = ~live
        if ze.any():
            z.loc[ze, "t_who"] = "official close count minus the last live reading — NSE's " \
                                 "count replacing the live estimate, not trading"
        c.loc[a, ["t_day", "t_calls", "t_puts", "t_who"]] = z[["t_day", "t_calls", "t_puts",
                                                              "t_who"]].values
    return c


def _pcr_panels(st, nd: pd.DataFrame, ks: list, center, mins: int, span: str, running,
                px: str, tags: dict, reads, win: dict | None, ix_name: str,
                candles: bool, style: str, states=None, since: str = "yesterday") -> None:
    """The PCR based chart type: one panel per strike (put OI ÷ call OI) and one for the
    ladder, on the OI chart's own clock, window and overnight links."""
    import altair as alt
    st.markdown(f"**Each strike — PCR (put OI ÷ call OI)** ({span} blocks)" + px)
    f_, wk = pcr_frame(nd, reads, mins)
    if f_.empty or f_["level"].notna().sum() == 0:
        st.caption("No strike on screen has both sides open (≥ "
                   f"{PCR_MIN_OI} contracts a side) in the readings — no PCR to draw.")
        return
    lab = lambda k: (f"All {len(ks)} strikes" if k == PCR_ALL  # noqa: E731
                     else f"{k:,.0f}" + _star_tag(k, center, tags))
    f_["strike"] = [lab(k) for k in f_["K"]]
    if "span" not in f_:
        f_["span"] = block_span(pd.to_datetime(f_["t"]), mins, pd.to_datetime(f_["t"]).min(),
                                running).values
    f_["span"] = f_["span"].fillna("").astype(str)
    eodm = f_["eod"].astype(bool)
    if eodm.any() and "hm" in f_:
        f_.loc[eodm, "span"] = f_.loc[eodm, "span"].where(f_.loc[eodm, "span"] != "", "night")
    f_["effect"] = pcr_effect(f_, mins).values
    f_["up"] = f_["step"] >= 0
    if candles:
        f_ = _driver_candles(f_, wk, mins, running)
    elif len(wk):                    # the hover's reading count, without the wicks
        f_ = f_.merge(wk[["K", "block", "n_read"]], on=["K", "block"], how="left")
    step_ = pd.Timedelta(minutes=mins)
    if win is not None:
        xs_d, x_axis = win["xs"], win["x_axis"]
    else:
        t_end = max(hour_end(f_["t"].max()), f_["t"].max() + step_)
        xs_d = alt.Scale(domain=[alt.DateTime(year=v.year, month=v.month, date=v.day,
                                              hours=v.hour, minutes=v.minute)
                                 for v in (f_["t"].min() - step_,
                                           t_end + min(step_, pd.Timedelta(minutes=15)))])
        x_axis = alt.Axis(format="%H:%M", labelFontSize=11 if candles else 10, labelAngle=0,
                          labelColor=FUT_AX_COLOR if candles else "#c9ced6", grid=True,
                          gridOpacity=FUT_GRID if candles else 0.12, tickSize=4,
                          values=_clock_ticks([f_["t"].min(), t_end], mins,
                                              9 if candles else 13) or alt.Undefined)
    x = alt.X("t:T", title=None, axis=x_axis, scale=xs_d)
    try:
        ixb = win.get("ix") if win is not None else index_blocks(reads, mins, running)
        if ixb is not None and len(ixb):
            ixb = ixb.copy()
            if "t" not in ixb:
                ixb["t"] = pd.to_datetime(ixb["block"])
            ixb = ixb.drop_duplicates("t").set_index("t")
            f_["ix"] = f_["t"].map(ixb["c"]).astype(float)
            f_.loc[eodm, "ix"] = np.nan
    except Exception:                                        # noqa: BLE001 - the line is extra
        pass
    has_ix = "ix" in f_ and f_["ix"].notna().any()
    unit = "candle" if candles else "block"
    f_ = pcr_tip_text(f_, unit)
    f_ = pcr_oi_rows(f_, nd, states, candles, since, unit)
    # the OI chart's rows in PCR terms (user, 16 Dec 2026): no 'OI ± today' / CALLS / PUTS
    # rows here (they are the OI chart's); total OI PCR in place of 'calls − puts', PCR ±
    # today in place of 'OI ± today'
    tip = [alt.Tooltip("t_head:N", title=unit), alt.Tooltip("effect:N", title="effect"),
           alt.Tooltip("t_pcr:N", title=f"total OI PCR ({unit} end)"),
           alt.Tooltip("t_today:N", title=f"PCR ± today (till this {unit})"),
           alt.Tooltip("t_who:N", title="who? (can't tell unless ✓)")]
    if has_ix:
        tip.append(alt.Tooltip("ix:Q", title=f"{ix_name} ({unit} end)", format=",.2f"))
    tip.append(alt.Tooltip("t_tot:N", title=f"total OI ({unit} end)"))
    f_ = add_block_volume(f_)
    tip.append(alt.Tooltip("t_vol:N", title=f"volume this {unit} (bar below)"))
    dom = ["PCR up · puts gaining", "PCR down · calls gaining", "small move",
           "gap in the log"] + ([DRV_EOD] if win else [])
    rng_ = ["#22b864", "#e04848", "#8a93a3", "#6b7280"] + ([FUT_EOD_COLOR] if win else [])
    col = alt.Color("effect:N", title=None, scale=alt.Scale(domain=dom, range=rng_),
                    legend=alt.Legend(orient="bottom"))
    ysc = alt.Scale(zero=False, nice=True, padding=18,      # the top share: volume below
                    range=[{"expr": f"height * {DRV_PLOT_SHARE:g}"}, 0])
    y_ax = (alt.Axis(format=".2f", labelFontSize=FUT_AX_FONT, labelColor=FUT_AX_COLOR,
                     tickCount=6, grid=True, gridOpacity=FUT_GRID) if candles
            else alt.Axis(format=".2f", labelFontSize=10))
    y = alt.Y("level:Q", title=None, scale=ysc, axis=y_ax)
    seg_x = alt.X("t0:T", title=None, axis=x_axis, scale=xs_d)
    seg_y = alt.Y("y0:Q", title=None, scale=ysc, axis=y_ax)
    if candles:
        op = alt.condition("datum.forming", alt.value(0.45), alt.value(1.0))
        layers = [
            alt.Chart().transform_filter("!datum.cand && isValid(datum.y0) && "
                                         "isValid(datum.level)")
            .mark_rule(strokeWidth=2, strokeDash=[4, 4])
            .encode(x=seg_x, x2="t:T", y=seg_y, y2="level:Q", color=col, tooltip=tip),
            alt.Chart().transform_filter("datum.cand && isValid(datum.level)")
            .mark_rule(strokeWidth=1.5)
            .encode(x=x, y=alt.Y("w_lo:Q", title=None, scale=ysc, axis=y_ax), y2="w_hi:Q",
                    color=col, opacity=op, tooltip=tip),
            alt.Chart().transform_filter("datum.cand && isValid(datum.level)").mark_bar()
            .encode(x=alt.X("xa:T", title=None, axis=x_axis, scale=xs_d), x2="xb:T",
                    y=alt.Y("b_lo:Q", title=None, scale=ysc, axis=y_ax), y2="b_hi:Q",
                    color=col, opacity=op, tooltip=tip)]
    else:
        layers = [alt.Chart().transform_filter("isValid(datum.y0) && isValid(datum.level)")
                  .mark_rule(strokeWidth=3, strokeCap="round")
                  .encode(x=seg_x, x2="t:T", y=seg_y, y2="level:Q", color=col, tooltip=tip,
                          strokeDash=alt.condition("datum.effect == 'gap in the log' || "
                                                   "datum.eod", alt.value([4, 4]),
                                                   alt.value([1, 0])))]
    hair = _crosshair(xs_d, x_axis, "level", ysc, y_ax, ".2f", tip=tip,
                      when="hm" if (win and "hm" in f_) else None, by="strike",
                      keep="!datum.eod" if win else None)
    extra = []
    if win is not None:
        extra = [alt.Chart().transform_filter("datum.eod && isValid(datum.step)")
                 .transform_calculate(ym="(datum.y0 + datum.level) / 2",
                                      el="'EOD ' + replace(format(datum.step, '+.2f'), "
                                         "'-', '−')")
                 .mark_text(fontSize=10, fontWeight="bold", color=FUT_EOD_COLOR, dx=3,
                            align="left")
                 .encode(x=x, y=alt.Y("ym:Q", title=None, scale=ysc), text="el:N",
                         tooltip=tip)]
    dr = _day_rules(win.get("bounds") if win else None, xs_d, x_axis)
    vol = (None if not f_["v_tot"].notna().any() else
           _vol_layer("xa", "xb", xs_d, x_axis, col, tip) if candles
           else _vol_layer("t0", "t", xs_d, x_axis, col, tip))
    ix_line = None
    if has_ix:
        ix_line = (alt.Chart().transform_filter("isValid(datum.ix)")
                   .mark_line(color=IX_LINE_COLOR, strokeWidth=1.2, opacity=0.55)
                   .encode(x=x, y=alt.Y("ix:Q", title=None,
                                        scale=alt.Scale(zero=False, nice=True, padding=10,
                                                        range=[{"expr": f"height * {DRV_PLOT_SHARE:g}"},
                                                               0]),
                                        axis=alt.Axis(orient="right", format=",.0f",
                                                      labelColor=IX_LINE_COLOR,
                                                      labelFontSize=10, tickCount=5,
                                                      grid=False))))
    order = [PCR_ALL] + sorted(float(k) for k in ks)
    shown = [k for k in order if (f_["K"] == k).any() and f_.loc[f_["K"] == k, "level"].notna().any()]
    base_key = f"pcr_{style}" + (f"_{win['window']}" if win else "")
    box, _ = _wall_box(st, base_key, legend=list(zip(dom, rng_, [False, False, False, True,
                                                                   True]))
        + [("PCR 1 (dotted, where in range)", "#8a93a3", True)]
        + ([(f"{ix_name} (right axis)", IX_LINE_COLOR)] if ix_line is not None else [])
        + ([("volume: bars at the foot, each panel's own scale", "#8a93a3")]
           if vol is not None else []))
    hgt = DRV_H_C if candles else DRV_H_L
    specs: dict = {}                                         # one Altair conversion a shape
    with box:
        for r0 in range(0, len(shown), 2):
            try:
                row = st.columns(2)
            except Exception:                                # noqa: BLE001 - stub / no columns
                row = [contextlib.nullcontext(), contextlib.nullcontext()]
            for j, K in enumerate(shown[r0:r0 + 2]):
                sub = f_[f_["K"] == K]
                lo_ = np.nanmin(sub[["y0", "level"] + (["w_lo"] if candles else [])].to_numpy(dtype=float))
                hi_ = np.nanmax(sub[["y0", "level"] + (["w_hi"] if candles else [])].to_numpy(dtype=float))
                # the PCR 1 line only where the panel's own range reaches it: a datum rule
                # stretches the scale, and a strike at 0.3 would be squashed flat
                has_one = bool(lo_ <= 1.0 <= hi_)
                hl = (None if K == PCR_ALL else
                      _title_layers(_star_segs(float(K), center, tags)))
                ttl = sub["strike"].iloc[0]
                hd = _layer_frames(hl)

                def make(sub=sub, ttl=ttl, hl=hl, has_one=has_one):
                    one = ([alt.Chart().mark_rule(color="#8a93a3", strokeDash=[2, 3])
                            .encode(y=alt.datum(1.0))] if has_one else [])
                    pcr_l = alt.layer(*([dr] if dr is not None else []), *one, *layers,
                                      *extra, *hair)
                    if vol is not None:
                        pcr_l = alt.layer(vol, pcr_l).resolve_scale(y="independent")
                    inner = (alt.layer(ix_line, pcr_l).resolve_scale(y="independent")
                             if ix_line is not None else pcr_l)
                    body = inner if hl is None else alt.layer(inner, hl)
                    return (body.properties(
                        data=sub, height=hgt,
                        title=alt.TitleParams(ttl if hl is None else "\u00a0", fontSize=12,
                                              fontWeight="bold", anchor="middle"))
                        .configure_axisLeft(minExtent=DRV_Y_W, maxExtent=DRV_Y_W)
                        .configure_axisRight(minExtent=DRV_Y_W_R, maxExtent=DRV_Y_W_R))
                with row[j]:
                    # one Altair conversion per shape (PCR 1 line in / out, title layers)
                    _show_panel(st, specs, (hl is not None, has_one), make, sub, ttl,
                                no_legend=True, extra=hd, width="stretch",
                                key=f"{base_key}_{K:g}")
    st.caption(
        "**PCR = put OI ÷ call OI at the strike** — the whole open position, not the change "
        "(the OI based chart shows the change). **All N strikes** = the ladder's puts ÷ calls "
        "summed (only readings that hold every strike). Over 1 = puts heavier, under 1 = calls "
        "heavier; the dot in the hover reads it as the open position is mostly writers': "
        f"🟢 ≥ {PCR_BULL:.2f} puts heavier · bullish (support under the strike), 🔴 ≤ "
        f"{PCR_BEAR:.2f} calls heavier · bearish (a cap), ⚪ between = mixed — where the "
        "position sits, not a forecast (studies here found PCR follows price, it does not "
        "lead it). **Colour = which way PCR moved in the block**: 🟢 up (puts gaining on "
        "calls), 🔴 down, grey = a step under 10% of the strike's biggest. A session opens "
        "at yesterday's OFFICIAL PCR; **amber = overnight**, NSE's corrected count replacing "
        "the live one. Candle wicks = highest / lowest PCR at any reading in the block. "
        f"**Blank = a side under {PCR_MIN_OI} contracts** (a strike barely open on one side "
        "reads 0.01 or 80 — noise, not a ratio). Strikes far from the index have PCR far "
        "from 1 by nature (out-of-the-money puts below, calls above): read each panel "
        "against its own past, not against 1. On expiry day OI is unwound and PCR swings "
        "on small numbers. Dotted line = PCR 1 (only where the panel reaches it).")


def _bucket_section(st, code: str, latest: dict, first: dict | None, df: pd.DataFrame,
                    strikes: list, center, lot: int | None, move_pct=None,
                    fut_rows: list | None = None, fixed: bool = True) -> dict:
    """Best / Better / Good: table + PCR through the session + calls vs puts per bucket."""
    import altair as alt
    bmap = bucket_map(strikes, center)
    st.subheader("Strike buckets — Best / Better / Good")
    sizes = {n: sum(1 for b in bmap.values() if b == n) for n in BUCKET_NAMES}
    st.caption(f"Grouped by distance from the money on the ladder above (centre {center:,.0f}): "
               f"**Best** = centre ± 3 strikes ({sizes['Best']}), **Better** = the next 2 either "
               f"side ({sizes['Better']}), **Good** = the outer strikes ({sizes['Good']}). The "
               "groups stay fixed for the session so a line moves only when positions move.")
    # What a bucket MEANS differs by index and expiry: +-3 strikes of 100 is +-0.5% on Bank
    # Nifty but +-2.1% on Midcap Select (5 Nov 2026). Said against the move the ATM straddle
    # prices to expiry, so 'Good' is never mistaken for 'the tails'.
    spot = latest.get("u")
    if spot and center:
        cov = []
        for n in BUCKET_NAMES:
            ks_n = [k for k, b in bmap.items() if b == n]
            if ks_n:
                reach = max(abs(k - center) for k in ks_n) / spot * 100
                cov.append(f"{n} ±{reach:.1f}%"
                           + (f" ({reach / move_pct:.1f}× the straddle's move)" if move_pct else ""))
        if cov:
            st.caption("How far each bucket reaches from the centre: " + " · ".join(cov)
                       + (f". The ATM straddle prices about ±{move_pct:.2f}% to expiry — a "
                          "bucket under 1× sits inside the move the market expects."
                          if move_pct else "."))
    bt = bucket_table(latest, first, bmap, lot)
    if bt.empty:
        st.info("No strikes to group.")
        return bmap
    cc = st.column_config
    cfg = {c: cc.Column(c, help=TIP_BUCKET[c]) for c in bt.columns if c in TIP_BUCKET}
    # name the index and the time: 'Nifty 50 @ 11:42' (a past day shows its last reading)
    cfg["Index now"] = cc.TextColumn(f"{DISPLAY.get(code, code)} @ {latest.get('t', '')[11:16]}",
                                     help=TIP_BUCKET["Index now"])
    for c in ("Call OI", "Put OI", "Call volume", "Put volume"):
        cfg[c] = cc.NumberColumn(c, format="%,.0f", help=TIP_BUCKET[c])
    for c in ("Call ΔOI", "Put ΔOI", "Call ΔOI since first", "Put ΔOI since first"):
        cfg[c] = cc.NumberColumn(c, format="%+,.0f", help=TIP_BUCKET[c])
    cfg["PCR"] = cc.NumberColumn("PCR", format="%.2f", help=TIP_BUCKET["PCR"])
    cfg["PCR yday"] = cc.NumberColumn("PCR yday", format="%.2f", help=TIP_BUCKET["PCR yday"])
    cfg["Calls − puts ₹ Cr"] = cc.NumberColumn("Calls − puts ₹ Cr", format="%+,.0f",
                                               help=TIP_BUCKET["Calls − puts ₹ Cr"])
    ev = st.dataframe(bt, column_config=cfg, hide_index=True, width="stretch",
                      on_select="rerun", selection_mode="single-row", key=f"if_btab_{code}")
    try:
        sel = list(ev.selection.rows)
    except Exception:                                        # noqa: BLE001 - no selection API
        sel = []
    pick = str(bt["Bucket"].iloc[sel[0]]) if sel and sel[0] < len(bt) else "Best"
    _bucket_drill(st, code, pick, latest, df, bmap, center, bool(sel), fut_rows, fixed)

    b1, b2 = st.columns([2, 1])
    bbase = b1.segmented_control(
        "Count from", ["since yesterday's close", "since this morning's first reading"],
        default="since yesterday's close", key=f"if_bbase_{code}") or "since yesterday's close"
    bs = bucket_series(df, bmap, lot, "first" if bbase.startswith("since this") else "yday")
    if bs.empty:
        st.caption("Bucket lines appear once a few readings are logged.")
        return bmap
    unit = "₹ Cr" if lot else "contracts"
    st.caption("**PCR (Put-Call Ratio) through the session, by bucket** — put OI ÷ call OI. Up = "
               "puts building faster than calls in that bucket. **It follows the index; it does "
               "not lead it.** Tested on 87 sessions of Tradebot's chain archive (22 Jun – 5 Nov "
               "2026, 4 indices, buckets fixed from 09:20): in the SAME 15/30-minute block the "
               "Best bucket's PCR rises with the index (rank correlation Nifty +0.36/+0.59, Bank "
               "Nifty +0.40/+0.57); in the NEXT block nothing (pooled t −0.7 to +0.9; 'puts "
               "built' was followed by a rise 45-54% of the time against a 48-51% base). A "
               "rising PCR is what a rally looks like, not a reason to expect one.")
    _panel_lines(st, bs.pivot(index="t", columns="bucket", values="PCR")
                 .reindex(columns=[b for b in BUCKET_NAMES if b in set(bs["bucket"])]),
                 "put ÷ call OI", BUCKET_COLOR, height=200, fmt=".2f")
    metric = b2.segmented_control("Show", ["OI change", "Open interest", "Volume per 5 min"],
                                  default="OI change", key=f"if_bmetric_{code}") or "OI change"
    if metric == "Volume per 5 min":
        v = strike_panels(df, strikes, "Volume per block", 5)
        v["bucket"] = v["K"].map(bmap)
        long = (v.dropna(subset=["v"]).groupby(["t", "bucket", "side"])["v"].sum()
                .reset_index())
        ylab, fmt = "contracts / 5 min", ",.0f"
    else:
        cols = ("calls", "puts") if metric == "OI change" else ("calls OI", "puts OI")
        long = bs.melt(id_vars=["t", "bucket"], value_vars=list(cols), var_name="side",
                       value_name="v")
        long["side"] = long["side"].map({cols[0]: "CE", cols[1]: "PE"})
        ylab = f"OI change, {unit}" if metric == "OI change" else "open interest, contracts"
        fmt = "+,.0f" if metric == "OI change" else ",.0f"
    long = long.dropna(subset=["v"])
    if long.empty:
        st.caption("Not enough logged readings yet.")
        return bmap
    long["g"] = long["bucket"] + "·" + long["side"]
    long = im._with_segments(long, "t", "g")
    base = alt.Chart(long)
    mark = base.mark_bar() if metric.startswith("Volume") else base.mark_line(strokeWidth=2)
    enc = dict(
        x=alt.X("t:T", title=None, axis=alt.Axis(format="%H:%M", tickCount=6)),
        y=alt.Y("v:Q", title=ylab, scale=alt.Scale(zero=metric != "Open interest"),
                axis=alt.Axis(format="~s")),
        color=alt.Color("side:N", title=None,
                        scale=alt.Scale(domain=["CE", "PE"], range=[CE_COLOR, PE_COLOR]),
                        legend=alt.Legend(orient="bottom", labelExpr=(
                            "datum.label == 'CE' ? 'Calls (CE)' : 'Puts (PE)'"))),
        tooltip=[alt.Tooltip("t:T", title="time", format="%H:%M"), "bucket:N", "side:N",
                 alt.Tooltip("v:Q", title=ylab, format=fmt)])
    ch = mark.encode(**enc)
    ch = ch.encode(xOffset="side:N") if metric.startswith("Volume") else ch.encode(detail="line:N")
    ch = (ch.properties(width=330, height=200)
          .facet(column=alt.Column("bucket:N", sort=list(BUCKET_NAMES), title=None,
                                   header=alt.Header(labelFontSize=13, labelFontWeight="bold")))
          .resolve_scale(y="independent"))
    st.caption(f"**Calls vs puts by bucket** — {metric.lower()}"
               + (f", {bbase}" if metric == "OI change" else "") + ". Each panel has its own scale.")
    _show_chart(st, ch)
    if metric == "OI change":
        st.caption(f"**Calls − puts by bucket** ({unit}, ↑ call side added more)")
        _lines(st, bs.pivot(index="t", columns="bucket", values="calls − puts")
               .reindex(columns=[b for b in BUCKET_NAMES if b in set(bs["bucket"])]),
               f"calls − puts, {unit}", BUCKET_COLOR, height=220, zero=True)
    return bmap


def panel_titles(wide: pd.DataFrame, fmt: str = "{:.2f}", dfmt: str = "{:+.2f}") -> dict:
    """{series: 'Best · 0.48 now · -0.02 since 09:20'} from each line's first and last value."""
    out = {}
    for c in wide.columns:
        v = wide[c].dropna()
        if v.empty:
            out[c] = str(c)
            continue
        out[c] = (f"{c} · {fmt.format(v.iloc[-1])} now · "
                  f"{dfmt.format(v.iloc[-1] - v.iloc[0])} since {v.index[0]:%H:%M}")
    return out


def _panel_lines(st, wide: pd.DataFrame, ylab: str, colors: dict | None = None,
                 height: int = 170, fmt: str = ".2f", width: int = 330) -> None:
    """One small chart per line, each zoomed to its OWN range. On one shared axis the PCR
    lines sat at 0.5 / 0.6 / 1.3 and each bucket's real movement (a few hundredths) was
    flattened to nothing (9 Nov 2026). The header carries the level and the change, so the
    buckets still compare by number."""
    import altair as alt
    if wide is None or wide.empty or wide.dropna(how="all").empty:
        st.caption("Not enough logged readings yet.")
        return
    titles = panel_titles(wide, "{:" + fmt + "}", "{:+" + fmt + "}")
    order = [titles[c] for c in wide.columns]
    long = (wide.rename_axis("t").reset_index()
            .melt("t", var_name="series", value_name="v").dropna())
    long["panel"] = long["series"].map(titles)
    long = im._with_segments(long, "t", "series")
    color = alt.Color("series:N", legend=None)
    if colors:
        color = alt.Color("series:N", legend=None,
                          scale=alt.Scale(domain=list(colors), range=list(colors.values())))
    ch = (alt.Chart(long).mark_line(strokeWidth=2)
          .encode(x=alt.X("t:T", title=None, axis=alt.Axis(format="%H:%M", tickCount=6)),
                  y=alt.Y("v:Q", title=ylab, scale=alt.Scale(zero=False, nice=True)),
                  color=color, detail="line:N",
                  tooltip=[alt.Tooltip("t:T", title="time", format="%H:%M"), "series:N",
                           alt.Tooltip("v:Q", title=ylab, format=fmt)])
          .properties(width=width, height=height)
          .facet(column=alt.Column("panel:N", sort=order, title=None,
                                   header=alt.Header(labelFontSize=12, labelFontWeight="bold")))
          .resolve_scale(y="independent"))
    _show_chart(st, ch)


def index_domain(spot: pd.Series, open_lvl=None, pad: float = 0.08) -> tuple | None:
    """y-range for the index line: the day's own low-high (and the open, if known) plus 8% each
    side. Altair's 'nice' rounding stretched a 160-point Nifty day to a 1,000-point axis
    (9 Nov 2026: the line sat flat on the 25,000 gridline)."""
    v = pd.to_numeric(spot, errors="coerce").dropna()
    if v.empty:
        return None
    lo, hi = float(v.min()), float(v.max())
    if open_lvl:
        lo, hi = min(lo, float(open_lvl)), max(hi, float(open_lvl))
    w = hi * 0.001                             # a flat stretch still gets 0.1% of height,
    if hi - lo < w:                            # centred on it
        extra = (w - (hi - lo)) / 2
        lo, hi = lo - extra, hi + extra
    span = hi - lo
    return lo - pad * span, hi + pad * span


def _index_line(st, spot: pd.Series, name: str, open_lvl=None, height: int = 220) -> None:
    """The index through the session on its OWN range, with the 09:15 open as a dashed line
    and the day's low / high / last in the header."""
    import altair as alt
    v = pd.to_numeric(spot, errors="coerce").dropna()
    dom = index_domain(v, open_lvl)
    if dom is None:
        st.caption("Not enough logged readings yet.")
        return
    long = v.rename("v").rename_axis("t").reset_index().assign(series=name)
    long = im._with_segments(long, "t", "series")
    last = float(v.iloc[-1])
    head = f"{name} {last:,.2f}"
    if open_lvl:
        head += f" ({last - open_lvl:+,.2f} · {(last / open_lvl - 1) * 100:+.2f}% from open {open_lvl:,.2f})"
    head += f" · low {v.min():,.2f} at {v.idxmin():%H:%M} · high {v.max():,.2f} at {v.idxmax():%H:%M}"
    line = (alt.Chart(long).mark_line(strokeWidth=2, color="#5aa9e6")
            .encode(x=alt.X("t:T", title=None, axis=alt.Axis(format="%H:%M")),
                    y=alt.Y("v:Q", title=None,
                            scale=alt.Scale(domain=list(dom), nice=False, zero=False),
                            axis=alt.Axis(format=",.0f", tickCount=5)),
                    detail="line:N",
                    tooltip=[alt.Tooltip("t:T", title="time", format="%H:%M"),
                             alt.Tooltip("v:Q", title=name, format=",.2f")]))
    ch = line
    if open_lvl:
        ref = pd.DataFrame({"y": [float(open_lvl)], "lab": [f"open {open_lvl:,.2f}"]})
        ch = ch + alt.Chart(ref).mark_rule(color="#999", strokeDash=[4, 4]).encode(y="y:Q")             + alt.Chart(ref).mark_text(align="left", dx=4, dy=-6, color="#999", fontSize=10)             .encode(x=alt.value(0), y="y:Q", text="lab:N")
    st.markdown(f"**{head}**")
    _show_chart(st, ch.properties(height=height), width="stretch")


def _lines(st, wide: pd.DataFrame, ylab: str, colors: dict | None = None, height=240,
           zero=False, fmt="+,.0f"):
    import altair as alt
    if wide is None or wide.empty or wide.dropna(how="all").empty:
        st.caption("Not enough logged readings yet.")
        return
    long = (wide.rename_axis("t").reset_index()
            .melt("t", var_name="series", value_name="v").dropna())
    long = im._with_segments(long, "t", "series")
    color = alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom"))
    if colors:
        color = alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom"),
                          scale=alt.Scale(domain=list(colors), range=list(colors.values())))
    ch = (alt.Chart(long).mark_line(strokeWidth=2)
          .encode(x=alt.X("t:T", title=None, axis=alt.Axis(format="%H:%M")),
                  y=alt.Y("v:Q", title=ylab, scale=alt.Scale(zero=False)),
                  color=color, detail="line:N",
                  tooltip=[alt.Tooltip("t:T", title="time", format="%H:%M"), "series:N",
                           alt.Tooltip("v:Q", title=ylab, format=fmt)])
          .properties(height=height))
    if zero:
        ch = ch + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#888").encode(y="y:Q")
    _show_chart(st, ch, width="stretch")


def _panels_chart(st, long: pd.DataFrame, strikes: list, atm, metric: str, shared: bool,
                  minutes: int | None = None):
    import altair as alt
    if long.empty or long["v"].dropna().empty:
        st.caption("Not enough logged readings yet.")
        return
    unit, fmt = METRICS[metric][1], METRICS[metric][2]
    long = long.dropna(subset=["v"]).copy()
    long["strike"] = [f"{k:,.0f}" + (" ★ ATM" if k == atm else "") for k in long["K"]]
    order = [f"{k:,.0f}" + (" ★ ATM" if k == atm else "") for k in sorted(strikes)]
    long["g"] = long["side"] + "·" + long["K"].astype(str)
    # a line breaks only where a whole block has no reading (laptop asleep), not between blocks
    long = im._with_segments(long, "t", "g", pd.Timedelta(minutes=(minutes or 0) + 6))
    mark = alt.Chart(long).mark_bar() if metric.startswith("Volume") else \
        alt.Chart(long).mark_line(strokeWidth=1.8)
    base = mark.encode(
        x=alt.X("t:T", title=None, axis=alt.Axis(format="%H:%M", labelFontSize=9,
                                                 tickCount=4)),
        y=alt.Y("v:Q", title=None, scale=alt.Scale(zero=metric.startswith(("Volume", "OI c"))),
                axis=alt.Axis(labelFontSize=9, format="~s")),
        color=alt.Color("side:N", title=None,
                        scale=alt.Scale(domain=["CE", "PE"], range=[CE_COLOR, PE_COLOR]),
                        legend=alt.Legend(orient="bottom", labelExpr=(
                            "datum.label == 'CE' ? 'Calls (CE)' : 'Puts (PE)'"))),
        tooltip=[alt.Tooltip("t:T", title=(f"{minutes}-min block starting"
                                           if metric.startswith("Volume") else "time"),
                             format="%H:%M"), "side:N",
                 alt.Tooltip("K:Q", title="strike", format=",.0f"),
                 alt.Tooltip("v:Q", title=unit, format=fmt)])
    if not metric.startswith("Volume"):
        base = base.encode(detail="line:N")
    else:
        base = base.encode(xOffset="side:N")
    ch = (base.properties(width=230, height=120)
          .facet(facet=alt.Facet("strike:N", sort=order, title=None,
                                 header=alt.Header(labelFontSize=11, labelFontWeight="bold")),
                 columns=4)
          .resolve_scale(y="shared" if shared else "independent"))
    _show_chart(st, ch)


def _heatmap(st, blk: pd.DataFrame, strikes: list, atm, minutes: int):
    import altair as alt
    if blk.empty:
        st.caption("Not enough logged readings yet.")
        return
    b = blk.copy()
    b["strike"] = [f"{k:,.0f}" + (" ★" if k == atm else "") for k in b["K"]]
    order = [f"{k:,.0f}" + (" ★" if k == atm else "") for k in sorted(strikes)]
    b["side"] = b["side"].map({"CE": "Calls (CE)", "PE": "Puts (PE)"})
    # colour range = 95th percentile of |change|, clamped: the opening block (counted from
    # yesterday's close) is nearly always the biggest and otherwise washes out every other cell
    m = float(np.nanquantile(np.abs(b["chg"].astype(float)), 0.95)) if len(b) else 1.0
    m = m if m > 0 else 1.0
    ch = (alt.Chart(b).mark_rect()
          .encode(x=alt.X("block:T", title=None, axis=alt.Axis(format="%H:%M")),
                  y=alt.Y("strike:N", sort=order, title=None),
                  color=alt.Color("chg:Q", title="contracts",
                                  scale=alt.Scale(scheme="redblue", domain=[-m, m],
                                                  clamp=True)),
                  tooltip=[alt.Tooltip("block:T", title=f"{minutes}-min block starting",
                                       format="%H:%M"), "side:N",
                           alt.Tooltip("K:Q", title="strike", format=",.0f"),
                           alt.Tooltip("chg:Q", title="contracts opened (+) / closed (−)",
                                       format="+,.0f")])
          .properties(width=420, height=17 * len(strikes))
          .facet(column=alt.Column("side:N", title=None, sort=["Calls (CE)", "Puts (PE)"])))
    _show_chart(st, ch)


def _profile(st, latest: dict, strikes: list, atm=None):
    atm = latest.get("a") if atm is None else atm
    import altair as alt
    ce, pe = row_sides(latest)
    recs = []
    for K in strikes:
        for side, d in (("Calls (CE)", ce.get(K)), ("Puts (PE)", pe.get(K))):
            if not d:
                continue
            oi, doi = d.get("oi") or 0, d.get("doi") or 0
            recs += [dict(K=K, side=side, part="yesterday's OI still open", v=min(oi, oi - doi)),
                     dict(K=K, side=side, part="added today", v=max(doi, 0)),
                     dict(K=K, side=side, part="closed today", v=max(-doi, 0))]
    if not recs:
        return
    df = pd.DataFrame(recs)
    df["strike"] = [f"{k:,.0f}" + (" ★" if k == atm else "") for k in df["K"]]
    order = [f"{k:,.0f}" + (" ★" if k == atm else "") for k in
             sorted(strikes)]
    ch = (alt.Chart(df).mark_bar()
          .encode(y=alt.Y("strike:N", sort=order, title=None),
                  x=alt.X("v:Q", title="contracts", stack="zero"),
                  color=alt.Color("part:N", title=None, legend=alt.Legend(orient="bottom"),
                                  scale=alt.Scale(domain=["yesterday's OI still open",
                                                          "added today", "closed today"],
                                                  range=["#5b6577", "#f5b041", "#3a8dde"])),
                  tooltip=["side:N", alt.Tooltip("K:Q", title="strike", format=",.0f"),
                           "part:N", alt.Tooltip("v:Q", title="contracts", format=",.0f")])
          .properties(width=380, height=17 * len(strikes))
          .facet(column=alt.Column("side:N", title=None)))
    _show_chart(st, ch)


def smile_points(row: dict | None, strikes: list) -> dict:
    """{K: IV} from the OUT-OF-THE-MONEY side at each strike (puts below the forward, calls
    above) — the liquid side, and the desk convention for a smile. Falls back to the other
    side where the OTM side has no IV."""
    if not row:
        return {}
    ce, pe = row_sides(row)
    F = row.get("F") or row.get("u")
    out = {}
    for K in strikes:
        otm, itm = (pe, ce) if F and K < F else (ce, pe)
        v = (otm.get(K) or {}).get("IV") or (itm.get(K) or {}).get("IV")
        if v:
            out[K] = v
    return out


def _smile(st, latest: dict, first: dict | None, strikes: list, atm=None, base=None):
    recs = [dict(K=K, series="now", v=v) for K, v in smile_points(latest, strikes).items()]
    if base is not None:             # each strike's first valid IV today, OTM side
        F = latest.get("F") or latest.get("u")
        for K in strikes:
            otm, itm = ("PE", "CE") if F and K < F else ("CE", "PE")
            v = base[otm].get(K) or base[itm].get(K)
            if v:
                recs.append(dict(K=K, series="first reading", v=v))
    if not recs:
        st.caption("No IV for these strikes.")
        return
    import altair as alt
    df = pd.DataFrame(recs)
    dom = ["now", "first reading"]
    rng = ["#f5b041", "#8a8f98"]
    ch = (alt.Chart(df).mark_line(point=True)
          .encode(x=alt.X("K:Q", title="strike", scale=alt.Scale(zero=False),
                          axis=alt.Axis(format=",.0f")),
                  y=alt.Y("v:Q", title="IV %", scale=alt.Scale(zero=False)),
                  color=alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom"),
                                  scale=alt.Scale(domain=[d for d in dom if d in set(df.series)],
                                                  range=[r for d, r in zip(dom, rng)
                                                         if d in set(df.series)])),
                  strokeDash=alt.condition("indexof(datum.series, 'first') >= 0",
                                           alt.value([4, 3]), alt.value([1, 0])),
                  tooltip=["series:N", alt.Tooltip("K:Q", format=",.0f"),
                           alt.Tooltip("v:Q", title="IV %", format=".2f")])
          .properties(height=260))
    atm = latest.get("a") if atm is None else atm
    if atm:
        ch = ch + alt.Chart(pd.DataFrame({"x": [atm]})).mark_rule(
            color="#f5b041", strokeDash=[2, 2]).encode(x="x:Q")
    _show_chart(st, ch, width="stretch")


def _expiry_label(e: dt.date, expiries: list, today: dt.date) -> str:
    kind = "monthly" if is_monthly(e, expiries) else "weekly"
    n = sessions_left(today, e) if e >= today else None
    left = ("expires today" if e == today else
            f"{n} session{'s' if n != 1 else ''} left" if n is not None else "")
    return f"{e:%d %b %Y} · {kind}" + (f" · {left}" if left else "")


def freshness(latest: dict, fut: dict | None, rows: list, live: bool,
              now: dt.datetime | None = None) -> dict:
    """The page's clocks as ages in seconds — the same four Index Management shows.

      chain stamp  - the time NSE printed on the option chain (moves about once a minute)
      chain read   - when the writer last ASKED NSE for it (can be seconds ago while the stamp
                     is a minute old: NSE has nothing newer, we are not late)
      changed      - when the chain's NUMBERS last changed (a frozen feed keeps a ticking stamp)
      futures      - NSE's stamp on the index futures read, and when it was read
    Levels follow Index Management: green up to 3 minutes, orange to 6, red beyond — only
    while the market is open; grey otherwise."""
    now = now or _now()

    def ts(x):
        try:
            return dt.datetime.fromisoformat(x) if x else None
        except (TypeError, ValueError):
            return None

    def age(x):
        return None if x is None else max(0.0, (now - x).total_seconds())

    open_now = live and in_session(now) and capture_window(now)

    def level(a):
        if a is None:
            return "none"
        if not open_now:
            return "closed"
        return "ok" if a <= im.FRESH_OK else "warn" if a <= im.FRESH_WARN else "stale"

    c_stamp, c_read, c_chg = ts(latest.get("t")), ts(latest.get("f")), ts(latest.get("c"))
    f_stamp, f_read = ts((fut or {}).get("t")), ts((fut or {}).get("f"))
    out = dict(chain_stamp=c_stamp, chain_age=age(c_stamp), chain_read_age=age(c_read),
               changed_age=age(c_chg) if live else None,
               fut_stamp=f_stamp, fut_age=age(f_stamp), fut_read_age=age(f_read),
               drawn=now, open=open_now,
               src="Fyers" if latest.get("fs") == "fyers" else "NSE",
               next_chain=None if c_read is None or not open_now
               else max(0.0, (fc.FAST_EVERY if latest.get("fs") == "fyers" else CHAIN_EVERY)
                        - age(c_read)),
               next_fut=None if f_read is None or not open_now
               else max(0.0, FUT_EVERY - age(f_read)),
               logged=len(rows or []),
               log_from=rows[0]["t"][11:16] if rows else None)
    # The DOT is judged on how old NSE's data was WHEN READ plus how overdue the next read is,
    # not on its age now: futures are asked every 120 s and NSE's stamp is already 40-66 s old
    # when read (9 Nov 2026), so 'age now' crossed the 3-minute orange line between every two
    # reads with nothing wrong. A frozen feed (old when read) and a dead writer (reads
    # overdue) both still turn it orange / red.
    def effective(a, read_a, every):
        if a is None or read_a is None:
            return a
        return max(0.0, a - read_a) + max(0.0, read_a - every)
    out["chain_level"] = level(effective(out["chain_age"], out["chain_read_age"], CHAIN_EVERY))
    out["fut_level"] = level(effective(out["fut_age"], out["fut_read_age"], FUT_EVERY))
    return out


def live_stamp(code: str, expiry: str) -> tuple:
    """Everything that would change what the live page shows, cheaply (one small JSON + a
    stat): NSE's chain stamp and 'numbers changed' time for the expiry on screen, the futures
    stamp, both clocks' colour (so a dead writer still turns the page orange / red), whether
    the market is open, and the date. NOT the read time: the writer asks NSE every minute
    even when NSE has nothing new, and that alone must not redraw. (The alerts file left the
    stamp with the 🔔 box, 7 Dec 2026: nothing on the page shows it any more.)"""
    lat = load_latest(code)
    c = (lat.get("chain") or {}).get(expiry) or {}
    fu = lat.get("fut") or {}
    fr = freshness(c, fu, [], True)
    return (expiry, c.get("t"), c.get("c"), fu.get("t"), fr["chain_level"], fr["fut_level"],
            fr["open"], _now().date().isoformat())


STRIP_EVERY = "30s"       # the time strip's own refresh while the market is open (user, 7 Dec)


def _freshness(st, latest: dict, fut: dict | None, rows: list, live: bool,
               code: str | None = None, expiry: str | None = None):
    """The time strip above the page. The charts redraw only on new data (see live_stamp), so
    while the market is open the strip is its own small fragment, re-reading the latest
    stamps every 30 s: its 'x s ago' ages never lag more than that, and nothing else
    redraws."""
    if live and code and expiry and hasattr(st, "fragment") and capture_window():
        @st.fragment(run_every=STRIP_EVERY)
        def _strip():
            lat = load_latest(code)
            _freshness_body(st, (lat.get("chain") or {}).get(expiry) or latest,
                            lat.get("fut") or fut, rows, live)
        _strip()
        return
    _freshness_body(st, latest, fut, rows, live)


def _freshness_body(st, latest: dict, fut: dict | None, rows: list, live: bool):
    f = freshness(latest, fut, rows, live)
    ago, lv = im._ago, im._LEVEL
    with st.container(border=True):
        c = st.columns(4)
        if f["chain_stamp"]:
            c[0].markdown(
                f"{lv[f['chain_level']]} **Option chain** · "
                + ("Fyers read " if f["src"] == "Fyers" else "NSE time ") +
                f"**{f['chain_stamp']:%H:%M:%S}**  \n:gray[{ago(f['chain_age'])}"
                + (f" · numbers changed {ago(f['changed_age'])}" if f["changed_age"] is not None
                   else "") + "]")
        else:
            c[0].markdown(":gray[○] **Option chain** · not read yet")
        if f["fut_stamp"]:
            c[1].markdown(f"{lv[f['fut_level']]} **Index futures** · NSE time "
                          f"**{f['fut_stamp']:%H:%M:%S}**  \n:gray[{ago(f['fut_age'])}]")
        else:
            c[1].markdown(":gray[○] **Index futures** · not read yet")
        if f["open"]:
            c[2].markdown(f"**Next check** · chain in **{f['next_chain'] or 0:.0f}s**, futures in "
                          f"**{f['next_fut'] or 0:.0f}s**  \n"
                          f":gray[chain last asked {ago(f['chain_read_age'])}]")
        else:
            c[2].markdown("**Next check** · market closed  \n"
                          + (":gray[final numbers for the session]" if live
                             else ":gray[a past session, from the log]"))
        c[3].markdown(f"**Updated** · **{f['drawn']:%H:%M:%S}**  \n"
                      + (f":gray[charts redraw on new data · this strip every "
                         f"{STRIP_EVERY} · {f['logged']} readings logged" if f["open"] else
                         f":gray[{f['logged']} readings logged")
                      + (f" from {f['log_from']}" if f["log_from"] else "") + "]")
        if f["chain_level"] in ("warn", "stale") or f["fut_level"] in ("warn", "stale"):
            st.caption(":orange[A dot that is not green means NSE has not published newer data "
                       "for over 3 minutes (red: over 6). Read the page as of that time, not "
                       f"as now. The writer opens a fresh NSE session by itself after "
                       f"{HEAL_AFTER / 60:.0f} minutes of unchanged numbers; ↻ refresh in the "
                       "sidebar forces it now.]")
        else:
            st.caption("NSE time = the time printed on NSE's own data. The chain and the futures "
                       "each move about once a minute, however often this page asks — a stamp up "
                       "to two minutes old is normal. 'Numbers changed' catches a feed whose clock "
                       "ticks while its numbers have stopped.")

# ⏱ Rewind: every 5-min stamp of the session, plus 'latest' (user asked 13 Nov 2026: "a small
# button timer, so I can see what the data showed at that time")
REWIND_STEP = 5
REWIND_STAMPS = ["latest"] + [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in range(0, 60, 5)
                              if (9, 15) <= (h, m) <= (15, 30)]


def rewind(rows: list, stamp: str) -> list:
    """The log as it stood at `stamp` ('HH:MM' or 'latest'): every reading stamped at or
    before that minute. Point-in-time, like the scorecard — nothing after the stamp leaks in."""
    if stamp == "latest":
        return rows
    return [r for r in rows if str(r.get("t", ""))[11:16] <= stamp]


def rewind_step(stamp: str, direction: int, last: str | None) -> str:
    """One ◀/▶ press. ◀ from 'latest' lands on the last 5-min stamp at or before the latest
    reading (`last` = 'HH:MM'); ▶ past that goes back to 'latest'."""
    st_ = [x for x in REWIND_STAMPS[1:] if last is None or x <= last] or REWIND_STAMPS[1:2]
    if stamp == "latest":
        return st_[-1] if direction < 0 else "latest"
    if stamp not in st_:                 # beyond the data (set on a longer day): snap to its end
        return st_[-1] if direction < 0 else "latest"
    j = st_.index(stamp) + direction
    return "latest" if j >= len(st_) else st_[max(j, 0)]


def _view_now(st) -> dt.datetime:
    """'Now' for the page: the rewound as-of time while the viewer has the timer pulled back,
    else the clock. Decides which block is 'still running' (so far)."""
    try:
        v = st.session_state.get("if_view_now")
    except Exception:                                        # noqa: BLE001 - AppTest / no state
        v = None
    return v or _now()


def _draw(st, code: str, expiry: str, day: dt.date, live: bool) -> None:
    chart_salt(day, expiry)                  # every chart key below carries this session
    rows = chain_log(code, day, expiry)
    st.session_state["if_view_now"] = None    # the timer sets it below when pulled back
    lat = load_latest(code) if live else {}
    latest = (lat.get("chain") or {}).get(expiry) if live else None
    if latest is None and rows:
        latest = rows[-1]
    if latest is None:
        st.info("No chain read yet for this expiry — the capture asks NSE within a minute "
                "of the page opening (or at 09:15 on a trading day).")
        return
    fut_rows = fut_log(code, day)
    # ⏱ the timer: rewind the whole page to a minute of the session
    last_hm = str(rows[-1].get("t", ""))[11:16] if rows else None
    rk = f"if_asof_{code}"
    if rk not in st.session_state:
        st.session_state[rk] = "latest"
    r0, r1, r2 = st.columns([0.5, 6, 0.5])
    if r0.button("◀", key=f"if_asof_back_{code}", help="5 minutes earlier"):
        st.session_state[rk] = rewind_step(st.session_state[rk], -1, last_hm)
    if r2.button("▶", key=f"if_asof_fwd_{code}", help="5 minutes later ('latest' at the end)"):
        st.session_state[rk] = rewind_step(st.session_state[rk], +1, last_hm)
    stamp = r1.select_slider(
        "⏱ Show the page as it stood at", REWIND_STAMPS, key=rk,
        help="Drag (or ◀ ▶) to a minute of the session and every number, grid and chart below "
             "is rebuilt from the readings logged up to that minute only — the metrics, the "
             "ladder, the buckets, the block grids (forward AND backward, both cut at that "
             "minute), the alerts, the futures. Nothing later leaks in, so it shows what "
             "the page would have shown at that time (with the live, provisional OI it had "
             "then — not NSE's corrected close). 'latest' = live / the full day.") or "latest"
    # A timer move must redraw the WHOLE app, not just this fragment (user, 21 Dec 2026: after
    # a rewind the boxes below sat side by side in a squeezed row). The timer lives inside the
    # page's fragment, so moving it reran only the fragment; rewinding changes the page's
    # shape (no freshness block, a 'Rewound' line, sections in / out), and Streamlit 1.57's
    # browser side then dropped the new boxes into the old columns rows of the last draw.
    # Live, the 15-s watcher's full rerun hid it; after the close nothing cleaned it up.
    pk = f"if_asof_prev_{code}"
    if st.session_state.get(pk, stamp) != stamp:
        st.session_state[pk] = stamp
        st.rerun()                                           # scope = the whole app
    st.session_state[pk] = stamp
    pinned = stamp != "latest"
    if pinned and last_hm and stamp >= last_hm:
        # the timer sits at or beyond the last reading (set on a longer day, or today's log
        # has not reached it yet): that IS the latest picture — say so, don't fake a 'so far'
        st.caption(f"⏱ The timer ({stamp}) is at or past the last reading ({last_hm}), so this "
                   "is the latest picture. Pull it back to rewind.")
        pinned = False
    may_truth = official_ok(st, code)
    if pinned:
        rows = rewind(rows, stamp)
        fut_rows = rewind(fut_rows, stamp)
        if not rows:
            st.info(f"⏱ No chain reading by {stamp} on this session (first logged at "
                    f"{last_hm and str(chain_log(code, day, expiry)[0].get('t', ''))[11:16]}).")
            st.session_state["if_view_now"] = None
            return
        latest, lat, live = rows[-1], {}, False
        st.session_state["if_view_now"] = dt.datetime.combine(
            day, dt.time(int(stamp[:2]), int(stamp[3:])))
        st.caption(f"⏱ **Rewound to {stamp}** — rebuilt from the {len(rows)} readings up to "
                   f"{str(latest.get('t', ''))[11:19]} (the day runs to {last_hm}). The block "
                   "the timer sits in is shown 'so far', as it was then. Pull the slider to "
                   "'latest' to come back.")
    else:
        st.session_state["if_view_now"] = None
    # one 'yesterday's OI' for everything below (see settle_base); the evening file of the
    # PREVIOUS session decides when it is in
    rows, bases_, unsettled = steady_rows(rows, base_truth(code, day, expiry)
                                          if may_truth else None)
    latest = rebase_row(latest, bases_)
    if unsettled:
        st.warning("⚠️ **NSE is serving two different figures for yesterday's OI right now.** "
                   "OI changes 'since yesterday' (the 09:15 column, day totals, ΔOI) can be "
                   "wrong until one of them holds; changes between later blocks are not "
                   "affected.")
    first = rows[0] if rows else None
    fut = (lat.get("fut") if live else None) or (fut_rows[-1] if fut_rows else None)
    if not pinned:
        _freshness(st, latest, fut, rows, live, code, expiry)
    if rows and rows[0].get("src") == "fyers":
        st.info(
            "🔁 **Imported session — Tradebot's Fyers capture, not NSE's own feed** (this page "
            "logged NSE from 9 Nov 2026; earlier sessions come from Tradebot, imported with "
            "`python -m eqbtst.index_fno_fyers`). Readings "
            f"{rows[0]['t'][11:16]}–{rows[-1]['t'][11:16]}, thinned to ~1 a minute. What differs: "
            "the **nearest expiry only**; 51 strikes around the money (max pain and whole-chain "
            "PCR cover those only); no bid/ask, so IV comes from last prices; OI is the live, "
            "provisional figure, as on NSE's live feed; **no index futures** (Fyers serves no "
            "intraday futures OI, and the futures chart is built on it); gaps where the capture "
            "missed readings. Remove all imports with `python -m eqbtst.index_fno_fyers remove`.")
    if not rows:
        st.caption("Nothing logged for this session yet (the log runs 09:15-15:30 on trading "
                   "days). The table shows NSE's latest chain; the 'since first reading' "
                   "columns and the session charts fill in once logging starts.")

    c1, c2, c3 = st.columns([1.3, 1.3, 2])
    anchor = c1.segmented_control(
        "Window", ["09:15 open (fixed)", "live ATM"], default="09:15 open (fixed)",
        key=f"if_anchor2_{code}", help="09:15 open (default): the strike nearest the index's "
        "official opening price, and 8 strikes either side, fixed for the day — the buckets "
        "(Best / Better / Good) are decided then and do not move. Example: Nifty opens at "
        "23,780 → 23,800 is the centre, 23,000-24,600 the ladder on a 100-point gap. Live ATM: "
        "the ladder re-centres on the index at every refresh (the day's lines are recomputed "
        "for those strikes).") or "09:15 open (fixed)"
    mode = c2.segmented_control(
        "Read", ["IV read", "premium read"], default="IV read", key=f"if_mode_{code}",
        help="IV read: OI change vs IV change since the first reading. Premium read: premium "
             "change vs OI change since yesterday — what most sites print.") or "IV read"
    mode = "iv" if mode == "IV read" else "premium"
    g1, g2 = st.columns([1.3, 2.3])
    lce, lpe = row_sides(latest)
    lstep = listed_step(set(lce) & set(lpe), latest.get("a"))
    gaps = ["auto", "listed"] + [s for s in (50, 100, 200) if not lstep or s > lstep]
    agap, aem, awhy = auto_gap(rows, latest)
    step = g1.segmented_control(
        "Strike gap", gaps, default="auto", key=f"if_step_{code}",
        format_func=lambda s: f"auto ({agap} pts)" if s == "auto" else
        (f"listed ({lstep:g})" if lstep else "listed") if s == "listed" else f"{s:g} pts",
        help="Which strikes make the ladder and its buckets. AUTO (default) = 100 points — "
             "positions sit on the round hundreds: on 130 sessions 100-point strikes held 70% "
             "of Nifty's OI on half the strikes (3.7M vs 1.2M per strike on the 50s between), "
             "81% on Fin Nifty, 80% on Midcap — unless 8 strikes of 100 do not reach the move "
             "the ATM straddle prices; then 200. On 87 archived sessions that switches only "
             "Bank Nifty from 3 sessions to expiry, where a 100-point ladder sat entirely "
             "inside the priced move (its 'Good' bucket reached 0.5-1.0x it). Chosen once from "
             f"the session's first straddle, so the buckets never change mid-session. Now: "
             f"{awhy}.")
    step = step if step in gaps else "auto"
    step = agap if step == "auto" else None if step == "listed" else step
    n_side = g2.select_slider(
        "Strikes each side of ATM", options=[4, 6, 8, 10, 12, 15, 20], value=BAND,
        key=f"if_nside_{code}",
        help=f"Default {BAND} (17 strikes). The log holds {KEEP} listed strikes and every "
             f"100-point strike within {LOG_GRID_N} steps either side, so a wide ladder has "
             "its history too.")
    ref = latest
    rce, rpe = row_sides(ref)
    all_ks = grid(set(rce) & set(rpe), step)
    atm_now = grid_atm(latest, step)
    o_lvl, o_src = day_open(code, day, rows)
    fixed = anchor.startswith("09:15") and o_lvl is not None
    centre = pick_atm(all_ks, o_lvl) if fixed else atm_now
    strikes = window(all_ks, centre, n_side)
    lot, lot_how = _lot(code, expiry, latest, day)
    with c3:
        st.caption(f"Lot **{lot or '—'}** ({lot_how or 'unknown'}). ₹ figures = contracts × "
                   "lot × index level (exposure, not premium).")

    h = headline(latest, first, strikes, step)
    # IV baselines: each strike's first VALID IV today (a gap open leaves the first readings
    # without one), only when the log and the latest read share an IV source
    ivbase = (baseline_iv(rows, strikes, step)
              if rows and iv_source(rows[-1]) == iv_source(latest) else None)
    if ivbase is not None:
        h["atm_iv0"] = ivbase["atm"]
    m = st.columns(7)
    m[0].metric(f"{DISPLAY[code]}", _fmt_n(h["spot"], "{:,.2f}"),
                help="Index level in the same NSE response as the chain.")
    fwd_txt = None
    if h["fwd"] and h["spot"]:
        fwd_txt = f"{(h['fwd'] / h['spot'] - 1) * 1e4:+.0f} bps vs spot"
    m[1].metric("ATM strike", _fmt_n(h["atm"]), fwd_txt, delta_color="off",
                help="ATM (At The Money) = listed strike nearest the index (the convention on "
                     "NSE's own chain). Below it: the forward implied by put-call parity on the "
                     "7 strikes around ATM vs the index, in basis points — the carry to expiry. "
                     "On a far monthly this is 2-3 strikes: Bank Nifty Dec forward ~59,350 vs "
                     "spot 59,086 on 6 Nov.")
    m[2].metric("ATM straddle", _fmt_n(h["straddle"], "₹{:,.1f}"),
                (f"±{h['move_pct']:.2f}% priced to expiry" if h["move_pct"] else None),
                delta_color="off",
                help="ATM call + ATM put premium (quote mids when tight). It is about the "
                     "AVERAGE absolute move the market is paying for between now and expiry "
                     "(≈0.8 of one standard deviation; one standard deviation ≈ 1.25 × "
                     "straddle). Example: ₹350 on Nifty 25,000 = ±1.4% average move.")
    m[3].metric("ATM IV", _fmt_n(h["atm_iv"], "{:.2f}%"),
                (f"{h['atm_iv'] - h['atm_iv0']:+.2f} pts since first reading"
                 if h["atm_iv"] and h["atm_iv0"] else None), delta_color="off",
                help="Average of the ATM call's and put's IV (Implied Volatility), computed "
                     "from the parity forward (see the IV column's note). On expiry day it "
                     "swings wildly in the last hour: very little time is left to divide by.")
    m[4].metric(f"PCR ({len(strikes)} strikes)", _fmt_n(h["pcr_band"], "{:.2f}"),
                (f"whole chain {h['pcr_all']:.2f}" if h["pcr_all"] else None), delta_color="off",
                help="PCR (Put-Call Ratio) = put OI ÷ call OI. Above 1 = more puts open than "
                     "calls. Measured on these 17 strikes and on every strike of the expiry.")
    m[5].metric("Max pain", _fmt_n(h["mp"]),
                (f"{h['mp'] - h['spot']:+,.0f} pts from index" if h["mp"] and h["spot"] else None),
                delta_color="off",
                help="Settlement strike at which option buyers collect least, over every "
                     "strike of this expiry. Tradebot's test: the index does NOT pin to it "
                     "(49% vs 50% by chance). Shown because people watch it.")
    m[6].metric("Put skew", _fmt_n(h["skew"], "{:+.2f} pts"),
                help="IV of the put 4 strikes below ATM minus IV of the call 4 strikes above. "
                     "Positive = downside protection costs more than upside calls (normal for "
                     "an index). A rising skew = demand for puts.")
    st.markdown(
        f"Largest OI in the window: calls **{_fmt_n(h['ce_oi'])}**, puts **{_fmt_n(h['pe_oi'])}**"
        f" · most added today: calls **{_fmt_n(h['ce_add'])}**, puts **{_fmt_n(h['pe_add'])}**")
    # 🌡 Day size and the 🔔 Alerts box are no longer drawn here (user, 7 Dec 2026). The alert
    # ENGINE is untouched: the capture writer still scans, stores alerts_YYYYMMDD.jsonl and
    # pushes Windows notifications (on/off as last saved in its settings).

    if latest.get("t", "")[11:16] > "15:30":
        st.caption("🕞 **After the bell.** The index value is NSE's official close (built from "
                   "15:00-15:30 trading) while premiums are last trades, so NSE's own IV is "
                   "distorted now (6 Nov: calls 5-9 points below puts at the same strike). "
                   "IV on this page is computed from the options' own parity forward and "
                   "does not have that problem. Open interest here is NSE's after-bell print: "
                   "some days it is already corrected, some days not until later that evening.")
    if fixed:
        steps = (all_ks.index(atm_now) - all_ks.index(centre)
                 if atm_now in all_ks and centre in all_ks else None)
        where = bucket_map(strikes, centre).get(atm_now)
        msg = (f"📍 **Ladder fixed at the 09:15 open**: {DISPLAY[code]} opened at **{o_lvl:,.2f}** "
               f"({o_src}) → centre strike **{centre:,.0f}**, {len(strikes)} strikes, buckets fixed "
               f"for the day. Now {latest.get('u', 0):,.2f} → live ATM {atm_now:,.0f}"
               + (f", {abs(steps)} strike{'s' if abs(steps) != 1 else ''} "
                  f"{'above' if steps > 0 else 'below'} the open strike" if steps else
                  ", at the open strike" if steps == 0 else "")
               + (f" (in **{where}**)." if where else "."))
        if where is None:
            st.warning(msg + " The index has moved OFF the morning ladder — its live ATM is not "
                       "among these strikes. Switch Window to 'live ATM' to follow it.")
        else:
            st.caption(msg)
    elif anchor.startswith("09:15"):
        st.warning(f"⏱️ Opening level not available ({o_src}), so the ladder follows the live "
                   "ATM. Past days use NSE's end-of-day open once DCM has loaded it.")
    tab = ladder(latest, first, strikes, mode, atm_now, ivbase)
    center = centre
    tab["Bucket"] = tab["Strike"].map(bucket_map(strikes, center))
    # collapsed by default: the bucket drill-down below carries the per-strike story; the
    # full 17-strike table opens on demand
    with st.expander(f"📋 The {len(strikes)} strikes — calls left, puts right", expanded=False):
        _ladder_view(st, tab, latest, mode)
    rs = reconcile_summary(code, before=day)
    if rs and all(rs.get(k) is not None for k in ("sign", "err", "bias_ce", "bias_pe")):
        st.caption(
            f"📏 **How far to trust live OI** — last {rs['days']} logged day(s) "
            f"({rs['first']} → {rs['last']}) before this one, nearest expiry, the last live "
            f"reading vs the evening file (bhavcopy): change-on-the-day had the same sign on "
            f"**{rs['sign']:.0f}%** of strike-sides; median miss {rs['err']:.1f}% of OI; live OI "
            f"off by {rs['bias_ce']:+.1f}% (calls) / {rs['bias_pe']:+.1f}% (puts).")
    else:
        st.caption("📏 Live OI is **provisional**: NSE corrects it after the bell. 6 Nov 2026, "
                   "Nifty 09-Nov chain: whole-chain call OI −2.6% and put OI −2.2% between "
                   "15:37 and the 15:40 figure. A score of live vs the evening file "
                   "appears here once a full day is logged.")

    df = frame(rows)
    _bucket_section(st, code, latest, first, df, strikes, center, lot, h.get("move_pct"),
                    fut_rows, fixed)
    # HELD in closed dropdowns (user, 16 Dec 2026: not watched — load faster, keep them):
    # nothing inside runs until opened. 'Count from' only moves calls / puts and keeps its last
    # choice while the box is shut.
    # a FIXED label: the expander's identity includes it, so a count in it (the strike gap
    # changes the ladder) would shut the box whenever the count moved
    box, op = _lazy(st, "📈 Calls vs puts in the ladder's strikes through the session",
                    f"if_lazy_cvp_{code}")
    if op:
        with box:
            st.caption(f"The {len(strikes)} strikes on screen.")
            b2 = st.segmented_control(
                "Count from", ["since yesterday's close", "since this morning's first reading"],
                default="since yesterday's close", key=f"if_base_{code}") \
                or "since yesterday's close"
            ss = session_series(df, rows, strikes, lot,
                                "first" if b2.startswith("since this") else "yday", step)
            if not ss.empty:
                unit = "₹ Cr" if lot else "contracts"
                _index_line(st, ss["spot"], DISPLAY[code], o_lvl)
                _lines(st, ss[["calls", "puts"]].rename(columns={"calls": "calls opened",
                                                                 "puts": "puts opened"}),
                       f"OI change, {unit}", {"calls opened": CE_COLOR, "puts opened": PE_COLOR},
                       zero=True)
                _lines(st, ss[["calls − puts"]], f"calls − puts, {unit} (↑ call side heavier)",
                       {"calls − puts": "#9aa4b2"}, height=170, zero=True)
                st.caption(f"Same {len(strikes)} strikes at every reading (the window above), so a line moves when "
                           "positions move, not when the ATM drifts. A reading is plotted only when "
                           f"{SERIES_QUORUM:.0%} of those strikes were in it. Calls opened is NOT "
                           "bullish by itself — writers open contracts too; the reads in the table "
                           "and the heatmap say which side.")
            else:
                st.caption("Session lines appear once a few readings are logged.")

    box, op = _lazy(st, "📉 Strike by strike — calls vs puts through the session",
                    f"if_lazy_sbs_{code}")
    if op:
        with box:
            k1, k3, k2 = st.columns([3, 2, 1])
            metric = k1.segmented_control("Show", list(METRICS), default="OI change since yesterday",
                                          key=f"if_metric_{code}") or "OI change since yesterday"
            is_vol = metric.startswith("Volume")
            # volume has no 'each reading' (a 1-minute difference of a cumulative count is
            # mostly noise and NSE's stamp steps ~1 min), so it gets its own key and options
            pblk = k3.segmented_control(
                "Time block", list(BLOCKS) if is_vol else ["each reading", *BLOCKS],
                default=BLOCK_DEFAULT,
                key=f"if_pblk_{code}" + ("_v" if is_vol else ""),
                format_func=lambda x: x if isinstance(x, str) else ("1 hr" if x == 60 else f"{x} min"),
                help="Blocks count from 09:15 (an hour = 09:15-10:15 ..., as NSE's hourly candles). "
                     "Lines show the LAST reading of each block, so the block still running ends at "
                     "now. Volume = contracts traded in the block. 'Each reading' = every ~1-min "
                     "read, nothing smoothed.") or BLOCK_DEFAULT
            pmin = None if isinstance(pblk, str) else int(pblk)
            shared = k2.toggle("Same scale on every strike", value=True, key=f"if_shared_{code}",
                               help="On: panels compare with each other. Off: each panel zooms to its "
                                    "own range (small strikes become readable, sizes no longer compare).")
            _panels_chart(st, strike_panels(df, strikes, metric, pmin), strikes, atm_now, metric,
                          shared, pmin)

    box, op = _lazy(st, "🟦 Where positions were opened and closed — by block (heatmap)",
                    f"if_lazy_heat_{code}")
    if op:
        with box:
            hm_mins = st.segmented_control("Time block", list(BLOCKS), default=BLOCK_DEFAULT,
                                           key=f"if_blk_{code}",
                                           format_func=lambda x: "1 hr" if x == 60 else f"{x} min",
                                           help="Blocks count from 09:15: an hour = 09:15-10:15, "
                                                "10:15-11:15 ... 15:15-15:30.") or BLOCK_DEFAULT
            _heatmap(st, oi_blocks(df, strikes, hm_mins), strikes, atm_now, hm_mins)
            st.caption("Each cell = contracts opened (blue) or closed (red) at that strike in that "
                       "block. The first block counts from yesterday's close, so the opening rush is "
                       "in it; each row sums to the strike's change at the last reading.")

    # closed dropdowns, each its own fragment: a click draws that one only (user, 30 Dec 2026)
    def _oi_now_section():
        box, op = _lazy(st, "📊 Open interest now — calls and puts at each strike", f"if_lazy_oinow_{code}")
        if op:
            with box:
                _profile(st, latest, strikes, atm_now)
    _own_fragment(st, _oi_now_section)

    def _volatility_section():
        box, op = _lazy(st, "🌊 Volatility — IV, straddle, PCR and max pain", f"if_lazy_vol_{code}")
        if not op:
            return
        with box:
            ss = session_series(df, rows, strikes, lot, "yday", step)
            v1, v2 = st.columns(2)
            with v1:
                st.caption("IV across strikes — now vs the first reading (dashed)")
                _smile(st, latest, first, strikes, atm_now, ivbase)
            with v2:
                if not ss.empty:
                    st.caption("ATM IV and ATM straddle through the session")
                    _lines(st, ss[["atm iv"]].rename(columns={"atm iv": "ATM IV %"}), "IV %",
                           height=120, fmt=".2f")
                    _lines(st, ss[["straddle"]].rename(columns={"straddle": "ATM straddle ₹"}), "₹",
                           height=120, fmt=",.1f")
            if not ss.empty:
                p1, p2 = st.columns(2)
                with p1:
                    st.caption("PCR (Put-Call Ratio) through the session")
                    _panel_lines(st, ss[["pcr_band", "pcr_all"]].rename(
                        columns={"pcr_band": f"{len(strikes)} strikes", "pcr_all": "whole chain"}),
                        "put ÷ call OI", height=160, fmt=".2f", width=230)
                with p2:
                    st.caption("Max pain vs the index")
                    _lines(st, ss[["max pain", "spot"]].rename(columns={"spot": "index"}), "level",
                           height=170, fmt=",.0f")
    _own_fragment(st, _volatility_section)

    st.subheader("Index futures")
    may_off = official_ok(st, code) and not pinned
    if not may_off and fut and str(fut.get("t", ""))[11:16] >= CLOSE_FROM.strftime("%H:%M"):
        fut = fut_rows[-1] if fut_rows else None      # an after-bell print is hindsight too
    bell = (load_close(code, day).get("fut") or None) if may_off else None
    if bell and (not fut or bell.get("t", "") >= fut.get("t", "")):
        fut = bell
    f_status = "live"
    if fut:
        off_c = fut_official_day(code, day, fut_clean(fut_rows, day) or [fut]) if may_off else {}
        fut, f_status = fut_after_bell(fut, off_c)
    is_official = f_status == "official"
    if fut:
        st.markdown({
            "official": "**Official close** — OI and its change from the evening file "
                        "(bhavcopy); price and volume from NSE's last print.",
            "part": "**Part official** — the evening file covers some contracts; the rest are "
                    "NSE's own print, marked (provisional).",
            "unchecked": "**NSE's after-bell print — not confirmed.** A 15:40 stamp does not "
                         "mean corrected: the evening file often differs, even in sign. "
                         "Official when the evening file is in.",
            "live": "**Provisional — live open interest.** Price and premium are fine; the OI "
                    "change and its word can be the WRONG SIGN until the evening file.",
        }[f_status])
        F = fut.get("F") or {}
        if F:
            ft = pd.DataFrame([dict(expiry=k, last=v[0], prev=v[1], oi=v[2], doi=v[3], vol=v[4])
                               for k, v in F.items()])
            ft["chg %"] = (ft["last"] / ft["prev"] - 1) * 100
            ft["OI chg %"] = ft["doi"] / (ft["oi"] - ft["doi"]) * 100
            ft["premium bps"] = (ft["last"] / fut.get("s") - 1) * 1e4 if fut.get("s") else None
            ft["read"] = ["expires today" if e == day.isoformat() else
                          (fut_word(c, d) or "—") + ("" if is_official or e in off_c or
                                                     not fut_word(c, d) else " (provisional)")
                          for e, c, d in zip(ft["expiry"], ft["last"] - ft["prev"], ft["doi"])]
            st.dataframe(ft[["expiry", "last", "chg %", "premium bps", "oi", "doi", "OI chg %",
                             "vol", "read"]], hide_index=True, width="stretch",
                         column_config={
                             "oi": st.column_config.NumberColumn("OI", format="%,d",
                                                                 help="Futures OI, contracts."),
                             "doi": st.column_config.NumberColumn("ΔOI", format="%+,d",
                                                                  help="Change vs yesterday."),
                             "vol": st.column_config.NumberColumn("Volume", format="%,d"),
                             "chg %": st.column_config.NumberColumn(format="%+.2f"),
                             "OI chg %": st.column_config.NumberColumn(format="%+.2f"),
                             "premium bps": st.column_config.NumberColumn(
                                 format="%+.0f", help="Futures over the index, basis points."),
                             "read": st.column_config.TextColumn(
                                 help="Price change × OI change vs yesterday: long build "
                                      "(up, OI up), short build (down, OI up), short covering "
                                      "(up, OI down), long unwind (down, OI down).")})
    def _fut_lines_section():                                # closed dropdown (user, 30 Dec 2026)
        box, op = _lazy(st, "📉 Futures premium and OI change through the session", f"if_lazy_futlines_{code}")
        if not op:
            return
        with box:
            fs = fut_series(fut_rows)
            if not fs.empty:
                f1, f2 = st.columns(2)
                with f1:
                    _lines(st, fs[["premium bps"]], "futures premium, bps", height=170, fmt="+.0f")
                with f2:
                    _lines(st, fs[["oi %"]].rename(columns={"oi %": "futures OI vs yesterday %"}),
                           "OI change %", height=170, zero=True, fmt="+.2f")
            else:
                st.caption("No futures readings logged for this session.")
    _own_fragment(st, _fut_lines_section)
    tr0 = fut_track(code, day).get(0)
    if tr0:
        st.caption(f"📏 Live futures OI change vs the evening file, nearest contract, the "
                   f"{tr0['n']} logged session(s) before this one: same sign on {tr0['agree']}.")
    st.caption("Only the evening file (bhavcopy) counts as official here. NSE's own print after "
               "15:40 is sometimes corrected by then and sometimes not.")


_RECON_AT: list = [0.0]


def _fyers_meter(st) -> None:
    """Fyers Data-API calls used / remaining today (user, 10 Dec 2026), refreshed every 30 s.
    The page's own fragment so the count moves without redrawing the charts."""
    def body():
        try:
            u = fc.usage()
        except Exception as exc:                             # noqa: BLE001
            st.caption(f"Fyers API meter unavailable: {exc}")
            return
        used, cap, left = u["used"], u["cap"], u["left"]
        if u["capped"]:
            head = (f"🚫 **Fyers API: daily limit reached at {u['cap_at']}** — {used:,} used, "
                    f"**0 of {cap:,} left** (broker's reply). Option chains run on NSE until the "
                    f"daily reset.")
        else:
            head = (f"📶 **Fyers API today: {used:,} used · {left:,} remaining** of {cap:,} "
                    f"(broker's daily cap) · page budget {u['budget']:,} → "
                    f"**{u['budget_left']:,}** left before it switches to NSE")
        st.progress(min(1.0, used / cap) if cap else 0.0, text=head)
        src = ("**Fyers serving** — nearest expiry every "
               f"{u['every']:.0f} s" if u["why_not"] is None else f"**NSE serving** — {u['why_not']}")
        st.caption(f"{src} · projected by 15:30 ≈ **{u['projected']:,}** calls · "
                   + ("" if u["token_ok"] else "⚠️ ") + u["token"]
                   + " · counted on this PC; Tradebot and the Intraday board no longer use "
                   "this login, so it is the account's use.")
        try:
            _fyers_login_row(st, u["token_ok"])
        except Exception as exc:                             # noqa: BLE001 - never block
            st.caption(f"Fyers login button unavailable: {type(exc).__name__}: {exc}")
    if hasattr(st, "fragment"):
        st.fragment(run_every="30s")(body)()
    else:
        body()


def _board_url(st) -> str:
    try:
        port = int(st.get_option("server.port") or 8055)
    except Exception:                                        # noqa: BLE001 - stub / no option
        port = 8055
    return f"http://localhost:{port}/?lane=indexfno"


FYERS_SOON_S = 2 * 3600          # under this left on the token: amber, 'log in again'
FYERS_BTN_CSS = """<style>
/* solid fills (user, 11 Dec 2026): green = logged in, amber = ending soon; the red
   'Log in' is Streamlit's own primary. Text and icon inherit, so the ✓ turns white too. */
.st-key-if_fyers_ok a, .st-key-if_fyers_ok button {background:#2e7d32 !important;
  border:1px solid #2e7d32 !important; color:#ffffff !important;}
.st-key-if_fyers_ok a *, .st-key-if_fyers_ok button * {color:#ffffff !important;}
.st-key-if_fyers_ok a:hover, .st-key-if_fyers_ok button:hover {background:#388e3c !important;
  border-color:#66bb6a !important;}
.st-key-if_fyers_soon a, .st-key-if_fyers_soon button {background:#f5b041 !important;
  border:1px solid #f5b041 !important; color:#1b1b1b !important;}
.st-key-if_fyers_soon a *, .st-key-if_fyers_soon button * {color:#1b1b1b !important;}
.st-key-if_fyers_soon a:hover, .st-key-if_fyers_soon button:hover {background:#f8c471 !important;}
</style>"""


def _hm(sec: float) -> str:
    m = max(0, int(sec // 60))
    return f"{m // 60}h {m % 60}m" if m >= 60 else f"{m}m"


def fyers_button_state(tok: dict) -> tuple:
    """(key, label, icon, type) for the login button from live.fyers_token_status():
    logged in = green tick + time left; under 2 h left = amber 'log in again'; expired /
    missing = the red primary 'Log in to Fyers' (user, 11 Dec 2026)."""
    left = float(tok.get("left_s") or 0.0)
    if tok.get("usable") and left >= FYERS_SOON_S:
        return ("if_fyers_ok", f"Fyers logged in · {_hm(left)} left", ":material/check_circle:",
                "secondary")
    if tok.get("usable") and left > 0:
        return ("if_fyers_soon", f"Fyers token ends in {_hm(left)} — log in again",
                ":material/schedule:", "secondary")
    return "if_fyers_off", "Log in to Fyers", ":material/key:", "primary"


def _fyers_login_row(st, token_ok: bool) -> None:
    """🔑 one click to Fyers' login; the app's own listener on 127.0.0.1:8085 catches the
    redirect, saves the token and sends the browser back here (user, 11 Dec 2026). Inside the
    meter's 30-s fragment, so the button turns green by itself after the login. Logged in =
    a green ✓ button with the time left (clicking it logs in again — harmless, the new token
    replaces the old)."""
    err = flog.ensure_listener(board=_board_url(st))
    url = None if err else flog.login_url()
    last = flog.last_result()
    try:
        tok = fc.live.fyers_token_status()
    except Exception:                                        # noqa: BLE001
        tok = {"usable": token_ok, "left_s": FYERS_SOON_S if token_ok else 0}
    key, label, icon, kind = fyers_button_state(tok)
    help_ = (("Already logged in — the token works until 06:00 tomorrow. Clicking logs in "
              "again (harmless: the new token replaces the old). " if key == "if_fyers_ok"
              else "")
             + "Opens Fyers' login (FY ID, PIN, TOTP) in a new tab. After it, Fyers sends the "
             f"browser to {flog.redirect_uri()} — this app catches it, saves the day's token "
             "(eqbtst data/secrets/), shows a green tick and goes back to the board. The "
             "option chains switch to Fyers within a minute; nothing to restart. Finish the "
             "login within ~1 minute of the code (Fyers' rule). The token dies at 06:00 the "
             "next morning, whenever it was made.")
    if url:
        st.markdown(FYERS_BTN_CSS, unsafe_allow_html=True)
        st.link_button(label, url, type=kind, icon=icon, help=help_, key=key)
    elif err:
        st.caption(("✅ Fyers logged in · " if key == "if_fyers_ok" else "")
                   + f"🔑 login button off: {err}")
    if last and not last["ok"]:
        st.caption(f"❌ Fyers login at {last['at'][11:16]} failed — {last['msg']}")
    elif last and key != "if_fyers_ok":
        st.caption(f"✅ Fyers login at {last['at'][11:16]} — token saved · {last['msg']}")


def render_page(st) -> None:
    """The Index F&O Management lane. `st` is injected (this module never imports streamlit)."""
    st.title("📊 Index F&O Management — the option chain, strike by strike")
    st.markdown("🧭 **No arrow on this page.** It shows where calls and puts are being opened "
                "and closed on the 17 strikes around the money, live from Fyers (NSE when "
                "Fyers cannot serve). It does not forecast — see 'How to read this page'.")
    _fyers_meter(st)
    with st.expander("How to read this page"):
        st.markdown(HELP)
    ensure_poller()
    if time.time() - _RECON_AT[0] > RECONCILE_EVERY:     # scores any finished day once its
        _RECON_AT[0] = time.time()                       # evening file is in
        try:
            reconcile()
        except Exception as exc:                             # noqa: BLE001
            _log_error("recon", f"{type(exc).__name__}: {exc}")
    code = st.segmented_control("Index", list(CODES), default="NIFTY",
                                format_func=lambda c: DISPLAY[c], key="if_index") or "NIFTY"
    today = _now().date()
    days = [d for d in logged_days(code) if d != today]
    opts = ["live"] + days
    covs = {}
    for d in [today] + days:
        try:
            covs[d] = day_coverage(code, d)
        except Exception as exc:                             # noqa: BLE001
            _log_error("coverage", f"{type(exc).__name__}: {exc}")
            covs[d] = {}

    def _day_label(d):
        c = covs.get(today if d == "live" else d) or {}
        if d == "live":
            return ("Today (live)" if c.get("pct") is None or not c.get("n")
                    else f"Today (live) · {c['pct']:.0f}% captured so far")
        tag = " · Fyers import" if c.get("src") == "fyers" else ""
        return (f"{d:%a %d %b %Y} (logged){tag}" if c.get("pct") is None
                else f"{d:%a %d %b %Y} · {c['pct']:.0f}% captured{tag}")

    pick = st.selectbox("Session", opts, index=0, key=f"if_day_{code}", format_func=_day_label,
                        help="The % is the share of 09:15–15:30 the log holds for the nearest "
                             "expiry. A silence longer than 3 minutes between two readings "
                             "counts as missing (less those 3 minutes). 100% = no such gap.")
    live = pick == "live"
    day = today if live else pick
    note = coverage_note(covs.get(day) or {}, live)
    if note and (covs[day].get("n") or not live):
        st.caption(note)
    if live:
        touch(code)
        lat = load_latest(code)
        exps = [dt.date.fromisoformat(e) for e in lat.get("expiries") or []]
        if not exps and _claim():
            with st.spinner("Reading NSE…"):
                exps = poll_expiries(code)
        cap = captured_expiries(exps, today)
        if not cap:
            cap = [dt.date.fromisoformat(e) for e in logged_expiries(code, today)]
        if not cap:
            @st.fragment(run_every="5s")
            def _wait():                 # re-checks by itself; the writer may be elsewhere
                touch(code)
                if load_latest(code).get("expiries"):
                    st.rerun()
                st.info("Waiting for NSE's expiry list — the capture asks NSE within a few "
                        "seconds. This refreshes by itself.")
            _wait()
            return
        later = [e for e in exps if e >= today and e not in cap][:6]
        choices = cap + later
    else:
        choices = [dt.date.fromisoformat(e) for e in logged_expiries(code, day)]
        exps = choices
        if not choices:
            st.info("Nothing logged for that session.")
            return
    ekey = f"if_exp_{code}_{pick}"
    pend = st.session_state.pop("if_exp_pending", None)      # picked in the box by the grids
    if pend and pend[0] == ekey and pend[1] in choices:
        st.session_state[ekey] = pend[1]

    def _exp_label(e):
        return (_expiry_label(e, exps or choices, day)
                + ("" if not live or e in captured_expiries(exps, today)
                   else " · read only while open on screen"))

    exp = st.selectbox("Expiry", choices, index=0, key=ekey, format_func=_exp_label)
    st.session_state["if_exp_ctx"] = {"key": ekey, "choices": choices, "exp": exp,
                                      "label": _exp_label}
    if live:
        touch(code, exp)
        if exp.isoformat() not in (load_latest(code).get("chain") or {}) and _claim():
            with st.spinner("Reading the chain…"):
                poll_chain(code, exp)

    if live:
        # The live page used to REDRAW every 15 s whether or not anything had arrived: a draw
        # takes ~7 s (Altair specs for ~20 charts), so the page sat greyed out about half the
        # time and every hover tooltip was wiped (user, 7 Dec 2026 — after the close too).
        # Now a tiny watcher checks every 15 s and redraws only when live_stamp changes: a new
        # NSE reading, a clock turning orange / red, a new day.
        sk = f"if_live_stamp_{code}"

        @st.fragment
        def _live():
            if st.session_state.get("if_exp_pending"):
                st.rerun()                                   # whole page, with the new expiry
            try:
                touch(code, exp)
                # stamped BEFORE the draw: data landing mid-draw shows on the next tick
                st.session_state[sk] = live_stamp(code, exp.isoformat())
                t0 = time.perf_counter()
                _draw(st, code, exp.isoformat(), day, True)
                _log_draw(f"page {code}", time.perf_counter() - t0)
            except Exception as exc:                         # noqa: BLE001
                st.error(f"Index F&O could not draw this refresh: {type(exc).__name__}: {exc}")

        @st.fragment(run_every="15s")
        def _watch():
            touch(code, exp)                                 # keeps this expiry on fast capture
            if st.session_state.get("if_exp_pending"):
                st.rerun()
            try:
                s = live_stamp(code, exp.isoformat())
            except Exception:                                # noqa: BLE001 - redraw to be safe
                s = None
            if s is None or s != st.session_state.get(sk):
                st.rerun()                                   # the whole page, once
        _live()
        _watch()
    else:
        @st.fragment
        def _past():
            if st.session_state.get("if_exp_pending"):
                st.rerun()
            try:
                _draw(st, code, exp.isoformat(), day, False)
            except Exception as exc:                         # noqa: BLE001
                st.error(f"Could not rebuild {day:%d %b}: {type(exc).__name__}: {exc}")
        _past()
    try:
        from . import index_scorecard
        index_scorecard.render(st, code)
    except Exception as exc:                                 # noqa: BLE001
        st.caption(f"Scorecard not shown: {type(exc).__name__}: {exc}")
    try:
        from . import index_scorecard
        index_scorecard.render_ws(st, code)
    except Exception as exc:                                 # noqa: BLE001
        st.caption(f"Wrong-side scorecard not shown: {type(exc).__name__}: {exc}")


def capture(until: dt.time = dt.time(15, 45)) -> None:
    """Headless capture (python -m eqbtst.index_fno capture). Normally not needed: the
    dashboard starts this poller, and index_mgmt's scheduled capture starts it too."""
    print(f"[{_now():%d %b %H:%M:%S}] index F&O capture starting (pid {os.getpid()})", flush=True)
    try:
        compress_old_logs()
        reconcile()
    except Exception:                                        # noqa: BLE001
        pass
    ensure_poller()
    try:
        while _now().time() < until and _now().weekday() < 5:
            time.sleep(30)
    finally:
        stop_poller()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "capture":
        capture()
