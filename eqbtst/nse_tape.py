"""
nse_tape.py — REAL intraday volume for the NSE-fed Intraday board (10 Dec 2026).

THE GAP. With the board on NSE's website (config.BOARD_FEED), intraday bars come from NSE's
minute price points, which carry NO volume. The footprint trigger needs volume TWICE: the pace
leg (on pace for >= VOL_TH x a normal day) and the path leg (close >= CVWAP_TH above session
VWAP — and a running VWAP is built from volume; at volume 0 it collapses onto price and the leg
can never pass). So on NSE the trigger was dead.

THE SOURCE. NSE's bulk quote (equity-stock-indices, NIFTY 500, one call) carries each stock's
CUMULATIVE day volume (totalTradedVolume, shares) and traded value (totalTradedValue, Rs).
value / volume is the exact session VWAP (RELIANCE 10 Dec 09:43: 2,146,794,628 / 1,630,832 =
1,316.4). Sampling it once a minute and differencing gives each bar's REAL volume and value —
measured from the exchange, not estimated.

THE TAPE. data/nse_tape/tape_YYYYMMDD.jsonl, one line per NSE refresh in 09:15-15:31:
    {"t": NSE's lastUpdateTime (max over rows), "r": {sym: [ltp, cum_volume, cum_value]}}
Written by the always-on capture process (index_fno's writer loop calls tick()), so it fills
whether or not the board is open. Bars before the first snapshot of the day get volume 0 and
the first snapshot's cumulative volume lands on the bar that holds it: the running totals are
exact from there on, so a trigger can be seen only from the tape's start ("first seen").
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

TAPE_DIR = Path(__file__).resolve().parent.parent / "data" / "nse_tape"
TAPE_EVERY = 60.0
KEEP_DAYS = 15
SESSION = (dt.time(9, 15), dt.time(15, 31))

_STATE = {"at": 0.0, "last_t": None, "day": None}
_LOCK = threading.Lock()
_MEMO: dict = {}          # day -> (mtime, {sym: (t ndarray[datetime64], vol, val)})


def _path(day: dt.date) -> Path:
    return TAPE_DIR / f"tape_{day:%Y%m%d}.jsonl"


def snapshot(rows: dict) -> dict | None:
    """Bulk-quote rows -> one tape line, or None when nothing usable."""
    out, stamp = {}, ""
    for sym, r in (rows or {}).items():
        try:
            v, val = float(r.get("totalTradedVolume") or 0), float(r.get("totalTradedValue") or 0)
            px = float(r.get("lastPrice") or 0)
        except (TypeError, ValueError):
            continue
        if v > 0 and val > 0 and px > 0:
            out[sym] = [px, v, round(val, 2)]
            stamp = max(stamp, str(r.get("lastUpdateTime") or ""))
    if not out or not stamp:
        return None
    return {"t": stamp.replace(" ", "T"), "r": out}


def tick(now: dt.datetime | None = None, fetch=None) -> bool:
    """Record one snapshot if due (every TAPE_EVERY in the session, new NSE stamp only).
    Never raises. True when a line was written."""
    now = now or dt.datetime.now()
    try:
        if now.weekday() >= 5 or not (SESSION[0] <= now.time() <= SESSION[1]):
            return False
        with _LOCK:
            if time.time() - _STATE["at"] < TAPE_EVERY:
                return False
            _STATE["at"] = time.time()
        if fetch is None:
            from . import nse_fallback
            fetch = nse_fallback._bulk_rows
        snap = snapshot(fetch())
        if not snap or snap["t"][:10] != now.date().isoformat():
            return False                                   # a holiday: NSE serves an old day
        p = _path(now.date())
        with _LOCK:
            if _STATE["day"] != now.date():
                _STATE["day"], _STATE["last_t"] = now.date(), _last_stamp(p)
            if _STATE["last_t"] and snap["t"] <= _STATE["last_t"]:
                return False                               # NSE has nothing newer
            TAPE_DIR.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(snap, separators=(",", ":")) + "\n")
            _STATE["last_t"] = snap["t"]
        _housekeep(now.date())
        return True
    except Exception:                                              # noqa: BLE001
        return False


def _last_stamp(p: Path) -> str | None:
    try:
        last = None
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        return json.loads(last)["t"] if last else None
    except (OSError, ValueError, KeyError):
        return None


def _housekeep(today: dt.date) -> None:
    """Gzip finished days, drop days older than KEEP_DAYS (once a day is enough)."""
    if _STATE.get("kept") == today:
        return
    _STATE["kept"] = today
    for p in TAPE_DIR.glob("tape_*.jsonl*"):
        try:
            d = dt.datetime.strptime(p.name[5:13], "%Y%m%d").date()
        except ValueError:
            continue
        if (today - d).days > KEEP_DAYS:
            p.unlink(missing_ok=True)
        elif d < today and p.suffix == ".jsonl":
            gz = p.with_suffix(".jsonl.gz")
            with p.open("rb") as src, gzip.open(gz, "wb") as dst:
                dst.write(src.read())
            p.unlink(missing_ok=True)


_LOAD_LOCK = threading.Lock()


def _load(day: dt.date) -> dict:
    """{sym: (t, cum_vol, cum_val, px)} for `day`, cached until the file changes.

    Several days stay in memory (up to KEEP_DAYS + a few): the gap backfill below reads the
    PAST days for every symbol from a thread pool, and a one-day memo thrashed — each
    alternate-day read re-parsed a whole gzip file."""
    p = _path(day)
    gz = p.with_suffix(".jsonl.gz")
    src = p if p.exists() else gz if gz.exists() else None
    if src is None:
        return {}
    m = src.stat().st_mtime
    hit = _MEMO.get(day)
    if hit and hit[0] == m:
        return hit[1]
    with _LOAD_LOCK:
        hit = _MEMO.get(day)
        if hit and hit[0] == m:
            return hit[1]
        opener = gzip.open if src.suffix == ".gz" else open
        acc: dict = {}
        with opener(src, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    j = json.loads(line)
                except ValueError:
                    continue
                t = j.get("t")
                for sym, (px, v, val) in (j.get("r") or {}).items():
                    acc.setdefault(sym, []).append((t, v, val, px))
        out = {}
        for sym, xs in acc.items():
            xs.sort()
            out[sym] = (np.array([np.datetime64(x[0]) for x in xs]),
                        np.maximum.accumulate(np.array([x[1] for x in xs], float)),
                        np.maximum.accumulate(np.array([x[2] for x in xs], float)),
                        np.array([x[3] for x in xs], float))
        if len(_MEMO) > KEEP_DAYS + 5:
            _MEMO.clear()
        _MEMO[day] = (m, out)
        return out


def tape_days(before: dt.date) -> list[dt.date]:
    """Sessions with a tape file, strictly before `before`, oldest first."""
    out = []
    for p in TAPE_DIR.glob("tape_*.jsonl*"):
        try:
            d = dt.datetime.strptime(p.name[5:13], "%Y%m%d").date()
        except ValueError:
            continue
        if d < before:
            out.append(d)
    return sorted(set(out))


def bars_for_day(sym: str, day: dt.date, freq_min: int = 15) -> pd.DataFrame:
    """A PAST session's OHLC bars rebuilt from the tape's once-a-minute LTP samples, with the
    tape's real per-bar volume/value. High/low are from minute samples (same caveat as the
    live NSE-built bars). Empty when the tape has nothing for the symbol that day."""
    tape = _load(day).get(sym)
    if tape is None or not len(tape[0]):
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    t, _, _, px = tape
    ts = pd.to_datetime(t)
    ok = (ts.time >= SESSION[0]) & (ts.time < dt.time(15, 30))
    pts = pd.DataFrame({"ts": ts[ok], "px": px[ok]})
    if pts.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    g = pts.set_index("ts")["px"].groupby(
        pd.Grouper(freq=f"{freq_min}min", origin="start_day", offset="9h15min"))
    b = g.agg(["first", "max", "min", "last"]).dropna().reset_index()
    b.columns = ["ts", "open", "high", "low", "close"]
    b["volume"] = 0.0
    return with_volume(sym, b, freq_min)


def fill_gaps(sym: str, cached: pd.DataFrame, today: dt.date | None = None) -> pd.DataFrame:
    """15m bars for PAST sessions the candle cache is missing, rebuilt from the tape.

    THE HOLE THIS CLOSES (14 Dec 2026). With the board on NSE, the 15m cache only grows while
    the Intraday board is open (live._keep_nse_15m). A session nobody opened the board on —
    Fri 11 Dec — never reached the cache, so the newest prior day was older than the previous
    session, live._prior_15m called the history stale, and EVERY 1h/2h/4h frame of all 249
    names read n/a: the BTST (1h×4h) and Intraday (15m×1h) presets showed LONG 0 / SHORT 0.
    The tape is written by the always-on capture process whether or not the board is open,
    so it holds those sessions. Only bars whose timestamp the cache does NOT have are returned:
    a broker bar already in the cache is never overwritten."""
    today = today or dt.date.today()
    have = set(pd.to_datetime(cached["ts"])) if cached is not None and not cached.empty else set()
    parts = []
    for d in tape_days(today):
        b = bars_for_day(sym, d, 15)
        if b.empty:
            continue
        b = b[~b["ts"].isin(have)]
        if not b.empty:
            parts.append(b[["ts", "open", "high", "low", "close", "volume"]])
    if not parts:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    return pd.concat(parts, ignore_index=True)


def with_volume(sym: str, bars: pd.DataFrame, freq_min: int) -> pd.DataFrame:
    """NSE-built price bars (volume 0) + the tape's REAL volume and value per bar.

    Each bar [ts, ts + freq) gets cum(at the last snapshot inside or before its end) − cum(at
    the last snapshot before its start); a bar after the last snapshot gets nothing yet (its
    trades are not seen). Adds a 'value' column (Rs) so VWAP can be the exchange's own
    value / volume. Returns the bars unchanged when the tape has nothing for the symbol."""
    if bars is None or bars.empty:
        return bars
    day = pd.Timestamp(bars["ts"].max()).date()
    tape = _load(day).get(sym)
    if tape is None or not len(tape[0]):
        return bars
    t, cv, cval = tape[:3]
    start = bars["ts"].to_numpy("datetime64[ns]")
    end = start + np.timedelta64(freq_min, "m")
    tt = t.astype("datetime64[ns]")

    def at(edges):               # cumulative at the last snapshot AT or before each edge
        i = np.searchsorted(tt, edges, side="right") - 1
        ok = i >= 0
        v = np.where(ok, cv[np.clip(i, 0, None)], 0.0)
        val = np.where(ok, cval[np.clip(i, 0, None)], 0.0)
        return v, val
    v1, val1 = at(end)
    v0, val0 = at(start)
    out = bars.copy()
    out["volume"] = np.clip(v1 - v0, 0, None)
    out["value"] = np.clip(val1 - val0, 0, None)
    out.attrs.update(bars.attrs)
    out.attrs["tape_from"] = str(t[0])[11:16]
    return out


def session_vwap_series(bars: pd.DataFrame) -> np.ndarray | None:
    """Running session VWAP per bar from the exchange's value / volume (None without a
    'value' column). Bars before any volume carry NaN."""
    if "value" not in bars.columns:
        return None
    cv = np.cumsum(bars["volume"].to_numpy(float))
    cval = np.cumsum(bars["value"].to_numpy(float))
    return np.where(cv > 0, cval / np.where(cv > 0, cv, 1), np.nan)
