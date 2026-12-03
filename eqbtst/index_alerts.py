"""Alerts for the Index F&O lane that reach the user with the page closed (user, 26 Nov 2026).

WHAT. The page's notes (⚡ unusual block, 🏆 biggest of the cycle, ↗ wrong-side strike,
🌡 day size) only existed while the page was drawn. This module computes them in the
CAPTURE WRITER (whichever process holds data/index_fno/poller.lock: the scheduled task or the
dashboard), stores each one ONCE per day in data/index_fno/alerts_YYYYMMDD.jsonl, and pushes
a Windows notification for the new ones. The page reads the same file (🔔 strip, pop-up,
optional beep), so the laptop, the page and any later look all see one record.

PLUS one alert the page never had: 🌅 OPENING BLOCK. The day alert never judges 09:15-09:30
(it counts from yesterday's close, so NSE's correction of the provisional close sits in it).
That left the earliest big positions silent. Here the biggest first-block change (as a share
of its side's ladder OI) is named when it beats OPEN_Q of THIS index's own past opening
blocks (against today's ladder alone every open looks big: the ATM rush) — labelled as
possibly holding the correction.

WHAT IT IS NOT. None of these forecast direction (tested: early writing, wrong-side strikes,
OI surges, grid colour — all null). 🌡 forecasts SIZE (out of sample day-IC +0.4..+0.6).

FAILURE RULES
  * a reading older than STALE_MIN at scan time -> no scan (never alert on a frozen feed)
  * an event older than FRESH_MIN when first seen (process started late, laptop woke) is
    RECORDED but not pushed: a 10:00 wrong-side strike announced at 13:00 is noise
  * one Windows notification per index per scan (several new alerts are listed in one)
  * expiry day after 14:00: block alerts recorded, not pushed (positions settling)
  * an alert says OI, premium, IV and volume, then the inferred word
    (index_fno.probable; what it is worth is in the page's hover). No arrow: after a flagged block the index went the
    old arrow's way 46-50% of the time (103 sessions, 1 Dec 2026)
  * a block is flagged while it RUNS, on what it holds so far: the text says 'block still
    running'. Once it has ended (+2 min) the stored text is replaced ONCE by the final numbers
    (finalize; never a second notification), or says that it no longer qualifies. Until
    1 Dec 2026 the half-finished text stayed for good (21 of 21 in a three-session replay)
  * ↩ UNDONE: half of an alerted OI change gone within the hour is an alert of its own
  * while NSE serves two figures for yesterday's OI, the opening-block alert stays silent
  * the toast is a fire-and-forget PowerShell call; it failing never touches capture
  * Windows Focus Assist / Do Not Disturb hides toasts — the 🔔 strip keeps them
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from . import index_fno as f
from . import index_mgmt as im

# RECORDED vs PUSHED. Everything is recorded (the 🔔 strip). A Windows notification only for
# what is rare — tuned on 12 sessions × 4 indices (26 Nov 2026), where recording everything
# came to ~8 alerts per index per day:
#   ⚡ block  ratio ≥ PUSH_BLOCK_X and share ≥ PUSH_BLOCK_SHARE  -> 0.46 per index-day
#   🏆 cycle  ≥ PUSH_CYCLE_X × the previous record                 -> 0.38 per index-day
#   🌅 open   above the index's own OPEN_Q of past opening blocks  -> ~0.1 per index-day
#   🌡 size   'wild' only;  ↗ wrong-side never (tested: no edge)
PUSH_BLOCK_X, PUSH_BLOCK_SHARE = 10.0, 0.02
PUSH_CYCLE_X = 1.5
PUSH_CYCLE_X_EXP = 3.0    # expiry day sets records easily (26 in 7 index-days vs 31 in 45)
REC_MIN_ABS = 100         # contracts: smaller blocks are not even recorded (Fin Nifty '+9')
PUSH_MIN_ABS = 500        # contracts: a ratio on a near-empty chain is not news (26 Nov 2026:
                          # Fin Nifty's fresh Dec contract, '+38 contracts = 19x the day's big blocks')
SIZE_FROM = dt.time(9, 30)  # 5 minutes in, a 2x ratio is common (20 Nov: 3 indices 'wild' at
                            # 09:20); 09:30 is the first time the out-of-sample check covered
OPEN_Q, OPEN_MIN_DAYS, OPEN_LOOKBACK = 0.90, 8, 40
MINS = 15                 # block size the engine judges (the page's default)
SCAN_EVERY = 120.0        # s per index
STALE_MIN = 6             # the last reading must be this fresh to scan
FRESH_MIN = 20            # older events are recorded, not pushed
SCAN_FROM, SCAN_TO = dt.time(9, 20), dt.time(15, 31)
FINAL_TO = dt.time(15, 50)           # after SCAN_TO only the last blocks' texts are settled
SETTLED = pd.Timedelta(minutes=2)    # a block is final this long after its end (f.evidence)
RUNNING = " · block still running"
SIZE_LEVELS = ((1.75, "wild"), (1.25, "busy"))
SIZE_UNTIL = dt.time(11, 0)          # after this the range is most of the day, not a forecast
SETTLE_FROM = dt.time(14, 0)         # expiry day: block alerts not pushed from here
ICON = {"size": "🌡", "open": "🌅", "block": "⚡", "cycle": "🏆", "wrong": "↗", "undo": "↩"}
_LAST: dict = {}
_STATE = {"toast_fail": 0}


# ── store ────────────────────────────────────────────────────────────────────────────────
def path(day: dt.date):
    return f.DATA_DIR / f"alerts_{day:%Y%m%d}.jsonl"


def load(day: dt.date, code: str | None = None, latest: bool = False) -> list:
    """The day's alert rows (append order). latest=True: one row per id, its newest."""
    rows = [r for r in im._load_jsonl(path(day)) if code is None or r.get("code") == code]
    if not latest:
        return rows
    by = {}
    for r in rows:
        by[r.get("id")] = r
    return list(by.values())


def settings() -> dict:
    try:
        j = json.loads((f.DATA_DIR / "notify.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        j = {}
    return {"windows": bool(j.get("windows", True))}


def save_settings(d: dict) -> None:
    im._write_json(f.DATA_DIR / "notify.json", d)


def _beat(code: str, now: dt.datetime) -> None:
    p = f.DATA_DIR / "alerts_beat.json"
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        j = {}
    j[code] = now.isoformat(timespec="seconds")
    im._write_json(p, j)


def last_scan(code: str) -> dt.datetime | None:
    try:
        j = json.loads((f.DATA_DIR / "alerts_beat.json").read_text(encoding="utf-8"))
        return dt.datetime.fromisoformat(j[code])
    except (OSError, ValueError, KeyError):
        return None


def plain(md: str) -> str:
    """Markdown of the page -> plain text for a notification."""
    s = re.sub(r":(?:orange|gray|grey|green|red)\[([^\]]*)\]", r"\1", md)
    return s.replace("**", "").replace("★", "").strip()


# ── compute ──────────────────────────────────────────────────────────────────────────────
def opening_block(stt: pd.DataFrame) -> dict | None:
    """The biggest first-block (09:15-09:30) OI change on the ladder as a share of its side's
    ladder OI: {K, side, d_oi, share, state, t}. None until the first block has closed."""
    if stt.empty or stt["block"].nunique() < 2:
        return None
    fb = stt[stt["block"] == stt["block"].min()].dropna(subset=["d_oi", "oi"]).copy()
    if len(fb) < 8:
        return None
    side_oi = fb.groupby("side")["oi"].sum()
    fb["share"] = fb["d_oi"].abs() / fb["side"].map(side_oi).replace(0, np.nan)
    fb = fb.dropna(subset=["share"])
    if fb.empty:
        return None
    r = fb.loc[fb["share"].idxmax()]
    return dict(K=float(r["K"]), side=r["side"], d_oi=float(r["d_oi"]),
                share=float(r["share"]), state=r["state"], t=r["t"])


def open_history(code: str, day: dt.date) -> list:
    """The opening-block share of up to OPEN_LOOKBACK earlier logged sessions (nearest
    expiry, the page's ladder), cached per day in data/index_fno/open_block_hist.json."""
    from .index_scorecard import ladder_for
    p = f.DATA_DIR / "open_block_hist.json"
    try:
        cache = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    out, dirty = [], False
    days = [d for d in f.logged_days(code) if d < day][-OPEN_LOOKBACK:]
    for d in days:
        k = f"v1_{code}_{d.isoformat()}"
        if k not in cache:
            v = None
            try:
                exps = [e for e in f.logged_expiries(code, d) if e >= d.isoformat()]
                rows = f.chain_log(code, d, exps[0]) if exps else []
                if rows:
                    ks, _, _ = ladder_for(rows, code, d)
                    ob = opening_block(f.strike_states(f.frame(rows), ks, MINS, "premium")) \
                        if ks else None
                    v = ob["share"] if ob else None
            except Exception:                                # noqa: BLE001
                continue                     # a locked / unreadable log: ask again next time
            cache[k], dirty = v, True
        if cache[k] is not None:
            out.append(float(cache[k]))
    if dirty:
        im._write_json(p, cache)
    return out


def block_done(day: dt.date, blk: str, last_t) -> bool:
    """Has the block (its 'HH:MM' start) ended, with SETTLED more minutes read? The session's
    last block has no later reading: 15:28 is as late as it gets."""
    end = pd.Timestamp(f"{day} {blk}") + pd.Timedelta(minutes=MINS)
    shut = pd.Timestamp(f"{day} 15:30")
    return pd.Timestamp(last_t) >= min(end + SETTLED, shut - SETTLED)


def unsettled(day: dt.date, code: str, last_t) -> list:
    """The stored ⚡ / 🏆 alerts whose block has ended but whose text is still the half one."""
    return [r for r in load(day, code, latest=True)
            if r.get("kind") in ("block", "cycle") and r.get("blk") and not r.get("final")
            and block_done(day, r["blk"], last_t)]


def finalize(code: str, day: dt.date, rows: list, events: list, ok: set,
             now: dt.datetime) -> int:
    """Replace the text of every `unsettled` alert with what the whole block holds: once, under
    the same id, keeping whether it was pushed. An id the scan no longer returns (and whose
    rule did run: `ok`) says so. Returns how many."""
    if not rows:
        return 0
    last_t = str(rows[-1].get("t", ""))[:19]
    new = {e["id"]: e for e in events}
    write = []
    for old in unsettled(day, code, last_t):
        e = new.get(old["id"])
        keep = dict(old, final=True, kt=last_t, t1=old.get("t1") or old["t"],
                    seen=now.isoformat(timespec="seconds"))
        if e is not None:
            write.append(dict(keep, text=e["text"], t=e["t"], d_oi=e["d_oi"]))
        elif old["kind"] in ok:
            s = f.strike_states(f.frame(rows), [old["K"]], MINS)
            z = s[(s["side"] == old["side"])
                  & (s["block"] == pd.Timestamp(f"{day} {old['blk']}"))]
            x = float(z["d_oi"].iloc[0]) if len(z) else np.nan
            what = "unusual" if old["kind"] == "block" else "the biggest of its cycle"
            write.append(dict(
                keep, gone=True,
                text=f"{f.DISPLAY.get(code, code)} {old['blk']} · {old['K']:,.0f} "
                     f"{'call' if old['side'] == 'CE' else 'put'}: flagged at OI "
                     f"{old['d_oi']:+,.0f} while the block ran, "
                     + (f"{x:+,.0f} when it ended" if np.isfinite(x) else "no figure at its end")
                     + f". No longer {what}."))
    if write:
        with path(day).open("a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in write))
    return len(write)


def _ev(code, kind, key, t, text, push=True, r=None) -> dict:
    e = dict(id=f"{code}:{kind}:{key}", code=code, kind=kind, t=str(pd.Timestamp(t))[:19],
             text=text, push=push)
    if r is not None:                       # what undo_events needs to follow it up
        e.update(K=float(r["K"]), side=r["side"], d_oi=float(r["d_oi"]),
                 blk=f"{pd.Timestamp(r['block']):%H:%M}")
    return e


def undo_events(code: str, day: dt.date, rows: list) -> list:
    """↩ for every STORED ⚡ / 🏆 alert of the day whose OI change is half gone within the hour.
    From the stored alerts, not from a fresh scan: a record fully taken back drops out of the
    scan (judgeable calls it a corrected print), and that is the one worth telling."""
    old = [e for e in load(day, code, latest=True)
           if e.get("kind") in ("block", "cycle") and e.get("d_oi") and not e.get("gone")]
    if not old or not rows:
        return []
    df, out, nm = f.frame(rows), [], f.DISPLAY.get(code, code)
    # one change can be both ⚡ and 🏆: one ↩, pushed when either was
    by: dict = {}
    for e in old:
        by.setdefault((e["K"], e["side"], e["blk"]), []).append(e)
    for (K, side, blk), es in by.items():
        e = es[-1]
        tb = f.taken_back(df, K, side, e["t"], e["d_oi"])
        if tb and tb["t"] is not None:
            out.append(_ev(code, "undo", f"{K:.0f}:{side}:{blk}", tb["t"],
                           f"{nm} {blk} · {K:,.0f} {'call' if side == 'CE' else 'put'} OI "
                           f"{e['d_oi']:+,.0f}: half of it was "
                           f"{'gone' if e['d_oi'] > 0 else 'refilled'} by "
                           f"{pd.Timestamp(tb['t']):%H:%M}.",
                           push=any(x.get("pushed") for x in es)))
    return out


def scan(code: str, day: dt.date, rows: list, ok: set | None = None) -> list:
    """Every alert the day's rows hold so far (point in time: only `rows`). Pure apart from
    the cycle's cached past-day maxima and DCM's ADR. `ok` collects the kinds whose rule ran
    to the end: only of those can a missing alert be said to have gone."""
    ok = set() if ok is None else ok
    from .index_scorecard import ladder_for
    out: list = []
    if not rows:
        return out
    rows, _, unsettled = f.steady_rows(rows, f.base_truth(
        code, day, str(rows[-1].get("e", ""))[:10]))
    latest = rows[-1]

    def running(r) -> str:
        done = block_done(day, f"{pd.Timestamp(r['block']):%H:%M}", latest["t"])
        return "" if done else RUNNING
    ks, centre, step = ladder_for(rows, code, day)
    if not ks:
        return out
    exp = str(latest.get("e", ""))[:10]
    expiry_day = exp == day.isoformat()
    nm = f.DISPLAY.get(code, code)
    df = f.frame(rows)

    # 🌡 day size: the highest level reached so far, only while it is still a forecast
    try:
        cal = f.or_calib()
        adr = f.recent_adr(code, day, int((cal or {}).get("adr_n", 5))) if cal else None
        if cal and adr is None and (cal.get("adr_fallback") or {}).get(code):
            adr = dict(adr=float(cal["adr_fallback"][code]), n=0, last=None)
        rd = f.open_range_read(code, rows, cal, adr) if cal and adr else None
        if rd and SIZE_FROM <= rd["t"].time() <= SIZE_UNTIL:
            for lvl, name in SIZE_LEVELS:
                if rd["ratio"] >= lvl:
                    txt = (f"{nm}: {name} open — high-low {rd['rng']:,.0f} pts by {rd['hm']} = "
                           f"{rd['ratio']:.1f}x a normal day at that time."
                           + (f" Rest of day typically {rd['q50']:,.0f} pts, 1 in 5 "
                              f"{rd['q80']:,.0f}+." if rd.get("q50") is not None else "")
                           + " Size, not direction.")
                    out.append(_ev(code, "size", name, rd["t"], txt, push=name == "wild"))
                    break
    except Exception as exc:                                 # noqa: BLE001
        f._log_error("alerts", f"{code} size: {type(exc).__name__}: {exc}")

    stt = f.strike_states(df, ks, MINS, "premium")
    if not stt.empty:
        # 🌅 the first block, which the day alert never judges: against this index's OWN past
        # opening blocks (the ATM rush makes every open look big against today's ladder)
        ob = opening_block(stt)
        if ob and not unsettled:
            hist = open_history(code, day)
            if (len(hist) >= OPEN_MIN_DAYS and abs(ob["d_oi"]) >= PUSH_MIN_ABS
                    and ob["share"] >= float(np.quantile(hist, OPEN_Q))):
                rank = float(np.mean(np.array(hist) < ob["share"]))
                out.append(_ev(
                    code, "open", f"{ob['K']:.0f}:{ob['side']}", ob["t"],
                    f"{nm} 09:15-09:30 · {ob['K']:,.0f} · "
                    f"{'call' if ob['side'] == 'CE' else 'put'} OI {ob['d_oi']:+,.0f} "
                    f"({ob['share']:.1%} of the ladder's "
                    f"{'call' if ob['side'] == 'CE' else 'put'} OI) — bigger than "
                    f"{rank:.0%} of the last {len(hist)} sessions' opening blocks. Counts from "
                    "yesterday's close, so NSE's correction of the provisional close can be "
                    "in it."))
        # ⚡ unusual blocks (the page's rule, 15-min blocks)
        al = f.unusual_blocks(stt, MINS)
        al = al[al["d_oi"].abs() >= REC_MIN_ABS]

        for _, r in al.iterrows():
            ln = plain(f.alert_lines(pd.DataFrame([r]), centre, None, expiry_day, MINS, df)[0])
            ln += running(r)
            settle = expiry_day and pd.Timestamp(r["block"]).time() >= SETTLE_FROM
            big = (r["ratio"] >= PUSH_BLOCK_X and (r["share"] or 0) >= PUSH_BLOCK_SHARE
                   and abs(r["d_oi"]) >= PUSH_MIN_ABS and not r["undone"])
            key = f"{r['K']:.0f}:{r['side']}:{r['block']:%H%M}"
            out.append(_ev(code, "block", key, r["t"], f"{nm} {ln}",
                           push=bool(big and not settle), r=r))
        ok.add("block")
        # 🏆 biggest of the cycle
        try:
            sp = f.stage_prior(code, day, exp, float(step or 0), MINS)
            if sp is not None:                 # weekly: the same stage of earlier weeks
                prior = sp["max"] if len(sp["weeks"]) >= f.STAGE_MIN else None
                what = (f"for {f.stage_name(sp['left'])} in {len(sp['weeks']) + 1} weeks "
                        f"({exp} contract)")
                bar = PUSH_CYCLE_X
            else:
                cp = f.cycle_prior(code, day, exp, float(step or 0), MINS)
                prior = cp["max"] if cp["logged"] else None
                what = f"of the {exp} contract's cycle"
                bar = PUSH_CYCLE_X_EXP if expiry_day else PUSH_CYCLE_X
            if prior is not None:
                rec = f.cycle_records(stt, prior, MINS)
                rec = rec[rec["a"] >= REC_MIN_ABS]
                for (_, r), ev in zip(rec.iterrows(), f.evidence(
                        df, rec, MINS, expiry_day, guess=True)):
                    b = r["beat"]
                    key = f"{r['side']}:{r['block']:%H%M}:{r['K']:.0f}"
                    push = bool(r["a"] / b["a"] >= bar and r["a"] >= PUSH_MIN_ABS and not (
                        expiry_day and pd.Timestamp(r["block"]).time() >= SETTLE_FROM))
                    out.append(_ev(
                        code, "cycle", key, r["t"],
                        f"{nm} biggest {'call' if r['side'] == 'CE' else 'put'} block "
                        f"{what}: {pd.Timestamp(r['block']):%H:%M} · "
                        f"{r['K']:,.0f} · {f.event_text(r['side'], r['d_oi'], ev)} "
                        f"({r['a'] / b['a']:.1f}x the previous record)."
                        + running(r), push=push, r=r))
                ok.add("cycle")
        except Exception as exc:                             # noqa: BLE001
            f._log_error("alerts", f"{code} cycle: {type(exc).__name__}: {exc}")

    # ↗ wrong-side strikes
    try:
        ws = f.wrong_side(df, ks)
        ev = ws["events"]
        if not ev.empty:
            for r in ev.itertuples():
                out.append(_ev(code, "wrong", f"{r.K:.0f}", r.confirmed,
                               f"{nm} {r.K:,.0f}: {r.heavy} heavier since {r.since:%H:%M}, "
                               f"index {r.pts:,.0f} pts {'below' if r.where == 'above' else 'above'}"
                               " and not reached. Tested: no edge — a description.",
                               push=False))
    except Exception as exc:                                 # noqa: BLE001
        f._log_error("alerts", f"{code} wrong-side: {type(exc).__name__}: {exc}")
    return out


# ── deliver ──────────────────────────────────────────────────────────────────────────────
_PS = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$t = [System.Security.SecurityElement]::Escape($env:EQ_TOAST_TITLE)
$b = [System.Security.SecurityElement]::Escape($env:EQ_TOAST_BODY)
$x = New-Object Windows.Data.Xml.Dom.XmlDocument
$x.LoadXml("<toast><visual><binding template='ToastGeneric'><text>$t</text><text>$b</text></binding></visual><audio src='ms-winsoundevent:Notification.Default'/></toast>")
$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show([Windows.UI.Notifications.ToastNotification]::new($x))
"""


def toast(title: str, body: str) -> bool:
    """A Windows notification, fire-and-forget. Text goes in through environment variables
    (no quoting of market text into a command line). False when not on Windows / failed."""
    if sys.platform != "win32" or os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    try:
        env = dict(os.environ, EQ_TOAST_TITLE=title[:120], EQ_TOAST_BODY=body[:600])
        subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy",
                          "Bypass", "-Command", _PS], env=env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=0x08000000)  # no window
        return True
    except Exception as exc:                                 # noqa: BLE001
        _STATE["toast_fail"] += 1
        if _STATE["toast_fail"] <= 3:
            f._log_error("alerts", f"toast: {type(exc).__name__}: {exc}")
        return False


def record(code: str, day: dt.date, events: list, now: dt.datetime) -> list:
    """Append the events not yet in the day's file; return the ones to push now.

    A RUNNING block is judged on what it holds so far, so an alert can first appear below
    the push bar and cross it minutes later (23 Nov 2026: Nifty's 09:30 call block was 1.3x
    the cycle record at 09:38 and 2.25x when the block closed). Such an alert is UPGRADED:
    a second row with the same id, its latest numbers and pushed=True — once."""
    last = {}
    for r in load(day):
        last[r.get("id")] = r
    cut = now - dt.timedelta(minutes=FRESH_MIN)
    stamp = now.isoformat(timespec="seconds")
    write, push = [], []
    for e in events:
        fresh = dt.datetime.fromisoformat(e["t"]) >= cut
        old = last.get(e["id"])
        if old is None:
            row = dict(e, seen=stamp, pushed=bool(e["push"] and fresh))
            write.append(row)
            if row["pushed"]:
                push.append(row)
        elif e["push"] and fresh and not old.get("pushed"):
            row = dict(e, seen=stamp, pushed=True, upgraded=True,
                       t1=old.get("t1") or old["t"])           # the first sighting stays
            row.update({k: old[k] for k in ("final", "kt") if k in old})
            write.append(row)
            push.append(row)
    if write:
        p = path(day)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in write))
    return push


def tick(now: dt.datetime | None = None) -> None:
    """Called from the capture writer's loop. Rate-limited per index; never raises."""
    now = now or f._now()
    if now.weekday() >= 5 or not SCAN_FROM <= now.time() <= FINAL_TO:
        return
    day = now.date()
    closing = now.time() > SCAN_TO
    pushed: list = []
    for code in f.CODES:
        if time.time() - _LAST.get(code, 0.0) < SCAN_EVERY:
            continue
        _LAST[code] = time.time()
        try:
            exp = f._st(code).get("nearest")
            if not exp:
                continue
            rows = f.chain_log(code, day, exp)
            if not rows:
                continue
            last_t = dt.datetime.fromisoformat(str(rows[-1].get("t", ""))[:19])
            ok: set = set()
            if closing:                # no new alerts: only settle what is still half-written
                if unsettled(day, code, last_t):
                    finalize(code, day, rows, scan(code, day, rows, ok), ok, now)
                continue
            if now - last_t > dt.timedelta(minutes=STALE_MIN):
                continue                                 # frozen feed: say nothing
            ev = scan(code, day, rows, ok)
            pushed += record(code, day, ev, now)
            finalize(code, day, rows, ev, ok, now)
            pushed += record(code, day, undo_events(code, day, rows), now)
            _beat(code, now)
        except Exception as exc:                             # noqa: BLE001 - never stop capture
            f._log_error("alerts", f"{code}: {type(exc).__name__}: {exc}")
    # ONE notification per scan, all indices together (23 Nov 2026 09:22: four 'wild open'
    # alerts at once would have been four pop-ups)
    if pushed and settings()["windows"]:
        names = sorted({f.DISPLAY.get(e["code"], e["code"]) for e in pushed})
        head = (f"{ICON[pushed[0]['kind']]} {names[0]}" if len(pushed) == 1 else
                f"🔔 {len(pushed)} alerts — {', '.join(names)}")
        toast(head, "\n".join(f"{ICON[e['kind']]} {e['text']}" for e in pushed[:4])
              + (f"\n+{len(pushed) - 4} more on the page" if len(pushed) > 4 else ""))


# ── page ─────────────────────────────────────────────────────────────────────────────────
BEEP = """<script>
try { const c = new (window.AudioContext || window.webkitAudioContext)();
  const o = c.createOscillator(), g = c.createGain(); o.frequency.value = 880;
  o.connect(g); g.connect(c.destination); g.gain.value = 0.08; o.start();
  setTimeout(() => { o.stop(); c.close(); }, 250); } catch (e) {}
</script>"""


def render_strip(st, code: str, day: dt.date, latest: dict, live: bool,
                 rewound: bool = False) -> None:
    """🔔 Today's alerts for this index, newest first, up to the reading on screen (rewind-
    safe); a pop-up (and an optional beep) for each new one while live."""
    upto = str(latest.get("t", ""))[:19]
    by: dict = {}                      # the newest row KNOWN by the reading on screen, per id
    for r in load(day, code):
        if (r.get("kt") or r.get("t", "")) <= upto:
            by[r.get("id")] = r
    rows = sorted((dict(r, t=r.get("t1") or r["t"]) for r in by.values()),
                  key=lambda r: r["t"], reverse=True)
    s = settings()
    with st.container(border=True):
        c1, c2, c3 = st.columns([5, 2, 1])
        c1.markdown(f"**🔔 Alerts today — {f.DISPLAY.get(code, code)}** ({len(rows)}) · "
                    ":gray[🌡 size · 🌅 opening block · ⚡ unusual · 🏆 cycle record · "
                    "↩ undone · ↗ wrong-side]")
        win = c2.toggle("Windows notifications", value=s["windows"], key="if_notify_win",
                        help="The capture process pushes a Windows notification for each new "
                             "alert (page closed or not, laptop on). Focus Assist / Do Not "
                             "Disturb hides them; this list keeps them.")
        if win != s["windows"]:
            save_settings(dict(s, windows=win))
        beep = c3.toggle("🔊", value=False, key="if_notify_beep",
                         help="Beep on the page for a new alert (the browser allows sound "
                              "only after you have clicked on the page once).")
        if not rows:
            st.caption("None yet." + ("" if live else " (Alerts are kept from 26 Nov 2026.)"))
        for r in rows[:6]:
            st.markdown(f"{ICON.get(r['kind'], '•')} `{r['t'][11:16]}` {r['text']}"
                        + (" :gray[· pushed]" if r.get("pushed") else ""))
        if len(rows) > 6:
            with st.expander(f"{len(rows) - 6} earlier"):
                for r in rows[6:]:
                    st.markdown(f"{ICON.get(r['kind'], '•')} `{r['t'][11:16]}` {r['text']}")
        ls = last_scan(code)
        if live and (ls is None or f._now() - ls > dt.timedelta(minutes=6)):
            st.caption(":orange[The alert engine has not scanned this index in the last 6 "
                       "minutes — the capture writer is down or the feed is stale. Alerts "
                       "resume when it runs.]")
    if not live or rewound or not hasattr(st, "session_state"):
        return
    key = f"if_alerts_seen_{code}"
    ids = {(r["id"], bool(r.get("pushed"))) for r in rows}
    seen = st.session_state.get(key)
    st.session_state[key] = ids if seen is None else seen | ids
    if seen is None:
        return                                       # first draw: nothing is 'new'
    fresh = [r for r in rows if (r["id"], bool(r.get("pushed"))) not in seen]
    for r in fresh[:4]:
        st.toast(r["text"][:240], icon=ICON.get(r["kind"], "🔔"))
    if fresh and beep:
        try:
            import streamlit.components.v1 as components
            components.html(BEEP, height=0)
        except Exception:                                    # noqa: BLE001
            pass
