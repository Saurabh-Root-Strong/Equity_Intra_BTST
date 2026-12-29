"""⚠ 'Options do not back this fall / rise' — a warning on trend mornings (user, 29 Dec 2026). Never a buy or sell call.

Rule, fixed 29 Dec 2026, read at 10:30, 11:00, 11:30 and 12:00 (each stands until the next, the last until 12:30):
  * trend morning: the index is in the outer 20% of its day's range and the last hour went that way;
  * options against it: puts − calls added since yesterday, strikes within 2% of the index, the horizon table's own
    expiry, point the other way by more than 1% of those strikes' open interest.
Replayed with this code over the 102 usable sessions to 28 Dec 2026, all four indices: ODDS = how often the move went on to
the close (122 checks on 56 days against, 556 with). One of about
40 things tried and gone after 12:30, so it may be luck: every session from FORWARD_FROM is written to
data/index_fno/trend_check.csv, with and without the warning, to judge it on days it has not seen (~60 sessions).
On FinNifty it made no difference, so the line is not shown there (its days are still written).
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import threading

from . import index_fno as f

CHECKS = ("10:30", "11:00", "11:30", "12:00")
SHOWN_TO = "12:30"
EDGE, NEAR, AGAINST = 0.20, 0.02, 0.01
STALE = dt.timedelta(minutes=8)              # a check needs a reading this close before it
LATE_START = "09:35"                         # a log that starts later does not know the day's range
NOT_SHOWN = ("FINNIFTY",)
ODDS = (38, 52)                               # in 100: went on when options were against / with the move
FORWARD_FROM = dt.date(2026, 12, 30)
COLS = ("day", "code", "check", "side", "lean", "u", "close")
_LOCK, _DONE = threading.Lock(), set()


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and x == x else None


def index_readings(rows: list) -> list:
    """[(stamp, index)] of the session, oldest first, from every expiry's readings."""
    return sorted({(str(r["t"])[:19], float(r["u"])) for r in rows
                   if r.get("t") and (_num(r.get("u")) or 0) > 0 and "09:15" <= str(r["t"])[11:16] <= "15:30"})


def lean(row: dict) -> float | None:
    """(puts − calls added since yesterday) ÷ open interest, strikes near the index. Above 0 = leans up."""
    u, up, down, oi = row["u"], 0.0, 0.0, 0.0
    for k in row.get("k") or []:
        if len(k) < 13 or abs(k[0] / u - 1) > NEAR:
            continue
        oi += (_num(k[3]) or 0) + (_num(k[11]) or 0)
        down, up = down + (_num(k[4]) or 0), up + (_num(k[12]) or 0)
    return (up - down) / oi if oi > 0 else None


def at_check(rows: list, exp: str, day: dt.date, hm: str) -> dict | None:
    """The rule at one check, from readings stamped up to it: {side: 1 / −1 / 0, lean, u}. None = not readable."""
    end = dt.datetime.combine(day, dt.time.fromisoformat(hm))

    def before(xs, at, stamp):
        x = next((x for x in reversed(xs) if stamp(x) <= at.isoformat()), None)
        return x if x is not None and at - dt.datetime.fromisoformat(stamp(x)[:19]) <= STALE else None
    path = [p for p in index_readings(rows) if p[0] <= end.isoformat()]
    row = before(sorted((r for r in rows if r.get("e") == exp and r.get("t") and (_num(r.get("u")) or 0) > 0), key=lambda r: r["t"]), end, lambda r: str(r["t"]))
    ago = before(path, end - dt.timedelta(hours=1), lambda p: p[0])
    now = before(path, end, lambda p: p[0])
    if not (row and ago and now) or path[0][0][11:16] > LATE_START:
        return None
    hi, lo, u = max(p[1] for p in path), min(p[1] for p in path), now[1]
    v = lean(row)
    if v is None or hi <= lo:
        return None
    pos = (u - lo) / (hi - lo)
    side = 1 if pos >= 1 - EDGE and u > ago[1] else -1 if pos <= EDGE and u < ago[1] else 0
    return {"side": side, "lean": v, "u": u}


def line(code: str, day: dt.date, exp: str | None, t) -> str | None:
    """The warning for the page's clock `t`, or None."""
    hm = f"{t:%H:%M}"
    if code in NOT_SHOWN or not exp or not CHECKS[0] <= hm < SHOWN_TO:
        return None
    c = max(x for x in CHECKS if x <= hm)
    r = at_check(f._rows(f._path("chain", code, day)), exp, day, c)
    if not r or not r["side"] or r["side"] * r["lean"] >= -AGAINST:
        return None
    return (f"⚠ **Options do not back this {'rise' if r['side'] > 0 else 'fall'}** (read at {c}): such moves carried on to the close "
            f"{ODDS[0]} in 100, against {ODDS[1]} when options agreed. A warning, not a call.")


HELP = ("Shown 10:30–12:30, only when the index sits near its day's high or low, the last hour went that way, and options positions added since "
        "yesterday lean the other way (strikes within 2% of the index).\n\nFrom 102 past sessions; 56 of them had such a check. It may still be luck, so each new day's result "
        "is saved and will be checked again after about 60 sessions.")


# ── the forward record ──────────────────────────────────────────────────────────────────────
def session(code: str, day: dt.date) -> list:
    """Every trend check of a finished session, warned or not, as rows of COLS."""
    from . import opt_outlook as oo
    rows = f._rows(f._path("chain", code, day))
    path = index_readings(rows)
    if not path or path[-1][0][11:16] < "15:20":
        return []
    counts: dict = {}
    for r in rows:
        counts[r.get("e")] = counts.get(r.get("e"), 0) + 1
    exp = oo.pick_expiry(counts, day)[0]
    out = []
    for c in CHECKS:
        r = at_check(rows, exp, day, c)
        if r and r["side"]:
            out.append((day.isoformat(), code, c, r["side"], round(r["lean"], 4), r["u"], path[-1][1]))
    return out


def record(now: dt.datetime) -> None:
    """Writes the finished sessions not yet in the file. Each day is written once, also when it had no trend check."""
    p = f.DATA_DIR / "trend_check.csv"
    with _LOCK:
        have = set()
        if p.exists():
            with p.open(encoding="utf-8", newline="") as h:
                have = {(r["day"], r["code"]) for r in csv.DictReader(h)}
        new = []
        for code in f.CODES:
            for day in f.logged_days(code):
                over = day < now.date() or (day == now.date() and now.time() >= dt.time(15, 45))
                if day >= FORWARD_FROM and over and (day.isoformat(), code) not in have:
                    new += session(code, day) or [(day.isoformat(), code, "none", 0, "", "", "")]
        if new:
            first = not p.exists()
            with p.open("a", encoding="utf-8", newline="") as h:
                w = csv.writer(h)
                if first:
                    w.writerow(COLS)
                w.writerows(new)


def record_soon(now: dt.datetime) -> None:
    """record() in the background, once per day and once more after the close."""
    key = (now.date(), now.time() >= dt.time(15, 45))
    if key in _DONE:
        return
    _DONE.add(key)

    def run():
        with contextlib.suppress(Exception):
            record(now)
    threading.Thread(target=run, daemon=True, name="trend-check").start()
