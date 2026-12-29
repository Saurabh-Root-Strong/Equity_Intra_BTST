"""Likely close — one line in the horizon table's Rest of today row: the range the index's OFFICIAL close falls in 80 times
in 100, and on the hover card the chance of closing above each nearby strike (user, 28 Dec 2026).

The user asked whether positions added or closed at strikes and in futures say where the market closes. MEASURED
28 Dec 2026, 108 sessions × 4 indices: NO. Max pain, the heaviest strike, OI added / closed (day and 60 min) and
puts − calls together picked the right side 51 in 100 on unseen days; the futures stance 46–50 (29 sessions). The
close is no nearer the heaviest strike than the mirror strike on the other side (14 vs 11, not clear of chance).
What does work is distance: time left and ATM IV. So this line names NO side: both edges are equally far away.

THE CLOSING AUCTION. Since 3 Aug 2026 the official close is the auction's price, not the 15:00–15:30 average. The index
barely moves after 15:15, yet the close lands 0.12% away (median), over 0.28% away 15 times in 100. A width that
shrinks to nothing by 15:30 is therefore wrong. Width, as a share of the index:
    w = sqrt( (IV × sqrt(minutes to 15:15 / 94,500) × 2 on the expiring contract's last day)² + 0.34%² )
Range = index ± 0.756 w. Fitted on the 87 sessions 3 Aug–24 Dec 2026 (24,588 checks, 09:20–15:25). Re-fitted every
7 sessions and tested on the next 7: held 80 in 100 (± 6 over dates), 78–89 at every time of day, 77–84 by index;
the expiring contract's last day 89, on few days. Earlier sessions closed on an average price: no line there.

NOT in the numbers: the auction printed 0.08–0.09% above the 15:15 index on average, higher 66 in 100 (t about 4;
September no lean). Allowing for it did not clearly improve unseen days (t 0.5). It makes the chances for strikes
understate 'above', by up to 8 points before 15:00 and more after, so they are shown until 15:00 only.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import fut_outlook as fo
from . import oi_levels as lvl

SINCE = dt.date(2026, 8, 3)                  # first official close from the closing auction
FIRST, LAST = dt.time(9, 20), dt.time(15, 29)
AUCTION = dt.time(15, 15)                    # normal trading of the index's stocks ends
STRIKES_TO = dt.time(15, 0)
JUMP = 0.0034                                # the auction's own jump
LAST_DAY = 2.0                               # the expiring contract's IV understates its last day
K80 = 0.756
IV_OK = (3.0, 80.0)                          # an ATM IV outside is a bad print
IV_AGE = 30                                  # minutes
# |close − index| ÷ w: the share of checks at or below each value
KNOT_Z = (0, .068, .136, .213, .298, .378, .468, .589, .756, 1.035, 1.325, 1.726)
KNOT_P = (0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98)


def width(iv: float, t, last_day: bool) -> float:
    """w, as a share of the index."""
    left = max((dt.datetime.combine(t.date(), AUCTION) - t).total_seconds() / 60, 0.0)
    s = iv / 100 * np.sqrt(left / lvl.YEAR_MIN) * (LAST_DAY if last_day else 1.0)
    return float(np.hypot(s, JUMP))


def chance_above(strike: float, u: float, w: float) -> float:
    """Chance that the close is above the strike; 0.5 at the index itself, the same either way."""
    z = (strike / u - 1) / w
    return float(0.5 - np.sign(z) * np.interp(abs(z), KNOT_Z, KNOT_P) / 2)


def read(path: list, OL: dict | None, day: dt.date, t) -> dict:
    """{'u', 'lo', 'hi', 'w', 't', 'iv'}, or {'why': …} when it cannot be said, or {} when there is nothing left to say.
    path = fm.index_path(); OL = the options outlook's read; t = the page's clock. All already cut at the ⏱ timer."""
    t = pd.Timestamp(t)
    if t.time() >= LAST:
        return {}
    if day < SINCE:
        return {"why": "not shown for sessions before 3 Aug 2026, when the official close was worked out differently"}
    if t.time() < FIRST:
        return {"why": f"starts at {FIRST:%H:%M}"}
    if not path or (t - path[-1][0]).total_seconds() / 60 >= fo.STALE_MIN:
        return {"why": "no fresh index reading"}
    t_u, u = path[-1]
    b = (OL or {}).get("b")
    iv = lvl._iv(b)
    if not np.isfinite(iv) or t - b["bar"].iloc[-1] > pd.Timedelta(minutes=IV_AGE):
        return {"why": f"no option volatility read in the last {IV_AGE} minutes"}
    if not IV_OK[0] <= iv <= IV_OK[1]:
        return {"why": f"the option volatility read looks wrong ({iv:.0f}%)"}
    w = width(iv, pd.Timestamp(t_u), str((OL or {}).get("prim") or "")[:10] == day.isoformat())
    return {"u": u, "lo": u * (1 - K80 * w), "hi": u * (1 + K80 * w), "w": w, "t": t_u, "iv": iv}


def line(r: dict) -> str:
    """'Likely close 62,799 – 63,372' under the row's name; '' when there is none (the card says why)."""
    if "lo" not in r:
        return ""
    return (f"<div style='font-size:0.82rem;margin-top:4px'>Likely close <b style='white-space:nowrap'>"
            f"{r['lo']:,.0f} – {r['hi']:,.0f}</b> <span style='opacity:.7;white-space:nowrap'>(80 in 100)</span></div>")


def strikes_near(chain_row: dict | None, r: dict) -> list:
    """The chain's strikes whose chance is neither nearly sure nor nearly nil, thinned to at most 10 round ones."""
    ks = sorted({k for k in (lvl._num(x[0]) for x in (chain_row or {}).get("k") or [] if x) if np.isfinite(k)})
    near = [k for k in ks if 0.04 <= chance_above(k, r["u"], r["w"]) <= 0.96]
    if len(near) < 2:
        return near
    step = min(np.diff(near))
    for m in (1, 2, 4, 5, 10, 20):
        out = [k for k in near if round(k / step) % m == 0]
        if len(out) <= 10:
            return out
    return near[:: len(near) // 10 + 1]


def card(r: dict, chain_row: dict | None) -> str:
    """The top part of Rest of today's hover card."""
    if not r:
        return ""
    if "why" in r:
        return f"<div style='margin-bottom:6px'><b>LIKELY CLOSE</b> · {r['why']}.</div>"
    out = (f"<div style='margin-bottom:8px'><b>LIKELY CLOSE {r['lo']:,.0f} – {r['hi']:,.0f}</b> · on later days it was not "
           f"fitted on, the official close fell inside 80 times in 100, so 1 day in 5 it closes outside. Worked out from the "
           f"index {r['u']:,.0f} at {r['t']:%H:%M}, the time left and option volatility {r['iv']:.1f}%.")
    ks = strikes_near(chain_row, r) if r["t"].time() < STRIKES_TO else []
    if ks:
        th, td = "padding:2px 9px;opacity:.75;text-align:left", "padding:2px 9px;text-align:right"
        p = [round(chance_above(k, r["u"], r["w"]) * 100) for k in ks]
        out += ("<table style='border-collapse:collapse;margin:4px 0;font-size:12px'>"
                f"<tr><td style='{th}'>Strike</td>" + "".join(f"<td style='{td}'><b>{k:,.0f}</b></td>" for k in ks)
                + f"</tr><tr><td style='{th}'>Closes above, in 100</td>" + "".join(f"<td style='{td}'>{x}</td>" for x in p)
                + f"</tr><tr><td style='{th}'>Closes below, in 100</td>" + "".join(f"<td style='{td}'>{100 - x}</td>" for x in p)
                + "</tr></table>These chances can be about 8 points off.")
    return out + (" <b>It names no side:</b> positions added or closed at strikes and in futures picked the closing side "
                  "about 50 in 100. The official close comes from the closing auction and can jump after 15:15: since August 2026 it "
                  "was on average 0.08% above the 15:15 index, which is not in these numbers.</div>")
