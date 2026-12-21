"""F&O trade horizon master table (eqbtst/fno_master.py)."""
import datetime as dt

import pandas as pd

from eqbtst import fno_master as fm
from eqbtst import fut_outlook as fo
from eqbtst import opt_outlook as oo

DAY = dt.date(2026, 12, 18)


def _row(h, stance, now="", **kw):
    return {"h": h, "stance": stance, "now": now, "track": None, "backed": "", **kw}


FR = [_row("Next 1–2 hours", "LONG", "last 60 min: long build-up",
           track={"since": pd.Timestamp(f"{DAY} 11:05"), "mins": 25, "segs": [[pd.Timestamp(f"{DAY} 11:05"),
                                                                              pd.Timestamp(f"{DAY} 11:30"), 1]],
                  "flips": 1, "prev": None, "start": pd.Timestamp(f"{DAY} 11:05")}),
      _row("Rest of today", "SHORT", "day's futures short build-up"),
      _row("Tonight → tomorrow's open (BTST)", "SHORT", "close-strength 0.17 = weak", backed="faded"),
      _row("Next 1–2 days (DCM)", "SHORT", "last 5 sessions: down")]
OR = [_row("Next 1–2 hours", None, "market closed"), _row("Rest of today", "SHORT", "calls added more"),
      _row("Tonight → tomorrow's open (BTST)", "SHORT", "positions held at the close"),
      _row("To expiry (range)", None, "ATM straddle ₹153 → ±153 pts")]


def test_master_pairs_the_two_tables_rows_by_horizon():
    rows = {r["h"]: r for r in fm.master(FR, OR)}
    assert list(rows) == [x[0] for x in fm.ROWS]
    assert rows["Next 1–2 hours"]["fut"] is FR[0] and rows["Next 1–2 hours"]["opt"] is OR[0]
    assert rows["Next 1–2 days"]["opt"] is None and rows["To expiry"]["fut"] is None
    assert all(r["fut"] is None and r["opt"] is None for r in fm.master([], []))


def test_cells_are_the_tables_own_cells():
    assert fm._stance(FR[0], "x") == fo.stance_html(FR[0])            # same builder as the tables
    assert "since 11:05" in fm._stance(FR[0], "x")
    assert "faded" in fm._stance(FR[2], "x") or "Aug 2026" in fm._stance(FR[2], "x")
    assert fm._now(OR[3]) == "ATM straddle ₹153 → ±153 pts"
    assert "futures only" in fm._stance(None, "futures only (DCM)")


class _St:
    def __init__(self):
        self.out = []

    def markdown(self, x, **k):
        self.out.append(x)

    def caption(self, x, **k):
        self.out.append(x)


def test_render_stance_and_now_only_grouped_headers(monkeypatch):
    monkeypatch.setattr(fo, "history", lambda: {"intra": None, "eod": None, "lean": None, "busy": False})
    monkeypatch.setattr(oo, "history", lambda: {"hist": None, "busy": False})
    monkeypatch.setattr(fo, "rows_for", lambda *a, **k: FR)
    monkeypatch.setattr(oo, "rows_for", lambda *a, **k: (OR, {}))
    st = _St()
    fm.render(st, "NIFTY", DAY, [{"t": "x"}])
    html = next(x for x in st.out if "<table" in x)
    assert "\n" not in html and "table-layout:fixed" in html
    assert "colspan='2'" in html and ">FUTURES<" in html and ">OPTIONS<" in html
    assert html.count(">Stance</th>") == 2 and html.count(">Now</th>") == 2
    assert "History" not in html and "Verdict" not in html                 # only Stance + Now
    assert "close-strength 0.17" in html and "calls added more" in html and "▼ SHORT" in html
