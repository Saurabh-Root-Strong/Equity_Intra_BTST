"""Suite-wide isolation.

The Fyers call counter persists to data/fyers_calls.json, and a cap recorded there by the
REAL board makes live._fyers_get refuse to send for 10 minutes. Tests that fake the broker's
reply would then be routed to the NSE fallback instead -- passing or failing depending on
whether the live dashboard happened to hit the cap recently. Every test gets a private,
empty counter."""
import pytest


@pytest.fixture(autouse=True)
def _isolated_fyers_counter(tmp_path, monkeypatch):
    from eqbtst import config, live
    monkeypatch.setattr(live, "_CALLS_FILE", tmp_path / "fyers_calls_isolated.json")
    monkeypatch.setattr(config, "EQBTST_FYERS_BUDGET", 0)
    # the board's tests fake broker replies: keep the Fyers path unless a test says otherwise
    # (the live default is BOARD_FEED="nse" since 10 Dec 2026, see config.py)
    monkeypatch.setattr(config, "BOARD_FEED", "fyers")
    live._CALLS.clear()
    live._PENDING.update({"calls": 0, "by_kind": {}})
    live._SRC["nse_at"] = None
    yield
    live._CALLS.clear()
    live._PENDING.update({"calls": 0, "by_kind": {}})


@pytest.fixture(autouse=True)
def _no_options_build(monkeypatch):
    """fno.positioning() starts the background options build (8-24 s a stock, ~218 stocks)
    for a date with no saved file. Its worker threads are not daemons, so one test touching
    the real archive kept pytest alive for the whole build. Tests opt in explicitly."""
    from eqbtst import fno_opt, fut_outlook, opt_lean, opt_outlook, rod_call, sector_view
    monkeypatch.setattr(fno_opt, "AUTO_BUILD", False)
    monkeypatch.setattr(sector_view, "AUTO_BUILD", False)     # DCM sector panel build (~40 s)
    monkeypatch.setattr(fut_outlook, "AUTO_BUILD", False)     # its history build reads DCM + logs
    monkeypatch.setattr(opt_outlook, "AUTO_BUILD", False)     # its history build reads every chain log
    monkeypatch.setattr(rod_call, "WRITE", False)             # never the real forward ledger
    # DCM's options word (~7 s a read, a background thread): tests that want it fake compute()
    monkeypatch.setattr(opt_lean, "compute", lambda code, day: {"err": "not read in tests"})
    monkeypatch.setattr(opt_lean, "AUTO_READ", False)
    opt_lean._C.clear()
    yield
