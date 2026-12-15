"""One-click Fyers login listener (user, 11 Dec 2026). No network: Fyers' reply is faked."""
import json
import socket
import urllib.request

import pytest

from eqbtst import config, fyers_login as fl


class _Resp:
    def __init__(self, j, ok=True, code=200):
        self._j, self.ok, self.status_code = j, ok, code

    def json(self):
        return self._j


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FYERS_TOKEN_FILE", tmp_path / "tok.txt")
    monkeypatch.setattr(fl, "SECRET_FILE", tmp_path / "secret.txt")
    (tmp_path / "secret.txt").write_text("SECRET", encoding="utf-8")
    monkeypatch.delenv("FYERS_SECRET_KEY", raising=False)
    monkeypatch.setattr(fl, "PORT", _free_port())
    monkeypatch.setattr(fl.live, "fyers_token_status",
                        lambda: {"usable": True, "describe": "Fyers token: issued X"})
    fl.stop()
    S = fl._shared()
    S["last"], S["board"] = None, None
    yield tmp_path
    fl.stop()


def test_handle_saves_the_token_and_rotates_the_state(env):
    S = fl._shared()
    st0 = S["state"]
    seen = {}

    def post(url, json=None, **k):
        seen.update(url=url, body=json)
        return _Resp({"s": "ok", "access_token": "TOKEN123"})
    ok, msg = fl.handle({"auth_code": ["abc"], "state": [st0]}, post)
    assert ok and msg == "Fyers token: issued X"
    assert (env / "tok.txt").read_text(encoding="utf-8") == "TOKEN123"
    assert seen["body"]["code"] == "abc" and "SECRET" not in json.dumps(seen["body"])
    assert S["state"] != st0                                  # the link works once
    assert fl.last_result()["ok"]
    # the same link again: refused, nothing overwritten
    ok, msg = fl.handle({"auth_code": ["abc"], "state": [st0]}, post)
    assert not ok and "stale" in msg


def test_handle_accepts_morning_token_bat_state(env):
    ok, _ = fl.handle({"auth_code": ["x"], "state": ["tradebot"]},
                      lambda *a, **k: _Resp({"s": "ok", "access_token": "T2"}))
    assert ok and (env / "tok.txt").read_text(encoding="utf-8") == "T2"


def test_handle_failures_never_write_and_say_why(env):
    S = fl._shared()
    ok, msg = fl.handle({"state": [S["state"]]})
    assert not ok and "No auth code" in msg
    ok, msg = fl.handle({"auth_code": ["x"], "state": [S["state"]]},
                        lambda *a, **k: _Resp({"s": "error", "message": "invalid auth code"},
                                              ok=False, code=400))
    assert not ok and "invalid auth code" in msg and not (env / "tok.txt").exists()
    (env / "secret.txt").unlink()
    ok, msg = fl.handle({"auth_code": ["x"], "state": [S["state"]]},
                        lambda *a, **k: _Resp({"s": "ok", "access_token": "T"}))
    assert not ok and "secret missing" in msg and not (env / "tok.txt").exists()
    assert not fl.last_result()["ok"]


def test_listener_serves_url_and_the_green_page(env, monkeypatch):
    assert fl.ensure_listener(board="http://localhost:8055/?lane=indexfno") is None
    assert fl.ensure_listener() is None                       # idempotent
    url = fl.login_url()
    assert url.startswith(fl.AUTH_URL) and f"127.0.0.1%3A{fl.PORT}" in url
    with urllib.request.urlopen(f"{fl.redirect_uri()}/url", timeout=3) as r:
        assert json.loads(r.read())["app"] == fl.MARK
    monkeypatch.setattr(fl, "exchange", lambda code, secret, post=None: "TOK")
    st = fl._shared()["state"]
    with urllib.request.urlopen(f"{fl.redirect_uri()}/?s=ok&auth_code=AC&state={st}",
                                timeout=5) as r:
        page = r.read().decode("utf-8")
    assert "Fyers login successful" in page and "lane=indexfno" in page
    assert "TOK" not in page and (env / "tok.txt").read_text(encoding="utf-8") == "TOK"


def test_port_held_by_another_program_is_reported(env):
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", fl.PORT))
    blocker.listen(1)
    try:
        err = fl.ensure_listener()
        assert err and f"port {fl.PORT}" in err and fl.login_url() is None
    finally:
        blocker.close()


def test_no_silent_double_bind(env):
    """Windows SO_REUSEADDR would let a second server share the port without an error."""
    assert fl._Server.allow_reuse_address is False
    assert fl.ensure_listener() is None
    with pytest.raises(OSError):
        fl._Server(("127.0.0.1", fl.PORT), fl._Handler).server_close()


def test_another_eqbtst_listener_counts_as_ready(env, monkeypatch):
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", fl.PORT))
    blocker.listen(1)
    monkeypatch.setattr(fl, "_peer", lambda: {"app": fl.MARK, "url": "https://peer-url"})
    try:
        assert fl.ensure_listener() is None and fl.login_url() == "https://peer-url"
    finally:
        blocker.close()


def test_meter_adopts_calls_another_copy_counted(tmp_path, monkeypatch):
    """11 Dec 2026: the page's meter said '0 used' with 22 calls on disk — the capture thread
    counts in another module copy / process; the page must re-read the file."""
    import time
    from eqbtst import live
    f = tmp_path / "calls.json"
    monkeypatch.setattr(live, "_CALLS_FILE", f)
    today = live.dt.date.today().isoformat()
    f.write_text(json.dumps(live._fresh_calls(today)), encoding="utf-8")
    monkeypatch.setattr(live, "_CALLS", {})
    monkeypatch.setattr(live, "_PENDING", {"calls": 0, "by_kind": {}})
    monkeypatch.setattr(live, "_FLUSH", {"at": 0.0})
    assert live._calls_today() == 0
    d = live._fresh_calls(today)
    d.update(calls=22, by_kind={"chain": 22})
    f.write_text(json.dumps(d), encoding="utf-8")
    assert live._calls_today() == 0                 # re-read at most every 5 s
    live._FLUSH["read"] = time.time() - 6
    assert live._calls_today() == 22 and live.budget_status()["ours"] == 22
    # a lower figure on disk never lowers this copy's count
    d.update(calls=3)
    f.write_text(json.dumps(d), encoding="utf-8")
    live._FLUSH["read"] = time.time() - 6
    assert live._calls_today() == 22


def test_button_state_green_when_logged_in_amber_when_ending_red_when_dead():
    from eqbtst import index_fno as f
    k, lab, icon, kind = f.fyers_button_state({"usable": True, "left_s": 20 * 3600 + 360})
    assert k == "if_fyers_ok" and "logged in · 20h 6m left" in lab and "check" in icon
    assert kind == "secondary"
    k, lab, _, _ = f.fyers_button_state({"usable": True, "left_s": 70 * 60})
    assert k == "if_fyers_soon" and "1h 10m" in lab and "again" in lab
    k, lab, _, kind = f.fyers_button_state({"usable": False, "left_s": -500})
    assert k == "if_fyers_off" and lab == "Log in to Fyers" and kind == "primary"
    assert f.fyers_button_state({})[0] == "if_fyers_off"
    assert "if_fyers_ok" in f.FYERS_BTN_CSS and "if_fyers_soon" in f.FYERS_BTN_CSS


def test_login_row_draws_the_green_button(monkeypatch):
    from eqbtst import index_fno as f
    monkeypatch.setattr(f.flog, "ensure_listener", lambda board=None: None)
    monkeypatch.setattr(f.flog, "login_url", lambda: "https://fyers/login")
    monkeypatch.setattr(f.flog, "last_result", lambda: {"ok": True, "at": "2026-12-11T09:47:00",
                                                        "msg": "x"})
    monkeypatch.setattr(f.fc.live, "fyers_token_status",
                        lambda: {"usable": True, "left_s": 20 * 3600})
    seen = {}

    class St:
        def markdown(self, *a, **k):
            seen.setdefault("md", []).append(a[0])

        def caption(self, s, **k):
            seen.setdefault("cap", []).append(s)

        def link_button(self, label, url, **k):
            seen.update(label=label, url=url, **k)

        def get_option(self, name):
            return 8055
    f._fyers_login_row(St(), True)
    assert seen["key"] == "if_fyers_ok" and seen["label"].startswith("Fyers logged in")
    assert seen["url"] == "https://fyers/login" and "Already logged in" in seen["help"]
    assert "cap" not in seen                    # no second 'token saved' line under a green button
