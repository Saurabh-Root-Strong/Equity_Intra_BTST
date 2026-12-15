"""One-click Fyers login from the page (user, 11 Dec 2026).

The page shows a "Log in to Fyers" button: it opens Fyers' own login (FY ID, PIN, TOTP), Fyers
sends the browser back to http://127.0.0.1:8085 (the redirect URI registered on the Fyers
app) and a small listener in THIS app catches the auth code, swaps it for the day's access
token at once (an auth code dies in ~60 s), saves it to config.FYERS_TOKEN_FILE, shows a
green tick and sends the browser back to the board. live.py reads the token file on every
call, so the option chains switch back to Fyers by themselves.

Traps handled:
  * Python's HTTPServer sets SO_REUSEADDR, which on WINDOWS lets a second server bind the
    same port silently (two listeners, the redirect lands on either) — switched off here.
  * Streamlit's R re-imports this module: the listener lives on `sys` so a reload reuses it
    instead of fighting itself for the port.
  * Another eqbtst process (a second board) may already hold the port: /ping says it is
    ours, its handler saves the same token file, and /url hands out its login link (the
    state it will accept).
  * Tradebot's morning_token.bat (fyers_auth.py) uses the same port: it sees /ping, opens the
    browser with its own state ('tradebot', accepted here) and waits for the token file.
  * The token and the app secret are never shown or logged; the page sees only issued /
    expires (live.fyers_token_status) and Fyers' error text.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import http.server
import json
import os
import secrets
import sys
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

from . import config, live

PORT = int(os.environ.get("FYERS_PORT", "8085"))
AUTH_URL = "https://api-t1.fyers.in/api/v3/generate-authcode"
VALIDATE_URL = "https://api-t1.fyers.in/api/v3/validate-authcode"
MARK = "eqbtst-fyers-login"
TRADEBOT_STATE = "tradebot"          # fyers_auth.py's fixed state (morning_token.bat)
SECRET_FILE = Path(os.environ.get(
    "EQBTST_FYERS_SECRET_FILE", str(Path(config.FYERS_TOKEN_FILE).parent / "fyers_app_secret.txt")))
_SYS_KEY = "_eqbtst_fyers_login"


def redirect_uri() -> str:
    return f"http://127.0.0.1:{PORT}"


def _shared() -> dict:
    """One record per PROCESS (survives Streamlit's module reloads)."""
    d = getattr(sys, _SYS_KEY, None)
    if d is None:
        d = {"state": secrets.token_urlsafe(16), "server": None, "port": None, "last": None,
             "board": None, "lock": threading.Lock()}
        setattr(sys, _SYS_KEY, d)
    return d


def _secret() -> str | None:
    s = os.environ.get("FYERS_SECRET_KEY", "").strip()
    if s:
        return s
    try:
        return SECRET_FILE.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def build_url(state: str) -> str:
    return AUTH_URL + "?" + urlencode({
        "client_id": config.FYERS_APP_ID, "redirect_uri": redirect_uri(),
        "response_type": "code", "state": state, "scope": "", "nonce": ""})


def exchange(code: str, secret: str, post=None) -> str:
    """auth code -> access token. Raises RuntimeError with Fyers' message (never the secret)."""
    if post is None:
        import requests
        post = requests.post
    h = hashlib.sha256(f"{config.FYERS_APP_ID}:{secret}".encode("utf-8")).hexdigest()
    r = post(VALIDATE_URL, json={"grant_type": "authorization_code", "appIdHash": h,
                                 "code": code},
             headers={"Content-Type": "application/json"}, timeout=20)
    try:
        j = r.json()
    except Exception:                                        # noqa: BLE001
        j = {}
    if not getattr(r, "ok", False) or j.get("s") != "ok" or not j.get("access_token"):
        msg = j.get("message") or j.get("errmsg") or f"HTTP {getattr(r, 'status_code', '?')}"
        raise RuntimeError(f"Fyers refused the login: {msg}")
    return str(j["access_token"])


def save_token(tok: str) -> None:
    """Atomic: a reader never sees half a token."""
    p = Path(config.FYERS_TOKEN_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(tok, encoding="utf-8")
    tmp.replace(p)


def handle(params: dict, post=None) -> tuple[bool, str]:
    """One redirect from Fyers: (ok, message for the browser and the page)."""
    S = _shared()
    code = (params.get("auth_code") or params.get("code") or [None])[0]
    state = (params.get("state") or [None])[0]
    now = dt.datetime.now().isoformat(timespec="seconds")
    if not code:
        why = (params.get("message") or params.get("error") or ["no auth code in the reply"])[0]
        S["last"] = {"ok": False, "at": now, "msg": f"No auth code: {why}"}
        return False, S["last"]["msg"]
    if state not in (S["state"], TRADEBOT_STATE):
        S["last"] = {"ok": False, "at": now,
                     "msg": "Login link is stale (another tab or an old page) — click the button again."}
        return False, S["last"]["msg"]
    secret = _secret()
    if not secret:
        S["last"] = {"ok": False, "at": now,
                     "msg": f"App secret missing: set FYERS_SECRET_KEY or put it in {SECRET_FILE.name}."}
        return False, S["last"]["msg"]
    try:
        tok = exchange(code, secret, post)
        save_token(tok)
    except Exception as exc:                                 # noqa: BLE001
        S["last"] = {"ok": False, "at": now, "msg": str(exc)[:300]}
        return False, S["last"]["msg"]
    with S["lock"]:
        S["state"] = secrets.token_urlsafe(16)               # a link works once
    desc = live.fyers_token_status().get("describe", "")
    S["last"] = {"ok": True, "at": now, "msg": desc}
    return True, desc


def _page(ok: bool, msg: str, board: str | None) -> bytes:
    colour, mark, title = ("#2e7d32", "&#10003;", "Fyers login successful") if ok else \
        ("#c62828", "&#10007;", "Fyers login failed")
    back = (f"<p><a href='{html.escape(board)}'>Back to the board</a>"
            + (" (going back in 3 s)" if ok else "") + "</p>") if board else ""
    refresh = f"<meta http-equiv='refresh' content='3;url={html.escape(board)}'>" \
        if ok and board else ""
    return (f"<html><head><meta charset='utf-8'>{refresh}<title>{title}</title></head>"
            "<body style='font-family:sans-serif;text-align:center;margin-top:80px;"
            "background:#0e1117;color:#e6e6e6'>"
            f"<h2 style='color:{colour}'>{mark} {title}</h2><p>{html.escape(msg)}</p>{back}"
            "</body></html>").encode("utf-8")


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:                                # noqa: N802
        u = urlparse(self.path)
        S = _shared()
        if u.path in ("/ping", "/url"):
            body = json.dumps({"app": MARK, "url": build_url(S["state"])}).encode("utf-8")
            ctype = "application/json"
        elif u.path == "/favicon.ico":
            self.send_response(404)
            self.end_headers()
            return
        else:
            ok, msg = handle(parse_qs(u.query))
            body, ctype = _page(ok, msg, S.get("board")), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_a) -> None:                      # the query holds the auth code
        pass


class _Server(http.server.HTTPServer):
    allow_reuse_address = False      # Windows SO_REUSEADDR = silent double bind


def _peer() -> dict | None:
    """What holds the port, if it is an eqbtst listener: {'app', 'url'}."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"{redirect_uri()}/url", timeout=1.5) as r:
            j = json.loads(r.read().decode("utf-8"))
        return j if j.get("app") == MARK else None
    except Exception:                                        # noqa: BLE001
        return None


def ensure_listener(board: str | None = None) -> str | None:
    """Start (once per process) the redirect listener. None = ready (ours, or another eqbtst
    process's); otherwise why not (port held by something else)."""
    S = _shared()
    if board:
        S["board"] = board
    with S["lock"]:
        srv = S.get("server")
        if srv is not None and S.get("port") == PORT:
            return None
        try:
            srv = _Server(("127.0.0.1", PORT), _Handler)
        except OSError as exc:
            if _peer():
                return None
            return (f"port {PORT} is held by another program ({exc.strerror or exc}) — "
                    "a morning_token.bat window still waiting? Close it, or log in there.")
        threading.Thread(target=srv.serve_forever, name="fyers-login", daemon=True).start()
        S["server"], S["port"] = srv, PORT
    return None


def login_url() -> str | None:
    """The link for the button: our own listener's state, or the peer's that holds the port."""
    S = _shared()
    if S.get("server") is not None and S.get("port") == PORT:
        return build_url(S["state"])
    p = _peer()
    return p.get("url") if p else None


def last_result() -> dict | None:
    """Today's last login attempt through this process's listener."""
    r = _shared().get("last")
    return r if r and str(r.get("at", ""))[:10] == dt.date.today().isoformat() else None


def stop() -> None:
    """Tests: free the port."""
    S = _shared()
    with S["lock"]:
        srv, S["server"], S["port"] = S.get("server"), None, None
    if srv is not None:
        srv.shutdown()
        srv.server_close()
