"""Login sessions for FindoraAI.

After login the browser gets an HttpOnly cookie holding a signed token (user name + expiry + HMAC).
JavaScript cannot read it and it cannot be forged without the server secret.

AuthMiddleware protects /memory/* and /vision/*:
  * no valid session -> 401 (WebSocket: closed with code 4401)
  * the user comes from the session ONLY: any X-User-Id header or ?user_id= sent by the browser is
    replaced, so nobody can read another user's memories by changing a name
  * only the routes the app needs are reachable; everything else there is 404
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

COOKIE = "findora_session"
SESSION_DAYS = 30
_SECRET_FILE = Path(__file__).resolve().parent / ".session_secret"


def _load_secret() -> bytes:
    """AUTH_SECRET from .env, else a random secret created once and kept in .session_secret (git-ignored)."""
    env = os.getenv("AUTH_SECRET", "").strip()
    if env:
        return env.encode()
    if _SECRET_FILE.exists():
        return _SECRET_FILE.read_bytes().strip()
    secret = secrets.token_hex(32).encode()
    _SECRET_FILE.write_bytes(secret)
    return secret


SECRET = _load_secret()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


WS_TICKET_SECONDS = 120


def make_token(username: str, days: int = SESSION_DAYS, purpose: str = "session", seconds: int | None = None) -> str:
    """Signed token. purpose "session" = login cookie; "ws" = short ticket for the live camera connection."""
    life = seconds if seconds is not None else days * 86400
    payload = f"{purpose}|{username}|{int(time.time()) + life}".encode()
    sig = hmac.new(SECRET, payload, hashlib.sha256).digest()
    return f"{_b64(payload)}.{_b64(sig)}"


def read_token(token: str | None, purpose: str = "session") -> str | None:
    """The user name in a valid, unexpired token made for `purpose`, else None."""
    if not token or "." not in token:
        return None
    try:
        p, s = token.split(".", 1)
        payload, sig = _unb64(p), _unb64(s)
    except Exception:
        return None
    if not hmac.compare_digest(sig, hmac.new(SECRET, payload, hashlib.sha256).digest()):
        return None
    try:
        kind, rest = payload.decode().split("|", 1)
        user, expires = rest.rsplit("|", 1)
        if kind != purpose or int(expires) < time.time():
            return None
    except ValueError:
        return None
    return user or None


def cookie_from_headers(headers: list[tuple[bytes, bytes]]) -> str | None:
    for k, v in headers:
        if k.lower() == b"cookie":
            jar = SimpleCookie()
            try:
                jar.load(v.decode("latin-1"))
            except Exception:
                return None
            if COOKIE in jar:
                return jar[COOKIE].value
    return None


def is_https(headers: list[tuple[bytes, bytes]], scheme: str) -> bool:
    if scheme in ("https", "wss"):
        return True
    return any(k.lower() == b"x-forwarded-proto" and v.decode("latin-1").lower().startswith("https") for k, v in headers)


# ---------------------------------------------------------------- login attempt limit
_FAILS: dict[str, list[float]] = {}
MAX_FAILS, FAIL_WINDOW_S = 8, 600


def too_many_failures(key: str) -> bool:
    now = time.time()
    recent = [t for t in _FAILS.get(key, []) if now - t < FAIL_WINDOW_S]
    _FAILS[key] = recent
    return len(recent) >= MAX_FAILS


def record_failure(key: str) -> None:
    _FAILS.setdefault(key, []).append(time.time())


def clear_failures(key: str) -> None:
    _FAILS.pop(key, None)


# ---------------------------------------------------------------- middleware
PROTECTED = ("/memory", "/vision")
PUBLIC = {"/memory/health", "/vision/health"}
# What the FindoraAI app uses. Anything else under /memory or /vision is hidden.
ALLOWED = (
    ("GET", "/memory/items"),
    ("DELETE", "/memory/items/"),
    ("GET", "/memory/sightings"),
    ("DELETE", "/memory/sightings/"),
    ("GET", "/memory/search"),
    ("GET", "/memory/ask"),
    ("POST", "/memory/ask"),
    ("GET", "/memory/stats"),
    ("GET", "/memory/cameras"),
    ("GET", "/memory/journey"),
    ("GET", "/memory/media/"),
    ("GET", "/memory/export."),
    ("POST", "/vision/detect"),
    ("GET", "/vision/ws"),
    ("GET", "/vision/info"),
    ("GET", "/vision/zones"),
    ("POST", "/vision/zones"),
    ("DELETE", "/vision/zones"),
    ("GET", "/vision/items"),
    ("POST", "/vision/items"),
    ("DELETE", "/vision/items/"),
)


def _allowed(method: str, path: str) -> bool:
    """Entries ending in "/" or "." are prefixes (e.g. /memory/media/<file>); the others must match exactly."""
    for m, route in ALLOWED:
        if method == m and (path.startswith(route) if route.endswith(("/", ".")) else path == route):
            return True
    return False


def _forwarded(headers: list[tuple[bytes, bytes]]) -> bool:
    """True for a request that came through a proxy/tunnel from the internet."""
    return any(k.lower() in (b"x-forwarded-for", b"tailscale-funnel-request") for k, _ in headers)


class AuthMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        # Requests from the internet (through Tailscale Funnel, Vercel or another proxy) carry
        # X-Forwarded-For. They may only use the app's API; the old routes (/history, /uploads,
        # /upload, /detect...) and /docs have no login and stay available on this laptop only.
        if not scope["path"].startswith(("/auth/", *[p + "/" for p in PROTECTED])) and _forwarded(scope["headers"]):
            return await self._deny(scope, receive, send, 404, "Not found")
        if not scope["path"].startswith(PROTECTED) or scope["path"] in PUBLIC:
            return await self.app(scope, receive, send)

        is_ws = scope["type"] == "websocket"
        method = "GET" if is_ws else scope["method"]
        if method == "HEAD":
            method = "GET"
        user = read_token(cookie_from_headers(scope["headers"]))
        query = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
        if user is None and is_ws and scope["path"] == "/vision/ws":
            # Live camera opened directly on the backend (the web app is hosted elsewhere, e.g. Vercel,
            # which can't forward WebSockets): a short ticket from /auth/ws-ticket replaces the cookie.
            user = read_token(dict(query).get("ticket"), purpose="ws")

        if user is None:
            return await self._deny(scope, receive, send, 401, "Please log in")
        if not _allowed(method, scope["path"]):
            return await self._deny(scope, receive, send, 404, "Not found")

        # The session decides who the user is; drop anything the browser claimed.
        headers = [(k, v) for k, v in scope["headers"] if k.lower() != b"x-user-id"]
        headers.append((b"x-user-id", user.encode()))
        query = [(k, v) for k, v in query if k not in ("user_id", "ticket")]
        query.append(("user_id", user))
        scope = dict(scope, headers=headers, query_string=urlencode(query).encode(), auth_user=user)
        return await self.app(scope, receive, send)

    @staticmethod
    async def _deny(scope, receive, send, status: int, message: str):
        if scope["type"] == "websocket":
            await receive()  # websocket.connect
            await send({"type": "websocket.close", "code": 4401 if status == 401 else 4404})
            return
        body = ('{"detail": "%s"}' % message).encode()
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
