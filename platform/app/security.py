"""Authentication, session cookies, CSRF and login rate limiting."""

import hashlib
import hmac
import secrets
import time
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import HTTPException, Request

from . import config, db

SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 1
LOGIN_MAX_FAILURES = 8
LOGIN_WINDOW_SECONDS = 300
LOGIN_LOCK_SECONDS = 120
REGISTER_MAX_PER_WINDOW = 10
REGISTER_WINDOW_SECONDS = 3600
PASSWORD_CHANGE_MAX = 30
PASSWORD_CHANGE_WINDOW_SECONDS = 300

_failures = {}
_registrations = {}
_password_changes = {}


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=SCRYPT_N,
                            r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    return (f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}$"
            f"{salt.hex()}${digest.hex()}")


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_hex, digest_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(password.encode("utf-8"),
                                salt=bytes.fromhex(salt_hex), n=int(n),
                                r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(digest.hex(), digest_hex)
    except Exception:
        return False


def create_token(user) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user["username"],
        "uid": user["id"],
        "role": user["role"],
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=config.SESSION_HOURS)).timestamp()),
        "jti": secrets.token_hex(8),
    }
    return jwt.encode(payload, config.jwt_secret(), algorithm="HS256")


def decode_token(token: str):
    try:
        return jwt.decode(token, config.jwt_secret(), algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def current_user(request: Request):
    token = request.cookies.get(config.COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="未登录")
    payload = decode_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="会话已过期，请重新登录")
    with db.db() as conn:
        row = conn.execute("SELECT * FROM users WHERE id=? AND is_active=1",
                           (payload.get("uid"),)).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="账号不可用")
    return dict(row)


def admin_user(user=None):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


def client_ip(request: Request) -> str:
    return (request.headers.get("cf-connecting-ip")
            or (request.client.host if request.client else "")
            or "unknown")


def note_failure(ip: str, username: str):
    key = (ip, username.lower())
    now = time.monotonic()
    items = [t for t in _failures.get(key, []) if now - t < LOGIN_WINDOW_SECONDS]
    items.append(now)
    _failures[key] = items


def is_locked(ip: str, username: str) -> int:
    key = (ip, username.lower())
    now = time.monotonic()
    items = [t for t in _failures.get(key, []) if now - t < LOGIN_WINDOW_SECONDS]
    _failures[key] = items
    if len(items) >= LOGIN_MAX_FAILURES:
        return int(LOGIN_LOCK_SECONDS - (now - items[-1])) + 1
    return 0


def clear_failures(ip: str, username: str):
    _failures.pop((ip, username.lower()), None)


def registration_locked(ip: str) -> int:
    now = time.monotonic()
    items = [t for t in _registrations.get(ip, [])
             if now - t < REGISTER_WINDOW_SECONDS]
    _registrations[ip] = items
    if len(items) >= REGISTER_MAX_PER_WINDOW:
        return int(REGISTER_WINDOW_SECONDS - (now - items[-1])) + 1
    return 0


def note_registration(ip: str):
    _registrations.setdefault(ip, []).append(time.monotonic())


def password_change_locked(user_id: int) -> int:
    now = time.monotonic()
    items = [t for t in _password_changes.get(user_id, [])
             if now - t < PASSWORD_CHANGE_WINDOW_SECONDS]
    _password_changes[user_id] = items
    if len(items) >= PASSWORD_CHANGE_MAX:
        return int(PASSWORD_CHANGE_WINDOW_SECONDS - (now - items[-1])) + 1
    return 0


def note_password_change(user_id: int):
    _password_changes.setdefault(user_id, []).append(time.monotonic())


def clear_password_changes(user_id: int):
    _password_changes.pop(user_id, None)


def new_csrf() -> str:
    return secrets.token_urlsafe(24)


def check_csrf(request: Request):
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    if request.url.path == "/api/auth/login":
        return
    if request.url.path == "/api/auth/register":
        return
    cookie = request.cookies.get(config.CSRF_COOKIE)
    header = request.headers.get("x-csrf-token")
    if not cookie or not header or not hmac.compare_digest(cookie, header):
        raise HTTPException(status_code=403, detail="CSRF 校验失败，请刷新页面")


def bootstrap_admin():
    """Create the first admin once; the password is written to a private file."""
    with db.db() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"]
        if count:
            return
        username = "admin"
        password = secrets.token_urlsafe(12)
        conn.execute(
            "INSERT INTO users (username, display_name, password_hash, role, "
            "is_active, created_at) VALUES (?,?,?,?,1,?)",
            (username, "平台管理员", hash_password(password), "admin", db.now()))
    path = config.CONFIG_DIR / "initial_admin_password.txt"
    path.write_text(
        "图溯无人机航拍影像检索与区域定位平台 V1.0 初始管理员口令\n"
        f"用户名: {username}\n口令: {password}\n"
        "首次登录后请在系统设置中修改密码。\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
