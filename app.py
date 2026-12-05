import hashlib
import hmac
import logging
import os
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import date, datetime, time as datetime_time, timedelta
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent_core import (
    CHECKPOINT_DB,
    MAX_USER_MESSAGE_TOKENS,
    ResponseLimitError,
    TokenLimitError,
    close_checkpoint_db,
    delete_thread_data,
    estimate_tokens,
    run_turn,
)
from db import connect

logger = logging.getLogger("uvicorn.error")
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
IS_PRODUCTION = APP_ENV in {"prod", "production"}
COOKIE_SECURE_VALUE = os.getenv("COOKIE_SECURE", "1" if IS_PRODUCTION else "0").strip().lower()
COOKIE_SECURE = COOKIE_SECURE_VALUE in {"1", "true", "yes"}
if IS_PRODUCTION and not COOKIE_SECURE:
    raise RuntimeError("COOKIE_SECURE must be enabled in production.")

SESSION_COOKIE = "__Host-perspective_session" if COOKIE_SECURE else "perspective_session"
SESSION_SECONDS = 7 * 24 * 60 * 60
password_hasher = PasswordHasher(time_cost=2, memory_cost=19 * 1024, parallelism=1)
DAILY_TOKEN_LIMIT = max(1, int(os.getenv("DAILY_TOKEN_LIMIT", "10000")))
APP_TIMEZONE_NAME = os.getenv("APP_TIMEZONE", "Asia/Amman").strip()
APP_TIMEZONE = ZoneInfo(APP_TIMEZONE_NAME)

# Behind a load balancer, requests also carry these hosts; the health check uses 127.0.0.1.
LOCAL_HOSTS = ["localhost", "127.0.0.1"]
allowed_hosts_value = os.getenv("ALLOWED_HOSTS", "").strip()
if IS_PRODUCTION and not allowed_hosts_value:
    raise RuntimeError("Set ALLOWED_HOSTS to the public host names before production startup.")
if allowed_hosts_value:
    configured_hosts = [host.strip() for host in allowed_hosts_value.split(",") if host.strip()]
    ALLOWED_HOSTS = list(dict.fromkeys(configured_hosts + LOCAL_HOSTS))
else:
    ALLOWED_HOSTS = ["localhost", "127.0.0.1", "testserver"]

# One reply per conversation at a time. Different conversations never wait on each other.
_thread_locks: dict[str, Lock] = {}
_thread_locks_guard = Lock()


def acquire_thread_lock(thread_id: str) -> Lock:
    with _thread_locks_guard:
        lock = _thread_locks.setdefault(thread_id, Lock())
    if not lock.acquire(timeout=20):
        raise HTTPException(
            status_code=409,
            detail="This conversation is still writing a reply. Please wait a few seconds and try again.",
            headers={"Retry-After": "5"},
        )
    return lock


@contextmanager
def database():
    """Yield a connection that commits on success and rolls back on error."""
    connection = connect(CHECKPOINT_DB)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_account_tables():
    with database() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS app_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                password_scheme TEXT NOT NULL DEFAULT 'pbkdf2_sha256',
                password_iterations INTEGER NOT NULL DEFAULT 390000,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS app_sessions_user_idx ON app_sessions(user_id);
            CREATE TABLE IF NOT EXISTS app_chats (
                thread_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS app_chats_user_idx ON app_chats(user_id, updated_at DESC);
            CREATE TABLE IF NOT EXISTS app_chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL REFERENCES app_chats(thread_id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'bot')),
                text TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS app_chat_messages_thread_idx ON app_chat_messages(thread_id, id);
            CREATE TABLE IF NOT EXISTS app_rate_limits (
                bucket TEXT NOT NULL,
                window_start INTEGER NOT NULL,
                hit_count INTEGER NOT NULL,
                PRIMARY KEY (bucket, window_start)
            );
            CREATE TABLE IF NOT EXISTS app_daily_token_usage (
                user_id INTEGER NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
                usage_date TEXT NOT NULL,
                tokens_used INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, usage_date)
            );
        """)
        user_columns = {row[1] for row in connection.execute("PRAGMA table_info(app_users)")}
        if "password_scheme" not in user_columns:
            connection.execute(
                "ALTER TABLE app_users ADD COLUMN password_scheme TEXT NOT NULL DEFAULT 'pbkdf2_sha256'"
            )
        if "password_iterations" not in user_columns:
            connection.execute(
                "ALTER TABLE app_users ADD COLUMN password_iterations INTEGER NOT NULL DEFAULT 390000"
            )
        now = int(time.time())
        connection.execute(
            "UPDATE app_sessions SET expires_at = MIN(expires_at, ?) WHERE expires_at > ?",
            (now + SESSION_SECONDS, now),
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_account_tables()
    yield
    close_checkpoint_db()


app = FastAPI(
    title="Micro Psychology",
    lifespan=lifespan,
    docs_url=None if IS_PRODUCTION else "/docs",
    redoc_url=None if IS_PRODUCTION else "/redoc",
    openapi_url=None if IS_PRODUCTION else "/openapi.json",
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    # Scripts and styles come only from this origin, so no inline code is needed.
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; "
        "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
    )
    if request.url.path == "/" or request.url.path.startswith(("/auth/", "/chat", "/new-session", "/conversations", "/token-usage")):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
    if IS_PRODUCTION:
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    return response


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class ChatRequest(BaseModel):
    message: str = Field(max_length=10000)
    thread_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    daily_tokens_used: int | None = None
    daily_tokens_remaining: int | None = None
    daily_token_limit: int | None = None
    daily_reset_at: str | None = None
    timezone: str | None = None


def normalized_email(value: str) -> str:
    email = value.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    return email


def password_digest(password: str, salt: bytes, iterations: int) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations).hex()


def enforce_rate_limit(bucket: str, limit: int, window_seconds: int) -> None:
    now = int(time.time())
    window_start = (now // window_seconds) * window_seconds
    with database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT hit_count FROM app_rate_limits WHERE bucket = ? AND window_start = ?",
            (bucket, window_start),
        ).fetchone()
        if row and row["hit_count"] >= limit:
            wait = max(1, window_start + window_seconds - now)
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please wait and try again.",
                headers={"Retry-After": str(wait)},
            )
        connection.execute(
            """INSERT INTO app_rate_limits(bucket, window_start, hit_count) VALUES (?, ?, 1)
               ON CONFLICT(bucket, window_start) DO UPDATE SET hit_count = hit_count + 1""",
            (bucket, window_start),
        )
        connection.execute(
            "DELETE FROM app_rate_limits WHERE window_start < ?",
            (now - 24 * 60 * 60,),
        )


def daily_token_window(usage_date=None):
    today = usage_date or datetime.now(APP_TIMEZONE).date()
    reset_at = datetime.combine(today + timedelta(days=1), datetime_time.min, tzinfo=APP_TIMEZONE)
    return today.isoformat(), reset_at


def get_daily_token_usage(user_id: int, usage_date=None) -> dict:
    today_key, reset_at = daily_token_window(usage_date)
    with database() as connection:
        row = connection.execute(
            "SELECT tokens_used FROM app_daily_token_usage WHERE user_id = ? AND usage_date = ?",
            (user_id, today_key),
        ).fetchone()
    used = int(row["tokens_used"]) if row else 0
    return {
        "daily_tokens_used": used,
        "daily_tokens_remaining": max(0, DAILY_TOKEN_LIMIT - used),
        "daily_token_limit": DAILY_TOKEN_LIMIT,
        "daily_reset_at": reset_at.isoformat(),
        "timezone": APP_TIMEZONE_NAME,
    }


def reserve_daily_input_tokens(user_id: int, input_tokens: int) -> str:
    usage_date, reset_at = daily_token_window()
    now = datetime.now(APP_TIMEZONE)
    with database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT tokens_used FROM app_daily_token_usage WHERE user_id = ? AND usage_date = ?",
            (user_id, usage_date),
        ).fetchone()
        used = int(row["tokens_used"]) if row else 0
        remaining = max(0, DAILY_TOKEN_LIMIT - used)
        if input_tokens > remaining:
            reset_wait = max(1, int(reset_at.timestamp() - time.time()))
            if remaining == 0:
                detail = (
                    f"Your daily limit of {DAILY_TOKEN_LIMIT:,} estimated tokens is reached. "
                    f"It resets tomorrow at midnight ({APP_TIMEZONE_NAME})."
                )
            else:
                detail = (
                    f"Only {remaining:,} estimated tokens remain today. Shorten this message "
                    "or wait until your limit resets tomorrow."
                )
            raise HTTPException(
                status_code=429,
                detail=detail,
                headers={"Retry-After": str(reset_wait)},
            )
        connection.execute(
            """INSERT INTO app_daily_token_usage(user_id, usage_date, tokens_used)
               VALUES (?, ?, ?)
               ON CONFLICT(user_id, usage_date)
               DO UPDATE SET tokens_used = tokens_used + excluded.tokens_used""",
            (user_id, usage_date, input_tokens),
        )
        cutoff = (now.date() - timedelta(days=30)).isoformat()
        connection.execute("DELETE FROM app_daily_token_usage WHERE usage_date < ?", (cutoff,))
    return usage_date


def refund_daily_input_tokens(user_id: int, usage_date: str, input_tokens: int) -> None:
    """Give back the reserved input tokens when a reply fails, so users aren't charged for errors."""
    with database() as connection:
        connection.execute(
            """UPDATE app_daily_token_usage SET tokens_used = MAX(0, tokens_used - ?)
               WHERE user_id = ? AND usage_date = ?""",
            (input_tokens, user_id, usage_date),
        )


def add_daily_output_tokens(connection, user_id: int, usage_date: str, output_tokens: int) -> None:
    connection.execute(
        "UPDATE app_daily_token_usage SET tokens_used = MIN(?, tokens_used + ?) WHERE user_id = ? AND usage_date = ?",
        (DAILY_TOKEN_LIMIT, output_tokens, user_id, usage_date),
    )


def rate_limit_client_key(request: Request, action: str) -> str:
    # Uvicorn runs with --proxy-headers, so this is the real client IP behind the host's proxy.
    host = request.client.host if request.client else "unknown"
    host_hash = hashlib.sha256(host.encode("utf-8")).hexdigest()
    return f"{action}:ip:{host_hash}"


def create_login_session(user_id: int, response: Response):
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    now = int(time.time())
    with database() as connection:
        connection.execute(
            "INSERT INTO app_sessions(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (token_hash, user_id, now + SESSION_SECONDS),
        )
        connection.execute("DELETE FROM app_sessions WHERE expires_at <= ?", (now,))
    response.set_cookie(
        SESSION_COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
        secure=COOKIE_SECURE, samesite="strict", path="/"
    )


def current_user(request: Request) -> dict:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Please sign in.")
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with database() as connection:
        row = connection.execute(
            """SELECT u.id, u.email FROM app_sessions s
               JOIN app_users u ON u.id = s.user_id
               WHERE s.token_hash = ? AND s.expires_at > ?""",
            (token_hash, int(time.time())),
        ).fetchone()
        if row is None:
            # Delete inside the transaction, then raise outside it, so the delete is committed.
            connection.execute("DELETE FROM app_sessions WHERE token_hash = ?", (token_hash,))
    if row is None:
        raise HTTPException(status_code=401, detail="Please sign in again.")
    return {"id": row["id"], "email": row["email"]}


@app.get("/")
def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    # Touch the database too, so a broken or unmounted data volume shows as unhealthy.
    try:
        with database() as connection:
            connection.execute("SELECT 1").fetchone()
    except sqlite3.Error as exc:
        logger.exception("Health check could not reach the database.")
        raise HTTPException(status_code=503, detail="Database unavailable.") from exc
    return {"status": "ok"}


@app.get("/token-usage")
def token_usage(user: dict = Depends(current_user)):
    return get_daily_token_usage(user["id"])


@app.post("/auth/register")
def register(credentials: Credentials, request: Request, response: Response):
    enforce_rate_limit(rate_limit_client_key(request, "register"), 8, 60 * 60)
    email = normalized_email(credentials.email)
    if len(credentials.password) < 12:
        raise HTTPException(status_code=400, detail="Use a password or passphrase with at least 12 characters.")
    encoded_hash = password_hasher.hash(credentials.password)
    try:
        with database() as connection:
            cursor = connection.execute(
                """INSERT INTO app_users(email, password_salt, password_hash, password_scheme, password_iterations, created_at)
                   VALUES (?, ?, ?, 'argon2id', 0, ?)""",
                (email, "", encoded_hash, int(time.time())),
            )
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="An account with that email already exists.") from exc
    create_login_session(user_id, response)
    return {"id": user_id, "email": email}


@app.post("/auth/login")
def login(credentials: Credentials, request: Request, response: Response):
    enforce_rate_limit(rate_limit_client_key(request, "login"), 120, 15 * 60)
    email = normalized_email(credentials.email)
    email_hash = hashlib.sha256(email.encode("utf-8")).hexdigest()
    enforce_rate_limit(f"login:email:{email_hash}", 10, 15 * 60)
    with database() as connection:
        user = connection.execute(
            "SELECT id, email, password_salt, password_hash, password_scheme, password_iterations FROM app_users WHERE email = ?",
            (email,),
        ).fetchone()
    if user is None:
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    scheme = user["password_scheme"] or "pbkdf2_sha256"
    if scheme == "argon2id":
        try:
            password_hasher.verify(user["password_hash"], credentials.password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            raise HTTPException(status_code=401, detail="Email or password is incorrect.")
        needs_upgrade = password_hasher.check_needs_rehash(user["password_hash"])
    elif scheme == "pbkdf2_sha256":
        iterations = user["password_iterations"] or 390_000
        salt = bytes.fromhex(user["password_salt"])
        actual = password_digest(credentials.password, salt, iterations)
        if not hmac.compare_digest(actual, user["password_hash"]):
            raise HTTPException(status_code=401, detail="Email or password is incorrect.")
        needs_upgrade = True
    else:
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    if needs_upgrade:
        upgraded_hash = password_hasher.hash(credentials.password)
        with database() as connection:
            connection.execute(
                """UPDATE app_users SET password_salt = '', password_hash = ?,
                   password_scheme = 'argon2id', password_iterations = 0 WHERE id = ?""",
                (upgraded_hash, user["id"]),
            )
    create_login_session(user["id"], response)
    return {"id": user["id"], "email": user["email"]}


@app.post("/auth/logout")
def logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        with database() as connection:
            connection.execute(
                "DELETE FROM app_sessions WHERE token_hash = ?",
                (hashlib.sha256(token.encode()).hexdigest(),),
            )
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, secure=COOKIE_SECURE, samesite="strict")
    return {"ok": True}


@app.get("/auth/me")
def me(user: dict = Depends(current_user)):
    return user


@app.get("/conversations")
def conversations(user: dict = Depends(current_user)):
    with database() as connection:
        chats = connection.execute(
            "SELECT thread_id, title, updated_at FROM app_chats WHERE user_id = ? ORDER BY updated_at DESC",
            (user["id"],),
        ).fetchall()
        result = []
        for chat in chats:
            messages = connection.execute(
                "SELECT role, text FROM app_chat_messages WHERE thread_id = ? ORDER BY id",
                (chat["thread_id"],),
            ).fetchall()
            result.append({
                "thread_id": chat["thread_id"], "title": chat["title"], "updated_at": chat["updated_at"],
                "messages": [{"role": row["role"], "text": row["text"]} for row in messages],
            })
    return {"conversations": result}


@app.post("/new-session", response_model=ChatResponse)
def new_session(user: dict = Depends(current_user)):
    enforce_rate_limit(f"new-session:user:{user['id']}", 30, 60)
    thread_id = f"web_{uuid.uuid4().hex}"
    now = int(time.time())
    with database() as connection:
        connection.execute(
            "INSERT INTO app_chats(thread_id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (thread_id, user["id"], "New reflection", now, now),
        )
    return ChatResponse(reply="", thread_id=thread_id)


@app.delete("/conversations/{thread_id}")
def delete_conversation(thread_id: str, user: dict = Depends(current_user)):
    with database() as connection:
        owned = connection.execute(
            "SELECT thread_id FROM app_chats WHERE thread_id = ? AND user_id = ?",
            (thread_id, user["id"]),
        ).fetchone()
    if owned is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    delete_thread_data(thread_id)
    with database() as connection:
        connection.execute(
            "DELETE FROM app_chats WHERE thread_id = ? AND user_id = ?",
            (thread_id, user["id"]),
        )
    return {"ok": True}


def chat_error_to_http(exc: Exception) -> HTTPException:
    """Turn an agent failure into a clear HTTP error. Call from inside an except block."""
    if isinstance(exc, TokenLimitError):
        return HTTPException(status_code=413, detail=str(exc))
    if isinstance(exc, ResponseLimitError):
        return HTTPException(status_code=502, detail=str(exc))
    logger.exception("Chat generation failed")
    message = str(exc).casefold()
    if "timeout" in message or "timed out" in message:
        return HTTPException(status_code=504, detail="The reply took too long. Please try again.")
    return HTTPException(status_code=502, detail="The reply could not be completed. Please try again.")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, user: dict = Depends(current_user)):
    enforce_rate_limit(f"chat:user:{user['id']}", 20, 60)
    enforce_rate_limit(f"chat-hour:user:{user['id']}", 200, 60 * 60)
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    input_tokens = estimate_tokens(text)
    if input_tokens >= MAX_USER_MESSAGE_TOKENS:
        raise HTTPException(
            status_code=413,
            detail=f"You have reached the {MAX_USER_MESSAGE_TOKENS:,}-token message limit. Please shorten your message and try again.",
        )
    if not req.thread_id:
        raise HTTPException(status_code=400, detail="Start a new conversation first.")
    with database() as connection:
        owned = connection.execute(
            "SELECT title FROM app_chats WHERE thread_id = ? AND user_id = ?",
            (req.thread_id, user["id"]),
        ).fetchone()
    if owned is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    usage_date = reserve_daily_input_tokens(user["id"], input_tokens)
    try:
        thread_lock = acquire_thread_lock(req.thread_id)
    except HTTPException:
        refund_daily_input_tokens(user["id"], usage_date, input_tokens)
        raise
    try:
        reply = run_turn(text, thread_id=req.thread_id)
    except Exception as exc:
        refund_daily_input_tokens(user["id"], usage_date, input_tokens)
        raise chat_error_to_http(exc) from exc
    finally:
        thread_lock.release()

    now = int(time.time())
    title = owned["title"]
    if title == "New reflection":
        title = text[:72] + ("…" if len(text) > 72 else "")
    with database() as connection:
        connection.execute(
            "INSERT INTO app_chat_messages(thread_id, role, text, created_at) VALUES (?, 'user', ?, ?)",
            (req.thread_id, text, now),
        )
        connection.execute(
            "INSERT INTO app_chat_messages(thread_id, role, text, created_at) VALUES (?, 'bot', ?, ?)",
            (req.thread_id, reply, now),
        )
        connection.execute(
            "UPDATE app_chats SET title = ?, updated_at = ? WHERE thread_id = ? AND user_id = ?",
            (title, now, req.thread_id, user["id"]),
        )
        add_daily_output_tokens(connection, user["id"], usage_date, estimate_tokens(reply))
    usage = get_daily_token_usage(user["id"], date.fromisoformat(usage_date))
    return ChatResponse(reply=reply, thread_id=req.thread_id, **usage)
