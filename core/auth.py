"""Local account registration and authentication for the desktop application."""

from __future__ import annotations

from contextlib import closing
import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets
import sqlite3

DEMO_ACCOUNT = "admin"
DEMO_PASSWORD = "123456"
PASSWORD_ITERATIONS = 600_000
ACCOUNT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9@._-]{2,63}")


def _database_path(db_path: str | Path | None) -> Path:
    if db_path is not None:
        return Path(db_path).expanduser()
    configured = os.getenv("CARDIO_AUTH_DB", "").strip()
    if configured:
        return Path(configured).expanduser()
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "CardioScope" / "accounts.sqlite3"
    return Path.home() / ".cache" / "cardioscope" / "accounts.sqlite3"


def register_account(
    account: str, password: str, *, db_path: str | Path | None = None
) -> str:
    """Create a local account; return its trimmed name or raise ValueError.

    Account names are case insensitive. Only salted PBKDF2-SHA256 hashes are
    stored. Storage errors propagate so the UI can report an unavailable store.
    """
    account = account.strip()
    if not ACCOUNT_PATTERN.fullmatch(account):
        raise ValueError("账号须为 3–64 位，以字母或数字开头，可包含 . _ - @")
    if account.casefold() == DEMO_ACCOUNT.casefold():
        raise ValueError("该账号已存在，请更换账号或直接登录")
    if not 8 <= len(password) <= 128:
        raise ValueError("密码长度须为 8–128 位")
    if not any(char.isalpha() for char in password) or not any(
        char.isdigit() for char in password
    ):
        raise ValueError("密码须同时包含字母和数字")

    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
    )
    path = _database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as connection, connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS accounts (
                account_key TEXT PRIMARY KEY,
                account TEXT NOT NULL,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                iterations INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        try:
            connection.execute(
                "INSERT INTO accounts (account_key, account, salt, password_hash, iterations) "
                "VALUES (?, ?, ?, ?, ?)",
                (account.casefold(), account, salt, password_hash, PASSWORD_ITERATIONS),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("该账号已存在，请更换账号或直接登录") from exc
    return account


def authenticate(
    account: str, password: str, *, db_path: str | Path | None = None
) -> bool:
    """Validate a registered local account or the built-in demonstration account."""
    account = account.strip()
    if account.casefold() == DEMO_ACCOUNT.casefold():
        return hmac.compare_digest(password.encode("utf-8"), DEMO_PASSWORD.encode("utf-8"))
    if not account or not password or len(password) > 128:
        return False
    path = _database_path(db_path)
    if not path.exists():
        return False
    with closing(sqlite3.connect(path, timeout=5)) as connection:
        record = connection.execute(
            "SELECT salt, password_hash, iterations FROM accounts WHERE account_key = ?",
            (account.casefold(),),
        ).fetchone()
    if record is None:
        return False
    salt, expected_hash, iterations = record
    actual_hash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual_hash, expected_hash)
