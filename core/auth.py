"""Local account registration and authentication for the desktop application."""

from __future__ import annotations

from contextlib import closing
import getpass
import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets
import sqlite3
import tempfile

DEMO_ACCOUNT = "admin"
DEMO_PASSWORD = "123456"
PASSWORD_ITERATIONS = 600_000
ACCOUNT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9@._-]{2,63}")


def _database_candidates(db_path: str | Path | None = None) -> list[Path]:
    if db_path is not None:
        return [Path(db_path).expanduser()]
    configured = os.getenv("CARDIO_AUTH_DB", "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_absolute():
            return [path]
        # A relative override must not resolve against the process working
        # directory: packaged apps are often launched from a read-only install
        # folder such as Program Files.
        return [directory / path for directory in _user_data_directories()]
    return [directory / "accounts.sqlite3" for directory in _user_data_directories()]


def _is_storage_location_error(exc: BaseException) -> bool:
    if isinstance(exc, OSError):
        return True
    if isinstance(exc, sqlite3.OperationalError):
        message = str(exc).casefold()
        return "readonly" in message or "unable to open database file" in message
    return False


def _account_exists(path: Path, account_key: str) -> bool:
    if not path.exists():
        return False
    try:
        with closing(sqlite3.connect(path, timeout=5)) as connection:
            return connection.execute(
                "SELECT 1 FROM accounts WHERE account_key = ?", (account_key,)
            ).fetchone() is not None
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).casefold():
            return False
        raise


def _user_data_directories() -> list[Path]:
    """Return preferred and fallback per-user locations for app data."""
    directories: list[Path] = []
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if local_app_data:
        root = Path(local_app_data).expanduser()
        if root.is_absolute():
            directories.append(root / "CardioScope")
    if os.name == "nt":
        # Derive the conventional location when a packaged launch omits
        # LOCALAPPDATA, then try the roaming profile and a profile-local folder
        # if the preferred directory is present but not writable.
        directories.append(Path.home() / "AppData" / "Local" / "CardioScope")
        roaming_app_data = os.getenv("APPDATA", "").strip()
        if roaming_app_data:
            roaming_root = Path(roaming_app_data).expanduser()
            if roaming_root.is_absolute():
                directories.append(roaming_root / "CardioScope")
        directories.append(Path.home() / "CardioScopeData")
        username = os.getenv("USERNAME", "").strip() or getpass.getuser()
        username = re.sub(r"[^A-Za-z0-9._-]", "_", username).strip(" ._-") or "user"
        directories.append(Path(tempfile.gettempdir()) / "CardioScope" / username)
    else:
        directories.append(Path.home() / ".cache" / "cardioscope")

    # LOCALAPPDATA and the conventional fallback can point to the same folder.
    unique: list[Path] = []
    seen: set[str] = set()
    for directory in directories:
        absolute = Path(os.path.abspath(directory))
        key = os.path.normcase(str(absolute))
        if key not in seen:
            seen.add(key)
            unique.append(absolute)
    return unique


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
    candidates = _database_candidates(db_path)
    can_fallback = db_path is None and len(candidates) > 1

    # Check every readable candidate first so a read-only primary database
    # cannot be bypassed to register an already-used account in a fallback.
    for path in candidates:
        try:
            if _account_exists(path, account.casefold()):
                raise ValueError("该账号已存在，请更换账号或直接登录")
        except (OSError, sqlite3.Error) as exc:
            if not can_fallback or not _is_storage_location_error(exc):
                raise

    last_storage_error: OSError | sqlite3.Error | None = None
    for path in candidates:
        try:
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
        except ValueError:
            raise
        except (OSError, sqlite3.Error) as exc:
            if not can_fallback or not _is_storage_location_error(exc):
                raise
            last_storage_error = exc

    if last_storage_error is not None:
        raise last_storage_error
    raise OSError("没有可用的账号存储位置")


def authenticate(
    account: str, password: str, *, db_path: str | Path | None = None
) -> bool:
    """Validate a registered local account or the built-in demonstration account."""
    account = account.strip()
    if account.casefold() == DEMO_ACCOUNT.casefold():
        return hmac.compare_digest(password.encode("utf-8"), DEMO_PASSWORD.encode("utf-8"))
    if not account or not password or len(password) > 128:
        return False
    candidates = _database_candidates(db_path)
    can_fallback = db_path is None and len(candidates) > 1
    last_storage_error: OSError | sqlite3.Error | None = None
    for path in candidates:
        if not path.exists():
            continue
        try:
            with closing(sqlite3.connect(path, timeout=5)) as connection:
                record = connection.execute(
                    "SELECT salt, password_hash, iterations FROM accounts WHERE account_key = ?",
                    (account.casefold(),),
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).casefold():
                continue
            if not can_fallback or not _is_storage_location_error(exc):
                raise
            last_storage_error = exc
            continue
        except OSError as exc:
            if not can_fallback:
                raise
            last_storage_error = exc
            continue
        if record is None:
            continue
        salt, expected_hash, iterations = record
        actual_hash = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, iterations
        )
        return hmac.compare_digest(actual_hash, expected_hash)
    if last_storage_error is not None:
        raise last_storage_error
    return False
