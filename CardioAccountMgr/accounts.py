"""Read the CardioScope account list without opening the databases for writing."""

from contextlib import closing
from dataclasses import dataclass
import sqlite3

from core.auth import DEMO_ACCOUNT, DEMO_PASSWORD, _database_candidates


@dataclass(frozen=True)
class Account:
    name: str
    demo_password: str | None = None


def load_accounts() -> tuple[list[Account], list[str]]:
    registered: dict[str, Account] = {}
    problems: list[str] = []
    for path in _database_candidates():
        try:
            if not path.exists():
                continue
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0.5)) as db:
                rows = db.execute("SELECT account FROM accounts ORDER BY account_key").fetchall()
        except sqlite3.OperationalError as exc:
            if str(exc).casefold() != "no such table: accounts":
                problems.append(f"{path}\n{exc}")
            continue
        except (OSError, sqlite3.Error, ValueError) as exc:
            problems.append(f"{path}\n{exc}")
            continue

        for (name,) in rows:
            key = name.casefold()
            if key != DEMO_ACCOUNT.casefold():
                registered.setdefault(key, Account(name))

    accounts = [Account(DEMO_ACCOUNT, DEMO_PASSWORD)]
    accounts.extend(registered[key] for key in sorted(registered))
    return accounts, problems
