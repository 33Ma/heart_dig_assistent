"""SQLite-backed distributed task queue with leases and retries."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
from threading import Event, RLock, Thread
from typing import Any, Callable, Mapping
from uuid import uuid4


LOGGER = logging.getLogger(__name__)


class QueueError(RuntimeError):
    """Base exception for queue state errors."""


class QueueOwnershipError(QueueError):
    """Raised when a worker acknowledges a task it does not own."""


@dataclass(frozen=True)
class QueueTask:
    id: str
    kind: str
    payload: dict[str, Any]
    status: str
    attempts: int
    priority: int
    lease_owner: str | None
    lease_until: float | None
    created_at: float
    updated_at: float
    result: dict[str, Any] | None = None
    last_error: str | None = None
    max_attempts: int = 3


def _default_queue_path() -> Path:
    configured = os.getenv("CARDIO_TASK_QUEUE_DB", "").strip()
    if configured:
        return Path(configured).expanduser()
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "CardioScope" / "tasks.sqlite3"
    return Path.home() / ".cache" / "cardioscope" / "tasks.sqlite3"


class DistributedTaskQueue:
    """A lease queue usable by multiple processes sharing the SQLite file."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path).expanduser() if path is not None else _default_queue_path()
        self._lock = RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(str(self.path), timeout=5)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("PRAGMA journal_mode=WAL")
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS task_queue (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    priority INTEGER NOT NULL DEFAULT 0,
                    available_at REAL NOT NULL,
                    lease_owner TEXT,
                    lease_until REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    result_json TEXT,
                    last_error TEXT,
                    max_attempts INTEGER NOT NULL DEFAULT 3
                )
                """
            )
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(task_queue)")}
            if "max_attempts" not in columns:
                connection.execute("ALTER TABLE task_queue ADD COLUMN max_attempts INTEGER NOT NULL DEFAULT 3")
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_task_queue_claim
                ON task_queue(status, available_at, priority DESC, created_at)
                """
            )

    def enqueue(
        self,
        kind: str,
        payload: Mapping[str, Any],
        *,
        priority: int = 0,
        delay_s: float = 0.0,
        task_id: str | None = None,
        max_attempts: int = 3,
    ) -> str:
        if not kind.strip():
            raise ValueError("任务类型不能为空")
        task_id = task_id or uuid4().hex
        now = time.time()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO task_queue
                (id, kind, payload_json, status, attempts, priority,
                  available_at, created_at, updated_at, max_attempts)
                VALUES (?, ?, ?, 'pending', 0, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    kind.strip(),
                    json.dumps(dict(payload), ensure_ascii=False, default=str),
                    int(priority),
                    now + max(0.0, float(delay_s)),
                    now,
                    now,
                    max(1, int(max_attempts)),
                ),
            )
        return task_id

    def claim(
        self, worker_id: str | None = None, *, lease_s: float = 300.0,
        max_attempts: int | None = None,
    ) -> QueueTask | None:
        owner = worker_id or uuid4().hex
        now = time.time()
        lease_until = now + max(1.0, float(lease_s))
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                UPDATE task_queue
                SET status = 'failed', lease_owner = NULL, lease_until = NULL,
                    updated_at = ?, last_error = '任务重试次数已耗尽（含租约过期）'
                WHERE attempts >= max_attempts
                  AND (status = 'pending' OR (status = 'running' AND lease_until <= ?))
                """,
                (now, now),
            )
            row = connection.execute(
                """
                SELECT * FROM task_queue
                WHERE (status = 'pending' AND available_at <= ?)
                   OR (status = 'running' AND lease_until <= ?)
                ORDER BY priority DESC, created_at
                LIMIT 1
                """,
                (now, now),
            ).fetchone()
            if row is None:
                return None
            attempts = int(row["attempts"]) + 1
            limit = (
                max(1, int(max_attempts))
                if max_attempts is not None and row["attempts"] == 0
                else int(row["max_attempts"])
            )
            connection.execute(
                """
                UPDATE task_queue
                SET status = 'running', attempts = ?, lease_owner = ?,
                    lease_until = ?, updated_at = ?, last_error = NULL, max_attempts = ?
                WHERE id = ?
                """,
                (attempts, owner, lease_until, now, limit, row["id"]),
            )
            updated = connection.execute(
                "SELECT * FROM task_queue WHERE id = ?", (row["id"],)
            ).fetchone()
        return self._task_from_row(updated)

    def renew(self, task_id: str, worker_id: str, *, lease_s: float = 300.0) -> None:
        now = time.time()
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE task_queue SET lease_until = ?, updated_at = ?
                WHERE id = ? AND status = 'running' AND lease_owner = ? AND lease_until > ?
                """,
                (now + max(1.0, float(lease_s)), now, task_id, worker_id, now),
            )
            if cursor.rowcount != 1:
                raise QueueOwnershipError(f"Worker 无权续租任务：{task_id}")

    @contextmanager
    def keep_lease(self, task_id: str, worker_id: str, *, lease_s: float = 300.0):
        stopped = Event()
        errors: list[Exception] = []
        interval = min(30.0, max(1.0, float(lease_s)) / 3.0)

        def check_lease() -> None:
            if errors:
                raise QueueOwnershipError(f"任务续租失败：{task_id}（{errors[0]}）") from errors[0]

        def heartbeat() -> None:
            while not stopped.wait(interval):
                try:
                    self.renew(task_id, worker_id, lease_s=lease_s)
                except (QueueError, sqlite3.Error) as exc:
                    errors.append(exc)
                    return

        self.renew(task_id, worker_id, lease_s=lease_s)
        thread = Thread(target=heartbeat, name="cardio-queue-lease", daemon=True)
        thread.start()
        try:
            yield check_lease
        finally:
            stopped.set()
            thread.join()

    def ack(
        self,
        task_id: str,
        worker_id: str,
        *,
        result: Mapping[str, Any] | None = None,
    ) -> None:
        now = time.time()
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE task_queue
                SET status = 'completed', lease_owner = NULL, lease_until = NULL,
                    updated_at = ?, result_json = ?, last_error = NULL
                WHERE id = ? AND status = 'running' AND lease_owner = ? AND lease_until > ?
                """,
                (
                    now,
                    json.dumps(dict(result or {}), ensure_ascii=False, default=str),
                    task_id,
                    worker_id,
                    now,
                ),
            )
            if cursor.rowcount != 1:
                raise QueueOwnershipError(f"Worker 无权确认任务：{task_id}")

    def fail(
        self,
        task_id: str,
        worker_id: str,
        error: str,
        *,
        retry_delay_s: float = 5.0,
        max_attempts: int | None = None,
    ) -> str:
        now = time.time()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT attempts, max_attempts FROM task_queue WHERE id = ? AND lease_owner = ? "
                "AND status = 'running' AND lease_until > ?",
                (task_id, worker_id, now),
            ).fetchone()
            if row is None:
                raise QueueOwnershipError(f"Worker 无权失败标记任务：{task_id}")
            attempts = int(row["attempts"])
            limit = int(row["max_attempts"]) if max_attempts is None else max(1, int(max_attempts))
            status = "pending" if attempts < limit else "failed"
            available_at = now + max(0.0, float(retry_delay_s)) if status == "pending" else now
            connection.execute(
                """
                UPDATE task_queue
                SET status = ?, available_at = ?, lease_owner = NULL, lease_until = NULL,
                    updated_at = ?, last_error = ?, max_attempts = ?
                WHERE id = ?
                """,
                (status, available_at, now, str(error)[:2000], limit, task_id),
            )
        return status

    def get(self, task_id: str) -> QueueTask | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM task_queue WHERE id = ?", (task_id,)
            ).fetchone()
        return self._task_from_row(row) if row is not None else None

    def stats(self) -> dict[str, int]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT status, COUNT(*) AS count FROM task_queue GROUP BY status"
            ).fetchall()
        return {str(row["status"]): int(row["count"]) for row in rows}

    def _task_from_row(self, row: sqlite3.Row | None) -> QueueTask | None:
        if row is None:
            return None
        return QueueTask(
            id=str(row["id"]),
            kind=str(row["kind"]),
            payload=dict(json.loads(row["payload_json"])),
            status=str(row["status"]),
            attempts=int(row["attempts"]),
            priority=int(row["priority"]),
            lease_owner=row["lease_owner"],
            lease_until=row["lease_until"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            result=dict(json.loads(row["result_json"])) if row["result_json"] else None,
            last_error=row["last_error"],
            max_attempts=int(row["max_attempts"]),
        )


class QueueWorker:
    """Claim one task, execute it, and commit success or retry state."""

    def __init__(
        self,
        queue: DistributedTaskQueue,
        *,
        worker_id: str | None = None,
        lease_s: float = 300.0,
        max_attempts: int = 3,
    ):
        self.queue = queue
        self.worker_id = worker_id or uuid4().hex
        self.lease_s = lease_s
        self.max_attempts = max_attempts

    def run_once(self, handler: Callable[[QueueTask], Mapping[str, Any] | None]) -> bool:
        task = self.queue.claim(self.worker_id, lease_s=self.lease_s, max_attempts=self.max_attempts)
        if task is None:
            return False
        try:
            with self.queue.keep_lease(task.id, self.worker_id, lease_s=self.lease_s) as check_lease:
                result = handler(task)
                check_lease()
                self.queue.ack(task.id, self.worker_id, result=result)
        except QueueOwnershipError as exc:
            LOGGER.warning("队列任务已失去租约（%s）：%s", task.id, exc)
        except Exception as exc:  # noqa: BLE001 - worker boundary records task failures
            try:
                status = self.queue.fail(task.id, self.worker_id, str(exc))
            except QueueOwnershipError:
                LOGGER.warning("队列任务失败且租约已失效（%s）：%s", task.id, exc)
                return True
            LOGGER.warning("队列任务失败（%s，状态=%s）：%s", task.id, status, exc)
        return True


_SHARED_QUEUE: DistributedTaskQueue | None = None
_SHARED_QUEUE_LOCK = RLock()


def get_shared_task_queue() -> DistributedTaskQueue:
    global _SHARED_QUEUE
    with _SHARED_QUEUE_LOCK:
        if _SHARED_QUEUE is None:
            _SHARED_QUEUE = DistributedTaskQueue()
        return _SHARED_QUEUE


__all__ = [
    "DistributedTaskQueue",
    "QueueError",
    "QueueOwnershipError",
    "QueueTask",
    "QueueWorker",
    "get_shared_task_queue",
]
