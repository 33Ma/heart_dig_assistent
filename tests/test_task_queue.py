from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import sqlite3
import time
import unittest
from unittest.mock import patch

from ai.task_queue import (
    DistributedTaskQueue,
    QueueOwnershipError,
    QueueWorker,
)


class DistributedTaskQueueTest(unittest.TestCase):
    def test_claim_ack_and_ownership(self):
        with TemporaryDirectory() as directory:
            queue = DistributedTaskQueue(Path(directory) / "tasks.sqlite3")
            task_id = queue.enqueue("demo", {"value": 1})
            task = queue.claim("worker-a")
            self.assertEqual(task.id, task_id)
            with self.assertRaises(QueueOwnershipError):
                queue.ack(task_id, "worker-b")
            queue.ack(task_id, "worker-a", result={"ok": True})
            completed = queue.get(task_id)

        self.assertEqual(completed.status, "completed")
        self.assertEqual(completed.result, {"ok": True})

    def test_fail_retries_then_marks_failed(self):
        with TemporaryDirectory() as directory:
            queue = DistributedTaskQueue(Path(directory) / "tasks.sqlite3")
            task_id = queue.enqueue("demo", {})
            first = queue.claim("worker-a")
            self.assertEqual(queue.fail(task_id, "worker-a", "temporary", retry_delay_s=0, max_attempts=2), "pending")
            second = queue.claim("worker-b")
            self.assertEqual(second.attempts, 2)
            self.assertEqual(queue.fail(task_id, "worker-b", "permanent", max_attempts=2), "failed")
            self.assertEqual(queue.get(task_id).status, "failed")

    def test_expired_lease_can_be_reclaimed(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.sqlite3"
            queue = DistributedTaskQueue(path)
            task_id = queue.enqueue("demo", {})
            queue.claim("worker-a", lease_s=30)
            connection = sqlite3.connect(path)
            try:
                connection.execute(
                    "UPDATE task_queue SET lease_until = ? WHERE id = ?",
                    (time.time() - 1, task_id),
                )
                connection.commit()
            finally:
                connection.close()
            reclaimed = queue.claim("worker-b", lease_s=30)

        self.assertEqual(reclaimed.lease_owner, "worker-b")
        self.assertEqual(reclaimed.attempts, 2)

    def test_expired_attempts_obey_persisted_limit_after_restart(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.sqlite3"
            queue = DistributedTaskQueue(path)
            with patch("ai.task_queue.time.time", return_value=100):
                task_id = queue.enqueue("demo", {}, max_attempts=2)
                queue.claim("worker-a", lease_s=1)
            queue = DistributedTaskQueue(path)
            with patch("ai.task_queue.time.time", return_value=102):
                task = queue.claim("worker-b", lease_s=1, max_attempts=99)
                self.assertEqual(task.attempts, 2)
                self.assertEqual(task.max_attempts, 2)
                next_id = queue.enqueue("demo", {})
            with patch("ai.task_queue.time.time", return_value=104):
                next_task = queue.claim("worker-c")
            self.assertEqual(next_task.id, next_id)
            exhausted = queue.get(task_id)
            self.assertEqual(exhausted.status, "failed")
            self.assertEqual(exhausted.attempts, 2)
            self.assertIn("租约过期", exhausted.last_error)

    def test_renewal_prevents_reclaim_and_expired_owner_cannot_write(self):
        with TemporaryDirectory() as directory:
            queue = DistributedTaskQueue(Path(directory) / "tasks.sqlite3")
            with patch("ai.task_queue.time.time", return_value=100):
                task_id = queue.enqueue("demo", {})
                queue.claim("worker-a", lease_s=1)
            with patch("ai.task_queue.time.time", return_value=100.5):
                queue.renew(task_id, "worker-a", lease_s=2)
            with patch("ai.task_queue.time.time", return_value=101.2):
                self.assertIsNone(queue.claim("worker-b"))
            with patch("ai.task_queue.time.time", return_value=103):
                for action in (
                    lambda: queue.renew(task_id, "worker-a"),
                    lambda: queue.ack(task_id, "worker-a"),
                    lambda: queue.fail(task_id, "worker-a", "late failure"),
                ):
                    with self.assertRaises(QueueOwnershipError):
                        action()
                queue.claim("worker-b")
                with self.assertRaises(QueueOwnershipError):
                    queue.ack(task_id, "worker-a")
            self.assertEqual(queue.get(task_id).lease_owner, "worker-b")

    def test_worker_renews_while_handler_exceeds_initial_lease(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.sqlite3"
            queue = DistributedTaskQueue(path)
            contender = DistributedTaskQueue(path)
            task_id = queue.enqueue("demo", {})

            def long_handler(task):
                Event().wait(1.2)
                self.assertIsNone(contender.claim("worker-b"))
                self.assertGreater(queue.get(task.id).lease_until, task.lease_until)
                return {"ok": True}

            QueueWorker(queue, worker_id="worker-a", lease_s=1).run_once(long_handler)
            self.assertEqual(queue.get(task_id).status, "completed")
            self.assertEqual(queue.get(task_id).attempts, 1)

    def test_legacy_database_is_migrated_without_losing_tasks(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.sqlite3"
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("""
                    CREATE TABLE task_queue (
                        id TEXT PRIMARY KEY, kind TEXT, payload_json TEXT, status TEXT,
                        attempts INTEGER, priority INTEGER, available_at REAL,
                        lease_owner TEXT, lease_until REAL, created_at REAL,
                        updated_at REAL, result_json TEXT, last_error TEXT
                    )
                """)
                connection.execute(
                    "INSERT INTO task_queue VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    ("legacy", "demo", '{"value":1}', "pending", 0, 0, 0, None, None, 0, 0, None, None),
                )
            queue = DistributedTaskQueue(path)
            task = queue.claim("worker-a")
            self.assertEqual(task.id, "legacy")
            self.assertEqual(task.payload, {"value": 1})
            self.assertEqual(task.max_attempts, 3)

    def test_worker_records_handler_failure(self):
        with TemporaryDirectory() as directory:
            queue = DistributedTaskQueue(Path(directory) / "tasks.sqlite3")
            task_id = queue.enqueue("demo", {})
            worker = QueueWorker(queue, worker_id="worker", max_attempts=1)
            self.assertTrue(worker.run_once(lambda _task: (_ for _ in ()).throw(ValueError("bad"))))
            task = queue.get(task_id)

        self.assertEqual(task.status, "failed")
        self.assertIn("bad", task.last_error)


if __name__ == "__main__":
    unittest.main()
