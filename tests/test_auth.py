"""Local account persistence, validation, and password verification."""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from core.auth import DEMO_ACCOUNT, DEMO_PASSWORD, authenticate, register_account


class LocalAuthTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "accounts.sqlite3"

    def test_registered_account_survives_new_connection(self):
        self.assertEqual(register_account(" Doctor.01 ", "Cardio2026!", db_path=self.path), "Doctor.01")
        self.assertTrue(authenticate(" doctor.01 ", "Cardio2026!", db_path=self.path))
        self.assertFalse(authenticate("Doctor.01", "wrong-password", db_path=self.path))
        self.assertFalse(authenticate("unknown", "Cardio2026!", db_path=self.path))

    def test_passwords_have_independent_salts_and_are_not_stored_as_text(self):
        password = "Cardio2026!"
        register_account("doctor01", password, db_path=self.path)
        register_account("doctor02", password, db_path=self.path)
        with closing(sqlite3.connect(self.path)) as connection:
            records = connection.execute("SELECT salt, password_hash, iterations FROM accounts").fetchall()
        self.assertEqual(len(records), 2)
        self.assertNotEqual(records[0][0], records[1][0])
        self.assertNotEqual(records[0][1], records[1][1])
        self.assertNotIn(password.encode(), self.path.read_bytes())
        self.assertTrue(all(len(salt) == 16 and len(digest) == 32 and rounds >= 600_000
                            for salt, digest, rounds in records))

    def test_duplicate_does_not_overwrite_original_password(self):
        register_account("Doctor01", "Original123", db_path=self.path)
        with self.assertRaisesRegex(ValueError, "已存在"):
            register_account(" doctor01 ", "Replacement123", db_path=self.path)
        self.assertTrue(authenticate("Doctor01", "Original123", db_path=self.path))
        self.assertFalse(authenticate("Doctor01", "Replacement123", db_path=self.path))

    def test_demo_account_is_reserved_and_still_works_without_database(self):
        with self.assertRaisesRegex(ValueError, "已存在"):
            register_account("ADMIN", "Replacement123", db_path=self.path)
        self.assertTrue(authenticate(DEMO_ACCOUNT, DEMO_PASSWORD, db_path=self.path))
        self.assertFalse(authenticate(DEMO_ACCOUNT, "wrong", db_path=self.path))
        self.assertFalse(self.path.exists())

    def test_invalid_names_and_passwords_do_not_create_database(self):
        invalid_pairs = [
            ("", "Valid123"), ("ab", "Valid123"), ("a" * 65, "Valid123"),
            (".doctor", "Valid123"), ("doctor name", "Valid123"),
            ("name';DROP TABLE accounts;--", "Valid123"),
            ("doctor01", "short1"), ("doctor01", "lettersOnly"),
            ("doctor01", "12345678"), ("doctor01", "a1" * 65),
        ]
        for account, password in invalid_pairs:
            with self.subTest(account=account, password_length=len(password)):
                with self.assertRaises(ValueError):
                    register_account(account, password, db_path=self.path)
        self.assertFalse(self.path.exists())

    def test_password_whitespace_is_significant(self):
        register_account("doctor01", " Cardio123 ", db_path=self.path)
        self.assertTrue(authenticate("doctor01", " Cardio123 ", db_path=self.path))
        self.assertFalse(authenticate("doctor01", "Cardio123", db_path=self.path))

    def test_unknown_login_does_not_create_database(self):
        self.assertFalse(authenticate("doctor01", "Cardio123", db_path=self.path))
        self.assertFalse(self.path.exists())

    def test_storage_failure_is_reported(self):
        self.path.write_bytes(b"not a sqlite database")
        with self.assertRaises(sqlite3.DatabaseError):
            register_account("doctor01", "Cardio123", db_path=self.path)
        with self.assertRaises(sqlite3.DatabaseError):
            authenticate("doctor01", "Cardio123", db_path=self.path)


if __name__ == "__main__":
    unittest.main()
