import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reset_password import update_password
from werkzeug.security import check_password_hash, generate_password_hash


class PasswordResetTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = os.path.join(self.temp_dir.name, "users.sqlite3")
        connection = sqlite3.connect(self.database_path)
        connection.execute(
            "CREATE TABLE users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            ("naven", generate_password_hash("previous-password")),
        )
        connection.commit()
        connection.close()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_password_reset_updates_only_the_selected_account(self):
        update_password(" Naven ", "new-private-password", self.database_path)

        connection = sqlite3.connect(self.database_path)
        password_hash = connection.execute(
            "SELECT password_hash FROM users WHERE username = ?", ("naven",)
        ).fetchone()[0]
        connection.close()

        self.assertTrue(check_password_hash(password_hash, "new-private-password"))
        self.assertFalse(check_password_hash(password_hash, "previous-password"))

    def test_password_reset_rejects_missing_account_and_invalid_password(self):
        with self.assertRaises(LookupError):
            update_password("missing", "new-private-password", self.database_path)
        with self.assertRaises(ValueError):
            update_password("naven", "short", self.database_path)


if __name__ == "__main__":
    unittest.main()
