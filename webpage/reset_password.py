import re
import sqlite3
import sys
from getpass import getpass
from pathlib import Path

from werkzeug.security import generate_password_hash


DATABASE_PATH = Path(__file__).resolve().parents[1] / "instance" / "users.sqlite3"


def update_password(username, new_password, database_path=DATABASE_PATH):
    normalized_username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", normalized_username):
        raise ValueError("Username must be 3–32 letters, numbers, dots, underscores or hyphens.")
    if len(new_password) < 10 or len(new_password) > 128:
        raise ValueError("Password must be between 10 and 128 characters.")

    connection = sqlite3.connect(database_path)
    try:
        with connection:
            cursor = connection.execute(
                "UPDATE users SET password_hash = ? WHERE username = ?",
                (generate_password_hash(new_password), normalized_username),
            )
            if cursor.rowcount != 1:
                raise LookupError("No account found for that username.")
    finally:
        connection.close()


def main():
    if not DATABASE_PATH.is_file():
        print(f"Account database not found: {DATABASE_PATH}", file=sys.stderr)
        return 1

    username = input("Account username: ")
    new_password = getpass("New password (input hidden): ")
    confirmation = getpass("Confirm new password: ")
    if new_password != confirmation:
        print("Passwords do not match.", file=sys.stderr)
        return 1

    try:
        update_password(username, new_password)
    except (LookupError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1

    print("Password updated. You can now sign in with the new password.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
