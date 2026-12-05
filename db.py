"""SQLite connection helper shared by the web app and the agent."""

import sqlite3
from pathlib import Path

SQLITE_TIMEOUT_SECONDS = 20


def connect(path: Path | str, *, check_same_thread: bool = True) -> sqlite3.Connection:
    """Open a SQLite connection that waits for locks instead of failing.

    WAL mode lets readers run while one writer commits. busy_timeout makes a
    second writer wait for the lock rather than raising "database is locked".
    journal_mode=WAL is stored in the database file, so it persists across restarts.
    """
    connection = sqlite3.connect(
        str(path),
        timeout=SQLITE_TIMEOUT_SECONDS,
        check_same_thread=check_same_thread,
    )
    # busy_timeout must be set before the first statement that might need a lock.
    connection.execute(f"PRAGMA busy_timeout = {SQLITE_TIMEOUT_SECONDS * 1000}")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    connection.execute("PRAGMA foreign_keys = ON")
    return connection
