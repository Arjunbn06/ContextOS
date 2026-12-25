"""Scoped persistent memory with explicit writes and version history."""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import os
import sqlite3
import uuid


def timestamp(value: datetime | None = None) -> str:
    value = value or datetime.now(timezone.utc)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class Memory:
    memory_id: str
    owner: str
    key: str
    content: str
    kind: str
    importance: float
    source: str
    valid_from: str
    valid_until: str | None = None


class MemoryStore:
    """One database, many isolated owners. The caller authenticates the owner.

    Writes are deliberate application/user actions, never model tool calls.
    A changed key closes the previous version and inserts a replacement atomically.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        # Restrict newly created database files on POSIX; leave existing file modes alone.
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY, owner TEXT NOT NULL, key TEXT NOT NULL,
                content TEXT NOT NULL, kind TEXT NOT NULL, importance REAL NOT NULL,
                source TEXT NOT NULL, valid_from TEXT NOT NULL, valid_until TEXT,
                CHECK(importance >= 0 AND importance <= 1),
                CHECK(valid_until IS NULL OR valid_until > valid_from)
            )""")
            db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS one_current_memory
                ON memories(owner, key) WHERE valid_until IS NULL""")
            db.execute("CREATE INDEX IF NOT EXISTS owner_time ON memories(owner, valid_from, valid_until)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete=ON")
        return db

    @staticmethod
    def _validate_owner(owner: str) -> None:
        if not isinstance(owner, str) or not owner.strip() or len(owner) > 200:
            raise ValueError("invalid owner")

    def remember(self, owner: str, key: str, content: str, *, kind: str = "fact",
                 importance: float = 0.5, source: str = "explicit-user-entry",
                 at: datetime | None = None) -> Memory:
        self._validate_owner(owner)
        key = key.strip().casefold()
        content = content.strip()
        if not key or len(key) > 150 or not content or len(content.encode("utf-8")) > 2000:
            raise ValueError("invalid memory key or content")
        if kind not in {"fact", "preference", "goal", "event", "procedure"} or not 0 <= importance <= 1:
            raise ValueError("invalid kind or importance")
        if not source.strip() or len(source) > 200:
            raise ValueError("invalid source")
        now = timestamp(at)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT * FROM memories WHERE owner=? AND key=? AND valid_until IS NULL",
                                 (owner, key)).fetchone()
            if current:
                if now < current["valid_from"]:
                    raise ValueError("backdated updates are not supported")
                if (current["content"], current["kind"], current["importance"], current["source"]) == (content, kind, importance, source):
                    return Memory(**dict(current))
                if now == current["valid_from"]:
                    raise ValueError("update time must advance")
                db.execute("UPDATE memories SET valid_until=? WHERE memory_id=? AND owner=?",
                           (now, current["memory_id"], owner))
            memory = Memory(str(uuid.uuid4()), owner, key, content, kind, importance, source, now)
            db.execute("INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (memory.memory_id, owner, key, content, kind, importance, source, now, None))
            return memory

    def memories(self, owner: str, *, as_of: datetime | None = None) -> list[Memory]:
        self._validate_owner(owner)
        moment = timestamp(as_of)
        with closing(self._connect()) as db:
            rows = db.execute("""SELECT * FROM memories WHERE owner=? AND valid_from<=?
                AND (valid_until IS NULL OR valid_until>?) ORDER BY valid_from DESC, memory_id""",
                              (owner, moment, moment)).fetchall()
        return [Memory(**dict(row)) for row in rows]

    def history(self, owner: str, key: str) -> list[Memory]:
        self._validate_owner(owner)
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM memories WHERE owner=? AND key=? ORDER BY valid_from",
                              (owner, key.strip().casefold())).fetchall()
        return [Memory(**dict(row)) for row in rows]

    def forget(self, owner: str, key: str) -> int:
        """Explicit deletion of all versions of one key, scoped by owner."""
        self._validate_owner(owner)
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM memories WHERE owner=? AND key=?",
                              (owner, key.strip().casefold())).rowcount
