"""User-managed conversations and independent notes in the XDG state directory."""

import os
import sqlite3
from contextlib import closing, contextmanager

from .config import xdg_paths
from .protocol import AgentError, NotFound

_HISTORY = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL DEFAULT 'Untitled'
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS conversation_turns ON turns(conversation_id, id);
"""
_NEEDS_TITLE = """
name = 'Untitled' AND NOT EXISTS (
    SELECT 1 FROM turns WHERE conversation_id = conversations.id
)
"""
_MEMORY = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL
);
"""


@contextmanager
def _database(filename: str, schema: str):
    directory = xdg_paths().state_dir
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / filename
    # SQLite normally creates files with permissions derived from the user's umask.
    os.close(os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600))
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript(schema)
        with db:
            yield db


def create_conversation() -> int:
    with _database("history.sqlite3", _HISTORY) as db:
        return db.execute("INSERT INTO conversations DEFAULT VALUES").lastrowid


def conversations() -> list[tuple[int, str]]:
    with _database("history.sqlite3", _HISTORY) as db:
        return db.execute(
            "SELECT id, name FROM conversations ORDER BY id DESC"
        ).fetchall()


@contextmanager
def conversation(conversation_id: int, *, newest_first: bool = False):
    with _database("history.sqlite3", _HISTORY) as db:
        row = db.execute(
            "SELECT name FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        if row is None:
            raise NotFound(f"Unknown conversation {conversation_id}")
        order = "DESC" if newest_first else "ASC"
        turns = db.execute(
            f"SELECT prompt, response FROM turns WHERE conversation_id = ? ORDER BY id {order}",
            (conversation_id,),
        )
        yield row[0], turns


def rename_conversation(conversation_id: int, name: str) -> None:
    if not name.strip():
        raise ValueError("Conversation name must not be empty")
    with _database("history.sqlite3", _HISTORY) as db:
        if not db.execute(
            "UPDATE conversations SET name = ? WHERE id = ?", (name, conversation_id)
        ).rowcount:
            raise NotFound(f"Unknown conversation {conversation_id}")


def delete_conversation(conversation_id: int) -> None:
    with _database("history.sqlite3", _HISTORY) as db:
        if not db.execute(
            "DELETE FROM conversations WHERE id = ?", (conversation_id,)
        ).rowcount:
            raise NotFound(f"Unknown conversation {conversation_id}")


def needs_title(conversation_id: int) -> bool:
    with _database("history.sqlite3", _HISTORY) as db:
        return (
            db.execute(
                f"SELECT 1 FROM conversations WHERE id = ? AND {_NEEDS_TITLE}",
                (conversation_id,),
            ).fetchone()
            is not None
        )


def save_turn(
    conversation_id: int, prompt: str, response: str, *, title: str | None = None
) -> None:
    # The foreign key and non-reused conversation IDs protect against deletion during inference.
    with _database("history.sqlite3", _HISTORY) as db:
        # A manual rename during generation takes precedence. Commit both writes together.
        if title:
            db.execute(
                f"UPDATE conversations SET name = ? WHERE id = ? AND {_NEEDS_TITLE}",
                (title, conversation_id),
            )
        db.execute(
            "INSERT INTO turns(conversation_id, prompt, response) VALUES (?, ?, ?)",
            (conversation_id, prompt, response),
        )


def memories() -> list[tuple[int, str]]:
    if not (xdg_paths().state_dir / "memory.sqlite3").exists():
        return []
    with _database("memory.sqlite3", _MEMORY) as db:
        return _memory_rows(db)


def _memory_rows(db) -> list[tuple[int, str]]:
    return db.execute("SELECT id, content FROM memories ORDER BY id DESC").fetchall()


def add_memory(content: str) -> int:
    if not content.strip():
        raise ValueError("Memory must not be empty")
    with _database("memory.sqlite3", _MEMORY) as db:
        return _write_memory(db, "add", None, content)


def edit_memory(memory_id: int, content: str) -> None:
    if not content.strip():
        raise ValueError("Memory must not be empty")
    with _database("memory.sqlite3", _MEMORY) as db:
        _write_memory(db, "update", memory_id, content)


def delete_memory(memory_id: int) -> None:
    with _database("memory.sqlite3", _MEMORY) as db:
        _write_memory(db, "delete", memory_id, None)


def _write_memory(db, operation: str, memory_id: int | None, content: str | None) -> int:
    if operation == "add":
        return db.execute(
            "INSERT INTO memories(content) VALUES (?)", (content,)
        ).lastrowid
    if operation == "update":
        cursor = db.execute(
            "UPDATE memories SET content = ? WHERE id = ?", (content, memory_id)
        )
    elif operation == "delete":
        cursor = db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    else:
        raise ValueError("Unknown memory operation")
    if not cursor.rowcount:
        raise NotFound(f"Unknown memory {memory_id}")
    return memory_id


def commit_memory_change(expected, change, authorize) -> int:
    with _database("memory.sqlite3", _MEMORY) as db:
        db.execute("BEGIN IMMEDIATE")
        if _memory_rows(db) != expected:
            raise AgentError(
                "revision_conflict", "Shared memory changed. Request a new proposal."
            )
        memory_id = _write_memory(
            db, change["operation"], change["memory_id"], change["after"]
        )
        # A concurrent rejection can still roll back the write if it claims the proposal first.
        authorize()
        return memory_id
