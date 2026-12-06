"""Conversation storage (SQLite, stdlib). Holds messages, documents and rolling summaries.

SQLite is enough for a prototype: zero setup, one file, safe for concurrent
readers; writes are serialised with a process lock.
"""
from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from backend.utils.token_counter import count_tokens

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, title TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT, role TEXT, content TEXT,
  tokens INTEGER, model TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT, filename TEXT, markdown TEXT,
  tokens INTEGER, created_at TEXT);
CREATE TABLE IF NOT EXISTS summaries (
  conversation_id TEXT PRIMARY KEY, upto_message_id INTEGER, text TEXT, tokens INTEGER, method TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, id);
CREATE INDEX IF NOT EXISTS idx_doc_conv ON documents(conversation_id, id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ConversationStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---- conversations ----
    def create_conversation(self, title: str | None = None) -> str:
        cid = uuid.uuid4().hex[:16]
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO conversations VALUES (?,?,?)", (cid, title or "", _now()))
        return cid

    def ensure_conversation(self, cid: str | None) -> str:
        if cid:
            with self._conn() as c:
                if c.execute("SELECT 1 FROM conversations WHERE id=?", (cid,)).fetchone():
                    return cid
            with self._lock, self._conn() as c:
                c.execute("INSERT OR IGNORE INTO conversations VALUES (?,?,?)", (cid, "", _now()))
            return cid
        return self.create_conversation()

    def list_conversations(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("""SELECT c.id, c.title, c.created_at, COUNT(m.id) AS messages
                                FROM conversations c LEFT JOIN messages m ON m.conversation_id=c.id
                                GROUP BY c.id ORDER BY c.created_at DESC""").fetchall()
        return [dict(r) for r in rows]

    # ---- messages ----
    def add_message(self, cid: str, role: str, content: str, model: str | None = None) -> int:
        tokens = count_tokens(content).tokens
        with self._lock, self._conn() as c:
            cur = c.execute("INSERT INTO messages (conversation_id, role, content, tokens, model, created_at) VALUES (?,?,?,?,?,?)",
                            (cid, role, content, tokens, model, _now()))
            return int(cur.lastrowid)

    def messages(self, cid: str) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (cid,))]

    # ---- documents ----
    def add_document(self, cid: str, filename: str, markdown: str) -> int:
        tokens = count_tokens(markdown).tokens
        with self._lock, self._conn() as c:
            cur = c.execute("INSERT INTO documents (conversation_id, filename, markdown, tokens, created_at) VALUES (?,?,?,?,?)",
                            (cid, filename, markdown, tokens, _now()))
            return int(cur.lastrowid)

    def documents(self, cid: str) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM documents WHERE conversation_id=? ORDER BY id", (cid,))]

    # ---- summaries ----
    def get_summary(self, cid: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM summaries WHERE conversation_id=?", (cid,)).fetchone()
        return dict(row) if row else None

    def save_summary(self, cid: str, upto_message_id: int, text: str, method: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?,?,?,?)",
                      (cid, upto_message_id, text, count_tokens(text).tokens, method, _now()))

    def delete_conversation(self, cid: str) -> None:
        with self._lock, self._conn() as c:
            for table in ("messages", "documents", "summaries"):
                c.execute(f"DELETE FROM {table} WHERE conversation_id=?", (cid,))
            c.execute("DELETE FROM conversations WHERE id=?", (cid,))
