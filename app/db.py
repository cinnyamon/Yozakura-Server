"""SQLite persistence for chats and messages.

Database file lives next to settings.json: backend/chats.db

Schema:
  chats     — one row per conversation (id, character, title, timestamps)
  messages  — the OpenAI-format transcript of each chat, in order.
              System prompts are NOT stored; they are derived from the
              character when a session is loaded.

All access goes through ChatDatabase, which serialises writes with a lock
and runs in WAL mode so reads never block the chat stream.
"""

import json
import sqlite3
import threading
from pathlib import Path

DB_FILE = Path(__file__).resolve().parent.parent / "chats.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id           TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    title        TEXT,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id      TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    seq          INTEGER NOT NULL,
    role         TEXT NOT NULL,
    content      TEXT,
    tool_calls   TEXT,              -- JSON array, assistant messages only
    tool_call_id TEXT               -- tool messages only
);

CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, seq);
"""


class ChatDatabase:
    def __init__(self, path=DB_FILE):
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # ------------------------------------------------------------------- chats

    def create_chat(self, chat_id, character_id, now):
        with self._lock:
            self._conn.execute(
                "INSERT INTO chats (id, character_id, title, created_at, updated_at) "
                "VALUES (?, ?, NULL, ?, ?)",
                (chat_id, character_id, now, now),
            )
            self._conn.commit()

    def update_chat(self, chat_id, title=None, updated_at=None, character_id=None):
        with self._lock:
            if title is not None:
                self._conn.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))
            if updated_at is not None:
                self._conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (updated_at, chat_id))
            if character_id is not None:
                self._conn.execute("UPDATE chats SET character_id = ? WHERE id = ?", (character_id, chat_id))
            self._conn.commit()

    def delete_chat(self, chat_id):
        with self._lock:
            # messages cascade via ON DELETE CASCADE (foreign_keys=ON)
            self._conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            self._conn.commit()

    def list_chats(self):
        """All chats, most recently updated first."""
        with self._lock:
            return self._conn.execute(
                "SELECT id, character_id, title, created_at, updated_at "
                "FROM chats ORDER BY updated_at DESC"
            ).fetchall()

    # --------------------------------------------------------------- messages

    def load_messages(self, chat_id):
        """Rebuild the transcript (system prompt excluded) as OpenAI-format dicts."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content, tool_calls, tool_call_id FROM messages "
                "WHERE chat_id = ? ORDER BY seq",
                (chat_id,),
            ).fetchall()

        out = []
        for r in rows:
            if r["role"] == "assistant":
                msg = {"role": "assistant", "content": r["content"]}
                if r["tool_calls"]:
                    msg["tool_calls"] = json.loads(r["tool_calls"])
                out.append(msg)
            elif r["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": r["tool_call_id"],
                            "content": r["content"]})
            else:  # user
                out.append({"role": r["role"], "content": r["content"]})
        return out

    def append_message(self, chat_id, message):
        """Persist one OpenAI-format message. System messages are ignored
        (they are reconstructed from the character on load)."""
        role = message.get("role")
        if role == "system":
            return
        with self._lock:
            seq = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()[0]
            self._conn.execute(
                "INSERT INTO messages (chat_id, seq, role, content, tool_calls, tool_call_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (chat_id, seq, role,
                 message.get("content"),
                 json.dumps(message["tool_calls"]) if message.get("tool_calls") else None,
                 message.get("tool_call_id")),
            )
            self._conn.commit()

    def clear_messages(self, chat_id):
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()