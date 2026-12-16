"""SQLite-backed memory lifecycle and deterministic semantic retrieval.

The store separates short-term conversations, checkpoints, semantic facts and episodic
records. Semantic vectors use a dependency-free hashed bag-of-words representation;
it is replaceable with local Ollama embeddings without changing the memory interface.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Iterable


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """Represent a memory record returned by storage or retrieval."""

    memory_id: int
    session_id: str
    kind: str
    content: str
    metadata: dict[str, object]


class MemoryStore:
    """Manage short-term, checkpoint, semantic and episodic memory in SQLite."""

    def __init__(self, database_path: str | Path = ".data/memory.sqlite3") -> None:
        """Initialize SQLite memory storage and create tables.

        Args:
            database_path: SQLite database location.
        """
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with safe row-oriented results."""
        connection = sqlite3.connect(self.database_path, factory=_ClosingConnection)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        """Create isolated memory tables if they do not exist."""
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    checkpoint_name TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS semantic_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS episodic_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    task TEXT NOT NULL,
                    result TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _now() -> str:
        """Return an ISO UTC timestamp."""
        return datetime.now(timezone.utc).isoformat()

    def add_message(self, session_id: str, role: str, content: str) -> int:
        """Append a short-term conversational message and persist it."""
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Invalid conversation role")
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO conversations(session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, self._now()),
            )
            return int(cursor.lastrowid)

    def messages(self, session_id: str, limit: int = 20) -> list[dict[str, str]]:
        """Retrieve the latest messages for one isolated session."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT role, content FROM conversations WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def save_checkpoint(self, session_id: str, checkpoint_name: str, state: dict[str, object]) -> int:
        """Persist a workflow checkpoint as JSON."""
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO checkpoints(session_id, checkpoint_name, state_json, created_at) VALUES (?, ?, ?, ?)",
                (session_id, checkpoint_name, json.dumps(state, default=str), self._now()),
            )
            return int(cursor.lastrowid)

    def load_checkpoint(self, session_id: str, checkpoint_name: str) -> dict[str, object] | None:
        """Load the latest checkpoint for a session and checkpoint name."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT state_json FROM checkpoints WHERE session_id=? AND checkpoint_name=? ORDER BY id DESC LIMIT 1",
                (session_id, checkpoint_name),
            ).fetchone()
        return json.loads(row["state_json"]) if row else None

    @staticmethod
    def _vector(text: str, dimensions: int = 128) -> list[float]:
        """Create a deterministic hashed bag-of-words vector for local semantic retrieval."""
        vector = [0.0] * dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    @staticmethod
    def _cosine(left: Iterable[float], right: Iterable[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        left_values = list(left)
        right_values = list(right)
        if len(left_values) != len(right_values):
            return 0.0
        return sum(a * b for a, b in zip(left_values, right_values))

    def add_semantic(self, session_id: str, content: str, metadata: dict[str, object] | None = None) -> int:
        """Store a semantic memory entry with its deterministic local vector."""
        if not content.strip():
            raise ValueError("Semantic memory content cannot be empty")
        vector = self._vector(content)
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO semantic_memory(session_id, content, vector_json, metadata_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, content, json.dumps(vector), json.dumps(metadata or {}), self._now()),
            )
            return int(cursor.lastrowid)

    def search_semantic(self, session_id: str, query: str, limit: int = 5) -> list[dict[str, object]]:
        """Retrieve the most similar semantic memories for one session."""
        query_vector = self._vector(query)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, content, vector_json, metadata_json FROM semantic_memory WHERE session_id=?",
                (session_id,),
            ).fetchall()
        ranked: list[tuple[float, sqlite3.Row]] = []
        for row in rows:
            score = self._cosine(query_vector, json.loads(row["vector_json"]))
            ranked.append((score, row))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "memory_id": row["id"],
                "content": row["content"],
                "metadata": json.loads(row["metadata_json"]),
                "score": score,
            }
            for score, row in ranked[:limit]
            if score > 0
        ]

    def add_episode(self, session_id: str, task: str, result: str, outcome: str,
                    metadata: dict[str, object] | None = None) -> int:
        """Store one completed task episode and its outcome."""
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO episodic_memory(session_id, task, result, outcome, metadata_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, task, result, outcome, json.dumps(metadata or {}), self._now()),
            )
            return int(cursor.lastrowid)

    def episodes(self, session_id: str, limit: int = 10) -> list[dict[str, object]]:
        """Retrieve the latest episodes for one session."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, task, result, outcome, metadata_json, created_at FROM episodic_memory WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [
            {
                "episode_id": row["id"],
                "task": row["task"],
                "result": row["result"],
                "outcome": row["outcome"],
                "metadata": json.loads(row["metadata_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def delete_session(self, session_id: str) -> None:
        """Delete all memory categories for one session."""
        with self._connect() as connection:
            for table in ("conversations", "checkpoints", "semantic_memory", "episodic_memory"):
                connection.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))


class _ClosingConnection(sqlite3.Connection):
    """Close SQLite connections automatically after context-managed operations."""

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        """Commit or roll back, then close the underlying connection."""
        try:
            super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()
        return False
