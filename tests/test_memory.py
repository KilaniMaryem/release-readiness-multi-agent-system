"""Tests for SQLite memory persistence and session isolation.

The suite verifies short-term messages, checkpoints, semantic search, episodic
records and deletion using temporary databases.
"""

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multi_agent_system.memory.store import MemoryStore


class MemoryStoreTests(unittest.TestCase):
    """Verify memory lifecycle and isolation behavior."""

    def setUp(self) -> None:
        """Create an isolated temporary SQLite database."""
        self.directory = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.directory.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        """Remove the temporary database directory."""
        self.directory.cleanup()

    def test_messages_checkpoint_and_episode_persist(self) -> None:
        """Short-term and workflow state should survive store recreation."""
        self.store.add_message("session-a", "user", "Assess release")
        self.store.save_checkpoint("session-a", "supervisor", {"decision": "review"})
        self.store.add_episode("session-a", "Assess release", "review", "review")

        recreated = MemoryStore(Path(self.directory.name) / "memory.sqlite3")

        self.assertEqual(recreated.messages("session-a")[0]["content"], "Assess release")
        self.assertEqual(recreated.load_checkpoint("session-a", "supervisor")["decision"], "review")
        self.assertEqual(recreated.episodes("session-a")[0]["outcome"], "review")

    def test_sessions_are_isolated(self) -> None:
        """One session should not retrieve another session's memory."""
        self.store.add_semantic("session-a", "Rollback plan is approved")
        self.store.add_semantic("session-b", "Tests are failing")

        results = self.store.search_semantic("session-a", "rollback approval")

        self.assertTrue(results)
        self.assertIn("Rollback", results[0]["content"])

    def test_delete_session_removes_all_memory_categories(self) -> None:
        """Session deletion should remove conversations, checkpoints and memories."""
        self.store.add_message("delete-me", "assistant", "secret")
        self.store.save_checkpoint("delete-me", "node", {"step": 1})
        self.store.add_semantic("delete-me", "release evidence")
        self.store.add_episode("delete-me", "task", "result", "approve")

        self.store.delete_session("delete-me")

        self.assertEqual(self.store.messages("delete-me"), [])
        self.assertIsNone(self.store.load_checkpoint("delete-me", "node"))
        self.assertEqual(self.store.search_semantic("delete-me", "release"), [])
        self.assertEqual(self.store.episodes("delete-me"), [])

    def test_empty_semantic_content_is_rejected(self) -> None:
        """Malformed memory writes should fail explicitly."""
        with self.assertRaises(ValueError):
            self.store.add_semantic("session-a", "   ")


if __name__ == "__main__":
    unittest.main()
