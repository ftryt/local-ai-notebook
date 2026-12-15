"""Unit tests for NoteRepository using an isolated temporary SQLite database."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.repository import (
    NoteNotFoundError,
    NoteRepository,
    NoteValidationError,
)


class TestNoteRepository(unittest.TestCase):
    """Verify CRUD operations, timestamps, constraints, search, and AI cascade deletion."""

    def setUp(self) -> None:
        """Create a fresh temporary database before each test method."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_notes.db"
        self.repo = NoteRepository(self.db_path)
        self.repo.initialize()

    def tearDown(self) -> None:
        """Clean up temporary database files after each test method."""
        self.temp_dir.cleanup()

    def test_add_and_persistence_across_instances(self) -> None:
        """Notes must persist on disk and remain readable by a new repository instance."""
        note_id = self.repo.add_note(
            title="Wykład z Programowania V",
            content="Temat: SQLite, transakcje i bezpieczne zapytania.",
        )

        # Simulate application restart by creating a brand new repository instance
        restarted_repo = NoteRepository(self.db_path)
        fetched = restarted_repo.get_note_by_id(note_id)

        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual(fetched.id, note_id)
        self.assertEqual(fetched.title, "Wykład z Programowania V")
        self.assertEqual(
            fetched.content,
            "Temat: SQLite, transakcje i bezpieczne zapytania.",
        )
        self.assertTrue(fetched.created_at)
        self.assertEqual(fetched.created_at, fetched.updated_at)

    def test_polish_characters_apostrophes_and_sql_injection_safety(self) -> None:
        """Special characters and SQL-like payloads must be stored and searched safely."""
        tricky_title = "Zażółć gęślą jaźń — O'Reilly & \"SQL\""
        tricky_content = "Payload testowy: '; DROP TABLE notes; -- oraz znaki ąęćłńóśźż."

        note_id = self.repo.add_note(title=tricky_title, content=tricky_content)

        by_apostrophe = self.repo.search_notes("O'Reilly")
        self.assertEqual(len(by_apostrophe), 1)
        self.assertEqual(by_apostrophe[0].id, note_id)

        by_polish = self.repo.search_notes("gęślą jaźń")
        self.assertEqual(len(by_polish), 1)
        self.assertEqual(by_polish[0].title, tricky_title)

        by_payload = self.repo.search_notes("DROP TABLE")
        self.assertEqual(len(by_payload), 1)

    def test_update_note_changes_content_and_updated_at_timestamp(self) -> None:
        """Updating a note must modify its fields and advance updated_at."""
        note_id = self.repo.add_note("Pierwotny tytuł", "Pierwotna treść")
        original = self.repo.get_note_by_id(note_id)
        assert original is not None

        updated = self.repo.update_note(note_id, "Zmieniony tytuł", "Nowa treść")
        self.assertTrue(updated)

        after = self.repo.get_note_by_id(note_id)
        assert after is not None
        self.assertEqual(after.title, "Zmieniony tytuł")
        self.assertEqual(after.content, "Nowa treść")
        self.assertEqual(after.created_at, original.created_at)
        self.assertGreaterEqual(after.updated_at, original.updated_at)

    def test_update_and_delete_nonexistent_note_return_false(self) -> None:
        """Updating or deleting a missing ID should return False cleanly."""
        self.assertFalse(self.repo.update_note(9999, "Tytuł", "Treść"))
        self.assertFalse(self.repo.delete_note(9999))

    def test_empty_title_or_content_raises_validation_error(self) -> None:
        """Blank or whitespace-only title/content must be rejected."""
        with self.assertRaises(NoteValidationError):
            self.repo.add_note("   ", "Poprawna treść")

        with self.assertRaises(NoteValidationError):
            self.repo.add_note("Poprawny tytuł", "   \n\t  ")

        note_id = self.repo.add_note("Poprawny tytuł", "Poprawna treść")
        with self.assertRaises(NoteValidationError):
            self.repo.update_note(note_id, "", "Nowa treść")

    def test_ai_results_crud_and_cascade_delete(self) -> None:
        """AI results must attach to notes and be deleted automatically when note is deleted."""
        note_id = self.repo.add_note("Notatka projektowa", "Długa treść do streszczenia.")

        result_id = self.repo.save_ai_result(
            note_id=note_id,
            task_type="summary",
            content="- Punkt 1\n- Punkt 2\n- Punkt 3",
            model_name="llama3.2",
        )
        self.assertGreater(result_id, 0)

        latest = self.repo.get_latest_ai_result(note_id, "summary")
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest.model_name, "llama3.2")
        self.assertIn("Punkt 1", latest.content)

        # Deleting parent note must cascade and delete linked AI results
        self.assertTrue(self.repo.delete_note(note_id))
        self.assertEqual(self.repo.get_ai_results_for_note(note_id), [])

    def test_saving_ai_result_for_missing_note_raises_not_found(self) -> None:
        """Foreign key violation when saving AI result must raise NoteNotFoundError."""
        with self.assertRaises(NoteNotFoundError):
            self.repo.save_ai_result(
                note_id=404,
                task_type="tags",
                content="python, sqlite",
                model_name="llama3.2",
            )


if __name__ == "__main__":
    unittest.main()