"""SQLite persistence layer for notes and AI-generated results."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from src.models import AiResult, Note


class RepositoryError(Exception):
    """Base exception for database-related failures."""


class NoteValidationError(RepositoryError):
    """Raised when note or AI result input fails domain validation."""


class NoteNotFoundError(RepositoryError):
    """Raised when a referenced note does not exist in the database."""


class NoteRepository:
    """Encapsulates all parameterized SQLite operations for notes and AI results."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with Row factory and foreign keys enabled."""
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON;")
        return connection

    def initialize(self) -> None:
        """Create database directories, tables, constraints, and indexes if missing."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL CHECK(length(trim(title)) > 0),
                    content TEXT NOT NULL CHECK(length(trim(content)) > 0),
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now')),
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
                );
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    note_id INTEGER NOT NULL,
                    task_type TEXT NOT NULL CHECK(length(trim(task_type)) > 0),
                    content TEXT NOT NULL CHECK(length(trim(content)) > 0),
                    model_name TEXT NOT NULL CHECK(length(trim(model_name)) > 0),
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now')),
                    FOREIGN KEY (note_id) REFERENCES notes(id) ON DELETE CASCADE
                );
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ai_results_note_id
                ON ai_results(note_id);
                """
            )

    @staticmethod
    def _validate_note_fields(title: str, content: str) -> tuple[str, str]:
        """Validate and normalize note title and content."""
        clean_title = title.strip()
        if not clean_title:
            raise NoteValidationError("Tytuł notatki nie może być pusty.")
        if not content.strip():
            raise NoteValidationError("Treść notatki nie może być pusta.")
        return clean_title, content

    def add_note(self, title: str, content: str) -> int:
        """Insert a new note and return its generated primary key."""
        clean_title, valid_content = self._validate_note_fields(title, content)
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "INSERT INTO notes (title, content) VALUES (?, ?);",
                (clean_title, valid_content),
            )
            return int(cursor.lastrowid)

    def get_note_by_id(self, note_id: int) -> Note | None:
        """Fetch a single note by its primary key, or None if not found."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT id, title, content, created_at, updated_at
                FROM notes
                WHERE id = ?;
                """,
                (note_id,),
            ).fetchone()
        return Note(**dict(row)) if row is not None else None

    def list_notes(self) -> list[Note]:
        """Return all notes ordered from most recently updated to oldest."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, title, content, created_at, updated_at
                FROM notes
                ORDER BY updated_at DESC, id DESC;
                """
            ).fetchall()
        return [Note(**dict(row)) for row in rows]

    def search_notes(self, phrase: str) -> list[Note]:
        """Search notes by case-insensitive substring match in title or content."""
        cleaned = phrase.strip()
        if not cleaned:
            return self.list_notes()

        escaped = (
            cleaned.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        pattern = f"%{escaped}%"

        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, title, content, created_at, updated_at
                FROM notes
                WHERE title LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\'
                ORDER BY updated_at DESC, id DESC;
                """,
                (pattern, pattern),
            ).fetchall()
        return [Note(**dict(row)) for row in rows]

    def update_note(self, note_id: int, title: str, content: str) -> bool:
        """Update an existing note's title, content, and modification timestamp."""
        clean_title, valid_content = self._validate_note_fields(title, content)
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                """
                UPDATE notes
                SET title = ?,
                    content = ?,
                    updated_at = strftime('%Y-%m-%d %H:%M:%f', 'now')
                WHERE id = ?;
                """,
                (clean_title, valid_content, note_id),
            )
            return cursor.rowcount > 0

    def delete_note(self, note_id: int) -> bool:
        """Delete a note by ID (cascades to linked AI results)."""
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "DELETE FROM notes WHERE id = ?;",
                (note_id,),
            )
            return cursor.rowcount > 0

    def save_ai_result(
        self,
        note_id: int,
        task_type: str,
        content: str,
        model_name: str,
    ) -> int:
        """Persist an AI-generated result attached to an existing note."""
        clean_task = task_type.strip()
        clean_content = content.strip()
        clean_model = model_name.strip()

        if not clean_task or not clean_content or not clean_model:
            raise NoteValidationError(
                "Typ zadania, treść wyniku AI oraz nazwa modelu nie mogą być puste."
            )

        try:
            with closing(self._connect()) as connection, connection:
                cursor = connection.execute(
                    """
                    INSERT INTO ai_results (note_id, task_type, content, model_name)
                    VALUES (?, ?, ?, ?);
                    """,
                    (note_id, clean_task, clean_content, clean_model),
                )
                return int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise NoteNotFoundError(
                f"Nie można zapisać wyniku AI: notatka o ID={note_id} nie istnieje."
            ) from exc

    def get_ai_results_for_note(self, note_id: int) -> list[AiResult]:
        """Return all AI results for a given note ordered from newest to oldest."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, note_id, task_type, content, model_name, created_at
                FROM ai_results
                WHERE note_id = ?
                ORDER BY created_at DESC, id DESC;
                """,
                (note_id,),
            ).fetchall()
        return [AiResult(**dict(row)) for row in rows]

    def get_latest_ai_result(self, note_id: int, task_type: str) -> AiResult | None:
        """Return the most recent AI result of a given type for a note."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT id, note_id, task_type, content, model_name, created_at
                FROM ai_results
                WHERE note_id = ? AND task_type = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1;
                """,
                (note_id, task_type.strip()),
            ).fetchone()
        return AiResult(**dict(row)) if row is not None else None

    def delete_ai_result(self, result_id: int) -> bool:
        """Delete a single AI result entry by its primary key."""
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "DELETE FROM ai_results WHERE id = ?;",
                (result_id,),
            )
            return cursor.rowcount > 0
