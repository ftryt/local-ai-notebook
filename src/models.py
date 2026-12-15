"""Domain data models shared across repository, services, and GUI layers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Note:
    """Represents a user-created note stored in SQLite."""

    id: int
    title: str
    content: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class AiResult:
    """Represents an AI-generated artifact linked to a specific note."""

    id: int
    note_id: int
    task_type: str
    content: str
    model_name: str
    created_at: str
