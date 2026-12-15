"""Application configuration loader with safe fallback defaults."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for the notebook application."""

    db_path: Path = Path("data/notes.db")
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_seconds: float = 30.0


def load_config(config_path: Path = Path("config.json")) -> AppConfig:
    """Load configuration from a JSON file, falling back to default values."""
    if not config_path.exists():
        return AppConfig()

    raw_data = json.loads(config_path.read_text(encoding="utf-8"))
    return AppConfig(
        db_path=Path(raw_data.get("db_path", "data/notes.db")),
        ollama_host=str(raw_data.get("ollama_host", "http://localhost:11434")),
        ollama_model=str(raw_data.get("ollama_model", "llama3.2")),
        ollama_timeout_seconds=float(raw_data.get("ollama_timeout_seconds", 30.0)),
    )