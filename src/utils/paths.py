from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
KNOWLEDGE_BASE_DIR = ROOT_DIR / "knowledge_base"
TRAINED_MODELS_DIR = ROOT_DIR / "trained_models"
VECTOR_STORE_DIR = ROOT_DIR / "vector_store"
DOCS_DIR = ROOT_DIR / "docs"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = ROOT_DIR
    data: Path = DATA_DIR
    knowledge_base: Path = KNOWLEDGE_BASE_DIR
    trained_models: Path = TRAINED_MODELS_DIR
    vector_store: Path = VECTOR_STORE_DIR
    docs: Path = DOCS_DIR


def ensure_project_directories() -> ProjectPaths:
    for path in (
        DATA_DIR,
        KNOWLEDGE_BASE_DIR,
        TRAINED_MODELS_DIR,
        VECTOR_STORE_DIR,
        DOCS_DIR / "phase_logs",
        DOCS_DIR / "lesson_notes",
    ):
        path.mkdir(parents=True, exist_ok=True)
    return ProjectPaths()
