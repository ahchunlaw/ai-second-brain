from __future__ import annotations

import re
from pathlib import Path

EXCLUDED_DIRS = {
    ".obsidian", ".git", ".trash", ".venv", "venv", "__pycache__",
    "node_modules", ".idea", ".vscode", "copilot",
}
PARA_CATEGORIES = {"Projects", "Areas", "Resources", "Archives"}
PREFIX_RE = re.compile(r"^\s*\d+\s*[.)_-]\s*")


def normalise_folder_name(name: str) -> str:
    """Convert '3. Resources' to 'Resources' without loose substring matching."""
    return PREFIX_RE.sub("", name).strip()


def discover_notes(vault: Path) -> list[Path]:
    vault = vault.resolve()
    if not vault.is_dir():
        raise NotADirectoryError(f"Vault directory not found: {vault}")

    notes: list[Path] = []
    for path in vault.rglob("*.md"):
        try:
            rel = path.relative_to(vault)
        except ValueError:
            continue
        if any(part in EXCLUDED_DIRS or part.startswith(".") for part in rel.parts[:-1]):
            continue
        notes.append(path)
    return sorted(notes, key=lambda p: str(p.relative_to(vault)).casefold())


def read_note(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def existing_para_folders(vault: Path) -> dict[str, Path]:
    """Map PARA category to existing top-level folder, preserving its exact name."""
    result: dict[str, Path] = {}
    for child in vault.iterdir():
        if child.is_dir():
            category = normalise_folder_name(child.name)
            if category in PARA_CATEGORIES and category not in result:
                result[category] = child
    return result


def current_category(vault: Path, note_path: Path) -> str | None:
    rel = note_path.resolve().relative_to(vault.resolve())
    if not rel.parts:
        return None
    candidate = normalise_folder_name(rel.parts[0])
    return candidate if candidate in PARA_CATEGORIES else None


def destination_for(vault: Path, category: str) -> Path:
    folders = existing_para_folders(vault)
    return folders.get(category, vault / category)


def default_output_dir(vault: Path) -> Path:
    """Where logs and session summaries go: beside the vault, never inside it."""
    vault = vault.resolve()
    return vault.parent / f"{vault.name}_gemini_review"


def safe_move(note_path: Path, destination_dir: Path) -> Path:
    """Move a note without overwriting; return final path."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / note_path.name
    if destination.exists():
        raise FileExistsError(f"Destination already exists; refusing to overwrite: {destination}")
    if note_path.resolve() == destination.resolve():
        return note_path
    return note_path.rename(destination)
