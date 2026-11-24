from pathlib import Path

from gemini_note_review.vault import (
    current_category, discover_notes, normalise_folder_name, destination_for
)


def test_numbered_folder_names():
    assert normalise_folder_name("2. Areas") == "Areas"
    assert normalise_folder_name("3. Resources") == "Resources"
    assert normalise_folder_name("Resources - old") == "Resources - old"


def test_discover_excludes_copilot_and_obsidian(tmp_path):
    (tmp_path / "Inbox").mkdir()
    (tmp_path / "copilot").mkdir()
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / "Inbox" / "a.md").write_text("A", encoding="utf-8")
    (tmp_path / "copilot" / "plugin.md").write_text("B", encoding="utf-8")
    (tmp_path / ".obsidian" / "config.md").write_text("C", encoding="utf-8")
    assert [p.name for p in discover_notes(tmp_path)] == ["a.md"]


def test_category_and_destination_preserve_numbered_folder(tmp_path):
    areas = tmp_path / "2. Areas"
    resources = tmp_path / "3. Resources"
    areas.mkdir()
    resources.mkdir()
    note = areas / "x.md"
    note.write_text("x", encoding="utf-8")
    assert current_category(tmp_path, note) == "Areas"
    assert destination_for(tmp_path, "Resources") == resources
