import sqlite3

import pytest

from gemini_note_review import move as mv
from gemini_note_review import reindex as ri
from gemini_note_review import search_index as si


def row(db, title):
    c = sqlite3.connect(db)
    try:
        return c.execute("SELECT path, folder, para FROM notes WHERE title=?", (title,)).fetchone()
    finally:
        c.close()


@pytest.fixture
def live(tmp_path, monkeypatch):
    v = tmp_path / "vault"
    (v / "Inbox").mkdir(parents=True)
    (v / "Resources").mkdir()
    (v / "Projects").mkdir()
    (v / "Inbox" / "Tips.md").write_text("# Tips\nUseful tips.", encoding="utf-8")
    db = tmp_path / "live.db"
    si.build_index(v, db)
    monkeypatch.setattr(ri, "default_db", lambda: db)
    monkeypatch.setattr(ri, "default_vault", lambda: v)
    return v, db, tmp_path / "out"


def test_manual_move_updates_index(live):
    v, db, out = live
    mv.move_note(v, out, "Tips", "Projects")
    assert row(db, "Tips") == ("Projects/Tips.md", "Projects", "Projects")


def test_undo_restores_location(live):
    v, db, out = live
    from gemini_note_review.review import append_audit
    final = v / "Projects" / "Tips.md"
    (v / "Inbox" / "Tips.md").rename(final)
    ri.note_moved(v, "Inbox/Tips.md", final)
    append_audit(out / "review_log.jsonl", "Inbox/Tips.md", {}, "auto_moved", str(final),
                 extra={"session": "s1", "from_path": "Inbox/Tips.md"})
    mv.undo_session(v, out, "last")
    assert row(db, "Tips") == ("Inbox/Tips.md", "Inbox", "")


def test_other_vault_never_touches_live_index(live, tmp_path):
    v, db, out = live
    other = tmp_path / "other"
    (other / "Inbox").mkdir(parents=True)
    note = other / "Inbox" / "Tips.md"
    note.write_text("x", encoding="utf-8")
    assert ri.note_moved(other, "Inbox/Tips.md", other / "Projects" / "Tips.md") is False
    assert row(db, "Tips")[0] == "Inbox/Tips.md"


def test_never_raises_without_config(tmp_path, monkeypatch):
    monkeypatch.setattr(ri, "default_db", lambda: None)
    monkeypatch.setattr(ri, "default_vault", lambda: None)
    assert ri.note_moved(tmp_path, "a.md", tmp_path / "b.md") is False
