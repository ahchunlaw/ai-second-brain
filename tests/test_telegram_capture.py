from datetime import datetime

from gemini_note_review.telegram_capture import handle_update, save_note, title_from


def upd(chat, text):
    return {"update_id": 1, "message": {"chat": {"id": chat}, "text": text}}


def test_title_cleaning():
    assert title_from("# Idea: a/b?\nbody") == "Idea a b"
    assert title_from("   \n") == "Note"
    assert len(title_from("x" * 200)) == 60


def test_save_never_overwrites(tmp_path):
    inbox = tmp_path / "Inbox"
    a = save_note(inbox, "Same\none", datetime(2026, 1, 1))
    b = save_note(inbox, "Same\ntwo")
    assert a != b and a.read_text(encoding="utf-8").count("one") == 1
    assert "source: telegram" in a.read_text(encoding="utf-8")


def test_allowed_chat_saves_and_confirms(tmp_path):
    sent = []
    handle_update(upd(7, "Buy milk\nand eggs"), tmp_path / "Inbox", {7}, lambda c, t: sent.append((c, t)))
    assert (tmp_path / "Inbox" / "Buy milk.md").exists()
    assert sent and "Buy milk" in sent[0][1]


def test_other_chat_ignored(tmp_path):
    sent = []
    handle_update(upd(99, "spam"), tmp_path / "Inbox", {7}, lambda c, t: sent.append(t))
    assert not (tmp_path / "Inbox").exists() and not sent


def test_setup_mode_saves_nothing_and_shows_id(tmp_path):
    sent = []
    handle_update(upd(42, "hello"), tmp_path / "Inbox", set(), lambda c, t: sent.append(t))
    assert not (tmp_path / "Inbox").exists()
    assert "42" in sent[0]
