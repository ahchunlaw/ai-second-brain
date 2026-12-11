import sqlite3
import sys
from pathlib import Path

import pytest

from gemini_note_review import ask as ak
from gemini_note_review import passages as ps
from gemini_note_review import search_index as si
from gemini_note_review import semantic as sm
from gemini_note_review import sync as sy

CONCEPTS = [["watch", "anime", "shows"], ["exam", "pl-900"], ["monte", "simulation"]]


class FakeEmbedder:
    name = "fake:concepts"
    broken = False
    batches = 0

    def _vec(self, t):
        low = t.lower()
        return [float(sum(low.count(w) for w in g)) for g in CONCEPTS] + [0.01]

    def embed_documents(self, texts):
        if FakeEmbedder.broken:
            raise RuntimeError("Cannot reach Ollama at http://localhost:11434. Is the Ollama app running?")
        FakeEmbedder.batches += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        if FakeEmbedder.broken:
            raise RuntimeError("Cannot reach Ollama at http://localhost:11434. Is the Ollama app running?")
        return self._vec(text)


@pytest.fixture(autouse=True)
def fake_ollama(monkeypatch):
    FakeEmbedder.broken, FakeEmbedder.batches = False, 0
    monkeypatch.setattr(sy, "make_embedder", lambda *a, **k: FakeEmbedder())
    monkeypatch.setattr(ps, "make_embedder", lambda *a, **k: FakeEmbedder())


@pytest.fixture
def env(tmp_path):
    v = tmp_path / "vault"
    (v / "Inbox").mkdir(parents=True)
    (v / "Inbox" / "Entertainment.md").write_text("Shows\nname - anime\n", encoding="utf-8")
    (v / "Inbox" / "PL-900.md").write_text("# PL-900\nI took the exam.", encoding="utf-8")
    return v, tmp_path / "idx" / "live.db"


def quiet(*_):
    pass


def test_first_sync_builds_index_and_vectors(env):
    v, db = env
    r = sy.sync(v, db, log=quiet)
    assert r["first_build"] and r["diff"] is None and r["index"]["notes"] == 2
    assert r["notes_embedded"] == 2 and r["passages_embedded"] == r["index"]["passages"] > 0
    # the index is immediately usable by hybrid search, no second command needed
    cache = sm.open_cache(sm.default_cache_path(db))
    ps.PassageSemanticIndex(sqlite3.connect(db), cache, FakeEmbedder())


def test_second_sync_with_no_change_embeds_nothing(env):
    v, db = env
    sy.sync(v, db, log=quiet)
    FakeEmbedder.batches = 0
    r = sy.sync(v, db, log=quiet)
    assert r["diff"] == {"added": [], "removed": [], "changed": [], "moved": []}
    assert r["passages_embedded"] == 0 and r["notes_embedded"] == 0 and FakeEmbedder.batches == 0


def test_new_changed_removed_and_moved_notes_are_reported(env):
    v, db = env
    sy.sync(v, db, log=quiet)
    (v / "Inbox" / "New Idea.md").write_text("Monte Carlo simulation idea", encoding="utf-8")
    (v / "Inbox" / "PL-900.md").write_text("# PL-900\nI took the exam and passed.", encoding="utf-8")
    (v / "Resources").mkdir()
    (v / "Inbox" / "Entertainment.md").rename(v / "Resources" / "Entertainment.md")   # filed into PARA
    r = sy.sync(v, db, log=quiet)
    d = r["diff"]
    assert d["added"] == ["Inbox/New Idea.md"] and d["changed"] == ["Inbox/PL-900.md"]
    assert d["moved"] == [("Inbox/Entertainment.md", "Resources/Entertainment.md")] and d["removed"] == []
    # a move changes no text, so only the new and the edited note needed new vectors
    assert r["passages_embedded"] == 2
    (v / "Resources" / "Entertainment.md").unlink()
    assert sy.sync(v, db, log=quiet)["diff"]["removed"] == ["Resources/Entertainment.md"]


def test_ollama_down_leaves_the_existing_index_untouched(env):
    v, db = env
    sy.sync(v, db, log=quiet)
    before = db.read_bytes()
    (v / "Inbox" / "Another.md").write_text("a new note", encoding="utf-8")
    FakeEmbedder.broken = True
    with pytest.raises(RuntimeError, match="index was NOT changed"):
        sy.sync(v, db, log=quiet)
    assert db.read_bytes() == before


def test_no_embed_builds_index_only(env):
    v, db = env
    r = sy.sync(v, db, embed=False, log=quiet)
    assert r["embedder"] is None and r["passages_embedded"] is None and db.is_file()
    assert not sm.default_cache_path(db).exists()


def test_exclude_and_vault_guard(env):
    v, db = env
    r = sy.sync(v, db, exclude=["PL-900"], log=quiet)
    assert r["index"]["excluded"] == ["Inbox/PL-900.md"] and r["index"]["notes"] == 1
    with pytest.raises(ValueError, match="outside"):
        sy.sync(v, v / "idx.db", log=quiet)


def test_report_wording(env):
    v, db = env
    lines = []
    sy.print_report(sy.sync(v, db, log=quiet), db, 1.2, lines.append)
    assert any("First build" in x for x in lines)
    (v / "Inbox" / "N.md").write_text("new", encoding="utf-8")
    lines.clear()
    sy.print_report(sy.sync(v, db, log=quiet), db, 1.2, lines.append)
    assert any("1 new" in x for x in lines) and any("new:" in x and "Inbox/N.md" in x for x in lines)


def test_cli_uses_env_defaults(env, monkeypatch, capsys):
    v, db = env
    monkeypatch.setenv("SECOND_BRAIN_VAULT", str(v))
    monkeypatch.setenv("SECOND_BRAIN_DB", str(db))
    monkeypatch.setattr(sys, "argv", ["sync"])
    sy.main()
    out = capsys.readouterr().out
    assert "First build" in out and str(db.resolve()) in out


def test_cli_without_vault_explains(monkeypatch):
    monkeypatch.setattr(sy, "default_vault", lambda: None)
    monkeypatch.setattr(sys, "argv", ["sync", "--no-embed"])
    with pytest.raises(SystemExit, match="SECOND_BRAIN_VAULT"):
        sy.main()


# ------------------------------------------------------------------ ask uses the new defaults
def test_ask_defaults_to_hybrid_title_and_explains_when_ollama_is_down(env, monkeypatch, capsys):
    v, db = env
    sy.sync(v, db, log=quiet)
    monkeypatch.setattr(sys, "argv", ["ask", "What should I watch next?", "--db", str(db), "--dry-run"])
    ak.main()
    out = capsys.readouterr().out
    assert "hybrid-title passage match (fake:concepts)" in out and "Entertainment" in out
    FakeEmbedder.broken = True                      # a NEW question has no cached query vector
    monkeypatch.setattr(sys, "argv", ["ask", "Something never asked before", "--db", str(db), "--dry-run"])
    with pytest.raises(SystemExit) as e:
        ak.main()
    assert "Retrieval failed" in str(e.value) and "--retrieval keyword" in str(e.value)


def test_ask_keyword_still_works_without_ollama(env, monkeypatch, capsys):
    v, db = env
    sy.sync(v, db, embed=False, log=quiet)
    FakeEmbedder.broken = True
    monkeypatch.setattr(sys, "argv", ["ask", "anime", "--db", str(db), "--dry-run", "--retrieval", "keyword"])
    ak.main()
    assert "Entertainment" in capsys.readouterr().out


def test_missing_vectors_point_to_sync(env, monkeypatch):
    v, db = env
    sy.sync(v, db, embed=False, log=quiet)
    monkeypatch.setattr(sys, "argv", ["ask", "anime", "--db", str(db), "--dry-run"])
    with pytest.raises(SystemExit) as e:
        ak.main()
    assert "gemini_note_review.sync" in str(e.value)


def test_search_index_build_reads_vault_from_env(env, monkeypatch, capsys):
    v, db = env
    monkeypatch.setenv("SECOND_BRAIN_VAULT", str(v))
    monkeypatch.setattr(sys, "argv", ["si", "--db", str(db), "build"])
    si.main()
    assert "Indexed 2 notes" in capsys.readouterr().out
