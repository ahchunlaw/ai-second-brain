import sqlite3

import pytest

from gemini_note_review import search_index as si


def make_vault(tmp_path):
    v = tmp_path / "vault"
    (v / "Inbox").mkdir(parents=True)
    (v / "1. Projects").mkdir()
    (v / "copilot").mkdir()
    (v / "Inbox" / "Monte Carlo.md").write_text(
        "---\nstatus: planned\ntags: [math, sim]\n---\nMonte Carlo simulation of option prices. See [[Statistics Notes]].",
        encoding="utf-8")
    (v / "Inbox" / "Statistics Notes.md").write_text(
        "Mean, variance, PL-900 unrelated. Linked back: [[monte carlo|MC]] and [[Missing Note]] "
        "and ![[diagram.png]] and `[[in code]]`.\n```\n[[also code]]\n```", encoding="utf-8")
    (v / "Inbox" / "富爸爸，穷爸爸 概要.md").write_text("资产与负债，现金流是关键。", encoding="utf-8")
    (v / "1. Projects" / "Second Brain.md").write_text("Building the AI second brain with Gemini. [[Statistics Notes#Mean]]", encoding="utf-8")
    (v / "copilot" / "plugin.md").write_text("should be excluded Monte Carlo", encoding="utf-8")
    return v


@pytest.fixture
def con(tmp_path):
    v = make_vault(tmp_path)
    db = tmp_path / "idx" / "db.sqlite"
    si.build_index(v, db)
    c = sqlite3.connect(db)
    yield c
    c.close()


def titles(r):
    return [h["title"] for h in r["hits"]]


def test_extract_links_formats_and_code():
    text = "[[A]] [[B|alias]] [[C#Heading]] [[D#^blk|x]] ![[E]] `[[no]]`\n```\n[[no2]]\n```"
    got = [(l["target"], l["embed"]) for l in si.extract_links(text)]
    assert got == [("A", False), ("B", False), ("C", False), ("D", False), ("E", True)]


def test_frontmatter():
    fm = si.parse_frontmatter("---\nstatus: Completed\ntags:\n  - a\n  - b\n---\nbody")
    assert fm["status"] == "Completed" and fm["tags"] == ["a", "b"]
    assert si.parse_frontmatter("no frontmatter") == {}


def test_build_excludes_copilot_and_resolves_links(con):
    assert con.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 4
    s = si.stats(con)
    assert s["links_ok"] == 3            # Monte->Stats, Stats->Monte (case/alias), SecondBrain->Stats#Mean
    assert s["links_broken"] == 1        # [[Missing Note]]; image and code links ignored
    assert s["orphans"] == 1             # the Chinese note
    assert s["notes_with_status"] == 1


def test_db_must_be_outside_vault(tmp_path):
    v = make_vault(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        si.build_index(v, v / "x.db")


def test_failed_build_keeps_old_db(tmp_path):
    v = make_vault(tmp_path)
    db = tmp_path / "db.sqlite"
    si.build_index(v, db)
    before = db.read_bytes()
    with pytest.raises(Exception):
        si.build_index(tmp_path / "nope", db)
    assert db.read_bytes() == before


def test_ascii_search_ranks_and_ignores_case(con):
    assert titles(si.search(con, "monte carlo"))[0] == "Monte Carlo"
    assert "Statistics Notes" in titles(si.search(con, "VARIANCE"))


def test_hyphen_and_operator_characters_do_not_crash(con):
    assert titles(si.search(con, "PL-900")) == ["Statistics Notes"]
    for q in ['"quoted"', "a:b", "NOT", "x*", "(", "AND OR"]:
        si.search(con, q)  # must not raise


def test_chinese_three_chars_and_two_chars(con):
    assert titles(si.search(con, "穷爸爸")) == ["富爸爸，穷爸爸 概要"]
    assert titles(si.search(con, "资产")) == ["富爸爸，穷爸爸 概要"]    # 2 chars: scan fallback
    assert titles(si.search(con, "现金流是什么"))[:1] == ["富爸爸，穷爸爸 概要"]  # partial CJK match via windows


def test_natural_question_falls_back_to_any_word(con):
    r = si.search(con, "what did I write about monte carlo simulation?")
    assert r["mode"] == "any word" and titles(r)[0] == "Monte Carlo"


def test_no_match_and_empty(con):
    assert si.search(con, "zzzzqqq")["hits"] == []
    assert si.search(con, "   ")["hits"] == []


def test_link_expansion(con):
    r = si.search(con, "second brain gemini", limit=1, with_links=True)
    assert titles(r) == ["Second Brain"]
    assert [h["title"] for h in r["linked"]] == ["Statistics Notes"]
    assert r["linked"][0]["via"] == ["Second Brain"]


def test_rebuild_is_clean(tmp_path):
    v = make_vault(tmp_path)
    db = tmp_path / "db.sqlite"
    si.build_index(v, db)
    (v / "Inbox" / "New.md").write_text("fresh note", encoding="utf-8")
    si.build_index(v, db)
    c = sqlite3.connect(db)
    assert c.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 5
    assert c.execute("SELECT COUNT(*) FROM notes_fts").fetchone()[0] == 5


def test_ambiguous_link(tmp_path):
    v = make_vault(tmp_path)
    (v / "1. Projects" / "Statistics Notes.md").write_text("dup", encoding="utf-8")
    db = tmp_path / "db.sqlite"
    si.build_index(v, db)
    s = si.stats(sqlite3.connect(db))
    assert s["links_ambiguous"] >= 1


def test_chinese_question_with_two_char_keyword(con):
    assert titles(si.search(con, "什么是资产"))[:1] == ["富爸爸，穷爸爸 概要"]
    assert si.search(con, "完全不相关的内容")["hits"] == []
