import sqlite3
import pytest

from gemini_note_review import gather as g
from gemini_note_review import search_index as si
from gemini_note_review.ask import question_to_query
from gemini_note_review.passages import make_passage_rankers


@pytest.fixture
def con(tmp_path):
    v = tmp_path / "v"
    for folder, name, body in [
        ("Resources", "Prompt Tips", "# Prompt Tips\nUse examples when prompting a telegram bot assistant."),
        ("Resources", "Cooking", "# Cooking\nBoil the pasta in salted water."),
        ("Projects", "Bot Plan", "# Bot Plan\nTelegram bot capture plan."),
        ("Inbox", "Telegram Idea", "Idea: telegram bot commands for the assistant."),
    ]:
        (v / folder).mkdir(parents=True, exist_ok=True)
        (v / folder / f"{name}.md").write_text(body, encoding="utf-8")
    db = tmp_path / "db.sqlite"
    si.build_index(v, db)
    return sqlite3.connect(db)


def rank(con):
    return make_passage_rankers(None, question_to_query)["keyword"]


def test_finds_related_and_skips_unrelated(con):
    c = g.find_candidates(con, "telegram bot", rank(con))
    titles = [x["title"] for x in c]
    assert "Prompt Tips" in titles and "Cooking" not in titles
    assert {x["folder"] for x in c} >= {"Resources", "Projects", "Inbox"}


def test_one_row_per_note_and_hide(con):
    c = g.find_candidates(con, "telegram bot", rank(con), hide=("projects",))
    assert len({x["path"] for x in c}) == len(c)
    assert all(x["folder"] != "Projects" for x in c)


def test_top_limit_and_render(con):
    c = g.find_candidates(con, "telegram bot", rank(con), top=1)
    assert len(c) == 1
    out = g.render(c, "telegram bot")
    assert c[0]["title"] in out and "gemini_note_review.move" in out
    assert g.render([], "x") == "No related notes found."


def test_cli_keyword_end_to_end(tmp_path, con, capsys):
    db = con.execute("PRAGMA database_list").fetchone()[2]
    assert g.main(["telegram bot", "--db", db, "--retrieval", "keyword"]) == 0
    assert "Prompt Tips" in capsys.readouterr().out


def test_cli_needs_description(tmp_path):
    with pytest.raises(SystemExit):
        g.main(["--db", str(tmp_path / "x.db")])
