import json
import sqlite3
import sys

import pytest

from gemini_note_review import retrieval_benchmark as rb
from gemini_note_review import search_index as si


@pytest.fixture
def con(tmp_path):
    v = tmp_path / "vault"
    (v / "Inbox").mkdir(parents=True)
    (v / "Inbox" / "Entertainment.md").write_text("Shows\nname - anime\n", encoding="utf-8")
    (v / "Inbox" / "PL-900.md").write_text("Passed the PL-900 exam in March.", encoding="utf-8")
    (v / "Inbox" / "Read List.md").write_text("Books to read next: Dune.", encoding="utf-8")
    (v / "Inbox" / "富爸爸，穷爸爸 概要.md").write_text("资产与负债，现金流。", encoding="utf-8")
    db = tmp_path / "db.sqlite"
    si.build_index(v, db)
    c = sqlite3.connect(db)
    yield c
    c.close()


def write(tmp_path, text, name="q.json"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_loader_accepts_list_and_repairs_outer_braces(tmp_path):
    good = write(tmp_path, '[{"q": "a?", "source": "A.md"}, {"q": "b?", "source": ""}]')
    qs, w = rb.load_questions(good)
    assert [q["sources"] for q in qs] == [["A.md"], []] and w == []
    bad = write(tmp_path, '{\n\t{"q": "a?", "source": "A.md"},\n\t{"q": "b?", "source": ""}\n}', "bad.json")
    qs, w = rb.load_questions(bad)
    assert len(qs) == 2 and "should be a list" in w[0]


def test_loader_supports_multiple_sources_and_rejects_garbage(tmp_path):
    qs, _ = rb.load_questions(write(tmp_path, '[{"q": "x", "sources": ["A.md", "B.md"]}]'))
    assert qs[0]["sources"] == ["A.md", "B.md"]
    with pytest.raises(ValueError, match="valid JSON"):
        rb.load_questions(write(tmp_path, "not json at all", "g.json"))
    with pytest.raises(ValueError, match="missing 'q'"):
        rb.load_questions(write(tmp_path, '[{"source": "A.md"}]', "h.json"))


def test_resolve_sources_unicode_case_and_typo(con):
    qs = [{"q": "x", "sources": ["富爸爸，穷爸爸 概要.md"]}, {"q": "y", "sources": ["pl-900"]}, {"q": "z", "sources": []}]
    rb.resolve_sources(con, qs)
    assert qs[0]["expected_paths"] == {"Inbox/富爸爸，穷爸爸 概要.md"}
    assert qs[1]["expected_paths"] == {"Inbox/PL-900.md"} and qs[2]["expected_paths"] == set()
    with pytest.raises(ValueError, match="not in the index"):
        rb.resolve_sources(con, [{"q": "x", "sources": ["Entertainmnt.md"]}])


def questions(con, rows):
    qs = [{"q": q, "sources": s} for q, s in rows]
    rb.resolve_sources(con, qs)
    return qs


def test_keyword_baseline_hits_misses_and_unanswerable(con):
    qs = questions(con, [
        ("What did I write about the PL-900 exam?", ["PL-900.md"]),     # exact words: found
        ("What should I watch next?", ["Entertainment.md"]),            # vocabulary mismatch: miss
        ("When is the dentist appointment", []),                        # no source
    ])
    res = rb.evaluate(con, qs, {"keyword": rb.keyword_strategy})["strategies"]["keyword"]
    assert res["answerable"] == 2 and res["unanswerable"] == 1
    assert res["rows"][0]["rank"] == 1 and res["rows"][1]["rank"] is None
    assert res["hit"][1] == 0.5 and res["mrr"] == 0.5


def test_metrics_with_custom_strategies_and_ranks(con):
    qs = questions(con, [("q1", ["Entertainment.md"]), ("q2", ["PL-900.md"]), ("q3", ["Read List.md", "PL-900.md"])])
    order = ["Inbox/Read List.md", "Inbox/PL-900.md", "Inbox/Entertainment.md"]

    def fixed(c, q, k):
        return [{"path": p, "title": p.split("/")[1][:-3]} for p in order][:k]

    s = rb.evaluate(con, qs, {"fixed": fixed}, ks=(1, 3))["strategies"]["fixed"]
    assert [r["rank"] for r in s["rows"]] == [3, 2, 1]
    assert s["hit"] == {1: pytest.approx(1 / 3), 3: 1.0}
    assert s["mrr"] == pytest.approx((1 / 3 + 1 / 2 + 1) / 3)


def test_report_lists_miss_with_what_was_returned(tmp_path, con):
    qs = questions(con, [("What should I watch next?", ["Entertainment.md"]), ("When is the dentist", [])])
    res = rb.evaluate(con, qs, {"keyword": rb.keyword_strategy})
    meta = {"run_id": "r", "db": "d", "built_at": "t", "notes": 4, "answerable": 1, "unanswerable": 1}
    rb.write_outputs(tmp_path / "out", res, meta, ["a warning"])
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "not found" in text and "What should I watch next?" in text
    assert "a warning" in text and "information only" in text
    assert (tmp_path / "out" / "results.csv").exists() and (tmp_path / "out" / "summary.json").exists()


def test_cli_end_to_end(tmp_path, con, monkeypatch, capsys):
    db = con.execute("PRAGMA database_list").fetchone()[2]
    ds = write(tmp_path, '{ {"q": "What did I write about PL-900 exam?", "source": "PL-900.md"} }', "ask_dataset.json")
    monkeypatch.setattr(sys, "argv", ["rb", "--db", db, "--dataset", str(ds), "--label", "t"])
    rb.main()
    out = capsys.readouterr().out
    assert "hit@1 100%" in out and "Warning" in out
    assert list((tmp_path / "retrieval_results").glob("*_t/report.md"))
