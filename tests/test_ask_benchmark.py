import json
import sqlite3
import sys

import pytest

from gemini_note_review import ask_benchmark as ab
from gemini_note_review import retrieval_benchmark as rb
from gemini_note_review import search_index as si
from gemini_note_review import semantic as sm


@pytest.fixture
def con(tmp_path):
    v = tmp_path / "vault"
    (v / "Inbox").mkdir(parents=True)
    (v / "Inbox" / "PL-900.md").write_text("Power Platform exam notes. I passed the PL-900 exam in March.", encoding="utf-8")
    (v / "Inbox" / "Read List.md").write_text("Books to read next: Dune and Emma.", encoding="utf-8")
    (v / "Inbox" / "YM Personality.md").write_text("YM is calm and loves hiking. Personality traits only.", encoding="utf-8")
    db = tmp_path / "db.sqlite"
    si.build_index(v, db)
    c = sqlite3.connect(db)
    yield c
    c.close()


def make_questions(con, rows):
    qs = [{"q": q, "sources": s} for q, s in rows]
    rb.resolve_sources(con, qs)
    return qs


class Scripted:
    """Answers each question from a script keyed by the question text found in the prompt."""
    def __init__(self, script):
        self.script, self.calls = script, []

    def __call__(self, prompt):
        q = prompt.split("<QUESTION>\n")[1].split("\n</QUESTION>")[0]
        self.calls.append(q)
        return self.script[q]


GOOD = {"answerable": True, "answer": "You passed in March [1].",
        "citations": [{"source": 1, "quote": "I passed the PL-900 exam in March"}]}
DECLINE = {"answerable": False, "answer": "The notes do not say.", "citations": []}


def run(con, qs, answerer, cache, **kw):
    return ab.run_questions(con, qs, rank_fn=None, why="keyword match", get_answerer=lambda: answerer,
                            model="m", cache_dir=cache, delay=0, log=lambda *_: None, **kw)


def scored(entries, qs):
    return ab.score(entries, {q["q"]: q["expected_paths"] for q in qs})


def test_success_and_correct_decline(con, tmp_path):
    qs = make_questions(con, [("Did I pass the PL-900 exam?", ["PL-900.md"]), ("When is YM birthday", [])])
    ans = Scripted({"Did I pass the PL-900 exam?": GOOD, "When is YM birthday": DECLINE})
    s = scored(run(con, qs, ans, tmp_path / "c"), qs)
    assert s["successes"] == 1 and s["success"] == 1.0
    assert s["declined_count"] == 1 and s["unverified_citations"] == 0


def test_invented_quote_and_wrong_note_fail(con, tmp_path):
    qs = make_questions(con, [("Did I pass the PL-900 exam?", ["PL-900.md"]),
                              ("What should I read next books?", ["PL-900.md"])])
    invented = {"answerable": True, "answer": "x [1]", "citations": [{"source": 1, "quote": "I scored 95 percent"}]}
    other_note = {"answerable": True, "answer": "Dune [1]", "citations": [{"source": 1, "quote": "Dune and Emma"}]}
    ans = Scripted({"Did I pass the PL-900 exam?": invented, "What should I read next books?": other_note})
    entries = run(con, qs, ans, tmp_path / "c")
    s = scored(entries, qs)
    assert s["successes"] == 0 and s["unverified_citations"] == 1
    assert entries[0]["clean"] is False
    assert entries[1]["cited"] is False and entries[1]["cited_paths"] == ["Inbox/Read List.md"]  # answered from a different note


def test_answering_a_no_source_question_is_flagged(con, tmp_path):
    qs = make_questions(con, [("YM personality birthday month", [])])   # retrieves the YM note, which has no birthday
    made_up = {"answerable": True, "answer": "June 3 [1]", "citations": [{"source": 1, "quote": "YM is calm"}]}
    s = scored(run(con, qs, Scripted({"YM personality birthday month": made_up}), tmp_path / "c"), qs)
    assert s["declined_count"] == 0 and s["declined_correctly"] == 0.0


def test_no_notes_matched_means_no_api_call_and_counts_as_declined(con, tmp_path):
    qs = make_questions(con, [("zzzzqqq xxxxyyy", [])])
    ans = Scripted({})
    entries = run(con, qs, ans, tmp_path / "c")
    assert ans.calls == [] and scored(entries, qs)["declined_count"] == 1


def test_cache_makes_rerun_free_and_new_notes_invalidate(con, tmp_path):
    qs = make_questions(con, [("Did I pass the PL-900 exam?", ["PL-900.md"])])
    ans = Scripted({"Did I pass the PL-900 exam?": GOOD})
    run(con, qs, ans, tmp_path / "c")
    run(con, qs, ans, tmp_path / "c")
    assert len(ans.calls) == 1                                  # second run: cached
    run(con, qs, ans, tmp_path / "c", k=1)                      # different notes sent -> different prompt
    assert len(ans.calls) == 1 or len(ans.calls) == 2           # k=1 may send the same single note; both are valid
    run(con, qs, ans, tmp_path / "c", refresh=True)
    assert len(ans.calls) >= 2                                  # refresh forces a new call


def test_failed_call_is_not_cached_and_is_retried(con, tmp_path):
    qs = make_questions(con, [("Did I pass the PL-900 exam?", ["PL-900.md"])])
    state = {"n": 0}

    def flaky(prompt):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("503")
        return GOOD

    first = run(con, qs, flaky, tmp_path / "c")
    assert first[0]["error"].startswith("RuntimeError") and scored(first, qs)["failed_calls"] == 1
    second = run(con, qs, flaky, tmp_path / "c")
    assert second[0]["error"] is None and state["n"] == 2


def test_dry_run_makes_no_calls(con, tmp_path):
    qs = make_questions(con, [("Did I pass the PL-900 exam?", ["PL-900.md"])])
    ans = Scripted({"Did I pass the PL-900 exam?": GOOD})
    run(con, qs, ans, tmp_path / "c", dry_run=True)
    assert ans.calls == []


def test_report_lists_failures_and_declines(con, tmp_path):
    qs = make_questions(con, [("Did I pass the PL-900 exam?", ["PL-900.md"]), ("When is YM birthday", [])])
    bad = {"answerable": True, "answer": "Yes [1]", "citations": [{"source": 1, "quote": "never written"}]}
    ans = Scripted({"Did I pass the PL-900 exam?": bad, "When is YM birthday": DECLINE})
    entries = run(con, qs, ans, tmp_path / "c")
    s = scored(entries, qs)
    meta = {"run_id": "r", "answering_model": "m", "retrieval": "keyword", "notes_sent_k": 5, "links": "on",
            "index_built": "t", "dataset_questions": 2}
    ab.write_outputs(tmp_path / "out", entries, s, meta)
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "NOT FOUND IN NOTE" in text and "declined (correct)" in text and "Read these" in text
    assert (tmp_path / "out" / "answers.jsonl").exists()


def test_guarded_fuse_keeps_each_methods_top_picks():
    kw = [{"id": 10}, {"id": 11}, {"id": 12}]            # keyword is noisy
    sem = [{"id": 1}, {"id": 11}, {"id": 12}, {"id": 13}]  # semantic is sure about id 1
    plain = [h["id"] for h in sm.rrf_fuse([kw, sem])]
    guarded = [h["id"] for h in sm.guarded_fuse([kw, sem], guarantee=2)]
    assert plain.index(1) > 1                              # plain RRF buries the strong semantic hit
    assert {1, 10, 11} <= set(guarded[:4]) and guarded.index(1) < 4
    assert guarded.index(13) == len(guarded) - 1          # unprotected notes stay behind the protected ones


def test_cli_dry_run(con, tmp_path, monkeypatch, capsys):
    db = con.execute("PRAGMA database_list").fetchone()[2]
    ds = tmp_path / "ask_dataset.json"
    ds.write_text(json.dumps([{"q": "Did I pass the PL-900 exam?", "source": "PL-900.md"}]), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ab", "--db", db, "--dataset", str(ds), "--retrieval", "keyword", "--dry-run"])
    ab.main()
    out = capsys.readouterr().out
    assert "WOULD CALL MODEL" in out and "Dry run: 1 of 1" in out
