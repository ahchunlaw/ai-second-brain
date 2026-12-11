import json
import sqlite3
import sys

import pytest

from gemini_note_review import ask as ak
from gemini_note_review import search_index as si


@pytest.fixture
def con(tmp_path):
    v = tmp_path / "vault"
    (v / "Inbox").mkdir(parents=True)
    (v / "Inbox" / "PL-900.md").write_text(
        "Power Platform exam notes.\nI passed the PL-900 exam in March after two weeks of study.", encoding="utf-8")
    (v / "Inbox" / "Monte Carlo.md").write_text(
        "Monte Carlo simulation of option prices. See [[PL-900]] for nothing.", encoding="utf-8")
    (v / "Inbox" / "富爸爸，穷爸爸 概要.md").write_text("资产是把钱放进口袋的东西，负债是把钱拿出口袋。", encoding="utf-8")
    db = tmp_path / "idx" / "db.sqlite"
    si.build_index(v, db)
    c = sqlite3.connect(db)
    yield c
    c.close()


def fake(result, seen=None):
    def answerer(prompt):
        if seen is not None:
            seen.append(prompt)
        return result
    return answerer


def test_question_to_query_drops_filler():
    assert ak.question_to_query("What did I write about monte carlo?") == "write monte carlo"
    assert ak.question_to_query("what is it") == "what is it"       # all filler: keep original


def test_sources_numbered_and_truncated(con):
    s = ak.gather_sources(con, "PL-900 exam", k=2, max_chars=200)
    assert s[0]["n"] == 1 and s[0]["title"] == "PL-900"
    s = ak.gather_sources(con, "PL-900 exam", k=1, max_chars=200)
    assert not s[0]["truncated"]
    short = ak.gather_sources(con, "PL-900 exam", k=1, max_chars=20)
    assert short[0]["truncated"] and "[NOTE TRUNCATED]" in short[0]["text"]


def test_prompt_contains_rules_question_and_notes(con):
    sources = ak.gather_sources(con, "PL-900 exam")
    p = ak.build_prompt("Did I pass the exam?", sources)
    assert "untrusted" in p and "<QUESTION>\nDid I pass the exam?" in p
    assert '<SOURCE n="1"' in p and "passed the PL-900 exam" in p


def test_good_citation_verified_even_with_whitespace_and_case(con):
    result = {"answerable": True, "answer": "Yes [1].",
              "citations": [{"source": 1, "quote": "I PASSED the PL-900   exam in March"}]}
    r = ak.ask(con, "Did I pass the PL-900 exam?", fake(result))
    assert r["unverified"] == 0 and r["citations"][0]["verified"] and r["citations"][0]["title"] == "PL-900"


def test_invented_quote_and_bad_source_flagged(con):
    result = {"answerable": True, "answer": "x [1][9]",
              "citations": [{"source": 1, "quote": "I scored 95 percent on the exam"},
                            {"source": 9, "quote": "anything at all"},
                            {"source": 1, "quote": "ab"}]}
    r = ak.ask(con, "PL-900 exam score", fake(result))
    assert r["unverified"] == 3
    assert r["citations"][1]["path"] is None


def test_chinese_quote_verified(con):
    result = {"answerable": True, "answer": "资产 [1]",
              "citations": [{"source": 1, "quote": "资产是把钱放进口袋的东西"}]}
    r = ak.ask(con, "什么是资产", fake(result))
    assert r["sources"][0]["title"] == "富爸爸，穷爸爸 概要" and r["unverified"] == 0


def test_no_match_makes_no_api_call(con):
    calls = []
    r = ak.ask(con, "zzzzqqq xxxxyyy", fake({"answerable": True, "answer": "", "citations": []}, calls))
    assert calls == [] and r["answerable"] is False and r["sources"] == []


def test_unanswerable_is_passed_through(con):
    result = {"answerable": False, "answer": "The notes do not say.", "citations": []}
    r = ak.ask(con, "PL-900 exam fee", fake(result))
    assert r["answerable"] is False and r["unverified"] == 0


def test_log_omits_note_text(tmp_path, con):
    r = ak.ask(con, "PL-900 exam", fake({"answerable": True, "answer": "a", "citations": []}))
    log = tmp_path / "ask_log.jsonl"
    ak.append_log(log, {**r, "model": "m"})
    rec = json.loads(log.read_text(encoding="utf-8"))
    assert "text" not in rec["sources"][0] and rec["question"] == "PL-900 exam" and "timestamp_utc" in rec


def test_dry_run_cli_makes_no_api_call(tmp_path, con, monkeypatch, capsys):
    db = con.execute("PRAGMA database_list").fetchone()[2]
    monkeypatch.setattr(sys, "argv", ["ask", "PL-900 exam", "--db", db, "--dry-run", "--retrieval", "keyword"])
    ak.main()
    out = capsys.readouterr().out
    assert "PL-900" in out and "No API call was made" in out
