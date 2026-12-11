import sqlite3
import sys
from types import SimpleNamespace

import pytest

from gemini_note_review import ask as ak
from gemini_note_review import ask_benchmark as ab
from gemini_note_review import passages as ps
from gemini_note_review import retrieval_benchmark as rb
from gemini_note_review import search_index as si
from gemini_note_review import semantic as sm

CONCEPTS = [
    ["summar", "takeaway", "lesson", "note"],
    ["exam", "pl-900", "passed", "score"],
    ["watch", "anime", "shows", "entertainment"],
    ["monte", "simulation"],
]


def concept_vec(text):
    low = text.lower()
    return [float(sum(low.count(w) for w in g)) for g in CONCEPTS] + [0.01]


class FakeEmbedder:
    def __init__(self, name="fake:concepts"):
        self.name, self.doc_calls = name, 0

    def embed_documents(self, texts):
        self.doc_calls += len(texts)
        return [concept_vec(t) for t in texts]

    def embed_query(self, text):
        return concept_vec(text)


def long_pl900():
    filler = " ".join(f"Study detail {i} about the Power Platform exam topics and labs." for i in range(40))
    return (f"# PL-900\nIntro: I took the PL-900 exam.\n\n## Study plan\n{filler}\n\n## Labs\n{filler}\n\n"
            f"## Results\nI passed the exam with a score of 812 out of 1000.")


@pytest.fixture
def env(tmp_path):
    v = tmp_path / "vault"
    (v / "Inbox").mkdir(parents=True)
    (v / "Inbox" / "PL-900.md").write_text(long_pl900(), encoding="utf-8")
    (v / "Inbox" / "FYP Takeaways.md").write_text(
        "# Takeaways\nSummary of lessons. Key takeaway: write notes. Summary note, lessons learned, takeaway list.",
        encoding="utf-8")
    (v / "Inbox" / "Entertainment.md").write_text("Shows\nname - anime\n", encoding="utf-8")
    (v / "Inbox" / "Monte Carlo.md").write_text("Monte Carlo simulation of option prices.", encoding="utf-8")
    (v / "Inbox" / "Monte Carlo Simulation Plan.md").write_text("Plan for the simulation.", encoding="utf-8")
    db = tmp_path / "db.sqlite"
    si.build_index(v, db)
    index = sqlite3.connect(db)
    cache = sm.open_cache(tmp_path / "emb.sqlite")
    yield SimpleNamespace(v=v, db=db, index=index, cache=cache, tmp=tmp_path)
    index.close()
    cache.close()


def semantic_rankers(env):
    emb = FakeEmbedder()
    ps.ensure_passage_embeddings(env.index, env.cache, emb, log=lambda *_: None)
    return ps.make_passage_rankers(ps.PassageSemanticIndex(env.index, env.cache, emb), ak.question_to_query), emb


def test_build_creates_passages_and_stats(env):
    n_notes = env.index.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    n_pass = env.index.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    assert n_pass > n_notes                                       # the long note was split
    assert si.stats(env.index)["passages"] == n_pass
    assert env.index.execute("SELECT value FROM meta WHERE key='chunking'").fetchone()
    pl = env.index.execute("SELECT COUNT(*) FROM chunks c JOIN notes n ON n.id=c.note_id WHERE n.title='PL-900'").fetchone()[0]
    assert pl >= 5


def test_keyword_finds_passage_at_the_end_of_a_long_note(env):
    hits = ps.search_chunks(env.index, "score 812")
    assert hits[0]["title"] == "PL-900" and hits[0]["heading"] == "PL-900 > Results"
    sources = ps.gather_passages(env.index, "What score did I get?", k=3, with_links=False,
                                 rank_fn=lambda c, q, k: ps.search_chunks(c, "score 812", k))
    assert len(sources) == 1 and "score of 812" in sources[0]["text"] and sources[0]["chars"] < 600


def test_ask_sends_only_the_passage_and_verifies_quotes_against_it(env):
    rank = lambda c, q, k: ps.search_chunks(c, "score 812", k)  # noqa: E731
    gather = lambda c, q, k, links, mc: ps.gather_passages(c, q, k, links, rank)  # noqa: E731
    prompts = []

    def answerer(prompt):
        prompts.append(prompt)
        return {"answerable": True, "answer": "812 [1]", "citations": [
            {"source": 1, "quote": "passed the exam with a score of 812"},          # in the sent passage
            {"source": 1, "quote": "Study detail 3 about the Power Platform"}]}      # real note text, NOT in this passage

    r = ak.ask(env.index, "What score did I get?", answerer, k=3, gather_fn=gather)
    assert [c["verified"] for c in r["citations"]] == [True, False] and r["unverified"] == 1
    assert 'section="PL-900 > Results"' in prompts[0] and "Study detail 3" not in prompts[0]


def test_source_order_groups_notes_in_reading_order(env):
    rank = lambda c, q, k: ps.search_chunks(c, "exam", k)  # noqa: E731
    sources = ps.gather_passages(env.index, "exam", k=5, with_links=False, rank_fn=rank, per_note=3)
    ords = [s["ord"] for s in sources if s["title"] == "PL-900"]
    assert ords == sorted(ords) and [s["n"] for s in sources] == list(range(1, len(sources) + 1))


def test_diversify_caps_one_note_in_rank_order_without_spread():
    hits = [{"id": i, "note_id": 1} for i in range(6)] + [{"id": 10, "note_id": 2}, {"id": 11, "note_id": 3}]
    got = ps.diversify(hits, 5, per_note=2, spread=False)
    assert [h["id"] for h in got] == [0, 1, 10, 11]


def test_spread_takes_one_passage_per_note_before_second_passages():
    # a note with many strong passages must not push out short notes ranked just below it
    hits = [{"id": i, "note_id": 1} for i in range(5)] + [{"id": 10, "note_id": 2}, {"id": 11, "note_id": 3}]
    assert [h["id"] for h in ps.diversify(hits, 3, per_note=4)] == [0, 10, 11]
    assert [h["id"] for h in ps.diversify(hits, 5, per_note=4)] == [0, 10, 11, 1, 2]
    assert len(ps.diversify(hits, 20, per_note=2)) == 4                 # cap still holds when k is large


def test_named_note_keeps_depth_even_with_spread():
    hits = ([{"id": i, "note_id": 1, "via_title": True} for i in range(4)] +
            [{"id": 10, "note_id": 2}, {"id": 11, "note_id": 3}, {"id": 12, "note_id": 4}])
    got = ps.diversify(hits, 6, per_note=3)
    assert [h["id"] for h in got] == [0, 1, 2, 10, 11, 12]


def test_short_note_is_not_crowded_out_by_two_chatty_notes(env):
    """The 'What should I watch next?' failure: two notes with many matching passages took 5 of 6 slots."""
    for name in ("Chatty A", "Chatty B"):
        sections = "\n\n".join(f"## Part {i}\n" + "Watch what should I watch next? " * 25 for i in range(5))
        (env.v / "Inbox" / f"{name}.md").write_text(f"# {name}\n{sections}", encoding="utf-8")
    si.build_index(env.v, env.db)
    con = sqlite3.connect(env.db)
    # ranked: the chatty notes' passages first, the right short note just below them (as in the real run)
    rank = lambda c, q, k: ps.search_chunks(c, "watch", k) + ps.search_chunks(c, "anime", k)  # noqa: E731
    spread = ps.gather_passages(con, "What should I watch next?", k=6, with_links=False, rank_fn=rank)
    plain = ps.gather_passages(con, "What should I watch next?", k=6, with_links=False, rank_fn=rank, spread=False)
    assert "Entertainment" in {s["title"] for s in spread}
    assert {s["title"] for s in plain} <= {"Chatty A", "Chatty B", "Entertainment"} and \
        sum(s["title"].startswith("Chatty") for s in plain) >= 5
    con.close()


# ------------------------------------------------------------------ naming a note
def test_mentioned_notes_boundaries_and_nesting(env):
    names = lambda q: [n["title"] for n in ps.mentioned_notes(env.index, q)]  # noqa: E731
    assert names("Summarize my PL-900 note") == ["PL-900"]
    assert names("what is in pl-9001?") == []                                  # not a whole-word match
    assert names("Tell me about Monte Carlo Simulation Plan") == ["Monte Carlo Simulation Plan"]
    assert names("monte carlo please") == ["Monte Carlo"]


def test_chinese_title_matches_by_containment(tmp_path):
    v = tmp_path / "v"
    v.mkdir()
    (v / "富爸爸，穷爸爸 概要.md").write_text("资产与负债。", encoding="utf-8")
    si.build_index(v, tmp_path / "d.sqlite")
    con = sqlite3.connect(tmp_path / "d.sqlite")
    assert [n["title"] for n in ps.mentioned_notes(con, "总结一下富爸爸，穷爸爸 概要这篇")] == ["富爸爸，穷爸爸 概要"]


def test_title_promotion_fixes_lookup_by_name(env):
    rankers, _ = semantic_rankers(env)
    q = "Summarize my PL-900 note"
    plain = rankers["hybrid-top2"](env.index, q, 6)
    titled = rankers["hybrid-title"](env.index, q, 6)
    assert plain[0]["title"] == "FYP Takeaways"                  # the failure you saw: instruction words win
    assert titled[0]["title"] == "PL-900" and titled[0]["ord"] == 0   # naming the note puts it, opening first, in front
    assert titled[0]["via_title"] and sum(1 for h in titled if h.get("via_title")) <= ps.PER_NOTE
    sent = ps.diversify(titled, 6)
    assert sum(h["title"] == "PL-900" for h in sent) <= ps.PER_NOTE      # the cap holds after selection


def test_title_promotion_does_nothing_when_no_note_is_named(env):
    rankers, _ = semantic_rankers(env)
    q = "What should I watch next?"
    assert rankers["hybrid-title"](env.index, q, 5) == rankers["hybrid-top2"](env.index, q, 5)


def test_title_promotion_keeps_best_matching_passage_of_named_note(env):
    rankers, _ = semantic_rankers(env)
    got = rankers["hybrid-title"](env.index, "In my PL-900 note, what score did I get?", 6)
    pl = [h for h in got if h["title"] == "PL-900"]
    assert any(h["heading"] == "PL-900 > Results" for h in pl)


# ------------------------------------------------------------------ vectors
def test_passage_embeddings_cached_per_model_and_missing_detected(env):
    emb = FakeEmbedder()
    n = env.index.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    with pytest.raises(RuntimeError, match="no fake:concepts vector"):
        ps.PassageSemanticIndex(env.index, env.cache, emb)
    r1 = ps.ensure_passage_embeddings(env.index, env.cache, emb, log=lambda *_: None)
    assert r1["passages"] == n and r1["embedded_now"] > 0
    calls = emb.doc_calls
    assert ps.ensure_passage_embeddings(env.index, env.cache, emb, log=lambda *_: None)["embedded_now"] == 0
    assert emb.doc_calls == calls
    other = FakeEmbedder("fake:other")
    assert ps.ensure_passage_embeddings(env.index, env.cache, other, log=lambda *_: None)["embedded_now"] > 0


def test_semantic_passage_ranking_returns_passage_hits(env):
    rankers, _ = semantic_rankers(env)
    top = rankers["semantic"](env.index, "What should I watch next?", 2)[0]
    assert top["title"] == "Entertainment" and {"note_id", "heading", "ord"} <= set(top)


def test_note_view_collapses_to_distinct_notes(env):
    rankers, _ = semantic_rankers(env)
    notes = ps.note_view(rankers["hybrid-title"])(env.index, "my PL-900 exam", 5)
    ids = [n["id"] for n in notes]
    assert len(ids) == len(set(ids)) and notes[0]["title"] == "PL-900"
    assert "heading" not in notes[0]


# ------------------------------------------------------------------ wiring
def test_resolve_unit_falls_back_for_old_index(env):
    assert ps.resolve_unit(env.index, "auto") == "passage"
    old = sqlite3.connect(":memory:")
    old.execute("CREATE TABLE notes(id)")
    assert ps.resolve_unit(old, "auto") == "note"
    with pytest.raises(RuntimeError, match="Rebuild"):
        ps.resolve_unit(old, "passage")


def test_build_gatherer_keyword_passages_and_note_unit(env):
    gather, why, unit, emb = ps.build_gatherer(env.index, env.db, "auto", "keyword")
    assert unit == "passage" and emb is None and "passage" in why
    assert gather(env.index, "score 812", 3, False, 0)[0]["heading"] == "PL-900 > Results"
    g2, why2, unit2, _ = ps.build_gatherer(env.index, env.db, "note", "keyword")
    assert unit2 == "note" and g2(env.index, "anime", 2, False, 6000)[0]["title"] == "Entertainment"
    with pytest.raises(ValueError):
        ps.build_gatherer(env.index, env.db, "note", "hybrid-title")


def test_prompt_marks_section_only_for_passages():
    s = [{"n": 1, "title": "T", "path": "p.md", "text": "x", "heading": "A > B"},
         {"n": 2, "title": "U", "path": "q.md", "text": "y"}]
    p = ak.build_prompt("q?", s)
    assert '<SOURCE n="1" title="T" path="p.md" section="A > B">' in p and '<SOURCE n="2" title="U" path="q.md">' in p


def test_ask_dry_run_lists_passages(env, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ask", "score 812", "--db", str(env.db), "--dry-run", "-k", "2", "--retrieval", "keyword"])
    ak.main()
    out = capsys.readouterr().out
    assert "PL-900 > Results" in out and "No API call was made" in out and "truncated" not in out


def test_ask_dry_run_on_old_index_still_works(env, tmp_path, monkeypatch, capsys):
    old = tmp_path / "old.sqlite"
    src = sqlite3.connect(env.db)
    dst = sqlite3.connect(old)
    src.backup(dst)
    for t in ("chunks", "chunks_fts"):
        dst.execute(f"DROP TABLE {t}")
    dst.commit()
    dst.close()
    monkeypatch.setattr(sys, "argv", ["ask", "anime", "--db", str(old), "--dry-run", "--retrieval", "keyword"])
    ak.main()
    assert "Entertainment" in capsys.readouterr().out


def test_ask_benchmark_runs_on_passages_and_reports_sections(env):
    gather, why, _, _ = ps.build_gatherer(env.index, env.db, "passage", "keyword")
    qs = [{"q": "score 812", "sources": ["PL-900.md"], "expected_paths": {"Inbox/PL-900.md"}}]

    def answerer(prompt):
        return {"answerable": True, "answer": "812 [1]", "citations": [{"source": 1, "quote": "score of 812 out of 1000"}]}

    entries = ab.run_questions(env.index, qs, gather_fn=gather, why=why, get_answerer=lambda: answerer, model="m",
                               cache_dir=env.tmp / "cache", k=3, delay=0, log=lambda *_: None)
    s = ab.score(entries, {"score 812": {"Inbox/PL-900.md"}})
    assert s["successes"] == 1 and entries[0]["sent"] == ["Inbox/PL-900.md"]
    assert entries[0]["sent_sections"] == ["PL-900 > PL-900 > Results"] or "Results" in entries[0]["sent_sections"][0]


def test_retrieval_benchmark_scores_passage_strategies(env):
    rankers, _ = semantic_rankers(env)
    qs = [{"q": "Summarize my PL-900 note", "sources": ["PL-900.md"], "expected_paths": {"Inbox/PL-900.md"}}]
    res = rb.evaluate(env.index, qs, {"passage hybrid-top2": ps.note_view(rankers["hybrid-top2"]),
                                      "passage hybrid-title": ps.note_view(rankers["hybrid-title"])})
    assert res["strategies"]["passage hybrid-title"]["hit"][1] == 1.0
    assert res["strategies"]["passage hybrid-title"]["mrr"] >= res["strategies"]["passage hybrid-top2"]["mrr"]


# ------------------------------------------------------------------ excluding notes from the index
def test_exclude_keeps_notes_out_of_every_table(env):
    r = si.build_index(env.v, env.db, exclude=["fyp *", "inbox/monte carlo.md"])
    assert sorted(r["excluded"]) == ["Inbox/FYP Takeaways.md", "Inbox/Monte Carlo.md"]
    con = sqlite3.connect(env.db)
    titles = {t for (t,) in con.execute("SELECT title FROM notes")}
    assert "FYP Takeaways" not in titles and "Monte Carlo" not in titles and "Monte Carlo Simulation Plan" in titles
    assert con.execute("SELECT COUNT(*) FROM chunks c LEFT JOIN notes n ON n.id=c.note_id WHERE n.id IS NULL").fetchone()[0] == 0
    assert si.search(con, "takeaway")["hits"] == [] and ps.search_chunks(con, "takeaway") == []
    assert con.execute("SELECT value FROM meta WHERE key='excluded'").fetchone()[0].count("FYP") == 1
    con.close()


def test_exclude_matches_by_name_without_extension_and_ignores_case():
    assert si.is_excluded("Inbox/Second Brain Journey.md", ["second brain journey"])
    assert si.is_excluded("Inbox/Second Brain Journey.md", ["Second Brain *"])
    assert si.is_excluded("Inbox/Second Brain Journey.md", ["inbox/second brain journey.md"])
    assert not si.is_excluded("Inbox/Second Brain Journey.md", ["Journey"])


def test_exclude_cli_reports_what_was_left_out(env, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["si", "--db", str(tmp_path / "x.sqlite"), "build", "--vault", str(env.v),
                                      "--exclude", "FYP Takeaways", "--exclude", "nothing like this"])
    si.main()
    out = capsys.readouterr().out
    assert "Excluded 1 note(s): Inbox/FYP Takeaways.md" in out


# ------------------------------------------------------------------ citation check ignores markdown decoration
def test_markdown_decoration_does_not_fail_a_real_quote():
    src = [{"n": 1, "path": "j.md", "title": "J", "text":
            "**Diagnosing the PL-900 failure.** My first suspicion was clutter (5 notes sent).\n"
            "- **Social Media Investigation:** Leverage tools like `whopostedwhat.com` for [[Facebook]].\n"
            "1. Ordered item with ==highlight=="}]
    result = {"citations": [
        {"source": 1, "quote": "Diagnosing the PL-900 failure. My first suspicion was clutter (5 notes sent)."},
        {"source": 1, "quote": "Social Media Investigation: Leverage tools like whopostedwhat.com for Facebook."},
        {"source": 1, "quote": "**Diagnosing the PL-900 failure.** My first"},
        {"source": 1, "quote": "Ordered item with highlight"}]}
    assert all(c["verified"] for c in ak.verify_citations(result, src))


def test_changed_words_still_fail_the_citation_check():
    src = [{"n": 1, "path": "j.md", "title": "J", "text": "**I passed** the exam with a score of 812."}]
    bad = {"citations": [{"source": 1, "quote": "I passed the exam with a score of 821."},
                         {"source": 1, "quote": "I failed the exam with a score of 812."}]}
    assert not any(c["verified"] for c in ak.verify_citations(bad, src))
