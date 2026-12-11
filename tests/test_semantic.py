import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from gemini_note_review import ask as ak
from gemini_note_review import retrieval_benchmark as rb
from gemini_note_review import search_index as si
from gemini_note_review import semantic as sm
from gemini_note_review.embedders import GeminiEmbedder, OllamaEmbedder, l2_normalise

CONCEPTS = [
    ["watch", "shows", "anime", "entertainment", "series", "movie"],
    ["book", "read", "dune"],
    ["exam", "passed", "pl-900"],
    ["资产", "负债", "financial", "money"],
]


def concept_vec(text):
    low = text.lower()
    v = [float(sum(low.count(w) for w in group)) for group in CONCEPTS]
    return v + [0.01]  # never an all-zero vector


class FakeEmbedder:
    """Stand-in for a real model: texts about the same concept get similar vectors."""
    def __init__(self, name="fake:concepts"):
        self.name, self.doc_calls, self.query_calls = name, 0, 0

    def embed_documents(self, texts):
        self.doc_calls += len(texts)
        return [concept_vec(t) for t in texts]

    def embed_query(self, text):
        self.query_calls += 1
        return concept_vec(text)


@pytest.fixture
def env(tmp_path):
    v = tmp_path / "vault"
    (v / "Inbox").mkdir(parents=True)
    (v / "Inbox" / "Entertainment.md").write_text("Shows\nname - anime\n", encoding="utf-8")
    (v / "Inbox" / "PL-900.md").write_text("Passed the exam in March.", encoding="utf-8")
    (v / "Inbox" / "Read List.md").write_text("Books: Dune", encoding="utf-8")
    (v / "Inbox" / "富爸爸，穷爸爸 概要.md").write_text("资产与负债。", encoding="utf-8")
    db = tmp_path / "db.sqlite"
    si.build_index(v, db)
    index = sqlite3.connect(db)
    cache = sm.open_cache(tmp_path / "emb.sqlite")
    yield SimpleNamespace(v=v, db=db, index=index, cache=cache, tmp=tmp_path)
    index.close()
    cache.close()


def titles(hits):
    return [h["title"] for h in hits]


# ------------------------------------------------------------------ vectors and cache
def test_normalise_and_pack_roundtrip():
    v = l2_normalise([3.0, 4.0])
    assert v == pytest.approx([0.6, 0.8])
    assert sm.unpack(sm.pack([3.0, 4.0])) == pytest.approx([0.6, 0.8])


def test_ensure_embeddings_is_cached_and_per_model(env):
    emb = FakeEmbedder()
    r1 = sm.ensure_embeddings(env.index, env.cache, emb, log=lambda *_: None)
    assert r1["embedded_now"] == 4 and emb.doc_calls == 4
    r2 = sm.ensure_embeddings(env.index, env.cache, emb, log=lambda *_: None)
    assert r2["embedded_now"] == 0 and emb.doc_calls == 4          # nothing re-embedded
    other = FakeEmbedder("fake:other")                              # a different model gets its own vectors
    assert sm.ensure_embeddings(env.index, env.cache, other, log=lambda *_: None)["embedded_now"] == 4


def test_only_changed_note_is_reembedded_after_rebuild(env):
    emb = FakeEmbedder()
    sm.ensure_embeddings(env.index, env.cache, emb, log=lambda *_: None)
    (env.v / "Inbox" / "Read List.md").write_text("Books: Dune, Emma", encoding="utf-8")
    si.build_index(env.v, env.db)                                   # index rebuilt; vector cache survives
    index = sqlite3.connect(env.db)
    r = sm.ensure_embeddings(index, env.cache, emb, log=lambda *_: None)
    assert r["embedded_now"] == 1 and r["already_cached"] == 3
    index.close()


def test_batches_saved_incrementally(env):
    emb = FakeEmbedder()
    sm.ensure_embeddings(env.index, env.cache, emb, batch=2, log=lambda *_: None)
    assert env.cache.execute("SELECT COUNT(*) FROM doc_vectors").fetchone()[0] == 4


# ------------------------------------------------------------------ ranking
def build(env, emb=None):
    emb = emb or FakeEmbedder()
    sm.ensure_embeddings(env.index, env.cache, emb, log=lambda *_: None)
    return emb, sm.SemanticIndex(env.index, env.cache, emb)


def test_semantic_finds_note_that_keywords_miss(env):
    emb, sem = build(env)
    q = "What should I watch next?"
    assert si.search(env.index, ak.question_to_query(q))["hits"] == []         # keyword: nothing
    assert titles(sem.rank(q, 3))[0] == "Entertainment"                         # meaning: found


def test_cross_language_match(env):
    _, sem = build(env)
    assert titles(sem.rank("Any financial advice or money tips?", 1)) == ["富爸爸，穷爸爸 概要"]   # English question, Chinese note


def test_query_vector_cached(env):
    emb, sem = build(env)
    sem.rank("watch something", 2)
    sem.rank("watch something", 2)
    assert emb.query_calls == 1


def test_missing_vectors_gives_helpful_error(env):
    with pytest.raises(RuntimeError, match="sync|build them first"):
        sm.SemanticIndex(env.index, env.cache, FakeEmbedder())


def test_rrf_fuse_prefers_notes_ranked_well_by_both():
    a = [{"id": 1}, {"id": 2}, {"id": 3}]
    b = [{"id": 2}, {"id": 4}, {"id": 5}]
    fused = sm.rrf_fuse([a, b])
    assert [h["id"] for h in fused][0] == 2                       # high in both lists beats first in only one
    assert {h["id"] for h in fused} == {1, 2, 3, 4, 5}


def test_hybrid_keeps_exact_matches_and_adds_semantic_ones(env):
    _, sem = build(env)
    rankers = sm.make_rankers(env.index, sem, ak.question_to_query)
    assert titles(rankers["hybrid"](env.index, "What did I write about the PL-900 exam?", 3))[0] == "PL-900"
    assert titles(rankers["hybrid"](env.index, "What should I watch next?", 3))[0] == "Entertainment"


# ------------------------------------------------------------------ plugging into ask and the benchmark
def test_ask_uses_given_ranker_and_labels_source(env):
    _, sem = build(env)
    rank = sm.make_rankers(env.index, sem, ak.question_to_query)["semantic"]
    sources = ak.gather_sources(env.index, "What should I watch next?", k=1, rank_fn=rank, why="semantic match")
    assert sources[0]["title"] == "Entertainment" and sources[0]["why"] == "semantic match"


def test_benchmark_scores_semantic_above_keyword(env):
    _, sem = build(env)
    qs = [{"q": "What should I watch next?", "sources": ["Entertainment.md"]},
          {"q": "What did I write about the PL-900 exam?", "sources": ["PL-900.md"]}]
    rb.resolve_sources(env.index, qs)
    strategies = {"keyword": rb.keyword_strategy, **sm.make_rankers(env.index, sem, ak.question_to_query)}
    res = rb.evaluate(env.index, qs, strategies)["strategies"]
    assert res["keyword"]["hit"][3] == 0.5
    assert res["semantic"]["hit"][1] == 1.0 and res["hybrid"]["hit"][1] == 1.0


# ------------------------------------------------------------------ Ollama over real HTTP (local fake server)
class _Handler(BaseHTTPRequestHandler):
    calls = []
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.calls.append(body)
        if body["model"] == "missing-model":
            self.send_response(404); self.end_headers(); self.wfile.write(b'{"error":"model not found"}'); return
        out = json.dumps({"embeddings": [concept_vec(t) for t in body["input"]]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)
    def log_message(self, *a):
        pass


@pytest.fixture
def ollama_server():
    _Handler.calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{server.server_address[1]}"       # written without http://, like OLLAMA_HOST often is
    server.shutdown()


def test_ollama_embedder_batches_and_returns_vectors(ollama_server):
    emb = OllamaEmbedder("bge-m3", ollama_server)
    vecs = emb.embed_documents(["watch anime", "read a book", "x"] * 7, batch=8)   # 21 texts -> 3 requests
    assert len(vecs) == 21 and len(_Handler.calls) == 3
    assert _Handler.calls[0]["model"] == "bge-m3" and _Handler.calls[0]["truncate"] is True
    assert emb.embed_query("watch")[0] == 1.0 and emb.name == "ollama:bge-m3"


def test_ollama_missing_model_message(ollama_server):
    with pytest.raises(RuntimeError, match="ollama pull missing-model"):
        OllamaEmbedder("missing-model", ollama_server).embed_query("x")


def test_ollama_not_running_message():
    with pytest.raises(RuntimeError, match="Is the Ollama app running"):
        OllamaEmbedder("bge-m3", "127.0.0.1:1", timeout=2).embed_query("x")


def test_ollama_end_to_end_through_ensure(env, ollama_server):
    emb = OllamaEmbedder("bge-m3", ollama_server)
    sm.ensure_embeddings(env.index, env.cache, emb, log=lambda *_: None)
    sem = sm.SemanticIndex(env.index, env.cache, emb)
    assert titles(sem.rank("What should I watch next?", 1)) == ["Entertainment"]


# ------------------------------------------------------------------ Gemini backend (fake client)
def test_gemini_embedder_uses_task_types_and_dimensions():
    calls = []

    class FakeModels:
        def embed_content(self, model, contents, config):
            calls.append((model, list(contents), config))
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0]) for _ in contents])

    types = SimpleNamespace(EmbedContentConfig=lambda **kw: SimpleNamespace(**kw))
    emb = GeminiEmbedder(SimpleNamespace(models=FakeModels()), types, dims=768, pause=0)
    emb.embed_documents(["a", "b"])
    emb.embed_query("q")
    assert calls[0][2].task_type == "RETRIEVAL_DOCUMENT" and calls[0][2].output_dimensionality == 768
    assert calls[1][2].task_type == "RETRIEVAL_QUERY" and emb.name == "gemini:gemini-embedding-001:768"
