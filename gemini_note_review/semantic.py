"""Semantic (meaning-based) search and hybrid search, on top of the keyword index.

How it fits together
--------------------
  search_index.py   notes + keyword (FTS5) index + links      -> second_brain.db   (rebuilt any time)
  embedders.py      text -> vector, via Ollama or Gemini
  semantic.py       stores vectors in a CACHE file, ranks notes by similarity, fuses with keywords

The vector cache (embeddings.sqlite, beside the index) is separate from the index on purpose:
rebuilding the index never throws vectors away. Vectors are keyed by a hash of the exact text
that was embedded plus the model name, so a note is re-embedded only when its text or title
changes, and a model switch simply adds a second set of vectors.

Hybrid = Reciprocal Rank Fusion: each method ranks the notes; a note scores 1/(60+rank) from
each ranking and the scores are added. It combines RANKS, never raw scores, because scores
from different methods (and different embedding models) are not comparable.
"""
from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
from array import array
from pathlib import Path
from typing import Any, Callable

from .embedders import l2_normalise, make_embedder
from .search_index import db_default, open_db, search

EMBED_CHARS = 6000
RRF_K = 60

CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS doc_vectors(
    text_hash TEXT, model TEXT, dim INTEGER, vec BLOB, PRIMARY KEY(text_hash, model));
CREATE TABLE IF NOT EXISTS query_vectors(
    text_hash TEXT, model TEXT, dim INTEGER, vec BLOB, PRIMARY KEY(text_hash, model));
"""


def embed_text(title: str, body: str) -> str:
    """The title is part of the text: a short note like 'name - anime' needs 'Entertainment' to mean something."""
    return f"{title}\n{body}"[:EMBED_CHARS]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pack(vec: list[float]) -> bytes:
    return array("f", l2_normalise(vec)).tobytes()


def unpack(blob: bytes) -> list[float]:
    a = array("f")
    a.frombytes(blob)
    return list(a)


def open_cache(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(CACHE_SCHEMA)
    return con


def default_cache_path(db: Path) -> Path:
    return db.expanduser().resolve().parent / "embeddings.sqlite"


# ---------------------------------------------------------------- building vectors
def _embed_missing(cache: sqlite3.Connection, embedder: Any, texts: list[str], unit: str,
                   batch: int, log: Callable[[str], None]) -> int:
    """Embed the texts that have no vector yet for this model; saves after each batch. Returns how many."""
    have = {h for (h,) in cache.execute("SELECT text_hash FROM doc_vectors WHERE model=?", (embedder.name,))}
    todo: dict[str, str] = {}
    for text in texts:
        h = text_hash(text)
        if h not in have and h not in todo:
            todo[h] = text
    items = list(todo.items())
    batch = min(batch, getattr(embedder, "batch", batch))  # smaller steps on slow machines, saved each time
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        vectors = embedder.embed_documents([t for _, t in chunk])
        cache.executemany("INSERT OR REPLACE INTO doc_vectors VALUES (?,?,?,?)",
                          [(h, embedder.name, len(v), pack(v)) for (h, _), v in zip(chunk, vectors)])
        cache.commit()
        log(f"  embedded {min(i + batch, len(items))}/{len(items)} {unit} with {embedder.name}")
    return len(items)


def ensure_embeddings(index: sqlite3.Connection, cache: sqlite3.Connection, embedder: Any,
                      batch: int = 16, log: Callable[[str], None] = print) -> dict[str, int]:
    """Embed every note that has no vector yet for this model. Resumable: saves after each batch."""
    notes = index.execute("SELECT title, body FROM notes ORDER BY id").fetchall()
    done = _embed_missing(cache, embedder, [embed_text(t, b) for t, b in notes], "notes", batch, log)
    return {"notes": len(notes), "embedded_now": done, "already_cached": len(notes) - done}


# ---------------------------------------------------------------- ranking
class SemanticIndex:
    """All note vectors for ONE model, loaded once. Compares a question with every note."""

    def __init__(self, index: sqlite3.Connection, cache: sqlite3.Connection, embedder: Any):
        self.embedder, self.cache = embedder, cache
        rows = {h: (d, b) for h, d, b in cache.execute(
            "SELECT text_hash, dim, vec FROM doc_vectors WHERE model=?", (embedder.name,))}
        self.items: list[dict[str, Any]] = []
        missing = []
        for nid, path, title, para, body in index.execute("SELECT id, path, title, para, body FROM notes ORDER BY id"):
            hit = rows.get(text_hash(embed_text(title, body)))
            if hit is None:
                missing.append(path)
                continue
            self.items.append({"id": nid, "path": path, "title": title, "para": para, "vec": unpack(hit[1])})
        if missing:
            raise RuntimeError(
                f"{len(missing)} note(s) have no {embedder.name} vector yet (for example {missing[0]}). "
                "Build them first:  python -m gemini_note_review.sync")
        self.dim = len(self.items[0]["vec"]) if self.items else 0

    def query_vector(self, question: str) -> list[float]:
        h = text_hash(question)
        row = self.cache.execute("SELECT vec FROM query_vectors WHERE text_hash=? AND model=?",
                                 (h, self.embedder.name)).fetchone()
        if row:
            return unpack(row[0])
        vec = self.embedder.embed_query(question)
        self.cache.execute("INSERT OR REPLACE INTO query_vectors VALUES (?,?,?,?)",
                           (h, self.embedder.name, len(vec), pack(vec)))
        self.cache.commit()
        return l2_normalise(vec)

    def rank(self, question: str, k: int = 5) -> list[dict[str, Any]]:
        q = self.query_vector(question)
        if self.items and len(q) != self.dim:
            raise RuntimeError(f"Vector size mismatch ({len(q)} vs {self.dim}): rebuild vectors for {self.embedder.name}.")
        scored = sorted(((sum(a * b for a, b in zip(q, it["vec"])), it) for it in self.items),
                        key=lambda p: -p[0])[:k]
        return [{"id": it["id"], "path": it["path"], "title": it["title"], "para": it["para"],
                 "score": round(s, 4)} for s, it in scored]


def rrf_fuse(rankings: list[list[dict[str, Any]]], k: int = RRF_K) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion over rankings of dicts that carry an 'id'."""
    score: dict[int, float] = {}
    keep: dict[int, dict[str, Any]] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            score[hit["id"]] = score.get(hit["id"], 0.0) + 1.0 / (k + rank)
            keep.setdefault(hit["id"], hit)
    return [{**keep[i], "score": round(s, 5)} for i, s in sorted(score.items(), key=lambda p: -p[1])]


def guarded_fuse(rankings: list[list[dict[str, Any]]], guarantee: int = 2, k: int = RRF_K) -> list[dict[str, Any]]:
    """RRF, except every method's top `guarantee` notes are kept ahead of the rest.

    Plain RRF lets several mediocre notes, each listed by BOTH methods, outscore one note that
    a single method is very sure about. Guaranteeing each method's best picks a place means a
    strong keyword hit (an exact ID) and a strong semantic hit (a paraphrase) both survive."""
    fused = rrf_fuse(rankings, k)
    protected = {h["id"] for ranking in rankings for h in ranking[:guarantee]}
    return [h for h in fused if h["id"] in protected] + [h for h in fused if h["id"] not in protected]


def make_rankers(index: sqlite3.Connection, sem: SemanticIndex, keyword_query: Callable[[str], str],
                 depth: int = 20) -> dict[str, Callable[[sqlite3.Connection, str, int], list[dict[str, Any]]]]:
    """Strategy functions (con, question, k) -> ranked notes, for `ask` and the benchmark."""

    def semantic(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
        return sem.rank(question, k)

    def hybrid(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
        kw = search(con, keyword_query(question), limit=depth)["hits"]
        return rrf_fuse([kw, sem.rank(question, depth)])[:k]

    def hybrid_top2(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
        kw = search(con, keyword_query(question), limit=depth)["hits"]
        return guarded_fuse([kw, sem.rank(question, depth)], guarantee=2)[:k]

    return {"semantic": semantic, "hybrid": hybrid, "hybrid-top2": hybrid_top2}


def build_ranker(retrieval: str, index: sqlite3.Connection, db: Path, embedder_kind: str = "ollama",
                 embed_model: str | None = None, cache_path: Path | None = None, ensure: bool = False,
                 log: Callable[[str], None] = print):
    """Returns (rank_fn, label, embedder_name). rank_fn is None for plain keyword search."""
    if retrieval == "keyword":
        return None, "keyword match", None
    from .ask import question_to_query  # lazy: ask imports this module's siblings

    embedder = make_embedder(embedder_kind, embed_model)
    cache = open_cache(cache_path or default_cache_path(db))
    if ensure:
        ensure_embeddings(index, cache, embedder, log=log)
    sem = SemanticIndex(index, cache, embedder)
    return make_rankers(index, sem, question_to_query)[retrieval], f"{retrieval} match ({embedder.name})", embedder.name


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="semantic", description="Meaning-based search over the vault index.")
    p.add_argument("--db", type=Path, default=db_default())
    p.add_argument("--cache", type=Path, help="Vector cache file (default: embeddings.sqlite beside the index).")
    p.add_argument("--embedder", choices=["ollama", "gemini"], default="ollama")
    p.add_argument("--model", help="Embedding model name (default: bge-m3 for ollama, gemini-embedding-001 for gemini).")
    p.add_argument("--host", help="Ollama address (default: OLLAMA_HOST or http://localhost:11434).")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="Embed every note that has no vector yet for this model.")
    s = sub.add_parser("search", help="Look at what semantic or hybrid search returns.")
    s.add_argument("query")
    s.add_argument("--mode", choices=["semantic", "hybrid", "hybrid-top2"], default="hybrid-top2")
    s.add_argument("--limit", type=int, default=5)
    return p


def main() -> None:
    from .ask import question_to_query  # imported here to keep module imports one-directional

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_parser().parse_args()
    try:
        index = open_db(args.db.expanduser())
        cache = open_cache(args.cache or default_cache_path(args.db))
        embedder = make_embedder(args.embedder, args.model, args.host)
        if args.cmd == "build":
            r = ensure_embeddings(index, cache, embedder)
            print(f"{embedder.name}: {r['embedded_now']} embedded now, {r['already_cached']} already cached "
                  f"({r['notes']} notes).")
            from .passages import ensure_passage_embeddings, has_chunks
            if has_chunks(index):
                p = ensure_passage_embeddings(index, cache, embedder)
                print(f"{embedder.name}: {p['embedded_now']} passages embedded now, {p['already_cached']} already "
                      f"cached ({p['passages']} passages).")
            else:
                print("This index has no passages yet. Rebuild it with search_index build to enable passage search.")
            return
        sem = SemanticIndex(index, cache, embedder)
        hits = make_rankers(index, sem, question_to_query)[args.mode](index, args.query, args.limit)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Failed: {exc}") from exc
    for i, h in enumerate(hits, start=1):
        print(f"{i}. {h['title']}  ({h['path']})  score {h['score']}")


if __name__ == "__main__":
    main()
