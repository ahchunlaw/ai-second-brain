"""Passage-level retrieval: find the right PARTS of notes, not just the right notes.

A passage is a heading-sized piece of a note (see chunking.py). Searching passages means:
  * a long note is no longer one blurry vector, and nothing is cut off at a size limit;
  * the model is sent only the passages that matter, so there is less clutter;
  * the note title and heading are part of every passage's text, so a passage still "knows"
    which note it belongs to.

Strategies (all return passages, best first)
--------------------------------------------
  keyword       FTS5 over passages (title, heading, text)
  semantic      embedding similarity over passages
  hybrid        keyword + semantic, Reciprocal Rank Fusion
  hybrid-top2   hybrid, but each method's best two passages are guaranteed a place
  hybrid-title  hybrid-top2, then: if the question names a note ("summarize my PL-900 note"),
                that note's passages are moved to the front (its opening passage first, then
                its best-matching ones). Naming a note is the strongest signal a question has.

Passage hits are dicts with `id` (the PASSAGE id), `note_id`, `path`, `title`, `para`,
`heading`, `ord`, `score`. Because they carry `id`, the fusion helpers in semantic.py work
on them unchanged.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable

from .ask import gather_sources, question_to_query
from .chunking import embed_text as passage_embed_text
from .embedders import make_embedder
from .search_index import (CJK_RE, _has_table, _quote, cjk_bigrams, db_default, expand_links, fts_or_terms, nfc,
                           open_db, query_terms)
from .semantic import (SemanticIndex, _embed_missing, default_cache_path, guarded_fuse, open_cache, rrf_fuse,
                       text_hash, unpack)

DEPTH = 30
PER_NOTE = 4
PASSAGE_RETRIEVALS = ["keyword", "semantic", "hybrid", "hybrid-top2", "hybrid-title"]

RankFn = Callable[[sqlite3.Connection, str, int], list[dict[str, Any]]]
GatherFn = Callable[[sqlite3.Connection, str, int, bool, int], list[dict[str, Any]]]


def has_chunks(con: sqlite3.Connection) -> bool:
    return _has_table(con, "chunks") and con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 0


# ---------------------------------------------------------------- reading passages
def _meta(con: sqlite3.Connection, ids: list[int]) -> dict[int, dict[str, Any]]:
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    rows = con.execute(
        f"SELECT c.id, c.note_id, c.ord, c.heading, c.text, n.path, n.title, n.para "
        f"FROM chunks c JOIN notes n ON n.id = c.note_id WHERE c.id IN ({marks})", ids)
    return {r[0]: {"id": r[0], "note_id": r[1], "ord": r[2], "heading": r[3], "text": r[4],
                   "path": r[5], "title": r[6], "para": r[7]} for r in rows}


def _hit(m: dict[str, Any], score: float = 0.0) -> dict[str, Any]:
    return {"id": m["id"], "note_id": m["note_id"], "path": m["path"], "title": m["title"], "para": m["para"],
            "heading": m["heading"], "ord": m["ord"], "score": round(score, 4)}


# ---------------------------------------------------------------- keyword search over passages
def _scan_chunks(con: sqlite3.Connection, terms: list[str], mode: str) -> list[tuple[int, float]]:
    hits = []
    low_terms = [t.lower() for t in terms]
    for cid, title, heading, text in con.execute(
            "SELECT c.id, n.title, c.heading, c.text FROM chunks c JOIN notes n ON n.id = c.note_id"):
        t, h, b = title.lower(), heading.lower(), text.lower()
        counts = [t.count(x) * 3 + h.count(x) * 2 + b.count(x) for x in low_terms]
        if (mode == "all" and all(counts)) or (mode == "any" and any(counts)):
            hits.append((cid, float(sum(counts))))
    return sorted(hits, key=lambda h: -h[1])


def _fts_chunks(con: sqlite3.Connection, terms: list[str], mode: str) -> list[tuple[int, float]]:
    expr = (" OR " if mode == "any" else " ").join(_quote(t) for t in terms)
    rows = con.execute("SELECT rowid, bm25(chunks_fts, 5.0, 3.0, 1.0) FROM chunks_fts "
                       "WHERE chunks_fts MATCH ? ORDER BY 2", (expr,)).fetchall()
    return [(rid, -score) for rid, score in rows]


def search_chunks(con: sqlite3.Connection, query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Same matching ladder as note search (all words, any word, Chinese bigram scan), over passages."""
    terms = query_terms(query)
    if not terms:
        return []
    has_short = any(len(t) < 3 for t in terms)
    raw = _scan_chunks(con, terms, "all") if has_short else _fts_chunks(con, terms, "all")
    if not raw:
        usable = fts_or_terms(terms)
        raw = _fts_chunks(con, usable, "any") if usable else _scan_chunks(con, terms, "any")
        if not raw:
            pairs = cjk_bigrams(terms)
            if pairs:
                raw = _scan_chunks(con, pairs, "any")
    top = raw[:limit]
    meta = _meta(con, [cid for cid, _ in top])
    return [_hit(meta[cid], score) for cid, score in top]


# ---------------------------------------------------------------- meaning-based search over passages
def ensure_passage_embeddings(index: sqlite3.Connection, cache: sqlite3.Connection, embedder: Any,
                              batch: int = 16, log: Callable[[str], None] = print) -> dict[str, int]:
    rows = index.execute("SELECT n.title, c.heading, c.text FROM chunks c JOIN notes n ON n.id = c.note_id "
                         "ORDER BY c.id").fetchall()
    done = _embed_missing(cache, embedder, [passage_embed_text(*r) for r in rows], "passages", batch, log)
    return {"passages": len(rows), "embedded_now": done, "already_cached": len(rows) - done}


class PassageSemanticIndex(SemanticIndex):
    """Vectors for every passage, for ONE embedding model. Query handling is inherited."""

    def __init__(self, index: sqlite3.Connection, cache: sqlite3.Connection, embedder: Any):
        self.embedder, self.cache = embedder, cache
        rows = {h: (d, b) for h, d, b in cache.execute(
            "SELECT text_hash, dim, vec FROM doc_vectors WHERE model=?", (embedder.name,))}
        self.items: list[dict[str, Any]] = []
        missing = []
        for cid, nid, path, title, para, heading, ord_, text in index.execute(
                "SELECT c.id, c.note_id, n.path, n.title, n.para, c.heading, c.ord, c.text "
                "FROM chunks c JOIN notes n ON n.id = c.note_id ORDER BY c.id"):
            hit = rows.get(text_hash(passage_embed_text(title, heading, text)))
            if hit is None:
                missing.append(path)
                continue
            self.items.append({"id": cid, "note_id": nid, "path": path, "title": title, "para": para,
                               "heading": heading, "ord": ord_, "vec": unpack(hit[1])})
        if missing:
            raise RuntimeError(
                f"{len(missing)} passage(s) have no {embedder.name} vector yet (for example in {missing[0]}). "
                "Build them first:  python -m gemini_note_review.sync")
        self.dim = len(self.items[0]["vec"]) if self.items else 0

    def rank(self, question: str, k: int = 5) -> list[dict[str, Any]]:
        q = self.query_vector(question)
        if self.items and len(q) != self.dim:
            raise RuntimeError(f"Vector size mismatch ({len(q)} vs {self.dim}): rebuild vectors for {self.embedder.name}.")
        scored = sorted(((sum(a * b for a, b in zip(q, it["vec"])), it) for it in self.items),
                        key=lambda p: -p[0])[:k]
        return [{**{f: it[f] for f in ("id", "note_id", "path", "title", "para", "heading", "ord")},
                 "score": round(s, 4)} for s, it in scored]


# ---------------------------------------------------------------- naming a note in the question
def mentioned_notes(con: sqlite3.Connection, question: str) -> list[dict[str, Any]]:
    """Notes whose title appears in the question, longest title first. A title that is only part
    of a longer matched title is dropped ('Monte Carlo' inside 'Monte Carlo Simulation')."""
    q = nfc(question).casefold()
    found = []
    for nid, title in con.execute("SELECT id, title FROM notes"):
        t = nfc(title).casefold().strip()
        if len(t) < 3 or not any(ch.isalnum() for ch in t):
            continue
        if CJK_RE.search(t):
            ok = t in q  # Chinese has no spaces, so plain containment is the only test
        else:
            ok = re.search(r"(?<![\w\-])" + re.escape(t) + r"(?![\w\-])", q) is not None
        if ok:
            found.append({"id": nid, "title": title, "key": t})
    found.sort(key=lambda n: -len(n["key"]))
    return [n for i, n in enumerate(found) if not any(n["key"] in m["key"] for m in found[:i])]


def promote_title_notes(con: sqlite3.Connection, question: str, fused: list[dict[str, Any]],
                        per_note: int = PER_NOTE) -> list[dict[str, Any]]:
    """Move the passages of every note the question names to the front."""
    notes = mentioned_notes(con, question)
    if not notes:
        return fused
    lanes: list[list[dict[str, Any]]] = []
    for n in notes:
        rows = con.execute("SELECT id FROM chunks WHERE note_id=? ORDER BY ord", (n["id"],)).fetchall()
        meta = _meta(con, [r[0] for r in rows])
        by_id = {h["id"]: h for h in fused}
        in_doc_order = [meta[r[0]] for r in rows]
        opening = in_doc_order[0:1]
        ranked = [by_id[h["id"]] for h in fused if h["note_id"] == n["id"] and h["ord"] != 0]
        rest = [_hit(m) for m in in_doc_order[1:] if m["id"] not in {h["id"] for h in ranked}]
        lane = ([_hit(m, by_id[m["id"]]["score"] if m["id"] in by_id else 0.0) for m in opening] + ranked + rest)
        lanes.append([{**h, "via_title": True} for h in lane[:per_note]])
    boosted: list[dict[str, Any]] = []
    for i in range(max(len(lane) for lane in lanes)):  # round-robin so two named notes both appear
        for lane in lanes:
            if i < len(lane):
                boosted.append(lane[i])
    taken = {h["id"] for h in boosted}
    return boosted + [h for h in fused if h["id"] not in taken]


# ---------------------------------------------------------------- strategies
def make_passage_rankers(sem: PassageSemanticIndex | None, keyword_query: Callable[[str], str],
                         depth: int = DEPTH, per_note: int = PER_NOTE) -> dict[str, RankFn]:
    def keyword(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
        return search_chunks(con, keyword_query(question), limit=k)

    rankers: dict[str, RankFn] = {"keyword": keyword}
    if sem is None:
        return rankers

    def semantic(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
        return sem.rank(question, k)

    def hybrid(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
        return rrf_fuse([keyword(con, question, depth), sem.rank(question, depth)])[:k]

    def hybrid_top2(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
        return guarded_fuse([keyword(con, question, depth), sem.rank(question, depth)], guarantee=2)[:k]

    def hybrid_title(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
        fused = guarded_fuse([keyword(con, question, depth), sem.rank(question, depth)], guarantee=2)
        return promote_title_notes(con, question, fused, per_note)[:k]

    rankers.update({"semantic": semantic, "hybrid": hybrid, "hybrid-top2": hybrid_top2, "hybrid-title": hybrid_title})
    return rankers


def diversify(hits: list[dict[str, Any]], k: int, per_note: int = PER_NOTE, spread: bool = True) -> list[dict[str, Any]]:
    """Choose k passages from a ranked list.

    * Passages promoted because the question NAMED their note come first, up to `per_note` each:
      naming a note asks for depth on it.
    * The rest are chosen breadth-first when `spread` is on: the best passage of every note, then
      the second best of every note, and so on up to `per_note`. A note with five strong passages
      cannot push out a short note that has one. With `spread` off, passages are simply taken in
      rank order with at most `per_note` per note."""
    counts: dict[int, int] = {}
    chosen: set[int] = set()
    out: list[dict[str, Any]] = []

    def take(h: dict[str, Any], cap: int) -> bool:
        if h["id"] in chosen or counts.get(h["note_id"], 0) >= cap:
            return False
        chosen.add(h["id"])
        counts[h["note_id"]] = counts.get(h["note_id"], 0) + 1
        out.append(h)
        return len(out) == k

    for h in hits:
        if h.get("via_title") and take(h, per_note):
            return out
    for cap in (range(1, per_note + 1) if spread else [per_note]):
        for h in hits:
            if take(h, cap):
                return out
    return out


def note_view(rank_fn: RankFn, depth: int = 40) -> RankFn:
    """Collapse passage results into a ranking of NOTES (first appearance wins), for the retrieval benchmark."""
    def strategy(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
        seen: set[int] = set()
        out: list[dict[str, Any]] = []
        for h in rank_fn(con, question, depth):
            if h["note_id"] in seen:
                continue
            seen.add(h["note_id"])
            out.append({"id": h["note_id"], "path": h["path"], "title": h["title"], "para": h["para"],
                        "score": h.get("score")})
            if len(out) == k:
                break
        return out
    return strategy


# ---------------------------------------------------------------- what is sent to the model
def gather_passages(con: sqlite3.Connection, question: str, k: int = 6, with_links: bool = True,
                    rank_fn: RankFn | None = None, why: str = "keyword match",
                    per_note: int = PER_NOTE, spread: bool = True) -> list[dict[str, Any]]:
    if rank_fn is None:
        rank_fn = make_passage_rankers(None, question_to_query)["keyword"]
    picked = diversify(rank_fn(con, question, max(k * 4, 24)), k, per_note, spread)
    first_seen: dict[int, int] = {}
    for h in picked:
        first_seen.setdefault(h["note_id"], len(first_seen))
    picked.sort(key=lambda h: (first_seen[h["note_id"]], h["ord"]))  # notes by relevance, passages in reading order
    meta = _meta(con, [h["id"] for h in picked])

    def source(n: int, m: dict[str, Any], reason: str) -> dict[str, Any]:
        return {"n": n, "id": m["note_id"], "chunk_id": m["id"], "path": m["path"], "title": m["title"],
                "para": m["para"], "heading": m["heading"], "ord": m["ord"], "why": reason,
                "chars": len(m["text"]), "truncated": False, "text": m["text"]}

    sources = [source(n, meta[h["id"]], "title match" if h.get("via_title") else why)
               for n, h in enumerate(picked, start=1)]
    if with_links and sources:
        note_hits = [{"id": nid} for nid in first_seen]
        for linked in expand_links(con, note_hits, 2):
            row = con.execute("SELECT id FROM chunks WHERE note_id=? ORDER BY ord LIMIT 1", (linked["id"],)).fetchone()
            if row:
                sources.append(source(len(sources) + 1, _meta(con, [row[0]])[row[0]],
                                      "linked to " + ", ".join(linked["via"])))
    return sources


def default_retrieval(unit: str) -> str:
    """The strategy `ask` uses when you do not choose one."""
    return "hybrid-title" if unit == "passage" else "hybrid-top2"


def resolve_unit(con: sqlite3.Connection, unit: str) -> str:
    if unit == "auto":
        return "passage" if has_chunks(con) else "note"
    if unit == "passage" and not has_chunks(con):
        raise RuntimeError("This index has no passages (it was built before passages existed). Rebuild it:  "
                           "python -m gemini_note_review.search_index --db <db> build --vault <vault>")
    return unit


def build_gatherer(con: sqlite3.Connection, db: Path, unit: str, retrieval: str, embedder_kind: str = "ollama",
                   embed_model: str | None = None, cache_path: Path | None = None, ensure: bool = False,
                   per_note: int = PER_NOTE, spread: bool = True, log: Callable[[str], None] = print
                   ) -> tuple[GatherFn, str, str, str | None]:
    """Returns (gather(con, question, k, with_links, max_chars), label, unit used, embedder name)."""
    unit = resolve_unit(con, unit)
    if unit == "note":
        if retrieval == "hybrid-title":
            raise ValueError("hybrid-title works on passages; rebuild the index or use --retrieval hybrid-top2.")
        from .semantic import build_ranker
        rank_fn, why, emb = build_ranker(retrieval, con, db, embedder_kind, embed_model, cache_path, ensure, log)

        def gather_notes(c: sqlite3.Connection, q: str, k: int, with_links: bool, max_chars: int) -> list[dict[str, Any]]:
            return gather_sources(c, q, k, with_links, max_chars, rank_fn, why)
        return gather_notes, why, "note", emb

    sem, emb_name = None, None
    if retrieval != "keyword":
        embedder = make_embedder(embedder_kind, embed_model)
        cache = open_cache(cache_path or default_cache_path(db))
        if ensure:
            ensure_passage_embeddings(con, cache, embedder, log=log)
        sem, emb_name = PassageSemanticIndex(con, cache, embedder), embedder.name
    rank_fn = make_passage_rankers(sem, question_to_query, per_note=per_note)[retrieval]
    why = f"{retrieval} passage match" + (f" ({emb_name})" if emb_name else "")

    def gather_pass(c: sqlite3.Connection, q: str, k: int, with_links: bool, max_chars: int) -> list[dict[str, Any]]:
        return gather_passages(c, q, k, with_links, rank_fn, why, per_note, spread)
    return gather_pass, why, "passage", emb_name


# ---------------------------------------------------------------- CLI: look at passages
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="passages", description="Inspect how notes were split, and search passages.")
    p.add_argument("--db", type=Path, default=db_default())
    p.add_argument("--embedder", choices=["ollama", "gemini"], default="ollama")
    p.add_argument("--embed-model")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="List the passages of one note (name or part of its path).")
    s.add_argument("note")
    q = sub.add_parser("search", help="Search passages.")
    q.add_argument("query")
    q.add_argument("--mode", choices=PASSAGE_RETRIEVALS, default="hybrid-title")
    q.add_argument("--limit", type=int, default=6)
    sub.add_parser("stats", help="How many passages and how big.")
    return p


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_parser().parse_args()
    con = open_db(args.db.expanduser())
    if not has_chunks(con):
        raise SystemExit("This index has no passages. Rebuild it:  python -m gemini_note_review.search_index "
                         "--db <db> build --vault <vault>")
    if args.cmd == "stats":
        n, avg, mx = con.execute("SELECT COUNT(*), AVG(chars), MAX(chars) FROM chunks").fetchone()
        print(f"{n} passages, average {avg:.0f} characters, largest {mx}.")
        for title, cnt, total in con.execute(
                "SELECT n.title, COUNT(*), SUM(c.chars) FROM chunks c JOIN notes n ON n.id=c.note_id "
                "GROUP BY n.id HAVING COUNT(*) > 1 ORDER BY 2 DESC LIMIT 10"):
            print(f"  {title}: {cnt} passages, {total:,} characters")
        return
    if args.cmd == "show":
        like = f"%{args.note}%"
        rows = con.execute("SELECT n.path, c.ord, c.heading, c.chars, c.text FROM chunks c JOIN notes n ON n.id=c.note_id "
                           "WHERE n.title LIKE ? OR n.path LIKE ? ORDER BY n.path, c.ord", (like, like)).fetchall()
        if not rows:
            raise SystemExit(f"No note matches {args.note!r}.")
        last = None
        for path, ord_, heading, chars, text in rows:
            if path != last:
                print(f"\n{path}")
                last = path
            preview = " ".join(text.split())[:80]
            print(f"  [{ord_}] {chars:>5} chars  {heading or '(no heading)'}  |  {preview}")
        return
    try:
        gather, why, unit, _ = build_gatherer(con, args.db, "passage", args.mode, args.embedder, args.embed_model)
        sources = gather(con, args.query, args.limit, False, 0)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Failed: {exc}") from exc
    for s in sources:
        label = f"{s['title']} > {s['heading']}" if s["heading"] else s["title"]
        print(f"{s['n']}. {label}  ({s['path']})  <- {s['why']}\n   {' '.join(s['text'].split())[:110]}")


if __name__ == "__main__":
    main()
