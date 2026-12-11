"""Find the notes that could serve a new project. Read-only, no Gemini calls.

    python -m gemini_note_review.gather "AI Second Brain: Telegram bot, prompts, retrieval"
    python -m gemini_note_review.gather --file project.txt --top 20 --hide Projects

It searches passages (keyword + local embeddings, like brain-ask), collapses them to notes,
and lists each note with its current folder and the passage that matched. You decide which
ones to move, with:  python -m gemini_note_review.move "<note>" Projects
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable

from .ask import question_to_query
from .embedders import make_embedder
from .passages import PASSAGE_RETRIEVALS, has_chunks, make_passage_rankers, PassageSemanticIndex
from .search_index import db_default, open_db
from .semantic import default_cache_path, open_cache

DEPTH = 80          # passages examined before collapsing to notes
SNIPPET = 160


def _snippet(text: str, limit: int = SNIPPET) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "..."


def find_candidates(con: sqlite3.Connection, description: str, rank_fn: Callable[..., list[dict[str, Any]]],
                    top: int = 15, hide: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """Best passage per note, in rank order. `hide` drops notes already in those folders."""
    hidden = {h.casefold() for h in hide}
    seen: set[int] = set()
    out: list[dict[str, Any]] = []
    for hit in rank_fn(con, description, DEPTH):
        if hit["note_id"] in seen:
            continue
        seen.add(hit["note_id"])
        folder = hit.get("para") or (hit["path"].split("/")[0] if "/" in hit["path"] else "")
        if folder.casefold() in hidden:
            continue
        row = con.execute("SELECT text FROM chunks WHERE id = ?", (hit["id"],)).fetchone()
        out.append({"title": hit["title"], "path": hit["path"], "folder": folder or "(vault root)",
                    "heading": hit.get("heading") or "", "snippet": _snippet(row[0] if row else "")})
        if len(out) == top:
            break
    return out


def render(cands: list[dict[str, Any]], description: str) -> str:
    if not cands:
        return "No related notes found."
    lines = [f"Notes that may serve: {_snippet(description, 80)}", ""]
    for i, c in enumerate(cands, 1):
        where = f" > {c['heading']}" if c["heading"] and c["heading"] != c["title"] else ""
        lines += [f"{i:>2}. [{c['folder']}] {c['title']}{where}", f"    {c['path']}", f"    {c['snippet']}"]
    lines += ["", 'Move one with:  python -m gemini_note_review.move "<note>" Projects']
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gather", description=__doc__.splitlines()[0])
    p.add_argument("description", nargs="?", help="What the project is about, in your own words.")
    p.add_argument("--file", type=Path, help="Read the description from a text file instead.")
    p.add_argument("--db", type=Path, default=db_default())
    p.add_argument("--top", type=int, default=15, help="How many notes to list (default 15).")
    p.add_argument("--hide", action="append", default=[], metavar="FOLDER",
                   help="Hide notes already in this folder, e.g. --hide Projects (repeatable).")
    p.add_argument("--retrieval", choices=PASSAGE_RETRIEVALS, default="hybrid-title")
    p.add_argument("--embedder", choices=["ollama", "gemini"], default="ollama")
    p.add_argument("--embed-model")
    p.add_argument("--cache", type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    description = args.file.read_text(encoding="utf-8-sig") if args.file else (args.description or "")
    if not description.strip():
        raise SystemExit("Give a project description, or --file with one.")
    if args.top < 1:
        raise SystemExit("--top must be at least 1.")
    db = args.db.expanduser()
    if not db.is_file():
        raise SystemExit(f"Index not found: {db}. Run python -m gemini_note_review.sync first.")
    con = open_db(db)
    if not has_chunks(con):
        raise SystemExit("This index has no passages. Run python -m gemini_note_review.sync first.")
    sem = None
    if args.retrieval != "keyword":
        try:
            embedder = make_embedder(args.embedder, args.embed_model)
            sem = PassageSemanticIndex(con, open_cache(args.cache or default_cache_path(db)), embedder)
            sem.rank(description[:500], 1)   # fails fast if Ollama is down or vectors are missing
        except Exception as exc:
            raise SystemExit(f"Vector search failed: {exc}\nStart Ollama, or add --retrieval keyword.") from exc
    rank_fn = make_passage_rankers(sem, question_to_query)[args.retrieval]
    print(render(find_candidates(con, description, rank_fn, args.top, tuple(args.hide)), description))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
