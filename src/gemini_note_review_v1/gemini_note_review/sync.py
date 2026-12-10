"""One command to bring the index and the vectors up to date after your notes change.

    python -m gemini_note_review.sync

It does, in order:
  1. checks that Ollama can embed (BEFORE touching anything, so a failure leaves the old index alone);
  2. rebuilds the keyword index and the passages from the vault;
  3. embeds only the passages and notes that have no vector yet (everything else comes from the cache,
     so moving a note into a PARA folder costs nothing: its text is unchanged);
  4. tells you what changed since the last sync: new, changed, moved, removed notes.

It never edits the vault. Defaults come from .env: SECOND_BRAIN_VAULT and SECOND_BRAIN_DB.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .config import default_vault
from .embedders import make_embedder
from .passages import ensure_passage_embeddings, has_chunks
from .search_index import build_index, db_default, open_db
from .semantic import default_cache_path, ensure_embeddings, open_cache


def snapshot(db: Path) -> dict[str, str] | None:
    """{note path: content hash} of an existing index, or None if there is none (or it is unreadable)."""
    if not db.is_file():
        return None
    try:
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        try:
            return dict(con.execute("SELECT path, sha256 FROM notes"))
        finally:
            con.close()
    except sqlite3.Error:
        return None


def diff_snapshots(old: dict[str, str], new: dict[str, str]) -> dict[str, Any]:
    """What happened between two syncs. A note whose text is identical but whose path differs was MOVED."""
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed = sorted(p for p in set(old) & set(new) if old[p] != new[p])
    gone_by_hash: dict[str, list[str]] = {}
    for p in removed:
        gone_by_hash.setdefault(old[p], []).append(p)
    moved, really_new = [], []
    for p in added:
        sources = gone_by_hash.get(new[p])
        if sources:
            moved.append((sources.pop(0), p))
        else:
            really_new.append(p)
    really_removed = sorted(p for paths in gone_by_hash.values() for p in paths)
    return {"added": really_new, "removed": really_removed, "changed": changed, "moved": moved}


def sync(vault: Path, db: Path, exclude: list[str] | None = None, embedder_kind: str = "ollama",
         embed_model: str | None = None, embed: bool = True,
         log: Callable[[str], None] = print) -> dict[str, Any]:
    vault, db = vault.expanduser(), db.expanduser()
    embedder = None
    if embed:
        embedder = make_embedder(embedder_kind, embed_model)
        try:
            embedder.embed_query("ping")  # fail now, while the current index is still untouched
        except RuntimeError as exc:
            raise RuntimeError(f"{exc}\nThe index was NOT changed. Start Ollama, or use --no-embed.") from exc
    old = snapshot(db.resolve())
    index_result = build_index(vault, db, exclude)
    new = snapshot(db.resolve()) or {}
    out: dict[str, Any] = {"index": index_result, "first_build": old is None,
                           "diff": diff_snapshots(old, new) if old is not None else None,
                           "notes_embedded": None, "passages_embedded": None, "passages_cached": None,
                           "embedder": embedder.name if embedder else None}
    if embedder:
        cache = open_cache(default_cache_path(db))
        index = open_db(db)
        try:
            n = ensure_embeddings(index, cache, embedder, log=log)
            out["notes_embedded"] = n["embedded_now"]
            if has_chunks(index):
                p = ensure_passage_embeddings(index, cache, embedder, log=log)
                out["passages_embedded"], out["passages_cached"] = p["embedded_now"], p["already_cached"]
        except RuntimeError as exc:
            raise RuntimeError(f"{exc}\nThe index was rebuilt, but embedding stopped. Run sync again to finish; "
                               "batches already embedded are saved.") from exc
        finally:
            index.close()
            cache.close()
    return out


def _names(paths: list[str], limit: int = 8) -> str:
    shown = ", ".join(paths[:limit])
    return shown + (f", ... (+{len(paths) - limit} more)" if len(paths) > limit else "")


def print_report(r: dict[str, Any], db: Path, seconds: float, log: Callable[[str], None] = print) -> None:
    i = r["index"]
    log(f"Index: {i['notes']} notes in {i['passages']} passages, {i['links']} links.  Database: {db.expanduser().resolve()}")
    if i["excluded"]:
        log(f"Excluded {len(i['excluded'])} note(s): {_names(i['excluded'])}")
    d = r["diff"]
    if r["first_build"]:
        log("First build: there was no earlier index to compare with.")
    elif d and not any(d.values()):
        log("No changes since the last sync.")
    elif d:
        log(f"Since the last sync: {len(d['added'])} new, {len(d['changed'])} changed, "
            f"{len(d['moved'])} moved, {len(d['removed'])} removed.")
        if d["added"]:
            log(f"  new:     {_names(d['added'])}")
        if d["changed"]:
            log(f"  changed: {_names(d['changed'])}")
        for src, dst in d["moved"][:8]:
            log(f"  moved:   {src}  ->  {dst}")
        if len(d["moved"]) > 8:
            log(f"  moved:   ... (+{len(d['moved']) - 8} more)")
        if d["removed"]:
            log(f"  removed: {_names(d['removed'])}")
    if r["embedder"]:
        if r["passages_embedded"] is None:
            log(f"Vectors ({r['embedder']}): {r['notes_embedded']} notes embedded now.")
        else:
            log(f"Vectors ({r['embedder']}): {r['passages_embedded']} passages embedded now, "
                f"{r['passages_cached']} reused from the cache.")
    else:
        log("Vectors were NOT built (--no-embed): semantic and hybrid search need `sync` without it.")
    log(f"Done in {seconds:.1f}s.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sync", description="Rebuild the index and embed what is new. Never edits the vault.")
    p.add_argument("--vault", type=Path, default=default_vault(),
                   help="Your Obsidian vault (default: SECOND_BRAIN_VAULT from .env).")
    p.add_argument("--db", type=Path, default=db_default(),
                   help="Index to update (default: SECOND_BRAIN_DB from .env, else index/second_brain.db).")
    p.add_argument("--exclude", action="append", default=[], metavar="NOTE",
                   help="Leave a note out of the index (name, path or pattern). Repeat for several.")
    p.add_argument("--embedder", choices=["ollama", "gemini"], default="ollama")
    p.add_argument("--embed-model", help="Embedding model (default: bge-m3 / gemini-embedding-001).")
    p.add_argument("--no-embed", action="store_true", help="Rebuild the keyword index only; skip vectors (no Ollama needed).")
    return p


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_parser().parse_args()
    if args.vault is None:
        raise SystemExit("Give --vault, or set SECOND_BRAIN_VAULT in .env.")
    started = time.time()
    try:
        result = sync(args.vault, args.db, args.exclude, args.embedder, args.embed_model, not args.no_embed)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Sync stopped: {exc}") from exc
    if args.exclude and not result["index"]["excluded"]:
        print("Warning: --exclude matched no note. Check the spelling.")
    print_report(result, args.db, time.time() - started)


if __name__ == "__main__":
    main()
