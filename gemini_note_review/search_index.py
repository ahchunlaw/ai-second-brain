"""Search index for the vault: SQLite FTS5 keyword search plus a table of [[wiki-links]].

READ-ONLY with respect to your vault. It reads notes and writes ONE database file,
which must live outside the vault. The database is a derived copy: delete it and
rebuild any time. It contains the full text of your notes, so keep it out of GitHub.

Commands
--------
  build   read every note and (re)create the index
  search  keyword search, optionally pulling in linked neighbours
  stats   how many notes, links, broken links, orphans (is the graph worth using yet?)

Why trigram?  FTS5's default tokenizer splits text on spaces, which cannot find words
inside Chinese text (no spaces). The `trigram` tokenizer indexes every 3-character
window, so substring search works for any language. Limitation: a search term shorter
than 3 characters cannot use the index, so those terms fall back to a plain scan
(fine for a vault of this size).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import sqlite3
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

from .chunking import MIN_CHARS, OVERLAP, TARGET, chunk_note
from .config import default_db, default_vault
from .vault import current_category, discover_notes, read_note

DEFAULT_DB = Path("index/second_brain.db")


def db_default() -> Path:
    """The daily-use index: SECOND_BRAIN_DB from .env, else index/second_brain.db."""
    return default_db() or DEFAULT_DB

# ---------------------------------------------------------------- parsing helpers
FENCE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.S)
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
# [[target]]  [[target|alias]]  [[target#heading]]  [[target#^block|alias]]  ![[embed]]
WIKILINK_RE = re.compile(r"(!?)\[\[([^\[\]|#^]+?)(?:[#^][^\[\]|]*)?(?:\|[^\[\]]*)?\]\]")
FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)
ATTACHMENT_EXT = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".bmp", ".pdf",
                  ".mp3", ".wav", ".m4a", ".mp4", ".mov", ".webm", ".csv", ".xlsx", ".docx", ".pptx"}
CJK_RE = re.compile(r"[㐀-鿿豈-﫿]")
QUERY_SPLIT_RE = re.compile(r"[\s,，。；;:：!?！？()（）\[\]{}\"'“”‘’、]+")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def parse_frontmatter(text: str) -> dict[str, Any]:
    """Tiny YAML subset: `key: value`, `key: [a, b]` and `- item` lists. Enough for status/tags."""
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}
    data: dict[str, Any] = {}
    key: str | None = None
    for line in m.group(1).splitlines():
        item = re.match(r"^\s+-\s+(.*)$", line)
        if item and key:
            if not isinstance(data.get(key), list):
                data[key] = []
            data[key].append(item.group(1).strip().strip("'\""))
            continue
        kv = re.match(r"^([A-Za-z0-9_\-]+)\s*:\s*(.*)$", line)
        if kv:
            key, value = kv.group(1).lower(), kv.group(2).strip()
            if value.startswith("[") and value.endswith("]"):
                data[key] = [v.strip().strip("'\"") for v in value[1:-1].split(",") if v.strip()]
            elif value == "":
                data[key] = ""
            else:
                data[key] = value.strip("'\"")
    return data


def extract_links(text: str) -> list[dict[str, Any]]:
    """Return [{'target': 'Note Name', 'embed': bool}] ignoring links inside code."""
    clean = INLINE_CODE_RE.sub("", FENCE_RE.sub("", text))
    links = []
    for m in WIKILINK_RE.finditer(clean):
        target = nfc(m.group(2).strip())
        if target:
            links.append({"target": target, "embed": m.group(1) == "!"})
    return links


def is_attachment(target: str) -> bool:
    return Path(target).suffix.lower() in ATTACHMENT_EXT


def resolve_link(target: str, by_stem: dict[str, list[int]], by_path: dict[str, int]) -> tuple[int | None, str]:
    """Resolve like Obsidian: by file name, or by path when the link contains a folder."""
    key = nfc(target).casefold()
    if key.endswith(".md"):
        key = key[:-3]
    if "/" in key:
        hits = [i for p, i in by_path.items() if p == key or p.endswith("/" + key)]
    else:
        hits = by_stem.get(key, [])
    if len(hits) == 1:
        return hits[0], "ok"
    return None, ("ambiguous" if len(hits) > 1 else "broken")


# ---------------------------------------------------------------- build
SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE notes(
    id INTEGER PRIMARY KEY, path TEXT UNIQUE, title TEXT, folder TEXT, para TEXT,
    status TEXT, tags TEXT, words INTEGER, sha256 TEXT, body TEXT);
CREATE TABLE links(
    id INTEGER PRIMARY KEY, src_id INTEGER, target TEXT, dst_id INTEGER,
    state TEXT, embed INTEGER);
CREATE INDEX links_src ON links(src_id);
CREATE INDEX links_dst ON links(dst_id);
CREATE VIRTUAL TABLE notes_fts USING fts5(title, body, tokenize='trigram');
CREATE TABLE chunks(
    id INTEGER PRIMARY KEY, note_id INTEGER, ord INTEGER, heading TEXT, text TEXT, chars INTEGER);
CREATE INDEX chunks_note ON chunks(note_id);
CREATE VIRTUAL TABLE chunks_fts USING fts5(title, heading, body, tokenize='trigram');
"""


def is_excluded(rel: str, patterns: list[str]) -> bool:
    """Match a note against --exclude patterns: file name, name without .md, or relative path
    (with or without .md). Case-insensitive; * and ? work."""
    rel_l = nfc(rel).casefold()
    names = {rel_l, rel_l[:-3] if rel_l.endswith(".md") else rel_l}
    base = rel_l.rsplit("/", 1)[-1]
    names |= {base, base[:-3] if base.endswith(".md") else base}
    return any(fnmatch.fnmatchcase(n, nfc(p).casefold()) for p in patterns for n in names)


def build_index(vault: Path, db_path: Path, exclude: list[str] | None = None) -> dict[str, Any]:
    vault = vault.resolve()
    db_path = db_path.resolve()
    if db_path == vault or vault in db_path.parents:
        raise ValueError("The database must be stored outside the Obsidian vault.")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(db_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()

    con = sqlite3.connect(tmp)
    try:
        try:
            con.executescript(SCHEMA)
        except sqlite3.OperationalError as exc:
            raise RuntimeError(
                f"This Python's SQLite ({sqlite3.sqlite_version}) lacks FTS5 trigram support "
                f"(needs 3.34+ with FTS5): {exc}") from exc

        all_paths = discover_notes(vault)
        patterns = list(exclude or [])
        skipped = [p.relative_to(vault).as_posix() for p in all_paths
                   if patterns and is_excluded(p.relative_to(vault).as_posix(), patterns)]
        paths = [p for p in all_paths if p.relative_to(vault).as_posix() not in set(skipped)]
        parsed = []
        for nid, path in enumerate(paths, start=1):
            text = nfc(read_note(path))
            rel = path.relative_to(vault).as_posix()
            fm = parse_frontmatter(text)
            tags = fm.get("tags", [])
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",") if t.strip()]
            parsed.append({
                "id": nid, "rel": rel, "title": nfc(path.stem), "text": text, "fm": fm,
                "tags": [str(t).lstrip("#") for t in tags],
                "folder": path.relative_to(vault).parts[0] if len(path.relative_to(vault).parts) > 1 else "",
                "para": current_category(vault, path) or "",
                "sha": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            })

        for n in parsed:
            con.execute("INSERT INTO notes VALUES (?,?,?,?,?,?,?,?,?,?)", (
                n["id"], n["rel"], n["title"], n["folder"], n["para"],
                str(n["fm"].get("status", "")).lower(), ",".join(n["tags"]),
                len(n["text"].split()), n["sha"], n["text"]))
            con.execute("INSERT INTO notes_fts(rowid, title, body) VALUES (?,?,?)",
                        (n["id"], n["title"], n["text"]))

        n_chunks = 0
        for n in parsed:  # passages: what retrieval actually searches and sends to the model
            for c in chunk_note(n["text"]):
                n_chunks += 1
                con.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?)",
                            (n_chunks, n["id"], c["ord"], c["heading"], c["text"], len(c["text"])))
                con.execute("INSERT INTO chunks_fts(rowid, title, heading, body) VALUES (?,?,?,?)",
                            (n_chunks, n["title"], c["heading"], c["text"]))

        by_stem: dict[str, list[int]] = {}
        by_path: dict[str, int] = {}
        for n in parsed:
            by_stem.setdefault(n["title"].casefold(), []).append(n["id"])
            by_path[nfc(n["rel"][:-3]).casefold()] = n["id"]

        n_links = n_broken = 0
        for n in parsed:
            for link in extract_links(n["text"]):
                if is_attachment(link["target"]):
                    continue  # images/PDFs are not notes; not part of the graph
                dst, state = resolve_link(link["target"], by_stem, by_path)
                con.execute("INSERT INTO links(src_id,target,dst_id,state,embed) VALUES (?,?,?,?,?)",
                            (n["id"], link["target"], dst, state, int(link["embed"])))
                n_links += 1
                n_broken += state != "ok"

        con.execute("INSERT INTO meta VALUES ('vault', ?)", (str(vault),))
        con.execute("INSERT INTO meta VALUES ('built_at', ?)", (datetime.now().isoformat(timespec="seconds"),))
        con.execute("INSERT INTO meta VALUES ('excluded', ?)", (json.dumps(skipped, ensure_ascii=False),))
        con.execute("INSERT INTO meta VALUES ('chunking', ?)", (f"target={TARGET} min={MIN_CHARS} overlap={OVERLAP}",))
        con.commit()
    except Exception:
        con.close()
        tmp.unlink(missing_ok=True)
        raise
    con.close()
    os.replace(tmp, db_path)  # swap in only when the whole build succeeded
    return {"notes": len(parsed), "links": n_links, "problem_links": n_broken, "passages": n_chunks,
            "excluded": skipped}


# ---------------------------------------------------------------- search
def query_terms(query: str) -> list[str]:
    seen, out = set(), []
    for t in QUERY_SPLIT_RE.split(nfc(query)):
        if t and t.casefold() not in seen:
            seen.add(t.casefold())
            out.append(t)
    return out


def fts_or_terms(terms: list[str]) -> list[str]:
    """Terms usable by the trigram index (>= 3 chars). Long CJK strings, which have no
    spaces, are broken into overlapping 3-character windows so partial matches count."""
    out: list[str] = []
    for t in terms:
        if len(t) < 3:
            continue
        pieces = [t[i:i + 3] for i in range(len(t) - 2)][:40] if (CJK_RE.search(t) and len(t) > 3) else [t]
        for p in pieces:
            if p not in out:
                out.append(p)
    return out


def cjk_bigrams(terms: list[str]) -> list[str]:
    """Overlapping 2-character pairs from Chinese/Japanese text. Most Chinese words are 2
    characters, which the trigram index cannot hold, so these are matched by scanning."""
    out: list[str] = []
    for t in terms:
        run = "".join(ch if CJK_RE.match(ch) else " " for ch in t).split()
        for chunk in run:
            for i in range(len(chunk) - 1):
                pair = chunk[i:i + 2]
                if pair not in out:
                    out.append(pair)
    return out[:60]


def _quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'  # quoting stops FTS5 reading '-' or ':' as operators


def _snippet(body: str, terms: list[str], width: int = 70) -> str:
    low = body.lower()
    pos = [low.find(t.lower()) for t in terms if low.find(t.lower()) >= 0]
    start = max(0, (min(pos) if pos else 0) - width // 2)
    text = body[start:start + width * 2].replace("\n", " ").strip()
    return ("..." if start else "") + text + ("..." if start + width * 2 < len(body) else "")


def _scan(con: sqlite3.Connection, terms: list[str], mode: str) -> list[tuple[int, float]]:
    """Plain scan for short terms. Score = weighted occurrence count."""
    hits = []
    for nid, title, body in con.execute("SELECT id, title, body FROM notes"):
        t_low, b_low = title.lower(), body.lower()
        counts = [(t_low.count(t.lower()) * 3 + b_low.count(t.lower())) for t in terms]
        if (mode == "all" and all(counts)) or (mode == "any" and any(counts)):
            hits.append((nid, float(sum(counts))))
    return sorted(hits, key=lambda h: -h[1])


def _fts(con: sqlite3.Connection, terms: list[str], mode: str) -> list[tuple[int, float]]:
    expr = (" OR " if mode == "any" else " ").join(_quote(t) for t in terms)
    rows = con.execute(
        "SELECT rowid, bm25(notes_fts, 5.0, 1.0) FROM notes_fts WHERE notes_fts MATCH ? ORDER BY 2",
        (expr,)).fetchall()
    return [(rid, -score) for rid, score in rows]  # bm25: lower is better, so flip the sign


def expand_links(con: sqlite3.Connection, hits: list[dict[str, Any]], link_limit: int = 3) -> list[dict[str, Any]]:
    """Notes one link away from the hits (either direction), most-connected first."""
    if not hits:
        return []
    hit_ids = {h["id"] for h in hits}
    counts: dict[int, list[int]] = {}
    for h in hits:
        rows = con.execute(
            "SELECT dst_id FROM links WHERE src_id=? AND state='ok' "
            "UNION SELECT src_id FROM links WHERE dst_id=? AND state='ok'", (h["id"], h["id"])).fetchall()
        for (other,) in rows:
            if other not in hit_ids and other is not None:
                counts.setdefault(other, []).append(h["id"])
    linked: list[dict[str, Any]] = []
    for other, via in sorted(counts.items(), key=lambda kv: -len(kv[1]))[:link_limit]:
        path, title, para = con.execute("SELECT path, title, para FROM notes WHERE id=?", (other,)).fetchone()
        via_titles = [con.execute("SELECT title FROM notes WHERE id=?", (v,)).fetchone()[0] for v in via]
        linked.append({"id": other, "path": path, "title": title, "para": para, "via": via_titles})
    return linked


def search(con: sqlite3.Connection, query: str, limit: int = 5, with_links: bool = False,
           link_limit: int = 3) -> dict[str, Any]:
    terms = query_terms(query)
    if not terms:
        return {"mode": "none", "hits": [], "linked": []}

    # 1) every word must match; 2) otherwise any word, best matches first.
    # Words under 3 characters cannot use the trigram index, so a query containing one
    # is scanned directly. In the any-word fallback, short words ("I", "of") are ignored
    # when longer words exist, because they would match almost every note.
    has_short = any(len(t) < 3 for t in terms)
    raw = _scan(con, terms, "all") if has_short else _fts(con, terms, "all")
    mode = "all words"
    if not raw:
        usable = fts_or_terms(terms)
        raw, mode = (_fts(con, usable, "any") if usable else _scan(con, terms, "any")), "any word"
        if not raw:
            pairs = cjk_bigrams(terms)  # last resort for Chinese questions with 2-character keywords
            if pairs:
                raw, mode = _scan(con, pairs, "any"), "any word"

    shown_terms = fts_or_terms(terms) or terms
    hits = []
    for nid, score in raw[:limit]:
        path, title, para, status, body = con.execute(
            "SELECT path, title, para, status, body FROM notes WHERE id=?", (nid,)).fetchone()
        hits.append({"id": nid, "path": path, "title": title, "para": para, "status": status,
                     "score": round(score, 2), "snippet": _snippet(body, shown_terms)})

    linked = expand_links(con, hits, link_limit) if with_links else []
    return {"mode": mode, "hits": hits, "linked": linked}


# ---------------------------------------------------------------- stats
def _has_table(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None


def stats(con: sqlite3.Connection) -> dict[str, Any]:
    one = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    notes = one("SELECT COUNT(*) FROM notes")
    linked_notes = one("SELECT COUNT(DISTINCT id) FROM (SELECT src_id AS id FROM links WHERE state='ok' "
                       "UNION SELECT dst_id FROM links WHERE state='ok')")
    return {
        "notes": notes,
        "words": one("SELECT COALESCE(SUM(words),0) FROM notes"),
        "links_total": one("SELECT COUNT(*) FROM links"),
        "links_ok": one("SELECT COUNT(*) FROM links WHERE state='ok'"),
        "links_broken": one("SELECT COUNT(*) FROM links WHERE state='broken'"),
        "links_ambiguous": one("SELECT COUNT(*) FROM links WHERE state='ambiguous'"),
        "notes_with_any_link": linked_notes,
        "orphans": notes - linked_notes,
        "notes_with_status": one("SELECT COUNT(*) FROM notes WHERE status != ''"),
        "passages": one("SELECT COUNT(*) FROM chunks") if _has_table(con, "chunks") else None,
        "by_folder": dict(con.execute("SELECT COALESCE(NULLIF(folder,''),'(vault root)'), COUNT(*) "
                                      "FROM notes GROUP BY 1 ORDER BY 2 DESC").fetchall()),
        "broken_examples": [f"{p} -> [[{t}]]" for p, t in con.execute(
            "SELECT n.path, l.target FROM links l JOIN notes n ON n.id=l.src_id "
            "WHERE l.state != 'ok' LIMIT 10")],
        "built_at": con.execute("SELECT value FROM meta WHERE key='built_at'").fetchone()[0],
    }


# ---------------------------------------------------------------- CLI
def open_db(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise SystemExit(f"Index not found: {path}\nBuild it first:  python -m gemini_note_review.search_index build --vault <vault>")
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    return con


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="search_index", description="Keyword + link index for the Obsidian vault.")
    p.add_argument("--db", type=Path, default=db_default(),
                   help="Database file (default: SECOND_BRAIN_DB from .env, else index/second_brain.db). "
                        "Must be outside the vault.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="(Re)build the index from the vault.")
    b.add_argument("--vault", type=Path, default=default_vault(),
                   help="Your Obsidian vault (default: SECOND_BRAIN_VAULT from .env).")
    b.add_argument("--exclude", action="append", default=[], metavar="NOTE",
                   help="Leave a note out of the index (file name, path or pattern such as 'Second Brain *'). "
                        "Repeat for several. Use it to keep notes ABOUT this project out of the benchmark.")
    s = sub.add_parser("search", help="Search the notes.")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--links", action="store_true", help="Also show notes linked to the top results.")
    sub.add_parser("stats", help="Notes, links, broken links and orphans.")
    return p


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_parser().parse_args()
    db = args.db.expanduser()

    if args.cmd == "build":
        if args.vault is None:
            raise SystemExit("Give --vault, or set SECOND_BRAIN_VAULT in .env.")
        try:
            r = build_index(args.vault.expanduser(), db, args.exclude)
        except Exception as exc:
            raise SystemExit(f"Build failed: {exc}") from exc
        print(f"Indexed {r['notes']} notes in {r['passages']} passages, {r['links']} links "
              f"({r['problem_links']} broken or ambiguous).")
        if r["excluded"]:
            print(f"Excluded {len(r['excluded'])} note(s): " + ", ".join(r["excluded"]))
        elif args.exclude:
            print("Warning: --exclude matched no note. Check the spelling.")
        print(f"Database: {db.resolve()}  (contains your note text; keep it out of GitHub)")
        if r["links"] == 0:
            print("No [[wiki-links]] found yet, so link expansion has nothing to use.")
        return

    con = open_db(db)
    if args.cmd == "stats":
        s = stats(con)
        print(f"Built: {s['built_at']}\nNotes: {s['notes']}  ({s['words']:,} words)")
        print(f"Links: {s['links_ok']} ok, {s['links_broken']} broken, {s['links_ambiguous']} ambiguous")
        print(f"Notes connected by at least one link: {s['notes_with_any_link']}   Orphans: {s['orphans']}")
        print(f"Notes with a frontmatter status: {s['notes_with_status']}")
        print("Passages: " + (str(s["passages"]) if s["passages"] is not None
                              else "none (this index predates passages; rebuild it)"))
        print("By folder: " + ", ".join(f"{k}: {v}" for k, v in s["by_folder"].items()))
        for ex in s["broken_examples"]:
            print(f"  broken: {ex}")
        return

    if args.limit < 1:
        raise SystemExit("--limit must be at least 1.")
    r = search(con, args.query, args.limit, args.links)
    if not r["hits"]:
        print("No matches.")
        return
    print(f"Matched {r['mode']}.\n")
    for i, h in enumerate(r["hits"], start=1):
        tag = f"[{h['para']}]" if h["para"] else f"[{h['path'].split('/')[0]}]" if "/" in h["path"] else ""
        print(f"{i}. {h['title']}  {tag}  score {h['score']}\n   {h['path']}\n   {h['snippet']}\n")
    if r["linked"]:
        print("Linked to the results:")
        for h in r["linked"]:
            print(f"  - {h['title']} ({h['path']}) via {', '.join(h['via'])}")
    elif args.links:
        print("(No linked notes to add: the matching notes have no [[wiki-links]].)")


if __name__ == "__main__":
    main()
