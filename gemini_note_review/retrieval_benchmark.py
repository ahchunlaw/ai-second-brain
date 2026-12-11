"""Retrieval benchmark: does the right note appear in the top results for your questions?

Read-only, and it makes NO API calls while the only strategy is keyword search.

Your question file is a list of {"q": "...", "source": "Note.md"}.
- `source` is a note that can answer the question. Other notes may also be able to
  answer it, so a "miss" can still be a reasonable result: read the top results shown
  for every miss before concluding anything.
- An empty `source` means "no note answers this". Retrieval cannot be scored for those
  (it will always return something); they are listed for information, and the `ask`
  command is where we check that the model declines to answer.

Strategies are plain functions (con, question, k) -> ranked list of notes. Today there is
one, `keyword` (exactly what `ask` uses). Embedding and hybrid strategies plug into the
STRATEGIES table later, and every strategy is scored on the same questions.

Metrics: hit@k = share of answerable questions whose expected note is in the top k.
MRR = average of 1/rank of the first expected note (1.0 = always first).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
import unicodedata
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from .ask import question_to_query
from .search_index import DEFAULT_DB, open_db, search

Strategy = Callable[[sqlite3.Connection, str, int], list[dict[str, Any]]]


# ---------------------------------------------------------------- strategies
def keyword_strategy(con: sqlite3.Connection, question: str, k: int) -> list[dict[str, Any]]:
    """What `ask` does: drop filler words, then FTS5 (all words, else any word)."""
    return search(con, question_to_query(question), limit=k)["hits"]


STRATEGIES: dict[str, Strategy] = {"keyword": keyword_strategy}


# ---------------------------------------------------------------- loading
def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().strip()


def load_questions(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Returns (questions, warnings). Accepts the common mistake of { {...}, {...} } for [ ... ]."""
    text = path.read_text(encoding="utf-8-sig")
    warnings: list[str] = []
    try:
        data = json.loads(text)
    except json.JSONDecodeError as first:
        stripped = text.strip()
        if re.match(r"\{\s*\{", stripped) and stripped.endswith("}"):
            try:
                data = json.loads("[" + stripped[1:-1] + "]")
                warnings.append("Your file starts with '{' and ends with '}'; it should be a list, "
                                "starting with '[' and ending with ']'. I read it anyway; please fix the file.")
            except json.JSONDecodeError:
                raise ValueError(f"Not valid JSON: {first}") from first
        else:
            raise ValueError(f"Not valid JSON: {first}") from first
    if not isinstance(data, list) or not data:
        raise ValueError("The question file must be a non-empty list.")

    questions, seen, problems = [], set(), []
    for i, row in enumerate(data, start=1):
        q = str(row.get("q") or row.get("question") or "").strip()
        if not q:
            problems.append(f"item {i}: missing 'q'")
            continue
        if _norm(q) in seen:
            warnings.append(f"duplicate question: {q!r}")
        seen.add(_norm(q))
        raw = row.get("sources", row.get("source", ""))
        sources = [raw] if isinstance(raw, str) else list(raw)
        questions.append({"q": q, "sources": [s.strip() for s in sources if str(s).strip()]})
    if problems:
        raise ValueError("Question file problems:\n  - " + "\n  - ".join(problems))
    return questions, warnings


def resolve_sources(con: sqlite3.Connection, questions: list[dict[str, Any]]) -> None:
    """Attach the set of indexed note paths each question's sources point to. Fails early on typos."""
    notes = [r[0] for r in con.execute("SELECT path FROM notes")]
    problems = []
    for item in questions:
        paths: set[str] = set()
        for src in item["sources"]:
            want = _norm(src.replace("\\", "/"))
            if not want.endswith(".md"):
                want += ".md"
            found = {p for p in notes
                     if _norm(PurePosixPath(p).name) == want or _norm(p) == want or _norm(p).endswith("/" + want)}
            if not found:
                problems.append(f"{item['q']!r}: note {src!r} is not in the index "
                                "(typo, excluded folder, or the index needs a rebuild)")
            paths |= found
        item["expected_paths"] = paths
    if problems:
        raise ValueError("Cannot match sources to indexed notes:\n  - " + "\n  - ".join(problems))


# ---------------------------------------------------------------- scoring
def evaluate(con: sqlite3.Connection, questions: list[dict[str, Any]],
             strategies: dict[str, Strategy], ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, Any]:
    depth = max(ks)
    out: dict[str, Any] = {"ks": list(ks), "strategies": {}}
    for name, strategy in strategies.items():
        rows = []
        for item in questions:
            results = strategy(con, item["q"], depth)
            paths = [r["path"] for r in results]
            rank = None
            if item["expected_paths"]:
                rank = next((i for i, p in enumerate(paths, start=1) if p in item["expected_paths"]), None)
            rows.append({"q": item["q"], "sources": item["sources"],
                         "answerable": bool(item["expected_paths"]), "rank": rank,
                         "returned": [{"path": r["path"], "title": r["title"],
                                       "expected": r["path"] in item["expected_paths"]} for r in results]})
        scored = [r for r in rows if r["answerable"]]
        n = len(scored)
        out["strategies"][name] = {
            "rows": rows,
            "answerable": n,
            "unanswerable": len(rows) - n,
            "hit": {k: (sum(1 for r in scored if r["rank"] and r["rank"] <= k) / n if n else None) for k in ks},
            "mrr": (sum(1 / r["rank"] for r in scored if r["rank"]) / n) if n else None,
        }
    return out


# ---------------------------------------------------------------- reporting
def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def render_report(res: dict[str, Any], meta: dict[str, Any], warnings: list[str]) -> str:
    ks = res["ks"]
    names = list(res["strategies"])
    L = [f"# Retrieval benchmark: {meta['run_id']}\n",
         f"Index: {meta['db']} (built {meta['built_at']}, {meta['notes']} notes). "
         f"Questions: {meta['answerable']} answerable, {meta['unanswerable']} with no source.\n"]
    for w in warnings:
        L.append(f"> Warning: {w}\n")

    L.append("## Headline\n")
    L.append("| Strategy | " + " | ".join(f"hit@{k}" for k in ks) + " | MRR |")
    L.append("|---|" + "---|" * (len(ks) + 1))
    for n in names:
        s = res["strategies"][n]
        mrr = "n/a" if s["mrr"] is None else f"{s['mrr']:.2f}"
        L.append(f"| {n} | " + " | ".join(pct(s["hit"][k]) for k in ks) + f" | {mrr} |")
    first = res["strategies"][names[0]]
    L.append(f"\nWith {first['answerable']} scoreable questions, one question is worth about "
             f"{100 / max(first['answerable'], 1):.0f} points. Use this to compare strategies and to see "
             "WHICH questions fail, not as a precise accuracy figure. `source` lists only some valid "
             "notes, so check each miss below before calling it a failure.\n")

    L.append("## Rank of the expected note, per question\n")
    L.append("`-` means the expected note was not in the top results.\n")
    L.append("| Question | Expected | " + " | ".join(names) + " |")
    L.append("|---|---|" + "---|" * len(names))
    for i, row in enumerate(res["strategies"][names[0]]["rows"]):
        if not row["answerable"]:
            continue
        ranks = [res["strategies"][n]["rows"][i]["rank"] for n in names]
        L.append(f"| {row['q']} | {', '.join(row['sources'])} | " + " | ".join(str(r) if r else "-" for r in ranks) + " |")

    for n in names:
        misses = [r for r in res["strategies"][n]["rows"] if r["answerable"] and not r["rank"]]
        late = [r for r in res["strategies"][n]["rows"] if r["answerable"] and r["rank"] and r["rank"] > 3]
        if misses or late:
            L.append(f"\n## What `{n}` returned for the questions it missed or ranked below 3\n")
            for r in misses + late:
                L.append(f"**{r['q']}**  (expected: {', '.join(r['sources'])}; rank: {r['rank'] or 'not found'})")
                if r["returned"]:
                    for j, x in enumerate(r["returned"][:5], start=1):
                        L.append(f"  {j}. {x['title']}{'  <- expected' if x['expected'] else ''}")
                else:
                    L.append("  (no notes returned)")
                L.append("")

    for n in names:
        unans = [r for r in res["strategies"][n]["rows"] if not r["answerable"]]
        if unans:
            L.append(f"\n## Questions with no source (information only, `{n}`)\n")
            L.append("Nothing to score here. The check that matters is whether `ask` says the notes do not "
                     "contain the answer.\n")
            for r in unans:
                tops = ", ".join(x["title"] for x in r["returned"][:3]) or "(no notes returned)"
                L.append(f"- {r['q']} -> top results: {tops}")
    return "\n".join(L) + "\n"


def write_outputs(run_dir: Path, res: dict[str, Any], meta: dict[str, Any], warnings: list[str]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    slim = {n: {k: v for k, v in s.items() if k != "rows"} for n, s in res["strategies"].items()}
    (run_dir / "summary.json").write_text(json.dumps({"meta": meta, "strategies": slim}, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    (run_dir / "report.md").write_text(render_report(res, meta, warnings), encoding="utf-8")
    with (run_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "question", "expected", "rank", "top5"])
        for n, s in res["strategies"].items():
            for r in s["rows"]:
                w.writerow([n, r["q"], "|".join(r["sources"]), r["rank"] or "",
                            " | ".join(x["title"] for x in r["returned"][:5])])


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="retrieval_benchmark", description="Score retrieval on your questions. Read-only.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB, help="Index built by search_index.")
    p.add_argument("--dataset", type=Path, default=Path("benchmark/ask_dataset.json"),
                   help="Your questions (default: benchmark/ask_dataset.json). Results go in retrieval_results/ beside it.")
    p.add_argument("--strategies", nargs="+", choices=sorted(STRATEGIES), default=sorted(STRATEGIES))
    p.add_argument("--embedder", nargs="*", choices=["ollama", "gemini"], default=[],
                   help="Also score semantic and hybrid search with these embedding backends "
                        "(for example: --embedder ollama gemini). Missing note vectors are built first.")
    p.add_argument("--embed-model", help="Embedding model name for ollama (default bge-m3).")
    p.add_argument("--cache", type=Path, help="Vector cache file (default: embeddings.sqlite beside the index).")
    p.add_argument("--no-passages", action="store_true",
                   help="Skip the passage strategies (by default they are scored too when the index has passages).")
    p.add_argument("--label", default="", help="Short tag for this run, e.g. keyword-baseline.")
    return p


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_parser().parse_args()
    dataset = args.dataset.expanduser().resolve()
    try:
        questions, warnings = load_questions(dataset)
        con = open_db(args.db.expanduser())
        resolve_sources(con, questions)
    except ValueError as exc:
        raise SystemExit(f"Setup failed: {exc}") from exc

    strategies = {n: STRATEGIES[n] for n in args.strategies}
    try:
        for kind in args.embedder:
            from .embedders import make_embedder
            from .semantic import SemanticIndex, default_cache_path, ensure_embeddings, make_rankers, open_cache
            embedder = make_embedder(kind, args.embed_model if kind == "ollama" else None)
            cache = open_cache(args.cache or default_cache_path(args.db))
            r = ensure_embeddings(con, cache, embedder)
            print(f"{embedder.name}: {r['embedded_now']} notes embedded now, {r['already_cached']} cached.")
            rankers = make_rankers(con, SemanticIndex(con, cache, embedder), question_to_query)
            for mode, fn in rankers.items():
                strategies[f"{mode} [{embedder.name}]"] = fn
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Embedding setup failed: {exc}") from exc
    try:
        from .passages import (PassageSemanticIndex, ensure_passage_embeddings, has_chunks, make_passage_rankers,
                               note_view)
        if not args.no_passages and has_chunks(con):
            strategies["passage keyword"] = note_view(make_passage_rankers(None, question_to_query)["keyword"])
            for kind in args.embedder:
                from .embedders import make_embedder
                from .semantic import default_cache_path, open_cache
                embedder = make_embedder(kind, args.embed_model if kind == "ollama" else None)
                cache = open_cache(args.cache or default_cache_path(args.db))
                r = ensure_passage_embeddings(con, cache, embedder)
                print(f"{embedder.name}: {r['embedded_now']} passages embedded now, {r['already_cached']} cached.")
                rankers = make_passage_rankers(PassageSemanticIndex(con, cache, embedder), question_to_query)
                for mode, fn in rankers.items():
                    if mode != "keyword":
                        strategies[f"passage {mode} [{embedder.name}]"] = note_view(fn)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Passage setup failed: {exc}") from exc
    res = evaluate(con, questions, strategies)
    built = con.execute("SELECT value FROM meta WHERE key='built_at'").fetchone()[0]
    n_notes = con.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    answerable = sum(1 for q in questions if q["expected_paths"])
    run_id = "_".join(x for x in [datetime.now().strftime("%Y%m%d-%H%M%S"), args.label] if x)
    meta = {"run_id": run_id, "db": str(args.db), "built_at": built, "notes": n_notes,
            "answerable": answerable, "unanswerable": len(questions) - answerable}
    run_dir = dataset.parent / "retrieval_results" / run_id
    write_outputs(run_dir, res, meta, warnings)

    for w in warnings:
        print(f"Warning: {w}")
    for name, s in res["strategies"].items():
        if s["mrr"] is None:
            print(f"{name}: no scoreable questions")
        else:
            print(f"{name}: " + "  ".join(f"hit@{k} {pct(s['hit'][k])}" for k in res["ks"]) + f"  MRR {s['mrr']:.2f}")
    print(f"Report: {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
