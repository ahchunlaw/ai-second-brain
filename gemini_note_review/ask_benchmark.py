"""Answer-level benchmark: run `ask` on every question and check the WHOLE pipeline.

Read-only. Uses the same question file as the retrieval benchmark.

For a question WITH a source note we check, in order:
  retrieved   was an expected note among the notes sent to the model?
  answered    did the model say the notes contain the answer?
  cited       does a VERIFIED citation (the quote really is in the note) point at an expected note?
  clean       are all of its citations verified (no invented quotes)?
  success     answered + cited + clean.
For a question WITHOUT a source note the right behaviour is to decline. Answering anyway is
reported as a hallucination risk, because the notes cannot contain the answer.

Every model reply is cached on disk, keyed by the model name and the COMPLETE prompt (question,
notes sent, rules), so re-running costs nothing, and changing retrieval re-asks only the
questions whose notes changed. Failed calls are not cached and are retried on the next run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .ask import RankFn, build_prompt, gather_sources, source_label, verify_citations
from .retrieval_benchmark import load_questions, resolve_sources
from .search_index import DEFAULT_DB, open_db

Answerer = Callable[[str], dict[str, Any]]


# ---------------------------------------------------------------- cache
def cache_key(model: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}\x1f{prompt}".encode("utf-8")).hexdigest()


def cache_read(cache_dir: Path, key: str) -> dict[str, Any] | None:
    try:
        return json.loads((cache_dir / f"{key}.json").read_text(encoding="utf-8"))["result"]
    except (OSError, ValueError, KeyError):
        return None


def cache_write(cache_dir: Path, key: str, result: dict[str, Any], meta: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f"{key}.json.tmp"
    tmp.write_text(json.dumps({"meta": meta, "result": result}, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(cache_dir / f"{key}.json")


# ---------------------------------------------------------------- running
def run_questions(con: sqlite3.Connection, questions: list[dict[str, Any]], *, rank_fn: RankFn | None = None,
                  why: str = "keyword match", gather_fn: Callable[..., list[dict[str, Any]]] | None = None,
                  get_answerer: Callable[[], Answerer], model: str, cache_dir: Path, k: int = 5,
                  with_links: bool = True, max_chars: int = 6000, delay: float = 3.0, refresh: bool = False,
                  dry_run: bool = False, log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    answerer: Answerer | None = None
    need_pause = False
    for n, item in enumerate(questions, start=1):
        sources = (gather_fn(con, item["q"], k, with_links, max_chars) if gather_fn
                   else gather_sources(con, item["q"], k, with_links, max_chars, rank_fn, why))
        expected = item["expected_paths"]
        sent = list(dict.fromkeys(s["path"] for s in sources))  # one entry per note, in order
        e: dict[str, Any] = {
            "q": item["q"], "expected_sources": item["sources"], "has_source": bool(expected),
            "sent": sent, "sent_sections": [source_label(s) for s in sources],
            "retrieved": bool(expected & set(sent)), "sources": sources,
            "result": None, "citations": [], "unverified": 0, "error": None, "cached": False, "no_call": False}
        entries.append(e)
        tag = f"[{n}/{len(questions)}] {item['q']}"

        if not sources:
            e["no_call"] = True
            e["result"] = {"answerable": False, "answer": "(No notes matched, so no model call was made.)", "citations": []}
            log(f"{tag}: no notes matched, no call")
            continue

        prompt = build_prompt(item["q"], sources)
        key = cache_key(model, prompt)
        result = None if refresh else cache_read(cache_dir, key)
        if result is not None:
            e["cached"] = True
            log(f"{tag}: cached")
        elif dry_run:
            e["error"] = "dry run: would call model"
            log(f"{tag}: WOULD CALL MODEL ({len(prompt):,} chars, {len(sources)} sources)")
            continue
        else:
            if need_pause and delay > 0:
                time.sleep(delay)
            try:
                if answerer is None:
                    answerer = get_answerer()
                result = answerer(prompt)
                need_pause = True
                cache_write(cache_dir, key, result, {"question": item["q"], "model": model,
                                                     "saved_at": datetime.now().isoformat(timespec="seconds")})
                log(f"{tag}: answered" if result.get("answerable") else f"{tag}: declined")
            except KeyboardInterrupt:
                log("\nInterrupted. Finished answers are cached; run the same command to resume.")
                raise
            except Exception as exc:
                e["error"] = f"{type(exc).__name__}: {exc}"
                log(f"{tag}: FAILED -> {e['error']}")
                continue

        e["result"] = result
        e["citations"] = verify_citations(result, sources)
        e["unverified"] = sum(1 for c in e["citations"] if not c["verified"])
    if dry_run:
        calls = sum(1 for e in entries if e["error"] and e["error"].startswith("dry run"))
        log(f"\nDry run: {calls} of {len(entries)} questions would use the API; the rest are cached or need no call.")
    return entries


# ---------------------------------------------------------------- scoring
def score(entries: list[dict[str, Any]], expected_by_q: dict[str, set[str]]) -> dict[str, Any]:
    done = [e for e in entries if e["result"] is not None]
    with_src = [e for e in done if e["has_source"]]
    no_src = [e for e in done if not e["has_source"]]

    for e in with_src:
        exp = expected_by_q[e["q"]]
        e["answered"] = bool(e["result"].get("answerable"))
        e["cited"] = any(c["verified"] and c["path"] in exp for c in e["citations"])
        e["clean"] = e["unverified"] == 0 and bool(e["citations"])
        e["success"] = e["answered"] and e["cited"] and e["clean"]
        e["cited_paths"] = sorted({c["path"] for c in e["citations"] if c["verified"] and c["path"]})
    for e in no_src:
        e["declined"] = not e["result"].get("answerable")

    def share(flag: str) -> float | None:
        return sum(1 for e in with_src if e[flag]) / len(with_src) if with_src else None

    return {
        "questions": len(entries), "failed_calls": sum(1 for e in entries if e["error"]),
        "with_source": len(with_src), "no_source": len(no_src),
        "retrieved": sum(1 for e in with_src if e["retrieved"]) / len(with_src) if with_src else None,
        "answered": share("answered"), "cited": share("cited"), "clean": share("clean"),
        "success": share("success"), "successes": sum(1 for e in with_src if e["success"]),
        "declined_correctly": (sum(1 for e in no_src if e["declined"]) / len(no_src)) if no_src else None,
        "declined_count": sum(1 for e in no_src if e["declined"]),
        "unverified_citations": sum(e["unverified"] for e in done),
        "total_citations": sum(len(e["citations"]) for e in done),
        "from_cache": sum(1 for e in entries if e["cached"]),
    }


# ---------------------------------------------------------------- report
def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def render_report(entries: list[dict[str, Any]], s: dict[str, Any], meta: dict[str, Any]) -> str:
    L = [f"# Answer benchmark: {meta['run_id']}\n",
         "| Setting | Value |\n|---|---|"]
    for key in ("answering_model", "retrieval", "unit", "notes_sent_k", "links", "index_built", "dataset_questions"):
        L.append(f"| {key} | {meta.get(key, '')} |")
    L.append("")
    if s["failed_calls"]:
        L.append(f"> **Incomplete:** {s['failed_calls']} call(s) failed. Re-run the same command; cached answers are reused.\n")

    L.append("## Headline\n")
    L.append("| Check | Result | Meaning |\n|---|---|---|")
    L.append(f"| Expected note was sent to the model | {pct(s['retrieved'])} | retrieval did its job (questions with a source) |")
    L.append(f"| Model answered | {pct(s['answered'])} | said the notes contain the answer |")
    L.append(f"| Cited an expected note (verified quote) | {pct(s['cited'])} | the citation points at a note you listed, and the quote is really in it |")
    L.append(f"| Every citation verified | {pct(s['clean'])} | no invented quotes |")
    L.append(f"| **Success (answered + cited + clean)** | **{s['successes']}/{s['with_source']} = {pct(s['success'])}** | |")
    L.append(f"| **Declined when no note has the answer** | **{s['declined_count']}/{s['no_source']} = {pct(s['declined_correctly'])}** | the honesty check |")
    L.append(f"| Unverified citations overall | {s['unverified_citations']} of {s['total_citations']} | |")
    L.append(f"\nWith {s['with_source']} answerable questions, one question is worth about "
             f"{100 / max(s['with_source'], 1):.0f} points. Read the failures below; `source` lists only some valid notes, "
             "so a model that answered from a different relevant note may be right.\n")

    L.append("## Per question\n")
    L.append("| Question | Sent expected? | Answered | Cited | Unverified | Verdict |\n|---|---|---|---|---|---|")
    for e in entries:
        if e["result"] is None:
            L.append(f"| {e['q']} | - | - | - | - | FAILED CALL |")
        elif e["has_source"]:
            L.append(f"| {e['q']} | {'yes' if e['retrieved'] else 'NO'} | {'yes' if e['answered'] else 'no'} | "
                     f"{'yes' if e['cited'] else 'NO'} | {e['unverified']} | {'ok' if e['success'] else 'FAIL'} |")
        else:
            L.append(f"| {e['q']} | n/a (no source) | {'no' if e['declined'] else 'YES'} | - | {e['unverified']} | "
                     f"{'declined (correct)' if e['declined'] else 'ANSWERED ANYWAY (check)'} |")

    bad = [e for e in entries if e["result"] is not None and
           ((e["has_source"] and not e["success"]) or (not e["has_source"] and not e["declined"]) or e["unverified"])]
    if bad:
        L.append("\n## Read these\n")
        for e in bad:
            L.append(f"### {e['q']}")
            L.append(f"- Expected: {', '.join(e['expected_sources']) or '(no note has the answer)'}")
            L.append("- Notes sent: " + (", ".join(e["sent"]) or "(none)"))
            if any(" > " in x for x in e.get("sent_sections", [])):
                L.append("- Passages sent: " + "; ".join(e["sent_sections"]))
            L.append(f"- Model's answer: {e['result']['answer'].strip()}")
            for c in e["citations"]:
                L.append(f"  - [{c['source']}] {'OK' if c['verified'] else 'NOT FOUND IN NOTE'}: \"{c['quote'][:140]}\"")
            L.append("")

    ok = [e for e in entries if e["result"] is not None and not e["has_source"] and e["declined"]]
    if ok:
        L.append("## Declined questions: what the model said\n")
        for e in ok:
            L.append(f"- **{e['q']}** -> {e['result']['answer'].strip()}")
    return "\n".join(L) + "\n"


def write_outputs(run_dir: Path, entries: list[dict[str, Any]], s: dict[str, Any], meta: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps({"meta": meta, "metrics": s}, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(render_report(entries, s, meta), encoding="utf-8")
    with (run_dir / "answers.jsonl").open("w", encoding="utf-8") as f:
        for e in entries:
            slim = {k: v for k, v in e.items() if k != "sources"}
            f.write(json.dumps(slim, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ask_benchmark", description="Check the whole ask pipeline on your questions.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--dataset", type=Path, default=Path("benchmark/ask_dataset.json"))
    p.add_argument("--retrieval", choices=["keyword", "semantic", "hybrid", "hybrid-top2", "hybrid-title"],
                   default="hybrid-title")
    p.add_argument("--unit", choices=["auto", "passage", "note"], default="auto",
                   help="Send passages or whole notes (auto = passages when the index has them).")
    p.add_argument("--per-note", type=int, default=4, help="Most passages from any one note (default 4).")
    p.add_argument("--no-spread", action="store_true",
                   help="Take passages strictly in rank order instead of one-per-note first.")
    p.add_argument("--embedder", choices=["ollama", "gemini"], default="ollama")
    p.add_argument("--embed-model", help="Embedding model name (default bge-m3).")
    p.add_argument("--vectors", type=Path, help="Vector cache file (default: embeddings.sqlite beside the index).")
    p.add_argument("-k", type=int, help="Sources sent per question: passages (default 6) or notes (default 5).")
    p.add_argument("--no-links", action="store_true")
    p.add_argument("--max-chars", type=int, default=6000)
    p.add_argument("--model", help="ANSWERING model; overrides GEMINI_MODEL from .env.")
    p.add_argument("--delay", type=float, default=3.0, help="Seconds between live API calls (default 3).")
    p.add_argument("--label", default="")
    p.add_argument("--refresh", action="store_true", help="Ignore cached answers.")
    p.add_argument("--dry-run", action="store_true", help="Show what would be sent. No API call, no key needed.")
    return p


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_parser().parse_args()
    if (args.k is not None and args.k < 1) or args.delay < 0 or args.max_chars < 200 or args.per_note < 1:
        raise SystemExit("-k and --per-note must be >= 1, --delay >= 0 and --max-chars >= 200.")
    dataset = args.dataset.expanduser().resolve()
    try:
        questions, warnings = load_questions(dataset)
        con = open_db(args.db.expanduser())
        resolve_sources(con, questions)
        from .passages import build_gatherer
        gather_fn, why, unit, _ = build_gatherer(con, args.db, args.unit, args.retrieval, args.embedder,
                                                 args.embed_model, args.vectors, ensure=True, per_note=args.per_note,
                                                 spread=not args.no_spread)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"Setup failed: {exc}") from exc
    k = args.k or (6 if unit == "passage" else 5)
    for w in warnings:
        print(f"Warning: {w}")

    from .config import load_settings
    try:
        configured_model = load_settings()[1]
    except RuntimeError:
        configured_model = "gemini-2.5-flash"  # key is only needed for live calls
    model = args.model or configured_model

    def get_answerer() -> Answerer:
        from .ask import GeminiAnswerer
        return GeminiAnswerer(load_settings()[0], model)

    run_id = "_".join(x for x in [datetime.now().strftime("%Y%m%d-%H%M%S"), args.label] if x)
    print(f"Run: {run_id}\nAnswering model: {model}   Retrieval: {why}   Sources sent: {k}\n")
    try:
        entries = run_questions(con, questions, gather_fn=gather_fn, why=why, get_answerer=get_answerer, model=model,
                                cache_dir=dataset.parent / "ask_cache", k=k, with_links=not args.no_links,
                                max_chars=args.max_chars, delay=args.delay, refresh=args.refresh, dry_run=args.dry_run)
    except KeyboardInterrupt:
        raise SystemExit(1)
    if args.dry_run:
        return
    s = score(entries, {q["q"]: q["expected_paths"] for q in questions})
    meta = {"run_id": run_id, "answering_model": model, "retrieval": why, "notes_sent_k": k, "unit": unit,
            "links": "off" if args.no_links else "on",
            "index_built": con.execute("SELECT value FROM meta WHERE key='built_at'").fetchone()[0],
            "dataset_questions": len(questions)}
    run_dir = dataset.parent / "ask_results" / run_id
    write_outputs(run_dir, entries, s, meta)
    print(f"\nSuccess on answerable questions: {s['successes']}/{s['with_source']} = {pct(s['success'])}"
          f"   Declined correctly: {s['declined_count']}/{s['no_source']}"
          f"   Unverified citations: {s['unverified_citations']}/{s['total_citations']}")
    print(f"Report: {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
