"""Benchmark runner: measure how well a model classifies notes the way YOU would.

This tool is READ-ONLY. It never moves, edits or deletes a note.

What it does
------------
1. Loads dataset.json (your answer key: note name, expected_category, reasoning, split).
2. Finds each note inside the vault.
3. Asks the model to classify each note several times (--repeats).
4. Caches every answer on disk, so a crash or a re-run never repeats a paid call.
5. Writes a report: accuracy, confusion matrix, consistency, Needs Review rate,
   and an error analysis (the part that actually teaches you something).

Cache key = SHA-256 of (model + repeat number + the COMPLETE prompt text).
The full prompt contains the Persona guidelines, the note text and the template,
so editing Persona.md, editing the note, changing the prompt template, or
switching model automatically produces new cache entries. Nothing goes stale.
(If you change a setting that is NOT part of the prompt, such as the temperature
inside analyzer.py, run once with --refresh.)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .analyzer import CATEGORIES, build_prompt
from .vault import discover_notes, read_note

# The analyzer cannot answer "Inbox"; its equivalent is "Needs Review"
# (the tool never moves a Needs Review note, so it stays in the Inbox).
EXPECTED_ALIASES = {"Inbox": "Needs Review"}
VALID_EXPECTED = set(CATEGORIES) | set(EXPECTED_ALIASES)
VALID_SPLITS = {"dev", "holdout"}
SMALL_N = 3  # classes with fewer notes than this get a "tiny sample" warning

Classifier = Callable[[str, str, str], dict[str, Any]]  # (guidelines, path, text) -> result


# --------------------------------------------------------------------------
# Dataset and note lookup
# --------------------------------------------------------------------------
def _norm(text: str) -> str:
    """Unicode-normalise and case-fold, so Chinese / accented names match on Windows."""
    return unicodedata.normalize("NFC", text).casefold()


def label_of(expected: str) -> str:
    return EXPECTED_ALIASES.get(expected, expected)


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("dataset must be a non-empty JSON list.")
    seen: set[str] = set()
    problems: list[str] = []
    for i, row in enumerate(rows, start=1):
        name = row.get("note", "")
        if not name:
            problems.append(f"row {i}: missing 'note'")
            continue
        if _norm(name) in seen:
            problems.append(f"row {i}: duplicate note {name!r}")
        seen.add(_norm(name))
        if row.get("expected_category") not in VALID_EXPECTED:
            problems.append(f"{name}: expected_category {row.get('expected_category')!r} "
                            f"not in {sorted(VALID_EXPECTED)}")
        if row.get("split") not in VALID_SPLITS:
            problems.append(f"{name}: split {row.get('split')!r} must be 'dev' or 'holdout'")
        for alt in row.get("also_acceptable", []):
            if alt not in VALID_EXPECTED:
                problems.append(f"{name}: also_acceptable {alt!r} is not a valid category")
    if problems:
        raise ValueError("Dataset problems:\n  - " + "\n  - ".join(problems))
    return rows


def resolve_notes(vault: Path, rows: list[dict[str, Any]]) -> dict[str, Path]:
    """Map each dataset 'note' to a real file. Fails early, listing every problem."""
    notes = discover_notes(vault)
    found: dict[str, Path] = {}
    problems: list[str] = []
    for row in rows:
        name = row["note"]
        wanted = name if name.lower().endswith(".md") else name + ".md"
        wanted_n = _norm(wanted.replace("\\", "/"))
        matches = [
            p for p in notes
            if _norm(p.name) == wanted_n
            or _norm(p.relative_to(vault).as_posix()).endswith("/" + wanted_n)
            or _norm(p.relative_to(vault).as_posix()) == wanted_n
        ]
        if not matches:
            problems.append(f"not found in vault: {name!r}")
        elif len(matches) > 1:
            where = ", ".join(m.relative_to(vault).as_posix() for m in matches)
            problems.append(f"ambiguous: {name!r} matches {where} "
                            f"(use a relative path such as 'Inbox/{wanted}' in dataset.json)")
        else:
            found[name] = matches[0]
    if problems:
        raise ValueError("Cannot resolve dataset notes:\n  - " + "\n  - ".join(problems))
    return found


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------
def cache_key(model: str, repeat: int, prompt: str) -> str:
    return hashlib.sha256(f"{model}\x1f{repeat}\x1f{prompt}".encode("utf-8")).hexdigest()


def cache_read(cache_dir: Path, key: str) -> dict[str, Any] | None:
    path = cache_dir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["result"]
    except (OSError, ValueError, KeyError):
        return None  # corrupt file: treat as a miss and overwrite it


def cache_write(cache_dir: Path, key: str, result: dict[str, Any], meta: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f"{key}.json.tmp"
    tmp.write_text(json.dumps({"meta": meta, "result": result}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(cache_dir / f"{key}.json")  # atomic: never leaves a half-written file


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------
def run_benchmark(
    *,
    rows: list[dict[str, Any]],
    paths: dict[str, Path],
    vault: Path,
    guidelines: str,
    model: str,
    repeats: int,
    cache_dir: Path,
    get_classifier: Callable[[], Classifier],
    delay: float = 3.0,
    show_folder: bool = False,
    refresh: bool = False,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Return one entry per note, each holding its `calls` (one per repeat)."""
    entries: list[dict[str, Any]] = []
    classifier: Classifier | None = None
    total = len(rows) * repeats
    done = 0
    live_calls = 0
    would_call = 0
    need_pause = False

    for row in rows:
        path = paths[row["note"]]
        text = read_note(path)
        display_path = path.relative_to(vault).as_posix() if show_folder else path.name
        entry = {
            "note": row["note"],
            "split": row["split"],
            "expected": label_of(row["expected_category"]),
            "expected_raw": row["expected_category"],
            "acceptable": sorted({label_of(a) for a in row.get("also_acceptable", [])}
                                 | {label_of(row["expected_category"])}),
            "reasoning": row.get("reasoning", ""),
            "note_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "calls": [],
        }
        entries.append(entry)

        for repeat in range(1, repeats + 1):
            done += 1
            tag = f"[{done}/{total}] {row['note']} #{repeat}"
            call: dict[str, Any] = {"repeat": repeat, "category": None, "confidence": None,
                                    "needs_review_flag": None, "result": None,
                                    "error": None, "cached": False}
            entry["calls"].append(call)

            if not text.strip():
                call["error"] = "empty note (no API call made)"
                log(f"{tag}: skipped, empty note")
                continue

            prompt = build_prompt(guidelines, display_path, text)
            key = cache_key(model, repeat, prompt)
            result = None if refresh else cache_read(cache_dir, key)

            if result is not None:
                call["cached"] = True
                log(f"{tag}: cached")
            elif dry_run:
                would_call += 1
                call["error"] = "dry run: would call model"
                log(f"{tag}: WOULD CALL MODEL")
                continue
            else:
                if need_pause and delay > 0:
                    time.sleep(delay)
                try:
                    if classifier is None:
                        classifier = get_classifier()
                    result = classifier(guidelines, display_path, text)
                    live_calls += 1
                    need_pause = True
                    cache_write(cache_dir, key, result, {
                        "note": row["note"], "note_sha256": entry["note_sha256"],
                        "model": model, "repeat": repeat,
                        "saved_at": datetime.now().isoformat(timespec="seconds"),
                    })
                    log(f"{tag}: {result['para_category']} ({result['confidence']:.0%})")
                except KeyboardInterrupt:
                    log("\nInterrupted. Everything finished so far is cached; "
                        "run the same command again to resume.")
                    raise
                except Exception as exc:  # one failed call must not kill the run
                    call["error"] = f"{type(exc).__name__}: {exc}"
                    log(f"{tag}: FAILED -> {call['error']}")
                    continue

            call.update(category=result["para_category"], confidence=float(result["confidence"]),
                        needs_review_flag=bool(result.get("needs_review")), result=result)

    if dry_run:
        log(f"\nDry run: {total - would_call} of {total} calls already cached, "
            f"{would_call} would use the API.")
    return entries


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def majority_vote(calls: list[dict[str, Any]]) -> str | None:
    ok = [c for c in calls if c["category"]]
    if not ok:
        return None
    counts = Counter(c["category"] for c in ok)
    conf: dict[str, float] = defaultdict(float)
    for c in ok:
        conf[c["category"]] += c["confidence"]
    return max(counts, key=lambda k: (counts[k], conf[k]))  # tie -> higher total confidence


def score(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute every metric. Pure function: easy to test."""
    for e in entries:
        ok = [c for c in e["calls"] if c["category"]]
        e["predicted"] = majority_vote(e["calls"])
        e["correct"] = None if e["predicted"] is None else e["predicted"] in e["acceptable"]
        e["via_alternative"] = bool(e["correct"] and e["predicted"] != e["expected"])
        e["agreement"] = (Counter(c["category"] for c in ok)[e["predicted"]] / len(ok)) if ok else None
        e["all_agree"] = bool(ok) and len({c["category"] for c in ok}) == 1
        for c in ok:
            c["correct"] = c["category"] in e["acceptable"]

    answered = [e for e in entries if e["predicted"] is not None]
    calls_ok = [c for e in entries for c in e["calls"] if c["category"]]
    calls_all = [c for e in entries for c in e["calls"]]
    n = len(answered)
    correct = sum(1 for e in answered if e["correct"])

    confident = [e for e in answered if e["predicted"] != "Needs Review"]
    confident_correct = sum(1 for e in confident if e["correct"])

    labels = list(CATEGORIES)
    matrix = {exp: {pred: 0 for pred in labels} for exp in labels}
    for e in answered:
        matrix[e["expected"]][e["predicted"]] += 1

    per_class = {}
    for lab in labels:
        members = [e for e in answered if e["expected"] == lab]
        per_class[lab] = {"notes": len(members), "correct": sum(1 for e in members if e["correct"])}

    conf_right = [c["confidence"] for c in calls_ok if c["correct"]]
    conf_wrong = [c["confidence"] for c in calls_ok if not c["correct"]]

    def mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    return {
        "notes_total": len(entries),
        "notes_answered": n,
        "notes_without_answer": len(entries) - n,
        "calls_total": len(calls_all),
        "calls_failed": sum(1 for c in calls_all if c["error"]),
        "calls_from_cache": sum(1 for c in calls_all if c["cached"]),
        "accuracy_majority": correct / n if n else None,
        "notes_correct": correct,
        "notes_correct_via_also_acceptable": sum(1 for e in answered if e["via_alternative"]),
        "accuracy_per_call": (sum(1 for c in calls_ok if c["correct"]) / len(calls_ok)) if calls_ok else None,
        "consistency_all_repeats_agree": (sum(1 for e in answered if e["all_agree"]) / n) if n else None,
        "needs_review_rate_calls": (sum(1 for c in calls_ok if c["category"] == "Needs Review") / len(calls_ok)) if calls_ok else None,
        "uncertain_flag_rate_calls": (sum(1 for c in calls_ok if c["needs_review_flag"]) / len(calls_ok)) if calls_ok else None,
        "coverage_confident": (len(confident) / n) if n else None,
        "accuracy_when_confident": (confident_correct / len(confident)) if confident else None,
        "confident_notes": len(confident),
        "mean_confidence_when_right": mean(conf_right),
        "mean_confidence_when_wrong": mean(conf_wrong),
        "confusion_matrix": matrix,
        "per_class": per_class,
    }


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def render_report(entries: list[dict[str, Any]], s: dict[str, Any], meta: dict[str, Any],
                  detailed: bool) -> str:
    L: list[str] = []
    L.append(f"# Benchmark report: {meta['run_id']}\n")
    L.append("| Setting | Value |\n|---|---|")
    for k in ("model", "split", "repeats", "label", "guidelines_sha256_8", "dataset_notes", "folder_path_sent_to_model"):
        L.append(f"| {k} | {meta[k]} |")
    L.append("")

    if s["notes_without_answer"] or s["calls_failed"]:
        L.append(f"> **Incomplete run:** {s['calls_failed']} call(s) failed and "
                 f"{s['notes_without_answer']} note(s) have no answer. Re-run the same command; "
                 "cached answers are reused and only the failures are retried.\n")

    L.append("## Headline numbers\n")
    L.append("| Metric | Value | What it means |\n|---|---|---|")
    L.append(f"| Accuracy (majority of repeats) | **{s['notes_correct']}/{s['notes_answered']} = {pct(s['accuracy_majority'])}** | notes where the most common answer matched your label |")
    if s["notes_correct_via_also_acceptable"]:
        L.append(f"| ...of which via also_acceptable | {s['notes_correct_via_also_acceptable']} | matched your second-choice label |")
    L.append(f"| Accuracy per single call | {pct(s['accuracy_per_call'])} | average over every individual call, so it includes the model's wobble |")
    L.append(f"| Consistency | {pct(s['consistency_all_repeats_agree'])} | notes where every repeat gave the same category |")
    L.append(f"| Needs Review rate | {pct(s['needs_review_rate_calls'])} | share of calls answering Needs Review |")
    L.append(f"| Coverage (confident answers) | {pct(s['coverage_confident'])} ({s['confident_notes']} notes) | notes where the model committed to a real category |")
    L.append(f"| Accuracy when confident | {pct(s['accuracy_when_confident'])} | accuracy on those notes only. Always saying Needs Review would score 0% coverage, not a high score |")
    L.append(f"| Uncertainty flag rate | {pct(s['uncertain_flag_rate_calls'])} | calls with needs_review=true, even if a category was given |")
    L.append(f"| Mean confidence, right vs wrong | {pct(s['mean_confidence_when_right'])} vs {pct(s['mean_confidence_when_wrong'])} | if these are close, the confidence score is not usable as a threshold |")
    L.append("")
    L.append(f"With only {s['notes_answered']} notes, one note is worth about "
             f"{(100 / s['notes_answered']):.0f} points. Treat this as error analysis, not a precise score.\n"
             if s["notes_answered"] else "")

    L.append("## Confusion matrix (rows = your label, columns = model)\n")
    L.append("`Inbox` in your dataset is scored as `Needs Review`.\n")
    cols = list(CATEGORIES)
    L.append("| you \\ model | " + " | ".join(cols) + " |")
    L.append("|---|" + "---|" * len(cols))
    for exp in cols:
        row = s["confusion_matrix"][exp]
        L.append(f"| **{exp}** | " + " | ".join(str(row[c]) if row[c] else "." for c in cols) + " |")
    L.append("")

    L.append("## Per category\n")
    L.append("| Your label | Notes | Correct | Note |\n|---|---|---|---|")
    for lab, d in s["per_class"].items():
        if d["notes"]:
            warn = "tiny sample, do not read into this" if d["notes"] < SMALL_N else ""
            L.append(f"| {lab} | {d['notes']} | {d['correct']} | {warn} |")
    L.append("")

    if not detailed:
        L.append("## Per-note details\n\n*Hidden on purpose for the holdout set, so you do not tune Persona.md "
                 "against it. Only aggregate numbers are shown.*\n")
        return "\n".join(L)

    wrong = [e for e in entries if e["correct"] is False]
    L.append(f"## Error analysis: {len(wrong)} wrong note(s)\n")
    L.append("Read each one and ask: is my label debatable, is Persona.md unclear, or did the model misread the note?\n")
    for e in wrong:
        votes = ", ".join(f"{c['category']} ({c['confidence']:.0%})" for c in e["calls"] if c["category"])
        first = next((c["result"] for c in e["calls"] if c["result"] and c["category"] == e["predicted"]), {})
        L.append(f"### {e['note']}")
        L.append(f"- **You said:** {e['expected_raw']}. *{e['reasoning']}*")
        L.append(f"- **Model said (majority):** {e['predicted']}. All repeats: {votes}")
        L.append(f"- **Model's reason:** {first.get('destination_reason', '')}")
        L.append(f"- **Model's reading of the note:** {first.get('purpose', '')}")
        if first.get("uncertainties"):
            L.append("- **Model's uncertainties:** " + "; ".join(first["uncertainties"]))
        L.append("")

    unstable = [e for e in entries if e["correct"] and not e["all_agree"]]
    if unstable:
        L.append("## Correct but unstable (repeats disagreed)\n")
        for e in unstable:
            votes = ", ".join(c["category"] for c in e["calls"] if c["category"])
            L.append(f"- {e['note']}: expected {e['expected_raw']}; repeats gave {votes}")
        L.append("")

    errs = [(e["note"], c["repeat"], c["error"]) for e in entries for c in e["calls"] if c["error"]]
    if errs:
        L.append("## Failed calls\n")
        for note, rep, err in errs:
            L.append(f"- {note} #{rep}: {err}")
        L.append("")

    L.append("## All notes\n")
    L.append("| Note | You | Model | Agreement | OK |\n|---|---|---|---|---|")
    for e in entries:
        ok = "n/a" if e["correct"] is None else ("yes" if e["correct"] else "NO")
        L.append(f"| {e['note']} | {e['expected_raw']} | {e['predicted'] or 'n/a'} | {pct(e['agreement'])} | {ok} |")
    L.append("")
    return "\n".join(L)


def write_outputs(run_dir: Path, entries: list[dict[str, Any]], s: dict[str, Any],
                  meta: dict[str, Any], detailed: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "metrics": s}, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(render_report(entries, s, meta, detailed), encoding="utf-8")
    if detailed:  # utf-8-sig so Excel opens Chinese file names correctly
        with (run_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["note", "split", "expected", "acceptable", "repeat", "predicted",
                        "confidence", "needs_review_flag", "correct", "cached", "note_sha256",
                        "error", "destination_reason"])
            for e in entries:
                for c in e["calls"]:
                    w.writerow([e["note"], e["split"], e["expected_raw"], "|".join(e["acceptable"]),
                                c["repeat"], c["category"] or "", c["confidence"] if c["confidence"] is not None else "",
                                c["needs_review_flag"] if c["needs_review_flag"] is not None else "",
                                c.get("correct", ""), c["cached"], e["note_sha256"], c["error"] or "",
                                (c["result"] or {}).get("destination_reason", "")])


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gemini-note-benchmark",
        description="Score a model's PARA classification against your own labels. Read-only.")
    p.add_argument("--vault", required=True, type=Path, help="Path to the Obsidian vault (read-only).")
    p.add_argument("--guidelines", required=True, type=Path, help="Path to Persona.md.")
    p.add_argument("--dataset", type=Path, default=Path("benchmark/dataset.json"),
                   help="Your answer key (default: benchmark/dataset.json). cache/ and results/ are created beside it.")
    p.add_argument("--split", choices=["dev", "holdout", "all"], default="dev",
                   help="Which notes to run. Default: dev. holdout/all need --final.")
    p.add_argument("--final", action="store_true",
                   help="Confirm you want to touch the holdout set (do this once, at the very end).")
    p.add_argument("--repeats", type=int, default=3, help="Calls per note (default 3).")
    p.add_argument("--model", help="Override GEMINI_MODEL from .env.")
    p.add_argument("--delay", type=float, default=3.0, help="Seconds between live API calls (default 3).")
    p.add_argument("--label", default="", help="Short tag for this run, e.g. persona-v2.")
    p.add_argument("--show-folder", action="store_true",
                   help="Send the note's folder path to the model, like the review tool does. "
                        "Default: send the file name only, so a filed note's folder cannot leak the answer.")
    p.add_argument("--refresh", action="store_true", help="Ignore cached answers and call the model again.")
    p.add_argument("--dry-run", action="store_true",
                   help="Check dataset and vault, show how many calls are cached vs new. No API calls, no key needed.")
    return p


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles choke on Chinese file names otherwise
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = build_parser().parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1.")
    if args.delay < 0:
        raise SystemExit("--delay cannot be negative.")
    if args.split in {"holdout", "all"} and not args.final:
        raise SystemExit(
            "The holdout set is for ONE final check after you have finished tuning Persona.md.\n"
            "Add --final to confirm. Per-note details are hidden for holdout runs.")

    vault = args.vault.expanduser().resolve()
    dataset_path = args.dataset.expanduser().resolve()
    bench_dir = dataset_path.parent
    if bench_dir == vault or vault in bench_dir.parents:
        raise SystemExit("The benchmark folder must be outside the Obsidian vault.")

    try:
        all_rows = load_dataset(dataset_path)
        rows = [r for r in all_rows if args.split == "all" or r["split"] == args.split]
        if not rows:
            raise ValueError(f"No notes in split {args.split!r}.")
        paths = resolve_notes(vault, rows)
        from .config import load_settings, read_guidelines
        guidelines_text = read_guidelines(args.guidelines.expanduser().resolve())
    except Exception as exc:
        raise SystemExit(f"Setup failed: {exc}") from exc

    # Model name: only needs the .env file when a live call is really made.
    holder: dict[str, Any] = {}

    def model_name() -> str:
        if "model" not in holder:
            if args.model:
                holder["model"] = args.model
            else:
                try:
                    holder["model"] = load_settings()[1]
                except RuntimeError:
                    holder["model"] = "gemini-2.5-flash"  # key only matters for live calls
        return holder["model"]

    def get_classifier() -> Classifier:
        from .analyzer import GeminiNoteAnalyzer
        api_key, _ = load_settings()
        return GeminiNoteAnalyzer(api_key, model_name()).analyse

    model = model_name()
    run_id = "_".join(x for x in [datetime.now().strftime("%Y%m%d-%H%M%S"), args.label, args.split] if x)
    detailed = args.split == "dev"
    meta = {
        "run_id": run_id, "model": model, "split": args.split, "repeats": args.repeats,
        "label": args.label or "-", "guidelines_sha256_8": hashlib.sha256(guidelines_text.encode("utf-8")).hexdigest()[:8],
        "dataset_notes": len(rows), "folder_path_sent_to_model": args.show_folder,
    }
    print(f"Run: {run_id}\nModel: {model}\nNotes: {len(rows)} ({args.split}) x {args.repeats} repeats "
          f"= {len(rows) * args.repeats} calls\nPersona hash: {meta['guidelines_sha256_8']}\n")

    try:
        entries = run_benchmark(
            rows=rows, paths=paths, vault=vault, guidelines=guidelines_text, model=model,
            repeats=args.repeats, cache_dir=bench_dir / "cache", get_classifier=get_classifier,
            delay=args.delay, show_folder=args.show_folder, refresh=args.refresh, dry_run=args.dry_run)
    except KeyboardInterrupt:
        raise SystemExit(1)

    if args.dry_run:
        return
    s = score(entries)
    run_dir = bench_dir / "results" / run_id
    write_outputs(run_dir, entries, s, meta, detailed)
    print(f"\nAccuracy (majority): {s['notes_correct']}/{s['notes_answered']} = {pct(s['accuracy_majority'])}"
          f"   consistency: {pct(s['consistency_all_repeats_agree'])}"
          f"   needs-review rate: {pct(s['needs_review_rate_calls'])}")
    print(f"Report: {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
