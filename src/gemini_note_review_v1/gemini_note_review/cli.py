from __future__ import annotations

import time
import argparse
from pathlib import Path

from .analyzer import GeminiNoteAnalyzer
from .config import load_settings, read_guidelines
from .review import append_audit, review_one
from .vault import discover_notes, read_note


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyse Obsidian notes one at a time and ask before moving."
    )
    parser.add_argument("--vault", required=True, type=Path, help="Path to the Obsidian vault.")
    parser.add_argument("--guidelines", required=True, type=Path, help="Path to Persona.md / PARA guidelines.")
    parser.add_argument("--output", type=Path, help="Output directory (default: sibling <VaultName>_gemini_review).")
    parser.add_argument("--limit", type=int, default=5, help="Maximum notes to analyse in this run (default: 5).")
    parser.add_argument("--model", help="Override GEMINI_MODEL from .env.")
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Seconds to wait between notes (default: 3). Use 0 to disable.",
    )
    parser.add_argument("--max-note-chars", type=int, default=0, help="Maximum note characters sent to Gemini. 0 means no limit.",)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    vault = args.vault.expanduser().resolve()
    guidelines_path = args.guidelines.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else vault.parent / f"{vault.name}_gemini_review"

    if args.max_note_chars < 0:
        raise SystemExit("--max-note-chars cannot be negative.")

    if args.delay < 0:
        raise SystemExit("--delay cannot be negative.")

    if args.limit < 1:
        raise SystemExit("--limit must be at least 1.")
    if output == vault or vault in output.parents:
        raise SystemExit("Output directory must be outside the Obsidian vault.")

    try:
        api_key, configured_model = load_settings()
        guidelines = read_guidelines(guidelines_path)
        analyzer = GeminiNoteAnalyzer(api_key, args.model or configured_model)
        notes = discover_notes(vault)
    except Exception as exc:
        raise SystemExit(f"Setup failed: {exc}") from exc

    if not notes:
        print("No eligible Markdown notes found.")
        return

    selected = notes[:args.limit]
    log_path = output / "review_log.jsonl"
    output.mkdir(parents=True, exist_ok=True)

    print(f"Vault: {vault}")
    print(f"Guidelines: {guidelines_path}")
    print(f"Model: {args.model or configured_model}")
    print(f"Eligible notes: {len(notes)}; this run: {len(selected)}")
    print("Each note is sent separately. Nothing moves without your explicit approval.")

    for index, note_path in enumerate(selected, start=1):
        relative = str(note_path.relative_to(vault))
        print(f"\n[{index}/{len(selected)}] Analysing {relative} ...")
        
        should_stop = False
        
        try:
            note_text = read_note(note_path)
            original_length = len(note_text)
            
            if args.max_note_chars > 0 and original_length > args.max_note_chars:
                note_text = note_text[:args.max_note_chars] + "\n\n[NOTE TRUNCATED FOR TESTING]"
                print(f"Input shortened: {original_length:,} -> {len(note_text):,} characters")
            else:
                print(f"Input length: {original_length:,} characters")
            if not note_text.strip():
                print("Empty note; skipped.")
                append_audit(log_path, relative, {"error": "empty note"}, "empty")
            else:
                result = analyzer.analyse(guidelines, relative, note_text)
                action = review_one(vault, note_path, result, log_path)
            if action == "quit":
                should_stop = True
        except KeyboardInterrupt:
            print("\nInterrupted. No pending move was performed.")
            break
        except Exception as exc:
            print(f"Analysis failed for {relative}: {type(exc).__name__}: {exc}")
            append_audit(log_path, relative, {"error": f"{type(exc).__name__}: {exc}"}, "analysis_failed")
        if should_stop:
            print("Review session stopped.")
            break
        
        if index < len(selected) and args.delay > 0:
            print(f"\nWaiting {args.delay:g} seconds before next note...")
            try:
                time.sleep(args.delay)
            except KeyboardInterrupt:
                print("\nInterrupted. Review session stopped.")
                break

    print(f"\nReview log: {log_path}")
    print("Session complete. Notes that you skipped were left unchanged.")
