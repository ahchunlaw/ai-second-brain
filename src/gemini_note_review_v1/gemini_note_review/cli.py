from __future__ import annotations

import time
import argparse
from pathlib import Path

from .analyzer import GeminiNoteAnalyzer
from .automove import DEFAULT_ARCHIVE_CONFIDENCE, DEFAULT_MIN_CONFIDENCE, run_auto
from .config import load_settings, read_guidelines
from .review import append_audit, review_one
from .vault import current_category, default_output_dir, discover_notes, read_note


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
    parser.add_argument("--auto", action="store_true",
                        help="File confident notes WITHOUT asking. Only notes outside the PARA folders (Inbox, root) are "
                             "considered; unsure ones stay put. Writes a summary and can be undone.")
    parser.add_argument("--plan", action="store_true",
                        help="Like --auto, but move nothing: analyse and write the summary of what WOULD move.")
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE,
                        help=f"Bar for Projects/Areas/Resources in --auto/--plan (default {DEFAULT_MIN_CONFIDENCE}).")
    parser.add_argument("--archive-confidence", type=float, default=DEFAULT_ARCHIVE_CONFIDENCE,
                        help=f"Higher bar for Archives (default {DEFAULT_ARCHIVE_CONFIDENCE}).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    vault = args.vault.expanduser().resolve()
    guidelines_path = args.guidelines.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else default_output_dir(vault)
    auto = args.auto or args.plan
    for name, value in (("--min-confidence", args.min_confidence), ("--archive-confidence", args.archive_confidence)):
        if not 0 <= value <= 1:
            raise SystemExit(f"{name} must be between 0 and 1.")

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

    log_path = output / "review_log.jsonl"
    output.mkdir(parents=True, exist_ok=True)

    if auto:
        unfiled = [n for n in notes if current_category(vault, n) is None]
        selected = unfiled[:args.limit]
        mode = "plan" if args.plan else "auto"
        print(f"Vault: {vault}\nModel: {args.model or configured_model}   Mode: {mode}")
        print(f"{len(notes) - len(unfiled)} note(s) already in a PARA folder will not be touched. "
              f"{len(unfiled)} outside PARA; analysing {len(selected)} this run.")
        if not selected:
            print("Nothing to file.")
            return
        run_auto(vault, selected, analyzer, guidelines, output, mode, args.min_confidence, args.archive_confidence,
                 args.delay, args.max_note_chars, args.model or configured_model, len(notes) - len(unfiled))
        return

    selected = notes[:args.limit]

    print(f"Vault: {vault}")
    print(f"Guidelines: {guidelines_path}")
    print(f"Model: {args.model or configured_model}")
    print(f"Eligible notes: {len(notes)}; this run: {len(selected)}")
    print("Each note is sent separately. Nothing moves without your explicit approval.")

    for index, note_path in enumerate(selected, start=1):
        relative = str(note_path.relative_to(vault))
        print(f"\n[{index}/{len(selected)}] Analysing {relative} ...")
        
        should_stop = False
        action = "continue"
        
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
