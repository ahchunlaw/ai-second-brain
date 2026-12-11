"""Automatic filing: which notes may be moved without asking, and the summary of what happened.

Rules (the safety net around letting the AI move files)
-------------------------------------------------------
* Only notes that are NOT yet inside a PARA folder are analysed or moved (Inbox, vault root, any other
  folder). A note you filed yourself is your decision; it is never touched.
* A note moves only when Gemini chose Projects, Areas, Resources or Archives, did not flag itself as
  uncertain, and its confidence reaches the bar: MIN for Projects/Areas/Resources, a higher bar for Archives
  (calling something finished is the claim a note rarely proves by itself).
* Everything else stays where it is, and the summary says why.
* Nothing is ever overwritten; a name clash leaves the note in place and is reported.
* Every decision is appended to review_log.jsonl with the session id, so a session can be undone.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .reindex import note_moved
from .review import append_audit
from .vault import current_category, destination_for, read_note, safe_move

DEFAULT_MIN_CONFIDENCE = 0.80
DEFAULT_ARCHIVE_CONFIDENCE = 0.90


def new_session_id(prefix: str = "auto") -> str:
    return f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def decide(result: dict[str, Any], current: str | None, min_confidence: float = DEFAULT_MIN_CONFIDENCE,
           archive_confidence: float = DEFAULT_ARCHIVE_CONFIDENCE) -> tuple[str, str]:
    """('move' | 'stay', why). Pure policy, no I/O."""
    category = result.get("para_category")
    confidence = float(result.get("confidence", 0.0))
    if current is not None:
        return "stay", f"already filed in {current} by you; Gemini suggests {category} (not moved)"
    if category == "Needs Review":
        return "stay", "Gemini chose Needs Review"
    if result.get("needs_review"):
        return "stay", f"Gemini suggested {category} but flagged it as uncertain"
    bar = archive_confidence if category == "Archives" else min_confidence
    if confidence < bar:
        return "stay", f"confidence {confidence:.0%} is below the {bar:.0%} bar for {category}"
    return "move", f"{category} at {confidence:.0%} confidence"


def process_note(vault: Path, note_path: Path, result: dict[str, Any], log_path: Path, session: str, mode: str,
                 min_confidence: float, archive_confidence: float) -> dict[str, Any]:
    """Decide and (unless mode is 'plan') move one analysed note. Returns the summary entry."""
    rel = note_path.relative_to(vault).as_posix()
    current = current_category(vault, note_path)
    action, why = decide(result, current, min_confidence, archive_confidence)
    category = result.get("para_category")
    entry: dict[str, Any] = {"note": rel, "from": rel, "to": None, "category": category,
                             "confidence": float(result.get("confidence", 0.0)), "why": why,
                             "ai_reason": result.get("destination_reason", ""), "action": "stayed"}
    extra = {"session": session, "mode": mode, "from_path": rel, "reason": why}
    if action == "stay":
        append_audit(log_path, rel, result, "auto_stayed", extra=extra)
        return entry
    dest_dir = destination_for(vault, category)
    if mode == "plan":
        entry.update(action="would_move", to=(dest_dir / note_path.name).relative_to(vault).as_posix()
                     if dest_dir.is_relative_to(vault) else str(dest_dir / note_path.name))
        append_audit(log_path, rel, result, "plan_move", extra=extra)
        return entry
    try:
        final = safe_move(note_path, dest_dir)
    except Exception as exc:  # name clash, permissions, file open elsewhere
        entry.update(action="failed", why=f"move failed, note left in place: {exc}")
        append_audit(log_path, rel, result, f"move_failed: {type(exc).__name__}: {exc}", extra=extra)
        return entry
    entry.update(action="moved", to=final.relative_to(vault).as_posix())
    note_moved(vault, rel, final)
    append_audit(log_path, rel, result, "auto_moved", str(final), extra=extra)
    return entry


# ---------------------------------------------------------------- the summary
def _cell(text: Any, limit: int = 140) -> str:
    t = " ".join(str(text).split())
    t = t if len(t) <= limit else t[:limit - 1] + "…"
    return t.replace("|", "\\|")


def render_summary(session: str, mode: str, model: str, entries: list[dict[str, Any]], min_confidence: float,
                   archive_confidence: float, skipped_filed: int, interrupted: bool = False) -> str:
    by = lambda a: [e for e in entries if e["action"] == a]  # noqa: E731
    moved, would, stayed, failed = by("moved"), by("would_move"), by("stayed"), by("failed")
    head = "PLAN (nothing was moved)" if mode == "plan" else "automatic filing"
    L = [f"# Filing session {session}", "",
         f"- Mode: {head}   Model: {model}",
         f"- Bars: {min_confidence:.0%} for Projects, Areas and Resources; {archive_confidence:.0%} for Archives",
         f"- Analysed {len(entries)} note(s); {skipped_filed} already inside a PARA folder were left alone",
         f"- Result: {len(moved)} moved, {len(would)} would move, {len(stayed)} left in place, {len(failed)} failed"]
    if interrupted:
        L.append("- Stopped early (interrupted). Only the notes listed here were processed.")
    if moved or would:
        L += ["", "## Moved" if moved else "## Would move", "",
              "| Note | From | To | Confidence | Gemini's reason |", "|---|---|---|---|---|"]
        for e in moved or would:
            L.append(f"| {_cell(e['note'].rsplit('/', 1)[-1], 60)} | {_cell(e['from'], 60)} | {_cell(e['to'], 60)} | "
                     f"{e['confidence']:.0%} | {_cell(e['ai_reason'])} |")
    if stayed:
        L += ["", "## Left where they were", "", "| Note | Gemini said | Why it stayed |", "|---|---|---|"]
        for e in stayed:
            L.append(f"| {_cell(e['note'], 60)} | {e['category']} ({e['confidence']:.0%}) | {_cell(e['why'])} |")
    if failed:
        L += ["", "## Failed", "", "| Note | What happened |", "|---|---|"]
        for e in failed:
            L.append(f"| {_cell(e['note'], 60)} | {_cell(e['why'])} |")
    if moved:
        L += ["", "## Change your mind", "",
              "Move one note somewhere else (it is logged as a correction):", "",
              "```", 'python -m gemini_note_review.move "Note name" Areas', "```", "",
              "Undo this whole session:", "", "```", f"python -m gemini_note_review.move --undo-session {session}", "```"]
    return "\n".join(L) + "\n"


def write_summary(output: Path, session: str, text: str) -> Path:
    folder = output / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{session}.md"
    path.write_text(text, encoding="utf-8")
    return path


def _one_line(e: dict[str, Any]) -> str:
    if e["action"] == "moved":
        return f"  MOVED  {e['note']}  ->  {e['to']}  ({e['confidence']:.0%})"
    if e["action"] == "would_move":
        return f"  WOULD MOVE  {e['note']}  ->  {e['to']}  ({e['confidence']:.0%})"
    if e["action"] == "failed":
        return f"  FAILED  {e['note']}  ({e['why']})"
    return f"  STAYS  {e['note']}  ({e['why']})"


def run_auto(vault: Path, notes: list[Path], analyzer: Any, guidelines: str, output: Path, mode: str,
             min_confidence: float, archive_confidence: float, delay: float, max_note_chars: int, model: str,
             skipped_filed: int, session: str | None = None, sleep: Callable[[float], None] = time.sleep,
             log: Callable[[str], None] = print) -> dict[str, Any]:
    """Analyse each note, file the confident ones, write the summary. Always writes it, even if interrupted."""
    session = session or new_session_id("plan" if mode == "plan" else "auto")
    log_path = output / "review_log.jsonl"
    entries: list[dict[str, Any]] = []
    interrupted = False
    for i, note_path in enumerate(notes, start=1):
        rel = note_path.relative_to(vault).as_posix()
        log(f"[{i}/{len(notes)}] {rel}")
        extra = {"session": session, "mode": mode, "from_path": rel}
        try:
            text = read_note(note_path)
            if max_note_chars > 0 and len(text) > max_note_chars:
                text = text[:max_note_chars] + "\n\n[NOTE TRUNCATED FOR TESTING]"
            if not text.strip():
                entry = {"note": rel, "from": rel, "to": None, "category": "-", "confidence": 0.0,
                         "why": "empty note", "ai_reason": "", "action": "stayed"}
                append_audit(log_path, rel, {"error": "empty note"}, "empty", extra=extra)
            else:
                result = analyzer.analyse(guidelines, rel, text)
                entry = process_note(vault, note_path, result, log_path, session, mode, min_confidence,
                                     archive_confidence)
        except KeyboardInterrupt:
            interrupted = True
            break
        except Exception as exc:
            entry = {"note": rel, "from": rel, "to": None, "category": "-", "confidence": 0.0,
                     "why": f"analysis failed: {type(exc).__name__}: {exc}", "ai_reason": "", "action": "failed"}
            append_audit(log_path, rel, {"error": f"{type(exc).__name__}: {exc}"}, "analysis_failed", extra=extra)
        entries.append(entry)
        log(_one_line(entry))
        if i < len(notes) and delay > 0:
            try:
                sleep(delay)
            except KeyboardInterrupt:
                interrupted = True
                break
    text = render_summary(session, mode, model, entries, min_confidence, archive_confidence, skipped_filed, interrupted)
    path = write_summary(output, session, text)
    counts = {a: sum(1 for e in entries if e["action"] == a) for a in ("moved", "would_move", "stayed", "failed")}
    log(f"\nSession {session}: {counts['moved']} moved, {counts['would_move']} would move, "
        f"{counts['stayed']} left in place, {counts['failed']} failed ({skipped_filed} already filed, untouched).")
    log(f"Summary: {path}")
    if counts["moved"]:
        log(f"Undo this session:  python -m gemini_note_review.move --undo-session {session}")
    return {"session": session, "summary_path": path, "entries": entries, "interrupted": interrupted}
