"""Move one note yourself, undo an automatic session, and turn your corrections into test data.

    python -m gemini_note_review.move "Entertainment" Areas          # put a note in a category
    python -m gemini_note_review.move "Entertainment" Areas --subfolder Media
    python -m gemini_note_review.move "Entertainment" Inbox          # send it back to Inbox
    python -m gemini_note_review.move --sessions                     # list automatic sessions
    python -m gemini_note_review.move --undo-session last            # undo the latest automatic session
    python -m gemini_note_review.move --export-corrections corrections.json

Nothing is overwritten. Every move is appended to review_log.jsonl. When you move a note that Gemini filed
(or left in Inbox) to a DIFFERENT category, that is recorded as a correction: a labelled example you can add
to the classification benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import default_vault
from .reindex import note_moved
from .review import append_audit
from .vault import default_output_dir, destination_for, discover_notes, safe_move

ALIASES = {"project": "Projects", "projects": "Projects", "area": "Areas", "areas": "Areas",
           "resource": "Resources", "resources": "Resources", "archive": "Archives", "archives": "Archives",
           "inbox": "Inbox"}


class MoveError(Exception):
    """A problem the user can fix by changing what they typed."""


def read_log(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    records = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a half-written line must not break undo
    return records


def parse_category(text: str) -> str:
    cat = ALIASES.get(text.strip().casefold())
    if not cat:
        raise MoveError(f"Unknown category {text!r}. Use one of: Projects, Areas, Resources, Archives, Inbox.")
    return cat


def _key(text: str) -> str:
    return text.replace("\\", "/").strip().casefold()


def find_note(vault: Path, query: str) -> Path:
    """A note by name ('Entertainment'), file name, or path relative to the vault."""
    q = _key(query)
    q_md = q if q.endswith(".md") else q + ".md"
    notes = discover_notes(vault)
    rel = lambda p: _key(p.relative_to(vault).as_posix())  # noqa: E731
    exact = [p for p in notes if rel(p) == q_md or rel(p).endswith("/" + q_md)]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise MoveError(f"{query!r} matches {len(exact)} notes; give the path instead:\n  "
                        + "\n  ".join(p.relative_to(vault).as_posix() for p in exact))
    close = [p for p in notes if q in rel(p)][:5]
    hint = ("\nDid you mean:\n  " + "\n  ".join(p.relative_to(vault).as_posix() for p in close)) if close else ""
    raise MoveError(f"No note named {query!r}.{hint}")


def rename_note(vault: Path, query: str, new_name: str) -> tuple[str, str]:
    """Rename a note in its own folder. Never overwrites. Returns (old path, new path) in the vault."""
    note = find_note(vault, query)
    name = new_name.strip()
    if name.lower().endswith(".md"):
        name = name[:-3].strip()
    if not name or name.startswith(".") or set(name) & set('\\/:*?"<>|#^[]'):
        raise MoveError('Give a plain name without \\ / : * ? " < > | # ^ [ ]')
    target = note.with_name(name + ".md")
    if any(p != note and p.name.casefold() == target.name.casefold() for p in discover_notes(vault)):
        raise MoveError(f"A note called {name!r} already exists; pick another name.")
    old = note.relative_to(vault).as_posix()
    try:
        note.rename(target)
    except OSError as exc:
        raise MoveError(str(exc)) from exc
    note_moved(vault, old, target)
    return old, target.relative_to(vault).as_posix()


def ai_view(records: list[dict[str, Any]], vault: Path, note_path: Path) -> dict[str, Any]:
    """Gemini's latest analysis of this note (found by where it was filed, or where it was analysed)."""
    rel = _key(note_path.relative_to(vault).as_posix())
    here = note_path.resolve()
    for rec in reversed(records):
        analysis = rec.get("analysis") or {}
        if "para_category" not in analysis:
            continue
        fp = rec.get("final_path")
        if (fp and Path(fp).resolve() == here) or _key(rec.get("note", "")) == rel:
            return analysis
    return {}


def move_note(vault: Path, output: Path, query: str, category: str, subfolder: str | None = None,
              dry_run: bool = False) -> dict[str, Any]:
    category = parse_category(category)
    note = find_note(vault, query)
    from_rel = note.relative_to(vault).as_posix()
    base = vault / "Inbox" if category == "Inbox" else destination_for(vault, category)
    dest_dir = base / subfolder if subfolder else base
    if note.parent.resolve() == dest_dir.resolve():
        raise MoveError(f"{from_rel} is already in {dest_dir.relative_to(vault).as_posix()}.")
    target = dest_dir / note.name
    result: dict[str, Any] = {"note": from_rel, "to": target.relative_to(vault).as_posix(), "category": category,
                              "dry_run": dry_run}
    if dry_run:
        return result
    log_path = output / "review_log.jsonl"
    ai = ai_view(read_log(log_path), vault, note)
    try:
        final = safe_move(note, dest_dir)
    except FileExistsError as exc:
        raise MoveError(str(exc)) from exc
    note_moved(vault, from_rel, final)
    append_audit(log_path, from_rel, {}, "manual_move", str(final), extra={
        "session": f"manual-{datetime.now().strftime('%Y%m%d-%H%M%S')}", "mode": "manual", "from_path": from_rel,
        "to_category": category, "ai_category": ai.get("para_category"), "ai_confidence": ai.get("confidence")})
    result["ai_category"] = ai.get("para_category")
    return result


# ---------------------------------------------------------------- sessions and undo
def list_sessions(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sessions: dict[str, dict[str, Any]] = {}
    for rec in records:
        sid = rec.get("session")
        if not sid or rec.get("decision") != "auto_moved":
            continue
        s = sessions.setdefault(sid, {"session": sid, "moved": 0, "when": rec.get("timestamp_utc", "")})
        s["moved"] += 1
    return list(sessions.values())


def undo_session(vault: Path, output: Path, spec: str, dry_run: bool = False) -> dict[str, Any]:
    log_path = output / "review_log.jsonl"
    records = read_log(log_path)
    sessions = list_sessions(records)
    if not sessions:
        raise MoveError("No automatic session with moved notes was found in the log.")
    sid = sessions[-1]["session"] if spec == "last" else spec
    moves = [r for r in records if r.get("session") == sid and r.get("decision") == "auto_moved"]
    if not moves:
        raise MoveError(f"No moved notes recorded for session {sid!r}. Known sessions: "
                        + ", ".join(s["session"] for s in sessions))
    restored, skipped = [], []
    for rec in reversed(moves):
        src, dst = Path(rec["final_path"]), vault / rec["from_path"]
        if not src.is_file():
            skipped.append((rec["from_path"], "no longer where it was moved (you may have moved it since)"))
        elif dst.exists():
            skipped.append((rec["from_path"], "a file already exists at the original location"))
        elif dry_run:
            restored.append(rec["from_path"])
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
            try:
                note_moved(vault, src.resolve().relative_to(vault.resolve()).as_posix(), dst)
            except ValueError:
                pass  # moved from outside the vault: nothing to refresh
            append_audit(log_path, rec["from_path"], {}, "undone", str(dst), extra={
                "session": f"undo-{datetime.now().strftime('%Y%m%d-%H%M%S')}", "mode": "undo", "undid": sid})
            restored.append(rec["from_path"])
    return {"session": sid, "restored": restored[::-1], "skipped": skipped[::-1], "dry_run": dry_run}


# ---------------------------------------------------------------- corrections -> benchmark rows
def export_corrections(output: Path, destination: Path) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    ignored_same_family = 0
    for rec in read_log(output / "review_log.jsonl"):
        if rec.get("decision") != "manual_move" or not rec.get("ai_category"):
            continue
        ai, user = rec["ai_category"], rec.get("to_category")
        if ai == user:
            continue
        if {ai, user} == {"Areas", "Resources"}:
            ignored_same_family += 1  # these two are treated as interchangeable, so not an AI mistake
            continue
        name = Path(rec["final_path"]).stem
        conf = rec.get("ai_confidence")
        rows[name.casefold()] = {
            "note": name, "expected_category": user, "split": "dev",
            "reasoning": f"Corrected by me: Gemini said {ai}"
                         + (f" ({conf:.0%} confident)" if isinstance(conf, (int, float)) else "")
                         + f"; I moved it to {user}."}
    destination.write_text(json.dumps(list(rows.values()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"rows": len(rows), "path": destination, "ignored_areas_resources": ignored_same_family}


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="move", description="Move a note yourself, undo an automatic session, "
                                                         "or export your corrections.")
    p.add_argument("note", nargs="?", help="Note name, file name, or path relative to the vault.")
    p.add_argument("category", nargs="?", help="Projects, Areas, Resources, Archives or Inbox.")
    p.add_argument("--subfolder", help="Put the note in this subfolder of the category.")
    p.add_argument("--vault", type=Path, default=default_vault(), help="Obsidian vault (default: SECOND_BRAIN_VAULT from .env).")
    p.add_argument("--output", type=Path, help="Where review_log.jsonl lives (default: <VaultName>_gemini_review beside the vault).")
    p.add_argument("--dry-run", action="store_true", help="Show what would happen; change nothing.")
    p.add_argument("--sessions", action="store_true", help="List automatic sessions that moved notes.")
    p.add_argument("--undo-session", metavar="ID|last", help="Move every note of that automatic session back.")
    p.add_argument("--export-corrections", type=Path, metavar="FILE",
                   help="Write your corrections as classification-benchmark rows (to merge into dataset.json by hand).")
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
    vault = args.vault.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else default_output_dir(vault)
    try:
        if args.sessions:
            sessions = list_sessions(read_log(output / "review_log.jsonl"))
            for s in sessions:
                print(f"{s['session']}  {s['moved']} note(s) moved")
            if not sessions:
                print("No automatic sessions with moved notes yet.")
        elif args.undo_session:
            r = undo_session(vault, output, args.undo_session, args.dry_run)
            print(("Would restore" if r["dry_run"] else "Restored") + f" {len(r['restored'])} note(s) from {r['session']}:")
            for p in r["restored"]:
                print(f"  {p}")
            for p, why in r["skipped"]:
                print(f"  skipped {p}: {why}")
        elif args.export_corrections:
            r = export_corrections(output, args.export_corrections)
            print(f"Wrote {r['rows']} correction row(s) to {r['path']}.")
            if r["ignored_areas_resources"]:
                print(f"Ignored {r['ignored_areas_resources']} Areas<->Resources change(s): those two are treated as interchangeable.")
            print("Review the rows, then add them to your dataset.json (rows need a unique note name).")
        elif args.note and args.category:
            r = move_note(vault, output, args.note, args.category, args.subfolder, args.dry_run)
            print(("Would move" if r["dry_run"] else "Moved") + f": {r['note']}  ->  {r['to']}")
            ai = r.get("ai_category")
            if ai and ai != r["category"] and not r["dry_run"]:
                print(f"(Gemini had said {ai}; this is recorded as a correction.)")
        else:
            raise SystemExit("Usage: move NOTE CATEGORY   |   move --sessions   |   move --undo-session ID|last   |   "
                             "move --export-corrections FILE")
    except MoveError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
