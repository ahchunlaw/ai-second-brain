from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .vault import current_category, destination_for, safe_move


def print_analysis(relative_path: str, result: dict[str, Any], current: str | None,
                   destination: Path) -> None:
    print("\n" + "=" * 78)
    print(f"NOTE: {relative_path}")
    print("=" * 78)
    print(f"Main subject:          {result['main_subject']}")
    print(f"Summary:                {result['summary']}")
    print(f"Purpose:                {result['purpose']}")
    print(f"Current relevance:      {result['current_relevance']}")
    print(f"Future utility:         {result['future_utility']}")
    print(f"Information condition:  {result['information_condition']}")
    print(f"\nGemini recommendation:  {result['para_category']}")
    print(f"Confidence:             {result['confidence']:.0%}")
    print(f"Needs review:           {result['needs_review']}")
    print(f"Reason:                 {result['destination_reason']}")
    print(f"Current category:       {current or 'Root / non-PARA'}")
    print(f"Proposed destination:   {destination}")
    if result.get("related_topics"):
        print("Related topics:         " + ", ".join(result["related_topics"]))
    if result.get("uncertainties"):
        print("Uncertainties:")
        for item in result["uncertainties"]:
            print(f"  - {item}")


def append_audit(log_path: Path, relative_path: str, result: dict[str, Any],
                 decision: str, final_path: str | None = None, extra: dict[str, Any] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "note": relative_path,
        "analysis": result,
        "decision": decision,
        "final_path": final_path,
    }
    if extra:
        record.update(extra)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def review_one(vault: Path, note_path: Path, result: dict[str, Any],
               log_path: Path) -> str:
    relative = str(note_path.relative_to(vault))
    category = result["para_category"]

    if category == "Needs Review":
        print_analysis(relative, result, current_category(vault, note_path), note_path.parent)
        print("\nGemini selected Needs Review. No move will be offered.")
        append_audit(log_path, relative, result, "needs_review")
        return "continue"

    destination_dir = destination_for(vault, category)
    print_analysis(relative, result, current_category(vault, note_path), destination_dir)

    if result.get("needs_review"):
        print("\nReview flag: Gemini is uncertain. Please inspect the reasoning carefully.")

    current = current_category(vault, note_path)
    if current == category:
        print("\nThis note is already inside the recommended PARA category.")
        print("Its existing subfolder location will be preserved.")
        append_audit(log_path, relative, result, "already_correct")
        return "continue"

    answer = input("\nMove this note to the proposed destination? [y]es / [n]o / [q]uit: ").strip().lower()
    if answer in {"q", "quit"}:
        append_audit(log_path, relative, result, "quit")
        return "quit"
    if answer not in {"y", "yes"}:
        append_audit(log_path, relative, result, "skipped")
        print("Skipped. The note was not changed.")
        return "continue"

    try:
        final_path = safe_move(note_path, destination_dir)
    except Exception as exc:
        append_audit(log_path, relative, result, f"move_failed: {type(exc).__name__}: {exc}")
        print(f"Move failed; original note was not overwritten: {exc}")
        return "continue"

    append_audit(log_path, relative, result, "moved", str(final_path))
    print(f"Moved to: {final_path}")
    return "continue"
