"""Keep the LIVE index's note locations current after a move, without re-embedding.

A moved note keeps its content, so its passages and vectors stay valid; only its path, folder and
PARA category change. `move`, `undo` and `--auto` call note_moved() after each real move. It only
touches the index named by SECOND_BRAIN_DB, and only when the vault is SECOND_BRAIN_VAULT, so a test
vault can never change your live index. It never raises: if it cannot update, run `sync` later.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import default_db, default_vault
from .vault import current_category


def refresh_location(db: Path, vault: Path, from_rel: str, new_path: Path) -> bool:
    """Point the indexed note at its new location. Returns True if a row was updated."""
    new_rel = new_path.resolve().relative_to(vault.resolve()).as_posix()
    parts = new_rel.split("/")
    folder = parts[0] if len(parts) > 1 else ""
    para = current_category(vault, new_path) or ""
    con = sqlite3.connect(db)
    try:
        cur = con.execute("UPDATE notes SET path=?, folder=?, para=? WHERE path=?",
                          (new_rel, folder, para, from_rel))
        con.commit()
        return cur.rowcount > 0
    finally:
        con.close()


def note_moved(vault: Path, from_rel: str, new_path: Path) -> bool:
    """Best effort. False means the index was left alone (not configured, other vault, or an error)."""
    try:
        db, live_vault = default_db(), default_vault()
        if not db or not live_vault or not db.is_file():
            return False
        if live_vault.resolve() != vault.resolve():
            return False
        return refresh_location(db, vault, from_rel, new_path)
    except Exception:
        return False
