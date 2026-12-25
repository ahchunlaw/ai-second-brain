"""Telegram bot commands. Plain text is captured; commands and questions are routed here.

Routing (route()):
  text starting with "/"   -> a command (see HELP)
  text ending in "?"       -> a question, answered from your notes with citations
  anything else            -> None, meaning "capture it to Inbox"

The real work lives in Brain; tests use a fake. Every command returns plain text and never raises.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .move import MoveError, ai_view, find_note, move_note, rename_note, read_log, undo_session
from .vault import current_category, default_output_dir, discover_notes

HELP = """Send text to save it to your Inbox. End it with ? to ask your notes.
/ask <question>     ask even without a ?
/save <text>        save text that ends in ?
/file [plan] [N]    file up to N Inbox notes (plan = show only)
/review             Inbox notes waiting for you, with Gemini's guess
/move <note> <cat>  e.g. /move Prompt Ideas Projects
/rename <note> > <new name>
/show <note>        read a note here
/undo               undo the last automatic filing
/project <text>     notes that could serve a new project
/sync               update the search index (needs Ollama)
/status             what is waiting, and whether Ollama is up"""

SLOW = {"ask", "file", "sync", "project"}
LIMIT = 4000

BOT_COMMANDS = [("ask", "Ask your notes a question"), ("save", "Save text that ends in ?"),
                ("file", "File Inbox notes (plan = preview)"), ("review", "Notes waiting, with buttons"),
                ("move", "Move a note: /move <note> <category>"), ("undo", "Undo the last filing"),
                ("rename", "Rename: /rename <note> > <new name>"),
                ("show", "Read a note: /show <note>"),
                ("project", "Find notes for a new project"), ("sync", "Update the search index"),
                ("status", "What is waiting, is Ollama up"), ("help", "List the commands")]

CATEGORIES = {"P": "Projects", "A": "Areas", "R": "Resources", "X": "Archives"}
LETTER = {v: k for k, v in CATEGORIES.items()}


@dataclass
class Reply:
    """A message, optionally with rows of inline buttons: [[(label, callback_data), ...], ...]."""
    text: str
    buttons: list[list[tuple[str, str]]] = field(default_factory=list)


def as_replies(answer: Any) -> list[Reply]:
    """Normalise whatever a command returned (text, a Reply, or a list of them) into Replies."""
    if answer is None:
        return []
    if isinstance(answer, Reply):
        return [answer]
    if isinstance(answer, str):
        return [Reply(answer)]
    return [r for item in answer for r in as_replies(item)]


def flatten_text(answer: Any) -> str:
    return "\n".join(r.text for r in as_replies(answer))


def split_message(text: str, limit: int = LIMIT) -> list[str]:
    """Telegram refuses messages over 4096 characters; cut at line breaks."""
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) > limit:
            out.append(cur)
            cur = ""
        cur += line
    if cur.strip():
        out.append(cur)
    return out or [""]


def parse_file_args(arg: str) -> tuple[str, int]:
    mode, limit = "auto", 10
    for tok in arg.split():
        if tok.lower() == "plan":
            mode = "plan"
        elif tok.isdigit() and int(tok) > 0:
            limit = min(int(tok), 50)
    return mode, limit


def split_move_args(arg: str) -> tuple[str, str] | None:
    """'Prompt Ideas Projects' -> ('Prompt Ideas', 'Projects'): the last word is the category."""
    parts = arg.strip().rsplit(None, 1)
    return (parts[0].strip(), parts[1]) if len(parts) == 2 else None


def route(text: str, brain: Any, say: Callable[[str], None] = lambda _t: None) -> str | None:
    """Return the reply for a command or question, or None if the text should be captured."""
    stripped = text.strip()
    if stripped.startswith("/"):
        head, _, arg = stripped.partition(" ")
        head = head[1:].split("@")[0].lower()
        arg = arg.strip()
        if head in ("start", "help"):
            return HELP
        if head == "save":
            return "Usage: /save <text>" if not arg else "__save__:" + arg
        handler = {"ask": lambda: brain.ask(arg), "file": lambda: brain.file(*parse_file_args(arg)),
                   "review": brain.review, "undo": brain.undo, "sync": brain.sync, "status": brain.status,
                   "project": lambda: brain.project(arg), "move": lambda: brain.move(arg),
                   "rename": lambda: brain.rename(arg),
                   "show": lambda: brain.show(arg)}.get(head)
        if handler is None:
            return f"Unknown command /{head}.\n\n{HELP}"
        if head in ("ask", "project") and not arg:
            return f"Usage: /{head} <text>"
        if head in SLOW:
            say("Working on it...")
        try:
            return handler()
        except Exception as exc:  # a bad command must never stop the bot
            return f"/{head} failed: {type(exc).__name__}: {exc}"
    if stripped.endswith(("?", "？")):
        say("Looking through your notes...")
        try:
            return brain.ask(stripped)
        except Exception as exc:
            return f"Question failed: {type(exc).__name__}: {exc}"
    return None


def startup(brain: Any, limit: int = 20, sleep: Callable[[float], None] = time.sleep,
            tries: int = 6, wait: float = 20) -> list[Any]:
    """What to do when the PC boots: file the confident Inbox notes, then sync the index.

    Sync needs Ollama, which may still be starting, so it is retried a few times. Failures become
    messages for the user; nothing here raises."""
    out: list[Any] = ["PC is up. Filing the Inbox, then updating the index..."]
    try:
        out.append(brain.file("auto", limit))
    except (Exception, SystemExit) as exc:
        out.append(f"Filing failed: {type(exc).__name__}: {exc}")
    for attempt in range(tries):
        try:
            out.append("Index: " + brain.sync())
            break
        except (Exception, SystemExit) as exc:
            if attempt == tries - 1:
                out.append(f"Sync failed after {tries} tries: {exc}\nIs Ollama running? Try /sync later.")
            else:
                sleep(wait)
    return out


def route_button(data: str, brain: Any, say: Callable[[str], None] = lambda _t: None) -> Any:
    """Handle a tap on an inline button. Data is 'undo', 'file', or 'mv|<key>|<P|A|R|X>'."""
    try:
        if data == "undo":
            return brain.undo()
        if data == "file":
            say("Working on it...")
            return brain.file("auto", 10)
        kind, _, rest = data.partition("|")
        if kind == "mv":
            key, _, letter = rest.partition("|")
            category = CATEGORIES.get(letter)
            path = brain.picks.get(key)
            if not category or not path:
                return "That list has expired. Send /review or /project again."
            return brain.move_path(path, category)
        return "Unknown button."
    except Exception as exc:
        return f"Button failed: {type(exc).__name__}: {exc}"


class Brain:
    """The real commands. analyzer/answerer/embedder_check are injectable for tests."""

    def __init__(self, vault: Path, db: Path | None, guidelines: Path | None, output: Path | None = None,
                 analyzer: Any = None, answerer: Any = None, embedder_check: Callable[[], str] | None = None,
                 gatherer: Callable[..., Any] | None = None):
        self.vault = vault.expanduser().resolve()
        self.db = db.expanduser() if db else None
        self.guidelines = guidelines
        self.output = output or default_output_dir(self.vault)
        self._analyzer, self._answerer = analyzer, answerer
        self._embedder_check, self._gatherer = embedder_check, gatherer
        self.picks: dict[str, str] = {}   # short key -> note path, so a button can name a note (64-byte limit)
        self._pick_n = 0

    def remember(self, rel_path: str) -> str:
        self._pick_n += 1
        key = f"k{self._pick_n}"
        self.picks[key] = rel_path
        while len(self.picks) > 300:
            self.picks.pop(next(iter(self.picks)))
        return key

    # -- helpers
    def _need_db(self) -> Path:
        if not self.db or not self.db.is_file():
            raise RuntimeError("No index found. Set SECOND_BRAIN_DB in .env and run /sync (or the sync command).")
        return self.db

    def _unfiled(self) -> list[Path]:
        return [n for n in discover_notes(self.vault) if current_category(self.vault, n) is None]

    # -- commands
    def ask(self, question: str) -> str:
        from .ask import RetrievalError, ask, append_log, guard_retrieval, source_label
        from .passages import build_gatherer, default_retrieval, resolve_unit
        db = self._need_db()
        con = sqlite3.connect(db)
        try:
            unit = resolve_unit(con, "auto")
            gather, _why, unit, _ = build_gatherer(con, db, unit, default_retrieval(unit))
            answerer = self._answerer
            if answerer is None:
                from .ask import GeminiAnswerer
                from .config import load_settings
                key, model = load_settings()
                answerer = GeminiAnswerer(key, model)
            try:
                r = ask(con, question, answerer, 6 if unit == "passage" else 4, True, 6000,
                        gather_fn=guard_retrieval(gather))
            except RetrievalError as exc:
                return f"Search failed: {exc}\nStart Ollama and try again."
            append_log(db.resolve().parent / "ask_log.jsonl", r)
        finally:
            con.close()
        lines = [r["answer"].strip()]
        if not r["answerable"] and r["sources"]:
            lines.append("(The notes retrieved do not fully answer this.)")
        cited = sorted({c["source"] for c in r["citations"] if c["source"] is not None})
        shown = [s for s in r["sources"] if s["n"] in cited]
        if shown:
            lines += ["", "Sources:"] + [f"[{s['n']}] {source_label(s)} ({s['path']})" for s in shown]
        if r["unverified"]:
            lines.append(f"Warning: {r['unverified']} quote(s) not found in the notes; check those claims.")
        return "\n".join(lines)

    def file(self, mode: str = "auto", limit: int = 10) -> str:
        from .automove import DEFAULT_ARCHIVE_CONFIDENCE, DEFAULT_MIN_CONFIDENCE, _one_line, run_auto
        if not self.guidelines:
            return "Set SECOND_BRAIN_GUIDELINES in .env to the path of your Persona.md."
        unfiled = self._unfiled()
        if not unfiled:
            return "Nothing to file: no notes outside your PARA folders."
        analyzer, model = self._analyzer, "injected"
        from .config import read_guidelines
        guidelines = read_guidelines(self.guidelines)
        if analyzer is None:
            from .analyzer import GeminiNoteAnalyzer
            from .config import load_settings
            key, model = load_settings()
            analyzer = GeminiNoteAnalyzer(key, model)
        selected = unfiled[:limit]
        done = run_auto(self.vault, selected, analyzer, guidelines, self.output, mode, DEFAULT_MIN_CONFIDENCE,
                        DEFAULT_ARCHIVE_CONFIDENCE, 3.0 if self._analyzer is None else 0, 0, model,
                        len(discover_notes(self.vault)) - len(unfiled), log=lambda _m: None)
        entries = done["entries"]
        n = lambda a: sum(1 for e in entries if e["action"] == a)  # noqa: E731
        head = (f"Plan only, nothing moved: {n('would_move')} would move, {n('stayed')} stay."
                if mode == "plan" else
                f"Filed {n('moved')}, left {n('stayed')} in Inbox, {n('failed')} failed.")
        tail = f"\n{len(unfiled) - len(selected)} more waiting; send /file again." if len(unfiled) > len(selected) else ""
        text = head + "\n" + "\n".join(_one_line(e).strip() for e in entries) + tail
        if n("moved"):
            return Reply(text, [[("Undo this filing", "undo")]])
        if mode == "plan" and n("would_move"):
            return Reply(text, [[("File them now", "file")]])
        return text

    def review(self) -> str:
        records = read_log(self.output / "review_log.jsonl")
        rows = []
        for note in self._unfiled():
            ai = ai_view(records, self.vault, note)
            guess = (f"Gemini: {ai['para_category']} {float(ai.get('confidence', 0)):.0%}"
                     + (", unsure" if ai.get("needs_review") else "")) if ai else "not analysed yet"
            rows.append((note.relative_to(self.vault).as_posix(), f"{note.stem}  ({guess})"))
        if not rows:
            return "Nothing waiting. Every note is in a PARA folder."
        out: list[Any] = [f"{len(rows)} note(s) outside PARA. Tap a folder to move a note, or /file to let Gemini file them."]
        for rel, label in rows[:8]:
            key = self.remember(rel)
            out.append(Reply(label, [[(c, f"mv|{key}|{LETTER[c]}") for c in CATEGORIES.values()]]))
        if len(rows) > 8:
            out.append(f"...and {len(rows) - 8} more. Move or file these first, then /review again.")
        return out

    def move(self, arg: str) -> str:
        parsed = split_move_args(arg)
        if not parsed:
            return "Usage: /move <note name> <Projects|Areas|Resources|Archives|Inbox>"
        return self.move_path(*parsed)

    def show(self, arg: str, limit: int = 8000) -> str:
        if not arg.strip():
            return "Usage: /show <note or path>"
        try:
            note = find_note(self.vault, arg.strip())
        except MoveError as exc:
            return str(exc)
        text = note.read_text(encoding="utf-8-sig", errors="replace").strip() or "(empty note)"
        if len(text) > limit:
            text = text[:limit] + f"\n\n[cut: {len(text) - limit} more characters; open it in Obsidian]"
        return f"{note.relative_to(self.vault).as_posix()}\n\n{text}"

    def rename(self, arg: str) -> str:
        old, sep, new = arg.partition(">")
        if not sep or not old.strip() or not new.strip():
            return "Usage: /rename <note or path> > <new name>\ne.g. /rename Inbox/Clash > Clash notes"
        try:
            before, after = rename_note(self.vault, old.strip(), new)
        except MoveError as exc:
            return f"Not renamed: {exc}"
        return f"Renamed: {before}  ->  {after}\nSend /file to file it, and /sync to refresh its title in search."

    def move_path(self, note: str, category: str) -> str:
        try:
            r = move_note(self.vault, self.output, note, category)
        except MoveError as exc:
            return f"Not moved: {exc}"
        extra = f"\n(Gemini had said {r['ai_category']}; recorded as a correction.)" \
            if r.get("ai_category") and r["ai_category"] != r["category"] else ""
        return f"Moved: {r['note']}  ->  {r['to']}{extra}"

    def undo(self) -> str:
        try:
            r = undo_session(self.vault, self.output, "last")
        except MoveError as exc:
            return f"Nothing undone: {exc}"
        lines = [f"Restored {len(r['restored'])} note(s) from {r['session']}."]
        lines += [f"  {p}" for p in r["restored"]] + [f"  skipped {p}: {why}" for p, why in r["skipped"]]
        return "\n".join(lines)

    def sync(self) -> str:
        from .sync import print_report, sync
        if not self.db:
            return "Set SECOND_BRAIN_DB in .env first."
        log: list[str] = []
        t = time.time()
        r = sync(self.vault, self.db, embedder_kind="ollama", log=lambda m: None)
        print_report(r, self.db, time.time() - t, log=log.append)
        return "\n".join(log)

    def project(self, description: str) -> str:
        from .ask import question_to_query
        from .embedders import make_embedder
        from .gather import find_candidates, render
        from .passages import PassageSemanticIndex, make_passage_rankers
        from .semantic import default_cache_path, open_cache
        db = self._need_db()
        con = sqlite3.connect(db)
        try:
            sem = PassageSemanticIndex(con, open_cache(default_cache_path(db)), make_embedder("ollama", None))
            sem.rank(description[:500], 1)
            rank_fn = make_passage_rankers(sem, question_to_query)["hybrid-title"]
            cands = find_candidates(con, description, rank_fn, 10, ("Projects",))
            text = render(cands, description)
            if not cands:
                return text
            btns = [(f"-> {i}", f"mv|{self.remember(c['path'])}|P") for i, c in enumerate(cands, 1)]
            return Reply(text + "\n\nTap a number to move that note to Projects.",
                         [btns[i:i + 5] for i in range(0, len(btns), 5)])
        finally:
            con.close()

    def status(self) -> str:
        unfiled = self._unfiled()
        records = read_log(self.output / "review_log.jsonl")
        sessions = [r.get("session") for r in records if r.get("decision") == "auto_moved"]
        lines = [f"{len(unfiled)} note(s) outside PARA.",
                 f"Last automatic filing: {sessions[-1] if sessions else 'none yet'}."]
        if self.db and self.db.is_file():
            age = (time.time() - self.db.stat().st_mtime) / 3600
            lines.append(f"Index updated {age:.0f} hour(s) ago.")
        else:
            lines.append("No index configured.")
        try:
            if self._embedder_check:
                lines.append(self._embedder_check())
            else:
                from .embedders import make_embedder
                make_embedder("ollama", None).embed_query("ping")
                lines.append("Ollama: reachable.")
        except Exception:
            lines.append("Ollama: NOT reachable (questions and /sync need it).")
        return "\n".join(lines)
