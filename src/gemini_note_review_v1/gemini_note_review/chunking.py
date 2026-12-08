"""Split a note into passages ("chunks") for retrieval.

Why: a long note embedded as ONE vector is blurry (many topics averaged together) and anything
past the size limit is never seen. Passages fix both: each one is about one thing, and the
model is sent only the passages that matter.

Rules, in order
---------------
1. Cut at Markdown headings (a `#` inside a code fence is not a heading). Each section
   remembers its heading path, e.g. "Exam > Study plan".
2. A section longer than TARGET characters is cut at paragraph breaks, then at sentence ends,
   and only as a last resort at a hard character limit (with a small overlap so a sentence
   cut in half still appears whole in one of the two pieces).
3. A piece shorter than MIN_CHARS is joined to the piece after it, so a stray two-line section
   does not become a passage of its own. A short section at the very END of a note keeps its own
   passage (unless it is a bare stub under STUB characters), so "## Results" stays findable.
4. Every note has at least one passage, even an empty one, so a note can always be found by title.

Pure functions, no I/O.
"""
from __future__ import annotations

import re
from typing import Any

TARGET = 1200
MIN_CHARS = 250
OVERLAP = 150
STUB = 40

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
SENTENCE_END_RE = re.compile(r"(?<=[.!?。！？;；])\s+|(?<=[。！？])")


def _sections(text: str) -> list[tuple[str, str]]:
    """[(heading path, section text)] in document order. Text before the first heading has path ''."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    stack: list[tuple[int, str]] = []
    in_fence, fence_mark = False, ""
    for line in text.split("\n"):
        fence = FENCE_RE.match(line)
        if fence:
            if not in_fence:
                in_fence, fence_mark = True, fence.group(1)
            elif fence.group(1) == fence_mark:
                in_fence = False
        heading = None if in_fence or fence else HEADING_RE.match(line)
        if heading:
            level, title = len(heading.group(1)), heading.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            sections.append((" > ".join(t for _, t in stack), [line]))
        else:
            sections[-1][1].append(line)
    out = []
    for path, lines in sections:
        body = "\n".join(lines).strip("\n")
        if body.strip():
            out.append((path, body))
    return out


def _hard_cut(text: str, target: int, overlap: int) -> list[str]:
    step = max(target - overlap, 1)
    return [text[i:i + target] for i in range(0, len(text), step) if text[i:i + target].strip()]


def _split_long(text: str, target: int, overlap: int) -> list[str]:
    """Pack paragraphs (then sentences) into pieces of at most `target` characters."""
    if len(text) <= target:
        return [text]
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        if len(para) <= target:
            units.append(para)
            continue
        for sentence in SENTENCE_END_RE.split(para):
            if not sentence:
                continue
            units.extend([sentence] if len(sentence) <= target else _hard_cut(sentence, target, overlap))
    pieces: list[str] = []
    current = ""
    for unit in units:
        joined = f"{current}\n\n{unit}" if current else unit
        if current and len(joined) > target:
            pieces.append(current)
            current = unit
        else:
            current = joined
    if current.strip():
        pieces.append(current)
    return pieces


def chunk_note(text: str, target: int = TARGET, min_chars: int = MIN_CHARS,
               overlap: int = OVERLAP) -> list[dict[str, Any]]:
    """Passages for one note: [{'ord', 'heading', 'text'}]. `text` of every passage is a real
    slice of the note's wording (paragraphs may be re-joined with a blank line)."""
    pieces: list[tuple[str, str]] = []
    for path, body in _sections(text):
        for part in _split_long(body, target, overlap):
            pieces.append((path, part))

    merged: list[tuple[str, str]] = []
    for path, part in pieces:
        if merged and len(merged[-1][1]) < min_chars and len(merged[-1][1]) + len(part) + 2 <= target + min_chars:
            merged[-1] = (merged[-1][0], f"{merged[-1][1]}\n\n{part}")
        else:
            merged.append((path, part))
    # a stub at the very end (a bare heading, "end") joins the previous piece; a real short
    # section such as "## Results" keeps its own passage so a question about it finds it exactly
    if len(merged) > 1 and len(merged[-1][1]) < STUB and len(merged[-2][1]) + len(merged[-1][1]) + 2 <= target + min_chars:
        (p0, t0), (_, t1) = merged[-2], merged[-1]
        merged[-2:] = [(p0, f"{t0}\n\n{t1}")]
    if not merged:
        merged = [("", "")]
    return [{"ord": i, "heading": path, "text": part} for i, (path, part) in enumerate(merged)]


def embed_text(title: str, heading: str, text: str) -> str:
    """What gets embedded: the note title and heading path travel with the passage, so
    'the second half of PL-900' still knows it belongs to PL-900."""
    label = f"{title} > {heading}" if heading else title
    return f"{label}\n\n{text}"
