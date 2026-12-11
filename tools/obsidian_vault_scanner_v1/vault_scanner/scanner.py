import hashlib
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

PARA_FOLDERS = {"projects": "Projects", "areas": "Areas",
                "resources": "Resources", "archives": "Archives"}
SPECIAL_FOLDERS = {"inbox": "Inbox", "copilot": "copilot"}
IGNORED_DIRS = {
    ".obsidian", ".git", ".trash", ".venv", "__pycache__",
    "node_modules", ".idea", ".vscode"
}
WIKILINK_RE = re.compile(r"(?<!!)\[\[([^\]]+)\]\]|!\[\[([^\]]+)\]\]")
EMBED_RE = re.compile(r"!\[\[([^\]]+)\]\]")
HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
TAG_RE = re.compile(r"(?<![\w/])#([A-Za-z0-9_\-/]+)")
INLINE_TAG_RE = re.compile(r"(?m)^\s*tags?\s*:\s*(.+?)\s*$", re.IGNORECASE)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def parse_frontmatter(text):
    """Return (metadata, warning). Frontmatter must start at byte/text offset 0."""
    if not text.startswith("---"):
        return {}, None
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, None
    closing = None
    for i in range(1, len(lines)):
        if lines[i].strip() in {"---", "..."}:
            closing = i
            break
    if closing is None:
        return {}, "Frontmatter opening delimiter found, but closing delimiter is missing."
    raw = "\n".join(lines[1:closing])
    if not raw.strip():
        return {}, None
    if yaml is None:
        return {"_raw_frontmatter": raw}, "PyYAML is not installed; frontmatter retained as raw text."
    try:
        data = yaml.safe_load(raw)
        if data is None:
            return {}, None
        if not isinstance(data, dict):
            return {"_frontmatter_value": data}, "Frontmatter YAML is valid but is not a key-value mapping."
        return data, None
    except Exception as exc:
        return {"_raw_frontmatter": raw}, f"YAML parsing warning: {type(exc).__name__}: {exc}"


def normalise_tags(metadata, body):
    tags = []
    fm_tags = metadata.get("tags", metadata.get("tag", []))
    if isinstance(fm_tags, str):
        tags.extend(re.split(r"[,\s]+", fm_tags.strip()))
    elif isinstance(fm_tags, (list, tuple, set)):
        tags.extend(str(x) for x in fm_tags if x is not None)
    for match in TAG_RE.findall(body):
        tags.append(match)
    for match in INLINE_TAG_RE.findall(body):
        # Conservative extraction of simple inline tags.
        tags.extend(re.findall(r"[A-Za-z0-9_\-/]+", match))
    cleaned = []
    seen = set()
    for tag in tags:
        tag = str(tag).strip().lstrip("#")
        if tag and tag not in seen:
            cleaned.append(tag)
            seen.add(tag)
    return cleaned


def extract_links(text):
    links = []
    for match in WIKILINK_RE.finditer(text):
        raw = match.group(1) or match.group(2) or ""
        target = raw.split("|", 1)[0].split("#", 1)[0].strip()
        if target:
            links.append({
                "target": target,
                "raw": raw.strip(),
                "is_embed": bool(match.group(2)),
            })
    return links


def get_top_level_category(relative_path):
    parts = relative_path.parts
    if not parts:
        return "Unsorted"
    top = parts[0].casefold()
    if top in PARA_FOLDERS:
        return PARA_FOLDERS[top]
    if top in SPECIAL_FOLDERS:
        return SPECIAL_FOLDERS[top]
    return "Unsorted"


def scan_vault(vault: Path):
    notes = []
    skipped = []
    scan_started = datetime.now(timezone.utc).isoformat()

    for path in sorted(vault.rglob("*")):
        if not path.is_file() or path.suffix.casefold() != ".md":
            continue
        try:
            relative = path.relative_to(vault)
        except ValueError:
            continue
        if any(part.casefold() in {x.casefold() for x in IGNORED_DIRS} for part in relative.parts):
            continue

        try:
            stat = path.stat()
            text = path.read_text(encoding="utf-8-sig")
            read_warning = None
        except UnicodeDecodeError:
            try:
                stat = path.stat()
                text = path.read_text(encoding="utf-8", errors="replace")
                read_warning = "File contained invalid UTF-8 sequences; replacement characters were used."
            except Exception as exc:
                skipped.append({"path": relative.as_posix(), "reason": str(exc)})
                continue
        except Exception as exc:
            skipped.append({"path": relative.as_posix(), "reason": str(exc)})
            continue

        metadata, fm_warning = parse_frontmatter(text)
        body = text
        if text.startswith("---"):
            lines = text.splitlines()
            closing = next((i for i in range(1, len(lines)) if lines[i].strip() in {"---", "..."}), None)
            if closing is not None:
                body = "\n".join(lines[closing + 1:])

        headings = HEADING_RE.findall(body)
        links = extract_links(body)
        tags = normalise_tags(metadata, body)
        words = re.findall(r"\b[\w'-]+\b", body, flags=re.UNICODE)
        category = get_top_level_category(relative)

        warnings = [x for x in (fm_warning, read_warning) if x]
        if not body.strip():
            warnings.append("No body content after frontmatter.")
        if not headings:
            warnings.append("No Markdown headings detected.")

        notes.append({
            "path": relative.as_posix(),
            "filename": path.name,
            "stem": path.stem,
            "folder": relative.parent.as_posix() if str(relative.parent) != "." else "",
            "top_level_folder": relative.parts[0] if len(relative.parts) > 1 else "(vault root)",
            "current_bucket": category,
            "extension": path.suffix,
            "size_bytes": stat.st_size,
            "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            "word_count": len(words),
            "character_count": len(body),
            "heading_count": len(headings),
            "headings": headings,
            "tags": tags,
            "frontmatter": metadata,
            "wikilinks": links,
            "wikilink_count": len(links),
            "embed_count": sum(1 for x in links if x["is_embed"]),
            "sha256": sha256_text(text),
            "warnings": warnings,
        })

    category_counts = Counter(n["current_bucket"] for n in notes)
    folder_counts = Counter(n["folder"] or "(vault root)" for n in notes)
    tag_counts = Counter(tag for n in notes for tag in n["tags"])
    total_words = sum(n["word_count"] for n in notes)
    total_bytes = sum(n["size_bytes"] for n in notes)

    return {
        "scanner_version": "1.0.0",
        "vault_name": vault.name,
        "vault_path": str(vault),
        "scan_started_utc": scan_started,
        "scan_completed_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "note_count": len(notes),
            "total_words": total_words,
            "total_size_bytes": total_bytes,
            "category_counts": dict(category_counts),
            "folder_counts": dict(folder_counts),
            "most_common_tags": tag_counts.most_common(30),
            "notes_with_warnings": sum(bool(n["warnings"]) for n in notes),
            "notes_without_headings": sum(n["heading_count"] == 0 for n in notes),
            "notes_without_wikilinks": sum(n["wikilink_count"] == 0 for n in notes),
            "skipped_files": len(skipped),
        },
        "notes": notes,
        "skipped_files": skipped,
    }
