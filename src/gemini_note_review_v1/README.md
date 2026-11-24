# Gemini Note Review v1

Analyse Obsidian Markdown notes one at a time with Gemini. The tool proposes a PARA category and asks for explicit confirmation before moving a note.

**Safety defaults**
- Reads notes; does not edit their contents.
- Processes one note at a time.
- Does not move anything unless you explicitly choose `Y`.
- Skipping or quitting leaves the note untouched.
- Excludes `copilot`, `.obsidian`, `.git`, `.trash`, virtual environments and common generated folders.
- Writes an audit JSONL file outside the vault by default. It stores analysis and decisions, not the full note text.

## 1. Install

Extract the `gemini_note_review_v1` folder into your existing repository. Keep it as a separate subfolder for now; do not overwrite your existing scanner files.

From PowerShell, activate your existing virtual environment, then install from the add-on folder:

```powershell
cd path\to\your\ai-second-brain\gemini_note_review_v1
python -m pip install -e .
```

`python -m pip` is used intentionally; it also works in Windows environments where direct `pip.exe` execution is restricted.

## 2. Configure the API key locally

Copy `.env.example` to `.env` inside `gemini_note_review_v1`, then put your key in that local `.env` file:

```powershell
Copy-Item .env.example .env
notepad .env
```

Never commit `.env`. The actual API key is not required in this chat or in GitHub.

## 3. Run

Example using your existing vault and Persona instructions:

```powershell
gemini-note-review --vault "C:\Users\ASUS\Documents\KnowledgeBase" --guidelines "C:\Users\ASUS\Documents\KnowledgeBase\copilot\system-prompts\Persona.md" --limit 5
```

Alternative:

```powershell
python -m gemini_note_review --vault "D:\Obsidian\MyVault" --guidelines "D:\Obsidian\MyVault\copilot\system-prompts\Persona.md" --limit 5
```

The tool uses the existing top-level PARA folders when it can identify them, including names such as `2. Areas` and `3. Resources`. If a destination folder does not exist, it asks before creating it after you approve a move.

## 4. Review choices

After each note is analysed:

- `Y` — approve and move to the proposed PARA folder.
- `N` — leave the note where it is and continue.
- `Q` — stop the review session.

A note already in the proposed category is not moved. If a file with the same name already exists at the destination, the move is blocked rather than overwriting it.

## 5. Output and audit

By default, output is written to a sibling folder named `<VaultName>_gemini_review`, outside the vault. You can set another location with `--output`.

The `review_log.jsonl` file records the note's relative path, Gemini's analysis, proposed category, and your decision. It does not store the note's full Markdown body.

## 6. Important limitations of v1

- This is a first test implementation. Review Gemini's reasoning; do not assume it is always correct.
- Each note is analysed independently. It does not yet compare notes or infer cross-note relationships.
- It does not automatically rewrite, rename, split, archive or delete notes.
- It does not use the existing scanner's inventory yet; it independently discovers Markdown files to keep this first integration small.
- Make a backup of your vault before approving any moves.
