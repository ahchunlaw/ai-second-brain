# Obsidian Vault Scanner v1.0

A read-only Python scanner for an existing Obsidian vault. It inventories Markdown files and produces JSON, CSV and Markdown reports. It does not modify vault files.

## Requirements

- Windows 10/11
- Python 3.10 or newer
- No Obsidian plugin required

## 1. Install

Open PowerShell in this project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, you can run the scanner without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m vault_scanner --vault "C:\Path\To\Your\ObsidianVault"
```

## 2. Run

```powershell
python -m vault_scanner --vault "C:\Path\To\Your\ObsidianVault"
```

Optional output directory:

```powershell
python -m vault_scanner --vault "D:\Notes\MyVault" --output "D:\Notes\VaultAnalysis"
```

The output directory must be outside the vault. The scanner refuses to write reports inside the vault.

## 3. Generated files

- `vault_analysis_report.md` — human-readable overview and findings
- `inventory.json` — complete machine-readable inventory
- `notes.csv` — one row per Markdown file
- `links.csv` — extracted Obsidian wiki-links
- `scan_summary.json` — compact scan metadata

## 4. How directories are treated

The scanner recognises these top-level directories:

- `Projects`
- `Areas`
- `Resources`
- `Archives`
- `Inbox`
- `copilot`

The first four are PARA categories. `Inbox` is a staging area. `copilot` is system/configuration content, not ordinary knowledge content. Files outside these folders are labelled `Unsorted`.

All Markdown files are inventoried, including files under `copilot`, but the scanner does not interpret prompts or classify their contents with AI.

## 5. Read-only guarantees

The scanner only opens vault files for reading. It does not create, edit, move, rename or delete files in the vault. Reports are written to the separate output directory.

For extra confidence, run it against a copy of your vault first. Keep your normal backup routine regardless.

## 6. Notes about extraction

- YAML frontmatter is parsed with PyYAML when possible. Invalid YAML is recorded as a parsing warning; the note is still inventoried.
- Wiki-links such as `[[Note]]`, `[[Folder/Note|Alias]]` and embedded links `![[image.png]]` are extracted.
- Standard Markdown links are not currently resolved.
- This version does not call Gemini, perform semantic analysis, or infer PARA categories for notes outside their current folder.

## 7. Next milestone

Milestone 1B will use this inventory and the approved PARA guidelines to ask Gemini for proposed classifications, reasons, confidence and related-note suggestions.
