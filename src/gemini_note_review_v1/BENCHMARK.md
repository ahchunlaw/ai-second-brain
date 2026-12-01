# Benchmark runner

Scores a model's PARA classification against YOUR labels. Read-only: it never moves or edits a note.

## Setup (once)

Put your answer key at `benchmark/dataset.json` inside this folder (it is git-ignored, because it holds your personal reasoning).
Then re-install so the new command is registered (or skip this and use `python -m gemini_note_review.benchmark` instead):

```powershell
python -m pip install -e .
```

## Commands

Always start with a dry run. It checks that every note in your dataset can be found in the vault, and uses no API calls and no key:

```powershell
python -m gemini_note_review.benchmark --vault "C:\path\to\vault" --guidelines "C:\path\to\Persona.md" --dry-run
```

Real run on the **dev** notes (3 repeats each; the default):

```powershell
python -m gemini_note_review.benchmark --vault "C:\path\to\vault" --guidelines "C:\path\to\Persona.md" --label persona-v1
```

Open `benchmark\results\<run>\report.md`. Read the **Error analysis** section first.

Re-running the same command is free: answers are cached in `benchmark\cache`. If the run crashes, run it again and it resumes.

After editing Persona.md, run again with a new label (`--label persona-v2`). Only the changed prompts are re-sent, and you can compare the two reports.

Final check, once, when you are finished tuning:

```powershell
... --split holdout --final
```

The holdout report shows aggregate numbers only (no per-note details), so you cannot tune against it by accident.

## Options

| Option | Meaning |
|---|---|
| `--repeats 3` | calls per note, to measure consistency |
| `--model NAME` | override GEMINI_MODEL from .env |
| `--delay 3` | seconds between live calls |
| `--show-folder` | send the folder path to the model like the review tool does. Off by default so a note already filed in `4. Archives` cannot leak its answer |
| `--refresh` | ignore the cache (use after changing the temperature inside analyzer.py) |

## Dataset format

```json
{"note": "Hobbies.md", "expected_category": "Areas", "reasoning": "...", "split": "dev",
 "also_acceptable": ["Resources"]}
```

`also_acceptable` is optional: a second answer you would accept for a genuinely ambiguous note.
`Inbox` is scored as `Needs Review`. If two notes share a file name, use a path such as `Inbox/Untitled.md`.

## Tests

```powershell
python -m pip install -e ".[dev]"
python -m pytest
```
