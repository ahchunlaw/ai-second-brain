# Automatic filing, session summary, and moving notes yourself

## What changed

`gemini-note-review` still asks before every move (the default). Two new modes:

| Mode | What it does |
|---|---|
| `--plan` | Analyses notes and writes the summary of what WOULD move. Moves nothing. |
| `--auto` | Files the confident notes without asking, then writes the summary. |

## Safety rules (both modes)

- Only notes OUTSIDE the PARA folders are looked at (Inbox, vault root, any other folder). A note you filed
  yourself is never analysed or moved. The run says how many it left alone.
- A note moves only if Gemini picked Projects, Areas, Resources or Archives, did not flag itself as unsure, and
  its confidence reaches the bar: `--min-confidence` (default 0.80) for Projects/Areas/Resources, and
  `--archive-confidence` (default 0.90) for Archives.
- Needs Review, unsure, or below-the-bar notes stay in Inbox. The summary says why, per note.
- Nothing is overwritten. A name clash leaves the note where it is and reports it.
- Every decision is appended to `review_log.jsonl` (beside the vault) with a session id.

The two bars are starting points. Tune them from your own benchmark results.

## Recommended first run

```powershell
gemini-note-review --vault $VAULT --guidelines $PERSONA --plan --limit 10     # look, nothing moves
gemini-note-review --vault $VAULT --guidelines $PERSONA --auto --limit 10     # then do it
python -m gemini_note_review.sync                                             # index the new locations
```

Notes left in Inbox are analysed again on the next run (one Gemini call each), so keep `--limit` modest.

## The summary

Saved as `<VaultName>_gemini_review\sessions\<session>.md` (outside the vault; it names your notes) and
printed at the end. It lists: moved (note, from, to, confidence, Gemini's reason), left where they were (what
Gemini said and why it stayed), failed, and the commands to undo. It is written even if you press Ctrl+C.
You can copy it into Obsidian.

## Changing your mind

```powershell
python -m gemini_note_review.move "Entertainment" Areas                  # a note, by name
python -m gemini_note_review.move "Entertainment" Areas --subfolder Media
python -m gemini_note_review.move "Entertainment" Inbox                  # back to Inbox
python -m gemini_note_review.move "Inbox/Sub/Maybe" Resources            # a path, if the name is ambiguous
python -m gemini_note_review.move "Entertainment" Areas --dry-run

python -m gemini_note_review.move --sessions                             # automatic sessions that moved notes
python -m gemini_note_review.move --undo-session last                    # or an id; --dry-run to preview
```

Undo skips any note you have moved since, or whose old spot is taken, and tells you which.

## Corrections become test data

When you move a note that Gemini filed (or left in Inbox) to a different category, it is recorded as a
correction. Export them as classification-benchmark rows:

```powershell
python -m gemini_note_review.move --export-corrections corrections.json
```

Review the rows and add them to `dataset.json` (note names must be unique). Areas to Resources changes
are skipped, since those two are treated as interchangeable. The share of automatic moves you end up correcting
is the real-world accuracy of the filing.

## After moving

Moves change a note's path but not its text, so `sync` reports them as moved and embeds nothing new.
Obsidian links by note name keep working; links written as folder paths would not, so prefer `[[Note name]]`.
