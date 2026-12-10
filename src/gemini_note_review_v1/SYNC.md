# sync, and the defaults for daily use

## One-time setup: tell the tools where things are

Add two lines to the same `.env` that holds your Gemini key (use full paths, no quotes needed):

```
SECOND_BRAIN_VAULT=C:\Users\ASUS\Documents\KnowledgeBase
SECOND_BRAIN_DB=C:\Users\ASUS\Documents\ai-second-brain\second_brain_index\second_brain_live.db
```

`SECOND_BRAIN_DB` is your LIVE index (everything in the vault). The tools `sync`, `ask`, `search_index`,
`semantic` and `passages` use it when you do not pass `--db`. The benchmarks do NOT read it: they always need
an explicit `--db`, so a benchmark can never run on the live index by accident.

## Daily use

```powershell
python -m gemini_note_review.sync                     # after notes change (Ollama running)
python -m gemini_note_review.ask "What did I write about PL-900 exam?"
```

`sync` does the work of `search_index build` + `semantic build`, and tells you what changed:

```
Index: 24 notes in 61 passages, 0 links.  Database: ...second_brain_live.db
Since the last sync: 3 new, 1 changed, 4 moved, 0 removed.
  new:     Inbox/A.md, Inbox/B.md, Inbox/C.md
  moved:   Inbox/Hobbies.md  ->  2. Areas/Hobbies.md
Vectors (ollama:bge-m3): 5 passages embedded now, 56 reused from the cache.
```

- A note that was only MOVED (for example approved into a PARA folder) costs no embedding: its text is the same.
- If Ollama is not running, `sync` stops BEFORE touching the index and says so. `--no-embed` rebuilds the keyword
  index only.
- If embedding stops half-way, run `sync` again: finished batches are saved.
- `--exclude NOTE` works as in `search_index build` (not needed for the live index).

## `ask` defaults

`--retrieval` is now `auto`: hybrid-title over passages (the best strategy so far). It needs Ollama to read your
question. If Ollama is down you get `Retrieval failed: ... Start Ollama, or add --retrieval keyword`, and
`--retrieval keyword` works without it. The first line of every answer shows which retrieval ran.

## Shortcuts (optional)

After `python -m pip install -e .` once more, `brain-sync` and `brain-ask "question"` work as short commands.
`python -m ...` keeps working.

## Keep two indexes, on purpose

| Index | Built how | Used for |
|---|---|---|
| live (`SECOND_BRAIN_DB`) | `sync` | asking questions every day |
| test (your `--exclude` copy) | `search_index build --exclude ...` | benchmarks only; rebuild on purpose |

Rebuilding the test index after adding notes changes the test itself, so do it deliberately and note the date.
