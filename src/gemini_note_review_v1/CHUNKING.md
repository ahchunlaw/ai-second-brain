# Passages (chunking) and the title boost

A long note used to be ONE unit: one blurry vector, cut off at 6,000 characters, and all of it sent to the
model. Now each note is split into passages (about 1,200 characters, cut at headings), and search, ranking and
the prompt all work on passages.

- The note title and heading path are part of each passage's text, so a passage still "knows" which note it is from.
- `ask` sends the best 6 passages (default), at most 4 from any one note, so one long note cannot crowd out others.
  This also fixes the `-k 1` problem: `-k` now counts passages, so 6 passages can come from 3 different notes.
- Quotes are verified against the passage that was sent. A real sentence from elsewhere in the note, which the
  model was not shown, is flagged.
- **Title boost** (`hybrid-title`): if the question names a note ("Summarize my PL-900 note"), that note's
  passages go to the front: its opening passage first, then its best-matching ones.

## Do this once (rebuild, because the index gains a passages table)

```powershell
python -m gemini_note_review.search_index --db "C:\Users\ASUS\Documents\ai-second-brain\second_brain_index\second_brain.db" build --vault "C:\Users\ASUS\Documents\KnowledgeBase"
python -m gemini_note_review.semantic --db "C:\Users\ASUS\Documents\ai-second-brain\second_brain_index\second_brain.db" build
```

The second command embeds every passage with bge-m3 (Ollama must be running). Old note vectors are kept.
An old index still works; it just falls back to whole notes until you rebuild.

## Look at how your notes were split

```powershell
python -m gemini_note_review.passages --db "<db>" stats
python -m gemini_note_review.passages --db "<db>" show "PL-900"
```

`show` lists each passage: number, size, heading, first words. Check that the splits look sensible.

## Compare strategies (no Gemini calls)

```powershell
python -m gemini_note_review.retrieval_benchmark --db "<db>" --dataset "<your questions>.json" --embedder ollama --label passages
```

Passage strategies appear next to the note-level ones, as `passage keyword`, `passage semantic [..]`,
`passage hybrid-top2 [..]` and `passage hybrid-title [..]`. Passage results are collapsed to the notes they came
from, so the numbers are comparable with the earlier runs.

## Answer benchmark

```powershell
python -m gemini_note_review.ask_benchmark --db "<db>" --dataset "<your questions>.json" --dry-run
python -m gemini_note_review.ask_benchmark --db "<db>" --dataset "<your questions>.json" --label passages
```

Defaults are passages, `hybrid-title`, 6 passages per question. The prompts changed, so cached answers from
earlier runs are not reused: expect one Gemini call per question. In the report, "Read these" now lists the
passages that were sent. To compare with the old behaviour: `--unit note --retrieval hybrid-top2 -k 5`.

## One question

```powershell
python -m gemini_note_review.ask "Summarize my PL-900 note" --db "<db>" --retrieval hybrid-title --dry-run
```

## Settings

| Option | Meaning |
|---|---|
| `--unit auto|passage|note` | passages when the index has them (default), or force whole notes |
| `-k N` | sources sent (default 6 passages, or 4/5 whole notes) |
| `--per-note N` | most passages from one note (default 4) |
| `--retrieval hybrid-title` | passages only; the others behave as before |

Chunk size (1,200), the merge floor (250) and the overlap (150) are constants at the top of `chunking.py`;
the values used are stored in the index (`meta` table).

## Limits, honestly

- The title boost only fires when the note's name appears in the question. "Summarize my exam note" will not
  trigger it. That is where query rewriting would come in.
- A passage is a good unit for facts and sections, a weak one for "summarize the whole note" on a very long note:
  only 4 passages are sent. If the benchmark shows that, a per-note summary is the next step.
- With few long notes in your vault, chunking will change little for most questions. The new questions about the
  END of PL-900 are the ones that show it.
