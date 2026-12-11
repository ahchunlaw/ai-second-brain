# Semantic and hybrid search (embeddings)

Finds notes by MEANING, so "What should I watch next?" can find a note that says "Shows name - anime".
Needs Ollama running with `bge-m3` pulled (`ollama pull bge-m3`). No API key and no internet for this part;
your notes never leave your PC. Gemini embeddings are available too (see the bottom).

## The three layers

| Layer | Job | Model |
|---|---|---|
| Keyword index (FTS5) | exact words, names, IDs like PL-900 | none |
| Embeddings | notes whose MEANING matches the question | bge-m3 (local) |
| Answering | writes the cited answer from the retrieved notes | Gemini, or a local model later |

Only plain text passes from one layer to the next, so you can swap any one without touching the others.
Vectors from different embedding models cannot be compared, so each model keeps its own vectors.

## Run

1. Make sure the Ollama app is running. Rebuild the keyword index if notes changed (`search_index ... build`).
2. Embed the notes (first time takes a few seconds; afterwards only changed notes are embedded):

```powershell
python -m gemini_note_review.semantic --db "C:\path\to\second_brain.db" build
```

3. Look at what it finds:

```powershell
python -m gemini_note_review.semantic --db "C:\path\to\second_brain.db" search "What should I watch next?" --mode hybrid
python -m gemini_note_review.semantic --db "C:\path\to\second_brain.db" search "What should I watch next?" --mode semantic
```

4. Score it on your questions, next to the keyword baseline:

```powershell
python -m gemini_note_review.retrieval_benchmark --db "C:\path\to\second_brain.db" --dataset "benchmark\ask_dataset.json" --embedder ollama --label bge-m3
```

5. Ask with it (the answer is still written by Gemini; add `--dry-run` first to see the notes it picks):

```powershell
python -m gemini_note_review.ask --db "C:\path\to\second_brain.db" "What should I watch next?" --retrieval hybrid
```

`--retrieval` can be `keyword` (default), `semantic` or `hybrid`.

## Notes

- Vectors are stored in `embeddings.sqlite` beside the index. Rebuilding the index never deletes them.
  Add the whole index folder to `.gitignore`: the index, vectors and `ask_log.jsonl` all contain your note content.
- hybrid = keyword ranking + semantic ranking, combined by RANK (not score). It can be worse than semantic
  alone when a loose keyword match is noise. The benchmark shows which is better for YOUR notes.
- Semantic search always returns the closest notes, even when none are relevant. `ask` is what declines to answer.
- Errors say what to do: "Cannot reach Ollama" -> start the Ollama app; "ollama pull ..." -> pull the model.

## Gemini embeddings (optional comparison)

```powershell
python -m gemini_note_review.semantic --db "..." --embedder gemini build
python -m gemini_note_review.retrieval_benchmark --db "..." --dataset "..." --embedder ollama gemini
```

Uses `gemini-embedding-001` with your key from `.env`. This backend has not been run against the live API yet,
so report any error. Free-tier limits may apply; a re-run continues where it stopped.

## Tests

```powershell
python -m pytest
```
