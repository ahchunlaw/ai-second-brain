# Answer benchmark (the whole pipeline)

Runs `ask` on every question in your question file and checks the result. The retrieval benchmark asks
"was the right note found?". This one asks "did the model give a correct, honest, cited answer?"

## Run

Needs: the index built, vectors built (`semantic ... build`), Ollama running, and GEMINI_API_KEY in `.env`
(Gemini writes the answers). Look first, no API call:

```powershell
python -m gemini_note_review.ask_benchmark --db "C:\path\to\second_brain.db" --dataset "benchmark\ask_dataset.json" --dry-run
```

Then for real (about 10 Gemini calls):

```powershell
python -m gemini_note_review.ask_benchmark --db "C:\path\to\second_brain.db" --dataset "benchmark\ask_dataset.json" --label hybrid-top2
```

Open `benchmark\ask_results\<run>\report.md`. To compare retrieval settings, run again with
`--retrieval semantic`, `--retrieval hybrid` or `-k 4`. Answers are cached by the exact prompt, so only
questions whose notes changed cost a new call.

## What it checks

For questions WITH a source note: was the expected note sent, did the model answer, does a verified citation
point at an expected note, are all quotes real. Success = answered + cited + clean.

For questions WITHOUT a source note: the right behaviour is to decline. Answering anyway is flagged.

## Reading the report

- "Cited: NO" can mean the model answered from a different relevant note (you only listed one source).
  The "Read these" section shows the answer, the notes sent, and each quote's check. Judge those yourself.
- An unverified citation means the quoted text is not in that note. Do not trust that claim.
- With 8 answerable questions, one question is about 12 points. Use it to find failures, not as a score.

## Privacy

`benchmark\ask_cache\` and `benchmark\ask_results\` contain quotes and answers from your notes.
Add both to `.gitignore`.

## Also in this update

`hybrid-top2` is a new retrieval option for `ask`, `semantic search` and the retrieval benchmark. It keeps each
method's top 2 notes ahead of the rest, so a strong keyword hit and a strong semantic hit both survive.
Re-run the retrieval benchmark with `--embedder ollama` to see it next to `hybrid`.

## Tests

```powershell
python -m pytest
```
