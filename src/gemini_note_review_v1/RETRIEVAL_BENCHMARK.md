# Retrieval benchmark

Checks whether the right note shows up in the top results for YOUR questions.
Read-only. Makes no API calls while keyword search is the only strategy.

## Your question file

A list. Save it as `benchmark\ask_dataset.json`:

```json
[
  {"q": "What should I watch next?", "source": "Entertainment.md"},
  {"q": "When is yee mei birthday", "source": ""}
]
```

- `source`: a note that can answer the question. Use `"sources": ["A.md", "B.md"]` if several can.
- Empty `source`: no note answers it. These are not scored here; they are for testing that `ask` declines.
- The file must start with `[` and end with `]` (not `{ }`). The loader tolerates `{ }` and warns.

## Run

Rebuild the index first so it matches your notes, then:

```powershell
python -m gemini_note_review.retrieval_benchmark --db "C:\path\to\second_brain.db" --dataset "benchmark\ask_dataset.json" --label keyword-baseline
```

Open `benchmark\retrieval_results\<run>\report.md`. Read the section listing what was returned for each
miss: a miss may still be a reasonable answer from a note you did not list.

## Metrics

- hit@k: share of scoreable questions whose expected note is in the top k results.
- MRR: average of 1 / rank of the first expected note (1.0 = always first).
- With about 8 questions, one question is worth about 12 points. Compare strategies; do not quote a precise score.

## Adding a strategy later

Write a function `(con, question, k) -> ranked list of notes` and add it to `STRATEGIES`.
Every strategy is scored on the same questions, side by side in the report.

## Tests

```powershell
python -m pytest
```
