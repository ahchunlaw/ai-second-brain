# Ask your notes

Answers a question using only your notes, with citations. Read-only for your vault.

## Run

Build (or rebuild) the index first, then:

```powershell
# 1. See what would be sent. No API call, no key needed.
python -m gemini_note_review.ask --db "C:\path\to\second_brain.db" "What did I write about the PL-900 exam?" --dry-run

# 2. Ask for real (needs GEMINI_API_KEY in .env, like the review tool)
python -m gemini_note_review.ask --db "C:\path\to\second_brain.db" "What did I write about the PL-900 exam?"
```

Options: `-k 4` notes sent (default 4), `--no-links` skip linked notes, `--max-chars 6000` per note, `--model NAME`.

## How it works

1. Keyword search (filler words like "what did I" are dropped) picks the top notes, plus notes they link to.
2. Only those notes go to Gemini, with rules: use only the notes, cite every claim, quote the evidence.
3. Each quote is checked against the real note text. `OK` means the quote is really in that note.
   `NOT FOUND IN NOTE` means Gemini's citation does not match the note; do not trust that claim.
4. If no note matches, nothing is sent and no API call is made.

## Reading the result

- If the notes do not contain the answer, you get "(The notes retrieved do not fully answer this question.)".
  Try rewording with the words your note actually uses; the search is keyword-based, not meaning-based.
- Every question and answer is appended to `ask_log.jsonl` beside the database (note text is not stored,
  but your questions and answers are). Keep it out of GitHub.

## Tests

```powershell
python -m pytest
```
