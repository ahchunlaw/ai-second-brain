# Search index (step 1 of retrieval)

Builds a SQLite database from your vault so you can search it by keyword, and records
which notes link to which. Read-only for your vault. Needs no API key and no new packages.

## Run

```powershell
python -m gemini_note_review.search_index --db "C:\path\outside\vault\second_brain.db" build --vault "C:\path\to\vault"
python -m gemini_note_review.search_index --db "C:\path\outside\vault\second_brain.db" stats
python -m gemini_note_review.search_index --db "C:\path\outside\vault\second_brain.db" search "monte carlo"
python -m gemini_note_review.search_index --db "C:\path\outside\vault\second_brain.db" search "资产" --links
```

`--db` goes BEFORE the command (build / stats / search). If you leave it out, the file
is `index\second_brain.db` in the folder you run from. Run `build` again whenever notes
change; it rebuilds from scratch in a second and never leaves a half-built file.

## Notes

- The database holds the full text of your notes. Add `index/` (or wherever you put it) to `.gitignore`.
- Search tries "all words must match" first, then "any word", ranked by BM25 (a relevance formula).
- Search terms shorter than 3 characters (for example the 2-character Chinese word 资产) cannot use the
  index, so those queries scan every note directly. That is fast at this size.
- `--links` adds notes that link to, or are linked from, the top results. Your notes have no
  `[[links]]` yet, so it will say there is nothing to add. `stats` shows how many links exist.
- `stats` also lists broken links and orphans (notes with no links at all).

## Tests

```powershell
python -m pytest
```
