# AI Second Brain

A personal knowledge base over an Obsidian vault, following Tiago Forte's PARA and CODE ideas. Capture notes from anywhere, let an LLM file them, and ask questions that are answered **with citations to your own notes**.

Built in Python with the Gemini API, local embeddings (Ollama, `bge-m3`) and a Telegram bot. It is a personal project for learning and portfolio use, built step by step and measured with small benchmarks. It is not a hosted service.

> Status: works end to end on my own vault. The benchmarks are small (about 20 notes), so read the numbers as error analysis, not as accuracy claims. See [Limitations](#limitations).

## What it does

| Stage | What happens |
|---|---|
| **Capture** | Send text to a Telegram bot; it is saved to the vault's `Inbox`. |
| **Organise** | Gemini classifies each Inbox note into Projects / Areas / Resources / Archives using a guidelines file (`Persona.md`). Confident notes are filed automatically; unsure ones stay in Inbox. Every decision is logged and a whole session can be undone. |
| **Index** | SQLite FTS5 keyword search plus local `bge-m3` embeddings over heading-sized passages. |
| **Ask** | Hybrid search (keyword + vectors, fused by Reciprocal Rank Fusion) picks passages; Gemini answers only from them. Every quoted citation is checked against the real note text. If no note has the answer, it says so. |
| **Gather** | Describe a new project and list the notes that could serve it. |

## Design choices worth knowing

- **Your notes are never edited.** The tool only moves files between PARA folders, never overwrites, logs every move, and can undo a session.
- **Local-first.** Indexes and vectors are derived data stored outside the vault and can be rebuilt at any time. Embeddings run locally.
- **Measured, not guessed.** A classification benchmark (dev/holdout split, cache, repeats, confusion matrix) and a retrieval/answer benchmark guided each change.
- **Two indexes:** a live one for daily use, and a test one that excludes notes about the system itself, so benchmark questions quoted in those notes cannot leak into the results.

## Requirements

- Python 3.10+
- A Gemini API key
- [Ollama](https://ollama.com) with the embedding model: `ollama pull bge-m3`
- Optional: a Telegram bot token from BotFather

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"      # the [dev] extra adds pytest
```

`python -m pip` is used on purpose; it also works where `pip.exe` is blocked by application control.

## Configure

Copy `.env.example` to `.env` and fill it in. Never commit `.env`.

```
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash-lite
SECOND_BRAIN_VAULT=C:\path\to\ObsidianVault
SECOND_BRAIN_DB=C:\path\to\second_brain_index\second_brain_live.db
SECOND_BRAIN_GUIDELINES=C:\path\to\Persona.md
TELEGRAM_BOT_TOKEN=...
TELEGRAM_ALLOWED_CHAT_ID=...
```

`Persona.example.md` shows the guidelines format (PARA definitions, a decision order, and a status register for your active and finished efforts). Write your own and keep it out of git.

## Use

```powershell
python -m gemini_note_review.sync                 # build / update the index and embeddings
python -m gemini_note_review.ask "What did I write about X?"
gemini-note-review --vault $VAULT --guidelines $PERSONA --plan   # preview filing
gemini-note-review --vault $VAULT --guidelines $PERSONA --auto   # file the confident notes
python -m gemini_note_review.move "Note title" Projects          # re-file one note
python -m gemini_note_review.move --undo-session last            # undo the last session
python -m gemini_note_review.gather "describe a new project"     # find related notes
python -m gemini_note_review.telegram_capture                    # run the bot
```

Bot: plain text is saved to Inbox; a message ending in `?` is a question; `/file`, `/review`, `/move`, `/undo`, `/project`, `/sync`, `/status`. More detail is in [`docs/`](docs).

## Tests

```powershell
python -m pytest -q
```

The suite uses fakes for Gemini, Ollama and Telegram, so it needs no keys or network.

## Privacy

The index, vector cache, logs and benchmark results contain your note text or summaries of it. `.gitignore` excludes them; keep it that way. Example benchmark files live in `benchmark/examples/` with placeholders instead of real notes.

## Limitations

- Benchmarks are small. Retrieval and filing were checked on roughly 20 notes; the classification holdout has 5.
- Status (is a project finished?) is not written in most notes, so the guidelines carry a status register you maintain by hand.
- The Gemini embedding backend exists but has not been run against the live API; `bge-m3` via Ollama is what was tested.
- Single user, single machine. The bot works only while the PC and its bot process are running.
- Planned: AI-suggested `[[links]]` between notes, a local answering model, and reranking or query rewriting only if real misses appear.
