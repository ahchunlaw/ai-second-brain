# Running the second brain on a Linux Mint PC (starts at boot, stops at shutdown)

Tested only in unit tests, not yet on a real Linux Mint machine. Do the steps in order and check each one.

## 1. Basics
```bash
sudo apt update && sudo apt install -y git python3-venv python3-pip
free -h        # RAM and swap. With 4 GB of RAM, make sure swap is at least 2-4 GB
```

## 2. Ollama and the embedding model
```bash
curl -fsSL https://ollama.com/install.sh | sh     # installs and enables the ollama service
ollama pull bge-m3
sudo systemctl edit ollama
```
In the editor that opens, add these lines (free the model's memory quickly, one model at a time), save, then restart:
```
[Service]
Environment="OLLAMA_KEEP_ALIVE=1m"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
```
```bash
sudo systemctl restart ollama
```

## 3. The project
```bash
cd ~
git clone <your private repo url> ai-second-brain
cd ai-second-brain
python3 -m venv .venv
.venv/bin/python -m pip install -e .
cp .env.example .env && nano .env
```
In `.env` use Linux paths, for example `SECOND_BRAIN_VAULT=/home/YOURUSER/Vault`, `SECOND_BRAIN_DB=/home/YOURUSER/ai-second-brain/second_brain_index/second_brain_live.db`, `SECOND_BRAIN_GUIDELINES=/home/YOURUSER/Vault/copilot/system-prompts/Persona.md`, plus the Gemini key and the Telegram token and chat id. Copy the vault and `Persona.md` onto this machine first.

## 4. First build (slow once; watch memory with `htop`)
```bash
.venv/bin/python -m gemini_note_review.sync
```

## 5. Try the bot by hand before making it a service
```bash
.venv/bin/python -m gemini_note_review.telegram_capture --startup
```
Expect a Telegram message "PC is up..." followed by what was filed and the index summary. Send `/status`, a plain note, and a question. Stop with Ctrl+C. Stop the bot on your other PC first: only one machine can poll the token.

## 6. Make it start at boot
```bash
sudo cp deploy/second-brain.service /etc/systemd/system/
sudo nano /etc/systemd/system/second-brain.service     # replace YOURUSER and the paths
sudo systemctl daemon-reload
sudo systemctl enable --now second-brain
```

## Everyday commands
```bash
systemctl status second-brain          # is it running
journalctl -u second-brain -f          # live log (Ctrl+C to leave)
sudo systemctl restart second-brain    # after updating the code: git pull, then restart
sudo systemctl stop second-brain
```

## What happens
- **At boot:** the bot starts, picks up messages Telegram held while the PC was off and saves them to Inbox, then files confident notes (up to 20; `--startup-limit N` changes it), retries the sync until Ollama is ready, and sends you the summary. Unsure notes stay in Inbox, and the summary message has an Undo button.
- **While running:** everything the bot did before still works.
- **At shutdown:** systemd stops the bot cleanly (a running filing session still writes its summary).

## If something is wrong
| Symptom | Check |
|---|---|
| No Telegram message after boot | `journalctl -u second-brain -b` for the error; is the network up; is the token right |
| "Sync failed... Ollama" | `systemctl status ollama`; `ollama list` shows bge-m3 |
| Freezing or very slow sync | `free -h`, `htop`; add swap, or switch to the Gemini embedding backend (re-embed and re-run the retrieval benchmark first) |
| Filing says set SECOND_BRAIN_GUIDELINES | the Persona path in `.env` |
