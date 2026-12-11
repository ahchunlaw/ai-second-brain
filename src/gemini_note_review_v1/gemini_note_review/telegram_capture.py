"""Telegram capture bot: messages you send land in <vault>/Inbox as notes.

Standard library only (no extra install). Run:
    python -m gemini_note_review.telegram_capture

.env needs TELEGRAM_BOT_TOKEN and SECOND_BRAIN_VAULT. Set TELEGRAM_ALLOWED_CHAT_ID
to your own chat id; until it is set the bot saves nothing and just tells you your
chat id (setup mode). Messages from any other chat are ignored.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

from .config import default_vault

API = "https://api.telegram.org/bot{token}/{method}"
_BAD = re.compile(r'[\\/:*?"<>|#^\[\]\r\n\t]+')


def title_from(text: str, limit: int = 60) -> str:
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    first = _BAD.sub(" ", first.lstrip("#>-* ").strip())
    first = re.sub(r"\s+", " ", first).strip(" .")
    if len(first) > limit:
        first = first[:limit].rstrip()
    return first or "Note"


def save_note(inbox: Path, text: str, now: datetime | None = None) -> Path:
    """Write the note to inbox and return its path. Never overwrites."""
    now = now or datetime.now()
    inbox.mkdir(parents=True, exist_ok=True)
    base = title_from(text)
    path = inbox / f"{base}.md"
    n = 2
    while path.exists():
        path = inbox / f"{base} ({n}).md"
        n += 1
    body = f"---\ncaptured: {now:%Y-%m-%d %H:%M}\nsource: telegram\n---\n\n{text.strip()}\n"
    path.write_text(body, encoding="utf-8")
    return path


def handle_update(update: dict, inbox: Path, allowed: set[int], reply, router=None) -> None:
    """Process one Telegram update. reply(chat_id, text) sends a message.

    router(text, say) may answer a command or question (see bot_commands.route); None means capture."""
    msg = update.get("message") or update.get("edited_message")
    if not msg:
        return
    chat_id = msg["chat"]["id"]
    text = msg.get("text") or msg.get("caption") or ""
    if not allowed:
        reply(chat_id, f"Setup mode: nothing saved. Your chat id is {chat_id}. "
                       f"Put TELEGRAM_ALLOWED_CHAT_ID={chat_id} in .env and restart.")
        return
    if chat_id not in allowed:
        return
    if router is not None:
        answer = router(text, lambda m: reply(chat_id, m))
        if answer is not None and answer.startswith("__save__:"):
            text, answer = answer[len("__save__:"):], None
        elif answer is not None:
            reply(chat_id, answer)
            return
    elif text.strip() in ("/start", "/help"):
        reply(chat_id, "Send me any text and it is saved to your vault Inbox.")
        return
    if not text.strip():
        reply(chat_id, "Text only for now; nothing saved.")
        return
    path = save_note(inbox, text)
    reply(chat_id, f"Saved to Inbox: {path.stem}")


def _call(token: str, method: str, params: dict, timeout: int):
    data = urllib.parse.urlencode(params).encode()
    req = urllib.request.Request(API.format(token=token, method=method), data=data)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run(token: str, vault: Path, allowed: set[int], poll: int = 30, call=_call, router=None) -> None:
    inbox = vault / "Inbox"

    def reply(chat_id, text):
        from .bot_commands import split_message
        for part in split_message(text):
            try:
                call(token, "sendMessage", {"chat_id": chat_id, "text": part}, 15)
            except Exception as e:  # a failed confirmation must not lose the note
                print(f"(could not send reply: {e})")

    offset = 0
    print(f"Listening. Saving to {inbox}. Ctrl+C to stop.")
    while True:
        try:
            res = call(token, "getUpdates", {"offset": offset, "timeout": poll}, poll + 10)
        except KeyboardInterrupt:
            raise
        except urllib.error.HTTPError as e:
            if e.code in (401, 404):
                raise SystemExit("Telegram rejected the token. Check TELEGRAM_BOT_TOKEN.")
            print(f"Telegram error {e.code}; retrying in 5s")
            time.sleep(5)
            continue
        except Exception as e:
            print(f"Network problem ({e}); retrying in 5s")
            time.sleep(5)
            continue
        for upd in res.get("result", []):
            try:
                handle_update(upd, inbox, allowed, reply, router)
            except Exception as e:
                print(f"Failed to handle update {upd.get('update_id')}: {e}")
            offset = upd["update_id"] + 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--vault", type=Path, default=None)
    args = p.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    vault = args.vault or default_vault()
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing in .env")
    if not vault or not vault.is_dir():
        raise SystemExit("Vault not found. Set SECOND_BRAIN_VAULT in .env or pass --vault.")
    raw = os.getenv("TELEGRAM_ALLOWED_CHAT_ID", "")
    allowed = {int(x) for x in re.findall(r"-?\d+", raw)}
    if not allowed:
        print("TELEGRAM_ALLOWED_CHAT_ID not set: setup mode (nothing will be saved).")
    from .bot_commands import Brain, route
    from .config import default_db, default_guidelines
    brain = Brain(vault, default_db(), default_guidelines())
    try:
        run(token, vault, allowed, router=lambda text, say: route(text, brain, say))
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
