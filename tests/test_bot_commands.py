from pathlib import Path

import pytest

from gemini_note_review import bot_commands as bc
from gemini_note_review.telegram_capture import handle_update


def result(category, confidence=0.95, needs_review=False):
    return {"para_category": category, "confidence": confidence, "needs_review": needs_review,
            "destination_reason": "r", "purpose": "p", "summary": "s", "main_subject": "m",
            "current_relevance": "c", "future_utility": "f", "information_condition": "i",
            "uncertainties": [], "related_topics": []}


class FakeAnalyzer:
    def __init__(self, table):
        self.table = table

    def analyse(self, guidelines, rel, text):
        return self.table[Path(rel).stem]


@pytest.fixture
def env(tmp_path):
    v = tmp_path / "vault"
    for d in ("Inbox", "Projects", "Areas", "Resources", "Archives"):
        (v / d).mkdir(parents=True)
    (v / "Inbox" / "Sure.md").write_text("sure thing", encoding="utf-8")
    (v / "Inbox" / "Hmm.md").write_text("hmm thing", encoding="utf-8")
    g = tmp_path / "Persona.md"
    g.write_text("# rules", encoding="utf-8")
    brain = bc.Brain(v, None, g, tmp_path / "out",
                     analyzer=FakeAnalyzer({"Sure": result("Resources"), "Hmm": result("Resources", 0.4)}),
                     embedder_check=lambda: "Ollama: reachable.")
    return v, brain


class Spy:
    def __init__(self):
        self.said = []

    def __call__(self, m):
        self.said.append(m)


def test_routing(env):
    v, brain = env
    spy = Spy()
    assert bc.route("just a thought", brain, spy) is None
    assert bc.route("/help", brain, spy).startswith("Send text")
    assert "Unknown command /nope" in bc.route("/nope", brain, spy)
    assert bc.route("/save is this saved?", brain, spy) == "__save__:is this saved?"
    assert bc.route("/save", brain, spy) == "Usage: /save <text>"
    assert bc.route("/ask", brain, spy) == "Usage: /ask <text>"
    assert bc.route("/status@mybot", brain, spy).startswith("1" if False else "2 note")


def test_question_mark_goes_to_ask(env):
    v, brain = env
    brain.ask = lambda q: f"answer to {q}"
    spy = Spy()
    assert bc.route("what is x?", brain, spy) == "answer to what is x?"
    assert spy.said  # told the user it is working


def test_errors_never_escape(env):
    v, brain = env

    def boom(q):
        raise RuntimeError("down")
    brain.ask = boom
    assert "failed" in bc.route("/ask hi", brain, Spy())
    assert "failed" in bc.route("why?", brain, Spy())


def test_file_plan_then_auto_then_undo(env):
    v, brain = env
    plan = bc.flatten_text(bc.route("/file plan", brain, Spy()))
    assert "Plan only" in plan and (v / "Inbox" / "Sure.md").exists()
    out = bc.flatten_text(bc.route("/file", brain, Spy()))
    assert "Filed 1, left 1" in out and (v / "Resources" / "Sure.md").exists()
    assert (v / "Inbox" / "Hmm.md").exists()
    assert "Hmm" in bc.flatten_text(bc.route("/review", brain, Spy()))
    undone = bc.route("/undo", brain, Spy())
    assert "Restored 1" in undone and (v / "Inbox" / "Sure.md").exists()


def test_file_arguments_and_limit(env):
    assert bc.parse_file_args("plan 5") == ("plan", 5)
    assert bc.parse_file_args("") == ("auto", 10)
    assert bc.parse_file_args("999") == ("auto", 50)
    v, brain = env
    out = bc.flatten_text(bc.route("/file 1", brain, Spy()))
    assert "1 more waiting" in out


def test_move_and_errors(env):
    v, brain = env
    assert bc.split_move_args("Prompt Ideas Projects") == ("Prompt Ideas", "Projects")
    assert bc.split_move_args("Projects") is None
    assert "Usage" in bc.route("/move Projects", brain, Spy())
    assert "Moved:" in bc.route("/move Hmm Areas", brain, Spy())
    assert (v / "Areas" / "Hmm.md").exists()
    assert "Not moved" in bc.route("/move Ghost Areas", brain, Spy())


def test_file_without_guidelines_explains(env):
    v, brain = env
    brain.guidelines = None
    assert "SECOND_BRAIN_GUIDELINES" in bc.flatten_text(bc.route("/file", brain, Spy()))


def test_status_reports_ollama(env):
    v, brain = env
    out = bc.route("/status", brain, Spy())
    assert "2 note(s) outside PARA" in out and "Ollama: reachable." in out


def test_split_message_keeps_everything_under_limit():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(300))
    parts = bc.split_message(text, 500)
    assert all(len(p) <= 500 for p in parts) and "".join(parts).replace("\n", "") == text.replace("\n", "")
    assert bc.split_message("x" * 1200, 500) and all(len(p) <= 500 for p in bc.split_message("x" * 1200, 500))


def test_bot_integration_capture_and_save(env, tmp_path):
    v, brain = env
    sent = []
    router = lambda t, say: bc.route(t, brain, say)  # noqa: E731

    def upd(text):
        return {"update_id": 1, "message": {"chat": {"id": 7}, "text": text}}
    inbox = v / "Inbox"
    handle_update(upd("Buy milk"), inbox, {7}, lambda c, t: sent.append(t), router)
    assert (inbox / "Buy milk.md").exists() and "Saved to Inbox" in sent[-1]
    handle_update(upd("/save Should I quit?"), inbox, {7}, lambda c, t: sent.append(t), router)
    assert (inbox / "Should I quit.md").exists()
    handle_update(upd("/status"), inbox, {7}, lambda c, t: sent.append(t), router)
    assert "outside PARA" in sent[-1]
    before = len(sent)
    handle_update(upd("/status"), inbox, {99}, lambda c, t: sent.append(t), router)
    assert len(sent) == before  # another chat is ignored


# ---------------------------------------------------------------- buttons and menu
def buttons_of(answer):
    return [b for r in bc.as_replies(answer) for row in r.buttons for b in row]


def test_file_offers_undo_and_plan_offers_file_now(env):
    v, brain = env
    assert ("File them now", "file") in buttons_of(bc.route("/file plan", brain, Spy()))
    assert ("Undo this filing", "undo") in buttons_of(bc.route("/file", brain, Spy()))


def test_review_has_a_row_of_folder_buttons_per_note(env):
    v, brain = env
    bc.route("/file", brain, Spy())          # Hmm stays in Inbox
    replies = bc.as_replies(bc.route("/review", brain, Spy()))
    row = [r for r in replies if r.buttons][0].buttons[0]
    assert [label for label, _ in row] == ["Projects", "Areas", "Resources", "Archives"]
    assert all(len(data.encode()) <= 64 for _, data in row)


def test_tapping_a_folder_button_moves_that_exact_note(env):
    v, brain = env
    replies = bc.as_replies(bc.route("/review", brain, Spy()))
    data = [r for r in replies if "Hmm" in r.text][0].buttons[0][3][1]   # Archives
    out = bc.route_button(data, brain)
    assert "Moved:" in out and (v / "Archives" / "Hmm.md").exists()
    assert "Not moved" in bc.route_button(data, brain)                  # second tap: already gone


def test_buttons_reject_stale_or_unknown_data(env):
    v, brain = env
    assert "expired" in bc.route_button("mv|k999|P", brain)
    assert "expired" in bc.route_button("mv|k1|Z", brain)
    assert bc.route_button("???", brain) == "Unknown button."


def test_undo_button(env):
    v, brain = env
    bc.route("/file", brain, Spy())
    assert "Restored 1" in bc.route_button("undo", brain)


def test_callback_update_runs_button_and_replies(env):
    v, brain = env
    sent, acked = [], []
    upd = {"update_id": 2, "callback_query": {"id": "cb1", "data": "undo", "message": {"chat": {"id": 7}}}}
    handle_update(upd, v / "Inbox", {7}, lambda c, t, b=None: sent.append(t),
                  on_button=lambda d, say: bc.route_button(d, brain, say), ack=acked.append)
    assert acked == ["cb1"] and sent and "Nothing undone" in sent[0]


def test_callback_from_other_chat_is_ignored(env):
    v, brain = env
    sent = []
    upd = {"update_id": 2, "callback_query": {"id": "cb1", "data": "undo", "message": {"chat": {"id": 99}}}}
    handle_update(upd, v / "Inbox", {7}, lambda c, t, b=None: sent.append(t),
                  on_button=lambda d, say: bc.route_button(d, brain, say))
    assert not sent


def test_run_sets_menu_and_sends_inline_keyboard(tmp_path):
    from gemini_note_review import telegram_capture as tc
    calls = []

    def fake_call(token, method, params, timeout):
        calls.append((method, params))
        if method == "getUpdates":
            if sum(1 for m, _ in calls if m == "getUpdates") == 1:
                return {"result": [{"update_id": 5, "message": {"chat": {"id": 7}, "text": "/x"}}]}
            raise KeyboardInterrupt
        return {}

    router = lambda t, say: bc.Reply("pick", [[("A", "mv|k1|P")]])  # noqa: E731
    with pytest.raises(KeyboardInterrupt):
        tc.run("T", tmp_path, {7}, call=fake_call, router=router, commands=bc.BOT_COMMANDS)
    menu = [p for m, p in calls if m == "setMyCommands"][0]
    assert "file" in menu["commands"]
    sent = [p for m, p in calls if m == "sendMessage"][0]
    assert '"callback_data": "mv|k1|P"' in sent["reply_markup"]
