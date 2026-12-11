import json
import sys
from pathlib import Path

import pytest

from gemini_note_review import automove as am
from gemini_note_review import cli
from gemini_note_review import move as mv


def result(category, confidence=0.95, needs_review=False, reason="because"):
    return {"main_subject": "x", "summary": "x", "purpose": "x", "current_relevance": "x", "future_utility": "x",
            "information_condition": "x", "para_category": category, "destination_reason": reason,
            "confidence": confidence, "needs_review": needs_review, "uncertainties": [], "related_topics": []}


class FakeAnalyzer:
    """Returns a canned analysis per note name; an Exception value is raised."""

    def __init__(self, table):
        self.table, self.calls = table, []

    def analyse(self, guidelines, relative_path, text):
        name = Path(relative_path).stem
        self.calls.append(name)
        out = self.table[name]
        if isinstance(out, BaseException):
            raise out
        return out


@pytest.fixture
def vault(tmp_path):
    v = tmp_path / "vault"
    for d in ("Inbox", "1. Projects", "2. Areas", "3. Resources", "4. Archives"):
        (v / d).mkdir(parents=True)
    for name in ("Entertainment", "Old Trip", "Maybe", "Unsure", "Clash", "Broken"):
        (v / "Inbox" / f"{name}.md").write_text(f"text of {name}", encoding="utf-8")
    (v / "Inbox" / "Empty.md").write_text("   \n", encoding="utf-8")
    (v / "2. Areas" / "Filed By Me.md").write_text("I put this here", encoding="utf-8")
    (v / "3. Resources" / "Clash.md").write_text("already here", encoding="utf-8")
    return v


@pytest.fixture
def out(tmp_path):
    return tmp_path / "vault_gemini_review"


TABLE = {
    "Entertainment": result("Resources", 0.92, reason="A list of shows to watch"),
    "Old Trip": result("Archives", 0.95),
    "Maybe": result("Archives", 0.85),                       # below the higher Archives bar
    "Unsure": result("Needs Review", 0.4),
    "Clash": result("Resources", 0.9),
    "Broken": RuntimeError("503 service unavailable"),
    "Empty": result("Areas"),
}


def run(vault, out, mode="auto", table=None, **kw):
    notes = sorted((vault / "Inbox").glob("*.md"))
    logs = []
    r = am.run_auto(vault, notes, FakeAnalyzer(table or TABLE), "guidelines", out, mode, 0.8, 0.9, 0, 0, "m",
                    skipped_filed=2, log=logs.append, **kw)
    return r, logs


# ------------------------------------------------------------------ policy
@pytest.mark.parametrize("res,current,expect", [
    (result("Resources", 0.8), None, "move"),
    (result("Resources", 0.79), None, "stay"),
    (result("Archives", 0.89), None, "stay"),
    (result("Archives", 0.9), None, "move"),
    (result("Projects", 0.99, needs_review=True), None, "stay"),
    (result("Needs Review", 0.99), None, "stay"),
    (result("Areas", 0.99), "Resources", "stay"),            # the user filed it; never moved
])
def test_decide(res, current, expect):
    assert am.decide(res, current, 0.8, 0.9)[0] == expect


def test_decide_explains_itself():
    assert "below the 90% bar for Archives" in am.decide(result("Archives", 0.85), None, 0.8, 0.9)[1]
    assert "flagged it as uncertain" in am.decide(result("Areas", 0.99, True), None, 0.8, 0.9)[1]


# ------------------------------------------------------------------ a session
def test_auto_session_files_only_the_confident_notes(vault, out):
    r, _ = run(vault, out)
    moved = {e["note"]: e["to"] for e in r["entries"] if e["action"] == "moved"}
    assert moved == {"Inbox/Entertainment.md": "3. Resources/Entertainment.md",
                     "Inbox/Old Trip.md": "4. Archives/Old Trip.md"}
    for stayed in ("Maybe", "Unsure", "Broken", "Empty", "Clash"):
        assert (vault / "Inbox" / f"{stayed}.md").is_file()
    assert (vault / "3. Resources" / "Clash.md").read_text(encoding="utf-8") == "already here"   # never overwritten
    assert (vault / "2. Areas" / "Filed By Me.md").is_file()
    by = {e["note"]: e for e in r["entries"]}
    assert by["Inbox/Clash.md"]["action"] == "failed" and "left in place" in by["Inbox/Clash.md"]["why"]
    assert by["Inbox/Broken.md"]["action"] == "failed" and "503" in by["Inbox/Broken.md"]["why"]
    assert by["Inbox/Empty.md"]["why"] == "empty note"


def test_summary_file_tells_the_story(vault, out):
    r, logs = run(vault, out)
    text = r["summary_path"].read_text(encoding="utf-8")
    assert r["summary_path"].parent == out / "sessions" and r["summary_path"].stem == r["session"]
    assert "## Moved" in text and "| Entertainment.md | Inbox/Entertainment.md | 3. Resources/Entertainment.md | 92% |" in text
    assert "## Left where they were" in text and "below the 90% bar for Archives" in text
    assert "## Failed" in text and "move --undo-session " + r["session"] in text and "2 already inside a PARA folder" in text
    assert any("Summary:" in x for x in logs) and any("Undo this session" in x for x in logs)


def test_plan_mode_moves_nothing(vault, out):
    r, _ = run(vault, out, mode="plan")
    assert sorted(p.name for p in (vault / "Inbox").glob("*.md")) == sorted(
        ["Entertainment.md", "Old Trip.md", "Maybe.md", "Unsure.md", "Clash.md", "Broken.md", "Empty.md"])
    text = r["summary_path"].read_text(encoding="utf-8")
    assert "PLAN (nothing was moved)" in text and "## Would move" in text and "undo-session" not in text
    assert r["session"].startswith("plan-")


def test_every_decision_is_logged_with_the_session(vault, out):
    r, _ = run(vault, out)
    records = mv.read_log(out / "review_log.jsonl")
    assert {x["session"] for x in records} == {r["session"]}
    decisions = {x["note"]: x["decision"] for x in records}
    assert decisions["Inbox/Entertainment.md"] == "auto_moved" and decisions["Inbox/Maybe.md"] == "auto_stayed"
    assert decisions["Inbox/Empty.md"] == "empty" and decisions["Inbox/Broken.md"] == "analysis_failed"
    assert decisions["Inbox/Clash.md"].startswith("move_failed")
    moved = next(x for x in records if x["note"] == "Inbox/Entertainment.md")
    assert moved["from_path"] == "Inbox/Entertainment.md" and Path(moved["final_path"]).is_file()


def test_interrupt_still_writes_the_summary(vault, out):
    table = {**TABLE, "Maybe": KeyboardInterrupt()}
    r, _ = run(vault, out, table=table)
    assert r["interrupted"]
    assert "Stopped early" in r["summary_path"].read_text(encoding="utf-8")


# ------------------------------------------------------------------ the CLI
@pytest.fixture
def cli_env(vault, out, tmp_path, monkeypatch):
    guide = tmp_path / "Persona.md"
    guide.write_text("be nice", encoding="utf-8")
    analyzer = FakeAnalyzer(TABLE)
    monkeypatch.setattr(cli, "load_settings", lambda: ("key", "model-x"))
    monkeypatch.setattr(cli, "GeminiNoteAnalyzer", lambda key, model: analyzer)
    return guide, analyzer


def test_cli_auto_skips_notes_you_already_filed(vault, out, cli_env, monkeypatch, capsys):
    guide, analyzer = cli_env
    monkeypatch.setattr(sys, "argv", ["x", "--vault", str(vault), "--guidelines", str(guide), "--auto",
                                      "--delay", "0", "--limit", "50"])
    cli.main()
    assert "Filed By Me" not in analyzer.calls and "Clash" in analyzer.calls
    # 'Filed By Me' and the pre-existing 'Clash' in Resources are already filed: 2 left alone
    text = capsys.readouterr().out
    assert "2 note(s) already in a PARA folder will not be touched" in text
    assert (vault / "3. Resources" / "Entertainment.md").is_file()


def test_cli_plan_flag_and_bad_thresholds(vault, cli_env, monkeypatch, capsys):
    guide, _ = cli_env
    monkeypatch.setattr(sys, "argv", ["x", "--vault", str(vault), "--guidelines", str(guide), "--plan", "--delay", "0"])
    cli.main()
    assert (vault / "Inbox" / "Entertainment.md").is_file() and "would move" in capsys.readouterr().out.lower()
    monkeypatch.setattr(sys, "argv", ["x", "--vault", str(vault), "--guidelines", str(guide), "--auto",
                                      "--min-confidence", "1.5"])
    with pytest.raises(SystemExit, match="between 0 and 1"):
        cli.main()


def test_cli_interactive_mode_survives_an_empty_note(vault, cli_env, monkeypatch):
    guide, _ = cli_env
    for p in list((vault / "Inbox").glob("*.md")):
        if p.stem != "Empty":
            p.unlink()
    monkeypatch.setattr(sys, "argv", ["x", "--vault", str(vault), "--guidelines", str(guide), "--delay", "0"])
    cli.main()                                   # used to raise NameError: 'action' is not defined
    assert (vault / "Inbox" / "Empty.md").is_file()


# ------------------------------------------------------------------ moving by hand
def test_manual_move_and_correction_record(vault, out):
    run(vault, out)                                           # Gemini files Entertainment under Resources
    r = mv.move_note(vault, out, "Entertainment", "areas")
    assert r["ai_category"] == "Resources" and r["to"] == "2. Areas/Entertainment.md"
    assert (vault / "2. Areas" / "Entertainment.md").is_file() and not (vault / "3. Resources" / "Entertainment.md").exists()
    rec = mv.read_log(out / "review_log.jsonl")[-1]
    assert rec["decision"] == "manual_move" and rec["ai_category"] == "Resources" and rec["to_category"] == "Areas"


def test_manual_move_options_and_errors(vault, out):
    assert mv.move_note(vault, out, "Maybe", "Projects", dry_run=True)["to"] == "1. Projects/Maybe.md"
    assert (vault / "Inbox" / "Maybe.md").is_file()                                   # dry run changed nothing
    r = mv.move_note(vault, out, "Maybe.md", "Resources", subfolder="Media")
    assert r["to"] == "3. Resources/Media/Maybe.md" and (vault / "3. Resources" / "Media" / "Maybe.md").is_file()
    assert mv.move_note(vault, out, "Maybe", "Inbox")["to"] == "Inbox/Maybe.md"      # back to Inbox
    with pytest.raises(mv.MoveError, match="Unknown category"):
        mv.move_note(vault, out, "Maybe", "Stuff")
    with pytest.raises(mv.MoveError, match="Did you mean"):
        mv.move_note(vault, out, "Entertain", "Areas")
    with pytest.raises(mv.MoveError, match="No note named"):
        mv.move_note(vault, out, "zzz", "Areas")
    with pytest.raises(mv.MoveError, match="already in"):
        mv.move_note(vault, out, "Unsure", "Inbox")
    with pytest.raises(mv.MoveError, match="refusing to overwrite"):
        mv.move_note(vault, out, "Inbox/Clash", "Resources")


def test_ambiguous_name_asks_for_a_path(vault, out):
    (vault / "Inbox" / "Sub").mkdir()
    (vault / "Inbox" / "Sub" / "Maybe.md").write_text("another", encoding="utf-8")
    with pytest.raises(mv.MoveError, match="give the path instead"):
        mv.move_note(vault, out, "Maybe", "Areas")
    assert mv.move_note(vault, out, "Inbox/Sub/Maybe", "Areas")["to"] == "2. Areas/Maybe.md"


# ------------------------------------------------------------------ undo
def test_undo_session_puts_notes_back(vault, out):
    r, _ = run(vault, out)
    assert [s["moved"] for s in mv.list_sessions(mv.read_log(out / "review_log.jsonl"))] == [2]
    dry = mv.undo_session(vault, out, "last", dry_run=True)
    assert len(dry["restored"]) == 2 and (vault / "3. Resources" / "Entertainment.md").is_file()
    u = mv.undo_session(vault, out, "last")
    assert sorted(u["restored"]) == ["Inbox/Entertainment.md", "Inbox/Old Trip.md"] and u["session"] == r["session"]
    assert (vault / "Inbox" / "Entertainment.md").is_file() and not (vault / "4. Archives" / "Old Trip.md").exists()
    again = mv.undo_session(vault, out, r["session"])
    assert again["restored"] == [] and len(again["skipped"]) == 2


def test_undo_skips_notes_you_moved_since(vault, out):
    r, _ = run(vault, out)
    mv.move_note(vault, out, "Entertainment", "Areas")
    u = mv.undo_session(vault, out, r["session"])
    assert u["restored"] == ["Inbox/Old Trip.md"]
    assert u["skipped"][0][0] == "Inbox/Entertainment.md" and "moved it since" in u["skipped"][0][1]
    assert (vault / "2. Areas" / "Entertainment.md").is_file()


def test_undo_without_any_session_explains(vault, out):
    with pytest.raises(mv.MoveError, match="No automatic session"):
        mv.undo_session(vault, out, "last")


# ------------------------------------------------------------------ corrections become test data
def test_export_corrections(vault, out, tmp_path):
    run(vault, out)
    mv.move_note(vault, out, "Entertainment", "Areas")        # Resources -> Areas: interchangeable, not a mistake
    mv.move_note(vault, out, "Old Trip", "Projects")           # Archives -> Projects: a real correction
    mv.move_note(vault, out, "Unsure", "Resources")            # Gemini said Needs Review; I decided
    dest = tmp_path / "corrections.json"
    r = mv.export_corrections(out, dest)
    rows = {x["note"]: x for x in json.loads(dest.read_text(encoding="utf-8"))}
    assert r["rows"] == 2 and r["ignored_areas_resources"] == 1
    assert rows["Old Trip"]["expected_category"] == "Projects" and "Gemini said Archives (95% confident)" in rows["Old Trip"]["reasoning"]
    assert rows["Unsure"]["expected_category"] == "Resources" and rows["Old Trip"]["split"] == "dev"
    from gemini_note_review.benchmark import load_dataset
    assert len(load_dataset(dest)) == 2                      # the benchmark accepts the rows as they are


def test_move_cli(vault, out, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["move", "Entertainment", "Areas", "--vault", str(vault), "--output", str(out)])
    mv.main()
    assert "Moved: Inbox/Entertainment.md  ->  2. Areas/Entertainment.md" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["move", "--sessions", "--vault", str(vault), "--output", str(out)])
    mv.main()
    assert "No automatic sessions" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["move", "nothing here", "Areas", "--vault", str(vault), "--output", str(out)])
    with pytest.raises(SystemExit, match="No note named"):
        mv.main()
    monkeypatch.setattr(sys, "argv", ["move", "--vault", str(vault), "--output", str(out)])
    with pytest.raises(SystemExit, match="Usage"):
        mv.main()
