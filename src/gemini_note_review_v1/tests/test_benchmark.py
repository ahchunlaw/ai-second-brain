import json

import pytest

from gemini_note_review import benchmark as bm


def make_vault(tmp_path):
    vault = tmp_path / "vault"
    (vault / "Inbox").mkdir(parents=True)
    (vault / "4. Archives").mkdir()
    (vault / "Inbox" / "Hobbies.md").write_text("fishing, hiking", encoding="utf-8")
    (vault / "Inbox" / "富爸爸，穷爸爸 概要.md").write_text("资产与负债", encoding="utf-8")
    (vault / "Inbox" / "Quote.md").write_text("be kind", encoding="utf-8")
    (vault / "4. Archives" / "PL-900.md").write_text("passed exam", encoding="utf-8")
    return vault


ROWS = [
    {"note": "Hobbies.md", "expected_category": "Areas", "reasoning": "r", "split": "dev"},
    {"note": "富爸爸，穷爸爸 概要.md", "expected_category": "Resources", "reasoning": "r", "split": "dev"},
    {"note": "PL-900.md", "expected_category": "Archives", "reasoning": "r", "split": "dev"},
    {"note": "Quote.md", "expected_category": "Inbox", "reasoning": "r", "split": "holdout"},
]


def fake(category_for, calls=None):
    def classify(guidelines, path, text):
        if calls is not None:
            calls.append(path)
        cat = category_for(path, len(calls) if calls is not None else 0)
        return {"para_category": cat, "confidence": 0.8, "needs_review": False,
                "destination_reason": "because", "purpose": "p", "uncertainties": []}
    return classify


def run(vault, rows, cache, classifier, **kw):
    paths = bm.resolve_notes(vault, rows)
    return bm.run_benchmark(rows=rows, paths=paths, vault=vault, guidelines="G", model="m",
                            repeats=kw.pop("repeats", 3), cache_dir=cache,
                            get_classifier=lambda: classifier, delay=0, log=lambda *_: None, **kw)


def test_dataset_validation(tmp_path):
    bad = tmp_path / "d.json"
    bad.write_text(json.dumps([{"note": "a.md", "expected_category": "Nope", "split": "x"}]))
    with pytest.raises(ValueError) as e:
        bm.load_dataset(bad)
    assert "expected_category" in str(e.value) and "split" in str(e.value)


def test_resolve_handles_chinese_and_reports_missing(tmp_path):
    vault = make_vault(tmp_path)
    assert bm.resolve_notes(vault, ROWS)["富爸爸，穷爸爸 概要.md"].exists()
    with pytest.raises(ValueError, match="not found"):
        bm.resolve_notes(vault, [{"note": "Missing.md", "expected_category": "Areas", "split": "dev"}])


def test_resolve_ambiguous(tmp_path):
    vault = make_vault(tmp_path)
    (vault / "4. Archives" / "Hobbies.md").write_text("dup", encoding="utf-8")
    with pytest.raises(ValueError, match="ambiguous"):
        bm.resolve_notes(vault, ROWS[:1])


def test_folder_hidden_by_default_and_cache_resumes(tmp_path):
    vault, cache, calls = make_vault(tmp_path), tmp_path / "cache", []
    clf = fake(lambda p, n: "Areas", calls)
    run(vault, ROWS[:3], cache, clf)
    assert len(calls) == 9
    assert all("/" not in c for c in calls)          # file name only: no folder leak
    run(vault, ROWS[:3], cache, clf)
    assert len(calls) == 9                            # second run: everything cached


def test_resume_after_crash(tmp_path):
    vault, cache, calls = make_vault(tmp_path), tmp_path / "cache", []

    def flaky(guidelines, path, text):
        calls.append(path)
        if len(calls) == 5:
            raise RuntimeError("503")
        return fake(lambda p, n: "Areas")(guidelines, path, text)

    entries = run(vault, ROWS[:3], cache, flaky)
    assert sum(1 for e in entries for c in e["calls"] if c["error"]) == 1
    run(vault, ROWS[:3], cache, fake(lambda p, n: "Areas", calls))
    assert len(calls) == 9 + 1                        # 9 attempts first time; resume retries only the 1 failure


def test_persona_change_invalidates_cache(tmp_path):
    vault, cache, calls = make_vault(tmp_path), tmp_path / "cache", []
    clf = fake(lambda p, n: "Areas", calls)
    run(vault, ROWS[:1], cache, clf, repeats=1)
    paths = bm.resolve_notes(vault, ROWS[:1])
    bm.run_benchmark(rows=ROWS[:1], paths=paths, vault=vault, guidelines="G v2", model="m", repeats=1,
                     cache_dir=cache, get_classifier=lambda: clf, delay=0, log=lambda *_: None)
    assert len(calls) == 2


def test_dry_run_makes_no_calls(tmp_path):
    vault, calls = make_vault(tmp_path), []
    run(vault, ROWS[:3], tmp_path / "cache", fake(lambda p, n: "Areas", calls), dry_run=True)
    assert calls == []


def test_scoring_inbox_maps_to_needs_review_and_majority(tmp_path):
    vault = make_vault(tmp_path)
    answers = {"Hobbies.md": ["Areas", "Areas", "Resources"],   # majority right, unstable
               "富爸爸，穷爸爸 概要.md": ["Areas"] * 3,            # wrong
               "PL-900.md": ["Archives"] * 3,                     # right
               "Quote.md": ["Needs Review"] * 3}                  # Inbox -> Needs Review: right
    seen = {}

    def clf(guidelines, path, text):
        i = seen[path] = seen.get(path, -1) + 1
        return {"para_category": answers[path][i], "confidence": 0.7, "needs_review": False,
                "destination_reason": "x", "purpose": "y", "uncertainties": []}

    entries = run(vault, ROWS, tmp_path / "cache", clf)
    s = bm.score(entries)
    assert s["notes_correct"] == 3 and s["notes_answered"] == 4
    assert s["accuracy_majority"] == 0.75
    assert s["consistency_all_repeats_agree"] == 0.75
    assert s["confusion_matrix"]["Resources"]["Areas"] == 1
    assert s["confusion_matrix"]["Needs Review"]["Needs Review"] == 1
    assert s["coverage_confident"] == 0.75 and s["accuracy_when_confident"] == pytest.approx(2 / 3)


def test_also_acceptable(tmp_path):
    vault = make_vault(tmp_path)
    rows = [dict(ROWS[0], also_acceptable=["Resources"])]
    entries = run(vault, rows, tmp_path / "cache", fake(lambda p, n: "Resources"))
    s = bm.score(entries)
    assert s["notes_correct"] == 1 and s["notes_correct_via_also_acceptable"] == 1


def test_holdout_report_hides_per_note_details(tmp_path):
    vault = make_vault(tmp_path)
    entries = run(vault, ROWS[3:], tmp_path / "cache", fake(lambda p, n: "Areas"))
    s = bm.score(entries)
    meta = {k: "x" for k in ("run_id", "model", "split", "repeats", "label", "guidelines_sha256_8",
                              "dataset_notes", "folder_path_sent_to_model")}
    bm.write_outputs(tmp_path / "out", entries, s, meta, detailed=False)
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Quote.md" not in text and "Hidden on purpose" in text
    assert not (tmp_path / "out" / "predictions.csv").exists()


def test_dev_report_has_error_analysis_and_csv(tmp_path):
    vault = make_vault(tmp_path)
    entries = run(vault, ROWS[:3], tmp_path / "cache", fake(lambda p, n: "Projects"))
    s = bm.score(entries)
    meta = {k: "x" for k in ("run_id", "model", "split", "repeats", "label", "guidelines_sha256_8",
                              "dataset_notes", "folder_path_sent_to_model")}
    bm.write_outputs(tmp_path / "out", entries, s, meta, detailed=True)
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Error analysis: 3 wrong" in text and "富爸爸" in text
    assert (tmp_path / "out" / "predictions.csv").exists()


def test_holdout_needs_final_flag(monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", "--vault", "v", "--guidelines", "g", "--split", "holdout"])
    with pytest.raises(SystemExit, match="--final"):
        bm.main()
