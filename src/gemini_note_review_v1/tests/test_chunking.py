from gemini_note_review import chunking as ch


def para(word, n):
    return " ".join([word] * n)


def test_short_note_is_one_passage():
    c = ch.chunk_note("Shows\nname - anime\n")
    assert len(c) == 1 and c[0]["ord"] == 0 and c[0]["heading"] == "" and "anime" in c[0]["text"]


def test_empty_note_still_has_a_passage():
    assert ch.chunk_note("") == [{"ord": 0, "heading": "", "text": ""}]


def test_split_at_headings_with_breadcrumb():
    text = f"# Exam\n{para('alpha', 60)}\n\n## Study plan\n{para('beta', 60)}\n\n## Results\n{para('gamma', 60)}"
    c = ch.chunk_note(text, target=500, min_chars=100)
    assert [x["heading"] for x in c] == ["Exam", "Exam > Study plan", "Exam > Results"]
    assert c[1]["text"].startswith("## Study plan")


def test_hash_inside_code_fence_is_not_a_heading():
    text = f"# Real\n{para('word', 80)}\n```\n# not a heading\nx = 1\n```\n{para('more', 80)}"
    c = ch.chunk_note(text, target=2000)
    assert len(c) == 1 and c[0]["heading"] == "Real"


def test_long_section_is_cut_and_nothing_is_lost():
    sentences = [f"Sentence number {i} says something distinct about item{i}." for i in range(120)]
    text = "# Long\n" + " ".join(sentences)
    c = ch.chunk_note(text, target=600, min_chars=100)
    assert len(c) > 4
    assert all(len(x["text"]) <= 600 + 100 for x in c)
    joined = " ".join(x["text"] for x in c)
    assert all(f"item{i}." in joined for i in range(120))


def test_unbroken_text_is_hard_cut_with_overlap():
    c = ch.chunk_note("x" * 3000, target=1000, min_chars=100, overlap=100)
    assert len(c) >= 3 and all(len(x["text"]) <= 1000 for x in c)


def test_tiny_sections_are_merged_not_stranded():
    text = "# A\nshort\n\n# B\nalso short\n\n# C\n" + para("body", 100)
    c = ch.chunk_note(text, target=800, min_chars=250)
    assert len(c) <= 2 and "also short" in " ".join(x["text"] for x in c)


def test_tiny_last_section_joins_previous():
    text = f"# A\n{para('body', 150)}\n\n# B\nend"
    c = ch.chunk_note(text, target=1000, min_chars=250)
    assert len(c) == 1 and c[-1]["text"].rstrip().endswith("end")


def test_short_real_section_at_the_end_keeps_its_own_passage():
    text = f"# A\n{para('body', 150)}\n\n## Results\nI passed the exam with a score of 812 out of 1000."
    c = ch.chunk_note(text, target=1000, min_chars=250)
    assert len(c) == 2 and c[-1]["heading"] == "A > Results" and "812" in c[-1]["text"]


def test_chinese_sentences_split():
    text = "# 概要\n" + "资产是把钱放进口袋的东西。" * 120
    c = ch.chunk_note(text, target=300, min_chars=50)
    assert len(c) > 3 and all(len(x["text"]) <= 300 + 50 for x in c)  # target + merge slack


def test_ords_are_sequential_and_embed_text_carries_title_and_heading():
    c = ch.chunk_note(f"# A\n{para('a', 200)}\n\n# B\n{para('b', 200)}", target=500, min_chars=100)
    assert [x["ord"] for x in c] == list(range(len(c)))
    assert ch.embed_text("PL-900", "Exam > Results", "passed").startswith("PL-900 > Exam > Results\n\n")
    assert ch.embed_text("PL-900", "", "passed").startswith("PL-900\n\n")
