import pytest

from gemini_note_review.embedders import OllamaEmbedder


def test_limits_default_and_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT", "")
    monkeypatch.setenv("OLLAMA_BATCH", "")
    e = OllamaEmbedder()
    assert (e.timeout, e.batch) == (600, 4)
    monkeypatch.setenv("OLLAMA_TIMEOUT", "900")
    monkeypatch.setenv("OLLAMA_BATCH", "1")
    e = OllamaEmbedder()
    assert (e.timeout, e.batch) == (900, 1)


def test_batches_are_split(monkeypatch):
    monkeypatch.setenv("OLLAMA_BATCH", "2")
    e, sizes = OllamaEmbedder(), []
    e._post = lambda texts: sizes.append(len(texts)) or [[1.0]] * len(texts)
    assert len(e.embed_documents(["a", "b", "c", "d", "e"])) == 5
    assert sizes == [2, 2, 1]


def test_timeout_is_not_reported_as_unreachable():
    e = OllamaEmbedder(timeout=5)

    class Slow:
        def open(self, *a, **k):
            raise TimeoutError("timed out")

    e._opener = Slow()
    with pytest.raises(RuntimeError, match="did not answer within 5s"):
        e.embed_query("x")
