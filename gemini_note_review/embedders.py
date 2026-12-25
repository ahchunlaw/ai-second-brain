"""Embedding backends: turn text into vectors (lists of numbers) that capture meaning.

Two interchangeable backends with the same two methods:
    embed_documents(texts) -> list of vectors     (for your notes)
    embed_query(text)      -> one vector          (for a question)

  ollama  local model running on your PC (default bge-m3; multilingual). Notes never leave your PC.
  gemini  Google's gemini-embedding-001 over the API (needs GEMINI_API_KEY).

Vectors from DIFFERENT models cannot be compared, so every backend has a unique `name`
(for example "ollama:bge-m3") that is stored with its vectors and checked when searching.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from typing import Any

MAX_CHARS = 6000  # embedding models have an input limit (Gemini: 2,048 tokens); keep inputs bounded


def l2_normalise(vec: list[float]) -> list[float]:
    """Scale to length 1, so cosine similarity becomes a plain dot product."""
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _env_number(name: str, default: int) -> int:
    """A positive whole number from the environment or .env, else the default."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    try:
        value = int(os.getenv(name, "").strip())
    except ValueError:
        return default
    return value if value > 0 else default


class OllamaEmbedder:
    def __init__(self, model: str = "bge-m3", host: str | None = None, timeout: float | None = None):
        # A slow CPU can need minutes per request, so both limits can be set in .env.
        timeout = timeout or _env_number("OLLAMA_TIMEOUT", 600)
        self.batch = _env_number("OLLAMA_BATCH", 4)
        host = host or os.getenv("OLLAMA_HOST") or "http://localhost:11434"
        if not host.startswith(("http://", "https://")):
            host = "http://" + host  # OLLAMA_HOST is often written as 127.0.0.1:11434
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.name = f"ollama:{model}"
        # Talk to Ollama directly. A corporate/system proxy must not intercept localhost.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "truncate": True,
                   "input": [(t[:MAX_CHARS] or " ") for t in texts]}
        req = urllib.request.Request(f"{self.host}/api/embed", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code == 404:
                raise RuntimeError(f"Ollama does not have the model {self.model!r}. Run: ollama pull {self.model}") from exc
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                raise RuntimeError(f"Ollama did not answer within {self.timeout:.0f}s (a slow CPU, not a lost "
                                   "connection). Raise OLLAMA_TIMEOUT or lower OLLAMA_BATCH in .env.") from exc
            raise RuntimeError(f"Cannot reach Ollama at {self.host}. Is the Ollama app running? ({exc})") from exc
        vectors = data.get("embeddings")
        if not vectors or len(vectors) != len(texts) or not all(vectors):
            raise RuntimeError(f"Unexpected reply from Ollama /api/embed: {str(data)[:200]}")
        return vectors

    def embed_documents(self, texts: list[str], batch: int | None = None) -> list[list[float]]:
        batch = batch or self.batch
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            out.extend(self._post(texts[i:i + batch]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._post([text])[0]


class GeminiEmbedder:
    """gemini-embedding-001. Documents and questions use different task types, as Google recommends.

    NOTE: written to the google-genai SDK's documented `embed_content` call but not yet run
    against the live API by the author; the first real run is the test.
    """

    def __init__(self, client: Any, types: Any, model: str = "gemini-embedding-001", dims: int = 768,
                 pause: float = 1.0):
        self.client, self.types, self.model, self.dims, self.pause = client, types, model, dims, pause
        self.name = f"gemini:{model}:{dims}"

    @classmethod
    def from_key(cls, api_key: str, model: str = "gemini-embedding-001", dims: int = 768) -> "GeminiEmbedder":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
            timeout=120_000,
            retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0, max_delay=30.0,
                                                 exp_base=2.0, jitter=1.0)))
        return cls(client, types, model, dims)

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        response = self.client.models.embed_content(
            model=self.model, contents=[t[:MAX_CHARS] or " " for t in texts],
            config=self.types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dims))
        vectors = [list(e.values) for e in response.embeddings]
        if len(vectors) != len(texts):
            raise RuntimeError("Gemini returned a different number of embeddings than inputs.")
        return vectors

    def embed_documents(self, texts: list[str], batch: int = 20) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            if i and self.pause:
                time.sleep(self.pause)  # stay under free-tier rate limits
            out.extend(self._embed(texts[i:i + batch], "RETRIEVAL_DOCUMENT"))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def make_embedder(kind: str, model: str | None = None, host: str | None = None, dims: int = 768):
    if kind == "ollama":
        return OllamaEmbedder(model or "bge-m3", host)
    if kind == "gemini":
        from .config import load_settings
        return GeminiEmbedder.from_key(load_settings()[0], model or "gemini-embedding-001", dims)
    raise ValueError(f"Unknown embedder {kind!r}; choose 'ollama' or 'gemini'.")
