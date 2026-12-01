"""Let the tests run even if google-genai is not installed (no real API is ever called)."""
import sys
import types

try:
    import google.genai  # noqa: F401
except ImportError:
    google = types.ModuleType("google")
    genai = types.ModuleType("google.genai")
    genai.types = types.ModuleType("google.genai.types")
    genai.Client = object
    google.genai = genai
    sys.modules.update({"google": google, "google.genai": genai, "google.genai.types": genai.types})
