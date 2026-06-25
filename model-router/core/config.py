"""Central configuration. Everything overridable via environment variables so the
shim behaves the same on a laptop and on multi-GPU Azure boxes without code changes.
"""
from __future__ import annotations

import os


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# --- Classifier (Step 2b) -------------------------------------------------
# Tiny CPU-only model that reads each prompt and emits routing metadata.
CLASSIFIER_MODEL = _env("ARBITER_CLASSIFIER_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
CLASSIFIER_MAX_NEW_TOKENS = int(_env("ARBITER_CLASSIFIER_MAX_TOKENS", "48"))
# When True, never attempt to load the LLM — always use the heuristic fallback.
CLASSIFIER_FORCE_HEURISTIC = _env("ARBITER_CLASSIFIER_HEURISTIC", "0") == "1"

# --- Discovery (Step 3) ---------------------------------------------------
HF_HUB_API = _env("ARBITER_HF_API", "https://huggingface.co/api")
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
DISCOVERY_LIMIT = int(_env("ARBITER_DISCOVERY_LIMIT", "8"))

# --- Inference (Step 5) ---------------------------------------------------
# Local OpenAI-compatible server. Works for both Ollama (:11434) and
# llama.cpp's llama-server (:8080) — set ARBITER_LOCAL_BASE accordingly.
LOCAL_OPENAI_BASE = _env("ARBITER_LOCAL_BASE", "http://localhost:11434/v1")
LOCAL_API_KEY = _env("ARBITER_LOCAL_KEY", "no-key")
# litellm provider prefix for local calls ("openai/" = generic OpenAI-compatible).
LOCAL_PROVIDER_PREFIX = _env("ARBITER_LOCAL_PREFIX", "ollama/")
INFERENCE_TIMEOUT = float(_env("ARBITER_INFERENCE_TIMEOUT", "120"))

# Small, CPU-runnable instruct models appended to every routing plan as
# last-resort candidates so the in-process transformers backend can always
# produce a real completion (RAM-guarded; biggest that fits is used).
# Ordered largest -> smallest so we prefer the most capable that fits.
CPU_FALLBACK_MODELS = [
    m.strip()
    for m in _env(
        "ARBITER_CPU_FALLBACKS",
        "Qwen/Qwen2.5-0.5B-Instruct,"
        "HuggingFaceTB/SmolLM2-360M-Instruct,"
        "HuggingFaceTB/SmolLM2-135M-Instruct",
    ).split(",")
    if m.strip()
]
# Task-specialised tiny models, tried ahead of the generic fallbacks.
CPU_FALLBACK_BY_TASK = {
    "code": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
}

# --- Server (Step 7) ------------------------------------------------------
HOST = _env("ARBITER_HOST", "127.0.0.1")
PORT = int(_env("ARBITER_PORT", "8000"))

# Reserve a little headroom so we never schedule a model into the last MB of VRAM.
VRAM_HEADROOM_GB = float(_env("ARBITER_VRAM_HEADROOM_GB", "0.5"))
RAM_HEADROOM_GB = float(_env("ARBITER_RAM_HEADROOM_GB", "1.0"))
