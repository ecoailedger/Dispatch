"""Step 2b — AI Classifier.

A tiny CPU-only model (SmolLM2-135M-Instruct) reads each raw prompt and returns
structured routing metadata::

    {"task_type": ..., "complexity": ..., "latency_sensitive": ...}

This is the *primary routing signal*. No keyword routing happens anywhere else in
the stack. The keyword logic that lives here is only a deterministic fallback used
when the tiny LLM is not installed (or fails to load), or when forced on for speed.
It keeps the whole shim runnable and swaps to/from the LLM transparently.

Reality check (measured, CPU, SmolLM2-135M): the LLM path emits valid JSON via
few-shot priming, but it costs ~5-8s per call and its accuracy is rough (it *is*
135M params). The heuristic costs <2ms and is competitive on these short prompts.
So: the LLM path is the spec's primary signal and fully wired, but on a CPU box
the heuristic is often the better default (set ARBITER_CLASSIFIER_HEURISTIC=1).
A 360M/fine-tuned classifier head or a GPU closes the gap.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from . import config

# Closed vocabularies. The router and discovery layer map these to HF pipeline
# tags, so they must stay stable.
TASK_TYPES = (
    "qa",
    "code",
    "summarization",
    "chat",
    "reasoning",
    "extraction",
    "translation",
    "creative",
)
COMPLEXITIES = ("low", "medium", "high")

_SYSTEM_PROMPT = (
    "You are a routing classifier. For each user prompt, output ONLY a compact "
    "JSON object on a single line and nothing else.\n"
    'Schema: {"task_type": one of '
    + json.dumps(list(TASK_TYPES))
    + ', "complexity": "low"|"medium"|"high", "latency_sensitive": true|false}\n'
    "Meanings: qa=factual question, code=write/debug code, "
    "summarization=condense text, chat=casual conversation, reasoning=multi-step "
    "logic/math, extraction=pull structured fields from text, "
    "translation=between languages, creative=stories/marketing copy."
)

# Few-shot examples. Tiny models (135M) won't follow a JSON instruction zero-shot,
# but they reliably *continue a pattern* — so we prime with worked examples.
_FEWSHOT: list[tuple[str, dict[str, Any]]] = [
    ("What is the capital of Japan?",
     {"task_type": "qa", "complexity": "low", "latency_sensitive": True}),
    ("Write a Python function to merge two sorted lists.",
     {"task_type": "code", "complexity": "medium", "latency_sensitive": True}),
    ("Summarise this 10-page contract into key points.",
     {"task_type": "summarization", "complexity": "medium", "latency_sensitive": False}),
    ("Prove that the square root of 2 is irrational, step by step.",
     {"task_type": "reasoning", "complexity": "high", "latency_sensitive": False}),
    ("Translate 'good morning, how are you?' into German.",
     {"task_type": "translation", "complexity": "low", "latency_sensitive": True}),
]


def _build_messages(prompt: str) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [{"role": "system", "content": _SYSTEM_PROMPT}]
    for example, answer in _FEWSHOT:
        msgs.append({"role": "user", "content": example})
        msgs.append({"role": "assistant", "content": json.dumps(answer)})
    msgs.append({"role": "user", "content": prompt[:2000]})
    return msgs


class PromptClassifier:
    """Wraps the tiny LLM with a transparent heuristic fallback."""

    def __init__(self) -> None:
        self.model_name = config.CLASSIFIER_MODEL
        self._pipe = None
        self._load_attempted = False
        self._load_error: str | None = None
        self.backend = "uninitialized"  # -> "llm" | "heuristic"

    # -- model loading -----------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True

        if config.CLASSIFIER_FORCE_HEURISTIC:
            self._load_error = "forced heuristic via ARBITER_CLASSIFIER_HEURISTIC=1"
            self.backend = "heuristic"
            return

        try:
            from transformers import pipeline  # heavy import, done lazily

            self._pipe = pipeline(
                "text-generation",
                model=self.model_name,
                device=-1,  # CPU only, per spec
            )
            self.backend = "llm"
        except Exception as exc:  # not installed / no weights / offline
            self._load_error = f"{type(exc).__name__}: {exc}"
            self.backend = "heuristic"

    # -- public API --------------------------------------------------------
    def classify(self, prompt: str) -> dict[str, Any]:
        """Return routing metadata for a raw prompt."""
        self._ensure_loaded()
        started = time.perf_counter()

        if self.backend == "llm" and self._pipe is not None:
            try:
                result = self._classify_llm(prompt)
                result["_meta"] = self._meta(started, "llm")
                return result
            except Exception as exc:  # fall back rather than fail the request
                self._load_error = f"runtime: {type(exc).__name__}: {exc}"
                # fall through to heuristic

        result = self._classify_heuristic(prompt)
        result["_meta"] = self._meta(started, "heuristic")
        return result

    def _meta(self, started: float, backend: str) -> dict[str, Any]:
        return {
            "backend": backend,
            "model": self.model_name if backend == "llm" else None,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "load_error": self._load_error,
        }

    # -- LLM path ----------------------------------------------------------
    def _classify_llm(self, prompt: str) -> dict[str, Any]:
        messages = _build_messages(prompt)
        out = self._pipe(
            messages,
            max_new_tokens=config.CLASSIFIER_MAX_NEW_TOKENS,
            do_sample=False,
            return_full_text=False,
        )
        text = out[0]["generated_text"]
        if isinstance(text, list):  # some pipelines return chat lists
            text = text[-1].get("content", "")
        parsed = _extract_json(text)
        return _coerce(parsed, fallback=self._classify_heuristic(prompt))

    # -- heuristic fallback ------------------------------------------------
    def _classify_heuristic(self, prompt: str) -> dict[str, Any]:
        p = prompt.lower()
        length = len(prompt)

        def has(*words: str) -> bool:
            return any(re.search(rf"\b{re.escape(w)}\b", p) for w in words)

        if has("def ", "function", "code", "python", "javascript", "bug", "compile",
               "refactor", "stack trace", "error", "regex") or "```" in prompt:
            task = "code"
        elif has("summarise", "summarize", "summary", "tl;dr", "condense", "key points"):
            task = "summarization"
        elif has("translate", "translation") or has("in french", "in spanish", "in german"):
            task = "translation"
        elif has("extract", "parse", "list all", "fields", "json from"):
            task = "extraction"
        elif has("prove", "step by step", "reason", "calculate", "solve", "why",
                 "logic", "math"):
            task = "reasoning"
        elif has("write a story", "poem", "marketing", "creative", "imagine", "tagline"):
            task = "creative"
        elif has("what", "who", "when", "where", "which", "how many") and length < 280:
            task = "qa"
        else:
            task = "chat"

        if length > 1200 or has("complex", "detailed", "comprehensive", "in depth"):
            complexity = "high"
        elif length < 200 and task in ("qa", "chat"):
            complexity = "low"
        else:
            complexity = "medium"

        latency_sensitive = length < 400 and task in ("qa", "chat", "code")

        return {
            "task_type": task,
            "complexity": complexity,
            "latency_sensitive": latency_sensitive,
        }

    def status(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "backend": self.backend,
            "load_attempted": self._load_attempted,
            "load_error": self._load_error,
        }


# -- module-level helpers --------------------------------------------------
def _extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a possibly noisy generation."""
    text = text.strip()
    # strip code fences if present
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in classifier output: {text!r}")
    return json.loads(match.group(0))


def _coerce(parsed: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    """Validate/normalise LLM output into the closed schema, using fallback for
    anything missing or out of range."""
    task = str(parsed.get("task_type", "")).lower().strip()
    if task not in TASK_TYPES:
        task = fallback["task_type"]

    complexity = str(parsed.get("complexity", "")).lower().strip()
    if complexity not in COMPLEXITIES:
        complexity = fallback["complexity"]

    raw_latency = parsed.get("latency_sensitive", fallback["latency_sensitive"])
    if isinstance(raw_latency, str):
        latency = raw_latency.strip().lower() in ("true", "yes", "1")
    else:
        latency = bool(raw_latency)

    return {
        "task_type": task,
        "complexity": complexity,
        "latency_sensitive": latency,
    }


if __name__ == "__main__":  # quick manual check
    clf = PromptClassifier()
    for sample in [
        "What is the capital of France?",
        "Write a Python function to reverse a linked list.",
        "Summarise this 5-page report into three bullet points.",
    ]:
        print(sample, "->", json.dumps(clf.classify(sample)))
