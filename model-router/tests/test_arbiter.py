"""Unit tests for Arbiter's pure logic — no network, no model weights.

Runnable two ways::

    python -m pytest tests/            # if pytest is installed
    python tests/test_arbiter.py       # plain-script fallback (prints PASS/FAIL)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Force the deterministic heuristic so classifier tests never touch the LLM.
os.environ["ARBITER_CLASSIFIER_HEURISTIC"] = "1"

from api.translation import (  # noqa: E402
    anthropic_to_internal,
    internal_to_anthropic,
    internal_to_openai,
    openai_to_internal,
    InternalResult,
)
from core.classifier import PromptClassifier, _coerce, _extract_json, TASK_TYPES  # noqa: E402
from core.router import ModelRouter  # noqa: E402
from skills.discovery import (  # noqa: E402
    ModelDiscovery,
    params_b_from_id,
    _english_ok,
)
from skills.transformers_backend import TransformersRunner  # noqa: E402


# -- translation -----------------------------------------------------------
def test_anthropic_to_internal_flattens_blocks():
    req = anthropic_to_internal(
        {
            "model": "x",
            "system": "be brief",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            ],
        }
    )
    assert req.messages[0] == {"role": "system", "content": "be brief"}
    assert req.messages[1]["content"] == "hello"
    assert req.max_tokens == 64
    assert req.routing_prompt() == "hello"


def test_openai_to_internal_accepts_max_completion_tokens():
    req = openai_to_internal(
        {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 99}
    )
    assert req.max_tokens == 99
    assert req.routing_prompt() == "hi"


def test_internal_to_anthropic_shape():
    result = InternalResult("hi there", "m", "transformers", {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
    out = internal_to_anthropic(result)
    assert out["type"] == "message"
    assert out["content"][0]["text"] == "hi there"
    assert out["usage"] == {"input_tokens": 3, "output_tokens": 2}
    assert out["x_arbiter"]["backend"] == "transformers"


def test_internal_to_openai_shape():
    result = InternalResult("yo", "m", "local", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
    out = internal_to_openai(result)
    assert out["object"] == "chat.completion"
    assert out["choices"][0]["message"]["content"] == "yo"
    assert out["usage"]["total_tokens"] == 2


# -- classifier ------------------------------------------------------------
def test_extract_json_strips_fences():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_coerce_falls_back_on_garbage():
    fb = {"task_type": "chat", "complexity": "low", "latency_sensitive": False}
    out = _coerce({"task_type": "nonsense", "complexity": "huge", "latency_sensitive": "yes"}, fb)
    assert out["task_type"] == "chat"  # invalid -> fallback
    assert out["complexity"] == "low"  # invalid -> fallback
    assert out["latency_sensitive"] is True  # "yes" -> True


def test_heuristic_classifies_known_shapes():
    clf = PromptClassifier()
    assert clf.classify("Write a python function to sort a list")["task_type"] == "code"
    assert clf.classify("Summarise this article into bullet points")["task_type"] == "summarization"
    assert clf.classify("Translate this to French")["task_type"] == "translation"
    for s in ("What is 2+2?", "anything"):
        assert clf.classify(s)["task_type"] in TASK_TYPES


# -- discovery -------------------------------------------------------------
def test_params_b_from_id():
    assert params_b_from_id("Qwen/Qwen2.5-7B-Instruct") == 7.0
    assert params_b_from_id("HuggingFaceTB/SmolLM2-135M-Instruct") == 0.135
    assert params_b_from_id("some/model-with-no-size") is None


def test_english_filter():
    assert _english_ok([]) is True
    assert _english_ok(["en", "text-generation"]) is True
    assert _english_ok(["multilingual"]) is True
    assert _english_ok(["zh"]) is False
    assert _english_ok(["en", "zh"]) is True  # declares en too


def test_candidate_budget_math():
    disc = ModelDiscovery()
    row = {"id": "org/Model-7B", "downloads": 100, "likes": 1, "tags": ["en"]}
    c = disc._to_candidate(row, max_vram_gb=4.0)
    assert c.params_b == 7.0
    assert c.est_vram_fp16_gb == 14.0  # 7 * 2.0
    assert c.est_vram_q4_gb == 3.5  # 7 * 0.5
    assert c.fits is True  # 3.5 Q4 <= 4.0
    assert c.requires_quant is True  # fp16 14 > 4 but Q4 fits
    c2 = disc._to_candidate(row, max_vram_gb=2.0)
    assert c2.fits is False  # neither precision fits 2GB
    disc.close()


# -- router ----------------------------------------------------------------
def test_router_appends_cpu_fallbacks():
    r = ModelRouter()
    out = r._with_fallbacks(["org/Big-7B"], task="code")
    assert out[0] == "org/Big-7B"
    assert "Qwen/Qwen2.5-Coder-0.5B-Instruct" in out  # task-specific fallback
    assert "HuggingFaceTB/SmolLM2-135M-Instruct" in out  # generic fallback
    assert len(out) == len(set(out))  # de-duped
    r.close()


def test_router_budget_no_gpu_uses_ram():
    r = ModelRouter()
    hw = {"has_gpu": False, "ram": {"free_gb": 8.0}}
    budget = r._budget(hw)
    assert 0 < budget <= 12.0
    r.close()


def test_router_scoring_prefers_complexity_match():
    r = ModelRouter()
    from skills.discovery import ModelCandidate

    small = ModelCandidate("a/small-1B", "text-generation", 1.0, 2.0, 0.5, False, True, 1000, 5, ["en"])
    big = ModelCandidate("a/big-14B", "text-generation", 14.0, 28.0, 7.0, False, True, 1000, 5, ["en"])
    # For low complexity + latency sensitive, the small model should win.
    s_small = r._score(small, "low", True, budget_gb=8.0)
    s_big = r._score(big, "low", True, budget_gb=8.0)
    assert s_small > s_big
    r.close()


# -- transformers backend (no loading) ------------------------------------
def test_transformers_ram_estimate():
    tr = TransformersRunner()
    # 135M fp32 ~ 0.7GB with overhead; 7B ~ 36GB.
    assert tr.est_ram_gb("HuggingFaceTB/SmolLM2-135M-Instruct") < 1.0
    assert tr.est_ram_gb("org/Model-7B") > 30.0
    assert tr.est_ram_gb("org/no-size") is None


# -- runner ----------------------------------------------------------------
def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
