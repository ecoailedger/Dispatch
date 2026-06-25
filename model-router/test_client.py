"""Step 8 — Test client.

Sends identical prompts to BOTH the Anthropic (`/v1/messages`) and OpenAI
(`/v1/chat/completions`) endpoints for three task types (Q&A, code gen,
summarisation) and prints, for each, the selected model, the classifier output,
and the router's reasoning.

Runs in-process via FastAPI's TestClient, so it works with no server running and
no model installed (the classifier uses its heuristic fallback, and inference will
report "no backend" unless a local Ollama/llama-server or HF_TOKEN is present —
the routing decision is shown either way).
"""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

# Import main so /health and /v1/models are registered on the app too.
import main  # noqa: F401
from api.server import app

client = TestClient(app)

PROMPTS = {
    "Q&A": "What is the capital of Australia, and what is its population?",
    "Code gen": "Write a Python function that returns the nth Fibonacci number iteratively.",
    "Summarisation": (
        "Summarise the following into three bullet points: The mitochondrion is a "
        "double-membrane-bound organelle found in most eukaryotic cells. It generates "
        "most of the cell's supply of ATP, used as a source of chemical energy. "
        "Mitochondria have their own genome and are thought to originate from "
        "free-living bacteria via endosymbiosis."
    ),
}


def _extract(payload: dict, endpoint: str) -> dict:
    """Pull the interesting bits out of either response shape."""
    arb = payload.get("x_arbiter", {})
    routing = arb.get("routing", {})
    if endpoint == "anthropic":
        blocks = payload.get("content", [])
        text = blocks[0].get("text", "") if blocks else ""
    else:
        choices = payload.get("choices", [])
        text = choices[0]["message"]["content"] if choices else ""
    return {
        "classifier": arb.get("classifier", {}),
        "preferred": arb.get("preferred_model") or routing.get("model_id", "?"),
        "executed": payload.get("model", "?"),
        "backend": arb.get("backend", "?"),
        "reasoning": routing.get("reasoning", ""),
        "text": text,
    }


def call_anthropic(prompt: str) -> dict:
    return client.post(
        "/v1/messages",
        json={
            "model": "arbiter-auto",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt}],
        },
    ).json()


def call_openai(prompt: str) -> dict:
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "arbiter-auto",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt}],
        },
    ).json()


def _row(label: str, payload: dict, endpoint: str) -> None:
    d = _extract(payload, endpoint)
    classifier = d["classifier"]
    meta = classifier.get("_meta", {})
    print(f"  [{label}]")
    print(f"    classifier : {json.dumps({k: v for k, v in classifier.items() if k != '_meta'})}")
    print(f"    clf backend: {meta.get('backend')} ({meta.get('latency_ms')} ms)")
    print(f"    preferred  : {d['preferred']}")
    print(f"    executed   : {d['executed']}  (backend: {d['backend']})")
    print(f"    reasoning  : {d['reasoning']}")
    text = d["text"]
    snippet = (text[:200] + "…") if len(text) > 200 else text
    print(f"    completion : {snippet!r}")


def main_run() -> None:
    print("=" * 78)
    print("Health check")
    print("=" * 78)
    health = client.get("/health").json()
    hw = health["hardware"]
    print(
        f"  GPUs: {hw['gpu_count']}  max_free_vram: {hw['max_free_vram_gb']} GB  "
        f"free_ram: {hw['ram']['free_gb']} GB"
    )
    print(f"  classifier backend: {health['classifier']['backend']}")
    print(f"  hf_token_present  : {health['hf_token_present']}")

    for task, prompt in PROMPTS.items():
        print()
        print("=" * 78)
        print(f"TASK: {task}")
        print(f'PROMPT: "{prompt[:90]}{"…" if len(prompt) > 90 else ""}"')
        print("=" * 78)

        print("Anthropic  /v1/messages")
        _row("anthropic", call_anthropic(prompt), "anthropic")
        print("OpenAI     /v1/chat/completions")
        _row("openai", call_openai(prompt), "openai")

    print()
    print("=" * 78)
    print("Both endpoints share one classifier -> router -> inference pipeline.")
    print("=" * 78)


if __name__ == "__main__":
    main_run()
