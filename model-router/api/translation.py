"""Step 6 — OpenClaw-style translation layer.

The whole point of the shim: existing tools that speak Anthropic *or* OpenAI just
work. Both endpoints normalise their request into one `InternalRequest`, run the
identical classifier -> router -> inference pipeline, then format the single
`InternalResult` back into the caller's dialect.

Keep all format-specific knowledge in this file; the server and core pipeline
never see Anthropic/OpenAI shapes.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------
# Internal, dialect-neutral shapes
# --------------------------------------------------------------------------


@dataclass
class InternalRequest:
    messages: list[dict[str, str]]  # normalised [{role, content(str)}]
    max_tokens: int = 512
    temperature: float = 0.7
    requested_model: str | None = None  # what the caller asked for (advisory only)

    def routing_prompt(self) -> str:
        """The text the classifier reads: the most recent user turn, falling
        back to the whole conversation if there's no explicit user message."""
        for msg in reversed(self.messages):
            if msg.get("role") == "user" and msg.get("content"):
                return msg["content"]
        return "\n".join(m.get("content", "") for m in self.messages)


@dataclass
class InternalResult:
    text: str
    chosen_model: str
    backend: str
    usage: dict[str, int]
    # Observability passthrough: classifier output + router reasoning.
    arbiter: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Content flattening helpers
# --------------------------------------------------------------------------


def _flatten_content(content: Any) -> str:
    """Anthropic (and newer OpenAI) allow content to be a list of typed blocks.
    Collapse to plain text for the routing pipeline."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                # {"type": "text", "text": "..."} for both vendors
                parts.append(block.get("text") or block.get("content") or "")
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p)
    return str(content)


# --------------------------------------------------------------------------
# Anthropic  <->  internal   (/v1/messages)
# --------------------------------------------------------------------------


def anthropic_to_internal(body: dict[str, Any]) -> InternalRequest:
    messages: list[dict[str, str]] = []

    system = body.get("system")
    if system:
        messages.append({"role": "system", "content": _flatten_content(system)})

    for msg in body.get("messages", []):
        messages.append(
            {
                "role": msg.get("role", "user"),
                "content": _flatten_content(msg.get("content")),
            }
        )

    return InternalRequest(
        messages=messages,
        max_tokens=int(body.get("max_tokens", 512)),
        temperature=float(body.get("temperature", 0.7)),
        requested_model=body.get("model"),
    )


def internal_to_anthropic(result: InternalResult) -> dict[str, Any]:
    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": result.chosen_model,
        "content": [{"type": "text", "text": result.text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": result.usage.get("prompt_tokens", 0),
            "output_tokens": result.usage.get("completion_tokens", 0),
        },
        # Vendor extension — clients that don't know it simply ignore it.
        "x_arbiter": {"backend": result.backend, **result.arbiter},
    }


# --------------------------------------------------------------------------
# OpenAI  <->  internal   (/v1/chat/completions)
# --------------------------------------------------------------------------


def openai_to_internal(body: dict[str, Any]) -> InternalRequest:
    messages = [
        {
            "role": msg.get("role", "user"),
            "content": _flatten_content(msg.get("content")),
        }
        for msg in body.get("messages", [])
    ]
    # OpenAI uses max_completion_tokens in newer schemas; accept both.
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 512
    return InternalRequest(
        messages=messages,
        max_tokens=int(max_tokens),
        temperature=float(body.get("temperature", 0.7)),
        requested_model=body.get("model"),
    )


def internal_to_openai(result: InternalResult) -> dict[str, Any]:
    usage = result.usage
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result.chosen_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
        "x_arbiter": {"backend": result.backend, **result.arbiter},
    }
