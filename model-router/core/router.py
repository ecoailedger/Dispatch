"""Step 4 — Router.

ModelRouter takes the classifier's JSON output and the current hardware snapshot,
asks ModelDiscovery for candidates that fit the VRAM budget, scores them, and
returns an ordered routing plan (best first) plus a human-readable reasoning string.

The router NEVER does its own task inference — it acts purely on the classifier's
decision. Its only judgement is the resource-vs-quality trade-off.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from skills.discovery import ModelCandidate, ModelDiscovery

from . import config

# A tiny, dependable default per task used when discovery returns nothing
# (offline, rate-limited, or no candidate fits). These are small, widely
# available instruct/code models that a local server can pull.
_SAFE_DEFAULTS = {
    "code": "qwen2.5-coder:1.5b",
    "summarization": "llama3.2:1b",
    "translation": "llama3.2:1b",
    "qa": "llama3.2:1b",
    "chat": "llama3.2:1b",
    "reasoning": "qwen2.5:3b",
    "extraction": "llama3.2:1b",
    "creative": "llama3.2:3b",
}

# How big a model the complexity tier ideally wants (billions of params).
_COMPLEXITY_TARGET_B = {"low": 1.5, "medium": 4.0, "high": 14.0}


@dataclass
class RoutingPlan:
    model_id: str
    reasoning: str
    candidates: list[str]
    classifier: dict[str, Any]
    budget_gb: float
    is_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "reasoning": self.reasoning,
            "candidates": self.candidates,
            "classifier": self.classifier,
            "budget_gb": self.budget_gb,
            "is_fallback": self.is_fallback,
        }


class ModelRouter:
    def __init__(self, discovery: ModelDiscovery | None = None) -> None:
        self.discovery = discovery or ModelDiscovery()

    def route(
        self, classification: dict[str, Any], hardware: dict[str, Any]
    ) -> RoutingPlan:
        task = classification["task_type"]
        complexity = classification["complexity"]
        latency_sensitive = classification["latency_sensitive"]

        budget_gb = self._budget(hardware)
        candidates = self.discovery.discover(task, max_vram_gb=budget_gb)

        if not candidates:
            default = _SAFE_DEFAULTS.get(task, _SAFE_DEFAULTS["chat"])
            reasoning = (
                f"task={task}/{complexity}: no Hub candidate fit the "
                f"{budget_gb:.1f}GB budget (or discovery was unavailable); "
                f"falling back to safe default '{default}'."
            )
            return RoutingPlan(
                model_id=default,
                reasoning=reasoning,
                candidates=self._with_fallbacks([default], task),
                classifier=classification,
                budget_gb=budget_gb,
                is_fallback=True,
            )

        scored = sorted(
            candidates,
            key=lambda c: self._score(c, complexity, latency_sensitive, budget_gb),
            reverse=True,
        )
        best = scored[0]
        reasoning = self._explain(best, classification, budget_gb)
        return RoutingPlan(
            model_id=best.model_id,
            reasoning=reasoning,
            candidates=self._with_fallbacks([c.model_id for c in scored], task),
            classifier=classification,
            budget_gb=budget_gb,
            is_fallback=False,
        )

    def _with_fallbacks(self, preferred: list[str], task: str) -> list[str]:
        """Append CPU-runnable last-resort models so the in-process transformers
        backend can always produce a real completion, even when every preferred
        (Hub) pick is too big to run locally."""
        ordered = list(preferred)
        task_fb = config.CPU_FALLBACK_BY_TASK.get(task)
        if task_fb:
            ordered.append(task_fb)
        ordered.extend(config.CPU_FALLBACK_MODELS)
        # de-dup, preserving order
        seen: set[str] = set()
        out: list[str] = []
        for m in ordered:
            if m not in seen:
                seen.add(m)
                out.append(m)
        return out

    # -- scoring -----------------------------------------------------------
    def _budget(self, hardware: dict[str, Any]) -> float:
        """Usable single-GPU VRAM budget. If there's no GPU, fall back to a
        slice of free system RAM (CPU inference of small models)."""
        if hardware.get("has_gpu"):
            return max(0.0, hardware.get("max_free_vram_gb", 0.0) - config.VRAM_HEADROOM_GB)
        free_ram = hardware.get("ram", {}).get("free_gb", 0.0)
        # Don't pretend a CPU box can hold a huge model; cap the effective budget.
        return max(0.0, min(free_ram - config.RAM_HEADROOM_GB, 12.0))

    def _score(
        self,
        c: ModelCandidate,
        complexity: str,
        latency_sensitive: bool,
        budget_gb: float,
    ) -> float:
        """Higher is better. Balances quality (size/popularity) against the
        resource cost and the classifier's complexity + latency signals."""
        target = _COMPLEXITY_TARGET_B.get(complexity, 4.0)
        params = c.params_b or target  # unknown size: assume it matches the target

        # 1. Size fit: closeness to the complexity target, on a 0..1 curve.
        ratio = params / target
        if ratio <= 1.0:
            size_fit = ratio  # smaller than ideal -> less capable
        else:
            size_fit = max(0.0, 1.0 - (ratio - 1.0) * 0.5)  # bigger -> diminishing
        size_score = size_fit * 50.0

        # 2. Popularity as a proxy for quality/reliability (log-ish, capped).
        import math

        pop_score = min(math.log10(c.downloads + 10), 7.0) * 4.0  # 0..28

        # 3. Latency preference: when latency-sensitive, reward smaller models.
        if latency_sensitive:
            latency_score = max(0.0, 15.0 - params * 1.5)
        else:
            latency_score = 0.0

        # 4. Penalties for friction.
        penalty = 0.0
        if c.requires_quant:
            penalty += 6.0  # needs GGUF/quant to fit — extra setup, some quality loss
        if c.gated:
            penalty += 10.0  # gated repos need accepted licence + token
        headroom = budget_gb - (c.est_vram_q4_gb or 0.0)
        if headroom < 0:
            penalty += 20.0

        return size_score + pop_score + latency_score - penalty

    def _explain(
        self, best: ModelCandidate, classification: dict[str, Any], budget_gb: float
    ) -> str:
        bits = [
            f"task={classification['task_type']}",
            f"complexity={classification['complexity']}",
            f"latency_sensitive={classification['latency_sensitive']}",
        ]
        size = f"{best.params_b}B" if best.params_b else "size unknown"
        foot = (
            f"~{best.est_vram_q4_gb}GB Q4" if best.est_vram_q4_gb else "footprint unknown"
        )
        quant = " (quantization required)" if best.requires_quant else ""
        return (
            f"[{', '.join(bits)}] -> '{best.model_id}' ({size}, {foot}{quant}); "
            f"chosen as best quality/cost fit within a {budget_gb:.1f}GB budget "
            f"from {best.downloads:,} downloads."
        )

    def close(self) -> None:
        self.discovery.close()
