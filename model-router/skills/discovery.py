"""Step 3 — Model discovery (Hugging Face Hub).

ModelDiscovery queries the public Hub API for candidate models given a *task_type*
and a *max_vram_gb* constraint that both come from upstream (classifier + hardware
snapshot). It follows the `huggingface-best` skill pattern:

    1. Map the task to a Hub pipeline tag + search terms.
    2. Convert the VRAM budget into a parameter budget
         fp16 : params_B <= vram_gb / 2     (~2.0 GB per 1B params)
         Q4   : params_B <= vram_gb * 2      (~0.5 GB per 1B params)
    3. Query the Hub, estimate each model's footprint, filter by budget,
       flag whether quantization is required, and rank.

No weights are downloaded here — this is pure metadata.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from core import config

# task_type (from the classifier) -> (pipeline_tag, extra search terms)
_TASK_MAP: dict[str, tuple[str, str]] = {
    "qa": ("text-generation", "instruct"),
    "chat": ("text-generation", "chat instruct"),
    "reasoning": ("text-generation", "reasoning instruct"),
    "code": ("text-generation", "code"),
    "extraction": ("text-generation", "instruct"),
    "creative": ("text-generation", "instruct"),
    "summarization": ("summarization", ""),
    "translation": ("translation", ""),
}

# GB of VRAM per 1B parameters, by precision (matches huggingface-best math).
_GB_PER_B = {"fp16": 2.0, "q4": 0.5}

_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([bm])\b", re.IGNORECASE)


@dataclass
class ModelCandidate:
    model_id: str
    pipeline_tag: str | None
    params_b: float | None  # billions of parameters (estimated)
    est_vram_fp16_gb: float | None
    est_vram_q4_gb: float | None
    requires_quant: bool
    fits: bool
    downloads: int
    likes: int
    tags: list[str] = field(default_factory=list)
    gated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "pipeline_tag": self.pipeline_tag,
            "params_b": self.params_b,
            "est_vram_fp16_gb": self.est_vram_fp16_gb,
            "est_vram_q4_gb": self.est_vram_q4_gb,
            "requires_quant": self.requires_quant,
            "fits": self.fits,
            "downloads": self.downloads,
            "likes": self.likes,
            "tags": self.tags,
            "gated": self.gated,
        }


class ModelDiscovery:
    def __init__(self, client: httpx.Client | None = None) -> None:
        headers = {"User-Agent": "arbiter-model-router/0.1"}
        if config.HF_TOKEN:
            headers["Authorization"] = f"Bearer {config.HF_TOKEN}"
        self._client = client or httpx.Client(
            base_url=config.HF_HUB_API, headers=headers, timeout=15.0
        )

    # -- public API --------------------------------------------------------
    def discover(
        self,
        task_type: str,
        max_vram_gb: float,
        limit: int | None = None,
        gguf_only: bool = False,
        prefer_english: bool = True,
    ) -> list[ModelCandidate]:
        """Return candidates for `task_type` that can plausibly run within
        `max_vram_gb` (after Q4 quantization is allowed)."""
        limit = limit or config.DISCOVERY_LIMIT
        pipeline_tag, terms = _TASK_MAP.get(task_type, _TASK_MAP["chat"])

        params: dict[str, Any] = {
            "pipeline_tag": pipeline_tag,
            "sort": "downloads",
            "direction": -1,
            "limit": max(limit * 4, 40),  # over-fetch, we filter down
            "full": "true",
        }
        if terms:
            params["search"] = terms
        if gguf_only:
            # huggingface-local-models discovers GGUF repos for llama.cpp/Ollama.
            params["library"] = "gguf"

        rows = self._get_models(params)
        candidates = [self._to_candidate(r, max_vram_gb) for r in rows]
        candidates = [c for c in candidates if c is not None]  # type: ignore

        # Keep those that fit (or whose size is unknown — let the router decide),
        # then rank by a popularity score. Final task/latency scoring is the
        # router's job; discovery only does the resource gate + popularity rank.
        fitting = [c for c in candidates if c.fits]
        if prefer_english:
            english = [c for c in fitting if _english_ok(c.tags)]
            # Only apply the filter if it leaves us something to work with.
            if english:
                fitting = english
        ranked = sorted(
            fitting,
            key=lambda c: (c.downloads, c.likes),
            reverse=True,
        )
        return ranked[:limit]

    # -- internals ---------------------------------------------------------
    def _get_models(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            resp = self._client.get("/models", params=params)
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []
        except Exception:
            # Network/offline/rate-limit: discovery returns nothing and the
            # router falls back to a safe default model.
            return []

    def _to_candidate(
        self, row: dict[str, Any], max_vram_gb: float
    ) -> ModelCandidate | None:
        model_id = row.get("id") or row.get("modelId")
        if not model_id:
            return None

        params_b = _estimate_params_b(row)
        fp16 = round(params_b * _GB_PER_B["fp16"], 2) if params_b else None
        q4 = round(params_b * _GB_PER_B["q4"], 2) if params_b else None

        if params_b is None:
            # Unknown size: don't hard-exclude, but mark it as needing quant and
            # only "fits" if we have no constraint at all.
            requires_quant = True
            fits = max_vram_gb <= 0  # treat <=0 as "no GPU budget known -> allow"
        else:
            fits_fp16 = fp16 is not None and fp16 <= max_vram_gb
            fits_q4 = q4 is not None and q4 <= max_vram_gb
            fits = fits_fp16 or fits_q4
            requires_quant = (not fits_fp16) and fits_q4

        return ModelCandidate(
            model_id=model_id,
            pipeline_tag=row.get("pipeline_tag"),
            params_b=params_b,
            est_vram_fp16_gb=fp16,
            est_vram_q4_gb=q4,
            requires_quant=requires_quant,
            fits=fits,
            downloads=int(row.get("downloads") or 0),
            likes=int(row.get("likes") or 0),
            tags=list(row.get("tags") or []),
            gated=bool(row.get("gated")),
        )

    def close(self) -> None:
        self._client.close()


# Common non-English language tags seen on the Hub.
_NON_EN_LANGS = {
    "zh", "fr", "de", "es", "ru", "ja", "ko", "ar", "pt", "it", "hi", "vi",
    "th", "tr", "nl", "pl", "id", "fa", "uk", "ro", "cs", "sv", "he", "el",
}


def _english_ok(tags: list[str]) -> bool:
    """English-suitable if it declares no language, declares English, or is
    multilingual. Reject models that *only* declare non-English languages."""
    tagset = set(tags)
    if "en" in tagset or "multilingual" in tagset:
        return True
    return not (tagset & _NON_EN_LANGS)


def params_b_from_id(model_id: str) -> float | None:
    """Parse a parameter count (billions) out of a model id.

    e.g. ``Qwen2.5-7B-Instruct`` -> 7.0, ``SmolLM2-135M`` -> 0.135.
    Returns None when no size token is present."""
    name = str(model_id).split("/")[-1]
    best: float | None = None
    for value, unit in _SIZE_RE.findall(name):
        num = float(value)
        billions = num if unit.lower() == "b" else num / 1000.0
        # take the largest plausible match (handles "8x7B" loosely -> 7)
        if best is None or billions > best:
            best = billions
    return best


def _estimate_params_b(row: dict[str, Any]) -> float | None:
    """Best-effort parameter count in billions.

    Prefer the authoritative safetensors total; fall back to parsing the model id."""
    st = row.get("safetensors")
    if isinstance(st, dict):
        total = st.get("total")
        if isinstance(total, (int, float)) and total > 0:
            return round(total / 1e9, 3)
    return params_b_from_id(row.get("id") or row.get("modelId") or "")


if __name__ == "__main__":  # quick manual check
    import json

    disc = ModelDiscovery()
    for c in disc.discover("code", max_vram_gb=8.0, limit=5):
        print(json.dumps(c.to_dict()))
    disc.close()
