"""In-process Transformers inference backend (CPU-first).

This is what lets Arbiter produce *real* completions with no external service —
no Ollama, no llama-server, no HF Inference API token. It loads small instruct
models locally via `transformers`, caches them, and generates.

It is RAM-guarded: a model is only loaded if its estimated fp32 footprint fits in
free system RAM (with headroom). Oversized candidates are skipped *before* any
download, so a 2GB box never tries to pull a 7B model. The router pairs its Hub
picks with small CPU-runnable fallbacks so something here always loads.
"""
from __future__ import annotations

import threading
from typing import Any

import psutil

from core import config
from skills.discovery import params_b_from_id

_BYTES_PER_GB = 1024 ** 3


class TransformersUnavailable(RuntimeError):
    """transformers/torch not installed."""


class ModelTooLarge(RuntimeError):
    """Model won't fit in available RAM — skip to the next candidate."""


class TransformersRunner:
    def __init__(self) -> None:
        self._models: dict[str, Any] = {}
        self._tokenizers: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._available: bool | None = None

    # -- capability checks -------------------------------------------------
    def available(self) -> bool:
        if self._available is None:
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401

                self._available = True
            except Exception:
                self._available = False
        return self._available

    @staticmethod
    def est_ram_gb(model_id: str) -> float | None:
        """fp32 weights (4 bytes/param) plus ~30% runtime overhead."""
        params_b = params_b_from_id(model_id)
        if params_b is None:
            return None
        return round(params_b * 1e9 * 4 * 1.3 / _BYTES_PER_GB, 2)

    def can_run(self, model_id: str) -> bool:
        """True if the model is already loaded, or its estimated footprint fits
        in free RAM right now. Unknown-size models are rejected (too risky)."""
        if not self.available():
            return False
        if model_id in self._models:
            return True
        est = self.est_ram_gb(model_id)
        if est is None:
            return False
        free_gb = psutil.virtual_memory().available / _BYTES_PER_GB
        return est <= (free_gb - config.RAM_HEADROOM_GB)

    # -- generation --------------------------------------------------------
    def generate(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> tuple[str, dict[str, int]]:
        if not self.available():
            raise TransformersUnavailable("transformers/torch not installed")
        if not self.can_run(model_id):
            raise ModelTooLarge(
                f"{model_id} (~{self.est_ram_gb(model_id)}GB fp32) does not fit free RAM"
            )

        model, tokenizer = self._load(model_id)

        import torch

        # Build the prompt via the model's chat template when it has one.
        # return_dict=True yields a BatchEncoding (input_ids + attention_mask),
        # which is the transformers 5.x default shape and avoids mask warnings.
        if getattr(tokenizer, "chat_template", None):
            enc = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            text += "\nassistant:"
            enc = tokenizer(text, return_tensors="pt")

        prompt_tokens = int(enc["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)

        with torch.no_grad():
            output = model.generate(**enc, **gen_kwargs)

        new_tokens = output[0][prompt_tokens:]
        completion_tokens = int(new_tokens.shape[-1])
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        return text, usage

    # -- loading -----------------------------------------------------------
    def _load(self, model_id: str):
        if model_id in self._models:
            return self._models[model_id], self._tokenizers[model_id]
        with self._lock:
            if model_id in self._models:  # double-checked under lock
                return self._models[model_id], self._tokenizers[model_id]

            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.float32
            )
            model.eval()
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token

            self._models[model_id] = model
            self._tokenizers[model_id] = tokenizer
            return model, tokenizer

    def loaded_models(self) -> list[str]:
        return list(self._models)
