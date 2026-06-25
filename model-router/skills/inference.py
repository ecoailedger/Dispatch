"""Step 5 — Inference skill.

InferenceRunner executes a chat completion against a chosen model, trying backends
in priority order:

    1. local   — an OpenAI-compatible server (Ollama :11434 / llama-server :8080),
                 per the huggingface-local-models skill, via LiteLLM.
    2. transformers — in-process CPU generation (RAM-guarded). This is what makes
                 Arbiter produce real completions with no external service.
    3. huggingface  — the Hugging Face Inference API (needs a token).

If every backend fails for a model, it raises so the router can try the next
candidate in the plan. ``run_with_fallback`` walks a candidate list end-to-end.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import litellm

from core import config
from skills.transformers_backend import TransformersRunner

# litellm is chatty by default; keep it quiet inside a server process.
litellm.drop_params = True
litellm.suppress_debug_info = True


@dataclass
class InferenceResult:
    model_id: str
    backend: str  # "local" | "huggingface"
    text: str
    usage: dict[str, int]
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "backend": self.backend,
            "text": self.text,
            "usage": self.usage,
            "attempts": self.attempts,
        }


class InferenceError(RuntimeError):
    def __init__(self, model_id: str, attempts: list[dict[str, Any]]):
        self.model_id = model_id
        self.attempts = attempts
        super().__init__(f"all backends failed for '{model_id}': {attempts}")


class InferenceRunner:
    def __init__(self) -> None:
        self.local_base = config.LOCAL_OPENAI_BASE
        self.local_prefix = config.LOCAL_PROVIDER_PREFIX
        self.transformers = TransformersRunner()

    def _local_reachable(self, timeout: float = 0.25) -> bool:
        """Fast TCP probe of the local server's host:port."""
        from urllib.parse import urlparse
        import socket

        parsed = urlparse(self.local_base)
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    # -- single model ------------------------------------------------------
    def run(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> InferenceResult:
        """Try backends in priority order for a single model id:
        local OpenAI-compatible server -> in-process transformers -> HF API."""
        attempts: list[dict[str, Any]] = []

        # 1. Local OpenAI-compatible server (Ollama / llama-server) via LiteLLM.
        for backend, builder in (("local", self._local_kwargs),):
            kwargs = builder(model_id)
            if kwargs is None:
                attempts.append({"backend": backend, "ok": False, "skipped": True})
                continue
            try:
                resp = litellm.completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=config.INFERENCE_TIMEOUT,
                    num_retries=0,
                    **kwargs,
                )
                text, usage = _unpack(resp)
                attempts.append({"backend": backend, "ok": True})
                return InferenceResult(model_id, backend, text, usage, attempts)
            except Exception as exc:
                attempts.append(
                    {"backend": backend, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                )

        # 2. In-process transformers (CPU). Only attempts models that fit RAM,
        #    so big Hub picks are skipped here without a download.
        if self.transformers.available():
            if self.transformers.can_run(model_id):
                try:
                    text, usage = self.transformers.generate(
                        model_id, messages, max_tokens=max_tokens, temperature=temperature
                    )
                    attempts.append({"backend": "transformers", "ok": True})
                    return InferenceResult(model_id, "transformers", text, usage, attempts)
                except Exception as exc:
                    attempts.append(
                        {"backend": "transformers", "ok": False,
                         "error": f"{type(exc).__name__}: {exc}"}
                    )
            else:
                attempts.append(
                    {"backend": "transformers", "ok": False, "skipped": True,
                     "reason": "model too large for free RAM"}
                )
        else:
            attempts.append(
                {"backend": "transformers", "ok": False, "skipped": True,
                 "reason": "transformers/torch not installed"}
            )

        # 3. Hugging Face Inference API (needs a token).
        kwargs = self._hf_kwargs(model_id)
        if kwargs is None:
            attempts.append({"backend": "huggingface", "ok": False, "skipped": True})
        else:
            try:
                resp = litellm.completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=config.INFERENCE_TIMEOUT,
                    num_retries=0,
                    **kwargs,
                )
                text, usage = _unpack(resp)
                attempts.append({"backend": "huggingface", "ok": True})
                return InferenceResult(model_id, "huggingface", text, usage, attempts)
            except Exception as exc:
                attempts.append(
                    {"backend": "huggingface", "ok": False,
                     "error": f"{type(exc).__name__}: {exc}"}
                )

        raise InferenceError(model_id, attempts)

    # -- candidate list ----------------------------------------------------
    def run_with_fallback(
        self,
        model_ids: list[str],
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> InferenceResult:
        """Walk the router's ranked candidates until one produces a completion."""
        all_attempts: list[dict[str, Any]] = []
        for model_id in model_ids:
            try:
                result = self.run(model_id, messages, max_tokens, temperature)
                result.attempts = all_attempts + result.attempts
                return result
            except InferenceError as err:
                all_attempts.extend({"model_id": model_id, **a} for a in err.attempts)
        raise InferenceError(
            model_ids[0] if model_ids else "<none>", all_attempts
        )

    # -- backend kwargs ----------------------------------------------------
    def _local_kwargs(self, model_id: str) -> dict[str, Any] | None:
        """Route to the local OpenAI-compatible server via litellm.

        Returns None (skip) if nothing is listening on the local port — a fast
        TCP probe avoids a ~12s connection-refused stall inside the HTTP client
        on every request when no local server is running."""
        if not self._local_reachable():
            return None
        # Ollama short-names (e.g. "llama3.2:1b") use the ollama provider;
        # arbitrary OpenAI-compatible servers use the openai provider + api_base.
        if self.local_prefix.startswith("ollama"):
            # ollama provider talks to the daemon root, not the /v1 path.
            api_base = self.local_base.rstrip("/")
            if api_base.endswith("/v1"):
                api_base = api_base[:-3].rstrip("/")
            return {
                "model": f"ollama/{_short_name(model_id)}",
                "api_base": api_base,
            }
        return {
            "model": f"openai/{_short_name(model_id)}",
            "api_base": self.local_base,
            "api_key": config.LOCAL_API_KEY,
        }

    def _hf_kwargs(self, model_id: str) -> dict[str, Any] | None:
        """Route to the Hugging Face Inference API. Needs a token; if none is
        configured we skip this backend rather than fail noisily."""
        if not config.HF_TOKEN:
            return None
        return {
            "model": f"huggingface/{model_id}",
            "api_key": config.HF_TOKEN,
        }


def _short_name(model_id: str) -> str:
    """Local servers usually register models by the repo's last path segment
    (e.g. ``Qwen/Qwen2.5-Coder-7B`` -> ``Qwen2.5-Coder-7B``). Ollama tags that
    already contain ``:`` (``llama3.2:1b``) are passed through untouched."""
    if ":" in model_id and "/" not in model_id:
        return model_id
    return model_id.split("/")[-1]


def _unpack(resp: Any) -> tuple[str, dict[str, int]]:
    text = ""
    try:
        text = resp.choices[0].message.content or ""
    except Exception:
        text = str(resp)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    raw = getattr(resp, "usage", None)
    if raw is not None:
        for k in usage:
            usage[k] = int(getattr(raw, k, 0) or 0)
    return text, usage


if __name__ == "__main__":  # quick manual check (requires a local server)
    runner = InferenceRunner()
    try:
        r = runner.run("llama3.2:1b", [{"role": "user", "content": "Say hi in 3 words."}])
        print(r.backend, "->", r.text)
    except InferenceError as e:
        print("no backend available:", e)
