"""Step 6 — API layer (OpenClaw-style dual-endpoint shim).

Builds the FastAPI app and the shared core pipeline. Two endpoints — Anthropic
`/v1/messages` and OpenAI `/v1/chat/completions` — translate into the same
`InternalRequest`, run the identical classifier -> router -> inference pipeline,
and translate the result back. The pipeline code below is dialect-agnostic.

`/health`, `/v1/models` and server launch are added in main.py (Step 7), which
reuses the `Arbiter` engine attached to the app.
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from core.classifier import PromptClassifier
from core.hardware import HardwareMonitor
from core.router import ModelRouter
from skills.inference import InferenceError, InferenceRunner

from .translation import (
    InternalRequest,
    InternalResult,
    anthropic_to_internal,
    internal_to_anthropic,
    internal_to_openai,
    openai_to_internal,
)


class Arbiter:
    """Holds the long-lived components and runs the shared pipeline."""

    def __init__(self) -> None:
        self.hardware = HardwareMonitor()
        self.classifier = PromptClassifier()
        self.router = ModelRouter()
        self.inference = InferenceRunner()

    def process(self, req: InternalRequest) -> InternalResult:
        # 1. classify (primary routing signal)
        classification = self.classifier.classify(req.routing_prompt())

        # 2. snapshot hardware
        hardware = self.hardware.snapshot()

        # 3. route -> ranked plan
        plan = self.router.route(classification, hardware)

        # 4. run inference, walking the candidate list on failure
        arbiter_meta: dict[str, Any] = {
            "classifier": classification,
            "routing": plan.to_dict(),
        }
        try:
            result = self.inference.run_with_fallback(
                plan.candidates,
                req.messages,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
            arbiter_meta["inference_attempts"] = result.attempts
            arbiter_meta["preferred_model"] = plan.model_id
            arbiter_meta["executed_model"] = result.model_id
            if result.model_id != plan.model_id:
                arbiter_meta["note"] = (
                    f"router preferred '{plan.model_id}' but executed "
                    f"'{result.model_id}' (best candidate runnable on this hardware)"
                )
            return InternalResult(
                text=result.text,
                chosen_model=result.model_id,
                backend=result.backend,
                usage=result.usage,
                arbiter=arbiter_meta,
            )
        except InferenceError as err:
            # No backend produced a completion. Return a transparent, structured
            # message rather than a 500 so callers still see the routing decision.
            arbiter_meta["inference_attempts"] = err.attempts
            arbiter_meta["error"] = "no_inference_backend"
            return InternalResult(
                text=(
                    "[arbiter] Routing selected '"
                    f"{plan.model_id}' for this prompt, but no inference backend "
                    "was reachable (no local Ollama/llama-server running and no "
                    "HF_TOKEN set). Routing metadata is in x_arbiter."
                ),
                chosen_model=plan.model_id,
                backend="none",
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                arbiter=arbiter_meta,
            )

    def shutdown(self) -> None:
        self.router.close()
        self.hardware.shutdown()


def create_app() -> FastAPI:
    app = FastAPI(title="Arbiter — model-router", version="0.1.0")
    engine = Arbiter()
    app.state.arbiter = engine  # main.py reuses this for /health and /v1/models

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> JSONResponse:
        body = await request.json()
        internal = anthropic_to_internal(body)
        result = engine.process(internal)
        return JSONResponse(internal_to_anthropic(result))

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request) -> JSONResponse:
        body = await request.json()
        internal = openai_to_internal(body)
        result = engine.process(internal)
        return JSONResponse(internal_to_openai(result))

    @app.on_event("shutdown")
    def _shutdown() -> None:
        engine.shutdown()

    return app


# Importable ASGI app (uvicorn api.server:app). main.py augments this instance.
app = create_app()
