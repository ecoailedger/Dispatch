"""Step 7 — Wire it up.

Reuses the app + Arbiter engine from api.server, adds `/health` (hardware snapshot
+ classifier status) and `/v1/models` (currently discoverable models), and starts
uvicorn.
"""
from __future__ import annotations

from typing import Any

from core import config
from api.server import app

_engine = app.state.arbiter


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness + a live view of the resources routing decisions are made on."""
    return {
        "status": "ok",
        "hardware": _engine.hardware.snapshot(),
        "classifier": _engine.classifier.status(),
        "local_inference_base": config.LOCAL_OPENAI_BASE,
        "hf_token_present": bool(config.HF_TOKEN),
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    """OpenAI-style model list. Because Arbiter discovers models per-request, this
    returns a snapshot of what discovery finds for a few representative tasks under
    the current hardware budget — i.e. what could be routed to right now."""
    hardware = _engine.hardware.snapshot()
    budget = _engine.router._budget(hardware)

    seen: dict[str, dict[str, Any]] = {}
    for task in ("chat", "code", "summarization"):
        for cand in _engine.router.discovery.discover(task, max_vram_gb=budget, limit=5):
            entry = seen.setdefault(
                cand.model_id,
                {
                    "id": cand.model_id,
                    "object": "model",
                    "owned_by": cand.model_id.split("/")[0] if "/" in cand.model_id else "local",
                    "arbiter": {
                        "params_b": cand.params_b,
                        "est_vram_q4_gb": cand.est_vram_q4_gb,
                        "requires_quant": cand.requires_quant,
                        "tasks": [],
                    },
                },
            )
            entry["arbiter"]["tasks"].append(task)

    return {
        "object": "list",
        "data": list(seen.values()),
        "budget_gb": budget,
    }


def run() -> None:
    import uvicorn

    print(
        f"Arbiter (model-router) starting on http://{config.HOST}:{config.PORT}\n"
        f"  Anthropic : POST /v1/messages\n"
        f"  OpenAI    : POST /v1/chat/completions\n"
        f"  Meta      : GET  /health  ·  GET /v1/models\n"
        f"  Classifier: {config.CLASSIFIER_MODEL} "
        f"(heuristic fallback until installed)\n"
        f"  Local LLM : {config.LOCAL_OPENAI_BASE} "
        f"(falls back to HF Inference API)"
    )
    uvicorn.run(app, host=config.HOST, port=config.PORT)


if __name__ == "__main__":
    run()
