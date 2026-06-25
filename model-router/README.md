# Dispatch — `model-router`

An intelligent model routing layer that sits in front of any AI inference stack.
Rather than hardcoding which model handles which task, Arbiter **dynamically
discovers, evaluates, and selects** the best available model for each incoming
request based on task type, hardware constraints, and resource availability.

## Core idea

A tiny classifier model (**SmolLM2-135M**, CPU-only) reads each incoming prompt
and outputs structured metadata — task type, complexity, latency sensitivity. A
router acts on that signal, queries the Hugging Face Hub for candidate models,
filters by available VRAM and RAM, scores candidates, and selects the best fit.
An inference runner executes against the chosen model with a three-tier backend
chain: **local OpenAI-compatible server first** (Ollama / llama-server), then
**in-process `transformers` (CPU)**, then the **Hugging Face Inference API**. The
transformers tier means Arbiter produces real completions with *no external
service* — it loads small instruct models locally, RAM-guarded so it never tries
to pull a model that won't fit.

## Architecture

Built as an **OpenClaw-style FastAPI shim**. It exposes *both*:

- an **Anthropic**-compatible `POST /v1/messages`
- an **OpenAI**-compatible `POST /v1/chat/completions`

…so existing tools, MCP servers, and integrations work without modification. The
translation layer (`api/translation.py`) handles format differences; the core
pipeline is identical regardless of which endpoint is hit.

```
request ─▶ translate ─▶ classify ─▶ snapshot HW ─▶ route ─▶ discover ─▶ infer ─▶ translate ─▶ response
           (api/)      (SmolLM2)    (psutil/nvml)  (router) (HF Hub)   (LiteLLM)
```

The discovery and inference layers follow the Hugging Face *skills* patterns
([huggingface/skills](https://github.com/huggingface/skills)):
`huggingface-best` (budget math + ranking) and `huggingface-local-models`
(local OpenAI-compatible serving, GGUF/Q4).

## Layout

| Path | Step | Role |
|------|------|------|
| `core/hardware.py` | 2 | `HardwareMonitor` — free RAM + per-GPU VRAM (no-GPU safe) |
| `core/classifier.py` | 2b | `PromptClassifier` — SmolLM2-135M, CPU-only, JSON out, heuristic fallback |
| `skills/discovery.py` | 3 | `ModelDiscovery` — HF Hub query, VRAM budget, ranked candidates |
| `core/router.py` | 4 | `ModelRouter` — scores candidates from classifier output only |
| `skills/inference.py` | 5 | `InferenceRunner` — local → transformers → HF API chain |
| `skills/transformers_backend.py` | 5 | `TransformersRunner` — in-process CPU generation, RAM-guarded |
| `tests/test_arbiter.py` | — | unit tests for the pure logic (no network/weights) |
| `api/translation.py` | 6 | OpenClaw translation layer (Anthropic ⇄ internal ⇄ OpenAI) |
| `api/server.py` | 6 | FastAPI app + shared `Arbiter` pipeline |
| `main.py` | 7 | `/health`, `/v1/models`, server launch |
| `test_client.py` | 8 | Exercises both endpoints across 3 tasks |

## Install

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -e .                 # core deps
pip install -e ".[classifier]"   # + torch/accelerate for the SmolLM2 classifier
```

## Run

```bash
python main.py
# Anthropic : POST http://127.0.0.1:8000/v1/messages
# OpenAI    : POST http://127.0.0.1:8000/v1/chat/completions
# Meta      : GET  /health · GET /v1/models
```

Point any Anthropic or OpenAI client at the base URL and it just works.

## Test

```bash
python test_client.py
```

Runs in-process (FastAPI `TestClient`), so it works before anything else is
installed — it prints the classifier output, selected model, and router reasoning
for each task on both endpoints.

## Configuration (env vars)

| Var | Default | Purpose |
|-----|---------|---------|
| `ARBITER_CLASSIFIER_MODEL` | `HuggingFaceTB/SmolLM2-135M-Instruct` | classifier weights |
| `ARBITER_CLASSIFIER_HEURISTIC` | `0` | `1` forces the heuristic, never loads the LLM |
| `ARBITER_LOCAL_BASE` | `http://localhost:11434/v1` | local OpenAI-compatible server (Ollama / llama-server) |
| `ARBITER_LOCAL_PREFIX` | `ollama/` | LiteLLM provider prefix for local calls |
| `HF_TOKEN` | _(unset)_ | Hub auth + HF Inference API fallback |
| `ARBITER_HOST` / `ARBITER_PORT` | `127.0.0.1` / `8000` | bind address |

## Current environment notes

- **SmolLM2-135M is not installed yet** — the classifier runs its deterministic
  heuristic until you `pip install -e ".[classifier]"`; behaviour swaps to the LLM
  transparently once present.
- **No local server / HF token** — inference reports a structured "no backend"
  message but still returns the full routing decision in `x_arbiter`.

## Positioning

Open-source core, deployable locally or on Azure. The same API surface scales from
a single developer machine to multi-GPU cloud infrastructure — only the hardware
snapshot and discovered candidates change.
