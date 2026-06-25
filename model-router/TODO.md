# Arbiter / model-router — Status & TODO

Intelligent model routing layer. **OpenClaw-style FastAPI shim** exposing both an
Anthropic `/v1/messages` endpoint and an OpenAI `/v1/chat/completions` endpoint.
Pipeline: **classifier → router → discovery → inference**. Discovery + inference
follow the Hugging Face skills patterns (`huggingface-best`, `huggingface-local-models`):
https://github.com/huggingface/skills

**Honest self-assessment: ~80% there.** The whole pipeline now runs *for real*
end-to-end with no external services: a real SmolLM2 classifier, real Hub discovery,
real routing, and **real LLM completions** via an in-process transformers backend.
What's left is production polish (streaming, caching, tool-calls, auth) and the
quality of the model-ranking signal. See "What's real now" and "Remaining ~20%".

Status legend: `[ ]` not started · `[~]` in progress · `[x]` done & verified

---

## Phase 1 — Skeleton (DONE, verified)

- [x] **Step 1 — Scaffold** `pyproject.toml`, `core/ skills/ api/`, `main.py`
- [x] **Step 2 — Hardware detection** `core/hardware.py` (psutil + pynvml; no-GPU safe)
- [x] **Step 2b — Classifier** `core/classifier.py` (SmolLM2 + heuristic fallback)
- [x] **Step 3 — Discovery** `skills/discovery.py` (HF Hub, VRAM budget, ranked)
- [x] **Step 4 — Router** `core/router.py` (acts only on classifier output)
- [x] **Step 5 — Inference** `skills/inference.py` (local → transformers → HF API)
- [x] **Step 6 — API layer (OpenClaw)** `api/translation.py` + `api/server.py`
- [x] **Step 7 — Wire it up** `main.py` (`/health`, `/v1/models`, launch)
- [x] **Step 8 — Test** `test_client.py` (Q&A / code / summarise × both endpoints)

## Phase 2 — Make it real (DONE this round)

- [x] **Run the SmolLM2 classifier for real** — installed torch/transformers; the LLM
      path loads CPU-only and, with **few-shot priming**, emits valid JSON every call.
      *Caveat: ~5-8s/call and rough accuracy on a 135M model (see notes).* 
- [x] **Produce real completions** — new `skills/transformers_backend.py`: in-process
      CPU generation, RAM-guarded. Arbiter now answers with **no Ollama/llama-server/
      HF token required**.
- [x] **Local↔Hub naming bridge** — router appends CPU-runnable fallbacks; transformers
      loads by Hub id directly; response surfaces `preferred_model` vs `executed_model`.
- [x] **Language filter in discovery** — drops non-English-only models when an English
      option exists (fixes the Chinese-summariser pick, except at tiny budgets).
- [x] **Unit tests** — `tests/test_arbiter.py`, 14 tests (translation, classifier,
      discovery math, router scoring, RAM estimate). All green.

### Verified live run (heuristic classifier + real transformers inference, 2GB-RAM box)

| Task | Classifier (<4ms) | Router preferred | Executed (fits RAM) | Real completion? |
|------|-------------------|------------------|---------------------|------------------|
| Q&A | `qa / low` | Qwen2.5-1.5B-Instruct | SmolLM2-135M (transformers) | ✅ "…capital of Australia is Canberra…" |
| Code | `code / medium` | codegen-350M-mono | SmolLM2-135M (transformers) | ✅ real ```python fibonacci()``` |
| Summarise | `summarization / medium` | (budget-limited) | SmolLM2-135M (transformers) | ✅ correct 3-point summary |

Both endpoints returned identical routing + real answers. LLM classifier separately
verified emitting valid JSON (e.g. `{"task_type":"reasoning","complexity":"high",...}`).

---

## What's real now vs still rough

**Real:** dual-endpoint translation; classifier→router→discovery→inference; live Hub
discovery; hardware-aware budgeting; RAM-guarded in-process generation that produces
genuine answers with zero external services; preferred-vs-executed transparency; tests.

**Still rough (the candid bit):**
1. **Classifier latency/accuracy on CPU.** 135M LLM = ~6s and middling accuracy; the
   <100ms target is *not met* by the LLM path on CPU (heuristic is <2ms and often as
   good). The LLM path is wired and correct; it wants a GPU or a 360M/fine-tuned head.
2. **This box only fits one ~135M model.** With 2GB free RAM the LLM classifier and the
   inference model can't co-load, so the demo ran the heuristic classifier. On a normal
   machine both run together.
3. **Ranking is still popularity + heuristics, not benchmarks.** Better than before
   (language filter, complexity/latency scoring) but not the `huggingface-best`
   leaderboard signal yet — the summariser pick at tiny budgets shows the gap.
4. **VRAM footprint for the GPU path is still estimated** from param count, not real
   GGUF file sizes (the in-process path *does* RAM-guard accurately).

---

## Remaining ~20% — to call it production-ready

### Routing quality (the differentiator)
- [ ] **Benchmark-based ranking** — pull `huggingface-best` leaderboard/benchmark scores;
      rank by quality-vs-cost, not downloads.
- [ ] **Real GGUF footprints** via the Hub tree API for the local-server path.
- [ ] **Cache discovery results** (per task_type+budget, short TTL) to cut per-request
      network calls.

### API completeness
- [ ] **Streaming (SSE)** for both endpoints (most real clients send `stream:true`).
- [ ] **Tool / function-calling passthrough** + `stop_sequences`, `n`, etc.
- [ ] **Request validation** (pydantic models per endpoint) + structured errors.
- [ ] **Auth / rate limiting** before any non-local deploy.

### Inference & ops
- [ ] **Real Ollama/llama-server path** exercised end-to-end (the local tier is wired
      but only the transformers tier has produced completions here).
- [ ] **Model warm-pool / eviction** so swapping models doesn't reload every time.
- [ ] **Classifier accuracy eval** on a labelled set; consider a 360M model or a tiny
      fine-tuned classification head to hit speed *and* accuracy.
- [ ] **Observability** — structured logs/metrics per routing decision.
- [ ] Swap `pynvml` → `nvidia-ml-py` to silence the deprecation warning.
- [ ] **Azure deploy path** — containerise, externalise config, multi-GPU snapshot test.

---

## Run it
```bash
pip install -e ".[classifier]"                 # torch + transformers
python test_client.py                          # in-process demo, real answers
ARBITER_CLASSIFIER_HEURISTIC=1 python main.py  # fast classifier (recommended on CPU)
python -m pytest tests/                         # or: python tests/test_arbiter.py
```

## Environment gaps (handled gracefully)
- No GPU / low RAM → in-process transformers picks the biggest model that fits;
  oversized picks are skipped before download.
- No local server / HF token → those tiers skip; transformers tier still answers.
- LLM classifier too heavy to co-load → set `ARBITER_CLASSIFIER_HEURISTIC=1`.
