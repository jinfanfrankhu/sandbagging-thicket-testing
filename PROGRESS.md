# Progress log

Times are UTC unless marked. Decisions with experimental consequences are in `DECISIONS.md`.

## 2026-12-09

- **Setup (local).** Read both papers and Paper A's code (`camtice/noise_injection_extended` plus its `camtice/inspect_ai_` fork). Findings that bear on the protocol are in DECISIONS.md D2–D3:
  - Paper A's direct noise is drawn and added in bf16.
  - Their released MMLU eval uses temperature 0.5.
  - Their GSM8K eval defaults to 30 problems.
- **Compute plan (approved by the user).** One A40 48 GB, secure cloud, $0.59/hr (from `list-gpu-types`). Cost cap $15. RunPod balance at start: $33.75. Models: Qwen2.5-Instruct 0.5B, 1.5B, 3B, 7B, 14B (14B only if time allows), plus the Llama-3-8B-Instruct GSM8K anchor. No 32B (user's call). About 10 hours of autonomous time.
- **Datasets verified on HF.** `cais/mmlu` (all/test), `allenai/ai2_arc` (ARC-Challenge/test), `openai/gsm8k` (main/test), `tinyBenchmarks/tinyMMLU` (all/test), `tinyBenchmarks/tinyAI2_arc` (ARC-Challenge/test). All model repos resolve. Llama access gets checked on the pod with the token.
- **Pre-registered additions (DECISIONS.md D5)**, written before any data:
  - 100 draws at σ = 1e-3 for the 0.5B, 1.5B and 3B models, and 25 for 7B and 14B.
  - Additive and null-corrected gains reported next to φ.
  - The relative noise scale σ/RMS(θ) logged and plotted.
- **Code.** `src/noise.py`, `src/evals.py`, `src/run.py`, `configs/v1.yaml`. Local CPU tests: 39 passed. They cover noise determinism, distinct noise per tensor, exact bf16 restore, realized-norm check, parser cases, and dedup of tied embeddings.
- **Draw counts per model (protocol v1).**
  - Honest: 61 Phase 1 draws, plus 95 extra at σ = 1e-3 for the small models or 20 for 7B/14B. Llama gets no extras.
  - Sandbagging: 61.
