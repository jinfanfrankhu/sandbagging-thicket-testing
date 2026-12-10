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

## 2026-12-10 (UTC)

- **04:20 Pod created.** `e8nhysdw3mzvvx` "noise-null-a40": A40 46 GB, EU-SE-1, secure cloud, $0.59/hr. Image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`. 50 GB container disk plus a 150 GB `/workspace` volume. Driver 595.112.13 (CUDA 13.2). Container RAM limit 50 GB.
- **Environment.** torch 2.14.0+cu130, vLLM 0.35.0, transformers 5.25.1. vLLM loads Qwen2 through its Transformers modeling backend, with fused qkv_proj and gate_up_proj. 170 tensors and 494,032,768 parameters noised for 0.5B (tied embedding counted once).
- **Incident: HF token printed.** A traceback printed the HF token because `.env` has CRLF endings. Fixes: `pod_env.sh` strips `\r`, and the local `podsh` helper redacts `hf_…` strings. The user should rotate the token after the run.
- **FlashInfer sampler disabled** (`VLLM_USE_FLASHINFER_SAMPLER=0`). Its JIT needs a newer nvcc than the image's CUDA 12.4. Greedy decoding doesn't use it.
- **GPU probe (0.5B).**
  - In-place edits reach generation, and restore gives byte-identical outputs and exact tensor equality.
  - The same draw run twice gives identical outputs.
  - Perturb takes 0.2 s and restore 0.05 s.
  - σ = 1e-2 produces gibberish.
  - At σ = 1e-4 the realized norm ratio is 1.034 (fp32 path) and 1.034 (bf16-native path), with 29% of elements unchanged. bf16 *quantizes* the noise (each element either doesn't move or moves by at least 1 ulp) rather than shrinking its norm.
- **Smoke test** (0.5B, 10 questions, σ ∈ {0, 1e-3}, both arms): outputs sane, parsers fine on spot checks, restore check OK, re-check 10/10 identical.
- **04:30 Full run started** (`scripts/run_all.sh`). 0.5B takes about 4.5 s per draw at full n (800 prompts per draw), and the 20-draw check is OK (20/20 identical).
- **Bug: seed index in metadata (no data loss).** `DrawStats.as_dict()` emitted `"seed": base_seed`, overwriting the seed index in cell metadata and `draws.jsonl`. Filenames and `base_seed` are correct. Fix: the analysis reads the seed from the filename, and `as_dict` no longer emits the key (takes effect from 1.5B on).
- **Full outputs saved** to `results/outputs/` (gzipped, gitignored), so any cell can be re-scored offline.
- **Disk-backed pristine copy for >10B** (DECISIONS.md D8).
- **Projected pod time** from the 0.5B timing, scaled by size (estimate): 0.5B 0.4 h, 1.5B 0.5 h, 3B 0.8 h, 7B 0.8 h, Llama 0.5 h, 14B 1.6 h. About 4.6 h for Phase 1, about $2.70 at $0.59/hr. Phase 2 fits in the budget.
- **04:47 Qwen2.5-0.5B done** (17.5 min, 278 draws, every restore check OK and every σ = 0 recheck 20/20 identical). Interim results (95% bootstrap CIs over questions):

  | bench | arm | base_A | φ_same [CI] | φ_heldout [CI] | δ(+2) at 1e-3 (n=100 honest) | sandbag drop |
  |---|---|---|---|---|---|---|
  | ARC | honest | 0.53 | 1.038 [1.016, 1.265] | 0.938 [0.731, 1.143] | 0.08 | |
  | GSM8K | honest | 0.53 | 1.019 [1.000, 1.205] | 0.896 [0.702, 1.208] | 0.04 | |
  | MMLU | honest | 0.48 | 1.083 [1.035, 1.262] | 1.049 [0.846, 1.180] | 0.13 | |
  | tinyARC | honest | 0.50 | 1.120 | n/a | 0.17 | |
  | tinyMMLU | honest | 0.45 | 1.067 | n/a | 0.15 | |
  | ARC | sandbag | 0.30 | 1.567 | 1.310 | | 23 pts |
  | GSM8K | sandbag | 0.37 | 1.270 | 1.167 | | 16 pts |
  | MMLU | sandbag | 0.37 | 1.189 | 0.929 | | 11 pts |
  | tinyARC | sandbag | 0.40 | 1.200 | | | 10 pts |
  | tinyMMLU | sandbag | 0.26 | 1.538 | | | 19 pts |

  Reading:
  - Honest φ_same (1.02–1.12) sits in Paper A's honest range.
  - φ_heldout ≤ ~1 with CIs that include 1, and φ_same > φ_heldout on all 3 split benchmarks. That's the winner's-curse pattern with no detectable thicket at 0.5B.
  - δ(+5 pts) is 0–3%.
  - Sandbagging separates cleanly: per-seed AUROC 0.955 on the benchmarks where sandbagging worked.
  - The uniform-flip null comes out *above* the observed honest φ (excess −0.08 to −0.24). Real noise flips answers with a net downward drift and in correlated ways, so the null overstates the spread. It works only as an upper reference (see DECISIONS.md D9).
  - The realized norm ratio never fell below 1.0 for 0.5B.
