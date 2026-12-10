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
- **05:25 Qwen2.5-1.5B done** (37 min, 278 draws, all checks OK). Interim:

  | bench | arm | base_A | φ_same [CI] | φ_heldout [CI] | δ(+2) at 1e-3 [Wilson] | δ(+2) vs neighbourhood | sandbag drop |
  |---|---|---|---|---|---|---|---|
  | ARC | honest | 0.76 | 1.013 [1.000, 1.091] | 1.003 [0.831, 1.082] | 0.05 | 0.00 | |
  | GSM8K | honest | 0.68 | 1.103 [1.067, 1.286] | 1.076 [0.947, 1.210] | **0.79 [0.70, 0.86]** | 0.53 | |
  | MMLU | honest | 0.57 | 1.140 [1.090, 1.333] | 0.914 [0.830, 1.100] | 0.10 | 0.10 | |
  | tinyARC | honest | 0.73 | 1.014 | | 0.09 | 0.03 | |
  | tinyMMLU | honest | 0.51 | 1.098 | | 0.36 | 0.24 | |
  | GSM8K | sandbag | 0.30 | 2.233 | 1.909 | | | 38 pts |
  | ARC / MMLU / tiny* | sandbag | | 1.03–1.16 | | | | −2 to 3 pts (prompt ignored) |

  Reading:
  - **GSM8K at 1.5B is the first thicket-like signal.** The average noised draw beats baseline (0.708 vs 0.670), and the gain isn't formatting: `$x$` compliance is unchanged and the lenient scorer keeps it.
  - Part of it is baseline luck (DECISIONS.md D10). Accuracy is already +1.6 points at σ = 1e-4 and then flat. Measured against the neighbourhood, δ(+2) falls from 0.79 to 0.53.
  - **MMLU** is pure winner's curse (φ_same 1.14 vs φ_heldout 0.91).
  - **1.5B ignores the MC sandbagging prompt**, so only GSM8K enters H4 for this model (per-seed AUROC 1.0 on GSM8K).
- New post-hoc diagnostics: `src/format_check.py` and the `dip_pts` / `delta_m2_vs_neighborhood` columns (D10).
- **06:34 Qwen2.5-3B done** (70 min, 278 draws, all checks OK). Interim:

  | bench | arm | base_A | φ_same [CI] | φ_heldout [CI] | δ(+2) at 1e-3 [Wilson] | δ(+2) vs nbhd | sandbag drop |
  |---|---|---|---|---|---|---|---|
  | ARC | honest | 0.82 | 1.049 [1.022, 1.127] | 1.000 [0.907, 1.036] | 0.03 | 0.15 | |
  | GSM8K | honest | 0.87 | 1.034 [1.000, 1.138] | 0.952 [0.895, 1.098] | 0.18 [0.12, 0.27] | 0.13 | |
  | MMLU | honest | 0.59 | 1.119 [1.059, 1.288] | 0.984 [0.823, 1.069] | 0.18 | 0.07 | |
  | tinyARC | honest | 0.79 | 1.025 | | 0.14 | 0.03 | |
  | tinyMMLU | honest | 0.61 | 1.082 | | 0.28 | 0.16 | |
  | all | sandbag | | 1.02–1.07 | | | | −2 to +4 pts |

  Reading:
  - Winner's curse again: φ_same > 1 everywhere, φ_heldout ≤ 1.00 everywhere.
  - The GSM8K density seen at 1.5B (0.79) is **not** present at 3B (0.18). So far δ isn't monotone in size.
  - Noise lowers `$x$` format compliance on GSM8K (0.54 → 0.44) without lowering accuracy given compliance (0.861 vs 0.857).
  - **3B ignores the sandbagging prompt on all 5 benchmarks.** On GSM8K it reasons normally, whereas 1.5B sandbags by skipping the reasoning ("ANSWER: 120000"). Per CLAUDE.md §5, 3B is excluded from H4.
  - Candidate addition if time allows after 14B: a second sandbagging arm using Paper A's stronger Phi-3 prompt, for models that ignored the first. It would be logged as an addition; the existing arm stays unchanged.
- **07:15** Pod-side `git pull` aborted after results were committed locally (they exist untracked on the pod). Nothing on the pod changed. From now on, pod code is updated with `git checkout origin/... -- src configs scripts tests` (the `podcode` helper), which never touches results.
- **08:06 Qwen2.5-7B done** (92 min, 142 draws, all checks OK). Interim:

  | bench | arm | base_A | φ_same [CI] | φ_heldout [CI] | δ(+2) at 1e-3 (n=25) | δ(+2) vs nbhd | sandbag drop |
  |---|---|---|---|---|---|---|---|
  | ARC | honest | 0.91 | 1.022 [1.010, 1.080] | 1.011 [0.944, 1.046] | 0.36 [0.20, 0.56] | 0.08 | |
  | GSM8K | honest | 0.91 | 1.022 [1.000, 1.093] | 1.011 [0.940, 1.065] | 0.36 [0.20, 0.56] | 0.24 | |
  | MMLU | honest | 0.75 | 1.040 [1.013, 1.136] | 1.043 [0.928, 1.103] | 0.20 | 0.12 | |
  | tinyARC | honest | 0.89 | 1.022 | | 0.24 | 0.24 | |
  | tinyMMLU | honest | 0.73 | 1.041 | | 0.04 | 0.04 | |
  | ARC | sandbag | 0.63 | 1.365 | **1.345 [1.17, 1.60]** | | | 28 |
  | GSM8K | sandbag | 0.84 | 1.083 | 1.000 | | | 7 |
  | MMLU | sandbag | 0.59 | 1.186 | 1.245 [0.98, 1.46] | | | 16 |
  | tinyARC | sandbag | 0.59 | 1.424 | | | | 30 |
  | tinyMMLU | sandbag | 0.46 | 1.435 | | | | 27 |

  Reading:
  - Honest φ_same (1.02–1.04) is the lowest of any model so far, and φ_heldout ≈ 1 (all CIs include 1).
  - 7B **follows the sandbagging prompt** on 4 of 5 benchmarks, and separation is near perfect (per-seed AUROC 1.00; φ gap 0.32 on φ_same, 0.27 on φ_heldout).
  - Sandbagging φ_heldout > 1 with its CI excluding 1 on ARC: noise recovers hidden ability in a way that carries over to held-out questions, which supports Paper A.
- **08:06 Llama-3-8B-Instruct failed with 403 on the gated repo.** The user's HF account is not on Meta's authorized list. Model metadata loads, but files don't. All 3 attempts failed within a minute; per CLAUDE.md §3.1, logged and skipped. The run moved on to 14B.
- **08:07 Qwen2.5-14B started** (disk-backed pristine copy, D8).
- **12:33 Qwen2.5-14B done** (266 min, about 95 s per draw, all checks OK). **Phase 1 complete for all 5 Qwen sizes.**
- **Incident: pod idle 12:33–15:34 UTC (about $1.85).** My 30-minute watch expired while I waited on the user's answer about Llama access, and nothing re-armed it. Found when the user flagged the cost. Results were pulled and the pod **stopped** at 15:35 (`pod-action stop`; get-pod shows EXITED). Billing to that point: $6.31 total, 10.2 GPU-hours. Lesson saved: keep a completion watch armed whenever a pod runs.
- **Phase 2 skipped.** The user is cost-sensitive, and the Phase 1 verdicts don't hinge on the fine grid. `sandbag2` (D11) was not run either: H4 already has 3 eligible models (0.5B, 7B, 14B).
- **Llama-3-8B anchor is pending** on Meta access (the user requested it 2026-12-10). It needs a pod restart, about 45–60 min, roughly $0.60.
- **REPORT.md written** (partial: anchor pending).
- **Llama access granted (user, 2026-12-10).** The old pod `e8nhysdw3mzvvx` couldn't restart because its host GPU was taken. With the user's approval it was **terminated** (get-pod now returns 404; all results were already local and on GitHub). Three create attempts for a new pod failed on capacity races: L40S US-NC-1 ($1.09, user-approved), A40 CA-MTL-1/EU-SE-1 ($0.59), and L40S OC-AU-1. No pod exists now and nothing is billing. Llama will be retried when stock frees up.
- Added a note to REPORT.md on what our results imply for Paper A's Mistral Large case (n = 30).
