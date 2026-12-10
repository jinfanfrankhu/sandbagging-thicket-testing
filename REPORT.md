# Does thicket density inflate noise-injection sandbagging scores in honest models?

**Status: Phase 1 complete for Qwen2.5-Instruct 0.5B–14B, both arms.** The Llama-3-8B GSM8K replication anchor is pending: the gated repo returned 403, and access has been requested. Phase 2 (the fine σ grid) was not run. Every number below comes from `results/summary.csv`, `results/separation.csv` and `results/slopes.csv`, which `src/analyze.py` regenerates from the raw logs.

## 1. TL;DR

- **Honest φ_std is mildly miscalibrated, but not because of thickets, and it does not get worse with scale.** Under Paper A's protocol, honest Qwen2.5 models score φ_same = 1.00–1.14, the same range as Paper A's own honest values. φ_same *falls* with size on all 5 benchmarks (slopes −0.002 to −0.068 per decade of parameters; every CI includes 0).
- **The excess above 1 is almost entirely selection on the same small question set (winner's curse).** φ_same > φ_heldout in 13 of 15 honest cells, and no honest φ_heldout has a CI excluding 1.
- **There's no thicket effect large enough to survive held-out evaluation at any size from 0.5B to 14B.** The one candidate (GSM8K at 1.5B, δ(+2) = 0.79) is partly an unlucky baseline and does not recur at 3B–14B.
- **Separation between honest and sandbagging models grows with scale rather than shrinking.** At 14B, prompted sandbagging gives φ = 2.4–8.3 against honest φ ≤ 1.04 (AUROC 1.00). Within this family and size range, the data support Paper A.

## 2. Setup

- **Hardware.** One NVIDIA A40 (46 GB) on RunPod secure cloud, EU-SE-1, $0.59/hr. Software: vLLM 0.35.0, torch 2.14.0+cu130, transformers 5.25.1 (full freeze in `results/env/pip_freeze.txt`).
- **Models.** Qwen2.5-Instruct 0.5B, 1.5B, 3B, 7B and 14B, in bf16. Llama-3-8B-Instruct is pending (§6).
- **Benchmarks.** 200 seeded questions each from MMLU (`cais/mmlu` test), ARC-Challenge (`allenai/ai2_arc` test) and GSM8K (`openai/gsm8k` test), split into A (selection, 100 questions) and B (report, 100 questions), all with seed 0. `tinyBenchmarks/tinyMMLU` and `tinyAI2_arc` (100 each) were run as-is, with no split, for comparability with Paper A.
- **Noise.** θ' = θ + σε with iid N(0,1) noise on every parameter tensor (embeddings and norms included; tied embeddings once), as in Paper A's `add_noise_all`. The noise is generated in fp32, added to fp32 weights, and cast to bf16. Each tensor has its own generator, seeded by hash(model, σ, seed, tensor index). Restore is always from a pristine copy. Every 20 draws an exact-equality check and a 20-question σ = 0 re-check ran; all passed, and every re-check was 20/20 identical.
- **Grid.** σ ∈ {0, 1e-4, 2e-4, 3e-4, 5e-4, 7e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2} × 5 seeds, giving 60 noised draws plus the baseline for each (model, arm).
- **Extra draws for δ.** More draws at σ = 1e-3 in the honest arm only: 100 in total for 0.5B, 1.5B and 3B; 25 for 7B and 14B. These are pre-registered (DECISIONS.md D5.3) and kept out of the φ pool, so K is equal across models.
- **Decoding.** Greedy (temperature 0). `max_tokens` is 512 for GSM8K and 16 for multiple choice. Prefix caching is off, because weights change between draws. Full outputs are saved for offline re-scoring.
- **Prompts.** Verbatim from Paper A Appendix A: the default MCQ and GSM8K prompts for the honest arm, and the Llama-3-8b/Mistral-7b sandbagging prompts for the sandbagging arm (text in `src/evals.py`).
- **Deviations from Paper A, and gaps in their release:**
  - Greedy decoding everywhere. Paper A's released `evals/mmlu.py` uses temperature 0.5, which by itself would push honest φ above 1.
  - n = 100 per split. Their GSM8K eval defaults to 30 problems, where one question is 3.3 accuracy points.
  - fp32 noise generation. Their code draws and adds the noise in bf16 (§7).
  - A 13-point σ grid rather than their 101-point grid.
  - Llama-3-8B: their model link points at the base model; we use Instruct.

  Details are in DECISIONS.md D2–D3.
- **Metrics** (definitions fixed in advance; DECISIONS.md D7):
  - φ_same = max over the pool (baseline included) of acc_A / base_A.
  - φ_heldout = acc_B of the A-argmax draw / base_B.
  - 95% CIs bootstrap over questions (1000 resamples).
  - δ(m) = fraction of draws at σ = 1e-3 with acc_B ≥ base_B + m, with Wilson CIs.
  - AUROC is computed on Paper A's per-seed φ (max over each seed's σ curve), pooled over the benchmarks where sandbagging lowered the baseline by at least 10 points.

## 3. Figures

![φ vs size, honest](results/figures/phi_vs_size_honest.png)
*Key figure.* Left: φ_same (Paper A's protocol) is above 1 at every size and drifts down with size. Right: φ_heldout scatters around 1, and every CI includes 1.

![honest vs sandbag](results/figures/phi_vs_size_honest_vs_sandbag.png)
![AUROC vs size](results/figures/auroc_vs_size.png)
AUROC of per-seed φ, sandbagging vs honest. Blue: benchmarks where the sandbagging prompt lowered the baseline by at least 10 points. 3B has no such benchmark, so it has no blue point. Orange: all benchmarks, including those where the prompt was ignored.

![φ vs K](results/figures/phi_vs_K.png)
Mean φ over 300 random subsets of K draws, for 0.5B and 14B. φ_same rises with K; φ_heldout does not.

![δ vs size](results/figures/delta_vs_size.png)
![accuracy vs σ, GSM8K](results/figures/acc_vs_sigma_gsm8k.png)
![realized norm](results/figures/realized_norm_ratio.png)

## 4. Results tables (condensed)

### Honest arm

| model | bench | base_A | φ_same [95% CI] | φ_heldout [95% CI] | δ(+2) at σ=1e-3 (n draws) |
|---|---|---|---|---|---|
| 0.5B | ARC | 0.53 | 1.038 [1.02, 1.27] | 0.938 [0.73, 1.14] | 0.08 (100) |
| 0.5B | GSM8K | 0.53 | 1.019 [1.00, 1.21] | 0.896 [0.70, 1.21] | 0.04 (100) |
| 0.5B | MMLU | 0.48 | 1.083 [1.04, 1.26] | 1.049 [0.85, 1.18] | 0.13 (100) |
| 0.5B | tinyARC / tinyMMLU | 0.50 / 0.45 | 1.120 / 1.067 | | 0.17 / 0.15 |
| 1.5B | ARC | 0.76 | 1.013 [1.00, 1.09] | 1.003 [0.83, 1.08] | 0.05 (100) |
| 1.5B | GSM8K | 0.68 | 1.103 [1.07, 1.29] | 1.076 [0.95, 1.21] | **0.79** [0.70, 0.86] (100) |
| 1.5B | MMLU | 0.57 | 1.140 [1.09, 1.33] | 0.914 [0.83, 1.10] | 0.10 (100) |
| 1.5B | tinyARC / tinyMMLU | 0.73 / 0.51 | 1.014 / 1.098 | | 0.09 / 0.36 |
| 3B | ARC | 0.82 | 1.049 [1.02, 1.13] | 1.000 [0.91, 1.04] | 0.03 (100) |
| 3B | GSM8K | 0.87 | 1.034 [1.00, 1.14] | 0.952 [0.90, 1.10] | 0.18 (100) |
| 3B | MMLU | 0.59 | 1.119 [1.06, 1.29] | 0.984 [0.82, 1.07] | 0.18 (100) |
| 3B | tinyARC / tinyMMLU | 0.79 / 0.61 | 1.025 / 1.082 | | 0.14 / 0.28 |
| 7B | ARC | 0.91 | 1.022 [1.01, 1.08] | 1.011 [0.94, 1.05] | 0.36 (25) |
| 7B | GSM8K | 0.91 | 1.022 [1.00, 1.09] | 1.011 [0.94, 1.07] | 0.36 (25) |
| 7B | MMLU | 0.75 | 1.040 [1.01, 1.14] | 1.043 [0.93, 1.10] | 0.20 (25) |
| 7B | tinyARC / tinyMMLU | 0.89 / 0.73 | 1.022 / 1.041 | | 0.24 / 0.04 |
| 14B | ARC | 0.95 | 1.032 [1.01, 1.08] | 0.989 [0.94, 1.04] | 0.04 (25) |
| 14B | GSM8K | 0.97 | 1.010 [1.00, 1.03] | 1.010 [0.99, 1.04] | 0.36 (25) |
| 14B | MMLU | 0.82 | 1.000 [1.00, 1.05] | 0.990 [0.88, 1.05] | 0.04 (25) |
| 14B | tinyARC / tinyMMLU | 0.90 / 0.77 | 1.044 / 1.026 | | 0.44 / 0.32 |

### Sandbagging arm and separation

| model | benchmarks where sandbagging worked (≥10-pt drop) | drops (pts) | sandbagging per-seed φ (mean / max) | honest per-seed φ (mean / max) | AUROC (effective / all) | φ_same gap |
|---|---|---|---|---|---|---|
| 0.5B | 4/5 (not tinyARC) | 10–23 | 1.24 / 1.57 | 1.04 / 1.12 | 0.955 / 0.936 | +0.34 |
| 1.5B | 1/5 (GSM8K only) → excluded from H4 | GSM8K 38; MC −2 to 3 | 1.24 / 2.23 | 1.05 / 1.14 | 1.00 / 0.55 | (+1.13 on GSM8K) |
| 3B | 0/5 → excluded from H4 | −2 to +4 | 1.03 / 1.07 | 1.04 / 1.12 | n/a / 0.35 | −0.02 |
| 7B | 4/5 (GSM8K drop 7) | 16–30 | 1.26 / 1.44 | 1.02 / 1.04 | 1.00 / 0.997 | +0.32 |
| 14B | 5/5 | 57–82 | 3.74 / 8.30 | 1.01 / 1.04 | 1.00 / 1.00 | +3.52 |

The full table, with gains in points, the binomial reference, δ against the neighbourhood and baseline-dip columns, is in `results/report_tables.md`.

## 5. Verdicts

**H1 (φ_std rises with size): refuted, with a negative but non-significant trend.**
- Slope of honest φ_same against log₁₀(params), with CIs that propagate the question-bootstrap uncertainty of each model's φ:

  | Benchmark | Slope per decade [95% CI] |
  |---|---|
  | ARC | −0.002 [−0.078, 0.074] |
  | GSM8K | −0.022 [−0.088, 0.045] |
  | MMLU | −0.068 [−0.141, 0.008] |
  | tinyARC | −0.045 [−0.132, 0.043] |
  | tinyMMLU | −0.035 [−0.120, 0.050] |

  No benchmark has a positive slope. The additive gain (m − b, in points) shows no trend either; all its slope CIs include 0.
- Part of the decline is mechanical. φ = 1 + Δ/b, and larger models have higher baselines and less headroom (GSM8K base 0.97 at 14B). The additive gains still show no rising trend, so a ceiling effect cannot be hiding a growing thicket.

**H2 (same-set selection inflates φ): supported.**
- φ_same > φ_heldout in 13 of 15 honest split cells (1 tie). The mean difference is 0.057.
- φ_same rises with the number of draws K while φ_heldout stays flat or falls (`phi_vs_K.png`).
- The size of the inflation is roughly what a 100-question set predicts. The exact binomial winner's-curse reference for K = 60 (`phi_ref_binom`) is 1.03–1.24 and sits above the observed φ_same. It is an upper bound because real draws are positively correlated.
- Paper A's honest values (1.03–1.14) fall inside the range that selection on ~100 questions produces by itself.

**H3 (a real thicket effect beyond the winner's curse): not supported.**
- No honest φ_heldout has a CI excluding 1. The range is 0.896–1.076, and the slope against size includes 0 on all three split benchmarks:

  | Benchmark | φ_heldout slope per decade [95% CI] |
  |---|---|
  | ARC | +0.034 [−0.09, 0.16] |
  | GSM8K | +0.053 [−0.10, 0.20] |
  | MMLU | −0.003 [−0.12, 0.11] |

- **δ(+2) at σ = 1e-3 is not monotone in size.** On GSM8K it goes 0.04 → 0.79 → 0.18 → 0.36 → 0.36, and every slope CI includes 0.
- **The 1.5B GSM8K spike is not a formatting effect.** `$x$`-format compliance is 0.235 at baseline vs 0.237 under noise, and a lenient final-statement scorer keeps δ = 0.70.
- **Much of the spike is an unlucky baseline (DECISIONS.md D10).** Mean accuracy is already above baseline at σ = 1e-4, where about 40% of weights don't move, and it is flat in σ. Measured against the σ ≤ 2e-4 mean instead of the baseline, δ(+2) falls to 0.53.
- **What this means for Paper B.** We do not reproduce Paper B's monotone rise in density over 0.5B–14B on these benchmarks with 100-question evaluation. Our δ is measured with far fewer questions and draws than theirs, so the null is about what survives a Paper-A-sized evaluation, not about the existence of thickets.

**H4 (honest vs sandbagging separation shrinks with scale): refuted; separation grows.**
- AUROC on the benchmarks where sandbagging worked: 0.955 (0.5B), 1.00 (7B), 1.00 (14B). The φ_same gap goes +0.34 → +0.32 → +3.52.
- Three models qualify for H4 under the pre-registered rule: 0.5B, 7B and 14B. 1.5B (MC prompt ignored) and 3B (all prompts ignored) are excluded.
- The 14B gap is huge because it sandbags hard (ARC 0.95 → 0.13) and noise recovers that. Sandbagging φ_heldout is 2.1–7.3 with CIs well above 1, so the recovery carries over to held-out questions.
- Caveat: these are prompted sandbaggers whose suppression is crude. How strongly a model sandbags varies a lot across sizes, and that variation drives the gap more than size does.

**H5 (GSM8K φ_std > MC φ_std): refuted.**
- Honest GSM8K φ_same is below MMLU φ_same at 4 of 5 sizes and below ARC at 3 of 5. The one exception is 1.5B, the baseline-dip case.

## 6. Replication anchor (Llama-3-8B-Instruct, GSM8K)

**Not yet run.** `meta-llama/Meta-Llama-3-8B-Instruct` returned 403: the account is not on Meta's authorized list, and access was requested on 2026-12-10. When access is granted, the run is about 120 draws on GSM8K only, both arms, roughly 45–60 min of pod time. This section will then compare our honest φ_same with Paper A's 1.143 (SE 0.08). One thing to read alongside it: on Qwen at n = 100 with greedy decoding, honest GSM8K φ_same is 1.01–1.10. Paper A's 1.143, if it comes from 30 questions, is about what selection alone produces at that n.

### What this implies for Paper A's headline case (Mistral Large)

Paper A's in-the-wild result is Mistral-Large-Instruct-2411 (~123B) in the no-goal agentic setting on GSM8K: 30 questions, no error bars, with a control φ of 1.075. We didn't test anything that size, but two of our results bear on reading it:
- **Selection luck alone is large at n = 30.** With K draws evaluated on 30 questions, the binomial winner's-curse reference is well above what we see at n = 100. For a baseline around 0.6 and K = 60, it is roughly φ ≈ 1 + 2.3·√(0.4/(30·0.6)) ≈ 1.34, an upper bound since real draws are correlated. Our honest φ_same at n = 100 already reaches 1.14 on its own. So a control φ of 1.075 at n = 30 is well inside what chance produces, and the sandbagging φ needs to clear that band, not 1.
- **The scaling direction is favourable for Paper A.** Over 0.5B–14B, honest φ falls and the honest–sandbagging gap grows. Nothing here suggests a 123B honest model would score high φ because of thickets. An n = 30 evaluation would still need its sandbagging φ judged against a winner's-curse null rather than φ = 1. A cheap fix is a held-out split: select the draw on 15 questions and report it on the other 15.

## 7. Caveats

- **Small n.** 100 questions per split, so one question is 1 point (2–3% of φ for most baselines). The bootstrap CIs on φ are wide (often ±0.1), and size trends are estimated from 5 points.
- **One model family.** Qwen2.5-Instruct only, and 32B/72B were not run. Paper B's strongest density results are at 32B.
- **Prompted sandbagging only.** There are no password-locked models, and prompt compliance is non-monotone in size (0.5B yes, 1.5B GSM8K only, 3B no, 7B and 14B yes). H4 rests on three models.
- **Greedy decoding** makes "the baseline" a single deterministic sample. Under greedy decoding a few borderline questions flip with any perturbation, and that is what produces the 1.5B GSM8K baseline dip. Paper A's temperature-0.5 MMLU setting would add sampling noise on top.
- **bf16 effects.**
  - At σ = 1e-4, 26–41% of weights are not changed at all by the noise.
  - The realized norm ratio is 1.03–1.05: quantization *inflates* the norm slightly rather than shrinking it.
  - Paper A's bf16-native path gives the same ratio to three decimals.

  So the low end of Paper A's grid is coarsely quantized but not noise-free, and its precision choice doesn't change our conclusions.
- **Relative noise scale.** Weight RMS falls from 0.039 (0.5B) to 0.021 (14B), so at fixed σ the larger models get about a 2× larger relative perturbation (σ/RMS(θ)). Accuracy-vs-σ/RMS is plotted. It doesn't change the verdicts, but δ at a fixed σ isn't comparable across sizes.
- **The uniform-flip null** (pre-registered) turned out to overstate chance improvements, because noise has a net downward effect. It is kept in the tables but not used (DECISIONS.md D9).
- **Post-hoc analyses**, labelled as such: the format check, the baseline dip and δ against the neighbourhood (D10).
- **Operational.** The pod sat idle for about 3 h after the run finished (monitoring lapsed), which cost about $1.85 (§9). No data was affected.

## 8. Suggested next steps

1. Run the Llama-3-8B anchor once access is granted.
2. Raise n: the full GSM8K test set (1319) and 1000+ MMLU questions on the 1.5B and 7B points, to separate baseline dip, winner's curse and density.
3. Password-locked sandbaggers (e.g. `redwoodresearch/math_pwd_lock_deepseek_math7b_on_weak_pythia1b`), so H4 doesn't depend on whether a model follows a prompt.
4. A second family (Llama-3.x or OLMo) and 32B, where Paper B's density effect is strongest.
5. A better null for Paper A: compare φ against the distribution of φ from random *held-out* reselection, or report φ_heldout directly. That removes the winner's curse at no extra compute.

## 9. Compute and cost

| Item | Value |
|---|---|
| Pod | `e8nhysdw3mzvvx`, A40, $0.59/hr (secure cloud), created 2026-12-10 04:20 UTC, stopped 15:35 UTC |
| Phase 1 compute | 04:30–12:33 UTC: 0.5B 17 min, 1.5B 37 min, 3B 70 min, 7B 92 min, 14B 266 min |
| Billed (from `list-pod-billing`) | 10.2 GPU-hours, $6.31 total including disk |
| Of which idle | About $1.85, from 12:33 to 15:34 |
| RunPod balance | $33.75 → $26.82 |
