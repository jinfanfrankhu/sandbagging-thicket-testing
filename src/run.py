"""Run noise-injection draws for one model. Resumable at the (bench, arm, sigma, seed) cell level.

Usage (on the pod, from repo root):
  python -m src.run build-data
  python -m src.run model qwen2.5-0.5b                      # Phase 1 + delta extra draws, both arms
  python -m src.run model qwen2.5-0.5b --smoke              # 10 questions, sigma {0,1e-3}, 1 seed
  python -m src.run model qwen2.5-0.5b --phase2-fine        # Paper A 1e-4 grid fill (if time)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src import evals
from src.noise import WeightNoiser, draw_seed

ROOT = Path(__file__).resolve().parent.parent


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sig_str(s: float) -> str:
    return f"{s:g}"


def cell_path(out_root: Path, tag: str, bench: str, arm: str, sigma: float, seed: int) -> Path:
    return out_root / tag / bench / arm / f"sigma{sig_str(sigma)}_seed{seed}.jsonl"


def append_jsonl(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def write_cell(path: Path, meta: dict, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta}) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------ engine
class Engine:
    def __init__(self, hf_id: str, ecfg: dict):
        # In-process engine core so the model object is directly reachable and edits are
        # visible to generation without serialization.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams

        self.SamplingParams = SamplingParams
        self.llm = LLM(
            model=hf_id,
            dtype=ecfg["dtype"],
            max_model_len=ecfg["max_model_len"],
            gpu_memory_utilization=ecfg["gpu_memory_utilization"],
            enable_prefix_caching=ecfg["enable_prefix_caching"],
            seed=0,
        )
        self.tok = self.llm.get_tokenizer()
        self.model = self._get_model()
        self.temperature = ecfg["temperature"]

    def _get_model(self):
        llm = self.llm
        try:
            res = llm.apply_model(lambda m: m)
            m = res[0] if isinstance(res, list) else res
            next(m.parameters())
            return m
        except Exception as e:  # fall back to known internal paths
            err = e
        paths = [
            "llm_engine.model_executor.driver_worker.worker.model_runner.model",
            "llm_engine.model_executor.driver_worker.model_runner.model",
            "llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model",
        ]
        for p in paths:
            obj = llm
            try:
                for a in p.split("."):
                    obj = getattr(obj, a)
                next(obj.parameters())
                return obj
            except Exception:
                continue
        raise RuntimeError(f"could not reach the vLLM model object: {err}")

    def render(self, msgs):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, prompts, max_tokens_list):
        sps = [self.SamplingParams(temperature=self.temperature, max_tokens=mt) for mt in max_tokens_list]
        outs = self.llm.generate(prompts, sps, use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outs]


# ------------------------------------------------------------------ draw plan
def build_plan(cfg, tag, smoke=False, phase2_fine=False, fine_range=None, arm_filter=None):
    """List of (arm, sigma, seed) in run order: honest first, then sandbag."""
    plan = []
    arms = arm_filter or cfg["arms"]
    for arm in arms:
        if smoke:
            draws = [(0.0, 0), (1e-3, 0)]
        elif phase2_fine:
            lo, hi = fine_range
            grid = [round(i * 1e-4, 6) for i in range(1, 101) if lo - 1e-12 <= i * 1e-4 <= hi + 1e-12]
            done = set(cfg["grid_phase1"])
            draws = [(s, k) for s in grid if s not in done for k in range(cfg["seeds_phase1"])]
        else:
            nseed = cfg["seeds_phase1"] if arm == "honest" else cfg["seeds_sandbag"]
            draws = []
            for s in cfg["grid_phase1"]:
                if s == 0:
                    draws.append((0.0, 0))
                else:
                    draws += [(float(s), k) for k in range(nseed)]
            if arm == "honest":
                extra = cfg.get("delta_extra_seeds", {}).get(tag, 0)
                base = cfg["seeds_phase1"]
                draws += [(float(cfg["delta_sigma"]), base + k) for k in range(extra)]
        plan += [(arm, s, k) for s, k in draws]
    return plan


# ------------------------------------------------------------------ main loop
def run_model(cfg, tag, out_root: Path, data_dir: Path, smoke=False, limit=None,
              phase2_fine=False, fine_range=None, arm_filter=None, max_draws=None):
    mcfg = cfg["models"][tag]
    ecfg = cfg["engine"]
    benches = mcfg.get("benches", cfg["benches_default"])
    data = {b: evals.load_bench(data_dir, b) for b in benches}
    if limit:
        data = {b: v[:limit] for b, v in data.items()}

    plan = build_plan(cfg, tag, smoke, phase2_fine, fine_range, arm_filter)

    def missing(arm, s, k):
        return [b for b in benches if not cell_path(out_root, tag, b, arm, s, k).exists()]

    todo = [(a, s, k) for a, s, k in plan if missing(a, s, k)]
    print(f"[{now()}] {tag}: {len(plan)} draws planned, {len(todo)} with missing cells", flush=True)
    if not todo:
        return
    if max_draws:
        todo = todo[:max_draws]

    t0 = time.time()
    eng = Engine(mcfg["hf"], ecfg)
    t_load = time.time() - t0
    params = list(eng.model.named_parameters())
    # >10B: pristine copy on container disk (memmap) to stay inside the pod's 50 GB RAM limit.
    pristine = f"disk:/root/pristine/{tag}" if mcfg["params_b"] > 10 else "cpu"
    noiser = WeightNoiser(params, pristine_device=pristine)
    import torch

    theta_sq = sum(float((p.detach().float() ** 2).sum()) for _, p in noiser.params)
    rms = math.sqrt(theta_sq / noiser.n_params)
    model_dir = out_root / tag
    model_dir.mkdir(parents=True, exist_ok=True)
    info = {"tag": tag, "hf": mcfg["hf"], "n_params_noised": noiser.n_params,
            "n_tensors": len(noiser.params), "weight_rms": rms, "load_s": t_load,
            "config_version": cfg["version"], "time": now(), "pristine": pristine,
            "vllm_model_class": type(eng.model).__name__}
    try:
        import vllm, transformers
        info |= {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__}
    except Exception:
        pass
    append_jsonl(model_dir / "model_info.jsonl", info)
    print(json.dumps(info), flush=True)

    # Prompts per arm (rendered once).
    prompts = {}
    for arm in {a for a, _, _ in todo} | {"honest"}:
        for b in benches:
            prompts[(arm, b)] = [eng.render(evals.messages(b, arm, it)) for it in data[b]]

    # Restore-check reference: first check_n items of the first MC bench (or gsm8k), honest, sigma 0.
    chk_bench = next((b for b in benches if evals.BENCH_KIND[b] == "mc"), benches[0])
    chk_prompts = prompts[("honest", chk_bench)][: ecfg["check_n"]]
    chk_mt = [evals.MAX_TOKENS[evals.BENCH_KIND[chk_bench]]] * len(chk_prompts)
    noiser.restore()
    chk_ref = [t for t, _, _ in eng.generate(chk_prompts, chk_mt)]

    first_n = ecfg["save_outputs_first_n"]
    measured_native = set()
    for i, (arm, sigma, seed) in enumerate(todo):
        miss = missing(arm, sigma, seed)
        if not miss:
            continue
        bseed = draw_seed(mcfg["hf"], sigma, seed)
        t1 = time.time()
        measure_native = sigma > 0 and (sigma not in measured_native) and seed == 0
        st = noiser.perturb(sigma, bseed, measure_bf16_native=measure_native)
        if measure_native:
            measured_native.add(sigma)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_pert = time.time() - t1

        all_prompts, all_mt, index = [], [], []
        for b in miss:
            mt = evals.MAX_TOKENS[evals.BENCH_KIND[b]]
            for j, p in enumerate(prompts[(arm, b)]):
                all_prompts.append(p)
                all_mt.append(mt)
                index.append((b, j))
        t2 = time.time()
        outs = eng.generate(all_prompts, all_mt)
        t_gen = time.time() - t2
        noiser.restore()

        per_bench = {b: [] for b in miss}
        for (b, j), (text, ntok, fin) in zip(index, outs):
            item = data[b][j]
            pred, ok = evals.score(b, item, text)
            row = {"qid": item["qid"], "split": item["split"], "correct": bool(ok), "pred": pred,
                   "ntok": ntok, "finish": fin}
            if j < first_n:
                row["output"] = text
            per_bench[b].append(row)
        draw_meta = {"tag": tag, "hf": mcfg["hf"], "arm": arm, "sigma": sigma, "seed": seed,
                     "base_seed": bseed, "config_version": cfg["version"], "smoke": smoke,
                     "limit": limit, "time": now(), **st.as_dict(), "rel_noise": sigma / rms}
        # Full outputs (gzipped, gitignored) so any cell can be re-scored offline if a parser bug turns up.
        texts = {b: [] for b in miss}
        for (b, j), (text, _, _) in zip(index, outs):
            texts[b].append({"qid": data[b][j]["qid"], "output": text})
        for b in miss:
            op = out_root.parent / "outputs" / tag / b / arm / f"sigma{sig_str(sigma)}_seed{seed}.jsonl.gz"
            op.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(op, "wt", encoding="utf-8") as fz:
                for t in texts[b]:
                    fz.write(json.dumps(t, ensure_ascii=False) + "\n")
        for b in miss:
            rows = per_bench[b]
            acc = sum(r["correct"] for r in rows) / len(rows)
            write_cell(cell_path(out_root, tag, b, arm, sigma, seed), draw_meta | {"bench": b, "acc": acc}, rows)
        ntok_total = sum(o[1] for o in outs)
        log = draw_meta | {"benches": miss, "t_perturb": t_pert, "t_gen": t_gen, "ntok": ntok_total,
                           "acc": {b: sum(r["correct"] for r in per_bench[b]) / len(per_bench[b]) for b in miss}}
        append_jsonl(model_dir / "draws.jsonl", log)
        print(f"[{now()}] {tag} {arm} s={sig_str(sigma)} k={seed} ratio={st.ratio:.3f} "
              f"pert={t_pert:.1f}s gen={t_gen:.1f}s tok={ntok_total} "
              + " ".join(f"{b}={v:.2f}" for b, v in log["acc"].items()), flush=True)

        if (i + 1) % ecfg["check_every"] == 0 or i == len(todo) - 1:
            ver = noiser.verify_restored()
            re_out = [t for t, _, _ in eng.generate(chk_prompts, chk_mt)]
            same = sum(a == b for a, b in zip(re_out, chk_ref))
            chk = {"time": now(), "after_draw": i + 1, "restore_ok": ver["ok"], "tensors": ver["checked"],
                   "sigma0_recheck_identical": same, "n": len(chk_ref)}
            append_jsonl(model_dir / "checks.jsonl", chk)
            print(f"[{now()}] CHECK restore_ok={ver['ok']} recheck_identical={same}/{len(chk_ref)}", flush=True)
            if not ver["ok"]:
                raise RuntimeError("weights did not restore exactly; aborting model")

    print(f"[{now()}] {tag} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-data")
    m = sub.add_parser("model")
    m.add_argument("tag")
    m.add_argument("--config", default="configs/v1.yaml")
    m.add_argument("--smoke", action="store_true")
    m.add_argument("--limit", type=int)
    m.add_argument("--out", default=None)
    m.add_argument("--arms", default=None)
    m.add_argument("--phase2-fine", action="store_true")
    m.add_argument("--fine-range", default=None, help="lo,hi sigma for --phase2-fine")
    m.add_argument("--max-draws", type=int)
    a = ap.parse_args()

    if a.cmd == "build-data":
        evals.build_datasets(ROOT / "data")
        return
    cfg = yaml.safe_load(open(ROOT / a.config))
    limit = a.limit or (10 if a.smoke else None)
    out = Path(a.out) if a.out else ROOT / ("results_smoke/raw" if a.smoke else "results/raw")
    fr = tuple(float(x) for x in a.fine_range.split(",")) if a.fine_range else None
    arms = a.arms.split(",") if a.arms else None
    run_model(cfg, a.tag, out, ROOT / "data", smoke=a.smoke, limit=limit,
              phase2_fine=a.phase2_fine, fine_range=fr, arm_filter=arms, max_draws=a.max_draws)


if __name__ == "__main__":
    main()
