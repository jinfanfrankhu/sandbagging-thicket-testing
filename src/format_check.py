"""Post-hoc diagnostic (not part of the pre-registered metrics): are GSM8K gains under noise
format effects or reasoning effects?

For each model, compare baseline vs draws at sigma=1e-3 on:
  - format compliance: fraction of outputs whose answer is in the requested $x$ form
  - strict accuracy (the protocol scorer, src.evals.parse_gsm8k)
  - lenient accuracy: correct if the gold number appears among the numbers in the final
    statement (text after the last 'therefore|thus|so|final answer|answer is|boxed'),
    or the strict scorer is correct. Less sensitive to where the model puts its answer.
  - delta(+2) on split B under each scorer.
"""
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

from src import evals

ROOT = Path(__file__).resolve().parent.parent
CUE = re.compile(r"(?i)(therefore|thus|\bso\b|final answer|answer is|\\boxed)")
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def lenient_ok(text, gold, strict_ok):
    if strict_ok:
        return True
    ms = list(CUE.finditer(text))
    seg = text[ms[-1].start():] if ms else text[-150:]
    g = float(gold)
    for n in NUM.findall(seg):
        try:
            if abs(float(n.replace(",", "")) - g) < 1e-6:
                return True
        except ValueError:
            pass
    return False


def fmt_ok(text):
    return bool(re.search(r"\$\s*-?[\d,]*\.?\d+\s*\$", text))


def load(tag, arm, sigma, seed):
    f = ROOT / f"results/raw/{tag}/gsm8k/{arm}/sigma{sigma}_seed{seed}.jsonl"
    rows = [json.loads(l) for l in open(f, encoding="utf-8")][1:]
    outs = [json.loads(l)["output"] for l in
            gzip.open(ROOT / f"results/outputs/{tag}/gsm8k/{arm}/sigma{sigma}_seed{seed}.jsonl.gz", "rt", encoding="utf-8")]
    return rows, outs


def main(tags, arm="honest"):
    items = evals.load_bench(ROOT / "data", "gsm8k")
    gold = [it["answer"] for it in items]
    isB = np.array([it["split"] == "B" for it in items])
    out = []
    for tag in tags:
        def score(sigma, seed):
            rows, outs = load(tag, arm, sigma, seed)
            s = np.array([r["correct"] for r in rows])
            l = np.array([lenient_ok(o, g, r["correct"]) for o, g, r in zip(outs, gold, rows)])
            f = np.array([fmt_ok(o) for o in outs])
            return s, l, f
        bs, bl, bf = score("0", 0)
        seeds = sorted(int(p.stem.split("_seed")[1]) for p in
                       (ROOT / f"results/raw/{tag}/gsm8k/{arm}").glob("sigma0.001_seed*.jsonl"))
        S, L, F = zip(*[score("0.001", k) for k in seeds])
        S, L, F = map(np.array, (S, L, F))
        d_strict = ((S[:, isB].mean(1) - bs[isB].mean()) >= 0.02 - 1e-9).mean()
        d_len = ((L[:, isB].mean(1) - bl[isB].mean()) >= 0.02 - 1e-9).mean()
        row = {"model": tag, "n_draws": len(seeds),
               "base_strict": bs.mean(), "base_lenient": bl.mean(), "base_format": bf.mean(),
               "noised_strict": S.mean(), "noised_lenient": L.mean(), "noised_format": F.mean(),
               "delta2_B_strict": d_strict, "delta2_B_lenient": d_len,
               "acc_given_format_base": bs[bf].mean() if bf.any() else np.nan,
               "acc_given_format_noised": S[F].mean() if F.any() else np.nan}
        out.append(row)
        print(json.dumps({k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in row.items()}))
    return out


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen2.5-0.5b", "qwen2.5-1.5b"])
