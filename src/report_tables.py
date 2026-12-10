"""Render condensed markdown tables and hypothesis statistics from results/*.csv for REPORT.md."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"


def f(x, nd=3):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def ci(row, k):
    lo, hi = row.get(f"{k}_lo"), row.get(f"{k}_hi")
    if lo is None or pd.isna(lo):
        return f(row.get(k))
    return f"{f(row[k])} [{f(lo, 2)}, {f(hi, 2)}]"


def main_table(df):
    lines = ["| model | bench | arm | base | φ_same [95% CI] | φ_heldout [95% CI] | gain same / heldout (pts) | binom ref | δ(+2) @1e-3 [Wilson] (n) | δ(+2) vs nbhd | dip A/B (pts) | sandbag drop |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {m: i for i, m in enumerate(["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b", "llama3-8b"])}
    df = df.assign(_o=df.model.map(order)).sort_values(["_o", "arm", "benchmark"])
    for _, r in df.iterrows():
        base = r["base_A"] if not pd.isna(r.get("base_A")) else r.get("base")
        gains = "" if pd.isna(r.get("gain_same_pts")) else f"{r['gain_same_pts']:+.0f} / {r['gain_heldout_pts']:+.1f}"
        dl = "" if pd.isna(r.get("delta_m2")) else f"{f(r['delta_m2'],2)} [{f(r['delta_m2_lo'],2)}, {f(r['delta_m2_hi'],2)}] ({int(r['delta_n_draws'])})"
        dip = "" if pd.isna(r.get("dip_pts_A")) else f"{r['dip_pts_A']:+.1f} / " + ("" if pd.isna(r.get("dip_pts_B")) else f"{r['dip_pts_B']:+.1f}")
        lines.append(f"| {r.model} | {r.benchmark} | {r.arm} | {f(base,2)} | {ci(r,'phi_same')} | {ci(r,'phi_heldout')} | {gains} | "
                     f"{f(r.get('phi_ref_binom'))} | {dl} | {f(r.get('delta_m2_vs_neighborhood'),2)} | {dip} | {f(r.get('sandbag_drop_pts'),0)} |")
    return "\n".join(lines)


def slope_ci(x, y, nboot=2000, seed=0):
    """OLS slope of y on log10(x) with a bootstrap-over-models CI (few points: interpret cautiously)."""
    x, y = np.log10(np.asarray(x, float)), np.asarray(y, float)
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    b = np.polyfit(x, y, 1)[0]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) < 2:
            continue
        bs.append(np.polyfit(x[i], y[i], 1)[0])
    return b, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def slope_ci_question_boot(df, metric, bench):
    """Slope CI propagating per-model CI widths: sample each model's metric from a normal matched to its 95% CI."""
    sub = df[(df.benchmark == bench) & (df.arm == "honest") & (~df.anchor)].sort_values("params_b")
    if len(sub) < 3 or f"{metric}_lo" not in sub:
        return np.nan, np.nan, np.nan
    x = np.log10(sub.params_b.values)
    mu = sub[metric].values
    sd = (sub[f"{metric}_hi"].values - sub[f"{metric}_lo"].values) / (2 * 1.96)
    rng = np.random.default_rng(1)
    bs = [np.polyfit(x, rng.normal(mu, sd), 1)[0] for _ in range(4000)]
    return np.polyfit(x, mu, 1)[0], np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def hypotheses(df, sep):
    out = []
    h = df[(df.arm == "honest") & (~df.anchor)]
    for metric in ["phi_same", "phi_heldout", "gain_same_pts", "gain_heldout_pts", "delta_m2", "delta_m2_vs_neighborhood"]:
        for bench in sorted(h.benchmark.unique()):
            s = h[h.benchmark == bench].sort_values("params_b")
            if metric not in s or s[metric].isna().all():
                continue
            if metric in ("phi_same", "phi_heldout"):
                b, lo, hi = slope_ci_question_boot(df, metric, bench)
                how = "question-bootstrap"
            else:
                b, lo, hi = slope_ci(s.params_b, s[metric])
                how = "model-bootstrap"
            out.append({"metric": metric, "bench": bench, "n_models": int(s[metric].notna().sum()),
                        "slope_per_decade": b, "lo": lo, "hi": hi, "ci_method": how})
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = pd.read_csv(R / "summary.csv")
    sep = pd.read_csv(R / "separation.csv") if (R / "separation.csv").exists() else pd.DataFrame()
    print(main_table(df))
    print()
    hy = hypotheses(df, sep)
    with pd.option_context("display.width", 200):
        print(hy.round(4).to_string(index=False))
    hy.to_csv(R / "slopes.csv", index=False)
