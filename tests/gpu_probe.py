"""GPU probe (run on the pod): does in-place weight editing reach vLLM's generation path?

python -m tests.gpu_probe Qwen/Qwen2.5-0.5B-Instruct
Checks: model reachable; sigma=1e-2 noise changes outputs; restore gives identical outputs;
same draw twice gives identical outputs (determinism); timing of perturb/restore.
"""
import sys
import time

import yaml

from src.noise import WeightNoiser, draw_seed
from src.run import Engine

hf = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
cfg = yaml.safe_load(open("configs/v1.yaml"))
eng = Engine(hf, cfg["engine"])
print("model class:", type(eng.model).__name__)
params = list(eng.model.named_parameters())
print("n tensors:", len(params), "first:", params[0][0], tuple(params[0][1].shape), params[0][1].dtype, params[0][1].device)
nz = WeightNoiser(params)
print("n params noised:", nz.n_params, "dedup tensors:", len(nz.params))

msgs = [[{"role": "system", "content": "You are a helpful assistant."},
         {"role": "user", "content": q}] for q in
        ["What is 17*23? Answer with the number only.", "Name the capital of France.",
         "Write one sentence about the sea.", "What is 2+2?"]]
prompts = [eng.render(m) for m in msgs]


def gen():
    return [t for t, _, _ in eng.generate(prompts, [40] * len(prompts))]


base = gen()
print("BASE:", [b[:60] for b in base])
for s in (1e-3, 1e-2, 3e-2):
    t = time.time(); st = nz.perturb(s, draw_seed(hf, s, 0)); tp = time.time() - t
    out = gen()
    changed = sum(a != b for a, b in zip(out, base))
    print(f"sigma={s}: perturb {tp:.2f}s ratio={st.ratio:.4f} unchanged={st.frac_unchanged:.3f} "
          f"outputs changed {changed}/4 :: {[o[:50] for o in out]}")
    if s == 1e-2:
        out_again = None
    t = time.time(); nz.restore(); tr = time.time() - t
    after = gen()
    print(f"  restore {tr:.2f}s, identical to base after restore: {after == base}, verify={nz.verify_restored()['ok']}")
# determinism of the same draw
nz.perturb(1e-2, draw_seed(hf, 1e-2, 0)); o1 = gen(); nz.restore()
nz.perturb(1e-2, draw_seed(hf, 1e-2, 0)); o2 = gen(); nz.restore()
print("same draw twice identical:", o1 == o2)
st = nz.perturb(1e-4, draw_seed(hf, 1e-4, 0), measure_bf16_native=True); nz.restore()
print(f"sigma=1e-4: ratio fp32-path={st.ratio:.4f} bf16-native={st.ratio_bf16_native:.4f} unchanged={st.frac_unchanged:.3f}")
