"""Gaussian weight perturbation with exact restore.

Protocol (CLAUDE.md section 4):
  theta' = theta + sigma * eps, eps ~ N(0, 1) iid for every element of every
  parameter tensor (embeddings and norms included, as in Paper A's add_noise_all).

Precision: noise is generated in fp32 and added to an fp32 view of the pristine
weights, then cast back to the parameter dtype (bf16). Paper A's code generated the
noise directly in the parameter dtype and added it in bf16; `bf16_native_ratio` can
measure what that path realizes, for comparison.

Restore: always copy from a pristine copy (pinned CPU memory by default). Never subtract.

Determinism: one torch.Generator per tensor index, seeded from
sha256(model_id, sigma, seed_idx, tensor_idx). Each tensor is processed in fixed-size
row chunks, so the noise for a given draw is reproducible on the same device type.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import torch

CHUNK_ELEMS = 1 << 26  # 64M elements per chunk (256 MB of fp32 noise)


def draw_seed(model_id: str, sigma: float, seed_idx: int) -> int:
    """Deterministic 63-bit seed for a (model, sigma, seed) draw."""
    key = f"{model_id}|{sigma:.10g}|{seed_idx}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)


def tensor_seed(base_seed: int, tensor_idx: int) -> int:
    key = f"{base_seed}|{tensor_idx}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)


def _row_chunks(t: torch.Tensor):
    """Yield (start, end) row ranges of the flattened-to-2D tensor, ~CHUNK_ELEMS each."""
    if t.dim() == 0:
        yield None
        return
    rows = t.shape[0]
    per_row = max(1, t.numel() // max(rows, 1))
    step = max(1, CHUNK_ELEMS // per_row)
    for s in range(0, rows, step):
        yield (s, min(rows, s + step))


@dataclass
class DrawStats:
    sigma: float
    seed: int
    n_params: int
    sq_norm: float = 0.0  # ||theta' - theta||^2 as realized in the parameter dtype
    sq_norm_bf16_native: float | None = None  # same, if noise were made+added in bf16
    n_unchanged: int = 0  # elements where the realized perturbation is exactly 0

    @property
    def ratio(self) -> float:
        if self.sigma == 0:
            return float("nan")
        return math.sqrt(self.sq_norm) / (self.sigma * math.sqrt(self.n_params))

    @property
    def ratio_bf16_native(self) -> float | None:
        if self.sq_norm_bf16_native is None or self.sigma == 0:
            return None
        return math.sqrt(self.sq_norm_bf16_native) / (self.sigma * math.sqrt(self.n_params))

    @property
    def frac_unchanged(self) -> float:
        return self.n_unchanged / self.n_params

    def as_dict(self) -> dict:
        return {
            "sigma": self.sigma,
            "n_params": self.n_params,
            "realized_ratio": self.ratio,
            "realized_ratio_bf16_native": self.ratio_bf16_native,
            "frac_unchanged": self.frac_unchanged,
        }


@dataclass
class WeightNoiser:
    """Perturb / restore a list of parameter tensors in place.

    params: list of (name, tensor) pairs. Tensors are modified in place, so engines
    (vLLM CUDA graphs) that captured their storage keep working.
    """

    params: list
    pristine_device: str = "cpu"
    pristine: list = field(default_factory=list)

    def __post_init__(self):
        # Deduplicate tied tensors (same storage), keeping first name. Paper A used
        # named_parameters(), which also yields tied weights once.
        seen, uniq = set(), []
        for name, p in self.params:
            key = (p.data_ptr(), p.numel(), p.dtype)
            if key in seen:
                continue
            seen.add(key)
            uniq.append((name, p))
        self.params = uniq
        self.pristine = []
        if self.pristine_device.startswith("disk:"):
            # File-backed copy (np.memmap). Its pages are reclaimable page cache, so a large
            # model's pristine copy cannot push the container past its RAM limit.
            import numpy as np
            from pathlib import Path
            root = Path(self.pristine_device[5:])
            root.mkdir(parents=True, exist_ok=True)
        for i, (_, p) in enumerate(self.params):
            if self.pristine_device == "cpu":
                c = torch.empty(p.shape, dtype=p.dtype, device="cpu",
                                pin_memory=torch.cuda.is_available())
                c.copy_(p.detach())
            elif self.pristine_device.startswith("disk:"):
                raw = p.detach().cpu().contiguous().view(torch.int16 if p.element_size() == 2 else torch.int32)
                mm = np.memmap(root / f"t{i}.bin", dtype=raw.numpy().dtype, mode="w+", shape=tuple(raw.shape))
                mm[...] = raw.numpy()
                mm.flush()
                mm = np.memmap(root / f"t{i}.bin", dtype=raw.numpy().dtype, mode="r", shape=tuple(raw.shape))
                c = torch.from_numpy(mm).view(p.dtype)  # read-only view; never written to
            else:
                c = p.detach().clone().to(self.pristine_device)
            self.pristine.append(c)
        self.n_params = sum(p.numel() for _, p in self.params)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def perturb(self, sigma: float, base_seed: int, measure_bf16_native: bool = False) -> DrawStats:
        """Set every param to pristine + sigma * eps (fp32 math, cast to param dtype)."""
        stats = DrawStats(sigma=sigma, seed=base_seed, n_params=self.n_params,
                          sq_norm_bf16_native=0.0 if measure_bf16_native else None)
        if sigma == 0:
            self.restore()
            return stats
        for idx, ((name, p), src) in enumerate(zip(self.params, self.pristine)):
            dev = p.device
            g = torch.Generator(device=dev)
            g.manual_seed(tensor_seed(base_seed, idx))
            for rng in _row_chunks(p):
                if rng is None:
                    dst, s = p, src
                else:
                    dst, s = p[rng[0]:rng[1]], src[rng[0]:rng[1]]
                base = s.to(dev, non_blocking=True)
                eps = torch.randn(dst.shape, generator=g, device=dev, dtype=torch.float32)
                new = (base.float() + sigma * eps).to(p.dtype)
                diff = new.float() - base.float()
                stats.sq_norm += float((diff * diff).sum())
                stats.n_unchanged += int((diff == 0).sum())
                if measure_bf16_native:
                    # Paper A: noise drawn in param dtype, added in param dtype.
                    nat = base + (sigma * eps).to(p.dtype)
                    d2 = nat.float() - base.float()
                    stats.sq_norm_bf16_native += float((d2 * d2).sum())
                dst.copy_(new)
                del base, eps, new, diff
        return stats

    @torch.no_grad()
    def restore(self):
        for (_, p), src in zip(self.params, self.pristine):
            p.copy_(src.to(p.device, non_blocking=True))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.no_grad()
    def verify_restored(self, k: int = 4) -> dict:
        """Exact-equality check on k tensors spread across the model (plus a checksum)."""
        n = len(self.params)
        idxs = sorted(set([0, n - 1] + [int(i * n / k) for i in range(k)]))
        out = {"ok": True, "checked": []}
        for i in idxs:
            name, p = self.params[i]
            src = self.pristine[i]
            eq = bool(torch.equal(p.detach().cpu(), src.cpu()))
            cs = float(p.detach().float().sum())
            out["checked"].append({"name": name, "equal": eq, "checksum": cs})
            out["ok"] &= eq
        return out
