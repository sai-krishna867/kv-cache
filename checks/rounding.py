"""Check that MLX and PyTorch fake quantize give the same numbers, and that the error stays within one step.

python -m checks.rounding     (needs both mlx and torch installed)

Run it with MLX on CPU. MLX's own CUDA quantize kernel differs from its CPU kernel on about 0.1-0.5% of
values (one step apart; seen on an A40, 2026-12-10), so on NVIDIA this check reports CHECK even though
the PyTorch code matches MLX on CPU exactly.
"""

import mlx.core as mx
import numpy as np
import torch

from ops import hf_ops, mlx_ops


def compare(x, bits, group_size):
    a = np.array(mlx_ops.fake_quantize(mx.array(x).astype(mx.bfloat16), bits, group_size).astype(mx.float32))
    t = torch.from_numpy(x).to(torch.bfloat16)
    b = hf_ops.fake_quantize(t, bits, group_size).float().numpy()
    orig = t.float().numpy()
    groups = orig.reshape(-1, group_size)
    step = (groups.max(1) - groups.min(1)) / (2**bits - 1)
    err = np.abs(a.reshape(-1, group_size) - groups) / np.maximum(step[:, None], 1e-12)
    return float((a != b).mean()), float(np.abs(a - b).max()), float(err.max())


def main():
    rng = np.random.default_rng(0)
    data = {
        "normal": rng.normal(size=(1, 8, 512, 128)),
        "offset": rng.normal(loc=3.0, size=(1, 8, 512, 128)),  # like keys with a large mean
        "outliers": rng.normal(size=(1, 8, 512, 128)) * np.where(rng.random((1, 8, 512, 128)) < 0.01, 20, 1),
    }
    ok = True
    for name, x in data.items():
        x = x.astype(np.float32)
        for bits, group_size in ((8, 64), (4, 64), (3, 64), (2, 64), (2, 32)):
            differ, max_diff, worst = compare(x, bits, group_size)
            # rounding error should be about half a step; BF16 storage of the result can add a little
            good = differ == 0 and worst <= 1.0 + (1.0 if bits == 8 else 0.1)
            ok &= good
            print(f"{name:9} {bits}-bit g{group_size}: values differing {differ:.2%}  max diff {max_diff:.2e}  "
                  f"worst error {worst:.2f} steps  {'OK' if good else 'CHECK'}")
    print("ALL OK" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
