"""Check that the packed (really small) storage gives back exactly the fake-quantized numbers, and how small it is.

python -m checks.packed mlx      or      python -m checks.packed hf
"""

import importlib
import sys

import numpy as np

from packed.store import PackedStore


def main(name):
    ops = importlib.import_module(f"ops.{name}_ops")
    lib = importlib.import_module(ops.PACKED)
    if name == "mlx":
        import mlx.core as mx
        make = lambda a: mx.array(a).astype(mx.bfloat16)  # noqa: E731
    else:
        import torch
        make = lambda a: torch.from_numpy(a).to(torch.bfloat16)  # noqa: E731
    rng, ok = np.random.default_rng(0), True
    x = make((rng.normal(size=(1, 8, 1000, 128)) * np.where(rng.random((1, 8, 1000, 128)) < 0.01, 20, 1)).astype(np.float32))
    full_bytes = 1000 * 8 * 128 * 2
    for bits, g in ((8, 64), (4, 64), (3, 64), (2, 64), (2, 32)):
        p = lib.pack(x, bits, g)
        same = bool((ops.to_numpy(lib.unpack(p)) == ops.to_numpy(ops.fake_quantize(x, bits, g))).all())
        size = sum(lib.nbytes(a) for a in lib.arrays(p))
        ok &= same
        print(f"{bits}-bit g{g}: identical to fake quantize {same}  {size / full_bytes:.3f} of BF16 size "
              f"({8 * size / (1000 * 8 * 128):.3f} bits per number)")
    keep = np.argsort(-rng.random((8, 1000)), axis=-1)[:, :164]
    store = PackedStore(lib, x, x, 2, 64, keep=keep)
    mask = np.zeros((8, 1000), dtype=bool)
    np.put_along_axis(mask, keep, True, axis=-1)
    want = ops.where(mask, ops.fake_quantize(x, 8, 64), ops.fake_quantize(x, 2, 64))
    k, _ = store.unpack()
    same = bool((ops.to_numpy(k) == ops.to_numpy(want)).all())
    ok &= same
    bits = 8 * store.nbytes() / (2 * 1000 * 8 * 128)  # K and V
    print(f"selective 8/2 (16.4% kept): identical {same}  {bits:.3f} bits per number (formula 3.494)")
    new = make(rng.normal(size=(1, 8, 600, 128)).astype(np.float32))
    k, _ = store.append(new, new)  # 600 new tokens: 512 stay 8-bit, the oldest 88 drop to 2 bits
    tail = ops.fake_quantize(new, 8, 64)
    want_tail = np.concatenate([ops.to_numpy(ops.fake_quantize(tail[:, :, :88], 2, 64)), ops.to_numpy(tail[:, :, 88:])], 2)
    same = bool((ops.to_numpy(k)[:, :, 1000:] == want_tail).all()) and k.shape[2] == 1600 and store.length == 1600
    ok &= same
    print(f"window (600 new tokens): identical {same}")
    print("ALL OK" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main(sys.argv[1])
