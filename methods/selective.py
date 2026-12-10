"""Selective: per layer and KV head, a fraction of tokens kept at high bits, the rest at low bits.

`pick(layer, keys, values, ops)` returns numpy scores [kv_heads, tokens]; the highest are kept.
Pickers: methods.residual, methods.attention, methods.sinks_recency, methods.random_pick.
"""

import numpy as np

from methods.window import protect


def selective(pick, frac, high=8, low=2, group_size=64):
    def convert(cache, ops):
        for i, (k, v) in enumerate(ops.layers(cache)):
            scores = pick(i, k, v, ops)
            n_keep = max(1, round(frac * scores.shape[-1]))
            keep = np.zeros(scores.shape, dtype=bool)
            np.put_along_axis(keep, np.argsort(-scores, axis=-1)[:, :n_keep], True, axis=-1)
            k2 = ops.where(keep, ops.fake_quantize(k, high, group_size), ops.fake_quantize(k, low, group_size))
            v2 = ops.where(keep, ops.fake_quantize(v, high, group_size), ops.fake_quantize(v, low, group_size))
            ops.set_layer(cache, i, k2, v2)
        protect(cache, ops, low, group_size)

    # bits per number: kept tokens at high, the rest at low, each plus a BF16 scale and bias per group,
    # plus a 16-bit position per kept token and head, shared by its K and V (2 x 128 numbers)
    meta = 32 / group_size
    convert.bits = frac * (high + meta) + (1 - frac) * (low + meta) + frac * 16 / 256
    return convert
