"""Picker: tokens that low-bit rounding damages most (relative squared error of K plus V)."""

import numpy as np


def residual(layer, k, v, ops, low=2, group_size=64):
    total = 0
    for x in (k, v):
        orig = ops.to_numpy(x)[0]  # [kv_heads, tokens, head_dim]
        err = ((orig - ops.to_numpy(ops.fake_quantize(x, low, group_size))[0]) ** 2).sum(-1)
        norm = (orig**2).sum(-1).mean(-1, keepdims=True)  # per head, so K and V weigh equally
        total = total + err / np.maximum(norm, 1e-12)
    return total
