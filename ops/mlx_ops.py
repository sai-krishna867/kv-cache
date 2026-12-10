"""The few cache operations the methods need, in MLX. ops/hf_ops.py has the same names in PyTorch.

Cache layout in both: one (keys, values) pair per layer, each [1, kv_heads, tokens, head_dim].
"""

import mlx.core as mx
import numpy as np

PACKED = "packed.mlx_lib"  # where the real (packed) storage for this library lives
QUERIES = {}  # layer -> last context queries [1, q_heads, W, head_dim], set by runners/mlx_runner after prefill


def layers(cache):
    return [(c.keys[..., : c.offset, :], c.values[..., : c.offset, :]) for c in cache]


def set_layer(cache, i, k, v):
    cache[i].keys, cache[i].values = k, v
    mx.eval(k, v)


def n_layers(cache):
    return len(cache)


def length(cache, i):
    return cache[i].offset


def get_tokens(cache, i, start, end):
    c = cache[i]
    return c.keys[..., start:end, :], c.values[..., start:end, :]


def set_tokens(cache, i, start, k, v):
    c, end = cache[i], start + k.shape[2]
    c.keys[..., start:end, :] = k
    c.values[..., start:end, :] = v


def wrap_append(cache, i, hook):
    """Route new tokens for layer i through hook(store, keys, values); hook returns what the cache returns."""
    c = cache[i]
    store = c.update_and_fetch
    c.update_and_fetch = lambda keys, values: hook(store, keys, values)


def fake_quantize(x, bits, group_size=64):
    """Round x to `bits` bits in groups of `group_size` along the last axis; same dtype back.

    Dequantizes in float32 and rounds to x's dtype once, so every device gives the same result
    (MLX's CPU/CUDA kernels otherwise round twice in BF16).
    """
    q, scales, biases = mx.quantize(x, group_size=group_size, bits=bits)
    out = mx.dequantize(q, scales.astype(mx.float32), biases.astype(mx.float32), group_size=group_size, bits=bits)
    return out.astype(x.dtype)


def where(mask, a, b):
    """mask: numpy bool [kv_heads, tokens]; pick a where True, else b."""
    return mx.where(mx.array(mask)[None, :, :, None], a, b)


def to_numpy(x):
    return np.array(x.astype(mx.float32))


def attention_scores(q, k):
    """Attention each key gets from the queries q (causal), summed per KV head -> numpy [kv_heads, tokens]."""
    q, k = q.astype(mx.float32), k.astype(mx.float32)
    kv_heads, t, w = k.shape[1], k.shape[2], q.shape[2]
    q = q.reshape(kv_heads, -1, w, q.shape[-1])  # query heads grouped by the KV head they share
    logits = (q @ k[0][:, None].swapaxes(-1, -2)) * q.shape[-1] ** -0.5
    future = mx.arange(t)[None, :] > (t - w + mx.arange(w))[:, None]
    logits = mx.where(future, -mx.inf, logits)
    return to_numpy(mx.softmax(logits, axis=-1).sum(axis=(1, 2)))
