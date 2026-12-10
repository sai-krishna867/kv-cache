"""The few cache operations the methods need, in PyTorch. ops/mlx_ops.py has the same names in MLX.

Cache layout in both: one (keys, values) pair per layer, each [1, kv_heads, tokens, head_dim].
"""

import numpy as np
import torch

PACKED = "packed.hf_lib"  # where the real (packed) storage for this library lives
QUERIES = {}  # layer -> last context queries [1, q_heads, W, head_dim], set by runners/hf_runner after prefill


def layers(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


def set_layer(cache, i, k, v):
    cache.layers[i].keys, cache.layers[i].values = k, v


def n_layers(cache):
    return len(cache.layers)


def length(cache, i):
    return cache.layers[i].keys.shape[2]


def get_tokens(cache, i, start, end):
    layer = cache.layers[i]
    return layer.keys[..., start:end, :], layer.values[..., start:end, :]


def set_tokens(cache, i, start, k, v):
    layer, end = cache.layers[i], start + k.shape[2]
    layer.keys[..., start:end, :] = k
    layer.values[..., start:end, :] = v


def wrap_append(cache, i, hook):
    """Route new tokens for layer i through hook(store, keys, values); hook returns what the cache returns."""
    layer = cache.layers[i]
    update = layer.update
    layer.update = lambda keys, values, *args, **kwargs: hook(lambda k, v: update(k, v, *args, **kwargs), keys, values)


def fake_quantize(x, bits, group_size=64):
    """Round x to `bits` bits in groups of `group_size` along the last axis; same dtype back.

    Same algorithm as MLX's mx.quantize (affine, mlx/ops.cpp) then ops/mlx_ops.fake_quantize: per group,
    the larger-magnitude end of [min, max] is the bias (code 0) and the step is nudged so bias / step
    is whole; step and bias are kept in x's dtype; values are rebuilt in float32, rounded once.
    """
    return rebuild(*quantize(x, bits, group_size), x.shape)


def quantize(x, bits, group_size):
    """Integer codes (0 .. 2**bits - 1) per number, plus step and bias per group in x's dtype."""
    n_bins = 2**bits - 1
    w = x.float().reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
    w_min, w_max = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    if bits == 1:
        scale, bias = (w_max - w_min).clamp_min(1e-7), w_min
    else:
        scale = ((w_max - w_min) / n_bins).clamp_min(1e-7)
        side = w_min.abs() > w_max.abs()
        scale = torch.where(side, scale, -scale)
        edge = torch.where(side, w_min, w_max)
        q0 = torch.round(edge / scale)
        scale = torch.where(q0 != 0, edge / q0, scale)
        bias = torch.where(q0 == 0, torch.zeros_like(edge), edge)
    q = torch.round((w - bias) / scale).clamp(0, n_bins).to(torch.uint8)
    return q, scale.to(x.dtype), bias.to(x.dtype)  # step and bias stored in x's dtype, as MLX does


def rebuild(q, scale, bias, shape):
    """Numbers back from codes, computed in float32 and rounded to the step's dtype once."""
    return (q.float() * scale.float() + bias.float()).reshape(shape).to(scale.dtype)


def where(mask, a, b):
    """mask: numpy bool [kv_heads, tokens]; pick a where True, else b."""
    return torch.where(torch.from_numpy(mask).to(a.device)[None, :, :, None], a, b)


def to_numpy(x):
    return x.float().cpu().numpy()


def attention_scores(q, k):
    """Attention each key gets from the queries q (causal), summed per KV head -> numpy [kv_heads, tokens]."""
    q, k = q.float(), k.float()
    kv_heads, t, w = k.shape[1], k.shape[2], q.shape[2]
    q = q.reshape(kv_heads, -1, w, q.shape[-1])  # query heads grouped by the KV head they share
    logits = (q @ k[0][:, None].transpose(-1, -2)) * q.shape[-1] ** -0.5
    pos = torch.arange(t, device=k.device)
    future = pos[None, :] > (t - w + torch.arange(w, device=k.device))[:, None]
    logits = logits.masked_fill(future, float("-inf"))
    return to_numpy(torch.softmax(logits, dim=-1).sum(dim=(1, 2)))
