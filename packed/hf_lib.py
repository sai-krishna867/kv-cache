"""PyTorch side of the packed store. Codes are bit-packed: every 8 codes of `bits` bits fill `bits` bytes."""

import numpy as np
import torch
from transformers.cache_utils import DynamicLayer

from ops.hf_ops import fake_quantize, quantize, rebuild  # noqa: F401  (fake_quantize used by packed.store)


def pack(x, bits, group_size):
    q, scale, bias = quantize(x, bits, group_size)
    eights = q.reshape(-1, 8).long()  # head_dim is a multiple of 8
    word = (eights << (torch.arange(8, device=q.device) * bits)).sum(-1)  # 8 codes side by side
    codes = torch.stack([(word >> (8 * b)) & 255 for b in range(bits)], -1).to(torch.uint8)
    return {"codes": codes, "scale": scale, "bias": bias, "bits": bits, "q_shape": q.shape, "shape": x.shape}


def unpack(p):
    """Same arithmetic as ops.hf_ops.fake_quantize."""
    bits, codes = p["bits"], p["codes"].long()
    word = (codes << (torch.arange(bits, device=codes.device) * 8)).sum(-1)
    q = (word[:, None] >> (torch.arange(8, device=codes.device) * bits)) & (2**bits - 1)
    return rebuild(q.reshape(p["q_shape"]), p["scale"], p["bias"], p["shape"])


def arrays(p):
    return [p["codes"], p["scale"], p["bias"]]


def nbytes(a):
    return a.numel() * a.element_size()


def materialize(items):
    pass  # PyTorch runs eagerly


def cat(xs):
    return torch.cat(xs, dim=2)


def _spread(index, x):
    index = index.long()[None, :, :, None]
    return index.expand(x.shape[0], -1, -1, x.shape[3])


def gather(x, index):
    """Tokens at the given positions per KV head; index [kv_heads, n]."""
    return x.gather(2, _spread(index, x))


def to_index(keep, x):
    return torch.from_numpy(keep.astype(np.int16)).to(x.device)  # 16-bit positions (contexts < 32K tokens)


def complement(index, total):
    """Positions not in index, in order, per KV head."""
    marks = torch.zeros(index.shape[0], total, dtype=torch.long, device=index.device).scatter(1, index.long(), 1)
    return torch.argsort(marks * total + torch.arange(total, device=index.device)[None], dim=1)[:, : total - index.shape[1]]


def arg_order(first, second):
    """For tokens stored as [first positions..., second positions...]: where each position 0, 1, 2... sits."""
    return torch.argsort(torch.cat([first.long(), second.long()], dim=1), dim=1)


class PackedLayer(DynamicLayer):
    """transformers cache layer whose storage is a PackedStore."""

    def __init__(self, store):
        super().__init__()
        self.store, self.is_initialized = store, True

    def update(self, keys, values, *args, **kwargs):
        return self.store.append(keys, values)

    def get_seq_length(self):
        return self.store.length


def install(cache, i, store):
    cache.layers[i] = PackedLayer(store)
