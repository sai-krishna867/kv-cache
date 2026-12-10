"""MLX side of the packed store: mx.quantize already packs the codes into 32-bit words."""

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from ops.mlx_ops import fake_quantize  # noqa: F401  (used by packed.store for the 8-bit window)


def pack(x, bits, group_size):
    w, scales, biases = mx.quantize(x, group_size=group_size, bits=bits)
    return {"w": w, "scales": scales, "biases": biases, "bits": bits, "group_size": group_size, "dtype": x.dtype}


def unpack(p):
    """Same arithmetic as ops.mlx_ops.fake_quantize: float32 step and bias, one rounding at the end."""
    out = mx.dequantize(p["w"], p["scales"].astype(mx.float32), p["biases"].astype(mx.float32),
                        group_size=p["group_size"], bits=p["bits"])
    return out.astype(p["dtype"])


def arrays(p):
    return [p["w"], p["scales"], p["biases"]]


def nbytes(a):
    return a.nbytes


def materialize(items):
    mx.eval(items)


def cat(xs):
    return mx.concatenate(xs, axis=2)


def _spread(index, x):
    index = mx.array(index).astype(mx.int32)[None, :, :, None]
    return mx.broadcast_to(index, (x.shape[0], index.shape[1], index.shape[2], x.shape[3]))


def gather(x, index):
    """Tokens at the given positions per KV head; index [kv_heads, n]."""
    return mx.take_along_axis(x, _spread(index, x), axis=2)


def to_index(keep, x):
    return mx.array(keep.astype(np.uint16))  # 16-bit positions, as counted in the bits formula


def complement(index, total):
    """Positions not in index, in order, per KV head."""
    marks = mx.put_along_axis(mx.zeros((index.shape[0], total), mx.int32), index.astype(mx.int32),
                              mx.ones(index.shape, mx.int32), axis=1)
    return mx.argsort(marks * total + mx.arange(total)[None], axis=1)[:, : total - index.shape[1]]


def arg_order(first, second):
    """For tokens stored as [first positions..., second positions...]: where each position 0, 1, 2... sits."""
    return mx.argsort(mx.concatenate([first.astype(mx.int32), second.astype(mx.int32)], axis=1), axis=1)


class PackedKVCache(KVCache):
    """mlx_lm cache layer whose storage is a PackedStore."""

    def __init__(self, store):
        super().__init__()
        self.store, self.offset = store, store.length

    def update_and_fetch(self, keys, values):
        self.offset += keys.shape[2]
        return self.store.append(keys, values)

    @property
    def state(self):
        return self.store.arrays()

    def empty(self):
        return False


def install(cache, i, store):
    cache[i] = PackedKVCache(store)
