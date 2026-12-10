"""Packed versions of the uniform and selective methods: the same numbers as the fake ones, really stored small.

After conversion `convert.stored_bytes` holds the bytes the context's cache takes (all layers, K and V).
"""

import importlib

from methods.selective import bits_per_number, top_tokens
from packed.store import PackedStore


def packed_uniform(bits, group_size=64):
    def convert(cache, ops):
        lib = importlib.import_module(ops.PACKED)
        stores = [PackedStore(lib, k, v, bits, group_size) for k, v in ops.layers(cache)]
        _install(cache, lib, stores, convert)

    convert.bits = bits + 32 / group_size
    return convert


def packed_selective(pick, frac, high=8, low=2, group_size=64):
    def convert(cache, ops):
        lib = importlib.import_module(ops.PACKED)
        stores = [
            PackedStore(lib, k, v, low, group_size, keep=top_tokens(pick(i, k, v, ops), frac), high=high)
            for i, (k, v) in enumerate(ops.layers(cache))
        ]
        _install(cache, lib, stores, convert)

    convert.bits = bits_per_number(frac, high, low, group_size)
    return convert


def _install(cache, lib, stores, convert):
    for i, store in enumerate(stores):
        lib.install(cache, i, store)
    convert.stored_bytes = sum(s.nbytes() for s in stores)
