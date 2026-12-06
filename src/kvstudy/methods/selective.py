"""Selective precision, simulated: selected context tokens at high_bits, the rest at low_bits.

Selection (methods/selectors.py) is per layer and KV head and shared by K and V.
Groups run along the head dimension, so each token is quantized independently
and mixing precisions per token is exact for the format.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np

from kvstudy.backends.mlx import Arch
from kvstudy.methods.selectors import CacheView, select_tokens
from kvstudy.methods.uniform import (
    ProtectedWindowCache,
    bytes_per_token,
    fake_quantize,
    verify_fake_quantized,
)


def index_bytes(n_context: int) -> int:
    """Bytes per stored position index: uint16 while positions fit, else uint32."""
    return 2 if n_context <= 2**16 else 4


def context_bytes(arch: Arch, n_context: int, n_high: int, high_bits: int, low_bits: int, group_size: int) -> int:
    """Context cache bytes with n_high tokens per layer and KV head at high_bits.

    Counts packed payload, per-group scales and biases at each precision, and one
    position index per high-precision token per layer and head (shared by K and V).
    Every head holds the same number of high tokens, so there is no padding.
    """
    per_head = arch.num_kv_heads * arch.num_layers
    return (
        n_high * bytes_per_token(arch, high_bits, high_bits, group_size)
        + (n_context - n_high) * bytes_per_token(arch, low_bits, low_bits, group_size)
        + n_high * index_bytes(n_context) * per_head
    )


def _verify(original: mx.array, converted: mx.array, mask: np.ndarray, cfg: Any) -> None:
    """Head 0 of a layer: selected tokens hold high_bits, the others low_bits."""
    for selected, bits in ((True, cfg.high_bits), (False, cfg.low_bits)):
        idx = mx.array(np.flatnonzero(mask[0] == selected).astype(np.int32))
        if idx.size:
            verify_fake_quantized(original[:, :1, idx, :], converted[:, :1, idx, :], bits, cfg.group_size)


class SelectiveMethod:
    def __init__(self, method_cfg: Any, protocol: Any) -> None:
        self.cfg = method_cfg
        self.window = protocol.protected_window

    def _resolve(self, n, arch):
        """Largest integer high-token quota under the declared context-byte budget.

        All affine metadata and high-token indices count. Token rounding leaves
        a reported slack; infeasible budgets are errors, never default fractions.
        """
        cfg = self.cfg
        target = getattr(cfg, "target_effective_bits", None)
        if target is None:
            self.last_metadata = {"high_fraction_configured": cfg.high_fraction}
            return cfg
        import math
        elements = n * arch.num_layers * arch.num_kv_heads * arch.head_dim * 2
        budget = math.floor(target * elements / 8)
        base = context_bytes(arch, n, 0, cfg.high_bits, cfg.low_bits, cfg.group_size)
        increment = context_bytes(arch, n, 1, cfg.high_bits, cfg.low_bits, cfg.group_size) - base
        k = min(n, (budget - base) // increment)
        minimum = min(n, cfg.sink_tokens) if cfg.selector == "sinks_recency" else 0
        if k < minimum:
            raise ValueError(f"{cfg.id}: target {target} bits cannot fit low storage and required sinks")
        from types import SimpleNamespace
        fields = cfg.model_dump() if hasattr(cfg, "model_dump") else vars(cfg)
        resolved = SimpleNamespace(**{**fields, "high_fraction": k / n})
        self.last_metadata = {"target_effective_bits": target, "target_context_bytes": budget,
                              "budget_slack_bytes": budget - base - k * increment}
        return resolved

    def apply(self, cache: list[Any], arch: Arch):
        from kvstudy.methods.base import MethodReport

        cfg = self.cfg
        n = cache[0].offset
        view = CacheView(
            keys=[c.keys[..., : c.offset, :] for c in cache], values=[c.values[..., : c.offset, :] for c in cache]
        )
        cfg = self._resolve(view.n_tokens, arch)
        masks = select_tokens(view, cfg)
        n_high = int(masks[0][0].sum())
        layer_bytes = context_bytes(arch, n, n_high, cfg.high_bits, cfg.low_bits, cfg.group_size) // arch.num_layers
        for i, (k, v, mask) in enumerate(zip(view.keys, view.values, masks)):
            sel = mx.array(mask)[None, :, :, None]
            out = []
            for x in (k, v):
                high = fake_quantize(x, cfg.high_bits, cfg.group_size)
                out.append(mx.where(sel, high, fake_quantize(x, cfg.low_bits, cfg.group_size)))
            if i == 0:
                _verify(k, out[0], mask, cfg)
                _verify(v, out[1], mask, cfg)
            pc = ProtectedWindowCache(
                out[0], out[1], cfg.low_bits, cfg.low_bits, cfg.group_size, self.window.tokens, self.window.precision_bits
            )
            pc.context_bytes = layer_bytes
            cache[i] = pc
        mx.eval([c.state for c in cache])
        report_bytes = self.estimate_bytes(cache, arch)
        elements = n * arch.num_layers * arch.num_kv_heads * arch.head_dim * 2
        return MethodReport(
            cache_bytes_estimated=report_bytes,
            label="analytic_affine_simulated",
            metadata={
                "selector": cfg.selector,
                "high_fraction_configured": cfg.high_fraction,
                "high_fraction_realized": n_high / n,
                "n_high_tokens_per_head": n_high,
                "effective_bits_context": report_bytes * 8 / elements,
            },
        )

    def estimate_bytes(self, cache: list[Any], arch: Arch) -> int:
        """Context bytes as selected, plus demoted tokens at low_bits and the protected window."""
        c = cache[0]
        if any((x.window_start, x.offset) != (c.window_start, c.offset) for x in cache):
            raise AssertionError("layers disagree on cache layout")
        g = self.cfg.group_size
        low = bytes_per_token(arch, self.cfg.low_bits, self.cfg.low_bits, g)
        win = bytes_per_token(arch, self.window.precision_bits, self.window.precision_bits, g)
        return sum(x.context_bytes for x in cache) + (c.window_start - c.n_context) * low + c.n_window * win

    def convert_real(self, cache: list[Any], arch: Arch) -> list[Any]:
        """systems_real: gather each head's high and low tokens into separately packed segments."""
        from kvstudy.methods.packed import PackedCache, Segment, install, quantize

        install()
        cfg, packed = self.cfg, []
        view = CacheView(
            keys=[c.keys[..., : c.offset, :] for c in cache], values=[c.values[..., : c.offset, :] for c in cache]
        )
        cfg = self._resolve(view.n_tokens, arch)
        masks = select_tokens(view, cfg)
        n = view.n_tokens
        dtype = mx.uint16 if index_bytes(n) == 2 else mx.uint32
        for k, v, mask in zip(view.keys, view.values, masks):
            order = np.argsort(~mask, axis=-1, kind="stable")  # each head: high positions, then low, ascending
            n_high = int(mask[0].sum())
            idx = mx.array(order.astype(np.int32))[None, :, :, None]
            segs = []
            for part, bits in ((idx[:, :, :n_high], cfg.high_bits), (idx[:, :, n_high:], cfg.low_bits)):
                pk, pv = mx.take_along_axis(k, part, axis=2), mx.take_along_axis(v, part, axis=2)
                segs.append(Segment(bits, bits, quantize(pk, bits, cfg.group_size), quantize(pv, bits, cfg.group_size), n_context=part.shape[2]))
            index = idx[:, :, :n_high, 0].astype(dtype)
            packed.append(
                PackedCache(segs, 1, cfg.group_size, self.window.tokens, self.window.precision_bits, n, index=index)
            )
        mx.eval([c.state for c in packed])
        actual = sum(c.nbytes() for c in packed)
        expected = context_bytes(arch, n, n_high, cfg.high_bits, cfg.low_bits, cfg.group_size)
        if actual != expected:
            raise AssertionError(f"packed bytes {actual} != declared layout {expected}")
        self.last_metadata.update(high_fraction_realized=n_high / n, n_high_tokens_per_head=n_high,
                                  effective_bits_context=actual * 8 / (n * arch.num_layers * arch.num_kv_heads * arch.head_dim * 2))
        return packed
