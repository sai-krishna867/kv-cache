"""Explicit layer assignments; missing layers never receive a default precision."""
from dataclasses import replace
from types import SimpleNamespace

from kvstudy.methods.uniform import UniformMethod


class LayerwiseMethod:
    def __init__(self, cfg, protocol):
        self.cfg = cfg
        self.methods = [UniformMethod(SimpleNamespace(
            key_bits=p.key_bits, value_bits=p.value_bits, group_size=cfg.group_size,
        ), protocol) for p in cfg.layers]

    def _check(self, cache, arch):
        if len(cache) != arch.num_layers or len(self.methods) != arch.num_layers:
            raise ValueError(f"{self.cfg.id}: expected exactly {arch.num_layers} layer assignments")
        return replace(arch, num_layers=1)

    def apply(self, cache, arch):
        from kvstudy.methods.base import MethodReport
        one = self._check(cache, arch)
        for i, method in enumerate(self.methods):
            layer = [cache[i]]
            method.apply(layer, one)
            cache[i] = layer[0]
        return MethodReport(self.estimate_bytes(cache, arch), "analytic_affine_simulated")

    def estimate_bytes(self, cache, arch):
        one = self._check(cache, arch)
        return sum(m.estimate_bytes([c], one) for m, c in zip(self.methods, cache))

    def convert_real(self, cache, arch):
        one = self._check(cache, arch)
        return [m.convert_real([c], one)[0] for m, c in zip(self.methods, cache)]
