"""Picker: random tokens, seeded per layer (the control)."""

import numpy as np


def random_pick(layer, k, v, ops, seed=0):
    return np.random.default_rng([seed, layer]).random((k.shape[1], k.shape[2]))
