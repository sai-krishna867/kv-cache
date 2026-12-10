"""Picker: the first few tokens (attention sinks), then the most recent ones; same for every head."""

import numpy as np


def sinks_recency(layer, k, v, ops, sinks=4):
    heads, t = k.shape[1], k.shape[2]
    score = np.arange(t, dtype=np.float64)
    score[:sinks] = t + 1  # sinks first, then the latest tokens
    return np.broadcast_to(score, (heads, t)).copy()
