"""Picker: tokens the model attends to most.

Scored by the queries of the last context tokens (the runner records them during prefill
into ops.QUERIES), causal within that window, summed over the query heads of each KV head.
"""


def attention(layer, k, v, ops):
    return ops.attention_scores(ops.QUERIES[layer], k)
