"""Protected window: what happens to tokens added after the context (the question, then the answer).

Each new token is rounded to `bits` (8) as it is stored. The newest `tokens` (512) stay at that
precision; once more are added, the oldest fall back to the method's low bits. Context tokens are
never touched here. Called by uniform and selective right after they convert the context.
"""

WINDOW_TOKENS = 512
WINDOW_BITS = 8


def protect(cache, ops, low_bits, group_size, tokens=WINDOW_TOKENS, bits=WINDOW_BITS):
    n_context = ops.length(cache, 0)
    for i in range(ops.n_layers(cache)):
        ops.wrap_append(cache, i, _hook(cache, ops, i, n_context, low_bits, group_size, tokens, bits))


def _hook(cache, ops, i, n_context, low_bits, group_size, tokens, bits):
    def hook(store, k, v):
        store(ops.fake_quantize(k, bits, group_size), ops.fake_quantize(v, bits, group_size))
        now = ops.length(cache, i)
        start, end = max(n_context, now - k.shape[2] - tokens), now - tokens  # tokens that just left the window
        if end > start:
            old_k, old_v = ops.get_tokens(cache, i, start, end)
            ops.set_tokens(
                cache, i, start, ops.fake_quantize(old_k, low_bits, group_size), ops.fake_quantize(old_v, low_bits, group_size)
            )
        return ops.get_tokens(cache, i, 0, now)

    return hook
