"""MLX runner (fast on Mac; NVIDIA via mlx[cuda]): load, read the context, copy the cache, answer or score."""

import sys

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import KVCache, make_prompt_cache

import ops.mlx_ops as ops
from runners.common import MODEL, REVISION, STEP, WINDOW


def load_model():
    model, tokenizer = load(snapshot_download(MODEL, revision=REVISION))
    record_queries(model)
    return model, tokenizer


def hf_tokenizer(tokenizer):
    return tokenizer._tokenizer


def record_queries(model):
    """Keep the last WINDOW queries of each layer (for the attention picker)."""
    module = sys.modules[type(model).__module__]
    original = module.scaled_dot_product_attention
    n_layers, calls = len(model.layers), [0]

    def patched(queries, keys, values, *args, **kwargs):
        layer = calls[0] % n_layers  # layers run in order on every forward pass
        calls[0] += 1
        old = ops.QUERIES.get(layer)
        q = queries if old is None else mx.concatenate([old, queries], axis=2)
        ops.QUERIES[layer] = q[:, :, -WINDOW:, :]
        return original(queries, keys, values, *args, **kwargs)

    module.scaled_dot_product_attention = patched


def prefill(model, ids):
    ops.QUERIES.clear()
    cache = make_prompt_cache(model)
    tokens = mx.array(ids)
    for start in range(0, len(ids), STEP):
        model(tokens[None, start : start + STEP], cache=cache)
        mx.eval([c.state for c in cache])
    return cache, dict(ops.QUERIES)


def copy_cache(cache):
    out = []
    for c in cache:
        b = KVCache()
        b.keys = mx.array(c.keys[..., : c.offset, :])
        b.values = mx.array(c.values[..., : c.offset, :])
        b.offset = c.offset
        out.append(b)
    mx.eval([b.state for b in out])
    return out


def answer(model, tokenizer, cache, question_ids, max_tokens):
    """Greedy answer; the question is fed through the cache first."""
    out = []
    for token, _ in generate_step(mx.array(question_ids), model, max_tokens=max_tokens, prompt_cache=cache):
        token = int(token)
        if token in tokenizer.eos_token_ids:
            break
        out.append(token)
    return tokenizer.decode(out)


def continuation_nll(model, cache, ids, step=256):
    """Feed ids[:-1] through the cache and sum the NLL (nats) of ids[1:].

    ids[0] is predicted by the context prefill, before conversion, so it is not scored.
    """
    tokens, total = mx.array(ids), 0.0
    for start in range(0, len(ids) - 1, step):
        stop = min(start + step, len(ids) - 1)
        logits = model(tokens[None, start:stop], cache=cache)[0].astype(mx.float32)
        target = tokens[start + 1 : stop + 1]
        nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, target[:, None], axis=-1)[:, 0]
        total += float(nll.sum())
    return total, len(ids) - 1
