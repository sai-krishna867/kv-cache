"""Hugging Face runner (NVIDIA, or Mac via MPS): load, read the context, copy the cache, answer or score."""

import copy

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

import ops.hf_ops as ops
from runners.common import MODEL, REVISION, STEP, WINDOW

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def recording_sdpa(module, query, key, value, attention_mask, **kwargs):
    """Standard attention that also keeps the last WINDOW queries of each layer (for the attention picker)."""
    old = ops.QUERIES.get(module.layer_idx)
    q = query if old is None else torch.cat([old, query], dim=2)
    ops.QUERIES[module.layer_idx] = q[:, :, -WINDOW:, :]
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


AttentionInterface.register("recording_sdpa", recording_sdpa)
AttentionMaskInterface.register("recording_sdpa", sdpa_mask)  # without this the causal mask is wrong


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="recording_sdpa"
    ).to(DEVICE)
    model.eval()
    return model, tokenizer


def hf_tokenizer(tokenizer):
    return tokenizer


@torch.no_grad()
def prefill(model, ids):
    ops.QUERIES.clear()
    cache = DynamicCache()
    tokens = torch.tensor([ids], device=DEVICE)
    for start in range(0, len(ids), STEP):
        model(input_ids=tokens[:, start : start + STEP], past_key_values=cache, use_cache=True)
    return cache, dict(ops.QUERIES)


def copy_cache(cache):
    return copy.deepcopy(cache)


@torch.no_grad()
def answer(model, tokenizer, cache, question_ids, max_tokens):
    """Greedy answer; the question is fed through the cache first."""
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    x, out = torch.tensor([question_ids], device=DEVICE), []
    for _ in range(max_tokens):
        token = int(model(input_ids=x, past_key_values=cache, use_cache=True).logits[0, -1].argmax())
        if token in eos:
            break
        out.append(token)
        x = torch.tensor([[token]], device=DEVICE)
    return tokenizer.decode(out)


@torch.no_grad()
def continuation_nll(model, cache, ids, step=256):
    """Feed ids[:-1] through the cache and sum the NLL (nats) of ids[1:].

    ids[0] is predicted by the context prefill, before conversion, so it is not scored.
    """
    tokens, total = torch.tensor([ids], device=DEVICE), 0.0
    for start in range(0, len(ids) - 1, step):
        stop = min(start + step, len(ids) - 1)
        logits = model(input_ids=tokens[:, start:stop], past_key_values=cache, use_cache=True).logits[0].float()
        target = tokens[0, start + 1 : stop + 1]
        total += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum"))
    return total, len(ids) - 1
