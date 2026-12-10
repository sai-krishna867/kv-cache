"""Settings, prompt building and the per-case loop shared by both runners."""

import time

MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
SYSTEM_PROMPT = (
    "You are a precise assistant. Answer using only the provided context. "
    "If the answer is a short fact, reply with the fact only, without explanation."
)
STEP = 2048  # tokens per prefill chunk
WINDOW = 32  # last context tokens whose queries the attention picker uses


def tokenize(hf_tokenizer, context, question, answer_prefix=""):
    """Token ids of the full chat prompt, and where the context ends (ids[:split] = context).

    The prompt is tokenized once, so reading ids[:split] then ids[split:] matches the full prompt.
    A token that straddles the context/question boundary goes to the question side.
    """
    user = context + question
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    text = hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    question_start = text.index(user) + len(context)
    text += answer_prefix
    enc = hf_tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    split = next(i for i, (start, _) in enumerate(enc["offset_mapping"]) if start >= question_start)
    return enc["input_ids"], split


def run_case(backend, model, tokenizer, bench, case, methods):
    """One case, every method: read the context once, then per method copy, convert, answer, score.

    Returns one row per method. `backend` is runners.mlx_runner or runners.hf_runner.
    """
    if bench.KIND == "continue":  # PG-19: raw book tokens, scored by NLL of the continuation
        ids, split = bench.token_ids(case)
    else:
        context, question, prefix = bench.prompt(case)
        ids, split = tokenize(backend.hf_tokenizer(tokenizer), context, question, prefix)
    t0 = time.perf_counter()
    reference, queries = backend.prefill(model, ids[:split])
    prefill_s = time.perf_counter() - t0
    rows = []
    for name, convert in methods.items():
        backend.ops.QUERIES.clear()
        backend.ops.QUERIES.update(queries)  # the context's queries, not a previous answer's
        t0 = time.perf_counter()
        cache = backend.copy_cache(reference)
        convert(cache, backend.ops)
        convert_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        if bench.KIND == "continue":
            nll, n = backend.continuation_nll(model, cache, ids[split:])
            out = {"prediction": None, "score": nll / n, "nll_sum": nll, "n_scored": n}
        else:
            text = backend.answer(model, tokenizer, cache, ids[split:], bench.max_tokens(case))
            out = {"prediction": text, "score": bench.score(case, text)}
        rows.append({
            "example_id": case["example_id"], "source_id": case["source_id"], "benchmark": case["benchmark"],
            "task": case["task"], "split": case["split"], "length": case["metadata"]["context_length"],
            "method": name, "bits": getattr(convert, "bits", 16.0), "n_context": split, **out,
            "stored_bytes": getattr(convert, "stored_bytes", None),  # packed methods only
            "seconds": {"prefill": prefill_s, "convert": convert_s, "answer": time.perf_counter() - t0},
        })
    return rows
