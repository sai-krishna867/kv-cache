"""PG-19: book windows. Score = average NLL (nats) of the next 512 book tokens; lower is better.

No chat template: the model reads raw book tokens, then the real continuation is fed through the
compressed cache. The case file already holds the exact token ids.
"""

KIND = "continue"


def token_ids(case):
    """(context + continuation ids, where the context ends)."""
    context = case["metadata"]["context_token_ids"]
    return context + case["metadata"]["continuation_token_ids"], len(context)
