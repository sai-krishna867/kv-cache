"""RULER: find hidden facts in long synthetic text. Official string-match score, 0-100."""

from benchmarks.official import ruler_eval

KIND = "answer"
MAX_TOKENS = 128


def prompt(case):
    """(context, question, answer prefix); the prefix is written after the assistant turn starts."""
    return case["context"], case["question"], case["metadata"]["answer_prefix"]


def max_tokens(case):
    return MAX_TOKENS


def score(case, prediction):
    metric = ruler_eval.TASKS[case["metadata"]["task_family"]]["metric_fn"]
    return metric([ruler_eval.postprocess_pred(prediction, {})], [case["references"]])
