"""LongBench (English QA): questions over real long documents. Official F1 score, 0-100."""

from benchmarks.official import longbench_eval

KIND = "answer"


def prompt(case):
    """The official prompt, split into context and question; it already ends with 'Answer:'."""
    return case["context"], case["question"], ""


def max_tokens(case):
    return int(case["metadata"]["max_new_tokens"])  # official answer length per dataset


def score(case, prediction):
    """Best F1 over the reference answers, as LongBench's eval.py scores one prediction."""
    metric = longbench_eval.dataset2metric[case["task"]]
    classes = case["metadata"].get("all_classes")
    return 100.0 * max(metric(prediction, ref, all_classes=classes) for ref in case["references"])
