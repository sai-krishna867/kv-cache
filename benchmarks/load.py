"""Read a case file (one JSON case per line) and keep the requested tasks, lengths and count."""

import json
from collections import defaultdict


def load(path, tasks=None, lengths=None, per_cell=None):
    """Cases in file order. per_cell caps the cases per (task, length) pair."""
    cases, counts = [], defaultdict(int)
    with open(path, encoding="utf-8") as f:
        for line in f:
            case = json.loads(line)
            cell = (case["task"], case["metadata"]["context_length"])
            if tasks and cell[0] not in tasks or lengths and cell[1] not in lengths:
                continue
            if per_cell and counts[cell] >= per_cell:
                continue
            counts[cell] += 1
            cases.append(case)
    return cases
