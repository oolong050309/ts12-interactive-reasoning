"""Deterministic small functional test on the same airport-level splits."""

from collections import Counter


def pilot_subset(rows, per_kind):
    chosen = []
    counts = Counter()
    for row in rows:
        k = row["kind"]
        if counts[k] < per_kind:
            chosen.append(row)
            counts[k] += 1
    return chosen
