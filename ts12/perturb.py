"""Training-only corruptions of the four TS fields, seeded per source case."""
from itertools import combinations
from random import Random

from common import proof
from core import FIELDS, compact, leaders
from protocol import reference


def _single(values, old, rng, *, records=None):
    """Copy a stale cell when present, otherwise omit or misread a single entry."""
    result = list(values)
    stale = [i for i, x in enumerate(old) if x != values[i]]
    if stale:
        i = rng.choice(stale)
        result[i] = old[i]
        return result
    i = rng.randrange(len(values))
    value = values[i]
    if value is None:
        # Mistaking an unreported value for a reported zero also invites a false citation.
        result[i] = 0 if records is None else rng.randint(1, records)
    elif records is not None:
        result[i] = rng.choice([None] + [j for j in range(1, records + 1) if j != value])
    else:
        # Copy a different column, slip one decimal place, or leave this cell blank.
        choices = [x for x in values if x != value and x is not None]
        result[i] = rng.choice(choices + [None, value // 10 if value else 1])
    return result


def _swap(values, rng, fallback):
    """Two mismatches, including for uniform lists such as an unreported month."""
    result = list(values)
    pairs = [(i, j) for i, j in combinations(range(len(values)), 2) if values[i] != values[j]]
    if pairs:
        i, j = rng.choice(pairs)
        result[i], result[j] = result[j], result[i]
    else:
        i, j = rng.sample(range(len(values)), 2)
        result[i] = result[j] = fallback if values[i] is None else None
    return result


def _comparison(minutes, check, rng):
    """Omit, insert or replace a rank or a missing-category index."""
    if check[0] is None:
        reported = [i for i, n in enumerate(minutes, 1) if n is not None]
        options = [check[:-1], proof([n or 0 for n in minutes])]
        if reported:
            index = rng.choice(reported)
            options.extend([[None, index], [None, *sorted(check[1:] + [index])]])
        else:
            options.append([None, rng.choice(check[1:])])
    else:
        first, second = check
        third = sorted(minutes, reverse=True)[2]
        options = [[first], [first, second, third], [second, first],
                   [first, first], [first, third]]
    return rng.choice([x for x in options if x != check])


def _rank_errors(gold, case, rng):
    """Return an isolated conclusion error and a second, coupled comparison error."""
    top, minutes = gold["top"], gold["minutes"]
    order = sorted(range(1, 6), key=lambda i: minutes[i - 1] or 0, reverse=True)
    first, second = order[:2]
    high, low = (minutes[i - 1] or 0 for i in (first, second))
    if not top:
        # Ignore the reporting gap, or count zero as a positive maximum.
        claimed = [first] if high else [rng.choice(order)]
        return claimed, ([high, low] if None in minutes else [0]), claimed
    if len(top) > 1:
        # Drop a tied leader, as when comparing only the first occurrence of max.
        return top[:-1], [high], [rng.choice(top)]
    suggested = [i for i, name in enumerate(FIELDS, 1)
                 if name in case.get("feedback", "") and i not in top]
    tie = sorted([first, second])
    wrong = suggested or rng.choice([[], [second], tie])
    if rng.randrange(2):
        return wrong, [low, high], [second]
    return wrong, [high, high], tie


def _with_evidence(minutes, refs):
    """Carry a misread source through the subsequent comparison and ranking."""
    return dict(minutes=minutes, refs=refs, check=proof(minutes), top=leaders(minutes))


def perturbations(row, seed):
    """Yield the exact reference, then nine different wrong drafts in fixed slots.

    Separate errors in one field from those propagated through several fields.
    Field sets and differing cell counts make the drafts distinct without retries.
    """
    rng = Random(f"{seed}:{row['id']}")
    case, gold = row["case"], reference(row, True)
    m, r = gold["minutes"], gold["refs"]
    old = case.get("previous") or gold
    n = len(case["records"])
    yield compact(gold)
    yield compact(dict(gold, minutes=_single(m, old["minutes"], rng)))
    yield compact(dict(gold, refs=_single(r, old["refs"], rng, records=n)))
    yield compact(dict(gold, check=_comparison(m, gold["check"], rng)))
    wrong_top, wrong_check, wrong_leaders = _rank_errors(gold, case, rng)
    yield compact(dict(gold, top=wrong_top))
    yield compact(dict(gold, refs=_swap(r, rng, 1)))

    # Use the actual superseded report, including its original source indices.
    # Otherwise simulate assigning a number and its citation to the wrong cause.
    if old["minutes"] != m and old["refs"] != r:
        yield compact(_with_evidence(old["minutes"], old["refs"]))
    else:
        pairs = [(i, j) for i, j in combinations(range(5), 2) if m[i] != m[j] and r[i] != r[j]]
        values, refs = list(m), list(r)
        if pairs:
            i, j = rng.choice(pairs)
            values[i], values[j] = values[j], values[i]
            refs[i], refs[j] = refs[j], refs[i]
        else:
            i = rng.randrange(5)
            values[i], refs[i] = (0, 1) if m[i] is None else (None, None)
        yield compact(_with_evidence(values, refs))

    # Change a value and its downstream comparison while leaving citations intact.
    if old["refs"] == r and proof(old["minutes"]) != gold["check"]:
        values = old["minutes"]
    elif None in m:
        values = [x or 0 for x in m]
    else:
        values = list(m)
        values[rng.randrange(5)] = None
    yield compact(_with_evidence(values, r))
    yield compact(dict(gold, check=wrong_check, top=wrong_leaders))

    # A shortened array is a rare structural error. Most drafts are well formed.
    if rng.randrange(4) == 0:
        key = rng.choice(["minutes", "refs"])
        shortened = list(gold[key])
        shortened.pop(rng.randrange(5))
        yield compact({**gold, key: shortened})
    else:
        yield compact(dict(gold, minutes=_swap(m, rng, 0)))
