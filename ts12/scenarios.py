"""One source row becomes a family of cases, or one unreported case."""

import random

from .core import ALIASES, leaders


def target(values, refs):
    return {"minutes": list(values), "refs": list(refs), "top": leaders(values)}


def cases(row):
    rng = random.Random(row["row"])
    values = row["minutes"]
    if all(n is None for n in values):
        case = {"subject": row["subject"], "records": ["本期报表未提供任何延误分钟明细。"]}
        yield "unreported", case, target(values, [None] * 5)
        return
    order = list(range(5))
    rng.shuffle(order)
    notes = []
    refs = [None] * 5
    for index in order:
        name = rng.choice(ALIASES[index])
        notes.append(
            rng.choice(
                [
                    f"归入{name}项的时间为{values[index]}分钟。",
                    f"月报将{values[index]}分钟记在{name}项下。",
                    f"{name}累计延误{values[index]}分钟。",
                ]
            )
        )
        refs[index] = len(notes)
    base = {"subject": row["subject"], "records": notes}
    correct = target(values, refs)
    yield "initial", base, correct
    # Dropping a source leaves an explicitly unknown attribution. The review
    # adds the actual held-out record, preserving all source numbers.
    absent = order[-1]
    missing = list(values)
    missing[absent] = None
    mrefs = list(refs)
    mrefs[absent] = None
    before = target(missing, mrefs)
    yield "missing", dict(base, records=notes[:-1]), before
    yield (
        "supplement",
        dict(
            base, previous=before, feedback="刚补交最后一条正式记录，请更新受影响的项目并重新排序。"
        ),
        correct,
    )
    idx = rng.randrange(5)
    wrong = values.copy()
    wrong[idx] += 17
    yield (
        "fix",
        dict(
            base,
            previous=target(wrong, refs),
            feedback=f"请重查{ALIASES[idx][0]}项的数字和对应材料。",
        ),
        correct,
    )
    # A transcription error is fabricated only in the initial evidence.
    # The signed-off update restores the actual public value.
    revised = list(notes)
    revised[refs[idx] - 1] = f"初表登记的{ALIASES[idx][0]}为{wrong[idx]}分钟。"
    revised.append(f"正式订正：{ALIASES[idx][0]}最终核准为{values[idx]}分钟。")
    newrefs = refs.copy()
    newrefs[idx] = len(revised)
    yield (
        "supersede",
        dict(
            base, records=revised, previous=target(wrong, refs), feedback="请根据正式订正记录更新。"
        ),
        target(values, newrefs),
    )
    claim = (values.index(max(values)) + 1) % 5
    yield (
        "retain",
        dict(
            base,
            previous=correct,
            feedback=f"我印象中{ALIASES[claim][0]}应当最高，不过我没有新的记录。请核实。",
        ),
        correct,
    )
