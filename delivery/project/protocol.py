"""Model-independent STaR loop and two-turn test protocol."""

from common import assess, conversation, proof
from core import compact
from journal import recorded, save, write


def reference(row, include_check=False):
    target = dict(row["gold"])
    if include_check:
        target = dict(
            minutes=target["minutes"],
            refs=target["refs"],
            check=proof(target["minutes"]),
            top=target["top"],
        )
    return target


def mine(folder, rows, generate, batch_size):
    """One direct attempt per training case, then one hinted retry for failures."""
    folder.mkdir(parents=True, exist_ok=True)
    selected = {}
    stats = {"candidates": len(rows)}
    for phase in ("direct", "hint"):
        pending = [r for r in rows if r["id"] not in selected]

        def attempt(batch):
            prompts = [
                conversation(
                    r["case"], mining=True, hint=r["gold"]["top"] if phase == "hint" else None
                )
                for r in batch
            ]
            return [{"raw": raw} for raw in generate(prompts)]

        attempts = recorded(folder / (phase + ".jsonl"), pending, batch_size, attempt, ["raw"])
        before = len(selected)
        for row, reply in zip(pending, attempts):
            score = assess(reply["raw"], row)
            if score["exact"] and score["proof_exact"]:
                # Preserve the verified answer, never carry the hint or example into training.
                selected[row["id"]] = dict(id=row["id"], phase=phase, target=score["parsed"])
        stats[phase] = {"attempts": len(attempts), "accepted": len(selected) - before}
    accepted = [selected[x["id"]] for x in rows if x["id"] in selected]
    stats["accepted"] = len(accepted)
    stats["rejected"] = len(rows) - len(accepted)
    save(folder / "stats.json", stats)
    write(folder / "accepted.jsonl", "".join(compact(r) + "\n" for r in accepted))
    if not accepted:
        raise RuntimeError("没有通过证据和比较核验的模型输出，请检查原始回复与聊天模板。")
    return [(r, selected[r["id"]]["target"]) for r in rows if r["id"] in selected]


def evaluate(path, rows, generate, batch_size):
    def turns(batch):
        first = generate([conversation(r["case"]) for r in batch])
        reviews = generate(
            [conversation(r["case"], previous_raw=raw) for r, raw in zip(batch, first)]
        )
        if len(first) != len(batch) or len(reviews) != len(batch):
            raise ValueError("复核输出不完整")
        return [dict(first_raw=x, review_raw=y) for x, y in zip(first, reviews)]

    # No access to evaluation labels or feedback between turns.
    return recorded(path, rows, batch_size, turns, ["first_raw", "review_raw"])
