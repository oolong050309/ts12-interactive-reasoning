"""Offline, paired SFT/STaR scoring from raw generations. No GPU required."""

import argparse
import json
from pathlib import Path

from common import assess, read_jsonl
from journal import save, write
from prepare import DATA, prepare
from subset import pilot_subset


def score(rows, transcripts):
    if len(rows) != len(transcripts):
        raise ValueError("评测缺少样本或含额外样本")
    outcomes = []
    for row, log in zip(rows, transcripts):
        if row["id"] != log["id"]:
            raise ValueError("测试集顺序或样本 ID 不一致")
        first = assess(log["first_raw"], row)
        review = assess(log["review_raw"], row)
        outcomes.append(
            dict(
                kind=row["kind"],
                first=first["exact"],
                review=review["exact"],
                check=review["proof_exact"],
                top=review["top_correct"],
            )
        )
    return outcomes


def counts(results):
    first = sum(x["first"] for x in results)
    review = sum(x["review"] for x in results)
    fixed = sum(not x["first"] and x["review"] for x in results)
    broken = sum(x["first"] and not x["review"] for x in results)
    n = len(results)
    return dict(
        n=n,
        first=first,
        review=review,
        fixed=fixed,
        broken=broken,
        initial_accuracy=first / n,
        final_accuracy=review / n,
        correction_rate=fixed / (n - first) if n > first else None,
        regression_rate=broken / first if first else None,
        net=review - first,
        review_top=sum(x["top"] for x in results),
        review_check=sum(x["check"] for x in results),
    )


def ratio(num, den):
    return f"{num}/{den} ({num / den:.2%})" if den else "—"


def report(folder, rows, rounds):
    names = ["sft", f"round-{rounds}"]
    paired = [score(rows, read_jsonl(folder / f"eval-{name}.jsonl")) for name in names]
    summary = {}
    lines = [
        "# Qwen2.5-7B-Instruct INT8 推理对照",
        "小样本功能测试，结果不代表全量准确率。" if len(rows) < 4005 else "全量测试，共 4,005 条。",
        "",
        "五个分钟数、材料引用、首位类别均正确才判为正确。两版分别复核自己的首答。无适用分母时显示横线。",
        "",
        "|版本|首答正确|错改对|对改错|复核正确|净变化|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    kinds = sorted({r["kind"] for r in rows})
    for name, outcomes in zip(names, paired):
        group = counts(outcomes)
        group["by_kind"] = {k: counts([x for x in outcomes if x["kind"] == k]) for k in kinds}
        summary[name] = group
        n, first = group["n"], group["first"]
        lines.append(
            f"|{name}|{ratio(first, n)}|{ratio(group['fixed'], n - first)}|"
            f"{ratio(group['broken'], first)}|{ratio(group['review'], n)}|{group['net']:+d}|"
        )
    both = [(a, b) for a, b in zip(*paired) if not a["first"] and not b["first"]]
    summary["common_errors"] = dict(
        n=len(both), sft=sum(a["review"] for a, b in both), star=sum(b["review"] for a, b in both)
    )
    lines.extend(
        [
            "",
            f"共同首答错误 {len(both)} 条，SFT 改对 {summary['common_errors']['sft']} 条，"
            f"STaR 改对 {summary['common_errors']['star']} 条。",
            "",
            "|业务类型|SFT 复核正确|STaR 复核正确|",
            "|---|---:|---:|",
        ]
    )
    for kind in kinds:
        scores = [summary[name]["by_kind"][kind] for name in names]
        lines.append("|" + kind + "|" + "|".join(ratio(s["review"], s["n"]) for s in scores) + "|")
    lines += [
        "",
        "|版本|训练候选|无提示通过|重试通过|实际训练样本|更新步数|验证样本|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i in range(rounds + 1):
        name = f"round-{i}" if i else "sft"
        meta = json.loads((folder / name / "training.json").read_text(encoding="utf-8-sig"))
        stats = (
            json.loads((folder / name / "stats.json").read_text(encoding="utf-8-sig")) if i else None
        )
        candidates = stats["candidates"] if stats else meta["distinct"]
        direct = stats["direct"]["accepted"] if stats else "—"
        retry = stats["hint"]["accepted"] if stats else "—"
        lines.append(
            f"|{name}|{candidates}|{direct}|{retry}|{meta['distinct']}|"
            f"{meta['optimizer_steps']}|{meta['validation']['cases']}|"
        )
    lines += ["", "同一训练候选集，训练目标、最终合格样本和总算力不同。此表用于比较两个完整方案。"]
    save(folder / "summary.json", summary)
    write(folder / "comparison.md", "\n".join(lines) + "\n")
    print("\n".join(lines[:7]))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/full"))
    folder = parser.parse_args().out
    prepare(verify=True)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
    rows = read_jsonl(DATA / "test.jsonl")
    if cfg.get("pilot"):
        rows = pilot_subset(rows, 1)
    report(folder, rows, cfg["rounds"])
