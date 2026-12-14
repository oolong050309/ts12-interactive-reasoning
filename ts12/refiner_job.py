"""Train or evaluate TS12 REFINER. No action runs by default."""
import argparse
from collections import Counter
import csv
import io
from pathlib import Path
import time

from .api import read
from .refiner import NO_HINT, refine, valid_hint
from .refiner_data import HISTORY, digest, load_split, save, write
from .refiner_model import (
    ADAPTER, ROLES, check_model_dir, configuration, make_caller, new_engine, train,
)
from common import assess
from journal import exclusive, recorded


def score(rows, traces):
    """Offline only. Both initial and final predictions are already frozen."""
    if not rows or [r["id"] for r in rows] != [t["id"] for t in traces]:
        raise ValueError("评估记录与测试编号不一致")
    details = []
    for row, trace in zip(rows, traces):
        if (trace["steps"][0]["draft"] != trace["first_raw"]
                or trace["steps"][-1]["draft"] != trace["raw"]):
            raise ValueError("评估轨迹不完整")
        first = assess(trace["first_raw"], row)
        last = assess(trace["raw"], row)
        hint = trace["steps"][0]["feedback"] or ""
        item = dict(id=row["id"], kind=row["kind"], stop=trace["stop"],
                    revisions=trace["revisions"], first_hint=hint,
                    flagged=valid_hint(hint), no_hint=hint.strip() == NO_HINT)
        for stage, result in (("first", first), ("final", last)):
            item[stage] = result["exact"]
            item[stage + "_check"] = result["proof_exact"]
            item[stage + "_top"] = result["top_correct"]
            item[stage + "_all"] = result["exact"] and result["proof_exact"]
        item["fixed"] = not item["first"] and item["final"]
        item["broken"] = item["first"] and not item["final"]
        details.append(item)
    n = len(details)
    counts = {k: sum(d[k] for d in details) for k in (
        "first", "final", "first_check", "final_check", "first_top", "final_top",
        "first_all", "final_all", "fixed", "broken", "flagged", "no_hint",
    )}
    initial = counts["first"]
    summary = dict(n=n, **counts, initial_accuracy=initial / n,
                   final_accuracy=counts["final"] / n, net=counts["fixed"] - counts["broken"],
                   correction_rate=counts["fixed"] / (n - initial) if initial < n else None,
                   regression_rate=counts["broken"] / initial if initial else None,
                   flagged_correct=sum(d["first_all"] and d["flagged"] for d in details),
                   missed_errors=sum(not d["first_all"] and d["no_hint"] for d in details),
                   stops=dict(Counter(d["stop"] for d in details)))
    return summary, details


def evaluate(engine, out, rows):
    if [r["id"] for r in rows] != engine.config["ids"]["test"]:
        raise ValueError("测试题与预先固定的清单不同")
    generate = make_caller(engine, out)
    config = dict(adapters={role: digest(out / role / ADAPTER) for role in ROLES},
                  config=digest(out / "config.json"))
    logs = out / "traces.jsonl"
    bind(out / "evaluation.json", config, existing=logs.exists())
    # Only case fields and an ID for the journal leave this boundary. No labels.
    tasks = [dict(id=r["id"], case=r["case"]) for r in rows]

    def produce(batch):
        task = batch[0]
        print("REFINER", task["id"], flush=True)
        return [refine(task["case"], generate, engine.config["max_revisions"])]

    traces = recorded(logs, tasks, 1, produce, ["first_raw", "raw", "stop"])
    metrics, details = score(rows, traces)
    metrics["historical"] = read(HISTORY / "metrics.json")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(details[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(details)
    write(out / "cases.csv", "\ufeff" + buf.getvalue())
    save(out / "metrics.json", metrics)
    print(f"REFINER 首答 {metrics['first']}/{len(rows)}，最终 {metrics['final']}/{len(rows)}，"
          f"改对 {metrics['fixed']}，改错 {metrics['broken']}，净增 {metrics['net']}", flush=True)


def bind(path, expected, *, existing):
    if path.exists():
        if read(path) != expected:
            raise ValueError(f"{path} 与当前配置不一致，请使用新的 --out 目录")
    elif existing:
        raise ValueError(f"缺少 {path}，不能复用既有结果")
    else:
        save(path, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "evaluate", "run"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("repro/refiner"))
    args = parser.parse_args()
    if args.action != "check" and not args.model_dir:
        parser.error("训练和评估需要 --model-dir")
    cfg = configuration()
    if args.model_dir:
        folder = check_model_dir(args.model_dir, cfg)
    if args.action == "check":
        for name in ("train", "valid", "test"):
            print(name, len(load_split(name)))
        print("文件与样本编号检查通过。未加载模型。")
        return
    out = args.out.resolve()
    if out == folder or folder in out.parents:
        parser.error("请将 --out 设在基础模型目录以外")
    with exclusive(out):
        evaluating = args.action == "evaluate"
        bind(out / "config.json", cfg, existing=evaluating or any((out / r).exists() for r in ROLES))
        if evaluating and any(not (out / r / "training.json").is_file() for r in ROLES):
            raise ValueError("请先完成两个角色的训练")
        started = time.monotonic()
        engine = new_engine(folder, cfg)
        if not evaluating:
            train(engine, out, load_split("train"))
        if args.action != "train":
            evaluate(engine, out, load_split("test"))
        print(f"完成，本次用时 {time.monotonic()-started:.1f} 秒，输出目录 {out}", flush=True)


if __name__ == "__main__":
    main()
