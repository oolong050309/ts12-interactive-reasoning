"""Train or evaluate TS12 REFINER. No action runs by default."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import time

from .api import read
from .baseline import DEFAULT_BASELINE, TRACES, baseline_traces, check_generator, check_traces, reuse_generator
from .critic_metrics import critic_metrics
from .refiner import NO_HINT, refine, valid_hint
from .refiner_data import HISTORY, data_report, digest, load_split, save, write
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
    summary["critic"], per_case = critic_metrics(rows, traces)
    for item, extra in zip(details, per_case):
        item.update(extra)
    return summary, details


def write_results(out, metrics, details, prefix=""):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(details[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(details)
    write(out / (prefix + "cases.csv"), "\ufeff" + buf.getvalue())
    save(out / (prefix + "metrics.json"), metrics)


def evaluate(engine, out, rows, *, fixed=None):
    if [r["id"] for r in rows] != engine.config["ids"]["test"]:
        raise ValueError("测试题与预先固定的清单不同")
    generate = make_caller(engine, out)
    config = dict(adapters={role: digest(out / role / ADAPTER) for role in ROLES},
                  config=digest(out / "config.json"))
    logs = out / "traces.jsonl"
    # Only case fields and an ID for the journal leave this boundary. No labels.
    tasks = [dict(id=r["id"], case=r["case"]) for r in rows]
    if fixed is not None:
        if [t["id"] for t in fixed] != [r["id"] for r in tasks]:
            raise ValueError("固定首答的编号或顺序与测试清单不一致")
        for task, old in zip(tasks, fixed):
            task["initial_draft"] = old["first_raw"]
        config["initial_source"] = TRACES
    bind(out / "evaluation.json", config, existing=logs.exists())

    def produce(batch):
        task = batch[0]
        print("REFINER", task["id"], flush=True)
        return [refine(task["case"], generate, engine.config["max_revisions"],
                       initial_draft=task.get("initial_draft"))]

    traces = recorded(logs, tasks, 1, produce, ["first_raw", "raw", "stop"])
    if fixed is not None and any(t["first_raw"] != old["first_raw"] for t, old in zip(traces, fixed)):
        raise ValueError("对照实验的首答发生变化")
    metrics, details = score(rows, traces)
    metrics["historical"] = read(HISTORY / "metrics.json")
    if fixed is not None:
        original, _ = score(rows, fixed)
        keys = ("first", "final", "fixed", "broken", "first_all", "final_all", "critic")
        save(out / "comparison.json", {key: {k: obj[k] for k in keys}
             for key, obj in (("hour203", original), ("critic_v2", metrics))})
    write_results(out, metrics, details)
    print(f"REFINER 首答 {metrics['first']}/{len(rows)}，最终 {metrics['final']}/{len(rows)}，"
          f"改对 {metrics['fixed']}，改错 {metrics['broken']}，净增 {metrics['net']}", flush=True)
    critic = metrics["critic"]
    print(f"评价器整组命中 {critic['issue_exact']}/{len(rows)}，"
          f"误报 {critic['alarm']['fp']}，漏报 {critic['alarm']['fn']}", flush=True)


def inspect_supervision(cfg):
    train_rows, valid_rows = load_split("train"), load_split("valid")
    if {r["row"] for r in train_rows} & {r["row"] for r in valid_rows}:
        raise ValueError("训练和验证共用了月报")
    report = dict(train=data_report(train_rows, cfg["seed"]),
                  valid=data_report(valid_rows, cfg["seed"], include_model=False))
    data = report["train"]
    data["optimizer_steps"] = (data["unique_pairs"] +
                               data["categories"]["clean"] * (cfg["clean_copies"] - 1))
    return report, train_rows, valid_rows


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
    parser.add_argument("action", choices=("check", "audit", "train", "evaluate", "run", "critic"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action not in ("check", "audit") and not args.model_dir:
        parser.error("训练和评估需要 --model-dir")
    default = {"critic": "critic-v2", "audit": "audit-v2"}.get(args.action, "refiner")
    out = (args.out or Path("repro", default)).resolve()
    frozen = args.action == "critic"
    if args.action == "evaluate" and (out / "config.json").is_file():
        frozen = read(out / "config.json").get("frozen_generator") is True
    cfg = configuration(frozen_generator=frozen)
    if args.model_dir:
        folder = check_model_dir(args.model_dir, cfg)
        if out == folder or folder in out.parents:
            parser.error("请将 --out 设在基础模型目录以外")
    if out == args.baseline.resolve() or args.baseline.resolve() in out.parents:
        parser.error("输出目录不能覆盖原实验目录")
    if args.action in ("check", "audit"):
        report, rows, valid = inspect_supervision(cfg)
        test = load_split("test")
        if {r["row"] for r in rows + valid} & {r["row"] for r in test}:
            raise ValueError("训练或验证与测试共用了月报")
        report["test_cases"] = len(test)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.action == "audit":
            check_generator(args.baseline)
            metrics, details = score(test, baseline_traces(args.baseline))
            out.mkdir(parents=True, exist_ok=True)
            write_results(out, metrics, details, prefix="hour203_")
            save(out / "supervision.json", report)
            print(f"旧版记录重评分结果已保存到 {out}")
        print("数据检查通过。未加载模型。")
        return
    with exclusive(out):
        evaluating = args.action == "evaluate"
        if frozen:
            check_traces(args.baseline)
            check_generator(out if evaluating else args.baseline)
        bind(out / "config.json", cfg, existing=evaluating or any((out / r).exists() for r in ROLES))
        if evaluating and any(not (out / r / "training.json").is_file() for r in ROLES):
            raise ValueError("请先完成两个角色的训练")
        started = time.monotonic()
        if not evaluating:
            report, rows, valid = inspect_supervision(cfg)
            save(out / "supervision.json", report)
            if frozen:
                reuse_generator(args.baseline, out)
        engine = new_engine(folder, cfg)
        if not evaluating:
            train(engine, out, rows, valid)
        if args.action != "train":
            evaluate(engine, out, load_split("test"),
                     fixed=baseline_traces(args.baseline) if frozen else None)
        print(f"完成，本次用时 {time.monotonic()-started:.1f} 秒，输出目录 {out}", flush=True)


if __name__ == "__main__":
    main()
