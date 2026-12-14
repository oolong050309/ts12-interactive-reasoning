"""Evaluate the next two test items per scenario on the two frozen adapters."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parent
PROJECT = BASE / "project"
sys.path.insert(0, str(PROJECT))


def load(path):
    return path.read_text(encoding="utf-8-sig")


def selection(test):
    from subset import pilot_subset
    initial = pilot_subset(test, 1)
    known = {row["id"] for row in initial}
    extra = [r for r in pilot_subset(test, 3) if r["id"] not in known]
    if len(known) != 7 or len(extra) != 14:
        raise ValueError("Unexpected test split")
    return initial, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=BASE / "Qwen2.5-7B-Instruct")
    parser.add_argument("--pilot", type=Path, default=PROJECT / "runs/pilot")
    parser.add_argument("--out", type=Path, default=PROJECT / "runs/delivery")
    args = parser.parse_args()
    os.chdir(PROJECT)
    from common import read_jsonl
    from journal import exclusive, save
    from prepare import digest, DATA, prepare
    from protocol import evaluate
    from report import counts, score
    prepare(verify=True)
    cfg = json.loads(load(args.pilot / "config.json"))
    initial, extra = selection(read_jsonl(DATA / "test.jsonl"))
    names = ("sft", "round-2")
    if not cfg["pilot"] or cfg["rounds"] != 2 or cfg["precision"] != "int8":
        raise ValueError("Requires two rounds of the 7B INT8 pilot")
    if digest(args.model / "config.json") != cfg["local_config_sha256"]:
        raise ValueError("Unexpected model config")
    if any(digest(PROJECT / k) != v for k,v in cfg["code"].items()):
        raise ValueError("Project code changed since training")
    selected = {}
    for name in names:
        folder = args.pilot / name
        sha = digest(folder / "adapter_model.safetensors")
        if sha != json.loads(load(folder / "training.json"))["adapter_sha256"]:
            raise ValueError("Adapter checksum mismatch")
        selected[name] = sha
    design = dict(adapters=selected, original=[x["id"] for x in initial],
                  extension=[x["id"] for x in extra], gen_batch=cfg["gen_batch"],
                  source_manifest=digest(DATA / "manifest.json"))
    with exclusive(args.out):
        plan = args.out / "design.json"
        if plan.exists() and json.loads(load(plan)) != design:
            raise ValueError("Experiment configuration mismatch")
        save(plan, design)
        print("Fixed held-out extension",len(extra),"per model",flush=True)
        import torch
        from engine import Engine, model_from_hub, tokenizer
        from app import first_turn, next_turn
        start = time.monotonic()
        eng = Engine(model_from_hub(args.model, "int8"), tokenizer(args.model), cfg)
        demo = json.loads(load(PROJECT / "examples/flip-initial.json"))
        results = {}
        for name in names:
            print("Evaluate", name, flush=True)
            eng.load_adapter(args.pilot / name)
            demo_path = args.out / ("demo-" + name + ".json")
            if not demo_path.exists():
                started = first_turn(eng, demo)
                reviewed = next_turn(eng, started,
                                     "请依据正式订正核对前序飞机晚到，并更新首位原因。",
                                     ["正式订正：前序飞机晚到累计延误93分钟。"])
                save(demo_path, dict(adapter=name, sha256=selected[name],
                                     initial=started, review=reviewed))
            print("Separate evidence demo saved", name, flush=True)
            additional = evaluate(args.out / ("extra-" + name + ".jsonl"), extra,
                                  eng.generate, cfg["gen_batch"])
            old = read_jsonl(args.pilot / ("eval-" + name + ".jsonl"))
            results[name] = counts(score(initial + extra, old + additional))
            print(name, results[name], flush=True)
        save(args.out / "metrics.json", results)
        save(args.out / "runtime.json", dict(gpu=torch.cuda.get_device_name(0),
             peak_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30,3),
             last_session_s=round(time.monotonic()-start,2),
             test_count_per_model=len(initial)+len(extra), new_cases_per_model=len(extra)))
        print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
