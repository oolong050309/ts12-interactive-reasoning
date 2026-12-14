"""Run SFT and iterative STaR in the same process on one CUDA device."""

import argparse
import json
import math
import time
from pathlib import Path

from common import EXAMPLE_CASE, EXAMPLE_TARGET, ROOT, conversation, read_jsonl
from journal import exclusive, save
from prepare import DATA, digest, prepare
from protocol import evaluate, mine, reference
from report import report
from subset import pilot_subset


def settings():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="按固定顺序每类选两道训练题、各一道验证与测试题，结果单独保存",
    )
    parser.add_argument("--local", type=Path, help="已下载的官方 BF16 模型目录")
    parser.add_argument("--precision", choices=("int8",), default="int8")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--layers", type=int, default=1, help="末尾语言层数")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--gen-batch", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--new-tokens", type=int, default=165)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1207)
    parser.add_argument(
        "--probe", action="store_true", help="仅在教学样例验证加载、反传和生成，不写实验记录"
    )
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("runs/pilot" if args.pilot else "runs/full")
    if args.pilot:
        args.accumulation = 1
        args.save_every = 5
    if any(type(x) in (float, int) and (x <= 0 or not math.isfinite(x)) for x in vars(args).values()):
        parser.error("数值参数必须是正数")
    if args.layers > 28 or args.new_tokens >= args.max_length:
        parser.error("请检查层数和序列长度")
    return args


def experiment(engine, folder, train, valid, test):
    from training import fit

    cfg = engine.config
    batch = cfg["gen_batch"]
    # Select the last iteration a priori. No test outputs are used for training.
    fit(engine, folder / "sft", [(r, reference(r)) for r in train], valid)
    engine.restore()
    last = cfg["rounds"]
    for i in range(1, last + 1):
        target = folder / f"round-{i}"
        print(f"STaR {i}/{last} pool={len(train)}", flush=True)
        # On entry: unmodified base (zero LoRA delta) or the previous round's adapter.
        accepted = mine(target, train, engine.generate, batch)
        fit(engine, target, accepted, valid)
    for name in ("sft", f"round-{last}"):
        engine.load_adapter(folder / name)
        evaluate(folder / f"eval-{name}.jsonl", test, engine.generate, batch)
    return report(folder, test, last)


def main():
    args = settings()
    manifest = prepare(verify=True)
    print("cases:", {s: t["cases"] for s, t in manifest["splits"].items()}, flush=True)
    import bitsandbytes
    import peft
    import torch
    import transformers
    from engine import BASE, REVISION, Engine, encode, model_from_hub, tokenizer

    if not torch.cuda.is_available():
        raise SystemExit("未检测到 NVIDIA CUDA，未下载模型。CPU 可运行 python prepare.py --check")
    folder = args.out
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "probe", "local")}
    cfg.update(
        base=BASE,
        revision=REVISION if not args.local else None,
        local=str(args.local.resolve()) if args.local else None,
        data_sha256=digest(DATA / "manifest.json"),
        code={p.name: digest(p) for p in ROOT.glob("*.py")},
        versions={
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "bitsandbytes": bitsandbytes.__version__,
        },
    )
    if args.local:
        cfg["local_config_sha256"] = digest(args.local / "config.json")
    print("CUDA", torch.cuda.get_device_name(), "precision", args.precision, flush=True)
    with exclusive(folder):
        config_file = folder / "config.json"
        if not args.probe:
            if config_file.exists():
                if json.loads(config_file.read_text(encoding="utf-8-sig")) != cfg:
                    raise ValueError(
                        "已保存的配置、代码或数据不同。请使用新的 --out 目录，或恢复上次配置。"
                    )
            elif any(p.name != ".lock" for p in folder.iterdir()):
                raise ValueError("此目录非空且缺少实验配置")
            else:
                save(config_file, cfg)
        started = time.monotonic()
        tok = tokenizer(args.local)
        base = model_from_hub(args.local, args.precision)
        engine = Engine(base, tok, cfg)
        engine.model.print_trainable_parameters()
        load_time = time.monotonic() - started
        print("Ready in", round(load_time, 1), "seconds", flush=True)
        if args.probe:
            sample = encode(
                tok, {"case": EXAMPLE_CASE, "id": "probe"}, EXAMPLE_TARGET, args.max_length
            )
            engine.model.train()
            loss = engine.loss(sample)
            loss.backward()
            if not torch.isfinite(loss) or not any(
                p.grad is not None and p.grad.abs().sum() > 0 for p in engine.params.values()
            ):
                raise RuntimeError("反向传播未通过")
            engine.restore()
            probe = conversation(EXAMPLE_CASE, mining=True)
            replies = engine.generate([probe] * args.gen_batch)
            print("probe loss", loss.item(), "batch limit", engine.batch_limit, "reply", replies[0])
        else:
            rows = [read_jsonl(DATA / f"{s}.jsonl") for s in ("train", "valid", "test")]
            if args.pilot:
                from app import first_turn, next_turn

                rows = [pilot_subset(x, 2 if i == 0 else 1) for i, x in enumerate(rows)]
                save(
                    folder / "pilot_ids.json",
                    {
                        k: [r["id"] for r in group]
                        for k, group in zip(["train", "valid", "test"], rows)
                    },
                )
                print("PILOT ONLY", [len(group) for group in rows])
                example = json.loads(
                    (ROOT / "examples/flip-initial.json").read_text(encoding="utf-8-sig")
                )
                demo_start = time.monotonic()
                first = first_turn(engine, example)
                print("First:", first["raw"], flush=True)
                review = next_turn(
                    engine,
                    first,
                    "请依据正式订正重新核对数据和首位原因。",
                    ["正式订正：前序飞机晚到累计延误93分钟。"],
                )
                print("With new evidence:", review["raw"], flush=True)
                save(
                    folder / "demo-base.json",
                    dict(first=first, review=review, seconds=round(time.monotonic() - demo_start, 2)),
                )
            experiment(engine, folder, *rows)
        meta = {
            "model": BASE,
            "versions": cfg["versions"],
            "pilot": args.pilot,
            "precision": "INT8",
            "gpu": torch.cuda.get_device_name(0),
            "int8_linear": sum(
                isinstance(m, bitsandbytes.nn.Linear8bitLt) and m.weight.dtype == torch.int8
                for m in engine.model.modules()
            ),
            "model_load_s": round(load_time, 2),
            "total_s": round(time.monotonic() - started, 2),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        }
        print("Run info", meta)
        if not args.probe:
            save(folder / "runtime.json", meta)


if __name__ == "__main__":
    main()
