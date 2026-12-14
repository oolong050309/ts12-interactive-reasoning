"""Completion-only LoRA fitting. Exactly one visit per included ID and epoch."""

import hashlib
import json
import math
import os
import random
import time

import torch
from core import compact
from engine import encode
from journal import save, write
from prepare import digest
from protocol import reference


def fingerprint(pairs):
    h = hashlib.sha256()
    for row, target in pairs:
        h.update((compact([row["id"], target]) + "\n").encode())
    return h.hexdigest()


def batches(n, epochs, accumulation, seed):
    for epoch in range(epochs):
        indices = list(range(n))
        random.Random(seed + epoch).shuffle(indices)
        for start in range(0, n, accumulation):
            yield indices[start : start + accumulation]


@torch.no_grad()
def validate(engine, rows):
    engine.model.eval()
    total, ntokens = 0.0, 0
    for i, row in enumerate(rows, 1):
        sample = encode(engine.tok, row, reference(row), engine.config["max_length"])
        loss = engine.loss(sample).item()
        if not math.isfinite(loss):
            raise FloatingPointError(row["id"])
        total += loss * sample[1]
        ntokens += sample[1]
        if i % 250 == 0 or i == len(rows):
            print(f"validation {i}/{len(rows)}", flush=True)
    return {"cases": len(rows), "tokens": ntokens, "nll": total / ntokens}


def fit(engine, folder, pairs, valid):
    cfg = engine.config
    folder.mkdir(parents=True, exist_ok=True)
    final, checkpoint = folder / "training.json", folder / "resume.pt"
    signature = fingerprint(pairs)
    if not pairs or len({r["id"] for r, _ in pairs}) != len(pairs):
        raise ValueError("训练样本为空或 ID 重复")
    if final.exists():
        result = json.loads(final.read_text(encoding="utf-8-sig"))
        if (
            result["pairs_sha256"] != signature
            or result["validation"]["cases"] != len(valid)
            or digest(folder / "adapter_model.safetensors") != result["adapter_sha256"]
        ):
            raise ValueError("训练数据或已有适配器与本次运行不匹配")
        engine.load_adapter(folder)
        return result

    # A fresh optimizer and the very same initial adapter, including after mining round two.
    engine.restore()
    params = list(engine.params.values())
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    acc, epochs = cfg["accumulation"], cfg["epochs"]
    plan = list(batches(len(pairs), epochs, acc, cfg["seed"]))
    step = seen = 0
    loss_sum = 0.0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("中断点与当前训练目标不一致")
        engine.restore(state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        step, seen, loss_sum = state["step"], state["seen"], state["loss_sum"]
        if step > len(plan) or seen != sum(len(g) for g in plan[:step]):
            raise ValueError("中断点步数异常")
        del state

    print(
        f"{folder.name} train {len(pairs)} distinct, {len(plan)} steps, resume at {step}", flush=True
    )
    write(folder / "train_ids.txt", "".join(row["id"] + "\n" for row, _ in pairs))
    engine.model.train()
    start = time.monotonic()
    for number in range(step, len(plan)):
        group = plan[number]
        optimizer.zero_grad(set_to_none=True)
        subtotal = torch.zeros((), device=engine.device)
        for index in group:
            row, target = pairs[index]
            loss = engine.loss(encode(engine.tok, row, target, cfg["max_length"]))
            (loss / len(group)).backward()
            subtotal += loss.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss_sum += subtotal.item()
        seen += len(group)
        current = number + 1
        if current == 1 or current % 20 == 0 or current == len(plan):
            print(
                f"{folder.name} {current}/{len(plan)} seen={seen} mean_nll={loss_sum / seen:.5f} "
                f"elapsed={time.monotonic() - start:.0f}s",
                flush=True,
            )
        if current % cfg["save_every"] == 0 or current == len(plan):
            tmp = folder / ".resume.tmp"
            torch.save(
                dict(
                    optimizer=optimizer.state_dict(),
                    adapter=engine.snapshot(),
                    step=current,
                    seen=seen,
                    loss_sum=loss_sum,
                    signature=signature,
                ),
                tmp,
            )
            os.replace(tmp, checkpoint)
    if seen != len(pairs) * epochs:
        raise RuntimeError("训练未覆盖全部样本")
    val = validate(engine, valid)
    engine.model.save_pretrained(str(folder), safe_serialization=True, save_embedding_layers=False)
    result = dict(
        distinct=len(pairs),
        seen=seen,
        optimizer_steps=len(plan),
        epochs=epochs,
        trainable_parameters=sum(p.numel() for p in params),
        targets=engine.targets,
        mean_train_nll=loss_sum / seen,
        validation=val,
        pairs_sha256=signature,
        adapter_sha256=digest(folder / "adapter_model.safetensors"),
    )
    save(final, result)
    return result
