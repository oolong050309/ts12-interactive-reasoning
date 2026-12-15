"""Shared INT8 base, independent LoRA snapshots and online REFINER learning."""
import os
import random
from pathlib import Path

from .api import PILOT, PROJECT, read
from .refiner import draft_prompt, revision_prompt
from .refiner_data import critic_pairs, digest, oracle_turn, save, split_ids, warmup_pair
from core import compact
from protocol import reference

ROLES = ("critic", "generator")
ADAPTER = "adapter_model.safetensors"


def configuration():
    pilot = read(PILOT / "config.json")
    settings = {k: pilot[k] for k in (
        "base", "precision", "local_config_sha256", "seed", "lr", "rank", "alpha",
        "layers", "max_length", "new_tokens", "gen_batch", "save_every", "data_sha256"
    )}
    sources = [Path(__file__).with_name(name) for name in
               ("refiner.py", "refiner_data.py", "refiner_model.py", "refiner_job.py")]
    sources += [PROJECT / name for name in
                ("engine.py", "journal.py", "common.py", "core.py", "protocol.py")]
    return dict(**settings, samples=2, top_p=0.5, turns=3, max_revisions=1,
                feedback_format="zh-text", candidate_selection="official-last-tie",
                ids=split_ids(), code={p.name: digest(p) for p in sources})


def check_model_dir(model_dir, cfg):
    folder = Path(model_dir).resolve(strict=True)
    if digest(folder / "config.json") != cfg["local_config_sha256"]:
        raise ValueError("本地模型配置与 Qwen2.5-7B-Instruct 实验版本不一致")
    index = folder / "model.safetensors.index.json"
    shards = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    for name in sorted(shards | {"tokenizer_config.json", "tokenizer.json"}):
        if Path(name).name != name or not (folder / name).is_file():
            raise ValueError(f"缺少模型文件 {name}")
    return folder


def new_engine(folder, cfg):
    from engine import Engine, model_from_hub, tokenizer
    return Engine(model_from_hub(folder, cfg["precision"]), tokenizer(folder), cfg)


def load_role(engine, out, role):
    folder = out / role
    meta = read(folder / "training.json")
    if meta["role"] != role or digest(folder / ADAPTER) != meta["sha256"]:
        raise ValueError(f"{role} 适配器校验失败")
    engine.load_adapter(folder)


def make_caller(engine, out):
    states = {}
    for role in ROLES:
        load_role(engine, out, role)
        states[role] = engine.snapshot()

    def generate(role, messages):
        engine.restore(states[role])
        return engine.generate([messages])[0]
    return generate


def local_caller(model_dir, refiner_dir):
    out = Path(refiner_dir)
    cfg = configuration()
    if not (out / "config.json").is_file() or any(
            not (out / role / "training.json").is_file() for role in ROLES):
        raise ValueError("需要先完成 REFINER 训练，请检查 --refiner-dir")
    if read(out / "config.json") != cfg:
        raise ValueError("训练与服务配置不一致")
    folder = check_model_dir(model_dir, cfg)
    return make_caller(new_engine(folder, cfg), out)


def encode(engine, chat, target):
    from engine import prompt_ids
    tok = engine.tok
    prefix = prompt_ids(tok, chat)
    suffix = tok.encode(target, add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]
    if len(prefix) + len(suffix) > engine.config["max_length"]:
        raise ValueError("训练样本超长，已停止以避免截断监督目标")
    return prefix + suffix, len(suffix)


def explore(engine, chat, seed):
    """Nucleus sampling one candidate at a time, keeping peak GPU memory bounded."""
    import torch
    from engine import prompt_ids
    cfg, tok = engine.config, engine.tok
    ids = prompt_ids(tok, chat)
    if len(ids) + cfg["new_tokens"] > cfg["max_length"]:
        raise ValueError("探索输入超出上下文")
    torch.manual_seed(seed)
    x = torch.tensor([ids], dtype=torch.long, device=engine.device)
    engine.model.eval()
    candidates = []
    with torch.inference_mode(), engine.amp():
        for _ in range(cfg["samples"]):
            seq = engine.model.generate(
                input_ids=x, attention_mask=torch.ones_like(x), do_sample=True,
                top_p=cfg["top_p"], temperature=1.0, top_k=0, use_cache=True,
                pad_token_id=tok.pad_token_id, max_new_tokens=cfg["new_tokens"],
                eos_token_id=list(dict.fromkeys([tok.convert_tokens_to_ids("<|im_end|>"),
                                                tok.eos_token_id, tok.pad_token_id])),
            )
            candidates.append(tok.decode(seq[0, len(ids):].cpu(), skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False))
    return candidates


def plan_for(role, rows, cfg):
    if role == "critic":
        pairs = list(critic_pairs(rows, cfg["seed"]))
        random.Random(cfg["seed"]).shuffle(pairs)
        return [("critic", pair) for pair in pairs]
    warmup = [("warmup", warmup_pair(row)) for row in rows]
    return warmup + [("interaction", row) for row in rows]


def interaction_loss(engine, row, step):
    """One trajectory, with a single supervised loss sum and no optimizer steps."""
    cfg = engine.config
    gold = reference(row, True)
    target = compact(gold)
    chat = draft_prompt(row["case"])
    turns = []
    losses = []
    for turn in range(1, cfg["turns"] + 1):
        # Supervise and sample from the SAME input. Sampling never sees the suffix.
        engine.model.train()
        losses.append(engine.loss(encode(engine, chat, target)))
        seed = cfg["seed"] + (step - 1) * cfg["turns"] + turn
        candidates = explore(engine, chat, seed)
        if len(candidates) != cfg["samples"]:
            raise ValueError("探索候选数量与训练配置不一致")
        record = oracle_turn(gold, candidates)
        turns.append(dict(turn=turn, seed=seed, **record))
        # Reset to the original case plus the immediately preceding answer and hint.
        # Even No hint continues during training. The last hint is logged only.
        if turn < cfg["turns"]:
            chat = revision_prompt(row["case"], candidates[record["selected"]], record["feedback"])
    engine.model.train()
    return sum(losses), dict(id=row["id"], turns=turns)


def check_progress(plan, start, exploration, cfg):
    """Resume only at a completed optimizer step, never in the middle of a case."""
    completed = [item["id"] for phase, item in plan[:start] if phase == "interaction"]
    if not 0 <= start <= len(plan) or [entry["id"] for entry in exploration] != completed:
        raise ValueError("中断点步数或交互题目顺序异常")
    for entry in exploration:
        if [t["turn"] for t in entry["turns"]] != list(range(1, cfg["turns"] + 1)):
            raise ValueError("中断点包含不完整的交互回合")


def fit_role(engine, out, role, rows):
    import torch
    folder = out / role
    folder.mkdir(exist_ok=True)
    if (folder / "training.json").is_file():
        load_role(engine, out, role)
        print(f"{role} 已完成，使用校验通过的适配器", flush=True)
        return
    cfg = engine.config
    plan = plan_for(role, rows, cfg)
    engine.restore()  # The generator must not inherit the critic's LoRA weights.
    params = list(engine.params.values())
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    checkpoint = folder / "resume.pt"
    start, total_loss, exploration = 0, 0.0, []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != cfg or state["role"] != role:
            raise ValueError(f"{role} 中断点不属于当前实验")
        start, total_loss, exploration = state["step"], state["loss"], state["exploration"]
        check_progress(plan, start, exploration, cfg)
        engine.restore(state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
    loss_terms = start + len(exploration) * (cfg["turns"] - 1)
    print(f"{role} 从 {start}/{len(plan)} 开始", flush=True)
    for step, (phase, item) in enumerate(plan[start:], start + 1):
        optimizer.zero_grad(set_to_none=True)
        if phase == "interaction":
            loss, record = interaction_loss(engine, item, step)
            exploration.append(record)
            loss_terms += cfg["turns"]
        else:
            chat, target = item
            engine.model.train()
            loss = engine.loss(encode(engine, chat, target))
            loss_terms += 1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        total_loss += loss.item()
        if (phase == "interaction" or step % cfg["save_every"] == 0 or step == len(plan)
                or (phase == "warmup" and step == len(rows))):
            tmp = folder / "resume.tmp"
            torch.save(dict(config=cfg, role=role, adapter=engine.snapshot(),
                            optimizer=optimizer.state_dict(), step=step,
                            loss=total_loss, exploration=exploration), tmp)
            os.replace(tmp, checkpoint)
            print(f"{role} {phase} {step}/{len(plan)} mean_nll={total_loss / loss_terms:.5f}", flush=True)
    engine.model.save_pretrained(str(folder), safe_serialization=True, save_embedding_layers=False)
    if exploration:
        save(folder / "exploration.json", exploration)
    save(folder / "training.json", dict(role=role, optimizer_steps=len(plan),
         train_ids=[r["id"] for r in rows], mean_nll=total_loss / loss_terms, loss_terms=loss_terms,
         trainable_parameters=sum(p.numel() for p in params), sha256=digest(folder / ADAPTER)))


def train(engine, out, rows):
    if [r["id"] for r in rows] != engine.config["ids"]["train"]:
        raise ValueError("训练编号与预先固定的训练集不匹配")
    for role in ROLES:
        fit_role(engine, out, role, rows)
