"""Use one Qwen2.5-7B-Instruct INT8 adapter for analysis, independent review or new evidence."""

import argparse
import json
from pathlib import Path

from common import ROOT, conversation
from engine import Engine, model_from_hub, tokenizer
from prepare import digest


def first_turn(engine, case):
    chat = conversation(case)
    raw = engine.generate([chat])[0]
    return {"case": case, "messages": chat + [{"role": "assistant", "content": raw}], "raw": raw}


def next_turn(engine, session, feedback=None, add=None):
    from common import REVIEW

    chat = list(session["messages"])
    case = dict(session["case"])
    old_count = len(case["records"])
    add = list(add or [])
    case["records"] = case["records"] + add
    additions = "\n".join(f"材料{i} {note}" for i, note in enumerate(add, old_count + 1))
    instruction = REVIEW if not feedback else feedback + " 请重新核对并输出完整JSON。"
    chat.append({"role": "user", "content": (additions + "\n" if additions else "") + instruction})
    raw = engine.generate([chat])[0]
    return {"case": case, "messages": chat + [{"role": "assistant", "content": raw}], "raw": raw}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path)
    p.add_argument("--out-dir", type=Path, default=Path("runs/full"))
    p.add_argument("--adapter", help="sft 或 round-N，默认最后一轮")
    sub = p.add_subparsers(dest="action", required=True)
    one = sub.add_parser("analyze")
    one.add_argument("case", type=Path)
    two = sub.add_parser("review")
    two.add_argument("session", type=Path)
    two.add_argument("--feedback")
    two.add_argument("--add", action="append")
    demo = sub.add_parser("demo")
    for child in (one, two, demo):
        child.add_argument("--out", type=Path)
    a = p.parse_args()
    cfg = json.loads((a.out_dir / "config.json").read_text(encoding="utf-8-sig"))
    a.adapter = a.adapter or f"round-{cfg['rounds']}"
    if a.adapter not in ["sft"] + [f"round-{i}" for i in range(1, cfg["rounds"] + 1)]:
        p.error("未知适配器")
    adapter = a.out_dir / a.adapter
    meta = json.loads((adapter / "training.json").read_text(encoding="utf-8-sig"))
    if digest(adapter / "adapter_model.safetensors") != meta["adapter_sha256"]:
        p.error("适配器文件校验失败")
    local = a.local or cfg["local"]
    if cfg["local"] and digest(Path(local) / "config.json") != cfg["local_config_sha256"]:
        p.error("本地模型配置与训练时不一致")
    engine = Engine(model_from_hub(local, cfg["precision"]), tokenizer(local), cfg)
    engine.load_adapter(adapter)
    if a.action == "analyze":
        doc = first_turn(engine, json.loads(a.case.read_text(encoding="utf-8-sig")))
    elif a.action == "review":
        session = json.loads(a.session.read_text(encoding="utf-8-sig"))
        if session.get("adapter") != a.adapter or session.get("sha256") != meta["adapter_sha256"]:
            p.error("请沿用此会话的适配器")
        doc = next_turn(engine, session, a.feedback, a.add)
    else:
        case = json.loads((ROOT / "examples/flip-initial.json").read_text(encoding="utf-8-sig"))
        initial = first_turn(engine, case)
        reviewed = next_turn(
            engine,
            initial,
            "请依据正式订正核对前序飞机晚到，并更新首位原因。",
            ["正式订正：前序飞机晚到累计延误93分钟。"],
        )
        doc = {"initial": initial, "review": reviewed}
    doc["adapter"] = a.adapter
    doc["sha256"] = meta["adapter_sha256"]
    print(json.dumps(doc, ensure_ascii=False, indent=2))
    if a.out:
        a.out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
