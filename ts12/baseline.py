"""Read-only controls from the completed hour-203 run, separate from training."""
from pathlib import Path
from shutil import copyfile

from .api import read
from .refiner_data import digest, split_ids
from common import read_jsonl

DEFAULT_BASELINE = Path("baseline/hour203")
GENERATOR = {
    "adapter_model.safetensors": "f733aadb7eb02a98def1d83b16dcf5c848202f4c6754655d8b4f0e12d016a22c",
    "training.json": "e4c2ddbe33f02e2ffd30c25e9e789ce7486e64a515d04180cc2a07b214b0be05",
}
TRACES = "14d7b6058ca60d5ec0ef5d57fc22c4dbf6d3757695ed1f61aeb139afa46fa68d"


def _verify(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"需要 203 题实验原始文件，找不到或摘要不匹配 {path}")


def check_traces(folder):
    """Check availability and bytes only. No predictions enter the training loop."""
    _verify(folder / "traces.jsonl", TRACES)


def baseline_traces(folder):
    check_traces(folder)
    traces = read_jsonl(folder / "traces.jsonl")
    if [t["id"] for t in traces] != split_ids()["test"]:
        raise ValueError("旧实验测试编号不匹配")
    return traces


def check_generator(folder):
    source = folder / "generator"
    for name, expected in GENERATOR.items():
        _verify(source / name, expected)
    meta = read(source / "training.json")
    ids = split_ids()["train"]
    if (meta["role"] != "generator" or meta["train_ids"] != ids
            or meta["interaction_ids"] != ids[:34]
            or meta["sha256"] != GENERATOR["adapter_model.safetensors"]):
        raise ValueError("生成器与固定训练清单不一致")


def reuse_generator(folder, out):
    """Pin the original weights, with no access to predictions or evaluation feedback."""
    check_generator(folder)
    source, dest = folder / "generator", out / "generator"
    dest.mkdir(exist_ok=True)
    for name, expected in GENERATOR.items():
        target = dest / name
        if not target.exists():
            tmp = target.with_suffix(".copying")
            copyfile(source / name, tmp)
            _verify(tmp, expected)
            tmp.replace(target)
        _verify(target, expected)
