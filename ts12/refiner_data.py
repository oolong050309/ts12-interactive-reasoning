"""Fixed pilot split and training-only REFINER supervision."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from .api import PILOT, PROJECT, checked_parse, read
from .refiner import NO_HINT, critic_prompt, draft_prompt, revision_prompt
from common import read_jsonl
from core import compact
from protocol import reference

DATA = PROJECT / "data"
HISTORY = PROJECT / "runs/delivery"


def write(path, text):
    # Preserve LF on Windows and support the macOS Python 3.9 test runner.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    tmp.replace(path)


def save(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def split_ids():
    pilot = read(PILOT / "pilot_ids.json")
    design = read(HISTORY / "design.json")
    if pilot["test"] != design["original"]:
        raise ValueError("原测试集编号不一致")
    pilot["test"] += design["extension"]
    ids = pilot["train"] + pilot["valid"] + pilot["test"]
    if [len(pilot[k]) for k in ("train", "valid", "test")] != [14, 6, 21] or len(set(ids)) != 41:
        raise ValueError("样本清单不完整，或训练、验证、测试编号有交集")
    return pilot


def load_split(name):
    path = DATA / (name + ".jsonl")
    expected = read(PILOT / "config.json")["data_sha256"]
    if digest(DATA / "manifest.json") != expected or (
        digest(path) != read(DATA / "manifest.json")["splits"][name]["sha256"]
    ):
        raise ValueError(f"{name} 数据校验失败")
    ids = split_ids()[name]
    selected = {r["id"]: r for r in read_jsonl(path) if r["id"] in ids}
    return [selected[i] for i in ids]


def _hint(field, error, position=None):
    return compact(dict(field=field, position=position, error=error))


def oracle(target, draft):
    """Label one training draft. Never output the expected value or the final answer."""
    obj = checked_parse(draft)
    if obj is None or set(obj) - set(target):
        return _hint("format", "invalid")
    for key in ("minutes", "refs", "check", "top"):
        values = obj.get(key)
        indexed = key in ("minutes", "refs")
        if not isinstance(values, list):
            if key not in obj and not indexed:
                return _hint(key, "missing")
            return _hint("format", "invalid")
        gold = target[key]
        if indexed and len(values) != 5:
            return _hint("format", "invalid")
        if len(values) != len(gold):
            return _hint(key, "extra" if len(values) > len(gold) else "missing")
        for i, (val, expected) in enumerate(zip(values, gold), 1):
            if type(val) is not type(expected) or val != expected:
                kind = "missing" if val is None else "extra" if expected is None else "replace"
                return _hint(key, kind, i if indexed else None)
    return NO_HINT


def critic_pairs(rows, seed):
    """One clean and five corrupted structured drafts per training case."""
    rng = Random(seed)
    for row in rows:
        gold = reference(row, True)
        drafts = [gold]
        for name in ("minutes", "refs"):
            values = list(gold[name])
            i = rng.randrange(5)
            original = values[i]
            if original is None:
                values[i] = 1
            elif rng.random() < 0.35:
                values[i] = None
            elif name == "refs":
                values[i] = (original % len(row["case"]["records"])) + 1
                if values[i] == original:
                    values[i] = None
            else:
                values[i] += rng.randint(1, 10)
            drafts.append({**gold, name: values})
        check = list(gold["check"])
        check[-1] += 1
        drafts.append(dict(gold, check=check))
        drafts.append(dict(gold, top=[] if gold["top"] else [rng.randint(1, 5)]))
        drafts.append(dict(gold, refs=gold["refs"][:-1]))
        for obj in drafts:
            raw = compact(obj)
            yield critic_prompt(row["case"], raw), oracle(gold, raw)


def warmup_pair(row):
    return draft_prompt(row["case"]), compact(reference(row, True))


def learning_pair(row, candidates, rng):
    """Random exploration, without ranking candidates by their gold score."""
    selected = rng.randrange(len(candidates))
    draft = candidates[selected]
    target = reference(row, True)
    feedback = oracle(target, draft)
    prompt = revision_prompt(row["case"], draft, feedback)
    record = dict(id=row["id"], candidates=candidates, selected=selected, feedback=feedback)
    return prompt, compact(target), record
