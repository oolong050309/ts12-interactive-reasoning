"""Frozen hour-203 split and training-only REFINER supervision."""
from hashlib import sha256
import json
from pathlib import Path

from .api import PILOT, PROJECT, checked_parse, read
from .feedback import FORMAT_HINT, feedback_issues, issues, oracle
from .perturb import perturbations
from .refiner import NO_HINT, critic_prompt, draft_prompt, valid_hint
from common import read_jsonl
from core import compact
from protocol import reference

DATA = PROJECT / "data"
HISTORY = PROJECT / "runs/delivery"
TRAIN_ARCHIVE = Path(__file__).resolve().parents[1] / "data/hour203_train.json"
ARCHIVE_HASH = "4bd9faa89184b8a7266b0888351402b501b887d60f1ed82001fd3ee676561390"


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
    archived = training_archive()
    train = archived["train"]
    if (train[:14] != pilot["train"] or len(train) != 203 or len(set(train)) != 203
            or set(train) & set(pilot["valid"] + pilot["test"])):
        raise ValueError("训练清单与已归档的 203 题不一致")
    return dict(pilot, train=train)


def training_archive():
    """Only public training IDs and raw training candidates, never legacy feedback."""
    if digest(TRAIN_ARCHIVE) != ARCHIVE_HASH:
        raise ValueError("训练候选文件校验失败")
    source = read(TRAIN_ARCHIVE)
    if (set(source) != {"train", "drafts"} or set(source["drafts"]) != set(source["train"][:34])
            or any(not isinstance(group, list) or not 1 <= len(group) <= 6
                   or any(not isinstance(raw, str) or not checked_parse(raw) for raw in group)
                   for group in source["drafts"].values())):
        raise ValueError("训练候选与已归档的交互训练清单不一致")
    return source


def load_split(name):
    ids = split_ids()[name]
    path = DATA / (name + ".jsonl")
    expected = read(PILOT / "config.json")["data_sha256"]
    if digest(DATA / "manifest.json") != expected or (
        digest(path) != read(DATA / "manifest.json")["splits"][name]["sha256"]
    ):
        raise ValueError(f"{name} 数据校验失败")
    wanted = set(ids)
    selected = [r for r in read_jsonl(path) if r["id"] in wanted]
    by_id = {r["id"]: r for r in selected}
    if len(selected) != len(ids) or set(by_id) != wanted or (name == "train" and
            len({r["row"] for r in selected}) != len(ids)):
        raise ValueError(f"{name} 样本缺失或重复")
    return [by_id[i] for i in ids]


def _key(raw):
    obj = checked_parse(raw)
    return json.dumps(obj, sort_keys=True) if obj is not None else raw.strip()


def supervision(rows, seed, *, include_model=True):
    """Relabel every unique draft with the same oracle used in generator training."""
    extra = training_archive()["drafts"] if include_model else {}
    for row in rows:
        gold = reference(row, True)
        seen = set()
        for source, group in (("synthetic", perturbations(row, seed)),
                              ("model", extra.get(row["id"], []))):
            for raw in group:
                key = _key(raw)
                if key in seen:
                    continue
                seen.add(key)
                label = oracle(gold, raw)
                yield row, source, raw, label


def critic_pairs(rows, seed, *, include_model=True):
    for row, _, raw, label in supervision(rows, seed, include_model=include_model):
        yield critic_prompt(row["case"], raw), label


def data_report(rows, seed, *, include_model=True):
    """Audit the actual training/validation examples before loading any model."""
    from collections import Counter
    from common import assess

    counts, fields, edits, origins = Counter(), Counter(), Counter(), Counter()
    longest = 0
    for row, source, raw, label in supervision(rows, seed, include_model=include_model):
        expected = issues(reference(row, True), raw)
        scored = assess(raw, row)
        clean = scored["exact"] and scored["proof_exact"]
        if ((not expected) != clean or (label == NO_HINT) != clean
                or (not clean and not valid_hint(label)) or feedback_issues(label) != expected):
            raise ValueError(f'{row["id"]} 监督与四字段评分或反馈解析不一致')
        names = {field for field, _, _ in expected}
        fields.update(names)
        edits.update(kind for _, _, kind in expected)
        counts["clean" if clean else "format" if "format" in names else
               "multi_field" if len(names) > 1 else "single_field"] += 1
        origins[source] += 1
        longest = max(longest, len(label))
    return dict(cases=len(rows), unique_pairs=sum(counts.values()), sources=dict(origins),
                categories=dict(counts), drafts_per_field=dict(fields), edits=dict(edits),
                max_feedback_chars=longest)


def warmup_pair(row):
    return draft_prompt(row["case"]), compact(reference(row, True))


def oracle_turn(target, candidates):
    """Match debjitpaul/refiner@55c9eb6 src/refiner.py:270-274, 474-591.

    Its equation oracle leaves regret at zero for every candidate. The <=
    tie-break selects the last sample, including when an earlier one is correct.
    """
    if not candidates:
        raise ValueError("每个训练回合至少需要一份候选草稿")
    selected = len(candidates) - 1
    return dict(candidates=candidates, selected=selected,
                feedback=oracle(target, candidates[selected]))
