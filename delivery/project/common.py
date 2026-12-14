"""One model family and one common inference contract for both adapters."""

import json
from pathlib import Path

from core import compact, messages, validate

ROOT = Path(__file__).resolve().parent
AUDIT = (
    "可在同一个JSON内增加check字段，在top之前给出比较依据。五类齐全时check为降序排列的最大与次大分钟数（允许相等）；"
    "有缺项时check为[null,缺项类别编号...]，按编号升序。"
)
REVIEW = "请重新独立核对本期材料、引用和排名。正确内容请保留，有误之处请订正，输出完整JSON。"
EXAMPLE_CASE = {
    "subject": "教学示例",
    "records": [
        "安保0分钟。",
        "极端天气3分钟。",
        "前序飞机晚到12分钟。",
        "空域系统6分钟。",
        "航司运营8分钟。",
    ],
}
EXAMPLE_TARGET = {"minutes": [8, 3, 6, 0, 12], "refs": [5, 2, 4, 1, 3], "check": [12, 8], "top": [5]}


def read_jsonl(path):
    return [
        json.loads(x) for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()
    ]


def conversation(case, *, mining=False, hint=None, previous_raw=None):
    if hint is not None and not mining:
        raise ValueError("仅训练集采样允许结论提示")
    chat = messages(case)
    chat[0]["content"] += AUDIT
    if mining:
        chat[0]["content"] += "本次训练样本请务必填写check。"
        chat[1:1] = [
            messages(EXAMPLE_CASE)[1],
            {"role": "assistant", "content": compact(EXAMPLE_TARGET)},
        ]
    if hint is not None:
        chat[-1]["content"] += (
            "\n仅训练时的结论提示：正确的top为"
            + compact(hint)
            + "。请重新从材料计算所有中间结果和引用。"
        )
    if previous_raw is not None:
        chat.extend(
            [{"role": "assistant", "content": previous_raw}, {"role": "user", "content": REVIEW}]
        )
    return chat


def proof(minutes):
    if None in minutes:
        return [None] + [i for i, n in enumerate(minutes, 1) if n is None]
    return sorted(minutes, reverse=True)[:2]


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("重复 JSON 字段")
    return obj


def invalid_constant(value):
    raise ValueError("非法常量 " + value)


def assess(raw, row):
    """Offline grading only. No graded field is part of the test review prompt."""
    gold = row["gold"]
    result = {
        "exact": False,
        "top_correct": False,
        "proof_exact": False,
        "has_proof": False,
        "parsed": None,
    }
    try:
        text = raw.strip()
        if text.startswith("```") and text.endswith("```"):
            text = text.partition("\n")[2][:-3].strip()
        obj = json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_constant)
        if not isinstance(obj, dict):
            raise ValueError("期望JSON对象")
        result["parsed"] = obj
        result["top_correct"] = (
            type(obj.get("top")) is list
            and all(type(x) is int for x in obj["top"])
            and obj["top"] == gold["top"]
        )
        copy = obj.copy()
        check = copy.pop("check", None)
        result["has_proof"] = "check" in obj
        result["proof_exact"] = (
            type(check) is list
            and all(x is None or type(x) is int for x in check)
            and check == proof(gold["minutes"])
        )
        validate(copy, row["case"]["records"])
        result["exact"] = copy == gold
    except (TypeError, ValueError, RecursionError) as exc:
        result["error"] = str(exc)
    return result
