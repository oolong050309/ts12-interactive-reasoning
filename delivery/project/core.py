"""Business-event evidence extraction and conclusion reconstruction."""

import json
import re

FIELDS = ("航司运营", "极端天气", "空域系统", "安保", "前序飞机晚到")
ALIASES = [
    ("航司运营", "航空公司运营因素", "承运人自身原因"),
    ("极端天气", "恶劣天气因素", "极端气象原因"),
    ("空域系统", "国家空域系统因素", "航空系统运行因素"),
    ("安保", "安检与安保因素", "安全检查原因"),
    ("前序飞机晚到", "前序航班飞机晚到", "前序飞机迟到因素"),
]
SYSTEM = """你是航班月度运营复核员。任务分三步：定位本期证据，提取五类归因分钟，判定最大项。只输出JSON对象 {"minutes":[数字或null共5项],"refs":[整数编号或null共5项],"top":[类别序号]}。两个5项数组的固定顺序是 1航司运营、2极端天气、3空域系统、4安保、5前序飞机晚到。refs填写对应材料编号。缺失用null，明确为零填0。top填最大正数的全部类别序号，升序；任一类别缺失或全零则top为空数组。只依据编号材料；后补的正式材料覆盖同一项。旧结果可能有错，未经证实的意见只用来定位复核项。不要输出其他文字。"""


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def leaders(minutes):
    if None in minutes or max(minutes) == 0:
        return []
    return [i for i, n in enumerate(minutes, 1) if n == max(minutes)]


def messages(case):
    notes = case["records"]
    if not notes or any(not isinstance(n, str) or not n.strip() for n in notes):
        raise ValueError("请提供至少一条非空的编号材料")
    text = f"分析对象：{case['subject']}。根据本期报表，哪类原因累计延误分钟最多？\n"
    text += "\n".join(f"材料{i} {n}" for i, n in enumerate(notes, 1))
    if case.get("previous") is not None:
        text += "\n上次结果：" + compact(case["previous"])
    if case.get("feedback"):
        text += "\n复核意见：" + case["feedback"]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def validate(result, records):
    if not isinstance(result, dict) or set(result) != {"minutes", "refs", "top"}:
        raise ValueError("需要 minutes、refs、top 三个字段")
    m, r, t = (result[k] for k in ("minutes", "refs", "top"))
    if not all(isinstance(a, list) for a in (m, r, t)) or len(m) != 5 or len(r) != 5:
        raise ValueError("数值和引用各需五项")
    for idx, (field, n, ref) in enumerate(zip(FIELDS, m, r)):
        known = [i for i, text in enumerate(records, 1) if any(word in text for word in ALIASES[idx])]
        if known and ref != known[-1]:
            raise ValueError(f"{field}应核对最新的材料{known[-1]}")
        if n is None and ref is None:
            continue
        if type(n) is not int or n < 0 or type(ref) is not int or not 1 <= ref <= len(records):
            raise ValueError(f"{field}数值或材料编号异常")
        if not re.search(rf"(?<![\d.,\-]){n}\s*分钟", records[ref - 1]):
            raise ValueError(f"材料{ref}中未找到数值{n}")
    if any(type(i) is not int for i in t) or t != leaders(m):
        raise ValueError("归因排序与中间数值不一致")
    return result


def conclusion(result):
    m, t = result["minutes"], result["top"]
    if None in m:
        return (
            "现有材料缺少"
            + "、".join(f for f, n in zip(FIELDS, m) if n is None)
            + "的分钟数，无法确定全部类别中的首位。"
        )
    if not t:
        return "五类记录均为零，本期没有可比较的正延误分钟。"
    return (
        "、".join(FIELDS[i - 1] for i in t)
        + ("并列最高" if len(t) > 1 else "最高")
        + f"，累计{max(m)}分钟"
        + ("（每类）。" if len(t) > 1 else "。")
    )


def changes(old, new):
    return [
        {"类别": name, "原分钟": a, "新分钟": b, "原证据": ra, "新证据": rb}
        for name, a, b, ra, rb in zip(
            FIELDS, old["minutes"], new["minutes"], old["refs"], new["refs"]
        )
        if (a, ra) != (b, rb)
    ]
