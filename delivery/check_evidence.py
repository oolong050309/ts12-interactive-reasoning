"""Optional post-hoc consistency check. Uses records and predictions only."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"project"))
from core import ALIASES, FIELDS, leaders, validate
from common import proof, unique_object, invalid_constant


def verify_answer(records, raw):
    """Repair the comparison only if the model's extraction is fully grounded.

    A single category and a single integer minute value per record are required.
    For these synthetic reports a later authenticated revision has precedence.
    Do not use this rule to approve free-form or untrusted feedback.
    """
    try:
        x=json.loads(raw,object_pairs_hook=unique_object,parse_constant=invalid_constant)
        if not isinstance(x,dict) or not {"minutes","refs","top"} <= set(x) or set(x)-{"minutes","refs","top","check"}:
            raise ValueError("输出字段不完整或含未知字段")
        if not isinstance(records,list) or not records or not all(isinstance(t,str) for t in records):
            raise ValueError("材料格式无效")
        m,r=x["minutes"],x["refs"]
        if not all(isinstance(y,list) and len(y)==5 for y in (m,r)):
            raise ValueError("分钟或引用没有列齐五类")
        last={}
        for j,text in enumerate(records,1):
            if len(records)==1 and text=="本期报表未提供任何延误分钟明细。":
                continue
            keys=[i for i,names in enumerate(ALIASES) if any(s in text for s in names)]
            values=re.findall(r"(?<![0-9.,+\-])([0-9]+)\s*分钟",text)
            if len(keys)!=1 or len(values)!=1:
                raise ValueError(f"材料{j}超出单类别、单数值模板")
            k=keys[0]
            if k in last and not text.startswith("正式订正"):
                raise ValueError(f"材料{j}重复且没有正式订正标记")
            last[k]=(int(values[0]),j)
        for i,label in enumerate(FIELDS):
            if i not in last:
                if m[i] is not None or r[i] is not None:
                    raise ValueError(label+"缺报，应保留空值")
            elif (type(m[i]) is not int or type(r[i]) is not int or (m[i],r[i])!=last[i]):
                raise ValueError(label+"的提取值或引用与材料不符")
        out=dict(minutes=m,refs=r,top=leaders(m))
        validate(out,records)
        out["check"]=proof(m)
        if (type(x["top"]) is not list or not all(type(i) is int for i in x["top"])
                or x["top"]!=out["top"]):
            status="重算首位"
        elif x.get("check")!=out["check"]:
            status="补核比较依据"
        else:
            status="核验一致"
        return dict(status=status,answer=out)
    except (TypeError,ValueError,RecursionError) as e:
        return dict(status="转人工核对",reason=str(e),answer=None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path,nargs="?",default=ROOT/"project/runs/delivery/demo-round-2.json")
    args=p.parse_args()
    doc=json.loads(args.file.read_text(encoding="utf-8-sig"))
    sessions=[doc[k] for k in ("initial","review")] if "initial" in doc else [doc]
    for turn in sessions:
        print("模型原文",turn["raw"])
        out=verify_answer(turn["case"]["records"],turn["raw"])
        print("规则辅助",json.dumps(out,ensure_ascii=False))


if __name__=="__main__":
    main()
