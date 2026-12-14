"""Rebuild all tasks offline from the complete OpenIntro airline_delay snapshot."""

import csv
import hashlib
import json
import random
from collections import Counter
from decimal import Decimal

from common import ROOT, assess
from core import compact
from scenarios import cases

SOURCE = ROOT / "source"
DATA = ROOT / "data"
SPLITS = ("train", "valid", "test")
HASHES = {
    "airline_delay.rda": "35b04fe3e3b2455ec4e213dc029b2c87d908e62e81e473b599fad990c7f80bbc",
    "airline_delay.csv": "81f0911f70c4a280135b7a40cd2d16e4fab4811f14b86d7628f369bc0ab6c0f9",
    "previous_airports.json": "b881c040c106cb049a18afa73ae599375e47045c55d45fce187070e0374d62cc",
}
FIELDS = ["carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def whole(value):
    n = Decimal(value)
    if n < 0 or n != int(n):
        raise ValueError(f"非负整数以外的分钟数 {value}")
    return int(n)


def records():
    for name, expected in HASHES.items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"源文件校验失败 {name}")
    rows = []
    with (SOURCE / "airline_delay.csv").open(encoding="utf-8", newline="") as file:
        for i, r in enumerate(csv.DictReader(file), 1):
            values = [whole(r[k]) if r[k] else None for k in FIELDS]
            if values.count(None) not in (0, 5):
                raise ValueError(f"记录 {i} 只有部分字段缺失，请核查源文件")
            subject = (
                f"{whole(r['year'])}年{whole(r['month'])}月 {r['carrier']}航司在{r['airport']}机场"
            )
            rows.append(dict(row=i, airport=r["airport"], subject=subject, minutes=values))
    if len(rows) != 3351 or len({r["subject"] for r in rows}) != 3351:
        raise ValueError("原始记录不完整或重复")
    return rows


def partition(rows):
    # Keep all 80 prior memberships. Allocate large remaining airports first.
    owner = json.loads((SOURCE / "previous_airports.json").read_text(encoding="utf-8-sig"))
    counts = Counter(r["airport"] for r in rows)
    if not set(owner) <= set(counts) or len(counts) != 360:
        raise ValueError("机场清单异常")
    budget = dict(zip(SPLITS, (252, 36, 72)))
    remaining = dict(zip(SPLITS, (2346, 335, 670)))
    for a, s in owner.items():
        budget[s] -= 1
        remaining[s] -= counts[a]
    pending = sorted(set(counts) - set(owner))
    random.Random(1207).shuffle(pending)
    for a in sorted(pending, key=counts.get, reverse=True):
        s = max((s for s in SPLITS if budget[s]), key=lambda k: remaining[k] / budget[k])
        owner[a] = s
        budget[s] -= 1
        remaining[s] -= counts[a]
    return owner


def build():
    rows = records()
    owner = partition(rows)
    groups = {s: [] for s in SPLITS}
    for r in rows:
        for kind, case, gold in cases(r):
            x = dict(
                id=f"bts-{r['row']}-{kind}",
                row=r["row"],
                airport=r["airport"],
                kind=kind,
                case=case,
                gold=gold,
            )
            if not assess(compact(gold), x)["exact"]:
                raise ValueError(f"参考值与证据不匹配 {x['id']}")
            groups[owner[r["airport"]]].append(x)
    for s in SPLITS:
        random.Random(1207).shuffle(groups[s])
    return groups


def prepare(verify=False):
    groups = build()
    manifest = dict(
        source=HASHES,
        raw_rows=3351,
        airports=360,
        missing_rows=8,
        cases=sum(map(len, groups.values())),
        splits={},
    )
    if manifest["cases"] != 20066:
        raise ValueError("案例总数异常")
    DATA.mkdir(exist_ok=True)
    for split, rows in groups.items():
        file = DATA / f"{split}.jsonl"
        content = "".join(compact(r) + "\n" for r in rows).encode("utf-8")
        if verify:
            if file.read_bytes() != content:
                raise ValueError(f"{file} 与原始记录不匹配，请重新执行 python prepare.py")
        else:
            file.write_bytes(content)
        manifest["splits"][split] = dict(
            airports=len({x["airport"] for x in rows}),
            raw_rows=len({x["row"] for x in rows}),
            cases=len(rows),
            kinds=dict(Counter(x["kind"] for x in rows)),
            sha256=digest(file),
        )
    file = DATA / "manifest.json"
    if verify:
        if json.loads(file.read_text(encoding="utf-8-sig")) != manifest:
            raise ValueError("清单校验失败")
    else:
        file.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="重新构造并逐字节核验，保留现有文件")
    result = prepare(parser.parse_args().check)
    for split, info in result["splits"].items():
        print(
            split,
            info["airports"],
            "airports",
            info["raw_rows"],
            "rows",
            info["cases"],
            "tasks",
            info["kinds"].get("unreported", 0),
            "unreported",
        )
