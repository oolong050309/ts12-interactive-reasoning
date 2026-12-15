"""Crash-safe run metadata and prefix-checked, append-only generation logs."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

from .core import compact


def write(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def save(path, obj):
    write(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


@contextmanager
def exclusive(folder):
    from filelock import FileLock, Timeout

    folder.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(folder / ".lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        raise RuntimeError("已有进程在写入此实验目录") from None
    try:
        yield
    finally:
        lock.release()


def recorded(path, rows, batch_size, produce, fields):
    """Read completed IDs in order. Only repair a partial write at EOF."""
    with path.open("a+b") as file:
        file.seek(0)
        done = []
        while True:
            start = file.tell()
            line = file.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                file.truncate(start)
                break
            obj = json.loads(line)
            if (
                len(done) >= len(rows)
                or obj.get("id") != rows[len(done)]["id"]
                or any(not isinstance(obj.get(k), str) for k in fields)
            ):
                raise ValueError(f"{path} 记录顺序或字段异常，第 {len(done) + 1} 条")
            done.append(obj)
        file.seek(0, 2)
        for i in range(len(done), len(rows), batch_size):
            batch = rows[i : i + batch_size]
            data = produce(batch)
            if len(data) != len(batch):
                raise ValueError("模型输出条数与输入不一致")
            for row, item in zip(batch, data):
                if any(not isinstance(item.get(k), str) for k in fields):
                    raise ValueError("缺少原始回复")
                obj = dict(item, id=row["id"])
                file.write((compact(obj) + "\n").encode())
                done.append(obj)
            file.flush()
            if i == 0 or i // batch_size % 20 == 0 or len(done) == len(rows):
                print(f"{path.name} {len(done)}/{len(rows)}", flush=True)
        return done
