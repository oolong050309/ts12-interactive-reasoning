"""Bundle the browser UI with a source record and the measured V2 review, without a model."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ts12 import Algorithm, chat_example


def preview_html():
    service = Algorithm("replay")
    fixture = dict(health=service.health(), example=chat_example(), turns=[])
    history = []
    for message in fixture["example"]["messages"]:
        result = service.chat(message=message, history=history)
        fixture["turns"].append(result)
        history.append(dict(user=message, assistant=result["reply"], raw=result["raw"]))
    data = json.dumps(fixture, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    template = (ROOT / "docs/console.html").read_text(encoding="utf-8")
    marker = "const preview = null;"
    if template.count(marker) != 1:
        raise ValueError("找不到示例数据插入位置")
    return template.replace(marker, f"const preview = {data};")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New .html file")
    output = parser.parse_args().output
    if output.suffix.lower() != ".html" or output.exists():
        parser.error("请指定新的 HTML 文件名")
    output.write_text(preview_html(), encoding="utf-8")
