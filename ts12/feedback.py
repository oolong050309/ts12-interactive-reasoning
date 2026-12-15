"""Training labels and offline error locations. Never pass reference answers to inference."""
import re

from .api import checked_parse
from .refiner import NO_HINT, valid_hint
from .core import FIELDS


FORMAT_HINT = "草稿格式有误，请检查四个字段和两个五项列表是否完整。"
_NAMES = {"minutes": "延误分钟数", "refs": "材料编号", "check": "比较依据", "top": "首位类别"}
_ADVICE = {
    "minutes": "请核对最新材料中的数值。",
    "refs": "请核对最新的正式记录。",
    "check": "请检查缺报类别或重新比较最大值与次大值。",
    "top": "请核对五类分钟数和并列情况。",
}
_SHORT = {"minutes": "数值", "refs": "引用", "check": "大小关系", "top": "并列情况"}
_FORMAT = {("format", 0): "有误"}


def _difference(value, expected):
    if value is None:
        return "有缺项"
    if expected is None:
        return "有多余项"
    return "有误"


def _issues(target, draft):
    """Keep malformed structures separate from errors at comparable positions."""
    # Match common.assess when a model wraps its JSON in a Markdown code fence.
    if isinstance(draft, str):
        draft = draft.strip()
        if draft.startswith("```") and draft.endswith("```"):
            draft = draft.partition("\n")[2][:-3].strip()
    obj = checked_parse(draft) if isinstance(draft, str) else None
    if obj is None or obj.keys() - _NAMES.keys():
        return _FORMAT
    for values in obj.values():
        if not isinstance(values, list) or any(v is not None and type(v) is not int for v in values):
            return _FORMAT
    if any(len(obj.get(field, ())) != len(FIELDS) for field in ("minutes", "refs")):
        return _FORMAT

    errors = {}
    for field in _NAMES:
        if field not in obj:
            # A missing comparison or conclusion counts as a field-level omission.
            errors[field, 0] = "有缺项"
            continue
        values, expected = obj[field], target[field]
        if field in ("minutes", "refs"):
            for i, (value, gold) in enumerate(zip(values, expected), 1):
                if value != gold:
                    errors[field, i] = _difference(value, gold)
        elif len(values) != len(expected):
            errors[field, 0] = "有缺项" if len(values) < len(expected) else "有多余项"
        else:
            for value, gold in zip(values, expected):
                if value != gold:
                    errors[field, 0] = _difference(value, gold)
                    break
    return errors


def issues(target, draft: str) -> set[tuple]:
    """Return the complete unordered set of (field, position, edit type)."""
    return {(field, pos, kind) for (field, pos), kind in _issues(target, draft).items()}


def locations(target, draft: str) -> set[tuple]:
    """Return all wrong fields, indexed from 1 for categories and 0 for whole lists."""
    return set(_issues(target, draft))


def oracle(target, draft: str) -> str:
    """Describe the affected slots and edit types without quoting either answer."""
    errors = _issues(target, draft)
    if not errors:
        return NO_HINT
    if ("format", 0) in errors:
        return FORMAT_HINT
    groups = {}
    for (field, position), kind in errors.items():
        names = groups.setdefault(field, {}).setdefault(kind, [])
        if position:
            names.append(FIELDS[position - 1])
    sentences = []
    for field, kinds in groups.items():
        clauses = []
        for kind, names in kinds.items():
            prefix = "、".join(names) + "的" if names else ""
            clauses.append(prefix + _NAMES[field] + kind)
        sentences.append("，".join(clauses))
    if len(groups) == 1:
        return sentences[0] + "，" + _ADVICE[next(iter(groups))]
    checks = [_SHORT[field] for field in groups]
    return "。".join(sentences) + "。请对照最新材料核对" + "、".join(checks[:-1]) + "和" + checks[-1] + "。"


# Only explicit diagnoses count. An instruction like "请核对五类分钟数" has no location.
_CATEGORY = "(?:" + "|".join(map(re.escape, FIELDS)) + ")"
_CLAIM = re.compile(
    rf"(?:(?P<names>{_CATEGORY}(?:、{_CATEGORY})*)的(?P<indexed>延误分钟数|材料编号)"
    r"|(?P<whole>比较依据|首位类别|草稿格式))(?P<kind>有缺项|有多余项|有误)"
)
_FIELDS_BY_NAME = {name: key for key, name in _NAMES.items()}
_FIELDS_BY_NAME["草稿格式"] = "format"
_NOTES = {s.rstrip("。") for s in _ADVICE.values()}
_NOTES.update({FORMAT_HINT.split("，")[1].rstrip("。"), "请重新核对比较依据"})
_ITEM = "(?:" + "|".join(map(re.escape, _SHORT.values())) + ")"
_MULTI_NOTE = re.compile(rf"请对照最新材料核对{_ITEM}(?:、{_ITEM})*和{_ITEM}")


def feedback_issues(text: str) -> set[tuple]:
    """Parse complete clauses only. Check No hint separately when scoring clean drafts."""
    if not valid_hint(text):
        return set()
    result = set()
    for part in re.split(r"[，。；,.;]", text.strip()):
        part = part.strip()
        if not part or part in _NOTES or _MULTI_NOTE.fullmatch(part):
            continue
        match = _CLAIM.fullmatch(part)
        if not match:
            return set()
        if match["whole"]:
            result.add((_FIELDS_BY_NAME[match["whole"]], 0, match["kind"]))
        else:
            key = _FIELDS_BY_NAME[match["indexed"]]
            result.update((key, FIELDS.index(name) + 1, match["kind"])
                          for name in match["names"].split("、"))
    return result


def feedback_locations(text: str) -> set[tuple]:
    """Read explicit locations in both single-issue and grouped Chinese feedback."""
    return {(field, pos) for field, pos, _ in feedback_issues(text)}
