"""REFINER inference. The generator and critic only see the case and model/user text."""
from .api import Problem, checked_parse
from .common import conversation
from .core import compact

NO_HINT = "No hint"
STOPS = {
    "no_hint": "评价器未再指出问题，仍需依据材料判断正确性",
    "limit": "已达修订上限，评价器仍有异议",
    "repeated": "生成器重复了先前的结果，建议人工复核",
    "invalid_feedback": "评价器反馈格式异常，保留当前结果",
    "human_only": "已按人工反馈生成新结果，未调用评价器",
}


def draft_prompt(case):
    chat = conversation(case)
    chat[0]["content"] += "本次必须依次给出 minutes、refs、check、top 四个字段。"
    return chat


def critic_prompt(case, draft):
    # Only serialize whitelisted case content (including any earlier human feedback).
    evidence = draft_prompt(case)[1]["content"]
    return [
        {"role": "system", "content": (
            "你是航班月报评价器。按航司运营、极端天气、空域系统、安保、前序飞机晚到的顺序，"
            "对照最新编号材料检查草稿的分钟数 minutes 和引用 refs，缺失填 null，零和缺失不同。"
            "check 为最大和次大分钟数（可相等），缺项时为 [null,缺项类别编号...]。"
            "top 为所有并列最大正数类别编号，缺项或全零则为空。编号升序，从1开始。"
            "逐项检查延误分钟数、材料编号、比较依据、首位类别，列全发现的问题。"
            "旧答复可能有误，意见不等于正式订正。有效列表中的数据或编号错不属于格式错误。"
            "无误只输出 No hint。有误用一行简短中文说明每个错误的位置、类型和核对建议。"
            "类型用有缺项、有多余项或有误。涉及分钟数或引用时指明类别，可合并同类位置。"
            "例如“安保的材料编号有误。比较依据有缺项。请对照最新材料核对引用和大小关系。”"
            "不要给出正确数值或结论，不要输出 JSON、代码或完整答案。"
        )},
        {"role": "user", "content": evidence + "\n待评价草稿：\n" + draft},
    ]


def revision_prompt(case, draft, feedback, *, human=False):
    label = "人工反馈" if human else "评价器反馈"
    request = "根据最新材料复核所指的中间步骤，保留正确部分，更新后续比较和结论，重新输出完整JSON。"
    if not human and feedback == NO_HINT:
        request = "评价器没有发现问题，请保留正确结果并输出完整JSON。"
    return draft_prompt(case) + [
        {"role": "assistant", "content": draft},
        {"role": "user", "content": label + "：" + feedback + "\n" + request},
    ]


def valid_hint(text):
    """Accept short Chinese feedback, without interpreting or grading the diagnosis."""
    if not isinstance(text, str):
        return False
    message = text.strip()
    return (0 < len(message) <= 256 and NO_HINT.casefold() not in message.casefold()
            and not any(c in message for c in "{}[]`<>\r\n")
            and any("\u4e00" <= c <= "\u9fff" for c in message))


def check_limit(limit):
    if type(limit) is not int or not 0 <= limit <= 5:
        raise ValueError("max_revisions 必须是 0 到 5 的整数")


def refine(case, generate, max_revisions=1, *, previous=None, human=None, human_only=False,
           initial_draft=None):
    """One initial generation (or human-guided edit), then up to N critic-guided edits."""
    check_limit(max_revisions)
    if (previous is None) != (human is None) or (human_only and previous is None):
        raise ValueError("人工修订需要旧结果和反馈")

    def call(role, prompt):
        raw = generate(role, prompt)
        if not isinstance(raw, str) or (role == "generator" and not raw.strip()) or len(raw) > 16384 or any(
                0xD800 <= ord(c) <= 0xDFFF for c in raw):
            raise Problem(502, "invalid_output", f"{role} 没有返回可用文本")
        return raw

    def fingerprint(raw):
        parsed = checked_parse(raw)
        return compact(parsed) if parsed is not None else raw.strip()

    chat = (draft_prompt(case) if previous is None
            else revision_prompt(case, previous, human, human=True))
    if initial_draft is not None and (previous is not None or not isinstance(initial_draft, str)
                                      or not initial_draft.strip()):
        raise ValueError("评估时的固定首答必须是非空文本，且不能与人工修订同时使用")
    raw = first = call("generator", chat) if initial_draft is None else initial_draft
    if human is not None:
        case = dict(case, feedback=human)
    steps, seen = [], set()
    while True:
        step = {"draft": raw, "feedback": None}
        steps.append(step)
        key = fingerprint(raw)
        if human_only:
            stop = "human_only"
            break
        if key in seen:
            stop = "repeated"
            break
        seen.add(key)
        feedback = call("critic", critic_prompt(case, raw))
        step["feedback"] = feedback
        if feedback.strip() == NO_HINT:
            stop = "no_hint"
            break
        if not valid_hint(feedback):
            stop = "invalid_feedback"
            break
        if len(steps) > max_revisions:
            stop = "limit"
            break
        raw = call("generator", revision_prompt(case, raw, feedback))
    return dict(first_raw=first, raw=raw, stop=stop, steps=steps,
                revisions=len(steps) - 1, human_feedback=human)
