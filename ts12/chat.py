"""Natural-language TS12 chat. The client owns and resubmits the complete transcript."""
from .api import PROJECT, Problem, checked_parse, example, need, read, text_field
from .refiner import STOPS, refine
from core import FIELDS


CHAT_SYSTEM = (
    "你是 TS12 航班延误分析助手，请根据完整对话直接回应最后一条用户消息。"
    "用户的每一轮发言记为一条编号材料，允许一条材料包含多类数据。"
    "后续正式订正覆盖原数据，猜测和质疑只用于提示核对。先前的模型答复可能有误，不能作为新证据。"
    "如果用户需要解释变化、总结历史、询问依据或普通答疑，请用简洁中文直接回答。"
    "若没有足够材料，请用中文向用户说明还缺什么。"
    "用户要求分析或更新月报且有数据时，输出一个 JSON 对象，依次给出 minutes、refs、check、top。"
    "minutes 和 refs 按航司运营、极端天气、空域系统、安保、前序飞机晚到的顺序"
    "分别填写五类延误分钟数和证据所在的用户发言编号，从 1 开始。缺报填 null，明确为零填 0。"
    "check 为降序的最大与次大分钟数（允许相同），缺报时为 [null,缺报类别编号...]。"
    "top 为所有达到最大正数的类别编号，按升序排列，缺报或全零则为空数组。"
)


def chat_example():
    sample = example()
    first = sample["analyze"]
    second = sample["review"]
    return {"messages": [
        f"请分析{first['subject']}的航班延误情况，哪类原因累计延误时间最长？\n"
        + "\n".join(first["records"]),
        "刚收到一条" + second["add"][0] + second["feedback"],
    ]}


def _messages(history, message):
    chat = [{"role": "system", "content": CHAT_SYSTEM}]
    for i, pair in enumerate(history, 1):
        user, answer, raw = (pair[k] for k in ("user", "assistant", "raw"))
        if raw != answer:
            answer += "\n本轮模型原文：" + raw
        chat.append({"role": "user", "content": f"材料{i} {user}"})
        chat.append({"role": "assistant", "content": answer})
    chat.append({"role": "user", "content": f"材料{len(history) + 1} {message}"})
    return chat


def with_context(generate, *, dialogue=None, earlier=()):
    """Attach a complete transcript to every REFINER call for a single request.

    Keep the training prompts, checkpoint hashes and the refinement loop unchanged.
    For legacy reviews, the first prompt already contains the merged materials and
    most recent response. Restore the intervening exchanges just after the case.
    """
    conversational = dialogue is not None
    draft = feedback = None

    def call(role, prompt):
        nonlocal dialogue, draft, feedback
        if dialogue is None:
            dialogue = prompt[:2] + list(earlier) + prompt[2:]
        if role == "critic":
            instructions = prompt[0]["content"]
            if conversational:
                instructions += (
                    "用户每一轮发言算一条编号材料。区分用户的提问、意见和明确的订正。"
                    "允许自然语言答疑和追问，请核实是否忠于会话内容，避免要求非分析类回复提供四个字段。"
                )
            question = dialogue[-1]["content"] + "\n待评价草稿：\n" + draft
            messages = [{"role": "system", "content": instructions}] + dialogue[1:-1] + [
                {"role": "user", "content": question}]
            feedback = generate(role, messages)
            return feedback
        messages = dialogue
        if feedback is not None:
            if conversational:
                request = ("评价器反馈：" + feedback +
                           "\n结合完整会话修订上次答复，保持原有输出格式，直接回答用户的问题。")
                messages = dialogue + [{"role": "assistant", "content": draft},
                                       {"role": "user", "content": request}]
            else:
                messages = dialogue + prompt[-2:]
        draft = generate(role, messages)
        return draft

    return call


def _reply(raw, prediction):
    """Verbalize only model-provided fields. Never recompute rankings or evidence."""
    if prediction is None:
        if raw.lstrip().startswith(("{", "```json")):
            return "模型返回的分析格式不完整，请查看原文或要求重新分析。"
        return raw.strip()
    if isinstance(prediction.get("reply"), str) and prediction["reply"].strip():
        return prediction["reply"].strip()
    minutes, top = prediction.get("minutes"), prediction.get("top")
    if not (isinstance(minutes, list) and len(minutes) == len(FIELDS)
            and all(n is None or type(n) is int for n in minutes)
            and isinstance(top, list) and len(top) <= len(FIELDS)
            and all(type(i) is int and 1 <= i <= len(FIELDS) for i in top)):
        return "模型未给出完整的五类分钟数和首位类别，请查看原文或继续核对。"
    names = "、".join(FIELDS[i - 1] for i in top)
    headline = f"模型列出的首位延误原因是{names}。" if names else "模型没有给出首位延误原因。"
    values = [name + ("未报告" if n is None else f" {n} 分钟") for name, n in zip(FIELDS, minutes)]
    return headline + "\n\n" + "，".join(values) + "。"


def _replay(service, message, history):
    # No mutable server session is needed to reopen a recorded conversation.
    archive = read(PROJECT / "runs/delivery" / f"demo-{service.adapter}.json")
    first, review = chat_example()["messages"]
    if not history and message == first:
        return archive["initial"]["raw"]
    if len(history) == 1 and message == review:
        raw = archive["initial"]["raw"]
        if history[0] == {"user": first, "assistant": _offline_reply(raw), "raw": raw}:
            return archive["review"]["raw"]
    raise Problem(409, "replay_mismatch", "离线回放只支持内置两轮示例。自由对话请使用实时模式。")


def _offline_reply(raw):
    return "离线回放 · " + _reply(raw, checked_parse(raw))


def respond(service, message, history, human_only):
    text_field(message, "message", 4096)
    need(isinstance(history, list) and len(history) <= 127, "history 须为最多 127 轮的数组")
    for pair in history:
        need(isinstance(pair, dict) and set(pair) == {"user", "assistant", "raw"},
             "每轮必须包含且只包含 user、assistant 和 raw")
        text_field(pair["user"], "user", 4096)
        text_field(pair["assistant"], "assistant", 16384)
        text_field(pair["raw"], "raw", 16384)
    need(type(human_only) is bool, "human_only 需要布尔值")
    need(not human_only or (service.backend == "refiner" and history),
         "仅 REFINER 的后续对话可以跳过自动评价")
    extras = {}
    if service.backend == "replay":
        raw = _replay(service, message, history)
    else:
        chat = _messages(history, message)
        if service.backend == "refiner":
            try:
                case = dict(subject="本次会话", records=[h["user"] for h in history] + [message])
                trace = refine(case, with_context(service._generate, dialogue=chat),
                               service.max_revisions, human=message if history else None,
                               previous=history[-1]["raw"] if history else None,
                               human_only=human_only)
            except ValueError as exc:
                raise Problem(422, "context_too_long", "完整会话超出模型上下文，请新建对话") from exc
            raw = trace["raw"]
            extras["refinement"] = trace
            extras["audit"] = dict(status=trace["stop"], reason=STOPS[trace["stop"]], answer=None)
        else:
            raw = service._generate(chat)
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 16384 or any(
            0xD800 <= ord(c) <= 0xDFFF for c in raw):
        raise Problem(502, "invalid_output", "模型没有返回可用文本")
    prediction = checked_parse(raw)
    reply = _offline_reply(raw) if service.backend == "replay" else _reply(raw, prediction)
    if len(reply) > 16384:
        reply = "格式化后的分析过长，请查看模型原文。"
    return dict(reply=reply, raw=raw, prediction=prediction, turn=len(history) + 1,
                backend=service.backend, live=service.backend != "replay", model=service.model,
                adapter=service.adapter, **extras)
