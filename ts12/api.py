"""Inference adapter with bounded, process-local review sessions. No training on requests."""
import copy
import json
import os
from pathlib import Path
import secrets
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .check_evidence import verify_answer
from .common import REVIEW, conversation, invalid_constant, read_jsonl, unique_object
from .core import compact

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUNDLE = ROOT / "baseline/critic-v2"
BASE = "Qwen/Qwen2.5-7B-Instruct"
SAMPLE_ID = "bts-2243-supersede"
MAX_TURNS = 8


class Problem(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sample_case():
    # Only the input case is public here. No test label enters a prompt.
    return next(row["case"] for row in read_jsonl(DATA / "test.jsonl") if row["id"] == SAMPLE_ID)


def example():
    case = sample_case()
    return {
        "analyze": dict(subject=case["subject"], records=case["records"][:-1]),
        "review": dict(add=case["records"][-1:], feedback=case["feedback"]),
    }


def sample_result(reviewed):
    """First show the supplied record, then the real V2 output for the amended case."""
    if not reviewed:
        return compact(sample_case()["previous"]), dict(example_stage="record")
    trace = next(t for t in read_jsonl(BUNDLE / "traces.jsonl") if t["id"] == SAMPLE_ID)
    trace.pop("id")
    return trace["raw"], dict(example_stage="review", refinement=trace)


def need(ok, description):
    if not ok:
        raise Problem(422, "invalid_input", description)


def text_field(value, name, limit):
    need(isinstance(value, str) and 0 < len(value) <= limit and value.strip(),
         f"{name} 必须是 1 到 {limit} 个字符的非空文本")
    need(not any(0xD800 <= ord(c) <= 0xDFFF for c in value), "文本中有无效字符")
    return value.strip()


def records_field(value, minimum):
    need(isinstance(value, list) and minimum <= len(value) <= 32,
         f"材料须为包含 {minimum} 到 32 条文本的数组")
    return [text_field(s, "材料", 512) for s in value]


def checked_parse(raw):
    try:
        result = json.loads(raw, object_pairs_hook=unique_object, parse_constant=invalid_constant)
        if isinstance(result, dict):
            json.dumps(result, allow_nan=False, ensure_ascii=False).encode()
            return result
    except (ValueError, RecursionError):
        pass
    return None


def replay_generator():
    sample = example()
    initial = conversation(sample["analyze"])
    raw, _ = sample_result(False)
    review = sample["review"]
    number = len(sample["analyze"]["records"]) + 1
    prompt = f"材料{number} {review['add'][0]}\n{review['feedback']} 请重新核对并输出完整JSON。"
    second = initial + [{"role": "assistant", "content": raw}, {"role": "user", "content": prompt}]

    def generate(messages):
        if messages == initial:
            return raw
        if messages == second:
            return sample_result(True)[0]
        raise Problem(409, "replay_mismatch", "数据示例只支持预设的两步内容。新材料请使用实时模式。")
    return generate


def local_generator(model_dir):
    """Run only the generator shared by the V2 experiment."""
    from .refiner_model import check_model_dir, load_role, new_engine, validated_configuration
    cfg = validated_configuration(BUNDLE)
    engine = new_engine(check_model_dir(model_dir, cfg), cfg)
    load_role(engine, BUNDLE, "generator")

    def generate(messages):
        try:
            return engine.generate([messages])[0]
        except ValueError as exc:
            raise Problem(422, "context_too_long", "输入超出本地模型上下文，请缩短材料或新建会话") from exc
    return generate


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def compatible_generator(url, model):
    """Explicitly configured chat-completions deployment. Never accepts a URL from a request."""
    loc = urlsplit(url)
    if (loc.scheme not in ("http", "https") or not loc.hostname or loc.username
            or loc.password or loc.query or loc.fragment or not model):
        raise ValueError("请设置没有账号、查询参数和片段的完整对话端点，并指定模型名")
    token = os.getenv("TS12_API_KEY")
    if token and loc.scheme != "https" and loc.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("远端携带密钥时请使用 HTTPS")
    opener = build_opener(ProxyHandler({}), _NoRedirect())

    def generate(messages):
        body = json.dumps(dict(model=model, messages=messages, temperature=0,
                               max_tokens=165, stream=False), ensure_ascii=False).encode()
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        try:
            with opener.open(Request(url, data=body, headers=headers), timeout=90) as resp:
                return json.loads(resp.read(1_048_576))["choices"][0]["message"]["content"]
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError, TypeError,
                IndexError, RecursionError) as exc:
            raise Problem(502, "upstream_error", "外部服务请求失败或响应格式不匹配") from exc
    return generate


class Algorithm:
    """One fixed model per instance. A review creates a fresh, immutable session handle."""

    def __init__(self, backend="replay", *, model_dir=None, endpoint=None,
                 model=None, refiner_dir=BUNDLE, max_revisions=1):
        if backend not in ("local", "replay", "compatible", "refiner"):
            raise ValueError("未知后端")
        self.backend = backend
        self.model = BASE
        self.adapter = None
        if backend == "refiner":
            from .refiner import check_limit
            from .refiner_model import local_caller
            check_limit(max_revisions)
            if not model_dir:
                raise ValueError("REFINER 需要 --model-dir")
            self.max_revisions = max_revisions
            self.adapter = "refiner"
            self._generate = local_caller(model_dir, refiner_dir)
        elif backend == "compatible":
            self.model = model
            self._generate = compatible_generator(endpoint or "", model)
        elif backend == "local":
            if not model_dir:
                raise ValueError("本地推理需要 --model-dir")
            self.adapter = "generator"
            self._generate = local_generator(model_dir)
        else:
            self.adapter = "critic-v2"
            self._generate = replay_generator()
        self._sessions = {}
        self._lock = threading.Lock()

    def health(self):
        return dict(status="ready", backend=self.backend, model=self.model,
                    adapter=self.adapter, live=self.backend != "replay")

    def analyze(self, *, subject, records):
        case = dict(subject=text_field(subject, "subject", 160),
                    records=records_field(records, 1))
        return self._run(case, conversation(case), 1)

    def chat(self, *, message, history=None, human_only=False):
        """Process one complete conversation without a server-side session ID."""
        from .chat import respond
        with self._lock:
            return respond(self, message, [] if history is None else history, human_only)

    def review(self, *, session_id, feedback=None, add=None, human_only=False):
        need(type(human_only) is bool, "human_only 需要布尔值")
        need(not human_only or self.backend == "refiner", "human_only 仅适用于 REFINER")
        sid = text_field(session_id, "session_id", 100)
        with self._lock:
            self._expire()
            if sid not in self._sessions:
                raise Problem(404, "session_not_found", "会话不存在或已过期，请重新分析")
            _, case, history, turn = self._sessions[sid]
        need(turn < MAX_TURNS, "本次会话已满 8 轮，请重新分析")
        extra = records_field([] if add is None else add, 0)
        offset = len(case["records"])
        need(offset + len(extra) <= 32, "合并后材料最多 32 条")
        lines = [f"材料{i} {t}" for i, t in enumerate(extra, offset + 1)]
        if self.backend == "refiner":
            need(not human_only or feedback is not None or extra, "人工修订请提供意见或新增材料")
            merged = dict(case, records=case["records"] + extra)
            instruction = REVIEW if feedback is None else text_field(feedback, "feedback", 512)
            lines.append(instruction)
            prompt = history + [{"role": "user", "content": "\n".join(lines)}]
            return self._run(merged, prompt, turn + 1, previous=history[-1]["content"],
                             human=instruction, human_only=human_only)
        lines.append(REVIEW if feedback is None else
                     text_field(feedback, "feedback", 512) + " 请重新核对并输出完整JSON。")
        prompt = history + [{"role": "user", "content": "\n".join(lines)}]
        return self._run(dict(case, records=case["records"] + extra), prompt, turn + 1)

    def _expire(self):
        for key in list(self._sessions):
            if self._sessions[key][0] <= time.monotonic():
                del self._sessions[key]

    def _run(self, case, messages, turn, **review):
        with self._lock:
            extras = {}
            if self.backend == "refiner":
                from .chat import with_context
                from .refiner import refine, STOPS
                try:
                    generate = self._generate
                    if review:
                        generate = with_context(generate, earlier=messages[2:-2])
                    trace = refine(case, generate, self.max_revisions, **review)
                except ValueError as exc:
                    raise Problem(422, "context_too_long", "请缩短材料或新建会话") from exc
                raw = trace["raw"]
                extras["refinement"] = trace
                audit = dict(status=trace["stop"], reason=STOPS[trace["stop"]], answer=None)
            else:
                raw = self._generate(messages)
            if not isinstance(raw, str) or not raw.strip() or len(raw) > 16384 or any(
                    0xD800 <= ord(c) <= 0xDFFF for c in raw):
                raise Problem(502, "invalid_output", "模型没有返回可用文本")
            parsed = checked_parse(raw)
            if self.backend == "replay":
                _, extras = sample_result(turn == 2)
                audit = dict(status=extras.get("refinement", {}).get("stop", "record"), answer=None)
            elif self.backend != "refiner":
                audit = verify_answer(case["records"], raw) if parsed is not None else {
                    "status": "转人工核对", "reason": "模型输出不是有效 JSON 对象", "answer": None}
            history = messages + [{"role": "assistant", "content": raw}]
            self._expire()
            if len(self._sessions) >= 128:
                del self._sessions[next(iter(self._sessions))]
            sid = secrets.token_urlsafe(24)
            self._sessions[sid] = (time.monotonic() + 1800, case, history, turn)
            return dict(session_id=sid, turn=turn, backend=self.backend, model=self.model,
                        adapter=self.adapter, live=self.backend != "replay", case=copy.deepcopy(case),
                        raw=raw, prediction=parsed, audit=audit, **extras)
