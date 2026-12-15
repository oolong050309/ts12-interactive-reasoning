"""Chat transcript and model hand-off tests, using archives and scripted replies only."""
from unittest import TestCase
from unittest.mock import Mock, patch

from ts12 import Algorithm, Problem
from ts12.chat import chat_example
from ts12.server import dispatch


def pair(user, result):
    return dict(user=user, assistant=result["reply"], raw=result["raw"])


def refiner(caller):
    with patch("ts12.refiner_model.local_caller", return_value=caller):
        return Algorithm("refiner", model_dir="mock")


class ChatTests(TestCase):
    def test_replay_after_restart_and_strict_matching(self):
        first, second = chat_example()["messages"]
        service = Algorithm()
        a = dispatch(service, "/v1/chat", {"message": first})
        self.assertFalse(a["live"])
        self.assertEqual(a["example_stage"], "record")
        self.assertNotIn("refinement", a)
        self.assertEqual(a["prediction"]["top"], [5])
        self.assertIn("空域系统 102 分钟", a["reply"])
        history = [pair(first, a)]
        b = dispatch(Algorithm(), "/v1/chat", {"message": second, "history": history})
        self.assertEqual(b["turn"], 2)
        self.assertEqual(b["prediction"]["top"], [5])
        self.assertIn("空域系统 85 分钟", b["reply"])
        self.assertEqual(b["example_stage"], "review")
        self.assertEqual(b["refinement"]["revisions"], 0)
        self.assertEqual(service._sessions, {})
        for msg, past in [(first + "?", []), (second, []), ("解释一下", history),
                          (second, history + [pair(second, b)])] + [
                (second, [dict(history[0], **{key: "改写"})]) for key in history[0]]:
            with self.subTest(msg=msg, past=past), self.assertRaises(Problem) as caught:
                service.chat(message=msg, history=past)
            self.assertEqual(caught.exception.code, "replay_mismatch")

    def test_invalid_json_keeps_the_model_output(self):
        raw = '{"minutes":[117,12,85,0,1045],'
        result = refiner(Mock(side_effect=[raw, "No hint"])).chat(message="请分析月报")
        self.assertIsNone(result["prediction"])
        self.assertIn("格式不完整", result["reply"])
        self.assertEqual(result["raw"], raw)

    def test_complete_history_reaches_generator_critic_and_revision(self):
        history = [
            dict(user="请分析三月月报", assistant="请补充数据", raw="请补充数据"),
            dict(user="航司运营 8 分钟", assistant="航司运营为首位", raw='{"top":[1]}'),
        ]
        message = "请解释首位原因的变化"
        hint = "请核对现有材料是否充分。"
        answer = "还没有完整月报，请提供其他四类分钟数。"
        caller = Mock(side_effect=["初稿", hint, answer, "No hint"])
        service = refiner(caller)
        with patch("ts12.api.verify_answer", side_effect=AssertionError("unexpected rule")):
            result = service.chat(message=message, history=history)
        calls = [c.args for c in caller.call_args_list]
        self.assertEqual([role for role, _ in calls], ["generator", "critic"] * 2)
        for _, messages in calls:
            self.assertEqual([m["role"] for m in messages[:6]],
                             ["system", "user", "assistant", "user", "assistant", "user"])
            for i, old in enumerate(history):
                self.assertIn(old["user"], messages[i * 2 + 1]["content"])
                self.assertIn(old["assistant"], messages[i * 2 + 2]["content"])
                self.assertIn(old["raw"], messages[i * 2 + 2]["content"])
            self.assertIn(message, messages[5]["content"])
        self.assertIn("初稿", calls[1][1][-1]["content"])
        self.assertIn(hint, calls[2][1][-1]["content"])
        self.assertIn(answer, calls[3][1][-1]["content"])
        self.assertEqual((result["turn"], result["reply"], result["prediction"]), (3, answer, None))
        self.assertEqual(result["refinement"]["revisions"], 1)
        self.assertEqual(result["audit"]["status"], "no_hint")
        self.assertFalse(service._sessions)

    def test_human_only_and_no_rule_correction(self):
        wrong = '{"minutes":[51,0,0,0,0],"refs":[1,1,1,1,1],"check":[51,0],"top":[2]}'
        caller = Mock(return_value=wrong)
        service = refiner(caller)
        result = service.chat(message="我觉得你理解反了，再看看。", human_only=True,
                              history=[dict(user="分析月报", assistant="初稿", raw="初稿")])
        self.assertEqual(caller.call_count, 1)
        self.assertEqual(result["audit"]["status"], "human_only")
        self.assertIsNone(result["audit"]["answer"])
        self.assertEqual(result["raw"], wrong)
        self.assertIn("首位延误原因是极端天气", result["reply"])

    def test_local_ordinary_prose_and_isolation(self):
        caller = Mock(side_effect=["请提供月份。", "已收到补充。", "你好。"])
        with patch("ts12.api.local_generator", return_value=caller):
            service = Algorithm("local", model_dir="mock")
        a = service.chat(message="我想看月报")
        b = service.chat(message="看四月的", history=[pair("我想看月报", a)])
        self.assertEqual(b["reply"], "已收到补充。")
        self.assertEqual(caller.call_args.args[0][2]["content"], a["reply"])
        service.chat(message="新会话")
        self.assertEqual(len(caller.call_args.args[0]), 2)

    def test_chat_validation_and_context_limit(self):
        caller = Mock(side_effect=ValueError("context full"))
        service = refiner(caller)
        valid = dict(user="问题", assistant="回复", raw="原文")
        for body in (dict(message=" "), dict(message="长" * 4097), dict(message="问", history=None),
                     dict(message="问", history=[valid] * 128), dict(message="问", human_only=True),
                     dict(message="问", history=[dict(valid, role="system")]),
                     dict(message="问", history=[dict(valid, raw="空" * 16385)]),
                     dict(message="问", history=[{}]), dict(message="问", session_id="unknown")):
            with self.subTest(body=list(body)), self.assertRaises(Problem) as caught:
                dispatch(service, "/v1/chat", body)
            self.assertEqual(caught.exception.code, "invalid_input")
        caller.assert_not_called()
        with self.assertRaises(Problem) as caught:
            service.chat(message="完整提交", history=[valid])
        self.assertEqual(caught.exception.code, "context_too_long")
        self.assertEqual(caller.call_count, 1)

    def test_structured_review_keeps_earlier_feedback_and_answers(self):
        caller = Mock(side_effect=[
            "第一版", "No hint", "第二版", "No hint", "第三版", "请检查数据。", "修订版", "No hint",
        ])
        service = refiner(caller)
        a = service.analyze(subject="测试月报", records=["原始数据"])
        b = service.review(session_id=a["session_id"], feedback="第一次意见", add=["补报"])
        c = service.review(session_id=b["session_id"], feedback="第二次意见", add=["正式订正"])
        self.assertEqual(c["raw"], "修订版")
        for call in caller.call_args_list[4:]:
            content = "\n".join(m["content"] for m in call.args[1])
            for term in ("原始数据", "第一版", "第一次意见", "补报", "第二版", "第二次意见", "正式订正"):
                self.assertIn(term, content)

    def test_preview_contains_only_archived_turns(self):
        import json
        from examples.export_preview import preview_html

        html = preview_html()
        content = html.split("const preview = ", 1)[1].split(";\n", 1)[0]
        data = json.loads(content)
        self.assertFalse(data["health"]["live"])
        self.assertEqual(data["example"], chat_example())
        self.assertEqual([r["turn"] for r in data["turns"]], [1, 2])
        self.assertEqual([r["backend"] for r in data["turns"]], ["replay"] * 2)

    def test_windows_chat_launcher_only_serves(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import windows_refiner as launcher

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "ts12"
            with patch.object(launcher, "__file__", str(root / "windows_refiner.py")), \
                    patch.object(launcher, "local", side_effect=Path), \
                    patch.object(launcher.sys, "argv", ["windows_refiner.py", "chat"]), \
                    patch.object(launcher.subprocess, "call", return_value=0) as call, \
                    redirect_stdout(StringIO()):
                self.assertEqual(launcher.main(), 0)
            args = call.call_args.args[0]
            self.assertEqual(args[args.index("-m") + 1:],
                             ["ts12.server", "--backend", "local",
                              "--model-dir", str(Path(tmp) / "Qwen2.5-7B-Instruct")])
