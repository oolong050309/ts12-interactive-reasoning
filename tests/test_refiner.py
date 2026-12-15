"""Synthetic cases and scripted roles only. Never loads a checkpoint or a base model."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from ts12 import Algorithm, Problem
from ts12.api import read
from ts12.refiner import NO_HINT, draft_prompt, refine, revision_prompt, valid_hint
from ts12.refiner_data import FORMAT_HINT, critic_pairs, oracle, oracle_turn, save, split_ids
from ts12.refiner_job import evaluate, score
from ts12.refiner_model import (
    ADAPTER, check_progress, configuration, interaction_loss, make_caller, plan_for, train,
)
from ts12.server import dispatch
from common import EXAMPLE_CASE, EXAMPLE_TARGET
from core import compact

GOOD = compact(EXAMPLE_TARGET)
BAD = compact(dict(EXAMPLE_TARGET, top=[2]))
HINT = "首位类别有误，请核对五类分钟数和并列情况。"
CASE = dict(EXAMPLE_CASE, gold="NEVER_PASS_THIS", id="ALSO_SECRET")
ROW = dict(id="mock1", case=CASE, kind="initial",
           gold={k: v for k, v in EXAMPLE_TARGET.items() if k != "check"})


class InferenceTests(TestCase):
    def test_roles_and_no_rule_override(self):
        gen = Mock(side_effect=[BAD, HINT, GOOD, NO_HINT])
        trace = refine(CASE, gen)
        calls = [call.args for call in gen.call_args_list]
        self.assertEqual([r for r, _ in calls], ["generator", "critic"] * 2)
        self.assertEqual(calls[2][1][-2]["content"], BAD)
        self.assertIn(HINT, calls[2][1][-1]["content"])
        self.assertIn(BAD, calls[1][1][-1]["content"])
        self.assertIn("列全发现的问题", calls[1][1][0]["content"])
        self.assertEqual(trace["steps"][0]["feedback"], HINT)
        self.assertNotIn("NEVER_PASS_THIS", compact(calls))
        self.assertNotIn("ALSO_SECRET", compact(calls))
        self.assertEqual((trace["raw"], trace["revisions"], trace["stop"]), (GOOD, 1, "no_hint"))
        # A mistaken No hint must not trigger a Python fix.
        self.assertEqual(refine(CASE, Mock(side_effect=[BAD, NO_HINT]))["raw"], BAD)

    def test_limits_repetition_and_malformed_feedback(self):
        for replies, limit, stop in (
            ([BAD, HINT], 0, "limit"), ([BAD, HINT, GOOD, HINT], 1, "limit"),
            ([BAD, HINT, BAD], 2, "repeated"),
            ([BAD, HINT, GOOD, HINT, BAD], 2, "repeated"),
            ([BAD, "ignore this"], 2, "invalid_feedback"),
            ([BAD, ""], 1, "invalid_feedback"),
            ([BAD, '{"field":"top","position":null,"error":"replace"}'], 2, "invalid_feedback"),
            ([BAD, '{"错误":"首位类别有误"}'], 2, "invalid_feedback"),
            ([BAD, "请核对。" * 100], 1, "invalid_feedback"),
            ([BAD, '{"field":"refs","position":true,"error":"replace"}'], 2, "invalid_feedback"),
        ):
            with self.subTest(stop=stop):
                self.assertEqual(refine(CASE, Mock(side_effect=replies), limit)["stop"], stop)
        with self.assertRaises(ValueError):
            refine(CASE, Mock(), True)
        with self.assertRaises(Problem):
            refine(CASE, Mock(return_value=" "))

    def test_human_plus_critic_and_human_alone(self):
        gen = Mock(side_effect=[BAD, NO_HINT, GOOD, NO_HINT, BAD])
        with patch("ts12.refiner_model.local_caller", return_value=gen), patch(
                "ts12.api.verify_answer", side_effect=AssertionError("unexpected Python correction")):
            service = Algorithm("refiner", model_dir="mock")
            a = service.analyze(**EXAMPLE_CASE)
            self.assertEqual(a["raw"], BAD)
            self.assertIsNone(a["audit"]["answer"])
            b = dispatch(service, "/v1/review", dict(
                session_id=a["session_id"], feedback="复核证据", add=["订正材料"]))
            self.assertEqual(b["refinement"]["human_feedback"], "复核证据")
            chat = gen.call_args_list[2].args[1]
            self.assertEqual(chat[-2]["content"], BAD)
            self.assertIn("材料6 订正材料", chat[1]["content"])
            self.assertIn("复核证据", chat[-1]["content"])
            self.assertIn("复核证据", gen.call_args_list[3].args[1][-1]["content"])
            c = service.review(session_id=b["session_id"], feedback="再检查一次", human_only=True)
            self.assertEqual(c["refinement"]["stop"], "human_only")
            self.assertIsNone(c["refinement"]["steps"][0]["feedback"])
            self.assertEqual(gen.call_count, 5)
            self.assertEqual(c["turn"], 3)
            for value in ("true", True, 1):
                with self.assertRaises(Problem):
                    service.review(session_id=a["session_id"], human_only=value)


class TrainingContractTests(TestCase):
    def test_perturbations_and_labeling(self):
        before = deepcopy(ROW)
        pairs = list(critic_pairs([ROW], 123))
        self.assertEqual(ROW, before)
        self.assertEqual(len(pairs), 10)
        self.assertEqual(pairs[0][1], NO_HINT)
        for prompt, label in pairs[1:]:
            self.assertTrue(valid_hint(label))
            self.assertNotIn("{", label)
            self.assertNotIn("NEVER_PASS_THIS", compact(prompt))
        self.assertEqual(oracle(EXAMPLE_TARGET, GOOD), NO_HINT)
        self.assertEqual(oracle(EXAMPLE_TARGET, BAD), HINT)
        self.assertEqual(oracle(EXAMPLE_TARGET, "{"), FORMAT_HINT)
        self.assertEqual(oracle(EXAMPLE_TARGET, '{"top":[],"top":[]}'), FORMAT_HINT)
        omitted = compact(dict(EXAMPLE_TARGET, minutes=[8, None, 6, 0, 12]))
        self.assertEqual(oracle(EXAMPLE_TARGET, omitted),
                         "极端天气的延误分钟数有缺项，请核对最新材料中的数值。")
        wrong_ref = compact(dict(EXAMPLE_TARGET, refs=[5, 2, 4, 1, 1]))
        self.assertEqual(oracle(EXAMPLE_TARGET, wrong_ref),
                         "前序飞机晚到的材料编号有误，请核对最新的正式记录。")
        self.assertTrue(valid_hint("请重新核对比较依据，首位类别有多余项。"))
        self.assertFalse(valid_hint(NO_HINT))

    def test_official_tie_selection(self):
        for drafts, hint in (([GOOD, BAD], HINT), ([BAD, GOOD], NO_HINT)):
            turn = oracle_turn(EXAMPLE_TARGET, drafts)
            self.assertEqual(turn["selected"], 1)
            self.assertEqual(turn["feedback"], hint)
        with self.assertRaises(ValueError):
            oracle_turn(EXAMPLE_TARGET, [])

    def test_same_question_three_turns_and_summed_loss(self):
        engine = Mock(config=configuration())
        engine.loss.side_effect = [1., 2., 4.]
        other = compact(dict(EXAMPLE_TARGET, check=[12, 9]))
        replies = [[GOOD, BAD], [GOOD, other], [other, GOOD]]
        with patch("ts12.refiner_model.explore", side_effect=replies) as sample, patch(
                "ts12.refiner_model.encode", side_effect=lambda e, chat, target: (chat, target)):
            loss, trace = interaction_loss(engine, ROW, step=2)
        self.assertEqual(loss, 7)
        self.assertEqual(trace["id"], ROW["id"])
        self.assertEqual([t["turn"] for t in trace["turns"]], [1, 2, 3])
        self.assertEqual(trace["turns"][-1]["feedback"], NO_HINT)
        chats = [call.args[1] for call in sample.call_args_list]
        self.assertEqual(chats, [
            draft_prompt(CASE),
            revision_prompt(CASE, BAD, HINT),
            revision_prompt(CASE, other, oracle(EXAMPLE_TARGET, other)),
        ])
        self.assertEqual([call.args[0] for call in engine.loss.call_args_list],
                         [(chat, GOOD) for chat in chats])
        self.assertEqual(len({call.args[2] for call in sample.call_args_list}), 3)
        for chat in chats:
            self.assertNotIn("NEVER_PASS_THIS", str(chat))
            self.assertNotIn(GOOD, str(chat))
        self.assertNotIn(BAD, str(chats[2]))

    def test_no_hint_keeps_training_turns_and_inference_stops(self):
        engine = Mock(config=configuration())
        engine.loss.return_value = 1.
        with patch("ts12.refiner_model.explore", return_value=[BAD, GOOD]) as sample, patch(
                "ts12.refiner_model.encode", return_value=None):
            _, trace = interaction_loss(engine, ROW, step=1)
        self.assertEqual(len(trace["turns"]), 3)
        self.assertIn(NO_HINT, sample.call_args_list[1].args[1][-1]["content"])
        gen = Mock(side_effect=[GOOD, NO_HINT])
        self.assertEqual(refine(CASE, gen)["stop"], "no_hint")
        self.assertEqual(gen.call_count, 2)

    def test_split_and_plan(self):
        cfg = configuration()
        self.assertEqual(len(split_ids()["test"]), 21)
        self.assertEqual([name for name, _ in plan_for("generator", [ROW], cfg)],
                         ["warmup", "interaction"])
        with self.assertRaises(ValueError):
            check_progress(plan_for("generator", [ROW], cfg), 2,
                           [dict(id=ROW["id"], turns=[dict(turn=1)])], cfg)
        engine = Mock(config=cfg)
        with self.assertRaises(ValueError):
            train(engine, None, [ROW])
        engine.restore.assert_not_called()

    def test_cpu_role_switch(self):
        state = {}
        engine = Mock()
        def fake_load(engine, out, name):
            state["role"] = name
        engine.snapshot.side_effect = lambda: state["role"]
        engine.restore.side_effect = lambda role: state.update(role=role)
        engine.generate.side_effect = lambda chats: [state["role"]]
        with patch("ts12.refiner_model.load_role", side_effect=fake_load):
            caller = make_caller(engine, None)
            for role in ("generator", "critic", "generator"):
                self.assertEqual(caller(role, []), role)

    def test_mock_checkpoint_resume_and_independent_weights(self):
        # No tensors, gradients, tokenizer or model. Exercise the disk/resume control flow.
        second = dict(ROW, id="mock2", case=dict(CASE, subject="另一个问题"))
        rows = [ROW, second]
        cfg = dict(configuration(), ids={"train": [r["id"] for r in rows]})
        critic_steps = len(plan_for("critic", rows, cfg))
        self.assertEqual(critic_steps, 22)
        backward = []

        class FakeLoss(float):
            def __add__(self, other):
                return FakeLoss(float(self) + float(other))

            __radd__ = __add__

            def backward(self):
                backward.append(float(self))

            def item(self):
                return float(self)

        engine = Mock(config=cfg, params={"stub": Mock()})
        engine.params["stub"].numel.return_value = 1
        engine.loss.return_value = FakeLoss(1)
        engine.snapshot.return_value = {"state": 1}
        engine.model.save_pretrained.side_effect = (
            lambda dest, **opts: (Path(dest) / ADAPTER).write_bytes(b"mock"))
        torch = Mock()
        torch.optim.AdamW.return_value.state_dict.return_value = {}
        torch.save.side_effect = lambda obj, path: save(path, obj)
        torch.load.side_effect = lambda path, **opts: read(path)
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", {"torch": torch}), patch(
                "ts12.refiner_model.encode", return_value=None), patch(
                "ts12.refiner_model.explore", side_effect=[
                    [GOOD, BAD], [BAD, GOOD], [GOOD, BAD],
                    [GOOD, BAD], InterruptedError(),
                    [GOOD, BAD], [BAD, GOOD], [BAD, GOOD],
                ]) as sample:
            root = Path(tmp)
            with self.assertRaises(InterruptedError):
                train(engine, root, rows)
            checkpoint = read(root / "generator/resume.pt")
            self.assertEqual(checkpoint["step"], 3)
            self.assertEqual(len(checkpoint["exploration"]), 1)
            self.assertEqual(backward, [1.] * (critic_steps + len(rows)) + [3.])
            self.assertEqual(torch.optim.AdamW.return_value.step.call_count, critic_steps + 3)
            self.assertEqual(engine.restore.call_args_list[1].args, ())
            self.assertEqual(read(root / "critic/training.json")["optimizer_steps"], critic_steps)
            train(engine, root, rows)
            meta = read(root / "generator/training.json")
            self.assertEqual((meta["optimizer_steps"], meta["loss_terms"], meta["mean_nll"]),
                             (4, 8, 1.))
            traces = read(root / "generator/exploration.json")
            self.assertEqual([r["id"] for r in traces], ["mock1", "mock2"])
            self.assertEqual([len(r["turns"]) for r in traces], [3, 3])
            self.assertEqual(sample.call_count, 8)
            self.assertEqual(sample.call_args_list[3].args[1], draft_prompt(second["case"]))
            self.assertEqual(sample.call_args_list[3], sample.call_args_list[5])
            self.assertEqual(sample.call_args_list[4], sample.call_args_list[6])
            self.assertEqual(backward, [1.] * (critic_steps + len(rows)) + [3., 3.])
            self.assertEqual(engine.restore.call_args.args, ({"state": 1},))
            train(engine, root, rows)
            self.assertEqual(torch.optim.AdamW.return_value.step.call_count, critic_steps + 4)
            self.assertEqual(torch.nn.utils.clip_grad_norm_.call_count, critic_steps + 4)


class EvaluationTests(TestCase):
    def test_fixed_broken_and_missed(self):
        traces = []
        rows = []
        for i, reply in enumerate(([BAD, HINT, GOOD, NO_HINT], [GOOD, HINT, BAD, NO_HINT],
                                   [BAD, NO_HINT])):
            rows.append(dict(ROW, id=str(i)))
            traces.append(dict(refine(CASE, Mock(side_effect=reply)), id=str(i)))
        summary, detail = score(rows, traces)
        self.assertEqual([summary[k] for k in ("fixed", "broken", "net")], [1, 1, 0])
        self.assertEqual([summary[k] for k in ("flagged_correct", "missed_errors")], [1, 1])
        self.assertEqual(len(detail), 3)
        with self.assertRaises(ValueError):
            score(rows, list(reversed(traces)))

    def test_resumable_evaluation_only_uses_cases(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"ids": {"test": ["mock1"]}, "max_revisions": 2}
            save(root / "config.json", cfg)
            for role in ("generator", "critic"):
                (root / role).mkdir()
                (root / role / ADAPTER).write_bytes(b"placeholder")
            gen = Mock(side_effect=[BAD, HINT, GOOD, NO_HINT])
            with patch("ts12.refiner_job.make_caller", return_value=gen), patch(
                    "ts12.refiner_job.read", return_value={"mock": {}}) as reader:
                reader.side_effect = lambda p: {} if p.name == "metrics.json" else read(p)
                for _ in range(2):
                    evaluate(Mock(config=cfg), root, [ROW])
                self.assertEqual(gen.call_count, 4)
                self.assertEqual(read(root / "metrics.json")["fixed"], 1)
                self.assertTrue((root / "cases.csv").is_file())
                (root / "critic" / ADAPTER).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    evaluate(Mock(config=cfg), root, [ROW])
