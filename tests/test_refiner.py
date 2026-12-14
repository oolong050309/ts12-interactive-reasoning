"""Synthetic cases and scripted roles only. Never loads a checkpoint or a base model."""
from copy import deepcopy
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from ts12 import Algorithm, Problem
from ts12.api import read
from ts12.refiner import NO_HINT, refine, valid_hint
from ts12.refiner_data import critic_pairs, learning_pair, oracle, save, split_ids
from ts12.refiner_job import evaluate, score
from ts12.refiner_model import ADAPTER, configuration, make_caller, plan_for, train
from ts12.server import dispatch
from common import EXAMPLE_CASE, EXAMPLE_TARGET
from core import compact

GOOD = compact(EXAMPLE_TARGET)
BAD = compact(dict(EXAMPLE_TARGET, top=[2]))
HINT = '{"field":"top","position":null,"error":"replace"}'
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
        self.assertEqual(len(pairs), 6)
        self.assertEqual(pairs[0][1], NO_HINT)
        for prompt, label in pairs[1:]:
            self.assertTrue(valid_hint(label))
            self.assertNotIn("NEVER_PASS_THIS", compact(prompt))
        self.assertEqual(oracle(EXAMPLE_TARGET, GOOD), NO_HINT)
        self.assertEqual(oracle(EXAMPLE_TARGET, BAD), HINT)
        self.assertIn("invalid", oracle(EXAMPLE_TARGET, "{"))
        self.assertIn("invalid", oracle(EXAMPLE_TARGET, '{"top":[],"top":[]}'))
        omitted = compact(dict(EXAMPLE_TARGET, minutes=[8, None, 6, 0, 12]))
        self.assertEqual(oracle(EXAMPLE_TARGET, omitted),
                         '{"field":"minutes","position":2,"error":"missing"}')
        prompt, target, item = learning_pair(ROW, [BAD, GOOD], Random(1))
        self.assertEqual(item["selected"], 0)
        self.assertEqual(item["feedback"], HINT)
        self.assertEqual(target, GOOD)
        self.assertNotIn(GOOD, compact(prompt))
        self.assertEqual(prompt[-2]["content"], BAD)

    def test_split_and_plan(self):
        cfg = configuration()
        self.assertEqual(len(split_ids()["test"]), 21)
        self.assertEqual([name for name, _ in plan_for("generator", [ROW], cfg)],
                         ["warmup"] + ["explore"] * 3)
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
        cfg = dict(configuration(), ids={"train": [ROW["id"]]}, save_every=1)
        engine = Mock(config=cfg, params={"stub": Mock()})
        engine.params["stub"].numel.return_value = 1
        engine.loss.return_value.item.return_value = 0.0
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
                    [BAD, GOOD], InterruptedError(), [GOOD, BAD], [GOOD, BAD]
                ]) as sample:
            root = Path(tmp)
            with self.assertRaises(InterruptedError):
                train(engine, root, [ROW])
            self.assertEqual(read(root / "generator/resume.pt")["step"], 2)
            self.assertEqual(engine.restore.call_args_list[1].args, ())
            self.assertEqual(read(root / "critic/training.json")["optimizer_steps"], 6)
            train(engine, root, [ROW])
            self.assertEqual(read(root / "generator/training.json")["optimizer_steps"], 4)
            self.assertEqual(len(read(root / "generator/exploration.json")), 3)
            self.assertEqual(sample.call_count, 4)
            self.assertEqual(engine.loss.call_count, 10)
            self.assertEqual(engine.restore.call_args.args, ({"state": 1},))
            train(engine, root, [ROW])
            self.assertEqual(engine.loss.call_count, 10)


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
