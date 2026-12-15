"""Training data isolation, fixed first drafts, evaluation and recovery."""
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from ts12.api import read
from ts12.baseline import (
    DEFAULT_BASELINE, check_generator, draft_digest, evaluation_traces, initial_drafts, reuse_generator,
)
from ts12.feedback import oracle
from ts12.refiner import NO_HINT, refine
from ts12.refiner_data import load_split, save, supervision, training_archive
from ts12.refiner_job import evaluate, inspect_supervision, main, score
from ts12.refiner_model import ADAPTER, configuration, fit_role, plan_for, train
from ts12.common import EXAMPLE_CASE, EXAMPLE_TARGET
from ts12.core import compact
from ts12.common import reference


class DatasetTests(TestCase):
    def test_unique_model_errors_and_split_isolation(self):
        cfg = configuration(frozen_generator=True)
        report, rows, valid = inspect_supervision(cfg)
        test = load_split("test")
        self.assertEqual([len(items) for items in (rows, valid, test)], [203, 6, 21])
        self.assertEqual(len({r["row"] for r in rows + valid + test}), 230)
        sets = [{r["airport"] for r in part} for part in (rows, valid, test)]
        self.assertFalse(sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])
        self.assertEqual(report["train"]["sources"], {"synthetic": 2030, "model": 69})
        self.assertEqual(report["valid"]["sources"], {"synthetic": 60})
        self.assertEqual(report["train"]["categories"],
                         dict(clean=203, single_field=1188, multi_field=664, format=44))
        seen = set()
        for row, source, raw, label in supervision(rows, cfg["seed"]):
            key = row["id"], json.dumps(json.loads(raw), sort_keys=True)
            self.assertNotIn(key, seen)
            seen.add(key)
            if source == "model":
                self.assertEqual(label, oracle(reference(row, True), raw))
                self.assertNotEqual(label, NO_HINT)
        plan = plan_for("critic", rows, cfg)
        self.assertEqual(len(plan), report["train"]["optimizer_steps"])
        self.assertEqual(sum(pair[1] == NO_HINT for _, pair in plan), 406)
        self.assertEqual(len(plan_for("generator", rows, cfg)), 237)
        with patch("ts12.refiner_model.fit_role") as fit:
            train(Mock(config=cfg), None, rows, valid)
            self.assertEqual([c.args[2] for c in fit.call_args_list], ["critic"])
            with self.assertRaises(ValueError):
                train(Mock(config=cfg), None, rows, test)
        poisoned = training_archive()
        poisoned["drafts"][test[0]["id"]] = ['{"minutes":[]}']
        with patch("ts12.refiner_data.read", return_value=poisoned):
            with self.assertRaises(ValueError):
                training_archive()

    def test_archive_hash_is_pinned(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "modified.json"
            save(bad, dict(train=[], drafts={}))
            with patch("ts12.refiner_data.TRAIN_ARCHIVE", bad), self.assertRaises(ValueError):
                configuration()

    def test_measurement_and_weight_integrity(self):
        traces = evaluation_traces(DEFAULT_BASELINE)
        metrics, _ = score(load_split("test"), traces)
        critic = metrics["critic"]
        self.assertEqual((metrics["first"], metrics["final"]), (11, 11))
        self.assertEqual((critic["location_micro"]["tp"], critic["location_micro"]["fn"]), (0, 48))
        self.assertEqual((critic["format_false_positives"], critic["issue_exact"]), (0, 7))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reuse_generator(DEFAULT_BASELINE, root)
            check_generator(root)
            (root / "generator" / ADAPTER).write_bytes(b"other")
            with self.assertRaises(ValueError):
                reuse_generator(DEFAULT_BASELINE, root)
            (root / "traces.jsonl").write_bytes(b"other")
            with self.assertRaises(ValueError):
                evaluation_traces(root)


class EvaluationTests(TestCase):
    def test_fixed_answer_begins_with_the_critic(self):
        initial = compact(dict(EXAMPLE_TARGET, check=[2, 1], top=[]))
        message = oracle(EXAMPLE_TARGET, initial)
        gen = Mock(side_effect=[message, compact(EXAMPLE_TARGET), NO_HINT])
        case = dict(EXAMPLE_CASE, gold="NEVER_SERIALIZE")
        trace = refine(case, gen, initial_draft=initial)
        self.assertEqual(trace["first_raw"], initial)
        self.assertEqual([c.args[0] for c in gen.call_args_list], ["critic", "generator", "critic"])
        self.assertIn(message, gen.call_args_list[1].args[1][-1]["content"])
        self.assertNotIn("NEVER_SERIALIZE", str(gen.call_args_list))
        self.assertIn("比较依据", message)
        self.assertIn("首位类别", message)
        with self.assertRaises(ValueError):
            refine(case, gen, initial_draft=initial, previous=initial, human="复核")

    def test_fixed_drafts_and_resumable_evaluation(self):
        fixed, rows = initial_drafts(DEFAULT_BASELINE), load_split("test")
        cfg = configuration(frozen_generator=True)
        self.assertEqual(len(fixed), 21)
        self.assertTrue(all(set(t) == {"id", "first_raw"} for t in fixed))
        for draft in fixed:
            draft["steps"] = [{"feedback": "NEVER_FORWARD"}]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "config.json", cfg)
            reuse_generator(DEFAULT_BASELINE, root)
            (root / "critic").mkdir()
            (root / "critic" / ADAPTER).write_bytes(b"critic")
            save(root / "critic/training.json", {})
            gen = Mock(return_value=NO_HINT)
            with patch("ts12.refiner_job.make_caller", return_value=gen):
                evaluate(Mock(config=cfg), root, rows, fixed=fixed)
                evaluate(Mock(config=cfg), root, rows, fixed=fixed)
                with self.assertRaises(ValueError):
                    evaluate(Mock(config=cfg), root, rows)
                with self.assertRaises(ValueError):
                    evaluate(Mock(config=cfg), root, rows, fixed=fixed[::-1])
                with self.assertRaises(ValueError):
                    changed = [dict(fixed[0], first_raw="changed"), *fixed[1:]]
                    evaluate(Mock(config=cfg), root, rows, fixed=changed)
            self.assertEqual(gen.call_count, 21)
            self.assertTrue(all(c.args[0] == "critic" for c in gen.call_args_list))
            self.assertNotIn("NEVER_FORWARD", str(gen.call_args_list))
            self.assertEqual(read(root / "evaluation.json")["initial_source"], draft_digest(fixed))
            self.assertEqual(read(root / "metrics.json")["n"], 21)
            self.assertEqual({p.name for p in root.iterdir() if p.is_file()},
                             {"evaluation.json", "config.json", "cases.csv", "metrics.json", "traces.jsonl"})
            with patch("sys.argv", ["job", "evaluate", "--out", str(root), "--model-dir", "model"]), \
                    patch("ts12.refiner_job.exclusive", return_value=nullcontext()), \
                    patch("ts12.refiner_job.check_model_dir", return_value=root.parent / "model"), \
                    patch("ts12.refiner_job.evaluate") as run_eval, \
                    patch("ts12.refiner_job.new_engine"), patch("ts12.refiner_job.train") as fit:
                main()
                fit.assert_not_called()
                self.assertEqual(run_eval.call_args.kwargs["fixed"], initial_drafts(DEFAULT_BASELINE))

    def test_resume_keeps_best_validation_weights(self):
        rows, valid = load_split("train")[-1:], load_split("valid")[:1]
        cfg = configuration(frozen_generator=True)
        engine = Mock(config=cfg, params={"stub": Mock()})
        engine.params["stub"].numel.return_value = 1
        engine.loss.return_value.item.return_value = 1.
        engine.model.save_pretrained.side_effect = (
            lambda dest, **opts: (Path(dest) / ADAPTER).write_bytes(b"adapter"))
        torch = Mock()
        opt = torch.optim.AdamW.return_value
        opt.state_dict.return_value = {}
        engine.snapshot.side_effect = lambda: {"step": opt.step.call_count}
        torch.save.side_effect = lambda obj, path: save(path, obj)
        torch.load.side_effect = lambda path, **opts: read(path)
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", {"torch": torch}), \
                patch("ts12.refiner_model.encode", return_value=None), \
                patch("ts12.refiner_model.validation_nll", side_effect=[
                    0.1, 0.5, InterruptedError(), 0.3, 0.4]):
            root = Path(tmp)
            with self.assertRaises(InterruptedError):
                fit_role(engine, root, "critic", rows, valid)
            saved = read(root / "critic/resume.pt")
            self.assertEqual((saved["step"], saved["best"]), (6, {"step": 3}))
            fit_role(engine, root, "critic", rows, valid)
            meta = read(root / "critic/training.json")
            self.assertEqual([v["step"] for v in meta["validation"]], [3, 6, 9, 11])
            self.assertEqual(meta["selected_step"], 3)
            engine.restore.assert_called_with({"step": 3})
