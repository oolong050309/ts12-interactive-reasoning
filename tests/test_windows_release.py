"""Check the published Windows bundle offline with the Python standard library."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.export_preview import preview_html
from ts12.api import read
from ts12.baseline import TRACES, baseline_traces, check_generator
from ts12.refiner_data import HISTORY, digest, load_split
from ts12.refiner_job import inspect_supervision, score, write_results
from ts12.refiner_model import ADAPTER, configuration
from windows_refiner import experiment_dir

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "baseline/hour203"
BUNDLE = ROOT / "baseline/critic-v2"


class WindowsReleaseTests(TestCase):
    def test_standalone_page_is_current(self):
        self.assertEqual((ROOT / "TS12.html").read_text(encoding="utf-8"), preview_html())

    def test_only_serving_can_fall_back_to_published_weights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "repro/critic-v2"
            self.assertEqual(experiment_dir(root, "serve-critic"), root / "baseline/critic-v2")
            for action in ("critic", "evaluate-critic"):
                self.assertEqual(experiment_dir(root, action), out)
            self.assertEqual(experiment_dir(root, "serve"), root / "repro/refiner")
            out.mkdir(parents=True)
            self.assertEqual(experiment_dir(root, "serve-critic"), out)

    def test_code_data_and_adapters_match_the_evaluated_run(self):
        cfg = configuration(frozen_generator=True)
        self.assertEqual(read(BUNDLE / "config.json"), cfg)
        manifest = read(BUNDLE / "evaluation.json")
        self.assertEqual(manifest["config"], digest(BUNDLE / "config.json"))
        self.assertEqual(manifest["initial_source"], TRACES)
        check_generator(OLD)
        check_generator(BUNDLE)
        for role in ("critic", "generator"):
            folder = BUNDLE / role
            meta = read(folder / "training.json")
            self.assertEqual(meta["role"], role)
            self.assertEqual(meta["train_ids"], cfg["ids"]["train"])
            self.assertEqual(digest(folder / ADAPTER), meta["sha256"])
            self.assertEqual(manifest["adapters"][role], meta["sha256"])

    def test_supervision_and_model_selection(self):
        cfg = configuration(frozen_generator=True)
        report, _, _ = inspect_supervision(cfg)
        self.assertEqual(report, read(BUNDLE / "supervision.json"))
        training = read(BUNDLE / "critic/training.json")
        self.assertEqual(training["optimizer_steps"], report["train"]["optimizer_steps"])
        self.assertEqual(training["validation_pairs"], report["valid"]["unique_pairs"])
        history = training["validation"]
        self.assertEqual(len(history), cfg["validation_checks"])
        self.assertEqual(training["selected_step"], min(history, key=lambda v: v["nll"])["step"])

    def test_rescore_same_first_drafts_and_verify_both_reports(self):
        rows = load_split("test")
        previous = baseline_traces(OLD)
        traces = [json.loads(line) for line in
                  (BUNDLE / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(traces), 21)
        self.assertEqual([(t["id"], t["first_raw"]) for t in previous],
                         [(t["id"], t["first_raw"]) for t in traces])
        old, _ = score(rows, previous)
        current, cases = score(rows, traces)
        keys = ("first", "final", "fixed", "broken", "first_all", "final_all", "critic")
        expected = {label: {k: result[k] for k in keys}
                    for label, result in (("hour203", old), ("critic_v2", current))}
        self.assertEqual(read(BUNDLE / "comparison.json"), expected)
        self.assertEqual(read(BUNDLE / "metrics.json"),
                         dict(current, historical=read(HISTORY / "metrics.json")))
        with TemporaryDirectory() as tmp:
            write_results(Path(tmp), current, cases)
            self.assertEqual((Path(tmp) / "cases.csv").read_bytes(), (BUNDLE / "cases.csv").read_bytes())
        with (ROOT / "docs/comparison.csv").open(encoding="utf-8-sig", newline="") as f:
            table = list(csv.DictReader(f))
        html = (ROOT / "docs/comparison.html").read_text(encoding="utf-8")
        self.assertEqual([r["题号"] for r in table], [t["id"] for t in traces])
        for row, trace in zip(table, traces):
            self.assertIn(trace["id"], html)
            self.assertEqual(row["共同首答（等于V1最终）"], trace["first_raw"])
            self.assertEqual(row["V2最终"], trace["raw"])
