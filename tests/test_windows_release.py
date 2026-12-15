"""Check the published Windows bundle offline with the Python standard library."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from examples.export_preview import preview_html
from ts12.api import Algorithm, read, SAMPLE_ID
from ts12.baseline import TRACES, baseline_traces, check_generator
from ts12.refiner_data import digest, load_split, manifest, save
from ts12.refiner_job import inspect_supervision, score, write_results
from ts12.refiner_model import ADAPTER, configuration, validated_configuration
from ts12.scenarios import cases
from windows_refiner import experiment_dir

ROOT = Path(__file__).resolve().parents[1]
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
        self.assertEqual(validated_configuration(BUNDLE), cfg)
        trained = read(BUNDLE / "config.json")
        self.assertEqual(dict(trained, code=cfg["code"], data_sha256=cfg["data_sha256"]), cfg)
        manifest = read(BUNDLE / "evaluation.json")
        self.assertEqual(manifest["config"], digest(BUNDLE / "config.json"))
        self.assertEqual(manifest["initial_source"], TRACES)
        check_generator(BUNDLE)
        for role in ("critic", "generator"):
            folder = BUNDLE / role
            meta = read(folder / "training.json")
            self.assertEqual(meta["role"], role)
            self.assertEqual(meta["train_ids"], cfg["ids"]["train"])
            self.assertEqual(digest(folder / ADAPTER), meta["sha256"])
            self.assertEqual(manifest["adapters"][role], meta["sha256"])

    def test_release_inputs_from_source_and_sample_provenance(self):
        source = ROOT / "data/source/airline_delay.csv"
        self.assertEqual(digest(source), manifest()["source"][source.name])
        with source.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        fields = ("carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay")
        for split in ("train", "valid", "test"):
            for row in load_split(split):
                raw = rows[row["row"] - 1]
                values = [int(float(raw[k])) if raw[k] else None for k in fields]
                month = f"{int(float(raw['year']))}年{int(float(raw['month']))}月"
                title = f"{month} {raw['carrier']}航司在{raw['airport']}机场"
                variants = cases(dict(row=row["row"], subject=title, minutes=values))
                pair = next((case, gold) for kind, case, gold in variants if kind == row["kind"])
                self.assertEqual((row["case"], row["gold"]), pair)
                self.assertEqual(row["airport"], raw["airport"])
        case = next(r["case"] for r in load_split("test") if r["id"] == SAMPLE_ID)
        lines = (BUNDLE / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        trace = next(t for t in map(json.loads, lines) if t["id"] == SAMPLE_ID)
        preview = json.loads(preview_html().split("const preview = ", 1)[1].split(";\n", 1)[0])
        original, review = preview["turns"]
        self.assertEqual(original["prediction"], case["previous"])
        self.assertEqual(review["raw"], trace["raw"])
        self.assertEqual(review["refinement"]["steps"], trace["steps"])
        self.assertEqual([original["example_stage"], review["example_stage"]], ["record", "review"])

    def test_only_verified_release_or_matching_new_run_is_loaded(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = configuration(frozen_generator=True)
            save(out / "config.json", cfg)
            self.assertEqual(validated_configuration(out), cfg)
            for base in (cfg, read(BUNDLE / "config.json")):
                for key, value in (("rank", 11), ("code", {}), ("data_sha256", "bad")):
                    save(out / "config.json", dict(base, **{key: value}))
                    with self.assertRaises(ValueError):
                        validated_configuration(out)
        with patch("ts12.refiner_model.configuration", return_value=dict(cfg, code={})):
            with self.assertRaises(ValueError):
                validated_configuration(BUNDLE)

    def test_published_roles_load_with_their_own_weights(self):
        for backend, roles in (("refiner", ["critic", "generator"]), ("local", ["generator"])):
            cfg = configuration(frozen_generator=True)
            engine = Mock(config=cfg)
            with patch("ts12.refiner_model.check_model_dir", return_value="test"), patch(
                    "ts12.refiner_model.new_engine", return_value=engine):
                Algorithm(backend, model_dir="test")
            self.assertEqual([c.args[0] for c in engine.load_adapter.call_args_list],
                             [BUNDLE / role for role in roles])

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
        previous = baseline_traces(BUNDLE)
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
        self.assertEqual(read(BUNDLE / "metrics.json"), current)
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
