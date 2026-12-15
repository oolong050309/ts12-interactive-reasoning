"""Offline supervision checks, using only public training rows and local fixtures."""
from collections import Counter
from copy import deepcopy
import json
from unittest import TestCase

from ts12.api import PROJECT
from ts12.feedback import FORMAT_HINT, feedback_issues, issues, oracle
from ts12.perturb import perturbations
from ts12.refiner import NO_HINT, valid_hint
from common import assess, proof
from core import compact
from protocol import reference
from scenarios import cases


def monthly_rows(values):
    source = dict(row=17, subject="航班月报", minutes=values)
    return {kind: dict(id="example-" + kind, case=case, gold=gold, kind=kind)
            for kind, case, gold in cases(source)}


def training_sample():
    """33 distinct reports per common scenario and the five fully missing reports."""
    selected, counts, used = [], Counter(), set()
    with (PROJECT / "data/train.jsonl").open(encoding="utf-8") as data:
        for line in data:
            row = json.loads(line)
            kind = row["kind"]
            if row["row"] in used or counts[kind] >= (5 if kind == "unreported" else 33):
                continue
            selected.append(row)
            counts[kind] += 1
            used.add(row["row"])
            if len(selected) == 203:
                break
    return selected


class PerturbTests(TestCase):
    def verify(self, row, seed):
        original = deepcopy(row)
        gold = reference(row, True)
        drafts = list(perturbations(row, seed))
        self.assertEqual(len(drafts), 10)
        self.assertEqual(len(set(drafts)), 10)
        self.assertEqual(drafts[0], compact(gold))
        self.assertEqual(drafts, list(perturbations(row, seed)))
        self.assertEqual(row, original)
        counts, edits = Counter(), set()
        for i, raw in enumerate(drafts):
            label = oracle(gold, raw)
            result = assess(raw, row)
            # A check-only error passes the legacy three-field exact metric.
            self.assertEqual(result["exact"] and result["proof_exact"], i == 0)
            self.assertEqual(label == NO_HINT, i == 0)
            if i == 0:
                continue
            self.assertTrue(valid_hint(label))
            differences = issues(gold, raw)
            self.assertEqual(feedback_issues(label), differences)
            if label == FORMAT_HINT:
                counts["format"] += 1
                continue
            draft = json.loads(raw)
            fields = {field for field in gold if draft[field] != gold[field]}
            self.assertEqual(fields, {key for key, _, _ in differences})
            if len(fields) > 1:
                counts["multiple"] += 1
            else:
                field = next(iter(fields))
                counts[field] += 1
                if len(differences) > 1:
                    counts["multi_position"] += 1
                if field == "check":
                    self.assertTrue(result["exact"])
                    self.assertFalse(result["proof_exact"])
            edits.update((key, edit) for key, _, edit in differences)
        self.assertIn(counts["multiple"], (3, 4))
        self.assertLessEqual(counts["format"], 1)
        self.assertGreaterEqual(counts["multi_position"], 1)
        for field in gold:
            self.assertGreaterEqual(counts[field], 1)
        return counts, edits

    def test_203_distinct_public_reports(self):
        rows = training_sample()
        self.assertEqual(len(rows), 203)
        self.assertEqual(len({r["row"] for r in rows}), 203)
        total, edits = Counter(), set()
        for row in rows:
            with self.subTest(id=row["id"]):
                counts, types = self.verify(row, 1207)
                total.update(counts)
                edits.update(types)
        self.assertTrue(20 < total["format"] < 80)
        for field in ("minutes", "refs", "check", "top"):
            for kind in ("有缺项", "有多余项", "有误"):
                self.assertIn((field, kind), edits)

    def test_uniform_tied_unreported_and_missing(self):
        for values in ([None] * 5, [0] * 5, [36] * 5, [12, 3, 0, 0, 12]):
            for row in monthly_rows(values).values():
                with self.subTest(values=values, kind=row["kind"]):
                    self.verify(row, 13)

    def test_old_values_citations_and_propagated_ranks(self):
        rows = monthly_rows([321, 8, 30, 0, 10])
        for kind in ("supplement", "supersede"):
            row = rows[kind]
            old = row["case"]["previous"]
            drafts = [json.loads(raw) for raw in perturbations(row, 1207)]
            self.assertIn(dict(old, check=proof(old["minutes"])), drafts[1:])
        row = rows["fix"]
        self.assertEqual(json.loads(list(perturbations(row, 1207))[1])["minutes"],
                         row["case"]["previous"]["minutes"])
        missing = rows["missing"]
        self.assertIn([x or 0 for x in missing["gold"]["minutes"]],
                      [json.loads(raw)["minutes"] for raw in perturbations(missing, 1207)])

    def test_per_row_seed(self):
        row = monthly_rows([20, 3, 80, 10, 0])["initial"]
        base = list(perturbations(row, 1207))
        self.assertNotEqual(base[1:], list(perturbations(row, 100))[1:])
        self.assertNotEqual(base[1:], list(perturbations(dict(row, id="other"), 1207))[1:])
        self.assertEqual(base, list(perturbations(row, 1207)))
