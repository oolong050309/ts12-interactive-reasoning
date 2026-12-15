"""Offline evaluation tests using fixed drafts and scripted feedback."""
from copy import deepcopy
import json
from unittest import TestCase

from ts12.critic_metrics import critic_metrics
from ts12.feedback import FORMAT_HINT, oracle
from ts12.refiner import NO_HINT
from ts12.common import EXAMPLE_TARGET
from ts12.core import compact


GOOD = compact(EXAMPLE_TARGET)
WRONG = compact(dict(EXAMPLE_TARGET, refs=[5, 2, 4, 1, 1]))
REF_HINT = "前序飞机晚到的材料编号有误，请核对最新的正式记录。"


def inputs(cases):
    rows, traces = [], []
    for i, (raw, hint) in enumerate(cases):
        key = f"case-{i}"
        rows.append(dict(id=key, gold={k: v for k, v in EXAMPLE_TARGET.items() if k != "check"}))
        # The second draft must have no effect on the first-round score.
        traces.append(dict(id=key, first_raw=raw, raw=GOOD, steps=[
            dict(draft=raw, feedback=hint), dict(draft=GOOD, feedback=NO_HINT),
        ]))
    return rows, traces


class CriticMetricsTests(TestCase):
    def test_confusion_and_false_format_alarms(self):
        rows, traces = inputs([
            (GOOD, FORMAT_HINT), (GOOD, NO_HINT), (WRONG, NO_HINT),
            (WRONG, FORMAT_HINT), (WRONG, REF_HINT), ("{", FORMAT_HINT),
        ])
        before = deepcopy((rows, traces))
        summary, details = critic_metrics(rows, traces)
        self.assertEqual(before, (rows, traces))
        self.assertEqual([d["critic_outcome"] for d in details], ["fp", "tn", "fn", "tp", "tp", "tp"])
        alarm = summary["alarm"]
        self.assertEqual([alarm[k] for k in ("tp", "fp", "fn", "tn")], [3, 1, 1, 1])
        self.assertEqual([alarm[k] for k in ("precision", "recall", "f1")], [0.75] * 3)
        self.assertEqual(summary["no_hint"], 2)
        self.assertEqual(summary["format_false_positives"], 2)
        self.assertEqual(summary["issue_exact"], 3)
        self.assertEqual(summary["issue_em"], 0.5)
        self.assertEqual(summary["text_exact"], 3)
        self.assertEqual(summary["by_field"]["refs"]["location_micro"]["support"], 3)
        self.assertEqual(summary["by_field"]["format"]["issue_micro"]["precision"], 1 / 3)
        # The same referral error in three cases must count three times.
        self.assertEqual(summary["location_micro"]["tp"], 2)
        self.assertEqual(summary["location_micro"]["support"], 4)
        self.assertEqual(summary["location_micro"]["f1"], 0.5)
        self.assertEqual(details[4]["critic_claimed_issues"], "refs.5=有误")
        self.assertEqual(details[3]["critic_expected_issues"], "refs.5=有误")
        for d in details:
            self.assertEqual(set(d), set(details[0]))
            self.assertTrue(all(k.startswith("critic_") for k in d))
            self.assertTrue(all(isinstance(v, (bool, str, int, float)) for v in d.values()))
            self.assertNotIn("minutes\":", json.dumps(d))
        json.dumps(summary, allow_nan=False)

    def test_exact_match_order_types_and_cross_field_groups(self):
        mixed = compact(dict(EXAMPLE_TARGET, refs=[5, 2, 4, 1, 1], top=[2]))
        same_field = compact(dict(EXAMPLE_TARGET, refs=[5, 2, 4, 3, 1]))
        shorthand = "首位类别有误。前序飞机晚到的材料编号有误。"
        summary, details = critic_metrics(*inputs([
            (mixed, shorthand), (mixed, shorthand.replace("编号有误", "编号有缺项")),
            (mixed, REF_HINT), (same_field, oracle(EXAMPLE_TARGET, same_field)),
        ]))
        self.assertTrue(details[0]["critic_issue_exact"])
        self.assertFalse(details[0]["critic_text_exact"])
        self.assertTrue(details[1]["critic_location_exact"])
        self.assertFalse(details[1]["critic_issue_exact"])
        self.assertFalse(details[2]["critic_location_exact"])
        self.assertFalse(details[3]["critic_cross_field"])
        self.assertEqual(summary["cross_field"]["n"], 3)
        self.assertEqual(summary["cross_field"]["location_em"], 2 / 3)
        self.assertEqual(summary["cross_field"]["issue_em"], 1 / 3)
        self.assertEqual(summary["cross_field"]["text_em"], 0)
        self.assertEqual(summary["location_micro"]["recall"], 7 / 8)
        self.assertEqual(summary["issue_micro"]["recall"], 6 / 8)
        self.assertEqual(summary["issue_micro"]["precision"], 6 / 7)
        self.assertEqual(summary["issue_micro"]["f1"], 12 / 15)

    def test_unparsed_and_invalid_never_pass_as_no_hint(self):
        summary, details = critic_metrics(*inputs([
            (GOOD, None), (GOOD, "No hint\n首位类别有误。"),
            (GOOD, "比较依据有误吗？"), (WRONG, "并非首位类别有误"),
            (WRONG, ""), (GOOD, NO_HINT), (GOOD, " No hint "),
        ]))
        self.assertEqual([d["critic_feedback_status"] for d in details],
                         ["invalid", "invalid", "unparsed", "unparsed", "invalid", "no_hint", "no_hint"])
        self.assertEqual([summary[k] for k in ("invalid", "unparsed", "parsed", "no_hint")], [3, 2, 0, 2])
        self.assertEqual(summary["alarm"]["predicted"], 2)
        self.assertEqual(summary["alarm"]["fn"], 1)
        self.assertEqual(summary["issue_exact"], 2)
        self.assertEqual(summary["text_exact"], 1)
        self.assertIsNone(summary["location_micro"]["precision"])
        self.assertEqual(summary["location_micro"]["recall"], 0)
        self.assertEqual(summary["location_micro"]["f1"], 0)

    def test_absent_denominators(self):
        for cases in ([], [(GOOD, NO_HINT)]):
            summary, _ = critic_metrics(*inputs(cases))
            for group in ("alarm", "location_micro", "issue_micro"):
                for metric in ("precision", "recall", "f1"):
                    self.assertIsNone(summary[group][metric])
            self.assertIsNone(summary["cross_field"]["issue_em"])
            self.assertIsNone(summary["by_field"]["format"]["location_micro"]["recall"])
            self.assertEqual(summary["issue_em"], 1 if cases else None)

    def test_reject_wrong_ids_before_reading_labels_and_reject_incomplete_trace(self):
        rows, traces = inputs([(GOOD, NO_HINT), (WRONG, REF_HINT)])
        for invalid in (traces[::-1], traces[:1], traces + traces, [{}]):
            with self.assertRaises(ValueError):
                critic_metrics([dict(id=r["id"]) for r in rows], invalid)
        with self.assertRaises(ValueError):
            critic_metrics(rows * 2, traces * 2)
        for change in (dict(steps=[]), dict(steps=[{}]), dict(first_raw=WRONG)):
            with self.assertRaises(ValueError):
                critic_metrics(rows, [dict(traces[0], **change), traces[1]])
