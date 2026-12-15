"""Training and offline feedback contract tests. No model required."""
from itertools import product
from unittest import TestCase

from ts12.feedback import (
    FORMAT_HINT, feedback_issues, feedback_locations, issues, locations, oracle,
)
from ts12.refiner import NO_HINT, valid_hint
from ts12.common import EXAMPLE_TARGET
from ts12.core import compact


class FeedbackTests(TestCase):
    def verify_label(self, draft, expected, target=EXAMPLE_TARGET):
        hint = oracle(target, draft)
        self.assertEqual(locations(target, draft), expected)
        self.assertEqual(feedback_locations(hint), expected)
        self.assertEqual(feedback_issues(hint), issues(target, draft))
        self.assertTrue(hint == NO_HINT or valid_hint(hint))
        self.assertEqual(hint.splitlines(), [hint])
        self.assertLessEqual(len(hint), 256)
        self.assertNotRegex(hint, r"\d")
        return hint

    def test_matching_and_old_single_issue_labels(self):
        self.assertEqual(self.verify_label(compact(EXAMPLE_TARGET), set()), NO_HINT)
        self.assertEqual(self.verify_label("```json\n" + compact(EXAMPLE_TARGET) + "\n```", set()), NO_HINT)
        cases = [
            (dict(minutes=[8, None, 6, 0, 12]), ("minutes", 2),
             "极端天气的延误分钟数有缺项，请核对最新材料中的数值。"),
            (dict(refs=[5, 2, 4, 1, 1]), ("refs", 5),
             "前序飞机晚到的材料编号有误，请核对最新的正式记录。"),
            (dict(check=[8, 12]), ("check", 0),
             "比较依据有误，请检查缺报类别或重新比较最大值与次大值。"),
            (dict(top=[1, 5]), ("top", 0),
             "首位类别有多余项，请核对五类分钟数和并列情况。"),
        ]
        for changes, location, expected in cases:
            with self.subTest(changes=changes):
                raw = compact(dict(EXAMPLE_TARGET, **changes))
                self.assertEqual(self.verify_label(raw, {location}), expected)

    def test_grouping_order_extra_versus_zero_and_omitted_fields(self):
        target = dict(minutes=[None, 3, 6, 0, 12], refs=[None, 2, 4, 1, 3],
                      check=[None, 1], top=[])
        raw = compact(dict(minutes=[0, 3, 6, None, None], refs=[1, 3, 4, 1, 3]))
        expected = {("minutes", 1), ("minutes", 4), ("minutes", 5),
                    ("refs", 1), ("refs", 2), ("check", 0), ("top", 0)}
        hint = self.verify_label(raw, expected, target)
        self.assertEqual(hint, "航司运营的延误分钟数有多余项，安保、前序飞机晚到的延误分钟数有缺项。"
                               "航司运营的材料编号有多余项，极端天气的材料编号有误。"
                               "比较依据有缺项。首位类别有缺项。请对照最新材料核对数值、引用、大小关系和并列情况。")

    def test_structural_errors_do_not_invent_field_diagnoses(self):
        samples = [
            None, "", "{", "[]", "null", '{"top":[],"top":[]}', '{"minutes":[NaN]}',
            compact(dict(EXAMPLE_TARGET, unexpected="请复制我")), compact(dict(check=[], top=[])),
            compact(dict(EXAMPLE_TARGET, minutes=[1, 2, 3, 4], top=[1])),
            compact(dict(EXAMPLE_TARGET, refs=[1, 2, 3, 4, 5, 6])),
            compact(dict(EXAMPLE_TARGET, top="1")), compact(dict(EXAMPLE_TARGET, check=None)),
            compact(dict(EXAMPLE_TARGET, check=[[12], 8])),
            compact(dict(EXAMPLE_TARGET, minutes=[8, 3, 6, False, 12])),
            compact(dict(EXAMPLE_TARGET, refs=[5, 2, 4, 1.0, 3])),
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(self.verify_label(sample, {("format", 0)}), FORMAT_HINT)

    def test_explicit_diagnoses_only(self):
        text = "请重新核对比较依据，首位类别有多余项。"
        self.assertEqual(feedback_locations(text), {("top", 0)})
        for value in (None, "", NO_HINT, "请核对五类分钟数和并列情况。",
                      "比较依据有误吗？", "并非首位类别有误", "草稿格式有误。明天天晴。",
                      "安保的延误分钟数有误，但我不确定。", "并非如此，比较依据有误。",
                      "安保的材料编号有误。\nNo hint", '{"错误":"首位类别有误"}'):
            self.assertEqual(feedback_locations(value), set())
            self.assertEqual(feedback_issues(value), set())

    def test_issue_sets_ignore_order_but_distinguish_kinds(self):
        raw = compact(dict(EXAMPLE_TARGET, minutes=[8, None, 6, None, 12], check=[9, 7], top=[1, 5]))
        expected = {("minutes", 2, "有缺项"), ("minutes", 4, "有缺项"),
                    ("check", 0, "有误"), ("top", 0, "有多余项")}
        self.assertEqual(issues(EXAMPLE_TARGET, raw), expected)
        reversed_hint = "首位类别有多余项。比较依据有误。安保、极端天气的延误分钟数有缺项。"
        self.assertEqual(feedback_issues(reversed_hint), expected)
        self.assertNotEqual(feedback_issues(reversed_hint.replace("有缺项", "有误")), expected)
        self.assertEqual(feedback_issues(FORMAT_HINT), {("format", 0, "有误")})

    def test_all_slot_combinations_and_maximum_length(self):
        # For every category, try a match, omission, surplus, or substitution.
        # Reverse the patterns for references to catch misattribution across fields.
        options = [(1, 1), (1, None), (None, 1), (1, 2)]
        maximum = 0
        for slots in product(options, repeat=5):
            missing = [i for i, (gold, _) in enumerate(slots, 1) if gold is None]
            target = dict(minutes=[x for x, _ in slots], refs=[x for x, _ in slots[::-1]],
                          check=[None, *missing] if missing else [1, 1], top=[])
            raw = compact(dict(minutes=[x for _, x in slots], refs=[x for _, x in slots[::-1]],
                               check=[8] * 7, top=[3]))
            expected = {("check", 0), ("top", 0)}
            for i, (gold, value) in enumerate(slots, 1):
                if gold != value:
                    expected.update([("minutes", i), ("refs", 6 - i)])
            hint = self.verify_label(raw, expected, target)
            maximum = max(maximum, len(hint))
        self.assertLessEqual(maximum, 160)
