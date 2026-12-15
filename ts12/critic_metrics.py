"""Offline evaluation of first-draft critiques, without generating any model text."""
from collections import Counter

from .feedback import feedback_issues, issues, oracle
from .refiner import NO_HINT, valid_hint
from protocol import reference


_FIELDS = ("minutes", "refs", "check", "top", "format")


def _ratio(num, denom):
    return num / denom if denom else None


def _prf(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, support=tp + fn, predicted=tp + fp,
                precision=_ratio(tp, tp + fp), recall=_ratio(tp, tp + fn),
                f1=_ratio(2 * tp, 2 * tp + fp + fn))


def _matching(expected, claimed):
    return _prf(len(expected & claimed), len(claimed - expected), len(expected - claimed))


def _positions(items):
    # Strip the edit type, retaining the case index for pooled counts.
    return {item[:-1] for item in items}


def _micro(expected, claimed):
    return dict(location_micro=_matching(_positions(expected), _positions(claimed)),
                issue_micro=_matching(expected, claimed))


def _exact_counts(details):
    result = {"n": len(details)}
    for key in ("location", "issue", "text"):
        count = sum(d[f"critic_{key}_exact"] for d in details)
        result[f"{key}_exact"] = count
        result[f"{key}_em"] = _ratio(count, len(details))
    return result


def _describe(entries):
    # Stable CSV strings contain positions and edit labels only.
    return "|".join(f"{field}.{pos}={kind}" for field, pos, kind in sorted(entries))


def _verify_order(rows, traces):
    try:
        ids = [r["id"] for r in rows]
        logged = [t["id"] for t in traces]
        if ids == logged and len(ids) == len(set(ids)) and all(i not in (None, "") for i in ids):
            return
    except (TypeError, KeyError):
        pass
    raise ValueError("评价器记录的题目编号缺失、重复或顺序不符")


def _first(trace):
    try:
        draft = trace["first_raw"]
        step = trace["steps"][0]
        if isinstance(draft, str) and isinstance(step, dict) and step.get("draft", draft) == draft:
            return draft, step["feedback"]
    except (KeyError, IndexError, TypeError):
        pass
    raise ValueError(f"题目 {trace['id']} 的首轮评价记录不完整或与初稿不一致")


def critic_metrics(rows, traces):
    """Return summary and CSV fields in input order, using only first-round feedback.

    An alarm means the feedback passes the revision gate, independently of whether
    it identifies a location. Invalid output triggers no alarm. Only explicit
    No hint can match a clean draft. Text EM compares the unmodified strings.
    """
    rows, traces = list(rows), list(traces)
    _verify_order(rows, traces)
    details = []
    all_expected, all_claimed = set(), set()
    for i, (row, trace) in enumerate(zip(rows, traces)):
        draft, hint = _first(trace)
        target = reference(row, True)
        expected = issues(target, draft)
        claimed = feedback_issues(hint)
        no_hint = isinstance(hint, str) and hint.strip() == NO_HINT
        alarm = valid_hint(hint)
        if no_hint:
            status = "no_hint"
        elif not alarm:
            status = "invalid"
        else:
            status = "parsed" if claimed else "unparsed"
        comparable = no_hint or bool(claimed)
        outcome = ("t" if alarm == bool(expected) else "f") + ("p" if alarm else "n")
        expected_fields = {field for field, _, _ in expected}
        format_alarm = any(field == "format" for field, _, _ in claimed)
        details.append(dict(
            critic_has_error=bool(expected), critic_alarm=alarm, critic_outcome=outcome,
            critic_feedback_status=status, critic_cross_field=len(expected_fields) > 1,
            critic_format_false_positive=format_alarm and "format" not in expected_fields,
            critic_location_exact=comparable and _positions(expected) == _positions(claimed),
            critic_issue_exact=comparable and expected == claimed,
            critic_text_exact=hint == oracle(target, draft),
            critic_expected_issues=_describe(expected), critic_claimed_issues=_describe(claimed),
        ))
        # Distinguish the same error in two separate cases when counting micro scores.
        all_expected.update((i, *entry) for entry in expected)
        all_claimed.update((i, *entry) for entry in claimed)

    confusion = Counter(d["critic_outcome"] for d in details)
    statuses = Counter(d["critic_feedback_status"] for d in details)
    summary = _exact_counts(details)
    summary.update(
        alarm=dict(_prf(confusion["tp"], confusion["fp"], confusion["fn"]), tn=confusion["tn"]),
        no_hint=statuses["no_hint"], invalid=statuses["invalid"], unparsed=statuses["unparsed"],
        parsed=statuses["parsed"],
        format_false_positives=sum(d["critic_format_false_positive"] for d in details),
        cross_field=_exact_counts([d for d in details if d["critic_cross_field"]]),
        by_field={
            field: _micro({v for v in all_expected if v[1] == field},
                          {v for v in all_claimed if v[1] == field})
            for field in _FIELDS
        },
        **_micro(all_expected, all_claimed),
    )
    return summary, details
