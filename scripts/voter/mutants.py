"""Predetermined, deliberately faulty functional variants for a five-input voter.

The correct interface returns one numeric label or abstains (None). These are
synthetic implementation variants of that interface, not observed deployments.
"""
from collections import Counter
from itertools import groupby


def _majority(seq, threshold):
    winner = Counter(seq).most_common(1)
    return winner[0][0] if winner and winner[0][1] >= threshold else None


def _all_valid(labels, rule):
    return None if any(value is None for value in labels) else rule(labels)


def _valid_values(labels):
    return tuple(value for value in labels if value is not None)


def _most_common(labels):
    return Counter(labels).most_common(1)[0][0]


def _round_keys(labels):
    keys = tuple(int(label) for label in labels)
    winner = _majority(keys, 3)
    return labels[keys.index(winner)] if winner is not None else None


def _vote_run(labels):
    return next((key for key, run in groupby(labels) if len(list(run)) >= 3), None)


def _guess_on_invalid(labels):
    return _majority(tuple(0 if value is None else value for value in labels), 3)


def _first_or_last_candidate(labels, index):
    return labels[index] if labels.count(labels[index]) >= 3 else None


VARIANTS = {
    "allow_one_failed_parse": ("validity", lambda x: None if x.count(None) > 1 else _majority(_valid_values(x), 3)),
    "ignore_failed_parse": ("validity", lambda x: _majority(_valid_values(x), 3)),
    "gate_on_first_slot_only": ("validity", lambda x: None if x[0] is None else _majority(_valid_values(x), 3)),
    "invalid_as_numeric_zero": ("validity", _guess_on_invalid),
    "low_threshold_two": ("threshold", lambda x: _all_valid(x, lambda v: _majority(v, 2))),
    "high_threshold_four": ("threshold", lambda x: _all_valid(x, lambda v: _majority(v, 4))),
    "majority_of_valid_inputs": ("threshold", lambda x: _majority(_valid_values(x), len(_valid_values(x)) // 2 + 1)),
    "drop_first_vote": ("indexing", lambda x: _all_valid(x, lambda v: _majority(v[1:], 3))),
    "drop_last_vote": ("indexing", lambda x: _all_valid(x, lambda v: _majority(v[:-1], 3))),
    "duplicate_first_instead_of_last": ("indexing", lambda x: _all_valid(x, lambda v: _majority(v[:-1] + (v[0],), 3))),
    "duplicate_last_instead_of_first": ("indexing", lambda x: _all_valid(x, lambda v: _majority((v[-1],) + v[1:], 3))),
    "count_only_contiguous_runs": ("counting", lambda x: _all_valid(x, _vote_run)),
    "truncate_decimal_keys": ("counting", lambda x: _all_valid(x, _round_keys)),
    "only_first_candidate_check": ("counting", lambda x: _all_valid(x, lambda v: _first_or_last_candidate(v, 0))),
    "only_last_candidate_check": ("counting", lambda x: _all_valid(x, lambda v: _first_or_last_candidate(v, -1))),
    "plurality_fallback_first_tie": ("fallback", lambda x: _all_valid(x, _most_common)),
    "first_label_on_no_majority": ("fallback", lambda x: _all_valid(x, lambda v: _majority(v, 3) if _majority(v, 3) is not None else v[0])),
}
