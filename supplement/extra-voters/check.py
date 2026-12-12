"""Replay three historical reducer changes on the recorded physical pairs."""
from __future__ import annotations

import abc
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import string
from types import SimpleNamespace as NS
import unicodedata

HERE = Path(__file__).resolve().parent
SRC = HERE / 'upstream'
E, N, D = 'evalscope-1839', 'Skills-679', 'dspy-10720'
VERSIONS = ('before', 'after')


def check_sources():
    for repo in json.loads((HERE / 'sources.json').read_text()).values():
        for file, metadata in repo['files'].items():
            assert hashlib.sha256((HERE / file).read_bytes()).hexdigest() == metadata['sha256'], file


def load(path, names, ns):
    """Select only the named local definitions. Retain their bodies verbatim."""
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert [node.name for node in nodes] == names
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), 'exec'), ns)


class Prediction:
    @classmethod
    def from_completions(cls, completions, signature):
        return NS(completions=completions)


def build(version):
    ns = dict(Counter=Counter, defaultdict=defaultdict, random=random, math=math, abc=abc,
              register_aggregation=lambda name: lambda obj: obj, Aggregator=object, AggScore=NS,
              re=re, string=string, unicodedata=unicodedata, Prediction=Prediction,
              Completions=type('Completions', (), {}))
    load(SRC / E / 'functions.py', ['mean'], ns)
    load(SRC / E / (version + '-aggregators.py'),
         ['collect_metric_names', 'collect_planned_attempts', 'eligible_prefixes', 'Mean', 'MeanVoteAtK'], ns)
    load(SRC / N / (version + '-base.py'), ['BaseMetrics'], ns)
    load(SRC / D / 'metrics.py', ['normalize_text'], ns)
    load(SRC / D / (version + '-aggregation.py'), ['default_normalize', 'majority'], ns)

    def evalscope(values, gold):
        scores = [NS(group_id=0, sample_id=i, generation_index=i,
                     score=NS(extracted_prediction=x, value={'accuracy': float(x == gold)}))
                  for i, x in enumerate(values)]
        rows = ns['MeanVoteAtK']()(scores)
        (out,) = [r for r in rows if r.aggregation == 'vote_at_k' and r.dimensions['k'] == len(values)]
        assert out.num == 1
        return out.score

    class OneScore(ns['BaseMetrics']):
        def _get_score_dict(self, pred):
            return pred

    def nemo(values, gold):
        scores = [{'accuracy': float(x == gold)} for x in values]
        out = defaultdict(lambda: defaultdict(float))
        OneScore()._compute_majority_at_k(scores, list(values), out)
        return out[f'majority@{len(values)}']['accuracy']

    def dspy(values, gold):
        try:
            out = ns['majority']([{'answer': x} for x in values], field='answer')
        except TypeError as err:
            # Account only for the documented failure of Unicode normalization.
            if 'normalize() argument 2 must be str' not in str(err):
                raise
            return ['error', 'TypeError']
        return ['value', out.completions[0]['answer']]

    return {E: evalscope, N: nemo, D: dspy}


def fixtures(programs):
    calibration = [
        (E, [None, None, '42', '42'], '42', [0, 1]),
        (E, [None, '', ' ', None], '42', [0, 0]),
        (N, ['2', '3', '2', '3', None], '2', [1, 0.5]),
        (N, ['2', '3', '2', '3', None], '3', [0, 0.5]),
        (D, [4, 5, 4], None, [['error', 'TypeError'], ['value', 4]]),
        (D, [None, 7, None], None, [['error', 'TypeError'], ['value', 7]]),
        (D, ['2', '2', '3'], None, [['value', '2'], ['value', '2']]),
    ]
    for repo, values, gold, expected in calibration:
        got = [p[repo](values, gold) for p in programs]
        assert got == expected, (repo, got, expected)


def check(repo, programs, pairs):
    unique = [set(), set()]
    hits = [set(), set()]
    distinct = [set(), set()]
    differing = [set(), set()]
    witnesses = []
    counts = [0, 0]
    for row in pairs:
        x, z, gold = tuple(row['x']), tuple(row['z']), row['gold']
        assert len(x) == len(z) == 5 and isinstance(gold, str)
        assert all(a is None or isinstance(a, str) for a in x + z)
        endpoints = list(dict.fromkeys([x, z]))
        domain = list(itertools.product(*(dict.fromkeys((a, b)) for a, b in zip(x, z))))
        key = (row['question'], row['batch'])
        for i, inputs in enumerate([endpoints, domain]):
            counts[i] += len(inputs)
            for v in inputs:
                # The score reducers also receive a per-answer correctness flag.
                item = v if repo == D else (v, tuple(a == gold for a in v))
                distinct[i].add(item)
                outputs = [p[repo](v, gold) for p in programs]
                if outputs[0] == outputs[1]:
                    continue
                if repo == D:
                    assert outputs[0] == ['error', 'TypeError'] and None in v
                if i and key not in hits[0] and key not in hits[1]:
                    witnesses.append(dict(question=key[0], batch=key[1], gold=gold,
                                          x=list(x), z=list(z), mixed=list(v), outputs=outputs))
                hits[i].add(key)
                unique[i].add(key[0])
                differing[i].add(item)
    assert counts == [745, 1065] and hits[0] <= hits[1] and len(witnesses) == len(hits[1] - hits[0])
    return dict(pairs_distinguished=list(map(len, hits)), questions=list(map(len, unique)),
                inputs_in_pairs=counts, distinct_inputs=list(map(len, distinct)),
                distinct_inputs_distinguishing=list(map(len, differing)),
                extra_questions=sorted(unique[1] - unique[0]), extra_pair_witnesses=witnesses)


def run(data):
    check_sources()
    programs = [build(v) for v in VERSIONS]
    fixtures(programs)
    raw = data.read_bytes()
    pairs = [x for x in map(json.loads, raw.splitlines()) if x['cohort'] == 'jss_apc_off_reset']
    assert len(pairs) == len({(p['question'], p['batch']) for p in pairs}) == 500
    assert len({p['question'] for p in pairs}) == 50
    return dict(input_sha256=hashlib.sha256(raw).hexdigest(),
                columns=['endpoints', 'all slotwise combinations including endpoints'],
                reducers={repo: check(repo, programs, pairs) for repo in (E, N, D)})


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Checks require Python assertions')
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=Path, default=HERE.parent / 'data/metal/results/pairs.jsonl')
    ap.add_argument('--print-json', action='store_true')
    args = ap.parse_args()
    result = run(args.pairs)
    if args.print_json:
        print(json.dumps(result, indent=2))
    else:
        assert result == json.loads((HERE / 'results.json').read_text())
        for repo, data in result['reducers'].items():
            print(repo, data['pairs_distinguished'], data['questions'])
