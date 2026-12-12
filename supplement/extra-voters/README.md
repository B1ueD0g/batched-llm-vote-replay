# Three historical changes to answer aggregation

From the extracted replication package root run the following command. It uses the Python standard library only (tested with CPython 3.12.2), reads local files and makes no inference calls.

```sh
python3 -B extra-voters/check.py
```

Use `--pairs PATH` for another location of the same `data/metal/results/pairs.jsonl` file. The default invocation verifies upstream file hashes, checks seven small calibration fixtures, recomputes the complete report including its input hash and all extra pair witnesses, and asserts agreement with `results.json`. Use `--print-json` to print the recomputed report instead of testing equality with the saved report.

## Design and counts

We selected three merged changes to open-source language-model evaluation or aggregation routines that accept answer labels through the adapters below. This is a retrospective convenience sample. Each comparison uses the first parent and the integrated revision of one change. The three observable outputs differ, so we report the changes separately.

The input consists of the 500 physical cache-policy pairs in `jss_apc_off_reset` over 50 GSM8K questions. We preserve slot order, recorded numeric strings and missing labels (Python `None`). For scoring functions we supply a per-answer correctness flag using exact equality with the recorded gold string. The first suite tests the two recorded endpoints. The expanded suite tests the Cartesian product of the two recorded choices per slot, including both endpoints. With identical vectors counted once within each pair, the suites contain 745 and 1,065 inputs, respectively.

A pair distinguishes versions if at least one input in its suite produces different results before and after the change. Each question counts once if any of its pairs distinguishes versions.

| Upstream change | Compared output | Pairs, endpoints | Pairs, expanded | Questions, endpoints | Questions, expanded |
|---|---|---:|---:|---:|---:|
| [EvalScope #1839](https://github.com/modelscope/evalscope/pull/1839) | vote@5 score | 15 | 16 | 9 | 9 |
| [NeMo Skills #679](https://github.com/NVIDIA-NeMo/Skills/pull/679) | majority@5 score | 102 | 107 | 32 | 32 |
| [DSPy #10720](https://github.com/stanfordnlp/dspy/pull/10720) | selected answer or TypeError | 162 | 162 | 31 | 31 |

Endpoints already distinguish all three changes. Extra mixtures expose six additional pair–change combinations across two projects and add no questions within any project. The mixtures are offline inputs to the aggregation routines. The counts do not measure new defects, production failure rates or decisions observed in a decoder.

For example, on GSM8K-test-0799, batch 9, both versions of EvalScope agree at each endpoint. Combining slot 1 from the second endpoint with slots 2–5 from the first gives `[None, "20", "450", "230", "818.5"]`. All values have one vote. The earlier rule selects the first value, which is missing. The revised rule skips it and selects the gold answer "20". The score changes from zero to one.

## Execution boundaries and provenance

The runner selects named functions and classes from the local upstream files using Python's abstract syntax tree. It compiles the original definitions with small substitutes for external registration and data containers. It exercises the aggregation routines in isolation. No package installation, model run, upstream parser or full application is involved. The seven fixtures in `check.py` are local calibration examples.

* **EvalScope** (2026-10-12). We call `MeanVoteAtK` on a single group of five ordered score records and read its full-width score. The registration decorator is an identity function. Simple namespaces carry score fields and results. The upstream mean and grouping helpers are included. The revision excludes missing and blank predictions from voting.
* **NeMo Skills** (2025-08-18). We call `BaseMetrics._compute_majority_at_k` with one accuracy field and the ordered answer strings. A subclass supplies the required score accessor. The earlier tie rule selects the lexicographically first leader. The revised rule averages scores over tied leaders. We test only this majority score.
* **DSPy** (2026-10-27). We call `majority` on answer dictionaries with the upstream default normalization and a small holder for the selected completion. The older normalizer raises a TypeError on a missing value. The revised routine handles it. In this data any mixture with a missing label already has an endpoint containing that label.

The files under `upstream/` retain their original licenses. EvalScope and NeMo Skills use Apache-2.0 and DSPy uses MIT. Each subdirectory includes the upstream license. The manifest `sources.json` records source permalinks, commit identifiers and SHA-256 digests, including shared support files that are byte-identical across the two revisions.
