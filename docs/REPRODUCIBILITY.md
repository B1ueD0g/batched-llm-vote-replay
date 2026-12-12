# Evidence guide

Use these commands from the root of the main branch. For the two separate release archives see the [archive instructions](../README.md#from-the-two-release-archives).

The unit of analysis for uncertainty is a question. Each of 50 questions contributes five anchors and five cyclic donor batches to the cross-configuration comparison. Within a configuration, each schedule receives five follow-up calls per question. Each complete call returns five candidates. Keep parse failures and abstentions when recounting.

## Map from results to files

| Result or task | Inputs | Program |
|---|---|---|
| Matching and acquisition | [Frozen plan](../data/metal/freeze.json), [runtime](../data/metal/runtime.txt), [compressed records](../data/metal/records) | [Rejoin and rebuild](../scripts/rebuild_primary.py) |
| RQ1. Configuration changes and counts | [Paired records](../data/metal/results/pairs.jsonl) and [summary](../data/metal/results/summary.json) | [Counts and timings](../scripts/check_pairs.py) |
| RQ2. Equal budgets, anchor overlap and sampling order | [Records](../data/metal/records) and [companion follow-up](../data/metal/results/companion-followup) | [Step analysis](../scripts/check_steps.py) and [sensitivity](../scripts/check_sensitivity.py) |
| RQ3. Input mixtures, assertions and test selection | [APC, off and reset plans](../data/voter/prospective) | [Algorithm checks](../scripts/check_algorithms.py) and [voter evaluation](../scripts/voter/voter_eval.py) |
| Historical voter repair | [Before and after sources](../data/voter/inspect-ai) | [Paired comparison](../data/voter/inspect-ai/prospective.py) |
| Question-level intervals | [Uncertainty output](../data/metal/results/paired_uncertainty.json) | [20,000 resamples](../scripts/paired_uncertainty.py) |
| Four schedules and controls on ten additional questions | [Held-out plan and traces](../supplement/heldout/README.md) | [Independent replay checks](../supplement/heldout/verify.py) |
| Decision assertions and minimal reversals | [Paired labels](../data/metal/results/pairs.jsonl) and [synthetic inputs](../supplement/certificates/README.md) | [Certificates](../supplement/certificates/check.py) and [reversals](../supplement/certificates/reversals.py) |
| EvalScope, NeMo Skills and DSPy | [Source snapshots](../supplement/extra-voters/sources.json) | [Historical checks](../supplement/extra-voters/check.py) |
| Figures 1–5 and E.1 | [Plot inputs and units](../supplement/figures/README.md) | [Vector figures](../supplement/figures/make_figures.py) |

## Record interpretation

- The two cache profiles are `off` and `reset`. The latter enables prefix caching and resets the cache between complete calls. A reset still allows sharing within a call.
- Each line in `pairs.jsonl` describes a comparison. Use `cohort`, `question` and `batch` together. The ordered arrays `x` and `z` contain decimal strings or null for a failed parse. The application requires five valid labels and at least three matching labels. `before` and `after` preserve the decision and its status.
- The 1,600 comparisons comprise 500 intact pairs, 500 exact repetitions, 500 cyclic references and 100 single-target references. Only the first group measures the cache-policy contrast. Different rows may reuse calls.
- A mixed voter input is an offline test. Correctness grades use the gold answer. Numbers of distinguishing pairs count test opportunities for one historical change, not distinct bugs.
- The instrumented loop clock excludes enqueueing and the final batch write. The measured times do not establish the overhead of instrumentation.

## Reconstructing the inputs

Run `python3 -B verify.py --rebuild --voters --extension` at the repository root. To keep the intermediate files instead of removing them at exit, run `python3 -B scripts/rebuild_primary.py --output build` with a new directory.

1. Rejoin the two interrupted off-profile shards at complete question boundaries. For each shard, 21 complete blocks precede four resumed blocks. Decompress the other two shards unchanged. Verify all four digests against [verified-capture.sha256](../data/metal/results/verified-capture.sha256). Its capture paths describe the reconstructed streams, which are temporary by default.
2. [Rebuild the primary analysis](../scripts/analyze_apc50.py) and compare both the summary and all paired records byte for byte. The main panel contains 2,000 accepted calls, 10,000 candidate records and 495,696 sample keys. The two targeted follow-ups are separate supporting records.
3. [Read the assembled records independently](../scripts/verify_metal_independently.py) and compare the result to the recorded second-reader output. Recalculate intervals using the reconstructed pairs. Both comparisons require byte equality.
4. Match the three voter cohorts to the main label pairs. Regenerate the selection plans, verify their hashes and evaluate 17 fixed variants. The original lock includes a digest of `capture_pairs.py`, which is retained unchanged for verification. It refers to earlier local acquisition paths and is never run here. The small `run_apc50.py` module supplies only three file utilities. The optional Inspect AI check uses the pinned source snapshots and Pydantic.
5. The [supplement verifier](../supplement/verify_extension.py) checks the bindings to the primary data, acquisition plans, probability example, held-out traces, assertion tests and three additional upstream changes. The ten-question study contains 400 complete calls, 2,000 candidates and 84,029 sampler keys. It uses a separate set of questions and denominators.
6. To exercise the Inspect AI fix and regenerate the figures, add `--inspect --figures rebuilt-figures` after installing the optional dependencies. The six PDF basenames are `motivation`, `overview`, `method`, `equal_budget`, `reversal` and `offline_coverage`.

The top-level [manifest](../SHA256SUMS) covers each distributed file except itself. Frozen acquisition and upstream manifests record the original execution context and can contain provenance hashes of files outside this package. The release checks the captured results without repeating the model calls.
