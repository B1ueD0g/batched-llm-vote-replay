# Ten held-out blocks at a fixed call budget

The extension compares four ways to spend five follow-up calls on a question. Each method sees the same five initial batches. The tests distinguish a change in the candidate text, a change after parsing and a change in what the application returns.

## Reconstruct the recorded results

Extract the [JSS 1.0.0 release](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/1.0.0) separately. Set `BASE` to its root containing `verify.py`, `scripts/` and `data/metal/`. From the supplement root, run the following with Python 3.12 and assertions enabled. The offline path uses only the standard library, reads the raw traces directly and compares its output with `heldout/report.json` byte for byte.

```sh
BASE=/path/to/extracted-release
python3 -B heldout/verify.py "$BASE"
```

For an optional check of the prompts, gold answers and entire plan, supply the unmodified [GSM8K test file](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl). The file must match `dataset_sha256` in the original 1.0.0 `data/metal/freeze.json`. All IDs are one-based test-file line numbers. Anchor and slot indices are zero-based.

```sh
python3 -B heldout/verify.py "$BASE" --gsm8k /path/to/test.jsonl
```

`exclusions.json` contains the 616 row numbers from `excluded_rows` in the original historical exclusion record. That record has the digest `historical_exclusion_sha256` in the main plan. The smaller list has its own digest in the extension plan. The verifier reconstructs the ranking of the 703 eligible rows, matches the first 50 against the original cohort and checks that the extension took ranks 51 through 60. It recomputes the anchors, column offsets, order and target selection. The extension uses the same model and question source as the main study. Keep its results separate from the original 50 questions.

## Read the report

The verifier binds each trace to `plan.json` and uses the released `analyze_apc50.py` group checker and scorer. It verifies slot identity, prompt hashes, scheduler and prefix-cache records, every observed seed-position key, committed token sequence, endpoint and parsed answer. The second 1.0.0 reader, `verify_metal_independently.py`, checks the same raw events. Its temporary copy adds the expected `active_apc` alias for the header field `apc` and preserves the event bytes. The readers must agree on batch order, endpoints, key count and scheduled work. Allow 50 MiB of temporary space. A separate vote calculation checks both ends of each comparison. A failed check stops report generation. Incomplete observations remain unknown. The stream digests in `profiles` cover the uncompressed bytes.

| Field | Interpretation |
| --- | --- |
| `trial_work` | Five anchor calls per question and five additional calls per method. The common anchor cost appears once. |
| `assembled` | Each reference keeps the anchor seed in its original slot and takes one output from each of five different donor calls. These are checks of the voter on assembled candidates. |
| `same_anchor_assembled` | Each targeted method and both schedules restricted to that method's chosen anchor. The two targeted methods can choose different anchors. |
| `physical` | Pairwise contrasts of the same five anchor batches per question in separate processes. `off_to_trial` measures the direction from disabled to enabled caching. The six contrasts reuse observations. |
| `margin_to_parse_identical_seed_batches` | Direct comparison of the two targeted methods' physical donor batches only where both chose the same anchor and therefore used identical seed vectors. |
| `nonidentical_pairs` | All paired comparisons with any endpoint, label or diagnostic change. Each record retains the original labels, donor labels, decision and first unequal token position where available. |

`cyclic` uses slot offsets 0 through 4. `shift` fixes the first offset at zero and uses a preassigned permutation of the other offsets that differs from `cyclic`. To recover anchor row *r* at slot *j*, take slot *j* of donor row (*r* + offset[*j*]) modulo 5. Each schedule yields five references per question. `margin` chooses the smallest gap between the two largest valid vote counts. `parse` chooses the invalid-label count closest to one, then the largest top valid count. Both break remaining ties by anchor order. For either target, donor *j* keeps only the target's slot *j* and draws fresh companions for the other four slots. Each targeted method yields one reference per question.

The `trial` profile runs the five anchors followed by the 20 interleaved donor calls for each question. The other three profiles run anchors only. `restart` retains anchor order, `reverse` reverses the five batch indices within a question while retaining slot order, and `off` retains anchor order with caching disabled. Every cache-enabled call starts with a prefix-cache reset. The different profiles also differ in preceding work. The restart and reversal comparisons measure observed stability under these schedules.

A terminal change means that the stopping status, text or committed token IDs differ. A label change includes transitions to or from a parse failure. Any parse failure leads to abstention. With five valid labels a release requires three matching answers. Two abstentions count as the same decision even if their diagnostic states differ. A transition between two different wrong answers counts as a changed decision but introduces no additional wrong release. Question lists identify distinct blocks with at least one event. Several comparisons can involve the same question.

`seconds` sums monotonic time from immediately before the instrumented engine loop to its completion. It includes in-loop parsing and trace capture, excludes model startup, cache reset and request admission, and measures no separate instrumentation overhead. `median_seconds` is the median per call. `forward_rows` counts scheduled token rows, including prefill. Timings describe the recorded machine.

## Optional fresh acquisition

Use the checkpoint, runtime and separate preflight check in [the acquisition guide](../acquisition/README.md). Choose a new destination outside the supplement, release and checkpoint. Adding `--model` explicitly starts local Metal inference in four separate processes. The command runs the frozen schedule with 250 trial calls and 50 anchor calls for each other profile. It saves uncompressed traces and a new report. The second command verifies that report without starting a model. Wall time and generated answers may differ from the archived run.

```sh
DEST=/path/to/new-capture
python3 -B heldout/verify.py "$BASE" --captures "$DEST" --model /path/to/checkpoint --write
python3 -B heldout/verify.py "$BASE" --captures "$DEST"
```

Without `--model`, `--write` only creates a missing `report.json` from existing traces. Neither mode overwrites a report. Each profile must have exactly one `.jsonl` or `.jsonl.gz` file. No model weights or runtime binaries are included. Retain the GSM8K attribution and license in `licenses/GSM8K-MIT.txt` of the base release.
