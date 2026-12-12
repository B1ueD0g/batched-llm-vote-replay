# Minimum assertions and deletion order

From the extracted package root, run the following command with Python 3.12 and assertions enabled. Only the standard library is used.

```sh
python3 -B certificates/check.py
```

The checker verifies the SHA-256 digest of `data/metal/results/pairs.jsonl` from version 1.0.0 and compares its computed summary to `expected.json`. Use `--pairs PATH` for another location of the same file. Use `--print` to emit a fresh JSON summary to standard output. No model or network access is needed.

## Comparison

For an ordered pair of label vectors (x, z), each position can take either recorded label. A pin fixes the position to its label in z. The rule releases a label only if every slot parses and the label has at least t votes, where t exceeds half the width. Both abstention reasons have the same action. A sufficient pin set preserves the action taken on z across all remaining choices. Cost is the number of pins, with equal cost per position.

* Direct counting computes the minimum size and a witness by the rule in Algorithm 2.
* Natural deletion starts with all differing slots pinned, visits them from left to right, and deletes each pin if the resulting set is sufficient.
* Invalid-last deletion visits differing slots with valid labels in z before those with invalid labels in z, in increasing index order within each group.

Both deletion procedures maintain counts incrementally. Each attempts d deletions for d differing slots. In the indexed-label model, direct counting and both deletion procedures take linear time in the width. The Python implementations use dictionary counts. The additional verifiers, including enumeration, have separate costs. The outputs record logical work, not wall-clock speed. A small pin set explains a decision under the specified rule. Testing alternative voter implementations can still require further calls.

## Cases and oracle

These are post hoc comparisons on a fixed capture and synthetic mathematical checks. The stress cases deliberately include a failed parse. Their frequencies have no interpretation as deployment rates.

* `physical` uses the 500 intact, paired cache comparisons in both directions. Every distinct pin-deletion order is checked, including the empty order for identical inputs.
* `small` covers every ordered pair over two valid labels and an invalid label for widths 2 through 5, and every integer threshold from floor(k/2)+1 through k. All deletion orders are checked through width 4.
* `synthetic` uses 1,000 ordered pairs for each odd width in the table. A fresh Python random.Random instance uses seed 243114 + k for each width. Both vectors are drawn independently and uniformly over A, B, C and D. One position in z, chosen uniformly, is then replaced by a failed parse. The threshold is (k+1)/2.
* `stress` places the failed parse first in z. For k = 2h+1, x starts with C followed by h copies of A and h of B. The last two groups exchange places in z. The threshold is h+1.

For the physical records, the complete small grid and all synthetic cases through width 9, an independent oracle enumerates the mixtures. It records every set of changes that alters the vote and searches pin sets in order of increasing cardinality for a set that intersects all such changes. It also checks sufficiency of each returned set against the full list. At larger widths a separate full-domain support scan checks sufficiency, and the size comparison uses the analytic rule. The deletion size predicted by the last-invalid-position condition is checked for each natural order and all enumerated orders.

## Results

Natural deletion returned a larger set than necessary in 558 of the 191,808 small cases. Invalid-last deletion always attained the optimum. All 1,512 orders on the physical records attained the optimum, with 42 total pins from off to reset-on and 37 in the reverse direction for each method.

| Synthetic width | Natural above minimum, per 1,000 | Invalid-last above minimum | Direct total pins | Natural total pins | Probes per deletion method, total |
|---:|---:|---:|---:|---:|---:|
| 5 | 79 | 0 | 914 | 1,005 | 3,976 |
| 9 | 180 | 0 | 881 | 1,118 | 6,955 |
| 15 | 255 | 0 | 843 | 1,260 | 11,580 |
| 21 | 298 | 0 | 786 | 1,341 | 15,861 |
| 31 | 334 | 0 | 753 | 1,416 | 23,541 |

The separate worst-case construction leaves k-1 pins under natural deletion and one under either exact method. The JSON records the full distribution of d. The fields `endpoint_box_vectors` and `largest_box` describe sums and maxima of the mathematical domain sizes 2^d. Large domains were counted analytically.

## Which changes could reverse the vote?

```sh
python3 -B certificates/reversals.py
```

This separate post hoc analysis performs no model executions. It supports the same `--pairs PATH` and `--print` options as the size check. Its default comparison target is `reversals.json`. Each case retains the original question, arm and zero-based batch identifier. The arm named `cyclic` in these configuration comparisons is an intact physical donor batch. In `off_to_reset`, x comes from caching off and z from reset-on. Rollback always starts from z, replacing selected coordinates with their values in x. The reverse comparison swaps x and z. All reported slot indices are one-based.

A witness is an inclusion-minimal set of differing slots whose joint rollback changes the strict action, including a switch between an answer and abstention. It need not recover the original answer or correct a mistake. A pin set forces the target if and only if it intersects every witness. A missed witness can be rolled back in full. Conversely, every reversal contains an inclusion-minimal witness. The smallest hitting set therefore gives a minimum certificate. An empty family needs no pins.

When z releases a winner, restoring a failed parse suffices on its own. The other witnesses remove exactly enough votes from the winner to put its count below threshold, using valid alternatives. For an abstention, a release requires repairing every failed parse. If that is feasible, start from the repaired vector and restore the remaining votes needed for each possible winner. The checker discards proper supersets. It separately enumerates all mixtures and pin subsets to verify both the witness families and the hitting-set condition on 191,808 small cases and both directions of all 500 physical pairs. The explicit family may be exponentially large. This small-width diagnostic is separate from the linear-time size algorithms.

### Off to reset-on

Single-slot rollbacks can change the target action on 31 of the 33 changed pairs, including five of the six newly wrong releases. Only joint rollbacks work on physical donor batch 7 of 0437 (slots 2 and 4) and donor batch 5 of 0714 (slots 4 and 5). Among all 500 pairs, 465 have no witness, 30 have one, three have two and two have three. Two pairs with identical endpoint actions also have witnesses. Their mixtures are offline inputs to the voter. No physical vote change is inferred from a mixture.

| Question | Batch | Minimal rollbacks for a new wrong release | Minimum pins |
|---|---|---|---:|
| 0437 | Anchor 0 | {4} | 1 |
| 0437 | Donor 7 | {2, 4} | 1 |
| 0863 | Donor 6 | {2} or {4} | 2 |
| 1156 | Donor 9 | {2} | 1 |
| 1293 | Anchor 2 | {1} | 1 |
| 1293 | Donor 7 | {1} | 1 |

For the correctness-only comparison, one bit records whether the action is equal to the gold answer. Both a wrong release and abstention receive zero. The bit changes on 22 of the 33 changed pairs. It hides the other 11 changes, including five transitions from abstention to a wrong release. Full endpoint comparison detects all 33 physical changes without any rollback.
