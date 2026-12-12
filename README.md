# When Does the Vote Change?

**Regression Testing for Batched LLM Decoding**  
Songbo Bu and Zhizhong Tan · Replication package **1.0.0**

Two cache settings returned 58 wrong answers each. Matching the batches shows that six errors disappeared and six new ones appeared. This repository lets you trace those changes through candidate generation, parsing and voting, and test the voting code separately.

[Download 1.0.0](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/1.0.0) · [Evidence guide](docs/REPRODUCIBILITY.md) · [Citation](CITATION.cff) · [Provenance and permissions](licenses/README.md)

## Reproduce the study

Use Python 3.12 with assertions enabled. The trace and voter checks run offline with the standard library. Allow at least 300 MiB of temporary space. The Inspect AI comparison and figure exports have optional dependencies.

### From a checkout of main

The repository contains the 50-question study and a [supplement](supplement/README.md) with ten additional questions. Run the following from the repository root to reconstruct the primary results with two trace readers, repeat the voter tests and verify the supplement.

~~~sh
python3 -B verify.py --rebuild --voters --extension
~~~

To check the historical Inspect AI repair and produce all six vector figures, install the optional dependencies in a fresh environment. Choose a new output directory. The reference build uses Arial.

~~~sh
python3 -m pip install -r requirements.txt
python3 -B verify.py --inspect --figures rebuilt-figures
~~~

The final line reads `All requested checks passed.` For a digest check alone run `python3 -B verify.py --integrity-only`.

### From the two release archives

Download [JSS-replay-1.0.0.zip](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/download/1.0.0/JSS-replay-1.0.0.zip) and [JSS-supplement-1.0.0.zip](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/download/1.0.0/JSS-supplement-1.0.0.zip). Extract them separately in an empty directory. The original `1.0.0` tag and primary ZIP retain the earlier five-figure workflow. The companion ZIP supplies the additional evidence and the [six current figures](supplement/figures/README.md).

~~~sh
unzip JSS-replay-1.0.0.zip -d primary
unzip JSS-supplement-1.0.0.zip -d extra
(cd primary && python3 -B verify.py --rebuild --voters)
python3 -B extra/verify_extension.py primary
~~~

For the optional comparison and figure exports from these archives, run the following in the same parent directory.

~~~sh
python3 -m pip install -r primary/requirements.txt
(cd primary && python3 -B verify.py --inspect)
python3 -B extra/figures/make_figures.py --base primary --output rebuilt-figures
~~~

## What the numbers mean

| Test | Units | Expected result |
|---|---|---|
| Prefix caching disabled vs enabled and reset before each call | 500 pairs of intact batches on 50 GSM8K questions | 309 pairs changed at least one terminal record, 245 changed a parsed label and 33 changed a decision |
| Companion replay at a fixed cache setting | 250 cyclic references per setting | One changed vote per setting. At equal call budgets, cyclic replay covers five times as many anchors as single-target replay and misses a change on their common anchors. |
| Offline voter tests | 500 cache-policy pairs and two sets of 250 companion pairs | Selection plans and outcomes match the frozen results under all 17 synthetic variants |
| Inspect AI before and after one historical repair | Same 500 physical pairs recoded in two ways | Endpoints vs all mixtures distinguish 310 vs 310 pairs for numeric categories and 52 vs 56 pairs for grades |
| Four schedules on ten held-out questions | 400 additional calls across four processes | All 50 physical cache comparisons preserved the vote. A permuted schedule changed one assembled vote. |
| Three further aggregation changes | EvalScope, NeMo Skills and DSPy on the recorded label pairs | Mixtures exposed differences on one extra pair for EvalScope and five for NeMo Skills. Endpoint checks already distinguished all three revisions. |

The reference votes combine outputs from multiple calls. The voter tests combine recorded labels offline. Neither comparison adds to the 33 observed configuration changes. The 500 paired votes share 50 questions. The ten held-out questions are reported separately.

## Scope and reuse

The recordings come from one Apple M3 Pro using a four-bit Qwen2.5-3B-Instruct checkpoint and vLLM-Metal. The release supports offline reconstruction of these observations. It excludes model weights, live model execution, the manuscript and the earlier study cohorts.

For attribution, use [CITATION.cff](CITATION.cff) and identify the version you used. The [MIT license](LICENSE) applies to original software. See [licenses](licenses/README.md) and the [supplemental source manifest](supplement/extra-voters/sources.json) for dataset, model and upstream software attribution.

## Earlier study materials

The earlier *Five from One* experiments used different questions and protocols. Their counts are separate from the 50-question study above. All links below point to archived material in this repository.

| Material | What to download | Offline check |
|---|---|---|
| Original study cited in the paper | [Source and data at commit 427eff1](https://github.com/B1ueD0g/batched-llm-vote-replay/tree/427eff1fb84dd43204b2903a9bb6d19a7cd6452e) | `python3 -B verify_release.py` |
| Review snapshot | [Source at commit d2bedbc](https://github.com/B1ueD0g/batched-llm-vote-replay/tree/d2bedbc114241c322f39eb8c38bd0cce77b7cbbf) | `python3 -B verify_release.py` |
| IST reviewer package | [IST 1.0.0](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/ist-1.0.0) | `python3 -B verify.py` |
| Preliminary IST package | [4 December 2026](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/ist-reproducibility-20261204) | `python3 -B verify.py` |

Run each check from its own extracted directory. For the two IST archives use the attached ZIP and its companion `SHA256SUMS`. Their tags distinguish the older packages from the current [release 1.0.0](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/1.0.0). The historical snapshots preserve their original metadata. Cite them using the commit links above.
