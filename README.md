# When Does the Vote Change?

**Regression Testing for Batched LLM Decoding**  
Songbo Bu and Zhizhong Tan · Replication package **1.0.0**

Two cache settings returned 58 wrong answers each. Matching the batches shows that six errors disappeared and six new ones appeared. This repository lets you trace those changes through candidate generation, parsing and voting, and test the voting code separately.

[Download 1.0.0](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/1.0.0) · [Evidence guide](docs/REPRODUCIBILITY.md) · [Citation](CITATION.cff) · [Provenance and permissions](licenses/README.md)

## Reproduce the study

Unzip the release or clone this repository at tag `1.0.0`. From the repository root, use Python 3.12 with assertions enabled. The main checks and the raw reconstruction use only the standard library. No model weights, network connection, serving engine or GPU are needed.

```sh
python3 -B verify.py
```

This command checks the SHA-256 manifest, reads the compressed traces and verifies the paired decisions, timing, sampling steps, algorithms and sensitivity analyses. To rebuild the primary tables, run the second trace reader and repeat the 17-variant voter assessment, use the following command. Allow at least 300 MiB of temporary space.

```sh
python3 -B verify.py --rebuild --voters
```

For the historical Inspect AI comparison and the five PDF figures, install the optional dependencies in a fresh environment. The figure directory must not exist. The original plots used Arial. Font substitution can change the appearance of the labels.

```sh
python3 -m pip install -r requirements.txt
python3 -B verify.py --inspect --figures rebuilt-figures
```

Success ends with `All requested checks passed.` A failed assertion, a missing file or a mismatched digest stops the run. Use `python3 -B verify.py --integrity-only` to check file integrity alone.

## What the numbers mean

| Test | Units | Expected result |
|---|---|---|
| Prefix caching disabled vs enabled and reset before each call | 500 pairs of intact batches on 50 GSM8K questions | 309 pairs changed at least one terminal record, 245 changed a parsed label and 33 changed a decision |
| Companion replay at a fixed cache setting | 250 cyclic references per setting | One changed vote per setting. At equal call budgets, cyclic replay covers five times as many anchors as single-target replay and misses a change on their common anchors. |
| Offline voter tests | 500 cache-policy pairs and two sets of 250 companion pairs | Selection plans and outcomes match the frozen results under all 17 synthetic variants |
| Inspect AI before and after one historical repair | Same 500 physical pairs recoded in two ways | Endpoints vs all mixtures distinguish 310 vs 310 pairs for numeric categories and 52 vs 56 pairs for grades |

The reference votes combine outputs from multiple calls. The voter tests combine recorded labels offline. Neither comparison adds to the 33 observed configuration changes. The 500 paired votes share 50 questions.

## Scope and reuse

The recordings come from one Apple M3 Pro using a four-bit Qwen2.5-3B-Instruct checkpoint and vLLM-Metal. The release supports offline reconstruction of these observations. It excludes model weights, live model execution, the manuscript and the earlier study cohorts.

For attribution, use [CITATION.cff](CITATION.cff) and identify the version you used. The [MIT license](LICENSE) applies to original software. See [licenses](licenses/README.md) for dataset, model and upstream software attribution.

## Earlier study materials

The earlier *Five from One* experiments used different questions and protocols. Their counts are separate from the 50-question study above. All links below point to archived material in this repository.

| Material | What to download | Offline check |
|---|---|---|
| Original study cited in the paper | [Source and data at commit 427eff1](https://github.com/B1ueD0g/batched-llm-vote-replay/tree/427eff1fb84dd43204b2903a9bb6d19a7cd6452e) | `python3 -B verify_release.py` |
| Review snapshot | [Source at commit d2bedbc](https://github.com/B1ueD0g/batched-llm-vote-replay/tree/d2bedbc114241c322f39eb8c38bd0cce77b7cbbf) | `python3 -B verify_release.py` |
| IST reviewer package | [IST 1.0.0](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/ist-1.0.0) | `python3 -B verify.py` |
| Preliminary IST package | [4 December 2026](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/ist-reproducibility-20261204) | `python3 -B verify.py` |

Run each check from its own extracted directory. For the two IST archives use the attached ZIP and its companion `SHA256SUMS`. Their tags distinguish the older packages from the current [release 1.0.0](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/1.0.0). The historical snapshots preserve their original metadata. Cite them using the commit links above.
