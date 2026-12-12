# When Does the Vote Change?

**Submission supplement 1.0.0** · Songbo Bu and Zhizhong Tan

This companion archive adds the held-out experiment, proof checks, three historical changes to aggregation code and a portable entry point for acquiring traces. It uses the [primary replication package 1.0.0](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/1.0.0) unchanged. Use the named release asset JSS-replay-1.0.0.zip (SHA-256 `3e7ed143af4905f60d048daa96944936166fbed75f9738206934e0067976ad05`). The supplement is supplied separately with the paper.

## Offline workflow

Use an empty working directory and Python 3.12 with assertions enabled. The following commands use the standard library. Allow at least 300 MiB of temporary space. Neither network access nor model weights are needed once you have the two ZIP files.

~~~sh
unzip JSS-replay-1.0.0.zip -d primary
unzip JSS-supplement-1.0.0.zip -d extra
(cd primary && python3 -B verify.py --rebuild --voters)
python3 -B extra/verify_extension.py primary
~~~

The first check reconstructs the original 50 questions. For the Inspect AI comparison, use the optional dependencies and instructions in primary/README.md. The second command verifies this archive and prints `All extension checks passed.` on success. It stops on missing, malformed or inconsistent inputs. This package does not pool the additional ten questions with the original results.

| Evidence | Reproduction entry | What to inspect |
|---|---|---|
| Probability example in Section 3 | [coverage.py](coverage.py) | Exact rational check on 99 bit probabilities for the two-slot example |
| Four equal-budget schedules and controls | [heldout](heldout/README.md) | Frozen plan, four raw trace streams, matched outcomes and timings in report.json |
| Decision tests and Appendix B | [certificates](certificates/README.md) | All minimal reversals, minimum pins, input order and width stress checks |
| Historical aggregation changes | [extra-voters](extra-voters/README.md) | Before and after routines, adapter scope, results and additional witnesses |
| Original Metal collection | [acquisition](acquisition/README.md) | Environment, frozen plan bindings and two follow-up runs |

The two archives are separate. If running a certificate or extra-voter script individually from inside this directory, append `--pairs ../primary/data/metal/results/pairs.jsonl`. For an independent new capture follow the relevant acquisition instructions and write to a new location. Availability of historical development wheels and identical numerical behavior on a different system are not assured.

## Figures in the revised manuscript

With Matplotlib installed, run the following from the parent of the extracted archives.

~~~sh
python3 -B extra/figures/make_figures.py --base primary --output new-figures --qa-dir previews
~~~

This command produces the six current figures. The figure command in the primary archive reproduces the five earlier exports. See [the figure guide](figures/README.md) for evidence paths, plotting dependencies and units.

## Attribution

The authors' verification and collection code is distributed under the [MIT license](LICENSE). The [GSM8K notice](licenses/GSM8K-MIT.txt) applies to source questions and answers. The [upstream manifest](extra-voters/sources.json) identifies each historical version and license. The included notices govern those third-party files. Model outputs and timing traces describe these specific runs. No weights, runtime binaries, fonts or unpublished manuscript are included.
