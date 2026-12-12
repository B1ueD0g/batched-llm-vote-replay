# Native Metal acquisition for release 1.0.0

This supplement reuses the exact prompts, seeds and call order in the [JSS 1.0.0 release](https://github.com/B1ueD0g/batched-llm-vote-replay/releases/tag/1.0.0). Download and extract that release separately. Point `BASE` to the directory containing `verify.py`, `scripts/` and `data/metal/`. Run these commands from the supplement root. Keep the original release intact.

```sh
BASE=/path/to/extracted-release
python3 -I -B acquisition/replay.py check --base "$BASE"
```

## Offline check

Use Python 3.12 with assertions enabled. The command uses the standard library. It checks all three plan digests, their bound runner, probe, scorer and selection inputs, and the two primary readers. It validates the frozen schedule, loads the probe and scorer in a temporary directory and runs both follow-up verifiers against decompressed archived traces. Both regenerated reports must match the original bytes. To reconstruct the original main results and handle the two interrupted traces, run `python3 -B verify.py --rebuild --voters` in `BASE`.

The packaging check passed for all four scheduled shards and reproduced both follow-up reports byte for byte. Appending a newline to a disposable copy of `model_audit.py` triggered the digest check. These checks did not start a model or test a new installation.

## Optional new capture on Apple Silicon

Use an isolated Python 3.12 environment with the exact packages in `data/metal/runtime.txt` inside `BASE`. The original host used Python 3.12.1 and an M3 Pro with 36 GB of unified memory. `wheel_hashes.txt` identifies the two original arm64 wheels for [vLLM](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) and [vLLM-Metal](https://github.com/vllm-project/vllm-metal/releases/tag/v0.34.0). The recorded environment includes development builds of PyTorch and MLX-LM. Availability of these builds on public indexes has not been tested. The runtime record covers the key packages and does not lock all transitive dependencies. Use the [4-bit MLX checkpoint at the study revision](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit/tree/4f83f8f146fdf28b512a06562b671d7af4fab457) under its own terms. Obtain the complete checkpoint separately. No wheels or weights are included.

```sh
MODEL=/path/to/local-checkpoint
OUT=/path/to/new-results
python3 -I -B acquisition/replay.py preflight --base "$BASE" --model "$MODEL"
python3 -I -B acquisition/replay.py capture --base "$BASE" --model "$MODEL" --output "$OUT/main"
python3 -I -B acquisition/replay.py namespace --base "$BASE" --model "$MODEL" --output "$OUT/namespace"
python3 -I -B acquisition/replay.py companions --base "$BASE" --model "$MODEL" --output "$OUT/companions"
```

`preflight` checks the platform, package metadata and SHA-256 digests of the configuration, tokenizer and weights without starting inference. The three subsequent commands execute on the local GPU and refuse to overwrite existing output directories. Place the results outside both packages and the checkpoint. Each command starts from the original frozen plan. Retain interrupted runs separately and use a fresh destination for another attempt.

* `capture` starts a fresh process for each shard in order `off-0`, `reset-0`, `reset-1`, `off-1`. Each contains 25 questions with 20 width-five calls per question. It writes raw JSONL under `main/captures/`, paired rows and a summary under `main/primary/`, and a second reconstruction at `main/metal-independent.json`. Review missing groups, timing and discrepancies before interpreting a new run. Timings and exact numerical outcomes can differ across runs.
* `namespace` repeats the frozen cache-sharing interventions for GSM8K 0437 and 0018. Its report is `fresh-verified.json`.
* `companions` repeats the 24 scheduled calls from the selected cache-enabled cases and writes `reset-verified.json`. No cache-off case qualified for this follow-up.

Both follow-ups target cases selected from the archived main run. They do not select new cases from the new run. The four original source files `run_apc50.py`, `model_audit.py`, `followup_salt.py` and `followup_companions.py` retain the bytes bound to their respective plans. The adapter stages the probe and scorer under their original relative paths, so historical project directories are unnecessary. The old cohort-selection commands embedded in these sources are outside this entry point. Capture starts at the frozen cohort, without redrawing the sample.
