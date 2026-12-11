"""Reconstruct post hoc request-count diagnostics from the accepted Metal steps.

Run python3 -B scripts/check_steps.py [path/to/archive]. Input streams are reassembled
as in check_pairs.py. No model calls or writes. Indices in the traces are
zero-based. The examples printed here use one-based slots and token positions.
"""

from collections import Counter, defaultdict
import json

from check_pairs import evidence_root, ordered_records, pairs_from_archive, read


def reconstruct(metal):
    """Index each sampled token by its own request and position, not global step."""
    records = {}
    forward_rows = Counter()
    samples = 0
    for profile, lines, _ in ordered_records(metal, read(metal / "freeze.json")):
        batch_key = None
        for line in lines:
            row = json.loads(line)
            if row["kind"] == "begin":
                assert batch_key is None
                batch_key = profile, row["question_id"], row["arm"], row["batch"]
                assert batch_key not in records
                slots = {r["internal_id"]: r["slot"] for r in row["requests"]}
                seeds = {r["internal_id"]: r["seed"] for r in row["requests"]}
                assert sorted(slots.values()) == list(range(5))
                sequences = [[] for _ in range(5)]
                cached = {}
            elif row["kind"] == "paged_step":
                assert batch_key is not None
                packed = row["packed"]
                assert sorted(packed) == sorted(row["num_scheduled_tokens"])
                # Requests packed together and scheduled token rows differ during prefill.
                forward_rows[profile, batch_key[2]] += sum(row["num_scheduled_tokens"].values())
                cached.update(row["new_request_prefix_counts"])
                for sample in row["samples"]:
                    request = sample["request_id"]
                    seq = sequences[slots[request]]
                    assert request in packed and seeds[request] == sample["seed"]
                    assert sample["position"] == len(seq)
                    seq.append((len(packed), sample["token_id"], tuple(sample["key_u32"])))
                    samples += 1
            else:
                assert row["kind"] == "end"
                assert batch_key == (profile, row["question_id"], row["arm"], row["batch"])
                assert len(row["outputs"]) == 5
                for j, out in enumerate(row["outputs"]):
                    request = out["internal_id"]
                    assert j == out["slot"] == slots[request] and out["seed"] == seeds[request]
                    assert out["token_ids"] == [token for _, token, _ in sequences[j]]
                    assert out["num_cached_tokens"] == cached[request]
                records[batch_key] = sequences, row["outputs"]
                batch_key = None
        assert batch_key is None
    assert (len(records), samples) == (2000, 495696)
    work = read(metal / "results/summary.json")["work"]
    assert len(forward_rows) == 8
    for (profile, arm), total in forward_rows.items():
        assert total == work[profile][arm]["forward_rows"]
    print(len(records), "batches,", samples, "samples, forward rows", dict(forward_rows))
    return records


def classify(token, count):
    """Compare first differences over the common positions of the two targets."""
    if token is None:
        return 0 if count is None else 1
    if count is None:
        return 2
    if token < count:
        return 3
    return 4 if token == count else 5


def main(archive):
    metal = archive / "metal"
    records = reconstruct(metal)
    bins = defaultdict(lambda: [0] * 6)
    examples = {}
    first_slot = Counter()
    for pair in pairs_from_archive(metal):
        cohort = pair["cohort"]
        if cohort == "jss_apc_off_reset":
            profile, method = "off", "apc"
        else:
            _, method, profile = cohort.split("_")
        # APC indexes the five anchors 0..4 and the five physical donors 5..9.
        question, rank = pair["question"], pair["batch"] % 5
        left, out_x = records[profile, question, pair["arm"], rank]
        changes = {v["slot"]: v for v in pair["terminal_shift_locations"]}
        assert len(changes) == pair["terminal_changes"]
        for j in range(5):
            if method == "apc":
                key = "reset", question, pair["arm"], rank
            elif method == "cyc":
                key = profile, question, "cyclic", (rank + j) % 5
            elif method == "single":
                key = profile, question, "single", j
            else:
                assert method == "exact"
                key = profile, question, "exact", rank
            right, out_z = records[key]
            assert out_x[j]["seed"] == out_z[j]["seed"]
            assert out_x[j]["parsed"] == pair["x"][j] and out_z[j]["parsed"] == pair["z"][j]
            token = count = None
            for i, ((nx, tx, kx), (nz, tz, kz)) in enumerate(zip(left[j], right[j])):
                assert kx == kz
                if nx != nz and count is None:
                    count = i
                if tx != tz and token is None:
                    token = i
            # In this panel every changed terminal has an unequal token on the
            # shared range. A pure length/stop change would need its own bin.
            if token is None:
                assert j not in changes and len(left[j]) == len(right[j])
                assert out_x[j]["endpoint"] == out_z[j]["endpoint"]
            else:
                assert token == changes[j]["first_unequal_shared_position"]
                assert list(left[j][token][2]) == changes[j]["verified_shared_native_key"]
                assert [left[j][token][1], right[j][token][1]] == changes[j]["unequal_token_ids"]
                if method != "apc" and pair["decision_changed"]:
                    assert question not in examples and count is not None
                    examples[question] = (
                        j + 1,
                        count + 1,
                        token + 1,
                        left[j][token][0],
                        right[j][token][0],
                    )
            if method == "apc":
                assert out_x[j]["num_cached_tokens"] == 0
                assert out_z[j]["num_cached_tokens"] == pair["apc_reset_cached_tokens_by_slot"][j]
                if j == 0:
                    assert out_z[j]["num_cached_tokens"] == 0
                    first_slot["pairs"] += 1
                    first_slot["outputs"] += token is not None
                    first_slot["labels"] += out_x[j]["parsed"] != out_z[j]["parsed"]
            bins[cohort][classify(token, count)] += 1

    print("Uncached first position:", dict(first_slot))
    assert first_slot == {"pairs": 500, "outputs": 112, "labels": 72}
    assert bins == {
        "jss_apc_off_reset": [1464, 533, 329, 111, 4, 59],
        "jss_cyc_off": [261, 981, 0, 0, 0, 8],
        "jss_cyc_reset": [261, 978, 0, 0, 0, 11],
        "jss_exact_off": [1250, 0, 0, 0, 0, 0],
        "jss_exact_reset": [1250, 0, 0, 0, 0, 0],
        "jss_single_off": [54, 193, 0, 0, 0, 3],
        "jss_single_reset": [53, 194, 0, 0, 0, 3],
    }
    # Pool profiles only for the within-profile rows, in the manuscript's order.
    print("Total, changed (never, before, at, after), unchanged (counts differ, counts agree)")
    for method in ("apc", "cyc", "single", "exact"):
        included = [v for name, v in bins.items() if name.startswith("jss_" + method + "_")]
        totals = [sum(column) for column in zip(*included)]
        print(method, sum(totals), *totals[2:], totals[1], totals[0])
    print(
        "Companion vote changes (slot, first count difference, first token difference,"
        " request counts at token difference):",
        examples,
    )
    assert examples == {
        "GSM8K-test-1231": (1, 30, 32, 1, 2),
        "GSM8K-test-1134": (2, 22, 33, 1, 3),
        "GSM8K-test-1293": (1, 23, 70, 1, 1),
    }


if __name__ == "__main__":
    main(evidence_root())
