"""Parse naturally sampled numeric answers and account for every preregistered slot."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import statistics


WIDTH = 5
EXACT_NUMBER = r"-?[0-9]+(?:\.[0-9]+)?"
NORMALIZED_NUMBER = r"[+-]?\$?(?:(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+)|[0-9]+)(?:\.[0-9]+)?"
NUMBERS = {
    "exact": EXACT_NUMBER,
    "normalized": NORMALIZED_NUMBER,
}
COMPLETE_TERMINALS = {"eog", "answer_line", "cap"}
OK = {"ok_newline", "ok_eog"}
WORK_KEYS = {
    "prefill_tokens": "prefill_tokens",
    "suffix_decode_calls": "suffix_decode_calls",
    "total_decode_calls": "decode_calls",
    "total_decode_token_rows": "decoded_tokens",
    "shared_prefix_forward_tokens": "shared_generated_decode_tokens",
}


def canonical_number(value):
    digits = value.replace("$", "").replace(",", "")
    sign = "-" if digits.startswith("-") else ""
    integer, _, fraction = digits.lstrip("+-").partition(".")
    integer = integer.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    if not fraction and integer == "0":
        return "0"
    return sign + integer + ("." + fraction if fraction else "")


def parse_line(lane, pattern, marker, layout):
    """Accept an explicit full line, or an end-of-generation-delimited full line."""
    terminal = lane["terminal"]
    if terminal not in COMPLETE_TERMINALS:
        return "unexpected_terminal", None, None
    try:
        raw = bytes.fromhex(lane["text_hex"])
    except (TypeError, ValueError):
        return "invalid_hex", None, None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "invalid_utf8", None, None

    if not text.strip(" \t\r\n"):
        return "blank_output", None, None
    if terminal == "answer_line" and not text.endswith("\n") and "\n" not in text:
        return "answer_line_stop_without_newline", None, None

    lines = text.split("\n")
    preceding_content = False
    preceding_marker = False
    for index, line in enumerate(lines):
        newline = index < len(lines) - 1
        if newline and line.endswith("\r"):
            line = line[:-1]  # Native stop uses LF and CRLF, not other Unicode separators.
        stripped = line.strip(" \t")
        if not stripped:
            continue
        candidate = pattern.fullmatch(stripped)
        if candidate is not None:
            if not newline and terminal != "eog":
                return "unterminated_answer", None, index
            if preceding_marker:
                return "earlier_malformed_marker", None, index
            if layout == "first" and preceding_content:
                return "answer_not_first_nonempty_line", None, index
            return ("ok_newline" if newline else "ok_eog",
                    canonical_number(candidate.group(1)), index)
        if stripped.startswith(marker):
            if not newline and terminal == "cap":
                return "unterminated_malformed_marker", None, index
            preceding_marker = True
        preceding_content = True
    if preceding_marker:
        return "malformed_marker", None, None
    if terminal == "answer_line":
        return "answer_line_stop_without_matching_line", None, None
    return ("cap_without_answer" if terminal == "cap" else "eog_without_answer"), None, None


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def shape(path):
    payload = path.read_bytes()
    lines = payload.splitlines()
    if not lines:
        return None, [], [{"kind": "empty_capture"}], sha256(payload).hexdigest()

    parsed = []
    failures = []
    for ordinal, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            ensure(ordinal == len(lines), f"{path.name}:{ordinal}: invalid internal JSONL row")
            failures.append({"kind": "partial_last_line", "line": ordinal,
                             "bytes": len(line), "partial_sha256": sha256(line).hexdigest(),
                             "diagnostic": type(exc).__name__})
            continue
        ensure(isinstance(row, dict), f"{path.name}:{ordinal}: JSONL row is not an object")
        parsed.append(row)
    if not parsed:
        return None, [], failures, sha256(payload).hexdigest()
    meta, *rows = parsed
    ensure(meta.get("kind") == "metadata", f"{path.name}: metadata record required")
    ensure(meta.get("slot_count") == WIDTH, f"{path.name}: expected exactly five registered slots")
    ensure(isinstance(meta.get("cap"), int) and meta["cap"] >= 1, f"{path.name}: invalid cap")
    ensure(isinstance(meta.get("prefix_tokens"), int) and meta["prefix_tokens"] >= 0,
           f"{path.name}: invalid prefix depth")
    return meta, rows, failures, sha256(payload).hexdigest()


def identity(row):
    return {key: value for key, value in row.items() if key != "elapsed_ms"}


def load_captures(paths, items, arms):
    observed = {}
    failed = set()
    conflicts = set()
    duplicate_counts = Counter()
    provenance = []
    reference = None
    fields = ("model_id", "llama_cpp", "slot_count", "cap", "temperature", "top_k",
              "prefix_tokens", "n_ctx", "n_threads", "seed_key", "rng",
              "stop_mode", "decode_mode")
    for path in paths:
        meta, rows, warnings, digest = shape(path)
        if meta is not None:
            config = {key: meta.get(key) for key in fields}
            if reference is None:
                reference = config
            ensure(config == reference, f"{path.name}: incompatible native configuration")
        exit_path = path.with_suffix(".exit")
        exit_code = None
        if exit_path.is_file():
            exit_code = int(exit_path.read_text().strip())
        if meta is not None and isinstance(meta.get("start"), int) and isinstance(meta.get("count"), int):
            runs = list(items)[meta["start"]:meta["start"] + meta["count"]]
            declared = set(runs)
        else:
            declared = None
        provenance.append(dict(file=path.name, sha256=digest, exit=exit_code, metadata=meta,
                               diagnostics=warnings))
        for row in rows:
            batch, arm, kind = (row.get(key) for key in ("batch", "mode", "kind"))
            ensure(batch in items and arm in {"A", "B", "C"},
                   f"{path.name}: unregistered batch or arm")
            if declared is not None:
                ensure(batch in declared, f"{path.name}: batch not in declared shard interval")
            item = items[batch]
            ensure(row.get("item_id") == item["item_id"], f"{path.name}: item ID mismatch at batch {batch}")
            if arm not in arms:
                continue
            key = (batch, arm)
            if kind == "runtime_failure":
                warnings.append(row)
                failed.add(key)
            elif kind == "batch":
                previous = observed.get(key)
                if previous is not None:
                    duplicate_counts["matching"] += identity(previous) == identity(row)
                    if identity(previous) != identity(row):
                        conflicts.add(key)
                        duplicate_counts["conflicting"] += 1
                else:
                    observed[key] = row
            else:
                raise ValueError(f"{path.name}: unexpected row kind {kind!r}")
    return observed, failed, conflicts, duplicate_counts, provenance, reference


def check_native_receipt(row, cap, prefix):
    """Check captured event-to-slot ownership; the native trace remains the trust root."""
    lanes = row["lanes"]
    ensure([lane["slot"] for lane in lanes] == list(range(WIDTH)), "ordered slots do not match")
    ensure(len(row["seeds"]) == WIDTH and len(set(row["seeds"])) == WIDTH, "seed register width")
    lengths = [len(lane["tokens"]) for lane in lanes]
    ensure(all(1 <= n <= cap for n in lengths), "native token cap")
    inherited_width = min(prefix, lengths[0]) if row["mode"] == "C" else 0
    logical_choices = 0
    observed_choices = 0
    for lane in lanes:
        slot, events, terminal = lane["slot"], lane["events"], lane["terminal"]
        ensure(terminal in COMPLETE_TERMINALS, "unknown native terminal")
        ensure(terminal != "cap" or len(events) == cap, "cap terminal stopped early")
        ensure(len(events) == len(lane["tokens"]) >= inherited_width, "event/token shape or copied prefix")
        for index, (event, token) in enumerate(zip(events, lane["tokens"])):
            ensure(event["token"] == token and event["position"] == index, "token/event discrepancy")
            logical_choices += 1
            if index < inherited_width:
                anchor = lanes[0]["events"][index]
                ensure(event["draw_owner"] == 0 and event["new_draw"] is (slot == 0),
                       "shared prefix draw ownership")
                ensure(token == anchor["token"] and event["draw_word"] == anchor["draw_word"],
                       "shared prefix draw identity")
            else:
                ensure(event["draw_owner"] == slot and event["new_draw"] is True,
                       "separate slot draw ownership")
            observed_choices += event["new_draw"]
    return lengths, logical_choices, observed_choices


def score(row, gold, options, config):
    lengths, logical, actual = check_native_receipt(row, config["cap"], config["prefix_tokens"])
    parsed = [parse_line(lane, options.pattern, options.marker, options.layout) for lane in row["lanes"]]
    counts = Counter(value for state, value, _ in parsed if state in OK)
    valid_five = sum(counts.values()) == WIDTH
    winner = max(counts, key=counts.get) if valid_five and max(counts.values()) >= 3 else None
    return dict(
        slot_status=[state for state, _, _ in parsed],
        answers=[value for _, value, _ in parsed],
        answer_line_index=[index for _, _, index in parsed],
        terminal=[lane["terminal"] for lane in row["lanes"]],
        generated_tokens=lengths,
        valid_five=valid_five,
        votes=dict(counts),
        majority=winner,
        correct=None if gold is None else winner is not None and Decimal(winner) == Decimal(gold),
        shared_root_contains_complete_answer=(
            row["mode"] == "C" and valid_five and max(lengths) <= config["prefix_tokens"]
        ),
        shared_root_finishes_all_slots=(
            row["mode"] == "C" and max(lengths) <= config["prefix_tokens"]
        ),
        logical_draws=logical,
        actual_draws=actual,
        **{label: row.get(key) for label, key in WORK_KEYS.items()},
        elapsed_ms=row.get("elapsed_ms"),
    )


def summarize_arm(rows, count):
    slot = Counter(state for row in rows for state in row["slot_status"])
    slot["not_produced_or_unresolved"] = WIDTH * (count - len(rows))
    terminals = Counter(state for row in rows for state in row["terminal"])
    published = sum(row["majority"] is not None for row in rows)
    scored = all(row["correct"] is not None for row in rows)
    has_gold = bool(rows) and scored
    correct = sum(row["correct"] is True for row in rows)
    lengths = [length for row in rows for length in row["generated_tokens"]]
    times = [row["elapsed_ms"] for row in rows if row["elapsed_ms"] is not None]
    return dict(
        registered_groups=count,
        complete_groups=len(rows),
        missing_groups=count-len(rows),
        valid_lanes=sum(slot[k] for k in OK),
        valid_five=sum(row["valid_five"] for row in rows),
        majority=published,
        correct_majority=correct if has_gold else None,
        incorrect_majority=published-correct if has_gold else None,
        abstain_completed=len(rows)-published,
        correct_given_published={"count": correct, "total": published} if has_gold else None,
        slot_status=dict(slot),
        native_terminal=dict(terminals),
        shared_root_contains_complete_answer=sum(row["shared_root_contains_complete_answer"] for row in rows),
        shared_root_finishes_all_slots=sum(row["shared_root_finishes_all_slots"] for row in rows),
        work={key: sum(row[key] for row in rows if row[key] is not None)
              for key in ("logical_draws", "actual_draws", *WORK_KEYS)},
        median_generated_tokens=statistics.median(lengths) if lengths else None,
        median_elapsed_ms=statistics.median(times) if times else None,
    )


def disposition(row):
    if row is None:
        return "unknown"
    if row["majority"] is None:
        return "abstain"
    if row["correct"] is None:
        return "published"
    return "correct" if row["correct"] else "incorrect"


def paired(items, observed, left, right):
    transitions = Counter()
    counts = Counter()
    for item in items:
        one, two = (item["results"][arm] for arm in (left, right))
        transition = disposition(one) + "->" + disposition(two)
        transitions[transition] += 1
        if one is None or two is None:
            continue
        counts["complete_pairs"] += 1
        counts["changed_slot_values"] += one["answers"] != two["answers"]
        counts["changed_vote_multiset"] += one["votes"] != two["votes"]
        counts["changed_decision"] += one["majority"] != two["majority"]
        first, second = (observed[(item["batch"], arm)]["lanes"] for arm in (left, right))
        counts["same_ordered_token_sequences"] += (
            [r["tokens"] for r in first] == [r["tokens"] for r in second]
        )
    return dict(registered_pairs=len(items), complete_pairs=counts.pop("complete_pairs", 0),
                disposition_transitions=dict(transitions), counts=dict(counts))


def analyze(args):
    source = args.items.read_bytes()
    manifest = json.loads(source)
    registered = []
    for item in manifest["items"]:
        ident = item.get("item_id", item.get("id"))
        ensure(isinstance(ident, str) and bool(ident), "missing item ID")
        ensure(item.get("id", ident) == ident, "inconsistent item ID aliases")
        registered.append(dict(item, item_id=ident))
    items = {item["batch"]: item for item in registered}
    ensure(len(items) == len(registered), "duplicate batch registrations")
    ensure(len({item["item_id"] for item in items.values()}) == len(items),
           "duplicate item IDs; one row per natural task")
    if len(args.arms) < 1 or len(set(args.arms)) != len(args.arms) or set(args.arms) - set("ABC"):
        raise ValueError("--arms must be a nonempty selection of A, B, C with no repetitions")
    args.pattern = re.compile(re.escape(args.marker + " ") + "(" + NUMBERS[args.profile] + ")")
    observed, failed, conflicts, repeats, capture_info, config = load_captures(
        args.captures, items, args.arms
    )
    result = []
    for batch, item in items.items():
        gold = None if args.without_gold else item["gold"]
        available = [observed[(batch, arm)] for arm in args.arms
                     if (batch, arm) in observed and (batch, arm) not in conflicts]
        bad_alignment = (len({tuple(row["seeds"]) for row in available}) > 1
                         or len({tuple(row["prompt_tokens"]) for row in available}) > 1)
        scored = {}
        statuses = {}
        for arm in args.arms:
            key = (batch, arm)
            scored[arm] = None
            if key in conflicts:
                statuses[arm] = "conflicting_native_repeats"
            elif key not in observed:
                statuses[arm] = "runtime_failure" if key in failed else "missing_capture"
            elif bad_alignment:
                statuses[arm] = "paired_registration_disagreement"
            else:
                try:
                    scored[arm] = score(observed[key], gold, args, config)
                except (KeyError, TypeError, ValueError) as exc:
                    statuses[arm] = "unknown_native_receipt: " + str(exc)
                else:
                    statuses[arm] = "ok"
        row = dict(batch=batch, item_id=item["item_id"], results=scored, record_status=statuses)
        if not args.without_gold:
            row["gold"] = gold
        result.append(row)

    by_arm = {arm: summarize_arm([row["results"][arm] for row in result
                                  if row["results"][arm] is not None], len(result))
              for arm in args.arms}
    for arm in args.arms:
        by_arm[arm]["record_status"] = dict(Counter(row["record_status"][arm] for row in result))
    pairs = {left + right: paired(result, observed, left, right)
             for left, right in combinations(args.arms, 2)}
    return dict(
        registered_questions=len(result),
        items_sha256=sha256(source).hexdigest(),
        analysis=dict(layout=args.layout, marker=args.marker, profile=args.profile,
                      gold_scored=not args.without_gold, arms=args.arms),
        native_configuration=config,
        captures=capture_info,
        duplicate_records=dict(repeats),
        arms=by_arm, **pairs,
        items=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--captures", type=Path, nargs="+", required=True)
    parser.add_argument("--arms", default="BC")
    parser.add_argument("--layout", choices=("first", "any"), default="any")
    parser.add_argument("--marker", choices=("Final:", "####"), default="Final:")
    parser.add_argument("--profile", choices=tuple(NUMBERS), default="exact")
    parser.add_argument("--without-gold", action="store_true",
                        help="Compute coverage and pair behavior without reading gold answers.")
    args = parser.parse_args()
    print(json.dumps(analyze(args), ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
