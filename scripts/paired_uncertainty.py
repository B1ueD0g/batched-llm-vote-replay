"""Calculate descriptive question-level uncertainty and equal-budget effects."""
from argparse import ArgumentParser
from collections import defaultdict
from math import comb, sqrt
from pathlib import Path
from random import Random
import json

from run_apc50 import read, sha, unique_write

Z95 = 1.959963984540054
DRAWS = 20000
SEED = 1999210


def score_interval(successes, n):
    if not n:
        return None
    rate = successes / n
    adjusted = (rate + Z95**2 / (2*n)) / (1 + Z95**2/n)
    spread = Z95 * sqrt((rate*(1-rate) + Z95**2/(4*n))/n) / (1 + Z95**2/n)
    return [max(0., adjusted - spread), min(1., adjusted + spread)]


def rule(before, after):
    return before != "wrong_release" and after == "wrong_release"


def any_event(flags):
    n, count = len(flags), sum(flags)
    return {"questions_with_event": count, "complete_question_blocks": n,
            "score_interval_95": score_interval(count, n),
            "zero_event_one_sided_95_upper": 1-0.05**(1/n) if n and not count else None}


def sample_mean_uncertainty(effects):
    n = len(effects)
    if not n:
        return {"point": None, "descriptive_cluster_percentile_95": None}
    r = Random(SEED)
    sampled = sorted(sum(r.choices(effects, k=n))/n for _ in range(DRAWS))
    return {"point": sum(effects)/n, "descriptive_cluster_percentile_95":
            [sampled[int(DRAWS * 0.025)],sampled[int(DRAWS * 0.975) - 1]]}


def paired_comparison(a,b):
    count_left = sum(x and not z for x,z in zip(a,b))
    count_right = sum(z and not x for x,z in zip(a,b))
    discordants = count_left+count_right
    sign_p = min(1., 2*sum(comb(discordants,n) for n in range(min(count_left,count_right)+1))
                 / (2**discordants)) if discordants else None
    return {"question_blocks": len(a), "left_only": count_left, "right_only": count_right,
            "both": sum(x and z for x,z in zip(a,b)), "neither": sum(not (x or z) for x,z in zip(a,b)),
            "paired_delta": sample_mean_uncertainty([int(x)-int(z) for x,z in zip(a,b)]),
            "two_sided_exact_discordance_p_descriptive": sign_p}


def report(plan, rows):
    matched = {q["id"]: q["matched_anchor"] for q in plan["questions"]}
    buckets = defaultdict(lambda: defaultdict(list))
    for r in rows:
        buckets[r["cohort"]][r["question"]].append(r)
    # The complete-block gate keeps partly observed questions out of clustered summaries.
    n = {"jss_apc_off_reset": 10, **{f"jss_{method}_{profile}": 1 if method == "single" else 5
                                      for method in ("cyc","exact","single") for profile in ("off","reset")}}
    summaries = {}
    for cohort, count in n.items():
        blocks = [r for r in buckets[cohort].values() if len(r) == count]
        n_shift = [sum(r["decision_changed"] for r in q) for q in blocks]
        n_new_wrong = [sum(rule(r["before"]["state"],r["after"]["state"]) for r in q) for q in blocks]
        n_lost_wrong = [sum(rule(r["after"]["state"],r["before"]["state"]) for r in q) for q in blocks]
        summaries[cohort] = {"any_decision_change": any_event([x>0 for x in n_shift]),
                             "any_terminal_change": any_event([any(r["terminal_changes"] for r in q) for q in blocks]),
                             "any_introduced_wrong_release": any_event([x>0 for x in n_new_wrong]),
                             "any_removed_wrong_release": any_event([x>0 for x in n_lost_wrong]),
                             "decision_shift_rate": sample_mean_uncertainty([x/count for x in n_shift]),
                             "net_wrong_release_rate_delta": sample_mean_uncertainty(
                                 [(u-v)/count for u,v in zip(n_new_wrong,n_lost_wrong)])}
    matched_comparisons = {}
    for profile in ("off","reset"):
        arms = {method: {q: r for q, rs in buckets[f"jss_{method}_{profile}"].items()
                         for r in rs if r["batch"] == matched[q]} for method in ("cyc","single","exact")}
        shared = sorted(set.intersection(*(set(arm) for arm in arms.values())))
        matched_comparisons[profile] = {"complete_shared_questions": len(shared)}
        for method in ("single","exact"):
            entry = {}
            matched_comparisons[profile]["cyc_vs_"+method] = entry
            for metric in ("terminal_changes","decision_changed"):
                entry[metric] = paired_comparison([bool(arms["cyc"][q][metric]) for q in shared],
                                                  [bool(arms[method][q][metric]) for q in shared])
        all_methods = {method: {q: rs for q,rs in buckets[f"jss_{method}_{profile}"].items()
                                if len(rs) == n[f"jss_{method}_{profile}"]} for method in ("cyc","single","exact")}
        same_budget = sorted(set.intersection(*(set(arm) for arm in all_methods.values())))
        capture = {"complete_shared_questions": len(same_budget), "followup_calls_per_method_per_question": 5}
        for method in ("single","exact"):
            capture["cyc_vs_"+method] = {
                metric: paired_comparison([any(r[metric] for r in all_methods["cyc"][q]) for q in same_budget],
                                          [any(r[metric] for r in all_methods[method][q]) for q in same_budget])
                for metric in ("terminal_changes","decision_changed")}
        matched_comparisons[profile]["whole_budget_detections"] = capture
    return {"question_level": summaries, "paired_methods": matched_comparisons,
            "draws": DRAWS, "cluster_bootstrap_seed": SEED,
            "limits": "Finite observed workload. Descriptive intervals use question blocks. Score and exact limits assume exchangeable independent questions, not independent within-question seeds. Sparse effects and selection limit generalization."}


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("freeze", "pairs", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    with args.pairs.open() as stream:
        rows = [json.loads(line) for line in stream]
    result = report(read(args.freeze), rows)
    unique_write(args.output, result | {"freeze_sha256": sha(args.freeze), "pairs_sha256": sha(args.pairs)})
