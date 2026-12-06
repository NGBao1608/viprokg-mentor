"""Score-level out-of-fold gate between MENTOR_base and MENTOR_base+L (Sec. 4.5).

Each test query is routed to one expert according to a query-level group: whether the entity on
the query side has at least one mention edge (to any entity). The group never reads the answer.
For every seed, the expert of each group is chosen on validation by 3-fold out-of-fold voting:
in each fold, the expert with the higher MRR on the other two folds wins (a tie goes to the base
model); the majority over the three folds is applied to the test queries.

Inputs: per-key rank dumps written by `experiments/train.py --dump_full / --dump_full_valid`
(`dump_{valid,test}_s<seed>.tsv`) of both experts, the dataset `entity2id.tsv` and the mention-edge
file. Output: JSON with MRR / Hits@k (mean over seeds, 95% t interval, df = n_seeds - 1).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as st
from dataclasses import dataclass
from pathlib import Path

T975 = {2: 4.302704, 1: 12.706}
METRICS = ("MRR", "H@1", "H@3", "H@10")


@dataclass
class GroupContext:
    """Lookups needed to assign a query to a group."""

    e2i: dict
    edges: set
    entities_with_edge: set


def load_e2i(path: Path) -> dict:
    """Entity name -> numeric id (header line skipped)."""
    return {
        line.split("\t")[0]: int(line.split("\t")[1])
        for line in Path(path).read_text().splitlines()[1:]
        if line
    }


def load_edges(path: Path) -> set:
    """Unordered entity-id pairs of the mention-edge file (header line skipped)."""
    with Path(path).open(encoding="utf-8") as f:
        return {
            frozenset((int(a), int(b)))
            for a, b in (line.split("\t") for line in f.read().splitlines()[1:] if line)
        }


def query_group(key: tuple, ctx: GroupContext) -> bool:
    """True if the query-side entity has a mention edge; key = (s, p, o, direction)."""
    query_entity = key[2] if key[3] == "head" else key[0]
    return ctx.e2i.get(query_entity, -1) in ctx.entities_with_edge


def pair_has_edge(key: tuple, ctx: GroupContext) -> bool:
    """Mention split of the evaluation protocol (pair-level); used for reporting only."""
    return frozenset((ctx.e2i.get(key[0], -1), ctx.e2i.get(key[2], -2))) in ctx.edges


def load_ranks(run_dir: str, seed: int, split: str) -> dict:
    """{(s, p, o, direction): filtered rank of the gold} from a rank dump."""
    path = Path(run_dir) / f"dump_{split}_s{seed}.tsv"
    out = {}
    for r in csv.DictReader(path.read_text(encoding="utf-8").splitlines(), delimiter="\t"):
        out[(r["s_qid"], r["p_pid"], r["o_qid"], r["direction"])] = float(r["rank_gold"])
    return out


def mrr(ranks: dict, keys: list) -> float:
    return st.fmean(1.0 / ranks[k] for k in keys) if keys else float("nan")


def hits(ranks: dict, keys: list, k: int) -> float:
    return st.fmean(1.0 if ranks[q] <= k else 0.0 for q in keys) if keys else float("nan")


def metric(ranks: dict, keys: list, name: str) -> float:
    return mrr(ranks, keys) if name == "MRR" else hits(ranks, keys, int(name[2:]))


def choose_experts(base_valid: dict, plus_valid: dict, valid_keys: list, ctx: GroupContext) -> dict:
    """Expert per group (True / False) by 3-fold out-of-fold majority vote."""
    rng = random.Random(42)
    fold = {k: rng.randrange(3) for k in valid_keys}
    votes = []
    for f in range(3):
        train_keys = [k for k in valid_keys if fold[k] != f]
        for group, want in ((True, True), (False, False)):
            keys = [k for k in train_keys if query_group(k, ctx) == want]
            use_plus = mrr(plus_valid, keys) >= mrr(base_valid, keys)
            if abs(mrr(plus_valid, keys) - mrr(base_valid, keys)) < 1e-9:
                use_plus = False  # a tie goes to the base model
            votes.append((group, "base_l" if use_plus else "base"))
    final = {}
    for group in (True, False):
        ps = [v[1] for v in votes if v[0] == group]
        final[group] = max(set(ps), key=ps.count)
    return final


def summarize(xs: list) -> dict:
    """Mean, standard error and 95% t interval over seeds."""
    m = st.fmean(xs)
    if len(xs) < 2:
        return {"mean": round(m, 4), "ci95": [None, None]}
    se = st.stdev(xs) / math.sqrt(len(xs))
    t = T975.get(len(xs) - 1, 1.96)
    return {
        "mean": round(m, 4),
        "se": round(se, 4),
        "ci95": [round(m - t * se, 4), round(m + t * se, 4)],
        "seeds": [round(x, 4) for x in xs],
    }


def run(base_dir: str, plus_dir: str, ctx: GroupContext, seeds: list) -> dict:
    """Gate every seed; return per-model metrics (overall and by pair-level mention split)."""
    names = ("base", "base_l", "gate")
    per_seed = {
        n: {f"{g}|{m}": [] for g in ("all", "overlap", "free") for m in METRICS} for n in names
    }
    picks = []
    for seed in seeds:
        base_valid, plus_valid = load_ranks(base_dir, seed, "valid"), load_ranks(
            plus_dir, seed, "valid"
        )
        base_test, plus_test = load_ranks(base_dir, seed, "test"), load_ranks(
            plus_dir, seed, "test"
        )
        valid_keys = sorted(set(base_valid) & set(plus_valid))
        test_keys = sorted(set(base_test) & set(plus_test))
        final = choose_experts(base_valid, plus_valid, valid_keys, ctx)
        picks.append({"with_edge": final[True], "without_edge": final[False]})
        gate = {
            k: (plus_test[k] if final[query_group(k, ctx)] == "base_l" else base_test[k])
            for k in test_keys
        }
        groups = {
            "all": test_keys,
            "overlap": [k for k in test_keys if pair_has_edge(k, ctx)],
            "free": [k for k in test_keys if not pair_has_edge(k, ctx)],
        }
        for n, ranks in zip(names, (base_test, plus_test, gate)):
            for g, keys in groups.items():
                for m in METRICS:
                    per_seed[n][f"{g}|{m}"].append(metric(ranks, keys, m) * 100)
    out = {"picks_per_seed": picks}
    for n in names:
        out[n] = {cell: summarize(v) for cell, v in per_seed[n].items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", required=True, help="rank dumps of MENTOR_base")
    ap.add_argument("--plus_dir", required=True, help="rank dumps of MENTOR_base+L")
    ap.add_argument("--entity2id", required=True)
    ap.add_argument("--edges", required=True, help="mention-edge file of the dataset")
    ap.add_argument("--seeds", default="42,2024,7")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    edges = load_edges(Path(a.edges))
    ctx = GroupContext(load_e2i(Path(a.entity2id)), edges, {e for pair in edges for e in pair})
    res = run(a.base_dir, a.plus_dir, ctx, [int(x) for x in a.seeds.split(",")])
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    g = res["gate"]["all|MRR"]
    print(f"gate MRR {g['mean']:.4f} {g['ci95']} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
