"""Paired across-seed CI of a per-key MRR / Hits@k difference between two runs on ViProKG.

Reads saved per-key test ranks (`ranks_test.tsv`, both directions are keys, so n = 2 x 2,637
= 5,274), takes the mean difference per seed, and reports the mean over 3 seeds with a 95% t
interval (df = 2). A cell is marked when the lower bound is above zero. Relational / attribute
groups come from `hits_table.query_groups_v2`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
from pathlib import Path

from args import RANKS_DIR
from utils.report_results.groups import query_groups_v2
from scipy import stats  # noqa: E402

SEED = ("42", "7", "2024")
GROUPS = ("all", "ordinary", "slice")
METRICS = ("MRR", "H@1", "H@3", "H@10")
OURS = "mentor_base_l_s{}"  # MENTOR_base+L (lambda 8) rank files
BASELINES = {  # --baseline -> (arm label, rank directory pattern in results/ranks)
    "mygo_seg": ("MyGO+seg", "mygo_seg_s{}"),
    "momok": ("MoMoK", "momok_s{}"),
    "dsom": ("DSoM re-impl.", "dsom_s{}"),
    "tsam": ("TSAM", "tsam_s{}"),
}


def read_ranks(p: str) -> dict:
    """{(s, p, o, direction): rank}; the two directions are two keys."""
    out: dict = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            k = (r["s_qid"], r["p_pid"], r["o_qid"])
            out[k + ("head",)] = float(r["head_rank"])
            out[k + ("tail",)] = float(r["tail_rank"])
    assert out, f"{p} is empty"
    return out


def key_score(h: float, d: str) -> float:
    """Per-key value of a metric: MRR = 1/rank, H@k = 1 if rank <= k."""
    if d == "MRR":
        return 1.0 / h
    return 1.0 if h <= int(d[2:]) else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, choices=sorted(BASELINES))
    ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    label, pattern = BASELINES[a.baseline]
    PAIR = {"MENTOR_base+L (lambda 8)": OURS, label: pattern}
    groups = query_groups_v2()
    print(f"[source] {RANKS_DIR}")

    ranks: dict = {}
    for arm, pattern in PAIR.items():
        for s in SEED:
            p = os.path.join(RANKS_DIR, pattern.format(s), "ranks_test.tsv")
            if not os.path.exists(p):
                raise SystemExit(f"missing {p}: fewer than 3 seeds")
            ranks[(arm, s)] = read_ranks(p)
    # both arms must have the same key set in every seed, otherwise pairing is meaningless
    _a0 = list(PAIR)[0]
    k0 = set(ranks[(_a0, "42")])
    for (arm, s), v in ranks.items():
        if set(v) != k0:
            raise SystemExit(
                f"{arm}/s{s}: key set differs from {_a0}/s42 " f"({len(set(v) ^ k0)} keys)"
            )
    print(f"6/6 runs share the key set: {len(k0)} keys (= 2 x {len(k0) // 2} triples)")

    group_filter = {
        "all": lambda k: True,
        "ordinary": lambda k: k[:3] in groups["ordinary"],
        "slice": lambda k: k[:3] in groups["slice"],
    }
    n_group = {n: sum(1 for k in k0 if group_filter[n](k)) for n in GROUPS}
    print("n per group:", n_group)
    if n_group["ordinary"] + n_group["slice"] != n_group["all"]:
        raise SystemExit(
            f"attribute + relational = {n_group['ordinary'] + n_group['slice']} != all "
            f"{n_group['all']}"
        )

    table: dict = {}
    _label = f"Δ({list(PAIR)[0]}−{list(PAIR)[1]})"
    print(
        f"\n{'group':8} {'metric':5} {_label:>30} {'mean':>9} " f"{'95% CI (t, df=2)':>24} marked"
    )
    for n in GROUPS:
        ks = [k for k in k0 if group_filter[n](k)]
        for d in METRICS:
            v = []
            for s in SEED:
                _x, _y = list(PAIR)
                ours, other = ranks[(_x, s)], ranks[(_y, s)]
                v.append(st.fmean(key_score(ours[k], d) - key_score(other[k], d) for k in ks))
            m = st.fmean(v)
            h = float(stats.t.ppf(0.975, len(v) - 1)) * st.stdev(v) / len(v) ** 0.5
            bold = (m - h) > 0.0
            table[f"{n}|{d}"] = {
                "seeds": v,
                "mean": m,
                "ci95": [m - h, m + h],
                "n": len(ks),
                "bold": bold,
            }
            print(
                f"{n:8} {d:5} {'  '.join(f'{x:+.5f}' for x in v):>30} {m:>+9.5f}  "
                f"[{m - h:>+8.5f}; {m + h:>+8.5f}]  {'yes' if bold else '-'}"
            )

    Path(a.out_json).write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"\n-> wrote {a.out_json}  ({sum(1 for x in table.values() if x['bold'])}/12 cells marked)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
