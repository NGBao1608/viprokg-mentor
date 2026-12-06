#!/usr/bin/env python3
"""Dissect the VALIDATION dump of the three external datasets (1 seed). No GPU.

Pre-registered protocol (applied as is):
- Per-query delta-RR = RR_concat - RR_base (seed 42). A single seed only describes the SHAPE of
  the distribution: no "effect / no effect" statement and no CI for delta.
- A relation gets its own row when n >= 30 per direction; the rest is pooled as "khac".
- |A| bins: {1} {2-5} {6-20} {21-100} {101-1000} {>1000}; gold train-degree bins: {<=2, 3-10, >10}.
- `m(e)` = structural role = binary vector over R, `m(e)[r] = 1` if e is the HEAD of r in train.
  "Same type" = cos(m_top1, m_gold) >= 0.5; the zero vector (entity never seen as head) counts as
  "different type".
- Four flags on the wrong cases of the concat model (rank > 1), per direction:
  (a) top-1 has the gold's type AND top-1 is in Dom(r) · (b) top-1 has a different type ·
  (c) top-1 is among the 5 most frequent heads (tails) of r in train ·
  (d) gold train degree <= 2 OR gold has no image. The external datasets have no text, so the
      "no description" half is always true and the criterion reduces to "no image".
- (A) "role": the 2 top relations hold >= 70 % of the total POSITIVE delta-RR in the head
  direction AND the degree <= 2 bin has a larger mean delta-RR than the other two bins.
  (B) "spread": the 2 top relations < 50 %, OR delta does not skew by degree. Between the two =
  undecided. Applied per dataset, no extra criterion.
- `d_vai_tro` = 1 - cos(pi_(r,t), m(gold)); pi_(r,t) = MEAN role of the known heads of (r,t) in
  train. Only a histogram + Spearman(d, delta-RR) + bootstrap CI (1 000 resamples, seed 0); NO
  bins and NO criterion are derived from this histogram.

Output: data/experimental/v3/ext/<dataset>/{delta_quanhe,delta_bin,co_4,mau_doc_tay}.tsv
        baocao/fig/ext_dvaitro.png · baocao/fig/ext_delta_quanhe.png
"""
from __future__ import annotations

import math
import random

from args import EXTERNAL_DIR, RANKS_DIR

EXT_DIR = str(EXTERNAL_DIR)
RESULTS_DIR = str(RANKS_DIR)
DATASETS = ["MKG-W", "MKG-Y", "DB15K"]
BIN = [
    (1, 1, "1"),
    (2, 5, "2-5"),
    (6, 20, "6-20"),
    (21, 100, "21-100"),
    (101, 1000, "101-1000"),
    (1001, 10**9, ">1000"),
]
MIN_N = 30
SAME_TYPE_COS = 0.5
N_BOOT = 1000


def degree_bin(d: int) -> str:
    """Bin of the gold train degree."""
    return "<=2" if d <= 2 else ("3-10" if d <= 10 else ">10")


def load_triples_text(p: str) -> list[tuple[str, str, str]]:
    """Read a split `h\\tr\\tt` of numeric ids."""
    out = []
    with open(p, encoding="utf-8") as f:
        for l in f:
            a = l.strip().split("\t")
            if len(a) == 3:
                out.append(tuple(a))
    return out


def cos(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine of two sparse vectors (dict). Zero vector -> 0.0."""
    if not a or not b:
        return 0.0
    common = sum(a[k] * b[k] for k in a if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return common / (na * nb) if na and nb else 0.0


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rho."""
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).statistic)


def boot(x: list[float], y: list[float], seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of rho: N_BOOT bootstrap resamples of the queries."""
    rng = random.Random(seed)
    m = len(x)
    r = sorted(
        spearman([x[i] for i in idx], [y[i] for i in idx])
        for idx in ([rng.randrange(m) for _ in range(m)] for _ in range(N_BOOT))
    )
    return r[int(0.025 * N_BOOT)], r[int(0.975 * N_BOOT) - 1]
