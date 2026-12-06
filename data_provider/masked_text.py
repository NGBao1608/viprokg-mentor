"""Produce answer-name-masked descriptions, used to build `T_ctx_mask.pt`.

Every verbatim occurrence of the label of ANY entity (including the entity itself) in a
description is replaced by `[ENT]`. Greedy longest-first matching, so a long label is not cut up
by a shorter one.

Uses exactly the normalisation of `label_leak_probe.py`, i.e. the same channel as the leak
measurement. After masking, the leak rate is measured again on the masked text; it must drop to
about 0, otherwise the masking is broken.
"""

from __future__ import annotations

import os


from data_provider.text_tools import EXT_DIR, label_from_key, normalize_words

MAX_LABEL_WORDS = 8  # longest label considered (in words); caps the scan
MASK_TOKEN = "[ENT]"


def load_labels(
    dataset: str, data_dir: str | None = None
) -> tuple[dict[int, list[str]], dict[str, int]]:
    # data_dir: read entity2id / ent_links from a real directory (e.g. on Kaggle) instead of the
    # fixed EXT_DIR/<dataset> path. The default None keeps the original behaviour for local callers.
    d = data_dir if data_dir else os.path.join(EXT_DIR, dataset)
    e2i = {
        r.split("\t")[0]: int(r.split("\t")[1])
        for r in open(os.path.join(d, "entity2id.tsv"), encoding="utf-8").read().splitlines()[1:]
    }
    links = {}
    if dataset == "MKG-W":
        for r in open(os.path.join(d, "ent_links"), encoding="utf-8").read().splitlines():
            db, qid = r.split("\t")
            links[qid] = db
    return {i: normalize_words(label_from_key(dataset, k, links)) for k, i in e2i.items()}, e2i


def mask_spans(
    words: list[str], vocab: set[tuple[str, ...]], max_len: int
) -> tuple[list[str], int]:
    """Scan left to right, trying the longest n-gram first at each position; replace by MASK_TOKEN."""
    out, i, n_masked = [], 0, 0
    L = len(words)
    while i < L:
        match = 0
        for n in range(min(max_len, L - i), 0, -1):
            if tuple(words[i : i + n]) in vocab:
                match = n
                break
        if match:
            out.append(MASK_TOKEN)
            i += match
            n_masked += 1
        else:
            out.append(words[i])
            i += 1
    return out, n_masked
