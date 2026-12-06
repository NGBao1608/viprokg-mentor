"""Mention-only baseline (pre-registered). No GPU.

Ranking rule: candidates whose label occurs verbatim in the query-side text come FIRST; within
each block they are ordered by a text score. Reports validation MRR on the three datasets,
split by gold degree bin.

The full text-only score does not exist (only a narrow dump covering one relation, 829 queries,
and missing DB15K), so two variants are reported:
  A `ngau_nhien` - ties inside a block are broken at RANDOM. Closed form, exact, independent of
     any model, works in both directions. This is "mention only" in the literal sense.
  B `h1`        - ties broken by the scores of run H1 (same architecture as the text-only run,
     only the schedule differs; MRR delta vs the base is -0.001...+0.001 on all 3 datasets).
     This is a substitute that needs sign-off. Head direction only (the full score dump stores
     head only).

Filtering: same convention as `_filtered_rank` - other correct answers are dropped; ties give
rank `greater + (equal + 1) // 2`.
"""

from __future__ import annotations

import os
from collections import defaultdict


import json  # noqa: E402


from data_provider.text_tools import TOKENS_DIR, normalize_words
from data_provider.masked_text import MAX_LABEL_WORDS, load_labels  # noqa: E402

DEGREE_BINS = ["<=2", "3-10", ">10"]
PROXY = "H1"  # run used in place of the text score in variant B


def load_label_mentions(dataset: str, tok) -> tuple[dict[int, set[int]], dict[int, list[str]]]:
    """mentions[e] = ids of entities whose label occurs verbatim in text(e)."""
    labels, e2i = load_labels(dataset)
    lookup: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, v in labels.items():
        if v and len(v) <= MAX_LABEL_WORDS:
            lookup[tuple(v)].append(i)
    max_len = max((len(k) for k in lookup), default=1)
    token_ids = json.load(
        open(os.path.join(TOKENS_DIR, f"{dataset}-textual.json"), encoding="utf-8")
    )
    mentions: dict[int, set[int]] = {}
    for k, ids in token_ids.items():
        e = int(k) if dataset == "DB15K" else e2i.get(k)
        if e is None:
            continue
        words = normalize_words(
            tok.decode([x for x in ids if x < tok.vocab_size], skip_special_tokens=True)
        )
        s: set[int] = set()
        for i in range(len(words)):
            for n in range(1, min(max_len, len(words) - i) + 1):
                g = lookup.get(tuple(words[i : i + n]))
                if g:
                    s.update(g)
        mentions[e] = s
    return mentions, labels
