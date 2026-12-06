#!/usr/bin/env python3
"""Answer-name masking of ViProKG descriptions under mention rule v2 (Vietnamese).

Uses the matching of `mention_edges_vi` (shared `label_normalization` with `vi=True`, frozen
Vietnamese zipf table): in the text of entity e, every n-gram that matches a name form of another
entity b != e (guard 4 applied) is replaced by `[ENT]`. Output columns `id, khoa, mo_ta_che` (same
format as the English masking files). `--random_control` masks the same number of tokens at random
non-name positions instead. Prints the sha256 and the share of masked tokens.
"""
from __future__ import annotations
import argparse, csv, hashlib, os, random
from collections import defaultdict
import data_provider.mention_edges_vi as V
from args import MENTION_EDGES_DIR
from data_provider.label_normalization import (
    GUARD4_WINDOW,
    MAX_LABEL_WORDS,
    usable_variants,
    count_form_owners,
    load_zipf_table,
    split_description,
)

ZIPF_PATH = str(MENTION_EDGES_DIR / "rule" / "zipf_one_word_vi.json")
OUT_PATH = "masked_text_viprokg.tsv"
ENT = "[ENT]"


def _rng(dataset_name: str, seed: int, e: int) -> random.Random:
    """Process-independent RNG: seeded by blake2b of the key (str.__hash__ is randomised per process)."""
    h = hashlib.blake2b(f"{dataset_name}|{seed}|{e}".encode(), digest_size=8).hexdigest()
    return random.Random(int(h, 16))


def random_mask(masked: list, words: list, dataset_name: str, seed: int, e: int) -> list:
    """Random-masking control: mask exactly sum(masked) tokens chosen among non-name positions.

    Keeps the number of masked tokens of each description; only the positions are random (seeded).
    """
    k = sum(masked)
    cand = [j for j in range(len(words)) if not masked[j]]  # positions that are not part of a name
    if k == 0 or not cand:
        return [False] * len(words)
    pick = set(_rng(dataset_name, seed, e).sample(cand, min(k, len(cand))))
    return [j in pick for j in range(len(words))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--random_control",
        action="store_true",
        help="control: mask the same number of tokens at random",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="masking seed (= training seed); only with --random_control",
    )
    ap.add_argument("--out_path", default="", help="output path (default masked_text_viprokg.tsv)")
    ap.add_argument(
        "--zipf",
        default="",
        help="Vietnamese zipf table (default data/mention_edges/rule/zipf_one_word_vi.json)",
    )
    a = ap.parse_args()
    global OUT_PATH, ZIPF_PATH
    if a.out_path:
        OUT_PATH = a.out_path
    if a.zipf:
        ZIPF_PATH = a.zipf
    n = load_zipf_table(ZIPF_PATH)
    print(f"[zipf vi] {n} keys", flush=True)
    name = V.load_labels()
    text = V.load_texts()
    e2q = {
        int(r["id"]): r["qid"]
        for r in csv.DictReader(
            open(V.VIPROKG_DATA / "entity_text.tsv", encoding="utf-8"), delimiter="\t"
        )
    }
    form_counts = count_form_owners(name, vi=True, diacritics_only=None)
    lookup: dict = defaultdict(list)
    max_len = 1
    for i, label in name.items():
        reason_log: list = []
        for v, ctx in usable_variants(
            label, vi=True, form_counts=form_counts, diacritics_only=None, reasons=reason_log
        ):
            if len(v) <= MAX_LABEL_WORDS:
                lookup[tuple(v)].append((i, ctx))
                max_len = max(max_len, len(v))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    n_tokens = n_masked = n_ent = 0
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("id\tkhoa\tmo_ta_che\n")
        for e, raw in text.items():
            words = split_description(raw, vi=True)
            masked = [False] * len(words)
            i0 = 0
            while i0 < len(words):
                hit = 0
                for ln in range(min(max_len, len(words) - i0), 0, -1):  # longest n-gram first
                    g = lookup.get(tuple(words[i0 : i0 + ln]))
                    if not g:
                        continue
                    window = set(words[max(0, i0 - GUARD4_WINDOW) : i0 + ln + GUARD4_WINDOW])
                    if any(b != e and (not ctx or (ctx & window)) for b, ctx in g):
                        for j in range(i0, i0 + ln):
                            masked[j] = True
                        hit = ln
                        break
                i0 += hit if hit else 1
            if a.random_control:
                name_mask = masked
                masked = random_mask(name_mask, words, "ViMMKG2", a.seed, e)
                assert not any(
                    masked[j] and name_mask[j] for j in range(len(words))
                ), f"random mask touches a name token in entity {e}"
            # rebuild the text: a contiguous masked span becomes ONE [ENT]
            out, k = [], 0
            while k < len(words):
                if masked[k]:
                    out.append(ENT)
                    while k < len(words) and masked[k]:
                        k += 1
                else:
                    out.append(words[k])
                    k += 1
            n_tokens += len(words)
            n_masked += sum(masked)
            n_ent += 1
            f.write(f"{e}\t{e2q.get(e, '')}\t{' '.join(out)}\n")
    sha = hashlib.sha256(open(OUT_PATH, "rb").read()).hexdigest()[:16]
    print(
        f"wrote {OUT_PATH}\n   {n_ent} entities · sha {sha} · masked tokens = {100*n_masked/max(1,n_tokens):.2f}% "
        f"({n_masked}/{n_tokens})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
