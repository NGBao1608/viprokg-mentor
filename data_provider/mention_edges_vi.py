#!/usr/bin/env python3
"""Mention edges under rule v2 for ViProKG (Vietnamese text). CPU only.

Differs from `mention_edges.py` (English benchmarks) in three places; every matching rule is the
shared one in `label_normalization`:
  (1) labels come from `entity_labels.tsv` (qid -> Vietnamese label) joined through `entity2id.tsv`;
      attribute-value nodes `VAL::<pid>::<value>` use the value part of the key;
  (2) text comes from `texts_by_id.tsv` (raw Vietnamese text), no tokenizer;
  (3) `vi=True` and the frozen Vietnamese zipf table; a one-word label is dropped if its zipf score
      reaches the threshold.

Output row `(a, b)`: the description of entity `a` contains a name form of entity `b`.
Attribute-value nodes have no text, so they only appear as `b`. Self-loops are excluded.
`--build_zipf <out.json>` builds the frozen zipf table instead (needs `wordfreq`).
"""
from __future__ import annotations
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import data_provider.label_normalization as _LN  # noqa: E402
from data_provider.label_normalization import (
    GUARD4_WINDOW,
    MAX_LABEL_WORDS,
    usable_variants,
    forms_v1,
    count_form_owners,
    load_zipf_table,
    split_description,
)

from args import DATA_DIR, MENTION_EDGES_DIR

VIPROKG_DATA = DATA_DIR / "ViProKG"
EDGE_DIR = MENTION_EDGES_DIR
RULE_DIR = MENTION_EDGES_DIR / "rule"
V1_EDGES_PATH = RULE_DIR / "v1" / "ViProKG.tsv"  # rule v1 edges
WIKIDATA = "http://www.wikidata.org/entity/"


def load_labels() -> "dict[int, str]":
    """Entity id -> readable label: the Vietnamese label, or the original label of an attribute value."""
    label_by_id = {
        int(r["id"]): r["label"]
        for r in csv.DictReader(
            open(VIPROKG_DATA / "entity_text.tsv", encoding="utf-8"), delimiter="\t"
        )
    }
    value_label = {
        r["value_id"]: r["label_vi"]
        for r in csv.DictReader(
            open(VIPROKG_DATA / "attribute_values.tsv", encoding="utf-8"), delimiter="\t"
        )
    }
    out: dict[int, str] = {}
    for line in open(VIPROKG_DATA / "entity2id.txt", encoding="utf-8").read().splitlines():
        uri, i = line.rsplit(" ", 1)
        i = int(i)
        if uri in value_label:
            out[i] = value_label[uri]
        else:
            out[i] = label_by_id[i] if i in label_by_id else uri[len(WIKIDATA) :]
    return out


def load_texts() -> "dict[int, str]":
    return {
        int(r["id"]): r["text"]
        for r in csv.DictReader(
            open(VIPROKG_DATA / "entity_text.tsv", encoding="utf-8"), delimiter="\t"
        )
    }


def build_zipf(out_json: str) -> int:
    """Freeze the Vietnamese zipf table over every one-word name form of the labels."""
    from wordfreq import zipf_frequency
    import wordfreq, datetime

    name = load_labels()
    forms: set[str] = set()
    for label in name.values():
        for v in [forms_v1(label, vi=True)] + [x for x, _c in _LN.forms_v2(label, vi=True)]:
            if len(v) == 1:
                forms.add(v[0])
    zipf_by_key: "defaultdict[str, set]" = defaultdict(set)
    for d in sorted(forms):
        zipf_by_key[d.lower()].add(
            round(zipf_frequency(d, "vi"), 4)
        )  # key = lower case, diacritics kept
    table = {k: max(v) for k, v in zipf_by_key.items()}
    o = {
        "meta": {
            "built": datetime.date.today().isoformat(),
            "wordfreq": getattr(wordfreq, "__version__", "?"),
            "python": sys.version.split()[0],
            "language": "vi",
            "datasets": ["ViProKG"],
            "n_raw_forms": len(forms),
            "formula": "zipf(x) on 'vi'; key = lower",
        },
        "zipf": table,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(
        json.dumps(o, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8"
    )
    print(f"zipf table: {len(table)} keys ({len(forms)} raw forms) -> {out_json}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build_zipf", default="", help="build the Vietnamese zipf table and exit")
    ap.add_argument("--zipf_table", default=str(RULE_DIR / "zipf_one_word_vi.json"))
    ap.add_argument("--out", default=str(EDGE_DIR / "ViProKG.tsv"))
    ap.add_argument(
        "--min_kept", type=float, default=0.90, help="minimum share of v1 edges kept (check)"
    )
    a = ap.parse_args()
    if a.build_zipf:
        return build_zipf(a.build_zipf)

    n = load_zipf_table(a.zipf_table)
    print(
        f"[zipf vi] {n} keys (language={_LN._ZIPF_TABLE_META.get('language')}, "
        f"built {_LN._ZIPF_TABLE_META.get('built')})",
        flush=True,
    )
    assert _LN._ZIPF_TABLE_META.get("language") == "vi", "the zipf table is not the Vietnamese one"

    name = load_labels()
    text = load_texts()
    print(
        f"ViProKG: {len(name)} entities ({sum(1 for v in name.values())}) · with text {len(text)}",
        flush=True,
    )

    # rule v2, shared with the English benchmarks through label_normalization
    form_counts = count_form_owners(name, vi=True, diacritics_only=None)
    lookup: "dict[tuple, list[tuple[int, set]]]" = defaultdict(list)
    max_len = 1
    n_v2_kept = n_v2_dropped = 0
    for i, label in name.items():
        reason_log: list = []
        for v, ctx in usable_variants(
            label, vi=True, form_counts=form_counts, diacritics_only=None, reasons=reason_log
        ):
            if len(v) <= MAX_LABEL_WORDS:
                lookup[tuple(v)].append((i, ctx))
                max_len = max(max_len, len(v))
        n_v2_kept += sum(1 for _v, r in reason_log if r.startswith("KEEP"))
        n_v2_dropped += sum(1 for _v, r in reason_log if r.startswith("DROP"))
    print(
        f"  v2 variants: kept {n_v2_kept} · dropped {n_v2_dropped} "
        f"({n_v2_dropped / max(1, n_v2_kept + n_v2_dropped):.1%} by the ambiguity / zipf guards)",
        flush=True,
    )

    edges: set[tuple[int, int]] = set()
    for e, raw in text.items():  # only entities with text can be the source
        words = split_description(raw, vi=True)
        for i0 in range(len(words)):
            for ln in range(1, min(max_len, len(words) - i0) + 1):
                g = lookup.get(tuple(words[i0 : i0 + ln]))
                if not g:
                    continue
                window = set(words[max(0, i0 - GUARD4_WINDOW) : i0 + ln + GUARD4_WINDOW])
                for b, ctx in g:
                    if ctx and not (ctx & window):
                        continue
                    if b != e:
                        edges.add((e, b))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("describing\tmentioned\n")
        for x, y in sorted(edges):
            f.write(f"{x}\t{y}\n")
    print(f"  wrote {a.out} - {len(edges)} v2 edges", flush=True)

    # compare with rule v1: share of v1 edges kept
    if V1_EDGES_PATH.is_file():
        edges_v1 = {
            tuple(int(x) for x in l.split("\t"))
            for l in V1_EDGES_PATH.read_text(encoding="utf-8").splitlines()[1:]
            if l
        }
        kept = edges_v1 & edges
        kept_share = len(kept) / max(1, len(edges_v1))
        print(f"\n### rule v1 vs rule v2")
        print(
            f"  v1 {len(edges_v1)} · v2 {len(edges)} · common {len(kept)} · "
            f"v1 only {len(edges_v1 - edges)} · v2 only {len(edges - edges_v1)}"
        )
        print(f"  share of v1 edges kept in v2 = {kept_share:.1%} (threshold >= {a.min_kept:.0%})")
        e_v1 = {x for x, _ in edges_v1} | {y for _, y in edges_v1}
        e_v2 = {x for x, _ in edges} | {y for _, y in edges}
        entity_kept_share = len(e_v1 & e_v2) / max(1, len(e_v1))
        print(
            f"  entities with an edge: v1 {len(e_v1)} · v2 {len(e_v2)} · share of v1 entities kept = {entity_kept_share:.1%}"
        )
        if kept_share < a.min_kept:
            print(
                f"  BELOW the {a.min_kept:.0%} threshold: rule v2 is stricter than v1; "
                f"inspect the lost edges.",
                flush=True,
            )
        else:
            print(f"  >= {a.min_kept:.0%} of v1 edges kept", flush=True)
    else:
        print(f"v1 edge file not found ({V1_EDGES_PATH}); comparison skipped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
