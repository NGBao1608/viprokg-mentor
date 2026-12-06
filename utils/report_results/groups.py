"""Query groups of ViProKG test triples: attribute ("slice") vs relational ("ordinary").

A test triple is an attribute triple when its relation is one of the attribute relations listed in
`data/ViProKG/attribute_values.tsv`. Keys are returned in the format of the saved rank files
(QID / PID / attribute-value key), using the id maps of the MENTOR input files.
"""

from __future__ import annotations

import csv

from args import DATA_DIR, VIPROKG_INPUTS


def read_id_map(name: str) -> dict:
    """numeric id (as text) -> key used in the rank files."""
    m = {}
    with open(VIPROKG_INPUTS / name, encoding="utf-8") as f:
        next(f)
        for line in f:
            if line.strip():
                v = line.rstrip("\n").split("\t")
                m[v[1]] = v[0]
    return m


def attribute_relation_ids() -> set:
    """Numeric ids (as text) of the attribute relations."""
    uris = {
        r["relation"]
        for r in csv.DictReader(
            open(DATA_DIR / "ViProKG" / "attribute_values.tsv", encoding="utf-8"), delimiter="\t"
        )
    }
    ids = set()
    for line in open(DATA_DIR / "ViProKG" / "relation2id.txt", encoding="utf-8"):
        uri, i = line.rstrip("\n").rsplit(" ", 1)
        if uri in uris:
            ids.add(i)
    return ids


def query_groups_v2() -> dict:
    """{"slice": set of (qid, pid, qid) keys, "ordinary": set of keys} over the test split."""
    e, r = read_id_map("entity2id.tsv"), read_id_map("relation2id.tsv")
    attr = attribute_relation_ids()
    out = {"slice": set(), "ordinary": set()}
    for line in open(DATA_DIR / "ViProKG" / "test.txt", encoding="utf-8"):
        if not line.strip():
            continue
        h, rr, t = line.rstrip("\n").split("\t")[:3]
        out["slice" if rr in attr else "ordinary"].add((e[h], r[rr], e[t]))
    return out
