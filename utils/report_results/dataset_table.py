"""Build Table 1 (dataset statistics, label tab:dataset) from the released data files.

Every ViProKG number is measured here from `data/` and asserted against the frozen value; the profile row of the three
standard benchmarks is recomputed on their released split files (pass `--bench_root`, a folder holding
DB15K/, MKG-W/, MKG-Y/ with train.txt, valid.txt, test.txt and entities.txt / relations.txt).
Entity / relation / triple counts of the three standard benchmarks are the figures of the original papers
(DB15K: Liu et al. 2019; MKG-W / MKG-Y: Xu et al. 2022) and are checked against the released files.

High-cardinality many-to-one query profile: for every test triple (h, r, t), C_head = set of heads h' with (h', r, t) in
train + valid + test; reported = share of test triples with |C_head| >= 10, and the median |C_head|.
Writes build/tables/table_dataset.tex. Exit code 0 = every assert passed.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

from args import DATA_DIR, MENTION_EDGES_DIR, TABLES_OUT

V2 = DATA_DIR / "ViProKG"
EDGES = MENTION_EDGES_DIR / "ViProKG.tsv"
OUT = TABLES_OUT / "table_dataset.tex"
# original-paper figures (entities, relations, triples)
PAPER = {"DB15K": (12842, 279, 99028), "MKG-W": (15000, 169, 42746), "MKG-Y": (15000, 28, 26638)}
THRESHOLD = 10


def triples(path: Path) -> list[tuple[str, str, str]]:
    """Read a whitespace-separated (h, r, t) split file."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        a = line.split()
        if len(a) >= 3:
            out.append((a[0], a[1], a[2]))
    return out


def profile(folder: Path) -> tuple[float, float]:
    """Share of test triples with |C_head| >= THRESHOLD and median |C_head| (heads over train+valid+test)."""
    tr, va, te = (triples(folder / f"{s}.txt") for s in ("train", "valid", "test"))
    heads = defaultdict(set)
    for h, r, t in tr + va + te:
        heads[(r, t)].add(h)
    sizes = [len(heads[(r, t)]) for _, r, t in te]
    return sum(s >= THRESHOLD for s in sizes) / len(sizes), statistics.median(sizes)


def rows(path: Path) -> list[list[str]]:
    """TSV rows without header."""
    return [l.split("\t") for l in path.read_text(encoding="utf-8").splitlines()[1:] if l]


def viprokg() -> dict:
    """Measure the ViProKG numbers of Table 1 on the released files."""
    ent = [
        line.rsplit(" ", 1)[0]
        for line in (V2 / "entity2id.txt").read_text(encoding="utf-8").splitlines()
        if line
    ]
    n_value = sum(u.startswith("viprokg:value/") for u in ent)
    n_entity = len(ent) - n_value
    n_rel = len(
        [line for line in (V2 / "relation2id.txt").read_text(encoding="utf-8").splitlines() if line]
    )
    split = {s: len(triples(V2 / f"{s}.txt")) for s in ("train", "valid", "test")}
    images = list(csv.DictReader(open(V2 / "images.tsv", encoding="utf-8"), delimiter="\t"))
    with_img = len({r["qid"] for r in images})
    kept = [urlparse(r["source_page"]).netloc.lower() for r in images]
    removed: dict = {}
    for r in csv.DictReader(open(V2 / "images_excluded.tsv", encoding="utf-8"), delimiter="\t"):
        removed[r["reason"]] = removed.get(r["reason"], 0) + 1
    commons = sum(h.endswith("commons.wikimedia.org") for h in kept)
    flickr = sum("flickr.com" in h for h in kept)
    n_attr = sum(
        r["split"] == "test" and r["kind"] == "attribute"
        for r in csv.DictReader(open(V2 / "triples.tsv", encoding="utf-8"), delimiter="\t")
    )
    n_edges = len(EDGES.read_text(encoding="utf-8").splitlines()) - 1  # header line excluded
    share, med = profile(V2)
    return dict(
        entity=n_entity,
        value=n_value,
        rel=n_rel,
        split=split,
        total=sum(split.values()),
        with_img=with_img,
        kept=len(kept),
        commons=commons,
        flickr=flickr,
        other=len(kept) - commons - flickr,
        removed=removed,
        attr=n_attr,
        edges=n_edges,
        share=share,
        median=med,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bench_root", required=True, help="folder with DB15K/, MKG-W/, MKG-Y/ split files"
    )
    a = ap.parse_args()
    v = viprokg()
    # values printed in the paper; any drift stops the build
    assert v["entity"] == 8207 and v["value"] == 48 and v["rel"] == 81, v
    assert v["split"] == {"train": 29355, "valid": 3610, "test": 2637} and v["total"] == 35602, v
    assert v["with_img"] == 7790 == v["kept"], v
    assert (
        round(100 * v["commons"] / v["kept"], 2) == 94.80 and v["flickr"] == 401 and v["other"] == 4
    ), v
    assert sum(v["removed"].values()) == 239, v["removed"]
    assert round(100 * v["attr"] / v["split"]["test"], 2) == 37.43 and v["edges"] == 44770, v
    assert round(100 * v["share"], 1) == 89.5 and v["median"] == 96, v
    bench = {}
    for b, (ne, nr, nt) in PAPER.items():
        d = Path(a.bench_root) / b
        n_ent = len(
            [l for l in (d / "entities.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        )
        n_rel = len(
            [l for l in (d / "relations.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        )
        n_tri = sum(len(triples(d / f"{s}.txt")) for s in ("train", "valid", "test"))
        assert (n_ent, n_rel, n_tri) == (ne, nr, nt), (b, n_ent, n_rel, n_tri)
        bench[b] = profile(d)
    pct = lambda x: f"{100 * x:.1f}\\%"
    cov = 100 * v["with_img"] / v["entity"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Dataset statistics. ViProKG counts are measured on the released files; counts for DB15K~\cite{db15k} and "
        r"MKG-W / MKG-Y~\cite{mmrns} are from the original papers. Last row: share of test triples with $|C_{\text{head}}| \geq 10$ "
        r"and median $|C_{\text{head}}|$, computed by us with the same code on every dataset.}",
        r"\label{tab:dataset}",
        r"\begin{tabular}{l r r r r}",
        r"\toprule",
        r" & \textbf{ViProKG} & DB15K & MKG-W & MKG-Y \\",
        r"\midrule",
        f"Entities & {v['entity']:,}$^{{\\dagger}}$ & {PAPER['DB15K'][0]:,} & {PAPER['MKG-W'][0]:,} & {PAPER['MKG-Y'][0]:,} \\\\",
        f"Relations & {v['rel']} & {PAPER['DB15K'][1]} & {PAPER['MKG-W'][1]} & {PAPER['MKG-Y'][1]} \\\\",
        f"Triples & {v['total']:,} & {PAPER['DB15K'][2]:,} & {PAPER['MKG-W'][2]:,} & {PAPER['MKG-Y'][2]:,} \\\\",
        f"\\quad train / valid / test & {v['split']['train']:,}/{v['split']['valid']:,}/{v['split']['test']:,} & -- & -- & -- \\\\",
        r"Text language & Vietnamese & English & English & English \\",
        r"Image source & Commons, Flickr, other$^{\ddagger}$ & web & web & web \\",
        f"Entities with an image & {v['with_img']:,} ({cov:.1f}\\%) & -- & -- & -- \\\\",
        r"Per-image license log & yes & no & no & no \\",
        f"High-card.\ profile ($\\geq$10 / median) & {pct(v['share'])} / {v['median']:g} & "
        + " & ".join(
            f"{pct(s)} / {m:g}" for s, m in (bench[b] for b in ("DB15K", "MKG-W", "MKG-Y"))
        )
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\linewidth}\footnotesize\raggedright",
        f"$^{{\\dagger}}$Plus {v['value']} value nodes of the attribute slice ({v['entity'] + v['value']:,} nodes in the ranking space). $^{{\\ddagger}}$Europeana, the Metropolitan Museum and iNaturalist ({v['other']} images).",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ]
    text = re.sub(
        r"(?<=\d),(?=\d{3})", "{,}", "\n".join(lines)
    )  # LaTeX thousands separator, only between digits
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(
        "ViProKG:",
        {
            k: v[k]
            for k in (
                "entity",
                "value",
                "rel",
                "total",
                "with_img",
                "commons",
                "flickr",
                "other",
                "attr",
                "edges",
            )
        },
        "removed",
        v["removed"],
        f"commons {100 * v['commons'] / v['kept']:.2f}%",
        f"coverage {cov:.2f}%",
        f"profile {100 * v['share']:.2f}% / {v['median']}",
    )
    for b, (s, m) in bench.items():
        print(f"{b}: profile {100 * s:.2f}% / {m}")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
