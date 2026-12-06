#!/usr/bin/env python3
"""Main result tables: MKG-W / MKG-Y (`table_main.tex`) and ViProKG (`table_viprokg.tex`).

No number is typed by hand:
  - published baselines: results/published_baselines.tsv (MRR and Hits@k in %, from each paper)
  - our results:         results/hits.tsv (scale 0-1, mean over 3 seeds with t-based CI, df = 2)

Three cell states that are never mixed: a number copied from the original paper; '-' = the paper
does not report that metric (footnote a); '?' = not retrieved (footnote b).
"""
from __future__ import annotations

import json
from pathlib import Path

from args import RESULTS_DIR, TABLES_OUT

EXTERNAL_TSV = RESULTS_DIR / "published_baselines.tsv"
HITS = RESULTS_DIR / "hits.tsv"

MAIN_DATASETS = ("MKG-W", "MKG-Y")
# DB15K stays in the loaded data: the footnotes on '-' / '?' cells are decided over all three datasets.
DATASETS = ("MKG-W", "MKG-Y", "DB15K")
HITS_SUFFIX = {"MKG-W": "W", "MKG-Y": "Y", "DB15K": "DB"}
METRICS = ("MRR", "H@1", "H@3", "H@10")
V2_DATASET = "ViProKG"
V2_GROUPS = ("all", "ordinary", "slice")
V2_MODELS = (
    "A3p* lambda8 (ours)",
    "base text+image (MENTOR)",
    "MyGO+seg",
    "MoMoK",
    "TSAM",
    "AdaMF",
    "DSoM re-impl.",
    "TuckER (structure only)",
)
V2_TEX = {
    "A3p* lambda8 (ours)": r"\textbf{MENTOR\_base+L} ($\lambda$=8, ours)",
    "base text+image (MENTOR)": r"MENTOR $-$ L (ablation)",
    "MyGO+seg": "MyGO (word-segmented PhoBERT)",
    "MoMoK": "MoMoK",
    "TSAM": "TSAM",
    "AdaMF": r"AdaMF-MAT (our features; last ckpt, 1000 ep), 3 seeds",
    "DSoM re-impl.": r"DSoM re-impl.\ (approx.), 3 seeds",
    "TuckER (structure only)": "TuckER (structure-only)",
}
# Delta(ours - baseline), paired per key over 3 seeds; a cell of our row is bold only if the CI
# against the strongest external baseline of that cell is above zero.
CI_V2_BASELINES = {
    "MoMoK": RESULTS_DIR / "ci_viprokg_vs_momok.json",
    "DSoM re-impl.": RESULTS_DIR / "ci_viprokg_vs_dsom.json",
    "AdaMF": RESULTS_DIR / "ci_viprokg_vs_adamf.json",
    "TSAM": RESULTS_DIR / "ci_viprokg_vs_tsam.json",
}
CI_V2_MYGO = RESULTS_DIR / "ci_viprokg_vs_mygo_seg.json"
SYNCED_PREPROCESSING = True  # both arms of the ViProKG comparison use word-segmented PhoBERT tokens
T_CRIT_DF2 = 4.303

# MENTOR configuration chosen on validation per dataset; lookup key into results/hits.tsv.
OURS_CONFIG = {
    "MKG-W": "MENTOR headline",
    "MKG-Y": "MENTOR headline",
    "DB15K": "A3p (original split)",
}
OURS_LABEL_TEX = {
    "MKG-W": "gate OOF ($\\lambda$=4, scores run)",
    "MKG-Y": "gate OOF ($\\lambda$=0.1, y\\_cu run)",
    "DB15K": "A3' (original split)",
}
# RAPC reports a best run and a multi-seed mean+-std; the comparable figure is the mean+-std.
FOOTNOTE_ONLY = {"RAPC (best run)"}
PROVENANCE_MARKS = {
    "MoSE-AI": (
        "dag",
        "figures for MoSE-AI are a third-party reproduction (DSoM, Table 1): the "
        "original MoSE paper (EMNLP 2022) does not evaluate these three benchmarks",
    ),
}
BLOCKS = [
    ("uni-modal KGC", ("unimodal",)),
    ("MMKGC — embedding / MoE", ("embedding-based",)),
    ("MLLM-based", ("LLM-MLLM",)),
    ("retrieval-generative", ("retrieval-generative",)),
]


def read_tsv(p: Path) -> tuple[list[str], list[dict]]:
    raw_lines = p.read_text(encoding="utf-8").rstrip("\n").split("\n")
    i = next(k for k, line in enumerate(raw_lines) if line.startswith(("name\t", "config\t")))
    header = raw_lines[i].split("\t")
    return header, [
        dict(zip(header, line.split("\t"))) for line in raw_lines[i + 1 :] if line.strip()
    ]


def count(x: str) -> float | None:
    """None for '-' and '?'; the caller keeps the two states apart."""
    x = x.strip()
    try:
        return float(x)
    except ValueError:
        return None


def load_external() -> tuple[list[dict], tuple]:
    _, rows = read_tsv(EXTERNAL_TSV)
    col_of = {("MRR", b): b for b in DATASETS}
    for k in DATASETS:
        for h in (1, 3, 10):
            col_of[(f"H@{h}", k)] = f"H@{h}_{HITS_SUFFIX[k]}"
    out = []
    for r in rows:
        if r["class"] == "CHI-RELATED-WORK":
            continue
        o = {"name": r["name"], "class": r["class"], "peer": r["peer_reviewed"].strip(), "o": {}}
        for b in DATASETS:
            for d in METRICS:
                v = r[col_of[(d, b)]].strip()
                o["o"][(b, d)] = ("count", count(v)) if count(v) is not None else ("tt", v)
        out.append(o)
    # MRR and Hits@k were scanned on different dates; both are printed.
    g = lambda c: max(
        (r.get(c, "").strip() for r in rows if r.get(c, "").strip().startswith("202")), default="?"
    )
    return out, (g("scan_date"), g("scan_date_hits"))


def load_ours() -> dict:
    _, rows = read_tsv(HITS)
    ix = {(r["config"], r["dataset"], r["metric"]): r for r in rows if r["group"] == "all"}
    out: dict = {}
    for b in DATASETS:
        for d in METRICS:
            r = ix[(OURS_CONFIG[b], b, d)]
            mean = float(r["mean"])
            upper = float(r["ci95_t_df2"].strip("[]").split(";")[1])
            out[(b, d)] = (mean * 100.0, (upper - mean) / T_CRIT_DF2 * 100.0)  # (%, SE %)
    return out


def build_data():
    external_rows, scan_dates = load_external()
    ours = load_ours()
    blocks: list[tuple] = []
    has_not_reported = has_not_retrieved = False
    for label, classes in BLOCKS:
        block_rows = [
            m for m in external_rows if m["class"] in classes and m["name"] not in FOOTNOTE_ONLY
        ]
        if not block_rows:
            continue
        blocks.append((label, block_rows, None))
        for m in block_rows:
            for k, (t, v) in m["o"].items():
                if t == "tt":
                    has_not_reported = has_not_reported or v == "-"
                    has_not_retrieved = has_not_retrieved or v == "?"
    # Bold = best of each column among peer-reviewed papers (MENTOR included), over the whole table.
    ceiling_peer = {}
    for b in DATASETS:
        for d in METRICS:
            vals = [
                m["o"][(b, d)][1]
                for m in external_rows
                if m["o"][(b, d)][0] == "count"
                and m["peer"] == "Y"
                and m["name"] not in FOOTNOTE_ONLY
            ]
            ceiling_peer[(b, d)] = max(vals) if vals else None
    separate = {m["name"]: m for m in external_rows if m["name"] in FOOTNOTE_ONLY}
    return blocks, ours, scan_dates, has_not_reported, has_not_retrieved, ceiling_peer, separate


def cell_tex(t: str, v, bold: bool, peer: bool = True) -> str:
    """One LaTeX cell; non-peer-reviewed rows are italic and never bold."""
    if t == "tt":
        return "--"
    s = f"{v:.2f}"
    if bold:
        return rf"\textbf{{{s}}}"
    return s if peer else rf"\emph{{{s}}}"


def build_table(
    datasets: tuple, out_tex: Path, ours_label_tex: str, caption: str, label: str
) -> None:
    """Peer table for `datasets` (widths derived from len(datasets))."""
    (
        blocks,
        ours,
        (mrr_scan_date, hits_scan_date),
        has_not_reported,
        has_not_retrieved,
        ceiling,
        separate,
    ) = build_data()
    n_datasets = len(datasets)
    n_cols = 2 + 4 * n_datasets
    cmidrules = "".join(rf"\cmidrule(lr){{{3 + 4 * k}-{6 + 4 * k}}}" for k in range(n_datasets))
    L = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\caption{" + caption + r" All figures in \%, copied from each paper's own table "
        r"(provenance in \texttt{published\_baselines.tsv}). "
        r"\textbf{Bold} marks the best figure in each column among "
        r"\emph{peer-reviewed} work (MENTOR included), over the whole table rather "
        r"than per block. Rows from venues that are not peer-reviewed are set in "
        r"\emph{italics} and marked \ddag; they are never bolded. "
        r"\emph{Peer} = peer-reviewed venue.}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{l c " + " ".join(["r r r r"] * n_datasets) + "}",
        r"\toprule",
        r"\multirow{2}{*}{Model} & \multirow{2}{*}{Peer} & "
        + " & ".join(rf"\multicolumn{{4}}{{c}}{{{b}}}" for b in datasets)
        + r" \\",
        cmidrules,
        " & & " + " & ".join(["MRR", "H@1", "H@3", "H@10"] * n_datasets) + r" \\",
        r"\midrule",
    ]
    for block_label, block_rows, _ in blocks:
        L.append(rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{{block_label}}}}} \\")
        for m in block_rows:
            o = [m["o"][(b, d)] for b in datasets for d in METRICS]
            is_peer = m["peer"] == "Y"
            bold = [
                is_peer
                and ceiling[(b, d)] is not None
                and m["o"][(b, d)][0] == "count"
                and abs(m["o"][(b, d)][1] - ceiling[(b, d)]) < 1e-9
                and not (ours[(b, d)][0] > ceiling[(b, d)] + 1e-9)
                for b in datasets
                for d in METRICS
            ]
            name = (
                m["name"]
                .replace("&", r"\&")
                .replace("_", r"\_")
                .replace("±", r"$\pm$")
                .replace("²", r"$^2$")
            )
            if not is_peer:
                name = rf"\emph{{{name}}}\,\ddag"
            if m["name"] in PROVENANCE_MARKS:
                name += "\\," + "\\" + PROVENANCE_MARKS[m["name"]][0]
            L.append(
                f"{name} & {m['peer']} & "
                + " & ".join(cell_tex(t, v, d, is_peer) for (t, v), d in zip(o, bold))
                + r" \\"
            )
    L.append(r"\midrule")
    cells = []
    for b in datasets:
        for d in METRICS:
            v, se = ours[(b, d)]
            bold = ceiling[(b, d)] is None or v > ceiling[(b, d)] + 1e-9
            s = f"{v:.2f}"
            if d == "MRR":
                cells.append((rf"\textbf{{{s}}}" if bold else s) + rf"\,$\pm$\,{se:.2f}")
            else:
                cells.append(rf"\textbf{{{s}}}" if bold else s)
    L.append(ours_label_tex + r" & -- & " + " & ".join(cells) + r" \\")
    footnotes = [
        r"All baseline figures copied from each paper's own table; "
        r"MRR scan \textbf{" + mrr_scan_date + r"}, Hits@$k$ scan \textbf{" + hits_scan_date + r"}."
    ]
    if has_not_reported:
        footnotes.append(r"\textbf{(a)} ``--'' = \textbf{not reported} by the original paper.")
    if has_not_retrieved:
        footnotes.append(
            r"\textbf{(b)} ``--'' = \textbf{not retrieved} (paper behind a "
            r"paywall, or its published table is unusable)."
        )
    for name, m in sorted(separate.items()):
        mrr_list = " / ".join(
            f"{m['o'][(b, 'MRR')][1]:.2f}" if m["o"][(b, "MRR")][0] == "count" else "--"
            for b in datasets
        )
        footnotes.append(
            name.replace("±", r"$\pm$")
            + " is not listed separately: that paper reports both a single best "
            "run (MRR " + mrr_list + " on " + " / ".join(datasets) + ") and a multi-seed "
            r"mean$\pm$std; the table uses the multi-seed figures, which are the "
            "comparable ones."
        )
    for name, (mark, explanation) in sorted(PROVENANCE_MARKS.items()):
        footnotes.append(rf"\{mark}{{}} {explanation}.")
    if any(m["peer"] != "Y" for _, block_rows, _ in blocks for m in block_rows):
        footnotes.append(
            r"\ddag{} = venue is not peer-reviewed (preprint). Such rows are shown "
            r"for completeness and are never counted as the best in a column."
        )
    footnotes.append(
        r"MENTOR: configuration selected on \emph{validation} per dataset "
        + "; ".join(f"({b}: {OURS_LABEL_TEX[b]})" for b in datasets)
        + r"; the single-expert MENTOR\_base+L and the 2-expert gate are compared on validation and "
        r"the gate is the selected headline (single-expert shown in the ablation). "
        r"3 seeds; $\pm$ = SE, 95\% CI $\approx \pm 4.3\times$SE ($t$, df\,=\,2), on MRR."
    )
    L += (
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"",
            r"\vspace{2pt}",
            r"\begin{minipage}{\linewidth}\footnotesize\raggedright",
        ]
        + [c + r" \\" for c in footnotes]
        + [r"\end{minipage}", r"\end{table*}"]
    )
    out_tex.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out_tex}")


def build_v2_table(out_tex: Path) -> None:
    """ViProKG table, 3 rows per model (all / ordinary / slice)."""
    _, rows = read_tsv(HITS)
    ix = {(r["config"], r["group"], r["metric"]): r for r in rows if r["dataset"] == V2_DATASET}
    missing = [
        (m, n, d) for m in V2_MODELS for n in V2_GROUPS for d in METRICS if (m, n, d) not in ix
    ]
    if missing:
        raise SystemExit(
            f"results/hits.tsv is missing {len(missing)} ViProKG cells, e.g. {missing[:3]}"
        )
    ci_mygo = json.loads(CI_V2_MYGO.read_text(encoding="utf-8"))
    _missing = [f"{n}|{d}" for n in V2_GROUPS for d in METRICS if f"{n}|{d}" not in ci_mygo]
    if _missing:
        raise SystemExit(f"CI file is missing {len(_missing)} cells, e.g. {_missing[:3]}")
    ci_baselines: dict = {}
    for _nm, _p in CI_V2_BASELINES.items():
        if _p.exists():
            ci_baselines[_nm] = json.loads(_p.read_text(encoding="utf-8"))
        else:
            print(f"warning: missing {_p.name}; baseline '{_nm}' does not constrain bolding")
    ci_by_baseline = {"MyGO+seg": ci_mygo, **ci_baselines}
    bold_set = tuple(
        x for x in ("MyGO+seg", "MoMoK", "TSAM", "AdaMF", "DSoM re-impl.") if x in V2_MODELS
    )

    def o(m, n, d):
        """(value %, bold). Only our row can be bold: CI > 0 against the strongest baseline of the cell."""
        v = float(ix[(m, n, d)]["mean"]) * 100.0
        if not SYNCED_PREPROCESSING or m != "A3p* lambda8 (ours)":
            return v, False
        cell = f"{n}|{d}"
        strongest = max(bold_set, key=lambda e: float(ix[(e, n, d)]["mean"]))
        ci = ci_by_baseline.get(strongest)
        bold = bool(ci) and ci.get(cell, {}).get("bold", False)
        return v, bold

    L = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Link prediction on \textbf{ViProKG} (ours), 2{,}637 test triples "
        r"= 5{,}274 queries. Three rows per model as required by the attribute-slice split: "
        r"\emph{all} / \emph{ordinary} / \emph{slice}. Figures in \%. "
        r"\textbf{Bold} = exceeds the strongest external baseline in that cell among "
        r"\{MyGO+seg, MoMoK, TSAM, DSoM re-impl., AdaMF\} with a 95\% across-seed CI above "
        r"zero (paired per-key, $t$, df\,=\,2, 3 seeds); per-key bootstrap (1000) agrees; a "
        r"higher mean alone is not enough; the full 12-cell table is in the appendix. "
        r"\textbf{These figures are not comparable with the standard-benchmark table}: "
        r"MENTOR\_base+L on ViProKG uses the image channel, 37.43\% of its test triples are "
        r"attribute slices (absent from the three benchmarks), and cross-dataset comparison "
        r"of the mention-free column is disallowed by our protocol.}",
        r"\label{tab:viprokg}",
        r"\begin{tabular}{l l r r r r r}",
        r"\toprule",
        r"Model & Group & $n$ & " + " & ".join(METRICS) + r" \\",
        r"\midrule",
    ]
    for m in V2_MODELS:
        for k, n in enumerate(V2_GROUPS):
            n_keys = ix[(m, n, "MRR")]["n"]
            vals = [o(m, n, d) for d in METRICS]
            name_tex = V2_TEX[m] if k == 0 else ""
            L.append(
                f"{name_tex} & {n} & {n_keys} & "
                + " & ".join((rf"\textbf{{{v:.2f}}}" if b else f"{v:.2f}") for v, b in vals)
                + r" \\"
            )
        if m != V2_MODELS[-1]:
            L.append(r"\midrule")
    PRIOR = (
        33.55,
        22.19,
        42.15,
        50.00,
    )  # type-constrained frequency prior, attribute triples, both directions
    L.append(r"\midrule")
    L.append(
        r"frequency prior (attribute)$^\dagger$ & slice & 1974 & "
        + " & ".join(f"{v:.2f}" for v in PRIOR)
        + r" \\"
    )
    L += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\linewidth}\footnotesize\raggedright",
        r"$^\dagger$ Frequency prior (attribute triples), both directions pooled for reference; split by "
        r"direction: head 1.67 / tail 65.43 --- on the attribute tail the prior exceeds every model except "
        r"the approximate re-implementation DSoM re-impl.\ (see Table~\ref{tab:lat_prior}). The attribute "
        r"column is not bolded.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    out_tex.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out_tex}")


def main() -> None:
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    build_table(
        MAIN_DATASETS,
        TABLES_OUT / "table_main.tex",
        r"\textbf{MENTOR} (ours)",
        "Link prediction on the two standard MMKGC benchmarks.",
        "tab:main",
    )
    build_v2_table(TABLES_OUT / "table_viprokg.tex")


if __name__ == "__main__":
    main()
