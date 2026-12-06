"""Build Tables 1-3 of the paper (`build/paper_tables/table{1,2,3}.tex`).

Only selects and lays out cells: every number is copied verbatim from the generated tables
(`build/tables/`), the saved tables without a generator (`results/tables/`),
`results/ablation_chain.json` and `results/hits.tsv`. No number is recomputed here.
Writes `build/paper_tables/table1.tex` ... `table3.tex` (Tables 1-3 of the paper).
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

from args import RESULTS_DIR, ROOT, TABLES_OUT

OUT = ROOT / "build" / "paper_tables"


def table_path(name: str) -> Path:
    """Generated table if present, otherwise the saved one."""
    p = TABLES_OUT / f"{name}.tex"
    return p if p.exists() else RESULTS_DIR / "tables" / f"{name}.tex"


NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def rows(name: str) -> list[list[str]]:
    """Rows `a & b & ... \\\\` of the tabular of a public table, split into stripped cells."""
    t = table_path(name).read_text(encoding="utf-8")
    body = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", t, re.S).group(0)
    out = []
    for line in body.split("\n"):
        if "&" in line and line.rstrip().endswith("\\\\"):
            out.append([c.strip() for c in line.rstrip()[:-2].split("&")])
    return out


def plain(cell: str) -> str:
    """Drop formatting (\\textbf, \\emph, +-SE, $-$) and return the first number of a cell verbatim."""
    c = cell.replace("$-$", "-").replace("$+$", "+")
    c = re.sub(r"\\,?\$\\pm\$\\,?[\d.]+", "", c)
    m = NUM.search(re.sub(r"\\[a-zA-Z]+", " ", c))
    return m.group(0) if m else "--"


def row_of(table: list[list[str]], key: str, group: str | None = None) -> list[str]:
    """Row whose first cell contains `key` (and group cell == `group`); continuation rows belong to the previous model."""
    cur = None
    for r in table:
        if r[0]:
            cur = r[0]
        if cur is not None and key in cur and (group is None or (len(r) > 1 and r[1] == group)):
            return r
    raise KeyError((key, group))


def mark(vals: list[str], best_low: bool = False) -> list[str]:
    """Bold = best, underline = second best in a column ('--' ignored)."""
    nums = sorted({float(v) for v in vals if v != "--"}, reverse=not best_low)
    out = []
    for v in vals:
        if v != "--" and float(v) == nums[0]:
            out.append(f"\\textbf{{{v}}}")
        elif v != "--" and len(nums) > 1 and float(v) == nums[1]:
            out.append(f"\\underline{{{v}}}")
        else:
            out.append(v)
    return out


def write(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = re.sub(r"(?<=& )-(?=\d)", "$-$", text)  # LaTeX minus sign in cells
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")
    print("wrote", OUT / f"{name}.tex")


T2_ROWS = [
    "TuckER",
    "AdaMF-MAT",
    "MyGO",
    "MoMoK",
    "MoSE-AI",
    "M-Hyper",
    "RAPC",
    "TSAM",
    "MDBGF",
    "DyME-KGC",
    "DSoM",
    "MgHiSal",
    "HERGC",
]


T2_CITE: dict[str, str] = {  # citation after each external baseline
    "TuckER": "tucker",
    "AdaMF-MAT": "adamf",
    "MyGO": "mygo",
    "MoMoK": "momok",
    "MoSE-AI": "mose",
    "M-Hyper": "mhyper",
    "RAPC": "rapc",
    "TSAM": "tsam",
    "MDBGF": "mdbgf",
    "DyME-KGC": "dymekgc",
    "DSoM": "dsom",
    "MgHiSal": "mghisal",
    "HERGC": "hergc",
}


def t2() -> None:
    src = rows("table_main")
    names, data = [], []
    for k in T2_ROWS:
        r = next(
            r for r in src if re.sub(r"\\[,!]|\\dag|\(mean\$\\pm\$std\)", "", r[0]).strip() == k
        )
        names.append(k + ("$^{\\dagger}$" if k == "MoSE-AI" else "") + f"~\\cite{{{T2_CITE[k]}}}")
        data.append([plain(c) for c in r[2:10]])
    # MENTOR_base / MENTOR_base+L rows (8 columns) from the saved hits_bang.tsv
    hb = {
        (r["config"], r["dataset"], r["metric"]): float(r["mean"])
        for r in csv.DictReader(open(RESULTS_DIR / "hits.tsv", encoding="utf-8"), delimiter="\t")
        if r["group"] == "all"
    }
    for ch, label in (
        ("MENTOR_base", "MENTOR\\textsubscript{base}"),
        ("MENTOR_base+L", "MENTOR\\textsubscript{base+L}"),
    ):
        names.append(label)
        data.append(
            [
                f"{hb[(ch, dataset_name, dd)] * 100:.2f}"
                for dataset_name in ("MKG-W", "MKG-Y")
                for dd in ("MRR", "H@1", "H@3", "H@10")
            ]
        )
    me = next(r for r in src if "MENTOR" in r[0])
    names.append("MENTOR (ours)")
    data.append([plain(c) for c in me[2:10]])
    cols = list(zip(*data))
    cols = [mark(list(c)) for c in cols]
    data = [list(r) for r in zip(*cols)]
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Link prediction on MKG-W and MKG-Y (MRR and Hits@$k$, \\%). Best in bold, second best underlined. "
        "Our rows are text-only; baselines use their published inputs.}",
        "\\label{tab:main}",
        "\\begin{tabular}{l rrrr rrrr}",
        "\\toprule",
        " & \\multicolumn{4}{c}{MKG-W} & \\multicolumn{4}{c}{MKG-Y} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Model & MRR & H@1 & H@3 & H@10 & MRR & H@1 & H@3 & H@10 \\\\",
        "\\midrule",
    ]
    for i, (n, d) in enumerate(zip(names, data)):
        if i == len(T2_ROWS):
            lines.append("\\midrule")
        lines.append(f"{n} & " + " & ".join(d) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\vspace{2pt}",
        "\\begin{minipage}{\\linewidth}\\scriptsize\\raggedright $^{\\dagger}$Reproduction reported by DSoM. "
        "--: not reported.\\end{minipage}",
        "\\end{table}",
        "",
    ]
    write("table1", "\n".join(lines))


T3_ROWS = [
    ("TuckER", "TuckER", "TuckER"),
    ("MyGO (seg.)", "MyGO", "MyGO+seg"),
    ("MoMoK", "MoMoK", "MoMoK"),
    ("AdaMF-MAT", "AdaMF-MAT", "AdaMF-MAT"),
    ("DSoM re-impl.", "DSoM", "DSoM"),
    ("TSAM", "TSAM", "TSAM"),
    ("MENTOR\\textsubscript{base+L} (ours)", "MENTOR\\_base+L", "MENTOR\\_base+L*"),
]
T3_CITE = {
    "TuckER": "tucker",
    "MyGO (seg.)": "mygo",
    "MoMoK": "momok",
    "AdaMF-MAT": "adamf",
    "DSoM re-impl.": "dsom",
    "TSAM": "tsam",
}


def t3() -> None:
    """ViProKG table; bold = best, underline = second best by mean in every column."""
    v2, edges_table = rows("table_viprokg"), rows("table_mention_split")
    data = []
    for lab, k_v2, k_c in T3_ROWS:
        a, o, s_ = row_of(v2, k_v2, "all"), row_of(v2, k_v2, "ordinary"), row_of(v2, k_v2, "slice")
        c = row_of(edges_table, k_c)
        data.append(
            [
                plain(a[3]),
                plain(a[4]),
                plain(a[6]),
                plain(o[3]),
                plain(o[4]),
                plain(s_[3]),
                plain(c[1]),
                plain(c[2]),
            ]
        )
    cols = [mark(list(col)) for col in zip(*data)]
    data = [list(r) for r in zip(*cols)]
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Link prediction on ViProKG (MRR and Hits@$k$, \\%), with MRR on the mention-overlap and mention-free splits, "
        "three seeds, text and images. Best in bold, second underlined.}",
        "\\label{tab:viprokg}",
        "\\begin{tabular}{l rrr rr r rr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{All} & \\multicolumn{2}{c}{Relational} & Attribute & \\multicolumn{2}{c}{Mention split} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-9}",
        "Model & MRR & H@1 & H@10 & MRR & H@1 & MRR & overlap & free \\\\",
        "\\midrule",
    ]
    for i, ((lab, _a, _b), d) in enumerate(zip(T3_ROWS, data)):
        if i == len(T3_ROWS) - 1:
            lines.append("\\midrule")
        label = (
            lab.replace(" (seg.)", "~\\cite{mygo} (seg.)").replace(
                " re-impl.", "~\\cite{dsom} re-impl."
            )
            if lab in ("MyGO (seg.)", "DSoM re-impl.")
            else (lab + f"~\\cite{{{T3_CITE[lab]}}}" if lab in T3_CITE else lab)
        )
        lines.append(f"{label} & " + " & ".join(d) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write("table2", "\n".join(lines))


def t4() -> None:
    central, masking_rows = rows("table_central_ablation"), rows("table_masking")
    lines = [
        "\\begin{table}[!htb]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Gain of the lexical channel ($\\Delta_L$, DiD) and MRR drop under answer-name masking and matched random "
        "masking (points, three seeds). DiD $= \\Delta_L(\\text{overlap}) - \\Delta_L(\\text{free})$.}",
        "\\label{tab:lex}",
        "\\begin{tabular}{l rrr rrr rrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{$\\Delta_L$} & \\multicolumn{3}{c}{Name masking} & "
        "\\multicolumn{3}{c}{Random masking} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
        "Dataset & overlap & free & DiD$_L$ & overlap & free & ratio & drop & ratio & \\% tokens \\\\",
        "\\midrule",
    ]
    for lab, k in (
        ("MKG-W", "MKG-W"),
        ("MKG-Y", "MKG-Y"),
        ("DB15K$^{\\dagger}$", "DB15K"),
        ("ViProKG", "ViProKG"),
    ):
        a, e = row_of(central, k), row_of(masking_rows, k)
        cells = [
            plain(a[5]),
            plain(a[6]),
            plain(a[7]),
            plain(e[3]),
            plain(e[4]),
            plain(e[5]),
            plain(e[2]),
            plain(e[6]),
            plain(e[7]),
        ]  # e[2] = random-masking drop
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\vspace{2pt}",
        "\\begin{minipage}{\\linewidth}\\scriptsize\\raggedright $^{\\dagger}$DB15K: clean-valid split.\\end{minipage}",
        "\\end{table}",
        "",
    ]
    write("table3", "\n".join(lines))


TABLES = {
    "1": t2,
    "2": t3,
    "3": t4,
}  # paper Table 1 (MKG-W / MKG-Y), Table 2 (ViProKG), Table 3 (lexical audit)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--table", choices=["1", "2", "3", "all"], default="all")
    a = ap.parse_args()
    for k in ["1", "2", "3"] if a.table == "all" else [a.table]:
        TABLES[k]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
