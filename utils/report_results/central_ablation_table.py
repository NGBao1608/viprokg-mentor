"""Central ablation table (Table 3, left block): overall MRR per fusion step and the gain of the
+L step split by mention-overlap group.

Chain: TuckER -> MENTOR_base -> MENTOR_base+L -> +gate. The overall values come from
`results/ablation_chain.json`; Delta_L = MENTOR_base+L - MENTOR_base, paired per key over 3 seeds,
on the mention-overlap (T_overlap) and mention-free (T_free) splits.
"""

from __future__ import annotations

import json

from args import RESULTS_DIR, TABLES_OUT

ABLATION_CHAIN = json.load(open(RESULTS_DIR / "ablation_chain.json", encoding="utf-8"))

# Delta_L by mention-overlap group: (overlap, free, DiD).
DELTA_L = {
    "MKG-W": (14.06, -0.51, 14.57),
    "MKG-Y": (17.13, -1.10, 18.23),
    "DB15K": (6.81, -0.85, 7.66),
    "ViProKG": (0.94, 0.09, 0.85),
}
LABELS_TEX = {
    "MKG-W": "MKG-W ($\\lambda$=4)",
    "MKG-Y": "MKG-Y ($\\lambda$=0.1)",
    "DB15K": r"DB15K ($\lambda$=2)$^\ddagger$",
    "ViProKG": r"ViProKG ($\lambda$=8)",
}


def point_only(s: str) -> str:
    """'42.50 [42.02;42.98]' -> '42.50'."""
    return s.split(" ")[0]


def main() -> int:
    datasets = ("MKG-W", "MKG-Y", "DB15K", "ViProKG")
    L = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Central ablation: overall MRR (\%) per fusion step (TuckER $\to$ base $\to$ +L $\to$ "
        r"+gate), and \textbf{the gain of the +L step split by mention-overlap group} ($\Delta_L$ = "
        r"MENTOR\_base+L$-$MENTOR\_base, paired per key, 3 seeds): $\Delta_L$ concentrates on the "
        r"\emph{mention-overlap} split (T\_overlap) and is near 0 or negative on the \emph{mention-free} "
        r"split (T\_free). DiD$_L$ = $\Delta_L^{\text{overlap}}-\Delta_L^{\text{free}}$. Across-seed CI "
        r"($t$, df=2).}",
        r"\label{tab:trung_tam}",
        r"\begin{tabular}{l r r r r r r r}",
        r"\toprule",
        r"Dataset & TuckER & base & +L & +gate & $\Delta_L$ T\_overlap & $\Delta_L$ T\_free & DiD$_L$ \\",
        r"\midrule",
    ]
    for b in datasets:
        a = ABLATION_CHAIN[b]
        tucker = point_only(a["tucker"])
        base, plus_l, gate = point_only(a["base"]), point_only(a["base_l"]), point_only(a["gate"])
        overlap, free, did = DELTA_L[b]
        overlap_s = f"+{overlap:.2f}" if overlap >= 0 else f"$-${abs(overlap):.2f}"
        free_s = f"+{free:.2f}" if free >= 0 else f"$-${abs(free):.2f}"
        L.append(
            f"{LABELS_TEX[b]} & {tucker} & {base} & {plus_l} & {gate} & \\textbf{{{overlap_s}}} & "
            f"{free_s} & +{did:.2f} \\\\"
        )
    L += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\linewidth}\footnotesize\raggedright",
        r"base = TuckER + \textbf{text-only} (W/Y/DB15K, use\_image 0) or text+image (v2); the alignment "
        r"loss is included in base. The largest step is +L (the lexical mention channel). $\Delta_L$ "
        r"concentrates on T\_overlap (+6.8 to +17.1) but is $\approx$0 or negative on T\_free for W/Y/DB. "
        r"\textbf{ViProKG:} $\Delta_L$ is weak (+0.94/+0.09, DiD +0.85); the across-seed CI \textbf{covers "
        r"0} and the key bootstrap is at the boundary, differences $\le\sim$0.3 --- we do not claim that "
        r"the L channel transfers to v2. +gate adds little (W +0.35/Y +0.74/DB +0.61); on v2 +gate $<$ "
        r"MENTOR\_base+L, so the v2 headline is MENTOR\_base+L* (no gate). $^\ddagger$DB15K = "
        r"clean-valid; the in-path $\Delta$ is valid and is not compared with the original-split appendix "
        r"(same instrument). TuckER for DB15K is in the uni-modal block (not re-run).",
        r"\end{minipage}",
        r"\end{table}",
    ]
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    (TABLES_OUT / "table_central_ablation.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {TABLES_OUT / 'table_central_ablation.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
