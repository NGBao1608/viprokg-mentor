"""Entry point: `python main.py <command> [options]`.

Commands
  train   train and evaluate one MENTOR configuration (experiments/train.py)
  gate    score-level out-of-fold gate on saved rank dumps (experiments/score_gate.py)
  tables  rebuild Tables 1-3 of the paper from the saved results
"""

from __future__ import annotations

import runpy
import sys

COMMANDS = {
    "train": "experiments.train",
    "gate": "experiments.score_gate",
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = sys.argv[1]
    if cmd == "tables":
        for module, extra in (
            ("utils.report_results.main_tables", []),
            ("utils.report_results.mention_split_table", []),
            ("utils.report_results.central_ablation_table", []),
            ("utils.report_results.paper_tables", ["--table", "all"]),
        ):
            sys.argv = [module] + extra
            runpy.run_module(module, run_name="__main__")
        return 0
    if cmd not in COMMANDS:
        print(f"unknown command {cmd!r}\n{__doc__}")
        return 2
    sys.argv = [COMMANDS[cmd]] + sys.argv[2:]
    runpy.run_module(COMMANDS[cmd], run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
