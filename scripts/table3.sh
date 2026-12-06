#!/bin/bash
# Table 3: gain of the lexical channel and answer-name masking.
set -e
cd "$(dirname "$0")/.."
python -m utils.report_results.central_ablation_table
python -m utils.report_results.paper_tables --table 3
