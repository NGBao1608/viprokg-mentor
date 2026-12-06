#!/bin/bash
# Table 1: link prediction on MKG-W and MKG-Y (from results/hits.tsv and results/published_baselines.tsv).
set -e
cd "$(dirname "$0")/.."
python -m utils.report_results.main_tables
python -m utils.report_results.paper_tables --table 1
