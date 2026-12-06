#!/bin/bash
# Table 2: link prediction on ViProKG, with the mention-overlap / mention-free split (needs results/ranks).
set -e
cd "$(dirname "$0")/.."
python -m utils.report_results.main_tables
python -m utils.report_results.mention_split_table
python -m utils.report_results.paper_tables --table 2
