#!/bin/bash
# MENTOR_base+L on ViProKG (lambda 8, one seed; the paper averages seeds 42, 7 and 2024). GPU recommended.
# Inputs: results/viprokg_inputs (V.pt, V_mask.pt, L_feat.pt) and a text tensor built with
#   python -m data_provider.text_context_cli --dataset ViMMKG2 ... (see README).
set -e
cd "$(dirname "$0")/.."
SEED=${1:-42}
D=results/viprokg_inputs
mkdir -p runs/viprokg_s$SEED
VIS_DIM=32 python main.py train --data_dir $D --t_path $D/T_ctx.pt --v_path $D/V.pt --use_text 1 --use_image 1 \
  --variant LSR --lsr_L $D/L_feat.pt --lsr_off RM --lsr_l1 1 \
  --dump_full runs/viprokg_s$SEED/dump_test.tsv --dump_full_valid runs/viprokg_s$SEED/dump_valid.tsv \
  --num_epoch 150 --valid_epoch 5 --lr 0.0005 --batch_size 512 --dim 400 --dim_rel 64 --reciprocal 1 \
  --entity_bias 0 --text_mode mean --gate_mode gate_off --lambda_align 8.0 --seed $SEED \
  --exp viprokg_s$SEED --scores_g 0.15
