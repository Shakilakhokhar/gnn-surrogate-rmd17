#!/usr/bin/env bash
# Train one MACE model on a prepared rMD17 molecule (single GPU).
#
#   MOL=aspirin SEED=0 ./scripts/train_mace.sh
#   MOL=aspirin SEED=1 EPOCHS=5 ./scripts/train_mace.sh      # quick smoke test
#
# NOT YET RUN by the author of this skeleton: flag names change between MACE releases, so run
# `mace_run_train --help` once and adjust if something is rejected.
set -euo pipefail

MOL="${MOL:-aspirin}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-200}"
DEVICE="${DEVICE:-cuda}"
DATA="data/processed/${MOL}"
NAME="mace_${MOL}_seed${SEED}"

mkdir -p results/models results/logs

mace_run_train \
  --name="${NAME}" \
  --train_file="${DATA}/train.xyz" \
  --valid_file="${DATA}/valid.xyz" \
  --test_file="${DATA}/test.xyz" \
  --energy_key="REF_energy" \
  --forces_key="REF_forces" \
  --E0s="average" \
  --model="MACE" \
  --hidden_irreps="128x0e + 128x1o" \
  --r_max=5.0 \
  --batch_size=10 \
  --max_num_epochs="${EPOCHS}" \
  --ema --ema_decay=0.99 \
  --amsgrad \
  --error_table="PerAtomMAE" \
  --device="${DEVICE}" \
  --seed="${SEED}" \
  --work_dir="results/models" \
  2>&1 | tee "results/logs/${NAME}.log"
