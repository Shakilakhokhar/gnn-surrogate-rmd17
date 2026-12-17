#!/usr/bin/env bash
# Multi-GPU training with torchrun (data parallel). Use for the scaling study.
#
#   NGPU=2 MOL=aspirin ./scripts/train_ddp.sh
#
# TODO before relying on this: read the "multi-GPU training" section of the MACE README for the
# exact distributed flag and launch pattern of the version you installed. Record wall-clock time
# per epoch for NGPU = 1, 2, (4) and report speed-up and parallel efficiency.
#
# Reminder: rMD17 (<=1000 training samples) is too small to show meaningful scaling. For the
# scaling study use a larger dataset subset, or say clearly in the README that the dataset is
# replicated to create work.
set -euo pipefail

NGPU="${NGPU:-2}"
MOL="${MOL:-aspirin}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-20}"
DATA="data/processed/${MOL}"
NAME="mace_${MOL}_ddp${NGPU}_seed${SEED}"

mkdir -p results/models results/logs

torchrun --standalone --nproc_per_node="${NGPU}" "$(which mace_run_train)" \
  --distributed \
  --name="${NAME}" \
  --train_file="${DATA}/train.xyz" \
  --valid_file="${DATA}/valid.xyz" \
  --energy_key="REF_energy" \
  --forces_key="REF_forces" \
  --E0s="average" \
  --model="MACE" \
  --hidden_irreps="128x0e + 128x1o" \
  --r_max=5.0 \
  --batch_size=10 \
  --max_num_epochs="${EPOCHS}" \
  --device=cuda \
  --seed="${SEED}" \
  --work_dir="results/models" \
  2>&1 | tee "results/logs/${NAME}.log"
