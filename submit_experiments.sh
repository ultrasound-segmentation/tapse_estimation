#!/bin/bash
# Submit the U-Net baseline and the EchoCLIP experiments, one SLURM job each.
# Run from the repo root on the login node:   bash submit_experiments.sh
# Logs: logs/<run_name>.txt   Results: data/experiments/<run_name>/
set -euo pipefail
mkdir -p logs

submit () {
    local name=$1; shift
    echo "Submitting ${name}: $*"
    sbatch --job-name="${name}" --output="logs/${name}.txt" \
        --export=ALL,RUN_NAME="${name}","$(IFS=,; echo "$*")" run_pipeline.sh
}

# 1) U-Net baseline with the current preprocessing (same settings as training.sh,
#    but with early stopping instead of a fixed 25-epoch cap)
submit unet_baseline           MODEL=monai_U-Net   AUGM=0
# U-Net with the same augmentation as the EchoCLIP runs, so augmentation and
# backbone effects are not confounded
submit unet_augm7              MODEL=monai_U-Net   AUGM=7

# 2) EchoCLIP: fight the overfitting seen in the smoke test
submit echoclip_ft_lr0.1_augm7  MODEL=echoclip_unet AUGM=7 ENCODER_LR_SCALE=0.1
submit echoclip_ft_lr0.01_augm7 MODEL=echoclip_unet AUGM=7 ENCODER_LR_SCALE=0.01
submit echoclip_frozen_augm7    MODEL=echoclip_unet AUGM=7 FREEZE=1
