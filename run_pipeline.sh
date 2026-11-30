#!/bin/bash
#SBATCH --job-name=pipeline
#SBATCH --time=0-06:00:00         # format: D-HH:MM:SS
#SBATCH --partition=GPUQ
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100"
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --output=logs/pipeline_%j.txt

# Full 2D pipeline for one experiment:
#   train -> test -> inference -> validation -> video creation
# Every output goes under twod/runs/$RUN_NAME and data/experiments/$RUN_NAME,
# so experiments never overwrite each other or the original U-Net results.
#
# Configure with environment variables, e.g.
#   RUN_NAME=unet_baseline MODEL=monai_U-Net sbatch run_pipeline.sh
#   RUN_NAME=echoclip_test MODEL=echoclip_unet EPOCHS=5 sbatch run_pipeline.sh
# or submit all experiments at once with: bash submit_experiments.sh
#
# Prerequisite for MODEL=echoclip_unet (once, on the LOGIN node which has internet):
#   python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('mkaichristensen/echo-clip', 'open_clip_pytorch_model.bin'))"

# no `set -u` yet: the cluster's module/conda activation scripts reference
# unset variables (e.g. QT_XCB_GL_INTEGRATION) and would abort the job
set -eo pipefail

MODEL=${MODEL:-echoclip_unet}          # monai_U-Net | echoclip_unet
RUN_NAME=${RUN_NAME:-${MODEL}_run}
EPOCHS=${EPOCHS:-100}                  # upper bound; early stopping decides
PATIENCE=${PATIENCE:-10}
AUGM=${AUGM:-0}                        # augmentation version, see twod/augmentations/img_augm.py
LR=${LR:-1e-4}
SEED=${SEED:-42}
ENCODER_LR_SCALE=${ENCODER_LR_SCALE:-0.1}   # echoclip_unet only
FREEZE=${FREEZE:-0}                         # echoclip_unet only: 1 = frozen encoder
UNET_FILTERS=8                              # monai_U-Net only (testing assumes 8/6/0)
UNET_DEPTH=6
UNET_RESIDUALS=0

RUN_DIR="twod/runs/${RUN_NAME}"
RESULTS_DIR="data/experiments/${RUN_NAME}"

WORKDIR=${SLURM_SUBMIT_DIR}
cd "${WORKDIR}"
export PYTHONPATH="${WORKDIR}/twod:${WORKDIR}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1   # use the EchoCLIP weights pre-downloaded on the login node
echo "Job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, started $(date)"
echo "RUN_NAME=${RUN_NAME} MODEL=${MODEL} EPOCHS=${EPOCHS} PATIENCE=${PATIENCE} AUGM=${AUGM}" \
     "LR=${LR} SEED=${SEED} ENCODER_LR_SCALE=${ENCODER_LR_SCALE} FREEZE=${FREEZE}"
echo "git commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)" \
     "(dirty files: $(git status --porcelain 2>/dev/null | wc -l))"

module purge
module load Anaconda3/2025.06-1
module load Python/3.12.3-GCCcore-13.3.0
source .venv/bin/activate
set -u
nvidia-smi --query-gpu=name,memory.total --format=csv

mkdir -p "${RUN_DIR}" "${RESULTS_DIR}"

MODEL_ARGS=()
INFERENCE_MODEL_ARGS=()
if [[ "${MODEL}" == "echoclip_unet" ]]; then
    MODEL_ARGS+=(--encoder_lr_scale "${ENCODER_LR_SCALE}")
    if [[ "${FREEZE}" == "1" ]]; then MODEL_ARGS+=(--freeze_encoder); fi
elif [[ "${MODEL}" == "monai_U-Net" ]]; then
    MODEL_ARGS+=(--start_filts "${UNET_FILTERS}" --depth "${UNET_DEPTH}" --n_residuals "${UNET_RESIDUALS}")
    INFERENCE_MODEL_ARGS+=(--filters "${UNET_FILTERS}" --depth "${UNET_DEPTH}" --residuals "${UNET_RESIDUALS}")
else
    echo "Unknown MODEL=${MODEL}"; exit 1
fi

echo "===== [1/5] TRAINING ====="
python -u twod/training.py \
    --model "${MODEL}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --augm_version "${AUGM}" \
    --initial_lr "${LR}" \
    --seed "${SEED}" \
    --from_scratch \
    "${MODEL_ARGS[@]}" \
    --checkpoint_path "${RUN_DIR}/checkpoints" \
    --save_model_path "${RUN_DIR}" \
    --wandb_project rv_focused_training_foundation \
    --wandb_run_name "${RUN_NAME}"

echo "===== [2/5] TESTING ====="
python -u twod/pipeline_testing/test_models.py \
    --model "${MODEL}" \
    --model_path "${RUN_DIR}/best_model.pth" \
    --output_dir "${RESULTS_DIR}/predictions" \
    --threshold 0.875 \
    --save_images \
    --save_annotations \
    --per_patient \
    --no_sudden_movements \
    --threshold_sudden 20

echo "===== [3/5] INFERENCE ====="
# fresh excel with only id/path so no other model's predictions leak into these results
python - <<EOF
import pandas as pd
df = pd.read_excel("data/patients.xlsx")
keep = [c for c in ("id", "path") if c in df.columns]
print("Keeping columns:", keep, "rows:", len(df))
df[keep].to_excel("${RESULTS_DIR}/patients.xlsx", index=False)
EOF
python -u twod/pipeline_testing/auto_idx_calculation/indices_prediction.py \
    --model "${MODEL}" \
    "${INFERENCE_MODEL_ARGS[@]}" \
    --excel_path "${RESULTS_DIR}/patients.xlsx" \
    --model_path "${RUN_DIR}/best_model.pth" \
    --threshold 0.875 \
    --two_dimensional \
    --reduction max \
    --area_method spline \
    --best_combination \
    --count_beats \
    --avg_all

echo "===== [4/5] VALIDATION ====="
python -u twod/pipeline_testing/auto_idx_calculation/statystical_analysis.py \
    --automatic_path "${RESULTS_DIR}/patients.xlsx" \
    --save_path "${RESULTS_DIR}/results/"

echo "===== [5/5] VIDEO CREATION ====="
python -u twod/pipeline_testing/visual_analysis/video_illustrative.py \
    --prediction_excel "${RESULTS_DIR}/predictions.xlsx" \
    --prediction_folder "${RESULTS_DIR}/predictions" \
    --output_folder "${RESULTS_DIR}/videos"

echo "Pipeline ${RUN_NAME} finished $(date)"
