#!/bin/bash
#SBATCH --time=0-08:00:00         # format: D-HH:MM:SS
#SBATCH --partition=GPUQ
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100"
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --no-requeue

# One U-Net or EchoCLIP experiment:
#   train -> test -> inference -> validation -> video creation
#
# Do not submit this file directly. Submit experiments from the repo root:
#   bash submit_experiments.sh
# which sets the variables checked below, the job name and the log file.
#
# Prerequisite for MODEL=echoclip_unet (once, on the LOGIN node which has internet):
#   python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('mkaichristensen/echo-clip', 'open_clip_pytorch_model.bin'))"

# No `set -u`: the cluster's module scripts reference unset variables.
set -eo pipefail

for var in BATCH_ID RUN_NAME MODEL EPOCHS PATIENCE AUGM LR SEED ENCODER_LR_SCALE FREEZE; do
    if [[ -z "${!var}" ]]; then
        echo "${var} is not set. Use: bash submit_experiments.sh" >&2
        exit 1
    fi
done
UNET_FILTERS=8                    # monai_U-Net only (testing assumes 8/6/0)
UNET_DEPTH=6
UNET_RESIDUALS=0

MODEL_ARGS=()
INFERENCE_MODEL_ARGS=()
if [[ "${MODEL}" == "echoclip_unet" ]]; then
    MODEL_ARGS+=(--encoder_lr_scale "${ENCODER_LR_SCALE}")
    if [[ "${FREEZE}" == "1" ]]; then MODEL_ARGS+=(--freeze_encoder); fi
elif [[ "${MODEL}" == "monai_U-Net" ]]; then
    MODEL_ARGS+=(--start_filts "${UNET_FILTERS}" --depth "${UNET_DEPTH}" --n_residuals "${UNET_RESIDUALS}")
    INFERENCE_MODEL_ARGS+=(--filters "${UNET_FILTERS}" --depth "${UNET_DEPTH}" --residuals "${UNET_RESIDUALS}")
else
    echo "Unknown MODEL=${MODEL}" >&2
    exit 1
fi

cd "${SLURM_SUBMIT_DIR}"
CODE_DIR="${PWD}/twod/runs/foundation/${BATCH_ID}/code"
RUN_DIR="twod/runs/foundation/${BATCH_ID}/${RUN_NAME}"
RESULTS_DIR="data/experiments/foundation/${BATCH_ID}/${RUN_NAME}"

# Plain mkdir (no -p) fails if the folder exists, so nothing can be overwritten.
mkdir "${RUN_DIR}"
mkdir "${RESULTS_DIR}"

tee "${RUN_DIR}/config.txt" "${RESULTS_DIR}/config.txt" <<EOF
batch_id=${BATCH_ID}
run_name=${RUN_NAME}
model=${MODEL}
max_epochs=${EPOCHS}
patience=${PATIENCE}
augmentation=${AUGM}
initial_lr=${LR}
seed=${SEED}
model_args=${MODEL_ARGS[*]}
slurm_job_id=${SLURM_JOB_ID}
node=${SLURM_JOB_NODELIST}
started=$(date)
model_dir=${RUN_DIR}
results_dir=${RESULTS_DIR}
code_dir=${CODE_DIR}
EOF

module purge
module load Anaconda3/2025.06-1
module load Python/3.12.3-GCCcore-13.3.0
source .venv/bin/activate
export HF_HUB_OFFLINE=1   # use the EchoCLIP weights pre-downloaded on the login node
# Run the code saved at submission, not whatever branch is checked out now
export PYTHONPATH="${CODE_DIR}/twod:${CODE_DIR}"
# -P: do not put the current folder (the repo) first on the import path. Plain
# `python -` does that, but the script files run below do not.
python -P - "${CODE_DIR}" <<'EOF'
import sys
from importlib.util import find_spec

code_dir = sys.argv[1] + "/"
for name in (
    "models.foundation_models",
    "twod.models.foundation_models",
    "dataloader.preprocessing",
    "twod.dataloader.preprocessing",
    "utils.plot",
):
    origin = find_spec(name).origin
    print(f"Code used: {name} -> {origin}")
    if not origin.startswith(code_dir):
        sys.exit(f"{name} is not loaded from {code_dir}")
EOF
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "===== [1/5] TRAINING: ${RUN_NAME} ====="
python -u "${CODE_DIR}/twod/training.py" \
    --train_data data/2D_dataset_divided/train.npz \
    --val_data data/2D_dataset_divided/val.npz \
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
    --wandb_run_name "${RUN_NAME}_${BATCH_ID}"

echo "===== [2/5] TESTING: ${RUN_NAME} ====="
python -u "${CODE_DIR}/twod/pipeline_testing/test_models.py" \
    --model "${MODEL}" \
    --model_path "${RUN_DIR}/best_model.pth" \
    --output_dir "${RESULTS_DIR}/predictions" \
    --threshold 0.875 \
    --save_images \
    --save_annotations \
    --per_patient \
    --no_sudden_movements \
    --threshold_sudden 20

echo "===== [3/5] INFERENCE: ${RUN_NAME} ====="
# Start from id/path only, so results from other models cannot leak in
python - "${RESULTS_DIR}/patients.xlsx" <<'EOF'
import sys
import pandas as pd

df = pd.read_excel("data/patients.xlsx")
df.loc[df["path"].notna(), ["id", "path"]].to_excel(sys.argv[1], index=False)
EOF
python -u "${CODE_DIR}/twod/pipeline_testing/auto_idx_calculation/indices_prediction.py" \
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
# indices_prediction.py only prints per-patient errors. "N frames" is filled in
# only for patients that succeeded, so use it to stop on incomplete results.
python - "${RESULTS_DIR}/patients.xlsx" <<'EOF'
import sys
import pandas as pd

df = pd.read_excel(sys.argv[1])
failed = int(df["N frames"].isna().sum())
print(f"Inference succeeded for {len(df) - failed}/{len(df)} patients")
if failed or df.empty:
    sys.exit("Inference is incomplete; see 'Error processing' above")
EOF

echo "===== [4/5] VALIDATION: ${RUN_NAME} ====="
python -u "${CODE_DIR}/twod/pipeline_testing/auto_idx_calculation/statystical_analysis.py" \
    --automatic_path "${RESULTS_DIR}/patients.xlsx" \
    --save_path "${RESULTS_DIR}/results/"

echo "===== [5/5] VIDEO CREATION: ${RUN_NAME} ====="
python -u "${CODE_DIR}/twod/pipeline_testing/visual_analysis/video_illustrative.py" \
    --prediction_excel "${RESULTS_DIR}/predictions.xlsx" \
    --prediction_folder "${RESULTS_DIR}/predictions" \
    --output_folder "${RESULTS_DIR}/videos"

echo "Experiment ${RUN_NAME} finished $(date)"
