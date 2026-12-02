#!/bin/sh
#SBATCH --job-name=temporal_inference
#SBATCH --time=0-01:10:00         # format: D-HH:MM:SS

#SBATCH --partition=GPUQ          # Asking for a GPU
#SBATCH --gres=gpu:1             # Setting the number of GPUs to 1
#SBATCH --constraint="a100"
#SBATCH --mem=32G                 # Asking for 32GB RAM
#SBATCH --nodes=1
#SBATCH --output=logs/temporal/inference_%j.txt      # %j = job id

# Submit from the repository root:  sbatch temporal_pipeline/inference.sh
# 1. predicts the clinical indices for the acquisitions in data/patients.xlsx
#    (data/patients.xlsx is only read, the predictions go to data/temporal_results/<run name>/)
# 2. compares them with the manual measurements (GROUND_TRUTH_EXCEL in .env),
#    with the same Bland-Altman analysis used for the twod pipeline

WORKDIR=${SLURM_SUBMIT_DIR}
cd ${WORKDIR}
export PYTHONPATH="${WORKDIR}:${PYTHONPATH:-}"
echo "Running from this directory: $SLURM_SUBMIT_DIR"
echo "Name of job: $SLURM_JOB_NAME"
echo "Job started at:  $(date): "
echo "ID of job: $SLURM_JOB_ID"
echo "The job was run on these nodes: $SLURM_JOB_NODELIST"

module purge

# Running your python file
module load Anaconda3/2025.06-1
module load Python/3.12.3-GCCcore-13.3.0
source .venv/bin/activate

# run to evaluate (folder in temporal_pipeline/runs). Override with:
#   sbatch --export=ALL,RUN_NAME=<run folder> temporal_pipeline/<this script>.sh
RUN_NAME="${RUN_NAME:-2026-12-01_heatmap_job26400180}"
RESULTS_DIR="data/temporal_results/$RUN_NAME"
echo "Evaluating run: $RUN_NAME -> $RESULTS_DIR"
mkdir -p "$RESULTS_DIR"

python -u temporal_pipeline/pipeline_testing/indices_prediction/predict_indices.py \
    --excel_path data/patients.xlsx \
    --output_path "$RESULTS_DIR/temporal_predictions.xlsx" \
    --model_checkpoints "temporal_pipeline/runs/$RUN_NAME/best.pt" \
    --heatmap_method \
    --window_len 32 \
    --unet_initial_channels 16 \
    --unet_res_units 2 \
    --area_method spline \
    --best_combination \
    --avg_all

python -u twod/pipeline_testing/auto_idx_calculation/statystical_analysis.py \
    --automatic_path "$RESULTS_DIR/temporal_predictions.xlsx" \
    --save_path "$RESULTS_DIR"
