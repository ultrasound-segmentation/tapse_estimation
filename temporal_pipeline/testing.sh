#!/bin/sh
#SBATCH --job-name=temporal_testing
#SBATCH --time=0-01:10:00         # format: D-HH:MM:SS

#SBATCH --partition=GPUQ          # Asking for a GPU
#SBATCH --gres=gpu:1             # Setting the number of GPUs to 1
#SBATCH --constraint="a100"
#SBATCH --mem=32G                 # Asking for 32GB RAM
#SBATCH --nodes=1
#SBATCH --output=logs/temporal/testing_%j.txt      # %j = job id

# Submit from the repository root:  sbatch temporal_pipeline/testing.sh
# Landmark distance to the manual annotations on the test split of division.txt.
# The model arguments must match the ones used in temporal_pipeline/training.sh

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
python -u temporal_pipeline/pipeline_testing/visual_analysis/test_boxplots_sweep.py \
    --model_checkpoints "temporal_pipeline/runs/$RUN_NAME/best.pt" \
    --heatmap_method \
    --window_len 32 \
    --unet_initial_channels 16 \
    --unet_res_units 2 \
    --split test \
    --thresh_method \
    --output_dir "$RESULTS_DIR/testing"
