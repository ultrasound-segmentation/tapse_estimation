#!/bin/sh
#SBATCH --job-name=temporal_video
#SBATCH --time=0-00:40:00         # format: D-HH:MM:SS

#SBATCH --partition=GPUQ          # Asking for a GPU
#SBATCH --gres=gpu:1             # Setting the number of GPUs to 1
#SBATCH --constraint="a100"
#SBATCH --mem=32G                 # Asking for 32GB RAM
#SBATCH --nodes=1
#SBATCH --output=logs/temporal/video_illustrative_%j.txt      # %j = job id

# Submit from the repository root:  sbatch temporal_pipeline/video_illustrative.sh
# One video per acquisition in data/patients.xlsx: echo with landmarks,
# predicted vs manual indices, ECG with the ED/ES frames used for the indices.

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

# run to show (folder in temporal_pipeline/runs). Override with:
#   sbatch --export=ALL,RUN_NAME=<run folder> temporal_pipeline/video_illustrative.sh
RUN_NAME="${RUN_NAME:-2026-12-01_heatmap_job26400180}"
RESULTS_DIR="data/temporal_results/$RUN_NAME"
echo "Videos of run: $RUN_NAME -> $RESULTS_DIR/illustrated_video"

python -u temporal_pipeline/pipeline_testing/visual_analysis/video_illustrative.py \
    --model_checkpoints "temporal_pipeline/runs/$RUN_NAME/best.pt" \
    --window_len 32 \
    --unet_initial_channels 16 \
    --unet_res_units 2 \
    --area_method spline \
    --title temporal \
    --output_dir "$RESULTS_DIR/illustrated_video"
