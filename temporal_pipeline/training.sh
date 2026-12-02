#!/bin/sh
#SBATCH --job-name=temporal_training
#SBATCH --time=0-08:00:00         # format: D-HH:MM:SS

#SBATCH --partition=GPUQ          # Asking for a GPU
#SBATCH --gres=gpu:1             # Setting the number of GPUs to 1
#SBATCH --constraint="a100"
#SBATCH --cpus-per-task=4         # for the DataLoader workers
#SBATCH --mem=32G                 # Asking for 32GB RAM
#SBATCH --nodes=1
#SBATCH --output=logs/temporal/training_%j.txt      # %j = job id

# Submit from the repository root:  sbatch temporal_pipeline/training.sh
# The train/val split is read from DIVISION_TXT_PATH and DATASET_PATH in .env
# Heatmap radius: the target cone is 0 beyond the radius. Large cones first teach
# the rough landmark positions (a start radius of 25 was tried: the model collapsed
# to near-empty heatmaps, run 2026-12-02_heatmap_job26404229, val dist 93 px).
# The radius shrinks 100 -> 20 (5 px every 10 epochs, reached at epoch 161); the
# learning rate stays fixed until then, and early
# stopping and best checkpoint only start once it reaches the minimum.
# --loss_parameter 1.0: only the heatmap MSE (motion loss weight 0). With the
# default 0.1 the motion loss (position-agnostic) dominated and the septum
# collapsed onto the free wall (run 2026-12-02_heatmap_job26407170).
# --heatmap_radius_min 20: with min 5 the val distance got worse at the smallest
# radii (8.6 px at radius 20, 13 px at 5) and the apex sometimes collapsed onto
# an annulus point (run 2026-12-02_heatmap_job26407735).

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

# every run gets its own folder: <date>_heatmap_job<job id>
RUN_DIR="temporal_pipeline/runs/$(date +%F)_heatmap_job${SLURM_JOB_ID}"
echo "Saving the model to: $RUN_DIR"
python -u temporal_pipeline/training/temporal_train.py \
    --heatmap_training \
    --model 3D_UNet \
    --window_len 32 \
    --unet_initial_channels 16 \
    --unet_res_units 2 \
    --batch_size 4 \
    --epochs 400 \
    --augm_version 9 \
    --heatmap_initial_radius 100 \
    --heatmap_radius_step 5 \
    --heatmap_radius_step_epochs 10 \
    --heatmap_radius_min 20 \
    --loss_parameter 1.0 \
    --num_workers 4 \
    --save_model_path "$RUN_DIR"

# keep the training log next to the checkpoint
cp "logs/temporal/training_${SLURM_JOB_ID}.txt" "$RUN_DIR/training_log.txt"
