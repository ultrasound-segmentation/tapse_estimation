#!/bin/bash
# Submit the U-Net and EchoCLIP experiments, one SLURM job each.
# Run from the repo root on the Idun login node:
#   bash submit_experiments.sh                         # all five experiments
#   bash submit_experiments.sh echoclip_frozen_augm7   # only the named ones
#   SEED=43 bash submit_experiments.sh                 # another seed (default 42)
#
# Every launch gets its own BATCH_ID (date and time), so launching again never
# overwrites earlier runs. <run> is the experiment name plus the seed:
#   logs/foundation/<BATCH_ID>/<run>_<jobid>.txt     logs
#   twod/runs/foundation/<BATCH_ID>/<run>/           models and config.txt
#   twod/runs/foundation/<BATCH_ID>/code/            code used by all jobs in the batch
#   data/experiments/foundation/<BATCH_ID>/<run>/    results and config.txt
#   data/experiments/foundation/<BATCH_ID>/experiments.tsv   overview of all runs
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# Shared by all experiments
SEED=${SEED:-42}
EPOCHS=100      # upper bound; early stopping decides
PATIENCE=10
LR=1e-4

# name | model | augmentation | encoder lr scale | frozen encoder (1 = yes)
# The last two only affect echoclip_unet. unet_augm7 has the same augmentation
# as the EchoCLIP runs, so augmentation and backbone effects are not confounded.
EXPERIMENTS=(
    "unet_baseline|monai_U-Net|0|0.1|0"
    "unet_augm7|monai_U-Net|7|0.1|0"
    "echoclip_ft_lr0.1_augm7|echoclip_unet|7|0.1|0"
    "echoclip_ft_lr0.01_augm7|echoclip_unet|7|0.01|0"
    "echoclip_frozen_augm7|echoclip_unet|7|0.1|1"
)

# Check everything before creating or submitting anything
if [[ ! "${SEED}" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "Invalid SEED '${SEED}': use a whole number." >&2
    exit 1
fi
selected=()
if [[ $# -eq 0 ]]; then
    selected=("${EXPERIMENTS[@]}")
fi
seen=" "
for wanted in "$@"; do
    if [[ "${seen}" == *" ${wanted} "* ]]; then
        echo "${wanted} is given twice; nothing was submitted." >&2
        exit 1
    fi
    seen+="${wanted} "
    found=0
    for experiment in "${EXPERIMENTS[@]}"; do
        if [[ "${experiment%%|*}" == "${wanted}" ]]; then
            selected+=("${experiment}")
            found=1
        fi
    done
    if [[ ${found} -eq 0 ]]; then
        echo "Unknown experiment '${wanted}'; nothing was submitted. Choose from:" >&2
        printf '  %s\n' "${EXPERIMENTS[@]%%|*}" >&2
        exit 1
    fi
done
# foundation_models.py only exists on the EchoCLIP branch
for required in .env .venv/bin/activate data/patients.xlsx twod/models/foundation_models.py \
    data/2D_dataset_divided/{train,val,test}.npz; do
    if [[ ! -e "${required}" ]]; then
        echo "Missing ${required}; nothing was submitted." >&2
        exit 1
    fi
done

BATCH_ID=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs/foundation/${BATCH_ID}"
RUNS_DIR="twod/runs/foundation/${BATCH_ID}"
RESULTS_DIR="data/experiments/foundation/${BATCH_ID}"
MANIFEST="${RESULTS_DIR}/experiments.tsv"

mkdir -p logs/foundation twod/runs/foundation data/experiments/foundation
# Plain mkdir (no -p) fails if this batch already exists
mkdir "${LOG_DIR}" "${RUNS_DIR}" "${RESULTS_DIR}"

# Save the current code, including uncommitted changes. Queued jobs use this
# copy, so you can edit files or switch branches while they wait.
mkdir "${RUNS_DIR}/code"
git ls-files -z --cached --others --exclude-standard -- 'twod/*.py' 'utils/*.py' |
    tar --null -T - -cf - | tar -xf - -C "${RUNS_DIR}/code"
cp run_pipeline.sh submit_experiments.sh "${RUNS_DIR}/code/"
{
    git rev-parse HEAD
    git status --short
} > "${RUNS_DIR}/code/git_state.txt"

printf 'run_name\tmodel\taugmentation\tencoder_lr_scale\tfreeze_encoder\tseed\tjob_id\tlog\tmodel_dir\tresults_dir\n' > "${MANIFEST}"

for experiment in "${selected[@]}"; do
    IFS='|' read -r name model augm scale freeze <<< "${experiment}"
    run="${name}_seed${SEED}"
    vars="BATCH_ID=${BATCH_ID},RUN_NAME=${run},MODEL=${model},AUGM=${augm}"
    vars+=",ENCODER_LR_SCALE=${scale},FREEZE=${freeze},SEED=${SEED}"
    vars+=",EPOCHS=${EPOCHS},PATIENCE=${PATIENCE},LR=${LR}"
    job_id=$(sbatch --parsable \
        --job-name="${run}" \
        --output="${LOG_DIR}/${run}_%j.txt" \
        --export="ALL,${vars}" \
        run_pipeline.sh)
    job_id=${job_id%%;*}
    # The encoder settings do not apply to the U-Net, or the lr to a frozen encoder
    if [[ "${model}" != "echoclip_unet" ]]; then
        scale=-
        freeze=-
    elif [[ "${freeze}" == "1" ]]; then
        scale=-
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${run}" "${model}" "${augm}" "${scale}" "${freeze}" "${SEED}" "${job_id}" \
        "${LOG_DIR}/${run}_${job_id}.txt" "${RUNS_DIR}/${run}" \
        "${RESULTS_DIR}/${run}" >> "${MANIFEST}"
    echo "Submitted ${run} as job ${job_id}"
done

echo
echo "Batch:    ${BATCH_ID}"
echo "Overview: ${MANIFEST}"
echo "Logs:     ${LOG_DIR}/"
