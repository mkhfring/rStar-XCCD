#!/bin/bash
#SBATCH --time=10:00:00
#SBATCH --ntasks=1
#SBATCH --account=def-khajezad_gpu
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=128G
#SBATCH --output=%x_%j.log.out
#SBATCH --error=%x_%j.log.err

# Generic search launcher for the same-task sets (27 Nov 2026): any data file, config and branch (output tag).
# configuration (hard-locked-ext-it8v3) on the LOCKED CodeNet sets. Post-hoc runs: the locked sets were
# already used once; nothing is selected on these results.
# Usage (from Qwen3/):  sbatch --job-name=NAME run_scb_search_twin.sh <data file .jsonl> <config yaml> <branch>
# Same environment, model, data file and command as run_confirm_hard-locked-ext-it8v3_<lang>_qwen3_4b_1gpu.sh;
# only the config and the branch (output tag) differ.
# Resume: resubmit unchanged UNDER THE SAME ACCOUNT (the output file name contains the account).

# Twin guard (both GPU accounts; see twin_guard.inc)
source /project/6104180/khajezad/rstar-xccd-remote/rStar-XCCD/rstar-xccd/Qwen3/twin_guard.inc

cd /project/6104180/khajezad/rstar-xccd-remote/rStar-XCCD/rstar-xccd
QAF="${1:?data file}"; CFG="${2:?config}"; BRANCH="${3:?branch}"
[ -f "$QAF" ] || { echo "missing $QAF"; exit 2; }
[ -f "$CFG" ] || { echo "missing $CFG"; exit 2; }

echo "Running SLURM job script: $0 $*"
echo "Git branch: $(git -C .. rev-parse --abbrev-ref HEAD) @ $(git -C .. rev-parse --short HEAD)"

module load StdEnv/2023 gcc arrow/15.0.1 python/3.11 cudacore/.12.6.2 nccl/2.27.7 java/17.0.6
export LD_PRELOAD="$EBROOTNCCL/lib/libnccl.so.2"
export VLLM_USE_V1=0
source ../venv-qwen3/bin/activate

MODEL="models/Qwen3-4B"

START=$(date +%s)
python main.py \
  --qaf "$QAF" \
  --custom_cfg "$CFG" \
  --model_dir "$MODEL" \
  --branch "$BRANCH"
echo "WALLCLOCK_SECONDS: $(( $(date +%s) - START ))"
