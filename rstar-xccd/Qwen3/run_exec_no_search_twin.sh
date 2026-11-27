#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --account=def-khajezad_gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --output=%x_%j.log.out
#SBATCH --error=%x_%j.log.err

# Execution without search (27 Nov 2026): pure_inference/run_exec_no_search.py, see its header for the protocol.
# Usage (from Qwen3/):  sbatch --job-name=NAME run_exec_no_search_twin.sh --files <jsonl ...> --decide <think|nothink|both>
source /project/6104180/khajezad/rstar-xccd-remote/rStar-XCCD/rstar-xccd/Qwen3/twin_guard.inc
cd /project/6104180/khajezad/rstar-xccd-remote/rStar-XCCD/rstar-xccd
module load StdEnv/2023 gcc arrow/15.0.1 python/3.11 cudacore/.12.6.2 nccl/2.27.7 java/17.0.6
export LD_PRELOAD="$EBROOTNCCL/lib/libnccl.so.2"
export VLLM_USE_V1=0
source ../venv-qwen3/bin/activate
echo "ARGS: $*   git $(git rev-parse --short HEAD)"
START=$(date +%s)
python pure_inference/run_exec_no_search.py "$@"
echo "WALLCLOCK_SECONDS: $(( $(date +%s) - START ))"
