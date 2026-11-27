#!/bin/bash
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --account=def-khajezad_gpu
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=128G
#SBATCH --output=Qwen3/%x_%j.log.out
#SBATCH --error=Qwen3/%x_%j.log.err
# Twin guard (both GPU accounts; see twin_guard.inc)
source /project/6104180/khajezad/rstar-xccd-remote/rStar-XCCD/rstar-xccd/Qwen3/twin_guard.inc
# M3 (claude_fable_MINIMAL_ONE_WEEK_PLAN_2026-11-26.md): literature prompts on the same-task sets.
# Runs pure_inference/run_clccd_paper_prompts.py once per set in $SETS (default: "hardeval polyhuman"):
#   hard       development hard-negative set (250 pairs per language)
#   hardeval   LOCKED CodeNet sets (Java 375, Rust 90)
#   polyhuman  LOCKED PolyHuman set (Java 750)
# All other arguments are passed through, as in run_litprompts_1gpu_twin.sh (same commands as the
# lit-*-locked and lit-*-polyhuman jobs of October). Submit from the rstar-xccd directory.
cd /project/6104180/khajezad/rstar-xccd-remote/rStar-XCCD/rstar-xccd
module load StdEnv/2023 gcc arrow/15.0.1 python/3.11 cudacore/.12.6.2 nccl/2.27.7
export LD_PRELOAD="$EBROOTNCCL/lib/libnccl.so.2"
export VLLM_USE_V1=0
source ../venv-qwen3/bin/activate
echo "ARGS: $*   SETS: ${SETS:-hardeval polyhuman}"
START=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for S in ${SETS:-hardeval polyhuman}; do
  case "$S" in
    test|hard|hardeval) python pure_inference/run_clccd_paper_prompts.py --split "$S" "$@" ;;
    hardeval2)     python pure_inference/run_clccd_paper_prompts.py --datasets rust --datafile 'eval_data/e16a/hardeval2_python_{L}_codenet.jsonl' "$@" ;;
    polyhuman)     python pure_inference/run_clccd_paper_prompts.py --datasets java --datafile 'eval_data/e16a/polyhuman_python_{L}.jsonl' "$@" ;;
    *) echo "unknown set $S"; exit 2 ;;
  esac
  echo "SET_DONE $S after $(( $(date +%s) - START )) s"
done
echo "WALLCLOCK_SECONDS: $(( $(date +%s) - START ))"
