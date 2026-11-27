#!/bin/bash
# M2 and M3 of claude_fable_MINIMAL_ONE_WEEK_PLAN_2026-11-26.md (SCB paper), submitted 26 Nov 2026.
# Every job is queued twice (def-khajezad_gpu as NAME, def-fard_gpu as NAME-fard); twin_guard.inc lets the
# first copy run and cancels the other. Job ids are appended to Qwen3/m2_m3_submitted_jobs.tsv.
#   DRY_RUN=1 Qwen3/submit_m2_m3.sh   print the sbatch commands only
set -euo pipefail
R=/project/6104180/khajezad/rstar-xccd-remote/rStar-XCCD/rstar-xccd
DRY="${DRY_RUN:-0}"
LOG="$R/Qwen3/m2_m3_submitted_jobs.tsv"

twin() {  # twin <dir to submit from> <name> [sbatch options] -- <script> [args]
  local DIR="$1" NAME="$2"; shift 2
  local OPTS=(); while [ "$1" != "--" ]; do OPTS+=("$1"); shift; done; shift
  local a n id ids=()
  for a in def-khajezad_gpu def-fard_gpu; do
    n="$NAME"; [ "$a" = def-fard_gpu ] && n="$NAME-fard"
    if [ "$DRY" = 1 ]; then
      echo "DRY (cd $DIR) SETS=${SETS:-} sbatch --account=$a --job-name=$n ${OPTS[*]} $*"; id=0
    else
      id=$(cd "$DIR" && sbatch --parsable --account="$a" --job-name="$n" "${OPTS[@]}" "$@"); id="${id%%;*}"
    fi
    ids+=("$id")
  done
  [ "$DRY" = 1 ] || printf '%s\t%s\t%s\t%s\n' "$(date -Iseconds)" "$NAME" "${ids[*]}" "$*" >> "$LOG"
  echo "submitted $NAME ${ids[*]}"
}

# ---------------- M2: harness ablation on the locked CodeNet sets (post-hoc; one factor changed per run)
#   A  harness-side execution OFF (auto_code2 False), 8 rollouts, revised examples, v3 scores
#   B  harness-side execution ON, 2 rollouts, revised examples, v3 scores
Q="$R/Qwen3"
twin "$Q" q3-4b-m2-noharness-it8v3-java --time=10:00:00 -- run_m2_locked_ablation.sh java config/qwen3_4b_m2_noharness_java_it8_v3_1gpu.yaml hard-locked-m2-noharness-it8v3
twin "$Q" q3-4b-m2-noharness-it8v3-rust --time=05:00:00 -- run_m2_locked_ablation.sh rust config/qwen3_4b_m2_noharness_rust_it8_v3_1gpu.yaml hard-locked-m2-noharness-it8v3
twin "$Q" q3-4b-m2-ext-it2v3-java --time=05:00:00 -- run_m2_locked_ablation.sh java config/qwen3_4b_stepb_ext_java_it2_v3_1gpu.yaml hard-locked-m2-ext-it2v3
twin "$Q" q3-4b-m2-ext-it2v3-rust --time=03:00:00 -- run_m2_locked_ablation.sh rust config/qwen3_4b_stepb_ext_rust_it2_v3_1gpu.yaml hard-locked-m2-ext-it2v3

# ---------------- M3: literature prompts on the locked CodeNet sets and PolyHuman
W=Qwen3/run_litprompts_sametask_twin.sh
THINK=(--enable_thinking --max_tokens 8192 --max_model_len 32768 --temperature 0.6 --top_p 0.95 --top_k 20)
# M3a: more models, seed 1, the same commands as their CLCCD test runs
twin "$R" lit-q3-8b-think-sametask  --time=04:00:00 -- $W --model_dir Qwen3-8B --prompts sp2 "${THINK[@]}" --seed 1
twin "$R" lit-q3-14b-think-sametask --time=05:00:00 --gres=gpu:a100:2 --mem=192G -- $W --model_dir Qwen3-14B --prompts sp2 "${THINK[@]}" --tp 2 --seed 1
twin "$R" lit-q3-32b-think-sametask --time=05:00:00 --gres=gpu:a100:4 --mem=320G -- $W --model_dir Qwen3-32B --prompts sp2 "${THINK[@]}" --tp 4 --seed 1
twin "$R" lit-q3-4b-nothink-sametask --time=02:00:00 -- $W --model_dir Qwen3-4B --prompts sp1 sp2 --seed 1
twin "$R" lit-mistral7b-sametask     --time=02:00:00 -- $W --model_dir Mistral-7B-Instruct-v0.3 --prompts sp1 sp2 --seed 1
twin "$R" lit-qcoder7b-sametask      --time=02:00:00 -- $W --model_dir Qwen2.5-Coder-7B-Instruct --prompts sp1 sp2 --seed 1
twin "$R" lit-dscv2lite-sametask     --time=03:00:00 --gres=gpu:a100:2 --mem=192G -- $W --model_dir DeepSeek-Coder-V2-Lite-Instruct --max_model_len 16384 --prompts sp1 sp2 --tp 2 --seed 1
# M3b: eight thinking samples per pair (same sampling budget as the eight-rollout search). The vote rule is
# chosen on the development hard set ("hard") before the locked outputs are scored.
SETS="hard hardeval polyhuman" twin "$R" lit-q3-4b-think-n8-sametask --time=12:00:00 --export=ALL,SETS="hard hardeval polyhuman" -- $W --model_dir Qwen3-4B --prompts sp2 "${THINK[@]}" --n_samples 8 --seed 1
# M3c: seeds 2 and 3 for the two baselines of the locked-set table
for s in 2 3; do
  twin "$R" lit-q3-4b-think-sametask-s$s --time=02:00:00 -- $W --model_dir Qwen3-4B --prompts sp2 "${THINK[@]}" --seed $s
  twin "$R" lit-phi4-sametask-s$s --time=02:00:00 --gres=gpu:a100:2 -- $W --model_dir phi-4 --tp 2 --prompts sp2 --seed $s
done
