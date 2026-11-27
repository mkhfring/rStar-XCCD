#!/bin/bash
# Detailed plan WP1 (27 Nov 2026): PolyHuman harness-off ablation and extra runs of the frozen harness configuration.
# Guarded pairs as in submit_m2_m3.sh. Resume a timed-out run only under the account that started it.
set -euo pipefail
R=/project/6104180/khajezad/rstar-xccd-remote/rStar-XCCD/rstar-xccd
Q="$R/Qwen3"; LOG="$Q/m2_m3_submitted_jobs.tsv"; DRY="${DRY_RUN:-0}"
twin() {
  local NAME="$1"; shift
  local OPTS=(); while [ "$1" != "--" ]; do OPTS+=("$1"); shift; done; shift
  local a n id ids=()
  for a in def-khajezad_gpu def-fard_gpu; do
    n="$NAME"; [ "$a" = def-fard_gpu ] && n="$NAME-fard"
    if [ "$DRY" = 1 ]; then echo "DRY sbatch --account=$a --job-name=$n ${OPTS[*]} $*"; id=0
    else id=$(cd "$Q" && sbatch --parsable --account="$a" --job-name="$n" "${OPTS[@]}" "$@"); id="${id%%;*}"; fi
    ids+=("$id")
  done
  [ "$DRY" = 1 ] || printf '%s\t%s\t%s\t%s\n' "$(date -Iseconds)" "$NAME" "${ids[*]}" "$*" >> "$LOG"
  echo "submitted $NAME ${ids[*]}"
}
cd "$R"
# seeded copies of the frozen configuration (as the SCB seed runs: one added line)
for spec in "java 2" "rust 2" "rust 3"; do
  set -- $spec; L=$1; S=$2
  dst=config/qwen3_4b_stepb_ext_${L}_it8_v3_seed${S}_1gpu.yaml
  if [ ! -e "$dst" ] && [ "$DRY" != 1 ]; then
    { echo "# RUN ${S} of the frozen harness configuration (27 Nov 2026): = qwen3_4b_stepb_ext_${L}_it8_v3_1gpu.yaml with seed ${S}."; cat config/qwen3_4b_stepb_ext_${L}_it8_v3_1gpu.yaml; echo "seed: ${S}"; } > "$dst"
  fi
done
PH=eval_data/e16a/polyhuman_python_java.jsonl
# WP1.1 PolyHuman, harness-side execution OFF, 8 rollouts (post-hoc ablation)
twin q3-4b-polyhuman-noharness-it8v3 --time=26:00:00 -- run_scb_search_twin.sh $PH config/qwen3_4b_m2_noharness_java_it8_v3_1gpu.yaml polyhuman-m2-noharness-it8v3
# WP1.3 second run of the frozen configuration on PolyHuman; runs 2 and 3 on the Rust locked set
twin q3-4b-polyhuman-ext-it8v3-s2 --time=26:00:00 -- run_scb_search_twin.sh $PH config/qwen3_4b_stepb_ext_java_it8_v3_seed2_1gpu.yaml polyhuman-ext-it8v3-s2
for S in 2 3; do
  twin q3-4b-hard-locked-ext-it8v3-rust-s$S --time=05:00:00 -- run_scb_search_twin.sh eval_data/e16a/hardeval_python_rust_codenet.jsonl config/qwen3_4b_stepb_ext_rust_it8_v3_seed${S}_1gpu.yaml hard-locked-ext-it8v3-s$S
done
