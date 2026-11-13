#!/usr/bin/env bash
# Persona-ablation paper: does the bio ablation matter more when agents see bios more often?
# Same settings as experiments/ablation.sh. The usual exposure (bios only in follow decisions)
# is the bio chain of experiments/ablation.sh, so run that first; the analysis reads both batches.
set -euo pipefail

MODEL=${MODEL:-openai/gpt-4o-mini}
AGENTS=${AGENTS:-500}
STEPS=${STEPS:-5000}
SEEDS=${SEEDS:-"42 43 44 45 46 47 48 49 50 51"}
BATCH=${BATCH:-bio_exposure_${MODEL//\//_}}
ABLATION_BATCH=${ABLATION_BATCH:-ablation_${MODEL//\//_}}

run() {
  uv run python run.py --batch_id "$BATCH" --llm_model "$MODEL" --num_personas "$AGENTS" \
    --simulation_steps "$STEPS" --seeds $SEEDS --timeline_select_strategy other_partisan --skip_interview "$@"
}

# Bios shown on every timeline post: full bio vs. bio without AP, PID and VB
run --bio_in_timeline --ablations extend_with_ai
run --bio_in_timeline --ablations extend_with_ai bio_love_hate bio_party_identity bio_voted2020

# Optional: the agent's own bio replaces its persona
if [[ "${OWN_BIO:-0}" == 1 ]]; then
  run --persona_from_bio --ablations extend_with_ai
  run --persona_from_bio --ablations extend_with_ai bio_love_hate bio_party_identity bio_voted2020
fi

uv run python -m analysis.ablation --batch_ids "$ABLATION_BATCH" "$BATCH"
