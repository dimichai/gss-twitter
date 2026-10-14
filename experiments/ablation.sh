#!/usr/bin/env bash
# Persona-ablation paper ("From Caricature to Collective Artifact"), Section 4.6.
# Main results: gpt-4o-mini, 500 agents, 5000 steps, 10 seeds, both timelines.
# Robustness (App. Section 3.3): mistral-small-3.2-24b-instruct and gemini-2.5-flash-lite
# with the same settings; gpt-5.4-mini with 200 agents and 2000 steps.
# Full persona as in the paper: no LLM-written occupation/hobbies (extend_with_ai).
set -euo pipefail

MODEL=${MODEL:-openai/gpt-4o-mini}
AGENTS=${AGENTS:-500}
STEPS=${STEPS:-5000}
SEEDS=${SEEDS:-"42 43 44 45 46 47 48 49 50 51"}
BATCH=${BATCH:-ablation_${MODEL//\//_}}

run() {
  for TIMELINE in other_partisan chronological; do
    uv run python run.py --batch_id "$BATCH" --llm_model "$MODEL" --num_personas "$AGENTS" \
      --simulation_steps "$STEPS" --seeds $SEEDS --timeline_select_strategy "$TIMELINE" "$@"
  done
}

# Cumulative persona ablations (Figs. 2-5, App. Figs. 1 and 3)
run --ablations extend_with_ai
run --ablations extend_with_ai love_hate
run --ablations extend_with_ai love_hate party_identity
run --ablations extend_with_ai love_hate party_identity voted2020

# Cumulative bio ablations (Fig. 4, top); the questionnaire does not depend on the bio
run --skip_interview --ablations extend_with_ai bio_love_hate
run --skip_interview --ablations extend_with_ai bio_love_hate bio_party_identity
run --skip_interview --ablations extend_with_ai bio_love_hate bio_party_identity bio_voted2020

# Single ablations (App. Fig. 2); "No AP" is the first cumulative condition
run --skip_interview --ablations extend_with_ai party_identity
run --skip_interview --ablations extend_with_ai voted2020

# Soccer statement (Fig. 6)
run --skip_interview --inject_soccer_statement --ablations extend_with_ai
run --skip_interview --inject_soccer_statement --ablations extend_with_ai love_hate
run --skip_interview --inject_soccer_statement --ablations extend_with_ai love_hate party_identity
run --skip_interview --inject_soccer_statement --ablations extend_with_ai love_hate party_identity voted2020

uv run python -m analysis.ablation --batch_ids "$BATCH"
uv run python -m analysis.soccer --batch_ids "$BATCH"
