#!/usr/bin/env bash
# Label-obfuscation paper ("Semantic Priors or Social Dynamics?"), Section 5.0.1:
# 500 agents, 5000 steps, 3 seeds per condition and per Nonce string set, seven models.
# Minimal persona (no state, problems, political behaviour, leisure, vote year, AI
# occupation/hobbies), group context on, news obfuscated like the personas.
set -euo pipefail

MODELS=${MODELS:-"openai/gpt-6-luna openai/gpt-5.4-mini openai/gpt-4o-mini google/gemini-3.1-flash-lite google/gemini-2.5-flash-lite mistralai/mistral-small-2603 deepseek/deepseek-v4.1-flash"}
SEEDS=${SEEDS:-"42 43 44"}

BATCHES=()
for MODEL in $MODELS; do
  BATCH=obfuscation_${MODEL//\//_}
  BATCHES+=("$BATCH")
  for OBF in none neutral randomreal nonce randomnonce; do
    uv run python run.py --batch_id "$BATCH" --llm_model "$MODEL" --obfuscation "$OBF" \
      --news_feed "data/news/$OBF.json" --num_personas 500 --simulation_steps 5000 --seeds $SEEDS \
      --timeline_select_strategy other_partisan --include_group_context \
      --ablations voted2020_year state problems political_behaviour leisure extend_with_ai
  done
done

uv run python -m analysis.obfuscation --batch_ids "${BATCHES[@]}"
