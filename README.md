# gss-twitter

Code for two papers on how persona construction shapes outcomes in generative social simulation (GSS):

- **From Caricature to Collective Artifact: How Persona Construction Drives Polarization in Generative Social Simulations** (Michailidis, Törnberg, Santos). Ablates partisan statements from survey-based personas.
- **Semantic Priors or Social Dynamics? Explaining Polarization in LLM-Agent Social Networks** (AAMAS 2027). Replaces the political labels in personas, bios and news with obfuscated ones.

Both papers follow the same pipeline. Respondents of the 2020 American National Election Studies (ANES) become LLM personas. Each persona first answers a polarization questionnaire, then acts as an agent on a Twitter-like platform. There it reposts, posts about news, and follows other agents.

This repository is a rewrite of [cssmodels/prosocialinterventions](https://github.com/cssmodels/prosocialinterventions), the code of Larooij & Törnberg (2025), *Can we fix social media? Testing prosocial interventions using generative social simulation* ([arXiv:2508.03385](https://arxiv.org/abs/2508.03385)). The simulation and persona construction are theirs (MIT License, see `LICENSE`). Only what the two papers use is kept.

## Setup

1. Install [uv](https://docs.astral.sh/uv/), then run `uv sync`.
2. Copy `.env.example` to `.env` and add an [OpenRouter](https://openrouter.ai) key. Every LLM call goes through OpenRouter, so models are named by their OpenRouter id, e.g. `openai/gpt-4o-mini`.
3. Download the ANES 2020 CSV, and for the ablation paper the HuffPost news dataset, into `data/`. See [data/README.md](data/README.md).
4. Log in to [Weights & Biases](https://wandb.ai) (`uv run wandb login`). Every run and its results are stored there, and the analysis scripts read them back.

## How it works

`run.py` runs one condition (one set of ablations, or one obfuscation) for each given seed. Each seed is one wandb run, and runs that belong together share a `--batch_id`:

1. **Personas** (`gss/personas.py`). Samples respondents with replacement; the seed fixes which ones, so every condition with the same seed has the same respondents. Turns each respondent into a persona text, applying the `--ablations` and the `--obfuscation`. The LLM then adds an occupation and hobbies (unless `extend_with_ai` is ablated) and writes a public bio.
2. **Questionnaire** (`gss/questionnaire.py`). Feeling thermometers for both parties and both candidates, trait questions, and follow questions. Each question is a separate call.
3. **Simulation** (`gss/simulation.py`, metrics in `gss/metrics.py`). The agents act on the platform for `--simulation_steps` steps. The run logs the final network metrics and the follow network.

Every prompt is in `gss/prompts.py`, verbatim.

| `--ablations` token | Leaves out |
|---|---|
| `love_hate`, `party_identity`, `voted2020` | the love/hate lists (AP), party identification (PID), the 2020 vote (VB) |
| `bio_love_hate`, `bio_party_identity`, `bio_voted2020` | the same, from the public bio only: the persona keeps them, and the bio prompt asks to leave them out |
| `voted2020_year`, `state`, `problems`, `political_behaviour`, `leisure`, `age`, `ideology`, `religion` | single statements, see the persona template in the papers' appendices |
| `extend_with_ai`, `bio` | the LLM-written occupation/hobbies; the bio |

`--obfuscation` is one of `none`, `neutral`, `randomreal` (Unrelated), `nonce` and `randomnonce` (the second Nonce string set). `--include_group_context` names the two parties and their leaders in every system message.

## Reproducing the papers

`experiments/` has a script per paper with the settings of the paper. Model, number of agents, steps and seeds can be overridden through environment variables, e.g. `MODEL=google/gemini-2.5-flash-lite bash experiments/ablation.sh`. Each script ends by running the analysis, which writes its figures to `analysis/figs/`.

**Persona ablations** ([experiments/ablation.sh](experiments/ablation.sh))
- `analysis/ablation.py`: Figs. 2–5 and Appendix Figs. 1–3.
- `analysis/soccer.py`: Fig. 6.
- `analysis/dynamics.py`: actions, follows, E-I index and follow decisions over time, with a table of timescales; what agents said in the interview about following each party against what they did in the simulation; and the E-I index over time of all models in one figure.
- `analysis/ablation.py` also draws all models in one figure each: questionnaire gaps, network metrics, cross-party follows, what agents of all models said in the interview about following each party against what they did, and the bio-exposure comparison of [experiments/bio_exposure.sh](experiments/bio_exposure.sh).
- Settings: 500 agents, 5,000 steps, 10 seeds. gpt-5.4-mini runs with 200 agents and 2,000 steps.

**Label obfuscation** ([experiments/obfuscation.sh](experiments/obfuscation.sh))
- `analysis/obfuscation.py`: Figs. 2–4 and Appendix Figs. 1–2.
- Settings: 500 agents, 5,000 steps, 3 seeds per condition and Nonce set, seven models.
- The minimal-environment experiments of its Section 4 (resource allocation, discussion groups) are not part of this repository.

A single run, without logging, to try things out:

```bash
uv run run.py --batch_id test --num_personas 20 --simulation_steps 50 --no_log
```

## Cost

Each run makes 2 LLM calls per persona to build it (occupation/hobbies and bio) and 24 for the questionnaire. The simulation then makes 1–2 calls per step. Appendix Table 6 of the ablation paper lists the cost per run for its models.
