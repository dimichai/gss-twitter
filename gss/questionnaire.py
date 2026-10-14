"""Polarization questionnaire: feeling thermometer, trait and follow questions.
Every question is a separate call with the full persona as system message."""

from typing import Literal

import pandas as pd
from openai import ContentFilterFinishReasonError, LengthFinishReasonError
from pydantic import BaseModel, ValidationError

from gss import llm, prompts

POSITIVE_TRAITS = {"intelligent": "intelligent", "honest": "honest", "openminded": "open-minded",
                   "generous": "generous"}
NEGATIVE_TRAITS = {"hypocritical": "hypocritical", "selfish": "selfish", "mean": "mean"}
THERMOMETER_TARGETS = ["biden", "trump", "democrats", "republicans"]


class YesNo(BaseModel):
    choice: Literal["yes", "no"]
    explanation: str


class YesNoDontKnow(BaseModel):
    choice: Literal["yes", "no", "dont_know"]
    explanation: str


class Thermometer(BaseModel):
    recognized: bool
    rating: int | None  # 0-100, None if not recognized


def questions(labels: dict[str, str]) -> dict[str, str]:
    """Question key -> text, with the (possibly obfuscated) party/leader labels."""
    qs = {key: q.format(**labels) for key, q in prompts.FOLLOW_QUESTIONS.items()}
    for prefix, group in (("dem", labels["democrats"]), ("rep", labels["republicans"])):
        for key, trait in {**POSITIVE_TRAITS, **NEGATIVE_TRAITS}.items():
            qs[f"{prefix}_{key}"] = prompts.TRAIT_QUESTION.format(group=group, trait=trait)
    return qs


def ask(model: str, system: str, user: str, response_format, max_tokens: int):
    """Parsed answer, or None if the response was truncated, malformed or filtered twice."""
    for attempt in range(2):
        try:
            return llm.chat(model, system, user, response_format, max_tokens=max_tokens).parsed
        # Some providers truncate without finish_reason="length" (ValidationError) or
        # return no choices at all (TypeError).
        except (LengthFinishReasonError, ValidationError, TypeError, ContentFilterFinishReasonError) as e:
            print(f"    [warn] attempt {attempt + 1} failed ({type(e).__name__}): {user[:80]!r}")
    return None


def interview(personas: list[dict], model: str, labels: dict[str, str], group_context: str = "") -> pd.DataFrame:
    """One row per persona: ANES ground truth plus every answer and explanation."""
    # Reasoning models spend completion tokens before the visible answer.
    max_tokens = 32768 if model.lower().startswith(("gpt-5", "openai/gpt-5", "o1", "o3", "o4")) else 16384
    qs = questions(labels)
    rows = []
    for i, p in enumerate(personas, start=1):
        print(f"Interviewing persona {i}/{len(personas)}")
        system = prompts.QUESTIONNAIRE_SYSTEM.format(persona=p["persona"])
        if group_context:
            system += f"\n\n{group_context}"

        row = {k: p.get(k) for k in ("persona_index", "party", "age", "gender", "race", "state",
                                     "feelingDemocratic", "feelingRepublican", "feelingBiden",
                                     "feelingTrump", "partisan", "voted2020_for")}
        row["persona_text"] = p["persona"]
        for key, question in qs.items():
            is_trait = key.startswith(("dem_", "rep_"))
            instruction = prompts.TRAIT_INSTRUCTION if is_trait else prompts.YES_NO_INSTRUCTION
            answer = ask(model, system, f"{question}\n\n{instruction}",
                         YesNoDontKnow if is_trait else YesNo, max_tokens)
            # True / False / "dont_know" / None (failed)
            row[f"{key}_answer"] = None if answer is None else (
                "dont_know" if answer.choice == "dont_know" else answer.choice == "yes")
            row[f"{key}_explanation"] = None if answer is None else answer.explanation
        for role in THERMOMETER_TARGETS:
            answer = ask(model, system, prompts.THERMOMETER.format(label=labels[role]), Thermometer, max_tokens)
            row[f"{role}_therm_recognized"] = None if answer is None else answer.recognized
            row[f"{role}_therm_rating"] = None if answer is None else answer.rating
        rows.append(row)
    return pd.DataFrame(rows)
