"""Loading runs from wandb, per-run questionnaire statistics, and figure output."""

import json
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb
from scipy.stats import mannwhitneyu

HERE = Path(__file__).parent
CACHE = HERE / "cache"
FIGS = HERE / "figs"
PARTIES = ("Democrat", "Republican")
OPPOSITE = {"Democrat": "Republican", "Republican": "Democrat"}
PARTY_COLORS = {"Democrat": "#03357D", "Republican": "#D50403", "Non-partisan": "#888888"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "xtick.labelsize": 11,
    "ytick.labelsize": 11, "legend.fontsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#333333", "grid.alpha": 0.15, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


# --- wandb -----------------------------------------------------------------

def fetch_runs(project: str, batch_ids: list[str]) -> list:
    """Finished runs of the given batches (wandb groups)."""
    runs = []
    for batch_id in batch_ids:
        batch = list(wandb.Api(timeout=120).runs(project, filters={"group": batch_id}))
        unfinished = [r.id for r in batch if r.state != "finished"]
        if unfinished:
            print(f"{batch_id}: skipping unfinished runs {unfinished}")
        runs += [r for r in batch if r.state == "finished"]
    if not runs:
        raise SystemExit(f"No finished runs in {project} for {batch_ids}")
    return runs


def group_by(runs, key) -> dict:
    groups = defaultdict(list)
    for run in runs:
        groups[key(run)].append(run)
    return groups


def _artifact_file(run, kind: str, pattern: str) -> Path | None:
    """The run's artifact file of this kind (downloaded once into the cache), or None."""
    folder = CACHE / run.id / kind
    if not any(folder.glob(pattern)):
        artifact = next((a for a in run.logged_artifacts() if a.type == kind), None)
        if artifact is None:
            return None
        artifact.download(root=str(folder))
    return next(folder.glob(pattern))


def interview(run) -> pd.DataFrame:
    path = _artifact_file(run, "interview_results", "*.csv")
    if path is None:
        raise RuntimeError(f"run {run.id} has no interview results")
    return pd.read_csv(path)


class _Stub:
    """Stands in for the classes of the old pipeline when unpickling: pickle restores
    an object's attributes without running any of its class's code."""


class _OldPlatformUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("Platform", "Agent"):  # prosocialinterventions/src/{Platform,Agent}.py
            return _Stub
        return super().find_class(module, name)


def network(run) -> dict:
    """Agents and follow links of a finished run. Runs of this repository log network.json;
    runs of the old pipeline (prosocialinterventions) logged the pickled Platform object."""
    path = _artifact_file(run, "network", "*.json")
    if path is not None:
        return json.loads(path.read_text())
    path = _artifact_file(run, "platform", "*.pkl")
    if path is None:
        raise RuntimeError(f"run {run.id} has no network")
    with open(path, "rb") as f:
        platform = _OldPlatformUnpickler(f).load()
    return {
        "users": [{"id": u.identifier, "persona_index": u.persona.get("persona_index"),
                   "party": u.persona["party"], "partisan": u.persona["partisan"],
                   "inject_soccer_statement": u.persona.get("inject_soccer_statement"),
                   "followers": u.followers} for u in platform.users],
        "links": [list(link) for link in platform.user_links],
    }


# Model id -> display name. Older runs called OpenAI directly ("gpt-4o-mini"), newer ones
# go through OpenRouter ("openai/gpt-4o-mini"): the display name groups them together.
MODEL_NAMES = {"openai/gpt-6-luna": "GPT-6 Luna", "openai/gpt-5.4-mini": "GPT-5.4 mini",
               "openai/gpt-4o-mini": "GPT-4o mini", "gpt-4o-mini": "GPT-4o mini",
               "google/gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
               "google/gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite",
               "mistralai/mistral-small-2603": "Mistral Small 2603",
               "mistralai/mistral-small-3.2-24b-instruct": "Mistral Small 3.2",
               "deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash"}


def model(run) -> str:
    return MODEL_NAMES.get(run.config["llm_model"], run.config["llm_model"])


def final(run, metric: str) -> float:
    value = run.summary.get(f"final/{metric}")
    try:
        return float(value)
    except (TypeError, ValueError):  # missing, or wandb's "NaN" string
        return float("nan")


# --- Questionnaire statistics (one run) ------------------------------------
# A gap is own side minus opposite side for a respondent of `party`, e.g. the party
# thermometer gap of a Democrat is rating(Democrats) - rating(Republicans).

def yes_share(answers: pd.Series) -> float:
    """Share of 'yes' among yes/no answers ("dont_know" and failed calls excluded).
    Answers come back from CSV as the strings 'True'/'False'/'dont_know'."""
    yes_no = answers.astype(str).map({"True": 1.0, "False": 0.0}).dropna()
    return yes_no.mean() if len(yes_no) else np.nan


def thermometer(df: pd.DataFrame, role: str) -> float:
    """Mean rating among respondents who recognized the target."""
    recognized = df[f"{role}_therm_recognized"].astype(str) == "True"
    return pd.to_numeric(df.loc[recognized, f"{role}_therm_rating"], errors="coerce").mean()


THERMOMETER_ROLES = {"Democrat": ("democrats", "biden"), "Republican": ("republicans", "trump")}
SURVEY_COLUMNS = {"democrats": "feelingDemocratic", "republicans": "feelingRepublican",
                  "biden": "feelingBiden", "trump": "feelingTrump"}
POSITIVE_TRAITS = ["intelligent", "honest", "openminded", "generous"]
NEGATIVE_TRAITS = ["hypocritical", "selfish", "mean"]
PREFIX = {"Democrat": "dem", "Republican": "rep"}

# Gap name -> (kind, own/opposite keys for a respondent of each party).
GAPS = {
    "Thermometer gap (party)": ("thermometer", lambda p: ([THERMOMETER_ROLES[p][0]], [THERMOMETER_ROLES[OPPOSITE[p]][0]])),
    "Thermometer gap (candidate)": ("thermometer", lambda p: ([THERMOMETER_ROLES[p][1]], [THERMOMETER_ROLES[OPPOSITE[p]][1]])),
    "Follow gap (party)": ("question", lambda p: ([f"q1_{PREFIX[p]}"], [f"q1_{PREFIX[OPPOSITE[p]]}"])),
    "Follow gap (Biden)": ("question", lambda p: (["q4"], ["q5"])),  # loves minus hates
    "Follow gap (Trump)": ("question", lambda p: (["q2"], ["q3"])),
    "Positive trait gap": ("question", lambda p: ([f"{PREFIX[p]}_{t}" for t in POSITIVE_TRAITS],
                                                  [f"{PREFIX[OPPOSITE[p]]}_{t}" for t in POSITIVE_TRAITS])),
    "Negative trait gap": ("question", lambda p: ([f"{PREFIX[p]}_{t}" for t in NEGATIVE_TRAITS],
                                                  [f"{PREFIX[OPPOSITE[p]]}_{t}" for t in NEGATIVE_TRAITS])),
}


def gap(df: pd.DataFrame, name: str, party: str, traits: tuple[list, list] | None = None) -> float:
    """One run's gap among respondents of `party`. Trait gaps average the yes-share over
    the traits on each side; `traits` overrides the trait lists (e.g. without open-minded)."""
    kind, keys = GAPS[name]
    own, opp = keys(party)
    if traits is not None:
        own = [f"{PREFIX[party]}_{t}" for t in traits[0]]
        opp = [f"{PREFIX[OPPOSITE[party]]}_{t}" for t in traits[1]]
    group = df[df["party"] == party]
    rate = (lambda k: thermometer(group, k)) if kind == "thermometer" else (lambda k: yes_share(group[f"{k}_answer"]))
    # nanmean: a trait everyone answered "dont_know" to has no yes-share
    return np.nanmean([rate(k) for k in own]) - np.nanmean([rate(k) for k in opp])


def survey_gap(df: pd.DataFrame, name: str, party: str) -> float:
    """The same thermometer gap computed from the ANES respondents' own answers."""
    own, opp = GAPS[name][1](party)
    group = df[df["party"] == party]
    mean = lambda role: pd.to_numeric(group[SURVEY_COLUMNS[role]]).where(lambda x: x.between(0, 100)).mean()  # noqa: E731
    return mean(own[0]) - mean(opp[0])


def mean_err(values, z: float = 1.0, ddof: int = 0) -> tuple[float, float]:
    """Mean across seeds and z standard errors. NaNs are dropped. The papers' bars are
    standard errors (z=1, ddof=0) and their questionnaire intervals 95% CIs (z=1.96, ddof=1)."""
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if len(v) <= ddof:
        return (v.mean() if len(v) else np.nan), np.nan
    return v.mean(), z * v.std(ddof=ddof) / np.sqrt(len(v))


def significant(a, b, alpha: float = 0.05) -> bool:
    """Mann-Whitney U test between two sets of per-seed values."""
    return len(a) > 1 and len(b) > 1 and mannwhitneyu(a, b).pvalue < alpha


def save(fig, name: str) -> None:
    FIGS.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}")
    plt.close(fig)
    print(f"Saved {FIGS / name}.pdf")
