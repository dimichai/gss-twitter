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
# Main-text figures follow Nature's figure guide: 183 mm wide, 5-7 pt Arial, thin strokes.
# Use as a decorator: @plt.rc_context(c.NATURE)
NATURE = {
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6.5, "axes.linewidth": 0.5, "axes.edgecolor": "#222222", "text.color": "#222222",
    "axes.labelcolor": "#222222", "xtick.color": "#222222", "ytick.color": "#222222",
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.titlepad": 4, "axes.labelpad": 3,
    "lines.linewidth": 1.0, "lines.markersize": 3.5, "errorbar.capsize": 0, "axes.grid": False,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.4,
    "savefig.dpi": 600, "savefig.pad_inches": 0.02,
}
WIDTH = 183 / 25.4  # Nature double column, inches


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


def add_run_args(parser) -> None:
    parser.add_argument("--batch_ids", nargs="+", required=True, help="batches (wandb groups) to analyse")
    parser.add_argument("--wandb_project", default="persona-simulation")
    parser.add_argument("--figs_dir", default=None, help=f"where figures go (default {FIGS})")


def load_runs(args) -> list:
    """Runs selected by add_run_args' arguments; also sets the figure directory."""
    global FIGS
    if args.figs_dir:
        FIGS = Path(args.figs_dir)
    return fetch_runs(args.wandb_project, args.batch_ids)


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


def _old_platform(run):
    """The pickled Platform of an old-pipeline run, or None."""
    path = _artifact_file(run, "platform", "*.pkl")
    if path is None:
        return None
    with open(path, "rb") as f:
        return _OldPlatformUnpickler(f).load()


def _new_network(run) -> dict | None:
    path = _artifact_file(run, "network", "*.json")
    return json.loads(path.read_text()) if path is not None else None


def network(run) -> dict:
    """Agents and follow links of a finished run. Runs of this repository log network.json;
    runs of the old pipeline (prosocialinterventions) logged the pickled Platform object."""
    net = _new_network(run)
    if net is not None:
        return net
    platform = _old_platform(run)
    if platform is None:
        raise RuntimeError(f"run {run.id} has no network")
    return {
        "users": [{"id": u.identifier, "persona_index": u.persona.get("persona_index"),
                   "party": u.persona["party"], "partisan": u.persona["partisan"],
                   "inject_soccer_statement": u.persona.get("inject_soccer_statement"),
                   "followers": u.followers} for u in platform.users],
        "links": [list(link) for link in platform.user_links],
    }


def activity(run) -> dict:
    """What happened at each step of a run, in the same form for old and new runs:
      party           agent id (as a string: JSON keys) -> party
      actions         [{"step", "agent", "option"}], one per step, option -1 = invalid
      link_steps      step at which each follow link was made, in link order
      links           [(follower, followed)]
      follow_decisions [{"step", "follower", "author", "yes"}], one per repost of an author
                      the agent did not follow yet. Old runs did not log the answer, so
                      there "yes" means a link was made at that step.
      posts           [{"author", "step", "content", "category", "reposts"}], original posts only
    Results are cached as JSON next to the downloaded artifact."""
    cached = CACHE / run.id / "activity.json"
    if cached.exists():
        return json.loads(cached.read_text())
    net = _new_network(run)
    if net is not None and "actions" in net:
        out = {"party": {u["id"]: u["party"] for u in net["users"]}, "actions": net["actions"],
               "link_steps": net["link_steps"], "links": net["links"], "posts": net["posts"],
               "follow_decisions": [{k: d[k] for k in ("step", "follower", "author", "yes")}
                                    for d in net["follow_decisions"] if not d["already"]]}
    else:
        platform = _old_platform(run)
        if platform is None:
            raise RuntimeError(f"run {run.id} has no step-level data (a new run from before activity logging?)")
        out = _old_activity(platform)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(out))
    return json.loads(cached.read_text())  # same int->str key conversion as the cached path


def _old_activity(platform) -> dict:
    """activity() for an old-pipeline Platform. Its action log has one entry per step,
    except that an invalid option was logged twice (failed, then "successful"); its
    network snapshots (one per step) date each link."""
    actions = [a for a in platform.actions if not (a["success"] and a["action"] not in (1, 2, 3))]
    steps = len(platform.network_snapshots)
    if len(actions) != steps:
        print(f"warning: {len(actions)} actions for {steps} steps; steps of actions may be off")
    # user_links only grows, so link k was made at the first step with more than k links.
    counts = np.array([len(s["connections"]) for s in platform.network_snapshots])
    link_steps = (np.searchsorted(counts, np.arange(len(platform.user_links)), side="right") + 1).tolist()
    new_link_at = {(int(a), int(b)): step for (a, b), step in zip(platform.user_links, link_steps)}

    out_actions, decisions, post_steps = [], [], []
    for step, a in enumerate(actions, start=1):
        valid = a["success"] and a["action"] in (1, 2, 3)
        out_actions.append({"step": step, "agent": a["user_id"], "option": a["action"] if valid else -1})
        if valid and a["action"] == 2:
            post_steps.append(step)
        if valid and a["action"] == 1:
            author = platform.posts[int(a["content"]) - 1]["post_content"].author.identifier
            made = new_link_at.get((a["user_id"], author))
            if made is None or made >= step:  # not followed before this step
                decisions.append({"step": step, "follower": a["user_id"], "author": author, "yes": made == step})
    return {
        "party": {u.identifier: u.persona["party"] for u in platform.users},
        "actions": out_actions,
        "link_steps": link_steps,
        "links": [list(link) for link in platform.user_links],
        "follow_decisions": decisions,
        "posts": [{"author": p.author.identifier, "step": s, "content": p.content,
                   "category": getattr(p, "news_category", None), "reposts": p.reposts}  # older runs: no category
                  for p, s in zip(platform.raw_posts, post_steps)],
    }


def flags(run) -> tuple:
    """Simulation flags beyond the persona ablations; old runs have none of the newer keys."""
    return tuple(k for k in ("bio_in_timeline", "persona_from_bio", "hide_own_persona", "hide_target_bio",
                             "hide_news_category", "include_group_context", "inject_soccer_statement")
                 if run.config.get(k))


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
    """Mean rating among respondents who recognized the target. Ratings outside 0-100
    (a few models sometimes answer e.g. 3543) are invalid answers and dropped."""
    recognized = df[f"{role}_therm_recognized"].astype(str) == "True"
    ratings = pd.to_numeric(df.loc[recognized, f"{role}_therm_rating"], errors="coerce")
    return ratings[ratings.between(0, 100)].mean()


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


def stated_follow(run) -> dict:
    """Said: interview yes-share of partisans to "Would you follow someone who is a member
    of <party>?", for their own ("same") and the other ("cross") party."""
    df = interview(run)
    answers = {kind: [] for kind in ("same", "cross")}
    for party in PARTIES:
        group = df[df["party"] == party]
        answers["same"].append(group[f"q1_{PREFIX[party]}_answer"])
        answers["cross"].append(group[f"q1_{PREFIX[OPPOSITE[party]]}_answer"])
    return {kind: yes_share(pd.concat(a)) for kind, a in answers.items()}


def did_follow(run, last: int = 500) -> dict:
    """Did: share of the simulation's follow decisions of partisans that said yes, to their
    own ("same") and the other ("cross") party, over the last `last` steps."""
    act = activity(run)
    start = int(run.config["simulation_steps"]) - last
    yes = {"same": [], "cross": []}
    for d in act["follow_decisions"]:
        follower, author = act["party"].get(str(d["follower"])), act["party"].get(str(d["author"]))
        if d["step"] > start and follower in PARTIES and author in PARTIES:
            yes["same" if follower == author else "cross"].append(d["yes"])
    return {kind: np.mean(v) if v else np.nan for kind, v in yes.items()}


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
