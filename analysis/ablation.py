"""Figures of the persona-ablation paper ("From Caricature to Collective Artifact").

    uv run analysis/ablation.py --batch_ids <batch> [<batch> ...]

Reads every finished run of the given batches (see experiments/ablation.sh) and makes
one set of figures per (model, timeline) found in them:
  Fig. 2         thermometer and trait gaps          <model>_<timeline>_gaps
  Fig. 3         follow gaps                         <model>_<timeline>_follow_gaps
  Fig. 4, A.3    network metrics, bio and persona    <model>_<timeline>_network_metrics
  Fig. 5         cross-party follows                 <model>_<timeline>_cross_party_follows
  Fig. A.1       follow networks (first seed)        <model>_<timeline>_networks
  Fig. A.2       single-ablation effects             <model>_<timeline>_single_ablations
  Fig. 4, all models: one thin bar per model         all_models_<timeline>_network_metrics
  Said vs. did, all models (interviewed runs)        all_models_<timeline>_say_do
  Questionnaire gaps, all models (interviewed runs)  all_models_<timeline>_questionnaire
  Cross-party follows, all models                    all_models_<timeline>_cross_party_follows
  Bio exposure (experiments/bio_exposure.sh)         <model>_<timeline>_bio_exposure
Error bars: 95% CIs across seeds (questionnaire, Fig. 5) and standard errors (Fig. 4, A.2).
"""

import argparse

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np

import common as c

LABELS = ["Full Persona", "No AP", "No AP & PID", "No AP & PID & VB"]
# Cumulative ablations, in LABELS order (every condition also has extend_with_ai).
PERSONA_CHAIN = [(), ("love_hate",), ("love_hate", "party_identity"), ("love_hate", "party_identity", "voted2020")]
BIO_CHAIN = [(), ("bio_love_hate",), ("bio_love_hate", "bio_party_identity"),
             ("bio_love_hate", "bio_party_identity", "bio_voted2020")]
SINGLES = {"Affective Polarization": ("love_hate",), "Party ID": ("party_identity",), "Voted 2020": ("voted2020",)}
PERSONA_COLORS = ["#0B2E59", "#1F5FA0", "#4A92CE", "#8BBCE5"]  # one hue, darker = more of the persona
BIO_COLORS = ["#0B2E59", "#D45500", "#E88033", "#F5A666"]
# Order and colour of the models in the all-model figures; other models follow, in grey.
# Okabe-Ito colours (colour-blind safe) plus a marker each, so models read in greyscale too.
MODEL_ORDER = ["GPT-6 Luna", "Gemini 3.1 Flash-Lite", "Mistral Small 2603", "DeepSeek V4.1 Flash", "GPT-4o mini"]
MODEL_COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]
MODEL_MARKERS = ["o", "s", "D", "^", "v"]
SINGLE_COLORS = {"Affective Polarization": "#3845dc", "Party ID": "#cd07b4", "Voted 2020": "#ff6441"}
METRICS = {"EI_index": "E-I index", "avg_clustering_coefficient": "Average clustering coefficient",
           "correlation_retweets_partisan": "Retweet\u2013partisanship correlation"}
POSITIVE_NO_OPENMINDED = [t for t in c.POSITIVE_TRAITS if t != "openminded"]


def condition(run) -> tuple:
    return tuple(sorted(a for a in run.config["ablations"] if a != "extend_with_ai"))


def slope_panel(ax, values: dict, title: str, ylim, survey: dict | None = None) -> None:
    """One line per party across LABELS; values[party] = list of (mean, ci). `survey`
    (party -> (mean, ci)) draws the ANES reference as a dashed line with a band."""
    x = np.arange(len(LABELS))
    # Line-end labels: the lower one sits at least 12% of the y-range below the higher one.
    ends = {party: points[-1][0] for party, points in values.items()}
    low, high = sorted(ends, key=ends.get)
    min_gap = 0.12 * (ylim[1] - ylim[0])
    if ends[high] - ends[low] < min_gap:
        middle = (ends[high] + ends[low]) / 2
        ends[low], ends[high] = middle - min_gap / 2, middle + min_gap / 2
    for party, points in values.items():
        means, cis = zip(*points)
        color = c.PARTY_COLORS[party]
        ax.errorbar(x, means, yerr=cis, marker="o", color=color, markersize=4, capsize=2, clip_on=False)
        ax.text(x[-1] + 0.12, ends[party], party, va="center", color=color, fontsize=9)
        if survey:
            mean, ci = survey[party]
            ax.axhline(mean, color=color, linestyle="--", alpha=0.7, zorder=1)
            ax.axhspan(mean - ci, mean + ci, color=color, alpha=0.12, zorder=0)
    if survey:
        ax.text(-0.35, ylim[1] - 0.03 * (ylim[1] - ylim[0]), "Survey", fontsize=8, style="italic", color="#666666", va="top")
    ax.set_title(title, fontsize=10)
    ax.set_xticks(x, LABELS, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.4, x[-1] + 1.6)
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True)


def gap_values(dfs: list[list], name: str, traits=None) -> dict:
    """party -> [(mean, ci) per condition], dfs[i] = interview tables of condition i."""
    return {party: [c.mean_err([c.gap(df, name, party, traits) for df in cond], z=1.96, ddof=1) for cond in dfs]
            for party in c.PARTIES}


def plot_gaps(dfs: list[list], name: str) -> None:
    """Fig. 2: thermometer gaps (with the ANES survey value) above trait gaps."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharey="row")
    survey_runs = dfs[0]  # same respondents in every condition with the same seeds
    for ax, (title, gap_name) in zip(axes[0], [("Party", "Thermometer gap (party)"), ("Candidate", "Thermometer gap (candidate)")]):
        survey = {p: c.mean_err([c.survey_gap(df, gap_name, p) for df in survey_runs], z=1.96, ddof=1) for p in c.PARTIES}
        slope_panel(ax, gap_values(dfs, gap_name), title, (-20, 100), survey)
    slope_panel(axes[1, 0], gap_values(dfs, "Positive trait gap", (POSITIVE_NO_OPENMINDED, POSITIVE_NO_OPENMINDED)),
                "Positive traits", (-1, 1))
    slope_panel(axes[1, 1], gap_values(dfs, "Negative trait gap"), "Negative traits", (-1, 1))
    axes[0, 0].set_ylabel("Thermometer gap")
    axes[1, 0].set_ylabel("Trait gap")
    for ax in axes[0]:
        ax.tick_params(labelbottom=False)
    fig.tight_layout()
    c.save(fig, f"{name}_gaps")


def plot_follow_gaps(dfs: list[list], name: str) -> None:
    """Fig. 3: party follow gap and the love-minus-hate follow gap per candidate."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    for ax, (title, gap_name) in zip(axes, [("Party", "Follow gap (party)"), ("Biden", "Follow gap (Biden)"),
                                            ("Trump", "Follow gap (Trump)")]):
        slope_panel(ax, gap_values(dfs, gap_name), title, (-1, 1))
    axes[0].set_ylabel("Follow gap: Pr(follow in) - Pr(follow out)")
    fig.tight_layout()
    c.save(fig, f"{name}_follow_gaps")


def metric_bars(axes, runs_per_condition: list[list], colors: list[str], alpha=0.05,
                metrics: dict = METRICS, value=c.final) -> None:
    """One panel per metric, one bar per condition (mean ± SE), '*' where a condition
    differs from the first (Mann-Whitney, p < alpha). `value(run, metric)` gives a run's value."""
    x = np.arange(len(runs_per_condition))
    for ax, (metric, title) in zip(axes, metrics.items()):
        values = [[v for v in (value(r, metric) for r in runs) if not np.isnan(v)] for runs in runs_per_condition]
        means, ses = zip(*(c.mean_err(v) for v in values))
        ax.bar(x, means, 0.65, yerr=ses, color=colors, capsize=4)
        pad = 0.05 * np.nanmax(np.abs(means) + np.nan_to_num(ses))
        for i in range(1, len(values)):
            if c.significant(values[0], values[i], alpha):
                y = means[i] + ses[i] + pad if means[i] >= 0 else means[i] - ses[i] - pad
                ax.text(x[i], y, "*", ha="center", va="bottom" if means[i] >= 0 else "top", fontsize=13, fontweight="bold")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x, LABELS[:len(x)], rotation=30, ha="right", rotation_mode="anchor")
        ax.axhline(0, color="#333333", linewidth=0.5)
        ax.yaxis.grid(True)


def plot_network_metrics(by_condition: dict, name: str) -> None:
    """Fig. 4 (top: bio ablations, bottom: persona ablations) and App. Fig. 3."""
    rows = [(chain, colors) for chain, colors in [(BIO_CHAIN, BIO_COLORS), (PERSONA_CHAIN, PERSONA_COLORS)]
            if all(cond in by_condition for cond in chain)]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 3.5 * len(rows)), squeeze=False)
    for ax_row, (chain, colors) in zip(axes, rows):
        metric_bars(ax_row, [by_condition[cond] for cond in chain], colors)
    fig.tight_layout()
    c.save(fig, f"{name}_network_metrics")


def model_color(m: str) -> str:
    return MODEL_COLORS[MODEL_ORDER.index(m)] if m in MODEL_ORDER else "#888888"


def model_marker(m: str) -> str:
    return MODEL_MARKERS[MODEL_ORDER.index(m)] if m in MODEL_ORDER else "o"


def wrapped_labels() -> list[str]:
    return [label.replace(" & ", " &\n", 1) for label in LABELS]


def panel_letters(axes) -> None:
    """Bold lowercase panel letters, top left, as in Nature."""
    for ax, letter in zip(axes, "abcdefgh"):
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-18, 7), textcoords="offset points",
                    fontsize=8, fontweight="bold", va="bottom", ha="left")


REFERENCE = {"color": "#8C8C8C", "linewidth": 0.6, "dashes": (3, 2)}


def reference_line(ax, y: float, text: str | None = None) -> None:
    """Dashed grey benchmark line, optionally labelled above its right end with a white halo."""
    ax.axhline(y, zorder=0, **REFERENCE)
    if text:
            ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), xytext=(-2, 1.5), textcoords="offset points",
                    fontsize=5.5, color="#6E6E6E", va="bottom", ha="right", zorder=10,
                    path_effects=[patheffects.withStroke(linewidth=2, foreground="white")])


def chain_by_model(runs: list) -> tuple[dict, list]:
    """model -> condition -> runs, for the models that have every condition of the persona
    chain, and those models in MODEL_ORDER."""
    by_model = {m: c.group_by(rs, condition) for m, rs in c.group_by(runs, c.model).items()}
    by_model = {m: by for m, by in by_model.items() if all(cond in by for cond in PERSONA_CHAIN)}
    models = sorted(by_model, key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER))
    return by_model, models


def model_lines(ax, values: dict, title: str) -> None:
    """One line per model across the persona chain; values[model] = [(mean, se)] per condition."""
    x = np.arange(len(PERSONA_CHAIN))
    for j, (m, points) in enumerate(values.items()):
        means, ses = zip(*points)
        ax.errorbar(x + (j - (len(values) - 1) / 2) * 0.08, means, ses, color=model_color(m), marker=model_marker(m),
                    markeredgecolor="white", markeredgewidth=0.4, elinewidth=0.7, label=m, zorder=2 + j)
    ax.set_title(title)
    ax.set_xticks(x, wrapped_labels())
    ax.set_xlim(-0.4, len(x) - 0.6)


def model_legend(fig, ax, ncol: int | None = None, reference: str | None = None) -> None:
    """One row above the panels; plain marker-and-line keys (no error-bar ticks), plus an
    optional key for the dashed reference line."""
    labels = ax.get_legend_handles_labels()[1]
    handles = [Line2D([], [], color=model_color(m), marker=model_marker(m), markeredgecolor="white",
                      markeredgewidth=0.4) for m in labels]
    if reference:
        handles, labels = handles + [Line2D([], [], **REFERENCE)], labels + [reference]
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol or len(labels))


@plt.rc_context(c.NATURE)
def plot_models_questionnaire(runs: list, timeline: str) -> None:
    """Fig. 2 for every model at once: thermometer, positive-trait and follow gap per
    condition, averaged over the two parties (per seed, then mean ± SE). The dashed line is
    the thermometer gap of the ANES respondents behind the personas."""
    by_model, models = chain_by_model([r for r in runs if not r.config.get("skip_interview")])
    if not models:
        return
    dfs = {m: [[c.interview(r) for r in by_model[m][cond]] for cond in PERSONA_CHAIN] for m in models}
    party_mean = lambda df, name, traits=None: np.nanmean([c.gap(df, name, p, traits) for p in c.PARTIES])  # noqa: E731
    panels = [("Thermometer gap (party)", "Thermometer gap (party)", None),
              ("Positive trait gap", "Positive trait gap", (POSITIVE_NO_OPENMINDED, POSITIVE_NO_OPENMINDED)),
              ("Follow gap (party)", "Follow gap (party)", None)]
    fig, axes = plt.subplots(1, 3, figsize=(c.WIDTH, 2.3), layout="constrained")
    for ax, (title, name, traits) in zip(axes, panels):
        model_lines(ax, {m: [c.mean_err([party_mean(df, name, traits) for df in cond]) for cond in dfs[m]] for m in models}, title)
    survey = np.nanmean([np.nanmean([c.survey_gap(df, "Thermometer gap (party)", p) for p in c.PARTIES])
                         for m in models for df in dfs[m][0]])
    reference_line(axes[0], survey, "ANES respondents")
    axes[0].set_ylim(0, 100)
    for ax in axes[1:]:
        ax.set_ylim(-0.2, 1)
    axes[0].set_ylabel("Own party minus other party")
    panel_letters(axes)
    model_legend(fig, axes[0])
    c.save(fig, f"all_models_{timeline}_questionnaire")


def cross_party_share(net: dict) -> float:
    """Share of the follows made by partisans that go to the other party."""
    party = {u["id"]: u["party"] for u in net["users"]}
    links = [(party[a], party[b]) for a, b in net["links"] if party[a] in c.PARTIES]
    return np.mean([b == c.OPPOSITE[a] for a, b in links]) if links else np.nan


@plt.rc_context(c.NATURE)
def plot_models_cross_party(runs: list, timeline: str) -> None:
    """Fig. 5 for every model at once: share of follows across party lines (mean ± SE),
    against Twitter benchmarks (dashed): Gopal et al. (2025) for all partisans, Halberstam &
    Knight (2016) for each direction."""
    by_model, models = chain_by_model(runs)
    if not models:
        return
    nets = {m: [[c.network(r) for r in by_model[m][cond]] for cond in PERSONA_CHAIN] for m in models}
    panels = [("All partisans", cross_party_share, 0.215, "Gopal et al. (2025): 21.5%"),
              ("Democrats \u2192 Republicans", lambda n: follow_shares(n, "Democrat")["Republican"], 0.3289,
               "Halberstam & Knight (2016): 33%"),
              ("Republicans \u2192 Democrats", lambda n: follow_shares(n, "Republican")["Democrat"], 0.2025,
               "Halberstam & Knight (2016): 20%")]
    fig, axes = plt.subplots(1, 3, figsize=(c.WIDTH, 2.3), sharey=True, layout="constrained")
    for ax, (title, share, benchmark, source) in zip(axes, panels):
        model_lines(ax, {m: [c.mean_err([share(n) for n in cond]) for cond in nets[m]] for m in models}, title)
        reference_line(ax, benchmark)
        # the source sits in the empty top-left corner, keyed by a dashed line, clear of the data
        ax.legend([Line2D([], [], **REFERENCE)], [source], loc="upper left", fontsize=5.5, handlelength=2,
                  borderaxespad=0.2, labelcolor="#6E6E6E")
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.12)  # after all panels; headroom for the source labels
    axes[0].set_ylabel("Share of follows\nacross party lines")
    panel_letters(axes)
    model_legend(fig, axes[0])
    c.save(fig, f"all_models_{timeline}_cross_party_follows")


@plt.rc_context(c.NATURE)
def plot_models(runs: list, timeline: str, alpha=0.05) -> None:
    """Fig. 4 (bottom) for every model at once: per condition, one thin bar per model
    (mean ± SE), '*' where a condition differs from that model's full persona."""
    by_model, models = chain_by_model(runs)
    if len(models) < 2:
        return
    x, width = np.arange(len(PERSONA_CHAIN)), 0.8 / len(models)
    fig, axes = plt.subplots(1, 3, figsize=(c.WIDTH, 2.3), layout="constrained")
    for ax, (metric, title) in zip(axes, METRICS.items()):
        pad = 0.03 * max(abs(c.final(r, metric)) for m in models for r in by_model[m][()] if not np.isnan(c.final(r, metric)))
        for j, m in enumerate(models):
            values = [[v for v in (c.final(r, metric) for r in by_model[m][cond]) if not np.isnan(v)]
                      for cond in PERSONA_CHAIN]
            means, ses = zip(*(c.mean_err(v) for v in values))
            first = by_model[m][()][0].config
            setup = (int(first.get("num_personas", 500)), int(first.get("simulation_steps", 5000)))
            label = m if setup == (500, 5000) else f"{m} ({setup[0]} agents, {setup[1]} steps)"
            xs = x - 0.4 + (j + 0.5) * width
            ax.bar(xs, means, width, yerr=ses, color=model_color(m), edgecolor="white", linewidth=0.3,
                   label=label, error_kw={"elinewidth": 0.5, "ecolor": "#222222"})
            for i in range(1, len(values)):
                if c.significant(values[0], values[i], alpha):
                    y = means[i] + ses[i] + pad if means[i] >= 0 else means[i] - ses[i] - pad
                    ax.text(xs[i], y, "*", ha="center", va="bottom" if means[i] >= 0 else "top", fontsize=7)
        ax.set_title(title)
        ax.set_xticks(x, wrapped_labels())
        ax.tick_params(axis="x", length=0)
        ax.axhline(0, color="#222222", linewidth=0.5)
    panel_letters(axes)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=len(models))
    c.save(fig, f"all_models_{timeline}_network_metrics")


@plt.rc_context(c.NATURE)
def plot_models_say_do(runs: list, timeline: str, last: int = 500) -> None:
    """Per model and condition: did minus said, i.e. the share of follow decisions that said
    yes over the last `last` steps minus the interview's yes-share to following a member of
    that party (per seed, then mean ± SE). Left: own party, right: the other party."""
    by_model, models = chain_by_model([r for r in runs if not r.config.get("skip_interview")])
    if not models:
        return
    gaps = {kind: {} for kind in ("same", "cross")}
    for m in models:
        for cond in PERSONA_CHAIN:
            pairs = [(c.did_follow(r, last), c.stated_follow(r)) for r in by_model[m][cond]]
            for kind in gaps:
                gaps[kind].setdefault(m, []).append(c.mean_err([did[kind] - said[kind] for did, said in pairs]))
    fig, axes = plt.subplots(1, 2, figsize=(c.WIDTH, 2.3), sharey=True, layout="constrained")
    for ax, kind, title in zip(axes, gaps, ("Same party", "Other party")):
        model_lines(ax, gaps[kind], title)
        ax.axhline(0, color="#222222", linewidth=0.5, zorder=0)
    axes[0].set_ylabel("Followed minus said\n\u2190 less          more \u2192")
    panel_letters(axes)
    model_legend(fig, axes[0])
    c.save(fig, f"all_models_{timeline}_say_do")


def plot_bio_exposure(by_flags: dict, name: str, alpha=0.05) -> None:
    """Does the bio ablation matter more when agents see bios more often?
    Per exposure setting, full bio vs. bio without AP, PID and VB (mean ± SE),
    '*' where the two differ (Mann-Whitney, p < alpha)."""
    settings = [((), "Follow decision only"), (("bio_in_timeline",), "Every timeline post"),
                (("persona_from_bio",), "Own bio as persona")]
    settings = [(f, t) for f, t in settings if all(cond in by_flags.get(f, {}) for cond in ((), BIO_CHAIN[-1]))]
    if len(settings) < 2:
        return
    x, width = np.arange(len(settings)), 0.35
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for j, (cond, label, color) in enumerate([((), "Full bio", BIO_COLORS[0]),
                                                  (BIO_CHAIN[-1], "Bio without AP, PID, VB", BIO_COLORS[3])]):
            values = [[v for v in (c.final(r, metric) for r in by_flags[f][cond]) if not np.isnan(v)]
                      for f, _ in settings]
            means, ses = zip(*(c.mean_err(v) for v in values))
            ax.bar(x + (j - 0.5) * width, means, width, yerr=ses, color=color, capsize=4, label=label)
        for i, (f, _) in enumerate(settings):
            a, b = ([v for v in (c.final(r, metric) for r in by_flags[f][cond]) if not np.isnan(v)]
                    for cond in ((), BIO_CHAIN[-1]))
            if c.significant(a, b, alpha):
                top = max(np.mean(a) + c.mean_err(a)[1], np.mean(b) + c.mean_err(b)[1])
                ax.text(x[i], top, "*", ha="center", va="bottom", fontsize=13, fontweight="bold")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x, [t for _, t in settings], rotation=30, ha="right", rotation_mode="anchor")
        ax.axhline(0, color="#333333", linewidth=0.5)
        ax.yaxis.grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    c.save(fig, f"{name}_bio_exposure")


def follow_shares(net: dict, follower_party: str) -> dict:
    """Share of the follows made by `follower_party` agents that go to each party."""
    party = {u["id"]: u["party"] for u in net["users"]}
    followed = [party[b] for a, b in net["links"] if party[a] == follower_party]
    return {p: (np.mean([f == p for f in followed]) if followed else np.nan) for p in c.PARTIES}


def plot_cross_party_follows(by_condition: dict, name: str) -> None:
    """Fig. 5: share of follows across party lines, against two Twitter benchmarks."""
    nets = [[c.network(r) for r in by_condition[cond]] for cond in PERSONA_CHAIN]
    shares = {p: [[follow_shares(n, p) for n in cond] for cond in nets] for p in c.PARTIES}
    point = lambda follower, followed: [c.mean_err([s[followed] for s in cond], z=1.96, ddof=1) for cond in shares[follower]]  # noqa: E731

    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    slope_panel(axes[0], {p: point(p, c.OPPOSITE[p]) for p in c.PARTIES}, "Cross-party follows", (-0.02, 1.02))
    axes[0].axhline(0.215, color="#999999", linestyle="--")  # Gopal et al. (2025): legislators
    axes[0].text(2.3, 0.13, "(Gopal et al., 2025)", color="#999999", fontsize=9, style="italic")
    # Halberstam & Knight (2016): users who follow politicians
    benchmarks = {"Democrat": {"Democrat": 0.6711, "Republican": 0.3289},
                  "Republican": {"Democrat": 0.2025, "Republican": 0.7975}}
    for ax, follower in zip(axes[1:], c.PARTIES):
        slope_panel(ax, {p: point(follower, p) for p in c.PARTIES}, f"{follower} follows:", (-0.02, 1.02))
        for p, value in benchmarks[follower].items():
            ax.axhline(value, color=c.PARTY_COLORS[p], linestyle="--", alpha=0.5)
            ax.text(-0.2, value, "(Halberstam et al., 2016)", color=c.PARTY_COLORS[p], fontsize=8, style="italic", va="bottom")
    axes[0].set_ylabel("Fraction of follows")
    fig.tight_layout()
    c.save(fig, f"{name}_cross_party_follows")


def plot_networks(by_condition: dict, name: str) -> None:
    """App. Fig. 1: the follow network of the first seed of each condition."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, (ax, cond) in enumerate(zip(axes, PERSONA_CHAIN)):
        net = c.network(sorted(by_condition[cond], key=lambda r: r.config["seed"])[0])
        G = nx.DiGraph(net["links"])  # agents without any link are left out
        party = {u["id"]: u["party"] for u in net["users"]}
        # Layout on the undirected graph: directed shortest paths would hide the communities.
        nx.draw(G, nx.kamada_kawai_layout(G.to_undirected()), ax=ax, node_size=100, width=1.0, linewidths=0.5,
                node_color=[c.PARTY_COLORS[party[n]] for n in G], edgecolors="black")
        ax.set_title(f"({chr(65 + i)}) {LABELS[i]}")
    c.save(fig, f"{name}_networks")


def plot_single_ablations(by_condition: dict, name: str, alpha=0.05) -> None:
    """App. Fig. 2: change of each metric when one statement is removed from the full
    persona (difference in means ± SE, '*': Mann-Whitney p < alpha)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (metric, title) in zip(axes, METRICS.items()):
        base = [v for v in (c.final(r, metric) for r in by_condition[()]) if not np.isnan(v)]
        for i, (feature, cond) in enumerate(SINGLES.items()):
            vals = [v for v in (c.final(r, metric) for r in by_condition[cond]) if not np.isnan(v)]
            delta = np.mean(vals) - np.mean(base)
            se = np.sqrt(np.var(vals, ddof=1) / len(vals) + np.var(base, ddof=1) / len(base))
            ax.barh(i, delta, xerr=se, color=SINGLE_COLORS[feature], capsize=4)
            if c.significant(base, vals, alpha):
                ax.text(delta + np.sign(delta) * se * 1.1, i, "*", ha="left" if delta >= 0 else "right",
                        va="center", fontsize=13, fontweight="bold")
            print(f"  {title:<38} {feature:<24} delta={delta:+.4f} ± {se:.4f}")
        ax.set_yticks(range(len(SINGLES)), list(SINGLES))
        ax.axvline(0, color="#333333", linewidth=0.5)
        ax.xaxis.grid(True)
        ax.set_title(title)
    fig.suptitle(r"Ablation Effect ($\Delta$ from Full Persona Baseline)")
    fig.tight_layout()
    c.save(fig, f"{name}_single_ablations")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_run_args(parser)
    args = parser.parse_args()

    every_run = c.load_runs(args)
    runs = [r for r in every_run if not c.flags(r)]  # soccer and bio-exposure runs have their own figures
    for (model, timeline), group in c.group_by(every_run, lambda r: (c.model(r), r.config["timeline_select_strategy"])).items():
        exposure = {f: c.group_by(rs, condition) for f, rs in c.group_by(group, c.flags).items()
                    if f in ((), ("bio_in_timeline",), ("persona_from_bio",))}
        plot_bio_exposure(exposure, f"{model.replace(' ', '_')}_{timeline}")
    for timeline, group in c.group_by(runs, lambda r: r.config["timeline_select_strategy"]).items():
        plot_models([r for r in group if not r.config.get("skip_simulate")], timeline)
        plot_models_say_do([r for r in group if not r.config.get("skip_simulate")], timeline)
        plot_models_questionnaire(group, timeline)
        plot_models_cross_party([r for r in group if not r.config.get("skip_simulate")], timeline)
    for (model, timeline), group in c.group_by(runs, lambda r: (c.model(r), r.config["timeline_select_strategy"])).items():
        name = f"{model.replace(' ', '_')}_{timeline}"
        by_condition = c.group_by(group, condition)
        print(f"\n{name}: " + ", ".join(f"{k or 'full'}: {len(v)} runs" for k, v in by_condition.items()))
        has_chain = all(cond in by_condition for cond in PERSONA_CHAIN)

        if has_chain and not group[0].config.get("skip_interview"):
            dfs = [[c.interview(r) for r in by_condition[cond]] for cond in PERSONA_CHAIN]
            plot_gaps(dfs, name)
            plot_follow_gaps(dfs, name)
            for gap_name in c.GAPS:  # the numbers behind Figs. 2-3 (mean ± 95% CI)
                for label, (dem, rep) in zip(LABELS, zip(*gap_values(dfs, gap_name).values())):
                    print(f"  {gap_name:<28} {label:<18} Democrat {dem[0]:.2f} ± {dem[1]:.2f}   Republican {rep[0]:.2f} ± {rep[1]:.2f}")
        if not group[0].config.get("skip_simulate"):
            plot_network_metrics(by_condition, name)
            if has_chain:
                plot_cross_party_follows(by_condition, name)
                plot_networks(by_condition, name)
            if all(cond in by_condition for cond in [(), *SINGLES.values()]):
                plot_single_ablations(by_condition, name)


if __name__ == "__main__":
    main()
