"""Figures of the label-obfuscation paper ("Semantic Priors or Social Dynamics?").

    uv run python -m analysis.obfuscation --batch_ids <batch per model, in x-axis order>

Each batch holds one model's runs of every obfuscation condition (experiments/obfuscation.sh);
the two Nonce string sets (nonce, randomnonce) are pooled into one condition.
  Fig. 2       questionnaire gaps per model and condition           obfuscation_gaps
  Fig. 3       network metrics and % of Original E-I retained       obfuscation_network
  Fig. 4       gap change vs. retained E-I (party thermometer, follow)  obfuscation_gap_vs_retained_column
  App. Fig. 1  same, every gap, one point per model x condition     obfuscation_gap_vs_retained_conditions
  App. Fig. 2  same, one point per model                            obfuscation_gap_vs_retained_models
Bars are means ± SE across seeds.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.stats import spearmanr

from analysis import common as c
from gss.metrics import modularity_dem_rep

CONDITIONS = {"none": "Original", "neutral": "Neutral", "randomreal": "Unrelated", "nonce": "Nonce", "randomnonce": "Nonce"}
LABELS = ["Original", "Neutral", "Unrelated", "Nonce"]
COLORS = ["#003a7d", "#4ecb8d", "#ff73b6", "#ff9d3a"]
# The obfuscation colors print as the same grey, so each also gets a hatch / marker fill.
HATCHES = ["", "//////", "", "......"]
FILLS = ["full", "none", "full", "bottom"]
MARKERS = "os^DvPX*"
NETWORK_METRICS = {"EI_index_dem_rep": "E-I Index (Dem/Rep)", "modularity_dem_rep": "Modularity (Dem/Rep)",
                   "network_reciprocity": "Network Reciprocity", "network_density": "Network Density",
                   "avg_clustering_coefficient": "Avg. Clustering Coefficient"}
GAPS = ["Thermometer gap (party)", "Thermometer gap (candidate)", "Follow gap (party)",
        "Positive trait gap", "Negative trait gap"]

# AAMAS (acmart sigconf): \textwidth = 504pt, \columnwidth = 240pt. Figures are drawn at
# these widths and included unscaled, so the font sizes are the printed sizes.
TEXT_WIDTH, COLUMN_WIDTH = 504 / 72, 240 / 72
STYLE = {"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5,
         "ytick.labelsize": 6.5, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
         "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "hatch.linewidth": 0.4,
         "grid.linewidth": 0.4, "savefig.bbox": "standard"}  # 'tight' would change the printed width


def random_mixing_ei(net: dict) -> float:
    """Dem/Rep E-I index if every partisan followed other partisans uniformly at random."""
    parties = [u["party"] for u in net["users"]]
    d, r = parties.count("Democrat"), parties.count("Republican")
    n = d + r
    return (2 * d * r - d * (d - 1) - r * (r - 1)) / (n * (n - 1))


def network_metric(run, net: dict, metric: str) -> float:
    """The logged final value, except modularity: some runs of the old pipeline logged it
    with non-partisans as a third community, so it is recomputed from the network."""
    if metric != "modularity_dem_rep":
        return c.final(run, metric)
    q = modularity_dem_rep(net["links"], {u["id"]: u["party"] for u in net["users"]})
    return np.nan if q is None else q


def run_gap(df, name: str) -> float:
    """One run's gap, averaged over Democrat and Republican respondents."""
    return np.mean([c.gap(df, name, p) for p in c.PARTIES])


def bars(ax, x, i, means, errors=None, n_bars=len(LABELS), offset=0):
    """Condition i's bar for every model, in a group of n_bars bars per model."""
    width = 0.8 / n_bars
    ax.bar(x + (i - offset - (n_bars - 1) / 2) * width, means, width, color=COLORS[i], hatch=HATCHES[i],
           edgecolor="#222222", linewidth=0.3, label=LABELS[i], yerr=errors, capsize=1,
           error_kw={"elinewidth": 0.6, "capthick": 0.6})


def model_axis(ax, x, models, title, labels=True):
    ax.set_title(title, pad=4)
    ax.set_xticks(x, models if labels else [], rotation=35, ha="right", rotation_mode="anchor")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def marker(shape, color, fill="full"):
    edge = color if fill == "none" else "#222222"
    return dict(marker=shape, color=color, fillstyle=fill, markerfacecoloralt="white",
                markeredgecolor=edge, markeredgewidth=0.8, markersize=5.5)


def plot_network(models, data, baseline):
    """Fig. 3: one panel per network metric, plus the share of the Original E-I index kept."""
    x = np.arange(len(models))
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 3.5), layout="constrained")
    axes = axes.flatten()
    for idx, (metric, title) in enumerate(NETWORK_METRICS.items()):
        for i, label in enumerate(LABELS):
            stats = [c.mean_err(data[m][label][metric]) if label in data[m] else (np.nan, np.nan) for m in models]
            bars(axes[idx], x, i, *zip(*stats))
        if metric == "EI_index_dem_rep":
            axes[idx].axhline(baseline, color="#333333", linestyle="--", linewidth=0.8, label="Random mixing")
        model_axis(axes[idx], x, models, f"({chr(65 + idx)}) {title}", labels=idx >= 3)
        print(f"\n{title}")
        for m in models:
            print(f"  {m:<24} " + "  ".join("{}={:.4f} ± {:.4f}".format(l, *c.mean_err(data[m][l][metric]))
                                            for l in LABELS if l in data[m]))

    retained = retained_ei(models, data)
    for i, label in enumerate(LABELS[1:], start=1):
        # ponytail: ratio of cross-seed means, no error bars; bootstrap over seeds if needed
        bars(axes[-1], x, i, retained[label], n_bars=3, offset=1)
    axes[-1].axhline(1, color="#333333", linewidth=0.6)
    axes[-1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    model_axis(axes[-1], x, models, "(F) % of Original E-I Index retained")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5, frameon=False,
               handlelength=2.2, handleheight=1.2)
    c.save(fig, "obfuscation_network")
    print("\n% of Original E-I Index retained")
    for j, m in enumerate(models):
        print(f"  {m:<24} " + "  ".join(f"{l}={retained[l][j]:.1%}" for l in LABELS[1:]))


def retained_ei(models, data) -> dict:
    ei = {l: np.array([np.nanmean(data[m][l]["EI_index_dem_rep"]) if l in data[m] else np.nan for m in models])
          for l in LABELS}
    return {l: ei[l] / ei["Original"] for l in LABELS[1:]}


def plot_gaps(models, gaps) -> dict:
    """Fig. 2: one panel per questionnaire gap. Returns gap -> condition -> means over models."""
    x = np.arange(len(models))
    means_out = {g: {} for g in GAPS}
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 3.3), layout="constrained")
    axes = axes.flatten()
    for idx, (ax, name) in enumerate(zip(axes, GAPS)):
        print(f"\n{name}")
        for i, label in enumerate(LABELS):
            stats = [c.mean_err(gaps[m].get(label, {}).get(name, [])) for m in models]
            bars(ax, x, i, *zip(*stats))
            means_out[name][label] = np.array([s[0] for s in stats])
            print(f"  {label:<10} " + "  ".join(f"{m}={s[0]:.4f} ± {s[1]:.4f}" for m, s in zip(models, stats)))
        ax.axhline(0, color="#333333", linewidth=0.6)
        ax.set_ylabel("Rating gap (0-100)" if name.startswith("Thermometer") else "Yes-share gap")
        model_axis(ax, x, models, f"({chr(65 + idx)}) {name}", labels=idx >= 2)
    # Panel C has no panel below it: its model names hang into the empty sixth cell.
    axes[2].xaxis.set_in_layout(False)
    axes[-1].axis("off")
    axes[-1].legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
                    handlelength=2.2, handleheight=1.2)
    c.save(fig, "obfuscation_gaps")
    return means_out


def plot_gap_vs_retained(models, gap_means, retained, per_condition: bool, column_gaps=None):
    """x: change of each gap from Original to obfuscated (sign-flipped where the Original
    gap is negative, so positive = more polarized); y: share of the Original E-I index
    retained. One point per model x condition, or per model averaged over conditions.
    Spearman correlation over the plotted points in each panel title."""
    names = column_gaps or GAPS
    if column_gaps:
        fig, axes = plt.subplots(len(names), 1, figsize=(COLUMN_WIDTH, 1.55 * len(names) + 0.8),
                                 layout="constrained", sharey=True)
    else:
        fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 3.6), layout="constrained", sharey=True)
    axes = np.atleast_1d(axes).flatten()
    obfuscated = LABELS[1:]
    print(f"\nGap change vs. retained E-I ({'per condition' if per_condition else 'per model'})")
    for idx, (ax, name) in enumerate(zip(axes, names)):
        original = gap_means[name]["Original"]
        change = {l: np.sign(original) * (gap_means[name][l] - original) for l in obfuscated}
        if per_condition:
            series = [(change[l], retained[l], COLORS[i], FILLS[i]) for i, l in enumerate(obfuscated, start=1)]
        else:
            series = [(np.mean([change[l] for l in obfuscated], axis=0),
                       np.mean([retained[l] for l in obfuscated], axis=0), COLORS[0], "full")]
        for xs, ys, color, fill in series:
            for xv, yv, shape in zip(xs, ys, MARKERS):
                ax.plot(xv, yv, linestyle="", **marker(shape, color, fill))
        xs, ys = (np.concatenate([s[k] for s in series]) for k in (0, 1))
        ok = ~(np.isnan(xs) | np.isnan(ys))
        rho, p = spearmanr(xs[ok], ys[ok]) if ok.sum() > 2 else (np.nan, np.nan)
        stats = f"ρ = {rho:.2f}, p {'< .001' if p < 0.001 else f'= {p:.3f}'} (n = {ok.sum()})"
        print(f"  {name:<28} {stats}")
        ax.set_title(f"({chr(65 + idx)}) {name}\n{stats}", pad=4, linespacing=1.3)
        ax.set_xlabel("Change in rating gap (points)" if name.startswith("Thermometer") else "Change in yes-share gap")
        if column_gaps or idx % 3 == 0:
            ax.set_ylabel("Original E-I Index retained")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(True)
        ax.set_axisbelow(True)

    condition_handles = [Line2D([], [], linestyle="", label=l, **marker("o", COLORS[i], FILLS[i]))
                         for i, l in enumerate(LABELS) if i > 0]
    model_handles = [Line2D([], [], linestyle="", label=m, **marker(s, "#555555")) for m, s in zip(models, MARKERS)]
    legend = dict(frameon=False, handletextpad=0.2, columnspacing=0.6)
    if column_gaps:
        if per_condition:
            fig.legend(handles=condition_handles, loc="outside upper center", ncol=3, borderaxespad=0, **legend)
        fig.legend(handles=model_handles, loc="outside lower center", ncol=3, borderaxespad=0, labelspacing=0.3, **legend)
        name = "column"
    else:
        axes[-1].axis("off")
        axes[-1].legend(handles=(condition_handles if per_condition else []) + model_handles, loc="center", **legend)
        name = "conditions" if per_condition else "models"
    c.save(fig, f"obfuscation_gap_vs_retained_{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch_ids", nargs="+", required=True, help="one batch per model, in x-axis order")
    parser.add_argument("--wandb_project", default="persona-simulation")
    args = parser.parse_args()
    plt.rcParams.update(STYLE)

    models, data, gaps, baselines = [], {}, {}, []
    for batch_id in args.batch_ids:
        runs = c.fetch_runs(args.wandb_project, [batch_id])
        names = {c.model(r) for r in runs}
        assert len(names) == 1, f"{batch_id} mixes models: {names}"
        model = names.pop()
        models.append(model)
        by_label = c.group_by(runs, lambda r: CONDITIONS[r.config["obfuscation"]])
        print(f"{batch_id} ({model}): " + ", ".join(f"{l} {len(v)} runs" for l, v in by_label.items()))
        networks = {r.id: c.network(r) for r in runs}
        data[model] = {l: {m: [network_metric(r, networks[r.id], m) for r in rs] for m in NETWORK_METRICS}
                       for l, rs in by_label.items()}
        gaps[model] = {l: {g: [run_gap(c.interview(r), g) for r in rs] for g in GAPS} for l, rs in by_label.items()}
        baselines += [random_mixing_ei(net) for net in networks.values()]

    # ponytail: one line at the mean over all runs; the baseline depends only on party
    # sizes, which are the same when every model runs the same seeds.
    baseline = np.mean(baselines)
    print(f"Random-mixing E-I: {baseline:.4f} (range {min(baselines):.4f} to {max(baselines):.4f})")
    plot_network(models, data, baseline)
    gap_means = plot_gaps(models, gaps)
    retained = retained_ei(models, data)
    plot_gap_vs_retained(models, gap_means, retained, per_condition=True,
                         column_gaps=["Thermometer gap (party)", "Follow gap (party)"])
    plot_gap_vs_retained(models, gap_means, retained, per_condition=True)
    plot_gap_vs_retained(models, gap_means, retained, per_condition=False)


if __name__ == "__main__":
    # Equal parties of 2: each partisan has 1 in-party and 2 out-party targets.
    net = {"users": [{"party": p} for p in ["Democrat", "Democrat", "Republican", "Republican", "Non-partisan"]]}
    assert abs(random_mixing_ei(net) - 1 / 3) < 1e-12
    main()
