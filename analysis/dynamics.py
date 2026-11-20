"""How the simulations unfold over time, per persona-ablation condition.

    uv run analysis/dynamics.py --batch_ids <batch> [<batch> ...]

Works on old (pickled Platform) and new (network.json) runs alike, through
common.activity. One figure per (model, timeline):
  <model>_<timeline>_dynamics   top: share of each action per window of steps;
                                bottom: follow links, E-I index, and the share of follow
                                decisions that say yes, to the same and the other party.
If the agents were interviewed, also what they said vs. what they did: the interview's
yes-share to "Would you follow someone who is a member of <party>?" against the follow
decisions of the simulation, to the same and the other party.
  <model>_<timeline>_say_do_time  one panel per condition: decisions over time, interview
                                  as a dotted line (main text).
  <model>_<timeline>_say_do       interview -> last window of the simulation, one arrow
                                  per condition and party (appendix).
With more than one model: all_models_<timeline>_ei_time, the E-I index over time, one
panel per model, one line per condition.
Lines are means across seeds, bands ± SE. Also writes <model>_<timeline>_dynamics.csv
with the timescales the text reports, and prints how often agents were activated.
"""

import argparse
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c
from ablation import LABELS, MODEL_ORDER, PERSONA_CHAIN, PERSONA_COLORS, condition
from gss.metrics import ei_index

ACTIONS = {1: "Repost", 2: "Post", 3: "Do nothing"}
ACTION_WINDOW = 250  # steps per point of the action shares
FOLLOW_WINDOW = 500  # steps per point of the follow-acceptance rates (few decisions per step)
GRID = 100  # steps between points of the network curves


def series(act: dict, steps: int) -> dict:
    """Per-run curves on fixed step grids."""
    party = act["party"]
    group = lambda i: party.get(str(i))  # noqa: E731
    out = {}
    options = np.array([a["option"] for a in act["actions"]])
    for option, name in ACTIONS.items():
        out[name] = [np.mean(options[s:s + ACTION_WINDOW] == option) for s in range(0, steps, ACTION_WINDOW)]

    link_steps = np.array(act["link_steps"])
    links = [tuple(link) for link in act["links"]]
    grid = range(GRID, steps + 1, GRID)
    out["Follow links"] = [int(np.sum(link_steps <= t)) for t in grid]
    ei = []
    for t in grid:
        value = ei_index(links[:int(np.sum(link_steps <= t))], {int(k): v for k, v in party.items()})
        ei.append(np.nan if value is None else value)
    out["E-I index"] = ei

    for kind in ("same", "cross"):
        rates = []
        for s in range(0, steps, FOLLOW_WINDOW):
            yes = [d["yes"] for d in act["follow_decisions"] if s < d["step"] <= s + FOLLOW_WINDOW
                   and group(d["follower"]) in c.PARTIES and group(d["author"]) in c.PARTIES
                   and (group(d["follower"]) == group(d["author"])) == (kind == "same")]
            rates.append(np.mean(yes) if yes else np.nan)
        out[f"Follow yes ({kind} party)"] = rates
    return out


def band(ax, x, curves: list[list[float]], color: str, label: str | None = None, linestyle: str = "-") -> None:
    """Mean across seeds with a ± SE band."""
    stats = [c.mean_err(v) for v in np.array(curves, dtype=float).T]
    mean, se = np.array(stats).T
    ax.plot(x, mean, color=color, label=label, linestyle=linestyle, linewidth=1.5)
    ax.fill_between(x, mean - se, mean + se, color=color, alpha=0.2, linewidth=0)


def first_step(curve: np.ndarray, x: np.ndarray, share: float) -> float:
    """First step at which a growing curve reaches `share` of its final value."""
    reached = np.nonzero(curve >= share * curve[-1])[0]
    return float(x[reached[0]]) if len(reached) else np.nan


def timescales(label: str, curves: list[dict], steps: int, said: list[dict]) -> dict:
    grid = np.arange(GRID, steps + 1, GRID)
    links = np.array([s["Follow links"] for s in curves], dtype=float)
    ei = np.array([s["E-I index"] for s in curves], dtype=float)
    last = grid > steps - 1000
    slope = [np.polyfit(grid[last], e[last], 1)[0] * 1000 for e in ei if not np.isnan(e[last]).any()]
    at = lambda t: c.mean_err(ei[:, list(grid).index(t)]) if t in grid else (np.nan, np.nan)  # noqa: E731
    row = {"condition": label, "seeds": len(curves),
           "links_t50": c.mean_err([first_step(l, grid, 0.5) for l in links])[0],
           "links_t90": c.mean_err([first_step(l, grid, 0.9) for l in links])[0],
           "EI_slope_last_1000_steps": c.mean_err(slope)[0]}
    for t in (500, 1000, steps // 2, steps):
        row[f"EI_step{t}"], row[f"EI_step{t}_se"] = at(t)
    for name in ACTIONS.values():
        row[f"{name}_share_first_window"] = c.mean_err([s[name][0] for s in curves])[0]
        row[f"{name}_share_last_window"] = c.mean_err([s[name][-1] for s in curves])[0]
    for kind in ("same", "cross"):
        key = f"Follow yes ({kind} party)"
        row[f"follow_yes_{kind}_first_window"] = c.mean_err([s[key][0] for s in curves])[0]
        row[f"follow_yes_{kind}_last_window"] = c.mean_err([s[key][-1] for s in curves])[0]
        row[f"follow_yes_{kind}_interview"] = c.mean_err([s[kind] for s in said])[0] if said else np.nan
    return row


def plot_dynamics(by_condition: dict, name: str) -> tuple[dict, int]:
    steps = min(int(r.config["simulation_steps"]) for cond in PERSONA_CHAIN for r in by_condition[cond])
    curves = {label: [series(c.activity(r), steps) for r in by_condition[cond]]
              for label, cond in zip(LABELS, PERSONA_CHAIN)}
    interviewed = not any(r.config.get("skip_interview") for cond in PERSONA_CHAIN for r in by_condition[cond])
    said = {label: [c.stated_follow(r) for r in by_condition[cond]] if interviewed else []
            for label, cond in zip(LABELS, PERSONA_CHAIN)}

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    action_x = np.arange(0, steps, ACTION_WINDOW) + ACTION_WINDOW / 2
    for ax, action in zip(axes[0], ACTIONS.values()):
        for (label, runs), color in zip(curves.items(), PERSONA_COLORS):
            band(ax, action_x, [s[action] for s in runs], color, label)
        ax.set_title(action, fontsize=11)
        ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel(f"Share of actions\n(per {ACTION_WINDOW} steps)")

    grid = np.arange(GRID, steps + 1, GRID)
    for ax, key in zip(axes[1, :2], ("Follow links", "E-I index")):
        for (label, runs), color in zip(curves.items(), PERSONA_COLORS):
            band(ax, grid, [s[key] for s in runs], color)
        ax.set_title(key, fontsize=11)
    axes[1, 1].set_ylim(-1, 1)
    axes[1, 1].axhline(0, color="#333333", linewidth=0.5)

    ax = axes[1, 2]
    follow_x = np.arange(0, steps, FOLLOW_WINDOW) + FOLLOW_WINDOW / 2
    for (label, runs), color in zip(curves.items(), PERSONA_COLORS):
        band(ax, follow_x, [s["Follow yes (same party)"] for s in runs], color)
        band(ax, follow_x, [s["Follow yes (cross party)"] for s in runs], color, linestyle="--")
    ax.plot([], [], color="#333333", label="Same party")
    ax.plot([], [], color="#333333", linestyle="--", label="Other party")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.set_title("Follow decisions: yes", fontsize=11)
    ax.set_ylim(0, 1)

    for ax in axes.flat:
        ax.yaxis.grid(True)
        ax.set_xlim(0, steps)
    for ax in axes[1]:
        ax.set_xlabel("Step")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    c.save(fig, f"{name}_dynamics")

    if interviewed:
        plot_say_do_time(curves, said, steps, name)
        plot_say_do(curves, said, name)

    table = pd.DataFrame([timescales(label, runs, steps, said[label]) for label, runs in curves.items()])
    table.to_csv(c.FIGS / f"{name}_dynamics.csv", index=False)
    print(table.T.to_string())
    return curves, steps


def plot_models_ei(by_model: dict, timeline: str) -> None:
    """E-I index over time, one panel per model, one line per condition (mean ± SE)."""
    models = sorted(by_model, key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER))
    fig, axes = plt.subplots(1, len(models), figsize=(3 * len(models), 3.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        curves, steps = by_model[m]
        grid = np.arange(GRID, steps + 1, GRID)
        for (label, runs), color in zip(curves.items(), PERSONA_COLORS):
            band(ax, grid, [s["E-I index"] for s in runs], color, label)
        ax.set_title(m, fontsize=11)
        ax.set_xlim(0, steps)
        ax.set_ylim(-1, 1)
        ax.axhline(0, color="#333333", linewidth=0.5)
        ax.set_xlabel("Step")
        ax.yaxis.grid(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("E-I index\n(more cross-party ties \u2192)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=9)
    fig.tight_layout()
    c.save(fig, f"all_models_{timeline}_ei_time")


KINDS = {"same": ("Follow yes (same party)", "-", "Same party"),
         "cross": ("Follow yes (cross party)", "--", "Other party")}


def plot_say_do_time(curves: dict, said: dict, steps: int, name: str) -> None:
    """Follow decisions over time per condition, against what the interview said."""
    fig, axes = plt.subplots(1, len(curves), figsize=(12, 3.4), sharey=True)
    x = np.arange(0, steps, FOLLOW_WINDOW) + FOLLOW_WINDOW / 2
    for ax, (label, runs), color in zip(axes, curves.items(), PERSONA_COLORS):
        for kind, (key, style, _) in KINDS.items():
            band(ax, x, [s[key] for s in runs], color, linestyle=style)
            stated_rate = c.mean_err([s[kind] for s in said[label]])[0]
            ax.axhline(stated_rate, color=color, linestyle=":", linewidth=1.5)
            did = np.nanmean(np.array([s[key] for s in runs], dtype=float), axis=0)
            ax.fill_between(x, did, stated_rate, color="#999999", alpha=0.12, linewidth=0)
        ax.set_title(label, fontsize=11)
        ax.set_xlim(0, steps)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Step")
        ax.yaxis.grid(True)
    axes[0].set_ylabel("Share saying yes to follow")
    handles = [plt.Line2D([], [], color="#333333", linestyle=style) for _, style, _ in KINDS.values()]
    handles.append(plt.Line2D([], [], color="#333333", linestyle=":"))
    labels = [f"Simulation: {text.lower()}" for _, _, text in KINDS.values()] + ["Interview"]
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    c.save(fig, f"{name}_say_do_time")


def plot_say_do(curves: dict, said: dict, name: str) -> None:
    """Interview yes-share -> yes-share in the last window of the simulation (mean across seeds)."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, ((label, runs), color) in enumerate(zip(curves.items(), PERSONA_COLORS)):
        for (kind, (key, _, _)), offset, face in zip(KINDS.items(), (-0.12, 0.12), (color, "white")):
            y = i + offset
            stated_rate = c.mean_err([s[kind] for s in said[label]])[0]
            did = c.mean_err([s[key][-1] for s in runs])[0]
            ax.annotate("", xy=(did, y), xytext=(stated_rate, y),
                        arrowprops=dict(arrowstyle="->", color=color, linewidth=1.8))
            ax.plot(stated_rate, y, "s", color=color, markerfacecolor=face, markersize=7)
            ax.plot(did, y, "o", color=color, markerfacecolor=face, markersize=8)
    ax.set_yticks(range(len(curves)), list(curves))
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.xaxis.grid(True)
    ax.set_xlabel("Share saying yes to follow")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    marker = lambda m, face: plt.Line2D([], [], marker=m, color="#333333", markerfacecolor=face, linestyle="")  # noqa: E731
    ax.legend([marker("s", "#333333"), marker("o", "#333333"), marker("o", "#333333"), marker("o", "white")],
              ["Interview (said)", f"Simulation, last {FOLLOW_WINDOW} steps (did)", "Same party", "Other party"],
              loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    c.save(fig, f"{name}_say_do")


def activations(by_condition: dict) -> None:
    """How often each agent acts: one random agent per step."""
    for label, cond in zip(LABELS, PERSONA_CHAIN):
        per_run = []
        for r in by_condition[cond]:
            act = c.activity(r)
            counts = Counter(a["agent"] for a in act["actions"])
            per_agent = [counts.get(int(i), 0) for i in act["party"]]
            per_run.append((np.mean(per_agent), np.min(per_agent), np.max(per_agent), np.mean(np.array(per_agent) == 0)))
        mean, low, high, never = np.mean(per_run, axis=0)
        print(f"  {label:<18} actions per agent: mean {mean:.1f}, min {low:.1f}, max {high:.1f}; "
              f"never activated: {100 * never:.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_run_args(parser)
    args = parser.parse_args()

    runs = [r for r in c.load_runs(args)
            if not c.flags(r) and not r.config.get("skip_simulate")]
    by_timeline = {}
    for (model, timeline), group in c.group_by(runs, lambda r: (c.model(r), r.config["timeline_select_strategy"])).items():
        by_condition = c.group_by(group, condition)
        if not all(cond in by_condition for cond in PERSONA_CHAIN):
            continue
        name = f"{model.replace(' ', '_')}_{timeline}"
        print(f"\n{name}")
        activations(by_condition)
        by_timeline.setdefault(timeline, {})[model] = plot_dynamics(by_condition, name)
    for timeline, by_model in by_timeline.items():
        if len(by_model) > 1:
            plot_models_ei(by_model, timeline)


if __name__ == "__main__":
    main()
