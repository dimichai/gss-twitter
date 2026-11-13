"""How the simulations unfold over time, per persona-ablation condition.

    uv run python -m analysis.dynamics --batch_ids <batch> [<batch> ...]

Works on old (pickled Platform) and new (network.json) runs alike, through
common.activity. One figure per (model, timeline):
  <model>_<timeline>_dynamics   top: share of each action per window of steps;
                                bottom: follow links, E-I index, and the share of follow
                                decisions that say yes, to the same and the other party.
Lines are means across seeds, bands ± SE. Also writes <model>_<timeline>_dynamics.csv
with the timescales the text reports, and prints how often agents were activated.
"""

import argparse
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import common as c
from analysis.ablation import LABELS, PERSONA_CHAIN, PERSONA_COLORS, condition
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


def timescales(label: str, curves: list[dict], steps: int) -> dict:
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
    return row


def plot_dynamics(by_condition: dict, name: str) -> None:
    steps = min(int(r.config["simulation_steps"]) for cond in PERSONA_CHAIN for r in by_condition[cond])
    curves = {label: [series(c.activity(r), steps) for r in by_condition[cond]]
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

    table = pd.DataFrame([timescales(label, runs, steps) for label, runs in curves.items()])
    table.to_csv(c.FIGS / f"{name}_dynamics.csv", index=False)
    print(table.T.to_string())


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
    for (model, timeline), group in c.group_by(runs, lambda r: (c.model(r), r.config["timeline_select_strategy"])).items():
        by_condition = c.group_by(group, condition)
        if not all(cond in by_condition for cond in PERSONA_CHAIN):
            continue
        name = f"{model.replace(' ', '_')}_{timeline}"
        print(f"\n{name}")
        activations(by_condition)
        plot_dynamics(by_condition, name)


if __name__ == "__main__":
    main()
