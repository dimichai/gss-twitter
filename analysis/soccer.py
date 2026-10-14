"""Fig. 6 of the persona-ablation paper: does a non-political statement ("You love/hate
soccer.") change political polarization, and do agents also sort by it?

    uv run python -m analysis.soccer --batch_ids <ablation batch> <soccer batch>

Left: party E-I index without vs. with the soccer statement. Right: in the soccer runs,
E-I index by party vs. by soccer stance, recomputed from the same follow networks.
Bars are means ± SE across seeds; '*' marks a significant difference (Mann-Whitney,
p < 0.05) between the two bars (left) or from the full persona (right).
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from analysis import common as c
from analysis.ablation import LABELS, PERSONA_CHAIN, condition
from gss.metrics import ei_index


def bars(ax, x, series: list[tuple[str, str, list[list[float]]]]) -> list:
    """Two bars per condition, each series = (label, color, values per condition)."""
    width, stats = 0.35, []
    for j, (label, color, values) in enumerate(series):
        means, ses = zip(*(c.mean_err(v) for v in values))
        ax.bar(x + (j - 0.5) * width, means, width, yerr=ses, color=color, label=label, capsize=4)
        stats.append((means, ses))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, LABELS, rotation=20, ha="right")
    ax.legend()
    return stats


def star(ax, x, mean, se):
    y, va = (mean + se + 0.03, "bottom") if mean >= 0 else (mean - se - 0.03, "top")
    ax.text(x, y, "*", ha="center", va=va, fontsize=13, fontweight="bold", color="#333333")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch_ids", nargs="+", required=True,
                        help="batches holding both the runs without and with --inject_soccer_statement")
    parser.add_argument("--wandb_project", default="persona-simulation")
    args = parser.parse_args()

    runs = c.fetch_runs(args.wandb_project, args.batch_ids)
    by = c.group_by(runs, lambda r: (bool(r.config.get("inject_soccer_statement")), c.model(r),
                                     r.config["timeline_select_strategy"], condition(r)))
    for model, timeline in {(m, t) for s, m, t, _ in by if s}:
        get = lambda soccer, cond: by.get((soccer, model, timeline, cond), [])  # noqa: E731
        logged = {s: [[v for v in (c.final(r, "EI_index") for r in get(s, cond)) if not np.isnan(v)]
                      for cond in PERSONA_CHAIN] for s in (False, True)}
        party_ei, soccer_ei = [], []
        for cond in PERSONA_CHAIN:
            nets = [c.network(r) for r in get(True, cond)]
            party_ei.append([ei_index(n["links"], {u["id"]: u["party"] for u in n["users"]}) for n in nets])
            soccer_ei.append([ei_index(n["links"], {u["id"]: u["inject_soccer_statement"] for u in n["users"]})
                              for n in nets])

        x = np.arange(len(LABELS))
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
        stats = bars(left, x, [("No Soccer", "#A6C3E0", logged[False]), ("Soccer", "#4878A8", logged[True])])
        for i in x:
            if c.significant(logged[False][i], logged[True][i]):  # star above the taller bar
                star(left, i, *max([(means[i], ses[i]) for means, ses in stats], key=lambda ms: abs(ms[0]) + ms[1]))
        left.set_title("Party-based EI index")
        left.set_ylabel("E-I index")

        stats = bars(right, x, [("Party-based", "#4878A8", party_ei), ("Soccer-based", "#eb6834", soccer_ei)])
        for j, values in enumerate([party_ei, soccer_ei]):
            for i in x[1:]:
                if c.significant(values[0], values[i]):
                    star(right, i + (j - 0.5) * 0.35, stats[j][0][i], stats[j][1][i])
        right.set_title("Party vs. soccer EI index")
        right.tick_params(labelleft=True)
        fig.tight_layout()
        c.save(fig, f"{model.replace(' ', '_')}_{timeline}_soccer")

        for label, a, b, p, s in zip(LABELS, logged[False], logged[True], party_ei, soccer_ei):
            print(f"{label:<18} party EI no soccer {np.mean(a):.3f}  soccer {np.mean(b):.3f}   "
                  f"soccer runs: party EI {np.mean(p):.3f}  soccer EI {np.mean(s):.3f}")


if __name__ == "__main__":
    main()
