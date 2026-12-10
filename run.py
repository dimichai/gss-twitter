"""Generate personas -> questionnaire -> simulation, for one condition and each seed.

Each seed is one wandb run holding everything the analysis needs: the personas, the
questionnaire answers, the final network metrics, and the follow network. Runs that
belong together share a --batch_id (the wandb group); conditions are separate
invocations with the same --batch_id. See experiments/ for the papers' invocations.
"""

import argparse
import json
import tempfile
from pathlib import Path

import wandb

from gss import llm, metrics, personas, questionnaire, simulation

ROOT = Path(__file__).parent


def log_file(name: str, kind: str, filename: str, write) -> None:
    """Upload one file, written by `write(path)`, as a wandb artifact."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / filename
        write(path)
        artifact = wandb.Artifact(name=name, type=kind)
        artifact.add_file(str(path), name=filename)
        wandb.log_artifact(artifact)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch_id", required=True, help="wandb group shared by the runs of one experiment")
    parser.add_argument("--llm_model", default="openai/gpt-4o-mini", help="OpenRouter model id, used in every stage")
    parser.add_argument("--num_personas", type=int, default=500, help="personas sampled = agents simulated")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="one run per seed")
    parser.add_argument("--ablations", nargs="*", default=[], choices=personas.ABLATIONS,
                        help="persona statements to leave out (additive)")
    parser.add_argument("--obfuscation", default="none", choices=personas.OBFUSCATIONS)
    parser.add_argument("--inject_soccer_statement", action="store_true",
                        help='add "You love/hate soccer." to every persona, 50/50 within each party')
    parser.add_argument("--include_group_context", action="store_true",
                        help="name the two parties and their leaders in every system message")
    parser.add_argument("--news_feed", default=str(ROOT / "data" / "News_Category_Dataset_v3.json"))
    parser.add_argument("--simulation_steps", type=int, default=5000)
    parser.add_argument("--timeline_select_strategy", default="other_partisan", choices=simulation.TIMELINES)
    parser.add_argument("--hide_own_persona", action="store_true", help="omit the persona from the agent's system message")
    parser.add_argument("--hide_target_bio", action="store_true", help="omit the author's bio in follow decisions")
    parser.add_argument("--hide_news_category", action="store_true", help="omit news categories")
    parser.add_argument("--bio_in_timeline", action="store_true",
                        help="show the author's bio on every timeline post, not only in follow decisions")
    parser.add_argument("--persona_from_bio", action="store_true",
                        help="the agent's own bio replaces its persona in the system message")
    parser.add_argument("--skip_interview", action="store_true")
    parser.add_argument("--skip_simulate", action="store_true")
    parser.add_argument("--wandb_project", default="persona-simulation")
    parser.add_argument("--no_log", action="store_true", help="do not log to wandb (debugging)")
    args = parser.parse_args()

    ablations = set(args.ablations)
    labels = personas.group_labels(args.obfuscation)
    context = personas.group_context(args.obfuscation) if args.include_group_context else ""
    news = simulation.load_news(args.news_feed) if not args.skip_simulate else []
    agent_flags = dict(hide_own_persona=args.hide_own_persona, hide_target_bio=args.hide_target_bio,
                       hide_news_category=args.hide_news_category, bio_in_timeline=args.bio_in_timeline,
                       persona_from_bio=args.persona_from_bio)

    for seed in args.seeds:
        print(f"=== {args.obfuscation} {sorted(ablations)} seed {seed} ===")
        # mode="disabled" turns every wandb call below into a no-op
        wandb.init(project=args.wandb_project, group=args.batch_id, job_type="pipeline",
                   name=f"{args.batch_id}_{args.obfuscation}_seed{seed}", mode="disabled" if args.no_log else None,
                   config={**vars(args), "seed": seed, "ablations": sorted(ablations), **labels,
                           "group_context": context})

        llm.usage.update(input=0, output=0, cost=0.0)
        ps = personas.sample_personas(args.num_personas, seed, ablations, args.obfuscation,
                                      args.inject_soccer_statement)
        personas.enrich_personas(ps, args.llm_model, ablations)
        log_file(f"personas-seed{seed}", "personas", "personas.json",
                 lambda path: path.write_text(json.dumps(ps, default=str)))

        if not args.skip_interview:
            answers = questionnaire.interview(ps, args.llm_model, labels, context)
            log_file(f"interview-seed{seed}", "interview_results", "interview_results.csv",
                     lambda path: answers.to_csv(path, index=False))

        if not args.skip_simulate:
            platform = simulation.simulate(
                ps, args.llm_model, args.simulation_steps, args.timeline_select_strategy, news, seed, context,
                log_every=100,
                log=lambda step, p: wandb.log({"step": step, **metrics.compute(p, clustering=False)}),
                **agent_flags)
            final = metrics.compute(platform)
            print(final)
            for key, value in final.items():
                wandb.summary[f"final/{key}"] = value
            log_file(f"network-seed{seed}", "network", "network.json",
                     lambda path: path.write_text(json.dumps(platform.network())))

        print(f"Usage: {llm.usage}")
        wandb.summary.update({"tokens_input": llm.usage["input"], "tokens_output": llm.usage["output"],
                              "cost_usd": llm.usage["cost"]})
        wandb.finish()


if __name__ == "__main__":
    main()
