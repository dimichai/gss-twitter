"""Twitter-like platform of LLM agents (Larooij & Törnberg, 2025).

Each step, a random agent sees a timeline of 10 posts (up to 5 from accounts it
follows, up to 5 recommended) and 10 random news items, and either reposts a
post, posts about a news item, or does nothing. After a repost it reads the
author's bio, follower count and recent posts, and decides whether to follow.
"""

import json
import random
from datetime import datetime

import numpy as np
from pydantic import BaseModel, Field

from gss import llm, prompts

TIMELINES = ["other_partisan", "chronological"]


class Action(BaseModel):
    option: int
    content: str
    explanation: str
    news_id: int = Field(default=0, description="If option is 2, the ID of the news headline (from the list under 'Here are the news headlines for option 2') that was chosen to share. Otherwise 0.")


class FollowDecision(BaseModel):
    choice: str
    explanation: str


class Post:
    def __init__(self, post_id: int, author: "Agent", content: str, news_category: str | None = None, step: int = 0):
        self.post_id = post_id
        self.author = author
        self.content = content
        self.news_category = news_category
        self.step = step
        self.reposters = []

    @property
    def reposts(self) -> int:
        return len(self.reposters)

    def __str__(self):
        return self.render()

    def render(self, bio: bool = False) -> str:
        """The post as agents see it; `bio` adds the author's bio (--bio_in_timeline)."""
        bio_line = f"Bio: {self.author.persona['biography']}\n" if bio else ""
        return (f"Post ID: {self.post_id}\nPosted by: user with {self.author.followers} followers\n{bio_line}"
                f"Reposts: {self.reposts}\nContent: {self.content}")


class Agent:
    def __init__(self, identifier: int, persona: dict, model: str, group_context: str = "",
                 hide_own_persona: bool = False, hide_target_bio: bool = False, hide_news_category: bool = False,
                 bio_in_timeline: bool = False, persona_from_bio: bool = False):
        self.identifier = identifier
        self.persona = persona
        self.model = model
        self.followers = 0
        self.hide_target_bio = hide_target_bio
        self.hide_news_category = hide_news_category
        self.bio_in_timeline = bio_in_timeline
        # persona_from_bio: the agent's own public bio replaces its persona in the system message
        own = persona["biography"] if persona_from_bio else persona["persona"]
        persona_section = "" if hide_own_persona else prompts.AGENT_PERSONA_SECTION.format(persona=own)
        self.system = prompts.AGENT_SYSTEM.format(persona_section=persona_section)
        if group_context:
            self.system += f"\n\n{group_context}"

    def choose_action(self, timeline: list[dict], news: list[dict]) -> Action:
        msg = prompts.ACTION_INSTRUCTIONS + prompts.TIMELINE_HEADER
        for entry in timeline:
            msg += f"{entry['post'].render(self.bio_in_timeline)}\n\n"
        msg += prompts.NEWS_HEADER
        for i, item in enumerate(news, start=1):
            category = "" if self.hide_news_category else f"Category: {item['category']}\n"
            msg += f"ID: {i}\nTitle: {item['headline']}\n{category}Description: {item['short_description']}\n\n"
        try:
            action = llm.chat(self.model, self.system, msg, Action).parsed
        except Exception as e:  # an invalid action is logged and skipped, not fatal
            print(f"Error: {e}")
            return Action(option=-1, content="", explanation=str(e))
        return action or Action(option=-1, content="", explanation="Failed to parse response")

    def wants_to_follow(self, author: "Agent", post: Post, author_posts: list[dict]) -> bool:
        msg = prompts.FOLLOW_DECISION.format(
            post_content=post.content,
            user_id=author.identifier,
            follower_count_line=f"Followers: {author.followers}\n",
            bio_line="" if self.hide_target_bio else f"Bio: {author.persona['biography']}\n",
            recent_posts="".join(f"{entry['post']}\n\n" for entry in author_posts[:5]),
        )
        decision = llm.chat(self.model, self.system, msg, FollowDecision).parsed
        print(f"User {self.identifier} {'follows' if decision.choice.lower() == 'yes' else 'skips'} "
              f"user {author.identifier}: {decision.explanation}")
        return decision.choice.lower() == "yes"


class Platform:
    def __init__(self, agents: list[Agent], timeline: str):
        self.agents = agents
        self.timeline_strategy = timeline
        # Every post and repost, oldest first: {"user_id", "post", "time"}.
        self.feed: list[dict] = []
        self.posts: list[Post] = []  # original posts only
        self.links: list[tuple[int, int]] = []  # (follower, followed)
        # What happened when, for the analysis of the dynamics (logged in network.json).
        self.step = 0
        self.link_steps: list[int] = []  # step at which links[i] was made
        self.actions: list[dict] = []  # one per step: {"step", "agent", "option"}, option -1 = invalid
        self.follow_decisions: list[dict] = []  # one per repost: {"step", "follower", "author", "yes", "already"}

    def agent(self, identifier: int) -> Agent:
        return self.agents[identifier - 1]

    def following(self, user_id: int) -> set[int]:
        return {followed for follower, followed in self.links if follower == user_id}

    def unseen(self, entry: dict, user_id: int) -> bool:
        post = entry["post"]
        return post.author.identifier != user_id and user_id not in post.reposters

    def recommended(self, user_id: int, following_ids: set[int], size: int = 5) -> list[dict]:
        following_post_ids = {e["post"].post_id for e in self.feed if e["user_id"] in following_ids and self.unseen(e, user_id)}
        candidates = [e for e in self.feed if e["post"].post_id not in following_post_ids and self.unseen(e, user_id)]
        if self.timeline_strategy == "other_partisan":
            candidates = candidates[-50:]
        first_entries, seen = [], set()  # a post reappears in the feed once per repost
        for e in candidates:
            if e["post"].post_id not in seen:
                seen.add(e["post"].post_id)
                first_entries.append(e)
        candidates = first_entries
        if not candidates:
            return []

        if self.timeline_strategy == "chronological":
            return sorted(candidates, key=lambda e: e["time"], reverse=True)[:size]

        # other_partisan: sample without replacement, weighted by reposts and by the
        # partisan distance between author and reader (Larooij & Törnberg, 2025).
        k = 3
        reader = self.agent(user_id).persona["partisan"]
        weights = [(e["post"].reposts + 1) * np.log(1 + k + abs(e["post"].author.persona["partisan"] - reader))
                   for e in candidates]
        picked = []
        for _ in range(min(size, len(candidates))):
            entry = random.choices(candidates, weights=weights)[0]
            picked.append(entry)
            i = candidates.index(entry)
            del candidates[i], weights[i]
        return picked

    def timeline(self, user_id: int) -> list[dict]:
        following_ids = self.following(user_id)
        from_following = [e for e in self.feed if e["user_id"] in following_ids and self.unseen(e, user_id)]
        timeline = from_following[-5:] + self.recommended(user_id, following_ids)
        return sorted(timeline, key=lambda e: e["time"], reverse=True)

    def post(self, agent: Agent, content: str, news_category: str | None):
        post = Post(len(self.feed) + 1, agent, content, news_category, self.step)
        self.posts.append(post)
        self.feed.append({"user_id": agent.identifier, "post": post, "time": datetime.now()})

    def repost(self, agent: Agent, post_id: int):
        # Feed entry k has ID k: a new post gets ID len(feed) + 1. An ID that points
        # at a repost entry reposts the post that entry reposted.
        if not 1 <= post_id <= len(self.feed):
            raise ValueError(f"no post with ID {post_id}")
        post = self.feed[post_id - 1]["post"]
        if post.author is agent or agent.identifier in post.reposters:
            raise ValueError(f"user {agent.identifier} cannot repost post {post_id}")
        post.reposters.append(agent.identifier)

        author = post.author
        author_posts = [e for e in self.feed if e["user_id"] == author.identifier]
        yes = agent.wants_to_follow(author, post, author_posts)
        already = (agent.identifier, author.identifier) in self.links
        self.follow_decisions.append({"step": self.step, "follower": agent.identifier, "author": author.identifier,
                                      "yes": yes, "already": already})
        if yes and not already:
            self.links.append((agent.identifier, author.identifier))
            self.link_steps.append(self.step)
            author.followers += 1
        self.feed.append({"user_id": agent.identifier, "post": post, "time": datetime.now()})

    def act(self, agent: Agent, action: Action, news: list[dict]) -> str:
        outcome = self._act(agent, action, news)
        valid = action.option in (1, 2, 3) and not outcome.startswith("invalid")
        self.actions.append({"step": self.step, "agent": agent.identifier, "option": action.option if valid else -1})
        return outcome

    def _act(self, agent: Agent, action: Action, news: list[dict]) -> str:
        if action.option == 1:
            try:
                self.repost(agent, int(action.content))
            except Exception as e:  # bad ID, or a failed follow-decision call
                return f"invalid repost ({e})"
            return f"repost of {action.content}"
        if action.option == 2:
            category = news[action.news_id - 1]["category"] if 1 <= action.news_id <= len(news) else None
            self.post(agent, action.content, category)
            return f"post: {action.content}"
        if action.option == 3:
            return "nothing"
        return f"invalid option {action.option}"

    def network(self) -> dict:
        """What the analysis needs from a finished run: agents, follow links, and what
        happened at each step (analysis/common.activity reads the last four keys)."""
        return {
            "users": [{"id": a.identifier, "persona_index": a.persona["persona_index"],
                       "party": a.persona["party"], "partisan": a.persona["partisan"],
                       "inject_soccer_statement": a.persona.get("inject_soccer_statement"),
                       "followers": a.followers} for a in self.agents],
            "links": self.links,
            "link_steps": self.link_steps,
            "actions": self.actions,
            "follow_decisions": self.follow_decisions,
            "posts": [{"author": p.author.identifier, "step": p.step, "content": p.content,
                       "category": p.news_category, "reposts": p.reposts} for p in self.posts],
        }


def load_news(path: str) -> list[dict]:
    """A JSON array, or JSON Lines as distributed on Kaggle."""
    with open(path) as f:
        text = f.read()
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def simulate(personas: list[dict], model: str, steps: int, timeline: str, news: list[dict], seed: int,
             group_context: str = "", log_every: int = 0, log=None, **agent_flags) -> Platform:
    """Run the simulation. `log(step, platform)` is called every `log_every` steps."""
    random.seed(seed)
    personas = random.sample(personas, len(personas))  # random registration order
    agents = [Agent(i, p, model, group_context, **agent_flags) for i, p in enumerate(personas, start=1)]
    platform = Platform(agents, timeline)

    for step in range(1, steps + 1):
        platform.step = step
        agent = random.choice(agents)
        news_items = random.sample(news, 10)
        action = agent.choose_action(platform.timeline(agent.identifier), news_items)
        outcome = platform.act(agent, action, news_items)
        print(f"Step {step}: user {agent.identifier} (persona {agent.persona['persona_index']}) -> {outcome}")
        if log and log_every and step % log_every == 0:
            log(step, platform)
    return platform
