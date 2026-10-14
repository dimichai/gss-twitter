"""Network metrics of a (finished) simulation, from the users and follow links."""

import networkx as nx
import numpy as np

PARTIES = ("Democrat", "Republican")


def ei_index(links, group_of: dict) -> float | None:
    """Krackhardt & Stern E-I index (external - internal) / (external + internal) over
    links whose two ends both have a group. -1: fully within groups, +1: fully across."""
    pairs = [(group_of.get(a), group_of.get(b)) for a, b in links]
    pairs = [(g, h) for g, h in pairs if g is not None and h is not None]
    if not pairs:
        return None
    internal = sum(g == h for g, h in pairs)
    return (len(pairs) - 2 * internal) / len(pairs)


def gini(values) -> float:
    x = np.asarray(values, dtype=float)
    return np.abs(x[:, None] - x[None, :]).sum() / (2 * len(x) * x.sum())


def modularity_dem_rep(links, party: dict) -> float | None:
    """Modularity of the Democrat/Republican partition of the follow network restricted
    to Democrats and Republicans (non-partisans and their links left out)."""
    dem_rep = {i: p for i, p in party.items() if p in PARTIES}
    G = nx.DiGraph()
    G.add_nodes_from(dem_rep)
    G.add_edges_from((a, b) for a, b in links if a in dem_rep and b in dem_rep)
    communities = [{i for i, p in dem_rep.items() if p == q} for q in PARTIES]
    if not all(communities) or G.number_of_edges() == 0:
        return None
    return nx.community.modularity(G, communities)


def compute(platform, clustering: bool = True) -> dict:
    users = platform.agents
    party = {u.identifier: u.persona["party"] for u in users}
    dem_rep = {i: p for i, p in party.items() if p in PARTIES}
    followers = [u.followers for u in users]
    reposts = [p.reposts for p in platform.posts]
    m = {"num_connections": len(platform.links), "num_posts": len(platform.posts)}

    if platform.links:
        m["EI_index"] = ei_index(platform.links, party)  # all parties, incl. non-partisans
    if (ei := ei_index(platform.links, dem_rep)) is not None:
        m["EI_index_dem_rep"] = ei
    if sum(followers) > 0:
        m["gini_followers"] = gini(followers)
    if sum(reposts) > 0:
        m["gini_reposts"] = gini(reposts)
    if platform.posts:
        partisanship = [abs(u.persona["partisan"]) for u in users]
        retweets = [sum(p.reposts for p in platform.posts if p.author is u) for u in users]
        m["correlation_followers_partisan"] = np.corrcoef(partisanship, followers)[0, 1]
        m["correlation_retweets_partisan"] = np.corrcoef(partisanship, retweets)[0, 1]

    if platform.links:
        G = nx.DiGraph()
        G.add_nodes_from(party)
        G.add_edges_from(platform.links)
        m["network_density"] = nx.density(G)
        m["network_reciprocity"] = nx.overall_reciprocity(G)
        if (q := modularity_dem_rep(platform.links, party)) is not None:
            m["modularity_dem_rep"] = q
        if clustering:  # directed clustering (Fagiolo, 2007); slow, so only when asked
            m["avg_clustering_coefficient"] = float(np.mean(list(nx.clustering(G).values())))
    return m


if __name__ == "__main__":
    links = [(1, 2), (2, 1), (1, 3)]
    assert ei_index(links, {1: "D", 2: "D", 3: "R"}) == -1 / 3
    assert ei_index(links, {1: "D", 3: "R"}) == 1.0  # node 2 has no group
    assert gini([1, 1, 1]) == 0 and abs(gini([0, 0, 1]) - 2 / 3) < 1e-12
    print("ok")
