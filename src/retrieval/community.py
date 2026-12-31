"""Query-to-paragraph community relevance, downweighting generic hubs."""
from src.graph.construction import enode, pnode


def community_scores(graph, qid, ids, hub_degree):
    names = graph.graph["query_entities"].get(qid, [])
    weights = {}
    for name in names:
        node = enode(name)
        if node in graph:
            data = graph.nodes[node]
            degree = data.get("paragraph_degree", 1)
            weight = min(1.0, hub_degree / max(1, degree))
            cid = data.get("community")
            weights[cid] = weights.get(cid, 0.0) + weight
    total = sum(weights.values())
    if not total:
        return [0.0] * len(ids)
    return [sum(weights.get(c, 0.0) for c in graph.nodes[pnode(pid)]["communities"]) / total
            for pid in ids]
