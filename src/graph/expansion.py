"""Candidate-restricted graph frontier for later adaptive policies."""
from dataclasses import dataclass
from time import perf_counter

from .construction import enode, pnode


@dataclass(frozen=True)
class FrontierItem:
    paragraph_id: str
    depth: int
    score: float
    parent: str


def dynamic_threshold(confidence, config):
    low, high = config["threshold_low"], config["threshold_high"]
    if not 0 <= low <= high <= 1:
        raise ValueError("Expected 0 <= threshold_low <= threshold_high <= 1")
    return low + (high - low) * min(1.0, max(0.0, float(confidence)))


class GraphFrontier:
    """One expansion retrieves one frontier paragraph and discovers its neighbors."""
    def __init__(self, graph, candidate_ids, anchor_ids, semantic_scores, config,
                 confidence, max_depth=None):
        self.graph = graph
        self.allowed = set(candidate_ids)
        self.visited = set(anchor_ids)
        if not self.visited <= self.allowed:
            raise ValueError("Anchors must belong to the question")
        self.semantic = semantic_scores
        self.config = config
        self.threshold = dynamic_threshold(confidence, config)
        self.max_depth = config.get("max_depth", 3) if max_depth is None else max_depth
        self.items = {}
        self.traversal_seconds = 0.0
        self.edges_examined = 0
        for pid in sorted(self.visited):
            self._discover(pid, 1)

    def _discover(self, pid, depth):
        if depth > self.max_depth:
            return
        start = perf_counter()
        node = pnode(pid)
        neighbors = {}
        for adjacent in self.graph.neighbors(node):
            self.edges_examined += 1
            data = self.graph.nodes[adjacent]
            if data["kind"] == "paragraph":
                other = adjacent[2:]
                relations = self.graph[node][adjacent]["relations"]
                neighbors[other] = max(neighbors.get(other, 0),
                                       max(relations.values(), default=0))
            elif data["kind"] == "entity":
                degree = data.get("paragraph_degree", 1)
                if degree > self.config["hub_degree"]:
                    continue
                for linked in self.graph.neighbors(adjacent):
                    self.edges_examined += 1
                    if self.graph.nodes[linked]["kind"] == "paragraph":
                        other = linked[2:]
                        neighbors[other] = max(neighbors.get(other, 0), 1.0 / max(1, degree))
        for other, link in neighbors.items():
            if other not in self.allowed or other in self.visited:
                continue
            similarity = max(0.0, float(self.semantic[other]))
            if similarity < self.threshold:
                continue
            score = 0.7 * similarity + 0.3 * min(1.0, link)
            item = FrontierItem(other, depth, score, pid)
            previous = self.items.get(other)
            if previous is None or (depth, -score, pid) < (previous.depth, -previous.score, previous.parent):
                self.items[other] = item
        self.traversal_seconds += perf_counter() - start

    def expand(self):
        item = self.peek()
        if item is None:
            return None
        del self.items[item.paragraph_id]
        self.visited.add(item.paragraph_id)
        self._discover(item.paragraph_id, item.depth + 1)
        return item

    def peek(self):
        return min(self.items.values(), key=lambda x: (-x.score, x.depth, x.paragraph_id),
                   default=None)
