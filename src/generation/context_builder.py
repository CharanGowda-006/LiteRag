"""Build a bounded, source-traceable context from retrieved evidence only."""
from dataclasses import dataclass
from itertools import combinations
import re

from src.graph.construction import enode, pnode
from src.retrieval.baselines import token_count

TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def truncate_tokens(text, limit):
    if limit <= 0:
        return ""
    spans = list(TOKEN.finditer(text))
    return text if len(spans) <= limit else text[:spans[limit - 1].end()]


@dataclass
class Context:
    text: str
    paragraph_ids: list
    relationships: list
    token_count: int
    truncated: bool


def build_context(row, evidence_ids, graph, semantic, budget, relationship_fraction=.15, hub_degree=50):
    if budget < 1 or not 0 <= relationship_fraction <= 1:
        raise ValueError("Invalid context budget or relationship fraction")
    paragraphs = {p["id"]: p for p in row["paragraphs"]}
    ids = list(dict.fromkeys(evidence_ids))
    if not set(ids) <= set(paragraphs):
        raise ValueError("Evidence must belong to the question")
    order = {p: i for i, p in enumerate(ids)}
    ranked = sorted(ids, key=lambda p: (-float(semantic[p]), order[p], p))
    reserve = int(budget * relationship_fraction)
    body_limit = budget - reserve
    chunks, selected, truncated = [], [], False
    used = 0
    for pid in ranked:
        p = paragraphs[pid]
        header = f"[{pid}] {p['title']}\n"
        available = body_limit - used - token_count(header)
        if available < 1:
            truncated = True
            continue
        text = truncate_tokens(p["text"], available)
        chunk = header + text
        if text != p["text"]:
            truncated = True
        chunks.append(chunk)
        selected.append(pid)
        used += token_count(chunk)
    relationships, lines = [], []
    for a, b in combinations(selected, 2):
        shared = set(graph.nodes[pnode(a)]["entities"]) & set(graph.nodes[pnode(b)]["entities"])
        for entity in sorted(shared):
            if graph.nodes[enode(entity)].get("paragraph_degree", 1) > hub_degree:
                continue
            line = f"[{a}] and [{b}] share entity: {entity}."
            if used + token_count(line) > budget:
                truncated = True
                continue
            lines.append(line)
            relationships.append({"paragraph_ids": [a, b], "entity": entity})
            used += token_count(line)
    text = "\n\n".join(chunks + lines)
    return Context(text, selected, relationships, token_count(text), truncated or len(selected) < len(ids))
