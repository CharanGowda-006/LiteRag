"""MTL-QA adapter and directed KB graph. No evidence labels are inferred."""
import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

TOPIC = re.compile(r"\[([^\]]+)\]")

def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))

def load_split(path):
    rows, seen, counts = [], set(), {"read": 0, "malformed": 0, "duplicates": 0}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"Question", "Answer", "Context"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected Question, Answer, Context columns")
        for line, row in enumerate(reader, 2):
            counts["read"] += 1
            q, a = (row.get(k) or "" for k in ("Question", "Answer"))
            answers = list(dict.fromkeys(x.strip() for x in a.split("|") if x.strip()))
            topics = TOPIC.findall(q)
            if not q.strip() or not answers or len(topics) != 1:
                counts["malformed"] += 1
                continue
            key = (normalize(q), tuple(sorted(normalize(x) for x in answers)))
            if key in seen:
                counts["duplicates"] += 1
                continue
            seen.add(key)
            rows.append({"id": f"{Path(path).stem}:{line}", "question": TOPIC.sub(r"\1", q).strip(),
                         "topic": topics[0], "answers": answers})
    counts["kept"] = len(rows)
    return rows, counts

class Graph:
    def __init__(self, path):
        self.names, self.index, self.edges = [], {}, []
        self.adj = defaultdict(list)
        self.rejected = self.duplicates = 0
        seen = set()
        with Path(path).open(encoding="utf-8-sig") as f:
            for line in f:
                parts = [x.strip() for x in line.rstrip("\r\n").split("|")]
                if len(parts) != 3 or not all(parts):
                    self.rejected += 1
                    continue
                h, r, t = parts
                if (h, r, t) in seen:
                    self.duplicates += 1
                    continue
                seen.add((h, r, t))
                hi, ti = self._entity(h), self._entity(t)
                i = len(self.edges)
                self.edges.append((hi, r, ti))
                self.adj[hi].append(i)
                if ti != hi:
                    self.adj[ti].append(i)

    def _entity(self, name):
        key = normalize(name)
        if key not in self.index:
            self.index[key] = len(self.names)
            self.names.append(name)
        return self.index[key]

    def link(self, question, topic=None):
        # Topic is the literal span in the question, never an answer annotation.
        if topic is not None and normalize(topic) in self.index:
            return [self.index[normalize(topic)]]
        words = normalize(question).split()
        matches = []
        for start in range(len(words)):
            for end in range(start + 1, len(words) + 1):
                key = " ".join(words[start:end])
                if key in self.index:
                    matches.append((end - start, start, self.index[key]))
        return [max(matches, key=lambda x: (x[0], -x[1]))[2]] if matches else []

    def text(self, i):
        h, r, t = self.edges[i]
        return f"{self.names[h]} {r.replace('_', ' ')} {self.names[t]}"

    def answer_ids(self, answers):
        return {self.index[normalize(a)] for a in answers if normalize(a) in self.index}

    def fingerprint(self):
        return hashlib.sha256("\n".join(self.text(i) for i in range(len(self.edges))).encode()).hexdigest()
