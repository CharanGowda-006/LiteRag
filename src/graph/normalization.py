"""Conservative normalization and unique acronym aliases."""
import re
import unicodedata
from collections import defaultdict


def normalize_entity(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = " ".join(re.findall(r"[^\W_]+", text, flags=re.UNICODE))
    return re.sub(r"^the\s+", "", text).strip()


def acronym(text):
    words = normalize_entity(text).split()
    if not 2 <= len(words) <= 8:
        return ""
    return "".join(w[0] for w in words if w not in {"of", "the", "and", "for"})


def build_aliases(names):
    candidates = defaultdict(set)
    for name in names:
        short = acronym(name)
        if len(short) >= 2:
            candidates[short].add(name)
    return {short: next(iter(values)) for short, values in candidates.items()
            if len(values) == 1 and short not in names}


def resolve_entity(text, aliases):
    name = normalize_entity(text)
    return aliases.get(name, name)
