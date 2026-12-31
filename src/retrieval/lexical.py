"""BM25 over the current question's candidate paragraphs."""
import re

import numpy as np


def tokenize(text):
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def bm25_scores(question, paragraphs, k1=1.5, b=0.75):
    from rank_bm25 import BM25Okapi
    corpus = [tokenize(p["title"] + " " + p["text"]) for p in paragraphs]
    if not corpus or not any(corpus):
        return np.zeros(len(corpus), dtype=np.float32)
    return np.asarray(BM25Okapi(corpus, k1=k1, b=b).get_scores(tokenize(question)),
                      dtype=np.float32)
