"""Retrieval and answer metrics. Missing annotations remain missing."""
from collections import Counter
import math
import re
import string


def normalize_answer(value):
    text = str(value).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_scores(prediction, answers):
    """SQuAD-style normalized exact match and token F1, maximized over aliases."""
    answers = [a for a in answers if isinstance(a, str) and a.strip()]
    if not answers:
        return {"answer_em": None, "answer_f1": None}
    pred = normalize_answer(prediction)
    em, f1 = 0., 0.
    for answer in answers:
        gold = normalize_answer(answer)
        em = max(em, float(pred == gold))
        p, g = pred.split(), gold.split()
        if not p or not g:
            score = float(p == g)
        else:
            overlap = sum((Counter(p) & Counter(g)).values())
            score = 2 * overlap / (len(p) + len(g))
        f1 = max(f1, score)
    return {"answer_em": em, "answer_f1": f1}


def answer_in_context(context, answers):
    """Match whole normalized answer phrases in the supplied context."""
    answers = [normalize_answer(a) for a in answers if isinstance(a, str) and a.strip()]
    if not answers:
        return None
    haystack = " " + normalize_answer(context) + " "
    return float(any(" " + a + " " in haystack for a in answers if a))


def evidence_scores(ranked_ids, gold_ids, k):
    if k < 1:
        raise ValueError("K must be positive")
    gold = set(gold_ids)
    if not gold:
        raise ValueError("Evidence metrics require nonempty gold")
    ranked = list(dict.fromkeys(ranked_ids))
    top = ranked[:k]
    hits = len(set(top) & gold)
    all_hits = len(set(ranked) & gold)
    dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(top) if p in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return {"precision_at_k": hits / k, "recall_at_k": hits / len(gold),
            "f1_at_k": 2 * hits / (k + len(gold)),
            "mrr_at_k": next((1 / (i + 1) for i, p in enumerate(top) if p in gold), 0.),
            "ndcg_at_k": dcg / ideal,
            "precision": all_hits / max(1, len(ranked)), "recall": all_hits / len(gold),
            "f1": 2 * all_hits / (len(ranked) + len(gold))}


def recovery_scores(initial_ids, final_ids, gold_ids):
    gold, initial, final = set(gold_ids), set(initial_ids), set(final_ids)
    if not gold or not initial <= final:
        raise ValueError("Recovery requires gold and monotonically accumulated evidence")
    missing = gold - initial
    recovered = missing & final
    return {"initial_sufficient": float(not missing),
            "initial_recall": len(gold & initial) / len(gold),
            "initial_missing": float(bool(missing)),
            "recovered_any": float(bool(recovered)),
            "recovered_all": float(bool(missing) and missing <= final),
            "missing_fraction_recovered": len(recovered) / len(missing) if missing else None}


def action_scores(actions, gold=None):
    actions = [a for a in actions if not a.get("forced", False)]
    expands = [a for a in actions if a["action"] == 1]
    stops = [a for a in actions if a["action"] == 0]
    successful = sum(a.get("expanded_id") is not None for a in expands)
    result = {"expand_count": len(expands), "stop_count": len(stops),
              "episode_length": len(actions),
              "expansion_execution_rate": successful / len(expands) if expands else None}
    if gold is not None:
        gold = set(gold)
        result["expansion_success_rate"] = (
            sum(a.get("expanded_id") in gold for a in expands) / len(expands) if expands else None)
    return result
