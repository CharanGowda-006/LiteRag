"""Training-only potential shaping with an absorbing terminal state."""
from collections.abc import Mapping

VARIANTS = ("evidence_only", "expansion_penalty", "token_cost", "full")


def fbeta(retrieved, gold, beta=1.0):
    if beta <= 0 or not gold:
        raise ValueError("F-beta requires beta > 0 and nonempty supporting labels")
    retrieved, gold = set(retrieved), set(gold)
    b2 = beta * beta
    return (1 + b2) * len(retrieved & gold) / (len(retrieved) + b2 * len(gold))


class EvidenceReward:
    """Gold is kept in this training-only object and never added to observations."""
    def __init__(self, labels: Mapping, config, gamma, variant=None):
        self.labels = {qid: frozenset(ids) for qid, ids in labels.items()}
        if not self.labels or any(not ids for ids in self.labels.values()):
            raise ValueError("Reward requires nonempty supporting labels")
        self.config = config
        self.gamma = float(gamma)
        self.variant = variant or config["variant"]
        if self.variant not in VARIANTS or not 0 <= self.gamma <= 1:
            raise ValueError("Invalid reward variant or discount factor")
        if config["beta"] <= 0 or config["token_scale"] <= 0 or config["traversal_scale"] <= 0:
            raise ValueError("Reward beta and cost scales must be positive")
        weights = ("shaping_weight", "cost_coefficient", "terminal_quality_weight",
                   "terminal_sufficiency_bonus", "operation_weight", "new_paragraph_weight",
                   "irrelevant_weight", "token_weight", "traversal_weight")
        if any(config[k] < 0 for k in weights):
            raise ValueError("Reward coefficients must be nonnegative")

    def __call__(self, transition):
        c = self.config
        gold = self.labels[transition["question_id"]]
        before, after = set(transition["before_ids"]), set(transition["after_ids"])
        if not before <= after:
            raise ValueError("Evidence must accumulate monotonically")
        added = after - before
        terminal = bool(transition["terminated"])
        phi_before = fbeta(before, gold, c["beta"])
        phi_evidence = fbeta(after, gold, c["beta"])
        # The absorbing terminal state has zero potential. Final evidence
        # quality is paid separately as the task's terminal reward.
        phi_next = 0.0 if terminal else phi_evidence
        shaping = c["shaping_weight"] * (self.gamma * phi_next - phi_before)
        cost_operation = cost_paragraphs = cost_irrelevant = cost_tokens = cost_traversal = 0.0
        if added:
            if self.variant in ("expansion_penalty", "full"):
                cost_operation = c["operation_weight"]
                cost_paragraphs = c["new_paragraph_weight"] * len(added)
            if self.variant == "full":
                cost_irrelevant = c["irrelevant_weight"] * len(added - gold)
                cost_traversal = c["traversal_weight"] * transition["edges_examined"] / c["traversal_scale"]
            if self.variant in ("token_cost", "full"):
                cost_tokens = c["token_weight"] * transition["new_tokens"] / c["token_scale"]
        cost = cost_operation + cost_paragraphs + cost_irrelevant + cost_tokens + cost_traversal
        penalty = c["cost_coefficient"] * cost
        quality = c["terminal_quality_weight"] * phi_evidence if terminal else 0.0
        sufficiency = c["terminal_sufficiency_bonus"] * float(gold <= after) if terminal else 0.0
        reward = shaping - penalty + quality + sufficiency
        return reward, {"potential_before": phi_before, "potential_after_evidence": phi_evidence,
                        "potential_next": phi_next, "shaping": shaping,
                        "cost_operation": cost_operation, "cost_paragraphs": cost_paragraphs,
                        "cost_irrelevant": cost_irrelevant, "cost_tokens": cost_tokens,
                        "cost_traversal": cost_traversal, "cost_total": cost,
                        "cost_penalty": penalty, "terminal_quality": quality,
                        "terminal_sufficiency": sufficiency, "reward_total": reward}
