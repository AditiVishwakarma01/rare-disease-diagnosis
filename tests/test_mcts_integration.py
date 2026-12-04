"""Synthetic integration test for registering and running MCTS in evaluation."""
import numpy as np

from evaluation import run_episode
from mcts import MCTSPolicy
from policies import make_policies


class ToyBeliefModel:
    def __init__(self):
        self.n = 6
        self._present = {
            "q0": np.array([0.90, 0.80, 0.20, 0.15, 0.10, 0.05]),
            "q1": np.array([0.10, 0.20, 0.80, 0.85, 0.90, 0.95]),
            "q2": np.array([0.75, 0.25, 0.70, 0.30, 0.60, 0.40]),
        }

    def prior(self):
        return np.full(self.n, 1.0 / self.n)

    def obs_prob_all(self, response, question):
        p = self._present[question]
        if response == "present":
            return 0.9 * p
        if response == "absent":
            return 0.9 * (1.0 - p)
        if response == "unknown":
            return np.full(self.n, 0.1)
        raise ValueError(response)

    def belief_update(self, belief, question, response):
        if response == "unknown":
            return belief.copy()
        updated = belief * self.obs_prob_all(response, question)
        return updated / updated.sum()


class ToyCandidateGenerator:
    """Callable test double matching CandidateGenerator's public interface."""
    def __init__(self, model):
        self.model = model
        self.rng = np.random.default_rng(123)

    def __call__(self, belief, asked, k=20):
        excluded = {q for q, _ in asked}
        return [q for q in ("q0", "q1", "q2") if q not in excluded][:k]


class ToyCase:
    d = 0
    disease_id = "TOY:DISEASE"
    seeds = []


class ToySimulator:
    lam = 0.0
    eps = 0.0
    u = 0.0
    n_seeds = 0

    def answer(self, case, question, rng=None):
        return "present" if question == "q0" else "absent"


def main():
    model = ToyBeliefModel()
    candgen = ToyCandidateGenerator(model)
    policies = make_policies(candgen)

    assert isinstance(policies.get("mcts"), MCTSPolicy), (
        "make_policies(candgen) did not register MCTS"
    )
    expected = {"random", "static", "static_global", "greedy_ig", "greedy_top5", "mcts"}
    assert expected.issubset(policies), f"Missing policies: {expected - set(policies)}"

    # Use a smaller search budget to keep this synthetic test fast.
    policies["mcts"].simulations = 30
    policies["mcts"].candidate_k = 3

    _, rank_trace, asked = run_episode(
        case=ToyCase(),
        model=model,
        policy=policies["mcts"],
        candgen=candgen,
        sim=ToySimulator(),
        budget=3,
        answer_rng=np.random.default_rng(11),
        policy_rng=np.random.default_rng(22),
        k=3,
    )

    assert len(asked) > 0, "MCTS did not ask any questions"
    assert len(rank_trace) == 4, f"Unexpected trace length: {len(rank_trace)}"
    assert all(q in {"q0", "q1", "q2"} for q, _ in asked)
    print(f"MCTS evaluation integration passed; questions asked: {len(asked)}")


if __name__ == "__main__":
    main()
