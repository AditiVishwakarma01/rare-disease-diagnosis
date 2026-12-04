"""Small dependency-light smoke test for the MCTS policy."""
import numpy as np

from mcts import MCTSPolicy


class ToyBeliefModel:
    def __init__(self):
        self.n = 6
        self.prior_belief = np.full(self.n, 1.0 / self.n)
        self._present = {
            "q0": np.array([0.90, 0.80, 0.20, 0.15, 0.10, 0.05]),
            "q1": np.array([0.10, 0.20, 0.80, 0.85, 0.90, 0.95]),
            "q2": np.array([0.75, 0.25, 0.70, 0.30, 0.60, 0.40]),
        }
        self.u = 0.10

    def prior(self):
        return self.prior_belief.copy()

    def obs_prob_all(self, response, question):
        present = self._present[question]
        if response == "present":
            return (1.0 - self.u) * present
        if response == "absent":
            return (1.0 - self.u) * (1.0 - present)
        if response == "unknown":
            return np.full(self.n, self.u)
        raise ValueError(response)

    def belief_update(self, belief, question, response):
        if response == "unknown":
            return belief.copy()
        updated = belief * self.obs_prob_all(response, question)
        total = updated.sum()
        return updated / total if total > 0 else self.prior()


class ToyCandidateGenerator:
    def __init__(self, model):
        self.model = model
        self.rng = np.random.default_rng(1)

    def __call__(self, belief, asked, k=20):
        already_asked = {question for question, _ in asked}
        return [q for q in ("q0", "q1", "q2") if q not in already_asked][:k]


def main():
    model = ToyBeliefModel()
    candidate_generator = ToyCandidateGenerator(model)
    policy = MCTSPolicy(candidate_generator, simulations=30, depth=3, candidate_k=3)
    choice = policy(
        model,
        model.prior(),
        ["q0", "q1", "q2"],
        np.random.default_rng(42),
        [],
    )
    assert choice in {"q0", "q1", "q2"}, choice
    print(f"MCTS smoke test passed; selected {choice}")


if __name__ == "__main__":
    main()
