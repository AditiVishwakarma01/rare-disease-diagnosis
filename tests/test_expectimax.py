"""Synthetic tests for exact depth-2 expectimax."""
import numpy as np

from expectimax import Depth2ExpectimaxPolicy


class ToyBeliefModel:
    def __init__(self):
        self.n = 6
        self.calls = 0
        self._present = {
            "q0": np.array([0.90, 0.80, 0.20, 0.15, 0.10, 0.05]),
            "q1": np.array([0.10, 0.20, 0.80, 0.85, 0.90, 0.95]),
            "q2": np.array([0.75, 0.25, 0.70, 0.30, 0.60, 0.40]),
        }
        self.u = 0.10

    def obs_prob_all(self, response, question):
        self.calls += 1
        p = self._present[question]
        if response == "present":
            return (1.0 - self.u) * p
        if response == "absent":
            return (1.0 - self.u) * (1.0 - p)
        if response == "unknown":
            return np.full(self.n, self.u)
        raise ValueError(response)

    def belief_update(self, belief, question, response):
        if response == "unknown":
            return belief.copy()
        updated = belief * self.obs_prob_all(response, question)
        return updated / updated.sum()


class ToyCandidateGenerator:
    def __init__(self, model):
        self.model = model
        self.rng = np.random.default_rng(10)
        self._depth = {}

    def __call__(self, belief, asked, k=20):
        asked_questions = {q for q, _ in asked}
        return [q for q in ("q0", "q1", "q2") if q not in asked_questions][:k]


def main():
    model = ToyBeliefModel()
    candidate_generator = ToyCandidateGenerator(model)
    policy = Depth2ExpectimaxPolicy(candidate_generator, candidate_k=3)
    belief = np.full(6, 1.0 / 6.0, dtype=np.float64)

    choice = policy(
        model, belief, ["q0", "q1", "q2"], np.random.default_rng(7), []
    )
    assert choice in {"q0", "q1", "q2"}, choice
    assert set(policy.last_values) == {"q0", "q1", "q2"}
    assert all(0.0 <= value <= 1.0 for value in policy.last_values.values())
    # 9 first-step response-probability calls + 6 first-step update calls +
    # 18 second actions * (3 response-probability + 2 non-unknown update calls).
    assert model.calls == 105, f"Expected all depth-2 branches; got {model.calls} calls"

    model2 = ToyBeliefModel()
    policy2 = Depth2ExpectimaxPolicy(ToyCandidateGenerator(model2), candidate_k=3)
    choice2 = policy2(
        model2, belief, ["q0", "q1", "q2"], np.random.default_rng(7), []
    )
    assert choice2 == choice
    assert policy2.last_values == policy.last_values

    model3 = ToyBeliefModel()
    policy3 = Depth2ExpectimaxPolicy(ToyCandidateGenerator(model3), candidate_k=3)
    single_choice = policy3(
        model3, belief, ["q0"], np.random.default_rng(7), []
    )
    assert single_choice == "q0"
    assert np.isfinite(policy3.last_values["q0"])

    print("EXACT DEPTH-2 EXPECTIMAX TEST PASSED")
    print("Root action values:", policy.last_values)
    print("Chosen first question:", choice)
    print("All three response outcomes enumerated at both levels.")
    print("Deterministic for a fixed seed: yes")


if __name__ == "__main__":
    main()
