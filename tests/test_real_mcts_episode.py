import numpy as np

from data_loader import load_or_build_kb, splits
from patient_simulator import PatientSimulator
from bayesian_model import BayesianBeliefModel
from candidates import CandidateGenerator
from evaluation import episode_rngs, run_episode
from mcts import MCTSPolicy


def main():
    kb = load_or_build_kb()
    dev, _ = splits(kb)

    sim = PatientSimulator(
        kb, lam=0.15, eps=0.05, u=0.2,
        n_seeds=3, seed=20261122
    )

    model = BayesianBeliefModel(
        kb, beta=0.01, eps=0.05, u=0.2
    )

    candgen = CandidateGenerator(kb, model)

    case = sim.case(
        int(dev[0]),
        rng=np.random.default_rng(20261204)
    )

    answer_rng, policy_rng, cand_rng = episode_rngs(
        20261204, 0
    )
    candgen.rng = cand_rng

    policy = MCTSPolicy(
        candgen,
        simulations=20,
        depth=2,
        candidate_k=20
    )

    _, trace, asked = run_episode(
        case, model, policy, candgen, sim,
        budget=3,
        answer_rng=answer_rng,
        policy_rng=policy_rng,
        k=20
    )

    print("\nREAL HPO MCTS EPISODE COMPLETED")
    print("Disease ID:", case.disease_id)
    print("Initial symptoms:", case.seeds)
    print("Questions asked:", len(asked))

    for i, (question, response) in enumerate(asked, 1):
        print(f"Question {i}: {question} -> {response}")

    print("Initial rank:", trace[0])
    print("Final rank:", trace[-1])


if __name__ == "__main__":
    main()
