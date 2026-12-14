# rare-disease-diagnosis
Planning-Based Adaptive Phenotype Acquisition for Rare-Disease Diagnosis — CS 5100 Fall 2026

A patient arrives with a few known symptoms. The agent keeps a probability over diseases and chooses which symptom to ask about next, so that the true disease ranks near the top after as few questions as possible. Questions are phenotype terms from the Human Phenotype Ontology, and answers can be present, absent or unknown. Everything is implemented in Python and NumPy, with no language model. This is a research prototype run on simulated patients, not a clinical tool.

## Layout

| Folder | Contents |
|---|---|
| `src/` | Belief model, information gain, candidate generation, simulator, MCTS, policies, evaluation |
| `experiments/` | One runner per experiment (E1 to E4d) and the development pilots |
| `tests/` | Unit tests and standalone validation scripts |
| `results/` | Result files and run logs for every reported experiment, development and held-out test |
| `notes/` | Working notes on the belief model |

Belief model, data loading, candidate generation, metrics and the ranking baselines are Srujan's (see `notes/belief_model_findings.md`). The MCTS planner, the exact expectimax comparator, the vectorised candidate generator, the experiment runners and the test suite are Aditi's. The patient simulator, the policy module and the evaluation harness were started by Srujan and substantially revised by Aditi, and are described below.

## Setup

The data files are not stored in the repository. Download the versions listed in `DATA_VERSIONS.md` (`hp.json` and `phenotype.hpoa`) into `data/raw/`. The first run builds a cache in `data/processed/`.

    git clone https://github.com/AditiVishwakarma01/rare-disease-diagnosis.git
    cd rare-disease-diagnosis

    python3 -m venv .venv
    source .venv/bin/activate

    pip install numpy scipy matplotlib pytest

Run everything from the repository root.

## Tests

```bash
PYTHONPATH=src pytest -q
```

The automated suite contains 15 unit tests covering the patient simulator and the evaluation framework. All 15 pass.

Note that `pytest` collects only those 15. The six files below define a `main()` rather than `test_*` functions, so pytest reports nothing from them and they must be run directly. All six pass.

```bash
PYTHONPATH=src python tests/test_expectimax.py
PYTHONPATH=src python tests/test_mcts_integration.py
PYTHONPATH=src python tests/test_mcts_smoke.py
```

Three of them use the real knowledge base and require `hp.json` and `phenotype.hpoa` in `data/raw/`:

```bash
PYTHONPATH=src python tests/test_fast_candidates.py
PYTHONPATH=src python tests/test_real_expectimax_episode.py
PYTHONPATH=src python tests/test_real_mcts_episode.py
```

### How a simulated patient is made

For a chosen disease, each annotated phenotype is kept with probability equal to its frequency, then the set is closed under ancestors. Spurious terms are added at rate lambda = 0.15, relative to the number of directly sampled terms (closing the set roughly triples it, so scaling by the closed set would add far too many). The three seed phenotypes come from the true profile only. When asked about a term, the patient answers "unknown" with probability 0.2 and flips present and absent with probability 0.05. `PatientSimulator.validate()` reports the rates it actually produced so they can be checked against these settings.

### How the search picks a question

MCTS samples a hypothetical disease and answer from the agent's own observation model, moves to the exact posterior, and scores the end state by the posterior mass on the top five diseases. Rollouts follow greedy information gain. Exact depth-2 expectimax enumerates all three answers to two consecutive questions and is the upper limit for any two-step lookahead over the same candidates. It is an exact comparator under those candidate-generation assumptions, not a guarantee of globally optimal diagnosis.

### Running the experiments

Each script writes `results/<experiment>_<split>.json`. The default split is `dev` (development diseases). `--split test` evaluates on the held-out diseases and should only be used for final runs. `--heavy-cases H` runs the slow policies (MCTS, expectimax) on the first H cases only, while the cheap policies use all cases. Paired comparisons use only the cases both policies ran.

## Results

Every number below has a result file and, where one was captured, a run log in `results/`.

| Experiment | Setting | File |
|---|---|---|
| E1 policy comparison | 1,000 test cases, 5 run seeds, B = 15 | `e1.json`, `e1.log` |
| E1 exact-semantics ablation | same cases and seeds | `e1_exact.json`, `e1_exact.log` |
| E2 ontology vs flat naive Bayes | same cases and seeds, greedy IG | `e2.json`, `e2.log` |
| E3 noise and seed sweeps | 300 test cases, 3 run seeds, B = 15 | `e3_test.json` |
| E4 lookahead, five arms | 150 test cases, 2 run seeds, B = 15, 150 simulations | `e4c_test.json` |
| E4d depth and noise sweep | 30 development cases, 2 run seeds, B = 5, depth 3 | `e4d_dev.json` |
| E4c development pilot | 30 development cases, depth 2, 10 simulations | `e4c_dev_pilot.json` |
| Parameter fitting | 100 development cases, 64 settings per model | `fit.json`, `fit_flat.json`, `fitted_params_dev.json` |

Headline results, all paired with 95% bootstrap intervals over cases:

- Greedy information gain beats random questioning from the same candidate pool by **+0.131 recall@5 [+0.116, +0.147]**, and a fixed non-adaptive order by **+0.080 [+0.066, +0.095]**.
- Replacing the ontology-aware noisy-OR likelihood with a flat naive Bayes costs **0.537 recall@5 [0.515, 0.559]** — more than any policy choice is worth.
- Lookahead does not pay. On the held-out split every search arm loses to one-step greedy: exact depth-2 expectimax by 0.076 MRR, MCTS at depth 2 by 0.077, MCTS at depth 3 by 0.107 MRR and 0.057 recall@5. MCTS at depth 2 with 150 simulations is statistically indistinguishable from its own exact ceiling, which rules out search quality and points at the objective as the likely cause. That reading is confounded with search depth, because no arm here searches deeply on the entropy objective.
- Answer reliability dominates everything. Recall@5 falls from 0.888 to 0.281 as the true answer-flip rate goes 0 to 0.3, and recall@5 rises as the assumed rate falls in every row of the grid, so an agent that under-estimates that rate beats one that knows it in all three rows that contain a correctly specified cell.

The earlier development pilot in `mcts_dev_fastcand.json` (30 cases, depth 2, 10 simulations, B = 5) is retained for reference only. Its disagreement counts describe that pilot, not the reported results. On the held-out run, MCTS at depth 2 chose a different first question from greedy information gain in 279 of 300 episodes and differed on 96% of all steps.

## Limitations

- The simulator and the belief model use the same OMIM annotations (single-source fallback), so simulated cases come from annotations the agent already knows. Accuracy here is likely higher than it would be on real patients.
- The belief model treats findings as conditionally independent given the disease, which penalises well-characterised diseases in proportion to how much is known about them. The bias is measured in `notes/belief_model_findings.md`; a correlation correction was planned and cut for time.
- Result files do not store per-arm wall-clock time, so the cost side of cost versus gain comes from timings taken during the pilots rather than from the saved runs.
- The lookahead experiments cover depth 2 exactly and depth 3 at 150 simulations. Nothing here speaks to deeper search, or to a planner scoring states by something other than top-five posterior mass.
- The 30-case development pilots are too small to resolve effects of the size being discussed, and their case-drawing routines differ from each other. Cite the held-out runs, not the pilots.
