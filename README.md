# rare-disease-diagnosis
Planning-Based Adaptive Phenotype Acquisition for Rare-Disease Diagnosis — CS 5100 Fall 2026

A patient arrives with a few known symptoms. The agent keeps a probability over diseases and chooses which symptom to ask about next, so that the true disease ranks near the top after as few questions as possible. Questions are phenotype terms from the Human Phenotype Ontology, and answers can be present, absent or unknown. Everything is implemented in Python and NumPy, with no language model. This is a research prototype run on simulated patients, not a clinical tool.

## Layout

| Folder | Contents |
|---|---|
| `src/` | Belief model, information gain, candidate generation, simulator, MCTS, policies, evaluation |
| `experiments/` | One runner per experiment (E1 to E4d) and the development pilots |
| `tests/` | Unit tests |
| `results/` | Development-split results and analyses |
| `notes/` | Working notes on the belief model |

Belief model, data loading, candidate generation and baselines are Srujan's (see `notes/belief_model_findings.md`). The simulator, search planner, expectimax, random and static policies and the evaluation code are Aditi's and are described below.

## Setup

The data files are not stored in the repository. Download the versions listed in `DATA_VERSIONS.md` (`hp.json` and `phenotype.hpoa`) into `data/raw/`. The first run builds a cache in `data/processed/`.

git clone https://github.com/AditiVishwakarma01/rare-disease-diagnosis.git
cd rare-disease-diagnosis

python3 -m venv .venv
source .venv/bin/activate

pip install numpy scipy matplotlib pytest

Run everything from the repository root.

## Tests

## Tests

```bash
PYTHONPATH=src pytest -q
```

The automated suite contains 15 unit tests covering the patient simulator and evaluation framework. All 15 passed in the local validation run.

Additional standalone validation scripts are provided for the search algorithms:

```bash
PYTHONPATH=src python tests/test_expectimax.py
PYTHONPATH=src python tests/test_mcts_integration.py
PYTHONPATH=src python tests/test_mcts_smoke.py
```

Three further validation scripts use the real knowledge base and require `hp.json` and `phenotype.hpoa` in `data/raw/`:

```bash
PYTHONPATH=src python tests/test_fast_candidates.py
PYTHONPATH=src python tests/test_real_expectimax_episode.py
PYTHONPATH=src python tests/test_real_mcts_episode.py
```
### How a simulated patient is made

For a chosen disease, each annotated phenotype is kept with probability equal to its frequency, then the set is closed under ancestors. Spurious terms are added at rate lambda = 0.15, relative to the number of directly sampled terms (closing the set roughly triples it, so scaling by the closed set would add far too many). The three seed phenotypes come from the true profile only. When asked about a term, the patient answers "unknown" with probability 0.2 and flips present and absent with probability 0.05. `PatientSimulator.validate()` reports the rates it actually produced so they can be checked against these settings.

### How the search picks a question

MCTS samples a hypothetical disease and answer from the agent's own observation model, moves to the exact posterior, and scores the end state by the posterior mass on the top five diseases. Rollouts follow greedy information gain. Exact depth-2 expectimax enumerates all three answers to two consecutive questions and is the upper limit for any two-step lookahead over the same candidates.

### Running the experiments

Each script writes `results/<experiment>_<split>.json`. The default split is `dev` (development diseases). `--split test` evaluates on the held-out diseases and should only be used for final runs. `--heavy-cases H` runs the slow policies (MCTS, expectimax) on the first H cases only, while the cheap policies use all cases. Paired comparisons use only the cases both policies ran.

### Results so far

Development pilots only (30 cases, 2 run seeds, 10 simulations, depth 2, budget 5 questions), from `results/mcts_dev_fastcand.json`:

- MCTS chose a different first question from greedy information gain in 57 of 60 episodes, and a different question on 278 of 300 steps overall. (An earlier count of 283 could not be reproduced. 278 comes from replaying every recorded MCTS state in `experiments/run_e4c_dev_pilot.py`, where the replay chose the recorded question on all 300 steps.)
- Averaged over cases it needed 0.33 more questions than greedy to reach the top five (95% interval 0.03 to 0.72). It tied greedy on 24 of 30 cases, needed more questions on 5 and fewer on 1.

This is a small, low-budget setting, so it does not show whether deeper search helps. The runs above were not repeated at depth 3 with 100 to 200 simulations.

## Limitations

- The simulator and the belief model use the same OMIM annotations (single-source fallback), so simulated cases come from annotations the agent already knows. Accuracy here is likely higher than it would be on real patients.
- The proposal specifies depth 3 and 100 to 200 simulations per decision. All saved MCTS development runs use depth 2 and 10 to 30 simulations.
- E4d, the optional depth and simulation-budget sweep, has a runner (`experiments/run_e4d.py`) but no controlled results yet. Result files do not store wall-clock time, so the cost side of cost versus gain is not measured.
