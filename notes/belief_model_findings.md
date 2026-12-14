# Belief model findings (2026-11-22)

KB: 6335 OMIM diseases, 8969 HPO terms, median 17 annotations per disease.

## Sanity
- H(uniform) = log2(N) exactly; point mass = 0; IG never negative.
- m(q) = beta exactly for diseases with no annotation in sub(q).
- 200 cold m() calls in 0.01s. The sparse log(1-f) matrix makes the belief
  model a non-bottleneck for planning.

## Sparseness bias under all-absent trajectories
Forcing 10 consecutive "absent" answers ranks the sparsest profiles highest.
Mean posterior by profile size after 10 absents:

| profile size | n | mean hits / 10 questions | mean posterior |
| --- | --- | --- | --- |
| 5-8 | 1373 | 1.64 | 4.86e-04 |
| 9-16 | 1739 | 2.53 | 1.54e-04 |
| 17-30 | 1763 | 3.67 | 3.17e-05 |
| 31-80 | 1337 | 4.99 | 6.60e-06 |
| 81-300 | 123 | 6.98 | 2.30e-07 |

Correlation(profile size, hits) = 0.70.

Cause: conditional independence. Each contradicted annotation multiplies the
posterior down independently, so a well-characterised disease is penalised in
proportion to how much is known about it. Sweeping beta over
{0.01, 0.05, 0.15, 0.30} does not change the ranking, so this is NOT a leak
problem. This is the approximation the proposal flagged, now with a measured
symptom: 3.5 orders of magnitude across profile-size bins.

This motivates the correlation correction and gives the ablation something
concrete to measure.

## Under realistic answers the bias does not bind
12 random diseases, noiseless oracle answers, 15 questions, greedy over the
policy-neutral candidate set: median final rank 1, 8/12 at rank 1, worst 36.
A 156-term disease also reached rank 1.

Caveat: noiseless answers against the same profiles the model was built from.
This is an upper bound, not a result. Real numbers require the simulator.

## Headroom warning (2026-11-22)
With seeds drawn directly from a disease's own annotation set, noiseless:
40 random cases, 3 seeds, no questions asked.

| ranker | median rank | recall@10 |
| --- | --- | --- |
| seed-only (ontology Bayes) | 1 | 0.85 |
| Jaccard | 1 | 0.75 |

Seed-only already reaches 85% recall@10 before a single question. That leaves
almost no headroom for E1 to show that adaptive questioning helps.

This is an artefact of noiseless seeds taken from the same profiles the model
scores against. The simulator must make seeds materially weaker (frequency
sampling, ancestor closure, spurious terms at rate lambda, flips, unknowns).
TARGET: seed-only recall@10 in the 0.2 to 0.5 range on simulated cases.
If it lands near 0.85 again, E1 will show all policies tied at ceiling and
the experiment says nothing.

## Case difficulty, throwaway generator (2026-11-23)
tests/toy_cases.py, not the reported simulator. Seeds drawn from the true
ancestor-closed profile only.

Spurious-term rate lambda has NO effect on seed-only ranking (R@10 stays
0.49-0.60 across lambda 0 to 2.0), because seed-only asks no questions.
Lambda only bites during questioning, which is correct.

Earlier version drew seeds from the corrupted set: at lambda=0.15 only 55% of
seeds came from the real profile, and R@10 fell to 0.20. That made the task
hard because the evidence was fabricated, not because diagnosis is hard.
Fixed. Aditi's simulator must do the same.

Seed count is the real difficulty lever (lambda=0.15, 200 test cases):

| seeds | R@1 | R@5 | R@10 | median rank |
| --- | --- | --- | --- | --- |
| 1 | 0.04 | 0.09 | 0.14 | 168 |
| 2 | 0.13 | 0.28 | 0.34 | 28 |
| 3 | 0.20 | 0.43 | 0.54 | 8 |
| 5 | 0.40 | 0.67 | 0.71 | 3 |

At the proposal's k=3, roughly 46% of cases are outside the top 10 after
seeds, so there is headroom for questioning. E3's k sweep has a clean
monotone gradient.

## Simulator promotion (2026-12-03)
tests/toy_cases.py was promoted to src/patient_simulator.py on Dec 3 and is
now the reported simulator. The partner handoff note in "Case difficulty,
throwaway generator" above ("Aditi's simulator must do the same") is obsolete:
this is a solo build and src/patient_simulator.py already draws seeds from the
true profile only.

## Spurious terms and organ-system questions (2026-12-03)
In a 30-case smoke test (budget 10), 13 cases reached the top 5 and then
finished outside it. In 10 of the 13, the answer that caused the largest rank
drop was a truthful "present" to a term not annotated to the true disease. 9
of those 10 were depth-2 organ-system terms that were present only because
spurious terms sit under them. Only 2 of 13 were "absent" answers.

Measured over 200 test cases at lambda=0.15: 1.09 of 6.17 organ systems
present per case are present only through spurious terms (pooled 17.7%), and
54.5% of cases have at least one such system.

Default semantics stay "subsumed": a patient with an incidental limb finding
does answer yes to "any limb abnormality". PatientSimulator takes
spurious_semantics="exact" as an E1 ablation. In the smoke test it cut exits
from 13 to 4 and lifted static (R@10 0.70 to 0.80) and static_global (0.67 to
0.83) much more than greedy_ig (0.80 to 0.83). So part of greedy's advantage
over static is avoiding broad questions that incidental findings turn
present, not general question-selection skill. Small sample: 30 cases, one
run seed.

CORRECTED by the full E1 run below: at 1000 cases the exact ablation removes
only 0.010 of greedy_ig's 0.080 R@5 lead over static. The mechanism explains
static versus static_global, not greedy versus static.

## Parameter fit (2026-12-03)
fit.grid_search on 100 dev cases (default simulator: lambda=0.15, eps=0.05,
u=0.2, 3 seeds, subsumed), greedy_ig, 10 questions, 64 settings. Answers use
common random numbers per (case, term) so every setting sees the same answer
to the same question. Full table in results/fit.json (src/run_fit.py).

Chosen: beta=0.01, eps=0.01, u=0.2. Mean held-out answer log-likelihood per
case -9.5588.

| rank | mean LL | beta | eps | u |
| --- | --- | --- | --- | --- |
| 1 | -9.5588 | 0.01 | 0.01 | 0.2 |
| 2 | -9.5869 | 0.001 | 0.01 | 0.2 |
| 3 | -9.6390 | 0.05 | 0.01 | 0.2 |
| 4 | -9.8104 | 0.001 | 0.05 | 0.2 |
| 5 | -9.8262 | 0.01 | 0.01 | 0.3 |
| 9 | -9.8968 | 0.01 | 0.05 | 0.2 |

Row 9 is the default E1 is running with (0.338 below the best per case).
u lands on the simulator's true 0.2. eps lands on 0.01, below the
simulator's true 0.05, and 0.01 is the lowest value in the grid, so the
optimum may lie below it. eps=0.01 is best at every beta. Not yet acted on.

## E1, full run (2026-12-03)
src/experiments.py defaults: B = 15, 1000 test cases, run seeds 0 to 4.
Agent at defaults (beta=0.01, eps=0.05, u=0.2), so this is the matched-noise
condition. Not the fitted eps=0.01. results/e1.json (subsumed) and
results/e1_exact.json (exact), same cases and seeds, checked. CIs: bootstrap
over cases after averaging each case over its five seeds.

Seed-only recall@10 = 0.542 (reference 0.54). Nothing near 0.95.

Subsumed (main condition):

| policy | R@1 | R@5 [95% CI] | R@10 | q to top5 | censored | exited |
| --- | --- | --- | --- | --- | --- | --- |
| random | 0.448 | 0.670 [0.649, 0.691] | 0.753 | 5.81 | 0.245 | 0.085 |
| static | 0.506 | 0.721 [0.700, 0.742] | 0.802 | 4.90 | 0.177 | 0.102 |
| static_global | 0.380 | 0.606 [0.583, 0.630] | 0.688 | 5.21 | 0.220 | 0.174 |
| greedy_ig | 0.673 | 0.802 [0.785, 0.819] | 0.852 | 4.07 | 0.117 | 0.082 |
| greedy_top5 | 0.617 | 0.807 [0.789, 0.824] | 0.853 | 4.10 | 0.120 | 0.073 |

Paired R@5 greedy_ig - random: +0.131 [+0.116, +0.147].

Exact ablation:

| policy | R@1 | R@5 [95% CI] | R@10 | censored | exited |
| --- | --- | --- | --- | --- | --- |
| random | 0.464 | 0.689 [0.668, 0.711] | 0.774 | 0.236 | 0.075 |
| static | 0.554 | 0.765 [0.746, 0.784] | 0.838 | 0.154 | 0.080 |
| static_global | 0.529 | 0.765 [0.745, 0.785] | 0.838 | 0.150 | 0.084 |
| greedy_ig | 0.704 | 0.835 [0.819, 0.851] | 0.879 | 0.104 | 0.061 |
| greedy_top5 | 0.641 | 0.827 [0.810, 0.843] | 0.871 | 0.112 | 0.061 |

Paired R@5 gaps:

| contrast | subsumed | exact | exact - subsumed |
| --- | --- | --- | --- |
| greedy_ig - static | +0.080 [+0.066, +0.095] | +0.070 [+0.056, +0.084] | -0.010 [-0.019, -0.001] |
| greedy_ig - static_global | +0.195 [+0.174, +0.216] | +0.070 [+0.054, +0.085] | -0.125 [-0.143, -0.108] |
| static - static_global | +0.115 [+0.095, +0.135] | -0.000 [-0.015, +0.015] | -0.115 [-0.133, -0.098] |
| greedy_top5 - greedy_ig | +0.005 [-0.006, +0.015] | -0.009 [-0.018, +0.001] | -0.014 [-0.021, -0.007] |

Reading:
- greedy_ig's lead over static is mostly question-selection skill. The
  exact ablation removes about 12% of it (0.010 of 0.080) and it stays at
  +0.070 with a CI clear of zero.
- The incidental-finding mechanism accounts for all of static's lead over
  static_global (0.115 to 0.000). The adaptive candidate pool helps static
  by steering it away from broad organ-system questions that spurious
  findings turn present.
- greedy_top5 and greedy_ig tie on R@5. greedy_ig is ahead on R@1 (0.673
  versus 0.617).

## Flat Naive Bayes fit (2026-12-04)
Same procedure as the ontology fit: 100 dev cases, common-noise answers,
greedy_ig, 10 questions, 64 settings. Grid p_hit {0.70, 0.80, 0.90, 0.95},
p_fa {0.01, 0.05, 0.10, 0.20}, u {0.05, 0.10, 0.20, 0.30}. Full table in
results/fit_flat.json. Took 3143 s.

Chosen: p_hit=0.70, p_fa=0.20, u=0.2 (mean LL per case -9.0600).

| rank | mean LL | p_hit | p_fa | u |
| --- | --- | --- | --- | --- |
| 1 | -9.0600 | 0.70 | 0.20 | 0.2 |
| 2 | -9.1832 | 0.80 | 0.10 | 0.2 |
| 3 | -9.1906 | 0.80 | 0.20 | 0.2 |
| 4 | -9.2060 | 0.70 | 0.10 | 0.2 |
| 5 | -9.3130 | 0.70 | 0.20 | 0.3 |

p_hit and p_fa both land on grid edges, as eps does for the ontology model.
Neither model's optimum is bracketed. Log-likelihoods are not comparable
across the two models, because each model's greedy policy asks different
questions.

## Correction to the Dec 3 promotion note (2026-12-14)
The "solo build" line above was accurate on Dec 3 and was overtaken the next
day. Aditi's Dec 4 upload (d2da2e4) revised src/patient_simulator.py by 133
lines, src/evaluation.py by 75 and src/policies.py by 98, and added src/mcts.py,
src/expectimax.py and src/fast_candidates.py new. The simulator, the policy
module and the evaluation harness are therefore joint: first versions mine,
substantially revised by her. The planner and the exact expectimax comparator
are hers. This matches the Author Contributions section of the report.
