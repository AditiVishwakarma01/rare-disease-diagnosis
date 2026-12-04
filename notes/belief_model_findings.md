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
