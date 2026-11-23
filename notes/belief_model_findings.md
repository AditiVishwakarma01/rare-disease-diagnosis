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
