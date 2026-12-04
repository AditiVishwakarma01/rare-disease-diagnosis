# Planning-Based Adaptive Phenotype Acquisition for Rare-Disease Diagnosis

Draft, Markdown. Sections 2 to 4 and Limitations only. Abstract,
introduction, related work, results, discussion and conclusion are not
written yet.

Items marked **[FLAG]** could not be sourced from the repo or notes and must
be resolved before submission. Items marked **[CITE]** need a reference; the
proposal PDF is not in the repo, so those are left open.

---

## 2. Background

**The Human Phenotype Ontology.** HPO (Köhler et al. 2021) organises
clinical findings as a directed acyclic graph under the is-a relation. A term
can have several parents. For a term q we write anc(q) for its ancestors and
sub(q) for q together with all of its descendants. The release used here
has 19,894 non-obsolete terms.

**The true-path rule.** If a patient has a finding, the patient also has
every more general finding above it: a patient with a specific limb
malformation has an "Abnormality of limbs". Formally, a patient's phenotype
set S is closed under ancestors. A question "does the patient have q?" is
therefore answered yes exactly when S contains q or any descendant of q,
that is, when sub(q) ∩ S is non-empty.

**Disease profiles.** Each disease d has a set of annotated terms A(d) and,
for each p in A(d), a frequency f_d(p): the probability that a patient with d
shows p. We do not close A(d) under ancestors. The likelihood below already
aggregates over sub(q), so adding ancestors to A(d) would count the same
evidence once per level of the ontology.

**Noisy-OR with a leak.** **[CITE: noisy-OR, e.g. Pearl 1988 or Henrion
1989]** The probability that a patient with disease d
truly has a finding in sub(q) is modelled as a noisy-OR over the annotated
terms of d inside sub(q), plus a leak β for causes outside the profile:

    m_d(q) = 1 − (1 − β) · ∏_{p ∈ A(d) ∩ sub(q)} (1 − f_d(p))

For a disease with no annotation in sub(q), m_d(q) = β exactly. Writing
L_{d,p} = log(1 − f_d(p)), the product is exp of a sum over sub(q), which is
one sparse row-sum over a disease-by-term matrix.

**Observation model.** The reported answer r ∈ {present, absent, unknown}
adds an assumed flip rate ε and a non-assessment rate u:

    O(present | d, q) = (1 − u) · [ m_d(q)(1 − ε) + (1 − m_d(q)) ε ]
    O(absent  | d, q) = (1 − u) − O(present | d, q)
    O(unknown | d, q) = u

**Exact Bayesian update.** The belief b is a probability vector over all N
diseases. After asking q and observing r,

    b'(d) = b(d) · O(r | d, q) / Σ_{d'} b(d') · O(r | d', q)

The update is exact: no sampling or approximation is involved beyond the
conditional independence of findings given the disease (Section 5). Because
O(unknown | d, q) = u for every d, an "unknown" answer leaves b unchanged.

**Expected information gain.** With entropy H(b) = −Σ_d b(d) log₂ b(d), the
expected information gain of question q is

    IG(q) = H(b) − Σ_r P(r | b, q) · H(b'_r),
    P(r | b, q) = Σ_d b(d) · O(r | d, q)

where b'_r is the posterior after answer r. The "unknown" branch contributes
u · H(b), so IG is scaled by roughly (1 − u). We keep that term explicit,
because experiments that vary u would otherwise hide it. For the uniform
prior over our 6,335 diseases, H = log₂ 6335 = 12.6291 bits.

---

## 3. Data

**Sources and versions.** We use the HPO annotation file phenotype.hpoa,
release 2026-09-02 **[CITE: OMIM]**, against the ontology file hp.json, release 2026-09-01.
The annotation release was built against that ontology release, so terms
and annotations are version-matched. Both files are pinned by SHA-256
checksum in the repository (DATA_VERSIONS.md).

**Single source.** The proposal planned a two-source design, using
Orphanet annotations as a second source alongside OMIM. That design was
dropped. This study is single-source: it uses only the OMIM-prefixed rows of
phenotype.hpoa, and evaluates on development and test splits that are
disjoint sets of diseases. Orphanet data (including prevalence) is not used
anywhere.

**Filtering.** phenotype.hpoa has 286,651 annotation rows across all
sources (its header reports 8,478 OMIM, 47 DECIPHER and 4,357 Orphanet
diseases). We keep rows that are OMIM-prefixed and in the phenotypic
abnormality aspect (P). Among OMIM rows, 17,553 are in other aspects and are
dropped. Of the 152,141 OMIM P rows, none carries the NOT qualifier in this
release, and none uses a term missing from hp.json. 3,072 rows have
frequency zero (the "Excluded" class or a 0/n ratio) and are dropped,
leaving **149,069 rows** from **8,463 OMIM diseases**.

**Frequencies.** Frequencies appear in three forms: HPO frequency classes,
which we map to the midpoint of the stated range (Obligate 1.0, Very
frequent 0.895, Frequent 0.545, Occasional 0.17, Very rare 0.025),
percentages, and n/m ratios. **51,651 of the 149,069 kept rows (34.6%) carry
no frequency at all**, and we assign them a default of **f = 0.5**. This
default is a modelling decision, not a measurement, and it applies to about
a third of the evidence. All frequencies are capped at 0.99 so that
log(1 − f) is finite. Where a disease lists the same term more than once,
we keep the highest frequency.

**Disease filter.** We drop diseases with fewer than 5 annotated terms,
since they give the agent almost nothing to ask about. This leaves **6,335
diseases** (of 8,463) over **8,969 distinct terms**, with 143,718
disease-term pairs. Profiles have a median of **17** annotated terms (mean
22.7, range 5 to 226).

**Splits.** Diseases are split once, by a fixed seed, into **1,900
development** and **4,435 test** diseases (30% / 70%). Model parameters are
fitted only on development diseases. Evaluation cases are drawn only from
test diseases. Because the split is over diseases, no test disease is seen
during fitting, but the two splits share the ontology and the annotation
conventions (Section 5).

**Reconciliation.** The 149,069 kept rows contain 497 repeats of a
(disease, term) pair already seen, which are merged into one pair, leaving
148,572 distinct pairs. The 5-term filter removes 4,854 of these, leaving the
143,718 pairs above.

---

## 4. Method

### 4.1 Belief model

The agent's belief model is the noisy-OR model of Section 2, with a uniform
prior over the 6,335 diseases. Each disease's log(1 − f) values are stored
in a sparse 6,335 × 8,969 matrix, so computing m_d(q) for every disease is
one sparse sum over the columns in sub(q). 200 cold evaluations of m take
0.01 s, so the belief model is not a bottleneck for any policy.

The leak and noise parameters default to β = 0.01, ε = 0.05 and u = 0.2.
These are fitted by grid search on development diseases, maximising the
held-out one-step-ahead predictive log-likelihood of the answers rather than
ranking accuracy. Ranking accuracy would select parameters that happen to
win on the metric. Log-likelihood selects parameters under which the
observed answers are probable, which is what calibration measures.

**[FLAG]** The fitted values of β, ε and u are not recorded in the repo or
notes. E1 as currently run uses the defaults above. Record the grid-search
result and state which values the reported experiments use.

### 4.2 Candidate questions

At each step, a candidate generator proposes up to k = 20 questions. All
policies except static_global (Section 4.3) choose from this same set. If
the adaptive policies chose from a filtered set while a baseline chose from
all 8,969 terms, a comparison would measure candidate filtering rather than
question selection.

The pool is the union of the annotations of the 50 most probable diseases
under the current belief, minus every term already settled by earlier
answers. A question that was asked is settled. An "absent" answer settles
its whole subtree. A "present" answer settles all of its ancestors (true-path
rule). The seeds count as "present" answers.

Candidates are filled from this pool by fixed quotas over ontology
structure, not by a score:

- **balanced (10):** terms whose expected present-probability under the
  current belief is closest to 0.5, so they split the mass;
- **specific (4):** the deepest terms, which discriminate between leading
  diseases later even when their immediate information gain is low;
- **general (3):** the shallowest terms, the "ask the parent first" moves;
- **random (3):** a random sample, so the set is not fully determined by any
  criterion.

A term is rejected if it is an ancestor or descendant of a term already
chosen. Any shortfall is topped up from the balanced ordering.

We deliberately do not rank candidates by information gain. An IG-ranked
set would contain only questions that greedy-IG already prefers, and the
comparison between greedy and any planner that looks further ahead would be
vacuous: the planner would never see the questions that one-step ranking
discards.

### 4.3 Policies

Every policy receives the current belief, the candidate set, a random
generator and the list of settled answers, and returns one term.

- **random:** a uniform pick from the candidate set.
- **static:** a fixed order, computed once per model by ranking every term
  by information gain under the uniform prior (ties broken by term id). At
  each step it asks the highest-ranked term that is in the candidate set.
- **static_global:** the same fixed order, walked over all 8,969 terms. It
  ignores the candidate set and skips only terms already settled by earlier
  answers.
- **greedy_ig:** the candidate with the highest expected information gain
  under the current belief.
- **greedy_top5:** the candidate that maximises the expected posterior mass
  on the five most probable diseases. This arm optimises the quantity the
  evaluation rewards. Comparing it with greedy_ig separates "reduce
  uncertainty in general" from "concentrate mass where the metric looks".

**static versus static_global.** Both use one order that never responds to
the patient. They differ in where they draw questions from. The candidate
set is built from the current belief, so static is still steered by the
seeds and earlier answers through its candidates, even though its own order
is fixed. static_global uses earlier answers only to avoid redundant
questions, never to choose. It is the genuine non-adaptive floor, and the gap
between static_global and static measures how much the adaptive candidate
pool alone contributes. It is the one deliberate exception to the shared
candidate set.

Both static policies score terms with the same function and tie-break as
greedy_ig, but under the uniform prior instead of the current belief. They
would therefore pick the same question as greedy_ig whenever the belief is
uniform. In our experiments the first question is asked after the seeds
have moved the belief, so they generally differ from the first question on.

### 4.4 Patient simulator

The simulator is deliberately not the agent's model. A case for disease d is
built in four steps.

1. **Sample findings.** Each annotation p of d is included independently
   with probability f_d(p). If nothing is sampled, the most frequent
   annotation is used.
2. **Close the true profile.** The sampled set is closed under ancestors
   (true-path rule). This is the only place closure is applied.
3. **Add spurious findings.** A Poisson number of random terms, with mean
   λ times the number of directly sampled annotations (λ = 0.15), is added
   to the patient's set S. These stand in for incidental findings unrelated
   to the disease. The rate is scaled by directly sampled annotations, not
   by the closed set, because closure multiplies set size roughly threefold
   and would turn a nominal 15% noise rate into many unrelated findings.
4. **Draw seeds.** k = 3 seed findings are drawn from the true closed
   profile, never from the spurious set.

Seeds come from the true profile only because an earlier version that drew
seeds from the corrupted set made only 55% of seeds real at λ = 0.15 and
dropped seed-only recall@10 to 0.20. That made the task hard because the
evidence was fabricated, not because diagnosis is hard. Spurious findings
still stay in S and affect the answers to questions, which is where a
clinician would meet them.

**Answers.** Each question is answered "unknown" with probability u = 0.2.
Otherwise the true answer is "present" if sub(q) ∩ S is non-empty, and it is
flipped with probability ε = 0.05.

**Spurious-term semantics.** In the default "subsumed" setting, spurious
findings are closed under ancestors like real ones and answer questions
through sub(q). A patient with an incidental limb finding therefore answers
yes to "any limb abnormality". This is how examination works, so it is the
faithful choice and the one used for all main results. It has a measurable
cost: over 200 test cases at λ = 0.15, 1.09 of the 6.17 top-level organ
systems present per case are present only through spurious findings, and
54.5% of cases have at least one such system. Questions about these broad
systems then receive truthful "present" answers that the true disease's
profile cannot explain.

As an ablation only, an "exact" setting leaves spurious findings unclosed
and lets them answer "present" only when asked about by their own term. The
true profile still answers through sub(q). Exact is not a realistic patient:
an incidental finding would answer "absent" to every question but its own
name. It isolates how much of a policy's advantage comes from avoiding broad
questions that incidental findings turn present. The two settings consume
the same random draws, so they produce identical diseases, seeds and noise.

**Matched-noise condition.** In E1 the agent's assumed answer noise equals
the simulator's true answer noise (ε = 0.05, u = 0.2 in both). E1 is
therefore the matched-noise condition: it compares policies when the agent
knows exactly how unreliable the answers are. It is a legitimate baseline
but not the general case. The effect of a mismatch between the agent's
assumed noise and the simulator's true noise is measured separately in E3,
which sweeps ε and u.

---

## 5. Limitations

**Conditional independence compounds.** The model treats findings as
independent given the disease, so every contradicted annotation multiplies
a disease's posterior down separately. A well-characterised disease is
penalised in proportion to how much is known about it. Forcing ten
consecutive "absent" answers ranks the sparsest profiles highest:

| profile size | diseases | mean annotated hits in 10 questions | mean posterior |
| --- | --- | --- | --- |
| 5-8 | 1,373 | 1.64 | 4.86e-04 |
| 9-16 | 1,739 | 2.53 | 1.54e-04 |
| 17-30 | 1,763 | 3.67 | 3.17e-05 |
| 31-80 | 1,337 | 4.99 | 6.60e-06 |
| 81-300 | 123 | 6.98 | 2.30e-07 |

Profile size and hits correlate at 0.70, and mean posterior spans 3.5 orders
of magnitude across the bins. Sweeping β over {0.01, 0.05, 0.15, 0.30} does
not change the ranking, so this is a consequence of conditional
independence, not of the leak. A correlation correction was planned and cut
for time. We report the bias rather than fix it.

**The simulator shares the agent's knowledge.** Splitting diseases into
development and test sets prevents parameters from being fitted on test
diseases, but it does not make the simulator independent of the agent. The
simulator samples patients from the same phenotype.hpoa frequencies the
agent scores against (it reads them from the same matrix), uses the same HPO
vocabulary and DAG, and inherits the same conventions: class midpoints, the
0.5 default for the 34.6% of rows with no frequency, and the 0.99 cap. A
finding the annotation file omits or misstates is wrong in both the patient
and the model, so errors of that kind are invisible to evaluation. The
source split does not remove this circularity. Only patients drawn from an
independent source would.

**E1 assumes matched noise.** In E1 the agent's assumed flip and
non-assessment rates equal the simulator's true rates. Real answers come
from clinicians and records whose reliability is unknown and varies, so E1
results hold under correctly specified noise and should not be read as the
general case. The cost of misspecified noise is measured in E3.

**The uniform prior discards prevalence.** The belief starts uniform over
6,335 diseases, and evaluation cases are drawn uniformly from test diseases.
Real case mix is dominated by the more common rare diseases, and Orphanet
prevalence, which could have supplied a prior, is not used in this
single-source design. Recall@k here therefore measures ranking among
diseases treated as equally likely a priori. It is not an estimate of
clinical diagnostic yield.

---

## References

Köhler, S., Gargano, M., Matentzoglu, N., et al. 2021. The Human Phenotype
Ontology in 2021. *Nucleic Acids Research* 49(D1): D1207 to D1217.

**[CITE]** OMIM (Online Mendelian Inheritance in Man).

**[CITE]** Noisy-OR model with leak.
