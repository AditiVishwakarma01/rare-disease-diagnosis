"""Loads phenotype.hpoa (OMIM rows only) into the structures the belief model needs.

Key representation: L is a sparse (N_diseases x N_terms) matrix holding
log(1 - f) for each annotated pair. The noisy-OR for a question q is then

    s = L[:, cols(sub(q))].sum(axis=1)      # one sparse op
    m = 1 - (1 - beta) * exp(s)

Unannotated pairs are zero, which is log(1 - 0), so they drop out for free.
"""
import csv, pickle
from pathlib import Path
import numpy as np
from scipy import sparse

from ontology import load_or_build

# HPO frequency classes -> midpoint of the stated range.
FREQ_CLASS = {
    "HP:0040280": 1.00,   # Obligate        100%
    "HP:0040281": 0.895,  # Very frequent   80-99%
    "HP:0040282": 0.545,  # Frequent        30-79%
    "HP:0040283": 0.17,   # Occasional      5-29%
    "HP:0040284": 0.025,  # Very rare       1-4%
    "HP:0040285": 0.0,    # Excluded
}

# DECISION, documented in the report: annotations with no frequency recorded
# get this value. A large share of OMIM rows carry no frequency, so this
# number matters. Report the share alongside any frequency-aware claim.
DEFAULT_FREQ = 0.5

MIN_TERMS = 5          # diseases with fewer annotated terms are dropped
FREQ_CEILING = 0.99    # avoids log(0) for obligate findings


def parse_frequency(raw: str) -> float:
    raw = (raw or "").strip()
    if not raw:
        return DEFAULT_FREQ
    if raw in FREQ_CLASS:
        return FREQ_CLASS[raw]
    if raw.endswith("%"):
        try:
            return float(raw[:-1]) / 100.0
        except ValueError:
            return DEFAULT_FREQ
    if "/" in raw:
        a, _, b = raw.partition("/")
        try:
            n, d = float(a), float(b)
            return n / d if d else DEFAULT_FREQ
        except ValueError:
            return DEFAULT_FREQ
    return DEFAULT_FREQ


class KnowledgeBase:
    def __init__(self, ont, disease_order, disease_names, term_order, L, ann, stats):
        self.ont = ont
        self.disease_order = disease_order        # list of OMIM ids, index = belief index
        self.disease_names = disease_names
        self.term_order = term_order              # list of HPO ids, index = column
        self.term_idx = {t: i for i, t in enumerate(term_order)}
        self.L = L                                # csc, log(1 - f)
        self.ann = ann                            # disease id -> set of terms (for the stub)
        self.stats = stats
        self.N = len(disease_order)

    def cols(self, terms):
        return [self.term_idx[t] for t in terms if t in self.term_idx]

    def log_sum_over(self, terms) -> np.ndarray:
        """sum of log(1 - f) over the given terms, per disease. Shape (N,)."""
        c = self.cols(terms)
        if not c:
            return np.zeros(self.N)
        return np.asarray(self.L[:, c].sum(axis=1)).ravel()


def build(hpoa="data/raw/phenotype.hpoa") -> KnowledgeBase:
    ont = load_or_build()
    rows_total = rows_kept = 0
    dropped_unknown_term = dropped_not = dropped_aspect = 0
    no_freq = 0
    dropped_zero_freq = 0
    merged_duplicates = 0   # repeat (disease, term) rows folded into one pair

    per_disease = {}      # omim id -> {term: freq}
    names = {}

    with open(hpoa) as fh:
        lines = (ln for ln in fh if not ln.startswith("#"))
        for r in csv.DictReader(lines, delimiter="\t"):
            rows_total += 1
            did = r["database_id"]
            if not did.startswith("OMIM:"):
                continue
            if r.get("aspect") != "P":            # P = phenotypic abnormality
                dropped_aspect += 1
                continue
            if (r.get("qualifier") or "").strip().upper() == "NOT":
                dropped_not += 1
                continue
            term = r["hpo_id"]
            if term not in ont.terms:
                dropped_unknown_term += 1
                continue
            if not (r.get("frequency") or "").strip():
                no_freq += 1
            f = min(parse_frequency(r.get("frequency", "")), FREQ_CEILING)
            if f <= 0:
                dropped_zero_freq += 1
                continue
            prof = per_disease.setdefault(did, {})
            if term in prof:
                merged_duplicates += 1
            prof[term] = max(prof.get(term, 0.0), f)
            names.setdefault(did, r.get("disease_name", ""))
            rows_kept += 1

    # NOTE: disease profiles are NOT closed under ancestors. The noisy-OR
    # aggregates over sub(q), so adding ancestors to A(d) would count the same
    # evidence once per level. The true-path rule applies to the simulated
    # patient's phenotype set S, in patient_simulator.py, not here.

    kept = {d: p for d, p in per_disease.items() if len(p) >= MIN_TERMS}
    disease_order = sorted(kept)
    term_order = sorted({t for p in kept.values() for t in p})
    tidx = {t: i for i, t in enumerate(term_order)}

    ri, ci, vals = [], [], []
    for i, d in enumerate(disease_order):
        for t, f in kept[d].items():
            ri.append(i); ci.append(tidx[t]); vals.append(np.log1p(-f))
    L = sparse.csc_matrix((vals, (ri, ci)),
                          shape=(len(disease_order), len(term_order)))

    stats = {
        "rows_total": rows_total,
        "rows_kept": rows_kept,
        "omim_diseases_raw": len(per_disease),
        "omim_diseases_kept": len(disease_order),
        "terms_used": len(term_order),
        "rows_no_frequency": no_freq,
        "dropped_zero_frequency": dropped_zero_freq,
        # rows_kept - merged_duplicate_rows = pairs_before_min_terms
        # pairs_before_min_terms - pairs_dropped_min_terms = pairs_kept
        "merged_duplicate_rows": merged_duplicates,
        "pairs_before_min_terms": sum(len(p) for p in per_disease.values()),
        "pairs_dropped_min_terms": sum(len(p) for d, p in per_disease.items() if d not in kept),
        "pairs_kept": int(L.nnz),
        "dropped_aspect_not_P": dropped_aspect,
        "dropped_qualifier_NOT": dropped_not,
        "dropped_unknown_term": dropped_unknown_term,
        "mean_terms_per_disease": float(np.mean([len(kept[d]) for d in disease_order])),
        "median_terms_per_disease": float(np.median([len(kept[d]) for d in disease_order])),
        "default_freq": DEFAULT_FREQ,
    }
    ann = {d: set(kept[d]) for d in disease_order}
    return KnowledgeBase(ont, disease_order, names, term_order, L, ann, stats)


def load_or_build_kb(cache="data/processed/kb.pkl") -> KnowledgeBase:
    cache = Path(cache)
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    kb = build()
    cache.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(kb, open(cache, "wb"))
    return kb


def splits(kb, dev_frac=0.30, seed=20261122):
    """Disjoint dev and test DISEASES. Frozen by seed."""
    rng = np.random.default_rng(seed)
    idx = np.arange(kb.N)
    rng.shuffle(idx)
    cut = int(round(dev_frac * kb.N))
    return np.sort(idx[:cut]), np.sort(idx[cut:])
