"""Unit tests for the patient simulator.

These tests use a tiny in-memory HPO-like ontology and knowledge base, so they
run without downloading the real HPO files. They check sampling, true-path
closure, seed selection, response semantics, reproducibility, and the
spurious-rate accounting added to Case/validate().

Run from the repository root:
    PYTHONPATH=src python3 tests/test_patient_simulator.py
"""
from __future__ import annotations

import unittest
from collections import defaultdict

import numpy as np

from patient_simulator import Case, PatientSimulator


ROOT = "HP:0000001"
CHILD_A = "HP:0000002"
LEAF_A = "HP:0000003"
CHILD_B = "HP:0000004"
LEAF_B = "HP:0000005"
UNRELATED = "HP:0000006"


class TinyOntology:
    """Small DAG with two branches and one unrelated term."""

    def __init__(self):
        self.parents = {
            CHILD_A: {ROOT},
            LEAF_A: {CHILD_A},
            CHILD_B: {ROOT},
            LEAF_B: {CHILD_B},
            UNRELATED: set(),
            ROOT: set(),
        }
        self.children = defaultdict(set)
        for child, parents in self.parents.items():
            for parent in parents:
                self.children[parent].add(child)
        self.terms = {
            ROOT, CHILD_A, LEAF_A, CHILD_B, LEAF_B, UNRELATED
        }
        self._anc = {}
        self._desc = {}
        for term in self.terms:
            self._anc[term] = self._walk(term, self.parents)
            self._desc[term] = self._walk(term, self.children)

    @staticmethod
    def _walk(term, graph):
        seen = set()
        stack = list(graph.get(term, ()))
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(graph.get(current, ()))
        return seen

    def ancestors(self, term):
        return set(self._anc.get(term, ()))

    def descendants(self, term):
        return set(self._desc.get(term, ()))

    def sub(self, term):
        return {term} | self.descendants(term)

    def close_under_ancestors(self, terms):
        result = set(terms)
        for term in terms:
            result.update(self.ancestors(term))
        return result


class _DenseRow:
    def __init__(self, row):
        self._row = np.asarray(row, dtype=float)

    def toarray(self):
        return self._row.reshape(1, -1)


class _DenseLogMatrix:
    def __init__(self, values):
        self._values = np.asarray(values, dtype=float)

    def __getitem__(self, index):
        return _DenseRow(self._values[index])


class TinyKB:
    """KB adapter matching the fields PatientSimulator reads."""

    def __init__(self):
        self.disease_order = ["OMIM:TEST_DISEASE"]
        self.term_order = [ROOT, CHILD_A, LEAF_A, CHILD_B, LEAF_B, UNRELATED]
        self.ont = TinyOntology()

        # Two directly annotated phenotypes occur with probability 1.0.
        # Their ancestor closure gives four true-profile terms, enough to
        # select three distinct initial seeds deterministically.
        frequencies = np.zeros((1, len(self.term_order)), dtype=float)
        frequencies[0, self.term_order.index(LEAF_A)] = 1.0
        frequencies[0, self.term_order.index(CHILD_B)] = 1.0
        with np.errstate(divide="ignore"):
            log_one_minus_f = np.log(1.0 - frequencies)
        self.L = _DenseLogMatrix(log_one_minus_f)


class PatientSimulatorTests(unittest.TestCase):
    def setUp(self):
        self.kb = TinyKB()

    def make_sim(self, **kwargs):
        defaults = dict(lam=0.0, eps=0.0, u=0.0, n_seeds=3, seed=1234)
        defaults.update(kwargs)
        return PatientSimulator(self.kb, **defaults)

    def test_case_sampling_applies_ancestor_closure(self):
        sim = self.make_sim()
        case = sim.case(0, rng=np.random.default_rng(10))
        expected_true = {ROOT, CHILD_A, LEAF_A, CHILD_B}
        self.assertEqual(case.S_true, expected_true)
        self.assertTrue(expected_true.issubset(case.S))
        self.assertEqual(case.d, 0)
        self.assertEqual(case.disease_id, self.kb.disease_order[0])

    def test_three_seeds_are_unique_and_from_true_profile(self):
        sim = self.make_sim(n_seeds=3)
        case = sim.case(0, rng=np.random.default_rng(11))
        self.assertEqual(len(case.seeds), 3)
        self.assertEqual(len(set(case.seeds)), 3)
        self.assertTrue(set(case.seeds).issubset(case.S_true))

    def test_case_records_spurious_draw_count_and_exposure(self):
        sim = self.make_sim(lam=0.8)
        case = sim.case(0, rng=np.random.default_rng(12))
        self.assertIsInstance(case.n_spurious_draws, int)
        self.assertGreaterEqual(case.n_spurious_draws, 0)
        # Two direct annotations are sampled; the denominator must not use
        # the larger ancestor-closed phenotype set.
        self.assertEqual(case.spurious_exposure, 2)

    def test_answer_present_absent_and_unknown_semantics(self):
        sim = self.make_sim()
        case = sim.case(0, rng=np.random.default_rng(13))
        rng = np.random.default_rng(14)
        self.assertEqual(sim.answer(case, ROOT, rng=rng), "present")
        self.assertEqual(sim.answer(case, UNRELATED, rng=rng), "absent")

        unknown_sim = self.make_sim(u=1.0, eps=0.0)
        self.assertEqual(
            unknown_sim.answer(case, ROOT, rng=np.random.default_rng(15)),
            "unknown",
        )

    def test_flip_rate_one_reverses_known_answer(self):
        sim = self.make_sim(eps=1.0, u=0.0)
        case = sim.case(0, rng=np.random.default_rng(16))
        self.assertEqual(
            sim.answer(case, ROOT, rng=np.random.default_rng(17)),
            "absent",
        )
        self.assertEqual(
            sim.answer(case, UNRELATED, rng=np.random.default_rng(18)),
            "present",
        )

    def test_spurious_semantics_subsumed_vs_exact(self):
        true_profile = {ROOT, CHILD_A, LEAF_A}
        spurious_leaf = LEAF_B
        case = Case(
            0,
            self.kb.disease_order[0],
            true_profile | {spurious_leaf},
            [LEAF_A, CHILD_A, ROOT],
            S_true=true_profile,
            n_spurious_draws=1,
            spurious_exposure=1,
        )
        subsumed = self.make_sim(spurious_semantics="subsumed")
        exact = self.make_sim(spurious_semantics="exact")

        # A spurious descendant makes its ancestor present in subsumed mode.
        self.assertTrue(subsumed._present(case, CHILD_B))
        # Exact mode only treats the spurious term itself as present.
        self.assertFalse(exact._present(case, CHILD_B))
        self.assertTrue(exact._present(case, LEAF_B))

    def test_validate_reports_realised_rates_and_spurious_lambda(self):
        sim = self.make_sim(lam=0.30, eps=0.10, u=0.20, seed=99)
        result = sim.validate([0], n=700, n_questions=40, seed=2026)

        self.assertEqual(result["n_cases"], 700)
        self.assertEqual(result["n_answers"], 700 * 40)
        self.assertAlmostEqual(result["lambda_configured"], 0.30)
        self.assertAlmostEqual(result["u_configured"], 0.20)
        self.assertAlmostEqual(result["eps_configured"], 0.10)
        self.assertAlmostEqual(
            result["lambda_realised"],
            result["spurious_draws_total"] / result["spurious_exposure_total"],
        )
        self.assertLess(abs(result["lambda_realised"] - 0.30), 0.06)
        self.assertLess(abs(result["u_realised"] - 0.20), 0.02)
        self.assertLess(abs(result["eps_realised"] - 0.10), 0.02)
        self.assertEqual(result["mean_seeds"], 3.0)
        self.assertEqual(result["frac_seeds_from_true_profile"], 1.0)

    def test_validate_does_not_advance_simulator_rng(self):
        sim_after_validate = self.make_sim(seed=20261122)
        sim_control = self.make_sim(seed=20261122)

        sim_after_validate.validate([0], n=20, n_questions=10, seed=7)
        observed = sim_after_validate.case(0)
        expected = sim_control.case(0)

        self.assertEqual(observed.S, expected.S)
        self.assertEqual(observed.S_true, expected.S_true)
        self.assertEqual(observed.seeds, expected.seeds)
        self.assertEqual(observed.n_spurious_draws, expected.n_spurious_draws)

    def test_invalid_spurious_semantics_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_sim(spurious_semantics="invalid")


if __name__ == "__main__":
    unittest.main(verbosity=2)
