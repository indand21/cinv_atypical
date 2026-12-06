"""Structural regression checks, targeted archive replay and published-result checks."""
import argparse
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

import reproduce as revision


class TestRevisedBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = revision.load_frozen(FOLLOWUP)
        cls.archived = FOLLOWUP / "results" / "benchmark"

    def test_reference_cannot_learn_from_artificial_values(self):
        for method, expected in ((revision.LEAKED, -.00830724), (revision.REFERENCE_ONLY, 0), (revision.INDEPENDENT, 0)):
            _, entries = revision.response_operator(self.frozen, revision.BASE_DESIGN, method)
            self.assertEqual(len(entries), 8)
            np.testing.assert_allclose([e["gain_to_reference"] for e in entries], expected, atol=1e-7)

    def test_asymmetric_missing_observations_and_fill(self):
        blocks, _ = revision.response_operator(self.frozen, revision.BASE_DESIGN, revision.ASYM_PROP)
        np.testing.assert_array_equal(blocks[1][1], [0,3,4])
        np.testing.assert_array_equal(blocks[5][1], [0,3,4])
        blocks, _ = revision.response_operator(self.frozen, revision.BASE_DESIGN, revision.ASYM_FILL)
        pos, observed, gain, _, fills = blocks[1]
        np.testing.assert_array_equal(np.flatnonzero(fills), [1,2])
        np.testing.assert_array_equal(observed, [0,1,2,3,4])
        np.testing.assert_array_equal(gain[np.ix_([0,3,4],[1,2])], 0)
        self.assertGreater(np.abs(gain[3,4]), 0)

    def test_window_geometry_matches_generator(self):
        truth = np.repeat(self.frozen.MU[None], 3, axis=0)
        truth[0,0,0] += .55
        truth[1,0,4] += .55
        shifted, transformed, observations = revision.make_geometry(
            self.frozen, truth, truth+.13, revision.STRESS_DESIGN)
        self.assertAlmostEqual(transformed[0,0,4]-shifted[0,4], .55*.65)
        self.assertAlmostEqual(transformed[1,0,4]-shifted[0,4], .55*np.sqrt(1-.65**2))
        np.testing.assert_allclose(observations-transformed, .13)
        np.testing.assert_allclose(shifted[:,:4]-self.frozen.MU[:,:4], revision.RECEPTOR_OFFSETS, atol=1e-14)

    def test_two_window_operator_reduces_to_archived_at_zero_correlation(self):
        # With a block-diagonal prior, posterior means/covariances for each
        # window are the archived single-window quantities in the same order.
        from unittest.mock import patch
        with patch.object(revision, "TIME_CORRELATION", 0.):
            paired, _ = revision.response_operator(self.frozen, revision.STRESS_DESIGN, revision.ASYM_PROP)
        single, _ = revision.response_operator(self.frozen, revision.BASE_DESIGN, revision.ASYM_PROP)
        for r in range(4):
            _, _, gain, factor, _ = paired[r]
            single_factors = [single[j][3] for j in (r,r+4)]
            covariance = factor @ factor.T
            for i, individual in enumerate(single_factors):
                block = slice(5*i,5*(i+1))
                np.testing.assert_allclose(covariance[block,block], individual @ individual.T, atol=1e-12)
            np.testing.assert_allclose(covariance[:5,5:], 0., atol=1e-12)
            np.testing.assert_allclose(gain[:5,:single[r][2].shape[1]], single[r][2], atol=1e-12)

    def test_archived_and_revised_output(self):
        data = pd.read_csv(RESULTS/"benchmark_summary.csv").set_index(["design","method"])
        pairs = pd.read_csv(RESULTS/"benchmark_paired.csv")
        info = json.loads((RESULTS/"benchmark_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(info["cases"], 1000)
        self.assertEqual(info["draws_per_case"], 4000)
        self.assertTrue(all(v<1e-8 for v in info["archived_replay_max_absolute_difference"].values()))
        for key, expected in [(revision.LEAKED,.887),(revision.PROP,.953),(revision.REFERENCE_ONLY,.9055),(revision.INDEPENDENT,.9055)]:
            self.assertAlmostEqual(data.loc[(revision.BASE_DESIGN,key),"coverage"], expected)
        correction = pairs[(pairs["method"] == revision.REFERENCE_ONLY) & (pairs["metric"] == "coverage")].iloc[0]
        self.assertAlmostEqual(correction.difference, .0185)
        self.assertLess(correction.paired_mcse, .003)
        self.assertEqual(len(data), 13)
        self.assertTrue(data["coverage"].between(0,1).all())
        self.assertTrue((data["interval_width_pp"]>0).all())

    def test_single_case_regeneration_matches_frozen_engine(self):
        cases, evidence = revision.read_cases(self.archived/"benchmark_truth.csv", self.frozen.FEATURES)
        _, jobs, _ = revision.prepare(self.frozen, revision.BASE_DESIGN, ["complete_correct"], cases[:1], evidence[:1])
        z = np.random.default_rng([20261031,0,123]).normal(size=(600,8,5))
        test = revision.sample_distances(jobs["complete_correct"], 0, z)
        ops = self.frozen.operators("complete_correct")
        centers = np.stack([self.frozen.MU[:,j]+gain@(evidence[0,ind,j]-self.frozen.MU[ind,j])
                             for j,(ind,gain,factor) in enumerate(ops)])
        logs = centers + np.einsum("nkj,kij->nki", z, np.array([o[2] for o in ops]))
        reference = self.frozen.distances(expit(logs.transpose(0,2,1)))
        np.testing.assert_allclose(test, reference, atol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--followup", type=Path, default=Path(__file__).resolve().parent.parent/"followup")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent/"results")
    args, remaining = parser.parse_known_args()
    FOLLOWUP, RESULTS = args.followup, args.results
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)