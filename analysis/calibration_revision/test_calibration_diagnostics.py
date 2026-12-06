"""Regression checks for the paired calibration analysis; reads released inputs and outputs."""
import argparse
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
import calibration_diagnostics as cal


class CalibrationChecks(unittest.TestCase):
    results = cal.HERE / "results"
    # Support both an unpacked archive and the live revision tree during discovery.
    legacy_candidates = (cal.HERE.parent / "legacy_case",
                         cal.HERE.parent.parent / "JPKPD_2026-10-31_v3_1" / "legacy_case")
    legacy = next((path for path in legacy_candidates if (path / "scripts").is_dir()), legacy_candidates[0])

    @classmethod
    def setUpClass(cls):
        cls.model = cal.load_legacy(cls.legacy)
        kappa, widths, _, _ = cls.model.calibration()
        cls.table = cls.model.E.build_ec50_table(kappa)
        cls.full_width = widths["full"]

    def test_geometric_error_identity(self):
        data = pd.read_csv(self.results / "calibration_summary.csv")
        self.assertEqual(list(data.n), [12, 11, 9])
        self.assertEqual(list(data.n_above_one), [10, 9, 7])
        mean_log_squared = np.log(data.uncentered_geometric_rmse)**2
        variance = ((data.n - 1) / data.n) * np.log(data.centered_sample_gsd)**2
        np.testing.assert_allclose(mean_log_squared, data.mean_log_ratio**2 + variance, rtol=1e-12)
        np.testing.assert_allclose(data.geometric_mean_ratio, [6.452024, 3.884960, 3.170623], atol=1e-6)

    def test_core_profiles_match_all_reference_roles(self):
        for drug in ("olanzapine", *self.model.NON_OLANZAPINE):
            z = self.model.draws(7, 0, drug, 0.5)
            original = self.model.window_draws(drug, z, self.full_width, self.table)
            expected = self.model.feature_array(original, "core_8")
            exposure = self.model.exposures(drug, cal.TIME, z)
            profiles = cal.core_profiles(self.model, self.table, drug, z, exposure,
                                         self.full_width, 1., cal.window_weights())
            np.testing.assert_allclose(profiles[0], expected, rtol=1e-11, atol=1e-12)
            np.testing.assert_array_equal(profiles[1], profiles[0])

    def test_paired_rank_probabilities_and_untouched_distances(self):
        ranks = pd.read_csv(self.results / "paired_rank_sensitivity.csv")
        counts = ranks.groupby(["rho", "scenario"]).size()
        self.assertEqual(len(counts), 6)
        self.assertTrue((counts == 18).all())
        np.testing.assert_allclose(ranks.groupby(["rho", "scenario"]).p_closest.sum(), 1., atol=1e-12)
        self.assertTrue((ranks.distance_median_mcse_pp >= 0).all())
        self.assertTrue((ranks.delta_p_closest_paired_mcse >= 0).all())
        subset = ranks[(ranks.scenario == "amisulpride_sentinels_zero_binding") & (ranks.drug != "amisulpride")]
        np.testing.assert_allclose(subset.delta_median_vs_frozen_pp, 0., atol=1e-12)

    def test_occupancy_depends_on_window_and_is_bounded(self):
        occ = pd.read_csv(self.results / "amisulpride_occupancy.csv")
        self.assertTrue((occ.mean_occupancy_pct < occ.peak_occupancy_pct).all())
        stressed = occ[occ.potency_condition == "negative_one_full_width_SD"]
        self.assertEqual(len(stressed), 6)
        self.assertTrue((stressed.mean_occupancy_pct < 50).all())
        self.assertTrue((stressed.peak_occupancy_pct > 50).all())
        self.assertNotIn("D3", cal.RECEPTORS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--legacy", required=True, type=Path)
    cli.add_argument("--results", required=True, type=Path)
    args, remaining = cli.parse_known_args()
    CalibrationChecks.legacy = args.legacy.resolve()
    CalibrationChecks.results = args.results.resolve()
    unittest.main(argv=[sys.argv[0], *remaining])
