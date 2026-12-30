"""Q3 2026 filing anchors and settlement allocation regression checks."""
import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from model import ModelParams, dscr_analysis, rate_shock_curve, run_simulation
from validate import ConfigValidationError, load_and_validate

ROOT = Path(__file__).resolve().parents[1]


class Q3RefreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_and_validate(ROOT / "config/2026Q3.yaml", verbose=False)

    def test_reported_book_values_and_signed_fair_value_bridge(self):
        self.assertEqual(round(self.cfg["_derived"]["gaap_bvps_baseline"], 2), 11.12)
        self.assertEqual(round(self.cfg["_derived"]["econ_bvps_baseline"], 2), 11.44)
        bridge = self.cfg["book_value_reconciliation"]
        self.assertEqual(bridge["fv_adj_residential_loans_carrying_mm"], -23.2)
        self.assertAlmostEqual(1123.7 - 23.2 + 55.9, bridge["economic_common_equity_mm"])

    def test_rate_anchors_match_filing_rounding(self):
        curve = rate_shock_curve(self.cfg, [-100, -50, 0, 50, 100])
        np.testing.assert_allclose(curve["dnpv_mm"],
                                   [131.259, 71.176, 0, -82.270, -175.634],
                                   rtol=0, atol=.0005)

    def test_liquidity_and_both_default_modes(self):
        for mode in ("negative_equity", "ramp"):
            with self.subTest(mode=mode):
                params = ModelParams.from_config(self.cfg, n_sims=1000, default_mode=mode)
                res = run_simulation(self.cfg, params)
                self.assertAlmostEqual(res.available_liquidity, 324.568, places=3)
                self.assertTrue(np.isfinite(res.econ_bvps).all())
                self.assertEqual(len(res.econ_bvps), 1000)
                self.assertLess(np.median(res.econ_bvps), 11.44)

    def test_multifamily_coverage_uses_q3_aging_and_yield(self):
        res = dscr_analysis(self.cfg, measure="dpd_60plus")
        mf = next(r for r in res["rows"] if r["key"] == "mf_transitional")
        self.assertAlmostEqual(mf["delinquency"], (8755 + 62018) / 298916)
        self.assertEqual(mf["net_yield"], .0750)

    def test_missing_agency_settlement_payable_is_rejected(self):
        cfg = copy.deepcopy(self.cfg)
        agency = next(s for s in cfg["asset_allocation"]["segments"] if s["key"] == "agency")
        # Even if the column total is changed too, the equity row must not balance.
        agency["unsettled_payable_mm"] = 0
        cfg["asset_allocation"]["totals_mm"]["unsettled_payable"] = 0
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ConfigValidationError, "allocation row reconciles"):
                    load_and_validate(path, verbose=False)


if __name__ == "__main__":
    unittest.main()
