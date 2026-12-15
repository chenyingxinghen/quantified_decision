import unittest
import numpy as np
from core.models.calibration_residual import fit_calibration, calibrated_score, compose, choose, STRENGTHS


class CalibrationResidualTest(unittest.TestCase):
    def test_monotonic_and_maturity(self):
        p = np.linspace(.001, 1, 1000)
        y = np.sin(p*9)
        y[-10:] = np.nan
        cal = fit_calibration(p, y)
        self.assertEqual(sum(cal['counts']), 990)
        self.assertTrue(np.all(np.diff(calibrated_score(p, cal)) > 0))
        self.assertEqual(cal, fit_calibration(p, y.copy()))

    def test_zero_is_exact_original(self):
        p = np.array([.2, .7, 1.])
        native = np.array([-4., 2., 9.])
        cal = fit_calibration(p, np.zeros(3))
        np.testing.assert_array_equal(compose(native, p, np.ones(3), cal, 0.), native)
        np.testing.assert_allclose(compose(native, p, np.ones(3), cal, .5),
                                   calibrated_score(p, cal)+.5)

    def test_selection_and_missing(self):
        metrics = {str(s): {'7': {'net_return': -.1}, '27': {'net_return': -.1}} for s in STRENGTHS}
        self.assertEqual(choose(metrics), 0.)
        metrics['0.125']['7']['net_return'] = .1
        self.assertEqual(choose(metrics), .125)
        with self.assertRaises(ValueError):
            fit_calibration([.1, .2], [np.nan, np.nan])

if __name__ == '__main__':
    unittest.main()
