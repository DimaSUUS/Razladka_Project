"""Сборка страницы и график напряжения."""
import unittest

import numpy as np
import pandas as pd

import exhibit


class TensionTests(unittest.TestCase):
    def test_burst_lifts_tension_above_the_quiet_path(self):
        idx = pd.bdate_range("2020-01-01", periods=90)
        steps = np.resize([0.01, -0.01], 90).astype(float)
        quiet = exhibit.tension(pd.Series(np.exp(np.cumsum(steps)), index=idx))
        steps[70:74] = 0.1
        hot = exhibit.tension(pd.Series(np.exp(np.cumsum(steps)), index=idx))
        self.assertEqual(float(quiet.iloc[73]), 0.0)
        self.assertGreaterEqual(float(hot.iloc[73]), 0.2)


if __name__ == "__main__":
    unittest.main()
