"""
Task 2 — independent checks.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
"""

import unittest

from effective_dose_rate import effective_dose_rate


class Decay(unittest.TestCase):
    def test_decay(self):
        # [Radiosurgery slide 10, Gamma Knife] Each interval halves the rate.
        for years, expected in [(0, .01), (5.27, .005), (10.54, .0025)]:
            self.assertAlmostEqual(effective_dose_rate(elapsed_years=years), expected)
        # Check the commissioned source after 2.1 years against the hand result.
        self.assertAlmostEqual(effective_dose_rate(), .00758656133, places=10)
        with self.assertRaises(ValueError):
            # The half-life appears in the denominator.
            effective_dose_rate(half_life=0)
