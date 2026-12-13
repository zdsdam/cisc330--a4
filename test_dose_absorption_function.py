"""
Task 3 — independent checks.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from dose_absorption_function import build_daf_table, lookup_daf, daf


class DAF(unittest.TestCase):
    def test_depth(self):
        # [Radiosurgery slide 35, Dose Absorption Function]
        # [HW-Gamma-Knife pp. 5–6, depth anchors]
        # At 70 mm, half the drop from 1 to 0.5 has occurred.
        x = [0, 10, 20, 70, 120, 200]
        y = [.5, .75, 1, .75, .5, .1]
        assert_allclose(daf(x), y)
        assert_allclose(lookup_daf(x, build_daf_table()), y)

    def test_interpolation(self):
        # Exercise the default grid, a finer grid and a step that misses corners.
        for step in (.5, 1, 3.7):
            # Keep the printed depth samples and CSV identical.
            table = build_daf_table(step=step)
            dx = np.diff(table[:, 0])
            self.assertTrue(np.all(dx > 0))
            self.assertLessEqual(dx.max(), step+1e-12)
            # Probe between grid points to catch interpolation errors.
            x = np.linspace(0, table[-1, 0], 2001)
            assert_allclose(lookup_daf(x, table), daf(x), atol=1e-12, rtol=0)
    def test_bounds(self):
        with self.assertRaises(ValueError):
            # The default depth grid ends at 200 mm.
            lookup_daf(201, build_daf_table())
