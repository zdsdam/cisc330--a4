"""
Task 4 — independent checks.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from radial_dose_function import build_rdf_table, lookup_rdf, rdf


class RDF(unittest.TestCase):
    def test_radial(self):
        # [Radiosurgery slide 36, Radial Dose Function]
        # [HW-Gamma-Knife p. 6, plateau and linear fall to zero]
        x = [0, 7.5, 15, 22.5, 40]
        y = [1, 1, .5, 0, 0]
        assert_allclose(rdf(x), y)
        assert_allclose(lookup_rdf(x, build_rdf_table()), y)

    def test_interpolation(self):
        # Exercise the default grid, a finer grid and a step that misses corners.
        for step in (.5, 1, 3.7):
            # Store only nonnegative radii because the profile is symmetric.
            table = build_rdf_table(step=step)
            dx = np.diff(table[:, 0])
            self.assertTrue(np.all(dx > 0))
            self.assertLessEqual(dx.max(), step+1e-12)
            # Probe between grid points to catch interpolation errors.
            x = np.linspace(0, table[-1, 0], 2001)
            assert_allclose(lookup_rdf(x, table), rdf(x), atol=1e-12, rtol=0)
    def test_bounds(self):
        with self.assertRaises(ValueError):
            # A radial distance cannot be negative.
            rdf(-1)
        with self.assertRaises(ValueError):
            # A zero step cannot advance the sampling grid.
            build_rdf_table(step=0)
