"""
Task 8 — independent checks with hand-calculated distances.

References
  * HW-Gamma-Knife.pdf, p. 8, Compute Radial Distance from Beam
"""

import unittest
from math import sqrt

import numpy as np
from numpy.testing import assert_allclose

from beam_directions import ISOCENTER, generate_beams
from radial_distance import radial_distance


class RadialDistance(unittest.TestCase):
    def test_on_axis(self):
        # Points on the line, before and after S, are 0 mm away.
        source, u = [0, 0, 0], [0, 0, 1]
        assert_allclose(radial_distance([[0, 0, 50], [0, 0, -20]], source, u), 0)

    def test_orthogonal_offset(self):
        # Beam along +z through the origin: (3, 4, 10) is sqrt(3^2 + 4^2) = 5 mm away.
        self.assertAlmostEqual(radial_distance([3, 4, 10], [0, 0, 0], [0, 0, 1]), 5.0)

    def test_oblique(self):
        # Beam along (1, 1, 0)/sqrt(2) through the origin. P = (2, 0, 0):
        # along-beam part 2/sqrt(2) = sqrt(2), so distance sqrt(4 - 2) = sqrt(2).
        u = np.array([1, 1, 0]) / sqrt(2)
        self.assertAlmostEqual(radial_distance([2, 0, 0], [0, 0, 0], u), sqrt(2))
        # A non-unit direction describes the same line.
        self.assertAlmostEqual(radial_distance([2, 0, 0], [0, 0, 0], [5, 5, 0]), sqrt(2))

    def test_assignment_beams(self):
        # Every beam passes through the isocenter, so it is 0 mm from all of them.
        _, s, u = generate_beams()
        d = np.array([radial_distance(ISOCENTER, a, b) for a, b in zip(s, u)])
        assert_allclose(d, 0, atol=1e-9)

    def test_invalid_direction(self):
        with self.assertRaises(ValueError):
            radial_distance([1, 0, 0], [0, 0, 0], [0, 0, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
