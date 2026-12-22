"""
Task 9 — independent checks with hand-calculated depths.

References
  * HW-Gamma-Knife.pdf, p. 8, Compute Beam Depth from Skin
"""

import unittest
from math import sqrt

import numpy as np
from numpy.testing import assert_allclose

from beam_depth import beam_depth
from beam_directions import ISOCENTER, generate_beams
from skin_entry_points import skin_entry_point

# A beam travelling down the z axis enters the head ellipsoid at the top,
# E = (0, 0, 80), since the z semiaxis is 80 mm.
ENTRY = skin_entry_point([0, 0, 200], [0, 0, -1])
DOWN = [0, 0, -1]


class BeamDepth(unittest.TestCase):
    def test_entry_point(self):
        assert_allclose(ENTRY, [0, 0, 80])

    def test_at_skin(self):
        self.assertAlmostEqual(beam_depth(ENTRY, ENTRY, DOWN), 0.0)

    def test_on_axis(self):
        # (0, 0, 50) is 80 - 50 = 30 mm below the skin; the head centre is 80 mm.
        assert_allclose(beam_depth([[0, 0, 50], [0, 0, 0]], ENTRY, DOWN), [30, 80])

    def test_off_axis(self):
        # (10, 0, 50) sits 10 mm to the side of the axis point (0, 0, 50),
        # so it has the same 30 mm depth.
        self.assertAlmostEqual(beam_depth([10, 0, 50], ENTRY, DOWN), 30.0)

    def test_outside_head(self):
        # (0, 0, 100) is 20 mm above the skin, on the source side.
        self.assertAlmostEqual(beam_depth([0, 0, 100], ENTRY, DOWN), -20.0)

    def test_oblique(self):
        # Beam from (100, 0, 100) along (-1, 0, -1)/sqrt(2) enters at
        # (40 sqrt(2), 0, 40 sqrt(2)) (Task 6 test); the head centre is
        # 80 mm along the beam from there.
        u = np.array([-1., 0., -1.]) / sqrt(2)
        entry = skin_entry_point([100, 0, 100], u)
        self.assertAlmostEqual(beam_depth([0, 0, 0], entry, u), 80.0)

    def test_assignment_beams(self):
        # The isocenter is on every beam, so its depth equals its straight-line
        # distance from that beam's entry point, and it lies inside the head.
        _, s, u = generate_beams()
        for a, b in zip(s, u):
            entry = skin_entry_point(a, b)
            depth = beam_depth(ISOCENTER, entry, b)
            self.assertGreater(depth, 0)
            self.assertAlmostEqual(depth, np.linalg.norm(ISOCENTER - entry), places=9)

    def test_invalid_direction(self):
        with self.assertRaises(ValueError):
            beam_depth([0, 0, 0], ENTRY, [0, 0, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
