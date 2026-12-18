"""
Task 6 — independent checks.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import unittest
from math import sqrt

import numpy as np
from numpy.testing import assert_allclose

from beam_directions import ISOCENTER, generate_beams
from skin_entry_points import AXES, skin_entry_point


class SkinEntry(unittest.TestCase):
    def test_axes(self):
        # [HW-Gamma-Knife p. 5, head semiaxes]
        # Each principal axis crosses the surface at its own semiaxis length.
        for unit, radius in zip(np.eye(3), [80, 100, 80]):
            assert_allclose(skin_entry_point(200*unit, -unit), radius*unit)

    def test_offset_and_oblique(self):
        # y=60 leaves x^2/6400=0.64. On x=z, 2x^2=6400.
        assert_allclose(skin_entry_point([200, 60, 0], [-1, 0, 0]), [64, 60, 0])
        direction = np.array([-1., 0., -1.]) / sqrt(2)
        self.assertAlmostEqual(np.linalg.norm(direction), 1.0)
        assert_allclose(skin_entry_point([100, 0, 100], direction),
                        [40*sqrt(2), 0, 40*sqrt(2)])

    def test_special_cases(self):
        # A tangent touches once. Raising it by 1 mm misses the surface.
        assert_allclose(skin_entry_point([100, 100, 0], [-1, 0, 0]), [0, 100, 0], atol=1e-12)
        self.assertIsNone(skin_entry_point([100, 101, 0], [-1, 0, 0]))
        # A ray facing away has only backward intersections.
        self.assertIsNone(skin_entry_point([100, 0, 0], [1, 0, 0]))
        with self.assertRaises(ValueError):
            skin_entry_point([100, 0, 0], [0, 0, 0])

    def test_all_entries(self):
        _, s, u = generate_beams()
        # Intersect each incoming ray and check the original surface equation.
        p = np.array([skin_entry_point(x, v) for x, v in zip(s, u)])
        assert_allclose(np.sum((p/AXES)**2, axis=1), 1, atol=1e-12, rtol=0)
        # [Radiosurgery slide 32, Mind the beam thickness and exit side!]
        # Project onto each direction to check collinearity and entry before focus.
        t = np.sum((p-s)*u, axis=1)
        assert_allclose(s + t[:, None]*u, p, atol=1e-12)
        self.assertTrue(np.all((0 < t) & (t < np.linalg.norm(s - ISOCENTER, axis=1))))
        # The outward surface normal must oppose an incoming ray.
        self.assertTrue(np.all(np.sum(p/AXES**2*u, axis=1) < 0))
