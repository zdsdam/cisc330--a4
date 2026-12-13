"""
Task 1 — independent checks.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from gamma_knife_to_mri_transform import (
    MARKERS, gamma_knife_to_mri, reconstruct_fiducials, rigid_transform,
    slice_crossings, transform_direction, transform_point,
)


class Registration(unittest.TestCase):
    def test_crossings(self):
        # [Radiosurgery slide 11, CT to head frame registration]
        # A2 is 80.28/120 along the diagonal, so z = 60 - 80.28.
        assert_allclose(reconstruct_fiducials(),
                        [[-20.28, 115, -20.28], [95, 0, 0], [-95, 0, 0]])

    def test_pose(self):
        # [HW-Gamma-Knife p. 2, annotated +10 degree rotation]
        # Check the fitted pose against all nine measured crossings.
        f = gamma_knife_to_mri()
        r = f[:3, :3]
        # Check orthogonality and handedness separately.
        assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(r), 1)
        assert_allclose(r, [[1, 0, 0], [0, .984808, -.173648],
                            [0, .173648, .984808]], atol=3e-5)
        assert_allclose(f[:3, 3], 0, atol=.002)
        # Check the rod model against the observed slice before testing inversion.
        self.assertLess(np.linalg.norm(slice_crossings(f)-MARKERS, axis=1).max(), .01)
        back = transform_point(np.linalg.inv(f), transform_point(f, MARKERS))
        assert_allclose(back, MARKERS, atol=1e-12)

    def test_translation(self):
        # A pure translation moves a point but leaves a direction unchanged.
        f = rigid_transform(np.eye(3), np.eye(3) + [4, 5, 6])
        assert_allclose(transform_point(f, [1, 2, 3]), [5, 7, 9])
        assert_allclose(transform_direction(f, [1, 2, 3]), [1, 2, 3])
