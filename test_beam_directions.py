"""
Task 5 — independent checks.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * Gamma_Knife_201_Beam_Directions_Longitude_Latitude.xlsx, Beam angles and Source XYZ
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from beam_directions import ANCHOR_DISTANCE, ISOCENTER, generate_beams, load_beam_geometry


class BeamDirections(unittest.TestCase):
    def test_rings(self):
        # [Radiosurgery slide 10, Gamma Knife]
        # [Beam angles, workbook, A01 through E35]
        # Use the complete beam list to catch missing or misordered beams.
        rings, s, u = generate_beams()
        self.assertEqual(len(s), 201)
        self.assertEqual(len(np.unique(u, axis=0)), 201)
        assert_allclose(np.bincount(rings)[1:], [44, 44, 39, 39, 35])
        assert_allclose(np.linalg.norm(u, axis=1), 1, atol=1e-14, rtol=0)
        assert_allclose(s + ANCHOR_DISTANCE*u - ISOCENTER, 0, atol=1e-12)
        # Recover elevation independently from each inward vector's z component.
        angles = np.repeat([6, 13.5, 21, 28.5, 36], [44, 44, 39, 39, 35])
        assert_allclose(np.degrees(np.arcsin(-u[:, 2])), angles, atol=1e-6)

    def test_workbook_cartesian_components(self):
        rows = load_beam_geometry()
        expected = np.column_stack([rows["beam_unit_" + a] for a in "xyz"])
        assert_allclose(generate_beams()[2], expected, atol=1e-14, rtol=0)

    def test_hand_directions(self):
        # [cos(e)cos(a), cos(e)sin(a), sin(e)] for workbook beam angles in degrees.
        # (e,a) = (-6,93.75), (-13.5,94), (-21,99)
        _, _, u = generate_beams()
        assert_allclose(u[[0, 44, 88]], [[-.065045, .992393, -.104528],
                                         [-.067829, .970001, -.233445],
                                         [-.146044, .922087, -.358368]], atol=1e-6)
