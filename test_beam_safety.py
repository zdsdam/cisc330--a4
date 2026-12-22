"""
Task 7 — independent checks of the beam-OAR overlap volume and ranking.

Hand calculations (R = 15 mm OAR radius)
  * Whole sphere: 4/3 pi 15^3 = 4/3 pi 3375 = 14137.17 mm^3.
  * Centred beam, r = 9 mm: the sphere minus a napkin ring,
    4/3 pi (15^3 - (15^2 - 9^2)^(3/2)) = 4/3 pi (3375 - 144^1.5)
    = 4/3 pi (3375 - 1728) = 4/3 pi 1647 = 6898.94 mm^3.
  * No overlap once d >= R + r = 30 mm.

References
  * HW-Gamma-Knife.pdf, pp. 5-8, OAR and Beam Safety task
"""

import unittest
from math import pi

import numpy as np
from numpy.testing import assert_allclose

from beam_directions import generate_beams
from beam_safety import (OAR_CENTER, OAR_RADIUS, beam_safety,
                         centerline_distance, overlap_volume)

SPHERE = 4 / 3 * pi * 15**3


class OverlapVolume(unittest.TestCase):
    def test_no_overlap(self):
        # A beam whose edge only reaches the OAR surface shares no volume.
        self.assertEqual(overlap_volume(30.0, 15, 15), 0.0)
        self.assertEqual(overlap_volume(45.0, 15, 15), 0.0)

    def test_whole_sphere(self):
        # A centred beam at least as wide as the OAR contains all of it,
        # and so does a wide beam slightly off centre (20 - 3 >= 15).
        assert_allclose(overlap_volume(0.0, 15, 15), 14137.17, atol=0.01)
        assert_allclose(overlap_volume(3.0, 20, 15), SPHERE, rtol=1e-12)

    def test_napkin_ring(self):
        assert_allclose(overlap_volume(0.0, 9, 15), 6898.94, atol=0.01)

    def test_shrinks_with_distance(self):
        # Moving the beam away from the OAR centre can only reduce the overlap.
        v = overlap_volume(np.linspace(0, 30, 61), 15, 15)
        self.assertTrue(np.all(np.diff(v) <= 1e-9))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            overlap_volume(-1.0)


class BeamRanking(unittest.TestCase):
    def test_distance_of_simple_beams(self):
        # Beam along +y through x = 10, z = 20: the OAR centre (0, 50, 20) is
        # 10 mm to the side. A beam aimed straight at it is 0 mm away.
        self.assertAlmostEqual(
            centerline_distance(OAR_CENTER, [10, -300, 20], [0, 1, 0]), 10.0)
        self.assertAlmostEqual(
            centerline_distance(OAR_CENTER, [0, 50, 400], [0, 0, -1]), 0.0)

    def test_beam_through_oar_centre_is_least_safe(self):
        # Add one beam aimed at the OAR centre: it must overlap the whole
        # sphere (r = R = 15) and be ranked last.
        _, s, u = generate_beams()
        aimed_source = np.array([0., 50., 220.])
        s = np.vstack([s, aimed_source])
        u = np.vstack([u, [0., 0., -1.]])
        d, volume, ranking = beam_safety(s, u)
        assert_allclose(volume[-1], SPHERE, rtol=1e-12)
        self.assertEqual(ranking[-1], len(s) - 1)

    def test_assignment_beams(self):
        _, s, u = generate_beams()
        d, volume, ranking = beam_safety(s, u)
        # Unsafe exactly when the centerline passes within R + r = 30 mm.
        np.testing.assert_array_equal(volume > 0, d < 30)
        # With the instructor's workbook directions, 79 of the 201 beams
        # pass within 30 mm of the OAR centre.
        self.assertEqual(np.sum(volume > 0), 79)
        # The ranking is a permutation ordered by volume, safest first,
        # and among safe beams the farther from the OAR comes first.
        self.assertEqual(sorted(ranking), list(range(len(s))))
        self.assertTrue(np.all(np.diff(volume[ranking]) >= 0))
        safe = ranking[volume[ranking] == 0]
        self.assertTrue(np.all(np.diff(d[safe]) <= 0))
        # No beam can overlap more than the whole OAR.
        self.assertTrue(np.all(volume <= SPHERE * (1 + 1e-12)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
