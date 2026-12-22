"""
Task 10 — ground-truth dose checks.

Hand calculations use a beam travelling down the z axis, entering the head
at E = (0, 0, 80), a dose rate of 0.01 Gy/min and 10 minutes, so
rate x time = 0.1 Gy. DAF = 1 at 20 mm and falls by 0.005 per mm after;
RDF = 1 out to 7.5 mm, 0.5 at 15 mm and 0 from 22.5 mm.

References
  * HW-Gamma-Knife.pdf, pp. 5-8, dose parameters and Point Dose from One Beam
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from beam_depth import beam_depth
from beam_directions import ISOCENTER, generate_beams
from effective_dose_rate import effective_dose_rate
from point_dose_one_beam import point_dose_one_beam
from skin_entry_points import skin_entry_point

SOURCE, DOWN = [0, 0, 200], [0, 0, -1]
RATE, TIME = 0.01, 10.0


def dose(points, **kw):
    return point_dose_one_beam(points, SOURCE, DOWN, TIME, dose_rate=RATE, **kw)


class PointDoseOneBeam(unittest.TestCase):
    def test_head_centre_on_axis(self):
        # (0, 0, 0): depth 80 mm, DAF = 1 - 0.005 x 60 = 0.7, radius 0, RDF = 1.
        # Dose = 0.1 x 0.7 x 1 = 0.07 Gy.
        self.assertAlmostEqual(dose([0, 0, 0]), 0.07)

    def test_off_axis_and_depth(self):
        # (15, 0, 60): depth 20 mm, DAF = 1; radius 15 mm, RDF = 0.5.
        # Dose = 0.1 x 1 x 0.5 = 0.05 Gy.
        self.assertAlmostEqual(dose([15, 0, 60]), 0.05)
        # At the skin: DAF = 0.5, RDF = 1, so 0.05 Gy; 22.5 mm to the side, 0 Gy.
        assert_allclose(dose([[0, 0, 80], [22.5, 0, 60]]), [0.05, 0.0])

    def test_blocked_and_outside(self):
        self.assertEqual(dose([0, 0, 0], active=False), 0.0)
        # 20 mm above the skin, outside the head: no dose.
        self.assertEqual(dose([0, 0, 100]), 0.0)

    def test_scales_with_time(self):
        # Doubling the irradiation time doubles the dose.
        twice = point_dose_one_beam([0, 0, 0], SOURCE, DOWN, 2 * TIME, dose_rate=RATE)
        self.assertAlmostEqual(twice, 2 * dose([0, 0, 0]))

    def test_assignment_beam_at_isocenter(self):
        # Beam 1 with the treatment-time rate (Gy/min) for 1 minute.
        # Its isocenter depth is 155.89 mm (Task 9), so
        # DAF = 1 - 0.005 x (155.89 - 20) = 0.3206, and RDF = 1 on the axis.
        _, s, u = generate_beams()
        depth = beam_depth(ISOCENTER, skin_entry_point(s[0], u[0]), u[0])
        self.assertAlmostEqual(depth, 155.89, places=2)
        expected = effective_dose_rate() * 1.0 * (1 - 0.005 * (depth - 20))
        self.assertAlmostEqual(point_dose_one_beam(ISOCENTER, s[0], u[0], 1.0), expected)
        self.assertAlmostEqual(expected, 0.00758656 * 0.3206, places=6)

    def test_invalid_time(self):
        with self.assertRaises(ValueError):
            point_dose_one_beam([0, 0, 0], SOURCE, DOWN, -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
