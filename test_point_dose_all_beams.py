"""Task 11 — hand-calculated summation and activation checks."""

import unittest
import numpy as np
from numpy.testing import assert_allclose

from beam_directions import ISOCENTER, generate_beams
from beam_safety import beam_safety
from point_dose_one_beam import point_dose_one_beam
from point_dose_all_beams import point_dose_all_beams

SOURCES = [[0, 0, 200], [0, 200, 0]]
DIRECTIONS = [[0, 0, -1], [0, -1, 0]]
RATE, TIME = 0.01, 10.0


def dose(points, mask, time=TIME):
    return point_dose_all_beams(points, SOURCES, DIRECTIONS, time, mask,
                                dose_rate=RATE)


class PointDoseAllBeams(unittest.TestCase):
    def test_one_beam(self):
        # Z entry at 80 mm: DAF = 1 - 0.005*60 = 0.7; RDF = 1.
        self.assertAlmostEqual(dose([0, 0, 0], [1, 0]), 0.07)
        # Y entry at 100 mm: DAF = 1 - 0.005*80 = 0.6; RDF = 1.
        self.assertAlmostEqual(dose([0, 0, 0], [0, 1]), 0.06)

    def test_two_beams(self):
        self.assertAlmostEqual(dose([0, 0, 0], [1, 1]), 0.13)

    def test_all_blocked(self):
        self.assertEqual(dose([0, 0, 0], [0, 0]), 0.0)
        assert_allclose(dose([[0, 0, 0], [15, 0, 0]], [0, 0]), [0, 0])

    def test_time_scaling(self):
        self.assertAlmostEqual(dose([0, 0, 0], [1, 1], 20), 0.26)
        self.assertEqual(dose([0, 0, 0], [1, 1], 0), 0.0)

    def test_batch(self):
        # At x=15 both radial factors are 0.5; depths unchanged.
        assert_allclose(dose([[0, 0, 0], [15, 0, 0]], [1, 1]), [0.13, 0.065])

    def test_assignment_active_set(self):
        _, s, u = generate_beams()
        _, volume, _ = beam_safety(s, u)
        mask = volume == 0
        self.assertEqual(len(s), 201)
        self.assertEqual(mask.sum(), 122)
        expected = sum(point_dose_one_beam(ISOCENTER, si, ui, 1.0)
                       for si, ui, active in zip(s, u, mask) if active)
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(point_dose_all_beams(ISOCENTER, s, u, 1.0, mask), expected)

    def test_invalid_inputs(self):
        for mask in ([1], [1, 2]):
            with self.assertRaises(ValueError):
                dose([0, 0, 0], mask)
        with self.assertRaises(ValueError):
            dose([0, 0, 0], [0, 0], -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
