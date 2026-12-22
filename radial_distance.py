"""
Task 8 — radial distance from a point of interest to a beam centerline.

Method
  A beam centerline passes through a point S on the beam with unit
  direction u. For a point P, let w = P - S. Its component along the beam is
  (w . u) u, so the perpendicular part is w - (w . u) u, and

      radial distance = || w - (w . u) u ||.

  Points are (3,) or (N, 3) arrays in mm; the direction is normalized here,
  so a non-unit vector gives the same answer.

References
  * HW-Gamma-Knife.pdf, p. 8, Compute Radial Distance from Beam
"""

import numpy as np

from beam_directions import generate_beams


def radial_distance(points, source, direction):
    """Shortest distance (mm) from each point to the beam centerline."""
    u = np.asarray(direction, dtype=float)
    length = np.linalg.norm(u)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Beam direction must be a nonzero vector")
    u = u / length

    # Remove the component along the beam; what is left is perpendicular.
    w = np.asarray(points, dtype=float) - np.asarray(source, dtype=float)
    along = w @ u
    perpendicular = w - np.multiply.outer(along, u)
    return np.linalg.norm(perpendicular, axis=-1)


def run():
    # Distance of the PTV and OAR centres from the first beam of each ring.
    rings, s, u = generate_beams()
    first = np.unique(rings, return_index=True)[1]
    points = np.array([[-30., 60., 0.], [0., 50., 20.]])
    print("Beam   PTV centre (mm)   OAR centre (mm)")
    for i in first:
        d = radial_distance(points, s[i], u[i])
        print(f"{i + 1:4d}   {d[0]:15.6f}   {d[1]:15.6f}")


if __name__ == "__main__":
    run()
