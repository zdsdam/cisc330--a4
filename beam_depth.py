"""
Task 9 — depth of a point of interest along a beam, measured from the skin.

Method
  A beam enters the head at its skin entry point E (Task 6) and travels in
  the inward unit direction u (Task 5). For a point P, project P - E onto
  the beam:

      depth = (P - E) . u

  This is the distance along the centerline from the skin to the foot of
  the perpendicular from P, which is the depth used to look up the dose
  absorption function. A point off the axis gets the depth of the
  centerline point beside it; its sideways offset is the radial distance
  (Task 8).

Sign convention
  depth > 0: inside the head, past the skin entry, in the beam's direction.
  depth = 0: at the level of the skin entry point.
  depth < 0: before the skin, outside the head on the source side.

  Points are (3,) or (N, 3) arrays in mm; the direction is normalized here.

References
  * HW-Gamma-Knife.pdf, p. 8, Compute Beam Depth from Skin
"""

import numpy as np

from beam_directions import ISOCENTER, generate_beams
from skin_entry_points import skin_entry_point


def beam_depth(points, entry, direction):
    """Signed depth (mm) of each point along the beam, from the skin entry."""
    u = np.asarray(direction, dtype=float)
    length = np.linalg.norm(u)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Beam direction must be a nonzero vector")
    u = u / length
    return (np.asarray(points, dtype=float) - np.asarray(entry, dtype=float)) @ u


def run():
    # Depth of the isocenter for the first beam of each ring.
    rings, s, u = generate_beams()
    first = np.unique(rings, return_index=True)[1]
    print("Beam   isocenter depth from skin (mm)")
    for i in first:
        entry = skin_entry_point(s[i], u[i])
        print(f"{i + 1:4d}   {beam_depth(ISOCENTER, entry, u[i]):.6f}")


if __name__ == "__main__":
    run()
