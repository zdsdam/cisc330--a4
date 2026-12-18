"""
Task 6 — first intersection of each incoming ray with the head.

Edge cases
  A forward tangent gives one point. A miss returns None. An interior
  origin has only a forward exit, so it is invalid for an incident ray.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import numpy as np

from beam_directions import ROOT, generate_beams, load_beam_geometry

# [HW-Gamma-Knife pp. 2 and 4–5, aligned frames, target centre and head axes]
CENTER = np.zeros(3)
AXES = np.array([80., 100., 80.])


def skin_entry_point(source, direction, center=CENTER, axes=AXES):
    # [HW-Gamma-Knife p. 7, first line–ellipsoid intersection]
    # [Radiosurgery slide 32, Mind the beam thickness and exit side!]
    # Validate the ray and positive semiaxes before scaling coordinates.
    s, u, c, axes = np.asarray([source, direction, center, axes], dtype=float)
    if not np.isfinite([s, u, c, axes]).all() or np.any(axes <= 0):
        raise ValueError("Invalid ellipsoid or ray")

    # Scale the ellipsoid to a unit sphere and expand the squared ray length.
    q, v = (s - c) / axes, u / axes
    a, b, constant = v @ v, 2 * (q @ v), q @ q - 1
    if a == 0 or constant < -1e-12:
        raise ValueError("Need a nonzero ray starting outside the head")

    # Allow for cancellation near tangency when subtracting the two terms.
    disc = b*b - 4*a*constant
    tol = 32 * np.finfo(float).eps * (b*b + abs(4*a*constant))

    # A negative discriminant means a miss, and positive b points away.
    if disc < -tol or b > 0:
        return None

    # The smaller root gives entry. Clamp roundoff at the surface to zero.
    t = (-b - np.sqrt(max(0., disc))) / (2*a)
    return s + max(0., t) * u


def run():
    # Use the full scene to catch missing or misordered beams.
    rings, s, u = generate_beams()

    # Intersect each incoming ray and check the original surface equation.
    p = np.array([skin_entry_point(x, v) for x, v in zip(s, u)])
    err = abs(np.sum(((p - CENTER) / AXES)**2, axis=1) - 1)
    print("Surface residual mean, max", err.mean(), err.max())

    # Preserve workbook row order and beam IDs for later beam selection.
    table = np.column_stack((rings, s, u, p, err))
    print("First beam per ring", table[np.unique(rings, return_index=True)[1]])
    ids = load_beam_geometry()["beam_id"]
    np.savetxt(ROOT / "data/beams.csv", np.column_stack((ids, table.astype(object))),
               delimiter=",", fmt=["%s", "%d"] + ["%.16g"]*10, comments="",
               header="id,ring,sx_mm,sy_mm,sz_mm,ux,uy,uz,entry_x_mm,entry_y_mm,entry_z_mm,residual")
    return p


if __name__ == "__main__":
    run()
