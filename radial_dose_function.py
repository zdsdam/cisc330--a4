"""
Task 4 — normalized radial dose as a function of distance in mm.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import numpy as np

from lookup_table import distance, make_table, print_table

# [HW-Gamma-Knife pp. 5–6, normalized depth and radial plot anchors]
RADII = (0., 7.5, 22.5)
PROFILE = (1., 1., 0.)


def rdf(r, radii=RADII, factors=PROFILE):
    # [Radiosurgery slide 36, Radial Dose Function]
    # Linear segments reproduce the flat core and taper to zero.
    return np.interp(distance(r), radii, factors)


def build_rdf_table(max_radius=30, step=1):
    # Keep the half-millimetre corners even on a whole-mm grid.
    return make_table(max_radius, step, RADII, rdf)


def lookup_rdf(r, table):
    r = distance(r)

    # Only extend a table past its last sample once the profile reaches zero.
    if table[-1, 1] != 0 and np.any(r > table[-1, 0]):
        raise ValueError("Incomplete radial table")
    return np.interp(r, *table.T)


def run():
    # Store only nonnegative radii because the profile is symmetric.
    table = build_rdf_table()
    print_table("RDF", table, "radius_mm")
    return table


if __name__ == "__main__":
    run()
