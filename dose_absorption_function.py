"""
Task 3 — normalized depth absorption as a function of distance in mm.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import numpy as np

from lookup_table import distance, make_table, print_table

# [HW-Gamma-Knife pp. 5–6, normalized depth and radial plot anchors]
DEPTH = (0., 20., 120.)
ABSORPTION = (0.5, 1., 0.5)


def daf(d, depths=DEPTH, factors=ABSORPTION):
    # [Radiosurgery slide 35, Dose Absorption Function]
    d = distance(d)

    # Use the last two measured depths for the attenuation slope.
    slope = (factors[-1] - factors[-2]) / (depths[-1] - depths[-2])
    # Assume the final linear slope continues until zero.
    tail = factors[-1] + slope * (d - depths[-1])
    return np.where(d > depths[-1], np.maximum(0, tail),
                    np.interp(d, depths, factors))


def build_daf_table(max_depth=200, step=1):
    # The default range covers the longest head diameter.
    return make_table(max_depth, step, DEPTH, daf)


def lookup_daf(d, table):
    d = distance(d)

    # Reject depths that would silently clamp to the last sampled dose.
    if np.any(d > table[-1, 0]):
        raise ValueError("Depth outside table")
    return np.interp(d, *table.T)


def run():
    # Keep the printed depth samples and CSV identical.
    table = build_daf_table()
    print_table("DAF", table, "depth_mm")
    return table


if __name__ == "__main__":
    run()
