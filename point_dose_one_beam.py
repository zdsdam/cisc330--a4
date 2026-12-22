"""
Task 10 — dose at points of interest from a single beam.

Model
  dose (Gy) = effective dose rate (Gy/min)      Task 2
            x irradiation time (min)
            x DAF(depth from skin)              Tasks 3 and 9
            x RDF(radial distance from beam)    Tasks 4 and 8
            x 1 if the beam is active, 0 if it is blocked

  The beam enters the head at its skin entry point (Task 6). A point before
  the skin (depth < 0) or past the longest path through the head (depth
  beyond the DAF table, 200 mm) is outside the patient and gets no dose.

  Points are (3,) or (N, 3) arrays in mm. The DAF and RDF lookup tables are
  built once and reused, as the assignment intends.

References
  * HW-Gamma-Knife.pdf, pp. 5-8, dose parameters and Point Dose from One Beam
"""

import numpy as np

from beam_depth import beam_depth
from beam_directions import ISOCENTER, generate_beams
from dose_absorption_function import build_daf_table, lookup_daf
from effective_dose_rate import effective_dose_rate
from radial_distance import radial_distance
from radial_dose_function import build_rdf_table, lookup_rdf
from skin_entry_points import skin_entry_point

DAF_TABLE = build_daf_table()
RDF_TABLE = build_rdf_table()
DOSE_RATE = effective_dose_rate()        # Gy/min at the time of treatment


def point_dose_one_beam(points, source, direction, time_min, active=True,
                        dose_rate=DOSE_RATE, daf_table=DAF_TABLE, rdf_table=RDF_TABLE):
    """Dose (Gy) delivered to each point by one beam in time_min minutes."""
    if time_min < 0 or dose_rate < 0:
        raise ValueError("Time and dose rate must be nonnegative")
    points = np.asarray(points, dtype=float)
    if not active:
        return np.zeros(points.shape[:-1]) if points.ndim > 1 else 0.0

    entry = skin_entry_point(source, direction)
    if entry is None:                      # the beam misses the head
        return np.zeros(points.shape[:-1]) if points.ndim > 1 else 0.0

    depth = np.atleast_1d(beam_depth(points, entry, direction))
    radius = np.atleast_1d(radial_distance(points, source, direction))

    # Only points inside the head's depth range get dose. A point exactly on
    # the skin can come out a rounding error below zero, so allow 1e-9 mm.
    inside = (depth >= -1e-9) & (depth <= daf_table[-1, 0])
    dose = np.zeros(depth.shape)
    dose[inside] = (dose_rate * time_min
                    * lookup_daf(np.maximum(depth[inside], 0), daf_table)
                    * lookup_rdf(radius[inside], rdf_table))
    return dose if points.ndim > 1 else float(dose[0])


def run(time_min=1.0):
    # Dose at the isocenter from the first beam of each ring, per minute.
    rings, s, u = generate_beams()
    first = np.unique(rings, return_index=True)[1]
    print(f"Effective dose rate {DOSE_RATE:.8f} Gy/min, time {time_min} min")
    print("Beam   isocenter dose (Gy)")
    for i in first:
        print(f"{i + 1:4d}   {point_dose_one_beam(ISOCENTER, s[i], u[i], time_min):.8f}")


if __name__ == "__main__":
    run()
