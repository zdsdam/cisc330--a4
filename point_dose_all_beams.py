"""Task 11 — total dose at points of interest from all active beams.

Sum the Task 10 contributions in Gy, using positions in mm, time in
minutes and the effective dose rate in Gy/min. Blocked beams contribute zero.
"""

import numpy as np

from beam_directions import ISOCENTER, generate_beams
from beam_safety import beam_safety
from point_dose_one_beam import (point_dose_one_beam, DOSE_RATE,
                                 DAF_TABLE, RDF_TABLE)


def point_dose_all_beams(points, sources, directions, time_min, active_mask,
                         dose_rate=DOSE_RATE, daf_table=DAF_TABLE,
                         rdf_table=RDF_TABLE):
    """Return total dose (Gy) for a point (3,) or points (N, 3)."""
    points = np.asarray(points, dtype=float)
    sources = np.asarray(sources, dtype=float)
    directions = np.asarray(directions, dtype=float)
    mask = np.asarray(active_mask)
    if points.ndim not in (1, 2) or points.shape[-1] != 3:
        raise ValueError("Points must have shape (3,) or (N, 3)")
    if sources.ndim != 2 or sources.shape[1] != 3 or directions.shape != sources.shape:
        raise ValueError("Sources and directions must have matching shape (B, 3)")
    if mask.shape != (len(sources),) or not np.isin(mask, [0, 1]).all():
        raise ValueError("Need one binary activation value per beam")
    if not np.isfinite([time_min, dose_rate]).all() or time_min < 0 or dose_rate < 0:
        raise ValueError("Time and dose rate must be finite and nonnegative")
    if not np.isfinite(points).all():
        raise ValueError("Points must be finite")

    dose = np.zeros(points.shape[:-1], dtype=float)
    for i in np.flatnonzero(mask):
        dose += point_dose_one_beam(points, sources[i], directions[i], time_min,
                                    dose_rate=dose_rate, daf_table=daf_table,
                                    rdf_table=rdf_table)
    return float(dose) if points.ndim == 1 else dose


def run(time_min=1.0):
    _, sources, directions = generate_beams()
    _, volume, _ = beam_safety(sources, directions)
    active = volume == 0
    dose = point_dose_all_beams(ISOCENTER, sources, directions, time_min, active)
    print(f"Active beams: {active.sum()}   Blocked beams: {(~active).sum()}")
    print(f"Effective dose rate: {DOSE_RATE:.8f} Gy/min")
    print(f"Irradiation time: {time_min:g} min")
    print(f"Isocenter dose: {dose:.8f} Gy")
    return dose


if __name__ == "__main__":
    run()
