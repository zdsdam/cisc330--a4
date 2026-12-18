"""
Task 5 — convert instructor-supplied longitude and latitude to inward rays.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
  * Gamma_Knife_201_Beam_Directions_Longitude_Latitude.xlsx, Beam angles and Source XYZ
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BEAM_ANGLES = ROOT / "data/beam_angles.csv"
# [Radiosurgery slide 10, Gamma Knife]
# [HW-Gamma-Knife pp. 2 and 4–5, aligned frames, target centre and head axes]
ISOCENTER = np.array([-30., 60., 0.])
# An arbitrary line anchor. At 200 mm from focus, even the nearest
# anchor is more than 100 mm from the centre of the head.
ANCHOR_DISTANCE = 200.0


def load_beam_geometry():
    """Load workbook columns transcribed in original row order by Beam ID."""
    return np.genfromtxt(BEAM_ANGLES, delimiter=",", names=True,
                         dtype=None, encoding="utf-8")


def beam_direction(source, isocenter=ISOCENTER):
    """Normalize along the last axis for one source or a batch."""
    # Subtract in this order to point inward from the source.
    delta = np.asarray(isocenter) - np.asarray(source)

    # A source at the focus has no unique direction.
    length = np.linalg.norm(delta, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length == 0):
        raise ValueError("Invalid source or focus")
    return delta / length


def generate_beams(isocenter=ISOCENTER):
    # [HW-Gamma-Knife p. 4, five rings converging at the target]
    rows = load_beam_geometry()
    lon, lat = np.deg2rad([rows["beam_lon_deg"], rows["beam_lat_deg"]])
    # Beam angles describe radiation travel in MRI RAS.
    u = np.column_stack((np.cos(lat)*np.cos(lon),
                         np.cos(lat)*np.sin(lon), np.sin(lat)))

    # An exterior point defines the line without assuming a machine radius.
    sources = np.asarray(isocenter) - ANCHOR_DISTANCE*u
    _, rings = np.unique(rows["ring"], return_inverse=True)
    return rings + 1, sources, u


def run():
    # Use the complete beam list to catch missing or misordered beams.
    rings, s, u = generate_beams()

    # Advance each unit vector by its source distance to check convergence.
    length = np.linalg.norm(s - ISOCENTER, axis=1)
    miss = np.linalg.norm(s + length[:, None]*u - ISOCENTER, axis=1)

    # Summarize worst-case errors and show one direction from each ring.
    print("Beams", len(s), "maximum unit error", abs(np.linalg.norm(u, axis=1)-1).max(),
          "maximum focus miss (mm)", miss.max())
    print("First direction per ring", u[np.unique(rings, return_index=True)[1]])
    return rings, s, u


if __name__ == "__main__":
    run()
