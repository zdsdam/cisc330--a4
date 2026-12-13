"""
Task 5 — translate scene offsets to the aligned MRI focus and normalize rays.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
  * Gamma-Knife-Interacive-3D-Scene.html, assignment model
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OFFSETS = ROOT / "data/source_offsets.csv"
# [Radiosurgery slide 10, Gamma Knife]
# [HW-Gamma-Knife pp. 2 and 4–5, aligned frames, target centre and head axes]
ISOCENTER = np.array([-30., 60., 0.])


def load_beam_geometry(scene=None):
    """Read cached offsets or regenerate them from the supplied Plotly HTML."""
    # Use the checked-in offsets for runs without the original HTML.
    if scene is None:
        return np.loadtxt(OFFSETS, delimiter=",", skiprows=1)
    # [Gamma-Knife-Interacive-3D-Scene.html trace 21, source/focus pairs]
    text = Path(scene).read_text().rsplit("Plotly.newPlot(", 1)[1]
    traces, _ = json.JSONDecoder().raw_decode(text[text.index("["):])
    trace = next(t for t in traces if t.get("name") == "201 Gamma Knife beam centerlines")

    # Each Plotly line consists of a source, a focus and a separator.
    points = np.array([trace[k] for k in "xyz"], dtype=float).T
    source, focus = points[::3], points[1::3]
    if source.shape != (201, 3) or not np.allclose(focus, focus[0]):
        raise ValueError("Unexpected scene geometry")

    # Remove the scene focus so the same layout can follow a new target.
    offsets = source - focus
    np.savetxt(OFFSETS, offsets, fmt="%.6f", delimiter=",",
               header="dx_mm,dy_mm,dz_mm", comments="")
    return offsets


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
    # Translate all sources together to preserve the measured azimuths.
    offsets = load_beam_geometry()
    sources = offsets + isocenter

    # Sources in one ring share a height above the focus.
    _, rings = np.unique(offsets[:, 2], return_inverse=True)
    return rings + 1, sources, beam_direction(sources, isocenter)


def run():
    # Use the full scene to catch missing or misordered beams.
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
