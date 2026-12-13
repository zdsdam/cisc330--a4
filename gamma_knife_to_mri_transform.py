"""
gamma_knife_to_mri_transform.py — Task 1, register the frame to the MRI slice

Inputs
  Rows are A1–A3, R1–R3, L1–L3 in MRI RAS millimetres.
Output
  F_mri_gk maps Gamma Knife points into MRI coordinates.
Plan
  Locate three diagonal intersections by similar triangles, fit a proper
  rotation, then intersect all transformed rods with the observed slice.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import numpy as np

# [HW-Gamma-Knife p. 2, RAS table already in mm despite pixel wording]
MARKERS = np.array([
    [60, 116.77, 0], [-20.28, 116.77, 0], [-60, 116.77, 0],
    [95, 60.93, 0], [95, 0, 0], [95, -60.93, 0],
    [-95, 60.93, 0], [-95, 0, 0], [-95, -60.93, 0],
])
# [HW-Gamma-Knife p. 1, diagonal endpoints ordered superior to inferior]
DIAGONALS = np.array([
    [[60, 115, 60], [-60, 115, -60]],
    [[95, -60, 60], [95, 60, -60]],
    [[-95, -60, 60], [-95, 60, -60]],
])
# Diagonal starts beside A1, R3 and L3 respectively.
START = np.array([0, 5, 8])
END = np.array([2, 3, 6])
MID = np.array([1, 4, 7])


def reconstruct_fiducials(markers=MARKERS, diagonals=DIAGONALS):
    """Return the three slice crossings in frame coordinates."""
    # [Radiosurgery slide 11, CT to head frame registration]
    # Use the two outer markers as a ruler for each N-shaped localizer.
    span = markers[END] - markers[START]

    # Advance each unit vector by its source distance to check convergence.
    length = np.linalg.norm(span, axis=1)
    if np.any(length == 0):
        raise ValueError("Coincident outer markers")

    # Transfer the measured fraction to the corresponding 3D rod.
    t = np.linalg.norm(markers[MID] - markers[START], axis=1) / length
    if np.any(t > 1):
        raise ValueError("Crossing outside diagonal")
    return diagonals[:, 0] + t[:, None] * (diagonals[:, 1] - diagonals[:, 0])


def rigid_transform(source, target):
    """Least squares fit for corresponding rows, excluding reflections."""
    # Remove translation before fitting the orientation.
    x, y = source - source.mean(axis=0), target - target.mean(axis=0)
    h = x.T @ y
    if np.linalg.matrix_rank(h) < 2:
        raise ValueError("Need three noncollinear points")

    # Flip the least constrained axis if the SVD fit gives a reflection.
    u, _, vt = np.linalg.svd(h)
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1

    # Align the centroids after rotation and keep the homogeneous bottom row.
    f = np.eye(4)
    f[:3, :3] = vt.T @ u.T
    f[:3, 3] = target.mean(axis=0) - f[:3, :3] @ source.mean(axis=0)
    return f


def gamma_knife_to_mri(markers=MARKERS):
    # Only the three diagonal markers have reconstructed frame coordinates.
    return rigid_transform(reconstruct_fiducials(markers), markers[MID])


def transform_direction(f, vector):
    # Directions have zero homogeneous weight, so translation drops out.
    return np.asarray(vector) @ f[:3, :3].T


def transform_point(f, point):
    # A point also moves with the frame origin.
    return transform_direction(f, point) + f[:3, 3]


def slice_crossings(f, diagonals=DIAGONALS):
    """Predict all nine markers independently from the fitted pose."""
    # Each vertical rod shares x and y with one diagonal endpoint.
    rods = np.empty((9, 2, 3))
    rods[MID] = diagonals
    for i, side in enumerate((START, END)):
        rods[side] = diagonals[:, i, None, :]
        rods[side, :, 2] = diagonals[:, :, 2]

    # Express both endpoints in MRI coordinates before cutting at z = 0.
    a, b = transform_point(f, rods).transpose(1, 0, 2)
    if np.any(np.isclose(b[:, 2], a[:, 2])):
        raise ValueError("Rod parallel to slice")

    # Require the plane crossing to lie within the finite rod.
    t = -a[:, 2] / (b[:, 2] - a[:, 2])
    if np.any((t < 0) | (t > 1)):
        raise ValueError("Slice misses rod")
    return a + t[:, None] * (b - a)


def run():
    # Check the fitted pose against all nine measured crossings.
    f = gamma_knife_to_mri()
    pred = slice_crossings(f)
    error = np.linalg.norm(pred - MARKERS, axis=1)

    # Keep the original A, R, L order when reporting residuals.
    labels = [side + str(i) for side in "ARL" for i in (1, 2, 3)]
    print("F_mri_gk", f, "X rotation (degrees)", np.degrees(np.arctan2(f[2, 1], f[1, 1])))
    print("Translation (mm)", f[:3, 3], "RMS (mm)", np.sqrt(np.mean(error**2)))
    print(dict(zip(labels, error.tolist())))
    return pred, error, labels


if __name__ == "__main__":
    run()
