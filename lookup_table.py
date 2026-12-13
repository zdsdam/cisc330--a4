"""
Shared sampling and CSV output for the two normalized profiles.

References
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

from pathlib import Path

import numpy as np


def distance(x):
    # Apply the same distance checks to individual points and arrays.
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected finite nonnegative mm")
    return x


def make_table(limit, step, knots, function):
    # [HW-Gamma-Knife p. 7, configurable sampling and interpolation]
    # A finite positive step is required to construct the grid.
    if not np.isfinite([limit, step]).all() or min(limit, step) <= 0:
        raise ValueError("Range and step must be positive")

    # Merge the regular grid with the exact corners and upper endpoint.
    x = np.unique(np.r_[np.arange(0, limit, step), knots, limit])
    x = x[x <= limit]
    return np.column_stack((x, function(x)))


def print_table(name, table, unit):
    # Resolve the data directory relative to the module for any working directory.
    folder = Path(__file__).resolve().parent / "data"
    folder.mkdir(exist_ok=True)
    header = unit + "," + name
    np.savetxt(folder / (name.lower()+".csv"), table, delimiter=",",
               header=header, comments="", fmt="%.9g")

    # Print every sample without NumPy truncating the table.
    print(header)
    for x, y in table:
        print(f"{x:g},{y:.9g}")
