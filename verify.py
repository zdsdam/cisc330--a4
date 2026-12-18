"""
Run Tasks 1–6, print full tables and save report figures and data.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import numpy as np
import matplotlib
# Render the figures without opening a desktop window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from pathlib import Path

import gamma_knife_to_mri_transform as task1
import effective_dose_rate as task2
import dose_absorption_function as task3
import radial_dose_function as task4
import beam_directions as task5
import skin_entry_points as task6

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"


def save(fig, name):
    # Release each figure after exporting its report image.
    fig.savefig(FIG / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def registration():
    # [Radiosurgery slide 11, CT to head frame registration]
    # Overlay the predictions and measurements at the same physical scale.
    pred, error, labels = task1.run()
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ax.scatter(*task1.MARKERS[:, :2].T, s=90, facecolors="none", edgecolors="navy", label="MRI")
    ax.scatter(*pred[:, :2].T, marker="x", color="coral", label="Rod crossing")
    for name, (x, y, _) in zip(labels, task1.MARKERS):
        ax.annotate(name, (x, y), xytext=(7, 4), textcoords="offset points")
    ax.set(xlabel="RAS X (mm)", ylabel="RAS Y (mm)", aspect="equal",
           xlim=(-120, 125), ylim=(-80, 140), title="Registration at z = 0")
    ax.legend(loc="center")

    # Plot the small residuals separately because the markers overlap.
    bars.bar(labels, error, color="#16687c")
    bars.set(title="Distance to observed marker", ylabel="Residual (mm)")
    save(fig, "registration")


def profiles():
    # Generate both tables before comparing them to the reference points.
    d, r = task3.run(), task4.run()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    # [HW-Gamma-Knife p. 6, independently read reference coordinates]
    # [Radiosurgery slide 35, Dose Absorption Function]
    axes[0].plot(*d.T, label="Table")
    axes[0].scatter([0, 20, 120], [.5, 1, .5], color="coral", label="Reference", zorder=3)
    axes[0].set(xlabel="Depth from skin (mm)", ylabel="DAF")

    # [Radiosurgery slide 36, Radial Dose Function]
    # Mirror the radial samples about the beam axis without repeating zero.
    axes[1].plot(np.r_[-r[:0:-1, 0], r[:, 0]], np.r_[r[:0:-1, 1], r[:, 1]], label="Table")
    axes[1].scatter([-22.5, -15, -7.5, 0, 7.5, 15, 22.5], [0, .5, 1, 1, 1, .5, 0],
                    color="coral", label="Reference", zorder=3)
    axes[1].set(xlabel="Signed offset from axis (mm)", ylabel="RDF")

    # Use the same normalized dose scale for both profiles.
    for ax in axes:
        ax.set_ylim(-.05, 1.1)
        ax.grid(alpha=.2)
        ax.legend()
    save(fig, "profiles")


def geometry():
    # Pair exterior points and skin entries in workbook row order.
    rings, s, u = task5.run()
    p = task6.run()
    fig = plt.figure(figsize=(12, 6))
    a, b = [fig.add_subplot(1, 2, i, projection="3d") for i in (1, 2)]

    # [HW-Gamma-Knife p. 5, head ellipsoid]
    # Stretch a unit sphere along the three head axes.
    phi, theta = np.mgrid[0:2*np.pi:60j, 0:np.pi:35j]
    b.plot_surface(task6.AXES[0]*np.cos(phi)*np.sin(theta), task6.AXES[1]*np.sin(phi)*np.sin(theta),
                   task6.AXES[2]*np.cos(theta), color="lightsteelblue", alpha=.12, shade=False)

    # Use matching ring colours and thin out paths on the skin plot.
    for i, color in enumerate(["#175985", "#008675", "#d18c12", "#aa4063", "#6641a4"], 1):
        for ax, pts in [(a, s), (b, p)]:
            group = pts[rings == i]
            ax.scatter(*group.T, color=color, s=11, label=f"Ring {i}", depthshade=False)
            for point in group[::1 if ax is a else 10]:
                ax.plot(*np.array([point, task5.ISOCENTER]).T, color=color,
                        alpha=.18 if ax is a else .65, lw=.8)

    # Preserve physical proportions and the same viewpoint in both panels.
    for ax, title in [(a, "201 beam lines from exterior anchors"), (b, "Skin entries and selected paths")]:
        ax.scatter(*task5.ISOCENTER, color="black", marker="*", s=90, label="Focus")
        ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", title=title)
        ax.set_box_aspect([np.ptp(lim) for lim in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())])
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(5))
        ax.view_init(26, -54)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=6)
    save(fig, "geometry")


if __name__ == "__main__":
    # Run in rubric order and save the three report figures.
    FIG.mkdir(exist_ok=True)
    registration()
    task2.run()
    profiles()
    geometry()
