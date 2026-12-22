"""
Task 7 — rank the 201 beams by how much of the organ at risk each one crosses.

Model
  Each pencil beam is a cylinder of radius r around its centerline, and the
  OAR is a sphere of radius R. The safety metric is the volume of their
  intersection (mm^3): zero means the beam misses the OAR, and a larger
  volume means more of the OAR lies inside the beam.

Beam radius
  The beam size is a planning choice, made from the anatomy and then
  adjusted for the dose results. The PTV is a 30 mm sphere, so the starting
  beam diameter is 30 mm, a radius of 15 mm, which is also where the
  handout's radial dose function falls to half. The radius is a parameter:
  when the plan changes the beam diameter (in 2 mm steps), run the ranking
  again with the new radius, e.g. run(beam_radius=16).

Beam lines
  The directions come from the instructor's workbook (Task 5); each beam is
  the line through the isocenter, anchored 200 mm before it. The OAR centre
  is only 37.4 mm from the isocenter, so the OAR lies well past the anchor,
  and the beam can be treated as an infinite cylinder. It counts on both
  sides of the isocenter, because a beam keeps irradiating after the target.
  Rotating about the centerline does not change the overlap, so the volume
  depends only on d, the distance from the OAR centre to the centerline.

Computing the volume  (see figures/beam_safety.png, left panel)
  Look along the beam. The sphere projects to a disk of radius R around the
  OAR centre O, and the beam to a disk of radius r around a point at
  distance d from O. Above each point of the plane at distance s from O,
  the sphere is 2 sqrt(R^2 - s^2) thick. So

      V(d) = integral from 0 to R of  2 sqrt(R^2 - s^2) * L(s) ds,

  where L(s) is the length of the circle of radius s around O that lies
  inside the beam disk. By the law of cosines that arc is 2 s theta with

      cos theta = (s^2 + d^2 - r^2) / (2 s d).

  L = 2 pi s when that circle is wholly inside the beam disk (s + d <= r),
  and 0 when it is wholly outside (s >= d + r, or s <= d - r). L jumps at
  those two radii, so the integral is split there and each piece uses
  Gauss-Legendre quadrature, with s = R sin t removing the square root.

Hand checks (test_beam_safety.py)
  * d >= R + r: no overlap, V = 0.
  * d = 0, r >= R: the whole sphere, V = 4/3 pi R^3.
  * d = 0, r < R: the sphere minus a "napkin ring",
        V = 4/3 pi (R^3 - (R^2 - r^2)^(3/2)).

Ranking
  Safest first: beams with zero overlap, then increasing volume. Ties among
  zero-overlap beams are broken by distance from the OAR (farther is
  safer). In the initial plan every beam with V > 0 is blocked; if the
  goals are not met, beams are unblocked from the start of the unsafe part
  of this ranking, smallest volume first.

References
  * HW-Gamma-Knife.pdf, pp. 5-8, OAR, beam model and Beam Safety task
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
"""

import numpy as np

from beam_directions import ROOT, generate_beams, load_beam_geometry

# [HW-Gamma-Knife p. 5, OAR sphere]
OAR_CENTER = np.array([0., 50., 20.])
OAR_RADIUS = 15.
# Starting beam radius: half the 30 mm PTV diameter [HW-Gamma-Knife p. 5],
# also the RDF half-dose radius [p. 6]. Adjusted during planning.
BEAM_RADIUS = 15.
GAUSS_NODES = 48        # Gauss-Legendre nodes per piece of the integral


def centerline_distance(points, sources, directions):
    """
    Perpendicular distance from each point to each beam centerline.
    For a unit direction u, |(P - S) x u| = |P - S| sin(angle).
    """
    w = np.asarray(points, float) - np.asarray(sources, float)
    return np.linalg.norm(np.cross(w, np.asarray(directions, float)), axis=-1)


def _arc_inside_beam(s, d, r):
    """Length of the circle of radius s around O that lies inside the beam disk."""
    if s + d <= r:                       # circle wholly inside the beam disk
        return 2 * np.pi * s
    if s >= d + r or s <= d - r:         # circle wholly outside it
        return 0.0
    cos_theta = (s**2 + d**2 - r**2) / (2 * s * d)   # law of cosines
    return 2 * s * np.arccos(np.clip(cos_theta, -1.0, 1.0))


def overlap_volume(d, beam_radius=BEAM_RADIUS, oar_radius=OAR_RADIUS,
                   nodes=GAUSS_NODES):
    """
    Volume (mm^3) shared by a sphere of radius oar_radius and an infinite
    cylinder of radius beam_radius whose axis passes d mm from the centre.
    Accepts a scalar or an array of distances.
    """
    d_all = np.atleast_1d(np.asarray(d, float))
    if np.any(d_all < 0) or beam_radius <= 0 or oar_radius <= 0:
        raise ValueError("Distances and radii must be nonnegative and positive")
    R, r = oar_radius, beam_radius
    x, w = np.polynomial.legendre.leggauss(nodes)

    volumes = np.zeros(len(d_all))
    for k, d in enumerate(d_all):
        if d >= R + r:
            continue
        # L(s) changes formula at s = |d - r| and s = d + r, so integrate
        # piece by piece between those points. With s = R sin t, the factor
        # 2 sqrt(R^2 - s^2) ds becomes 2 R^2 cos^2 t dt.
        breaks = [0.0, *sorted(b for b in (abs(d - r), d + r) if 0 < b < R), R]
        t_breaks = np.arcsin(np.clip(np.array(breaks) / R, 0, 1))
        for t0, t1 in zip(t_breaks[:-1], t_breaks[1:]):
            t = 0.5 * (t1 - t0) * x + 0.5 * (t1 + t0)
            arc = np.array([_arc_inside_beam(R * np.sin(ti), d, r) for ti in t])
            volumes[k] += 0.5 * (t1 - t0) * np.sum(w * 2 * R**2 * np.cos(t)**2 * arc)
    return volumes if volumes.size > 1 else float(volumes[0])


def beam_safety(sources, directions, oar_center=OAR_CENTER,
                oar_radius=OAR_RADIUS, beam_radius=BEAM_RADIUS):
    """
    Returns (distance_mm, volume_mm3, ranking) for every beam, where ranking
    lists zero-based beam indices from safest to least safe.
    """
    d = centerline_distance(oar_center, sources, directions)
    volume = np.atleast_1d(overlap_volume(d, beam_radius, oar_radius))
    # Sort by volume, then by distance from the OAR, farther first.
    ranking = np.lexsort((-d, volume))
    return d, volume, ranking


def run(beam_radius=BEAM_RADIUS):
    rings, sources, directions = generate_beams()
    names = load_beam_geometry()["beam_id"]      # workbook IDs, e.g. A01
    d, volume, ranking = beam_safety(sources, directions, beam_radius=beam_radius)
    unsafe = volume > 0
    sphere = 4 / 3 * np.pi * OAR_RADIUS**3

    print(f"Beam radius {beam_radius} mm, OAR radius {OAR_RADIUS} mm "
          f"(sphere volume {sphere:.1f} mm^3)")
    print(f"Safe beams (no overlap): {np.sum(~unsafe)}   Unsafe beams: {np.sum(unsafe)}")
    print("Unsafe beams, least unsafe first (unblock in this order):")
    print(f"  {'beam':>5} {'distance mm':>12} {'overlap mm^3':>13} {'% of OAR':>9}")
    for i in ranking[np.isin(ranking, np.flatnonzero(unsafe))]:
        print(f"  {names[i]:>5} {d[i]:12.2f} {volume[i]:13.1f} "
              f"{100 * volume[i] / sphere:9.1f}")

    rank = np.argsort(ranking) + 1
    with open(ROOT / "data/beam_safety.csv", "w") as f:
        f.write("beam_id,ring,oar_distance_mm,overlap_mm3,unsafe,safety_rank\n")
        for i in range(len(d)):
            f.write(f"{names[i]},{rings[i]},{d[i]:.6f},{volume[i]:.6f},"
                    f"{int(unsafe[i])},{rank[i]}\n")
    return d, volume, ranking


def figure(beam_radius=BEAM_RADIUS):
    """Sketch of the method and the resulting beam ranking."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    rings, sources, directions = generate_beams()
    d, volume, _ = beam_safety(sources, directions, beam_radius=beam_radius)
    R, r = OAR_RADIUS, beam_radius
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")

    # 1. Sketch: looking along the beam.
    ax = axes[0]
    ex = 20.0
    ax.add_patch(Circle((0, 0), R, fc="#f4a6a6", ec="firebrick", lw=1.5,
                        label=f"OAR, radius R = {R:g}"))
    ax.add_patch(Circle((ex, 0), r, fc="none", ec="navy", lw=1.5, ls="--",
                        label=f"beam, radius r = {r:g}"))
    s = 12.0
    th = np.arccos((s**2 + ex**2 - r**2) / (2 * s * ex))
    a = np.linspace(-th, th, 50)
    ax.plot(s * np.cos(a), s * np.sin(a), color="darkgreen", lw=3,
            label="arc L(s) inside the beam")
    ax.plot(s * np.cos(np.linspace(0, 2*np.pi, 100)), s * np.sin(np.linspace(0, 2*np.pi, 100)),
            color="darkgreen", lw=0.6, ls=":")
    ax.annotate("", (ex, 0), (0, 0), arrowprops=dict(arrowstyle="<->"))
    ax.text(ex / 2, -2.5, "d", ha="center")
    ax.plot(0, 0, "k.", ex, 0, "k+")
    ax.text(0.5, 1.2, "O")
    ax.set(xlim=(-18, 38), ylim=(-19, 19), aspect="equal",
           title="Looking along the beam\nV(d) = ∫ 2√(R²−s²) · L(s) ds")
    ax.legend(loc="lower left", fontsize=7)

    # 2. Overlap volume against distance.
    ax = axes[1]
    grid = np.linspace(0, R + r + 3, 200)
    ax.plot(grid, overlap_volume(grid, r, R), color="navy")
    ax.scatter(d, volume, s=10, color="coral", zorder=3, label="201 beams")
    ax.axvline(R + r, color="gray", ls=":", label=f"R + r = {R + r:g} mm: no overlap")
    ax.set(xlabel="distance from OAR centre to beam centerline d (mm)",
           ylabel="overlap volume (mm³)", title="Overlap volume V(d)")
    ax.legend(fontsize=8)

    # 3. Which beams are unsafe, seen from above.
    ax = axes[2]
    safe = volume == 0
    ax.scatter(*sources[safe, :2].T, s=14, color="seagreen", label="safe")
    sc = ax.scatter(*sources[~safe, :2].T, s=22, c=volume[~safe], cmap="Reds",
                    edgecolors="k", linewidths=0.3, label="unsafe")
    ax.plot(*OAR_CENTER[:2], "rx", ms=8, label="OAR centre")
    ax.plot(-30, 60, "k+", ms=8, label="PTV centre (isocenter)")
    ax.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)",
           title="Beam anchor points seen from above (x, y)")
    fig.colorbar(sc, ax=ax, label="overlap volume (mm³)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures/beam_safety.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
    figure()
