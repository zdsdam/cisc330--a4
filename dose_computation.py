"""Task 12 — sample the head and critical regions in MRI RAS (mm)."""
import numpy as np
from beam_directions import ISOCENTER, generate_beams
from beam_safety import OAR_CENTER, OAR_RADIUS, beam_safety
from skin_entry_points import AXES, CENTER
from point_dose_all_beams import point_dose_all_beams

PTV_RADIUS = 15.
FALLOFF_RADIUS = PTV_RADIUS + 20.


def inside_head(points):
    return np.sum(((np.asarray(points)-CENTER)/AXES)**2, axis=-1) <= 1+1e-12


def grid(center, halfwidth, spacing):
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Spacing must be positive')
    axes = [c + np.arange(-int(np.ceil(w/spacing)), int(np.ceil(w/spacing))+1)*spacing
            for c,w in zip(center, halfwidth)]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1,3)


def sphere_volume(center, radius, spacing):
    p = grid(center, [radius]*3, spacing)
    return p[np.linalg.norm(p-center, axis=1) <= radius+1e-10]


def sphere_surface(center, radius, spacing):
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Spacing must be positive')
    n = max(6, int(np.ceil(4*np.pi*radius**2/spacing**2)))
    k = np.arange(n)
    z = 1-2*(k+.5)/n
    phi = k*np.pi*(3-np.sqrt(5))
    r = np.sqrt(1-z*z)
    unit = np.column_stack((r*np.cos(phi), r*np.sin(phi), z))
    # Include the six axial extrema explicitly.
    return center + radius*np.vstack((unit, np.eye(3), -np.eye(3)))


def regions(spacing):
    return {'ptv_volume': sphere_volume(ISOCENTER, PTV_RADIUS, spacing),
            'ptv_surface': sphere_surface(ISOCENTER, PTV_RADIUS, spacing),
            'oar_volume': sphere_volume(OAR_CENTER, OAR_RADIUS, spacing),
            'oar_surface': sphere_surface(OAR_CENTER, OAR_RADIUS, spacing),
            'falloff_surface': sphere_surface(ISOCENTER, FALLOFF_RADIUS, spacing)}


def initial_geometry():
    _, sources, directions = generate_beams()
    _, volume, ranking = beam_safety(sources, directions)
    return sources, directions, volume == 0, ranking


def dose_rate(points, sources, directions, active, batch_size=10000):
    """Gy/min, using Task 11 directly; outside-head dose is zero."""
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or batch_size < 1:
        raise ValueError('Expected (N,3) points and positive batch size')
    result = np.zeros(len(points))
    ids = np.flatnonzero(inside_head(points))
    for start in range(0, len(ids), batch_size):
        idx = ids[start:start+batch_size]
        result[idx] = point_dose_all_beams(points[idx], sources, directions, 1., active)
    return result


def head_grid(spacing):
    p = grid(CENTER, AXES, spacing)
    return p[inside_head(p)]
