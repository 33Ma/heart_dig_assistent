"""Procedural cardiac teaching phantom in DICOM LPS coordinates, in millimetres."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import gaussian_filter


@dataclass
class AnatomyPart:
    """Local signed field (negative inside) for an anatomical surface."""

    name: str
    color: str
    origin: tuple[float, float, float]
    field: np.ndarray


def _profile(z):
    # Basal width, oblique long axis and a taper towards the LV apex.
    u = (z + 17) / 49
    width = np.sqrt(np.maximum(0, 1 - u*u)) * (0.97 + 0.31*u)
    return 5 - 0.34*z, -2 + 0.17*z, 49*width, 34*width


def _groove(theta, z):
    anterior = -1.27 + 0.007*z
    return (1 - 0.08*np.exp(-65*(1 - np.cos(theta - anterior)))
              - 0.05*np.exp(-48*(1 - np.cos(theta - 1.8))))


def _epicardial_path(angles, heights, radii):
    """Place each coronary control point on the same ventricular envelope."""
    z = np.asarray(heights)
    a = np.radians(angles)
    cx, cy, rx, ry = _profile(z)
    g = _groove(a, z)
    return np.column_stack((cx + rx*g*np.cos(a), cy + ry*g*np.sin(a), z, radii))


def _vessels():
    # Each control point is (patient left, posterior, superior, outer radius).
    yield "主动脉", "#bd5343", 365, [
        [(-4, -2, 10, 11), (-8, -8, 31, 12), (-9, -3, 48, 10.4),
         (-2, 6, 56, 10), (10, 16, 55, 9.5), (17, 24, 43, 8.3),
         (17, 30, 18, 7.8), (12, 35, -15, 7)],
        [(-8, 0, 49, 5.6), (-12, 0, 61, 5.1), (-18, -4, 71, 4.6)],
        [(0, 7, 54, 4.4), (1, 8, 66, 3.9), (4, 6, 76, 3.5)],
        [(11, 16, 54, 4.6), (16, 17, 64, 4.2), (23, 17, 71, 3.8)]]
    yield "肺动脉", "#627e99", 315, [
        [(-13, -14, 2, 10), (-4, -19, 18, 11), (6, -15, 33, 10),
         (12, -2, 41, 9), (25, 6, 41, 7.1), (42, 11, 37, 6.2)],
        [(12, -2, 41, 7.3), (4, 10, 40, 6.8), (-17, 16, 36, 6.3),
         (-43, 17, 32, 5.7)]]
    yield "腔静脉", "#516e87", 285, [
        [(-28, 9, 16, 10), (-34, 10, 35, 8.6), (-35, 8, 55, 7.6)],
        [(-26, 13, 12, 10), (-34, 20, -4, 8.9), (-35, 24, -21, 8)]]
    yield "肺静脉", "#a56560", 345, [
        [(side*12, 19, z, 6.6), (side*25, 26, z+2, 5.8),
         (side*42, 30, z+dz, 5.0)] for side in (-1, 1) for z, dz in ((16, -4), (29, 5))]
    lad = _epicardial_path([-68, -70, -77, -87, -96, -102], [19, 9, -10, -32, -49, -61],
                           [2.9, 2.7, 2.4, 1.9, 1.45, 1])
    marginal = _epicardial_path([-165, -155, -146, -142, -138], [13, 1, -16, -33, -46],
                                [2.5, 2.3, 1.9, 1.5, 0.95])
    yield "冠状动脉", "#d99553", 385, [
        np.vstack(([0, -5, 24, 3.2], [10, -13, 24, 3], lad)),
        _epicardial_path([-70, -65, -51, -38, -30], [9, 4, -4, -17, -34], [2.0, 1.85, 1.6, 1.2, 0.7]),
        _epicardial_path([-79, -74, -62, -46, -41], [-14, -19, -26, -39, -50], [1.6, 1.5, 1.3, 1.05, 0.65]),
        _epicardial_path([-68, -44, -16, 15, 46, 77], [19, 18, 16, 13, 12, 10],
                         [2.7, 2.5, 2.1, 1.85, 1.6, 1.1]),
        _epicardial_path([-144, -134, -119, -107], [-19, -24, -31, -43],
                         [1.5, 1.3, 1.05, 0.65]),
        _epicardial_path([-48, -42, -36, -24], [-8, -11, -12, -19],
                         [1.25, 1.14, 1.02, 0.92]),
        _epicardial_path([-16, -10, -8, -12], [16, 11, 1, -16], [1.6, 1.5, 1.1, 0.7]),
        np.vstack(([-13, -9, 25, 3], [-22, -18, 17, 2.9],
                   _epicardial_path([-131, -150, -165], [11, 10, 13], [2.7, 2.6, 2.5]),
                   marginal[1:])),
        _epicardial_path([-165, -201, -235, -259, -265, -269], [13, 13, 10, 5, -18, -44],
                         [2.5, 2.4, 2.0, 1.9, 1.6, 0.9])]
    yield "心大静脉", "#597a89", 290, [
        _epicardial_path([-94, -82, -71, -62, -58, -39, -15, 13, 46, 80, 115],
                         [-53, -37, -20, -3, 12, 15, 13, 10, 9, 7, 8],
                         [0.9, 1.2, 1.45, 1.65, 1.9, 1.9, 2.0, 2.2, 2.3, 2.6, 3.1])]


def _sample_path(controls):
    points = np.asarray(controls, dtype=float)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[:, :3], axis=0), axis=1))]
    tangent = np.gradient(points, length, axis=0)
    curve = CubicHermiteSpline(length, points, tangent)
    return curve(np.linspace(0, length[-1], int(np.ceil(length[-1]/1.7)) + 1))


def _box(axis, low, high):
    # XYZ physical bounds -> NumPy ZYX slices.
    start = np.searchsorted(axis, low)
    end = np.searchsorted(axis, high, side="right")
    return tuple(slice(i, j) for i, j in zip(start[::-1], end[::-1]))


def _coords(axis, box):
    z, y, x = (axis[sl] for sl in box)
    return x[None, None, :], y[None, :, None], z[:, None, None]


def _tube_fields(axis, paths, hollow):
    """Union of tapered spline sweeps. Work only near each centreline segment."""
    samples = [_sample_path(path) for path in paths]
    all_points = np.concatenate(samples)
    pad = all_points[:, 3:4] + 3
    box = _box(axis, (all_points[:, :3]-pad).min(0), (all_points[:, :3]+pad).max(0))
    x, y, z = _coords(axis, box)
    outer = np.full((z.size, y.size, x.size), 100, np.float32)
    inner = outer.copy()
    local_axes = [a.ravel() for a in (x, y, z)]
    for path in samples:
        # Merge the lumen as well as the wall, leaving the bifurcations open.
        field = np.full_like(outer, 100)
        lumen = field.copy()
        for a, b in zip(path, path[1:]):
            delta = b[:3] - a[:3]
            margin = max(a[3], b[3]) + 3
            lo = np.minimum(a[:3], b[:3]) - margin
            hi = np.maximum(a[:3], b[:3]) + margin
            ix, iy, iz = (slice(np.searchsorted(ax, l), np.searchsorted(ax, h, side="right"))
                          for ax, l, h in zip(local_axes, lo, hi))
            dx, dy, dz = x[:, :, ix]-a[0], y[:, iy, :]-a[1], z[iz, :, :]-a[2]
            t = np.clip((dx*delta[0] + dy*delta[1] + dz*delta[2])/np.dot(delta, delta), 0, 1)
            r = a[3] + t*(b[3]-a[3])
            dist = np.sqrt((dx-t*delta[0])**2 + (dy-t*delta[1])**2 + (dz-t*delta[2])**2) - r
            region = (iz, iy, ix)
            np.minimum(field[region], dist, out=field[region])
            np.minimum(lumen[region], dist + np.maximum(1.7, 0.23*r), out=lumen[region])
        if hollow:
            # Plane-cut distal ends reveal the vessel wall in the atlas.
            for tip, adjacent in ((path[0], path[1]), (path[-1], path[-2])):
                outward = tip[:3] - adjacent[:3]
                outward /= np.linalg.norm(outward)
                dx, dy, dz = x-tip[0], y-tip[1], z-tip[2]
                near = dx*dx + dy*dy + dz*dz < (2.6*tip[3])**2
                plane = dx*outward[0] + dy*outward[1] + dz*outward[2]
                np.maximum(field, plane, out=field, where=near)
                np.maximum(lumen, plane - tip[3], out=lumen, where=near)
        np.minimum(outer, field, out=outer)
        np.minimum(inner, lumen, out=inner)
    return box, outer, inner


def build_phantom(axis, spacing, *, include_anatomy, include_lesion=True):
    volume = np.full((axis.size,)*3, -1000, np.float32)
    parts = []

    def add(name, color, box, outer, inner, wall_hu, blood_hu, *, hollow=False):
        if not outer.size:
            return
        # Continuous partial-volume boundaries at the native sampling pitch.
        cover = np.clip(0.5 - outer/(2*spacing), 0, 1)
        blood = np.clip(0.5 - inner/(2.5*spacing), 0, 1)
        tissue = wall_hu + (blood_hu-wall_hu)*blood
        patch = volume[box]
        np.maximum(patch, -1000 + cover*(tissue+1000), out=patch)
        if include_anatomy:
            if hollow:
                field = np.maximum(outer, -inner)
            else:
                field = outer
            origin = tuple(float(axis[sl.start]) for sl in reversed(box))
            parts.append(AnatomyPart(name, color, origin, field.astype(np.float32, copy=False)))

    box = _box(axis, (-60, -52, -70), (66, 47, 36))
    x, y, z = _coords(axis, box)
    cx, cy, _, _ = _profile(z)
    dx, dy = (x-cx)/49, (y-cy)/34
    theta = np.arctan2(dy, dx)
    u = (z+17)/49
    g = _groove(theta, z)
    radial = (dx*dx + dy*dy) / ((0.97+0.31*u)*g)**2
    outer = (np.sqrt(radial + u*u)-1)*39
    lv = (np.sqrt(((x-cx-10)/23)**2 + ((y-cy-3)/20)**2 + ((z+15)/38)**2)-1)*21
    rv = (np.sqrt(((x-cx+11)/27)**2 + ((y-cy+6)/20)**2 + ((z+5)/28)**2)-1)*20
    rv = np.maximum(rv, 5-lv)  # septum between LV and crescent-shaped RV
    inner = np.maximum(np.minimum(lv, rv), outer+5)
    add("心室肌", "#a54f49", box, outer, inner, 105, 375)
    if include_lesion:
        # Retain a focal high-attenuation inclusion in the synthetic CT.
        focus = ((x-39)/4.5)**2 + ((y+11)/5)**2 + ((z-3)/5)**2
        volume[box][(focus < 1) & (outer < -1)] = 650

    for name, color, center, radii, tilt, blood in (
        ("右心房", "#a76362", (-25, 5, 19), (21, 20, 22), -0.22, 315),
        ("左心房", "#b76a60", (9, 17, 23), (25, 19, 18), 0.18, 365),
        ("右心耳", "#b27068", (-22, -10, 27), (18, 10, 10), -0.68, 315),
        ("左心耳", "#b77265", (27, -3, 26), (13, 11, 12), 0.55, 365),
    ):
        c, r = np.asarray(center), np.asarray(radii)
        box = _box(axis, c-1.6*r-3, c+1.6*r+3)
        x, y, z = _coords(axis, box)
        dx, dy, dz = x-c[0], y-c[1], z-c[2]
        if name.endswith("心耳"):
            # The appendage narrows and curls anteriorly towards its free tip.
            along = -np.sign(c[0])*dx/r[0]
            taper = np.clip(0.85 - 0.38*along, 0.45, 1.25)
            dy = (dy + 4*along + 3*along**2)/taper
            dz = (dz - tilt*dx - 1.5*np.cos(5*along))/taper
        else:
            dz = dz - tilt*dx
        outer = (np.sqrt((dx/r[0])**2 + (dy/r[1])**2 + (dz/r[2])**2)-1)*min(r)
        add(name, color, box, outer, outer+3, 95, blood)

    for name, color, blood, paths in _vessels():
        hollow = name not in ("冠状动脉", "心大静脉")
        box, outer, inner = _tube_fields(axis, paths, hollow)
        add(name, color, box, outer, inner, 125 if hollow else blood, blood, hollow=hollow)
    # Model the finite CT point-spread function before extracting HU isosurfaces.
    gaussian_filter(volume, sigma=min(0.85, 0.85/spacing), output=volume)
    return volume, tuple(parts)
