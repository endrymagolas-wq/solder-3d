"""Independent analytic test camera. No input images. Distinct from BRep renderer."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

dest = Path(sys.argv[1])
dest.mkdir(exist_ok=False, parents=True)


def draw(a, b, name, sz=900):
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    d = np.array([sa * cb, -ca * cb, sb])
    u = np.array([ca, sa, 0])
    v = np.cross(d, u)
    Y, X = np.ogrid[:sz, :sz]
    p = (
        (X[..., None] - sz / 2) * u * 85 / sz
        + (sz / 2 - Y[..., None]) * v * 85 / sz
        + [0, 0, 5]
    )
    h = np.full((sz, sz), -np.inf)
    c = np.zeros((sz, sz, 3), np.uint8) + 244

    def write(t, cond, color, n):
        m = (t > h) & cond
        if not m.any():
            return
        h[m] = t[m]
        L = (
            (0.62 + 0.38 * np.clip(n @ np.array([-0.35, -0.4, 0.83]), 0, 1))
            if n.ndim == 1
            else (0.58 + 0.42 * np.clip(n[m] @ np.array([-0.35, -0.4, 0.83]), 0, 1))
        )
        c[m] = np.clip(np.asarray(L)[..., None] * color, 0, 255)

    def disk(x, y, cx, cy, r):
        return (x - cx) ** 2 + (y - cy) ** 2 <= r * r

    blue = np.array([68, 131, 198])
    silver = np.array([191, 196, 206])
    holes = [(0, 0, 5)] + [(x, y, 3) for x in [-24, 24] for y in [-11, 11]]

    def shape(x, y, z):
        ret = (
            (abs(x) <= 32.00001) & (abs(y) <= 18.00001) & (z >= -0.0001) & (z <= 6.0001)
        )
        for cx, cy, r in holes:
            ret &= ~disk(x, y, cx, cy, r - 0.0001)
        return ret

    for dim, bounds in enumerate([(-32, 32), (-18, 18), (0, 6)]):
        if abs(d[dim]) < 1e-4:
            continue
        for i, k in enumerate(bounds):
            t = (k - p[..., dim]) / d[dim]
            pt = p + d * t[..., None]
            write(t, shape(*pt.transpose(2, 0, 1)), blue, np.eye(3)[dim] * (2 * i - 1))
    if abs(d[2]) > 1e-4:
        for z in (6, 14):
            t = (z - p[..., 2]) / d[2]
            pt = p + d * t[..., None]
            write(
                t,
                disk(pt[..., 0], pt[..., 1], 0, 0, 10)
                & ~disk(pt[..., 0], pt[..., 1], 0, 0, 5),
                silver,
                np.array([0.0, 0.0, 1 if z == 14 else -1]),
            )
    A = d[0] ** 2 + d[1] ** 2
    if A > 1e-5:
        for x, y, r in holes + [(0, 0, 10)]:
            xx = p[..., 0] - x
            yy = p[..., 1] - y
            B = xx * d[0] + yy * d[1]
            D = B * B - A * (xx * xx + yy * yy - r * r)
            for sign in (-1, 1):
                t = (-B + sign * np.sqrt(D.clip(0))) / A
                z = p[..., 2] + d[2] * t
                n = np.stack(
                    [(xx + t * d[0]) / r, (yy + t * d[1]) / r, np.zeros_like(z)], -1
                ) * (1 if r == 10 else -1)
                if r != 10:
                    write(t, (D >= 0) & (z >= 0) & (z <= 6), blue, n)
                if r != 3:
                    write(t, (D >= 0) & (z >= 6) & (z <= 14), silver, n)
    Image.fromarray(c).save(dest / (name + ".jpg"), quality=96, subsampling=0)


for i, ab in enumerate([(0, 90), (0, 0), (30, 36), (-25, -54), (-76, 20), (64, 52)]):
    draw(*np.deg2rad(ab), f"{i + 1:02d}")
