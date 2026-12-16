"""Reference render uses no model output. Compare at known camera geometry without refitting."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

app = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(app / "core"))
from cad import surface
from import_surface import glb

work = Path(sys.argv[1])
root = Path(sys.argv[2])


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(view, ab, vs, fs):
    p = work / f"{view:02d}.jpg"
    bgr = cv2.imread(str(p))
    # JPEG is 244 gray outside, rendered material <=206 inside
    target = np.mean(bgr, axis=2) < 229
    a, b = np.deg2rad(ab)
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    n = np.array([sa * cb, -ca * cb, sb])
    u = np.array([ca, sa, 0])
    v = np.cross(n, u)
    v0 = vs.copy()
    v0[:, 2] -= vs[:, 2].min() + 5
    q = v0 @ np.stack([u, -v]).T * (900 / 85) + 450
    # Supersample to reduce rasterization bias. No ICP or pose optimization.
    z = 5
    mask = np.zeros((900 * z, 900 * z), np.uint8)
    pq = np.rint(q * z + 2).astype(np.int32)
    for f in fs:
        cv2.fillConvexPoly(mask, pq[f], 255)
    m = cv2.resize(mask, (900, 900), interpolation=cv2.INTER_AREA) > 127
    a = target & m
    b = target | m

    def holes(arr):
        n, _, stats, centers = cv2.connectedComponentsWithStats((~arr).astype("u1"))
        return sorted(
            [
                list(
                    np.round(
                        [
                            *(centers[i] - 450) * (85 / 900),
                            2 * np.sqrt(stats[i, 4] / np.pi) * (85 / 900),
                        ],
                        3,
                    )
                )
                for i in range(1, n)
                if stats[i, 0] != 0 and stats[i, 4] > 36
            ]
        )

    return dict(
        view=view,
        heldOut=view == 6,
        sha256=digest(p),
        iou=round(float(a.sum() / b.sum()), 7),
        difference=int(np.sum(m != target)),
        union=int(b.sum()),
        holes=holes(m),
        controlHoles=holes(target),
    )


def evalone(kind):
    f = root / ("draft." + kind)
    raw = f.read_bytes()
    vs = []
    fs = []
    palette = set()
    n = 0
    for v, t, c in glb(raw) if kind == "glb" else surface(raw)[0]:
        if kind == "glb":
            v = v[:, [0, 2, 1]] * np.array([1000, -1000, 1000])
            palette.add(str(np.round(c, 1).tolist()[:3])[:45])
        vs.append(v)
        fs.append(t + n)
        n += len(v)
    v = np.vstack(vs)
    t = np.vstack(fs)
    size = np.ptp(v, axis=0)
    print(kind, size, sorted(palette))
    check = compare(6, [64, 52], v, t)
    top = compare(1, [0, 90], v, t)
    print("held-out IoU", check["iou"], "top view openings", top["holes"])
    return dict(
        sha256=digest(f),
        extents=np.round(size, 5).tolist(),
        heldOut=check,
        front=top,
        palette=sorted(palette),
    )


o = {k: evalone(k) for k in ("glb", "step")}

for result in o.values():
    if not np.allclose(result["extents"], [64, 36, 14], atol=.01):
        raise ValueError("Incorrect bounding box")
    if result["heldOut"]["iou"] < .995:
        raise ValueError("Sixth-view silhouette differs")
    front = result["front"]
    if len(front["holes"]) != 5 or not np.allclose(front["holes"], front["controlHoles"], atol=.15):
        raise ValueError("Opening locations differ")
print("Plate fixture passed in GLB and STEP.")
