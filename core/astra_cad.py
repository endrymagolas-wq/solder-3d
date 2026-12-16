"""Compile a limited, data-only CAD description. Never execute generated code."""

from math import isfinite, hypot, pi, dist
import json
import hashlib
import re
import numpy as np
from OCP.gp import gp_Pnt, gp_Ax2, gp_Dir, gp_Vec, gp_Trsf, gp_Ax1
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol,
)
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_Transform,
)
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from cad import read, triangulate
from import_surface import glb

PART_KEYS = (
    "name shape color evidence views center rotation size points holes copies".split()
)
SIZES = dict(box=3, cylinder=2, ring=3, frustum=3, ball=1, prism=1, lathe=0, wire=1)


class Rejected(ValueError):
    pass


def require(x, code="schema"):
    if not x:
        raise Rejected(code)


def keys(v, s):
    require(isinstance(v, dict) and set(v) == set(s))


def number(v, limit=5000):
    require(type(v) in (float, int) and abs(v) <= limit and isfinite(v), "number")
    return v


def vec(v, n):
    require(isinstance(v, list) and len(v) == n)
    for x in v:
        number(x)
    return v


def label(s, n):
    require(
        type(s) is str
        and 0 < len(s.strip()) <= n
        and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u202a-\u202e\u2066-\u2069]", s)
    )
    return " ".join(s.split())


def safe_polygon(xy):
    # Nonadjacent edges may not touch or cross. Reject degenerate profiles before OCC.
    v = np.array(xy, float)
    w = np.roll(v, -1, axis=0)
    require(abs(sum(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0])) > 1e-4, "polygon")

    def cross(a, b, c):
        u = b - a
        t = c - a
        return u[0] * t[1] - u[1] * t[0]

    for i, (a, b) in enumerate(zip(v, w)):
        require(dist(a, b) > 0.001, "polygon")
        for j in range(i + 2, len(v)):
            if i == 0 and j == len(v) - 1:
                continue
            c, d = v[j], w[j]
            if (np.minimum(a, b) > np.maximum(c, d)).any() or (
                np.minimum(c, d) > np.maximum(a, b)
            ).any():
                continue
            require(
                cross(a, b, c) * cross(a, b, d) > 0
                or cross(c, d, a) * cross(c, d, b) > 0,
                "polygon",
            )


def inside_polygon(x, y, r, pts):
    a = np.asarray(pts, float)
    b = np.roll(a, -1, axis=0)
    q = np.array([x, y])
    t = b - a
    frac = np.clip(np.sum((q - a) * t, axis=1) / np.sum(t * t, axis=1), 0, 1)
    require(
        np.min(np.linalg.norm(a + t * frac[:, None] - q, axis=1)) > r + 0.001, "hole"
    )
    return (
        sum(
            1
            for (ax, ay), (bx, by) in zip(a, b)
            if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax
        )
        % 2
        == 1
    )


def validate(o, id, views, span):
    keys(o, ["task", "decision", "summary", "missing", "parts"])
    require(o["task"] == id, "mismatch")
    require(type(views) is int and 1 <= views <= 12)
    if span is not None:
        require(0.1 <= number(span) <= 2000, "span")
    require(o["decision"] in ("draft", "need_views"))
    o["summary"] = label(o["summary"], 720)
    require(isinstance(o["missing"], list) and len(o["missing"]) <= 12)
    o["missing"] = [label(k, 400) for k in o["missing"]]
    parts = o["parts"]
    require(isinstance(parts, list))
    if o["decision"] == "need_views":
        require(not parts and len(o["missing"]) > 0)
        return
    require(0 < len(parts) <= 64)
    copies = holes = points = wire_points = 0
    for p in parts:
        keys(p, PART_KEYS)
        p["name"] = label(p["name"], 90)
        k = p["shape"]
        require(type(k) is str and k in SIZES)
        require(p["evidence"] in ("visible", "partial", "estimate"))
        require(
            type(p["color"]) is str and re.fullmatch(r"#[0-9a-fA-F]{6}", p["color"])
        )
        v = p["views"]
        require(
            isinstance(v, list)
            and 1 <= len(v) <= views
            and all(type(i) is int and 1 <= i <= views for i in v)
            and len(set(v)) == len(v),
            "views",
        )
        vec(p["center"], 3)
        vec(p["rotation"], 3)
        count = p["copies"]
        require(type(count) is int and 1 <= count <= 48)
        copies += count
        require(copies <= 84, "limit")
        s = vec(p["size"], SIZES[k])
        require(all(length >= 0.02 for length in s), "number")
        xy = p["points"]
        hs = p["holes"]
        require(type(xy) is list and type(hs) is list)
        holes += len(hs)
        if k == "wire":
            wire_points += len(xy)
        else:
            points += len(xy)
        require(holes <= 48 and points <= 512 and wire_points <= 640, "limit")
        if k == "ring":
            require(s[0] > s[1] + 0.002, "hole")
        if k == "frustum":
            require(abs(s[0] - s[1]) > 0.002, "number")
        if k == "wire":
            require(2 <= len(xy) <= 32 and count == 1)
            for t in xy:
                vec(t, 3)
            require(all(dist(a, b) > 0.005 for a, b in zip(xy, xy[1:])), "number")
        elif k in ("prism", "lathe"):
            require(3 <= len(xy) <= 64)
            for t in xy:
                vec(t, 2)
            safe_polygon(xy)
            if k == "lathe":
                require(min(t[0] for t in xy) >= 0, "polygon")
        else:
            require(not xy)
        if hs:
            require(k in ("box", "cylinder", "prism") and len(hs) <= 24, "hole")
            for j, h in enumerate(hs):
                x, y, d = vec(h, 3)
                r = d / 2
                require(r >= 0.01, "hole")
                if k == "box":
                    require(
                        abs(x) + r + 0.001 < s[0] / 2 and abs(y) + r + 0.001 < s[1] / 2,
                        "hole",
                    )
                if k == "cylinder":
                    require(hypot(x, y) + r + 0.001 < s[0] / 2, "hole")
                if k == "prism":
                    require(inside_polygon(x, y, r, xy), "hole")
                require(
                    all(hypot(x - a, y - b) > r + c / 2 + 0.001 for a, b, c in hs[:j]),
                    "hole",
                )
    require(any(p["evidence"] != "estimate" for p in parts), "views")


def wire_mesh(record, placement, sides=20):
    """Parallel-transport a circular section through the exact path vertices.

    A visible lead is one capped surface. The two endpoints remain local to this
    fragment. There is no extrapolation or snapping across occlusions.
    """
    path = np.asarray(
        [gp_Pnt(*p).Transformed(placement).Coord() for p in record["points"]]
    )
    direction = np.diff(path, axis=0)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    tangent = np.vstack((direction[0], direction[:-1] + direction[1:], direction[-1]))
    norms = np.linalg.norm(tangent, axis=1)
    require(norms.min() > 0.06, "bend")
    tangent /= norms[:, None]
    angles = np.arange(sides) * 2 * pi / sides
    normal = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    radius = record["size"][0] * 0.5
    rings = []
    for index, t in enumerate(tangent):
        if index:
            axis = np.cross(tangent[index - 1], t)
            c = 1 + np.dot(tangent[index - 1], t)
            require(c > 0.0001, "bend")
            normal = (
                normal
                + np.cross(axis, normal)
                + np.cross(axis, np.cross(axis, normal)) / c
            )
        normal = normal - np.dot(normal, t) * t
        normal /= np.linalg.norm(normal)
        other = np.cross(t, normal)
        rings.append(
            path[index]
            + radius
            * (np.cos(angles)[:, None] * normal + np.sin(angles)[:, None] * other)
        )
    strip = np.arange((len(path) - 1) * sides)
    nxt = strip // sides * sides + (strip + 1) % sides
    start, end = len(path) * sides, len(path) * sides + 1
    k = np.arange(sides)
    j = (k + 1) % sides
    last = start - sides
    faces = np.vstack(
        (
            np.column_stack((strip, nxt, strip + sides)),
            np.column_stack((nxt, nxt + sides, strip + sides)),
            np.column_stack((np.full_like(k, start), j, k)),
            np.column_stack((np.full_like(k, end), last + k, last + j)),
        )
    )
    xyz = np.vstack((*rings, path[0], path[-1]))
    require(np.all(np.isfinite(xyz)), "bend")
    return xyz, faces


def bounds(obj):
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(obj, b, False, False)
    return np.array(b.Get()).reshape(2, 3)


def build_local(p):
    k = p["shape"]
    s = p["size"]
    hs = p["holes"]
    pts = p["points"]
    if k == "wire":
        return []
    if k == "ball":
        obj = BRepPrimAPI_MakeSphere(s[0] / 2).Shape()
    elif k in ("prism", "lathe"):
        poly = BRepBuilderAPI_MakePolygon()
        for a, b in pts:
            poly.Add(gp_Pnt(a, b, -s[0] / 2) if k == "prism" else gp_Pnt(a, 0, b))
        poly.Close()
        face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
        obj = (
            BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, s[0])).Shape()
            if k == "prism"
            else BRepPrimAPI_MakeRevol(
                face, gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1)), 2 * pi
            ).Shape()
        )
    elif k == "box":
        obj = BRepPrimAPI_MakeBox(gp_Pnt(*[-x / 2 for x in s]), *s).Shape()
    else:
        a = gp_Ax2(gp_Pnt(0, 0, -s[-1] / 2), gp_Dir(0, 0, 1))
        if k == "ring":
            hs = [[0, 0, s[1]]]
        obj = (
            BRepPrimAPI_MakeCone(a, s[0] / 2, s[1] / 2, s[-1]).Shape()
            if k == "frustum"
            else BRepPrimAPI_MakeCylinder(a, s[0] / 2, s[-1]).Shape()
        )
    require(not obj.IsNull() and BRepCheck_Analyzer(obj).IsValid(), "solid")
    for x, y, d in hs:
        h = s[-1]
        cut = BRepAlgoAPI_Cut(
            obj,
            BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(x, y, -h / 2 - 1), gp_Dir(0, 0, 1)), d / 2, h + 2
            ).Shape(),
        )
        require(cut.IsDone(), "hole")
        obj = cut.Shape()
        require(not obj.IsNull() and BRepCheck_Analyzer(obj).IsValid(), "hole")
    return [obj]


def transform(p, turn):
    t = gp_Trsf()
    for axis, deg in zip(((1, 0, 0), (0, 1, 0), (0, 0, 1)), p["rotation"]):
        if not deg:
            continue
        r = gp_Trsf()
        r.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(*axis)), deg * pi / 180)
        t.PreMultiply(r)
    t.SetTranslationPart(gp_Vec(*p["center"]))
    if turn:
        r = gp_Trsf()
        r.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1)), turn)
        t.PreMultiply(r)
    return t


def global_parts(parts):
    for ix, p in enumerate(parts):
        shapes = build_local(p)
        for j in range(p["copies"]):
            t = transform(p, 2 * pi * j / p["copies"])
            yield ix, [BRepBuilderAPI_Transform(s, t, True).Shape() for s in shapes], t


def export_faces(xyz, faces, meta):
    """Discard only zero-area triangles at the exact precision of a GLB.

    OCCT can repeat a pole in a spherical face. A vertex pair can also become
    coincident when glTF converts coordinates to float32. Never use an area
    threshold here. A very narrow wire or edge is still valid geometry.
    """
    points = np.asarray(xyz, dtype="<f4")
    require(np.isfinite(points).all(), "glb")
    keep = np.empty(len(faces), dtype=bool)
    for start in range(0, len(faces), 32768):
        block = slice(start, start + 32768)
        t = points[faces[block]].astype(np.float64)
        cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        keep[block] = (cross != 0).any(axis=1)
    require(keep.any(), "glb")
    if not keep.all():
        indices, mapping = np.unique(faces[keep].ravel(), return_inverse=True)
        points = points[indices]
        faces = mapping.reshape(-1, 3)
    return points, faces, meta


def write_glb(meshes, report):
    import struct

    data = bytearray()
    doc = dict(
        asset=dict(version="2.0", generator="Solder 3D · draft"),
        buffers=[{}],
        nodes=[],
        meshes=[],
        materials=[],
        bufferViews=[],
        accessors=[],
        scene=0,
        scenes=[
            dict(
                nodes=[],
                extras={"draft": True, "task": report["id"], "scale": report["scale"]},
            )
        ],
    )

    def accessor(arr, fmt, code, target):
        assert len(data) % 4 == 0
        j = len(doc["accessors"])
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(data), byteLength=arr.nbytes, target=target)
        )
        d = dict(bufferView=j, componentType=code, count=len(arr), type=fmt)
        if fmt == "VEC3":
            d.update(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist())
        if fmt == "VEC4":
            d.update(normalized=True)
        doc["accessors"].append(d)
        data.extend(arr.tobytes())
        return j

    for i, (xyz, faces, part) in enumerate(meshes):
        col = np.array([*bytes.fromhex(part["color"][1:]), 255], dtype="u1")
        linear = col.astype(float) / 255
        linear[:3] = np.where(
            linear[:3] <= 0.04045,
            linear[:3] / 12.92,
            ((linear[:3] + 0.055) / 1.055) ** 2.4,
        )
        pos = accessor(xyz.astype("<f4"), "VEC3", 5126, 34962)
        idx = accessor(faces.ravel().astype("<u4"), "SCALAR", 5125, 34963)
        doc["materials"].append(
            dict(
                doubleSided=True,
                pbrMetallicRoughness=dict(
                    metallicFactor=0.05,
                    roughnessFactor=0.68,
                    baseColorFactor=linear.tolist(),
                ),
            )
        )
        doc["meshes"].append(
            dict(
                primitives=[
                    dict(
                        attributes=dict(POSITION=pos),
                        indices=idx,
                        material=i,
                    )
                ]
            )
        )
        doc["nodes"].append(
            dict(
                name=part["name"],
                mesh=i,
                extras=dict(
                    solderIndex=part["part"],
                    swatch=part["color"],
                    evidence=part["evidence"],
                    views=part["views"],
                ),
            )
        )
        doc["scenes"][0]["nodes"].append(i)
    doc["buffers"][0]["byteLength"] = len(data)
    head = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    head += b" " * ((-len(head)) % 4)
    return (
        struct.pack(
            "<4sIII4s", b"glTF", 2, len(head) + 28 + len(data), len(head), b"JSON"
        )
        + head
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


def write_step(folder, objects, span):
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for s in objects:
        builder.Add(compound, s)
    require(BRepCheck_Analyzer(compound).IsValid(), "step")
    writer = STEPControl_Writer()
    require(writer.Transfer(compound, STEPControl_AsIs) == IFSelect_RetDone, "step")
    f = folder / "draft.step"
    require(writer.Write(str(f)) == IFSelect_RetDone, "step")
    raw = f.read_bytes()
    obj, size = read(raw)
    require(
        np.allclose(span, size, atol=0.001) and BRepCheck_Analyzer(obj).IsValid(),
        "step",
    )
    return hashlib.sha256(raw).hexdigest()


def compile_plan(o, id, n, span, folder):
    validate(o, id, n, span)
    report = dict(
        version=1,
        id=id,
        decision=o["decision"],
        summary=o["summary"],
        missing=o["missing"],
        verified=False,
        anchorMm=span,
        scale="anchored" if span else "relative",
        parts=[],
        unresolvedEnds=[],
        glb=None,
        step=None,
    )
    if o["decision"] == "need_views":
        return report
    built = list(global_parts(o["parts"]))
    rectangles = [bounds(s) for _, shapes, _ in built for s in shapes]
    wires = {}
    for ix, _, t in built:
        if o["parts"][ix]["shape"] == "wire":
            xyz, faces = wire_mesh(o["parts"][ix], t)
            wires[ix] = xyz, faces
            rectangles.append(np.stack([xyz.min(0), xyz.max(0)]))
    bb = np.array(rectangles)
    lo = bb[:, 0, :].min(0)
    hi = bb[:, 1, :].max(0)
    dim = hi - lo
    require(
        np.isfinite(dim).all() and dim.min() > 0 and dim.min() / dim.max() > 1e-5,
        "number",
    )
    factor = float(span or 100) / dim.max()
    dim *= factor
    displace = -0.5 * (lo + hi) * factor
    scale = gp_Trsf()
    scale.SetScale(gp_Pnt(), float(factor))
    scale.SetTranslationPart(gp_Vec(*displace))
    report.update(
        extent=np.round(dim, 5).tolist(),
        multiplier=round(float(factor), 8),
        sourceMid=np.round((lo + hi) * 0.5, 7).tolist(),
    )

    # OCP Z-up to glTF Y-up, nominal model units to metres
    def orient(xyz):
        return xyz[..., [0, 2, 1]] * np.array([0.001, 0.001, -0.001])

    meshes = []
    outsolids = []
    nv = nf = 0
    for ix, shapes, t in built:
        part = o["parts"][ix]
        r = {
            k: part[k]
            for k in ("name", "shape", "views", "color", "copies", "evidence")
        }
        r["part"] = ix
        if ix == len(report["parts"]):
            report["parts"].append(r)
        if part["shape"] == "wire":
            for q in (part["points"][0], part["points"][-1]):
                ep = gp_Pnt(*q).Transformed(t).Transformed(scale)
                report["unresolvedEnds"].append(
                    {
                        "part": ix,
                        "point": orient(np.array(ep.Coord())).tolist(),
                        "diameter": part["size"][0] * factor * 0.001,
                    }
                )
        if ix in wires:
            xyz, faces = wires[ix]
            nv += len(xyz)
            nf += len(faces)
            require(nv <= 1_200_000 and nf <= 950_000, "limit")
            meshes.append((orient(xyz * factor + displace), faces, r))
            continue
        verts = []
        tri = []
        start = 0
        for shape in shapes:
            s = BRepBuilderAPI_Transform(shape, scale, True).Shape()
            outsolids.append(s)
            for xyz, faces, _ in triangulate(s, dim, 1_250_000, 980_000):
                verts.append(orient(xyz))
                tri.append(faces + start)
                start += len(xyz)
                nv += len(xyz)
                nf += len(faces)
                require(nv <= 1_200_000 and nf <= 950_000, "limit")
        meshes.append((np.vstack(verts), np.vstack(tri), r))
    meshes = [export_faces(*m) for m in meshes]
    nv = sum(len(v) for v, _, _ in meshes)
    clean_count = sum(len(f) for _, f, _ in meshes)
    if nf != clean_count:
        report["zeroAreaFacesRemoved"] = nf - clean_count
    nf = clean_count
    binary = write_glb(meshes, report)
    require(len(binary) < 48 * 1024 * 1024, "limit")
    check = list(glb(binary))
    require(len(check) == len(meshes) and sum(len(f) for _, f, _ in check) == nf, "glb")
    xyz = np.vstack([v for v, _, _ in check])
    require(
        np.isfinite(xyz).all()
        and np.allclose(
            np.ptp(xyz, axis=0)[[0, 2, 1]] * 1000, dim, atol=max(dim) * 0.003
        ),
        "glb",
    )
    (folder / "draft.glb").write_bytes(binary)
    report.update(glb=hashlib.sha256(binary).hexdigest(), vertices=nv, faces=nf)
    if span and not report["unresolvedEnds"]:
        report["step"] = write_step(folder, outsolids, dim)
    return report
