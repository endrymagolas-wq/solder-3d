"""Read standalone Part 21 geometry locally with Open CASCADE. No assemblies by URL."""

from __future__ import annotations

import io
import re

import numpy as np

LIMIT_STEP = 16 * 1024 * 1024


def header(raw):
    # Keep parsing local to the in-memory STEP reader. No archives or file references.
    if not 70 < len(raw) <= LIMIT_STEP:
        raise ValueError("STEP size")
    b = raw.strip().upper()
    if (
        not b.startswith(b"ISO-10303-21;")
        or not b.endswith(b"END-ISO-10303-21;")
        or b"HEADER;" not in b
        or b"DATA;" not in b
        or b"FILE_SCHEMA" not in b
        or b.count(b"#") > 1_500_000
        or b.count(b"DATA;") != 1
        or any(
            token in b
            for token in (
                b"\x00",
                b"REFERENCE;",
                b"ANCHOR;",
                b"EXTERNAL_SOURCE(",
                b"DOCUMENT_FILE(",
                b"FILE://",
                b"EXTERNAL_DEFINED_REPRESENTATION(",
            )
        )
        or re.search(rb"(?:^|;)\s*REFERENCE\s*;", b) is not None
    ):
        raise ValueError("not a standalone STEP model")


def read(raw):
    header(raw)
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    reader = STEPControl_Reader()
    if reader.ReadStream("model.step", io.BytesIO(raw)) != IFSelect_RetDone:
        raise ValueError("reader")
    reader.SetSystemLengthUnit(1.0)
    count = reader.NbRootsForTransfer()
    if not 0 < count <= 5000 or reader.TransferRoots() != count:
        raise ValueError("incomplete STEP transfer")
    obj = reader.OneShape()
    if obj.IsNull():
        raise ValueError("empty")
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(obj, box, False, False)
    if box.IsVoid() or box.IsOpen():
        raise ValueError("invalid bounds")
    lo, hi = np.array(box.Get(), dtype=float).reshape(2, 3)
    span = hi - lo
    if not (np.isfinite(span).all() and 0.0001 < span.max() <= 1e6):
        raise ValueError("invalid extents")
    return obj, span


def triangulate(obj, span, vmax, fmax):
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    mesh = BRepMesh_IncrementalMesh(
        obj, float(np.clip(span.max() * 0.0007, 0.003, 1)), False, 0.16, False
    )
    if not mesh.IsDone():
        raise ValueError("mesh failed")
    exp = TopExp_Explorer(obj, TopAbs_FACE)
    nv = nf = surfaces = 0
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or tri.NbTriangles() < 1:
            raise ValueError("missing face")
        nv += tri.NbNodes()
        nf += tri.NbTriangles()
        surfaces += 1
        if nv > vmax or nf > fmax or surfaces > 40000:
            raise ValueError("too many faces")
        t = loc.Transformation()
        xyz = np.array([tri.Node(i + 1).Transformed(t).Coord() for i in range(tri.NbNodes())])
        f = np.array([tri.Triangle(i + 1).Get() for i in range(tri.NbTriangles())], dtype=np.int32) - 1
        if (face.Orientation() == TopAbs_REVERSED) != t.IsNegative():
            f = f[:, [0, 2, 1]]
        yield xyz, f, None
        exp.Next()
    if not nf:
        raise ValueError("no faces")


def surface(raw):
    obj, span = read(raw)
    info = {"cadBoundsMm": np.round(span, 5).tolist()}
    return triangulate(obj, span, 1_500_000, 1_200_000), info
