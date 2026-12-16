"""Offline static surface import. Keep only finite triangles and sRGB vertex colour."""

from __future__ import annotations
import io
import json
import struct
import numpy as np
from PIL import Image

LIMIT = 64 * 1024 * 1024
VERTICES = 1_500_000
FACES = 1_200_000
PIXELS = 32_000_000


def require(cond):
    if not cond:
        raise ValueError("unsupported surface")


def positive(x, limit):
    require(type(x) is int and 0 < x <= limit)
    return x


def glb_check(raw):
    # Only a single embedded BIN chunk, static triangles and bounded embedded
    # JPEG/PNG images. Nothing in the file can name a second asset to retrieve.
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", raw)
    require((magic, version, size, kind) == (b"glTF", 2, len(raw), b"JSON"))
    positive(length, 6 * 1024 * 1024)
    doc = json.loads(raw[20 : 20 + length].decode("utf8"))
    n, kind = struct.unpack_from("<I4s", raw, 20 + length)
    require(kind == b"BIN\0" and len(raw) == 28 + length + n)
    require(doc["asset"]["version"] == "2.0" and len(doc["buffers"]) == 1)

    def check_tree(obj, depth=0):
        require(depth <= 48)
        if type(obj) is dict:
            require("uri" not in obj)
            for v in obj.values():
                check_tree(v, depth + 1)
        elif type(obj) is list:
            for v in obj:
                check_tree(v, depth + 1)

    check_tree(doc)
    require(not any(doc.get(k) for k in ["animations", "skins", "extensionsRequired"]))
    require(
        not set(doc.get("extensionsUsed", []))
        & {
            "KHR_draco_mesh_compression",
            "EXT_meshopt_compression",
            "EXT_mesh_gpu_instancing",
            "KHR_texture_basisu",
        }
    )
    require(0 <= n - positive(doc["buffers"][0]["byteLength"], n) <= 3)
    views = doc["bufferViews"]
    require(len(views) < 25000)
    for v in views:
        off = v.get("byteOffset", 0)
        require(
            v["buffer"] == 0 and type(off) is int and off >= 0 and off + positive(v["byteLength"], n) <= n
        )
    accessors = doc["accessors"]
    require(len(accessors) < 25000)
    use = 0
    for a in accessors:
        require("sparse" not in a and a["bufferView"] >= 0)
        view = views[a["bufferView"]]
        count = positive(a["count"], FACES * 3)
        unit = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[a["componentType"]]
        elem = unit * {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        start, stride = a.get("byteOffset", 0), view.get("byteStride", elem)
        require(type(start) is int and type(stride) is int and start >= 0 and elem <= stride <= 252)
        require(start + (count - 1) * stride + elem <= view["byteLength"])
        use += count * elem
    require(use <= 2 * LIMIT)
    pixels = 0
    require(len(doc.get("images", [])) <= 80)
    for img in doc.get("images", []):
        require(img["mimeType"] in ("image/png", "image/jpeg") and img["bufferView"] >= 0)
        v = views[img["bufferView"]]
        start = 28 + length + v.get("byteOffset", 0)
        with Image.open(io.BytesIO(raw[start : start + v["byteLength"]]), formats=["JPEG", "PNG"]) as im:
            pixels += im.width * im.height
            require(pixels <= PIXELS and getattr(im, "n_frames", 1) == 1)
            im.verify()
    nodes, meshes = doc["nodes"], doc["meshes"]
    require(0 < len(nodes) <= 5000 and 0 < len(meshes) <= 4096)
    counts = []
    for mesh in meshes:
        vc = fc = 0
        for prim in mesh["primitives"]:
            require(prim.get("mode", 4) == 4 and not prim.get("targets"))
            a = accessors[prim["attributes"]["POSITION"]]
            require(a["type"] == "VEC3" and a["componentType"] == 5126)
            vc += a["count"]
            indices = accessors[prim["indices"]]["count"] if "indices" in prim else a["count"]
            require(indices % 3 == 0)
            fc += indices // 3
        counts.append((vc, fc))
    seen = set()
    total_v = total_f = 0

    def walk(i, depth):
        nonlocal total_v, total_f
        require(type(i) is int and i >= 0 and i not in seen and depth < 96)
        seen.add(i)
        node = nodes[i]
        if "mesh" in node:
            require(node["mesh"] >= 0)
            v, f = counts[node["mesh"]]
            total_v += v
            total_f += f
        for child in node.get("children", []):
            walk(child, depth + 1)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(root, 0)
    require(len(seen) == len(nodes))
    require(0 < total_v <= VERTICES and 0 < total_f <= FACES)


def glb(raw):
    glb_check(raw)
    import trimesh

    scene = trimesh.load_scene(
        io.BytesIO(raw), file_type="glb", resolver={}, allow_remote=False, process=False
    )
    for node in scene.graph.nodes_geometry:
        matrix, name = scene.graph[node]
        mesh = scene.geometry[name]
        require(isinstance(mesh, trimesh.Trimesh))
        xyz = trimesh.transform_points(mesh.vertices, matrix)
        faces = (
            np.asarray(mesh.faces)[:, ::-1]
            if np.linalg.det(matrix[:3, :3]) < 0
            else np.asarray(mesh.faces)
        )
        col = None
        vis = mesh.visual
        if vis.kind == "texture":
            factor = getattr(vis.material, "baseColorFactor", None)
            if vis.uv is None and factor is not None:
                # Untextured glTF materials use a constant linear factor; there is no UV
                # array for trimesh to sample or infer the number of vertices from.
                linear = np.asarray(factor, dtype=float)[:3] / 255.0
                srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1/2.4) - 0.055)
                col = np.rint(srgb * 255)
            else:
                col = vis.to_color().vertex_colors
        elif vis.kind in ("vertex", "face"):
            col = vis.vertex_colors
        yield xyz, faces, col
