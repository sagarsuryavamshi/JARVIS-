"""Generate the original J.A.R.V.I.S. / FRIDAY living-material prototype in Blender (`JarvisCore_Prototype.blend`).

Run via:
  /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python-exit-code 1 --python tools/blender/generate_core.py
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
BLEND_OUT = REPO_ROOT / "art" / "blender" / "JarvisCore_Prototype.blend"

LOD_SUBDIVISIONS = {
    "high": (5, 4, 96, 20),
    "medium": (4, 3, 64, 14),
    "low": (3, 2, 40, 10),
}


def _reset_scene() -> bpy.types.Collection:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new("JarvisCore")
    scene.collection.children.link(col)
    return col


def _apply_spherical_uvs(bm: bmesh.types.BMesh) -> None:
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        for loop in face.loops:
            v = loop.vert.co
            r = max(1e-6, v.length)
            u = 0.5 + math.atan2(v.y, v.x) / (2.0 * math.pi)
            v_coord = 0.5 + math.asin(max(-1.0, min(1.0, v.z / r))) / math.pi
            loop[uv_layer].uv = (u, v_coord)


def _create_organic_sphere(
    name: str,
    collection: bpy.types.Collection,
    *,
    radius: float,
    subdivisions: int,
    asymmetry_amp: float,
    freq_mix: tuple[float, float, float],
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)

    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)

    fx, fy, fz = freq_mix
    for v in bm.verts:
        n = v.co.normalized()
        # Subtle multi-harmonic organic asymmetry (fluid surface tension feel)
        disp = (
            math.sin(n.x * fx + n.y * fy) * math.cos(n.z * fz) * 0.55
            + math.cos(n.y * (fx * 1.3) - n.z * (fy * 1.1)) * 0.45
        )
        v.co = n * (radius * (1.0 + asymmetry_amp * disp))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _apply_spherical_uvs(bm)
    bm.to_mesh(mesh)
    bm.free()

    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return obj


def _create_energy_flow_ribbon(
    name: str,
    collection: bpy.types.Collection,
    *,
    radius: float = 0.66,
    curve_steps: int = 96,
    profile_segments: int = 20,
) -> bpy.types.Object:
    """Create a smooth closed internal curved ribbon for refraction and depth testing."""
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)

    bm = bmesh.new()
    rings = []
    for i in range(curve_steps):
        t = (i / curve_steps) * 2.0 * math.pi
        # Closed 3D figure-8 / orbital curve inside the sphere
        center = Vector(
            (
                radius * math.sin(t) * (0.85 + 0.15 * math.cos(2.0 * t)),
                radius * 0.58 * math.sin(2.0 * t),
                radius * 0.68 * math.cos(t),
            )
        )
        dt = 1e-3
        t2 = t + dt
        next_pt = Vector(
            (
                radius * math.sin(t2) * (0.85 + 0.15 * math.cos(2.0 * t2)),
                radius * 0.58 * math.sin(2.0 * t2),
                radius * 0.68 * math.cos(t2),
            )
        )
        tangent = (next_pt - center).normalized()
        up_ref = Vector((0.0, 0.0, 1.0)) if abs(tangent.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        binormal = tangent.cross(up_ref).normalized()
        normal = binormal.cross(tangent).normalized()

        # Flattened organic ribbon cross-section with gentle pinch modulation
        width = 0.095 * (0.75 + 0.25 * math.sin(3.0 * t))
        thickness = 0.026
        ring_verts = []
        for j in range(profile_segments):
            ang = (j / profile_segments) * 2.0 * math.pi
            pt = center + binormal * (width * math.cos(ang)) + normal * (thickness * math.sin(ang))
            ring_verts.append(bm.verts.new(pt))
        rings.append(ring_verts)

    for i in range(curve_steps):
        r1 = rings[i]
        r2 = rings[(i + 1) % curve_steps]
        for j in range(profile_segments):
            j_next = (j + 1) % profile_segments
            bm.faces.new((r1[j], r1[j_next], r2[j_next], r2[j]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _apply_spherical_uvs(bm)
    bm.to_mesh(mesh)
    bm.free()

    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return obj


def build_core_geometry(lod: str = "high") -> dict[str, bpy.types.Object]:
    sub_outer, sub_inner, flow_steps, flow_seg = LOD_SUBDIVISIONS.get(lod, LOD_SUBDIVISIONS["high"])
    col = _reset_scene()

    outer = _create_organic_sphere(
        "01_OuterShell",
        col,
        radius=1.0,
        subdivisions=sub_outer,
        asymmetry_amp=0.032,
        freq_mix=(2.1, 1.7, 2.3),
    )
    inner = _create_organic_sphere(
        "02_InnerCore",
        col,
        radius=0.52,
        subdivisions=sub_inner,
        asymmetry_amp=0.065,
        freq_mix=(3.1, 2.4, 2.7),
    )
    flow = _create_energy_flow_ribbon(
        "03_EnergyFlow",
        col,
        radius=0.68,
        curve_steps=flow_steps,
        profile_segments=flow_seg,
    )
    return {"01_OuterShell": outer, "02_InnerCore": inner, "03_EnergyFlow": flow}


def main() -> None:
    objs = build_core_geometry("high")
    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    for name, obj in objs.items():
        verts = len(obj.data.vertices)
        faces = len(obj.data.polygons)
        tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
        print(f"[generate_core] {name}: verts={verts}, faces={faces}, tris={tris}")
    print(f"[generate_core] Saved {BLEND_OUT}")


if __name__ == "__main__":
    main()
