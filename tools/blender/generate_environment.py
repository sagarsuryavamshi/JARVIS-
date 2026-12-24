"""Studio photography lighting, pure-black world setup, Metal Cycles config, and local 1K HDRI baker."""

from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
HDRI_OUT = REPO_ROOT / "desktop" / "public" / "hdri" / "studio_dark.hdr"


def configure_cycles_render(samples: int = 96, width: int = 1920, height: int = 1920) -> str:
    """Configure Cycles with Apple Silicon Metal GPU acceleration and safe CPU fallback."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 6

    device_used = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        metal_devs = prefs.get_devices_for_type("METAL")
        enabled_any = False
        for d in metal_devs:
            if d.type == "METAL":
                d.use = True
                enabled_any = True
        if enabled_any:
            scene.cycles.device = "GPU"
            device_used = "METAL_GPU"
        else:
            scene.cycles.device = "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    return device_used


def setup_dark_studio_world() -> None:
    """Pure black visible background while subtle dark studio ambient illuminates reflections."""
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("StudioDarkWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")

    bg_vis = nt.nodes.new("ShaderNodeBackground")
    bg_vis.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bg_vis.inputs["Strength"].default_value = 0.0

    bg_light = nt.nodes.new("ShaderNodeBackground")
    bg_light.inputs["Color"].default_value = (0.025, 0.032, 0.048, 1.0)
    bg_light.inputs["Strength"].default_value = 0.35

    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_vis.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def _point_at(obj: bpy.types.Object, target: Vector = Vector((0.0, 0.0, 0.0))) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_studio_lighting() -> bpy.types.Object:
    """Create studio softbox key light, fill light, narrow rim light, reflection cards, and camera."""
    scene = bpy.context.scene
    setup_dark_studio_world()

    light_col = bpy.data.collections.get("StudioRig") or bpy.data.collections.new("StudioRig")
    if light_col.name not in scene.collection.children:
        scene.collection.children.link(light_col)

    def _add_area(name: str, loc: tuple[float, float, float], size: float, energy: float, color: tuple[float, float, float]) -> None:
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = size
        ld.size_y = size * 0.72
        ld.energy = energy
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        light_col.objects.link(lo)
        lo.location = loc
        lo.visible_camera = False
        _point_at(lo)

    # 1. Key softbox (upper-left crisp product highlight)
    _add_area("KeySoftbox", (-2.6, -2.2, 2.4), size=2.4, energy=240.0, color=(1.0, 0.99, 0.98))
    # 2. Cool subtle fill opposite side
    _add_area("FillSoftbox", (3.0, -1.8, 0.6), size=2.8, energy=65.0, color=(0.82, 0.90, 1.0))
    # 3. Narrow rear rim light for liquid edge separation
    _add_area("RimStrip", (1.6, 2.8, 1.9), size=0.9, energy=210.0, color=(0.94, 0.97, 1.0))
    # 4. Subtle bottom bounce card light
    _add_area("BottomBounce", (0.0, -1.2, -2.6), size=2.0, energy=28.0, color=(0.75, 0.82, 0.95))

    # Consistent framed product camera
    cam_data = bpy.data.cameras.new("StudioCamera")
    cam_data.lens = 58.0
    cam_obj = bpy.data.objects.new("StudioCamera", cam_data)
    light_col.objects.link(cam_obj)
    cam_obj.location = (0.0, -4.15, 0.12)
    _point_at(cam_obj, Vector((0.0, 0.0, 0.0)))
    scene.camera = cam_obj
    return cam_obj


def bake_studio_hdri() -> Path:
    """Render an authentic self-authored 1024x512 studio softbox HDRI (.hdr) for offline Three.js PMREM."""
    import bmesh

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "HDR"

    world = bpy.data.worlds.new("HDRIBakeWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.015, 0.018, 0.028, 1.0)
    bg.inputs["Strength"].default_value = 0.6

    # Emissive softbox panels suspended around origin for clean studio specular reflections
    panels = [
        ("KeyPanel", (-2.6, -2.2, 2.4), (2.2, 1.6), (0.98, 0.99, 1.0, 1.0), 14.0),
        ("FillPanel", (3.0, -1.8, 0.5), (2.5, 1.8), (0.76, 0.88, 1.0, 1.0), 4.5),
        ("RimPanel", (1.6, 2.8, 1.9), (0.8, 2.2), (0.92, 0.96, 1.0, 1.0), 18.0),
    ]
    for name, loc, (sx, sy), color, strength in panels:
        m = bpy.data.meshes.new(name)
        o = bpy.data.objects.new(name, m)
        scene.collection.objects.link(o)
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
        for v in bm.verts:
            v.co.x *= sx
            v.co.y *= sy
        bm.to_mesh(m)
        bm.free()
        o.location = loc
        _point_at(o)
        mat = bpy.data.materials.new(f"Mat_{name}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = color
        em.inputs["Strength"].default_value = strength
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        o.data.materials.append(mat)

    cam_d = bpy.data.cameras.new("EnvCam")
    cam_d.type = "PANO"
    if hasattr(cam_d, "panorama_type"):
        cam_d.panorama_type = "EQUIRECTANGULAR"
    cam_o = bpy.data.objects.new("EnvCam", cam_d)
    scene.collection.objects.link(cam_o)
    cam_o.location = (0.0, 0.0, 0.0)
    cam_o.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.camera = cam_o

    HDRI_OUT.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(HDRI_OUT)
    bpy.ops.render.render(write_still=True)
    print(f"[generate_environment] Baked 1K CC0 studio HDRI -> {HDRI_OUT}")
    return HDRI_OUT


if __name__ == "__main__":
    bake_studio_hdri()
