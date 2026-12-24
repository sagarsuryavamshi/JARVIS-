"""Export High/Medium/Low glTF 2.0 (.glb) runtime models AND render 6 Blender 1920x1920 reference images."""

from __future__ import annotations

import sys
from pathlib import Path

import bpy

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from generate_core import build_core_geometry  # noqa: E402
from generate_environment import (  # noqa: E402
    bake_studio_hdri,
    configure_cycles_render,
    setup_studio_lighting,
)
from generate_materials import apply_material_study  # noqa: E402

REPO_ROOT = THIS_DIR.parents[1]
MODELS_OUT_DIR = REPO_ROOT / "desktop" / "public" / "models"
REFS_OUT_DIR = REPO_ROOT / "art" / "references"


def export_glbs() -> None:
    MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for lod in ("high", "medium", "low"):
        objs = build_core_geometry(lod)
        # Assign clean base PBR materials so GLB preserves 3 distinct named material slots
        apply_material_study(objs, personality="jarvis", study="pearlescent")
        out_path = MODELS_OUT_DIR / f"JarvisCore_{lod}.glb"
        bpy.ops.export_scene.gltf(
            filepath=str(out_path),
            export_format="GLB",
            use_selection=False,
            export_apply=True,
            export_texcoords=True,
            export_normals=True,
            export_materials="EXPORT",
        )
        total_tris = sum(
            sum(max(1, len(p.vertices) - 2) for p in o.data.polygons)
            for o in objs.values()
        )
        total_polys = sum(len(o.data.polygons) for o in objs.values())
        size_kb = out_path.stat().st_size / 1024.0
        print(
            f"[export_assets] {out_path.name}: polys={total_polys}, tris={total_tris}, size={size_kb:.1f} KB"
        )


def render_six_references(samples: int = 64, resume: bool = False) -> None:
    REFS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    combos = [
        ("jarvis", "liquid_glass", "01_JARVIS_LiquidGlass.png"),
        ("jarvis", "pearlescent", "02_JARVIS_Pearlescent.png"),
        ("jarvis", "liquid_energy", "03_JARVIS_LiquidEnergy.png"),
        ("friday", "liquid_glass", "04_FRIDAY_LiquidGlass.png"),
        ("friday", "pearlescent", "05_FRIDAY_Pearlescent.png"),
        ("friday", "liquid_energy", "06_FRIDAY_LiquidEnergy.png"),
    ]
    objs = build_core_geometry("high")
    setup_studio_lighting()
    dev = configure_cycles_render(samples=samples, width=1920, height=1920)
    scene = bpy.context.scene
    scene.render.use_persistent_data = False
    if hasattr(scene.cycles, "use_auto_tile"):
        scene.cycles.use_auto_tile = True
        scene.cycles.tile_size = 960
    print(f"[render_references] Rendering 6x 1920x1920 PNGs using Cycles device={dev}, samples={samples}")

    for personality, study, filename in combos:
        out_file = REFS_OUT_DIR / filename
        if resume and out_file.exists() and out_file.stat().st_size > 0:
            print(f"[render_references] Skipping existing {out_file.name}")
            continue
        apply_material_study(objs, personality=personality, study=study)
        scene.render.filepath = str(out_file)
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError as exc:
            print(f"[render_references] GPU render failed ({exc}); falling back to CPU for {filename}")
            scene.cycles.device = "CPU"
            bpy.ops.render.render(write_still=True)
        print(f"[render_references] Saved {out_file}")


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    mode = args[0] if args else "all"
    resume = "--resume" in args
    if mode == "hdri":
        bake_studio_hdri()
    elif mode == "glb":
        export_glbs()
    elif mode == "renders":
        render_six_references(resume=resume)
    else:
        bake_studio_hdri()
        export_glbs()
        render_six_references(resume=resume)


if __name__ == "__main__":
    main()
