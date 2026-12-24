"""Physically-based Cycles material studies for J.A.R.V.I.S. and FRIDAY."""

from __future__ import annotations

import bpy

PALETTES = {
    "jarvis": {
        "primary": (0.019, 0.127, 0.822, 1.0),     # #2563EB Cobalt blue (linear approx)
        "deep": (0.002, 0.010, 0.051, 1.0),        # #061A40 Deep midnight blue
        "highlight": (0.205, 0.651, 0.974, 1.0),   # #7DD3FC Ice blue
        "white": (0.745, 0.888, 0.982, 1.0),       # #E0F2FE Silver white
    },
    "friday": {
        "primary": (0.905, 0.171, 0.468, 1.0),     # #F472B6 Rose pink
        "deep": (0.044, 0.002, 0.127, 1.0),        # #3B0764 Deep violet
        "highlight": (0.527, 0.231, 0.974, 1.0),   # #C084FC Lavender
        "white": (1.000, 0.880, 0.896, 1.0),       # #FFF1F2 Pearl white
    },
}


def _new_material(name: str) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node]:
    if name in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[name])
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    return mat, nt, bsdf


def _add_micro_bump(nt: bpy.types.NodeTree, bsdf: bpy.types.Node, scale: float, distance: float) -> None:
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.55

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.15
    bump.inputs["Distance"].default_value = distance

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def apply_material_study(
    objects: dict[str, bpy.types.Object],
    *,
    personality: str,
    study: str,
) -> None:
    """Apply Material A (liquid_glass), B (pearlescent), or C (liquid_energy) for jarvis/friday."""
    pal = PALETTES[personality]
    outer = objects["01_OuterShell"]
    inner = objects["02_InnerCore"]
    flow = objects["03_EnergyFlow"]

    if study == "liquid_glass":
        # Material A — Liquid Glass exterior + deep refractive core + luminous internal ribbon
        mat_o, nt_o, bsdf_o = _new_material(f"MAT_{personality}_LiquidGlass_Outer")
        bsdf_o.inputs["Base Color"].default_value = pal["white"]
        bsdf_o.inputs["Roughness"].default_value = 0.035
        bsdf_o.inputs["IOR"].default_value = 1.48
        bsdf_o.inputs["Transmission Weight"].default_value = 0.96
        if "Transmission Dispersion Scale" in bsdf_o.inputs:
            bsdf_o.inputs["Transmission Dispersion Scale"].default_value = 0.12
        bsdf_o.inputs["Coat Weight"].default_value = 0.45
        bsdf_o.inputs["Coat Roughness"].default_value = 0.02
        _add_micro_bump(nt_o, bsdf_o, scale=6.5, distance=0.008)

        # Subtle internal glass tint absorption via Volume Absorption
        out_o = nt_o.nodes.get("Material Output")
        vol = nt_o.nodes.new("ShaderNodeVolumeAbsorption")
        vol.inputs["Color"].default_value = pal["primary"]
        vol.inputs["Density"].default_value = 0.65
        nt_o.links.new(vol.outputs["Volume"], out_o.inputs["Volume"])

        mat_i, nt_i, bsdf_i = _new_material(f"MAT_{personality}_LiquidGlass_Inner")
        bsdf_i.inputs["Base Color"].default_value = pal["deep"]
        bsdf_i.inputs["Roughness"].default_value = 0.14
        bsdf_i.inputs["Metallic"].default_value = 0.25
        bsdf_i.inputs["Coat Weight"].default_value = 0.7
        bsdf_i.inputs["Emission Color"].default_value = pal["primary"]
        bsdf_i.inputs["Emission Strength"].default_value = 0.9

        mat_f, _, bsdf_f = _new_material(f"MAT_{personality}_LiquidGlass_Flow")
        bsdf_f.inputs["Base Color"].default_value = pal["highlight"]
        bsdf_f.inputs["Roughness"].default_value = 0.12
        bsdf_f.inputs["Emission Color"].default_value = pal["highlight"]
        bsdf_f.inputs["Emission Strength"].default_value = 2.6

        outer.data.materials.clear(); outer.data.materials.append(mat_o)
        inner.data.materials.clear(); inner.data.materials.append(mat_i)
        flow.data.materials.clear(); flow.data.materials.append(mat_f)

    elif study == "pearlescent":
        # Material B — Pearlescent Liquid with Cycles Thin Film + Fresnel Silk Diffusion
        mat_o, nt_o, bsdf_o = _new_material(f"MAT_{personality}_Pearlescent_Outer")
        bsdf_o.inputs["Metallic"].default_value = 0.18
        bsdf_o.inputs["Roughness"].default_value = 0.20
        bsdf_o.inputs["Coat Weight"].default_value = 0.75
        bsdf_o.inputs["Coat Roughness"].default_value = 0.05
        bsdf_o.inputs["Coat IOR"].default_value = 1.62
        bsdf_o.inputs["Transmission Weight"].default_value = 0.22
        bsdf_o.inputs["Subsurface Weight"].default_value = 0.25
        if "Thin Film Thickness" in bsdf_o.inputs:
            bsdf_o.inputs["Thin Film Thickness"].default_value = 460.0
            bsdf_o.inputs["Thin Film IOR"].default_value = 1.42

        lw = nt_o.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.42
        ramp = nt_o.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = pal["deep"]
        e1 = ramp.color_ramp.elements.new(0.48)
        e1.color = pal["primary"]
        ramp.color_ramp.elements[1].position = 0.92
        ramp.color_ramp.elements[1].color = pal["highlight"]
        nt_o.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
        nt_o.links.new(ramp.outputs["Color"], bsdf_o.inputs["Base Color"])
        _add_micro_bump(nt_o, bsdf_o, scale=9.0, distance=0.004)

        mat_i, _, bsdf_i = _new_material(f"MAT_{personality}_Pearlescent_Inner")
        bsdf_i.inputs["Base Color"].default_value = pal["primary"]
        bsdf_i.inputs["Emission Color"].default_value = pal["primary"]
        bsdf_i.inputs["Emission Strength"].default_value = 0.55

        mat_f, _, bsdf_f = _new_material(f"MAT_{personality}_Pearlescent_Flow")
        bsdf_f.inputs["Base Color"].default_value = pal["highlight"]
        bsdf_f.inputs["Emission Color"].default_value = pal["white"]
        bsdf_f.inputs["Emission Strength"].default_value = 1.1

        outer.data.materials.clear(); outer.data.materials.append(mat_o)
        inner.data.materials.clear(); inner.data.materials.append(mat_i)
        flow.data.materials.clear(); flow.data.materials.append(mat_f)

    elif study == "liquid_energy":
        # Material C — Translucent shell + deep procedural noisy inner energy + controlled glow
        mat_o, nt_o, bsdf_o = _new_material(f"MAT_{personality}_LiquidEnergy_Outer")
        bsdf_o.inputs["Base Color"].default_value = pal["highlight"]
        bsdf_o.inputs["Roughness"].default_value = 0.07
        bsdf_o.inputs["IOR"].default_value = 1.38
        bsdf_o.inputs["Transmission Weight"].default_value = 0.90
        bsdf_o.inputs["Coat Weight"].default_value = 0.6

        out_o = nt_o.nodes.get("Material Output")
        vol = nt_o.nodes.new("ShaderNodeVolumeAbsorption")
        vol.inputs["Color"].default_value = pal["deep"]
        vol.inputs["Density"].default_value = 1.4
        nt_o.links.new(vol.outputs["Volume"], out_o.inputs["Volume"])

        mat_i, nt_i, bsdf_i = _new_material(f"MAT_{personality}_LiquidEnergy_Inner")
        tex_coord = nt_i.nodes.new("ShaderNodeTexCoord")
        noise = nt_i.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 3.8
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Distortion"].default_value = 1.2
        ramp = nt_i.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = pal["deep"]
        ramp.color_ramp.elements[1].position = 0.78
        ramp.color_ramp.elements[1].color = pal["highlight"]
        nt_i.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        nt_i.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt_i.links.new(ramp.outputs["Color"], bsdf_i.inputs["Base Color"])
        nt_i.links.new(ramp.outputs["Color"], bsdf_i.inputs["Emission Color"])
        bsdf_i.inputs["Emission Strength"].default_value = 2.4
        bsdf_i.inputs["Roughness"].default_value = 0.28

        mat_f, _, bsdf_f = _new_material(f"MAT_{personality}_LiquidEnergy_Flow")
        bsdf_f.inputs["Base Color"].default_value = pal["white"]
        bsdf_f.inputs["Emission Color"].default_value = pal["highlight"]
        bsdf_f.inputs["Emission Strength"].default_value = 3.2

        outer.data.materials.clear(); outer.data.materials.append(mat_o)
        inner.data.materials.clear(); inner.data.materials.append(mat_i)
        flow.data.materials.clear(); flow.data.materials.append(mat_f)
