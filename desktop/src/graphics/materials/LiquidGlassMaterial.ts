import * as THREE from "three";
import type { GraphicsTunables, PersonalityPalette } from "../config/graphicsPresets";
import { getMicroSurfaceTexture } from "../textures/createMicroSurfaceTexture";

export function createLiquidGlassOuterMaterial(
  palette: PersonalityPalette,
  tunables: GraphicsTunables
): THREE.MeshPhysicalMaterial {
  const bump = getMicroSurfaceTexture();
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(palette.white),
    transmission: tunables.transmission,
    ior: tunables.ior,
    thickness: tunables.thickness,
    roughness: tunables.roughness,
    reflectivity: tunables.reflectivity,
    metalness: 0.0,
    clearcoat: 0.8,
    clearcoatRoughness: 0.04,
    attenuationColor: new THREE.Color(palette.primary),
    attenuationDistance: 1.45,
    bumpMap: bump,
    bumpScale: 0.004,
    envMapIntensity: tunables.envIntensity,
    transparent: true,
  });
}

export function createLiquidGlassInnerMaterial(palette: PersonalityPalette): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(palette.deep),
    emissive: new THREE.Color(palette.primary),
    emissiveIntensity: 0.45,
    roughness: 0.18,
    metalness: 0.2,
    clearcoat: 0.65,
  });
}
