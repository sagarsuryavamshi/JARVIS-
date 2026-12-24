import * as THREE from "three";
import type { GraphicsTunables, PersonalityPalette } from "../config/graphicsPresets";
import { getMicroSurfaceTexture } from "../textures/createMicroSurfaceTexture";

export function createPearlOuterMaterial(
  palette: PersonalityPalette,
  tunables: GraphicsTunables
): THREE.MeshPhysicalMaterial {
  const bump = getMicroSurfaceTexture();
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(palette.primary),
    metalness: 0.16,
    roughness: Math.max(0.12, tunables.roughness + 0.12),
    ior: tunables.ior,
    reflectivity: tunables.reflectivity,
    clearcoat: 0.9,
    clearcoatRoughness: 0.06,
    iridescence: tunables.iridescence,
    iridescenceIOR: 1.38,
    iridescenceThicknessRange: [180, 560],
    sheen: 0.65,
    sheenRoughness: 0.35,
    sheenColor: new THREE.Color(palette.highlight),
    bumpMap: bump,
    bumpScale: 0.003,
    envMapIntensity: tunables.envIntensity * 1.1,
  });
}
