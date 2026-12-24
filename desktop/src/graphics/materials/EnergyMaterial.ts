import * as THREE from "three";
import type { GraphicsTunables, PersonalityPalette } from "../config/graphicsPresets";
import { CORE_VERTEX_SHADER } from "../shaders/vertex/core.vert.glsl";
import { ENERGY_FRAGMENT_SHADER } from "../shaders/fragment/energy.frag.glsl";

export function createEnergyShaderMaterial(
  palette: PersonalityPalette,
  tunables: GraphicsTunables
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: CORE_VERTEX_SHADER,
    fragmentShader: ENERGY_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 },
      uPrimaryColor: { value: new THREE.Color(palette.primary) },
      uDeepColor: { value: new THREE.Color(palette.deep) },
      uHighlightColor: { value: new THREE.Color(palette.highlight) },
      uNoiseScale: { value: tunables.noiseScale },
      uFresnelPower: { value: tunables.fresnelPower },
      uOpacity: { value: tunables.transmission },
      uEnvIntensity: { value: tunables.envIntensity },
    },
  });
}
