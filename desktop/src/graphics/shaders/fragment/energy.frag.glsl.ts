import { SIMPLEX_3D_GLSL } from "../noise/simplex3d.glsl";
import { FRESNEL_UTILITIES_GLSL } from "../utilities/fresnel.glsl";

export const ENERGY_FRAGMENT_SHADER = /* glsl */ `
uniform float uTime;
uniform vec3 uPrimaryColor;
uniform vec3 uDeepColor;
uniform vec3 uHighlightColor;
uniform float uNoiseScale;
uniform float uFresnelPower;
uniform float uOpacity;
uniform float uEnvIntensity;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec3 vLocalPos;
varying vec2 vUv;

${SIMPLEX_3D_GLSL}
${FRESNEL_UTILITIES_GLSL}

void main() {
  vec3 viewDir = normalize(cameraPosition - vWorldPos);
  vec3 normalDir = normalize(vWorldNormal);

  float n1 = snoise(vLocalPos * uNoiseScale + vec3(0.0, uTime * 0.14, uTime * 0.09));
  float n2 = snoise(vLocalPos * (uNoiseScale * 2.1) - vec3(uTime * 0.11, 0.0, uTime * 0.07));
  float fluid = clamp(0.5 + 0.35 * n1 + 0.18 * n2, 0.0, 1.0);

  float rim = fresnelTerm(viewDir, normalDir, uFresnelPower);
  vec3 base = mix(uDeepColor, uPrimaryColor, smoothstep(0.18, 0.82, fluid));
  vec3 specular = uHighlightColor * rim * (0.65 * uEnvIntensity);

  // Subtle key softbox specular lobe
  vec3 keyDir = normalize(vec3(-0.6, 0.65, 0.65));
  vec3 halfVec = normalize(keyDir + viewDir);
  float spec = pow(max(dot(normalDir, halfVec), 0.0), 42.0);
  vec3 finalColor = base + specular + uHighlightColor * spec * 0.38;

  // Tone-mapped soft filmic compression so highlights never clip flat white
  finalColor = finalColor / (finalColor + vec3(0.65));
  float alpha = clamp(mix(uOpacity * 0.55, 0.96, rim + fluid * 0.25), 0.25, 0.98);
  gl_FragColor = vec4(finalColor, alpha);
}
`;
