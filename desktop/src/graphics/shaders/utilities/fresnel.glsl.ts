export const FRESNEL_UTILITIES_GLSL = /* glsl */ `
float fresnelTerm(vec3 viewDir, vec3 normalDir, float power) {
  float ndotv = clamp(dot(normalize(viewDir), normalize(normalDir)), 0.0, 1.0);
  return pow(1.0 - ndotv, max(0.5, power));
}
`;
