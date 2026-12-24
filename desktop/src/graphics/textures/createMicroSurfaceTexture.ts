import * as THREE from "three";
import { createNoise2D } from "simplex-noise";

let cachedRoughnessTex: THREE.DataTexture | null = null;

export function getMicroSurfaceTexture(): THREE.DataTexture {
  if (cachedRoughnessTex) return cachedRoughnessTex;
  const size = 256;
  const data = new Uint8Array(size * size * 4);
  const noise2D = createNoise2D();

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const nx = x / size;
      const ny = y / size;
      const n =
        noise2D(nx * 10, ny * 10) * 0.6 +
        noise2D(nx * 24, ny * 24) * 0.3 +
        noise2D(nx * 48, ny * 48) * 0.1;
      const val = Math.max(0, Math.min(255, Math.round((n * 0.5 + 0.5) * 255)));
      const idx = (y * size + x) * 4;
      data[idx] = val;
      data[idx + 1] = val;
      data[idx + 2] = val;
      data[idx + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  cachedRoughnessTex = tex;
  return tex;
}
