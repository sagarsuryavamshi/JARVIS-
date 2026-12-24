import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { MeshTransmissionMaterial, useGLTF } from "@react-three/drei";
import * as THREE from "three";
import type {
  GraphicsTunables,
  PersonalityPalette,
  QualityPreset,
} from "../config/graphicsPresets";
import { createEnergyShaderMaterial } from "../materials/EnergyMaterial";
import {
  createLiquidGlassInnerMaterial,
  createLiquidGlassOuterMaterial,
} from "../materials/LiquidGlassMaterial";
import { createPearlOuterMaterial } from "../materials/PearlMaterial";

interface CoreModelProps {
  palette: PersonalityPalette;
  tunables: GraphicsTunables;
  preset: QualityPreset;
  animate: boolean;
}

export function CoreModel({ palette, tunables, preset, animate }: CoreModelProps) {
  const gltf = useGLTF(`/models/JarvisCore_${preset.lod}.glb`);
  const groupRef = useRef<THREE.Group | null>(null);

  const { outerGeom, innerGeom, flowGeom } = useMemo(() => {
    let outer: THREE.BufferGeometry | null = null;
    let inner: THREE.BufferGeometry | null = null;
    let flow: THREE.BufferGeometry | null = null;

    gltf.scene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        if (mesh.name.includes("01_OuterShell")) outer = mesh.geometry;
        else if (mesh.name.includes("02_InnerCore")) inner = mesh.geometry;
        else if (mesh.name.includes("03_EnergyFlow")) flow = mesh.geometry;
      }
    });

    return {
      outerGeom: outer || new THREE.SphereGeometry(1, 64, 64),
      innerGeom: inner || new THREE.SphereGeometry(0.5, 48, 48),
      flowGeom: flow || new THREE.TorusGeometry(0.65, 0.05, 16, 64),
    };
  }, [gltf]);

  const outerMaterial = useMemo(() => {
    if (tunables.shaderImpl === "custom_glsl") {
      return createEnergyShaderMaterial(palette, tunables);
    }
    if (tunables.materialVariation === "pearlescent") {
      return createPearlOuterMaterial(palette, tunables);
    }
    return createLiquidGlassOuterMaterial(palette, tunables);
  }, [
    palette,
    tunables.shaderImpl,
    tunables.materialVariation,
    tunables.transmission,
    tunables.ior,
    tunables.thickness,
    tunables.roughness,
    tunables.reflectivity,
    tunables.iridescence,
    tunables.fresnelPower,
    tunables.noiseScale,
    tunables.envIntensity,
  ]);

  const innerMaterial = useMemo(() => {
    if (tunables.materialVariation === "liquid_energy" || tunables.shaderImpl === "custom_glsl") {
      return createEnergyShaderMaterial(palette, {
        ...tunables,
        transmission: 0.96,
      });
    }
    return createLiquidGlassInnerMaterial(palette);
  }, [
    palette,
    tunables.materialVariation,
    tunables.shaderImpl,
    tunables.noiseScale,
    tunables.fresnelPower,
    tunables.envIntensity,
  ]);

  const flowMaterial = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(palette.highlight),
        emissive: new THREE.Color(palette.highlight),
        emissiveIntensity: tunables.materialVariation === "liquid_energy" ? 1.85 : 1.15,
        roughness: 0.15,
        metalness: 0.1,
      }),
    [palette, tunables.materialVariation]
  );

  // Dispose replaced GPU materials cleanly to prevent leaks
  useEffect(() => {
    return () => {
      outerMaterial.dispose();
    };
  }, [outerMaterial]);

  useEffect(() => {
    return () => {
      innerMaterial.dispose();
    };
  }, [innerMaterial]);

  useEffect(() => {
    return () => {
      flowMaterial.dispose();
    };
  }, [flowMaterial]);

  useFrame((state, delta) => {
    if (!animate) return;
    if ((outerMaterial as THREE.ShaderMaterial).isShaderMaterial) {
      (outerMaterial as THREE.ShaderMaterial).uniforms.uTime.value = state.clock.elapsedTime;
    }
    if ((innerMaterial as THREE.ShaderMaterial).isShaderMaterial) {
      (innerMaterial as THREE.ShaderMaterial).uniforms.uTime.value = state.clock.elapsedTime;
    }
    if (groupRef.current) {
      groupRef.current.rotation.y += delta * 0.16;
      groupRef.current.rotation.x = Math.sin(state.clock.elapsedTime * 0.3) * 0.08;
    }
  });

  return (
    <group ref={groupRef}>
      <mesh name="02_InnerCore" geometry={innerGeom} material={innerMaterial} />
      <mesh name="03_EnergyFlow" geometry={flowGeom} material={flowMaterial} />
      {tunables.shaderImpl === "transmission" ? (
        <mesh name="01_OuterShell" geometry={outerGeom}>
          <MeshTransmissionMaterial
            color={palette.white}
            transmission={tunables.transmission}
            ior={tunables.ior}
            thickness={tunables.thickness}
            roughness={tunables.roughness}
            iridescence={tunables.materialVariation === "pearlescent" ? tunables.iridescence : 0}
            attenuationColor={palette.primary}
            attenuationDistance={1.4}
            samples={preset.transmissionSamples}
            resolution={preset.transmissionResolution}
            background={new THREE.Color("#000000")}
          />
        </mesh>
      ) : (
        <mesh name="01_OuterShell" geometry={outerGeom} material={outerMaterial} />
      )}
    </group>
  );
}

useGLTF.preload("/models/JarvisCore_medium.glb");
