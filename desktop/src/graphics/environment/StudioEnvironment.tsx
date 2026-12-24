import { Environment, Lightformer } from "@react-three/drei";
import type { LightingEnvironmentMode } from "../config/graphicsPresets";

interface StudioEnvironmentProps {
  mode: LightingEnvironmentMode;
  envIntensity: number;
}

export function StudioEnvironment({ mode, envIntensity }: StudioEnvironmentProps) {
  if (mode === "studio_hdri") {
    return (
      <Environment
        files="/hdri/studio_dark.hdr"
        background={false}
        environmentIntensity={envIntensity}
      />
    );
  }

  // Procedural studio reflection cards fallback (background stays pure #000000)
  return (
    <Environment resolution={256} background={false} environmentIntensity={envIntensity}>
      <group rotation={[-Math.PI / 4, 0, 0]}>
        <Lightformer
          form="rect"
          intensity={3.5}
          color="#F8FAFC"
          scale={[4.5, 3.0, 1]}
          position={[-3, 3, 2.5]}
          target={[0, 0, 0]}
        />
        <Lightformer
          form="rect"
          intensity={1.4}
          color="#CBD5E1"
          scale={[4.5, 3.0, 1]}
          position={[3.5, 0.5, 2.0]}
          target={[0, 0, 0]}
        />
        <Lightformer
          form="rect"
          intensity={4.2}
          color="#E2E8F0"
          scale={[1.4, 4.0, 1]}
          position={[1.8, 2.4, -3.5]}
          target={[0, 0, 0]}
        />
      </group>
    </Environment>
  );
}
