import { useRef } from "react";
import { useFrame } from "@react-three/fiber";
import type {
  GraphicsTunables,
  PersonalityPalette,
  QualityPreset,
} from "../config/graphicsPresets";
import { StudioEnvironment } from "../environment/StudioEnvironment";
import { CoreModel } from "../geometry/CoreModel";
import type { FrameStats } from "../performance/PerformanceTracker";
import { SubtlePostProcessing } from "../postprocessing/SubtlePostProcessing";
import { CameraRig } from "./CameraRig";
import { StudioLighting } from "./StudioLighting";

interface GraphicsSceneProps {
  palette: PersonalityPalette;
  tunables: GraphicsTunables;
  preset: QualityPreset;
  animate: boolean;
  onStats?: (stats: FrameStats) => void;
}

export function GraphicsScene({
  palette,
  tunables,
  preset,
  animate,
  onStats,
}: GraphicsSceneProps) {
  const accumTimeRef = useRef(0);
  const frameCountRef = useRef(0);

  useFrame((_, delta) => {
    if (!onStats) return;
    accumTimeRef.current += delta;
    frameCountRef.current += 1;
    if (accumTimeRef.current >= 0.75) {
      const fps = Math.round(frameCountRef.current / accumTimeRef.current);
      const frameTimeMs = Number(((accumTimeRef.current / frameCountRef.current) * 1000).toFixed(1));
      onStats({ fps, frameTimeMs });
      accumTimeRef.current = 0;
      frameCountRef.current = 0;
    }
  });

  return (
    <>
      <color attach="background" args={["#000000"]} />
      <StudioEnvironment
        mode={tunables.lightingMode}
        envIntensity={tunables.envIntensity * preset.envIntensityMultiplier}
      />
      <StudioLighting accentHex={palette.primary} />
      <CameraRig animate={animate} />
      <CoreModel palette={palette} tunables={tunables} preset={preset} animate={animate} />
      <SubtlePostProcessing
        enabled={preset.enablePostProcessing && tunables.subtleBloom}
      />
    </>
  );
}
