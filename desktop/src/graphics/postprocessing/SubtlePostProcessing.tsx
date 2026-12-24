import { Bloom, EffectComposer } from "@react-three/postprocessing";

interface SubtlePostProcessingProps {
  enabled: boolean;
}

export function SubtlePostProcessing({ enabled }: SubtlePostProcessingProps) {
  if (!enabled) return null;
  return (
    <EffectComposer multisampling={0}>
      <Bloom
        luminanceThreshold={0.88}
        luminanceSmoothing={0.25}
        intensity={0.26}
        mipmapBlur
      />
    </EffectComposer>
  );
}
