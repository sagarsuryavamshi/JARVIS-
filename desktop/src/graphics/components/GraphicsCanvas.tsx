import { Component, Suspense, useState, type ReactNode } from "react";
import { Canvas } from "@react-three/fiber";
import * as THREE from "three";
import {
  PERSONALITY_PALETTES,
  QUALITY_PRESETS,
  type GraphicsTunables,
} from "../config/graphicsPresets";
import { useGraphicsPerformance } from "../hooks/useGraphicsPerformance";
import type { FrameStats } from "../performance/PerformanceTracker";
import { GraphicsScene } from "./GraphicsScene";

interface ErrorBoundaryProps {
  fallback: ReactNode;
  children: ReactNode;
}

class GraphicsErrorBoundary extends Component<ErrorBoundaryProps, { hasError: boolean }> {
  state = { hasError: false };

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback;
    }
    return this.props.children;
  }
}

interface GraphicsCanvasProps {
  personalityId: string;
  tunables: GraphicsTunables;
  fallback: ReactNode;
  onStats?: (stats: FrameStats) => void;
}

export function GraphicsCanvas({
  personalityId,
  tunables,
  fallback,
  onStats,
}: GraphicsCanvasProps) {
  const [contextLost, setContextLost] = useState(false);
  const { isVisible, prefersReducedMotion } = useGraphicsPerformance();

  const palette =
    personalityId.toLowerCase() === "friday"
      ? PERSONALITY_PALETTES.friday
      : PERSONALITY_PALETTES.jarvis;
  const preset = QUALITY_PRESETS[tunables.qualityPreset];
  const shouldAnimate =
    isVisible && !prefersReducedMotion && preset.animate && !tunables.stationaryMode;

  if (contextLost) {
    return <>{fallback}</>;
  }

  return (
    <GraphicsErrorBoundary fallback={fallback}>
      <div className="w-64 h-64 sm:w-72 sm:h-72 relative">
        <Canvas
          dpr={preset.dpr}
          frameloop={!isVisible ? "never" : shouldAnimate ? "always" : "demand"}
          camera={{ position: [0, 0.08, 4.0], fov: 36, near: 0.1, far: 40 }}
          gl={{
            antialias: preset.antialias,
            powerPreference:
              tunables.qualityPreset === "low_power" ? "low-power" : "high-performance",
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.0,
            outputColorSpace: THREE.SRGBColorSpace,
            alpha: false,
          }}
          onCreated={({ gl }) => {
            const canvas = gl.domElement;
            canvas.addEventListener("webglcontextlost", (e) => {
              e.preventDefault();
              setContextLost(true);
            });
            canvas.addEventListener("webglcontextrestored", () => {
              setContextLost(false);
            });
          }}
        >
          <Suspense fallback={null}>
            <GraphicsScene
              palette={palette}
              tunables={tunables}
              preset={preset}
              animate={shouldAnimate}
              onStats={onStats}
            />
          </Suspense>
        </Canvas>
      </div>
    </GraphicsErrorBoundary>
  );
}
