import { useEffect, useState } from "react";
import {
  detectGraphicsCapabilities,
  type FrameStats,
  type GraphicsCapabilities,
} from "../performance/PerformanceTracker";

export function useGraphicsPerformance() {
  const [isVisible, setIsVisible] = useState<boolean>(
    typeof document !== "undefined" ? document.visibilityState === "visible" : true
  );
  const [prefersReducedMotion, setPrefersReducedMotion] = useState<boolean>(false);
  const [capabilities, setCapabilities] = useState<GraphicsCapabilities>({
    webgl2: true,
    webgpuAvailable: false,
    rendererName: "Detecting…",
  });
  const [stats, setStats] = useState<FrameStats>({ fps: 0, frameTimeMs: 0 });

  useEffect(() => {
    const onVis = () => setIsVisible(document.visibilityState === "visible");
    document.addEventListener("visibilitychange", onVis);

    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setPrefersReducedMotion(mq.matches);
    const onMq = (e: MediaQueryListEvent) => setPrefersReducedMotion(e.matches);
    mq.addEventListener("change", onMq);

    void detectGraphicsCapabilities().then(setCapabilities);

    return () => {
      document.removeEventListener("visibilitychange", onVis);
      mq.removeEventListener("change", onMq);
    };
  }, []);

  return {
    isVisible,
    prefersReducedMotion,
    capabilities,
    stats,
    setStats,
  };
}
