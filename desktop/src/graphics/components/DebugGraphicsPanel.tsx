import type {
  GraphicsTunables,
  LightingEnvironmentMode,
  MaterialVariation,
  QualityPresetName,
  ShaderImplementation,
} from "../config/graphicsPresets";
import type { FrameStats, GraphicsCapabilities } from "../performance/PerformanceTracker";

interface DebugGraphicsPanelProps {
  tunables: GraphicsTunables;
  onChange: (next: GraphicsTunables) => void;
  personalityId: string;
  onSwitchPersonality: (id: "jarvis" | "friday") => void;
  stats: FrameStats;
  capabilities: GraphicsCapabilities;
  onClose: () => void;
}

export function DebugGraphicsPanel({
  tunables,
  onChange,
  personalityId,
  onSwitchPersonality,
  stats,
  capabilities,
  onClose,
}: DebugGraphicsPanelProps) {
  const set = <K extends keyof GraphicsTunables>(key: K, val: GraphicsTunables[K]) => {
    onChange({ ...tunables, [key]: val });
  };

  return (
    <aside className="fixed top-20 right-5 z-40 w-80 max-h-[75vh] overflow-y-auto thin-scrollbar rounded-2xl bg-neutral-950/95 border border-neutral-800 p-4 text-xs shadow-2xl space-y-3">
      <div className="flex items-center justify-between">
        <span className="uppercase tracking-widest text-[11px] text-neutral-400 font-semibold">
          Phase 9.15 Material Lab
        </span>
        <button
          type="button"
          onClick={onClose}
          className="text-neutral-500 hover:text-white cursor-pointer"
        >
          Close
        </button>
      </div>

      {/* Telemetry */}
      <div className="rounded-xl bg-neutral-900/80 px-3 py-2 text-[11px] text-neutral-400 space-y-0.5">
        <div className="flex justify-between">
          <span>FPS / Frame</span>
          <span className="text-neutral-200">
            {stats.fps} fps • {stats.frameTimeMs} ms
          </span>
        </div>
        <div className="flex justify-between">
          <span>Backend / WebGPU</span>
          <span className="text-neutral-200">
            {capabilities.webgl2 ? "WebGL2" : "N/A"} •{" "}
            {capabilities.webgpuAvailable ? "WebGPU Ready" : "No WebGPU"}
          </span>
        </div>
      </div>

      {/* Palette */}
      <div className="space-y-1">
        <label className="text-neutral-400 block">Palette</label>
        <div className="grid grid-cols-2 gap-1.5">
          {(["jarvis", "friday"] as const).map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => onSwitchPersonality(p)}
              className={`py-1.5 rounded-lg uppercase cursor-pointer ${
                personalityId === p
                  ? "bg-white text-black font-medium"
                  : "bg-neutral-900 text-neutral-400 hover:text-white"
              }`}
            >
              {p}
            </button>
          ))}
        </div>
      </div>

      {/* Material Variation */}
      <div className="space-y-1">
        <label className="text-neutral-400 block">Material Study</label>
        <select
          value={tunables.materialVariation}
          onChange={(e) => set("materialVariation", e.target.value as MaterialVariation)}
          className="w-full rounded-lg bg-neutral-900 border border-neutral-800 px-2.5 py-1.5 text-neutral-200"
        >
          <option value="liquid_glass">A — Liquid Glass</option>
          <option value="pearlescent">B — Pearlescent Liquid</option>
          <option value="liquid_energy">C — Liquid Energy</option>
        </select>
      </div>

      {/* Shader Implementation */}
      <div className="space-y-1">
        <label className="text-neutral-400 block">Shader Backend</label>
        <select
          value={tunables.shaderImpl}
          onChange={(e) => set("shaderImpl", e.target.value as ShaderImplementation)}
          className="w-full rounded-lg bg-neutral-900 border border-neutral-800 px-2.5 py-1.5 text-neutral-200"
        >
          <option value="physical">Three.js MeshPhysicalMaterial</option>
          <option value="transmission">Drei MeshTransmissionMaterial</option>
          <option value="custom_glsl">Custom GLSL ShaderMaterial</option>
        </select>
      </div>

      {/* Quality & Lighting */}
      <div className="grid grid-cols-2 gap-2">
        <div>
          <label className="text-neutral-400 block mb-1">Preset</label>
          <select
            value={tunables.qualityPreset}
            onChange={(e) => set("qualityPreset", e.target.value as QualityPresetName)}
            className="w-full rounded-lg bg-neutral-900 border border-neutral-800 px-2 py-1.5 text-neutral-200"
          >
            <option value="high">High (60fps)</option>
            <option value="balanced">Balanced</option>
            <option value="low_power">Low Power</option>
          </select>
        </div>
        <div>
          <label className="text-neutral-400 block mb-1">Lighting</label>
          <select
            value={tunables.lightingMode}
            onChange={(e) => set("lightingMode", e.target.value as LightingEnvironmentMode)}
            className="w-full rounded-lg bg-neutral-900 border border-neutral-800 px-2 py-1.5 text-neutral-200"
          >
            <option value="studio_hdri">Studio HDRI</option>
            <option value="studio_lights">Lightformers</option>
          </select>
        </div>
      </div>

      {/* Real-time Physical Sliders */}
      {(
        [
          ["transmission", "Transmission", 0, 1, 0.02],
          ["ior", "IOR", 1.1, 2.2, 0.02],
          ["thickness", "Thickness", 0, 2.5, 0.05],
          ["roughness", "Roughness", 0.01, 0.6, 0.01],
          ["reflectivity", "Reflectivity", 0, 1, 0.02],
          ["iridescence", "Iridescence", 0, 1, 0.02],
          ["fresnelPower", "Fresnel Power", 0.5, 5.0, 0.1],
          ["noiseScale", "Noise Scale", 0.5, 6.0, 0.1],
          ["envIntensity", "Env Reflection", 0.2, 2.5, 0.05],
        ] as const
      ).map(([key, label, min, max, step]) => (
        <div key={key} className="space-y-0.5">
          <div className="flex justify-between text-neutral-400">
            <span>{label}</span>
            <span className="text-neutral-200">{tunables[key]}</span>
          </div>
          <input
            type="range"
            min={min}
            max={max}
            step={step}
            value={tunables[key]}
            onChange={(e) => set(key, Number(e.target.value))}
            className="w-full accent-blue-500 cursor-pointer"
          />
        </div>
      ))}

      <div className="flex items-center justify-between pt-1">
        <label className="flex items-center gap-2 text-neutral-300 cursor-pointer">
          <input
            type="checkbox"
            checked={tunables.subtleBloom}
            onChange={(e) => set("subtleBloom", e.target.checked)}
          />
          Subtle Bloom
        </label>
        <label className="flex items-center gap-2 text-neutral-300 cursor-pointer">
          <input
            type="checkbox"
            checked={tunables.stationaryMode}
            onChange={(e) => set("stationaryMode", e.target.checked)}
          />
          Stationary
        </label>
      </div>
    </aside>
  );
}
