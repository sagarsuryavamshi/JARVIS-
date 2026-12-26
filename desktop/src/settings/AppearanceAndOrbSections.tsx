import { useState } from "react";
import { Check, Pencil, Plus, Sparkles, Trash2 } from "lucide-react";
import { ORB_COLOR_PRESETS, deriveHarmonyFromPrimary } from "../theme/orbPresets";
import type {
  FullAppSettings,
  OperationalState,
  OrbAnimationSettings,
  OrbColorSettings,
  StarlightThemeSettings,
} from "../types/assistant";
import {
  HexRgbColorInput,
  SectionHeader,
  SettingCard,
  SettingRow,
  SliderControl,
  ToggleSwitch,
} from "./SettingsControls";

const THEME_OPTIONS: Array<{
  id: FullAppSettings["appearance"]["theme"];
  name: string;
  desc: string;
  swatchBg: string;
  swatchSurface: string;
}> = [
  {
    id: "midnight_black",
    name: "Midnight Black",
    desc: "Deep space black, luminous starlight & charcoal glass (Default)",
    swatchBg: "#03050a",
    swatchSurface: "#141926",
  },
  {
    id: "warm_ivory",
    name: "Warm Ivory",
    desc: "Refined cream-white surface crafted to complement the official logo",
    swatchBg: "#F7F5EF",
    swatchSurface: "#FFFDF8",
  },
  {
    id: "soft_grey",
    name: "Soft Grey",
    desc: "Balanced neutral daylight workspace with crisp slate borders",
    swatchBg: "#EDEFF2",
    swatchSurface: "#F8F9FB",
  },
  {
    id: "winter_charcoal",
    name: "Winter Charcoal",
    desc: "Neutral dark charcoal workspace with falling snow & interactive composer snowdrift",
    swatchBg: "#191919",
    swatchSurface: "#303030",
  },
  {
    id: "system",
    name: "System Default",
    desc: "Follows macOS Dark (Midnight Black) and Light (Warm Ivory) live",
    swatchBg: "linear-gradient(135deg, #03050a 50%, #F7F5EF 50%)",
    swatchSurface: "#737373",
  },
];

const STAR_PRESETS: Record<
  Exclude<StarlightThemeSettings["preset"], "custom">,
  Partial<StarlightThemeSettings>
> = {
  off: { enabled: false, star_density: 0, particle_density: 0, ambient_glow: 0 },
  minimal: {
    enabled: true,
    star_density: 0.45,
    star_brightness: 0.6,
    star_size: 0.85,
    twinkle_intensity: 0.5,
    movement_speed: 0.6,
    particle_density: 0.5,
    ambient_glow: 0.65,
  },
  balanced: {
    enabled: true,
    star_density: 1.0,
    star_brightness: 1.0,
    star_size: 1.0,
    twinkle_intensity: 1.0,
    movement_speed: 1.0,
    particle_density: 1.0,
    ambient_glow: 1.0,
  },
  cinematic: {
    enabled: true,
    star_density: 1.65,
    star_brightness: 1.35,
    star_size: 1.2,
    twinkle_intensity: 1.4,
    movement_speed: 1.3,
    particle_density: 1.45,
    ambient_glow: 1.3,
  },
};

const ANIM_PRESETS: Record<
  Exclude<OrbAnimationSettings["preset"], "custom">,
  Partial<OrbAnimationSettings>
> = {
  minimal: {
    idle_breathing: 0.45,
    deformation_strength: 0.55,
    energy_speed: 0.65,
    floating_movement: 0.45,
    audio_sensitivity: 0.7,
    speaking_intensity: 0.7,
    listening_intensity: 0.7,
    executing_intensity: 0.7,
    particle_quantity: 0.6,
    transition_speed: 0.9,
  },
  balanced: {
    idle_breathing: 1.0,
    deformation_strength: 1.0,
    energy_speed: 1.0,
    floating_movement: 1.0,
    audio_sensitivity: 1.0,
    speaking_intensity: 1.0,
    listening_intensity: 1.0,
    executing_intensity: 1.0,
    particle_quantity: 1.0,
    transition_speed: 1.0,
  },
  dynamic: {
    idle_breathing: 1.45,
    deformation_strength: 1.45,
    energy_speed: 1.45,
    floating_movement: 1.4,
    audio_sensitivity: 1.5,
    speaking_intensity: 1.45,
    listening_intensity: 1.45,
    executing_intensity: 1.45,
    particle_quantity: 1.5,
    transition_speed: 1.25,
  },
};

const PREVIEW_STATES: Array<{ id: OperationalState; label: string }> = [
  { id: "ready", label: "Idle" },
  { id: "listening", label: "Listening" },
  { id: "thinking", label: "Thinking" },
  { id: "speaking", label: "Speaking" },
  { id: "executing", label: "Executing" },
];

export function LivePreviewBar({
  previewState,
  onSelectPreviewState,
  hasPendingChanges,
  onApply,
  onCancel,
}: {
  previewState: OperationalState | null;
  onSelectPreviewState: (s: OperationalState | null) => void;
  hasPendingChanges: boolean;
  onApply: () => void;
  onCancel: () => void;
}) {
  return (
    <div className="rounded-2xl bg-neutral-900/55 border border-white/12 p-3 flex flex-wrap items-center justify-between gap-3">
      <div className="space-y-1">
        <div className="text-[11px] font-medium text-neutral-200 flex items-center gap-1.5">
          <Sparkles size={12} className="text-sky-400" />
          Live Visual Preview (isolated from mic, TTS &amp; tools)
        </div>
        <div className="flex flex-wrap items-center gap-1">
          {PREVIEW_STATES.map((st) => {
            const active = (previewState || "ready") === st.id;
            return (
              <button
                key={st.id}
                type="button"
                onClick={() => onSelectPreviewState(st.id === "ready" ? null : st.id)}
                className={`px-2.5 py-1 rounded-lg text-[11px] border transition-colors cursor-pointer ${
                  active
                    ? "bg-sky-500/20 border-sky-400/45 text-sky-200"
                    : "bg-black/30 border-white/10 text-neutral-400 hover:text-white"
                }`}
              >
                {st.label}
              </button>
            );
          })}
        </div>
      </div>

      {hasPendingChanges && (
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onCancel}
            className="px-3 py-1.5 rounded-xl text-xs bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-neutral-300 cursor-pointer"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onApply}
            className="px-3.5 py-1.5 rounded-xl text-xs font-medium bg-sky-500 hover:bg-sky-400 text-white cursor-pointer"
          >
            Apply Changes
          </button>
        </div>
      )}
    </div>
  );
}

export function AppearanceSection({
  draft,
  resolvedIsLight,
  previewState,
  onSelectPreviewState,
  hasPendingChanges,
  onStageChange,
  onApply,
  onCancel,
  onResetCategory,
}: {
  draft: FullAppSettings;
  resolvedIsLight: boolean;
  previewState: OperationalState | null;
  onSelectPreviewState: (s: OperationalState | null) => void;
  hasPendingChanges: boolean;
  onStageChange: (updater: (prev: FullAppSettings) => FullAppSettings) => void;
  onApply: () => void;
  onCancel: () => void;
  onResetCategory: () => void;
}) {
  const starKey = resolvedIsLight ? "light_starlight" : "dark_starlight";
  const starCfg = draft.appearance[starKey];

  const updateStar = (patch: Partial<StarlightThemeSettings>) => {
    onStageChange((prev) => ({
      ...prev,
      appearance: {
        ...prev.appearance,
        [starKey]: {
          ...prev.appearance[starKey],
          ...patch,
        },
      },
    }));
  };

  return (
    <div className="space-y-5">
      <SectionHeader
        title="Appearance & Themes"
        description="Customize application theme, motion accessibility, and independent dark/light starlight effects."
        onResetCategory={onResetCategory}
      />

      <LivePreviewBar
        previewState={previewState}
        onSelectPreviewState={onSelectPreviewState}
        hasPendingChanges={hasPendingChanges}
        onApply={onApply}
        onCancel={onCancel}
      />

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
        {THEME_OPTIONS.map((t) => {
          const active = draft.appearance.theme === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() =>
                onStageChange((prev) => ({
                  ...prev,
                  appearance: { ...prev.appearance, theme: t.id },
                }))
              }
              className={`text-left rounded-2xl border p-3 transition-all cursor-pointer flex items-start gap-3 ${
                active
                  ? "border-sky-400/60 bg-sky-500/10"
                  : "border-neutral-800 bg-neutral-900/55 hover:border-neutral-700"
              }`}
            >
              <div
                className="h-9 w-9 rounded-xl border border-white/15 shrink-0 flex items-end justify-end p-1"
                style={{ background: t.swatchBg }}
              >
                <span
                  className="h-3 w-3 rounded-full border border-black/15"
                  style={{ background: t.swatchSurface }}
                />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-white">{t.name}</span>
                  {active && <Check size={13} className="text-sky-400" />}
                </div>
                <p className="text-[11px] text-neutral-400 mt-0.5 leading-snug">{t.desc}</p>
              </div>
            </button>
          );
        })}
      </div>

      <SettingCard>
        <SettingRow label="Motion Preference" description="Controls non-essential animation across UI and shaders.">
          <select
            value={draft.appearance.reduced_motion}
            onChange={(e) =>
              onStageChange((prev) => ({
                ...prev,
                appearance: {
                  ...prev.appearance,
                  reduced_motion: e.target.value as FullAppSettings["appearance"]["reduced_motion"],
                },
              }))
            }
            className="rounded-xl bg-black/40 border border-white/10 px-2.5 py-1.5 text-xs text-white"
          >
            <option value="auto">Follow macOS</option>
            <option value="full">Full Animations</option>
            <option value="reduced">Reduced Motion</option>
          </select>
        </SettingRow>
      </SettingCard>

      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-neutral-200">
            Starlight &amp; Particles ({resolvedIsLight ? "Light Theme Profile" : "Dark Theme Profile"})
          </span>
          <div className="flex items-center gap-1">
            {(["off", "minimal", "balanced", "cinematic"] as const).map((presetId) => (
              <button
                key={presetId}
                type="button"
                onClick={() => updateStar({ preset: presetId, ...STAR_PRESETS[presetId] })}
                className={`px-2.5 py-1 rounded-lg text-[11px] capitalize border cursor-pointer ${
                  starCfg.preset === presetId
                    ? "bg-sky-500/20 border-sky-400/45 text-sky-200"
                    : "bg-neutral-900/60 border-neutral-800 text-neutral-400 hover:text-white"
                }`}
              >
                {presetId}
              </button>
            ))}
          </div>
        </div>

        <SettingCard>
          <SettingRow label="Enable Background Effects" description="Toggle animated stars and ambient particles.">
            <ToggleSwitch
              checked={starCfg.enabled && starCfg.preset !== "off"}
              onChange={(v) => updateStar({ enabled: v, preset: v ? "custom" : "off" })}
            />
          </SettingRow>
          <SettingRow label="Star Density">
            <SliderControl
              value={starCfg.star_density}
              min={0}
              max={2}
              onChange={(v) => updateStar({ star_density: v, preset: "custom" })}
              format={(v) => `${Math.round(v * 100)}%`}
            />
          </SettingRow>
          <SettingRow label="Star Brightness">
            <SliderControl
              value={starCfg.star_brightness}
              min={0.1}
              max={2}
              onChange={(v) => updateStar({ star_brightness: v, preset: "custom" })}
              format={(v) => `${Math.round(v * 100)}%`}
            />
          </SettingRow>
          <SettingRow label="Star Size">
            <SliderControl
              value={starCfg.star_size}
              min={0.4}
              max={2.2}
              onChange={(v) => updateStar({ star_size: v, preset: "custom" })}
              format={(v) => `${v.toFixed(1)}x`}
            />
          </SettingRow>
          <SettingRow label="Twinkle Intensity">
            <SliderControl
              value={starCfg.twinkle_intensity}
              min={0}
              max={2}
              onChange={(v) => updateStar({ twinkle_intensity: v, preset: "custom" })}
              format={(v) => `${Math.round(v * 100)}%`}
            />
          </SettingRow>
          <SettingRow label="Drift Speed">
            <SliderControl
              value={starCfg.movement_speed}
              min={0}
              max={2.5}
              onChange={(v) => updateStar({ movement_speed: v, preset: "custom" })}
              format={(v) => `${v.toFixed(1)}x`}
            />
          </SettingRow>
          <SettingRow label="Particle Density">
            <SliderControl
              value={starCfg.particle_density}
              min={0}
              max={2}
              onChange={(v) => updateStar({ particle_density: v, preset: "custom" })}
              format={(v) => `${Math.round(v * 100)}%`}
            />
          </SettingRow>
          <SettingRow label="Ambient Illumination">
            <SliderControl
              value={starCfg.ambient_glow}
              min={0}
              max={2}
              onChange={(v) => updateStar({ ambient_glow: v, preset: "custom" })}
              format={(v) => `${Math.round(v * 100)}%`}
            />
          </SettingRow>
          <SettingRow label="Cursor Parallax Interaction">
            <ToggleSwitch
              checked={starCfg.cursor_interaction}
              onChange={(v) => updateStar({ cursor_interaction: v, preset: "custom" })}
            />
          </SettingRow>
          <SettingRow label="Parallax Intensity">
            <SliderControl
              value={starCfg.parallax_intensity}
              min={0}
              max={2.5}
              onChange={(v) => updateStar({ parallax_intensity: v, preset: "custom" })}
              format={(v) => `${v.toFixed(1)}x`}
            />
          </SettingRow>
        </SettingCard>
      </div>
    </div>
  );
}

export function OrbCustomizationSection({
  draft,
  previewState,
  onSelectPreviewState,
  hasPendingChanges,
  onStageChange,
  onApply,
  onCancel,
  onResetCategory,
}: {
  draft: FullAppSettings;
  previewState: OperationalState | null;
  onSelectPreviewState: (s: OperationalState | null) => void;
  hasPendingChanges: boolean;
  onStageChange: (updater: (prev: FullAppSettings) => FullAppSettings) => void;
  onApply: () => void;
  onCancel: () => void;
  onResetCategory: () => void;
}) {
  const [targetPersona, setTargetPersona] = useState<"jarvis" | "friday">("jarvis");
  const [newPresetName, setNewPresetName] = useState("");
  const [renamingPresetId, setRenamingPresetId] = useState<string | null>(null);
  const [renamePresetDraft, setRenamePresetDraft] = useState("");
  const activeCol = draft.orb[targetPersona];
  const anim = draft.orb.animation;

  const updateColors = (patch: Partial<OrbColorSettings>) => {
    onStageChange((prev) => ({
      ...prev,
      orb: {
        ...prev.orb,
        [targetPersona]: {
          ...prev.orb[targetPersona],
          ...patch,
        },
      },
    }));
  };

  const updateAnim = (patch: Partial<OrbAnimationSettings>) => {
    onStageChange((prev) => ({
      ...prev,
      orb: {
        ...prev.orb,
        animation: {
          ...prev.orb.animation,
          ...patch,
        },
      },
    }));
  };

  const handleSaveCustomPreset = () => {
    const cleanName = newPresetName.trim();
    if (!cleanName) return;
    const id = `custom_${Date.now()}`;
    onStageChange((prev) => ({
      ...prev,
      orb: {
        ...prev.orb,
        custom_presets: [
          ...prev.orb.custom_presets,
          { id, name: cleanName, colors: { ...activeCol, preset: id } },
        ],
      },
    }));
    setNewPresetName("");
  };

  return (
    <div className="space-y-5">
      <SectionHeader
        title="Orb Colours & Animation"
        description="Customize J.A.R.V.I.S. and FRIDAY orb palettes independently without affecting the official app logo."
        onResetCategory={onResetCategory}
      />

      <LivePreviewBar
        previewState={previewState}
        onSelectPreviewState={onSelectPreviewState}
        hasPendingChanges={hasPendingChanges}
        onApply={onApply}
        onCancel={onCancel}
      />

      {/* Independent personality selector */}
      <div className="flex items-center gap-2">
        {(["jarvis", "friday"] as const).map((pid) => (
          <button
            key={pid}
            type="button"
            onClick={() => setTargetPersona(pid)}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-medium border transition-colors cursor-pointer ${
              targetPersona === pid
                ? pid === "friday"
                  ? "bg-pink-500/15 border-pink-400/45 text-pink-200"
                  : "bg-sky-500/15 border-sky-400/45 text-sky-200"
                : "bg-neutral-900/60 border-neutral-800 text-neutral-400 hover:text-white"
            }`}
          >
            {pid === "jarvis" ? "J.A.R.V.I.S. Entity" : "FRIDAY Entity"}
          </button>
        ))}
      </div>

      {/* 14 Colour Presets */}
      <div className="space-y-2">
        <div className="text-xs font-medium text-neutral-300">Colour Presets</div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {ORB_COLOR_PRESETS.map((p) => {
            const selected = activeCol.preset === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => updateColors({ ...p.colors })}
                className={`flex items-center gap-2 rounded-xl border px-2.5 py-2 text-left text-[11px] transition-colors cursor-pointer ${
                  selected
                    ? "bg-white/10 border-sky-400/55 text-white"
                    : "bg-neutral-900/55 border-neutral-800 text-neutral-300 hover:border-neutral-700"
                }`}
              >
                <span
                  className="h-4 w-4 rounded-full shrink-0 border border-white/20"
                  style={{
                    background: `radial-gradient(circle at 30% 30%, ${p.colors.highlight}, ${p.colors.secondary}, ${p.colors.primary})`,
                  }}
                />
                <span className="truncate">{p.name}</span>
              </button>
            );
          })}
          <button
            type="button"
            onClick={() => updateColors({ preset: "custom" })}
            className={`flex items-center gap-2 rounded-xl border px-2.5 py-2 text-left text-[11px] transition-colors cursor-pointer ${
              activeCol.preset === "custom"
                ? "bg-white/10 border-sky-400/55 text-white"
                : "bg-neutral-900/55 border-neutral-800 text-neutral-300 hover:border-neutral-700"
            }`}
          >
            <span className="h-4 w-4 rounded-full shrink-0 border border-white/25 bg-gradient-to-tr from-sky-400 via-purple-400 to-amber-300" />
            <span>Custom</span>
          </button>
        </div>

        {/* User Custom Presets */}
        {draft.orb.custom_presets.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-1">
            {draft.orb.custom_presets.map((cp) => (
              <div
                key={cp.id}
                className="flex items-center gap-1 rounded-lg bg-neutral-900 border border-neutral-800 pl-2.5 pr-1 py-1 text-[11px]"
              >
                {renamingPresetId === cp.id ? (
                  <input
                    type="text"
                    value={renamePresetDraft}
                    onChange={(e) => setRenamePresetDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && renamePresetDraft.trim()) {
                        const nextName = renamePresetDraft.trim();
                        onStageChange((prev) => ({
                          ...prev,
                          orb: {
                            ...prev.orb,
                            custom_presets: prev.orb.custom_presets.map((x) =>
                              x.id === cp.id ? { ...x, name: nextName } : x
                            ),
                          },
                        }));
                        setRenamingPresetId(null);
                      } else if (e.key === "Escape") {
                        setRenamingPresetId(null);
                      }
                    }}
                    onBlur={() => setRenamingPresetId(null)}
                    autoFocus
                    className="w-24 bg-black/50 rounded px-1 text-white focus:outline-none"
                  />
                ) : (
                  <button
                    type="button"
                    onClick={() => updateColors({ ...cp.colors })}
                    className="text-neutral-200 hover:text-white cursor-pointer"
                  >
                    {cp.name}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setRenamingPresetId(cp.id);
                    setRenamePresetDraft(cp.name);
                  }}
                  className="p-0.5 text-neutral-500 hover:text-white cursor-pointer"
                  title="Rename custom preset"
                >
                  <Pencil size={10} />
                </button>
                <button
                  type="button"
                  onClick={() =>
                    onStageChange((prev) => ({
                      ...prev,
                      orb: {
                        ...prev.orb,
                        custom_presets: prev.orb.custom_presets.filter((x) => x.id !== cp.id),
                      },
                    }))
                  }
                  className="p-0.5 text-neutral-500 hover:text-rose-300 cursor-pointer"
                  title="Delete custom preset"
                >
                  <Trash2 size={11} />
                </button>
              </div>
            ))}
          </div>
        )}

        <div className="flex items-center gap-2 pt-1">
          <input
            type="text"
            value={newPresetName}
            onChange={(e) => setNewPresetName(e.target.value)}
            placeholder="Name custom palette..."
            className="rounded-xl bg-neutral-900/80 border border-neutral-800 px-3 py-1.5 text-xs text-white placeholder-neutral-500"
          />
          <button
            type="button"
            onClick={handleSaveCustomPreset}
            disabled={!newPresetName.trim()}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl text-xs bg-white/10 hover:bg-white/16 border border-white/15 text-white disabled:opacity-40 cursor-pointer"
          >
            <Plus size={12} />
            Save Preset
          </button>
        </div>
      </div>

      {/* Custom colour controls & Auto-Harmonize */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium text-neutral-300">
            Custom Colour Channels (HEX / RGB / Picker)
          </span>
          <button
            type="button"
            onClick={() => updateColors(deriveHarmonyFromPrimary(activeCol.primary, activeCol))}
            className="px-2.5 py-1 rounded-lg text-[11px] bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-sky-300 cursor-pointer"
          >
            Auto-Harmonize from Primary
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          <HexRgbColorInput
            label="Primary Colour"
            value={activeCol.primary}
            onChange={(hex) => updateColors({ primary: hex, preset: "custom" })}
          />
          <HexRgbColorInput
            label="Secondary Colour"
            value={activeCol.secondary}
            onChange={(hex) => updateColors({ secondary: hex, preset: "custom" })}
          />
          <HexRgbColorInput
            label="Highlight Colour"
            value={activeCol.highlight}
            onChange={(hex) => updateColors({ highlight: hex, preset: "custom" })}
          />
          <HexRgbColorInput
            label="Internal Energy"
            value={activeCol.energy}
            onChange={(hex) => updateColors({ energy: hex, preset: "custom" })}
          />
          <HexRgbColorInput
            label="Outer Glow"
            value={activeCol.glow}
            onChange={(hex) => updateColors({ glow: hex, preset: "custom" })}
          />
          <HexRgbColorInput
            label="Particle Colour"
            value={activeCol.particle}
            onChange={(hex) => updateColors({ particle: hex, preset: "custom" })}
          />
        </div>
      </div>

      <SettingCard>
        <SettingRow label="Brightness">
          <SliderControl value={activeCol.brightness} min={0.4} max={1.8} onChange={(v) => updateColors({ brightness: v })} format={(v) => `${Math.round(v * 100)}%`} />
        </SettingRow>
        <SettingRow label="Saturation">
          <SliderControl value={activeCol.saturation} min={0.2} max={1.8} onChange={(v) => updateColors({ saturation: v })} format={(v) => `${Math.round(v * 100)}%`} />
        </SettingRow>
        <SettingRow label="Glow Intensity">
          <SliderControl value={activeCol.glow_intensity} min={0} max={2} onChange={(v) => updateColors({ glow_intensity: v })} format={(v) => `${Math.round(v * 100)}%`} />
        </SettingRow>
        <SettingRow
          label="Orb Aura"
          description="Controls the outer halo behind the orb. Set to 0% to keep only the orb and surrounding particles."
        >
          <SliderControl
            value={activeCol.aura_intensity ?? 1}
            min={0}
            max={2}
            onChange={(v) => updateColors({ aura_intensity: v })}
            format={(v) => `${Math.round(v * 100)}%`}
          />
        </SettingRow>
        <SettingRow label="Orb Opacity">
          <SliderControl value={activeCol.transparency} min={0.35} max={1} onChange={(v) => updateColors({ transparency: v })} format={(v) => `${Math.round(v * 100)}%`} />
        </SettingRow>
        <SettingRow label="Colour Blending">
          <SliderControl value={activeCol.color_blend} min={0} max={1} onChange={(v) => updateColors({ color_blend: v })} format={(v) => `${Math.round(v * 100)}%`} />
        </SettingRow>
        <SettingRow label="Edge Illumination">
          <SliderControl value={activeCol.edge_illumination} min={0.2} max={2} onChange={(v) => updateColors({ edge_illumination: v })} format={(v) => `${Math.round(v * 100)}%`} />
        </SettingRow>
        <SettingRow label="Internal Luminosity">
          <SliderControl value={activeCol.internal_luminosity} min={0.3} max={2} onChange={(v) => updateColors({ internal_luminosity: v })} format={(v) => `${Math.round(v * 100)}%`} />
        </SettingRow>
      </SettingCard>

      {/* Animation Presets & Parameters */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-neutral-200">Orb Animation &amp; Motion</span>
          <div className="flex items-center gap-1">
            {(["minimal", "balanced", "dynamic"] as const).map((preset) => (
              <button
                key={preset}
                type="button"
                onClick={() => updateAnim({ preset, ...ANIM_PRESETS[preset] })}
                className={`px-2.5 py-1 rounded-lg text-[11px] capitalize border cursor-pointer ${
                  anim.preset === preset
                    ? "bg-sky-500/20 border-sky-400/45 text-sky-200"
                    : "bg-neutral-900/60 border-neutral-800 text-neutral-400 hover:text-white"
                }`}
              >
                {preset}
              </button>
            ))}
          </div>
        </div>

        <SettingCard>
          <SettingRow label="Orb Scale">
            <SliderControl value={anim.orb_size} min={0.7} max={1.35} onChange={(v) => updateAnim({ orb_size: v, preset: "custom" })} format={(v) => `${v.toFixed(2)}x`} />
          </SettingRow>
          <SettingRow label="Idle Breathing">
            <SliderControl value={anim.idle_breathing} min={0} max={2} onChange={(v) => updateAnim({ idle_breathing: v, preset: "custom" })} format={(v) => `${Math.round(v * 100)}%`} />
          </SettingRow>
          <SettingRow label="Deformation Strength">
            <SliderControl value={anim.deformation_strength} min={0.2} max={1.8} onChange={(v) => updateAnim({ deformation_strength: v, preset: "custom" })} format={(v) => `${Math.round(v * 100)}%`} />
          </SettingRow>
          <SettingRow label="Internal Energy Speed">
            <SliderControl value={anim.energy_speed} min={0.2} max={2.2} onChange={(v) => updateAnim({ energy_speed: v, preset: "custom" })} format={(v) => `${v.toFixed(1)}x`} />
          </SettingRow>
          <SettingRow label="Floating Drift">
            <SliderControl value={anim.floating_movement} min={0} max={2} onChange={(v) => updateAnim({ floating_movement: v, preset: "custom" })} format={(v) => `${Math.round(v * 100)}%`} />
          </SettingRow>
          <SettingRow label="Audio Reaction Sensitivity">
            <SliderControl value={anim.audio_sensitivity} min={0.2} max={2.2} onChange={(v) => updateAnim({ audio_sensitivity: v, preset: "custom" })} format={(v) => `${Math.round(v * 100)}%`} />
          </SettingRow>
          <SettingRow label="Speaking Animation">
            <SliderControl value={anim.speaking_intensity} min={0.2} max={2} onChange={(v) => updateAnim({ speaking_intensity: v, preset: "custom" })} format={(v) => `${Math.round(v * 100)}%`} />
          </SettingRow>
          <SettingRow label="Listening Ripples">
            <SliderControl value={anim.listening_intensity} min={0.2} max={2} onChange={(v) => updateAnim({ listening_intensity: v, preset: "custom" })} format={(v) => `${Math.round(v * 100)}%`} />
          </SettingRow>
          <SettingRow label="Task Execution Animation">
            <SliderControl value={anim.executing_intensity} min={0.2} max={2} onChange={(v) => updateAnim({ executing_intensity: v, preset: "custom" })} format={(v) => `${Math.round(v * 100)}%`} />
          </SettingRow>
          <SettingRow label="Surrounding Particles">
            <SliderControl value={anim.particle_quantity} min={0} max={2} onChange={(v) => updateAnim({ particle_quantity: v, preset: "custom" })} format={(v) => `${Math.round(v * 100)}%`} />
          </SettingRow>
          <SettingRow label="Personality Transition Speed">
            <SliderControl value={anim.transition_speed} min={0.4} max={2} onChange={(v) => updateAnim({ transition_speed: v, preset: "custom" })} format={(v) => `${v.toFixed(1)}x`} />
          </SettingRow>
        </SettingCard>
      </div>
    </div>
  );
}
