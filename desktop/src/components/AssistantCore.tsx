import { Suspense, lazy, useState, type RefObject } from "react";
import { BrandLogo } from "./BrandLogo";
import { isBusyOperationalState } from "../services/taskProgressReducer";
import type {
  ChatMessage,
  InterfaceMode,
  OperationalState,
  PendingApproval,
} from "../types/assistant";

const DevMaterialLabHost = import.meta.env.DEV
  ? lazy(() =>
      Promise.all([
        import("../graphics/components/GraphicsCanvas"),
        import("../graphics/components/DebugGraphicsPanel"),
        import("../graphics/config/graphicsPresets"),
        import("../graphics/hooks/useGraphicsPerformance"),
      ]).then(([canvasMod, panelMod, presetMod, perfMod]) => ({
        default: function MaterialLabComparison({
          personalityId,
          fallbackOrb,
          onSwitchPersonality,
        }: {
          personalityId: string;
          fallbackOrb: React.ReactNode;
          onSwitchPersonality?: (id: "jarvis" | "friday") => void;
        }) {
          const [tunables, setTunables] = useState(presetMod.DEFAULT_GRAPHICS_TUNABLES);
          const [devPersonalityOverride, setDevPersonalityOverride] = useState<
            "jarvis" | "friday" | null
          >(null);
          const [open, setOpen] = useState(true);
          const { capabilities, stats, setStats } = perfMod.useGraphicsPerformance();
          const activePid = devPersonalityOverride || personalityId;

          return (
            <>
              <canvasMod.GraphicsCanvas
                personalityId={activePid}
                tunables={tunables}
                fallback={fallbackOrb}
                onStats={open ? setStats : undefined}
              />
              {open ? (
                <panelMod.DebugGraphicsPanel
                  tunables={tunables}
                  onChange={setTunables}
                  personalityId={activePid.toLowerCase()}
                  onSwitchPersonality={(id) => {
                    setDevPersonalityOverride(id);
                    onSwitchPersonality?.(id);
                  }}
                  stats={stats}
                  capabilities={capabilities}
                  onClose={() => setOpen(false)}
                />
              ) : (
                <button
                  type="button"
                  onClick={() => setOpen(true)}
                  className="mt-1 text-[10px] tracking-[0.2em] uppercase px-2.5 py-1 rounded-full bg-neutral-900/80 border border-neutral-800 text-neutral-400 hover:text-white transition-colors cursor-pointer"
                >
                  Open Material Lab
                </button>
              )}
            </>
          );
        },
      }))
    )
  : null;

interface AssistantCoreProps {
  stageRef: RefObject<HTMLDivElement | null>;
  personalityId: string;
  state: OperationalState;
  interfaceMode: InterfaceMode;
  voiceActive?: boolean;
  wakeWordActive?: boolean;
  wakePhrase?: string;
  activeTool?: string | null;
  taskProgress?: number | null;
  liveSubtitle?: ChatMessage | null;
  pendingApproval?: PendingApproval | null;
  showPendingApproval?: boolean;
  onResolveApproval?: (decision: "approve" | "deny") => void;
  error?: string | null;
  onClearError?: () => void;
  onRetry?: () => void;
  onSwitchPersonality?: (id: "jarvis" | "friday") => void;
  materialLabMode?: boolean;
  showFallbackOrb?: boolean;
}

const STATE_LABELS: Record<OperationalState, string> = {
  connecting: "Connecting",
  ready: "Ready",
  listening: "Listening",
  thinking: "Thinking",
  speaking: "Speaking",
  executing: "Executing",
  planning: "Planning",
  researching: "Researching",
  analyzing: "Analyzing",
  generating: "Generating",
  recovering: "Recovering",
  verifying: "Verifying",
  cancelling: "Cancelling",
  cancelled: "Cancelled",
  complete: "Complete",
  approval: "Approval Required",
  error: "Error",
  muted: "Muted",
  disconnected: "Disconnected",
};

export function AssistantCore({
  stageRef,
  personalityId,
  state,
  interfaceMode,
  voiceActive = false,
  wakeWordActive = false,
  wakePhrase = "Hey Jarvis",
  activeTool,
  taskProgress = null,
  liveSubtitle = null,
  pendingApproval,
  showPendingApproval = true,
  onResolveApproval,
  error,
  onClearError,
  onRetry,
  onSwitchPersonality,
  materialLabMode = false,
  showFallbackOrb = false,
}: AssistantCoreProps) {
  const isFriday = personalityId.toLowerCase() === "friday";
  const isActive = isBusyOperationalState(state);
  const isTaskBusy =
    isActive && state !== "listening" && state !== "thinking" && state !== "speaking";
  const isOffline = state === "disconnected" || state === "connecting";
  const isChatMode = interfaceMode === "chat";

  const glowStyle = isFriday
    ? "radial-gradient(circle at 40% 35%, rgba(244,114,182,0.92) 0%, rgba(192,132,252,0.58) 45%, rgba(236,72,153,0.12) 72%, rgba(0,0,0,0) 100%)"
    : "radial-gradient(circle at 40% 35%, rgba(96,165,250,0.95) 0%, rgba(37,99,235,0.62) 45%, rgba(29,78,216,0.14) 72%, rgba(0,0,0,0) 100%)";

  const ringColor = isFriday ? "rgba(244, 114, 182, 0.28)" : "rgba(59, 130, 246, 0.30)";

  const fallbackOrb = (
    <div
      className={`relative flex items-center justify-center transition-all duration-500 ${
        isChatMode ? "w-20 h-20" : "w-52 h-52 sm:w-60 sm:h-60"
      }`}
    >
      <div
        className={`absolute inset-4 rounded-full blur-2xl transition-opacity duration-700 ${
          isOffline ? "opacity-35" : isActive ? "opacity-90" : "opacity-65"
        }`}
        style={{ background: glowStyle }}
      />
      <div
        className={`relative rounded-full transition-all duration-500 ${
          isChatMode ? "w-12 h-12" : "w-32 h-32 sm:w-36 sm:h-36"
        } ${isActive ? "assistant-core-active" : "assistant-core-breathe"}`}
        style={{
          background: glowStyle,
          boxShadow: `0 0 60px ${ringColor}, inset 0 0 28px rgba(255,255,255,0.18)`,
          opacity: isOffline ? 0.5 : 1,
        }}
      />
    </div>
  );

  const statusText =
    state === "ready"
      ? voiceActive
        ? wakeWordActive
          ? `Voice Standby · Say "${wakePhrase}"`
          : "Activating Voice…"
        : "Text Mode · Ready"
      : STATE_LABELS[state];

  return (
    <div
      className={`w-full flex flex-col items-center justify-between select-none transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
        isChatMode ? "flex-none" : "flex-1 min-h-0"
      }`}
    >
      {/* Immersive anchor container keeps resting WebGL FBO scale steady while docked orb glides via GPU transform */}
      <div
        className={`w-full flex items-center justify-center transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          isChatMode ? "h-[98px]" : "flex-1 min-h-[140px]"
        }`}
      >
        <div
          ref={stageRef}
          className={
            isChatMode
              ? "sr-only"
              : "w-full h-full flex items-center justify-center"
          }
        />
        {import.meta.env.DEV && materialLabMode && DevMaterialLabHost ? (
          <Suspense fallback={fallbackOrb}>
            <DevMaterialLabHost
              personalityId={personalityId}
              fallbackOrb={fallbackOrb}
              onSwitchPersonality={onSwitchPersonality}
            />
          </Suspense>
        ) : showFallbackOrb ? (
          fallbackOrb
        ) : null}
      </div>

      {/* Accessible real-time status, optional immersive live subtitle, and action strip */}
      <div
        role="status"
        aria-live="polite"
        className={`flex flex-col items-center gap-1.5 transition-all duration-500 ${
          isChatMode ? "pb-2" : "pb-4 min-h-[52px]"
        }`}
      >
        <div className="flex items-center gap-2">
          <span className="text-[11px] tracking-[0.26em] uppercase text-neutral-300/90 font-medium">
            {statusText}
          </span>
          {isTaskBusy && typeof taskProgress === "number" && Number.isFinite(taskProgress) && (
            <span className="text-[11px] text-neutral-400 tabular-nums">
              {Math.round(taskProgress * 100)}%
            </span>
          )}
        </div>

        {activeTool && (isTaskBusy || state === "speaking") && (
          <span className="text-xs text-neutral-400 max-w-sm truncate">{activeTool}</span>
        )}

        {!isChatMode && liveSubtitle && liveSubtitle.content && (
          <p className="mt-1 max-w-lg px-4 text-center text-xs text-neutral-400/90 line-clamp-2">
            {liveSubtitle.content}
          </p>
        )}

        {showPendingApproval && pendingApproval && onResolveApproval && (
          <div className="mt-1 flex flex-col items-center gap-2 rounded-2xl bg-neutral-950/90 border border-amber-500/40 px-4 py-2.5 backdrop-blur-md max-w-md">
            <span className="text-xs text-amber-200/95 text-center leading-snug">
              {pendingApproval.summary}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => onResolveApproval("approve")}
                className="text-xs px-3.5 py-1 rounded-full bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/40 text-amber-200 transition-colors cursor-pointer"
              >
                Approve
              </button>
              <button
                type="button"
                onClick={() => onResolveApproval("deny")}
                className="text-xs px-3.5 py-1 rounded-full bg-neutral-900 hover:bg-neutral-800 text-neutral-300 transition-colors cursor-pointer"
              >
                Deny
              </button>
            </div>
          </div>
        )}

        {error && (
          <div className="flex flex-col items-center gap-2 mt-1">
            {state === "disconnected" && <BrandLogo size="md" className="opacity-90" />}
            <div className="flex items-center gap-2.5">
              <span className="text-xs text-rose-400/90 max-w-sm text-center">{error}</span>
              {state === "disconnected" && onRetry ? (
                <button
                  type="button"
                  onClick={onRetry}
                  className="text-xs px-3 py-1 rounded-full bg-neutral-900 hover:bg-neutral-800 text-neutral-200 transition-colors cursor-pointer"
                >
                  Retry
                </button>
              ) : onClearError ? (
                <button
                  type="button"
                  onClick={onClearError}
                  className="text-xs px-3 py-1 rounded-full bg-neutral-900 hover:bg-neutral-800 text-neutral-300 transition-colors cursor-pointer"
                >
                  Dismiss
                </button>
              ) : null}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
