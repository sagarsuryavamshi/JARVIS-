import { Activity, ArrowLeft, Brain, Eye, X } from "lucide-react";
import { useAssistantStore } from "../stores/assistantStore";
import type { DashboardTab } from "../types/assistant";
import { AgentDashboard } from "./AgentDashboard";
import { MemoryDashboard } from "./MemoryDashboard";
import { VisionDashboard } from "./VisionDashboard";

const TABS: Array<{ id: DashboardTab; label: string; icon: typeof Brain }> = [
  { id: "memory", label: "Memory", icon: Brain },
  { id: "vision", label: "Computer Vision", icon: Eye },
  { id: "tasks", label: "Live Activity", icon: Activity },
];

export default function DashboardShell() {
  const activeDashboard = useAssistantStore((s) => s.activeDashboard);
  const setActiveDashboard = useAssistantStore((s) => s.setActiveDashboard);
  const personality = useAssistantStore((s) => s.personality);
  const pendingApproval = useAssistantStore((s) => s.pendingApproval);
  const taskRunning = useAssistantStore((s) => s.taskRunning);

  if (!activeDashboard) return null;

  const isFriday = personality.id.toLowerCase() === "friday";
  const accentPill = isFriday
    ? "bg-pink-500/15 border-pink-400/40 text-pink-200"
    : "bg-sky-500/15 border-sky-400/40 text-sky-200";

  return (
    <div
      role="dialog"
      aria-label="Intelligence and Control Dashboards"
      className="fixed inset-0 z-30 flex flex-col bg-black/70 backdrop-blur-xl"
    >
      {/* Translucent top bar preserving window drag region at top */}
      <div
        data-tauri-drag-region
        className="shrink-0 flex flex-wrap items-center justify-between gap-3 px-5 sm:px-8 pt-10 pb-3.5 border-b border-white/10 bg-neutral-950/70"
      >
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => setActiveDashboard(null)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-neutral-200 transition-colors cursor-pointer"
          >
            <ArrowLeft size={13} />
            Assistant
          </button>

          <div className="flex items-center gap-1 rounded-xl bg-neutral-900/80 border border-neutral-800 p-1">
            {TABS.map(({ id, label, icon: Icon }) => {
              const active = activeDashboard === id;
              const hasAlert = id === "tasks" && (Boolean(pendingApproval) || taskRunning);
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveDashboard(id)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs border transition-colors cursor-pointer ${
                    active
                      ? accentPill
                      : "border-transparent text-neutral-400 hover:text-white"
                  }`}
                >
                  <Icon size={13} />
                  <span>{label}</span>
                  {hasAlert && (
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        pendingApproval ? "bg-amber-400" : isFriday ? "bg-pink-400" : "bg-sky-400"
                      }`}
                    />
                  )}
                </button>
              );
            })}
          </div>
        </div>

        <button
          type="button"
          onClick={() => setActiveDashboard(null)}
          className="p-2 rounded-xl bg-white/[0.05] hover:bg-white/[0.12] text-neutral-400 hover:text-white transition-colors cursor-pointer"
          title="Return to Assistant (Esc)"
        >
          <X size={15} />
        </button>
      </div>

      {/* Main dashboard viewport */}
      <div className="flex-1 overflow-hidden px-5 sm:px-8 py-5 max-w-5xl w-full mx-auto">
        {activeDashboard === "memory" && (
          <MemoryDashboard
            accentHex={personality.ui_accent}
            isFriday={isFriday}
          />
        )}
        {activeDashboard === "vision" && (
          <VisionDashboard
            isFriday={isFriday}
            onCloseDashboard={() => setActiveDashboard(null)}
          />
        )}
        {activeDashboard === "tasks" && (
          <AgentDashboard
            isFriday={isFriday}
            onCloseDashboard={() => setActiveDashboard(null)}
          />
        )}
      </div>
    </div>
  );
}
