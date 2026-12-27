import { memo, useEffect, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  AppWindow,
  Ban,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileText,
  FolderOpen,
  Globe,
  Loader2,
  RotateCcw,
  Search,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { useAssistantStore } from "../stores/assistantStore";
import { isLightThemeId } from "../theme/themeEngine";
import type { TaskResultReference, TrackedTaskProgress } from "../types/assistant";
import {
  isActiveTaskState,
  isTaskEligibleForProgressCard,
  isTerminalTaskState,
} from "../services/taskProgressReducer";

interface TaskProgressCardProps {
  task: TrackedTaskProgress | null;
  compact?: boolean;
  showDelayMs?: number;
  autoCollapseDelayMs?: number;
  resolvingApprovalKeys?: Record<string, boolean>;
  onCancel?: (taskId: string, conversationId: string) => void;
  onResolveApproval?: (
    taskId: string,
    approvalId: string | null | undefined,
    decision: "approve" | "deny",
    conversationId: string
  ) => void;
  onOpenUrl?: (url: string) => void;
  onRevealPath?: (path: string) => void;
}

const ACTIVITY_LABELS: Record<string, string> = {
  planning: "Planning",
  researching: "Researching",
  analyzing: "Analyzing",
  generating: "Generating",
  executing: "Executing",
  recovering: "Recovering",
  verifying: "Verifying",
  cancelling: "Cancelling",
  approval: "Awaiting Approval",
  complete: "Completed",
  error: "Attention Needed",
  ready: "Ready",
};

function renderStateIcon(
  state: string,
  activity: string,
  verificationStatus: string,
  isLight: boolean
) {
  const s = state.toLowerCase();
  const a = activity.toLowerCase();
  if (s === "waiting_for_approval") {
    return <ShieldAlert size={15} className={isLight ? "text-amber-600" : "text-amber-300"} />;
  }
  if (s === "cancelling") {
    return <Loader2 size={15} className="animate-spin text-amber-400" />;
  }
  if (s === "cancelled") {
    return <Ban size={15} className={isLight ? "text-neutral-500" : "text-neutral-400"} />;
  }
  if (s === "failed") {
    return <AlertCircle size={15} className={isLight ? "text-rose-600" : "text-rose-400"} />;
  }
  if (
    s === "partially_completed" ||
    (s === "completed" &&
      (verificationStatus === "unverified" || verificationStatus === "partially_verified"))
  ) {
    return <AlertTriangle size={15} className={isLight ? "text-amber-600" : "text-amber-300"} />;
  }
  if (s === "completed") {
    return <CheckCircle2 size={15} className={isLight ? "text-emerald-600" : "text-emerald-400"} />;
  }
  if (s === "recovering" || a === "recovering") {
    return <RotateCcw size={15} className="animate-spin text-amber-400" />;
  }
  if (a === "researching") {
    return <Search size={15} className={isLight ? "text-sky-600" : "text-sky-300"} />;
  }
  if (a === "planning" || a === "generating") {
    return <Sparkles size={15} className={isLight ? "text-sky-600" : "text-sky-300"} />;
  }
  return <Loader2 size={15} className="animate-spin text-sky-400" />;
}

function renderRefIcon(ref: TaskResultReference) {
  const kind = (ref.type || "").toLowerCase();
  if (kind === "url" || kind === "web" || ref.url) return <Globe size={12} />;
  if (kind === "app" || ref.app) return <AppWindow size={12} />;
  return <FileText size={12} />;
}

export const TaskProgressCard = memo(function TaskProgressCard({
  task,
  compact = false,
  showDelayMs = 350,
  autoCollapseDelayMs = 900,
  resolvingApprovalKeys = {},
  onCancel,
  onResolveApproval,
  onOpenUrl,
  onRevealPath,
}: TaskProgressCardProps) {
  const resolvedTheme = useAssistantStore((s) => s.resolvedTheme);
  const isLight = isLightThemeId(resolvedTheme);

  const [delayPassed, setDelayPassed] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [userToggled, setUserToggled] = useState(false);

  const taskId = task?.task_id ?? "";
  const state = String(task?.state || "").toLowerCase();
  const activity = String(task?.activity || state || "executing").toLowerCase();
  const eligible = isTaskEligibleForProgressCard(task);

  // Reset expansion state cleanly only when switching to a new task_id
  useEffect(() => {
    setUserToggled(false);
    setExpanded(!compact);
    setDelayPassed(false);
  }, [taskId, compact]);

  // Configurable show delay so fast single-turn tasks never flicker
  useEffect(() => {
    if (!task || !eligible) {
      setDelayPassed(false);
      return;
    }
    const immediateStates = new Set([
      "waiting_for_approval",
      "recovering",
      "verifying",
      "cancelling",
      "partially_completed",
      "failed",
    ]);
    if (immediateStates.has(state) || showDelayMs <= 0) {
      setDelayPassed(true);
      return;
    }
    const elapsed = task.client_received_at_ms
      ? Math.max(0, Date.now() - task.client_received_at_ms)
      : 0;
    if (elapsed >= showDelayMs) {
      setDelayPassed(true);
      return;
    }
    const timer = window.setTimeout(() => setDelayPassed(true), showDelayMs - elapsed);
    return () => window.clearTimeout(timer);
  }, [task, eligible, state, showDelayMs]);

  // Auto-collapse smoothly upon clean completion (never force-collapse warnings, failures, or approvals)
  useEffect(() => {
    if (!task || userToggled) return;
    if (
      state === "completed" &&
      task.verification_status !== "unverified" &&
      task.verification_status !== "partially_verified" &&
      autoCollapseDelayMs >= 0
    ) {
      const timer = window.setTimeout(() => {
        setExpanded(false);
      }, autoCollapseDelayMs);
      return () => window.clearTimeout(timer);
    }
    if (
      state === "waiting_for_approval" ||
      state === "partially_completed" ||
      state === "failed"
    ) {
      setExpanded(true);
    }
  }, [task, state, userToggled, autoCollapseDelayMs]);

  if (!task || !eligible || !delayPassed) {
    return null;
  }

  const isTerminal = isTerminalTaskState(state);
  const isActive = isActiveTaskState(state);
  const isIndeterminate = !task.known_total || task.progress === null;
  const pct =
    typeof task.progress === "number" && Number.isFinite(task.progress)
      ? Math.max(0, Math.min(100, Math.round(task.progress * 100)))
      : 0;

  const approval = state === "waiting_for_approval" ? task.pending_approval : null;
  const approvalKey = approval ? `${task.task_id}:${approval.approval_id || ""}` : "";
  const isResolvingApproval = Boolean(approvalKey && resolvingApprovalKeys[approvalKey]);

  const statusTag =
    state === "waiting_for_approval"
      ? "Approval Required"
      : state === "partially_completed"
      ? "Partially Completed"
      : state === "cancelled"
      ? "Cancelled"
      : state === "cancelling"
      ? "Cancelling..."
      : state === "failed"
      ? "Failed"
      : state === "completed"
      ? task.verification_status === "unverified"
        ? "Completed (Unverified)"
        : task.verification_status === "partially_verified"
        ? "Completed (Partial Verification)"
        : "Verified"
      : ACTIVITY_LABELS[activity] || "Working";

  const borderTone =
    state === "waiting_for_approval"
      ? isLight
        ? "border-amber-500/45"
        : "border-amber-400/40"
      : state === "failed"
      ? isLight
        ? "border-rose-500/40"
        : "border-rose-400/35"
      : state === "partially_completed" ||
        task.verification_status === "unverified" ||
        task.verification_status === "partially_verified"
      ? isLight
        ? "border-amber-500/40"
        : "border-amber-400/35"
      : "border-[var(--j-border)]";

  const surfaceCls = isLight
    ? "bg-[var(--j-surface)]/95 text-[var(--j-text)] shadow-sm"
    : "bg-[var(--j-surface)]/92 text-[var(--j-text)] shadow-lg";

  const mutedCls = "text-[var(--j-text-muted)]";

  const barColorCls =
    state === "failed"
      ? "bg-rose-500"
      : state === "partially_completed" || state === "recovering" || state === "waiting_for_approval"
      ? "bg-amber-400"
      : state === "cancelled" || state === "cancelling"
      ? "bg-neutral-400"
      : state === "completed"
      ? "bg-emerald-500"
      : "bg-sky-400";

  return (
    <div
      data-testid="task-progress-card"
      data-task-id={task.task_id}
      data-task-state={state}
      className={`w-full rounded-2xl border ${borderTone} ${surfaceCls} backdrop-blur-xl transition-all duration-200 overflow-hidden ${
        compact ? "px-3 py-2 text-xs" : "px-4 py-3 text-[13px]"
      }`}
    >
      {/* Header strip */}
      <div className="flex items-center justify-between gap-2.5">
        <button
          type="button"
          onClick={() => {
            setUserToggled(true);
            setExpanded((prev) => !prev);
          }}
          className="flex items-center gap-2.5 min-w-0 flex-1 text-left cursor-pointer"
        >
          <span className="shrink-0">
            {renderStateIcon(state, activity, task.verification_status, isLight)}
          </span>
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2 min-w-0">
              <span className="font-medium truncate">{task.title}</span>
              <span
                className={`shrink-0 text-[10px] px-2 py-0.5 rounded-full border border-[var(--j-border)] bg-[var(--j-bg-secondary)] ${mutedCls}`}
              >
                {statusTag}
              </span>
            </div>
            {(task.current_step || task.last_message) && (
              <div className={`text-[11px] truncate mt-0.5 ${mutedCls}`}>
                {task.current_step || task.last_message}
                {task.known_total && task.total_steps > 0
                  ? ` · Step ${Math.min(task.completed_steps + (isTerminal ? 0 : 1), task.total_steps)}/${task.total_steps}`
                  : ""}
              </div>
            )}
          </div>
        </button>

        <div className="flex items-center gap-1.5 shrink-0">
          {task.known_total && task.total_steps > 0 && !isIndeterminate && (
            <span className={`text-[11px] tabular-nums ${mutedCls}`}>{pct}%</span>
          )}

          {task.cancellable && !isTerminal && state !== "cancelling" && onCancel && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onCancel(task.task_id, task.conversation_id);
              }}
              className="px-2.5 py-1 rounded-full text-[11px] border border-[var(--j-border)] bg-[var(--j-bg-secondary)] hover:opacity-85 transition-opacity cursor-pointer"
            >
              Cancel
            </button>
          )}

          {state === "cancelling" && (
            <span className={`px-2 py-1 text-[11px] ${mutedCls}`}>Cancelling…</span>
          )}

          <button
            type="button"
            aria-label={expanded ? "Collapse task details" : "Expand task details"}
            onClick={() => {
              setUserToggled(true);
              setExpanded((prev) => !prev);
            }}
            className={`p-1 rounded-lg hover:bg-[var(--j-bg-secondary)] transition-colors cursor-pointer ${mutedCls}`}
          >
            {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
        </div>
      </div>

      {/* Progress bar (shown while running or partially done) */}
      {(isActive || state === "partially_completed") && (
        <div className="mt-2 h-1 w-full rounded-full bg-[var(--j-bg-secondary)] overflow-hidden">
          {isIndeterminate ? (
            <div className={`h-full w-2/5 rounded-full ${barColorCls} animate-pulse opacity-85`} />
          ) : (
            <div
              className={`h-full rounded-full ${barColorCls} transition-all duration-300`}
              style={{ width: `${Math.max(4, pct)}%` }}
            />
          )}
        </div>
      )}

      {/* Inline approval controls */}
      {approval && onResolveApproval && (
        <div className="mt-2.5 pt-2.5 border-t border-[var(--j-border)] flex flex-col gap-2">
          <div className="text-xs leading-snug">{approval.summary}</div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isResolvingApproval}
              onClick={() =>
                onResolveApproval(task.task_id, approval.approval_id, "approve", task.conversation_id)
              }
              className={`px-3 py-1 rounded-full text-xs font-medium transition-colors cursor-pointer disabled:opacity-50 ${
                isLight
                  ? "bg-amber-600 text-white hover:bg-amber-700"
                  : "bg-amber-500/20 text-amber-200 border border-amber-400/40 hover:bg-amber-500/30"
              }`}
            >
              {isResolvingApproval ? "Submitting…" : "Approve"}
            </button>
            <button
              type="button"
              disabled={isResolvingApproval}
              onClick={() =>
                onResolveApproval(task.task_id, approval.approval_id, "deny", task.conversation_id)
              }
              className="px-3 py-1 rounded-full text-xs border border-[var(--j-border)] bg-[var(--j-bg-secondary)] hover:opacity-85 transition-opacity cursor-pointer disabled:opacity-50"
            >
              Deny
            </button>
          </div>
        </div>
      )}

      {/* Expanded step breakdown + verification + references */}
      {expanded && (
        <div className="mt-2.5 pt-2.5 border-t border-[var(--j-border)] space-y-2">
          {task.verification_summary &&
            (state === "partially_completed" ||
              state === "failed" ||
              task.verification_status === "unverified" ||
              task.verification_status === "partially_verified") && (
              <div
                className={`text-[11px] rounded-xl px-2.5 py-1.5 border ${
                  state === "failed"
                    ? isLight
                      ? "bg-rose-500/10 border-rose-500/30 text-rose-700"
                      : "bg-rose-500/10 border-rose-400/30 text-rose-200"
                    : isLight
                    ? "bg-amber-500/10 border-amber-500/30 text-amber-800"
                    : "bg-amber-500/10 border-amber-400/30 text-amber-200"
                }`}
              >
                {task.verification_summary}
              </div>
            )}

          {task.error && !task.verification_summary && (
            <div
              className={`text-[11px] rounded-xl px-2.5 py-1.5 border ${
                isLight
                  ? "bg-rose-500/10 border-rose-500/30 text-rose-700"
                  : "bg-rose-500/10 border-rose-400/30 text-rose-200"
              }`}
            >
              {task.error}
            </div>
          )}

          {task.steps && task.steps.length > 0 && (
            <ul className="space-y-1">
              {task.steps.map((st) => {
                const stState = st.status.toLowerCase();
                const isCurrent = st.step_id === task.current_step_id && !isTerminal;
                return (
                  <li
                    key={st.step_id}
                    className={`flex items-center justify-between gap-2 text-[11px] px-2 py-1 rounded-lg ${
                      isCurrent ? "bg-[var(--j-bg-secondary)]" : ""
                    }`}
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="shrink-0">
                        {stState === "completed" ? (
                          <CheckCircle2
                            size={12}
                            className={
                              st.verification_status === "unverified"
                                ? "text-amber-400"
                                : "text-emerald-400"
                            }
                          />
                        ) : stState === "failed" ? (
                          <AlertCircle size={12} className="text-rose-400" />
                        ) : stState === "running" || isCurrent ? (
                          <Loader2 size={12} className="animate-spin text-sky-400" />
                        ) : stState === "skipped" ? (
                          <Ban size={12} className={mutedCls} />
                        ) : (
                          <span className="inline-block w-3 h-3 rounded-full border border-[var(--j-border)]" />
                        )}
                      </span>
                      <span className={`truncate ${stState === "pending" ? mutedCls : ""}`}>
                        {st.title}
                      </span>
                    </div>
                    {st.verification_status === "unverified" && stState === "completed" && (
                      <span className="text-[10px] text-amber-400 shrink-0">Unverified</span>
                    )}
                    {st.verification_status === "failed" && (
                      <span className="text-[10px] text-rose-400 shrink-0">Failed</span>
                    )}
                  </li>
                );
              })}
            </ul>
          )}

          {task.result_references && task.result_references.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-0.5">
              {task.result_references.slice(0, 6).map((ref, idx) => {
                const label = ref.label || ref.path || ref.url || ref.app || `Output ${idx + 1}`;
                const clickableUrl = ref.url && onOpenUrl;
                const clickablePath = ref.path && onRevealPath;
                return (
                  <button
                    key={`${label}-${idx}`}
                    type="button"
                    disabled={!clickableUrl && !clickablePath}
                    onClick={() => {
                      if (clickableUrl && ref.url) onOpenUrl(ref.url);
                      else if (clickablePath && ref.path) onRevealPath(ref.path);
                    }}
                    title={ref.path || ref.url || label}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] border border-[var(--j-border)] bg-[var(--j-bg-secondary)] transition-opacity ${
                      clickableUrl || clickablePath
                        ? "hover:opacity-80 cursor-pointer"
                        : "opacity-80 cursor-default"
                    }`}
                  >
                    {renderRefIcon(ref)}
                    <span className="max-w-[180px] truncate">{label}</span>
                    {ref.url ? (
                      <ExternalLink size={10} className={mutedCls} />
                    ) : ref.path ? (
                      <FolderOpen size={10} className={mutedCls} />
                    ) : null}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
});
