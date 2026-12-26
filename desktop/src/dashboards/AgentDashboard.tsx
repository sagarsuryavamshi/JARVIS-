import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  MessageSquare,
  Pause,
  Play,
  RotateCw,
  Search,
  ShieldAlert,
  Square,
  Trash2,
  XCircle,
} from "lucide-react";
import { backendClient } from "../services/backendClient";
import { useAssistantStore } from "../stores/assistantStore";
import type { AgentStepItem, AgentTaskItem, PendingApproval } from "../types/assistant";

interface AgentDashboardProps {
  isFriday: boolean;
  onCloseDashboard: () => void;
}

const ACTIVE_STATES = new Set(["pending", "planning", "running", "waiting_for_approval", "paused"]);

function formatElapsed(startIso?: string | null, endIso?: string | null): string {
  if (!startIso) return "—";
  const s = new Date(startIso).getTime();
  const e = endIso ? new Date(endIso).getTime() : Date.now();
  if (Number.isNaN(s) || Number.isNaN(e)) return "—";
  const sec = Math.max(0, Math.round((e - s) / 1000));
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${m}m ${rem}s`;
}

function stateBadgeClass(state: string): string {
  switch (state.toLowerCase()) {
    case "running":
    case "planning":
      return "bg-sky-500/15 border-sky-400/35 text-sky-200";
    case "waiting_for_approval":
      return "bg-amber-500/15 border-amber-400/40 text-amber-200";
    case "completed":
      return "bg-emerald-500/15 border-emerald-400/35 text-emerald-200";
    case "partially_completed":
      return "bg-amber-500/15 border-amber-400/35 text-amber-200";
    case "failed":
      return "bg-rose-500/15 border-rose-400/35 text-rose-200";
    case "cancelled":
    case "paused":
      return "bg-neutral-800 border-neutral-700 text-neutral-300";
    default:
      return "bg-neutral-900 border-neutral-800 text-neutral-400";
  }
}

export function AgentDashboard({ isFriday, onCloseDashboard }: AgentDashboardProps) {
  const agentEvents = useAssistantStore((s) => s.agentEvents);
  const agentTasksVersion = useAssistantStore((s) => s.agentTasksVersion);
  const wsApproval = useAssistantStore((s) => s.pendingApproval);
  const setActiveDashboard = useAssistantStore((s) => s.setActiveDashboard);
  const activeConversationId = useAssistantStore((s) => s.activeConversationId);

  const [tasks, setTasks] = useState<AgentTaskItem[]>([]);
  const [approvals, setApprovals] = useState<PendingApproval[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [expandedTaskIds, setExpandedTaskIds] = useState<Set<string>>(new Set());

  const [historyQuery, setHistoryQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [selectedHistoryIds, setSelectedHistoryIds] = useState<Set<string>>(new Set());
  const [confirmClearHistory, setConfirmClearHistory] = useState<
    { mode: "all" } | { mode: "selected"; ids: string[] } | null
  >(null);

  const accentPill = isFriday
    ? "bg-pink-500/15 border-pink-400/40 text-pink-200"
    : "bg-sky-500/15 border-sky-400/40 text-sky-200";

  const refresh = useCallback(async () => {
    try {
      const [taskList, pendingList] = await Promise.all([
        backendClient.listAgentTasks(80),
        backendClient.listToolApprovals().catch(() => [] as PendingApproval[]),
      ]);
      setTasks(taskList);
      setApprovals(pendingList);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load agent activity.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh, agentTasksVersion]);

  const activeTasks = useMemo(
    () => tasks.filter((t) => ACTIVE_STATES.has(t.state.toLowerCase())),
    [tasks]
  );

  const historyTasks = useMemo(() => {
    const q = historyQuery.trim().toLowerCase();
    return tasks.filter((t) => {
      if (ACTIVE_STATES.has(t.state.toLowerCase())) return false;
      if (statusFilter !== "all" && t.state.toLowerCase() !== statusFilter) return false;
      if (q) {
        const hay = `${t.objective} ${t.final_summary || ""} ${t.error || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [tasks, historyQuery, statusFilter]);

  const mergedApprovals = useMemo(() => {
    const map = new Map<string, PendingApproval>();
    if (wsApproval && wsApproval.approval_id) {
      map.set(wsApproval.approval_id, wsApproval);
    }
    for (const a of approvals) {
      if (a.approval_id) map.set(a.approval_id, a);
    }
    for (const t of activeTasks) {
      if (t.pending_approval?.approval_id) {
        map.set(t.pending_approval.approval_id, {
          ...t.pending_approval,
          task_id: t.task_id,
        });
      }
    }
    return Array.from(map.values());
  }, [wsApproval, approvals, activeTasks]);

  const toggleExpand = (id: string) => {
    setExpandedTaskIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleOpenConversation = async (sessionId?: string) => {
    if (!sessionId) return;
    try {
      if (sessionId !== activeConversationId && sessionId !== "desktop") {
        await backendClient.openConversation(sessionId, { switchToChatMode: true });
      }
      setActiveDashboard(null);
      onCloseDashboard();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not open associated conversation.");
    }
  };

  const handleCopy = async (text: string) => {
    await navigator.clipboard.writeText(text);
    setNotice("Copied to clipboard.");
    window.setTimeout(() => setNotice(null), 1600);
  };

  const renderStepRow = (step: AgentStepItem, idx: number) => {
    const st = step.status.toLowerCase();
    return (
      <div
        key={step.step_id}
        className="rounded-xl bg-black/45 border border-neutral-800/90 px-3 py-2 space-y-1"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs text-neutral-200">
            <span className="text-[10px] text-neutral-500">#{idx + 1}</span>
            <span className="font-medium">{step.title || step.description}</span>
            {step.tool_name && (
              <span className="px-1.5 py-0.5 rounded bg-white/8 text-[10px] text-neutral-400">
                {step.tool_name}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2 text-[10px]">
            {typeof step.attempts === "number" && step.attempts > 0 && (
              <span className="text-neutral-500">
                {step.attempts} {step.attempts === 1 ? "attempt" : "attempts"}
              </span>
            )}
            <span className={`px-2 py-0.5 rounded border uppercase ${stateBadgeClass(st)}`}>
              {st}
            </span>
          </div>
        </div>

        {step.description && step.description !== step.title && (
          <div className="text-[11px] text-neutral-400">{step.description}</div>
        )}
        {step.arguments && Object.keys(step.arguments).length > 0 && (
          <div className="text-[10px] text-neutral-500 font-mono truncate">
            Args: {JSON.stringify(step.arguments)}
          </div>
        )}
        {step.result_output && (
          <div className="text-[11px] text-neutral-300 whitespace-pre-wrap break-words">
            {step.result_output}
          </div>
        )}
        {step.error && (
          <div className="flex items-start justify-between gap-2 text-[11px] text-rose-300">
            <span className="break-words">{step.error}</span>
            <button
              type="button"
              onClick={() => void handleCopy(step.error || "")}
              className="shrink-0 p-1 rounded hover:bg-white/10 text-rose-200 cursor-pointer"
              title="Copy error"
            >
              <Copy size={11} />
            </button>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="h-full flex flex-col gap-4 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div>
          <h2 className="text-base font-semibold text-white tracking-tight">
            Live Agent Activity
          </h2>
          <p className="text-xs text-neutral-400">
            {activeTasks.length} active · {mergedApprovals.length} pending approval · {historyTasks.length} in history
          </p>
        </div>

        {historyTasks.length > 0 && (
          <button
            type="button"
            onClick={() => setConfirmClearHistory({ mode: "all" })}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs bg-rose-500/10 hover:bg-rose-500/20 border border-rose-500/25 text-rose-300 cursor-pointer"
          >
            <Trash2 size={13} />
            Clear History
          </button>
        )}
      </div>

      {error && (
        <div className="shrink-0 rounded-xl bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}
      {notice && (
        <div className="shrink-0 rounded-xl bg-emerald-500/10 border border-emerald-500/30 px-3 py-2 text-xs text-emerald-200">
          {notice}
        </div>
      )}

      {confirmClearHistory && (
        <div className="shrink-0 rounded-2xl bg-neutral-900/95 border border-rose-500/35 p-3 flex flex-wrap items-center justify-between gap-3">
          <span className="text-xs text-neutral-200">
            {confirmClearHistory.mode === "all"
              ? "Clear all completed, failed, and cancelled task history?"
              : `Clear ${confirmClearHistory.ids.length} selected history tasks?`}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setConfirmClearHistory(null)}
              className="px-3 py-1 rounded-lg text-xs bg-neutral-800 text-neutral-300 cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={async () => {
                await backendClient.clearAgentHistory(
                  confirmClearHistory.mode === "selected" ? confirmClearHistory.ids : undefined
                );
                setSelectedHistoryIds(new Set());
                setConfirmClearHistory(null);
                await refresh();
              }}
              className="px-3 py-1 rounded-lg text-xs bg-rose-500/25 border border-rose-500/40 text-rose-100 cursor-pointer"
            >
              Confirm Clear
            </button>
          </div>
        </div>
      )}

      <div className="flex-1 overflow-y-auto pr-1 space-y-5">
        {/* Pending Approvals */}
        {mergedApprovals.length > 0 && (
          <section className="space-y-2.5">
            <div className="flex items-center gap-2 text-xs font-medium text-amber-200">
              <ShieldAlert size={14} />
              Pending Approvals ({mergedApprovals.length})
            </div>
            {mergedApprovals.map((app) => (
              <div
                key={app.approval_id || app.summary}
                className="rounded-2xl bg-amber-500/10 border border-amber-400/35 p-4 space-y-2.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-white">
                      {app.tool_name || "Action Approval"}
                    </span>
                    {app.risk_level && (
                      <span className="px-2 py-0.5 rounded bg-amber-500/20 text-[10px] text-amber-200">
                        {app.risk_level}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    {app.approval_id && (
                      <>
                        <button
                          type="button"
                          onClick={() =>
                            void backendClient
                              .decideToolApproval(app.approval_id!, "approve")
                              .then(refresh)
                          }
                          className="px-3 py-1 rounded-lg text-xs font-medium bg-emerald-500/25 hover:bg-emerald-500/35 border border-emerald-400/40 text-emerald-100 cursor-pointer"
                        >
                          Allow Once
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            void backendClient
                              .decideToolApproval(app.approval_id!, "deny")
                              .then(refresh)
                          }
                          className="px-3 py-1 rounded-lg text-xs bg-rose-500/20 hover:bg-rose-500/30 border border-rose-400/40 text-rose-100 cursor-pointer"
                        >
                          Deny
                        </button>
                      </>
                    )}
                    {app.task_id && (
                      <button
                        type="button"
                        onClick={() =>
                          void backendClient.cancelAgentTask(app.task_id!).then(refresh)
                        }
                        className="px-2.5 py-1 rounded-lg text-xs bg-neutral-900 border border-neutral-700 text-neutral-300 hover:text-white cursor-pointer"
                      >
                        Cancel Task
                      </button>
                    )}
                  </div>
                </div>
                <p className="text-xs text-neutral-200">{app.summary}</p>
                {app.arguments && Object.keys(app.arguments).length > 0 && (
                  <pre className="rounded-xl bg-black/50 p-2 text-[10px] text-neutral-300 font-mono overflow-x-auto">
                    {JSON.stringify(app.arguments, null, 2)}
                  </pre>
                )}
              </div>
            ))}
          </section>
        )}

        {/* Active Tasks */}
        <section className="space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-medium text-neutral-300">
            <Activity size={14} />
            Active Tasks ({activeTasks.length})
          </div>
          {loading ? (
            <div className="text-xs text-neutral-500 py-4">Loading tasks...</div>
          ) : activeTasks.length === 0 ? (
            <div className="rounded-2xl bg-neutral-900/45 border border-neutral-800/80 p-4 text-xs text-neutral-500">
              No autonomous tasks are currently running.
            </div>
          ) : (
            activeTasks.map((t) => {
              const steps = t.plan?.steps || [];
              const doneCount = steps.filter((s) => s.status.toLowerCase() === "completed").length;
              const pct = steps.length > 0 ? Math.round((doneCount / steps.length) * 100) : 0;
              const expanded = expandedTaskIds.has(t.task_id) || true;
              const isPaused = t.state.toLowerCase() === "paused";
              return (
                <div
                  key={t.task_id}
                  className="rounded-2xl bg-neutral-900/70 border border-neutral-800 p-4 space-y-3"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="space-y-1 min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className={`px-2 py-0.5 rounded-md text-[10px] border uppercase ${stateBadgeClass(
                            t.state
                          )}`}
                        >
                          {t.state}
                        </span>
                        <span className="text-[11px] text-neutral-400">
                          Elapsed: {formatElapsed(t.created_at, t.completed_at)}
                        </span>
                        <span className="text-[11px] text-neutral-500">
                          {doneCount}/{steps.length} steps
                        </span>
                      </div>
                      <h3 className="text-xs sm:text-[13px] font-medium text-white">
                        {t.objective}
                      </h3>
                    </div>

                    <div className="flex items-center gap-1.5">
                      {isPaused ? (
                        <button
                          type="button"
                          onClick={() => void backendClient.resumeAgentTask(t.task_id).then(refresh)}
                          className={`flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs border cursor-pointer ${accentPill}`}
                        >
                          <Play size={12} />
                          Resume
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => void backendClient.pauseAgentTask(t.task_id).then(refresh)}
                          className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs bg-neutral-800 hover:bg-neutral-700 text-neutral-200 cursor-pointer"
                        >
                          <Pause size={12} />
                          Pause
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => void backendClient.cancelAgentTask(t.task_id).then(refresh)}
                        className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-rose-200 cursor-pointer"
                      >
                        <Square size={11} />
                        Cancel
                      </button>
                      {t.session_id && (
                        <button
                          type="button"
                          onClick={() => void handleOpenConversation(t.session_id)}
                          className="p-1.5 rounded-lg bg-neutral-800 hover:bg-neutral-700 text-neutral-300 cursor-pointer"
                          title="Open conversation"
                        >
                          <MessageSquare size={12} />
                        </button>
                      )}
                    </div>
                  </div>

                  {steps.length > 0 && (
                    <div className="h-1.5 rounded-full bg-neutral-800 overflow-hidden">
                      <div
                        className={`h-full transition-all duration-300 ${
                          isFriday ? "bg-pink-400" : "bg-sky-400"
                        }`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  )}

                  {expanded && steps.length > 0 && (
                    <div className="space-y-1.5">
                      {steps.map((step, idx) => renderStepRow(step, idx))}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </section>

        {/* Live Events Strip */}
        {agentEvents.length > 0 && (
          <section className="space-y-2">
            <div className="text-xs font-medium text-neutral-400">
              Recent Live Execution Events
            </div>
            <div className="rounded-2xl bg-neutral-950/60 border border-neutral-800/80 p-3 max-h-36 overflow-y-auto space-y-1">
              {agentEvents.slice(0, 15).map((ev) => (
                <div
                  key={ev.id}
                  className="flex items-center justify-between gap-2 text-[11px] text-neutral-400"
                >
                  <span className="truncate text-neutral-300">{ev.message}</span>
                  <span className="shrink-0 text-[10px] text-neutral-500">
                    {new Date(ev.timestamp).toLocaleTimeString()}
                  </span>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Task History */}
        <section className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-neutral-300">Task History</span>
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search
                  size={13}
                  className="absolute left-2.5 top-1/2 -translate-y-1/2 text-neutral-500"
                />
                <input
                  type="text"
                  value={historyQuery}
                  onChange={(e) => setHistoryQuery(e.target.value)}
                  placeholder="Search history..."
                  className="rounded-xl bg-neutral-900/85 border border-neutral-800 pl-8 pr-3 py-1.5 text-xs text-white placeholder-neutral-500 focus:outline-none"
                />
              </div>
              <select
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                className="rounded-xl bg-neutral-900/85 border border-neutral-800 px-2.5 py-1.5 text-xs text-neutral-200"
              >
                <option value="all">All Statuses</option>
                <option value="completed">Completed</option>
                <option value="partially_completed">Partial</option>
                <option value="failed">Failed</option>
                <option value="cancelled">Cancelled</option>
              </select>
              {selectedHistoryIds.size > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    setConfirmClearHistory({
                      mode: "selected",
                      ids: Array.from(selectedHistoryIds),
                    })
                  }
                  className="px-2.5 py-1.5 rounded-xl text-xs bg-rose-500/15 border border-rose-500/30 text-rose-200 cursor-pointer"
                >
                  Clear {selectedHistoryIds.size} Selected
                </button>
              )}
            </div>
          </div>

          {historyTasks.length === 0 ? (
            <div className="rounded-2xl bg-neutral-900/40 border border-neutral-800/75 p-4 text-xs text-neutral-500">
              No past tasks match this filter.
            </div>
          ) : (
            <div className="space-y-2">
              {historyTasks.map((t) => {
                const expanded = expandedTaskIds.has(t.task_id);
                const steps = t.plan?.steps || [];
                const canRetry = ["failed", "partially_completed", "cancelled"].includes(
                  t.state.toLowerCase()
                );
                const checked = selectedHistoryIds.has(t.task_id);
                return (
                  <div
                    key={t.task_id}
                    className="rounded-2xl bg-neutral-900/55 border border-neutral-800/85 p-3.5 space-y-2.5"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex items-start gap-2.5 min-w-0 flex-1">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() =>
                            setSelectedHistoryIds((prev) => {
                              const next = new Set(prev);
                              if (next.has(t.task_id)) next.delete(t.task_id);
                              else next.add(t.task_id);
                              return next;
                            })
                          }
                          className="mt-1 cursor-pointer"
                        />
                        <button
                          type="button"
                          onClick={() => toggleExpand(t.task_id)}
                          className="mt-0.5 text-neutral-500 hover:text-white cursor-pointer"
                        >
                          {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                        </button>
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span
                              className={`px-2 py-0.5 rounded-md text-[10px] border uppercase ${stateBadgeClass(
                                t.state
                              )}`}
                            >
                              {t.state === "completed" && (
                                <CheckCircle2 size={10} className="inline mr-1" />
                              )}
                              {t.state === "failed" && (
                                <XCircle size={10} className="inline mr-1" />
                              )}
                              {t.state === "partially_completed" && (
                                <AlertTriangle size={10} className="inline mr-1" />
                              )}
                              {t.state.replace(/_/g, " ")}
                            </span>
                            <span className="text-[10px] text-neutral-500">
                              {new Date(t.created_at).toLocaleString()} ·{" "}
                              {formatElapsed(t.created_at, t.completed_at)}
                            </span>
                          </div>
                          <div
                            onClick={() => toggleExpand(t.task_id)}
                            className="text-xs font-medium text-neutral-100 cursor-pointer"
                          >
                            {t.objective}
                          </div>
                        </div>
                      </div>

                      <div className="flex items-center gap-1.5 shrink-0">
                        {canRetry && (
                          <button
                            type="button"
                            onClick={() =>
                              void backendClient.retryAgentTask(t.task_id).then(refresh)
                            }
                            className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] bg-white/10 hover:bg-white/18 text-white cursor-pointer"
                            title="Retry incomplete steps without repeating completed non-idempotent steps"
                          >
                            <RotateCw size={11} />
                            Retry
                          </button>
                        )}
                        {t.session_id && (
                          <button
                            type="button"
                            onClick={() => void handleOpenConversation(t.session_id)}
                            className="p-1.5 rounded-lg bg-neutral-800 hover:bg-neutral-700 text-neutral-300 cursor-pointer"
                            title="Open associated conversation"
                          >
                            <MessageSquare size={12} />
                          </button>
                        )}
                      </div>
                    </div>

                    {expanded && (
                      <div className="pl-7 space-y-2">
                        {t.final_summary && (
                          <p className="text-xs text-neutral-300">{t.final_summary}</p>
                        )}
                        {t.error && (
                          <div className="flex items-start justify-between gap-2 rounded-xl bg-rose-500/10 border border-rose-500/25 p-2.5 text-xs text-rose-200">
                            <span>{t.error}</span>
                            <button
                              type="button"
                              onClick={() => void handleCopy(t.error || "")}
                              className="shrink-0 p-1 rounded hover:bg-white/10 cursor-pointer"
                              title="Copy error"
                            >
                              <Copy size={12} />
                            </button>
                          </div>
                        )}
                        {steps.length > 0 && (
                          <div className="space-y-1.5">
                            {steps.map((step, idx) => renderStepRow(step, idx))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
