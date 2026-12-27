import type { OrbState } from "../graphics/sky/orb";
import type {
  OperationalState,
  TaskProgressEnvelopePayload,
  TrackedTaskProgress,
} from "../types/assistant";

export const TERMINAL_TASK_STATES = new Set([
  "completed",
  "partially_completed",
  "failed",
  "cancelled",
  "waiting_for_clarification",
]);

export const ACTIVE_TASK_STATES = new Set([
  "queued",
  "planning",
  "running",
  "waiting_for_approval",
  "recovering",
  "verifying",
  "cancelling",
  "paused",
]);

const BUSY_OR_TASK_ORB_STATES = new Set<string>([
  "listening",
  "thinking",
  "speaking",
  "executing",
  "planning",
  "researching",
  "analyzing",
  "generating",
  "recovering",
  "verifying",
  "cancelling",
]);

const VALID_ORB_STATES = new Set<OrbState>([
  "ready",
  "listening",
  "thinking",
  "speaking",
  "executing",
  "planning",
  "researching",
  "analyzing",
  "generating",
  "recovering",
  "verifying",
  "cancelling",
  "cancelled",
  "complete",
  "muted",
  "error",
  "offline",
  "approval",
]);

const MAX_SEEN_EVENT_IDS = 320;
const MAX_TASKS_PER_CONVERSATION = 6;

export interface TaskProgressReducerResult {
  tasksByConversation: Record<string, TrackedTaskProgress[]>;
  seenEventIds: string[];
  seenSeqByTask: Record<string, number>;
  changed: boolean;
}

export function isTerminalTaskState(state?: string | null): boolean {
  return Boolean(state && TERMINAL_TASK_STATES.has(state.toLowerCase()));
}

export function isActiveTaskState(state?: string | null): boolean {
  return Boolean(state && ACTIVE_TASK_STATES.has(state.toLowerCase()));
}

export function isBusyOperationalState(state?: OperationalState | string | null): boolean {
  return Boolean(state && BUSY_OR_TASK_ORB_STATES.has(String(state).toLowerCase()));
}

export function mapOperationalToOrbState(opState: OperationalState | string): OrbState {
  const s = String(opState || "ready").toLowerCase();
  if (s === "connecting" || s === "disconnected") return "offline";
  if (VALID_ORB_STATES.has(s as OrbState)) return s as OrbState;
  return "ready";
}

function normalizeTaskSnapshot(
  raw: TrackedTaskProgress,
  existing?: TrackedTaskProgress,
  message?: string,
  seq?: number,
  nowMs?: number
): TrackedTaskProgress {
  const resolvedSeq = Math.max(
    typeof seq === "number" ? seq : 0,
    typeof raw.event_seq === "number" ? raw.event_seq : 0,
    existing?.event_seq ?? 0
  );
  return {
    ...raw,
    state: String(raw.state || existing?.state || "running").toLowerCase(),
    activity: String(raw.activity || existing?.activity || "executing").toLowerCase(),
    completed_steps: Number.isFinite(raw.completed_steps) ? raw.completed_steps : existing?.completed_steps ?? 0,
    total_steps: Number.isFinite(raw.total_steps) ? raw.total_steps : existing?.total_steps ?? 0,
    known_total: Boolean(raw.known_total || (raw.total_steps ?? 0) > 0),
    progress:
      typeof raw.progress === "number" && Number.isFinite(raw.progress)
        ? Math.max(0, Math.min(1, raw.progress))
        : null,
    cancellable: Boolean(raw.cancellable),
    cancelling: Boolean(raw.cancelling || String(raw.state || "").toLowerCase() === "cancelling"),
    verification_status: raw.verification_status || existing?.verification_status || "not_applicable",
    verification_summary: raw.verification_summary ?? existing?.verification_summary ?? "",
    result_references: Array.isArray(raw.result_references)
      ? raw.result_references
      : existing?.result_references || [],
    steps: Array.isArray(raw.steps) ? raw.steps : existing?.steps || [],
    event_seq: resolvedSeq,
    last_message: message || raw.last_message || existing?.last_message,
    client_received_at_ms: existing?.client_received_at_ms ?? nowMs ?? Date.now(),
  };
}

function sortAndCapTasks(list: TrackedTaskProgress[]): TrackedTaskProgress[] {
  const copy = list.slice();
  copy.sort((a, b) => {
    const aAct = isActiveTaskState(a.state) ? 1 : 0;
    const bAct = isActiveTaskState(b.state) ? 1 : 0;
    if (aAct !== bAct) return bAct - aAct;
    const aTime = a.updated_at || a.started_at || "";
    const bTime = b.updated_at || b.started_at || "";
    return bTime.localeCompare(aTime);
  });
  return copy.slice(0, MAX_TASKS_PER_CONVERSATION);
}

function inferStateFromEvent(ev?: string, legacy?: string): string {
  const key = (ev || legacy || "").toLowerCase();
  if (key.includes("waiting_for_approval")) return "waiting_for_approval";
  if (key.includes("cancelling")) return "cancelling";
  if (key.includes("cancelled")) return "cancelled";
  if (key.includes("partially_completed")) return "partially_completed";
  if (key.includes("completed")) return "completed";
  if (key.includes("failed") || key.includes("emergency_stop")) return "failed";
  if (key.includes("recovery") || key.includes("recovering")) return "recovering";
  if (key.includes("verification") || key.includes("verifying")) return "verifying";
  if (key.includes("planning")) return "planning";
  return "running";
}

export function applyTaskProgressEvent(
  tasksByConversation: Record<string, TrackedTaskProgress[]>,
  seenEventIds: string[],
  seenSeqByTask: Record<string, number>,
  payload: TaskProgressEnvelopePayload,
  nowMs: number = Date.now()
): TaskProgressReducerResult {
  const taskId = String(payload.task_id || payload.task?.task_id || "").trim();
  if (!taskId) {
    return { tasksByConversation, seenEventIds, seenSeqByTask, changed: false };
  }

  const eventId = payload.event_id ? String(payload.event_id) : "";
  if (eventId && seenEventIds.includes(eventId)) {
    return { tasksByConversation, seenEventIds, seenSeqByTask, changed: false };
  }

  const incomingSeq =
    typeof payload.seq === "number"
      ? payload.seq
      : typeof payload.task?.event_seq === "number"
      ? payload.task.event_seq
      : 0;
  const lastSeq = seenSeqByTask[taskId] ?? 0;
  if (incomingSeq > 0 && incomingSeq <= lastSeq) {
    return { tasksByConversation, seenEventIds, seenSeqByTask, changed: false };
  }

  const convId = String(
    payload.task?.conversation_id || payload.conversation_id || payload.session_id || "desktop"
  ).trim();
  const existingList = tasksByConversation[convId] || [];
  const existing = existingList.find((t) => t.task_id === taskId);

  const nextStateRaw = payload.task?.state || inferStateFromEvent(payload.event, payload.legacy_event);
  const nextState = String(nextStateRaw).toLowerCase();

  // Enforce terminal lock: never revert a finished/cancelled task back to active
  if (existing && isTerminalTaskState(existing.state) && !isTerminalTaskState(nextState)) {
    return { tasksByConversation, seenEventIds, seenSeqByTask, changed: false };
  }
  // Enforce cancelling monotonic guard: cancelling only transitions to cancelled (or cancelling)
  if (
    existing &&
    String(existing.state).toLowerCase() === "cancelling" &&
    nextState !== "cancelled" &&
    nextState !== "cancelling"
  ) {
    return { tasksByConversation, seenEventIds, seenSeqByTask, changed: false };
  }

  const baseSnapshot: TrackedTaskProgress = payload.task
    ? payload.task
    : {
        task_id: taskId,
        conversation_id: convId,
        title: existing?.title || payload.message || "Running task",
        description: existing?.description || payload.message || "",
        state: nextState,
        activity: String(payload.activity || existing?.activity || "executing").toLowerCase(),
        current_step_id: payload.step_id ?? existing?.current_step_id ?? null,
        current_step: existing?.current_step ?? null,
        completed_steps: existing?.completed_steps ?? 0,
        total_steps: existing?.total_steps ?? 0,
        known_total: existing?.known_total ?? false,
        progress: existing?.progress ?? null,
        cancellable: !isTerminalTaskState(nextState) && nextState !== "cancelling",
        verification_status: payload.verification_status || existing?.verification_status || "not_applicable",
        verification_summary: existing?.verification_summary ?? "",
        result_references: existing?.result_references || [],
        event_seq: incomingSeq,
        eligible: existing?.eligible ?? true,
        steps: existing?.steps || [],
      };

  const merged = normalizeTaskSnapshot(baseSnapshot, existing, payload.message, incomingSeq, nowMs);
  const filtered = existingList.filter((t) => t.task_id !== taskId);
  const updatedList = sortAndCapTasks([merged, ...filtered]);

  const nextSeenIds = eventId
    ? [...seenEventIds, eventId].slice(-MAX_SEEN_EVENT_IDS)
    : seenEventIds;
  const nextSeqMap =
    incomingSeq > 0 ? { ...seenSeqByTask, [taskId]: incomingSeq } : seenSeqByTask;

  return {
    tasksByConversation: {
      ...tasksByConversation,
      [convId]: updatedList,
    },
    seenEventIds: nextSeenIds,
    seenSeqByTask: nextSeqMap,
    changed: true,
  };
}

export function mergeConversationTaskSnapshots(
  tasksByConversation: Record<string, TrackedTaskProgress[]>,
  seenSeqByTask: Record<string, number>,
  snapshotsByConv: Record<string, Record<string, TrackedTaskProgress> | TrackedTaskProgress[]>,
  nowMs: number = Date.now()
): {
  tasksByConversation: Record<string, TrackedTaskProgress[]>;
  seenSeqByTask: Record<string, number>;
} {
  let nextTasks = { ...tasksByConversation };
  let nextSeqs = { ...seenSeqByTask };

  for (const [rawCid, bucket] of Object.entries(snapshotsByConv)) {
    const cid = rawCid.trim();
    if (!cid || !bucket) continue;
    const incomingItems = Array.isArray(bucket) ? bucket : Object.values(bucket);
    if (!incomingItems.length) continue;

    let currentList = [...(nextTasks[cid] || [])];
    for (const snap of incomingItems) {
      if (!snap || !snap.task_id) continue;
      const existing = currentList.find((t) => t.task_id === snap.task_id);
      const snapSeq = typeof snap.event_seq === "number" ? snap.event_seq : 0;
      const prevSeq = nextSeqs[snap.task_id] ?? 0;

      if (snapSeq > 0 && prevSeq > 0 && snapSeq < prevSeq) {
        continue;
      }
      if (existing && isTerminalTaskState(existing.state) && !isTerminalTaskState(snap.state)) {
        continue;
      }
      if (
        existing &&
        String(existing.state).toLowerCase() === "cancelling" &&
        !["cancelling", "cancelled"].includes(String(snap.state).toLowerCase())
      ) {
        continue;
      }
      const normalized = normalizeTaskSnapshot(snap, existing, snap.last_message, snapSeq, nowMs);
      currentList = currentList.filter((t) => t.task_id !== snap.task_id);
      currentList.unshift(normalized);
      if (snapSeq > prevSeq) {
        nextSeqs = { ...nextSeqs, [snap.task_id]: snapSeq };
      }
    }
    nextTasks = {
      ...nextTasks,
      [cid]: sortAndCapTasks(currentList),
    };
  }

  return { tasksByConversation: nextTasks, seenSeqByTask: nextSeqs };
}

export function isTaskEligibleForProgressCard(task?: TrackedTaskProgress | null): boolean {
  if (!task || !task.task_id) return false;
  if (task.eligible === false) return false;

  const state = String(task.state || "").toLowerCase();
  const alwaysVisibleStates = new Set([
    "waiting_for_approval",
    "recovering",
    "verifying",
    "cancelling",
    "partially_completed",
    "failed",
    "cancelled",
  ]);
  if (alwaysVisibleStates.has(state)) return true;

  if ((task.total_steps ?? 0) <= 1 && task.complexity === "simple") {
    return false;
  }
  return Boolean(
    (task.total_steps ?? 0) >= 2 ||
      task.category === "multi_step" ||
      task.category === "complex_reasoning"
  );
}

export function getPrimaryConversationTask(
  tasks: TrackedTaskProgress[] | undefined | null
): TrackedTaskProgress | null {
  if (!tasks || !tasks.length) return null;
  const eligible = tasks.filter(isTaskEligibleForProgressCard);
  if (!eligible.length) return null;

  const active = eligible.find((t) => isActiveTaskState(t.state));
  if (active) return active;

  // Return latest terminal task so the card can display completion/verification/cancellation
  return eligible[0] || null;
}
