import {
  applyTaskProgressEvent,
  getPrimaryConversationTask,
  isBusyOperationalState,
  isTaskEligibleForProgressCard,
  mapOperationalToOrbState,
  mergeConversationTaskSnapshots,
} from "./taskProgressReducer";
import { THEME_PALETTES } from "../theme/themeEngine";
import type { TaskProgressEnvelopePayload, TrackedTaskProgress } from "../types/assistant";

function assertEq<T>(actual: T, expected: T, label = ""): void {
  if (actual !== expected) {
    throw new Error(`Assertion failed${label ? ` (${label})` : ""}: expected ${String(expected)}, got ${String(actual)}`);
  }
}

function assertNotEq<T>(actual: T, unexpected: T, label = ""): void {
  if (actual === unexpected) {
    throw new Error(`Assertion failed${label ? ` (${label})` : ""}: did not expect ${String(unexpected)}`);
  }
}

function assertOk(cond: unknown, label = ""): void {
  if (!cond) {
    throw new Error(`Assertion failed${label ? ` (${label})` : ""}: condition is falsy`);
  }
}

function makeSnapshot(overrides: Partial<TrackedTaskProgress> = {}): TrackedTaskProgress {
  return {
    task_id: "task-1",
    conversation_id: "conv-1",
    title: "Research FastAPI and write report",
    description: "Multi-step web research and document export",
    category: "multi_step",
    complexity: "moderate",
    state: "running",
    activity: "researching",
    current_step_id: "s1",
    current_step: "Search FastAPI docs",
    completed_steps: 0,
    total_steps: 2,
    known_total: true,
    progress: 0.25,
    cancellable: true,
    verification_status: "not_applicable",
    verification_summary: "",
    result_references: [],
    event_seq: 1,
    eligible: true,
    steps: [
      { step_id: "s1", title: "Search FastAPI docs", status: "running", verification_status: "not_applicable", activity: "researching" },
      { step_id: "s2", title: "Save report", status: "pending", verification_status: "not_applicable", activity: "generating" },
    ],
    ...overrides,
  };
}

// 1. Sequence ordering, event_id deduplication & out-of-order rejection
{
  let tasks: Record<string, TrackedTaskProgress[]> = {};
  let seenIds: string[] = [];
  let seqMap: Record<string, number> = {};

  const e1: TaskProgressEnvelopePayload = {
    event_id: "task-1:2",
    seq: 2,
    task_id: "task-1",
    conversation_id: "conv-1",
    event: "step_started",
    message: "Step 1 running",
    task: makeSnapshot({ event_seq: 2, progress: 0.5, completed_steps: 1 }),
  };
  const r1 = applyTaskProgressEvent(tasks, seenIds, seqMap, e1, 1000);
  assertEq(r1.changed, true);
  tasks = r1.tasksByConversation;
  seenIds = r1.seenEventIds;
  seqMap = r1.seenSeqByTask;

  // Duplicate event_id rejected
  const dup = applyTaskProgressEvent(tasks, seenIds, seqMap, e1, 1010);
  assertEq(dup.changed, false);

  // Older seq (1 < 2) rejected
  const stale: TaskProgressEnvelopePayload = {
    event_id: "task-1:1",
    seq: 1,
    task_id: "task-1",
    conversation_id: "conv-1",
    event: "planning_started",
    message: "Stale planning",
    task: makeSnapshot({ state: "planning", event_seq: 1, progress: 0, completed_steps: 0 }),
  };
  const rStale = applyTaskProgressEvent(tasks, seenIds, seqMap, stale, 1020);
  assertEq(rStale.changed, false);
  assertEq(tasks["conv-1"][0].completed_steps, 1);
}

// 2. Terminal lock & cancelling monotonic transition
{
  let tasks: Record<string, TrackedTaskProgress[]> = {
    "conv-1": [makeSnapshot({ state: "cancelling", activity: "cancelling", event_seq: 5 })],
  };
  let seenIds: string[] = [];
  let seqMap: Record<string, number> = { "task-1": 5 };

  // Cancelling cannot revert to running even with higher seq
  const badResume = applyTaskProgressEvent(
    tasks,
    seenIds,
    seqMap,
    {
      event_id: "task-1:6",
      seq: 6,
      task_id: "task-1",
      conversation_id: "conv-1",
      event: "step_started",
      task: makeSnapshot({ state: "running", event_seq: 6 }),
    },
    1050
  );
  assertEq(badResume.changed, false);

  // Cancelling -> cancelled succeeds
  const cancelDone = applyTaskProgressEvent(
    tasks,
    seenIds,
    seqMap,
    {
      event_id: "task-1:7",
      seq: 7,
      task_id: "task-1",
      conversation_id: "conv-1",
      event: "task_cancelled",
      task: makeSnapshot({ state: "cancelled", cancellable: false, event_seq: 7 }),
    },
    1060
  );
  assertEq(cancelDone.changed, true);
  tasks = cancelDone.tasksByConversation;
  seenIds = cancelDone.seenEventIds;
  seqMap = cancelDone.seenSeqByTask;

  // Completed / cancelled terminal task cannot reopen to running
  const reopenAttempt = applyTaskProgressEvent(
    tasks,
    seenIds,
    seqMap,
    {
      event_id: "task-1:8",
      seq: 8,
      task_id: "task-1",
      conversation_id: "conv-1",
      event: "step_started",
      task: makeSnapshot({ state: "running", event_seq: 8 }),
    },
    1070
  );
  assertEq(reopenAttempt.changed, false);
}

// 3. Conversation isolation & reconnect snapshot hydration
{
  const hydrated = mergeConversationTaskSnapshots(
    {},
    {},
    {
      "conv-A": {
        "t-a": makeSnapshot({ task_id: "t-a", conversation_id: "conv-A", title: "Task A" }),
      },
      "conv-B": [
        makeSnapshot({ task_id: "t-b", conversation_id: "conv-B", title: "Task B", state: "completed" }),
      ],
    },
    2000
  );
  assertEq(hydrated.tasksByConversation["conv-A"][0].task_id, "t-a");
  assertEq(hydrated.tasksByConversation["conv-B"][0].task_id, "t-b");
  assertEq(getPrimaryConversationTask(hydrated.tasksByConversation["conv-A"])?.task_id, "t-a");
}

// 4. Progress card eligibility excludes greetings/simple 1-step ops & includes multi-step/approval
{
  const simpleSnap = makeSnapshot({
    task_id: "simple-1",
    category: "direct",
    complexity: "simple",
    total_steps: 1,
    state: "running",
    eligible: true,
  });
  assertEq(isTaskEligibleForProgressCard(simpleSnap), false);

  const simpleApproval = makeSnapshot({
    task_id: "simple-app",
    category: "direct",
    complexity: "simple",
    total_steps: 1,
    state: "waiting_for_approval",
    eligible: true,
  });
  assertEq(isTaskEligibleForProgressCard(simpleApproval), true);
  assertEq(isTaskEligibleForProgressCard(makeSnapshot({ eligible: false })), false);
}

// 5. Orb operational state mapping covers all Phase 11.7 activity states
{
  assertEq(mapOperationalToOrbState("connecting"), "offline");
  assertEq(mapOperationalToOrbState("disconnected"), "offline");
  assertEq(mapOperationalToOrbState("planning"), "planning");
  assertEq(mapOperationalToOrbState("researching"), "researching");
  assertEq(mapOperationalToOrbState("analyzing"), "analyzing");
  assertEq(mapOperationalToOrbState("generating"), "generating");
  assertEq(mapOperationalToOrbState("recovering"), "recovering");
  assertEq(mapOperationalToOrbState("verifying"), "verifying");
  assertEq(mapOperationalToOrbState("cancelling"), "cancelling");
  assertEq(isBusyOperationalState("verifying"), true);
  assertEq(isBusyOperationalState("ready"), false);
}

// 6. Dark & Cream White themes define valid non-empty contrast pairs
{
  for (const id of ["midnight_black", "winter_charcoal", "warm_ivory", "soft_grey"] as const) {
    const pal = THEME_PALETTES[id];
    assertOk(pal.bgMain && pal.surface && pal.textPrimary && pal.textSecondary);
    assertNotEq(pal.surface, pal.textPrimary);
  }
}

console.log("Phase 11.7 frontend reducer tests passed.");
