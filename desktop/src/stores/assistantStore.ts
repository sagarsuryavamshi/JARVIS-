import { invoke } from "@tauri-apps/api/core";
import { create } from "zustand";
import {
  applyTaskProgressEvent,
  isBusyOperationalState,
  mergeConversationTaskSnapshots,
} from "../services/taskProgressReducer";
import { applyThemeToDocument, isLightThemeId, type ResolvedThemeId } from "../theme/themeEngine";
import type {
  AgentToolEvent,
  AttachmentMeta,
  BackendConnectionInfo,
  ChatMessage,
  ConversationSummary,
  DashboardTab,
  DesktopPreferences,
  FullAppSettings,
  InterfaceMode,
  MicState,
  OllamaState,
  OperationalState,
  PendingApproval,
  PersonalityProfileSummary,
  ReducedMotionPreference,
  SearchSourceItem,
  SettingsCategoryId,
  SettingsRuntimeInfo,
  TaskProgressEnvelopePayload,
  TrackedTaskProgress,
} from "../types/assistant";

const STARS_STORAGE_KEY = "jarvis.desktop.stars";
const REDUCED_STORAGE_KEY = "jarvis.desktop.reducedMotion";
const PERSONALITY_STORAGE_KEY = "jarvis.desktop.lastPersonality";
const THEME_STORAGE_KEY = "jarvis.desktop.theme";

const BUILTIN_PROFILES: Record<string, PersonalityProfileSummary> = {
  jarvis: {
    id: "jarvis",
    assistant_name: "J.A.R.V.I.S.",
    address_user_as: "Sir",
    wake_phrase: "Hey Jarvis",
    ui_accent: "#38BDF8",
    voice: "bm_george",
  },
  friday: {
    id: "friday",
    assistant_name: "FRIDAY",
    address_user_as: "Boss",
    wake_phrase: "Hey Friday",
    ui_accent: "#F472B6",
    voice: "af_heart",
  },
};

function loadInitialPersonality(): PersonalityProfileSummary {
  try {
    const saved = window.localStorage.getItem(PERSONALITY_STORAGE_KEY)?.toLowerCase();
    if (saved && BUILTIN_PROFILES[saved]) {
      return BUILTIN_PROFILES[saved];
    }
  } catch {
    // Ignore storage read failure
  }
  return BUILTIN_PROFILES.jarvis;
}

function savePersonalityPref(id: string): void {
  try {
    window.localStorage.setItem(PERSONALITY_STORAGE_KEY, id.toLowerCase());
  } catch {
    // Ignore storage write failure
  }
}

function loadStarsPref(): boolean {
  try {
    const raw = window.localStorage.getItem(STARS_STORAGE_KEY);
    return raw === null ? true : raw === "true";
  } catch {
    return true;
  }
}

function loadReducedPref(): ReducedMotionPreference {
  try {
    const raw = window.localStorage.getItem(REDUCED_STORAGE_KEY);
    if (raw === "reduced" || raw === "full" || raw === "auto") return raw;
  } catch {
    // Ignore storage read failure
  }
  return "auto";
}

interface AssistantStoreState {
  operationalState: OperationalState;
  personality: PersonalityProfileSummary;
  personalities: PersonalityProfileSummary[];
  personalitySeq: number;
  mic: MicState;
  ollama: OllamaState;
  backendInfo: BackendConnectionInfo | null;
  backendConnected: boolean;
  activeRequestId: string | null;
  activeTool: string | null;
  taskRunning: boolean;
  taskProgress: number | null;
  pendingApproval: PendingApproval | null;
  error: string | null;

  // Phase 9.6 dual interface & multi-conversation state
  interfaceMode: InterfaceMode;
  sidebarOpen: boolean;
  settingsOpen: boolean;
  activeDashboard: DashboardTab | null;
  agentEvents: AgentToolEvent[];
  agentTasksVersion: number;
  tasksByConversation: Record<string, TrackedTaskProgress[]>;
  seenTaskEventIds: string[];
  seenTaskSeqs: Record<string, number>;
  resolvingApprovalKeys: Record<string, boolean>;
  activeConversationId: string;
  activeConversationTemporary: boolean;
  sessionId: string;
  conversations: ConversationSummary[];
  messagesByConversation: Record<string, ChatMessage[]>;
  messages: ChatMessage[];
  draftsByConversation: Record<string, string>;
  stagedAttachmentsByConversation: Record<string, AttachmentMeta[]>;
  activeRequestsByConversation: Record<string, string>;
  speakingMessageId: string | null;
  preferences: DesktopPreferences;
  conversationOpen: boolean;

  starsEnabled: boolean;
  reducedMotionPref: ReducedMotionPreference;
  appSettings: FullAppSettings | null;
  settingsRuntime: SettingsRuntimeInfo | null;
  settingsSection: SettingsCategoryId;
  previewSettings: FullAppSettings | null;
  previewOrbState: OperationalState | null;
  resolvedTheme: ResolvedThemeId;
  initialInterfaceModeApplied: boolean;

  setAppSettings: (cfg: FullAppSettings) => void;
  setSettingsRuntime: (rt: SettingsRuntimeInfo) => void;
  setSettingsSection: (cat: SettingsCategoryId) => void;
  setPreviewSettings: (cfg: FullAppSettings | null) => void;
  setPreviewOrbState: (st: OperationalState | null) => void;
  setResolvedTheme: (t: ResolvedThemeId) => void;

  setOperationalState: (state: OperationalState) => void;
  setBackendInfo: (info: BackendConnectionInfo) => void;
  setBackendConnected: (connected: boolean) => void;
  setActiveRequestId: (id: string | null) => void;
  setActiveTool: (tool: string | null) => void;
  setTaskRunning: (running: boolean) => void;
  setTaskProgress: (progress: number | null) => void;
  setPendingApproval: (approval: PendingApproval | null) => void;
  setError: (err: string | null) => void;

  setInterfaceMode: (mode: InterfaceMode) => void;
  setSidebarOpen: (open: boolean) => void;
  setSettingsOpen: (open: boolean) => void;
  setActiveDashboard: (tab: DashboardTab | null) => void;
  addAgentEvent: (ev: AgentToolEvent) => void;
  clearAgentEvents: () => void;
  bumpAgentTasksVersion: () => void;
  applyTaskProgress: (payload: TaskProgressEnvelopePayload) => void;
  hydrateConversationTasks: (
    snapshotsByConv: Record<
      string,
      Record<string, TrackedTaskProgress> | TrackedTaskProgress[]
    >
  ) => void;
  setApprovalResolving: (key: string, busy: boolean) => void;
  markTaskCancellingOptimistic: (conversationId: string, taskId: string) => void;
  setConversationOpen: (open: boolean) => void;
  setStarsEnabled: (enabled: boolean) => void;
  setReducedMotionPref: (pref: ReducedMotionPreference) => void;
  setPreferences: (prefs: DesktopPreferences) => void;

  setActiveConversation: (cid: string, temporary?: boolean) => void;
  setConversations: (items: ConversationSummary[]) => void;
  upsertConversationSummary: (item: ConversationSummary) => void;
  removeConversationLocal: (cid: string) => void;
  setConversationMessages: (cid: string, msgs: ChatMessage[]) => void;
  truncateConversationFrom: (cid: string, messageId: string, inclusive: boolean) => void;
  setDraft: (cid: string, text: string) => void;
  addStagedAttachment: (cid: string, att: AttachmentMeta) => void;
  removeStagedAttachment: (cid: string, attId: string) => void;
  clearStagedAttachments: (cid: string) => void;
  setConversationActiveRequest: (cid: string, reqId: string | null) => void;

  applyBackendSnapshot: (payload: Record<string, unknown>) => void;
  addUserMessage: (
    id: string,
    content: string,
    conversationId?: string,
    attachments?: AttachmentMeta[]
  ) => void;
  appendAssistantChunk: (
    requestId: string,
    speaker: string,
    chunk: string,
    conversationId?: string,
    personalityId?: string,
    messageId?: string
  ) => void;
  finalizeAssistantMessage: (
    requestId: string,
    speaker: string,
    content: string,
    toolsUsed?: string[],
    latencyMs?: number,
    conversationId?: string,
    personalityId?: string,
    messageId?: string,
    sources?: SearchSourceItem[]
  ) => void;
  markMessageStatus: (
    conversationId: string,
    messageId: string,
    updates: Partial<ChatMessage>
  ) => void;
  addTranscript: (
    role: "user" | "assistant",
    speaker: string,
    text: string,
    conversationId?: string,
    personalityId?: string,
    messageId?: string
  ) => void;
  clearMessages: (conversationId?: string) => void;
}

const DEFAULT_PERSONALITY = BUILTIN_PROFILES.jarvis;

function isFloatingViewWindow(): boolean {
  return (
    typeof window !== "undefined" &&
    new URLSearchParams(window.location.search).get("view") === "floating"
  );
}

let lastInvokedFloatingEnabled: boolean | null = null;
let lastInvokedCloseBehavior: boolean | null = null;
let lastInvokedTrayKey = "";
let lastEmittedThemeSyncKey = "";

export const useAssistantStore = create<AssistantStoreState>((set) => ({
  operationalState: "connecting",
  personality: typeof window !== "undefined" ? loadInitialPersonality() : DEFAULT_PERSONALITY,
  personalities: [BUILTIN_PROFILES.jarvis, BUILTIN_PROFILES.friday],
  personalitySeq: 0,
  mic: { enabled: false, active: false, muted: false, wake_word_active: false },
  ollama: { reachable: false, model: "qwen3:8b" },
  backendInfo: null,
  backendConnected: false,
  activeRequestId: null,
  activeTool: null,
  taskRunning: false,
  taskProgress: null,
  pendingApproval: null,
  error: null,

  interfaceMode: "immersive",
  sidebarOpen: false,
  settingsOpen: false,
  activeDashboard: null,
  agentEvents: [],
  agentTasksVersion: 0,
  tasksByConversation: {},
  seenTaskEventIds: [],
  seenTaskSeqs: {},
  resolvingApprovalKeys: {},
  activeConversationId: "desktop",
  activeConversationTemporary: false,
  sessionId: "desktop",
  conversations: [],
  messagesByConversation: {},
  messages: [],
  draftsByConversation: {},
  stagedAttachmentsByConversation: {},
  activeRequestsByConversation: {},
  speakingMessageId: null,
  preferences: {
    restore_last_conversation: true,
    last_conversation_id: "",
    auto_speak_replies: false,
    show_timestamps: false,
  },
  conversationOpen: false,

  starsEnabled: typeof window !== "undefined" ? loadStarsPref() : true,
  reducedMotionPref: typeof window !== "undefined" ? loadReducedPref() : "auto",
  appSettings: null,
  settingsRuntime: null,
  settingsSection: "general",
  previewSettings: null,
  previewOrbState: null,
  initialInterfaceModeApplied: false,
  resolvedTheme:
    typeof window !== "undefined"
      ? applyThemeToDocument(
          (window.localStorage.getItem(THEME_STORAGE_KEY) as
            | "midnight_black"
            | "warm_ivory"
            | "soft_grey"
            | "winter_charcoal"
            | "system") || "midnight_black"
        )
      : "midnight_black",

  setAppSettings: (appSettings) => {
    const resolvedTheme = applyThemeToDocument(appSettings.appearance.theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, appSettings.appearance.theme);
    } catch {
      // ignore storage error
    }
    if (
      typeof window !== "undefined" &&
      "__TAURI_INTERNALS__" in window &&
      !isFloatingViewWindow()
    ) {
      const themeSyncKey = JSON.stringify({
        t: appSettings.appearance.theme,
        a: appSettings.appearance,
        o: appSettings.orb,
        f: appSettings.floating,
      });
      if (themeSyncKey !== lastEmittedThemeSyncKey) {
        lastEmittedThemeSyncKey = themeSyncKey;
        void invoke("emit_sync_event", {
          eventName: "sync-theme-preview",
          payload: { theme: appSettings.appearance.theme, settings: appSettings },
        }).catch(() => {});
      }
      if (lastInvokedFloatingEnabled !== appSettings.floating.enabled) {
        lastInvokedFloatingEnabled = appSettings.floating.enabled;
        void invoke("set_floating_enabled", {
          enabled: appSettings.floating.enabled,
        }).catch(() => {});
      }
      const nextMinToTray = appSettings.general.close_behavior === "minimize_to_tray";
      if (lastInvokedCloseBehavior !== nextMinToTray) {
        lastInvokedCloseBehavior = nextMinToTray;
        void invoke("set_close_behavior", {
          minimizeToTray: nextMinToTray,
        }).catch(() => {});
      }
    }
    const isLight = isLightThemeId(resolvedTheme);
    const starCfg = isLight
      ? appSettings.appearance.light_starlight
      : appSettings.appearance.dark_starlight;
    set((prev) => ({
      appSettings,
      resolvedTheme,
      starsEnabled: starCfg.enabled,
      reducedMotionPref: appSettings.appearance.reduced_motion,
      interfaceMode: prev.initialInterfaceModeApplied
        ? prev.interfaceMode
        : appSettings.chat.default_mode,
      initialInterfaceModeApplied: true,
    }));
  },
  setSettingsRuntime: (settingsRuntime) => set({ settingsRuntime }),
  setSettingsSection: (settingsSection) => set({ settingsSection }),
  setPreviewSettings: (previewSettings) =>
    set((prev) => {
      const targetTheme =
        previewSettings?.appearance.theme || prev.appSettings?.appearance.theme || "midnight_black";
      const resolvedTheme = applyThemeToDocument(targetTheme);
      if (
        typeof window !== "undefined" &&
        "__TAURI_INTERNALS__" in window &&
        !isFloatingViewWindow()
      ) {
        const themeSyncKey = JSON.stringify({
          t: targetTheme,
          p: previewSettings
            ? { a: previewSettings.appearance, o: previewSettings.orb, f: previewSettings.floating }
            : null,
        });
        if (themeSyncKey !== lastEmittedThemeSyncKey) {
          lastEmittedThemeSyncKey = themeSyncKey;
          void invoke("emit_sync_event", {
            eventName: "sync-theme-preview",
            payload: { theme: targetTheme, preview: previewSettings },
          }).catch(() => {});
        }
      }
      return { previewSettings, resolvedTheme };
    }),
  setPreviewOrbState: (previewOrbState) => set({ previewOrbState }),
  setResolvedTheme: (resolvedTheme) => set({ resolvedTheme }),

  setOperationalState: (operationalState) => set({ operationalState }),
  setBackendInfo: (backendInfo) => set({ backendInfo }),
  setBackendConnected: (backendConnected) => set({ backendConnected }),
  setActiveRequestId: (activeRequestId) => set({ activeRequestId }),
  setActiveTool: (activeTool) => set({ activeTool }),
  setTaskRunning: (taskRunning) => set({ taskRunning }),
  setTaskProgress: (taskProgress) => set({ taskProgress }),
  setPendingApproval: (pendingApproval) => set({ pendingApproval }),
  setError: (error) => set({ error }),

  setInterfaceMode: (interfaceMode) =>
    set({ interfaceMode, conversationOpen: interfaceMode === "chat" }),
  setSidebarOpen: (sidebarOpen) => set({ sidebarOpen }),
  setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
  setActiveDashboard: (activeDashboard) => set({ activeDashboard }),
  addAgentEvent: (ev) =>
    set((prev) => ({
      agentEvents: [ev, ...prev.agentEvents].slice(0, 100),
      agentTasksVersion: prev.agentTasksVersion + 1,
    })),
  clearAgentEvents: () => set({ agentEvents: [] }),
  bumpAgentTasksVersion: () =>
    set((prev) => ({ agentTasksVersion: prev.agentTasksVersion + 1 })),
  applyTaskProgress: (payload) =>
    set((prev) => {
      const next = applyTaskProgressEvent(
        prev.tasksByConversation,
        prev.seenTaskEventIds,
        prev.seenTaskSeqs,
        payload
      );
      if (!next.changed) return prev;
      return {
        tasksByConversation: next.tasksByConversation,
        seenTaskEventIds: next.seenEventIds,
        seenTaskSeqs: next.seenSeqByTask,
        agentTasksVersion: prev.agentTasksVersion + 1,
      };
    }),
  hydrateConversationTasks: (snapshotsByConv) =>
    set((prev) => {
      const next = mergeConversationTaskSnapshots(
        prev.tasksByConversation,
        prev.seenTaskSeqs,
        snapshotsByConv
      );
      return {
        tasksByConversation: next.tasksByConversation,
        seenTaskSeqs: next.seenSeqByTask,
      };
    }),
  setApprovalResolving: (key, busy) =>
    set((prev) => {
      const next = { ...prev.resolvingApprovalKeys };
      if (busy) next[key] = true;
      else delete next[key];
      return { resolvingApprovalKeys: next };
    }),
  markTaskCancellingOptimistic: (conversationId, taskId) =>
    set((prev) => {
      const list = prev.tasksByConversation[conversationId] || [];
      if (!list.length) return prev;
      const updated = list.map((t) =>
        t.task_id === taskId && !["completed", "partially_completed", "failed", "cancelled"].includes(String(t.state).toLowerCase())
          ? {
              ...t,
              state: "cancelling",
              activity: "cancelling",
              cancellable: false,
              cancelling: true,
              last_message: "Stopping task...",
            }
          : t
      );
      return {
        tasksByConversation: {
          ...prev.tasksByConversation,
          [conversationId]: updated,
        },
      };
    }),
  setConversationOpen: (open) =>
    set({ conversationOpen: open, interfaceMode: open ? "chat" : "immersive" }),
  setStarsEnabled: (starsEnabled) => {
    try {
      window.localStorage.setItem(STARS_STORAGE_KEY, String(starsEnabled));
    } catch {
      // Ignore storage error
    }
    set({ starsEnabled });
  },
  setReducedMotionPref: (reducedMotionPref) => {
    try {
      window.localStorage.setItem(REDUCED_STORAGE_KEY, reducedMotionPref);
    } catch {
      // Ignore storage error
    }
    set({ reducedMotionPref });
  },
  setPreferences: (preferences) => set({ preferences }),

  setActiveConversation: (cid, temporary = false) =>
    set((prev) => {
      const nextMsgs = prev.messagesByConversation[cid] || [];
      return {
        activeConversationId: cid,
        sessionId: cid,
        activeConversationTemporary: temporary,
        messages: nextMsgs,
        activeRequestId: prev.activeRequestsByConversation[cid] || null,
      };
    }),

  setConversations: (conversations) => set({ conversations }),

  upsertConversationSummary: (item) =>
    set((prev) => {
      if (item.temporary) return prev;
      const idx = prev.conversations.findIndex((c) => c.id === item.id);
      const next =
        idx === -1
          ? [item, ...prev.conversations]
          : prev.conversations.map((c, i) => (i === idx ? item : c));
      next.sort((a, b) => {
        if (a.archived !== b.archived) return a.archived ? 1 : -1;
        if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
        return b.updated_at.localeCompare(a.updated_at);
      });
      return { conversations: next };
    }),

  removeConversationLocal: (cid) =>
    set((prev) => {
      const nextMsgsMap = { ...prev.messagesByConversation };
      delete nextMsgsMap[cid];
      const nextDrafts = { ...prev.draftsByConversation };
      delete nextDrafts[cid];
      const nextAtts = { ...prev.stagedAttachmentsByConversation };
      delete nextAtts[cid];
      const nextReqs = { ...prev.activeRequestsByConversation };
      delete nextReqs[cid];
      return {
        conversations: prev.conversations.filter((c) => c.id !== cid),
        messagesByConversation: nextMsgsMap,
        draftsByConversation: nextDrafts,
        stagedAttachmentsByConversation: nextAtts,
        activeRequestsByConversation: nextReqs,
      };
    }),

  setConversationMessages: (cid, msgs) =>
    set((prev) => {
      const nextMap = { ...prev.messagesByConversation, [cid]: msgs };
      return {
        messagesByConversation: nextMap,
        messages: prev.activeConversationId === cid ? msgs : prev.messages,
      };
    }),

  truncateConversationFrom: (cid, messageId, inclusive) =>
    set((prev) => {
      const list = prev.messagesByConversation[cid] || [];
      const idx = list.findIndex((m) => m.id === messageId);
      if (idx === -1) return prev;
      const cut = list.slice(0, inclusive ? idx : idx + 1);
      return {
        messagesByConversation: { ...prev.messagesByConversation, [cid]: cut },
        messages: prev.activeConversationId === cid ? cut : prev.messages,
      };
    }),

  setDraft: (cid, text) =>
    set((prev) => ({
      draftsByConversation: { ...prev.draftsByConversation, [cid]: text },
    })),

  addStagedAttachment: (cid, att) =>
    set((prev) => {
      const cur = prev.stagedAttachmentsByConversation[cid] || [];
      return {
        stagedAttachmentsByConversation: {
          ...prev.stagedAttachmentsByConversation,
          [cid]: [...cur, att],
        },
      };
    }),

  removeStagedAttachment: (cid, attId) =>
    set((prev) => {
      const cur = prev.stagedAttachmentsByConversation[cid] || [];
      return {
        stagedAttachmentsByConversation: {
          ...prev.stagedAttachmentsByConversation,
          [cid]: cur.filter((a) => a.id !== attId),
        },
      };
    }),

  clearStagedAttachments: (cid) =>
    set((prev) => ({
      stagedAttachmentsByConversation: {
        ...prev.stagedAttachmentsByConversation,
        [cid]: [],
      },
    })),

  setConversationActiveRequest: (cid, reqId) =>
    set((prev) => {
      const nextReqs = { ...prev.activeRequestsByConversation };
      if (reqId) nextReqs[cid] = reqId;
      else delete nextReqs[cid];
      return {
        activeRequestsByConversation: nextReqs,
        activeRequestId:
          prev.activeConversationId === cid ? reqId : prev.activeRequestId,
      };
    }),

  applyBackendSnapshot: (payload) =>
    set((prev) => {
      const nextState = (payload.assistant_state as OperationalState) || prev.operationalState;
      const incomingSeq =
        typeof payload.personality_seq === "number" ? payload.personality_seq : prev.personalitySeq;
      const stalePersonality = incomingSeq < prev.personalitySeq;
      const personality =
        !stalePersonality && payload.personality
          ? (payload.personality as PersonalityProfileSummary)
          : prev.personality;
      if (!stalePersonality && payload.personality) {
        savePersonalityPref(personality.id);
      }
      const personalities =
        (payload.personalities as PersonalityProfileSummary[]) || prev.personalities;
      const mic = (payload.mic as MicState) || prev.mic;
      const ollama = (payload.ollama as OllamaState) || prev.ollama;
      const activeTool =
        payload.active_tool !== undefined
          ? (payload.active_tool as string | null)
          : prev.activeTool;
      const taskRunning =
        typeof payload.task_running === "boolean"
          ? payload.task_running
          : isBusyOperationalState(nextState) || Boolean(payload.active_task_id);
      const taskProgress =
        payload.task_progress !== undefined
          ? (typeof payload.task_progress === "number" ? payload.task_progress : null)
          : prev.taskProgress;
      const pendingApproval =
        payload.pending_approval !== undefined
          ? (payload.pending_approval as PendingApproval | null)
          : prev.pendingApproval;
      const rawAllTasks = payload.all_conversation_tasks as
        | Record<string, Record<string, TrackedTaskProgress> | TrackedTaskProgress[]>
        | undefined;
      const rawActiveTasks = payload.conversation_tasks as
        | Record<string, TrackedTaskProgress>
        | TrackedTaskProgress[]
        | undefined;
      const snapSession =
        typeof payload.session_id === "string" && payload.session_id.trim()
          ? payload.session_id.trim()
          : prev.activeConversationId;
      let nextTasksByConv = prev.tasksByConversation;
      let nextTaskSeqs = prev.seenTaskSeqs;
      if (rawAllTasks && typeof rawAllTasks === "object") {
        const merged = mergeConversationTaskSnapshots(nextTasksByConv, nextTaskSeqs, rawAllTasks);
        nextTasksByConv = merged.tasksByConversation;
        nextTaskSeqs = merged.seenSeqByTask;
      } else if (rawActiveTasks && typeof rawActiveTasks === "object") {
        const merged = mergeConversationTaskSnapshots(nextTasksByConv, nextTaskSeqs, {
          [snapSession]: rawActiveTasks,
        });
        nextTasksByConv = merged.tasksByConversation;
        nextTaskSeqs = merged.seenSeqByTask;
      }
      const speakingMessageId =
        payload.speaking_message_id !== undefined
          ? (payload.speaking_message_id as string | null)
          : prev.speakingMessageId;
      const error =
        payload.error !== undefined ? (payload.error as string | null) : prev.error;
      const incomingSettings = payload.desktop_settings as FullAppSettings | undefined;
      let resolvedTheme = prev.resolvedTheme;
      let appSettings = prev.appSettings;
      let interfaceMode = prev.interfaceMode;
      let initialInterfaceModeApplied = prev.initialInterfaceModeApplied;
      if (incomingSettings && !prev.previewSettings) {
        const sameTheme =
          prev.appSettings?.appearance.theme === incomingSettings.appearance.theme;
        appSettings = incomingSettings;
        resolvedTheme = sameTheme
          ? prev.resolvedTheme
          : applyThemeToDocument(incomingSettings.appearance.theme);
        if (!initialInterfaceModeApplied) {
          interfaceMode = incomingSettings.chat.default_mode;
          initialInterfaceModeApplied = true;
        }
        if (!sameTheme) {
          try {
            window.localStorage.setItem(THEME_STORAGE_KEY, incomingSettings.appearance.theme);
          } catch {
            // ignore
          }
        }
        if (
          typeof window !== "undefined" &&
          "__TAURI_INTERNALS__" in window &&
          !isFloatingViewWindow()
        ) {
          if (lastInvokedFloatingEnabled !== incomingSettings.floating.enabled) {
            lastInvokedFloatingEnabled = incomingSettings.floating.enabled;
            void invoke("set_floating_enabled", {
              enabled: incomingSettings.floating.enabled,
            }).catch(() => {});
          }
          const nextMinToTray = incomingSettings.general.close_behavior === "minimize_to_tray";
          if (lastInvokedCloseBehavior !== nextMinToTray) {
            lastInvokedCloseBehavior = nextMinToTray;
            void invoke("set_close_behavior", {
              minimizeToTray: nextMinToTray,
            }).catch(() => {});
          }
        }
      }

      if (
        typeof window !== "undefined" &&
        "__TAURI_INTERNALS__" in window &&
        !isFloatingViewWindow()
      ) {
        const effCfg = appSettings || prev.appSettings;
        const statusLabel = !prev.backendConnected
          ? "Disconnected"
          : ollama.reachable
          ? `Ready (${ollama.model})`
          : "Ollama Offline";
        const trayFloatingEnabled = effCfg ? effCfg.floating.enabled : true;
        const trayKey = `${personality.assistant_name}|${personality.id}|${statusLabel}|${mic.active}|${mic.muted}|${trayFloatingEnabled}`;
        if (trayKey !== lastInvokedTrayKey) {
          lastInvokedTrayKey = trayKey;
          void invoke("sync_tray_state", {
            personalityName: personality.assistant_name,
            personalityId: personality.id,
            statusLabel,
            micActive: mic.active,
            micMuted: mic.muted,
            floatingEnabled: trayFloatingEnabled,
          }).catch(() => {});
        }
      }

      return {
        operationalState: prev.backendConnected ? nextState : prev.operationalState,
        personality,
        personalities,
        personalitySeq: stalePersonality ? prev.personalitySeq : incomingSeq,
        mic,
        ollama,
        activeTool,
        taskRunning,
        taskProgress,
        pendingApproval,
        speakingMessageId,
        error,
        appSettings,
        resolvedTheme,
        interfaceMode,
        initialInterfaceModeApplied,
        tasksByConversation: nextTasksByConv,
        seenTaskSeqs: nextTaskSeqs,
      };
    }),

  addUserMessage: (id, content, conversationId, attachments) =>
    set((prev) => {
      const cid = conversationId || prev.activeConversationId;
      const list = prev.messagesByConversation[cid] || [];
      if (list.some((m) => m.id === id)) {
        return prev;
      }
      const updated = [
        ...list,
        {
          id,
          conversationId: cid,
          role: "user" as const,
          speaker: "You",
          personalityId: prev.personality.id,
          content,
          timestamp: new Date().toISOString(),
          attachments: attachments && attachments.length > 0 ? attachments : undefined,
        },
      ];
      return {
        messagesByConversation: { ...prev.messagesByConversation, [cid]: updated },
        messages: prev.activeConversationId === cid ? updated : prev.messages,
      };
    }),

  appendAssistantChunk: (requestId, speaker, chunk, conversationId, personalityId, messageId) =>
    set((prev) => {
      const cid = conversationId || prev.activeConversationId;
      const targetId = messageId || `assistant-${requestId}`;
      const list = prev.messagesByConversation[cid] || [];
      const idx = list.findIndex((m) => m.id === targetId);
      let updated: ChatMessage[];
      if (idx === -1) {
        updated = [
          ...list,
          {
            id: targetId,
            conversationId: cid,
            role: "assistant",
            speaker,
            personalityId: personalityId || prev.personality.id,
            content: chunk,
            timestamp: new Date().toISOString(),
            streaming: true,
          },
        ];
      } else {
        updated = list.slice();
        updated[idx] = {
          ...updated[idx],
          speaker,
          personalityId: personalityId || updated[idx].personalityId,
          content: updated[idx].content + chunk,
          streaming: true,
        };
      }
      return {
        messagesByConversation: { ...prev.messagesByConversation, [cid]: updated },
        messages: prev.activeConversationId === cid ? updated : prev.messages,
      };
    }),

  finalizeAssistantMessage: (
    requestId,
    speaker,
    content,
    toolsUsed,
    latencyMs,
    conversationId,
    personalityId,
    messageId,
    sources
  ) =>
    set((prev) => {
      const cid = conversationId || prev.activeConversationId;
      const targetId = messageId || `assistant-${requestId}`;
      const list = prev.messagesByConversation[cid] || [];
      const idx = list.findIndex((m) => m.id === targetId);
      const cleanSources = sources && sources.length > 0 ? sources : undefined;
      let updated: ChatMessage[];
      if (idx === -1) {
        updated = [
          ...list,
          {
            id: targetId,
            conversationId: cid,
            role: "assistant",
            speaker,
            personalityId: personalityId || prev.personality.id,
            content,
            timestamp: new Date().toISOString(),
            streaming: false,
            toolsUsed,
            sources: cleanSources,
            latencyMs,
          },
        ];
      } else {
        updated = list.slice();
        updated[idx] = {
          ...updated[idx],
          speaker,
          personalityId: personalityId || updated[idx].personalityId,
          content: content || updated[idx].content,
          streaming: false,
          toolsUsed,
          sources: cleanSources || updated[idx].sources,
          latencyMs,
        };
      }
      const nextReqs = { ...prev.activeRequestsByConversation };
      delete nextReqs[cid];
      return {
        activeRequestsByConversation: nextReqs,
        activeRequestId: prev.activeConversationId === cid ? null : prev.activeRequestId,
        messagesByConversation: { ...prev.messagesByConversation, [cid]: updated },
        messages: prev.activeConversationId === cid ? updated : prev.messages,
      };
    }),

  markMessageStatus: (cid, messageId, updates) =>
    set((prev) => {
      const list = prev.messagesByConversation[cid] || [];
      const idx = list.findIndex((m) => m.id === messageId);
      if (idx === -1) return prev;
      const updated = list.slice();
      updated[idx] = { ...updated[idx], ...updates, streaming: false };
      return {
        messagesByConversation: { ...prev.messagesByConversation, [cid]: updated },
        messages: prev.activeConversationId === cid ? updated : prev.messages,
      };
    }),

  addTranscript: (role, speaker, text, conversationId, personalityId, messageId) =>
    set((prev) => {
      const cid = conversationId || prev.activeConversationId;
      const list = prev.messagesByConversation[cid] || [];
      const mid = messageId || `voice-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      if (list.some((m) => m.id === mid)) {
        return prev;
      }
      const updated = [
        ...list,
        {
          id: mid,
          conversationId: cid,
          role,
          speaker,
          personalityId: personalityId || prev.personality.id,
          content: text,
          timestamp: new Date().toISOString(),
        },
      ];
      return {
        messagesByConversation: { ...prev.messagesByConversation, [cid]: updated },
        messages: prev.activeConversationId === cid ? updated : prev.messages,
      };
    }),

  clearMessages: (conversationId) =>
    set((prev) => {
      const cid = conversationId || prev.activeConversationId;
      return {
        messagesByConversation: { ...prev.messagesByConversation, [cid]: [] },
        messages: prev.activeConversationId === cid ? [] : prev.messages,
      };
    }),
}));
