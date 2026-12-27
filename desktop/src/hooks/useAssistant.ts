import { useAssistantStore } from "../stores/assistantStore";
import { backendClient } from "../services/backendClient";
import { getPrimaryConversationTask } from "../services/taskProgressReducer";
import type {
  AttachmentMeta,
  ChatMessage,
  DesktopPreferences,
  InterfaceMode,
  TrackedTaskProgress,
} from "../types/assistant";

const EMPTY_MESSAGES: ChatMessage[] = [];
const EMPTY_ATTACHMENTS: AttachmentMeta[] = [];
const EMPTY_TASKS: TrackedTaskProgress[] = [];

export function useAssistant() {
  const operationalState = useAssistantStore((s) => s.operationalState);
  const activeTool = useAssistantStore((s) => s.activeTool);
  const taskRunning = useAssistantStore((s) => s.taskRunning);
  const taskProgress = useAssistantStore((s) => s.taskProgress);
  const pendingApproval = useAssistantStore((s) => s.pendingApproval);
  const error = useAssistantStore((s) => s.error);
  const interfaceMode = useAssistantStore((s) => s.interfaceMode);
  const setInterfaceMode = useAssistantStore((s) => s.setInterfaceMode);
  const sidebarOpen = useAssistantStore((s) => s.sidebarOpen);
  const setSidebarOpen = useAssistantStore((s) => s.setSidebarOpen);
  const settingsOpen = useAssistantStore((s) => s.settingsOpen);
  const setSettingsOpen = useAssistantStore((s) => s.setSettingsOpen);
  const starsEnabled = useAssistantStore((s) => s.starsEnabled);
  const setStarsEnabled = useAssistantStore((s) => s.setStarsEnabled);
  const reducedMotionPref = useAssistantStore((s) => s.reducedMotionPref);
  const setReducedMotionPref = useAssistantStore((s) => s.setReducedMotionPref);
  const preferences = useAssistantStore((s) => s.preferences);
  const resolvingApprovalKeys = useAssistantStore((s) => s.resolvingApprovalKeys);
  return {
    operationalState,
    activeTool,
    taskRunning,
    taskProgress,
    pendingApproval,
    error,
    interfaceMode,
    setInterfaceMode: (mode: InterfaceMode) => setInterfaceMode(mode),
    sidebarOpen,
    setSidebarOpen,
    settingsOpen,
    setSettingsOpen,
    starsEnabled,
    setStarsEnabled,
    reducedMotionPref,
    setReducedMotionPref,
    preferences,
    resolvingApprovalKeys,
    updatePreferences: (updates: Partial<DesktopPreferences>) => backendClient.updatePreferences(updates),
    resolveApproval: (decision: "approve" | "deny") => backendClient.resolveApproval(decision),
    resolveTaskApproval: (
      taskId: string | null | undefined,
      approvalId: string | null | undefined,
      decision: "approve" | "deny",
      sessionId?: string
    ) => backendClient.resolveTaskApproval(taskId, approvalId, decision, sessionId),
    cancelTask: (taskId: string, conversationId?: string) =>
      backendClient.cancelTask(taskId, conversationId),
    clearError: () => backendClient.acknowledgeError(),
  };
}

export function useBackend() {
  const connected = useAssistantStore((s) => s.backendConnected);
  const info = useAssistantStore((s) => s.backendInfo);
  const ollama = useAssistantStore((s) => s.ollama);
  return {
    connected,
    info,
    ollama,
    retryConnection: () => backendClient.retryConnection(),
  };
}

export function useConversation() {
  const activeConversationId = useAssistantStore((s) => s.activeConversationId);
  const activeConversationTemporary = useAssistantStore((s) => s.activeConversationTemporary);
  const conversations = useAssistantStore((s) => s.conversations);
  const messages = useAssistantStore(
    (s) => s.messagesByConversation[s.activeConversationId] ?? s.messages ?? EMPTY_MESSAGES
  );
  const tasks = useAssistantStore(
    (s) => s.tasksByConversation[s.activeConversationId] ?? EMPTY_TASKS
  );
  const activeTask = getPrimaryConversationTask(tasks);
  const activeRequestId = useAssistantStore(
    (s) => s.activeRequestsByConversation[s.activeConversationId] ?? null
  );
  const draft = useAssistantStore(
    (s) => s.draftsByConversation[s.activeConversationId] ?? ""
  );
  const stagedAttachments = useAssistantStore(
    (s) => s.stagedAttachmentsByConversation[s.activeConversationId] ?? EMPTY_ATTACHMENTS
  );
  const speakingMessageId = useAssistantStore((s) => s.speakingMessageId);
  const open = useAssistantStore((s) => s.interfaceMode === "chat");
  const setOpen = useAssistantStore((s) => s.setConversationOpen);
  const setDraft = useAssistantStore((s) => s.setDraft);
  const clearMessages = useAssistantStore((s) => s.clearMessages);

  return {
    activeConversationId,
    activeConversationTemporary,
    conversations,
    messages,
    tasks,
    activeTask,
    activeRequestId,
    isStreaming: activeRequestId !== null,
    draft,
    setDraft: (text: string) => {
      setDraft(activeConversationId, text);
      backendClient.sendDraftSync(activeConversationId, text);
    },
    stagedAttachments,
    speakingMessageId,
    open,
    setOpen,
    clearMessages: () => clearMessages(activeConversationId),
    sendMessage: (text: string) => backendClient.sendMessage(text),
    cancelRequest: () => backendClient.cancelActiveRequest(activeConversationId),
    newConversation: (temporary = false, opts?: { switchToChatMode?: boolean }) =>
      backendClient.createNewConversation({ temporary, ...opts }),
    openConversation: (cid: string, opts?: { switchToChatMode?: boolean }) =>
      backendClient.openConversation(cid, opts),
    searchConversations: (q: string) => backendClient.loadConversations(q),
    renameConversation: (cid: string, title: string) => backendClient.renameConversation(cid, title),
    pinConversation: (cid: string, pinned: boolean) => backendClient.togglePinConversation(cid, pinned),
    archiveConversation: (cid: string, archived: boolean) => backendClient.toggleArchiveConversation(cid, archived),
    deleteConversation: (cid: string) => backendClient.deleteConversation(cid),
    exportConversation: (cid: string, fmt: "markdown" | "text") => backendClient.exportConversation(cid, fmt),
    regenerateMessage: (msgId: string) => backendClient.regenerateResponse(activeConversationId, msgId),
    editAndResend: (msgId: string, newContent: string) =>
      backendClient.editAndResendMessage(activeConversationId, msgId, newContent),
    speakMessage: (msgId: string, text: string) => backendClient.speakMessage(msgId, text),
    stopSpeaking: () => backendClient.stopSpeaking(),
    uploadFile: (file: File | Blob, name: string) =>
      backendClient.uploadAttachmentFile(file, name, activeConversationId),
    removeAttachment: (attId: string) => backendClient.removeAttachment(attId, activeConversationId),
    captureScreen: (mode?: "active_window" | "full_display") =>
      backendClient.captureScreenToComposer(mode),
    captureCamera: () => backendClient.captureCameraToComposer(),
    saveCodeFile: (filename: string, content: string) => backendClient.saveCodeFile(filename, content),
  };
}

export function usePersonality() {
  const personality = useAssistantStore((s) => s.personality);
  const personalities = useAssistantStore((s) => s.personalities);
  return {
    personality,
    personalities,
    switchPersonality: (id: string) => backendClient.switchPersonality(id),
  };
}

export function useAudioState() {
  const mic = useAssistantStore((s) => s.mic);
  return {
    mic,
    subscribeAudioLevels: backendClient.subscribeAudioLevels,
    toggleMic: (
      action: "start" | "stop" | "mute" | "unmute" | "toggle" | "interrupt" = "toggle",
      handsFree = false
    ) => backendClient.toggleMic(action, handsFree),
  };
}
