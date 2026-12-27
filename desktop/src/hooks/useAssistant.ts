import { useCallback, useMemo } from "react";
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

const stableUpdatePreferences = (updates: Partial<DesktopPreferences>) =>
  backendClient.updatePreferences(updates);
const stableResolveApproval = (decision: "approve" | "deny") =>
  backendClient.resolveApproval(decision);
const stableResolveTaskApproval = (
  taskId: string | null | undefined,
  approvalId: string | null | undefined,
  decision: "approve" | "deny",
  sessionId?: string
) => backendClient.resolveTaskApproval(taskId, approvalId, decision, sessionId);
const stableCancelTask = (taskId: string, conversationId?: string) =>
  backendClient.cancelTask(taskId, conversationId);
const stableClearError = () => backendClient.acknowledgeError();
const stableRetryConnection = () => backendClient.retryConnection();
const stableSendMessage = (text: string) => backendClient.sendMessage(text);
const stableNewConversation = (temporary = false, opts?: { switchToChatMode?: boolean }) =>
  backendClient.createNewConversation({ temporary, ...opts });
const stableOpenConversation = (cid: string, opts?: { switchToChatMode?: boolean }) =>
  backendClient.openConversation(cid, opts);
const stableSearchConversations = (q: string) => backendClient.loadConversations(q);
const stableRenameConversation = (cid: string, title: string) =>
  backendClient.renameConversation(cid, title);
const stablePinConversation = (cid: string, pinned: boolean) =>
  backendClient.togglePinConversation(cid, pinned);
const stableArchiveConversation = (cid: string, archived: boolean) =>
  backendClient.toggleArchiveConversation(cid, archived);
const stableDeleteConversation = (cid: string) => backendClient.deleteConversation(cid);
const stableExportConversation = (cid: string, fmt: "markdown" | "text") =>
  backendClient.exportConversation(cid, fmt);
const stableSpeakMessage = (msgId: string, text: string) =>
  backendClient.speakMessage(msgId, text);
const stableStopSpeaking = () => backendClient.stopSpeaking();
const stableCaptureScreen = (mode?: "active_window" | "full_display") =>
  backendClient.captureScreenToComposer(mode);
const stableCaptureCamera = () => backendClient.captureCameraToComposer();
const stableSaveCodeFile = (filename: string, content: string) =>
  backendClient.saveCodeFile(filename, content);
const stableSwitchPersonality = (id: string) => backendClient.switchPersonality(id);
const stableToggleMic = (
  action: "start" | "stop" | "mute" | "unmute" | "toggle" | "interrupt" = "toggle",
  handsFree = false
) => backendClient.toggleMic(action, handsFree);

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
  const stableSetInterfaceMode = useCallback(
    (mode: InterfaceMode) => setInterfaceMode(mode),
    [setInterfaceMode]
  );
  return {
    operationalState,
    activeTool,
    taskRunning,
    taskProgress,
    pendingApproval,
    error,
    interfaceMode,
    setInterfaceMode: stableSetInterfaceMode,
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
    updatePreferences: stableUpdatePreferences,
    resolveApproval: stableResolveApproval,
    resolveTaskApproval: stableResolveTaskApproval,
    cancelTask: stableCancelTask,
    clearError: stableClearError,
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
    retryConnection: stableRetryConnection,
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
  const activeTask = useMemo(() => getPrimaryConversationTask(tasks), [tasks]);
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

  const handleSetDraft = useCallback(
    (text: string) => {
      setDraft(activeConversationId, text);
      backendClient.sendDraftSync(activeConversationId, text);
    },
    [activeConversationId, setDraft]
  );
  const handleClearMessages = useCallback(
    () => clearMessages(activeConversationId),
    [activeConversationId, clearMessages]
  );
  const handleCancelRequest = useCallback(
    () => backendClient.cancelActiveRequest(activeConversationId),
    [activeConversationId]
  );
  const handleRegenerateMessage = useCallback(
    (msgId: string) => backendClient.regenerateResponse(activeConversationId, msgId),
    [activeConversationId]
  );
  const handleEditAndResend = useCallback(
    (msgId: string, newContent: string) =>
      backendClient.editAndResendMessage(activeConversationId, msgId, newContent),
    [activeConversationId]
  );
  const handleUploadFile = useCallback(
    (file: File | Blob, name: string) =>
      backendClient.uploadAttachmentFile(file, name, activeConversationId),
    [activeConversationId]
  );
  const handleRemoveAttachment = useCallback(
    (attId: string) => backendClient.removeAttachment(attId, activeConversationId),
    [activeConversationId]
  );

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
    setDraft: handleSetDraft,
    stagedAttachments,
    speakingMessageId,
    open,
    setOpen,
    clearMessages: handleClearMessages,
    sendMessage: stableSendMessage,
    cancelRequest: handleCancelRequest,
    newConversation: stableNewConversation,
    openConversation: stableOpenConversation,
    searchConversations: stableSearchConversations,
    renameConversation: stableRenameConversation,
    pinConversation: stablePinConversation,
    archiveConversation: stableArchiveConversation,
    deleteConversation: stableDeleteConversation,
    exportConversation: stableExportConversation,
    regenerateMessage: handleRegenerateMessage,
    editAndResend: handleEditAndResend,
    speakMessage: stableSpeakMessage,
    stopSpeaking: stableStopSpeaking,
    uploadFile: handleUploadFile,
    removeAttachment: handleRemoveAttachment,
    captureScreen: stableCaptureScreen,
    captureCamera: stableCaptureCamera,
    saveCodeFile: stableSaveCodeFile,
  };
}

export function usePersonality() {
  const personality = useAssistantStore((s) => s.personality);
  const personalities = useAssistantStore((s) => s.personalities);
  return {
    personality,
    personalities,
    switchPersonality: stableSwitchPersonality,
  };
}

export function useAudioState() {
  const mic = useAssistantStore((s) => s.mic);
  return {
    mic,
    subscribeAudioLevels: backendClient.subscribeAudioLevels,
    toggleMic: stableToggleMic,
  };
}
