import { useFloatingStore } from "../floating/floatingStore";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { MeterCallback } from "../graphics/sky/AssistantSky";
import { useAssistantStore } from "../stores/assistantStore";
import type {
  AgentTaskItem,
  AttachmentMeta,
  AudioMetrics,
  BackendConnectionInfo,
  BrowserTabItem,
  ChatMessage,
  ConversationSummary,
  DesktopEnvelope,
  DesktopPreferences,
  FullAppSettings,
  MemoryExportPayload,
  MemoryItem,
  MemoryStats,
  MemoryUiCategory,
  PendingApproval,
  SearchSourceItem,
  SettingsRuntimeInfo,
  TaskProgressEnvelopePayload,
  TrackedTaskProgress,
  VisionAnalysisResult,
  VisionCameraFrameResult,
  VisionCameraInfo,
  VisionScreenCaptureResult,
  VisionStatus,
  VisionWindowInfo,
} from "../types/assistant";

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

function readFileAsBase64(file: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const res = typeof reader.result === "string" ? reader.result : "";
      resolve(res);
    };
    reader.onerror = () => reject(reader.error || new Error("Failed to read file."));
    reader.readAsDataURL(file);
  });
}

class DesktopBackendClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private retries = 0;
  private maxRetries = 12;
  private intentionalClose = false;
  private initialized = false;
  private info: BackendConnectionInfo | null = null;
  private audioListeners = new Set<MeterCallback>();
  private cancelledRequestIds = new Set<string>();
  private lastAudioSeq = 0;
  private conversationsBootstrapped = false;
  private floatingView = false;
  private draftSyncTimer: number | null = null;
  private pendingOpenFetchId: string | null = null;

  readonly subscribeAudioLevels = (callback: MeterCallback): (() => void) => {
    this.audioListeners.add(callback);
    return () => {
      this.audioListeners.delete(callback);
    };
  };

  private emitAudioLevels(
    mic: number,
    playback: number,
    brightness = 0,
    metrics?: AudioMetrics
  ): void {
    for (const cb of this.audioListeners) {
      try {
        cb(mic, playback, brightness, metrics);
      } catch {
        // Keep meter callback isolated
      }
    }
  }

  private resetAudioLevels(): void {
    this.lastAudioSeq = 0;
    this.emitAudioLevels(0, 0, 0, {
      mic: 0,
      playback: 0,
      brightness: 0,
      rms: 0,
      peak: 0,
      low: 0,
      mid: 0,
      high: 0,
      speech: 0,
      silence_ms: 0,
      delta: 0,
      source: "idle",
      seq: 0,
    });
  }

  private markCancelledRequest(reqId: string): void {
    this.cancelledRequestIds.add(reqId);
    if (this.cancelledRequestIds.size > 128) {
      const oldest = this.cancelledRequestIds.values().next().value;
      if (oldest !== undefined) this.cancelledRequestIds.delete(oldest);
    }
  }

  private async fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
    if (!this.info) throw new Error("Backend connection info not initialized.");
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      ...(init?.headers as Record<string, string> | undefined),
    };
    if (this.info.token) {
      headers["X-Jarvis-Token"] = this.info.token;
    }
    const resp = await fetch(`${this.info.url}${path}`, {
      ...init,
      headers,
    });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const body = (await resp.json()) as { detail?: string };
        if (body.detail) detail = body.detail;
      } catch {
        // ignore parse failure
      }
      throw new Error(detail);
    }
    return (await resp.json()) as T;
  }

  private beforeUnloadHandler: (() => void) | null = null;

  async init(opts?: { floatingView?: boolean }): Promise<void> {
    if (opts?.floatingView !== undefined) {
      this.floatingView = Boolean(opts.floatingView);
    }
    if (this.initialized) return;
    this.initialized = true;
    this.intentionalClose = false;

    if (typeof window !== "undefined" && !this.beforeUnloadHandler) {
      this.beforeUnloadHandler = () => {
        this.dispose();
      };
      window.addEventListener("beforeunload", this.beforeUnloadHandler);
    }

    const store = useAssistantStore.getState();
    store.setOperationalState("connecting");

    if (isTauriRuntime()) {
      await listen<BackendConnectionInfo>("backend-status", (ev) => {
        const nextInfo = ev.payload;
        this.info = nextInfo;
        useAssistantStore.getState().setBackendInfo(nextInfo);
        if (nextInfo.error) {
          useAssistantStore.getState().setError(nextInfo.error);
        }
        if (nextInfo.status === "ready") {
          this.retries = 0;
          this.connectWebSocket();
        } else if (nextInfo.status === "disconnected" || nextInfo.status === "error") {
          useAssistantStore.getState().setBackendConnected(false);
          useAssistantStore.getState().setOperationalState("disconnected");
        }
      });

      const current = await invoke<BackendConnectionInfo>("get_backend_connection");
      this.info = current;
      store.setBackendInfo(current);
      if (current.status === "ready") {
        this.connectWebSocket();
      }
    } else {
      this.info = {
        url: "http://127.0.0.1:8000",
        ws_url: "ws://127.0.0.1:8000/ws/desktop",
        token: "",
        status: "ready",
        port: 8000,
        python_path: "",
        pid: null,
        error: null,
      };
      store.setBackendInfo(this.info);
      this.connectWebSocket();
    }
  }

  private async bootstrapConversations(): Promise<void> {
    if (this.conversationsBootstrapped) return;
    this.conversationsBootstrapped = true;
    try {
      const [prefs, listRes] = await Promise.all([
        this.fetchJson<DesktopPreferences>("/desktop/preferences"),
        this.fetchJson<{ conversations: ConversationSummary[] }>("/desktop/conversations"),
      ]);
      const store = useAssistantStore.getState();
      store.setPreferences(prefs);
      store.setConversations(listRes.conversations);
      const currentCid = store.activeConversationId;
      const targetCid =
        currentCid &&
        currentCid !== "desktop" &&
        listRes.conversations.some((c) => c.id === currentCid)
          ? currentCid
          : prefs.restore_last_conversation &&
            prefs.last_conversation_id &&
            listRes.conversations.some((c) => c.id === prefs.last_conversation_id && !c.archived)
          ? prefs.last_conversation_id
          : null;
      if (targetCid) {
        const defaultMode =
          useAssistantStore.getState().appSettings?.chat.default_mode ?? "immersive";
        await this.openConversation(targetCid, {
          switchToChatMode: !this.floatingView && defaultMode === "chat",
          activate: !this.floatingView,
        });
      }
    } catch {
      // Non-fatal if REST endpoint isn't available in older harness
    }
  }

  private connectWebSocket(): void {
    if (!this.info) return;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    const tokenParam = this.info.token ? `?token=${encodeURIComponent(this.info.token)}` : "";
    const url = `${this.info.ws_url}${tokenParam}`;
    const socket = new WebSocket(url);
    this.ws = socket;

    socket.onopen = () => {
      this.retries = 0;
      const store = useAssistantStore.getState();
      store.setBackendConnected(true);
      store.setError(null);
      store.setOperationalState("ready");
      this.sendEnvelope("health_check", {});
      void this.loadFullSettings().finally(() => {
        void this.bootstrapConversations();
      });
    };

    socket.onmessage = (msg) => {
      try {
        const env = JSON.parse(msg.data) as DesktopEnvelope;
        this.handleEnvelope(env);
      } catch {
        // Ignore malformed non-JSON frame
      }
    };

    socket.onerror = () => {
      if (this.ws !== socket) return;
      useAssistantStore.getState().setError("WebSocket connection error.");
    };

    socket.onclose = () => {
      if (this.ws !== socket) return;
      this.ws = null;
      this.resetAudioLevels();
      const store = useAssistantStore.getState();
      store.setBackendConnected(false);
      store.setActiveRequestId(null);
      store.setTaskRunning(false);
      store.setPendingApproval(null);
      store.setTaskProgress(null);
      if (!this.intentionalClose) {
        store.setOperationalState("disconnected");
        this.scheduleReconnect();
      }
    };
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || this.retries >= this.maxRetries) {
      if (this.retries >= this.maxRetries) {
        this.maybeNotify(
          "backend_disconnected",
          "JARVIS Backend Disconnected",
          "Unable to reconnect automatically. Click Retry or Restart Backend in Developer settings."
        );
      }
      return;
    }
    this.retries += 1;
    const delayMs = Math.min(8000, Math.round(500 * Math.pow(2, this.retries - 1)));
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connectWebSocket();
    }, delayMs);
  }

  private maybeNotify(
    category:
      | "task_completed"
      | "task_failed"
      | "permission_required"
      | "backend_disconnected"
      | "timer_completed",
    title: string,
    body: string
  ): void {
    if (this.floatingView || typeof window === "undefined" || !("__TAURI_INTERNALS__" in window)) {
      return;
    }
    const store = useAssistantStore.getState();
    const notifCfg = store.appSettings?.notifications;
    if (notifCfg && (!notifCfg.enabled || !notifCfg[category])) {
      return;
    }
    // Suppress duplicate desktop notifications when the main window is focused and visible
    const isWindowVisibleAndFocused =
      typeof document !== "undefined" && document.visibilityState === "visible" && document.hasFocus();
    if (isWindowVisibleAndFocused && category !== "timer_completed" && category !== "backend_disconnected") {
      return;
    }
    void invoke("send_native_notification", { title, body }).catch(() => {});
  }

  async triggerSystemWakeRecovery(): Promise<void> {
    const store = useAssistantStore.getState();
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.retries = 0;
      await this.retryConnection();
    }
    try {
      const res = await this.fetchJson<{
        ok: boolean;
        ollama_reachable: boolean;
        recovered_mic: boolean;
      }>("/desktop/system/wake", { method: "POST" });
      if (!res.ollama_reachable && store.ollama.reachable) {
        this.sendEnvelope("health_check", {});
      }
    } catch {
      // Non-fatal if still reconnecting
    }
  }

  private handleEnvelope(env: DesktopEnvelope): void {
    if (env.event_type === "audio_level") {
      const seq = typeof env.payload.seq === "number" ? env.payload.seq : 0;
      const source =
        env.payload.source === "mic" || env.payload.source === "tts" || env.payload.source === "idle"
          ? env.payload.source
          : undefined;
      if (seq > 0 && seq < this.lastAudioSeq && source !== "idle") {
        return;
      }
      if (seq > 0) {
        this.lastAudioSeq = seq;
      } else if (source === "idle") {
        this.lastAudioSeq = 0;
      }
      const mic = Number(env.payload.mic) || 0;
      const playback = Number(env.payload.playback) || 0;
      const brightness = Number(env.payload.brightness) || 0;
      const metrics: AudioMetrics = {
        mic,
        playback,
        brightness,
        rms: typeof env.payload.rms === "number" ? env.payload.rms : Math.max(mic, playback),
        peak: typeof env.payload.peak === "number" ? env.payload.peak : Math.max(mic, playback),
        low: typeof env.payload.low === "number" ? env.payload.low : undefined,
        mid: typeof env.payload.mid === "number" ? env.payload.mid : undefined,
        high: typeof env.payload.high === "number" ? env.payload.high : brightness,
        speech: typeof env.payload.speech === "number" ? env.payload.speech : undefined,
        silence_ms: typeof env.payload.silence_ms === "number" ? env.payload.silence_ms : undefined,
        delta: typeof env.payload.delta === "number" ? env.payload.delta : undefined,
        source,
        seq,
      };
      this.emitAudioLevels(mic, playback, brightness, metrics);
      return;
    }

    const store = useAssistantStore.getState();
    const reqId = env.request_id || undefined;
    const convId =
      typeof env.payload.conversation_id === "string"
        ? env.payload.conversation_id
        : typeof env.payload.session_id === "string"
        ? env.payload.session_id
        : store.activeConversationId;

    if (
      reqId &&
      this.cancelledRequestIds.has(reqId) &&
      (env.event_type === "chat_chunk" || env.event_type === "chat_done" || env.event_type === "tool_event")
    ) {
      return;
    }

    switch (env.event_type) {
      case "state_update":
      case "pong": {
        store.applyBackendSnapshot(env.payload);
        const state = env.payload.assistant_state;
        if (state !== "listening" && state !== "speaking") {
          this.resetAudioLevels();
        }
        break;
      }
      case "conversation_updated": {
        store.upsertConversationSummary(env.payload as unknown as ConversationSummary);
        break;
      }
      case "conversation_selected": {
        const nextCid = typeof env.payload.conversation_id === "string" ? env.payload.conversation_id : "";
        const isTemp = Boolean(env.payload.temporary);
        if (nextCid && nextCid !== store.activeConversationId) {
          if (isTemp) {
            store.setActiveConversation(nextCid, true);
          } else if (this.pendingOpenFetchId !== nextCid) {
            this.pendingOpenFetchId = nextCid;
            void this.openConversation(nextCid, {
              switchToChatMode: false,
              activate: false,
            }).finally(() => {
              if (this.pendingOpenFetchId === nextCid) this.pendingOpenFetchId = null;
            });
          }
        }
        break;
      }
      case "conversation_message_added": {
        const msgId = typeof env.payload.message_id === "string" ? env.payload.message_id : "";
        const content = String(env.payload.content || "");
        const atts = Array.isArray(env.payload.attachments)
          ? (env.payload.attachments as AttachmentMeta[])
          : undefined;
        if (msgId) {
          store.addUserMessage(msgId, content, convId, atts);
          if (reqId) {
            store.setConversationActiveRequest(convId, reqId);
          }
        }
        break;
      }
      case "draft_sync": {
        const nextDraft = typeof env.payload.draft === "string" ? env.payload.draft : "";
        if ((store.draftsByConversation[convId] ?? "") !== nextDraft) {
          store.setDraft(convId, nextDraft);
        }
        break;
      }
      case "chat_chunk": {
        const chunkReqId = reqId || "stream";
        const expectedReq = store.activeRequestsByConversation[convId];
        if (expectedReq && reqId && reqId !== expectedReq) {
          return;
        }
        const content = String(env.payload.content || "");
        const speaker = String(env.payload.assistant_name || store.personality.assistant_name);
        const pid = typeof env.payload.personality_id === "string" ? env.payload.personality_id : undefined;
        const msgId = typeof env.payload.message_id === "string" ? env.payload.message_id : undefined;
        if (content) {
          store.appendAssistantChunk(chunkReqId, speaker, content, convId, pid, msgId);
        }
        break;
      }
      case "chat_done": {
        const doneReqId = reqId || "stream";
        const expectedReq = store.activeRequestsByConversation[convId];
        if (expectedReq && reqId && reqId !== expectedReq) {
          return;
        }
        const content = String(env.payload.content || "");
        const speaker = String(env.payload.assistant_name || store.personality.assistant_name);
        const pid = typeof env.payload.personality_id === "string" ? env.payload.personality_id : undefined;
        const msgId = typeof env.payload.message_id === "string" ? env.payload.message_id : undefined;
        const tools = (env.payload.tools_used as string[]) || [];
        const sources = Array.isArray(env.payload.sources)
          ? (env.payload.sources as SearchSourceItem[])
          : undefined;
        const ms = typeof env.payload.total_duration_ms === "number" ? env.payload.total_duration_ms : undefined;
        store.finalizeAssistantMessage(doneReqId, speaker, content, tools, ms, convId, pid, msgId, sources);
        const shouldSpeak =
          !env.payload.spoken &&
          (store.preferences.auto_speak_replies ||
            Boolean(store.appSettings?.voice.auto_speak_replies) ||
            Boolean(store.appSettings?.voice.speak_typed_replies));
        if (shouldSpeak && content.trim() && !store.mic.muted) {
          this.speakMessage(msgId || `assistant-${doneReqId}`, content);
        }
        break;
      }
      case "transcript": {
        const role = env.payload.role === "user" ? "user" : "assistant";
        const speaker = String(env.payload.speaker || (role === "user" ? "You" : store.personality.assistant_name));
        const text = String(env.payload.text || "");
        const pid = typeof env.payload.personality_id === "string" ? env.payload.personality_id : undefined;
        const msgId = typeof env.payload.message_id === "string" ? env.payload.message_id : undefined;
        if (text) {
          store.addTranscript(role, speaker, text, convId, pid, msgId);
        }
        break;
      }
      case "task_progress": {
        const progressPayload = env.payload as unknown as TaskProgressEnvelopePayload;
        store.applyTaskProgress(progressPayload);
        break;
      }
      case "tool_event": {
        const msg = String(env.payload.message || "");
        if (msg) {
          store.setActiveTool(msg);
        }
        const p = env.payload.progress;
        store.setTaskProgress(typeof p === "number" && Number.isFinite(p) ? p : null);
        store.addAgentEvent({
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          task_id: typeof env.payload.task_id === "string" ? env.payload.task_id : null,
          step_id: typeof env.payload.step_id === "string" ? env.payload.step_id : null,
          state: typeof env.payload.state === "string" ? env.payload.state : null,
          event: typeof env.payload.event === "string" ? env.payload.event : null,
          message: msg || String(env.payload.event || "Task update"),
          progress: typeof p === "number" && Number.isFinite(p) ? p : null,
          timestamp: env.timestamp || new Date().toISOString(),
        });
        const evState = typeof env.payload.state === "string" ? env.payload.state.toLowerCase() : "";
        if (evState === "completed") {
          this.maybeNotify(
            "task_completed",
            "JARVIS Task Completed",
            "Your requested task finished."
          );
        } else if (evState === "failed") {
          this.maybeNotify(
            "task_failed",
            "JARVIS Task Failed",
            "A requested task encountered an error."
          );
        }
        break;
      }
      case "timer_completed": {
        const label = String(env.payload?.kind || "Timer");
        this.maybeNotify("timer_completed", `${label} Finished`, "Your requested timer has completed.");
        break;
      }
      case "approval_required": {
        store.setPendingApproval(env.payload as unknown as PendingApproval);
        store.setOperationalState("approval");
        store.bumpAgentTasksVersion();
        this.maybeNotify(
          "permission_required",
          "Approval Required",
          "JARVIS is waiting for your authorization."
        );
        break;
      }
      case "request_cancelled": {
        if (reqId) {
          this.markCancelledRequest(reqId);
          store.markMessageStatus(convId, `assistant-${reqId}`, { stopped: true });
        }
        this.resetAudioLevels();
        store.setConversationActiveRequest(convId, null);
        store.setActiveTool(null);
        store.setTaskRunning(false);
        store.setTaskProgress(null);
        store.setPendingApproval(null);
        if (env.payload && Object.keys(env.payload).length > 0) {
          store.applyBackendSnapshot(env.payload);
        } else {
          store.setOperationalState(store.mic.muted ? "muted" : "ready");
        }
        break;
      }
      case "error": {
        this.resetAudioLevels();
        if (reqId) {
          store.markMessageStatus(convId, `assistant-${reqId}`, {
            error: env.error || "Unknown backend error.",
          });
        }
        store.setConversationActiveRequest(convId, null);
        store.setError(env.error || "Unknown backend error.");
        if (!reqId || !this.cancelledRequestIds.has(reqId)) {
          store.setOperationalState("error");
        }
        break;
      }
      case "settings_updated": {
        const cfg = env.payload?.settings as FullAppSettings | undefined;
        if (cfg) {
          store.setAppSettings(cfg);
        }
        break;
      }
      default:
        break;
    }
  }

  sendEnvelope(eventType: string, payload: Record<string, unknown>, requestId?: string): string {
    const id = requestId || `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      useAssistantStore.getState().setError("Not connected to Python backend.");
      return id;
    }
    const env: DesktopEnvelope = {
      event_type: eventType,
      request_id: id,
      timestamp: new Date().toISOString(),
      payload,
    };
    this.ws.send(JSON.stringify(env));
    return id;
  }

  sendMessage(
    message: string,
    opts?: {
      conversationId?: string;
      regenerate?: boolean;
      editMessageId?: string;
      preventSideEffectTools?: boolean;
    }
  ): void {
    const trimmed = message.trim();
    const store = useAssistantStore.getState();
    const cid = opts?.conversationId || store.activeConversationId;
    const staged = opts?.regenerate ? [] : store.stagedAttachmentsByConversation[cid] || [];
    if (!trimmed && staged.length === 0) return;

    const reqId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const userMsgId = `user-${reqId}`;
    const assistantMsgId = `assistant-${reqId}`;
    store.setError(null);
    store.setConversationActiveRequest(cid, reqId);
    if (!this.floatingView) {
      store.setInterfaceMode("chat");
    }

    if (!opts?.regenerate) {
      store.addUserMessage(
        userMsgId,
        trimmed || `Attached ${staged.length} file${staged.length > 1 ? "s" : ""}`,
        cid,
        staged
      );
      store.setDraft(cid, "");
      this.sendDraftSync(cid, "");
      store.clearStagedAttachments(cid);
    }

    this.sendEnvelope(
      "send_message",
      {
        message: trimmed,
        conversation_id: cid,
        session_id: cid,
        user_message_id: userMsgId,
        assistant_message_id: assistantMsgId,
        attachment_ids: staged.map((a) => a.id),
        temporary: store.activeConversationTemporary && cid === store.activeConversationId,
        regenerate: Boolean(opts?.regenerate),
        edit_message_id: opts?.editMessageId || null,
        prevent_side_effect_tools: Boolean(opts?.preventSideEffectTools),
      },
      reqId
    );
  }

  regenerateResponse(conversationId: string, assistantMessageId: string): void {
    const store = useAssistantStore.getState();
    const list = store.messagesByConversation[conversationId] || [];
    const idx = list.findIndex((m) => m.id === assistantMessageId);
    if (idx === -1) return;
    let promptIdx = idx - 1;
    while (promptIdx >= 0 && list[promptIdx].role !== "user") {
      promptIdx -= 1;
    }
    if (promptIdx < 0) return;
    const promptMsg = list[promptIdx];
    const priorTools = (list[idx].toolsUsed || []).length > 0;
    store.truncateConversationFrom(conversationId, assistantMessageId, true);
    this.sendMessage(promptMsg.content, {
      conversationId,
      regenerate: true,
      preventSideEffectTools: priorTools,
    });
  }

  editAndResendMessage(conversationId: string, userMessageId: string, newContent: string): void {
    const trimmed = newContent.trim();
    if (!trimmed) return;
    const store = useAssistantStore.getState();
    store.truncateConversationFrom(conversationId, userMessageId, true);
    this.sendMessage(trimmed, {
      conversationId,
      editMessageId: userMessageId,
    });
  }

  cancelActiveRequest(conversationId?: string): void {
    const store = useAssistantStore.getState();
    const cid = conversationId || store.activeConversationId;
    const reqId = store.activeRequestsByConversation[cid] || store.activeRequestId;
    const cancelId = reqId || `cancel-${Date.now()}`;
    if (reqId) {
      this.markCancelledRequest(reqId);
      store.markMessageStatus(cid, `assistant-${reqId}`, { stopped: true });
    }
    this.resetAudioLevels();
    this.sendEnvelope("cancel_request", { request_id: cancelId, session_id: cid, conversation_id: cid }, cancelId);
    store.setConversationActiveRequest(cid, null);
    store.setActiveTool(null);
    store.setTaskProgress(null);
    store.setPendingApproval(null);
  }

  speakMessage(messageId: string, text: string): void {
    this.sendEnvelope("speak_message", { message_id: messageId, text });
  }

  stopSpeaking(): void {
    this.resetAudioLevels();
    this.sendEnvelope("stop_speaking", {});
  }

  async loadConversations(query = ""): Promise<ConversationSummary[]> {
    const q = query.trim();
    const suffix = q ? `?q=${encodeURIComponent(q)}` : "";
    const res = await this.fetchJson<{ conversations: ConversationSummary[] }>(
      `/desktop/conversations${suffix}`
    );
    useAssistantStore.getState().setConversations(res.conversations);
    return res.conversations;
  }

  sendDraftSync(cid: string, draft: string): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    if (this.draftSyncTimer !== null) {
      window.clearTimeout(this.draftSyncTimer);
    }
    this.draftSyncTimer = window.setTimeout(() => {
      this.draftSyncTimer = null;
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.sendEnvelope("draft_sync", { conversation_id: cid, draft });
      }
    }, 180);
  }

  async createNewConversation(opts?: {
    temporary?: boolean;
    title?: string;
    switchToChatMode?: boolean;
  }): Promise<ConversationSummary | null> {
    const store = useAssistantStore.getState();
    const temporary = Boolean(opts?.temporary);
    const shouldExpand = opts?.switchToChatMode ?? !this.floatingView;
    try {
      const res = await this.fetchJson<{ conversation: ConversationSummary }>("/desktop/conversations", {
        method: "POST",
        body: JSON.stringify({
          temporary,
          title: opts?.title || (temporary ? "Temporary Chat" : "New Chat"),
          personality_id: store.personality.id,
        }),
      });
      const conv = res.conversation;
      if (!temporary) {
        store.upsertConversationSummary(conv);
      }
      store.setConversationMessages(conv.id, []);
      store.setActiveConversation(conv.id, temporary);
      if (shouldExpand) {
        store.setInterfaceMode("chat");
      }
      return conv;
    } catch {
      const cid = `${temporary ? "tmp" : "conv"}-${Date.now()}`;
      store.setActiveConversation(cid, temporary);
      if (shouldExpand) {
        store.setInterfaceMode("chat");
      }
      return null;
    }
  }

  async openConversation(
    cid: string,
    opts?: { switchToChatMode?: boolean; activate?: boolean }
  ): Promise<void> {
    const store = useAssistantStore.getState();
    const activateFlag = opts?.activate !== false;
    const data = await this.fetchJson<{ conversation: ConversationSummary; messages: ChatMessage[] }>(
      `/desktop/conversations/${encodeURIComponent(cid)}?activate=${activateFlag ? "true" : "false"}`
    );
    store.upsertConversationSummary(data.conversation);
    store.setConversationMessages(cid, data.messages);
    store.setActiveConversation(cid, false);
    void this.fetchJson<{ tasks?: TrackedTaskProgress[] }>(
      `/desktop/conversations/${encodeURIComponent(cid)}/tasks`
    )
      .then((res) => {
        if (Array.isArray(res.tasks) && res.tasks.length > 0) {
          useAssistantStore.getState().hydrateConversationTasks({ [cid]: res.tasks });
        }
      })
      .catch(() => {});
    const shouldExpand = opts?.switchToChatMode ?? !this.floatingView;
    if (shouldExpand) {
      store.setInterfaceMode("chat");
    }
  }

  async renameConversation(cid: string, title: string): Promise<void> {
    const res = await this.fetchJson<{ conversation: ConversationSummary }>(
      `/desktop/conversations/${encodeURIComponent(cid)}`,
      { method: "PATCH", body: JSON.stringify({ title }) }
    );
    useAssistantStore.getState().upsertConversationSummary(res.conversation);
  }

  async togglePinConversation(cid: string, pinned: boolean): Promise<void> {
    const res = await this.fetchJson<{ conversation: ConversationSummary }>(
      `/desktop/conversations/${encodeURIComponent(cid)}`,
      { method: "PATCH", body: JSON.stringify({ pinned }) }
    );
    useAssistantStore.getState().upsertConversationSummary(res.conversation);
  }

  async toggleArchiveConversation(cid: string, archived: boolean): Promise<void> {
    const res = await this.fetchJson<{ conversation: ConversationSummary }>(
      `/desktop/conversations/${encodeURIComponent(cid)}`,
      { method: "PATCH", body: JSON.stringify({ archived }) }
    );
    useAssistantStore.getState().upsertConversationSummary(res.conversation);
  }

  async deleteConversation(cid: string): Promise<void> {
    await this.fetchJson<{ deleted: boolean }>(
      `/desktop/conversations/${encodeURIComponent(cid)}`,
      { method: "DELETE" }
    );
    const store = useAssistantStore.getState();
    store.removeConversationLocal(cid);
    if (store.activeConversationId === cid) {
      const next = store.conversations.find((c) => !c.archived && c.id !== cid);
      if (next) {
        await this.openConversation(next.id, { switchToChatMode: store.interfaceMode === "chat" });
      } else {
        await this.createNewConversation({ temporary: false });
      }
    }
  }

  async exportConversation(cid: string, format: "markdown" | "text"): Promise<void> {
    const res = await this.fetchJson<{ filename: string; content: string }>(
      `/desktop/conversations/${encodeURIComponent(cid)}/export?format=${format}`
    );
    await this.saveCodeFile(res.filename, res.content);
  }

  async updatePreferences(updates: Partial<DesktopPreferences>): Promise<void> {
    const next = await this.fetchJson<DesktopPreferences>("/desktop/preferences", {
      method: "PATCH",
      body: JSON.stringify(updates),
    });
    useAssistantStore.getState().setPreferences(next);
  }

  async uploadAttachmentFile(
    file: File | Blob,
    filename: string,
    conversationId?: string
  ): Promise<AttachmentMeta> {
    const store = useAssistantStore.getState();
    const cid = conversationId || store.activeConversationId;
    const temporary = store.activeConversationTemporary && cid === store.activeConversationId;
    const b64 = await readFileAsBase64(file);
    const res = await this.fetchJson<{ attachment: AttachmentMeta }>("/desktop/attachments", {
      method: "POST",
      body: JSON.stringify({
        filename,
        content_base64: b64,
        conversation_id: cid,
        temporary,
      }),
    });
    store.addStagedAttachment(cid, res.attachment);
    store.setInterfaceMode("chat");
    return res.attachment;
  }

  async removeAttachment(attId: string, conversationId?: string): Promise<void> {
    const store = useAssistantStore.getState();
    const cid = conversationId || store.activeConversationId;
    store.removeStagedAttachment(cid, attId);
    try {
      await this.fetchJson(`/desktop/attachments/${encodeURIComponent(attId)}`, { method: "DELETE" });
    } catch {
      // Ignore cleanup error if already gone
    }
  }

  async captureScreenToComposer(
    mode: "active_window" | "full_display" = "active_window"
  ): Promise<AttachmentMeta> {
    const store = useAssistantStore.getState();
    const cid = store.activeConversationId;
    const res = await this.fetchJson<{ attachment: AttachmentMeta }>("/desktop/capture/screen", {
      method: "POST",
      body: JSON.stringify({
        conversation_id: cid,
        temporary: store.activeConversationTemporary,
        mode,
      }),
    });
    store.addStagedAttachment(cid, res.attachment);
    store.setInterfaceMode("chat");
    return res.attachment;
  }

  async captureCameraToComposer(): Promise<AttachmentMeta> {
    const store = useAssistantStore.getState();
    const cid = store.activeConversationId;
    const res = await this.fetchJson<{ attachment: AttachmentMeta }>("/desktop/capture/camera", {
      method: "POST",
      body: JSON.stringify({
        conversation_id: cid,
        temporary: store.activeConversationTemporary,
      }),
    });
    store.addStagedAttachment(cid, res.attachment);
    store.setInterfaceMode("chat");
    return res.attachment;
  }

  async saveCodeFile(filename: string, content: string): Promise<boolean> {
    try {
      const res = await this.fetchJson<{ saved: boolean }>("/desktop/save-file", {
        method: "POST",
        body: JSON.stringify({ filename, content }),
      });
      if (res.saved) return true;
    } catch {
      // Browser-mode download fallback
    }
    if (typeof document !== "undefined") {
      const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      return true;
    }
    return false;
  }

  switchPersonality(personalityId: string): void {
    this.sendEnvelope("switch_personality", { personality_id: personalityId });
  }

  toggleMic(
    action: "start" | "stop" | "mute" | "unmute" | "toggle" | "interrupt" = "toggle",
    handsFree = false
  ): void {
    const cid = useAssistantStore.getState().activeConversationId;
    if (action === "mute" || action === "stop" || action === "interrupt") {
      this.resetAudioLevels();
    }
    this.sendEnvelope("toggle_mic", {
      action,
      session_id: cid,
      hands_free: handsFree,
    });
  }

  resolveApproval(decision: "approve" | "deny"): void {
    const store = useAssistantStore.getState();
    const pending = store.pendingApproval;
    if (!pending) return;
    this.resolveTaskApproval(
      pending.task_id ?? undefined,
      pending.approval_id ?? undefined,
      decision,
      pending.session_id || store.activeConversationId
    );
  }

  resolveTaskApproval(
    taskId: string | null | undefined,
    approvalId: string | null | undefined,
    decision: "approve" | "deny",
    sessionId?: string
  ): void {
    const store = useAssistantStore.getState();
    if (!taskId && !approvalId) return;
    const dedupKey = `${taskId || ""}:${approvalId || ""}`;
    if (store.resolvingApprovalKeys[dedupKey]) return;

    store.setApprovalResolving(dedupKey, true);
    this.sendEnvelope("resolve_approval", {
      decision,
      approval_id: approvalId || null,
      task_id: taskId || null,
      session_id: sessionId || store.activeConversationId,
    });
    if (
      store.pendingApproval &&
      (!approvalId || store.pendingApproval.approval_id === approvalId) &&
      (!taskId || store.pendingApproval.task_id === taskId)
    ) {
      store.setPendingApproval(null);
    }
    window.setTimeout(() => {
      useAssistantStore.getState().setApprovalResolving(dedupKey, false);
    }, 1500);
  }

  cancelTask(taskId: string, conversationId?: string): void {
    const store = useAssistantStore.getState();
    const cid = conversationId || store.activeConversationId;
    store.markTaskCancellingOptimistic(cid, taskId);
    this.sendEnvelope(
      "cancel_request",
      {
        request_id: `cancel-task-${taskId}`,
        task_id: taskId,
        session_id: cid,
        conversation_id: cid,
      },
      `cancel-task-${taskId}`
    );
  }

  acknowledgeError(): void {
    const store = useAssistantStore.getState();
    store.setError(null);
    if (store.backendConnected) {
      this.sendEnvelope("acknowledge_error", {});
      store.setOperationalState(store.mic.muted ? "muted" : "ready");
    } else {
      store.setOperationalState("disconnected");
    }
  }

  async retryConnection(): Promise<void> {
    const store = useAssistantStore.getState();
    store.setError(null);
    store.setOperationalState("connecting");
    this.retries = 0;

    if (isTauriRuntime()) {
      const restarted = await invoke<BackendConnectionInfo>("restart_backend");
      this.info = restarted;
      store.setBackendInfo(restarted);
      if (restarted.status === "ready") {
        this.connectWebSocket();
      } else if (restarted.error) {
        store.setError(restarted.error);
        store.setOperationalState("disconnected");
      }
    } else {
      this.connectWebSocket();
    }
  }

  dispose(): void {
    this.intentionalClose = true;
    this.resetAudioLevels();
    if (typeof window !== "undefined" && this.beforeUnloadHandler) {
      window.removeEventListener("beforeunload", this.beforeUnloadHandler);
      this.beforeUnloadHandler = null;
    }
    if (this.draftSyncTimer !== null) {
      window.clearTimeout(this.draftSyncTimer);
      this.draftSyncTimer = null;
    }
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.ws?.close();
    this.ws = null;
    this.initialized = false;
  }

  // ------------------------------------------------------------------
  // Phase 9.8: Memory Management Dashboard API
  // ------------------------------------------------------------------

  async getMemoryStats(): Promise<MemoryStats> {
    return this.fetchJson<MemoryStats>("/memory/stats");
  }

  async listMemories(params?: {
    ui_category?: MemoryUiCategory | "all";
    limit?: number;
  }): Promise<MemoryItem[]> {
    const qs = new URLSearchParams();
    if (params?.ui_category && params.ui_category !== "all") {
      qs.set("ui_category", params.ui_category);
    }
    qs.set("limit", String(params?.limit ?? 300));
    return this.fetchJson<MemoryItem[]>(`/memory?${qs.toString()}`);
  }

  async searchMemories(query: string, limit = 40): Promise<MemoryItem[]> {
    const qs = new URLSearchParams({ q: query, limit: String(limit) });
    return this.fetchJson<MemoryItem[]>(`/memory/search?${qs.toString()}`);
  }

  async addMemoryEntry(payload: {
    content: string;
    category?: string;
    ui_category?: MemoryUiCategory;
    pinned?: boolean;
  }): Promise<MemoryItem> {
    return this.fetchJson<MemoryItem>("/memory", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  async updateMemoryEntry(
    memoryId: string,
    updates: {
      content?: string;
      category?: string;
      ui_category?: MemoryUiCategory;
      pinned?: boolean;
    }
  ): Promise<MemoryItem> {
    return this.fetchJson<MemoryItem>(
      `/memory/${encodeURIComponent(memoryId)}`,
      {
        method: "PATCH",
        body: JSON.stringify(updates),
      }
    );
  }

  async deleteMemoryEntry(memoryId: string): Promise<{ deleted: boolean }> {
    return this.fetchJson<{ deleted: boolean }>(`/memory/${encodeURIComponent(memoryId)}`, {
      method: "DELETE",
    });
  }

  async bulkDeleteMemories(ids: string[]): Promise<{ deleted: number }> {
    return this.fetchJson<{ deleted: number }>("/memory/bulk-delete", {
      method: "POST",
      body: JSON.stringify({ ids }),
    });
  }

  async clearMemories(opts: {
    ui_category?: MemoryUiCategory;
    all?: boolean;
  }): Promise<{ cleared: number }> {
    return this.fetchJson<{ cleared: number }>("/memory/clear", {
      method: "POST",
      body: JSON.stringify({ ...opts, confirm: true }),
    });
  }

  async setMemoryEnabled(enabled: boolean): Promise<{ enabled: boolean }> {
    return this.fetchJson<{ enabled: boolean }>(enabled ? "/memory/enable" : "/memory/disable", {
      method: "POST",
    });
  }

  async exportMemoriesJson(): Promise<MemoryExportPayload> {
    return this.fetchJson<MemoryExportPayload>("/memory/export-json");
  }

  async importMemoriesJson(
    memories: Array<Record<string, unknown>>
  ): Promise<{ imported: number; skipped: number }> {
    return this.fetchJson<{ imported: number; skipped: number }>("/memory/import", {
      method: "POST",
      body: JSON.stringify({ memories }),
    });
  }

  // ------------------------------------------------------------------
  // Phase 9.8: Computer Vision Dashboard API
  // ------------------------------------------------------------------

  async getVisionStatus(): Promise<VisionStatus> {
    return this.fetchJson<VisionStatus>("/vision/status");
  }

  async listVisionWindows(): Promise<VisionWindowInfo[]> {
    const res = await this.fetchJson<{ windows: VisionWindowInfo[] }>("/vision/windows");
    return res.windows || [];
  }

  async listVisionCameras(): Promise<{ cameras: VisionCameraInfo[]; active: boolean }> {
    return this.fetchJson<{ cameras: VisionCameraInfo[]; active: boolean }>("/vision/camera/list");
  }

  async startVisionCamera(deviceIndex?: number): Promise<Record<string, unknown>> {
    const qs = deviceIndex !== undefined ? `?device_index=${encodeURIComponent(String(deviceIndex))}` : "";
    return this.fetchJson<Record<string, unknown>>(`/vision/camera/start${qs}`, {
      method: "POST",
    });
  }

  async stopVisionCamera(): Promise<Record<string, unknown>> {
    return this.fetchJson<Record<string, unknown>>("/vision/camera/stop", {
      method: "POST",
    });
  }

  getCameraWsUrl(): string | null {
    if (!this.info?.ws_url) return null;
    const base = this.info.ws_url.replace(/\/ws\/desktop(?:\?.*)?$/, "");
    const qs = new URLSearchParams();
    if (this.info.token) qs.set("token", this.info.token);
    return `${base}/vision/camera/ws?${qs.toString()}`;
  }

  getCameraStreamUrl(): string | null {
    if (!this.info?.url) return null;
    const qs = new URLSearchParams();
    if (this.info.token) qs.set("token", this.info.token);
    qs.set("t", String(Date.now()));
    return `${this.info.url}/vision/camera/stream?${qs.toString()}`;
  }

  async getCameraFrame(): Promise<VisionCameraFrameResult> {
    return this.fetchJson<VisionCameraFrameResult>("/vision/camera/frame");
  }

  async observeCamera(prompt = "Describe what you see concisely."): Promise<VisionAnalysisResult> {
    const qs = new URLSearchParams({ prompt });
    return this.fetchJson<VisionAnalysisResult>(`/vision/camera/observe?${qs.toString()}`, {
      method: "POST",
    });
  }

  async captureScreenPreview(payload: {
    mode: "active_window" | "selected_window" | "full_display" | "region";
    window_id?: number;
    region?: { x: number; y: number; width: number; height: number };
  }): Promise<VisionScreenCaptureResult> {
    return this.fetchJson<VisionScreenCaptureResult>("/vision/screen/capture", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  async analyzeCapturedScreen(payload: {
    frame_id: string;
    prompt?: string;
    mode?: "analyze" | "ocr";
  }): Promise<VisionAnalysisResult> {
    return this.fetchJson<VisionAnalysisResult>("/vision/screen/analyze", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  async analyzeUploadedImage(payload: {
    image_base64: string;
    filename?: string;
    prompt?: string;
    mode?: "analyze" | "ocr";
  }): Promise<VisionAnalysisResult> {
    return this.fetchJson<VisionAnalysisResult>("/vision/image/analyze", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  // ------------------------------------------------------------------
  // Phase 9.8: Live Agent Activity Dashboard API
  // ------------------------------------------------------------------

  async listAgentTasks(limit = 60): Promise<AgentTaskItem[]> {
    const res = await this.fetchJson<AgentTaskItem[] | { tasks?: AgentTaskItem[] }>(
      `/agent/tasks?limit=${encodeURIComponent(String(limit))}`
    );
    return Array.isArray(res) ? res : res.tasks || [];
  }

  async getAgentTask(taskId: string): Promise<AgentTaskItem> {
    return this.fetchJson<AgentTaskItem>(`/agent/tasks/${encodeURIComponent(taskId)}`);
  }

  async openManagedBrowserUrl(url: string, newTab = true): Promise<void> {
    try {
      await this.fetchJson("/browser/open", {
        method: "POST",
        body: JSON.stringify({ url, new_tab: newTab }),
      });
    } catch {
      if (typeof window !== "undefined") {
        window.open(url, "_blank", "noopener,noreferrer");
      }
    }
  }

  async revealInFinder(path: string): Promise<void> {
    await this.fetchJson("/downloads/reveal", {
      method: "POST",
      body: JSON.stringify({ path }),
    });
  }

  async listBrowserTabs(source?: "personal_chrome" | "managed_playwright"): Promise<{
    browser_source?: string | null;
    message?: string;
    max_comparison_tabs?: number;
    tabs: BrowserTabItem[];
  }> {
    const qs = source ? `?source=${encodeURIComponent(source)}` : "";
    return this.fetchJson(`/browser/tabs${qs}`);
  }

  async clearTemporaryBrowserContext(): Promise<{ cleared: boolean }> {
    return this.fetchJson("/browser/context/clear", { method: "POST" });
  }

  async openResearchReport(path: string): Promise<void> {
    await this.fetchJson("/research/open", {
      method: "POST",
      body: JSON.stringify({ path }),
    });
  }

  async getBrowserDiagnostics(limit = 30): Promise<{
    enabled: boolean;
    retention_days: number;
    records: Array<{
      category: string;
      timestamp: string;
      duration_ms: number;
      success: boolean;
      recovery_attempts: number;
      error_category?: string | null;
    }>;
  }> {
    return this.fetchJson(`/browser/diagnostics?limit=${encodeURIComponent(String(limit))}`);
  }

  async clearBrowserDiagnostics(): Promise<{ cleared: boolean; removed: number }> {
    return this.fetchJson("/browser/diagnostics", { method: "DELETE" });
  }

  async clearWebCaches(): Promise<{ cleared: boolean; search_entries: number; page_entries: number }> {
    return this.fetchJson("/browser/search-cache/clear", { method: "POST" });
  }

  async cleanupPartialDownloads(): Promise<{ cleaned: boolean; removed: number }> {
    return this.fetchJson("/downloads/cleanup", { method: "POST" });
  }

  async cleanupIdleBrowser(): Promise<{ closed: boolean }> {
    return this.fetchJson("/browser/idle-cleanup", { method: "POST" });
  }

  async startOllamaIfNeeded(): Promise<{ running: boolean; started: boolean; detail: string }> {
    return this.fetchJson("/system/ollama/start", { method: "POST" });
  }

  async createAgentTask(payload: {
    objective: string;
    autonomy_mode?: "assisted" | "intelligent" | "autonomous";
    session_id?: string;
  }): Promise<Record<string, unknown>> {
    const qs = new URLSearchParams({ objective: payload.objective });
    if (payload.autonomy_mode) qs.set("autonomy_mode", payload.autonomy_mode);
    if (payload.session_id) qs.set("session_id", payload.session_id);
    return this.fetchJson<Record<string, unknown>>(`/agent/tasks?${qs.toString()}`, {
      method: "POST",
    });
  }

  async cancelAgentTask(taskId: string): Promise<Record<string, unknown>> {
    const res = await this.fetchJson<Record<string, unknown>>(
      `/agent/tasks/${encodeURIComponent(taskId)}/cancel`,
      { method: "POST" }
    );
    useAssistantStore.getState().bumpAgentTasksVersion();
    return res;
  }

  async pauseAgentTask(taskId: string): Promise<Record<string, unknown>> {
    const res = await this.fetchJson<Record<string, unknown>>(
      `/agent/tasks/${encodeURIComponent(taskId)}/pause`,
      { method: "POST" }
    );
    useAssistantStore.getState().bumpAgentTasksVersion();
    return res;
  }

  async resumeAgentTask(taskId: string): Promise<Record<string, unknown>> {
    const res = await this.fetchJson<Record<string, unknown>>(
      `/agent/tasks/${encodeURIComponent(taskId)}/resume`,
      { method: "POST" }
    );
    useAssistantStore.getState().bumpAgentTasksVersion();
    return res;
  }

  async retryAgentTask(taskId: string): Promise<Record<string, unknown>> {
    const res = await this.fetchJson<Record<string, unknown>>(
      `/agent/tasks/${encodeURIComponent(taskId)}/retry`,
      { method: "POST" }
    );
    useAssistantStore.getState().bumpAgentTasksVersion();
    return res;
  }

  async clearAgentHistory(taskIds?: string[]): Promise<{ deleted: number }> {
    const res = await this.fetchJson<{ deleted: number }>("/agent/tasks/clear", {
      method: "POST",
      body: JSON.stringify({ task_ids: taskIds ?? null, confirm: true }),
    });
    useAssistantStore.getState().bumpAgentTasksVersion();
    return res;
  }

  async listToolApprovals(): Promise<PendingApproval[]> {
    const res = await this.fetchJson<PendingApproval[] | { pending?: PendingApproval[] }>(
      "/tools/approvals"
    );
    return Array.isArray(res) ? res : res.pending || [];
  }

  async decideToolApproval(approvalId: string, decision: "approve" | "deny"): Promise<void> {
    const store = useAssistantStore.getState();
    const pending = store.pendingApproval;
    if (pending && (!pending.approval_id || pending.approval_id === approvalId)) {
      this.resolveApproval(decision);
      store.bumpAgentTasksVersion();
      return;
    }
    const endpoint =
      decision === "approve"
        ? `/tools/approve/${encodeURIComponent(approvalId)}`
        : `/tools/deny/${encodeURIComponent(approvalId)}`;
    await this.fetchJson(endpoint, { method: "POST" });
    store.bumpAgentTasksVersion();
  }

  // ------------------------------------------------------------------
  // Phase 9.9: Centralized Desktop Settings, Export/Import & Preview
  // ------------------------------------------------------------------

  async loadFullSettings(): Promise<{
    settings: FullAppSettings;
    runtime: SettingsRuntimeInfo;
  } | null> {
    try {
      const res = await this.fetchJson<{
        settings: FullAppSettings;
        runtime: SettingsRuntimeInfo;
      }>("/desktop/settings");
      const store = useAssistantStore.getState();
      store.setAppSettings(res.settings);
      store.setSettingsRuntime(res.runtime);
      this.syncFloatingFromAppSettings(res.settings);
      return res;
    } catch {
      return null;
    }
  }

  async patchFullSettings(updates: Record<string, unknown>): Promise<FullAppSettings> {
    const res = await this.fetchJson<{ settings: FullAppSettings; saved: boolean }>(
      "/desktop/settings",
      {
        method: "PATCH",
        body: JSON.stringify(updates),
      }
    );
    useAssistantStore.getState().setAppSettings(res.settings);
    return res.settings;
  }

  private syncFloatingFromAppSettings(s: FullAppSettings): void {
    const f = s.floating;
    useFloatingStore.getState().updatePrefs({
      orbSize: f.orb_size,
      idleOpacity: f.orb_opacity,
      alwaysOnTop: f.always_on_top,
      positionLocked: f.position_locked,
      edgeSnap: f.edge_snap,
      excludeFromCapture: f.exclude_from_capture,
      responseBubblesEnabled: f.response_bubbles_enabled,
    });
  }

  async resetFullSettings(category?: string): Promise<FullAppSettings> {
    const res = await this.fetchJson<{ settings: FullAppSettings; reset: boolean }>(
      "/desktop/settings/reset",
      {
        method: "POST",
        body: JSON.stringify({ category: category || null, confirm: true }),
      }
    );
    useAssistantStore.getState().setAppSettings(res.settings);
    if (!category || category === "floating") {
      this.syncFloatingFromAppSettings(res.settings);
      if (category === "floating") {
        useFloatingStore.getState().updatePrefs({ savedPosition: null });
      }
    }
    return res.settings;
  }

  async exportFullSettings(): Promise<Record<string, unknown>> {
    return this.fetchJson<Record<string, unknown>>("/desktop/settings/export");
  }

  async importFullSettings(payload: Record<string, unknown>): Promise<FullAppSettings> {
    const res = await this.fetchJson<{ settings: FullAppSettings; imported: boolean }>(
      "/desktop/settings/import",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    );
    useAssistantStore.getState().setAppSettings(res.settings);
    this.syncFloatingFromAppSettings(res.settings);
    return res.settings;
  }

  async previewVoiceSample(payload: {
    personality_id: string;
    voice?: string;
    speed?: number;
    volume?: number;
    text?: string;
  }): Promise<void> {
    await this.fetchJson("/voice/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  async testMicrophone(payload?: {
    input_device?: string | null;
    duration_seconds?: number;
  }): Promise<{
    ok: boolean;
    level: number;
    speech_detected: boolean;
    device_name: string;
    notice?: string | null;
    error?: string;
  }> {
    return this.fetchJson("/voice/mic-test", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  async getDiagnostics(): Promise<Record<string, unknown>> {
    return this.fetchJson<Record<string, unknown>>("/desktop/diagnostics");
  }

  async getHardwareIntelligence(refresh = false): Promise<{
    hardware_intelligence?: import("../types/assistant").HardwareIntelligenceProfile;
  }> {
    return this.fetchJson(`/system/hardware?refresh=${refresh ? "true" : "false"}`);
  }

  async getModelRecommendations(
    refresh = false,
    mode?: string
  ): Promise<import("../types/assistant").ModelRecommendationReport> {
    const qs = new URLSearchParams({ refresh: refresh ? "true" : "false" });
    if (mode) qs.set("mode", mode);
    return this.fetchJson(`/system/models/recommend?${qs.toString()}`);
  }

  async applyModelConfiguration(payload: Record<string, unknown>): Promise<{
    applied: boolean;
    rolled_back: boolean;
    message: string;
    settings?: import("../types/assistant").FullAppSettings;
  }> {
    const res = await this.fetchJson<{
      applied: boolean;
      rolled_back: boolean;
      message: string;
      settings?: import("../types/assistant").FullAppSettings;
    }>("/system/models/apply", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (res.settings) this.syncFloatingFromAppSettings(res.settings);
    return res;
  }

  async rollbackModelConfiguration(): Promise<{
    restored: boolean;
    message: string;
    settings?: import("../types/assistant").FullAppSettings;
  }> {
    const res = await this.fetchJson<{
      restored: boolean;
      message: string;
      settings?: import("../types/assistant").FullAppSettings;
    }>("/system/models/rollback", { method: "POST" });
    if (res.settings) this.syncFloatingFromAppSettings(res.settings);
    return res;
  }

  async getPermissionsStatus(refresh = false): Promise<{
    permissions: import("../types/assistant").ManagedPermissionRecord[];
    authorized_folders: Array<{ path: string; access: "read_only" | "read_write"; label: string; exists: boolean }>;
  }> {
    return this.fetchJson(`/permissions/status?refresh=${refresh ? "true" : "false"}`);
  }

  async setFeaturePermission(preference_key: string, enabled: boolean): Promise<{
    ok: boolean;
    permissions?: import("../types/assistant").ManagedPermissionRecord[];
  }> {
    return this.fetchJson("/permissions/preference", {
      method: "POST",
      body: JSON.stringify({ preference_key, enabled }),
    });
  }

  async openPermissionSystemSettings(permission_id: string): Promise<{ opened: boolean; url?: string | null }> {
    return this.fetchJson("/permissions/open-settings", {
      method: "POST",
      body: JSON.stringify({ permission_id }),
    });
  }

  async addAuthorizedFolder(path: string, access: "read_only" | "read_write"): Promise<{
    ok: boolean;
    folders: Array<{ path: string; access: "read_only" | "read_write"; label: string; exists: boolean }>;
  }> {
    return this.fetchJson("/permissions/folders", {
      method: "POST",
      body: JSON.stringify({ path, access }),
    });
  }

  async removeAuthorizedFolder(path: string): Promise<{
    ok: boolean;
    folders: Array<{ path: string; access: "read_only" | "read_write"; label: string; exists: boolean }>;
  }> {
    return this.fetchJson(`/permissions/folders?path=${encodeURIComponent(path)}`, {
      method: "DELETE",
    });
  }
}

export const backendClient = new DesktopBackendClient();
