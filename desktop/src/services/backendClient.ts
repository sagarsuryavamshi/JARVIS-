import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { MeterCallback } from "../graphics/sky/AssistantSky";
import { useAssistantStore } from "../stores/assistantStore";
import type {
  AttachmentMeta,
  AudioMetrics,
  BackendConnectionInfo,
  ChatMessage,
  ConversationSummary,
  DesktopEnvelope,
  DesktopPreferences,
  PendingApproval,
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

  async init(): Promise<void> {
    if (this.initialized) return;
    this.initialized = true;
    this.intentionalClose = false;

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
      if (
        prefs.restore_last_conversation &&
        prefs.last_conversation_id &&
        listRes.conversations.some((c) => c.id === prefs.last_conversation_id && !c.archived)
      ) {
        await this.openConversation(prefs.last_conversation_id, { switchToChatMode: true });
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
      void this.bootstrapConversations();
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
    if (this.reconnectTimer !== null || this.retries >= this.maxRetries) return;
    this.retries += 1;
    const delayMs = Math.min(5000, 500 * this.retries);
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connectWebSocket();
    }, delayMs);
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
        const ms = typeof env.payload.total_duration_ms === "number" ? env.payload.total_duration_ms : undefined;
        store.finalizeAssistantMessage(doneReqId, speaker, content, tools, ms, convId, pid, msgId);
        if (store.preferences.auto_speak_replies && content.trim() && !store.mic.muted) {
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
      case "tool_event": {
        const msg = String(env.payload.message || "");
        if (msg) {
          store.setActiveTool(msg);
        }
        const p = env.payload.progress;
        store.setTaskProgress(typeof p === "number" && Number.isFinite(p) ? p : null);
        break;
      }
      case "approval_required": {
        store.setPendingApproval(env.payload as unknown as PendingApproval);
        store.setOperationalState("approval");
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
    store.setInterfaceMode("chat");

    if (!opts?.regenerate) {
      store.addUserMessage(
        userMsgId,
        trimmed || `Attached ${staged.length} file${staged.length > 1 ? "s" : ""}`,
        cid,
        staged
      );
      store.setDraft(cid, "");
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

  async createNewConversation(opts?: { temporary?: boolean; title?: string }): Promise<ConversationSummary | null> {
    const store = useAssistantStore.getState();
    const temporary = Boolean(opts?.temporary);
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
      store.setInterfaceMode("chat");
      return conv;
    } catch {
      const cid = `${temporary ? "tmp" : "conv"}-${Date.now()}`;
      store.setActiveConversation(cid, temporary);
      store.setInterfaceMode("chat");
      return null;
    }
  }

  async openConversation(
    cid: string,
    opts?: { switchToChatMode?: boolean }
  ): Promise<void> {
    const store = useAssistantStore.getState();
    const data = await this.fetchJson<{ conversation: ConversationSummary; messages: ChatMessage[] }>(
      `/desktop/conversations/${encodeURIComponent(cid)}?activate=true`
    );
    store.upsertConversationSummary(data.conversation);
    store.setConversationMessages(cid, data.messages);
    store.setActiveConversation(cid, false);
    if (opts?.switchToChatMode !== false) {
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

  async captureScreenToComposer(): Promise<AttachmentMeta> {
    const store = useAssistantStore.getState();
    const cid = store.activeConversationId;
    const res = await this.fetchJson<{ attachment: AttachmentMeta }>("/desktop/capture/screen", {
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
    this.sendEnvelope("resolve_approval", {
      decision,
      approval_id: pending.approval_id,
      task_id: pending.task_id,
      session_id: pending.session_id || store.activeConversationId,
    });
    store.setPendingApproval(null);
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
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.ws?.close();
    this.ws = null;
    this.initialized = false;
  }
}

export const backendClient = new DesktopBackendClient();
