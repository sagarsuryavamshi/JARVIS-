import { invoke } from "@tauri-apps/api/core";
import { Suspense, lazy, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowUp,
  Camera,
  Check,
  Copy,
  EyeOff,
  FileCode2,
  FileText,
  History,
  Image as ImageIcon,
  Maximize2,
  Mic,
  MicOff,
  Monitor,
  Paperclip,
  Pin,
  Plus,
  Power,
  Search,
  Square,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { BrandLogo } from "../components/BrandLogo";
import { SearchSourcesList } from "../components/SearchSourcesList";
import { TaskProgressCard } from "../components/TaskProgressCard";
import {
  clearFloatingBlurSuppression,
  isTauriEnv,
  suppressFloatingBlur,
} from "./floatingStore";
import {
  useAssistant,
  useAudioState,
  useBackend,
  useConversation,
  usePersonality,
} from "../hooks/useAssistant";
import { backendClient } from "../services/backendClient";
import { isBusyOperationalState } from "../services/taskProgressReducer";
import { useAssistantStore } from "../stores/assistantStore";
import { isLightThemeId } from "../theme/themeEngine";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

const MarkdownRenderer = lazy(() =>
  import("../components/MarkdownRenderer").then((m) => ({
    default: m.MarkdownRenderer,
  }))
);

export type QuickChatSubView = "chat" | "history";

interface QuickChatPanelProps {
  widthPx: number;
  maxHeightPx: number;
  subView: QuickChatSubView;
  onChangeSubView: (v: QuickChatSubView) => void;
  focusTrigger: number;
  onExpandToDesktop: (navAction?: string) => void;
  onClose: () => void;
}

export function QuickChatPanel({
  widthPx,
  maxHeightPx,
  subView,
  onChangeSubView,
  focusTrigger,
  onExpandToDesktop,
  onClose,
}: QuickChatPanelProps) {
  const { connected } = useBackend();
  const { personality, personalities, switchPersonality } = usePersonality();
  const { mic, toggleMic } = useAudioState();
  const [voicePending, setVoicePending] = useState(false);
  const voiceCooldownRef = useRef(0);
  const {
    activeTool,
    operationalState,
    resolvingApprovalKeys,
    cancelTask,
    resolveTaskApproval,
  } = useAssistant();
  const resolvedTheme = useAssistantStore((s) => s.resolvedTheme);
  const appSettings = useAssistantStore((s) => s.appSettings);
  const previewSettings = useAssistantStore((s) => s.previewSettings);
  const activeCfg = previewSettings || appSettings;
  const isLightTheme = isLightThemeId(resolvedTheme);
  const enterToSend = activeCfg?.chat.enter_to_send ?? true;
  const showTimestamps = activeCfg?.chat.show_timestamps ?? false;
  const autoScrollEnabled = activeCfg?.chat.auto_scroll ?? true;
  const msgSpacingCls =
    activeCfg?.chat.message_spacing === "compact"
      ? "space-y-2"
      : activeCfg?.chat.message_spacing === "spacious"
      ? "space-y-5"
      : "space-y-3";
  const chatFontCls =
    activeCfg?.chat.font_size === "sm"
      ? "text-[12px]"
      : activeCfg?.chat.font_size === "lg"
      ? "text-[14.5px]"
      : "text-[13px]";
  const {
    activeConversationId,
    activeConversationTemporary,
    conversations,
    messages,
    activeTask,
    isStreaming,
    draft,
    setDraft,
    stagedAttachments,
    speakingMessageId,
    sendMessage,
    cancelRequest,
    newConversation,
    openConversation,
    searchConversations,
    uploadFile,
    removeAttachment,
    captureScreen,
    captureCamera,
    speakMessage,
    stopSpeaking,
  } = useConversation();

  const [historyQuery, setHistoryQuery] = useState("");
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [draggingOver, setDraggingOver] = useState(false);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const prevMsgCountRef = useRef(messages.length);

  const isFriday = personality.id.toLowerCase() === "friday";
  const accentRing = isFriday ? "border-pink-400/25" : "border-sky-400/25";
  const accentText = isFriday ? "text-pink-300" : "text-sky-300";

  useEffect(() => {
    if (subView === "chat") {
      window.setTimeout(() => textareaRef.current?.focus(), 40);
    }
  }, [subView, focusTrigger]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 120)}px`;
  }, [draft]);

  useEffect(() => {
    if (subView !== "chat") return;
    const el = scrollRef.current;
    if (!el) return;
    if (autoScrollEnabled && (messages.length !== prevMsgCountRef.current || isStreaming)) {
      el.scrollTop = el.scrollHeight;
    }
    prevMsgCountRef.current = messages.length;
  }, [messages, isStreaming, subView, autoScrollEnabled]);

  useEffect(() => {
    if (subView !== "history" || !connected) return;
    const id = window.setTimeout(() => {
      void searchConversations(historyQuery).catch(() => {});
    }, 150);
    return () => window.clearTimeout(id);
  }, [historyQuery, subView, connected, searchConversations]);

  const filteredConversations = useMemo(() => {
    const active = conversations.filter((c) => !c.archived);
    if (!historyQuery.trim()) return active;
    const q = historyQuery.toLowerCase();
    return active.filter(
      (c) =>
        c.title.toLowerCase().includes(q) || c.preview.toLowerCase().includes(q)
    );
  }, [conversations, historyQuery]);

  const pinnedList = useMemo(
    () => filteredConversations.filter((c) => c.pinned),
    [filteredConversations]
  );
  const recentList = useMemo(
    () => filteredConversations.filter((c) => !c.pinned),
    [filteredConversations]
  );

  const canSend =
    connected &&
    !uploading &&
    (draft.trim().length > 0 || stagedAttachments.length > 0) &&
    !isStreaming;

  const handleSubmit = () => {
    if (!canSend) return;
    setUploadError(null);
    sendMessage(draft);
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1400);
    } catch {
      // Ignore clipboard error
    }
  };

  const handleFiles = async (files: FileList | File[]) => {
    const list = Array.from(files);
    if (!list.length) return;
    setUploadError(null);
    setUploading(true);
    try {
      for (const file of list) {
        await uploadFile(file, file.name);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Failed to attach file.");
    } finally {
      setUploading(false);
      clearFloatingBlurSuppression();
      if (isTauriEnv()) {
        void invoke("focus_floating_window").catch(() => {});
      }
      window.setTimeout(() => textareaRef.current?.focus(), 60);
    }
  };

  const handlePaste = async (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = Array.from(e.clipboardData?.items || []);
    const imageItem = items.find((it) => it.kind === "file" && it.type.startsWith("image/"));
    if (!imageItem) return;
    const blob = imageItem.getAsFile();
    if (!blob) return;
    e.preventDefault();
    const ext = imageItem.type.includes("jpeg") ? "jpg" : imageItem.type.includes("webp") ? "webp" : "png";
    await handleFiles([new File([blob], `clipboard_${Date.now()}.${ext}`, { type: imageItem.type })]);
  };

  const handleCaptureScreen = async () => {
    if (!connected || uploading) return;
    setUploadError(null);
    setUploading(true);
    try {
      await captureScreen("full_display");
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Screen capture failed.");
    } finally {
      setUploading(false);
      if (isTauriEnv()) {
        void invoke("focus_floating_window").catch(() => {});
      }
      window.setTimeout(() => textareaRef.current?.focus(), 60);
    }
  };

  const handleCaptureCamera = async () => {
    if (!connected || uploading) return;
    setUploadError(null);
    setUploading(true);
    suppressFloatingBlur(15_000);
    try {
      await captureCamera();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Camera capture failed.");
    } finally {
      setUploading(false);
      clearFloatingBlurSuppression();
      if (isTauriEnv()) {
        void invoke("focus_floating_window").catch(() => {});
      }
      window.setTimeout(() => textareaRef.current?.focus(), 60);
    }
  };

  const handleCyclePersonality = () => {
    if (!connected || personalities.length < 2) return;
    const idx = personalities.findIndex((p) => p.id === personality.id);
    const next = personalities[(idx + 1) % personalities.length];
    if (next && next.id !== personality.id) {
      switchPersonality(next.id);
    }
  };

  return (
    <section
      onPointerDownCapture={() => {
        if (isTauriEnv()) {
          void invoke("focus_floating_window").catch(() => {});
        }
      }}
      onClick={(e) => e.stopPropagation()}
      onDragOver={(e) => {
        if (e.dataTransfer?.types?.includes("Files")) {
          e.preventDefault();
          setDraggingOver(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDraggingOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDraggingOver(false);
        if (e.dataTransfer?.files?.length) {
          void handleFiles(e.dataTransfer.files);
        }
      }}
      style={{ width: widthPx, maxHeight: maxHeightPx }}
      className={`pointer-events-auto relative flex flex-col rounded-3xl backdrop-blur-2xl border overflow-hidden transition-all duration-300 ${
        isLightTheme
          ? "bg-[var(--j-bg)]/95 border-[var(--j-border)] text-[var(--j-text)] shadow-[0_20px_54px_rgba(36,35,31,0.18)]"
          : `bg-neutral-950/92 ${accentRing} text-white shadow-[0_24px_64px_rgba(0,0,0,0.72)]`
      }`}
    >
      {draggingOver && (
        <div className="absolute inset-2 z-30 rounded-xl border border-dashed border-sky-400/70 bg-black/70 flex items-center justify-center text-xs text-sky-200">
          Drop file to attach
        </div>
      )}

      {/* Header */}
      <header
        className={`flex items-center justify-between px-3.5 py-2.5 border-b shrink-0 select-none ${
          isLightTheme ? "border-[var(--j-border)] bg-[var(--j-surface)]/80" : "border-white/10"
        }`}
      >
        <div className="flex items-center gap-2 min-w-0">
          {subView === "history" ? (
            <button
              type="button"
              onClick={() => onChangeSubView("chat")}
              className="inline-flex items-center gap-1 text-xs text-neutral-300 hover:text-white cursor-pointer"
            >
              <ArrowLeft size={14} />
              <span>Back</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={handleCyclePersonality}
              title="Click to switch personality"
              className={`inline-flex items-center gap-2 text-[11px] font-semibold tracking-[0.2em] uppercase truncate cursor-pointer hover:opacity-85 ${
                isLightTheme ? (isFriday ? "text-pink-700" : "text-sky-700") : accentText
              }`}
            >
              <BrandLogo size="xs" />
              <span>{personality.assistant_name}</span>
            </button>
          )}
          {activeConversationTemporary && (
            <span className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-400/25">
              <EyeOff size={10} />
              Temp
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            title="New Chat"
            aria-label="New chat"
            onClick={() => {
              void newConversation(false, { switchToChatMode: false });
              onChangeSubView("chat");
            }}
            className="p-1.5 rounded-lg text-neutral-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            <Plus size={14} />
          </button>

          <button
            type="button"
            title="Chat History"
            aria-label="Chat history"
            onClick={() =>
              onChangeSubView(subView === "history" ? "chat" : "history")
            }
            className={`p-1.5 rounded-lg transition-colors cursor-pointer ${
              subView === "history"
                ? "bg-white/15 text-white"
                : "text-neutral-400 hover:text-white hover:bg-white/10"
            }`}
          >
            <History size={14} />
          </button>

          <button
            type="button"
            title="Open Full Application"
            aria-label="Expand to full application"
            onClick={() => onExpandToDesktop()}
            className="p-1.5 rounded-lg text-neutral-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            <Maximize2 size={13} />
          </button>

          <button
            type="button"
            title="Collapse Quick Chat (Esc)"
            aria-label="Close Quick Chat"
            onClick={onClose}
            className="p-1.5 rounded-lg text-neutral-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            <X size={14} />
          </button>
        </div>
      </header>

      {/* Body */}
      {subView === "history" ? (
        <div className="flex-1 min-h-[240px] max-h-[420px] flex flex-col overflow-hidden p-2.5 gap-2">
          <div className="flex items-center gap-1.5">
            <div className="flex-1 flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-neutral-900/90 border border-white/10">
              <Search size={12} className="text-neutral-500 shrink-0" />
              <input
                type="text"
                value={historyQuery}
                onChange={(e) => setHistoryQuery(e.target.value)}
                placeholder="Search conversations..."
                className="w-full bg-transparent text-xs text-white placeholder-neutral-500 focus:outline-none"
              />
            </div>
            <button
              type="button"
              onClick={() => {
                void newConversation(false, { switchToChatMode: false });
                onChangeSubView("chat");
              }}
              className="px-2.5 py-1.5 rounded-xl bg-white/10 hover:bg-white/15 text-[11px] text-white cursor-pointer shrink-0"
            >
              New
            </button>
          </div>

          <div className="flex-1 overflow-y-auto thin-scrollbar space-y-2 pr-0.5">
            {pinnedList.length > 0 && (
              <div className="space-y-1">
                <div className="px-1 text-[10px] uppercase tracking-wider text-neutral-500 flex items-center gap-1">
                  <Pin size={10} /> Pinned
                </div>
                {pinnedList.map((conv) => (
                  <div
                    key={conv.id}
                    onClick={() => {
                      void openConversation(conv.id, { switchToChatMode: false });
                      onChangeSubView("chat");
                    }}
                    className={`group flex items-center justify-between gap-2 px-2.5 py-2 rounded-xl cursor-pointer transition-colors ${
                      conv.id === activeConversationId
                        ? "bg-white/12 border border-white/15"
                        : "hover:bg-white/8 border border-transparent"
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-medium text-neutral-100 truncate">
                        {conv.title}
                      </div>
                      {conv.preview && (
                        <div className="text-[11px] text-neutral-400 truncate">
                          {conv.preview}
                        </div>
                      )}
                    </div>
                    <button
                      type="button"
                      title="Open in Full Application"
                      onClick={(e) => {
                        e.stopPropagation();
                        void openConversation(conv.id, { switchToChatMode: true }).then(() =>
                          onExpandToDesktop()
                        );
                      }}
                      className="opacity-0 group-hover:opacity-100 p-1 rounded text-neutral-400 hover:text-white cursor-pointer"
                    >
                      <Maximize2 size={11} />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div className="space-y-1">
              {recentList.length === 0 && pinnedList.length === 0 ? (
                <div className="py-10 text-center text-xs text-neutral-500">
                  No saved conversations yet.
                </div>
              ) : (
                recentList.map((conv) => (
                  <div
                    key={conv.id}
                    onClick={() => {
                      void openConversation(conv.id, { switchToChatMode: false });
                      onChangeSubView("chat");
                    }}
                    className={`group flex items-center justify-between gap-2 px-2.5 py-2 rounded-xl cursor-pointer transition-colors ${
                      conv.id === activeConversationId
                        ? "bg-white/12 border border-white/15"
                        : "hover:bg-white/8 border border-transparent"
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-medium text-neutral-100 truncate">
                        {conv.title}
                      </div>
                      {conv.preview && (
                        <div className="text-[11px] text-neutral-400 truncate">
                          {conv.preview}
                        </div>
                      )}
                    </div>
                    <button
                      type="button"
                      title="Open in Full Application"
                      onClick={(e) => {
                        e.stopPropagation();
                        void openConversation(conv.id, { switchToChatMode: true }).then(() =>
                          onExpandToDesktop()
                        );
                      }}
                      className="opacity-0 group-hover:opacity-100 p-1 rounded text-neutral-400 hover:text-white cursor-pointer"
                    >
                      <Maximize2 size={11} />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      ) : (
        <>
          <div
            ref={scrollRef}
            className={`flex-1 min-h-[160px] max-h-[380px] overflow-y-auto thin-scrollbar px-3.5 py-3 ${msgSpacingCls}`}
          >
            {messages.length === 0 ? (
              <div className="py-8 text-center space-y-2">
                <p className="text-xs text-neutral-400">
                  Ask {personality.assistant_name} anything or control your Mac.
                </p>
                <div className="flex flex-wrap justify-center gap-1.5 pt-1">
                  {["What's on my screen?", "Battery status", "Open Notes"].map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => connected && sendMessage(q)}
                      className="text-[11px] px-2.5 py-1 rounded-full bg-white/6 hover:bg-white/12 border border-white/10 text-neutral-300 transition-colors cursor-pointer"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((m) => {
                const isUser = m.role === "user";
                const msgFriday =
                  (m.personalityId || "").toLowerCase() === "friday" ||
                  m.speaker.toUpperCase() === "FRIDAY";
                return (
                  <div
                    key={m.id}
                    className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}
                  >
                    <div className="flex items-center gap-2 mb-1">
                      {!isUser && (
                        <span
                          className={`text-[9.5px] uppercase tracking-[0.18em] ${
                            isLightTheme
                              ? msgFriday
                                ? "text-pink-700"
                                : "text-sky-700"
                              : msgFriday
                              ? "text-pink-300/80"
                              : "text-sky-300/80"
                          }`}
                        >
                          {m.speaker}
                        </span>
                      )}
                      {showTimestamps && (
                        <span className="text-[9.5px] text-neutral-400">
                          {new Date(m.timestamp).toLocaleTimeString([], {
                            hour: "2-digit",
                            minute: "2-digit",
                          })}
                        </span>
                      )}
                    </div>

                    <div
                      className={`group relative max-w-[90%] leading-relaxed ${chatFontCls} ${
                        isUser
                          ? isLightTheme
                            ? "rounded-2xl bg-[var(--j-bg-secondary)] border border-[var(--j-border)] px-3 py-2 text-[var(--j-text)] shadow-sm"
                            : "rounded-2xl bg-neutral-800/90 border border-white/10 px-3 py-2 text-white"
                          : isLightTheme
                          ? "text-[var(--j-text)] w-full"
                          : "text-neutral-100 w-full"
                      }`}
                    >
                      {isUser ? (
                        <p className="whitespace-pre-wrap break-words m-0">{m.content}</p>
                      ) : m.content ? (
                        <Suspense
                          fallback={<p className="whitespace-pre-wrap m-0">{m.content}</p>}
                        >
                          <MarkdownRenderer content={m.content} />
                        </Suspense>
                      ) : m.streaming ? (
                        <span className="inline-flex items-center gap-1 text-neutral-400 text-xs">
                          <span className="h-1.5 w-1.5 rounded-full bg-current animate-pulse" />
                          Thinking…
                        </span>
                      ) : null}

                      {!isUser && !m.streaming && m.sources && m.sources.length > 0 && (
                        <SearchSourcesList sources={m.sources} compact />
                      )}

                      {!isUser && m.content && !m.streaming && (
                        <div className="mt-1 flex items-center gap-2 opacity-0 group-hover:opacity-100 transition-opacity">
                          <button
                            type="button"
                            onClick={() => void handleCopy(m.id, m.content)}
                            className="inline-flex items-center gap-1 text-[10px] text-neutral-400 hover:text-white cursor-pointer"
                          >
                            {copiedId === m.id ? <Check size={10} /> : <Copy size={10} />}
                            <span>{copiedId === m.id ? "Copied" : "Copy"}</span>
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              speakingMessageId === m.id
                                ? stopSpeaking()
                                : speakMessage(m.id, m.content)
                            }
                            className="inline-flex items-center gap-1 text-[10px] text-neutral-400 hover:text-white cursor-pointer"
                          >
                            {speakingMessageId === m.id ? (
                              <VolumeX size={10} />
                            ) : (
                              <Volume2 size={10} />
                            )}
                            <span>{speakingMessageId === m.id ? "Stop" : "Read"}</span>
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })
            )}

            {(activeTool ||
              (isBusyOperationalState(operationalState) &&
                !["listening", "speaking", "thinking"].includes(operationalState))) &&
              !activeTask && (
              <div className="text-[11px] text-neutral-400 flex items-center gap-1.5 pt-1">
                <span className="h-1.5 w-1.5 rounded-full bg-sky-400 animate-pulse" />
                <span className="truncate">{activeTool || "Working…"}</span>
              </div>
            )}
          </div>

          {activeTask && (
            <div className="px-3 pb-2 shrink-0">
              <TaskProgressCard
                task={activeTask}
                compact
                resolvingApprovalKeys={resolvingApprovalKeys}
                onCancel={(tid, cid) => cancelTask(tid, cid)}
                onResolveApproval={(tid, aid, dec, cid) =>
                  resolveTaskApproval(tid, aid, dec, cid)
                }
                onOpenUrl={(url) => void backendClient.openManagedBrowserUrl(url, true)}
                onRevealPath={(path) => void backendClient.revealInFinder(path)}
              />
            </div>
          )}

          {/* Input composer */}
          <div
            className={`border-t p-2.5 shrink-0 space-y-2 ${
              isLightTheme
                ? "border-[var(--j-border)] bg-[var(--j-bg-secondary)]/75"
                : "border-white/10 bg-black/25"
            }`}
          >
            {uploadError && (
              <div className="text-[11px] text-rose-300 px-1 flex justify-between items-center">
                <span className="truncate">{uploadError}</span>
                <button
                  type="button"
                  onClick={() => setUploadError(null)}
                  className="text-neutral-400 hover:text-white cursor-pointer"
                >
                  <X size={11} />
                </button>
              </div>
            )}

            {stagedAttachments.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {stagedAttachments.map((att) => (
                  <div
                    key={att.id}
                    className="group relative flex items-center gap-1.5 rounded-xl bg-neutral-900 border border-white/10 px-2 py-1 text-[11px] text-neutral-200 max-w-[185px]"
                  >
                    {att.thumbnail_data_url ? (
                      <img
                        src={att.thumbnail_data_url}
                        alt={att.name}
                        className="h-6 w-6 rounded object-cover shrink-0 border border-white/10"
                      />
                    ) : att.kind === "image" ? (
                      <ImageIcon size={14} className="text-neutral-300 shrink-0" />
                    ) : att.kind === "code" ? (
                      <FileCode2 size={14} className="text-sky-300 shrink-0" />
                    ) : (
                      <FileText size={14} className="text-neutral-300 shrink-0" />
                    )}
                    <div className="min-w-0 leading-tight">
                      <div className="truncate font-medium">{att.name}</div>
                      <div className="text-[9px] text-neutral-500">
                        {formatBytes(att.size_bytes)}
                      </div>
                    </div>
                    <button
                      type="button"
                      aria-label={`Remove ${att.name}`}
                      onClick={() => removeAttachment(att.id)}
                      className="text-neutral-400 hover:text-white cursor-pointer shrink-0 ml-0.5"
                    >
                      <X size={11} />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <input
              ref={fileInputRef}
              type="file"
              multiple
              className="hidden"
              onChange={(e) => {
                const picked = e.target.files ? Array.from(e.target.files) : [];
                e.target.value = "";
                if (picked.length > 0) {
                  void handleFiles(picked);
                } else {
                  clearFloatingBlurSuppression();
                }
              }}
            />

            <div
              className={`flex items-end gap-1 rounded-2xl border px-2 py-1.5 ${
                isLightTheme
                  ? "bg-[var(--j-surface)] border-[var(--j-border)] shadow-sm"
                  : "bg-neutral-900/90 border-white/10"
              }`}
            >
              <button
                type="button"
                disabled={!connected || uploading}
                aria-label="Attach file"
                title="Attach file (PDF, image, document, code)"
                onClick={() => {
                  suppressFloatingBlur(120_000);
                  fileInputRef.current?.click();
                }}
                className="p-1.5 rounded-full text-neutral-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer disabled:opacity-40 shrink-0"
              >
                <Paperclip size={13} />
              </button>

              <button
                type="button"
                disabled={!connected || uploading}
                aria-label="Capture screen"
                title="Capture screen"
                onClick={() => void handleCaptureScreen()}
                className="p-1.5 rounded-full text-neutral-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer disabled:opacity-40 shrink-0"
              >
                <Monitor size={13} />
              </button>

              <button
                type="button"
                disabled={!connected || uploading}
                aria-label="Capture camera snapshot"
                title="Capture camera snapshot"
                onClick={() => void handleCaptureCamera()}
                className="p-1.5 rounded-full text-neutral-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer disabled:opacity-40 shrink-0"
              >
                <Camera size={13} />
              </button>

              <textarea
                ref={textareaRef}
                rows={1}
                value={draft}
                disabled={!connected}
                placeholder={
                  uploading
                    ? "Attaching…"
                    : connected
                      ? "Quick message…"
                      : "Connecting…"
                }
                onChange={(e) => setDraft(e.target.value)}
                onPaste={(e) => void handlePaste(e)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    if (enterToSend || e.metaKey || e.ctrlKey) {
                      e.preventDefault();
                      handleSubmit();
                    }
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    onClose();
                  }
                }}
                className={`flex-1 min-w-0 resize-none bg-transparent text-xs focus:outline-none py-1 px-0.5 max-h-[120px] overflow-y-auto thin-scrollbar disabled:opacity-50 ${
                  isLightTheme
                    ? "text-[var(--j-text)] placeholder-neutral-500"
                    : "text-white placeholder-neutral-500"
                }`}
              />

              {mic.active && (
                <button
                  type="button"
                  disabled={!connected}
                  aria-label={mic.muted ? "Unmute microphone" : "Mute microphone"}
                  onClick={() => toggleMic(mic.muted ? "unmute" : "mute")}
                  className={`p-1.5 rounded-full transition-colors cursor-pointer ${
                    mic.muted
                      ? "bg-amber-500/20 text-amber-300"
                      : "text-neutral-300 hover:text-white hover:bg-white/10"
                  }`}
                >
                  {mic.muted ? <MicOff size={14} /> : <Mic size={14} />}
                </button>
              )}

              <button
                type="button"
                disabled={!connected || voicePending}
                aria-label={mic.active ? "Turn off voice wake mode" : "Enable voice wake mode"}
                title={mic.active ? "Voice Activation ON" : "Text Mode (Click to enable Voice)"}
                onClick={() => {
                  const now = Date.now();
                  if (now - voiceCooldownRef.current < 500) return;
                  voiceCooldownRef.current = now;
                  setVoicePending(true);
                  toggleMic(mic.active ? "stop" : "start", false);
                  window.setTimeout(() => setVoicePending(false), 500);
                }}
                className={`p-1.5 rounded-full border transition-colors cursor-pointer disabled:opacity-60 ${
                  voicePending ? "animate-pulse " : ""
                }${
                  mic.active
                    ? "bg-emerald-500/20 text-emerald-300 border-emerald-400/40"
                    : "bg-rose-500/20 text-rose-400 border-rose-500/35"
                }`}
              >
                <Power size={13} />
              </button>

              {isStreaming ? (
                <button
                  type="button"
                  aria-label="Stop generation"
                  onClick={cancelRequest}
                  className="p-1.5 rounded-full bg-neutral-700 hover:bg-neutral-600 text-white cursor-pointer"
                >
                  <Square size={13} />
                </button>
              ) : (
                <button
                  type="button"
                  aria-label="Send message"
                  disabled={!canSend}
                  onClick={handleSubmit}
                  className={`p-1.5 rounded-full transition-colors cursor-pointer disabled:cursor-not-allowed ${
                    isLightTheme
                      ? "bg-neutral-900 text-white hover:bg-neutral-800 disabled:bg-neutral-300 disabled:text-neutral-500"
                      : "bg-white text-black hover:bg-neutral-200 disabled:bg-neutral-800 disabled:text-neutral-500"
                  }`}
                >
                  <ArrowUp size={14} />
                </button>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
