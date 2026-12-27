import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, EyeOff } from "lucide-react";
import { useAssistant, useConversation } from "../hooks/useAssistant";
import { backendClient } from "../services/backendClient";
import { useAssistantStore } from "../stores/assistantStore";
import { MessageBubble } from "./MessageBubble";
import { TaskProgressCard } from "./TaskProgressCard";

const MESSAGE_WINDOW_STEP = 60;

export function ConversationPanel() {
  const {
    interfaceMode,
    preferences,
    resolvingApprovalKeys,
    cancelTask,
    resolveTaskApproval,
  } = useAssistant();
  const chatCfg = useAssistantStore((s) => s.appSettings?.chat);
  const {
    activeConversationId,
    activeConversationTemporary,
    messages,
    activeTask,
    speakingMessageId,
    editAndResend,
    regenerateMessage,
    speakMessage,
    stopSpeaking,
    saveCodeFile,
  } = useConversation();

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const nearBottomRef = useRef(true);
  const [showJumpToLatest, setShowJumpToLatest] = useState(false);
  const [visibleCount, setVisibleCount] = useState(MESSAGE_WINDOW_STEP);

  // Reset pagination when switching conversations
  useEffect(() => {
    setVisibleCount(MESSAGE_WINDOW_STEP);
    nearBottomRef.current = true;
    setShowJumpToLatest(false);
  }, [activeConversationId]);

  const hiddenCount = Math.max(0, messages.length - visibleCount);
  const visibleMessages = useMemo(
    () => (hiddenCount > 0 ? messages.slice(hiddenCount) : messages),
    [messages, hiddenCount]
  );

  // Smart auto-scrolling: follow only when auto_scroll setting is ON and user hasn't scrolled up
  const autoScrollEnabled = chatCfg?.auto_scroll ?? true;
  const showTimestamps = chatCfg?.show_timestamps ?? preferences.show_timestamps;
  useEffect(() => {
    if (interfaceMode !== "chat") return;
    const el = scrollRef.current;
    if (!el) return;
    if (autoScrollEnabled && nearBottomRef.current) {
      el.scrollTop = el.scrollHeight;
      return;
    }
    if (!autoScrollEnabled && messages.length > 0) {
      const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
      setShowJumpToLatest(distFromBottom > 40);
    }
  }, [messages, interfaceMode, autoScrollEnabled]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const isNear = distFromBottom < 84;
    nearBottomRef.current = isNear;
    setShowJumpToLatest(!isNear && messages.length > 0);
  };

  const scrollToLatest = () => {
    const el = scrollRef.current;
    if (!el) return;
    nearBottomRef.current = true;
    setShowJumpToLatest(false);
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  };

  // Mode A (Immersive) or empty Chat uses centered composer hero in MainLayout
  if (interfaceMode !== "chat" || messages.length === 0) {
    return null;
  }

  const widthClass =
    chatCfg?.conversation_width === "narrow"
      ? "max-w-2xl"
      : chatCfg?.conversation_width === "wide"
      ? "max-w-5xl"
      : "max-w-3xl";
  const spacingClass =
    chatCfg?.message_spacing === "compact"
      ? "space-y-3"
      : chatCfg?.message_spacing === "spacious"
      ? "space-y-7"
      : "space-y-5";
  const fontClass =
    chatCfg?.font_size === "sm"
      ? "text-[12.5px]"
      : chatCfg?.font_size === "lg"
      ? "text-[16px]"
      : "text-[14px]";

  return (
    <div className={`relative flex-1 min-h-0 w-full ${widthClass} mx-auto px-4 flex flex-col ${fontClass}`}>
      {activeConversationTemporary && (
        <div className="mb-2 flex items-center justify-center">
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-500/10 border border-amber-400/25 text-[11px] text-amber-200/90">
            <EyeOff size={12} />
            Temporary Chat — Not saved to conversation history or permanent memory
          </span>
        </div>
      )}

      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className={`flex-1 min-h-0 overflow-y-auto thin-scrollbar px-2 sm:px-4 py-4 ${spacingClass}`}
      >
        {hiddenCount > 0 && (
          <div className="flex justify-center">
            <button
              type="button"
              onClick={() => setVisibleCount((n) => n + MESSAGE_WINDOW_STEP)}
              className="text-xs px-3 py-1 rounded-full bg-neutral-900/90 border border-neutral-800 text-neutral-400 hover:text-white transition-colors cursor-pointer"
            >
              Show earlier messages ({hiddenCount} hidden)
            </button>
          </div>
        )}

        {visibleMessages.map((m) => (
          <MessageBubble
            key={m.id}
            message={m}
            showTimestamp={showTimestamps}
            isSpeakingThis={speakingMessageId === m.id}
            onEditResend={editAndResend}
            onRegenerate={regenerateMessage}
            onSpeak={speakMessage}
            onStopSpeaking={stopSpeaking}
            onSaveCodeFile={saveCodeFile}
          />
        ))}
      </div>

      {activeTask && (
        <div className="px-2 sm:px-4 pt-1 pb-2 shrink-0">
          <TaskProgressCard
            task={activeTask}
            resolvingApprovalKeys={resolvingApprovalKeys}
            onCancel={(tid, cid) => cancelTask(tid, cid)}
            onResolveApproval={(tid, aid, dec, cid) => resolveTaskApproval(tid, aid, dec, cid)}
            onOpenUrl={(url) => void backendClient.openManagedBrowserUrl(url, true)}
            onRevealPath={(path) => void backendClient.revealInFinder(path)}
          />
        </div>
      )}

      {showJumpToLatest && (
        <div className="pointer-events-none absolute bottom-3 inset-x-0 flex justify-center">
          <button
            type="button"
            onClick={scrollToLatest}
            className="pointer-events-auto flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-neutral-900/95 border border-neutral-700 text-xs text-neutral-200 hover:text-white shadow-xl backdrop-blur-md transition-all cursor-pointer"
          >
            <ArrowDown size={13} />
            <span>Scroll to latest</span>
          </button>
        </div>
      )}
    </div>
  );
}
