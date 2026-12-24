import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, EyeOff } from "lucide-react";
import { useAssistant, useConversation } from "../hooks/useAssistant";
import { MessageBubble } from "./MessageBubble";

const MESSAGE_WINDOW_STEP = 60;

export function ConversationPanel() {
  const { interfaceMode, preferences } = useAssistant();
  const {
    activeConversationId,
    activeConversationTemporary,
    messages,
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

  // Smart auto-scrolling: follow only if the user hasn't scrolled up to read earlier messages
  useEffect(() => {
    if (interfaceMode !== "chat") return;
    const el = scrollRef.current;
    if (!el || !nearBottomRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [messages, interfaceMode]);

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

  // Mode A (Immersive): subtle live voice subtitle snippet only when last message just arrived & user is in voice orb view
  if (interfaceMode !== "chat") {
    return null;
  }

  return (
    <div className="relative flex-1 min-h-0 w-full max-w-3xl mx-auto px-4 flex flex-col">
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
        className="flex-1 min-h-0 overflow-y-auto thin-scrollbar px-2 sm:px-4 py-4 space-y-5"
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

        {messages.length === 0 ? (
          <div className="h-full min-h-[160px] flex flex-col items-center justify-center text-center text-neutral-500 text-sm">
            <p className="text-neutral-400">
              {activeConversationTemporary
                ? "Ask privately in Temporary Chat."
                : "Start a conversation by typing, speaking, or dropping a file."}
            </p>
          </div>
        ) : (
          visibleMessages.map((m) => (
            <MessageBubble
              key={m.id}
              message={m}
              showTimestamp={preferences.show_timestamps}
              isSpeakingThis={speakingMessageId === m.id}
              onEditResend={editAndResend}
              onRegenerate={regenerateMessage}
              onSpeak={speakMessage}
              onStopSpeaking={stopSpeaking}
              onSaveCodeFile={saveCodeFile}
            />
          ))
        )}
      </div>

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
