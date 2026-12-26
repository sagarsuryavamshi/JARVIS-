import { Suspense, lazy, memo, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  FileCode2,
  FileText,
  Image as ImageIcon,
  Pencil,
  RotateCcw,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { ChatMessage } from "../types/assistant";
import { SearchSourcesList } from "./SearchSourcesList";

const MarkdownRenderer = lazy(() =>
  import("./MarkdownRenderer").then((m) => ({ default: m.MarkdownRenderer }))
);

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

interface MessageBubbleProps {
  message: ChatMessage;
  showTimestamp: boolean;
  isSpeakingThis: boolean;
  onEditResend: (messageId: string, newContent: string) => void;
  onRegenerate: (messageId: string) => void;
  onSpeak: (messageId: string, text: string) => void;
  onStopSpeaking: () => void;
  onSaveCodeFile: (filename: string, content: string) => void;
}

const LONG_MSG_THRESHOLD = 3200;

export const MessageBubble = memo(function MessageBubble({
  message,
  showTimestamp,
  isSpeakingThis,
  onEditResend,
  onRegenerate,
  onSpeak,
  onStopSpeaking,
  onSaveCodeFile,
}: MessageBubbleProps) {
  const [copied, setCopied] = useState(false);
  const [editing, setEditing] = useState(false);
  const [editDraft, setEditDraft] = useState(message.content);
  const [expandedLong, setExpandedLong] = useState(false);

  const isUser = message.role === "user";
  const isFriday =
    message.personalityId?.toLowerCase() === "friday" ||
    message.speaker.toLowerCase().includes("friday");

  const isLong = !isUser && !message.streaming && message.content.length > LONG_MSG_THRESHOLD;
  const visibleContent =
    isLong && !expandedLong
      ? `${message.content.slice(0, LONG_MSG_THRESHOLD)}\n\n…`
      : message.content;

  const handleCopy = async () => {
    try {
      const selected = window.getSelection()?.toString()?.trim();
      await navigator.clipboard.writeText(selected || message.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard restriction
    }
  };

  if (isUser) {
    return (
      <div className="group flex flex-col items-end gap-1.5">
        {message.attachments && message.attachments.length > 0 && (
          <div className="flex flex-wrap justify-end gap-2 max-w-[82%]">
            {message.attachments.map((att) => (
              <div
                key={att.id}
                className="flex items-center gap-2 rounded-xl bg-neutral-900/90 border border-neutral-800/80 px-2.5 py-1.5 text-xs text-neutral-300"
              >
                {att.thumbnail_data_url ? (
                  <img
                    src={att.thumbnail_data_url}
                    alt={att.name}
                    className="w-8 h-8 rounded object-cover border border-neutral-800"
                  />
                ) : att.kind === "image" ? (
                  <ImageIcon size={14} className="text-neutral-400" />
                ) : att.kind === "code" ? (
                  <FileCode2 size={14} className="text-sky-400" />
                ) : (
                  <FileText size={14} className="text-neutral-400" />
                )}
                <div className="flex flex-col leading-tight">
                  <span className="truncate max-w-[160px] text-neutral-200">{att.name}</span>
                  <span className="text-[10px] text-neutral-500">{formatBytes(att.size_bytes)}</span>
                </div>
              </div>
            ))}
          </div>
        )}

        {editing ? (
          <div className="w-full max-w-[84%] rounded-2xl bg-neutral-900 border border-neutral-700 p-3 space-y-2">
            <textarea
              value={editDraft}
              rows={3}
              onChange={(e) => setEditDraft(e.target.value)}
              className="w-full resize-y bg-transparent text-sm text-white focus:outline-none thin-scrollbar"
            />
            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setEditing(false);
                  setEditDraft(message.content);
                }}
                className="text-xs px-3 py-1 rounded-full bg-neutral-800 text-neutral-300 hover:text-white cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => {
                  setEditing(false);
                  if (editDraft.trim()) onEditResend(message.id, editDraft.trim());
                }}
                className="text-xs px-3 py-1 rounded-full bg-white text-black hover:bg-neutral-200 cursor-pointer"
              >
                Save & Resend
              </button>
            </div>
          </div>
        ) : (
          <div className="rounded-2xl bg-neutral-900/95 border border-neutral-800/80 px-4 py-2.5 max-w-[78%] text-[1em] leading-relaxed text-neutral-100 whitespace-pre-wrap break-words">
            {message.content}
          </div>
        )}

        <div className="flex items-center gap-2 px-1">
          {showTimestamp && (
            <span className="text-[10px] text-neutral-500">{formatTime(message.timestamp)}</span>
          )}
          <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 focus-within:opacity-100 transition-opacity">
            <button
              type="button"
              onClick={() => void handleCopy()}
              title="Copy message"
              className="p-1 rounded text-neutral-500 hover:text-neutral-200 cursor-pointer"
            >
              {copied ? <Check size={12} className="text-emerald-400" /> : <Copy size={12} />}
            </button>
            <button
              type="button"
              onClick={() => {
                setEditDraft(message.content);
                setEditing(true);
              }}
              title="Edit and resend"
              className="p-1 rounded text-neutral-500 hover:text-neutral-200 cursor-pointer"
            >
              <Pencil size={12} />
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="group flex flex-col items-start gap-1">
      <div className="flex items-center gap-2 px-0.5">
        <span
          className={`text-[10px] tracking-[0.2em] uppercase font-medium ${
            isFriday ? "text-pink-300/85" : "text-sky-300/85"
          }`}
        >
          {message.speaker}
        </span>
        {showTimestamp && (
          <span className="text-[10px] text-neutral-600">{formatTime(message.timestamp)}</span>
        )}
        {message.stopped && (
          <span className="text-[10px] px-1.5 py-0.5 rounded bg-neutral-900 text-neutral-400 border border-neutral-800">
            Stopped
          </span>
        )}
      </div>

      <div className="w-full max-w-[92%] pl-0.5">
        {visibleContent ? (
          <Suspense
            fallback={
              <div className="text-[1em] leading-[1.62] text-neutral-200 whitespace-pre-wrap">
                {visibleContent}
              </div>
            }
          >
            <MarkdownRenderer content={visibleContent} onSaveFile={onSaveCodeFile} />
          </Suspense>
        ) : message.streaming ? (
          <span className="text-sm text-neutral-400 animate-pulse">…</span>
        ) : null}

        {message.error && (
          <div className="mt-2 text-xs text-rose-400/90 bg-rose-950/20 border border-rose-500/25 rounded-xl px-3 py-2">
            {message.error}
          </div>
        )}

        {isLong && (
          <button
            type="button"
            onClick={() => setExpandedLong((v) => !v)}
            className="mt-2 inline-flex items-center gap-1 text-xs text-neutral-400 hover:text-white cursor-pointer"
          >
            {expandedLong ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            {expandedLong ? "Show less" : "Show full response"}
          </button>
        )}

        {message.toolsUsed && message.toolsUsed.length > 0 && (
          <div className="mt-1.5 text-[10.5px] text-neutral-500">
            Used: {message.toolsUsed.join(", ")}
          </div>
        )}

        {!message.streaming && message.sources && message.sources.length > 0 && (
          <SearchSourcesList sources={message.sources} />
        )}
      </div>

      {!message.streaming && (
        <div className="flex items-center gap-1.5 opacity-0 group-hover:opacity-100 focus-within:opacity-100 transition-opacity pt-0.5">
          <button
            type="button"
            onClick={() => void handleCopy()}
            title="Copy response (or selected text)"
            className="flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] text-neutral-500 hover:text-neutral-200 hover:bg-neutral-900/70 transition-colors cursor-pointer"
          >
            {copied ? <Check size={12} className="text-emerald-400" /> : <Copy size={12} />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>

          <button
            type="button"
            onClick={() => onRegenerate(message.id)}
            title={message.error || message.stopped ? "Retry response" : "Regenerate response"}
            className="flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] text-neutral-500 hover:text-neutral-200 hover:bg-neutral-900/70 transition-colors cursor-pointer"
          >
            <RotateCcw size={12} />
            <span>{message.error || message.stopped ? "Retry" : "Regenerate"}</span>
          </button>

          {message.content.trim() && (
            isSpeakingThis ? (
              <button
                type="button"
                onClick={onStopSpeaking}
                title="Stop reading aloud"
                className="flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] text-amber-300 bg-amber-500/10 hover:bg-amber-500/20 transition-colors cursor-pointer"
              >
                <VolumeX size={12} />
                <span>Stop reading</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => onSpeak(message.id, message.content)}
                title="Read response aloud"
                className="flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] text-neutral-500 hover:text-neutral-200 hover:bg-neutral-900/70 transition-colors cursor-pointer"
              >
                <Volume2 size={12} />
                <span>Read aloud</span>
              </button>
            )
          )}
        </div>
      )}
    </div>
  );
});
