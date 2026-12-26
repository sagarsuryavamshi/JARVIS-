import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  Camera,
  FileCode2,
  FileText,
  Image as ImageIcon,
  Mic,
  MicOff,
  Monitor,
  Paperclip,
  Power,
  Square,
  VolumeX,
  X,
} from "lucide-react";
import {
  useAssistant,
  useAudioState,
  useBackend,
  useConversation,
  usePersonality,
} from "../hooks/useAssistant";
import { useAssistantStore } from "../stores/assistantStore";
import { ComposerSnowCap } from "./WinterSnowEffect";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ChatInputBar() {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const { connected } = useBackend();
  const { operationalState, interfaceMode, setInterfaceMode } = useAssistant();
  const { personality } = usePersonality();
  const {
    draft,
    setDraft,
    stagedAttachments,
    uploadFile,
    removeAttachment,
    captureScreen,
    captureCamera,
    sendMessage,
    isStreaming,
    cancelRequest,
  } = useConversation();
  const { mic, toggleMic } = useAudioState();

  const [uploading, setUploading] = useState(false);
  const [attachError, setAttachError] = useState<string | null>(null);
  const [voicePending, setVoicePending] = useState(false);
  const voiceCooldownRef = useRef(0);
  const enterToSend = useAssistantStore((s) => s.appSettings?.chat.enter_to_send ?? true);
  const resolvedTheme = useAssistantStore((s) => s.resolvedTheme);
  const reducedMotionPref = useAssistantStore((s) => s.reducedMotionPref);
  const isWinterTheme = resolvedTheme === "winter_charcoal";

  const isFriday = personality.id.toLowerCase() === "friday";

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`;
  }, [draft, interfaceMode]);

  const handleFiles = async (files: FileList | File[]) => {
    const list = Array.from(files);
    if (list.length === 0) return;
    setAttachError(null);
    setUploading(true);
    try {
      for (const file of list) {
        await uploadFile(file, file.name);
      }
    } catch (err) {
      setAttachError(err instanceof Error ? err.message : "Failed to attach file.");
    } finally {
      setUploading(false);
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
    setAttachError(null);
    setUploading(true);
    try {
      await captureScreen();
    } catch (err) {
      setAttachError(err instanceof Error ? err.message : "Screen capture failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleCaptureCamera = async () => {
    if (!connected || uploading) return;
    setAttachError(null);
    setUploading(true);
    try {
      await captureCamera();
    } catch (err) {
      setAttachError(err instanceof Error ? err.message : "Camera capture failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleSubmit = () => {
    if (!connected || isStreaming || uploading) return;
    if (!draft.trim() && stagedAttachments.length === 0) return;
    setAttachError(null);
    sendMessage(draft);
  };

  const canSend = connected && !uploading && (draft.trim().length > 0 || stagedAttachments.length > 0);

  return (
    <div className="w-full max-w-3xl mx-auto px-4 pb-5 pt-2">
      {attachError && (
        <div className="mb-2 flex items-center justify-between rounded-xl bg-rose-950/35 border border-rose-500/30 px-3 py-1.5 text-xs text-rose-300">
          <span>{attachError}</span>
          <button
            type="button"
            onClick={() => setAttachError(null)}
            className="text-rose-300/80 hover:text-white cursor-pointer"
          >
            <X size={13} />
          </button>
        </div>
      )}

      {stagedAttachments.length > 0 && (
        <div className="mb-2 flex flex-wrap gap-2">
          {stagedAttachments.map((att) => (
            <div
              key={att.id}
              className="flex items-center gap-2 rounded-xl bg-neutral-900/95 border border-neutral-800/85 pl-2 pr-1.5 py-1.5 text-xs text-neutral-200"
            >
              {att.thumbnail_data_url ? (
                <img
                  src={att.thumbnail_data_url}
                  alt={att.name}
                  className="w-8 h-8 rounded-lg object-cover border border-neutral-800"
                />
              ) : att.kind === "image" ? (
                <ImageIcon size={15} className="text-neutral-400" />
              ) : att.kind === "code" ? (
                <FileCode2 size={15} className="text-sky-400" />
              ) : (
                <FileText size={15} className="text-neutral-400" />
              )}
              <div className="flex flex-col leading-tight max-w-[150px]">
                <span className="truncate text-[11.5px]">{att.name}</span>
                <span className="text-[10px] text-neutral-500">
                  {formatBytes(att.size_bytes)}
                  {att.warnings && att.warnings.length > 0 ? " · warning" : ""}
                </span>
              </div>
              <button
                type="button"
                aria-label={`Remove ${att.name}`}
                onClick={() => void removeAttachment(att.id)}
                className="p-1 rounded-full text-neutral-500 hover:text-white hover:bg-neutral-800 cursor-pointer"
              >
                <X size={12} />
              </button>
            </div>
          ))}
        </div>
      )}

      <div
        className={`relative flex items-end gap-1.5 rounded-3xl border px-3 py-2 transition-colors duration-500 ${
          isWinterTheme
            ? "bg-[#303030]/96 border-white/10 shadow-[0_14px_38px_rgba(0,0,0,0.40)]"
            : "bg-neutral-900/90 border-neutral-800/80"
        } ${
          isFriday ? "focus-within:border-pink-400/50" : "focus-within:border-sky-400/50"
        }`}
      >
        {isWinterTheme && (
          <ComposerSnowCap paused={reducedMotionPref === "reduced"} />
        )}
        <input
          ref={fileInputRef}
          type="file"
          multiple
          className="hidden"
          onChange={(e) => {
            if (e.target.files) void handleFiles(e.target.files);
            e.target.value = "";
          }}
        />

        <button
          type="button"
          disabled={!connected || uploading}
          title="Attach image, document, or code file"
          aria-label="Attach file"
          onClick={() => fileInputRef.current?.click()}
          className="p-2 rounded-full text-neutral-400 hover:text-white hover:bg-neutral-800 transition-colors cursor-pointer disabled:opacity-40"
        >
          <Paperclip size={16} />
        </button>

        <button
          type="button"
          disabled={!connected || uploading}
          title="Capture active screen"
          aria-label="Capture screen"
          onClick={() => void handleCaptureScreen()}
          className="hidden sm:inline-flex p-2 rounded-full text-neutral-400 hover:text-white hover:bg-neutral-800 transition-colors cursor-pointer disabled:opacity-40"
        >
          <Monitor size={15} />
        </button>

        <button
          type="button"
          disabled={!connected || uploading}
          title="Take camera snapshot"
          aria-label="Capture camera frame"
          onClick={() => void handleCaptureCamera()}
          className="hidden sm:inline-flex p-2 rounded-full text-neutral-400 hover:text-white hover:bg-neutral-800 transition-colors cursor-pointer disabled:opacity-40"
        >
          <Camera size={15} />
        </button>

        <textarea
          ref={textareaRef}
          rows={1}
          value={draft}
          disabled={!connected}
          placeholder={
            uploading
              ? "Processing attachment…"
              : connected
              ? "Ask anything, paste screenshot, or drop a file…"
              : "Waiting for backend…"
          }
          onChange={(e) => {
            const val = e.target.value;
            setDraft(val);
            if (interfaceMode === "immersive" && val.trim().length > 0) {
              setInterfaceMode("chat");
            }
          }}
          onPaste={(e) => void handlePaste(e)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              if (enterToSend || e.metaKey || e.ctrlKey) {
                e.preventDefault();
                handleSubmit();
              }
            }
          }}
          className="flex-1 resize-none bg-transparent text-sm text-white placeholder-neutral-500 focus:outline-none py-1.5 px-1 max-h-[168px] overflow-y-auto thin-scrollbar disabled:opacity-50"
        />

        {operationalState === "speaking" && (
          <button
            type="button"
            disabled={!connected}
            aria-label="Interrupt speech"
            title="Stop speaking"
            onClick={() => toggleMic("interrupt")}
            className="p-2 rounded-full bg-rose-500/20 text-rose-300 hover:bg-rose-500/30 transition-colors cursor-pointer"
          >
            <VolumeX size={16} />
          </button>
        )}

        {mic.active && (
          <button
            type="button"
            disabled={!connected}
            aria-label={mic.muted ? "Unmute Microphone" : "Mute Microphone"}
            title={mic.muted ? "Unmute Microphone" : "Mute Microphone"}
            onClick={() => toggleMic(mic.muted ? "unmute" : "mute")}
            className={`p-2 rounded-full transition-colors cursor-pointer ${
              mic.muted
                ? "bg-amber-500/20 text-amber-300 border border-amber-400/35 hover:bg-amber-500/30"
                : "text-neutral-300 hover:text-white hover:bg-neutral-800"
            }`}
          >
            {mic.muted ? <MicOff size={16} /> : <Mic size={16} />}
          </button>
        )}

        <button
          type="button"
          disabled={!connected || voicePending}
          aria-label={
            mic.active
              ? "Switch Off Voice Mode (Return to Text Mode)"
              : "Enable Voice Wake-Word Activation"
          }
          title={
            mic.active
              ? `Voice Activation ON (${personality.wake_phrase}) — Click to switch off to Text Mode`
              : `Text Mode (Voice OFF) — Click to enable Voice Activation (${personality.wake_phrase})`
          }
          onClick={() => {
            const now = Date.now();
            if (now - voiceCooldownRef.current < 500) return;
            voiceCooldownRef.current = now;
            setVoicePending(true);
            toggleMic(mic.active ? "stop" : "start", false);
            window.setTimeout(() => setVoicePending(false), 500);
          }}
          className={`p-2 rounded-full border transition-all duration-300 cursor-pointer disabled:opacity-60 disabled:cursor-wait ${
            voicePending ? "animate-pulse " : ""
          }${
            mic.active
              ? "bg-emerald-500/20 text-emerald-300 border-emerald-400/40 hover:bg-emerald-500/30 shadow-[0_0_12px_rgba(16,185,129,0.2)]"
              : "bg-rose-500/20 text-rose-400 border-rose-500/35 hover:bg-rose-500/30"
          }`}
        >
          <Power size={16} />
        </button>

        {isStreaming || operationalState === "executing" ? (
          <button
            type="button"
            aria-label="Stop generation"
            title="Stop generating"
            onClick={cancelRequest}
            className="p-2 rounded-full bg-neutral-800 hover:bg-neutral-700 text-white transition-colors cursor-pointer"
          >
            <Square size={15} />
          </button>
        ) : (
          <button
            type="button"
            aria-label="Send message"
            disabled={!canSend}
            onClick={handleSubmit}
            className="p-2 rounded-full bg-white text-black hover:bg-neutral-200 transition-colors cursor-pointer disabled:bg-neutral-800 disabled:text-neutral-500 disabled:cursor-not-allowed"
          >
            <ArrowUp size={17} />
          </button>
        )}
      </div>
    </div>
  );
}
