import { useEffect, useState } from "react";
import { Maximize2, X } from "lucide-react";
import { useAssistantStore } from "../stores/assistantStore";
import { isLightThemeId } from "../theme/themeEngine";

interface FloatingResponseBubbleProps {
  text: string;
  speaker: string;
  isFriday: boolean;
  alignSide: "left" | "right";
  onExpand: () => void;
  onDismiss: () => void;
}

export function FloatingResponseBubble({
  text,
  speaker,
  isFriday,
  alignSide,
  onExpand,
  onDismiss,
}: FloatingResponseBubbleProps) {
  const [hovered, setHovered] = useState(false);
  const resolvedTheme = useAssistantStore((s) => s.resolvedTheme);
  const isLightTheme = isLightThemeId(resolvedTheme);

  useEffect(() => {
    if (hovered) return;
    const id = window.setTimeout(() => onDismiss(), 6200);
    return () => window.clearTimeout(id);
  }, [hovered, text, onDismiss]);

  const preview = text.length > 190 ? `${text.slice(0, 187).trim()}…` : text;
  const accentBorder = isFriday ? "border-pink-400/35" : "border-sky-400/35";
  const accentLabel = isLightTheme
    ? isFriday
      ? "text-pink-700"
      : "text-sky-700"
    : isFriday
    ? "text-pink-300"
    : "text-sky-300";

  return (
    <div
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      onClick={onExpand}
      role="status"
      title="Click to open Quick Chat"
      className={`pointer-events-auto group w-[290px] max-w-[290px] rounded-2xl backdrop-blur-2xl border px-3.5 py-2.5 cursor-pointer transition-all duration-200 ${
        isLightTheme
          ? "bg-[var(--j-surface)]/95 border-[var(--j-border)] text-[var(--j-text)] shadow-[0_14px_38px_rgba(36,35,31,0.16)] hover:bg-[var(--j-surface)]"
          : `bg-neutral-950/92 ${accentBorder} text-white shadow-[0_18px_48px_rgba(0,0,0,0.62)] hover:bg-neutral-900/95`
      } ${alignSide === "left" ? "text-left" : "text-left"}`}
    >
      <div className="flex items-center justify-between gap-2 mb-1">
        <span className={`text-[10px] font-medium tracking-[0.18em] uppercase ${accentLabel}`}>
          {speaker}
        </span>
        <div className="flex items-center gap-1 opacity-75 group-hover:opacity-100">
          <Maximize2 size={11} className="text-neutral-400" />
          <button
            type="button"
            aria-label="Dismiss bubble"
            onClick={(e) => {
              e.stopPropagation();
              onDismiss();
            }}
            className="p-0.5 rounded-full text-neutral-400 hover:text-white hover:bg-white/10 transition-colors"
          >
            <X size={11} />
          </button>
        </div>
      </div>
      <p className="text-[12.5px] leading-relaxed text-neutral-100 break-words m-0">{preview}</p>
      {text.length > 190 && (
        <span className="mt-1 inline-block text-[10px] text-neutral-400 group-hover:text-neutral-200">
          Click to view full reply
        </span>
      )}
    </div>
  );
}
