import { useState, type ReactNode } from "react";
import { RotateCcw } from "lucide-react";

export function SectionHeader({
  title,
  description,
  onResetCategory,
  resetLabel = "Reset Section",
}: {
  title: string;
  description: string;
  onResetCategory?: () => void;
  resetLabel?: string;
}) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-3 pb-4 border-b border-white/10">
      <div>
        <h3 className="text-base font-semibold text-white tracking-tight">{title}</h3>
        <p className="text-xs text-neutral-400 mt-0.5">{description}</p>
      </div>
      {onResetCategory && (
        <button
          type="button"
          onClick={onResetCategory}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-[11px] bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-neutral-300 hover:text-white transition-colors cursor-pointer"
        >
          <RotateCcw size={12} />
          {resetLabel}
        </button>
      )}
    </div>
  );
}

export function SettingRow({
  label,
  description,
  restartRequired,
  onReset,
  children,
}: {
  label: string;
  description?: string;
  restartRequired?: boolean;
  onReset?: () => void;
  children: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-4 py-2.5">
      <div className="min-w-[200px] flex-1">
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium text-neutral-100">{label}</span>
          {restartRequired && (
            <span
              title="Takes effect when you quit and reopen the JARVIS application (no Mac restart needed)"
              className="px-1.5 py-0.5 rounded text-[9px] uppercase tracking-wider bg-amber-500/15 border border-amber-400/30 text-amber-300"
            >
              Restart App
            </span>
          )}
          {onReset && (
            <button
              type="button"
              onClick={onReset}
              title={`Reset ${label}`}
              className="p-0.5 rounded text-neutral-500 hover:text-white cursor-pointer"
            >
              <RotateCcw size={11} />
            </button>
          )}
        </div>
        {description && <p className="text-[11px] text-neutral-400 mt-0.5">{description}</p>}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}

export function ToggleSwitch({
  checked,
  onChange,
  accentClass = "bg-sky-500",
  disabled,
  ariaLabel,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  accentClass?: string;
  disabled?: boolean;
  ariaLabel?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={ariaLabel}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative w-9 h-5 rounded-full transition-colors cursor-pointer disabled:opacity-40 ${
        checked ? accentClass : "bg-neutral-700"
      }`}
    >
      <span
        className={`absolute top-0.5 left-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform ${
          checked ? "translate-x-4" : "translate-x-0"
        }`}
      />
    </button>
  );
}

export function SliderControl({
  value,
  min,
  max,
  step = 0.05,
  onChange,
  format = (v) => String(v),
}: {
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (next: number) => void;
  format?: (v: number) => string;
}) {
  return (
    <div className="flex items-center gap-2.5">
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-28 sm:w-32 accent-sky-400 cursor-pointer"
      />
      <span className="w-12 text-right text-[11px] font-mono text-neutral-300">
        {format(value)}
      </span>
    </div>
  );
}

export function SettingCard({ children, className = "", title }: { children: ReactNode; className?: string; title?: string }) {
  return (
    <div className={`rounded-2xl bg-neutral-900/60 border border-neutral-800/80 px-4 py-1.5 divide-y divide-white/8 ${className}`}>
      {title && (
        <div className="py-2 text-[10.5px] font-semibold uppercase tracking-wider text-neutral-400">
          {title}
        </div>
      )}
      {children}
    </div>
  );
}

export function HexRgbColorInput({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (hex: string) => void;
}) {
  const [hexDraft, setHexDraft] = useState(value);
  const clean = value.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16) || 0;
  const g = parseInt(clean.slice(2, 4), 16) || 0;
  const b = parseInt(clean.slice(4, 6), 16) || 0;

  const setRgb = (nr: number, ng: number, nb: number) => {
    const clamp8 = (n: number) => Math.max(0, Math.min(255, Math.round(n)));
    const toH = (n: number) => clamp8(n).toString(16).padStart(2, "0");
    const next = `#${toH(nr)}${toH(ng)}${toH(nb)}`;
    setHexDraft(next);
    onChange(next);
  };

  return (
    <div className="rounded-xl bg-black/30 border border-white/10 p-2.5 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium text-neutral-200">{label}</span>
        <div className="flex items-center gap-1.5">
          <input
            type="color"
            value={/^#[0-9a-fA-F]{6}$/.test(value) ? value : "#38bdf8"}
            onChange={(e) => {
              setHexDraft(e.target.value);
              onChange(e.target.value);
            }}
            className="h-6 w-7 rounded border border-white/15 bg-transparent cursor-pointer"
          />
          <input
            type="text"
            value={hexDraft === value ? value : hexDraft}
            onChange={(e) => {
              const v = e.target.value;
              setHexDraft(v);
              if (/^#[0-9a-fA-F]{6}$/.test(v)) {
                onChange(v);
              }
            }}
            onBlur={() => setHexDraft(value)}
            className="w-20 rounded-lg bg-black/40 border border-white/10 px-2 py-1 text-[11px] font-mono text-white"
          />
        </div>
      </div>
      <div className="grid grid-cols-3 gap-1.5 text-[10px]">
        {(
          [
            ["R", r, (v: number) => setRgb(v, g, b)],
            ["G", g, (v: number) => setRgb(r, v, b)],
            ["B", b, (v: number) => setRgb(r, g, v)],
          ] as const
        ).map(([ch, num, setter]) => (
          <label key={ch} className="flex items-center gap-1 rounded-lg bg-black/30 px-1.5 py-0.5 text-neutral-400">
            <span>{ch}</span>
            <input
              type="number"
              min={0}
              max={255}
              value={num}
              onChange={(e) => setter(Number(e.target.value) || 0)}
              className="w-full bg-transparent text-white focus:outline-none font-mono"
            />
          </label>
        ))}
      </div>
    </div>
  );
}
