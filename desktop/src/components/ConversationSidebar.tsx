import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Archive,
  ArchiveRestore,
  Brain,
  Check,
  Download,
  Eye,
  EyeOff,
  MoreHorizontal,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Search,
  Settings,
  Trash2,
  X,
} from "lucide-react";
import { BrandLogo } from "./BrandLogo";
import { useAssistant, useConversation, usePersonality } from "../hooks/useAssistant";
import { useAssistantStore } from "../stores/assistantStore";
import { isLightThemeId } from "../theme/themeEngine";
import type { ConversationSummary } from "../types/assistant";

function groupLabel(isoDate: string): string {
  const ts = Date.parse(isoDate);
  if (!Number.isFinite(ts)) return "Recent";
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const diffDays = (startToday - ts) / 86400000;
  if (ts >= startToday) return "Today";
  if (diffDays < 1) return "Yesterday";
  if (diffDays < 7) return "Previous 7 Days";
  if (diffDays < 30) return "Previous 30 Days";
  return "Older";
}

export function ConversationSidebar({
  searchInputRef,
}: {
  searchInputRef: React.RefObject<HTMLInputElement | null>;
}) {
  const { sidebarOpen, setSidebarOpen, setSettingsOpen } = useAssistant();
  const { personality } = usePersonality();
  const {
    activeConversationId,
    activeConversationTemporary,
    conversations,
    newConversation,
    openConversation,
    searchConversations,
    renameConversation,
    pinConversation,
    archiveConversation,
    deleteConversation,
    exportConversation,
  } = useConversation();
  const resolvedTheme = useAssistantStore((s) => s.resolvedTheme);
  const activeDashboard = useAssistantStore((s) => s.activeDashboard);
  const taskRunning = useAssistantStore((s) => s.taskRunning);
  const pendingApproval = useAssistantStore((s) => s.pendingApproval);
  const setActiveDashboard = useAssistantStore((s) => s.setActiveDashboard);
  const isLightTheme = isLightThemeId(resolvedTheme);
  const isWinterTheme = resolvedTheme === "winter_charcoal";

  const [query, setQuery] = useState("");
  const [showArchived, setShowArchived] = useState(false);
  const [menuId, setMenuId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const debounceRef = useRef<number | null>(null);

  const isFriday = personality.id.toLowerCase() === "friday";

  useEffect(() => {
    if (!sidebarOpen || !useAssistantStore.getState().backendConnected) return;
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      void searchConversations(query).catch(() => {});
    }, 180);
    return () => {
      if (debounceRef.current) window.clearTimeout(debounceRef.current);
    };
  }, [query, sidebarOpen]);

  const { pinnedItems, grouped, archivedItems } = useMemo(() => {
    const pinned: ConversationSummary[] = [];
    const archived: ConversationSummary[] = [];
    const buckets: Record<string, ConversationSummary[]> = {
      Today: [],
      Yesterday: [],
      "Previous 7 Days": [],
      "Previous 30 Days": [],
      Older: [],
    };
    for (const c of conversations) {
      if (c.archived) {
        archived.push(c);
      } else if (c.pinned) {
        pinned.push(c);
      } else {
        const g = groupLabel(c.updated_at);
        if (!buckets[g]) buckets[g] = [];
        buckets[g].push(c);
      }
    }
    return { pinnedItems: pinned, grouped: buckets, archivedItems: archived };
  }, [conversations]);

  const renderRow = (c: ConversationSummary) => {
    const isActive = c.id === activeConversationId && !activeConversationTemporary;
    const isMenuOpen = menuId === c.id;
    const isRenaming = renamingId === c.id;
    const isDeleting = confirmDeleteId === c.id;

    const activeRowCls = isLightTheme
      ? isFriday
        ? "bg-[var(--j-surface)] border border-pink-500/35 text-[var(--j-text)] shadow-xs font-medium"
        : "bg-[var(--j-surface)] border border-sky-500/35 text-[var(--j-text)] shadow-xs font-medium"
      : isFriday
      ? "bg-pink-500/14 border border-pink-400/30 text-white font-medium"
      : "bg-sky-500/14 border border-sky-400/30 text-white font-medium";

    const idleRowCls = isLightTheme
      ? "border border-transparent text-[var(--j-text)]/80 hover:bg-[var(--j-surface)]/75 hover:text-[var(--j-text)]"
      : "border border-transparent text-neutral-400 hover:bg-white/[0.06] hover:text-neutral-100";

    const rowAccentDot = isFriday ? "bg-pink-500" : "bg-sky-500";

    return (
      <div
        key={c.id}
        className={`group relative rounded-xl transition-all duration-150 ${
          isActive ? activeRowCls : idleRowCls
        }`}
      >
        {isRenaming ? (
          <div className="flex items-center gap-1 px-2 py-1.5">
            <input
              type="text"
              value={renameText}
              autoFocus
              onChange={(e) => setRenameText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && renameText.trim()) {
                  void renameConversation(c.id, renameText.trim());
                  setRenamingId(null);
                } else if (e.key === "Escape") {
                  setRenamingId(null);
                }
              }}
              className={`flex-1 rounded-lg px-2 py-1 text-xs border focus:outline-none ${
                isLightTheme
                  ? "bg-[var(--j-surface)] border-[var(--j-border)] text-[var(--j-text)]"
                  : "bg-[#0d121d] border-white/15 text-white"
              }`}
            />
            <button
              type="button"
              onClick={() => {
                if (renameText.trim()) void renameConversation(c.id, renameText.trim());
                setRenamingId(null);
              }}
              className="p-1 text-emerald-500 hover:text-emerald-400 cursor-pointer"
            >
              <Check size={13} />
            </button>
          </div>
        ) : isDeleting ? (
          <div className="flex items-center justify-between px-2.5 py-2 text-xs">
            <span className={`truncate ${isLightTheme ? "text-rose-600 font-medium" : "text-rose-300"}`}>
              Delete chat?
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setConfirmDeleteId(null);
                  void deleteConversation(c.id);
                }}
                className={`px-2 py-0.5 rounded cursor-pointer ${
                  isLightTheme
                    ? "bg-rose-500/15 text-rose-700 hover:bg-rose-500/25"
                    : "bg-rose-500/25 text-rose-200 hover:bg-rose-500/35"
                }`}
              >
                Delete
              </button>
              <button
                type="button"
                onClick={() => setConfirmDeleteId(null)}
                className={`px-2 py-0.5 rounded cursor-pointer ${
                  isLightTheme
                    ? "bg-black/6 text-[var(--j-text-muted)] hover:text-[var(--j-text)]"
                    : "bg-white/10 text-neutral-300 hover:text-white"
                }`}
              >
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <div className="flex items-center">
            <button
              type="button"
              onClick={() => {
                setMenuId(null);
                closeDrawerOnMobile();
                void openConversation(c.id);
              }}
              className="flex-1 text-left px-3 py-2 min-w-0 cursor-pointer"
            >
              <div className="flex items-center gap-2">
                {isActive && <span className={`h-1.5 w-1.5 rounded-full shrink-0 ${rowAccentDot}`} />}
                {c.pinned && (
                  <Pin
                    size={10}
                    className={`shrink-0 ${
                      isLightTheme ? "text-[var(--j-text-muted)]" : "text-neutral-500"
                    }`}
                  />
                )}
                <span className="text-[13px] truncate">{c.title || "New Chat"}</span>
              </div>
            </button>
            <button
              type="button"
              aria-label="Conversation options"
              onClick={(e) => {
                e.stopPropagation();
                setMenuId(isMenuOpen ? null : c.id);
              }}
              className={`mr-1.5 p-1 rounded-lg transition-opacity cursor-pointer ${
                isLightTheme
                  ? "text-[var(--j-text-muted)] hover:text-[var(--j-text)] hover:bg-black/6"
                  : "text-neutral-500 hover:text-white hover:bg-white/10"
              } ${isMenuOpen ? "opacity-100" : "opacity-0 group-hover:opacity-100"}`}
            >
              <MoreHorizontal size={14} />
            </button>
          </div>
        )}

        {isMenuOpen && !isRenaming && !isDeleting && (
          <div
            className={`absolute right-2 top-9 z-40 w-44 rounded-xl border p-1.5 text-xs space-y-0.5 backdrop-blur-xl ${
              isLightTheme
                ? "bg-[var(--j-surface)]/98 border-[var(--j-border)] shadow-[0_14px_34px_rgba(36,35,31,0.14)] text-[var(--j-text)]"
                : "bg-[#0e131f]/98 border-white/12 shadow-2xl text-neutral-200"
            }`}
          >
            {[
              {
                label: "Rename",
                icon: Pencil,
                action: () => {
                  setMenuId(null);
                  setRenameText(c.title);
                  setRenamingId(c.id);
                },
              },
              {
                label: c.pinned ? "Unpin" : "Pin",
                icon: c.pinned ? PinOff : Pin,
                action: () => {
                  setMenuId(null);
                  void pinConversation(c.id, !c.pinned);
                },
              },
              {
                label: c.archived ? "Restore" : "Archive",
                icon: c.archived ? ArchiveRestore : Archive,
                action: () => {
                  setMenuId(null);
                  void archiveConversation(c.id, !c.archived);
                },
              },
              {
                label: "Export Markdown",
                icon: Download,
                action: () => {
                  setMenuId(null);
                  void exportConversation(c.id, "markdown");
                },
              },
              {
                label: "Export Text",
                icon: Download,
                action: () => {
                  setMenuId(null);
                  void exportConversation(c.id, "text");
                },
              },
            ].map(({ label, icon: RowIcon, action }) => (
              <button
                key={label}
                type="button"
                onClick={action}
                className={`w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg cursor-pointer transition-colors ${
                  isLightTheme
                    ? "text-[var(--j-text)] hover:bg-black/5"
                    : "text-neutral-300 hover:bg-white/[0.08] hover:text-white"
                }`}
              >
                <RowIcon size={12} /> {label}
              </button>
            ))}
            <div className={`my-1 h-px ${isLightTheme ? "bg-[var(--j-border)]" : "bg-white/10"}`} />
            <button
              type="button"
              onClick={() => {
                setMenuId(null);
                setConfirmDeleteId(c.id);
              }}
              className={`w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg cursor-pointer transition-colors ${
                isLightTheme
                  ? "text-rose-600 hover:bg-rose-500/10"
                  : "text-rose-400 hover:bg-rose-500/15"
              }`}
            >
              <Trash2 size={12} /> Delete
            </button>
          </div>
        )}
      </div>
    );
  };

  const closeDrawerOnMobile = () => {
    if (typeof window !== "undefined" && window.innerWidth < 768) {
      setSidebarOpen(false);
    }
  };

  return (
    <>
      {sidebarOpen && (
        <div
          aria-hidden="true"
          onClick={() => {
            setMenuId(null);
            setSidebarOpen(false);
          }}
          className={`fixed inset-0 z-30 md:hidden backdrop-blur-[3px] transition-opacity duration-200 ${
            isLightTheme ? "bg-[rgba(24,23,19,0.18)]" : "bg-[rgba(0,0,0,0.48)]"
          }`}
        />
      )}

      <aside
        aria-label="Conversation history"
        className={`fixed inset-y-0 left-0 z-40 md:relative md:inset-auto md:z-20 shrink-0 backdrop-blur-2xl flex flex-col overflow-hidden transition-all duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          isLightTheme
            ? "bg-[var(--j-bg-secondary)]/96 border-[var(--j-border)] text-[var(--j-text)] shadow-[12px_0_38px_rgba(36,35,31,0.10)] md:shadow-none"
            : isWinterTheme
            ? "bg-[#222221]/98 border-white/10 text-[#ECECEC] shadow-[16px_0_48px_rgba(0,0,0,0.55)] md:shadow-none"
            : "bg-[#090c14]/94 border-white/10 text-neutral-100 shadow-[16px_0_48px_rgba(0,0,0,0.65)] md:shadow-none"
        } ${
          sidebarOpen
            ? "w-[272px] border-r translate-x-0"
            : "w-[272px] -translate-x-full pointer-events-none md:w-0 md:translate-x-0 md:border-r-0 md:opacity-0"
        }`}
      >
        <div className="flex items-center justify-between px-4 pt-6 pb-3">
          <div className="flex items-center gap-2">
            <BrandLogo size="xs" />
            <span
              className={`text-[11px] uppercase tracking-[0.22em] font-semibold ${
                isLightTheme ? "text-[var(--j-text-muted)]" : "text-neutral-400"
              }`}
            >
              Conversations
            </span>
          </div>
          <button
            type="button"
            aria-label="Close sidebar"
            onClick={() => setSidebarOpen(false)}
            className={`p-1.5 rounded-lg transition-colors cursor-pointer ${
              isLightTheme
                ? "text-[var(--j-text-muted)] hover:text-[var(--j-text)] hover:bg-black/6"
                : "text-neutral-400 hover:text-white hover:bg-white/10"
            }`}
          >
            <X size={16} />
          </button>
        </div>

        <div className="px-3 space-y-2">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                closeDrawerOnMobile();
                void newConversation(false);
              }}
              className={`flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl border text-xs font-medium transition-colors cursor-pointer ${
                isLightTheme
                  ? "bg-[var(--j-surface)] hover:bg-[var(--j-surface)]/80 border-[var(--j-border)] text-[var(--j-text)] shadow-xs"
                  : "bg-white/10 hover:bg-white/15 border-white/12 text-white"
              }`}
            >
              <Plus size={14} /> New Chat
            </button>
            <button
              type="button"
              title="Start temporary chat (not saved to history or memory)"
              onClick={() => {
                closeDrawerOnMobile();
                void newConversation(true);
              }}
              className={`flex items-center gap-1 py-2 px-2.5 rounded-xl border text-xs transition-colors cursor-pointer ${
                activeConversationTemporary
                  ? isLightTheme
                    ? "bg-amber-500/15 border-amber-500/40 text-amber-800 font-medium"
                    : "bg-amber-500/15 border-amber-400/35 text-amber-200"
                  : isLightTheme
                  ? "bg-[var(--j-surface)]/65 hover:bg-[var(--j-surface)] border-[var(--j-border)] text-[var(--j-text-muted)] hover:text-[var(--j-text)]"
                  : "bg-white/[0.04] hover:bg-white/10 border-white/10 text-neutral-300 hover:text-white"
              }`}
            >
              <EyeOff size={14} />
              <span>Temp</span>
            </button>
          </div>

          <div className="relative flex items-center">
            <Search
              size={13}
              className={`absolute left-3 pointer-events-none ${
                isLightTheme ? "text-[var(--j-text-muted)]" : "text-neutral-500"
              }`}
            />
            <input
              ref={searchInputRef}
              type="text"
              value={query}
              placeholder="Search chats… (Cmd+K)"
              onChange={(e) => setQuery(e.target.value)}
              className={`w-full rounded-xl border pl-8 pr-7 py-1.5 text-xs focus:outline-none transition-colors ${
                isLightTheme
                  ? "bg-[var(--j-surface)] border-[var(--j-border)] text-[var(--j-text)] placeholder-[var(--j-text-muted)] focus:border-black/25"
                  : "bg-white/[0.05] border-white/10 text-white placeholder-neutral-500 focus:border-white/25"
              }`}
            />
            {query && (
              <button
                type="button"
                aria-label="Clear search"
                onClick={() => setQuery("")}
                className={`absolute right-2 cursor-pointer ${
                  isLightTheme
                    ? "text-[var(--j-text-muted)] hover:text-[var(--j-text)]"
                    : "text-neutral-500 hover:text-white"
                }`}
              >
                <X size={12} />
              </button>
            )}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto thin-scrollbar px-3 py-3 space-y-4">
          {pinnedItems.length > 0 && (
            <div>
              <div
                className={`px-2 pb-1 text-[10px] font-medium uppercase tracking-widest ${
                  isLightTheme ? "text-[var(--j-text-muted)]" : "text-neutral-500"
                }`}
              >
                Pinned
              </div>
              <div className="space-y-0.5">{pinnedItems.map(renderRow)}</div>
            </div>
          )}

          {Object.entries(grouped).map(([label, list]) =>
            list.length > 0 ? (
              <div key={label}>
                <div
                  className={`px-2 pb-1 text-[10px] font-medium uppercase tracking-widest ${
                    isLightTheme ? "text-[var(--j-text-muted)]" : "text-neutral-500"
                  }`}
                >
                  {label}
                </div>
                <div className="space-y-0.5">{list.map(renderRow)}</div>
              </div>
            ) : null
          )}

          {conversations.length === 0 && (
            <div
              className={`px-2 py-6 text-center text-xs ${
                isLightTheme ? "text-[var(--j-text-muted)]" : "text-neutral-500"
              }`}
            >
              {query ? "No matching conversations." : "No saved conversations yet."}
            </div>
          )}

          {archivedItems.length > 0 && (
            <div>
              <button
                type="button"
                onClick={() => setShowArchived((v) => !v)}
                className={`w-full flex items-center justify-between px-2 py-1 text-[10px] uppercase tracking-widest cursor-pointer ${
                  isLightTheme
                    ? "text-[var(--j-text-muted)] hover:text-[var(--j-text)]"
                    : "text-neutral-500 hover:text-neutral-300"
                }`}
              >
                <span>Archived ({archivedItems.length})</span>
                <span>{showArchived ? "Hide" : "Show"}</span>
              </button>
              {showArchived && <div className="mt-1 space-y-0.5">{archivedItems.map(renderRow)}</div>}
            </div>
          )}
        </div>

        <div
          className={`p-3 border-t space-y-1 ${
            isLightTheme ? "border-[var(--j-border)]" : "border-white/10"
          }`}
        >
          <div
            className={`px-2 pb-1 text-[10px] font-semibold uppercase tracking-wider ${
              isLightTheme ? "text-[var(--j-text-muted)]" : "text-neutral-500"
            }`}
          >
            Dashboards
          </div>
          {(
            [
              { id: "memory", label: "Memory", icon: Brain },
              { id: "vision", label: "Computer Vision", icon: Eye },
              { id: "tasks", label: "Live Activity", icon: Activity },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = activeDashboard === id;
            const badge =
              id === "tasks" && (taskRunning || Boolean(pendingApproval));
            return (
              <button
                key={id}
                type="button"
                onClick={() => {
                  setActiveDashboard(id);
                  setSidebarOpen(false);
                }}
                className={`w-full flex items-center justify-between gap-2 px-3 py-1.5 rounded-xl text-xs transition-colors cursor-pointer ${
                  active
                    ? isLightTheme
                      ? "bg-[var(--j-surface)] text-[var(--j-text)] border border-[var(--j-border)] shadow-xs font-medium"
                      : "bg-white/10 text-white font-medium"
                    : isLightTheme
                    ? "text-[var(--j-text-muted)] hover:text-[var(--j-text)] hover:bg-[var(--j-surface)]/70"
                    : "text-neutral-400 hover:text-white hover:bg-white/[0.06]"
                }`}
              >
                <span className="flex items-center gap-2">
                  <Icon size={14} />
                  <span>{label}</span>
                </span>
                {badge && <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />}
              </button>
            );
          })}
          <button
            type="button"
            onClick={() => {
              setSettingsOpen(true);
              setSidebarOpen(false);
            }}
            className={`w-full flex items-center gap-2 px-3 py-2 rounded-xl text-xs transition-colors cursor-pointer ${
              isLightTheme
                ? "text-[var(--j-text-muted)] hover:text-[var(--j-text)] hover:bg-[var(--j-surface)]/70"
                : "text-neutral-400 hover:text-white hover:bg-white/[0.06]"
            }`}
          >
            <Settings size={14} />
            <span>Settings</span>
          </button>
        </div>
      </aside>
    </>
  );
}
