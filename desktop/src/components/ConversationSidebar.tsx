import { useEffect, useMemo, useRef, useState } from "react";
import {
  Archive,
  ArchiveRestore,
  Check,
  Download,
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
import { useAssistant, useConversation, usePersonality } from "../hooks/useAssistant";
import { useAssistantStore } from "../stores/assistantStore";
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

    return (
      <div
        key={c.id}
        className={`group relative rounded-xl transition-colors ${
          isActive
            ? isFriday
              ? "bg-pink-500/12 border border-pink-400/25 text-white"
              : "bg-sky-500/12 border border-sky-400/25 text-white"
            : "border border-transparent text-neutral-400 hover:bg-neutral-900/80 hover:text-neutral-100"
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
              className="flex-1 bg-neutral-950 border border-neutral-700 rounded-lg px-2 py-1 text-xs text-white focus:outline-none"
            />
            <button
              type="button"
              onClick={() => {
                if (renameText.trim()) void renameConversation(c.id, renameText.trim());
                setRenamingId(null);
              }}
              className="p-1 text-emerald-400 hover:text-emerald-300 cursor-pointer"
            >
              <Check size={13} />
            </button>
          </div>
        ) : isDeleting ? (
          <div className="flex items-center justify-between px-2.5 py-2 text-xs">
            <span className="text-rose-300 truncate">Delete chat?</span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setConfirmDeleteId(null);
                  void deleteConversation(c.id);
                }}
                className="px-2 py-0.5 rounded bg-rose-500/25 text-rose-200 hover:bg-rose-500/35 cursor-pointer"
              >
                Delete
              </button>
              <button
                type="button"
                onClick={() => setConfirmDeleteId(null)}
                className="px-2 py-0.5 rounded bg-neutral-800 text-neutral-300 hover:text-white cursor-pointer"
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
                setSidebarOpen(false);
                void openConversation(c.id);
              }}
              className="flex-1 text-left px-3 py-2 min-w-0 cursor-pointer"
            >
              <div className="flex items-center gap-1.5">
                {c.pinned && <Pin size={10} className="shrink-0 text-neutral-500" />}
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
              className={`mr-1.5 p-1 rounded-lg text-neutral-500 hover:text-white hover:bg-neutral-800 transition-opacity cursor-pointer ${
                isMenuOpen ? "opacity-100" : "opacity-0 group-hover:opacity-100"
              }`}
            >
              <MoreHorizontal size={14} />
            </button>
          </div>
        )}

        {isMenuOpen && !isRenaming && !isDeleting && (
          <div className="absolute right-2 top-9 z-40 w-44 rounded-xl bg-neutral-950 border border-neutral-800 p-1.5 shadow-2xl text-xs space-y-0.5">
            <button
              type="button"
              onClick={() => {
                setMenuId(null);
                setRenameText(c.title);
                setRenamingId(c.id);
              }}
              className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-neutral-300 hover:bg-neutral-900 cursor-pointer"
            >
              <Pencil size={12} /> Rename
            </button>
            <button
              type="button"
              onClick={() => {
                setMenuId(null);
                void pinConversation(c.id, !c.pinned);
              }}
              className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-neutral-300 hover:bg-neutral-900 cursor-pointer"
            >
              {c.pinned ? <PinOff size={12} /> : <Pin size={12} />}
              {c.pinned ? "Unpin" : "Pin"}
            </button>
            <button
              type="button"
              onClick={() => {
                setMenuId(null);
                void archiveConversation(c.id, !c.archived);
              }}
              className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-neutral-300 hover:bg-neutral-900 cursor-pointer"
            >
              {c.archived ? <ArchiveRestore size={12} /> : <Archive size={12} />}
              {c.archived ? "Restore" : "Archive"}
            </button>
            <button
              type="button"
              onClick={() => {
                setMenuId(null);
                void exportConversation(c.id, "markdown");
              }}
              className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-neutral-300 hover:bg-neutral-900 cursor-pointer"
            >
              <Download size={12} /> Export Markdown
            </button>
            <button
              type="button"
              onClick={() => {
                setMenuId(null);
                void exportConversation(c.id, "text");
              }}
              className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-neutral-300 hover:bg-neutral-900 cursor-pointer"
            >
              <Download size={12} /> Export Text
            </button>
            <div className="my-1 h-px bg-neutral-800/80" />
            <button
              type="button"
              onClick={() => {
                setMenuId(null);
                setConfirmDeleteId(c.id);
              }}
              className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-rose-400 hover:bg-rose-950/30 cursor-pointer"
            >
              <Trash2 size={12} /> Delete
            </button>
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      {sidebarOpen && (
        <div
          aria-hidden="true"
          onClick={() => setSidebarOpen(false)}
          className="fixed inset-0 z-30 bg-black/45 backdrop-blur-[2px]"
        />
      )}

      <aside
        aria-label="Conversation history"
        className={`fixed inset-y-0 left-0 z-40 w-72 bg-[#07090f]/95 backdrop-blur-xl border-r border-neutral-800/75 flex flex-col transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full pointer-events-none"
        }`}
      >
        <div className="flex items-center justify-between px-4 pt-6 pb-3">
          <span className="text-[11px] uppercase tracking-[0.22em] text-neutral-400 font-medium">
            Conversations
          </span>
          <button
            type="button"
            aria-label="Close sidebar"
            onClick={() => setSidebarOpen(false)}
            className="p-1.5 rounded-full text-neutral-500 hover:text-white hover:bg-neutral-900 cursor-pointer"
          >
            <X size={16} />
          </button>
        </div>

        <div className="px-3 space-y-2">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                setSidebarOpen(false);
                void newConversation(false);
              }}
              className="flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl bg-neutral-900 hover:bg-neutral-800 border border-neutral-800/80 text-xs text-neutral-100 transition-colors cursor-pointer"
            >
              <Plus size={14} /> New Chat
            </button>
            <button
              type="button"
              title="Start temporary chat (not saved to history or memory)"
              onClick={() => {
                setSidebarOpen(false);
                void newConversation(true);
              }}
              className={`flex items-center gap-1 py-2 px-2.5 rounded-xl border text-xs transition-colors cursor-pointer ${
                activeConversationTemporary
                  ? "bg-amber-500/15 border-amber-400/35 text-amber-200"
                  : "bg-neutral-900/70 hover:bg-neutral-800 border-neutral-800/80 text-neutral-400 hover:text-white"
              }`}
            >
              <EyeOff size={14} />
              <span>Temp</span>
            </button>
          </div>

          <div className="relative flex items-center">
            <Search size={13} className="absolute left-3 text-neutral-500 pointer-events-none" />
            <input
              ref={searchInputRef}
              type="text"
              value={query}
              placeholder="Search chats… (Cmd+K)"
              onChange={(e) => setQuery(e.target.value)}
              className="w-full rounded-xl bg-neutral-900/80 border border-neutral-800/80 pl-8 pr-7 py-1.5 text-xs text-white placeholder-neutral-500 focus:outline-none focus:border-neutral-700"
            />
            {query && (
              <button
                type="button"
                aria-label="Clear search"
                onClick={() => setQuery("")}
                className="absolute right-2 text-neutral-500 hover:text-white cursor-pointer"
              >
                <X size={12} />
              </button>
            )}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto thin-scrollbar px-3 py-3 space-y-4">
          {pinnedItems.length > 0 && (
            <div>
              <div className="px-2 pb-1 text-[10px] uppercase tracking-widest text-neutral-500">
                Pinned
              </div>
              <div className="space-y-0.5">{pinnedItems.map(renderRow)}</div>
            </div>
          )}

          {Object.entries(grouped).map(([label, list]) =>
            list.length > 0 ? (
              <div key={label}>
                <div className="px-2 pb-1 text-[10px] uppercase tracking-widest text-neutral-500">
                  {label}
                </div>
                <div className="space-y-0.5">{list.map(renderRow)}</div>
              </div>
            ) : null
          )}

          {conversations.length === 0 && (
            <div className="px-2 py-6 text-center text-xs text-neutral-600">
              {query ? "No matching conversations." : "No saved conversations yet."}
            </div>
          )}

          {archivedItems.length > 0 && (
            <div>
              <button
                type="button"
                onClick={() => setShowArchived((v) => !v)}
                className="w-full flex items-center justify-between px-2 py-1 text-[10px] uppercase tracking-widest text-neutral-500 hover:text-neutral-300 cursor-pointer"
              >
                <span>Archived ({archivedItems.length})</span>
                <span>{showArchived ? "Hide" : "Show"}</span>
              </button>
              {showArchived && <div className="mt-1 space-y-0.5">{archivedItems.map(renderRow)}</div>}
            </div>
          )}
        </div>

        <div className="p-3 border-t border-neutral-800/75">
          <button
            type="button"
            onClick={() => {
              setSettingsOpen(true);
              setSidebarOpen(false);
            }}
            className="w-full flex items-center gap-2 px-3 py-2 rounded-xl text-xs text-neutral-400 hover:text-white hover:bg-neutral-900 transition-colors cursor-pointer"
          >
            <Settings size={14} />
            <span>Settings</span>
          </button>
        </div>
      </aside>
    </>
  );
}
