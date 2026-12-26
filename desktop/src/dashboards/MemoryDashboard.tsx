import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CheckSquare,
  Download,
  Edit3,
  Pin,
  PinOff,
  Plus,
  Search,
  Square,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { backendClient } from "../services/backendClient";
import type { MemoryItem, MemoryStats, MemoryUiCategory } from "../types/assistant";

interface MemoryDashboardProps {
  accentHex: string;
  isFriday: boolean;
}

const CATEGORIES: Array<{ id: "all" | "pinned" | MemoryUiCategory; label: string }> = [
  { id: "all", label: "All" },
  { id: "pinned", label: "Pinned" },
  { id: "personal_info", label: "Personal Info" },
  { id: "preferences", label: "Preferences" },
  { id: "education", label: "Education" },
  { id: "projects", label: "Projects" },
  { id: "programming_preferences", label: "Programming" },
  { id: "important_dates", label: "Dates" },
  { id: "relationships", label: "Relationships" },
  { id: "custom_instructions", label: "Instructions" },
  { id: "general", label: "General" },
];

const EDITABLE_CATEGORIES: Array<{ id: MemoryUiCategory; label: string }> = CATEGORIES.filter(
  (c): c is { id: MemoryUiCategory; label: string } => c.id !== "all" && c.id !== "pinned"
);

function formatDate(iso?: string | null): string | null {
  if (!iso) return null;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return null;
  return d.toLocaleString([], {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function labelForCategory(cat?: string): string {
  const found = CATEGORIES.find((c) => c.id === cat);
  return found ? found.label : cat || "General";
}

export function MemoryDashboard({ isFriday }: MemoryDashboardProps) {
  const [items, setItems] = useState<MemoryItem[]>([]);
  const [stats, setStats] = useState<MemoryStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [activeCategory, setActiveCategory] = useState<"all" | "pinned" | MemoryUiCategory>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());

  // Add / Edit state
  const [editorOpen, setEditorOpen] = useState(false);
  const [editingItem, setEditingItem] = useState<MemoryItem | null>(null);
  const [formContent, setFormContent] = useState("");
  const [formCategory, setFormCategory] = useState<MemoryUiCategory>("general");
  const [formPinned, setFormPinned] = useState(false);
  const [saving, setSaving] = useState(false);

  // Explicit destructive confirmations
  const [confirmAction, setConfirmAction] = useState<
    | { type: "single"; id: string; preview: string }
    | { type: "bulk"; ids: string[] }
    | { type: "category"; category: MemoryUiCategory; label: string }
    | { type: "all" }
    | null
  >(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const accentBorder = isFriday ? "border-pink-400/35" : "border-sky-400/35";
  const accentText = isFriday ? "text-pink-300" : "text-sky-300";
  const accentPill = isFriday
    ? "bg-pink-500/15 border-pink-400/40 text-pink-200"
    : "bg-sky-500/15 border-sky-400/40 text-sky-200";

  const refreshData = useCallback(async (query?: string, cat?: "all" | "pinned" | MemoryUiCategory) => {
    setError(null);
    try {
      const q = (query ?? searchQuery).trim();
      const targetCat = cat ?? activeCategory;
      const [statsRes, memsRes] = await Promise.all([
        backendClient.getMemoryStats(),
        q
          ? backendClient.searchMemories(q, 50)
          : backendClient.listMemories({
              ui_category: targetCat === "pinned" || targetCat === "all" ? "all" : targetCat,
              limit: 300,
            }),
      ]);
      setStats(statsRes);
      setItems(memsRes);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load memories.");
    } finally {
      setLoading(false);
    }
  }, [activeCategory, searchQuery]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refreshData(searchQuery, activeCategory);
    }, searchQuery.trim() ? 180 : 0);
    return () => window.clearTimeout(timer);
  }, [searchQuery, activeCategory, refreshData]);

  const visibleItems = useMemo(() => {
    let list = items;
    if (activeCategory === "pinned") {
      list = list.filter((m) => Boolean(m.pinned));
    } else if (activeCategory !== "all" && searchQuery.trim()) {
      list = list.filter((m) => (m.ui_category || "general") === activeCategory);
    }
    return list;
  }, [items, activeCategory, searchQuery]);

  const openAddModal = () => {
    setEditingItem(null);
    setFormContent("");
    setFormCategory(
      activeCategory !== "all" && activeCategory !== "pinned" ? activeCategory : "general"
    );
    setFormPinned(false);
    setEditorOpen(true);
  };

  const openEditModal = (item: MemoryItem) => {
    setEditingItem(item);
    setFormContent(item.content);
    setFormCategory(((item.ui_category as MemoryUiCategory) || "general"));
    setFormPinned(Boolean(item.pinned));
    setEditorOpen(true);
  };

  const handleSaveForm = async (e: React.FormEvent) => {
    e.preventDefault();
    const content = formContent.trim();
    if (!content) return;
    setSaving(true);
    setError(null);
    try {
      if (editingItem) {
        await backendClient.updateMemoryEntry(editingItem.id, {
          content,
          ui_category: formCategory,
          pinned: formPinned,
        });
        setNotice("Memory updated and synced.");
      } else {
        await backendClient.addMemoryEntry({
          content,
          ui_category: formCategory,
          pinned: formPinned,
        });
        setNotice("Memory saved.");
      }
      setEditorOpen(false);
      setEditingItem(null);
      await refreshData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save memory.");
    } finally {
      setSaving(false);
    }
  };

  const handleTogglePin = async (item: MemoryItem) => {
    try {
      await backendClient.updateMemoryEntry(item.id, { pinned: !item.pinned });
      await refreshData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update pin.");
    }
  };

  const handleToggleAutoMemory = async () => {
    if (!stats) return;
    try {
      const res = await backendClient.setMemoryEnabled(!stats.enabled);
      setStats({ ...stats, enabled: res.enabled });
      setNotice(
        res.enabled ? "Automatic memory storage enabled." : "Automatic memory storage disabled."
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to toggle memory state.");
    }
  };

  const handleExport = async () => {
    try {
      const payload = await backendClient.exportMemoriesJson();
      const stamp = new Date().toISOString().slice(0, 10);
      await backendClient.saveCodeFile(
        `jarvis-memories-${stamp}.json`,
        JSON.stringify(payload, null, 2)
      );
      setNotice(`Exported ${payload.memories?.length ?? 0} memories.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to export memories.");
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as
        | { memories?: Array<Record<string, unknown>> }
        | Array<Record<string, unknown>>;
      const list = Array.isArray(parsed) ? parsed : parsed.memories;
      if (!Array.isArray(list)) {
        throw new Error("Invalid memory file format. Expected a JSON array or { memories: [...] }.");
      }
      const res = await backendClient.importMemoriesJson(list);
      setNotice(`Imported ${res.imported} memories (${res.skipped} skipped).`);
      await refreshData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to import memories.");
    }
  };

  const runConfirmedDelete = async () => {
    if (!confirmAction) return;
    try {
      if (confirmAction.type === "single") {
        await backendClient.deleteMemoryEntry(confirmAction.id);
        setSelectedIds((prev) => {
          const next = new Set(prev);
          next.delete(confirmAction.id);
          return next;
        });
        setNotice("Memory deleted.");
      } else if (confirmAction.type === "bulk") {
        const res = await backendClient.bulkDeleteMemories(confirmAction.ids);
        setSelectedIds(new Set());
        setNotice(`Deleted ${res.deleted} memories.`);
      } else if (confirmAction.type === "category") {
        const res = await backendClient.clearMemories({ ui_category: confirmAction.category });
        setSelectedIds(new Set());
        setNotice(`Cleared ${res.cleared} memories from ${confirmAction.label}.`);
      } else if (confirmAction.type === "all") {
        const res = await backendClient.clearMemories({ all: true });
        setSelectedIds(new Set());
        setNotice(`Cleared ${res.cleared} permanent memories. Conversations were preserved.`);
      }
      setConfirmAction(null);
      await refreshData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed.");
      setConfirmAction(null);
    }
  };

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const isSpecificCategory = activeCategory !== "all" && activeCategory !== "pinned";

  return (
    <div className="h-full flex flex-col gap-4 overflow-hidden">
      {/* Header controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div>
          <h2 className="text-base font-semibold text-white tracking-tight">
            Permanent Memory
          </h2>
          <p className="text-xs text-neutral-400">
            Shared across J.A.R.V.I.S. and FRIDAY ·{" "}
            {stats ? `${stats.total_memories} stored` : "Loading..."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleToggleAutoMemory}
            className={`px-3 py-1.5 rounded-xl text-xs border transition-colors cursor-pointer ${
              stats?.enabled
                ? accentPill
                : "bg-neutral-900/80 border-neutral-700 text-neutral-400 hover:text-white"
            }`}
            title="Toggle automatic extraction & storage of personal memories"
          >
            Auto-Memory: {stats?.enabled ? "Enabled" : "Paused"}
          </button>

          <button
            type="button"
            onClick={openAddModal}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-white/10 hover:bg-white/16 border border-white/15 text-white transition-colors cursor-pointer"
          >
            <Plus size={13} />
            Add Memory
          </button>

          <button
            type="button"
            onClick={handleExport}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs bg-neutral-900/80 hover:bg-neutral-800 border border-neutral-800 text-neutral-300 transition-colors cursor-pointer"
          >
            <Download size={13} />
            Export
          </button>

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs bg-neutral-900/80 hover:bg-neutral-800 border border-neutral-800 text-neutral-300 transition-colors cursor-pointer"
          >
            <Upload size={13} />
            Import
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            onChange={handleImportFile}
            className="hidden"
          />

          <button
            type="button"
            onClick={() => setConfirmAction({ type: "all" })}
            disabled={!items.length}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs bg-rose-500/10 hover:bg-rose-500/20 border border-rose-500/25 text-rose-300 disabled:opacity-40 transition-colors cursor-pointer"
          >
            <Trash2 size={13} />
            Clear All
          </button>
        </div>
      </div>

      {/* Search + Bulk actions */}
      <div className="flex flex-wrap items-center gap-2.5 shrink-0">
        <div className="relative flex-1 min-w-[220px]">
          <Search
            size={14}
            className="absolute left-3 top-1/2 -translate-y-1/2 text-neutral-500"
          />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search stored memories..."
            className="w-full rounded-xl bg-neutral-900/85 border border-neutral-800 pl-9 pr-8 py-2 text-xs text-white placeholder-neutral-500 focus:outline-none focus:border-neutral-600"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => setSearchQuery("")}
              className="absolute right-2.5 top-1/2 -translate-y-1/2 text-neutral-500 hover:text-white cursor-pointer"
            >
              <X size={13} />
            </button>
          )}
        </div>

        {selectedIds.size > 0 && (
          <div className="flex items-center gap-2 rounded-xl bg-neutral-900/90 border border-neutral-700 px-3 py-1.5">
            <span className="text-xs text-neutral-200">{selectedIds.size} selected</span>
            <button
              type="button"
              onClick={() =>
                setConfirmAction({ type: "bulk", ids: Array.from(selectedIds) })
              }
              className="text-xs text-rose-300 hover:text-rose-200 cursor-pointer"
            >
              Delete selected
            </button>
            <button
              type="button"
              onClick={() => setSelectedIds(new Set())}
              className="text-xs text-neutral-400 hover:text-white cursor-pointer"
            >
              Clear
            </button>
          </div>
        )}

        {isSpecificCategory && visibleItems.length > 0 && (
          <button
            type="button"
            onClick={() =>
              setConfirmAction({
                type: "category",
                category: activeCategory,
                label: labelForCategory(activeCategory),
              })
            }
            className="px-3 py-2 rounded-xl text-xs bg-neutral-900/80 hover:bg-rose-500/15 border border-neutral-800 hover:border-rose-500/30 text-neutral-400 hover:text-rose-300 transition-colors cursor-pointer"
          >
            Clear {labelForCategory(activeCategory)}
          </button>
        )}
      </div>

      {/* Category tabs */}
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1 shrink-0">
        {CATEGORIES.map((cat) => {
          const active = activeCategory === cat.id;
          const count =
            cat.id === "all"
              ? stats?.total_memories
              : cat.id === "pinned"
              ? stats?.pinned_count
              : stats?.by_ui_category?.[cat.id];
          return (
            <button
              key={cat.id}
              type="button"
              onClick={() => setActiveCategory(cat.id)}
              className={`shrink-0 flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs border transition-colors cursor-pointer ${
                active
                  ? accentPill
                  : "bg-neutral-900/60 border-neutral-800/80 text-neutral-400 hover:text-neutral-200 hover:bg-neutral-900"
              }`}
            >
              <span>{cat.label}</span>
              {typeof count === "number" && (
                <span className="text-[10px] opacity-70">{count}</span>
              )}
            </button>
          );
        })}
      </div>

      {/* Banners */}
      {error && (
        <div className="shrink-0 rounded-xl bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-200 flex items-center justify-between">
          <span>{error}</span>
          <button type="button" onClick={() => setError(null)} className="cursor-pointer">
            <X size={13} />
          </button>
        </div>
      )}
      {notice && (
        <div className="shrink-0 rounded-xl bg-emerald-500/10 border border-emerald-500/30 px-3 py-2 text-xs text-emerald-200 flex items-center justify-between">
          <span>{notice}</span>
          <button type="button" onClick={() => setNotice(null)} className="cursor-pointer">
            <X size={13} />
          </button>
        </div>
      )}

      {/* Confirmation prompt */}
      {confirmAction && (
        <div className="shrink-0 rounded-2xl bg-neutral-900/95 border border-rose-500/35 p-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs text-neutral-200">
            {confirmAction.type === "single" && (
              <>Delete memory: &ldquo;{confirmAction.preview}&rdquo;?</>
            )}
            {confirmAction.type === "bulk" && (
              <>Delete {confirmAction.ids.length} selected memories permanently?</>
            )}
            {confirmAction.type === "category" && (
              <>Clear all memories in category &ldquo;{confirmAction.label}&rdquo;?</>
            )}
            {confirmAction.type === "all" && (
              <>
                Delete all permanent memories? Conversation history will remain untouched.
              </>
            )}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setConfirmAction(null)}
              className="px-3 py-1 rounded-lg text-xs bg-neutral-800 hover:bg-neutral-700 text-neutral-300 cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={runConfirmedDelete}
              className="px-3 py-1 rounded-lg text-xs bg-rose-500/25 hover:bg-rose-500/35 border border-rose-500/40 text-rose-100 cursor-pointer"
            >
              Confirm Delete
            </button>
          </div>
        </div>
      )}

      {/* Add / Edit inline editor */}
      {editorOpen && (
        <form
          onSubmit={handleSaveForm}
          className={`shrink-0 rounded-2xl bg-neutral-900/90 border ${accentBorder} p-4 space-y-3`}
        >
          <div className="flex items-center justify-between">
            <span className={`text-xs font-medium ${accentText}`}>
              {editingItem ? "Edit Memory" : "Add New Memory"}
            </span>
            <button
              type="button"
              onClick={() => setEditorOpen(false)}
              className="text-neutral-400 hover:text-white cursor-pointer"
            >
              <X size={14} />
            </button>
          </div>
          <textarea
            value={formContent}
            onChange={(e) => setFormContent(e.target.value)}
            rows={2}
            placeholder="e.g., My preferred programming language is Python."
            className="w-full rounded-xl bg-black/50 border border-neutral-800 px-3 py-2 text-xs text-white placeholder-neutral-500 focus:outline-none focus:border-neutral-600"
            autoFocus
          />
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <select
                value={formCategory}
                onChange={(e) => setFormCategory(e.target.value as MemoryUiCategory)}
                className="rounded-xl bg-black/60 border border-neutral-800 px-2.5 py-1.5 text-xs text-neutral-200 focus:outline-none"
              >
                {EDITABLE_CATEGORIES.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.label}
                  </option>
                ))}
              </select>
              <label className="flex items-center gap-1.5 text-xs text-neutral-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={formPinned}
                  onChange={(e) => setFormPinned(e.target.checked)}
                />
                Pin memory
              </label>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setEditorOpen(false)}
                className="px-3 py-1.5 rounded-xl text-xs text-neutral-400 hover:text-white cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={saving || !formContent.trim()}
                className="px-3.5 py-1.5 rounded-xl text-xs font-medium bg-white/15 hover:bg-white/22 text-white disabled:opacity-40 cursor-pointer"
              >
                {saving ? "Saving..." : editingItem ? "Save Changes" : "Save Memory"}
              </button>
            </div>
          </div>
        </form>
      )}

      {/* Memory list */}
      <div className="flex-1 overflow-y-auto pr-1 space-y-2.5">
        {loading ? (
          <div className="py-16 text-center text-xs text-neutral-500">Loading memories...</div>
        ) : visibleItems.length === 0 ? (
          <div className="py-16 text-center text-xs text-neutral-500">
            {searchQuery
              ? "No stored memories match your search."
              : "No memories stored in this category yet."}
          </div>
        ) : (
          visibleItems.map((item) => {
            const checked = selectedIds.has(item.id);
            const created = formatDate(item.created_at);
            const updated = formatDate(item.updated_at);
            return (
              <div
                key={item.id}
                className={`group rounded-2xl border p-3.5 transition-colors ${
                  checked
                    ? "bg-white/[0.06] border-white/25"
                    : "bg-neutral-900/55 border-neutral-800/80 hover:border-neutral-700"
                }`}
              >
                <div className="flex items-start gap-3">
                  <button
                    type="button"
                    onClick={() => toggleSelect(item.id)}
                    className="mt-0.5 text-neutral-500 hover:text-white cursor-pointer shrink-0"
                    title="Select memory"
                  >
                    {checked ? <CheckSquare size={15} className={accentText} /> : <Square size={15} />}
                  </button>

                  <div className="flex-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2 mb-1.5">
                      <span className="px-2 py-0.5 rounded-md bg-white/[0.06] border border-white/10 text-[10px] text-neutral-300">
                        {labelForCategory(item.ui_category)}
                      </span>
                      {item.pinned && (
                        <span className={`px-2 py-0.5 rounded-md text-[10px] border ${accentPill}`}>
                          Pinned
                        </span>
                      )}
                      {item.source_type && (
                        <span className="text-[10px] text-neutral-500">
                          Source: {item.source_type}
                        </span>
                      )}
                    </div>

                    <p className="text-xs sm:text-[13px] text-neutral-100 leading-relaxed break-words">
                      {item.content}
                    </p>

                    <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[10px] text-neutral-500">
                      {created && <span>Created: {created}</span>}
                      {updated && updated !== created && <span>Updated: {updated}</span>}
                      {item.source_ref && <span>Ref: {item.source_ref}</span>}
                    </div>
                  </div>

                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      onClick={() => void handleTogglePin(item)}
                      className={`p-1.5 rounded-lg hover:bg-white/10 cursor-pointer ${
                        item.pinned ? accentText : "text-neutral-500 hover:text-neutral-200"
                      }`}
                      title={item.pinned ? "Unpin" : "Pin memory"}
                    >
                      {item.pinned ? <PinOff size={13} /> : <Pin size={13} />}
                    </button>
                    <button
                      type="button"
                      onClick={() => openEditModal(item)}
                      className="p-1.5 rounded-lg text-neutral-500 hover:text-white hover:bg-white/10 cursor-pointer"
                      title="Edit memory"
                    >
                      <Edit3 size={13} />
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setConfirmAction({
                          type: "single",
                          id: item.id,
                          preview: item.content.slice(0, 72),
                        })
                      }
                      className="p-1.5 rounded-lg text-neutral-500 hover:text-rose-300 hover:bg-rose-500/10 cursor-pointer"
                      title="Delete memory"
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
