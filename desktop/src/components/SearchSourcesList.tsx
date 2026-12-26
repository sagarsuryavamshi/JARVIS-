import { useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  Globe,
  Image as ImageIcon,
  MessageSquare,
  Sparkles,
} from "lucide-react";
import { backendClient } from "../services/backendClient";
import { useAssistantStore } from "../stores/assistantStore";
import type { SearchSourceItem } from "../types/assistant";

interface SearchSourcesListProps {
  sources?: SearchSourceItem[];
  compact?: boolean;
}

function formatFileSize(bytes?: number): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function SourceFavicon({ faviconUrl, isWebpage }: { faviconUrl?: string | null; isWebpage: boolean }) {
  const [failed, setFailed] = useState(false);
  if (faviconUrl && !failed) {
    return (
      <img
        src={faviconUrl}
        alt=""
        width={13}
        height={13}
        onError={() => setFailed(true)}
        className="w-3.5 h-3.5 rounded-sm shrink-0 object-contain"
      />
    );
  }
  return isWebpage ? (
    <FileText size={12} className="text-sky-400 shrink-0" />
  ) : (
    <Globe size={11} className="text-sky-400 shrink-0" />
  );
}

function DocumentTypeIcon({ ext }: { ext?: string }) {
  const up = (ext || "").toUpperCase();
  if (up === "PNG" || up === "JPG" || up === "JPEG" || up === "WEBP") {
    return <ImageIcon size={13} className="text-sky-400 shrink-0" />;
  }
  if (up === "CSV" || up === "XLSX" || up === "JSON") {
    return <FileSpreadsheet size={13} className="text-emerald-400 shrink-0" />;
  }
  return <FileText size={13} className="text-sky-400 shrink-0" />;
}

function statusLabel(status?: SearchSourceItem["reading_status"]) {
  if (!status || status === "complete") return { text: "Read", tone: "text-emerald-300 bg-emerald-500/10 border-emerald-500/25" };
  if (status === "ocr") return { text: "OCR", tone: "text-sky-300 bg-sky-500/10 border-sky-500/25" };
  if (status === "downloaded") return { text: "Downloaded", tone: "text-emerald-300 bg-emerald-500/10 border-emerald-500/25" };
  if (status === "partial") return { text: "Partial", tone: "text-amber-300 bg-amber-500/10 border-amber-500/25" };
  if (status === "restricted") return { text: "Restricted", tone: "text-rose-300 bg-rose-500/10 border-rose-500/25" };
  return { text: "Unavailable", tone: "text-neutral-300 bg-neutral-800 border-neutral-700" };
}

function DocumentCard({ doc, compact }: { doc: SearchSourceItem; compact: boolean }) {
  const [open, setOpen] = useState(false);
  const activeConversationId = useAssistantStore((s) => s.activeConversationId);
  const setDraft = useAssistantStore((s) => s.setDraft);
  const badge = statusLabel(doc.reading_status);
  const fileLabel = doc.file_name || doc.title;
  const sizeStr = formatFileSize(doc.file_size_bytes);

  const prefillPrompt = (text: string) => {
    setDraft(activeConversationId, text);
  };

  return (
    <div className="rounded-xl bg-neutral-900/85 border border-neutral-800/80 px-2.5 py-2">
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-start gap-2 min-w-0 flex-1">
          <div className="mt-0.5">
            <DocumentTypeIcon ext={doc.file_ext} />
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-neutral-400">
              <span className="font-medium text-neutral-300">{doc.file_ext || doc.domain || "FILE"}</span>
              {sizeStr && <span>· {sizeStr}</span>}
              {typeof doc.page_count === "number" && doc.page_count > 0 && (
                <span>
                  · {doc.page_count} {doc.file_ext === "PPTX" ? "slides" : doc.file_ext === "XLSX" ? "sheets" : "pages"}
                </span>
              )}
              <span className={`px-1.5 py-0.2 rounded border text-[9.5px] ${badge.tone}`}>{badge.text}</span>
            </div>
            <div className="mt-0.5 text-[11.5px] font-medium text-neutral-200 line-clamp-1">{fileLabel}</div>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          title="Toggle document details"
          className="p-1 rounded-lg text-neutral-400 hover:text-white hover:bg-neutral-800/70 transition-colors cursor-pointer shrink-0"
        >
          {open ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
        </button>
      </div>

      {!compact && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          {doc.file_path && doc.site_name === "Research Report" && (
            <button
              type="button"
              onClick={() => void backendClient.openResearchReport(doc.file_path!)}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-sky-500/15 hover:bg-sky-500/25 border border-sky-400/35 text-[10.5px] text-sky-200 hover:text-white transition-colors cursor-pointer"
            >
              <ExternalLink size={11} />
              <span>Open Report</span>
            </button>
          )}
          {doc.file_path && (
            <button
              type="button"
              onClick={() => void backendClient.revealInFinder(doc.file_path!)}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-neutral-800/75 hover:bg-neutral-800 border border-neutral-700/70 text-[10.5px] text-neutral-300 hover:text-white transition-colors cursor-pointer"
            >
              <FolderOpen size={11} />
              <span>Reveal in Finder</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => prefillPrompt(`Summarize ${fileLabel}`)}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-neutral-800/75 hover:bg-neutral-800 border border-neutral-700/70 text-[10.5px] text-neutral-300 hover:text-white transition-colors cursor-pointer"
          >
            <Sparkles size={11} />
            <span>Summarize</span>
          </button>
          <button
            type="button"
            onClick={() => prefillPrompt(`About ${fileLabel}: `)}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-neutral-800/75 hover:bg-neutral-800 border border-neutral-700/70 text-[10.5px] text-neutral-300 hover:text-white transition-colors cursor-pointer"
          >
            <MessageSquare size={11} />
            <span>Ask</span>
          </button>
        </div>
      )}

      {open && (
        <div className="mt-2 pt-2 border-t border-neutral-800/75 text-[10.5px] text-neutral-400 space-y-1">
          {doc.file_path && (
            <div className="truncate">
              <span className="text-neutral-500">Path: </span>
              <span className="text-neutral-300">{doc.file_path}</span>
            </div>
          )}
          {doc.snippet && <div className="text-neutral-300">{doc.snippet}</div>}
          {doc.status_reason && <div className="text-amber-300/90">{doc.status_reason}</div>}
        </div>
      )}
    </div>
  );
}

/**
 * Minimal expandable Sources, Webpage & Document disclosure displaying cited files cleanly
 * and opening URLs via Phase 10.1 browser or revealing downloads in macOS Finder.
 */
export function SearchSourcesList({ sources, compact = false }: SearchSourcesListProps) {
  const [open, setOpen] = useState(false);

  if (!sources || sources.length === 0) return null;

  const docItems = sources.filter((s) => s.kind === "document");
  const webItems = sources.filter((s) => s.kind !== "document");
  if (docItems.length === sources.length) {
    return (
      <div className={`${compact ? "mt-2" : "mt-2.5"} grid gap-1.5 ${docItems.length > 1 && !compact ? "grid-cols-1 sm:grid-cols-2" : "grid-cols-1"}`}>
        {docItems.map((doc, idx) => (
          <DocumentCard key={`${doc.file_path || doc.title}-${idx}`} doc={doc} compact={compact} />
        ))}
      </div>
    );
  }

  const primaryWebpage = webItems.find((s) => s.kind === "webpage" || Boolean(s.reading_status));
  const hasOnlyWebpageCard = webItems.length === 1 && docItems.length === 0 && Boolean(primaryWebpage);

  if (hasOnlyWebpageCard && primaryWebpage) {
    const badge = statusLabel(primaryWebpage.reading_status);
    return (
      <div className={compact ? "mt-2" : "mt-2.5"}>
        <div className="rounded-xl bg-neutral-900/85 border border-neutral-800/80 px-2.5 py-2">
          <div className="flex items-start justify-between gap-2">
            <button
              type="button"
              title={`Open ${primaryWebpage.url} in managed browser`}
              onClick={() => void backendClient.openManagedBrowserUrl(primaryWebpage.url, true)}
              className="group/wp flex items-start gap-2 min-w-0 flex-1 text-left cursor-pointer"
            >
              <div className="mt-0.5">
                <SourceFavicon faviconUrl={primaryWebpage.favicon_url} isWebpage />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5 text-[10px] text-neutral-400">
                  <span className="font-medium text-neutral-300 truncate">
                    {primaryWebpage.site_name || primaryWebpage.domain}
                  </span>
                  {primaryWebpage.domain && (
                    <span className="truncate opacity-75">· {primaryWebpage.domain}</span>
                  )}
                  {primaryWebpage.browser_source && (
                    <span className="truncate opacity-80">
                      · {primaryWebpage.browser_source === "personal_chrome" ? "Chrome" : "Managed Browser"}
                      {typeof primaryWebpage.tab_number === "number" ? ` #${primaryWebpage.tab_number}` : ""}
                    </span>
                  )}
                  <span className={`px-1.5 py-0.2 rounded border text-[9.5px] ${badge.tone}`}>
                    {badge.text}
                  </span>
                </div>
                <div className="mt-0.5 text-[11.5px] font-medium text-neutral-200 group-hover/wp:text-white line-clamp-1">
                  {primaryWebpage.title || primaryWebpage.url}
                </div>
              </div>
              <ExternalLink
                size={12}
                className="shrink-0 mt-1 text-neutral-500 group-hover/wp:text-sky-300 transition-colors"
              />
            </button>

            <button
              type="button"
              onClick={() => setOpen((v) => !v)}
              title="Toggle source details"
              className="p-1 rounded-lg text-neutral-400 hover:text-white hover:bg-neutral-800/70 transition-colors cursor-pointer shrink-0"
            >
              {open ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            </button>
          </div>

          {open && (
            <div className="mt-2 pt-2 border-t border-neutral-800/75 text-[10.5px] text-neutral-400 space-y-1">
              <div className="truncate">
                <span className="text-neutral-500">URL: </span>
                <button
                  type="button"
                  onClick={() => void backendClient.openManagedBrowserUrl(primaryWebpage.url, true)}
                  className="text-sky-400 hover:underline cursor-pointer"
                >
                  {primaryWebpage.url}
                </button>
              </div>
              {primaryWebpage.section_heading && (
                <div className="truncate">
                  <span className="text-neutral-500">Section: </span>
                  <span className="text-neutral-300">{primaryWebpage.section_heading}</span>
                </div>
              )}
              <div className="flex flex-wrap gap-x-3 gap-y-0.5">
                {primaryWebpage.author && (
                  <span>
                    <span className="text-neutral-500">Author: </span>
                    {primaryWebpage.author}
                  </span>
                )}
                {primaryWebpage.published_at && (
                  <span>
                    <span className="text-neutral-500">Published: </span>
                    {primaryWebpage.published_at}
                  </span>
                )}
                {typeof primaryWebpage.word_count === "number" && primaryWebpage.word_count > 0 && (
                  <span>
                    <span className="text-neutral-500">Words: </span>
                    {primaryWebpage.word_count}
                  </span>
                )}
                {primaryWebpage.extraction_method && (
                  <span>
                    <span className="text-neutral-500">Extractor: </span>
                    {primaryWebpage.extraction_method}
                  </span>
                )}
              </div>
              {primaryWebpage.status_reason && (
                <div className="text-amber-300/90">{primaryWebpage.status_reason}</div>
              )}
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className={compact ? "mt-2" : "mt-2.5"}>
      {docItems.length > 0 && (
        <div className="mb-2 grid gap-1.5 grid-cols-1">
          {docItems.map((doc, idx) => (
            <DocumentCard key={`${doc.file_path || doc.title}-${idx}`} doc={doc} compact={compact} />
          ))}
        </div>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-neutral-900/80 border border-neutral-800/85 text-[11px] text-neutral-300 hover:text-white hover:border-neutral-700 transition-colors cursor-pointer"
        >
          <Globe size={11} className="text-sky-400 shrink-0" />
          <span>Sources ({webItems.length})</span>
          {open ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
        </button>
        {!compact && docItems.length === 0 && webItems.length >= 2 && (
          <button
            type="button"
            onClick={() =>
              useAssistantStore
                .getState()
                .setDraft(useAssistantStore.getState().activeConversationId, "Save everything in a PDF report")
            }
            className="inline-flex items-center gap-1 px-2 py-1 rounded-full bg-neutral-900/80 border border-neutral-800/85 text-[10.5px] text-neutral-400 hover:text-white hover:border-neutral-700 transition-colors cursor-pointer"
          >
            <FileText size={11} />
            <span>Save Report</span>
          </button>
        )}
      </div>

      {open && (
        <div
          className={`mt-2 grid gap-1.5 ${
            compact ? "grid-cols-1" : "grid-cols-1 sm:grid-cols-2"
          }`}
        >
          {webItems.map((src, idx) => {
            const isWebpage = src.kind === "webpage" || Boolean(src.reading_status);
            return (
              <button
                key={`${src.url}-${idx}`}
                type="button"
                title={`Open ${src.url} in managed browser`}
                onClick={() => void backendClient.openManagedBrowserUrl(src.url, true)}
                className="group/src flex items-start justify-between gap-2 rounded-xl bg-neutral-900/85 border border-neutral-800/80 hover:border-neutral-700 px-2.5 py-2 text-left transition-colors cursor-pointer"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5 text-[10px] text-neutral-400">
                    <SourceFavicon faviconUrl={src.favicon_url} isWebpage={isWebpage} />
                    <span className="font-medium text-neutral-300 truncate">
                      {src.site_name || src.domain}
                    </span>
                    {src.browser_source && (
                      <span className="shrink-0 opacity-75">
                        · {src.browser_source === "personal_chrome" ? "Chrome" : "Managed"}
                        {typeof src.tab_number === "number" ? ` #${src.tab_number}` : ""}
                      </span>
                    )}
                    {src.domain && src.site_name?.toLowerCase() !== src.domain.toLowerCase() && (
                      <span className="truncate opacity-75">· {src.domain}</span>
                    )}
                    {src.published_at && (
                      <span className="shrink-0 opacity-75">· {src.published_at}</span>
                    )}
                  </div>
                  <div className="mt-0.5 text-[11.5px] font-medium text-neutral-200 group-hover/src:text-white line-clamp-1">
                    {src.title || src.url}
                  </div>
                </div>
                <ExternalLink
                  size={12}
                  className="shrink-0 mt-1 text-neutral-500 group-hover/src:text-sky-300 transition-colors"
                />
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
