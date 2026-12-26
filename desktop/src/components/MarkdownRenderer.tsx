import { memo, useEffect, useMemo, useState, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { Check, Copy, Download, Maximize2, Minimize2, WrapText } from "lucide-react";
import { backendClient } from "../services/backendClient";
import { useAssistantStore } from "../stores/assistantStore";

const EXT_MAP: Record<string, string> = {
  python: "py",
  py: "py",
  c: "c",
  cpp: "cpp",
  "c++": "cpp",
  java: "java",
  javascript: "js",
  js: "js",
  typescript: "ts",
  ts: "ts",
  tsx: "tsx",
  jsx: "jsx",
  html: "html",
  css: "css",
  sql: "sql",
  bash: "sh",
  sh: "sh",
  zsh: "zsh",
  rust: "rs",
  rs: "rs",
  json: "json",
  yaml: "yaml",
  yml: "yml",
  markdown: "md",
  md: "md",
};

function sanitizeHref(href?: string): string | undefined {
  if (!href) return undefined;
  const trimmed = href.trim();
  if (/^(https?:|mailto:|#)/i.test(trimmed)) return trimmed;
  return undefined;
}

function extractPlainText(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(extractPlainText).join("");
  if (node && typeof node === "object" && "props" in node) {
    return extractPlainText((node as { props?: { children?: ReactNode } }).props?.children);
  }
  return "";
}

function CodeBlock({
  className,
  children,
  onSaveFile,
}: {
  className?: string;
  children?: ReactNode;
  onSaveFile?: (filename: string, content: string) => void;
}) {
  const defaultCodeWrap = useAssistantStore(
    (s) => s.appSettings?.chat.code_line_wrap ?? false
  );
  const [copied, setCopied] = useState(false);
  const [wrapped, setWrapped] = useState(defaultCodeWrap);
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    setWrapped(defaultCodeWrap);
  }, [defaultCodeWrap]);

  const match = /language-([a-zA-Z0-9_+#-]+)/.exec(className || "");
  const lang = (match?.[1] || "text").toLowerCase();
  const rawCode = useMemo(() => extractPlainText(children).replace(/\n$/, ""), [children]);
  const lineCount = useMemo(() => (rawCode ? rawCode.split("\n").length : 0), [rawCode]);
  const isLarge = lineCount > 22;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(rawCode);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard blocked
    }
  };

  const handleSave = () => {
    const ext = EXT_MAP[lang] || "txt";
    onSaveFile?.(`snippet.${ext}`, rawCode + "\n");
  };

  return (
    <div className="my-3 rounded-xl border border-neutral-800/80 bg-[#0b0e14] overflow-hidden">
      <div className="flex items-center justify-between px-3 py-1.5 bg-neutral-900/80 border-b border-neutral-800/70 text-[11px] text-neutral-400">
        <span className="uppercase tracking-wider font-mono text-[10px] text-neutral-400">
          {lang}
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setWrapped((v) => !v)}
            title={wrapped ? "Horizontal scroll" : "Wrap lines"}
            className={`flex items-center gap-1 px-2 py-0.5 rounded hover:bg-neutral-800 transition-colors cursor-pointer ${
              wrapped ? "text-white" : "text-neutral-400"
            }`}
          >
            <WrapText size={12} />
            <span className="hidden sm:inline">{wrapped ? "Wrapped" : "Wrap"}</span>
          </button>
          {isLarge && (
            <button
              type="button"
              onClick={() => setExpanded((v) => !v)}
              title={expanded ? "Collapse code" : "Expand code"}
              className="flex items-center gap-1 px-2 py-0.5 rounded hover:bg-neutral-800 text-neutral-400 hover:text-white transition-colors cursor-pointer"
            >
              {expanded ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
              <span className="hidden sm:inline">
                {expanded ? "Collapse" : `Expand (${lineCount} lines)`}
              </span>
            </button>
          )}
          {onSaveFile && (
            <button
              type="button"
              onClick={handleSave}
              title="Save code to file"
              className="flex items-center gap-1 px-2 py-0.5 rounded hover:bg-neutral-800 text-neutral-400 hover:text-white transition-colors cursor-pointer"
            >
              <Download size={12} />
              <span className="hidden sm:inline">Save</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => void handleCopy()}
            title="Copy code"
            className="flex items-center gap-1 px-2 py-0.5 rounded hover:bg-neutral-800 text-neutral-400 hover:text-white transition-colors cursor-pointer"
          >
            {copied ? <Check size={12} className="text-emerald-400" /> : <Copy size={12} />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
        </div>
      </div>

      <div
        className={`overflow-x-auto thin-scrollbar ${
          !expanded && isLarge ? "max-h-[340px] overflow-y-auto" : ""
        }`}
      >
        <pre
          className={`m-0 px-3.5 py-3 text-[0.88em] leading-[1.55] font-mono ${
            wrapped ? "whitespace-pre-wrap break-words" : "whitespace-pre"
          }`}
        >
          <code className={className}>{children}</code>
        </pre>
      </div>
    </div>
  );
}

interface MarkdownRendererProps {
  content: string;
  onSaveFile?: (filename: string, content: string) => void;
}

export const MarkdownRenderer = memo(function MarkdownRenderer({
  content,
  onSaveFile,
}: MarkdownRendererProps) {
  return (
    <div className="jarvis-markdown text-[1em] leading-[1.62] text-neutral-200 break-words">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex, [rehypeHighlight, { detect: true, ignoreMissing: true }]]}
        components={{
          a({ href, children }) {
            const safe = sanitizeHref(href);
            if (!safe) return <span>{children}</span>;
            return (
              <a
                href={safe}
                target="_blank"
                rel="noopener noreferrer"
                onClick={(e) => {
                  if (/^https?:/i.test(safe)) {
                    e.preventDefault();
                    void backendClient.openManagedBrowserUrl(safe, true);
                  }
                }}
              >
                {children}
              </a>
            );
          },
          pre({ children }) {
            const child = Array.isArray(children) ? children[0] : children;
            const codeProps =
              child && typeof child === "object" && "props" in child
                ? (child as { props?: { className?: string; children?: ReactNode } }).props
                : undefined;
            return (
              <CodeBlock className={codeProps?.className} onSaveFile={onSaveFile}>
                {codeProps?.children ?? children}
              </CodeBlock>
            );
          },
          code({ className, children, ...rest }) {
            return (
              <code
                {...rest}
                className={`${className || ""} rounded bg-neutral-800/90 px-1.5 py-0.5 text-[0.88em] font-mono text-neutral-100`}
              >
                {children}
              </code>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
});
