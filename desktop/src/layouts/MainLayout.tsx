import { Component, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Upload } from "lucide-react";
import { AssistantCore } from "../components/AssistantCore";
import { ChatInputBar } from "../components/ChatInputBar";
import { ConversationPanel } from "../components/ConversationPanel";
import { ConversationSidebar } from "../components/ConversationSidebar";
import { TopBar } from "../components/TopBar";
import { AssistantSky } from "../graphics/sky/AssistantSky";
import type { OrbState, Personality } from "../graphics/sky/orb";
import {
  useAssistant,
  useAudioState,
  useBackend,
  useConversation,
  usePersonality,
} from "../hooks/useAssistant";
import { useWindowVisibility } from "../hooks/useWindowVisibility";

class SkyErrorBoundary extends Component<
  { onError: () => void; children: ReactNode },
  { hasError: boolean }
> {
  state = { hasError: false };

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  componentDidCatch(): void {
    this.props.onError();
  }

  render() {
    if (this.state.hasError) return null;
    return this.props.children;
  }
}

function canRenderCanvas(): boolean {
  if (typeof document === "undefined") return false;
  try {
    const c = document.createElement("canvas");
    return Boolean(c.getContext && c.getContext("2d"));
  } catch {
    return false;
  }
}

export function MainLayout() {
  const skyAnchorRef = useRef<HTMLDivElement | null>(null);
  const coreStageRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  const {
    operationalState,
    activeTool,
    taskRunning,
    taskProgress,
    pendingApproval,
    error,
    interfaceMode,
    sidebarOpen,
    setSidebarOpen,
    settingsOpen,
    setSettingsOpen,
    starsEnabled,
    reducedMotionPref,
    resolveApproval,
    clearError,
  } = useAssistant();
  const { retryConnection } = useBackend();
  const { personality, switchPersonality } = usePersonality();
  const { mic, subscribeAudioLevels } = useAudioState();
  const { messages, isStreaming, cancelRequest, newConversation, uploadFile } = useConversation();
  const windowVisible = useWindowVisibility();

  const [skyFailed, setSkyFailed] = useState<boolean>(() => !canRenderCanvas());
  const [stageMounted, setStageMounted] = useState(false);
  const [draggingFiles, setDraggingFiles] = useState(false);

  useLayoutEffect(() => {
    if (skyAnchorRef.current) {
      setStageMounted(true);
    }
  }, []);

  // Global keyboard shortcuts (Cmd+K search, Cmd+N new chat, Escape overlays/stop)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSettingsOpen(false);
        setSidebarOpen(true);
        window.setTimeout(() => searchInputRef.current?.focus(), 60);
        return;
      }
      if (mod && e.key.toLowerCase() === "n") {
        e.preventDefault();
        void newConversation(false);
        return;
      }
      if (e.key === "Escape") {
        if (sidebarOpen) {
          setSidebarOpen(false);
        } else if (settingsOpen) {
          setSettingsOpen(false);
        } else if (isStreaming) {
          cancelRequest();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [sidebarOpen, settingsOpen, isStreaming, setSidebarOpen, setSettingsOpen, newConversation, cancelRequest]);

  const materialLabMode = useMemo(
    () =>
      import.meta.env.DEV &&
      typeof window !== "undefined" &&
      new URLSearchParams(window.location.search).has("graphicsTest"),
    []
  );

  const skyPersonality: Personality =
    personality.id.toLowerCase() === "friday" ? "friday" : "jarvis";

  const skyState: OrbState =
    operationalState === "connecting" || operationalState === "disconnected"
      ? "offline"
      : operationalState;

  const reducedProp =
    reducedMotionPref === "auto" ? undefined : reducedMotionPref === "reduced";

  const liveSubtitle =
    interfaceMode === "immersive" &&
    (mic.active || operationalState === "speaking") &&
    messages.length > 0
      ? messages[messages.length - 1]
      : null;

  const handleDrop = async (e: React.DragEvent<HTMLElement>) => {
    e.preventDefault();
    setDraggingFiles(false);
    const files = Array.from(e.dataTransfer?.files || []);
    for (const file of files) {
      try {
        await uploadFile(file, file.name);
      } catch {
        // Error surfaced cleanly via upload state if invalid
      }
    }
  };

  return (
    <main
      onDragOver={(e) => {
        if (e.dataTransfer?.types?.includes("Files")) {
          e.preventDefault();
          setDraggingFiles(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDraggingFiles(false);
      }}
      onDrop={(e) => void handleDrop(e)}
      className="relative isolate flex flex-col h-screen w-screen bg-[#03050a] text-white overflow-hidden"
    >
      {/* Persistent full-window center anchor prevents FBO reallocation when switching Immersive <-> Chat modes */}
      <div
        ref={skyAnchorRef}
        aria-hidden="true"
        className="pointer-events-none fixed inset-x-0 top-14 bottom-24 z-0"
      />

      {!materialLabMode && !skyFailed && stageMounted && (
        <SkyErrorBoundary onError={() => setSkyFailed(true)}>
          <AssistantSky
            anchor={skyAnchorRef}
            personality={skyPersonality}
            state={skyState}
            docked={interfaceMode === "chat"}
            executing={taskRunning}
            progress={taskRunning || skyState === "executing" ? taskProgress : null}
            visible={windowVisible}
            stars={starsEnabled}
            reduced={reducedProp}
            subscribeLevels={subscribeAudioLevels}
          />
        </SkyErrorBoundary>
      )}

      <ConversationSidebar searchInputRef={searchInputRef} />

      {draggingFiles && (
        <div className="pointer-events-none fixed inset-4 z-50 rounded-3xl border-2 border-dashed border-sky-400/60 bg-black/60 backdrop-blur-sm flex flex-col items-center justify-center gap-2 text-sm text-neutral-200">
          <Upload size={26} className="text-sky-300" />
          <span>Drop images, documents, or source code to attach</span>
        </div>
      )}

      <div className="relative z-10 flex-1 flex flex-col min-h-0">
        <TopBar />

        <section
          className={`flex flex-col items-center min-h-0 transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            interfaceMode === "chat" ? "flex-1 justify-start" : "flex-1 justify-center px-6"
          }`}
        >
          <AssistantCore
            stageRef={coreStageRef}
            personalityId={personality.id}
            state={operationalState}
            interfaceMode={interfaceMode}
            voiceActive={mic.active}
            wakeWordActive={mic.wake_word_active}
            wakePhrase={personality.wake_phrase}
            activeTool={activeTool}
            taskProgress={taskProgress}
            liveSubtitle={liveSubtitle}
            pendingApproval={pendingApproval}
            onResolveApproval={resolveApproval}
            error={error}
            onClearError={clearError}
            onRetry={retryConnection}
            onSwitchPersonality={switchPersonality}
            materialLabMode={materialLabMode}
            showFallbackOrb={!materialLabMode && skyFailed}
          />

          <ConversationPanel />
        </section>

        <footer className="relative shrink-0 flex flex-col justify-end">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 -top-10 bottom-0 bg-gradient-to-t from-[#03050a] via-[#03050a]/85 to-transparent"
          />
          <div className="relative z-10">
            <ChatInputBar />
          </div>
        </footer>
      </div>
    </main>
  );
}
