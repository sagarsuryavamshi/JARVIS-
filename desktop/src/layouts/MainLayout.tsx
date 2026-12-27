import { listen } from "@tauri-apps/api/event";
import {
  Component,
  Suspense,
  lazy,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { EyeOff, Snowflake, Upload } from "lucide-react";
import { AssistantCore } from "../components/AssistantCore";
import { BrandLogo } from "../components/BrandLogo";
import { ChatInputBar } from "../components/ChatInputBar";
import { ConversationPanel } from "../components/ConversationPanel";
import { ConversationSidebar } from "../components/ConversationSidebar";
import { TaskProgressCard } from "../components/TaskProgressCard";
import { TopBar } from "../components/TopBar";
import { WinterForegroundSnowballs, WinterSnowfallOverlay } from "../components/WinterSnowEffect";
import { initFloatingStoreSync, isTauriEnv, useFloatingStore } from "../floating/floatingStore";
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
import { backendClient } from "../services/backendClient";
import { isBusyOperationalState, mapOperationalToOrbState } from "../services/taskProgressReducer";
import { useAssistantStore } from "../stores/assistantStore";
import { buildSkyPropsFromSettings } from "../theme/skyConfigBuilder";
import { applyThemeToDocument } from "../theme/themeEngine";
import { fetchDesktopPlatformDescriptor } from "../utils/platform";
import { switchAppMode } from "../floating/floatingStore";

const DashboardShell = lazy(() => import("../dashboards/DashboardShell"));
const SettingsModal = lazy(() => import("../settings/SettingsModal"));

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

function formatTimeGreeting(now: Date, name: string): string {
  const hr = now.getHours();
  const base =
    hr >= 5 && hr < 12
      ? "Good morning"
      : hr >= 12 && hr < 17
      ? "Good afternoon"
      : "Good evening";
  return name ? `${base}, ${name}` : base;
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
    resolvingApprovalKeys,
    resolveApproval,
    resolveTaskApproval,
    cancelTask,
    clearError,
  } = useAssistant();
  const { retryConnection } = useBackend();
  const { personality, switchPersonality } = usePersonality();
  const { mic, subscribeAudioLevels } = useAudioState();
  const {
    messages,
    activeTask,
    activeConversationTemporary,
    isStreaming,
    cancelRequest,
    newConversation,
    uploadFile,
  } = useConversation();
  const windowVisible = useWindowVisibility();
  const appMode = useFloatingStore((s) => s.appMode);
  const activeDashboard = useAssistantStore((s) => s.activeDashboard);
  const setActiveDashboard = useAssistantStore((s) => s.setActiveDashboard);
  const appSettings = useAssistantStore((s) => s.appSettings);
  const previewSettings = useAssistantStore((s) => s.previewSettings);
  const previewOrbState = useAssistantStore((s) => s.previewOrbState);
  const resolvedTheme = useAssistantStore((s) => s.resolvedTheme);
  const setResolvedTheme = useAssistantStore((s) => s.setResolvedTheme);
  const ollama = useAssistantStore((s) => s.ollama);
  const backendConnected = useAssistantStore((s) => s.backendConnected);

  const [skyFailed, setSkyFailed] = useState<boolean>(() => !canRenderCanvas());
  const [stageMounted, setStageMounted] = useState(false);
  const [draggingFiles, setDraggingFiles] = useState(false);
  const [desktopTransitionCls, setDesktopTransitionCls] = useState("opacity-100 scale-100");
  const [skyWakeKey, setSkyWakeKey] = useState(0);
  const [brandSplashVisible, setBrandSplashVisible] = useState(true);
  const [clockTick, setClockTick] = useState(() => new Date());

  useEffect(() => {
    const t = window.setTimeout(() => setBrandSplashVisible(false), 720);
    return () => window.clearTimeout(t);
  }, []);

  // Keep time-of-day greeting current across midnight / morning / afternoon / evening
  useEffect(() => {
    const id = window.setInterval(() => setClockTick(new Date()), 60_000);
    return () => window.clearInterval(id);
  }, []);

  // Re-center 3D Orb cleanly after docked sidebar open/close animation completes
  useEffect(() => {
    const id = window.setTimeout(() => setSkyWakeKey((k) => k + 1), 320);
    return () => window.clearTimeout(id);
  }, [sidebarOpen]);

  // Follow live macOS appearance changes when System theme is active
  useEffect(() => {
    if (!appSettings || appSettings.appearance.theme !== "system") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => {
      setResolvedTheme(applyThemeToDocument("system"));
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [appSettings, setResolvedTheme]);

  useLayoutEffect(() => {
    if (skyAnchorRef.current) {
      setStageMounted(true);
    }
  }, []);

  useEffect(() => {
    initFloatingStoreSync();
    if (!isTauriEnv()) return;

    let unlistenNav: (() => void) | undefined;
    let unlistenTrans: (() => void) | undefined;
    let unlistenWake: (() => void) | undefined;

    void listen<string>("desktop-nav-action", (ev) => {
      const act = ev.payload;
      if (act === "settings") {
        setActiveDashboard(null);
        setSidebarOpen(false);
        setSettingsOpen(true);
      } else if (act === "about") {
        setActiveDashboard(null);
        setSidebarOpen(false);
        useAssistantStore.getState().setSettingsSection("about");
        setSettingsOpen(true);
      } else if (act === "history") {
        setActiveDashboard(null);
        setSettingsOpen(false);
        setSidebarOpen(true);
      } else if (act === "new_chat") {
        setActiveDashboard(null);
        setSettingsOpen(false);
        void backendClient.createNewConversation({ temporary: false });
      } else if (act === "memory" || act === "vision" || act === "tasks") {
        setSettingsOpen(false);
        setSidebarOpen(false);
        setActiveDashboard(act);
      } else if (act === "capture_screen") {
        void backendClient.captureScreenToComposer("active_window");
      }
    }).then((fn) => {
      unlistenNav = fn;
    });

    void listen<boolean>("system-wake", () => {
      setSkyWakeKey((k) => k + 1);
      void backendClient.triggerSystemWakeRecovery();
    }).then((fn) => {
      unlistenWake = fn;
    });

    void listen<string>("mode-transition", (ev) => {
      const kind = ev.payload;
      if (kind === "desktop-to-floating") {
        setDesktopTransitionCls("opacity-0 scale-95");
      } else if (kind === "floating-to-desktop" || kind === "background-to-desktop") {
        setDesktopTransitionCls("opacity-0 scale-95");
        window.requestAnimationFrame(() => {
          setDesktopTransitionCls("opacity-100 scale-100");
        });
      }
    }).then((fn) => {
      unlistenTrans = fn;
    });

    return () => {
      unlistenNav?.();
      unlistenTrans?.();
      unlistenWake?.();
    };
  }, [setSidebarOpen, setSettingsOpen, setActiveDashboard]);

  // Persist last active mode for Startup Mode = "Remember Previous Mode" (deferred so window switch stays instant)
  useEffect(() => {
    const gen = useAssistantStore.getState().appSettings?.general;
    if (!gen || gen.startup_mode !== "remember" || gen.last_app_mode === appMode) {
      return;
    }
    if (!useAssistantStore.getState().backendConnected) return;
    const tid = window.setTimeout(() => {
      void backendClient.patchFullSettings({ general: { last_app_mode: appMode } }).catch(() => {});
    }, 650);
    return () => window.clearTimeout(tid);
  }, [appMode]);

  useEffect(() => {
    if (appMode === "desktop") {
      setDesktopTransitionCls("opacity-100 scale-100");
      setSkyWakeKey((k) => k + 1);
    }
  }, [appMode]);

  // Fetch platform UI capabilities once at startup (macOS vs Windows vs Linux X11/Wayland)
  useEffect(() => {
    void fetchDesktopPlatformDescriptor();
  }, []);

  // Global keyboard shortcuts (Cmd/Ctrl+K search, Cmd/Ctrl+N new chat, Cmd/Ctrl+Shift+J float, Cmd/Ctrl+O orb/chat, Escape)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key === ",") {
        e.preventDefault();
        setSidebarOpen(false);
        setSettingsOpen(true);
        return;
      }
      if (mod && e.shiftKey && e.key.toLowerCase() === "m") {
        e.preventDefault();
        setSettingsOpen(false);
        setActiveDashboard("memory");
        return;
      }
      if (mod && e.shiftKey && e.key.toLowerCase() === "j") {
        const floatingEnabled = useAssistantStore.getState().appSettings?.floating.enabled ?? true;
        if (floatingEnabled) {
          e.preventDefault();
          void switchAppMode("floating");
        }
        return;
      }
      if (mod && e.key.toLowerCase() === "o") {
        e.preventDefault();
        const cur = useAssistantStore.getState().interfaceMode;
        useAssistantStore.getState().setInterfaceMode(cur === "chat" ? "immersive" : "chat");
        return;
      }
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
        if (activeDashboard) {
          setActiveDashboard(null);
        } else if (sidebarOpen) {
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
  }, [
    activeDashboard,
    sidebarOpen,
    settingsOpen,
    isStreaming,
    setActiveDashboard,
    setSidebarOpen,
    setSettingsOpen,
    newConversation,
    cancelRequest,
  ]);

  const materialLabMode = useMemo(
    () =>
      import.meta.env.DEV &&
      typeof window !== "undefined" &&
      new URLSearchParams(window.location.search).has("graphicsTest"),
    []
  );

  const skyPersonality: Personality =
    personality.id.toLowerCase() === "friday" ? "friday" : "jarvis";

  const effectiveOpState = previewOrbState || operationalState;
  const skyState: OrbState = mapOperationalToOrbState(effectiveOpState);
  const skyExecuting =
    taskRunning ||
    (isBusyOperationalState(skyState) &&
      skyState !== "listening" &&
      skyState !== "speaking" &&
      skyState !== "thinking");

  const skyCustom = useMemo(
    () => buildSkyPropsFromSettings(previewSettings || appSettings, resolvedTheme, personality.id),
    [previewSettings, appSettings, resolvedTheme, personality.id]
  );

  const reducedProp =
    reducedMotionPref === "auto" ? undefined : reducedMotionPref === "reduced";

  const liveSubtitle =
    interfaceMode === "immersive" &&
    (mic.active || operationalState === "speaking") &&
    messages.length > 0
      ? messages[messages.length - 1]
      : null;

  const handleDrop = async (e: React.DragEvent<HTMLElement>) => {
    if (activeDashboard) return;
    e.preventDefault();
    setDraggingFiles(false);
    const files = Array.from(e.dataTransfer?.files || []);
    for (const file of files) {
      try {
        await uploadFile(file, file.name);
      } catch (err) {
        useAssistantStore
          .getState()
          .setError(err instanceof Error ? err.message : `Failed to attach ${file.name}.`);
      }
    }
  };

  const isWinterTheme = resolvedTheme === "winter_charcoal";
  const isCenteredEmptyChat = interfaceMode === "chat" && messages.length === 0;
  const greetingName = useMemo(() => {
    const custom = appSettings?.general.display_name?.trim();
    if (custom) return custom;
    return personality.address_user_as?.trim() || "";
  }, [appSettings?.general.display_name, personality.address_user_as]);
  const greetingTitle = useMemo(
    () => formatTimeGreeting(clockTick, greetingName),
    [clockTick, greetingName]
  );

  return (
    <main
      onDragEnter={(e) => {
        if (!activeDashboard && e.dataTransfer?.types?.includes("Files")) {
          e.preventDefault();
          setDraggingFiles(true);
        }
      }}
      onDragOver={(e) => {
        if (!activeDashboard && e.dataTransfer?.types?.includes("Files")) {
          e.preventDefault();
          setDraggingFiles(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDraggingFiles(false);
      }}
      onDrop={(e) => void handleDrop(e)}
      className={`relative isolate flex flex-row h-screen w-screen bg-[#03050a] text-white overflow-hidden transition-[transform,opacity] duration-75 ease-[cubic-bezier(0.22,1,0.36,1)] ${desktopTransitionCls}`}
    >
      {brandSplashVisible && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-transparent transition-opacity duration-500">
          <div className="flex flex-col items-center gap-2 opacity-90 animate-pulse">
            <BrandLogo size="lg" />
          </div>
        </div>
      )}

      <ConversationSidebar searchInputRef={searchInputRef} />

      {activeDashboard && (
        <Suspense fallback={null}>
          <DashboardShell />
        </Suspense>
      )}

      {settingsOpen && (
        <Suspense fallback={null}>
          <SettingsModal />
        </Suspense>
      )}

      {draggingFiles && (
        <div className="pointer-events-none fixed inset-4 z-50 rounded-3xl border-2 border-dashed border-sky-400/60 bg-black/60 backdrop-blur-sm flex flex-col items-center justify-center gap-2 text-sm text-neutral-200">
          <Upload size={26} className="text-sky-300" />
          <span>Drop images, documents, or source code to attach</span>
        </div>
      )}

      <div className="relative flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden">
        {/* Persistent workspace center anchor keeps 3D Orb aligned with active workspace */}
        <div
          ref={skyAnchorRef}
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 top-14 bottom-24 z-0"
        />

        {!materialLabMode && !skyFailed && stageMounted && (
          <SkyErrorBoundary onError={() => setSkyFailed(true)}>
            <AssistantSky
              anchor={skyAnchorRef}
              personality={skyPersonality}
              state={skyState}
              docked={interfaceMode === "chat"}
              executing={skyExecuting}
              progress={skyExecuting ? taskProgress : null}
              visible={
                appMode === "desktop" &&
                (windowVisible || appSettings?.performance.pause_when_hidden === false)
              }
              stars={skyCustom.starsEnabled && starsEnabled}
              reduced={reducedProp}
              orbColors={skyCustom.orbColors}
              starlight={skyCustom.starlight}
              animConfig={skyCustom.animConfig}
              subscribeLevels={subscribeAudioLevels}
              layoutKey={skyWakeKey + (interfaceMode === "chat" ? 1000 : 0) + (sidebarOpen ? 100 : 0)}
            />
          </SkyErrorBoundary>
        )}

        {isWinterTheme && (
          <>
            <WinterSnowfallOverlay paused={reducedMotionPref === "reduced"} />
            <WinterForegroundSnowballs paused={reducedMotionPref === "reduced"} />
          </>
        )}

        <div className="relative z-10 flex-1 flex flex-col min-h-0">
          <TopBar />

          {backendConnected && !ollama.reachable && (
            <div className="mx-auto mb-1 flex items-center gap-3 rounded-full bg-amber-500/12 border border-amber-400/35 px-3.5 py-1 text-[11px] text-amber-200 backdrop-blur-md">
              <span>
                Local Ollama service is offline ({ollama.model}). Start Ollama to send AI prompts.
              </span>
              <button
                type="button"
                onClick={() => backendClient.sendEnvelope("health_check", {})}
                className="px-2 py-0.5 rounded-full bg-amber-400/20 hover:bg-amber-400/30 border border-amber-300/35 text-amber-100 cursor-pointer"
              >
                Retry Ollama
              </button>
            </div>
          )}

          <section
            className={`flex flex-col items-center min-h-0 transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
              interfaceMode === "chat"
                ? messages.length > 0
                  ? "flex-1 justify-start"
                  : "shrink-0 justify-start"
                : "flex-1 justify-center px-6"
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
              showPendingApproval={!(interfaceMode === "chat" && messages.length > 0 && Boolean(activeTask?.pending_approval))}
              onResolveApproval={resolveApproval}
              error={error}
              onClearError={clearError}
              onRetry={retryConnection}
              onSwitchPersonality={switchPersonality}
              materialLabMode={materialLabMode}
              showFallbackOrb={!materialLabMode && skyFailed}
            />

            <ConversationPanel />

            {(interfaceMode === "immersive" || isCenteredEmptyChat) && activeTask && (
              <div className="w-full max-w-2xl mx-auto px-4 pb-2">
                <TaskProgressCard
                  task={activeTask}
                  compact
                  resolvingApprovalKeys={resolvingApprovalKeys}
                  onCancel={(tid, cid) => cancelTask(tid, cid)}
                  onResolveApproval={(tid, aid, dec, cid) =>
                    resolveTaskApproval(tid, aid, dec, cid)
                  }
                  onOpenUrl={(url) => void backendClient.openManagedBrowserUrl(url, true)}
                  onRevealPath={(path) => void backendClient.revealInFinder(path)}
                />
              </div>
            )}
          </section>

          {isCenteredEmptyChat && (
            <div className="flex-[0.72] min-h-3 transition-all duration-500" />
          )}

          <footer className="relative shrink-0 flex flex-col justify-end transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]">
            {!isCenteredEmptyChat && (
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-0 -top-10 bottom-0 bg-gradient-to-t from-[#03050a] via-[#03050a]/85 to-transparent"
              />
            )}

            {isCenteredEmptyChat && (
              <div className="relative z-10 w-full max-w-3xl mx-auto px-4 mb-5 flex flex-col items-center text-center gap-2 select-none">
                {activeConversationTemporary && (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-500/10 border border-amber-400/25 text-[11px] text-amber-200/90 mb-1">
                    <EyeOff size={12} />
                    Temporary Chat — Not saved to history or memory
                  </span>
                )}
                <div className="inline-flex items-center gap-3">
                  {isWinterTheme ? (
                    <Snowflake
                      size={24}
                      className={
                        personality.id.toLowerCase() === "friday"
                          ? "text-pink-300/90"
                          : "text-sky-300/90"
                      }
                    />
                  ) : (
                    <BrandLogo size="sm" />
                  )}
                  <h1 className="text-2xl sm:text-[28px] font-medium tracking-tight text-white">
                    {greetingTitle}
                  </h1>
                </div>
              </div>
            )}

            <div className="relative z-10 w-full">
              <ChatInputBar />
            </div>
          </footer>

          {isCenteredEmptyChat && (
            <div className="flex-[1.28] min-h-4 transition-all duration-500" />
          )}
        </div>
      </div>
    </main>
  );
}
