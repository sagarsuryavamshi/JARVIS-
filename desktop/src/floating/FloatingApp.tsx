import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { AssistantSky } from "../graphics/sky/AssistantSky";
import type { OrbState, Personality } from "../graphics/sky/orb";
import {
  useAssistant,
  useAudioState,
  useBackend,
  useConversation,
  usePersonality,
} from "../hooks/useAssistant";
import { buildSkyPropsFromSettings } from "../theme/skyConfigBuilder";
import { applyThemeToDocument, type ThemeId } from "../theme/themeEngine";
import { backendClient } from "../services/backendClient";
import { isBusyOperationalState, mapOperationalToOrbState } from "../services/taskProgressReducer";
import { useAssistantStore } from "../stores/assistantStore";
import { useWindowVisibility } from "../hooks/useWindowVisibility";
import type { FullAppSettings } from "../types/assistant";
import { FloatingContextMenu } from "./FloatingContextMenu";
import { FloatingResponseBubble } from "./FloatingResponseBubble";
import {
  ORB_SIZE_PX,
  clearFloatingBlurSuppression,
  initFloatingStoreSync,
  isFloatingBlurSuppressed,
  isTauriEnv,
  switchAppMode,
  useFloatingStore,
  type OrbSizePreset,
} from "./floatingStore";
import { QuickChatPanel, type QuickChatSubView } from "./QuickChatPanel";
import { fetchDesktopPlatformDescriptor } from "../utils/platform";

interface MonitorRect {
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
  scale_factor: number;
  is_primary: boolean;
}

interface FloatingLayoutResult {
  x: number;
  y: number;
  width: number;
  height: number;
  monitor: MonitorRect;
}

const DEFAULT_MONITOR: MonitorRect = {
  name: "default",
  x: 0,
  y: 25,
  width: 1440,
  height: 840,
  scale_factor: 2,
  is_primary: true,
};

function monitorsEqual(a: MonitorRect[], b: MonitorRect[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i];
    const y = b[i];
    if (
      x.name !== y.name ||
      x.x !== y.x ||
      x.y !== y.y ||
      x.width !== y.width ||
      x.height !== y.height ||
      x.is_primary !== y.is_primary
    ) {
      return false;
    }
  }
  return true;
}

function pickMonitor(monitors: MonitorRect[], px: number, py: number): MonitorRect {
  if (!monitors.length) return DEFAULT_MONITOR;
  for (const m of monitors) {
    if (px >= m.x && px < m.x + m.width && py >= m.y && py < m.y + m.height) {
      return m;
    }
  }
  return monitors.find((m) => m.is_primary) || monitors[0];
}

export function FloatingApp() {
  const orbAnchorRef = useRef<HTMLDivElement | null>(null);
  const orbStageRef = useRef<HTMLDivElement | null>(null);
  const clickTimerRef = useRef<number | null>(null);
  const dragStateRef = useRef<{
    active: boolean;
    sx: number;
    sy: number;
    dragged: boolean;
  }>({ active: false, sx: 0, sy: 0, dragged: false });
  const suppressClickUntilRef = useRef<number>(0);

  const {
    appMode,
    prefs,
    updatePrefs,
  } = useFloatingStore();
  const { operationalState, taskRunning, taskProgress, reducedMotionPref } = useAssistant();
  const { connected } = useBackend();
  const { personality, switchPersonality } = usePersonality();
  const { mic, subscribeAudioLevels, toggleMic } = useAudioState();
  const { messages, activeTask, isStreaming } = useConversation();
  const windowVisible = useWindowVisibility();
  const previewSettings = useAssistantStore((s) => s.previewSettings);
  const appSettings = useAssistantStore((s) => s.appSettings);
  const resolvedTheme = useAssistantStore((s) => s.resolvedTheme);
  const setResolvedTheme = useAssistantStore((s) => s.setResolvedTheme);

  const [stageMounted, setStageMounted] = useState(false);
  const [quickChatOpen, setQuickChatOpen] = useState(false);
  const [subView, setSubView] = useState<QuickChatSubView>("chat");
  const [focusTrigger, setFocusTrigger] = useState(0);
  const [contextMenuOpen, setContextMenuOpen] = useState(false);
  const [hovered, setHovered] = useState(false);
  const [monitors, setMonitors] = useState<MonitorRect[]>([DEFAULT_MONITOR]);
  const [transitionClass, setTransitionClass] = useState<string>("scale-100 opacity-100");
  const [pulseKey, setPulseKey] = useState(0);
  const [transparencySupported, setTransparencySupported] = useState(true);
  const [bubble, setBubble] = useState<{ id: string; speaker: string; text: string } | null>(
    null
  );

  useEffect(() => {
    void fetchDesktopPlatformDescriptor().then((desc) => {
      setTransparencySupported(desc.transparency_supported);
    });
  }, []);

  const lastSeenAssistantMsgIdRef = useRef<string | null>(null);
  const prevBusyRef = useRef<boolean>(false);
  const lastDustStartAtRef = useRef<number>(0);
  const prevAppModeRef = useRef<string>(appMode);
  const lastSentFrameRef = useRef<string>("");

  const orbDiameter = ORB_SIZE_PX[prefs.orbSize] || 96;
  const orbBoxSize = Math.round(orbDiameter * 1.48);

  const triggerOrbArrival = useCallback(() => {
    const now = Date.now();
    if (now - lastDustStartAtRef.current < 140) return;
    lastDustStartAtRef.current = now;
    setPulseKey((k) => k + 1);
    setTransitionClass("scale-100 opacity-100");
  }, []);

  const triggerOrbArrivalRef = useRef(triggerOrbArrival);
  triggerOrbArrivalRef.current = triggerOrbArrival;

  useLayoutEffect(() => {
    if (orbAnchorRef.current) setStageMounted(true);
  }, []);

  useEffect(() => {
    const prev = prevAppModeRef.current;
    prevAppModeRef.current = appMode;
    if (appMode === "floating" && prev !== "floating") {
      triggerOrbArrival();
    }
  }, [appMode, triggerOrbArrival]);

  // One-time cross-window event sync (never tear down / re-subscribe on renders or state changes)
  useEffect(() => {
    initFloatingStoreSync();
    if (!isTauriEnv()) return;

    let unlistenNav: (() => void) | undefined;
    let unlistenBlur: (() => void) | undefined;
    let unlistenTrans: (() => void) | undefined;
    let unlistenTheme: (() => void) | undefined;

    void listen<{
      theme?: ThemeId;
      settings?: FullAppSettings;
      preview?: FullAppSettings | null;
    }>("sync-theme-preview", (ev) => {
      const p = ev.payload;
      if (!p) return;
      const store = useAssistantStore.getState();
      if (p.theme) {
        const resolved = applyThemeToDocument(p.theme);
        if (store.resolvedTheme !== resolved) {
          store.setResolvedTheme(resolved);
        }
      }
      if (p.settings !== undefined) {
        useAssistantStore.setState({
          appSettings: p.settings,
          reducedMotionPref: p.settings.appearance.reduced_motion,
        });
      }
      if (p.preview !== undefined) {
        useAssistantStore.setState({ previewSettings: p.preview });
      }
    }).then((fn) => {
      unlistenTheme = fn;
    });

    void listen<string>("floating-nav-action", (ev) => {
      const act = ev.payload;
      setContextMenuOpen(false);
      setBubble(null);
      if (act === "new_chat") {
        void backendClient.createNewConversation({ temporary: false, switchToChatMode: false });
        setSubView("chat");
        setQuickChatOpen(true);
        setFocusTrigger((n) => n + 1);
      } else if (act === "history") {
        setSubView("history");
        setQuickChatOpen(true);
      } else if (act === "ask") {
        setSubView("chat");
        setQuickChatOpen(true);
        setFocusTrigger((n) => n + 1);
      }
    }).then((fn) => {
      unlistenNav = fn;
    });

    void listen<boolean>("floating-blur", () => {
      if (isFloatingBlurSuppressed()) return;
      setContextMenuOpen(false);
      setQuickChatOpen(false);
    }).then((fn) => {
      unlistenBlur = fn;
    });

    const onWindowFocus = () => {
      if (isFloatingBlurSuppressed()) {
        window.setTimeout(() => {
          clearFloatingBlurSuppression();
          setFocusTrigger((n) => n + 1);
        }, 200);
      }
    };
    window.addEventListener("focus", onWindowFocus);

    void listen<string>("mode-transition", (ev) => {
      const kind = ev.payload;
      if (kind === "desktop-to-floating" || kind === "background-to-floating") {
        triggerOrbArrivalRef.current();
      } else if (kind === "floating-to-background" || kind === "floating-to-desktop") {
        setQuickChatOpen(false);
        setContextMenuOpen(false);
        setBubble(null);
      }
    }).then((fn) => {
      unlistenTrans = fn;
    });

    return () => {
      window.removeEventListener("focus", onWindowFocus);
      unlistenNav?.();
      unlistenBlur?.();
      unlistenTrans?.();
      unlistenTheme?.();
    };
  }, []);

  // Query display geometry once at startup and poll only while visible in floating mode
  useEffect(() => {
    if (!isTauriEnv()) return;
    const refreshMonitors = () => {
      void invoke<MonitorRect[]>("get_floating_monitors")
        .then((list) => {
          if (Array.isArray(list) && list.length > 0) {
            setMonitors((prev) => (monitorsEqual(prev, list) ? prev : list));
          }
        })
        .catch(() => {});
    };
    refreshMonitors();
    if (appMode !== "floating") return;
    const monTimer = window.setInterval(refreshMonitors, 10000);
    return () => {
      window.clearInterval(monTimer);
    };
  }, [appMode]);

  // Follow OS appearance changes in floating window when theme === "system"
  useEffect(() => {
    const activePref = previewSettings?.appearance.theme || appSettings?.appearance.theme;
    if (activePref !== "system" || typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => {
      setResolvedTheme(applyThemeToDocument("system"));
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [previewSettings?.appearance.theme, appSettings?.appearance.theme, setResolvedTheme]);

  // Escape collapses Quick Chat / Context Menu cleanly
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (contextMenuOpen) {
          setContextMenuOpen(false);
        } else if (quickChatOpen) {
          setQuickChatOpen(false);
        } else if (bubble) {
          setBubble(null);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [contextMenuOpen, quickChatOpen, bubble]);

  // Compute canonical collapsed orb top-left on active/primary monitor
  const activeMonitor = useMemo(() => {
    const primary = monitors.find((m) => m.is_primary) || monitors[0] || DEFAULT_MONITOR;
    if (!prefs.savedPosition) return primary;
    return pickMonitor(
      monitors,
      prefs.savedPosition.x + orbBoxSize / 2,
      prefs.savedPosition.y + orbBoxSize / 2
    );
  }, [monitors, prefs.savedPosition, orbBoxSize]);

  const orbPos = useMemo(() => {
    const margin = prefs.screenMargin;
    const minX = activeMonitor.x + margin;
    const maxX = Math.max(minX, activeMonitor.x + activeMonitor.width - orbBoxSize - margin);
    const minY = activeMonitor.y + margin;
    const maxY = Math.max(minY, activeMonitor.y + activeMonitor.height - orbBoxSize - margin);
    if (!prefs.savedPosition) {
      return { x: maxX, y: maxY };
    }
    return {
      x: Math.min(maxX, Math.max(minX, Math.round(prefs.savedPosition.x))),
      y: Math.min(maxY, Math.max(minY, Math.round(prefs.savedPosition.y))),
    };
  }, [activeMonitor, orbBoxSize, prefs.savedPosition, prefs.screenMargin]);

  // Intelligent side placement relative to screen bounds
  const placement = useMemo(() => {
    const leftSpace = orbPos.x - activeMonitor.x;
    const rightSpace = activeMonitor.x + activeMonitor.width - (orbPos.x + orbBoxSize);
    const expandLeft = leftSpace >= rightSpace;

    const topSpace = orbPos.y - activeMonitor.y;
    const bottomSpace = activeMonitor.y + activeMonitor.height - (orbPos.y + orbBoxSize);
    const expandUp = topSpace >= bottomSpace;

    const scale = appSettings?.floating.quick_chat_scale || "standard";
    const desiredW = scale === "compact" ? 344 : scale === "large" ? 444 : 396;
    const desiredH = scale === "compact" ? 430 : scale === "large" ? 580 : 520;
    const maxChatW = Math.min(desiredW, Math.max(300, activeMonitor.width - orbBoxSize - 40));
    const maxChatH = Math.min(desiredH, Math.max(300, Math.round(activeMonitor.height * 0.72)));

    let extraW = 0;
    let panelH = orbBoxSize;

    if (contextMenuOpen) {
      extraW = 248;
      panelH = Math.max(orbBoxSize, Math.min(520, activeMonitor.height - prefs.screenMargin * 2));
    } else if (quickChatOpen) {
      extraW = maxChatW + 12;
      panelH = Math.max(orbBoxSize, maxChatH);
    } else if (bubble && prefs.responseBubblesEnabled) {
      extraW = 302;
      panelH = Math.max(orbBoxSize, 136);
    }

    const winW = orbBoxSize + extraW;
    const winH = panelH;
    const winX = expandLeft ? orbPos.x - extraW : orbPos.x;
    const winY = expandUp ? orbPos.y + orbBoxSize - winH : orbPos.y;

    return {
      expandLeft,
      expandUp,
      maxChatW,
      maxChatH,
      winX,
      winY,
      winW,
      winH,
      focusable: quickChatOpen || contextMenuOpen,
    };
  }, [
    orbPos,
    orbBoxSize,
    activeMonitor,
    contextMenuOpen,
    quickChatOpen,
    bubble,
    prefs.responseBubblesEnabled,
    prefs.screenMargin,
    appSettings?.floating.quick_chat_scale,
  ]);

  // Keep native Tauri window frame pre-aligned and deduplicated so showing the orb takes zero resize passes
  useLayoutEffect(() => {
    if (!isTauriEnv()) return;
    const snapEdges = !placement.focusable && !bubble && prefs.edgeSnap;
    const frameKey = `${placement.winX}:${placement.winY}:${placement.winW}:${placement.winH}:${placement.focusable}:${prefs.alwaysOnTop}:${prefs.screenMargin}:${snapEdges}`;
    if (lastSentFrameRef.current === frameKey) return;
    lastSentFrameRef.current = frameKey;
    void invoke("set_floating_frame", {
      x: placement.winX,
      y: placement.winY,
      width: placement.winW,
      height: placement.winH,
      focusable: placement.focusable,
      alwaysOnTop: prefs.alwaysOnTop,
      margin: prefs.screenMargin,
      snapEdges,
    }).catch(() => {});
  }, [
    placement.winX,
    placement.winY,
    placement.winW,
    placement.winH,
    placement.focusable,
    bubble,
    prefs.alwaysOnTop,
    prefs.screenMargin,
    prefs.edgeSnap,
  ]);

  // Show compact floating response bubble after user-initiated responses while Quick Chat is collapsed
  useEffect(() => {
    if (!messages.length) return;
    const last = messages[messages.length - 1];
    if (last.role !== "assistant" || last.streaming || !last.content.trim()) return;
    if (lastSeenAssistantMsgIdRef.current === null) {
      // Initial hydration shouldn't pop a stale historical bubble
      lastSeenAssistantMsgIdRef.current = last.id;
      return;
    }
    if (last.id === lastSeenAssistantMsgIdRef.current) return;
    lastSeenAssistantMsgIdRef.current = last.id;

    if (appMode === "floating" && !quickChatOpen && prefs.responseBubblesEnabled) {
      setBubble({ id: last.id, speaker: last.speaker, text: last.content });
    }
  }, [messages, appMode, quickChatOpen, prefs.responseBubblesEnabled]);

  useEffect(() => {
    const busy = isStreaming || isBusyOperationalState(operationalState);
    if (!prevBusyRef.current && busy) {
      setBubble(null);
    }
    prevBusyRef.current = busy;
  }, [isStreaming, operationalState]);

  const finishDragPersistence = useCallback(() => {
    if (!isTauriEnv()) return;
    window.setTimeout(() => {
      void invoke<FloatingLayoutResult>("get_floating_position")
        .then((res) => {
          const snappedOrbX = placement.expandLeft
            ? res.x + (res.width - orbBoxSize)
            : res.x;
          const snappedOrbY = placement.expandUp
            ? res.y + (res.height - orbBoxSize)
            : res.y;
          return invoke<FloatingLayoutResult>("set_floating_frame", {
            x: snappedOrbX,
            y: snappedOrbY,
            width: orbBoxSize,
            height: orbBoxSize,
            focusable: false,
            alwaysOnTop: prefs.alwaysOnTop,
            margin: prefs.screenMargin,
            snapEdges: prefs.edgeSnap,
          });
        })
        .then((clamped) => {
          updatePrefs({ savedPosition: { x: clamped.x, y: clamped.y } });
        })
        .catch(() => {});
    }, 60);
  }, [
    orbBoxSize,
    placement.expandLeft,
    placement.expandUp,
    prefs.alwaysOnTop,
    prefs.edgeSnap,
    prefs.screenMargin,
    updatePrefs,
  ]);

  const handleOrbPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    dragStateRef.current = {
      active: true,
      sx: e.screenX,
      sy: e.screenY,
      dragged: false,
    };
  };

  const handleOrbPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const st = dragStateRef.current;
    if (!st.active || st.dragged) return;
    if (Math.hypot(e.screenX - st.sx, e.screenY - st.sy) > 4) {
      st.dragged = true;
      suppressClickUntilRef.current = Date.now() + 350;
      if (clickTimerRef.current !== null) {
        window.clearTimeout(clickTimerRef.current);
        clickTimerRef.current = null;
      }
      setContextMenuOpen(false);
      if (!prefs.positionLocked && isTauriEnv()) {
        setQuickChatOpen(false);
        setBubble(null);
        void invoke("start_floating_drag")
          .then(() => finishDragPersistence())
          .catch(() => {});
      }
    }
  };

  const handleOrbPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const st = dragStateRef.current;
    const wasDragged = st.dragged;
    dragStateRef.current.active = false;
    dragStateRef.current.dragged = false;
    if (e.button !== 0 || wasDragged || Date.now() < suppressClickUntilRef.current) {
      return;
    }

    if (contextMenuOpen) {
      setContextMenuOpen(false);
      return;
    }

    if (clickTimerRef.current !== null) {
      window.clearTimeout(clickTimerRef.current);
      clickTimerRef.current = null;
      setBubble(null);
      setQuickChatOpen(false);
      void switchAppMode("desktop");
      return;
    }

    clickTimerRef.current = window.setTimeout(() => {
      clickTimerRef.current = null;
      setBubble(null);
      setQuickChatOpen((prev) => {
        const next = !prev;
        if (next) {
          setSubView("chat");
          setFocusTrigger((n) => n + 1);
        }
        return next;
      });
    }, 220);
  };

  const handleContextMenu = (e: React.MouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setBubble(null);
    setQuickChatOpen(false);
    setContextMenuOpen((prev) => !prev);
  };

  const isFriday = personality.id.toLowerCase() === "friday";
  const skyPersonality: Personality = isFriday ? "friday" : "jarvis";
  const skyState: OrbState = mapOperationalToOrbState(operationalState);
  const reducedProp =
    reducedMotionPref === "auto" ? undefined : reducedMotionPref === "reduced";
  const isVoiceOrBusy = isBusyOperationalState(operationalState);
  const skyExecuting =
    taskRunning ||
    (isVoiceOrBusy && skyState !== "listening" && skyState !== "speaking" && skyState !== "thinking");

  const orbOpacity =
    hovered || quickChatOpen || contextMenuOpen || isVoiceOrBusy
      ? 1
      : (previewSettings?.floating.orb_opacity ?? prefs.idleOpacity);

  // Stay active across app switches / Spaces / fullscreen tabs whenever floating mode is active
  const shouldRenderSky = isTauriEnv() ? appMode === "floating" : windowVisible;

  const sidePanelElement = contextMenuOpen ? (
    <FloatingContextMenu
      activePersonalityId={personality.id}
      micMuted={mic.muted}
      voiceActive={mic.active}
      orbSize={prefs.orbSize}
      positionLocked={prefs.positionLocked}
      alwaysOnTop={prefs.alwaysOnTop}
      onOpenFullApp={() => void switchAppMode("desktop")}
      onNewChat={() => {
        void backendClient.createNewConversation({ temporary: false, switchToChatMode: false });
        setSubView("chat");
        setQuickChatOpen(true);
        setFocusTrigger((n) => n + 1);
      }}
      onOpenHistory={() => {
        setSubView("history");
        setQuickChatOpen(true);
      }}
      onAskQuestion={() => {
        setSubView("chat");
        setQuickChatOpen(true);
        setFocusTrigger((n) => n + 1);
      }}
      onSwitchPersonality={(id) => {
        if (connected && id !== personality.id.toLowerCase()) {
          switchPersonality(id);
        }
      }}
      onToggleMute={() => {
        if (mic.active) {
          toggleMic(mic.muted ? "unmute" : "mute");
        } else {
          toggleMic("start", false);
        }
      }}
      onChangeSize={(sz: OrbSizePreset) => {
        updatePrefs({ orbSize: sz });
        void backendClient.patchFullSettings({ floating: { orb_size: sz } }).catch(() => {});
      }}
      onToggleLock={() => {
        const next = !prefs.positionLocked;
        updatePrefs({ positionLocked: next });
        void backendClient.patchFullSettings({ floating: { position_locked: next } }).catch(() => {});
      }}
      onToggleAlwaysOnTop={() => {
        const next = !prefs.alwaysOnTop;
        updatePrefs({ alwaysOnTop: next });
        void backendClient.patchFullSettings({ floating: { always_on_top: next } }).catch(() => {});
      }}
      onHideFloating={() => void switchAppMode("background")}
      onOpenDashboard={(tab) => void switchAppMode("desktop", tab)}
      onOpenSettings={() => void switchAppMode("desktop", "settings")}
      onQuit={() => void invoke("quit_application").catch(() => {})}
      onClose={() => setContextMenuOpen(false)}
    />
  ) : quickChatOpen ? (
    <QuickChatPanel
      widthPx={placement.maxChatW}
      maxHeightPx={placement.maxChatH}
      subView={subView}
      onChangeSubView={setSubView}
      focusTrigger={focusTrigger}
      onExpandToDesktop={(nav) => {
        setQuickChatOpen(false);
        void switchAppMode("desktop", nav);
      }}
      onClose={() => setQuickChatOpen(false)}
    />
  ) : bubble && prefs.responseBubblesEnabled ? (
    <FloatingResponseBubble
      text={bubble.text}
      speaker={bubble.speaker}
      isFriday={isFriday}
      alignSide={placement.expandLeft ? "left" : "right"}
      onExpand={() => {
        setBubble(null);
        setSubView("chat");
        setQuickChatOpen(true);
        setFocusTrigger((n) => n + 1);
      }}
      onDismiss={() => setBubble(null)}
    />
  ) : null;

  const skyCustom = useMemo(
    () => buildSkyPropsFromSettings(previewSettings || appSettings, resolvedTheme, personality.id),
    [previewSettings, appSettings, resolvedTheme, personality.id]
  );

  return (
    <div
      onClick={() => {
        if (contextMenuOpen) setContextMenuOpen(false);
      }}
      className={`relative w-screen h-screen ${
        transparencySupported
          ? "bg-transparent"
          : "bg-[#090c14]/95 rounded-2xl border border-white/15 shadow-2xl"
      } overflow-hidden flex ${
        placement.expandLeft ? "flex-row justify-end" : "flex-row-reverse justify-end"
      } ${placement.expandUp ? "items-end" : "items-start"} gap-3 select-none`}
    >
      {/* Keep AssistantSky mounted across mode switches to eliminate WebGL cold-compile lag */}
      {stageMounted && (
        <AssistantSky
          anchor={orbAnchorRef}
          personality={skyPersonality}
          state={skyState}
          docked={false}
          executing={skyExecuting}
          progress={skyExecuting ? taskProgress : null}
          visible={shouldRenderSky}
          stars={false}
          transparent={transparencySupported}
          reduced={reducedProp}
          orbColors={skyCustom.orbColors}
          animConfig={skyCustom.animConfig}
          subscribeLevels={subscribeAudioLevels}
          pulseKey={pulseKey}
          layoutKey={orbBoxSize}
        />
      )}

      {sidePanelElement && <div className="relative z-10 shrink-0">{sidePanelElement}</div>}

      {/* Floating 3D Orb Slot */}
      <div
        ref={orbStageRef}
        onMouseEnter={() => setHovered(true)}
        onMouseLeave={() => setHovered(false)}
        onPointerDown={handleOrbPointerDown}
        onPointerMove={handleOrbPointerMove}
        onPointerUp={handleOrbPointerUp}
        onContextMenu={handleContextMenu}
        title={
          prefs.positionLocked
            ? `${personality.assistant_name} — Click: Quick Chat · Double-click: Full App · Right-click: Menu (Position Locked)`
            : `${personality.assistant_name} — Click: Quick Chat · Double-click: Full App · Drag: Move · Right-click: Menu`
        }
        style={{
          width: orbBoxSize,
          height: orbBoxSize,
          opacity: orbOpacity,
        }}
        className={`relative z-10 shrink-0 cursor-pointer transition-transform duration-100 ease-[cubic-bezier(0.22,1,0.36,1)] ${transitionClass} ${
          isVoiceOrBusy ? "scale-[1.06]" : hovered ? "scale-[1.03]" : "scale-100"
        }`}
      >
        <div ref={orbAnchorRef} className="absolute inset-0 pointer-events-none" />
        {(skyExecuting || skyState === "approval") && !quickChatOpen && !contextMenuOpen && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              void switchAppMode("desktop", "tasks");
            }}
            title={
              skyState === "approval"
                ? "Approval required — click to open Live Agent Activity"
                : activeTask?.title || "Task running — click to view active tasks"
            }
            className={`absolute top-1.5 right-1.5 z-20 flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[9px] font-medium border shadow-md backdrop-blur-md cursor-pointer ${
              skyState === "approval" || skyState === "recovering"
                ? "bg-amber-500/85 border-amber-300 text-black"
                : isFriday
                ? "bg-pink-500/80 border-pink-300 text-white"
                : "bg-sky-500/80 border-sky-300 text-white"
            }`}
          >
            <span className="h-1.5 w-1.5 rounded-full bg-current animate-pulse" />
            {skyState === "approval"
              ? "!"
              : skyState === "recovering"
              ? "Recovering"
              : skyState === "verifying"
              ? "Verifying"
              : skyState === "planning"
              ? "Planning"
              : "Task"}
          </button>
        )}
      </div>
    </div>
  );
}
