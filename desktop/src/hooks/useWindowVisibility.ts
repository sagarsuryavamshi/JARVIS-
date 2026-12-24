import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";

export function useWindowVisibility(): boolean {
  const [visible, setVisible] = useState<boolean>(
    typeof document !== "undefined" ? document.visibilityState === "visible" : true
  );

  useEffect(() => {
    let active = true;

    const refresh = async () => {
      if (!active) return;
      const docVisible = typeof document === "undefined" || document.visibilityState === "visible";
      if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
        try {
          const nativeVisible = await invoke<boolean>("is_window_visible");
          if (active) setVisible(docVisible && nativeVisible);
          return;
        } catch {
          // Fall through to document visibility
        }
      }
      if (active) setVisible(docVisible);
    };

    const onVisibility = () => {
      void refresh();
    };
    document.addEventListener("visibilitychange", onVisibility);

    const cleanups: Array<() => void> = [];
    if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
      void listen<boolean>("window-visibility", (ev) => {
        if (active) {
          const docVisible = document.visibilityState === "visible";
          setVisible(Boolean(ev.payload) && docVisible);
        }
      }).then((unlisten) => {
        if (active) cleanups.push(unlisten);
        else unlisten();
      });

      const win = getCurrentWindow();
      void win.onResized(() => {
        void refresh();
      }).then((unlisten) => {
        if (active) cleanups.push(unlisten);
        else unlisten();
      });
      void win.onFocusChanged(() => {
        void refresh();
      }).then((unlisten) => {
        if (active) cleanups.push(unlisten);
        else unlisten();
      });
    }

    void refresh();

    return () => {
      active = false;
      document.removeEventListener("visibilitychange", onVisibility);
      for (const fn of cleanups) {
        try {
          fn();
        } catch {
          // Ignore unlisten cleanup errors
        }
      }
    };
  }, []);

  return visible;
}
