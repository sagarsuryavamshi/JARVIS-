import { useEffect, useMemo } from "react";
import { FloatingApp } from "./floating/FloatingApp";
import { MainLayout } from "./layouts/MainLayout";
import { backendClient } from "./services/backendClient";

export function App() {
  const isFloatingView = useMemo(
    () =>
      typeof window !== "undefined" &&
      new URLSearchParams(window.location.search).get("view") === "floating",
    []
  );

  useEffect(() => {
    if (isFloatingView) {
      document.documentElement.classList.add("jarvis-floating");
    } else {
      document.documentElement.classList.remove("jarvis-floating");
    }
    void backendClient.init({ floatingView: isFloatingView });
    return () => {
      backendClient.dispose();
    };
  }, [isFloatingView]);

  return isFloatingView ? <FloatingApp /> : <MainLayout />;
}

export default App;
