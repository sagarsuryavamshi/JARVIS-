import { useEffect } from "react";
import { MainLayout } from "./layouts/MainLayout";
import { backendClient } from "./services/backendClient";

export function App() {
  useEffect(() => {
    void backendClient.init();
    return () => {
      backendClient.dispose();
    };
  }, []);

  return <MainLayout />;
}

export default App;
