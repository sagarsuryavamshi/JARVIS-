export interface GraphicsCapabilities {
  webgl2: boolean;
  webgpuAvailable: boolean;
  rendererName: string;
}

export interface FrameStats {
  fps: number;
  frameTimeMs: number;
}

export async function detectGraphicsCapabilities(): Promise<GraphicsCapabilities> {
  const canvas = document.createElement("canvas");
  const gl2 = canvas.getContext("webgl2");
  let rendererName = "WebGL 2";
  if (gl2) {
    const ext = gl2.getExtension("WEBGL_debug_renderer_info");
    if (ext) {
      rendererName = String(gl2.getParameter(ext.UNMASKED_RENDERER_WEBGL) || "WebGL 2");
    }
  }
  const nav = navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } };
  let webgpuAvailable = false;
  if (nav.gpu && typeof nav.gpu.requestAdapter === "function") {
    try {
      const adapter = await nav.gpu.requestAdapter();
      webgpuAvailable = adapter !== null;
    } catch {
      webgpuAvailable = false;
    }
  }
  return {
    webgl2: gl2 !== null,
    webgpuAvailable,
    rendererName,
  };
}
