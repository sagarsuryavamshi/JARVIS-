import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  Copy,
  FileText,
  FlipHorizontal2,
  Image as ImageIcon,
  Monitor,
  RefreshCw,
  Send,
  Sparkles,
  Upload,
  ZoomIn,
  ZoomOut,
  RotateCcw,
} from "lucide-react";
import { backendClient } from "../services/backendClient";
import { useAssistantStore } from "../stores/assistantStore";
import type {
  VisionAnalysisResult,
  VisionCameraInfo,
  VisionStatus,
  VisionWindowInfo,
} from "../types/assistant";

interface VisionDashboardProps {
  isFriday: boolean;
  onCloseDashboard: () => void;
}

type VisionSection = "camera" | "screen" | "image";

function dataUrlToBlob(dataUrl: string): Blob {
  const [header, b64] = dataUrl.split(",", 2);
  const mimeMatch = header.match(/data:([^;]+)/);
  const mime = mimeMatch?.[1] || "image/png";
  const bin = atob(b64 || "");
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new Blob([bytes], { type: mime });
}

export function VisionDashboard({ isFriday, onCloseDashboard }: VisionDashboardProps) {
  const setActiveDashboard = useAssistantStore((s) => s.setActiveDashboard);
  const [section, setSection] = useState<VisionSection>("camera");
  const [status, setStatus] = useState<VisionStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copiedNotice, setCopiedNotice] = useState<string | null>(null);

  // Camera state (never auto-activated)
  const [cameras, setCameras] = useState<VisionCameraInfo[]>([]);
  const [selectedCamIdx, setSelectedCamIdx] = useState<number>(0);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraBusy, setCameraBusy] = useState(false);
  const [mirrorCamera, setMirrorCamera] = useState(true);
  const [cameraPreviewUrl, setCameraPreviewUrl] = useState<string | null>(null);
  const [cameraPrompt, setCameraPrompt] = useState("");
  const [cameraResult, setCameraResult] = useState<VisionAnalysisResult | null>(null);
  const camActiveRef = useRef(false);
  const camCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Screen analysis state
  const [windows, setWindows] = useState<VisionWindowInfo[]>([]);
  const [screenMode, setScreenMode] = useState<
    "full_display" | "selected_window" | "active_window" | "region"
  >("full_display");
  const [selectedWindowId, setSelectedWindowId] = useState<number | undefined>(undefined);
  const [region, setRegion] = useState({ x: 0, y: 0, width: 800, height: 600 });
  const [screenPreviewUrl, setScreenPreviewUrl] = useState<string | null>(null);
  const [screenFrameId, setScreenFrameId] = useState<string | null>(null);
  const [screenMetaLabel, setScreenMetaLabel] = useState<string | null>(null);
  const [screenPrompt, setScreenPrompt] = useState("");
  const [screenBusy, setScreenBusy] = useState(false);
  const [screenResult, setScreenResult] = useState<VisionAnalysisResult | null>(null);

  // Image upload/paste analysis state
  const [uploadedBase64, setUploadedBase64] = useState<string | null>(null);
  const [uploadedFilename, setUploadedFilename] = useState("image.png");
  const [imagePrompt, setImagePrompt] = useState("");
  const [imageBusy, setImageBusy] = useState(false);
  const [imageResult, setImageResult] = useState<VisionAnalysisResult | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const panDragRef = useRef<{ active: boolean; sx: number; sy: number; ox: number; oy: number }>({
    active: false,
    sx: 0,
    sy: 0,
    ox: 0,
    oy: 0,
  });
  const imageInputRef = useRef<HTMLInputElement | null>(null);

  const accentPill = isFriday
    ? "bg-pink-500/15 border-pink-400/40 text-pink-200"
    : "bg-sky-500/15 border-sky-400/40 text-sky-200";

  const loadStatusAndDevices = useCallback(async () => {
    try {
      const [st, camRes, winList] = await Promise.all([
        backendClient.getVisionStatus(),
        backendClient.listVisionCameras(),
        backendClient.listVisionWindows().catch(() => [] as VisionWindowInfo[]),
      ]);
      setStatus(st);
      setCameras(camRes.cameras || []);
      if (camRes.cameras?.length) {
        setSelectedCamIdx(camRes.cameras[0].index);
      }
      const isCamOn = Boolean(camRes.active || st.camera?.active);
      setCameraActive(isCamOn);
      camActiveRef.current = isCamOn;
      setWindows(winList);
      if (winList.length && selectedWindowId === undefined) {
        setSelectedWindowId(winList[0].window_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load vision status.");
    }
  }, [selectedWindowId]);

  useEffect(() => {
    void loadStatusAndDevices();
  }, [loadStatusAndDevices]);

  // Stop camera cleanly if active on unmount or leaving Camera tab
  const stopCameraCleanly = useCallback(async () => {
    if (!camActiveRef.current) return;
    camActiveRef.current = false;
    setCameraActive(false);
    setCameraPreviewUrl(null);
    try {
      await backendClient.stopVisionCamera();
    } catch {
      // ignore cleanup error
    }
  }, []);

  useEffect(() => {
    if (section !== "camera" && camActiveRef.current) {
      void stopCameraCleanly();
    }
  }, [section, stopCameraCleanly]);

  useEffect(() => {
    return () => {
      if (camActiveRef.current) {
        void backendClient.stopVisionCamera().catch(() => {});
        camActiveRef.current = false;
      }
    };
  }, []);

  // Stream smooth binary JPEG frames over WebSocket directly onto canvas (~25 FPS)
  useEffect(() => {
    if (!cameraActive || section !== "camera") return;
    const wsUrl = backendClient.getCameraWsUrl();
    if (!wsUrl) return;

    let cancelled = false;
    let drawing = false;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "blob";

    ws.onmessage = (ev) => {
      if (cancelled || drawing || !(ev.data instanceof Blob)) return;
      drawing = true;
      void createImageBitmap(ev.data)
        .then((bmp) => {
          const canvas = camCanvasRef.current;
          if (!cancelled && canvas) {
            if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
              canvas.width = bmp.width;
              canvas.height = bmp.height;
            }
            const ctx = canvas.getContext("2d");
            ctx?.drawImage(bmp, 0, 0);
          }
          bmp.close();
        })
        .catch(() => {})
        .finally(() => {
          drawing = false;
        });
    };

    return () => {
      cancelled = true;
      try {
        ws.close();
      } catch {
        // ignore close error
      }
    };
  }, [cameraActive, section]);

  const handleToggleCamera = async () => {
    setError(null);
    setCameraBusy(true);
    try {
      if (cameraActive) {
        await stopCameraCleanly();
      } else {
        const res = await backendClient.startVisionCamera(selectedCamIdx);
        if (res.success === false) {
          throw new Error(String(res.error || "Unable to start camera."));
        }
        camActiveRef.current = true;
        setCameraActive(true);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Camera toggle failed.");
    } finally {
      setCameraBusy(false);
    }
  };

  const handleObserveCamera = async (mode: "analyze" | "ocr") => {
    if (!cameraActive) return;
    setCameraBusy(true);
    setError(null);
    try {
      const prompt =
        mode === "ocr"
          ? "Read and transcribe all visible text clearly."
          : cameraPrompt.trim() || "Describe clearly what you see in front of the camera.";
      const res = await backendClient.observeCamera(prompt);
      setCameraResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Camera observation failed.");
    } finally {
      setCameraBusy(false);
    }
  };

  const handleCaptureScreen = async () => {
    setScreenBusy(true);
    setError(null);
    try {
      const cap = await backendClient.captureScreenPreview({
        mode: screenMode,
        window_id: screenMode === "selected_window" ? selectedWindowId : undefined,
        region: screenMode === "region" ? region : undefined,
      });
      setScreenFrameId(cap.frame_id);
      setScreenPreviewUrl(cap.preview_data_url);
      setScreenMetaLabel(
        [cap.app_name, cap.window_title].filter(Boolean).join(" — ") ||
          `${cap.width}×${cap.height}`
      );
      setScreenResult(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Screen capture failed.");
    } finally {
      setScreenBusy(false);
    }
  };

  const handleAnalyzeScreen = async (mode: "analyze" | "ocr") => {
    if (!screenFrameId) return;
    setScreenBusy(true);
    setError(null);
    try {
      const res = await backendClient.analyzeCapturedScreen({
        frame_id: screenFrameId,
        prompt: screenPrompt.trim() || undefined,
        mode,
      });
      setScreenResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Screen analysis failed.");
    } finally {
      setScreenBusy(false);
    }
  };

  const loadImageFile = useCallback((file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setUploadedBase64(reader.result);
        setUploadedFilename(file.name || "pasted-image.png");
        setImageResult(null);
        setZoom(1);
        setPan({ x: 0, y: 0 });
      }
    };
    reader.readAsDataURL(file);
  }, []);

  // Clipboard paste handler when Image Analysis tab is open
  useEffect(() => {
    if (section !== "image") return;
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const f = item.getAsFile();
          if (f) {
            e.preventDefault();
            loadImageFile(f);
            break;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [section, loadImageFile]);

  const handleAnalyzeImage = async (mode: "analyze" | "ocr") => {
    if (!uploadedBase64) return;
    setImageBusy(true);
    setError(null);
    try {
      const res = await backendClient.analyzeUploadedImage({
        image_base64: uploadedBase64,
        filename: uploadedFilename,
        prompt: imagePrompt.trim() || undefined,
        mode,
      });
      setImageResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Image analysis failed.");
    } finally {
      setImageBusy(false);
    }
  };

  const handleSendToChat = async (dataUrl: string, filename: string) => {
    try {
      const blob = dataUrlToBlob(dataUrl);
      await backendClient.uploadAttachmentFile(blob, filename);
      setActiveDashboard(null);
      onCloseDashboard();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to attach image to chat.");
    }
  };

  const copyText = async (text: string) => {
    if (!text) return;
    await navigator.clipboard.writeText(text);
    setCopiedNotice("Copied to clipboard.");
    window.setTimeout(() => setCopiedNotice(null), 1800);
  };

  const renderResultCard = (res: VisionAnalysisResult | null) => {
    if (!res) return null;
    return (
      <div className="rounded-2xl bg-neutral-900/75 border border-neutral-800 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-medium text-neutral-200">Analysis Result</span>
          <div className="flex items-center gap-2 text-[10px] text-neutral-400">
            {res.route_used && <span>Route: {res.route_used}</span>}
            {res.model_used && <span>Model: {res.model_used}</span>}
            {typeof res.latency_ms === "number" && (
              <span>{Math.round(res.latency_ms)} ms</span>
            )}
            <button
              type="button"
              onClick={() => void copyText(res.ocr_text || res.summary)}
              className="flex items-center gap-1 px-2 py-0.5 rounded-lg bg-white/8 hover:bg-white/15 text-neutral-200 cursor-pointer"
            >
              <Copy size={11} />
              Copy
            </button>
          </div>
        </div>
        {res.summary && (
          <p className="text-xs text-neutral-100 leading-relaxed whitespace-pre-wrap">
            {res.summary}
          </p>
        )}
        {res.errors_detected && res.errors_detected.length > 0 && (
          <div className="rounded-xl bg-rose-500/10 border border-rose-500/25 p-2.5 text-[11px] text-rose-200 space-y-1">
            <div className="font-medium">Detected Errors:</div>
            {res.errors_detected.map((e, i) => (
              <div key={i}>• {e}</div>
            ))}
          </div>
        )}
        {res.ocr_text && (
          <div className="rounded-xl bg-black/50 border border-neutral-800 p-2.5 space-y-1">
            <div className="flex items-center justify-between text-[10px] text-neutral-400">
              <span>Extracted Text (OCR)</span>
              <button
                type="button"
                onClick={() => void copyText(res.ocr_text || "")}
                className="text-neutral-300 hover:text-white cursor-pointer"
              >
                Copy OCR
              </button>
            </div>
            <pre className="text-[11px] text-neutral-300 whitespace-pre-wrap font-mono max-h-40 overflow-y-auto">
              {res.ocr_text}
            </pre>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="h-full flex flex-col gap-4 overflow-hidden">
      {/* Header + Sub-tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div>
          <h2 className="text-base font-semibold text-white tracking-tight">
            Computer Vision
          </h2>
          <p className="text-xs text-neutral-400">
            Local Apple Vision OCR + {status?.vision_model || "Qwen3-VL"} · Explicit user-controlled capture
          </p>
        </div>

        <div className="flex items-center gap-1.5 rounded-xl bg-neutral-900/70 border border-neutral-800 p-1">
          {[
            { id: "camera" as const, label: "Camera", icon: Camera },
            { id: "screen" as const, label: "Screen Analysis", icon: Monitor },
            { id: "image" as const, label: "Image Analysis", icon: ImageIcon },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setSection(id)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs border transition-colors cursor-pointer ${
                section === id
                  ? accentPill
                  : "border-transparent text-neutral-400 hover:text-white"
              }`}
            >
              <Icon size={13} />
              {label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="shrink-0 rounded-xl bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}
      {copiedNotice && (
        <div className="shrink-0 rounded-xl bg-emerald-500/10 border border-emerald-500/30 px-3 py-2 text-xs text-emerald-200">
          {copiedNotice}
        </div>
      )}

      {/* Body */}
      <div className="flex-1 overflow-y-auto pr-1 space-y-4">
        {section === "camera" && (
          <div className="space-y-4">
            <div className="rounded-2xl bg-neutral-900/60 border border-neutral-800 p-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  onClick={handleToggleCamera}
                  disabled={cameraBusy}
                  className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium border transition-colors cursor-pointer ${
                    cameraActive
                      ? "bg-rose-500/20 border-rose-500/40 text-rose-200 hover:bg-rose-500/30"
                      : accentPill
                  }`}
                >
                  {cameraActive ? <CameraOff size={14} /> : <Camera size={14} />}
                  {cameraActive ? "Turn Camera Off" : "Turn Camera On"}
                </button>

                <select
                  value={selectedCamIdx}
                  onChange={(e) => setSelectedCamIdx(Number(e.target.value))}
                  disabled={cameraActive}
                  className="rounded-xl bg-black/60 border border-neutral-800 px-2.5 py-2 text-xs text-neutral-200 disabled:opacity-50"
                >
                  {cameras.length === 0 ? (
                    <option value={0}>Default Camera</option>
                  ) : (
                    cameras.map((c) => (
                      <option key={c.index} value={c.index}>
                        {c.name} (#{c.index})
                      </option>
                    ))
                  )}
                </select>

                <button
                  type="button"
                  onClick={() => setMirrorCamera((v) => !v)}
                  className={`flex items-center gap-1.5 px-2.5 py-2 rounded-xl text-xs border cursor-pointer ${
                    mirrorCamera
                      ? "bg-white/10 border-white/20 text-white"
                      : "bg-neutral-900 border-neutral-800 text-neutral-400"
                  }`}
                >
                  <FlipHorizontal2 size={13} />
                  Mirror
                </button>
              </div>

              <span
                className={`text-[11px] px-2.5 py-1 rounded-lg border ${
                  status?.permissions?.camera === false
                    ? "bg-rose-500/10 border-rose-500/30 text-rose-300"
                    : "bg-emerald-500/10 border-emerald-500/25 text-emerald-300"
                }`}
              >
                Camera Permission:{" "}
                {status?.permissions?.camera === false ? "Needed in System Settings" : "Available"}
              </span>
            </div>

            <div className="rounded-2xl bg-black/60 border border-neutral-800 min-h-[260px] flex items-center justify-center overflow-hidden p-3">
              {cameraActive ? (
                <canvas
                  ref={camCanvasRef}
                  aria-label="Live camera preview"
                  className={`max-h-[340px] max-w-full rounded-xl object-contain ${
                    mirrorCamera ? "-scale-x-100" : ""
                  }`}
                />
              ) : cameraPreviewUrl ? (
                <img
                  src={cameraPreviewUrl}
                  alt="Camera frame"
                  className={`max-h-[340px] rounded-xl object-contain ${
                    mirrorCamera ? "-scale-x-100" : ""
                  }`}
                />
              ) : (
                <div className="text-center space-y-2 py-10">
                  <Camera size={28} className="mx-auto text-neutral-600" />
                  <p className="text-xs text-neutral-400">
                    Camera is currently off. Click &ldquo;Turn Camera On&rdquo; to preview.
                  </p>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={cameraPrompt}
                onChange={(e) => setCameraPrompt(e.target.value)}
                placeholder="Ask a question about what the camera sees..."
                className="flex-1 min-w-[220px] rounded-xl bg-neutral-900/85 border border-neutral-800 px-3 py-2 text-xs text-white placeholder-neutral-500 focus:outline-none focus:border-neutral-600"
              />
              <button
                type="button"
                disabled={!cameraActive || cameraBusy}
                onClick={() => void handleObserveCamera("analyze")}
                className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium bg-white/12 hover:bg-white/20 text-white disabled:opacity-40 cursor-pointer"
              >
                <Sparkles size={13} />
                Capture &amp; Analyze
              </button>
              <button
                type="button"
                disabled={!cameraActive || cameraBusy}
                onClick={() => void handleObserveCamera("ocr")}
                className="flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs bg-neutral-900 hover:bg-neutral-800 border border-neutral-800 text-neutral-200 disabled:opacity-40 cursor-pointer"
              >
                <FileText size={13} />
                Read Text
              </button>
            </div>

            {renderResultCard(cameraResult)}
          </div>
        )}

        {section === "screen" && (
          <div className="space-y-4">
            <div className="rounded-2xl bg-neutral-900/60 border border-neutral-800 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={screenMode}
                    onChange={(e) =>
                      setScreenMode(
                        e.target.value as
                          | "full_display"
                          | "selected_window"
                          | "active_window"
                          | "region"
                      )
                    }
                    className="rounded-xl bg-black/60 border border-neutral-800 px-2.5 py-2 text-xs text-neutral-200"
                  >
                    <option value="full_display">Full Display</option>
                    <option value="selected_window">Selected Window</option>
                    <option value="active_window">Active Window</option>
                    <option value="region">Region</option>
                  </select>

                  {screenMode === "selected_window" && (
                    <select
                      value={selectedWindowId ?? ""}
                      onChange={(e) => setSelectedWindowId(Number(e.target.value))}
                      className="rounded-xl bg-black/60 border border-neutral-800 px-2.5 py-2 text-xs text-neutral-200 max-w-[260px]"
                    >
                      {windows.map((w) => (
                        <option key={w.window_id} value={w.window_id}>
                          {w.owner}: {w.title || "Window"}
                        </option>
                      ))}
                    </select>
                  )}

                  <button
                    type="button"
                    onClick={() => void loadStatusAndDevices()}
                    className="p-2 rounded-xl bg-black/40 border border-neutral-800 text-neutral-400 hover:text-white cursor-pointer"
                    title="Refresh window list"
                  >
                    <RefreshCw size={13} />
                  </button>
                </div>

                <button
                  type="button"
                  onClick={handleCaptureScreen}
                  disabled={screenBusy}
                  className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium border cursor-pointer ${accentPill}`}
                >
                  <Monitor size={13} />
                  {screenBusy ? "Capturing..." : "Capture Screen"}
                </button>
              </div>

              {screenMode === "region" && (
                <div className="grid grid-cols-4 gap-2">
                  {(["x", "y", "width", "height"] as const).map((k) => (
                    <label key={k} className="text-[10px] text-neutral-400 space-y-1">
                      <span className="uppercase">{k}</span>
                      <input
                        type="number"
                        value={region[k]}
                        onChange={(e) =>
                          setRegion((r) => ({ ...r, [k]: Number(e.target.value) || 0 }))
                        }
                        className="w-full rounded-lg bg-black/60 border border-neutral-800 px-2 py-1 text-xs text-white"
                      />
                    </label>
                  ))}
                </div>
              )}
            </div>

            {screenPreviewUrl && (
              <div className="rounded-2xl bg-black/60 border border-neutral-800 p-3 space-y-2">
                <div className="flex items-center justify-between text-[11px] text-neutral-400">
                  <span>{screenMetaLabel || "Captured screen preview (transient)"}</span>
                  <button
                    type="button"
                    onClick={() => void handleSendToChat(screenPreviewUrl, "screen-capture.png")}
                    className="flex items-center gap-1 text-neutral-300 hover:text-white cursor-pointer"
                  >
                    <Send size={11} />
                    Send to Chat
                  </button>
                </div>
                <img
                  src={screenPreviewUrl}
                  alt="Captured screen preview"
                  className="max-h-[300px] mx-auto rounded-xl object-contain"
                />
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={screenPrompt}
                onChange={(e) => setScreenPrompt(e.target.value)}
                placeholder="Ask a follow-up question about the captured screen..."
                className="flex-1 min-w-[220px] rounded-xl bg-neutral-900/85 border border-neutral-800 px-3 py-2 text-xs text-white placeholder-neutral-500 focus:outline-none focus:border-neutral-600"
              />
              <button
                type="button"
                disabled={!screenFrameId || screenBusy}
                onClick={() => void handleAnalyzeScreen("analyze")}
                className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium bg-white/12 hover:bg-white/20 text-white disabled:opacity-40 cursor-pointer"
              >
                <Sparkles size={13} />
                Analyze Screen
              </button>
              <button
                type="button"
                disabled={!screenFrameId || screenBusy}
                onClick={() => void handleAnalyzeScreen("ocr")}
                className="flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs bg-neutral-900 hover:bg-neutral-800 border border-neutral-800 text-neutral-200 disabled:opacity-40 cursor-pointer"
              >
                <FileText size={13} />
                Extract Text (OCR)
              </button>
            </div>

            {renderResultCard(screenResult)}
          </div>
        )}

        {section === "image" && (
          <div className="space-y-4">
            <div
              onDragEnter={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setDragOver(true);
              }}
              onDragOver={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setDragOver(true);
              }}
              onDragLeave={(e) => {
                e.preventDefault();
                e.stopPropagation();
                if (e.currentTarget === e.target) setDragOver(false);
              }}
              onDrop={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setDragOver(false);
                const f = e.dataTransfer.files?.[0];
                if (
                  f &&
                  (f.type.startsWith("image/") ||
                    /\.(png|jpe?g|webp|gif|bmp|heic)$/i.test(f.name))
                ) {
                  loadImageFile(f);
                } else if (f) {
                  setError("Please drop an image file (PNG, JPEG, WebP, GIF).");
                }
              }}
              className={`rounded-2xl border-2 border-dashed p-4 transition-colors ${
                dragOver
                  ? "border-sky-400/60 bg-sky-500/10"
                  : "border-neutral-800 bg-neutral-900/45"
              }`}
            >
              {!uploadedBase64 ? (
                <div className="py-10 text-center space-y-3">
                  <ImageIcon size={28} className="mx-auto text-neutral-500" />
                  <p className="text-xs text-neutral-300">
                    Drag &amp; drop an image here, paste a screenshot (⌘V), or choose a file.
                  </p>
                  <button
                    type="button"
                    onClick={() => imageInputRef.current?.click()}
                    className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium border cursor-pointer ${accentPill}`}
                  >
                    <Upload size={13} />
                    Upload Image
                  </button>
                </div>
              ) : (
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-neutral-400">
                    <span>{uploadedFilename}</span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))}
                        className="p-1.5 rounded-lg bg-white/8 hover:bg-white/15 text-neutral-200 cursor-pointer"
                        title="Zoom out"
                      >
                        <ZoomOut size={13} />
                      </button>
                      <span className="text-[11px] w-10 text-center">
                        {Math.round(zoom * 100)}%
                      </span>
                      <button
                        type="button"
                        onClick={() => setZoom((z) => Math.min(3, z + 0.25))}
                        className="p-1.5 rounded-lg bg-white/8 hover:bg-white/15 text-neutral-200 cursor-pointer"
                        title="Zoom in"
                      >
                        <ZoomIn size={13} />
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setZoom(1);
                          setPan({ x: 0, y: 0 });
                        }}
                        className="p-1.5 rounded-lg bg-white/8 hover:bg-white/15 text-neutral-200 cursor-pointer"
                        title="Reset zoom & pan"
                      >
                        <RotateCcw size={13} />
                      </button>
                      <button
                        type="button"
                        onClick={() => imageInputRef.current?.click()}
                        className="px-2.5 py-1 rounded-lg bg-white/8 hover:bg-white/15 text-neutral-200 cursor-pointer"
                      >
                        Replace
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleSendToChat(uploadedBase64, uploadedFilename)}
                        className={`flex items-center gap-1 px-2.5 py-1 rounded-lg border cursor-pointer ${accentPill}`}
                      >
                        <Send size={11} />
                        Send to Chat
                      </button>
                    </div>
                  </div>
                  <div
                    className="h-[280px] rounded-xl bg-black/70 overflow-hidden flex items-center justify-center cursor-grab active:cursor-grabbing"
                    onMouseDown={(e) => {
                      panDragRef.current = {
                        active: true,
                        sx: e.clientX,
                        sy: e.clientY,
                        ox: pan.x,
                        oy: pan.y,
                      };
                    }}
                    onMouseMove={(e) => {
                      if (!panDragRef.current.active) return;
                      setPan({
                        x: panDragRef.current.ox + (e.clientX - panDragRef.current.sx),
                        y: panDragRef.current.oy + (e.clientY - panDragRef.current.sy),
                      });
                    }}
                    onMouseUp={() => {
                      panDragRef.current.active = false;
                    }}
                    onMouseLeave={() => {
                      panDragRef.current.active = false;
                    }}
                  >
                    <img
                      src={uploadedBase64}
                      alt={uploadedFilename}
                      draggable={false}
                      style={{
                        transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                      }}
                      className="max-h-full max-w-full object-contain transition-transform duration-75"
                    />
                  </div>
                </div>
              )}
              <input
                ref={imageInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp,image/gif"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = "";
                  if (f) loadImageFile(f);
                }}
                className="hidden"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={imagePrompt}
                onChange={(e) => setImagePrompt(e.target.value)}
                placeholder="Ask a question about this image..."
                className="flex-1 min-w-[220px] rounded-xl bg-neutral-900/85 border border-neutral-800 px-3 py-2 text-xs text-white placeholder-neutral-500 focus:outline-none focus:border-neutral-600"
              />
              <button
                type="button"
                disabled={!uploadedBase64 || imageBusy}
                onClick={() => void handleAnalyzeImage("analyze")}
                className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium bg-white/12 hover:bg-white/20 text-white disabled:opacity-40 cursor-pointer"
              >
                <Sparkles size={13} />
                {imageBusy ? "Analyzing..." : "Analyze Image"}
              </button>
              <button
                type="button"
                disabled={!uploadedBase64 || imageBusy}
                onClick={() => void handleAnalyzeImage("ocr")}
                className="flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs bg-neutral-900 hover:bg-neutral-800 border border-neutral-800 text-neutral-200 disabled:opacity-40 cursor-pointer"
              >
                <FileText size={13} />
                Extract Text (OCR)
              </button>
            </div>

            {renderResultCard(imageResult)}
          </div>
        )}
      </div>
    </div>
  );
}
