"""Cross-platform local OCR engine: Apple Vision on macOS + conditional Windows Media OCR + portable Tesseract/RapidOCR."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from jarvis.platform.detection import detect_platform_info
from jarvis.vision.models import OCRResult, OCRTextBlock

logger = logging.getLogger("jarvis.vision.ocr")


def _module_exists(dotted_name: str) -> bool:
    try:
        return importlib.util.find_spec(dotted_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _load_image_bytes(image_source: Union[str, Path, bytes]) -> Tuple[bytes, Optional[Path]]:
    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        if not path.is_file():
            raise FileNotFoundError(f"OCR image not found: {path}")
        return path.read_bytes(), path
    if isinstance(image_source, (bytes, bytearray)):
        return bytes(image_source), None
    raise TypeError(f"Unsupported OCR image source: {type(image_source)}")


def reconstruct_structured_text(blocks: Sequence[OCRTextBlock]) -> str:
    """Reconstruct reading order, line breaks, indentation, and paragraph gaps from normalized bboxes."""
    if not blocks:
        return ""
    sorted_blocks = sorted(blocks, key=lambda b: (round(b.bbox[1], 3), b.bbox[0]))
    median_h = sorted((max(0.012, b.bbox[3]) for b in sorted_blocks))[len(sorted_blocks) // 2]
    lines: List[List[OCRTextBlock]] = []
    for b in sorted_blocks:
        if not lines:
            lines.append([b])
            continue
        prev = lines[-1][0]
        if abs(b.bbox[1] - prev.bbox[1]) <= max(0.012, median_h * 0.6):
            lines[-1].append(b)
        else:
            lines.append([b])

    min_x = min(line[0].bbox[0] for line in lines)
    rendered: List[str] = []
    prev_y: Optional[float] = None
    for line in lines:
        line.sort(key=lambda b: b.bbox[0])
        y = line[0].bbox[1]
        if prev_y is not None and (y - prev_y) > (median_h * 1.85):
            rendered.append("")  # preserve blank paragraph line
        prev_y = y + line[0].bbox[3]
        indent_spaces = max(0, int(round((line[0].bbox[0] - min_x) / 0.018)))
        indent_str = " " * min(indent_spaces, 24)
        text_row = " ".join(part.text.strip() for part in line if part.text.strip())
        if text_row:
            rendered.append(f"{indent_str}{text_row}")
    return "\n".join(rendered)


class AppleVisionOCR:
    """Extracts text and normalized bounding boxes locally using Apple's Vision framework."""

    name = "apple-vision"

    def __init__(self, languages: List[str] | None = None, accurate: bool = True) -> None:
        self.languages = languages or ["en-US"]
        self.accurate = accurate

    def is_available(self) -> bool:
        if sys.platform != "darwin":
            return False
        return _module_exists("Vision") and _module_exists("Foundation")

    def recognize(self, image_source: Union[str, Path, bytes]) -> OCRResult:
        t0 = time.perf_counter()
        raw_bytes, _ = _load_image_bytes(image_source)
        try:
            import Vision  # type: ignore
            from Foundation import NSData  # type: ignore
        except Exception as exc:
            logger.warning("Apple Vision framework unavailable: %s", exc)
            return OCRResult(
                full_text="",
                blocks=[],
                mean_confidence=0.0,
                backend="unavailable",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not raw_bytes:
            return OCRResult(
                full_text="",
                blocks=[],
                mean_confidence=0.0,
                backend="apple-vision",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        ns_data = NSData.dataWithBytes_length_(raw_bytes, len(raw_bytes))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(
            Vision.VNRequestTextRecognitionLevelAccurate
            if self.accurate
            else Vision.VNRequestTextRecognitionLevelFast
        )
        request.setUsesLanguageCorrection_(True)
        if self.languages:
            request.setRecognitionLanguages_(self.languages)

        ok, err = handler.performRequests_error_([request], None)
        if not ok:
            logger.warning("Apple Vision OCR failed: %s", err)
            return OCRResult(
                full_text="",
                blocks=[],
                mean_confidence=0.0,
                backend="apple-vision-error",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        blocks: List[OCRTextBlock] = []
        conf_sum = 0.0
        for obs in request.results() or []:
            candidates = obs.topCandidates_(1)
            if not candidates:
                continue
            cand = candidates[0]
            txt = str(cand.string()).strip()
            if not txt:
                continue
            conf = float(cand.confidence())
            box = obs.boundingBox()
            # Vision origin is bottom-left; convert to top-left normalized [0..1]
            nx = float(box.origin.x)
            ny = 1.0 - float(box.origin.y) - float(box.size.height)
            nw = float(box.size.width)
            nh = float(box.size.height)
            blocks.append(
                OCRTextBlock(
                    text=txt,
                    confidence=max(0.0, min(1.0, conf)),
                    bbox=(round(nx, 4), round(max(0.0, ny), 4), round(nw, 4), round(nh, 4)),
                )
            )
            conf_sum += conf

        full_text = reconstruct_structured_text(blocks) or "\n".join(b.text for b in blocks)
        mean_conf = (conf_sum / len(blocks)) if blocks else 0.0
        return OCRResult(
            full_text=full_text,
            blocks=blocks,
            mean_confidence=round(mean_conf, 4),
            backend="apple-vision",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


def _has_windows_package_identity() -> bool:
    """Return True if current Windows process has MSIX/AppX package identity needed reliably by some WinRT APIs."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        length = ctypes.c_uint32(0)
        kernel32 = ctypes.windll.kernel32
        if not hasattr(kernel32, "GetCurrentPackageFullName"):
            return False
        rc = kernel32.GetCurrentPackageFullName(ctypes.byref(length), None)
        # ERROR_INSUFFICIENT_BUFFER (122) means an identity exists; APPMODEL_ERROR_NO_PACKAGE (15700) means unpackaged
        return rc == 122
    except Exception:
        return False


class WindowsMediaOCRProvider:
    """Windows.Media.Ocr provider with strict runtime + package-identity capability checking."""

    name = "windows-media-ocr"

    def __init__(self, require_package_identity: bool = False) -> None:
        self.require_package_identity = require_package_identity

    def runtime_status(self) -> Dict[str, Any]:
        if sys.platform != "win32":
            return {"available": False, "reason": "Requires Windows.", "packaged": False}
        has_winrt = _module_exists("winrt.windows.media.ocr")
        packaged = _has_windows_package_identity()
        if not has_winrt:
            return {
                "available": False,
                "reason": "WinRT OCR Python bindings (winrt-Windows.Media.Ocr) are not installed.",
                "packaged": packaged,
            }
        if self.require_package_identity and not packaged:
            return {
                "available": False,
                "reason": "Windows.Media.Ocr package identity is missing in standalone unpackaged EXE/MSI build.",
                "packaged": False,
            }
        return {"available": True, "reason": "Ready", "packaged": packaged}

    def is_available(self) -> bool:
        return bool(self.runtime_status().get("available"))

    def recognize(self, image_source: Union[str, Path, bytes]) -> OCRResult:
        t0 = time.perf_counter()
        raw_bytes, _ = _load_image_bytes(image_source)
        st = self.runtime_status()
        if not st.get("available"):
            return OCRResult(
                full_text="",
                blocks=[],
                mean_confidence=0.0,
                backend="unavailable",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        try:
            from winrt.windows.graphics.imaging import BitmapDecoder  # type: ignore
            from winrt.windows.media.ocr import OcrEngine  # type: ignore
            from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream  # type: ignore

            async def _run_winrt() -> OCRResult:
                engine = OcrEngine.try_create_from_user_profile_languages()
                if engine is None:
                    return OCRResult(full_text="", blocks=[], mean_confidence=0.0, backend="unavailable")
                stream = InMemoryRandomAccessStream()
                writer = DataWriter(stream)
                writer.write_bytes(raw_bytes)
                await writer.store_async()
                await writer.flush_async()
                stream.seek(0)
                decoder = await BitmapDecoder.create_async(stream)
                bitmap = await decoder.get_software_bitmap_async()
                w = max(1, int(bitmap.pixel_width))
                h = max(1, int(bitmap.pixel_height))
                ocr_res = await engine.recognize_async(bitmap)
                blocks: List[OCRTextBlock] = []
                for line in ocr_res.lines:
                    txt = str(line.text or "").strip()
                    if not txt:
                        continue
                    words = list(line.words) if getattr(line, "words", None) else []
                    if words:
                        r0 = words[0].bounding_rect
                        x = float(r0.x) / w
                        y = float(r0.y) / h
                        bw = max(0.01, (float(words[-1].bounding_rect.x + words[-1].bounding_rect.width) - float(r0.x)) / w)
                        bh = max(0.01, float(r0.height) / h)
                    else:
                        x, y, bw, bh = 0.0, 0.0, 0.0, 0.0
                    blocks.append(OCRTextBlock(text=txt, confidence=0.82, bbox=(round(x, 4), round(y, 4), round(bw, 4), round(bh, 4))))
                full_text = reconstruct_structured_text(blocks) or str(ocr_res.text or "").strip()
                return OCRResult(
                    full_text=full_text,
                    blocks=blocks,
                    mean_confidence=0.82 if blocks else 0.0,
                    backend="windows-media-ocr",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                # Caller runs via asyncio.to_thread normally; create dedicated loop safely
                new_loop = asyncio.new_event_loop()
                try:
                    return new_loop.run_until_complete(_run_winrt())
                finally:
                    new_loop.close()
            return asyncio.run(_run_winrt())
        except Exception as exc:
            logger.warning("Windows.Media.Ocr unavailable/failed at runtime: %s", exc)
            return OCRResult(
                full_text="",
                blocks=[],
                mean_confidence=0.0,
                backend="unavailable",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )


class TesseractOCRProvider:
    """Portable local Tesseract OCR fallback using pre-installed local binaries/language data only."""

    name = "tesseract"

    def __init__(self, languages: Sequence[str] = ("eng", "hin")) -> None:
        self.requested_languages = list(languages)

    def _binary(self) -> Optional[str]:
        return shutil.which("tesseract")

    def installed_languages(self) -> List[str]:
        tbin = self._binary()
        if not tbin:
            return []
        try:
            proc = subprocess.run([tbin, "--list-langs"], capture_output=True, text=True, timeout=5, check=False)
            lines = [ln.strip() for ln in proc.stdout.splitlines()[1:] if ln.strip()]
            return lines
        except Exception:
            return []

    def is_available(self) -> bool:
        return self._binary() is not None

    def recognize(self, image_source: Union[str, Path, bytes]) -> OCRResult:
        t0 = time.perf_counter()
        tbin = self._binary()
        if not tbin:
            return OCRResult(full_text="", blocks=[], mean_confidence=0.0, backend="unavailable")
        raw_bytes, src_path = _load_image_bytes(image_source)

        avail_langs = set(self.installed_languages())
        chosen_langs = [l for l in self.requested_languages if not avail_langs or l in avail_langs]
        if not chosen_langs:
            chosen_langs = ["eng"] if ("eng" in avail_langs or not avail_langs) else [next(iter(avail_langs))]
        lang_flag = "+".join(chosen_langs)

        tmp_file: Optional[Path] = None
        try:
            if src_path is not None:
                target_path = src_path
            else:
                import os
                import tempfile

                fd, tmp = tempfile.mkstemp(prefix="jarvis_tess_", suffix=".png")
                os.close(fd)
                tmp_file = Path(tmp)
                tmp_file.write_bytes(raw_bytes)
                target_path = tmp_file

            proc = subprocess.run(
                [tbin, str(target_path), "stdout", "-l", lang_flag, "--psm", "6"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode != 0:
                logger.debug("Tesseract failed (%s): %s", proc.returncode, proc.stderr.strip())
                return OCRResult(full_text="", blocks=[], mean_confidence=0.0, backend="unavailable")
            txt = proc.stdout.strip()
            blocks = [OCRTextBlock(text=ln, confidence=0.75) for ln in txt.splitlines() if ln.strip()]
            return OCRResult(
                full_text=txt,
                blocks=blocks,
                mean_confidence=0.75 if blocks else 0.0,
                backend="tesseract",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        finally:
            if tmp_file is not None and tmp_file.exists():
                try:
                    tmp_file.unlink()
                except OSError:
                    pass


class RapidOCRProvider:
    """Lightweight ONNX-based portable OCR fallback if `rapidocr_onnxruntime` is installed."""

    name = "rapidocr-onnx"

    def __init__(self) -> None:
        self._engine = None

    def is_available(self) -> bool:
        return _module_exists("rapidocr_onnxruntime")

    def recognize(self, image_source: Union[str, Path, bytes]) -> OCRResult:
        t0 = time.perf_counter()
        if not self.is_available():
            return OCRResult(full_text="", blocks=[], mean_confidence=0.0, backend="unavailable")
        raw_bytes, _ = _load_image_bytes(image_source)
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            if self._engine is None:
                self._engine = RapidOCR()
            result, _ = self._engine(raw_bytes)
            blocks: List[OCRTextBlock] = []
            confs: List[float] = []
            for item in result or []:
                if not isinstance(item, (list, tuple)) or len(item) < 3:
                    continue
                txt = str(item[1] or "").strip()
                conf = float(item[2] or 0.7)
                if txt:
                    blocks.append(OCRTextBlock(text=txt, confidence=max(0.0, min(1.0, conf))))
                    confs.append(conf)
            mean_c = (sum(confs) / len(confs)) if confs else 0.0
            return OCRResult(
                full_text="\n".join(b.text for b in blocks),
                blocks=blocks,
                mean_confidence=round(mean_c, 4),
                backend="rapidocr-onnx",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            logger.debug("RapidOCR failed: %s", exc)
            return OCRResult(full_text="", blocks=[], mean_confidence=0.0, backend="unavailable")


class CrossPlatformOCR:
    """Selects best available local OCR engine across macOS, Windows, and Linux with clean fallbacks."""

    def __init__(
        self,
        *,
        languages: Optional[List[str]] = None,
        accurate: bool = True,
        providers: Optional[Sequence[Any]] = None,
    ) -> None:
        self.languages = languages or ["en-US", "hi-IN"]
        self.accurate = accurate
        self._explicit_providers = list(providers) if providers is not None else None
        self.apple_vision = AppleVisionOCR(languages=self.languages, accurate=accurate)
        self.windows_ocr = WindowsMediaOCRProvider()
        self.tesseract = TesseractOCRProvider()
        self.rapidocr = RapidOCRProvider()

    def _provider_chain(self, os_family: Optional[str] = None) -> List[Any]:
        if self._explicit_providers is not None:
            return self._explicit_providers
        fam = os_family or detect_platform_info().os_family
        if fam == "macos":
            return [self.apple_vision, self.tesseract, self.rapidocr]
        if fam == "windows":
            return [self.windows_ocr, self.rapidocr, self.tesseract]
        return [self.tesseract, self.rapidocr]

    def inspect_capabilities(self, os_family: Optional[str] = None) -> Dict[str, Any]:
        fam = os_family or detect_platform_info().os_family
        chain = self._provider_chain(fam)
        engines = [
            {
                "name": getattr(p, "name", p.__class__.__name__),
                "available": bool(p.is_available()) if hasattr(p, "is_available") else False,
            }
            for p in chain
        ]
        active = next((e["name"] for e in engines if e["available"]), "unavailable")
        win_identity = self.windows_ocr.runtime_status() if fam == "windows" else None
        return {
            "os_family": fam,
            "active_backend": active,
            "engines": engines,
            "windows_media_ocr": win_identity,
        }

    def recognize(self, image_source: Union[str, Path, bytes]) -> OCRResult:
        t0 = time.perf_counter()
        raw_bytes, src_path = _load_image_bytes(image_source)
        target: Union[Path, bytes] = src_path if src_path is not None else raw_bytes
        for provider in self._provider_chain():
            avail = provider.is_available() if hasattr(provider, "is_available") else True
            if not avail:
                continue
            res = provider.recognize(target)
            if res.backend not in ("unavailable", "apple-vision-error"):
                return res
        return OCRResult(
            full_text="",
            blocks=[],
            mean_confidence=0.0,
            backend="unavailable",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
