"""Native Apple Vision OCR (VNRecognizeTextRequest) for fast local text extraction."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Union

from jarvis.vision.models import OCRResult, OCRTextBlock

logger = logging.getLogger("jarvis.vision.ocr")


class AppleVisionOCR:
    """Extracts text and normalized bounding boxes locally using Apple's Vision framework."""

    def __init__(self, languages: List[str] | None = None, accurate: bool = True) -> None:
        self.languages = languages or ["en-US"]
        self.accurate = accurate

    def recognize(self, image_source: Union[str, Path, bytes]) -> OCRResult:
        t0 = time.perf_counter()
        try:
            import Vision
            from Foundation import NSData
        except Exception as exc:
            logger.warning("Apple Vision framework unavailable: %s", exc)
            return OCRResult(
                full_text="",
                blocks=[],
                mean_confidence=0.0,
                backend="unavailable",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if isinstance(image_source, (str, Path)):
            path = Path(image_source)
            if not path.is_file():
                raise FileNotFoundError(f"OCR image not found: {path}")
            raw_bytes = path.read_bytes()
        elif isinstance(image_source, (bytes, bytearray)):
            raw_bytes = bytes(image_source)
        else:
            raise TypeError(f"Unsupported OCR image source: {type(image_source)}")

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
        lines: List[str] = []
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
            lines.append(txt)
            conf_sum += conf

        mean_conf = (conf_sum / len(blocks)) if blocks else 0.0
        return OCRResult(
            full_text="\n".join(lines),
            blocks=blocks,
            mean_confidence=round(mean_conf, 4),
            backend="apple-vision",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
