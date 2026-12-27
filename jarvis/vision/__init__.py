"""Phase 7 & 12.5: Cross-Platform Computer Vision, Screen Awareness, OCR, Camera, and Gesture Control."""

from jarvis.vision.camera import CameraManager, CameraPermissionError, CameraUnavailableError, assess_frame_quality
from jarvis.vision.engine import VisionEngine, VisionModelDescriptor, inspect_vision_model_compatibility
from jarvis.vision.gesture import GestureController
from jarvis.vision.models import (
    CaptureMode,
    GestureEvent,
    GestureType,
    OCRResult,
    OCRTextBlock,
    ScreenCaptureResult,
    VisualEvent,
    VisualObservation,
    VisualSource,
)
from jarvis.vision.ocr import (
    AppleVisionOCR,
    CrossPlatformOCR,
    RapidOCRProvider,
    TesseractOCRProvider,
    WindowsMediaOCRProvider,
)
from jarvis.vision.screen import ScreenObserver

__all__ = [
    "AppleVisionOCR",
    "CameraManager",
    "CameraPermissionError",
    "CameraUnavailableError",
    "CaptureMode",
    "CrossPlatformOCR",
    "GestureController",
    "GestureEvent",
    "GestureType",
    "OCRResult",
    "OCRTextBlock",
    "RapidOCRProvider",
    "ScreenCaptureResult",
    "ScreenObserver",
    "TesseractOCRProvider",
    "VisionEngine",
    "VisionModelDescriptor",
    "VisualEvent",
    "VisualObservation",
    "VisualSource",
    "WindowsMediaOCRProvider",
    "assess_frame_quality",
    "inspect_vision_model_compatibility",
]
