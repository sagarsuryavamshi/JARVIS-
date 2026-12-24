"""Offline Apple Vision hand-pose gesture controller with stabilization, cooldown, and safety gating."""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple, Union

from jarvis.vision.models import GestureEvent, GestureType

logger = logging.getLogger("jarvis.vision.gesture")

DEFAULT_GESTURE_MAPPINGS: Dict[GestureType, str] = {
    GestureType.OPEN_PALM: "pause_assistant",
    GestureType.CLOSED_FIST: "pause_media",
    GestureType.INDEX_FINGER: "cursor_move",
    GestureType.PINCH: "cursor_select",
    GestureType.TWO_FINGERS: "scroll_mode",
}


def classify_hand_landmarks(
    landmarks: Dict[str, Tuple[float, float, float]],
    *,
    confidence_threshold: float = 0.72,
    pinch_distance_threshold: float = 0.06,
) -> Tuple[GestureType, float, Optional[Tuple[float, float]]]:
    """Classify 2D normalized hand landmarks into a discrete GestureType.

    Landmarks use Vision normalized coordinates (origin bottom-left, y up):
    required keys: wrist, thumb_tip, index_tip, index_pip, middle_tip, middle_pip,
    ring_tip, ring_pip, little_tip, little_pip (each (x, y, confidence)).
    """
    required = (
        "wrist",
        "thumb_tip",
        "index_tip",
        "index_pip",
        "middle_tip",
        "middle_pip",
        "ring_tip",
        "ring_pip",
        "little_tip",
        "little_pip",
    )
    if not all(k in landmarks for k in required):
        return (GestureType.NONE, 0.0, None)

    confs = [landmarks[k][2] for k in required]
    mean_conf = sum(confs) / len(confs)
    if mean_conf < confidence_threshold:
        return (GestureType.NONE, round(mean_conf, 3), None)

    wx, wy, _ = landmarks["wrist"]

    def _dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _extended(tip_key: str, pip_key: str) -> bool:
        return _dist(landmarks[tip_key], (wx, wy, 1.0)) > _dist(landmarks[pip_key], (wx, wy, 1.0)) * 1.15

    pinch_dist = _dist(landmarks["thumb_tip"], landmarks["index_tip"])
    index_ext = _extended("index_tip", "index_pip")
    middle_ext = _extended("middle_tip", "middle_pip")
    ring_ext = _extended("ring_tip", "ring_pip")
    little_ext = _extended("little_tip", "little_pip")

    ix, iy, _ = landmarks["index_tip"]
    pointer = (round(ix, 4), round(1.0 - iy, 4))  # top-left normalized

    if pinch_dist <= pinch_distance_threshold:
        return (GestureType.PINCH, round(mean_conf, 3), pointer)
    if index_ext and middle_ext and ring_ext and little_ext:
        return (GestureType.OPEN_PALM, round(mean_conf, 3), pointer)
    if not index_ext and not middle_ext and not ring_ext and not little_ext:
        return (GestureType.CLOSED_FIST, round(mean_conf, 3), None)
    if index_ext and middle_ext and not ring_ext and not little_ext:
        return (GestureType.TWO_FINGERS, round(mean_conf, 3), pointer)
    if index_ext and not middle_ext and not ring_ext and not little_ext:
        return (GestureType.INDEX_FINGER, round(mean_conf, 3), pointer)

    return (GestureType.NONE, round(mean_conf, 3), None)


class GestureController:
    """Stabilized, cooldown-enforced gesture recognizer (disabled by default)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        cursor_enabled: bool = False,
        confidence_threshold: float = 0.72,
        stabilization_frames: int = 3,
        cooldown_seconds: float = 1.2,
    ) -> None:
        self.enabled = bool(enabled)
        self.cursor_enabled = bool(cursor_enabled)
        self.confidence_threshold = confidence_threshold
        self.stabilization_frames = max(1, stabilization_frames)
        self.cooldown_seconds = cooldown_seconds
        self.pinch_threshold = 0.06
        self.mappings: Dict[GestureType, str] = dict(DEFAULT_GESTURE_MAPPINGS)

        self._history: Deque[GestureType] = deque(maxlen=self.stabilization_frames)
        self._last_trigger_at: Dict[GestureType, float] = {}

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "cursor_enabled": self.cursor_enabled,
            "confidence_threshold": self.confidence_threshold,
            "stabilization_frames": self.stabilization_frames,
            "cooldown_seconds": self.cooldown_seconds,
            "pinch_threshold": self.pinch_threshold,
        }

    def set_enabled(self, enabled: bool, *, cursor_enabled: Optional[bool] = None) -> Dict[str, Any]:
        self.enabled = bool(enabled)
        if cursor_enabled is not None:
            self.cursor_enabled = bool(cursor_enabled)
        self._history.clear()
        return self.status()

    def calibrate(self, pinch_distance_threshold: Optional[float] = None) -> Dict[str, Any]:
        if pinch_distance_threshold is not None:
            self.pinch_threshold = max(0.02, min(0.15, float(pinch_distance_threshold)))
        self._history.clear()
        return self.status()

    def process_landmarks(
        self,
        landmarks: Dict[str, Tuple[float, float, float]],
        *,
        now: Optional[float] = None,
    ) -> Optional[GestureEvent]:
        """Process one frame of landmarks; returns GestureEvent only when stabilized & off cooldown."""
        if not self.enabled:
            return None

        gesture, conf, pointer = classify_hand_landmarks(
            landmarks,
            confidence_threshold=self.confidence_threshold,
            pinch_distance_threshold=self.pinch_threshold,
        )
        self._history.append(gesture)
        if gesture == GestureType.NONE:
            return None

        if len(self._history) < self.stabilization_frames or any(g != gesture for g in self._history):
            return None

        # Cursor actions stay disabled unless cursor_enabled is explicitly True
        if gesture in (GestureType.INDEX_FINGER, GestureType.PINCH) and not self.cursor_enabled:
            return None

        ts = time.monotonic() if now is None else now
        if gesture != GestureType.INDEX_FINGER:
            last = self._last_trigger_at.get(gesture, 0.0)
            if (ts - last) < self.cooldown_seconds:
                return None
            self._last_trigger_at[gesture] = ts

        action = self.mappings.get(gesture, "none")
        return GestureEvent(
            gesture=gesture,
            confidence=conf,
            action=action,
            pointer_norm=pointer,
        )

    def detect_from_image(self, image_source: Union[str, Path, bytes]) -> Optional[GestureEvent]:
        """Run Apple Vision VNDetectHumanHandPoseRequest on an image frame."""
        if not self.enabled:
            return None
        try:
            import Vision
            from Foundation import NSData
        except Exception:
            return None

        raw = Path(image_source).read_bytes() if isinstance(image_source, (str, Path)) else bytes(image_source)
        ns_data = NSData.dataWithBytes_length_(raw, len(raw))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
        req = Vision.VNDetectHumanHandPoseRequest.alloc().init()
        req.setMaximumHandCount_(1)
        ok, _ = handler.performRequests_error_([req], None)
        if not ok or not req.results():
            return None

        obs = req.results()[0]
        joint_map = {
            "wrist": Vision.VNHumanHandPoseObservationJointNameWrist,
            "thumb_tip": Vision.VNHumanHandPoseObservationJointNameThumbTip,
            "index_tip": Vision.VNHumanHandPoseObservationJointNameIndexTip,
            "index_pip": Vision.VNHumanHandPoseObservationJointNameIndexPIP,
            "middle_tip": Vision.VNHumanHandPoseObservationJointNameMiddleTip,
            "middle_pip": Vision.VNHumanHandPoseObservationJointNameMiddlePIP,
            "ring_tip": Vision.VNHumanHandPoseObservationJointNameRingTip,
            "ring_pip": Vision.VNHumanHandPoseObservationJointNameRingPIP,
            "little_tip": Vision.VNHumanHandPoseObservationJointNameLittleTip,
            "little_pip": Vision.VNHumanHandPoseObservationJointNameLittlePIP,
        }
        pts, _ = obs.recognizedPointsForGroupKey_error_(Vision.VNHumanHandPoseObservationJointsGroupNameAll, None)
        if not pts:
            return None
        landmarks: Dict[str, Tuple[float, float, float]] = {}
        for name, key in joint_map.items():
            p = pts.get(key)
            if p is not None:
                loc = p.location()
                landmarks[name] = (float(loc.x), float(loc.y), float(p.confidence()))
        return self.process_landmarks(landmarks)
