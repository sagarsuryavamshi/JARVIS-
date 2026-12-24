"""Stage D tests for GestureController stabilization, cooldown, mappings, and safety gating."""

from __future__ import annotations

from jarvis.vision.gesture import GestureController
from jarvis.vision.models import GestureType


def _palm_landmarks(conf: float = 0.92) -> dict:
    return {
        "wrist": (0.5, 0.2, conf),
        "thumb_tip": (0.35, 0.45, conf),
        "index_tip": (0.42, 0.72, conf),
        "index_pip": (0.44, 0.48, conf),
        "middle_tip": (0.50, 0.75, conf),
        "middle_pip": (0.50, 0.49, conf),
        "ring_tip": (0.58, 0.72, conf),
        "ring_pip": (0.56, 0.48, conf),
        "little_tip": (0.65, 0.68, conf),
        "little_pip": (0.62, 0.46, conf),
    }


def _fist_landmarks(conf: float = 0.90) -> dict:
    return {
        "wrist": (0.5, 0.2, conf),
        "thumb_tip": (0.36, 0.38, conf),
        "index_tip": (0.46, 0.31, conf),
        "index_pip": (0.46, 0.40, conf),
        "middle_tip": (0.50, 0.30, conf),
        "middle_pip": (0.50, 0.40, conf),
        "ring_tip": (0.54, 0.31, conf),
        "ring_pip": (0.54, 0.40, conf),
        "little_tip": (0.58, 0.32, conf),
        "little_pip": (0.58, 0.40, conf),
    }


def _pinch_landmarks(conf: float = 0.90) -> dict:
    lm = _palm_landmarks(conf)
    lm["thumb_tip"] = (0.43, 0.68, conf)
    lm["index_tip"] = (0.44, 0.69, conf)
    return lm


def test_gesture_disabled_by_default_and_cursor_gating() -> None:
    gc = GestureController(enabled=False, cursor_enabled=False, stabilization_frames=2)
    assert gc.process_landmarks(_palm_landmarks()) is None

    gc.set_enabled(True, cursor_enabled=False)
    # Pinch stays blocked when cursor_enabled is False
    assert gc.process_landmarks(_pinch_landmarks(), now=1.0) is None
    assert gc.process_landmarks(_pinch_landmarks(), now=1.1) is None

    gc.set_enabled(True, cursor_enabled=True)
    assert gc.process_landmarks(_pinch_landmarks(), now=2.0) is None  # 1st frame
    ev = gc.process_landmarks(_pinch_landmarks(), now=2.1)  # 2nd stabilized frame
    assert ev is not None
    assert ev.gesture == GestureType.PINCH
    assert ev.action == "cursor_select"


def test_gesture_stabilization_confidence_and_cooldown() -> None:
    gc = GestureController(
        enabled=True,
        confidence_threshold=0.75,
        stabilization_frames=3,
        cooldown_seconds=1.5,
    )

    # Low confidence ignored
    assert gc.process_landmarks(_palm_landmarks(conf=0.4), now=1.0) is None

    # Requires 3 consecutive frames
    assert gc.process_landmarks(_palm_landmarks(), now=2.0) is None
    assert gc.process_landmarks(_palm_landmarks(), now=2.1) is None
    ev1 = gc.process_landmarks(_palm_landmarks(), now=2.2)
    assert ev1 is not None
    assert ev1.gesture == GestureType.OPEN_PALM
    assert ev1.action == "pause_assistant"

    # Cooldown suppresses immediate repeat
    assert gc.process_landmarks(_palm_landmarks(), now=2.5) is None

    # After cooldown, closed fist triggers pause_media after stabilization
    assert gc.process_landmarks(_fist_landmarks(), now=4.0) is None
    assert gc.process_landmarks(_fist_landmarks(), now=4.1) is None
    ev2 = gc.process_landmarks(_fist_landmarks(), now=4.2)
    assert ev2 is not None
    assert ev2.gesture == GestureType.CLOSED_FIST
    assert ev2.action == "pause_media"
