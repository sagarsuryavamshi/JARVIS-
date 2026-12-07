"""Voice interaction state machine definitions."""

from enum import Enum


class VoiceState(str, Enum):
    """Lifecycle states for real-time and standby voice conversation."""

    IDLE = "idle"
    STANDBY = "standby"
    ACTIVATED = "activated"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    SWITCHING = "switching"
    MUTED = "muted"
    ERROR = "error"
