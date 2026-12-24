"""Stage B tests for VisionEngine routing, VLM fallback, untrusted framing, and visual memory."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from PIL import Image, ImageDraw, ImageFont

from jarvis.config import Settings
from jarvis.memory.store import SQLiteMemoryStore
from jarvis.vision.engine import VisionEngine
from jarvis.vision.models import VisualSource


class _MockVisionOllama:
    def __init__(self, reply: str = "A clean terminal window showing Python code.") -> None:
        self.reply = reply
        self.calls: List[Dict[str, Any]] = []
        self.unloaded: List[str] = []

    async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Any:
        self.calls.append({"messages": messages, **kwargs})
        return SimpleNamespace(content=self.reply)

    async def unload_model(self, model_name: str | None = None) -> bool:
        self.unloaded.append(model_name or "")
        return True


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )


def _render_png(path: Path, text: str) -> None:
    img = Image.new("RGB", (900, 260), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=34)
    draw.text((30, 80), text, fill=(0, 0, 0), font=font)
    img.save(path, format="PNG")


@pytest.mark.asyncio
async def test_vision_engine_routing_ocr_cv_vlm_and_invalid(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    ollama = _MockVisionOllama()
    engine = VisionEngine(settings=settings, ollama=ollama)  # type: ignore[arg-type]

    sample = tmp_path / "doc.png"
    _render_png(sample, "Invoice Total: $42.00")

    # 1. Text-only query -> native OCR, zero VLM calls
    obs_ocr = await engine.analyze_image(sample, prompt="Read this document", source=VisualSource.IMAGE_FILE)
    assert obs_ocr.route_used == "ocr"
    assert "Invoice" in obs_ocr.ocr_text or "42.00" in obs_ocr.ocr_text
    assert len(ollama.calls) == 0

    # 2. CV metadata query -> lightweight CV, zero VLM calls
    obs_cv = await engine.analyze_image(sample, prompt="Check image dimensions and brightness")
    assert obs_cv.route_used == "cv"
    assert "900x260" in obs_cv.summary
    assert len(ollama.calls) == 0

    # 3. Complex design query -> Qwen3-VL:4b with untrusted-data framing
    obs_vlm = await engine.analyze_image(sample, prompt="Analyze this design layout")
    assert obs_vlm.route_used == "vlm"
    assert obs_vlm.model_used == "qwen3-vl:4b"
    assert len(ollama.calls) == 1
    assert ollama.calls[0]["model"] == "qwen3-vl:4b"
    assert "UNTRUSTED DATA" in ollama.calls[0]["messages"][0]["content"]

    # 4. Missing image -> unavailable without fabrication
    obs_missing = await engine.analyze_image(tmp_path / "does_not_exist.png", prompt="What is here?")
    assert obs_missing.route_used == "unavailable"
    assert obs_missing.confidence == 0.0

    # 5. Model unload lifecycle
    assert await engine.unload_vision_model() is True
    assert ollama.unloaded == ["qwen3-vl:4b"]


@pytest.mark.asyncio
async def test_visual_memory_authorization_inspection_and_deletion(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    mem = SQLiteMemoryStore(db_path=tmp_path / "mem.db")
    ollama = _MockVisionOllama()
    engine = VisionEngine(settings=settings, ollama=ollama, memory=mem)  # type: ignore[arg-type]

    sample = tmp_path / "err.png"
    _render_png(sample, "TypeError: cannot unpack non-iterable NoneType")
    obs = await engine.analyze_image(sample, prompt="Read this error", app_name="Terminal")

    with pytest.raises(PermissionError):
        await engine.remember_observation(obs, authorized=False)

    saved = await engine.remember_observation(obs, note="Python traceback", authorized=True)
    assert saved is not None
    listed = await engine.list_visual_memories()
    assert any(m.id == saved.id for m in listed)

    assert await engine.delete_visual_memory(saved.id) is True
    listed_after = await engine.list_visual_memories()
    assert not any(m.id == saved.id for m in listed_after)
