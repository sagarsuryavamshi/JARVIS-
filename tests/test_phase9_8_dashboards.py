"""Targeted Phase 9.8 verification tests (Memory CRUD, Computer Vision, Live Agent Activity)."""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image, ImageDraw
from starlette.testclient import TestClient

from jarvis.agent.models import (
    AgentTask,
    AgentTaskState,
    AutonomyMode,
    ExecutionPlan,
    PlanStep,
    StepStatus,
)
from jarvis.config import Settings
from jarvis.core.ollama_client import OllamaStatus
from jarvis.main import create_app
from jarvis.vision.models import VisualObservation, VisualSource


def _build_test_app(tmp_path: Path):
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
    )
    app = create_app(settings)
    bridge = app.state.desktop_bridge
    bridge.engine.ollama.check_health = AsyncMock(
        return_value=OllamaStatus(
            reachable=True,
            base_url="http://127.0.0.1:11434",
            configured_model="qwen3:8b",
            model_available=True,
            available_models=["qwen3:8b"],
        )
    )
    return app, bridge


def _make_png_data_url(path: Path, text: str = "JARVIS 9.8") -> tuple[str, Path]:
    img = Image.new("RGB", (240, 80), color=(15, 20, 30))
    draw = ImageDraw.Draw(img)
    draw.text((20, 28), text, fill=(240, 248, 255))
    img.save(path, format="PNG")
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}", path


@pytest.mark.asyncio
async def test_phase9_8_check1_memory_dashboard_crud(tmp_path: Path) -> None:
    """Check 1: Memory CRUD (add, edit, search, pin, toggle auto-memory, export, import, bulk delete, clear preserving conversations)."""
    app, _bridge = _build_test_app(tmp_path)

    with patch.dict("os.environ", {"JARVIS_DESKTOP_TOKEN": "tok-98-mem"}):
        with TestClient(app) as client:
            headers = {"X-Jarvis-Token": "tok-98-mem"}

            # Create a conversation first to prove clear-memories leaves conversations intact
            conv = client.post(
                "/desktop/conversations",
                json={"title": "Keep Me", "temporary": False},
                headers=headers,
            )
            assert conv.status_code == 200
            conv_id = conv.json()["conversation"]["id"]

            # Add memory via JSON payload
            add1 = client.post(
                "/memory",
                json={
                    "content": "My preferred programming language is Python.",
                    "ui_category": "programming_preferences",
                    "pinned": True,
                },
                headers=headers,
            )
            assert add1.status_code == 200
            mem1 = add1.json()
            assert mem1["pinned"] is True
            assert mem1["ui_category"] == "programming_preferences"

            add2 = client.post(
                "/memory",
                json={
                    "content": "I am developing FleetCargex.",
                    "ui_category": "projects",
                    "pinned": False,
                },
                headers=headers,
            )
            assert add2.status_code == 200
            mem2_id = add2.json()["id"]

            # List & category filter
            listed = client.get("/memory?ui_category=programming_preferences", headers=headers)
            assert listed.status_code == 200
            assert any(m["id"] == mem1["id"] for m in listed.json())

            # Search
            searched = client.get("/memory/search?q=FleetCargex", headers=headers)
            assert searched.status_code == 200
            assert any(m["id"] == mem2_id for m in searched.json())

            # Edit (update content, category, pinned)
            edited = client.patch(
                f"/memory/{mem1['id']}",
                json={
                    "content": "My primary programming languages are Python and TypeScript.",
                    "ui_category": "programming_preferences",
                    "pinned": False,
                },
                headers=headers,
            )
            assert edited.status_code == 200
            assert edited.json()["pinned"] is False
            assert "TypeScript" in edited.json()["content"]

            # Toggle auto-memory
            dis = client.post("/memory/disable", headers=headers)
            assert dis.status_code == 200
            assert dis.json()["enabled"] is False
            ena = client.post("/memory/enable", headers=headers)
            assert ena.status_code == 200
            assert ena.json()["enabled"] is True

            # Export + Import roundtrip
            exported = client.get("/memory/export-json", headers=headers)
            assert exported.status_code == 200
            payload = exported.json()
            assert len(payload["memories"]) >= 2

            # Bulk delete mem2
            bulk = client.post("/memory/bulk-delete", json={"ids": [mem2_id]}, headers=headers)
            assert bulk.status_code == 200
            assert bulk.json()["deleted"] == 1

            # Import back one item
            imp = client.post(
                "/memory/import",
                json={
                    "memories": [
                        {
                            "content": "I prefer concise technical explanations.",
                            "ui_category": "preferences",
                            "pinned": True,
                        }
                    ]
                },
                headers=headers,
            )
            assert imp.status_code == 200
            assert imp.json()["imported"] == 1

            # Clear all permanent memories (must preserve conversations)
            cleared = client.post(
                "/memory/clear",
                json={"all": True, "confirm": True},
                headers=headers,
            )
            assert cleared.status_code == 200
            assert cleared.json()["cleared"] >= 2

            remaining = client.get("/memory", headers=headers)
            assert remaining.status_code == 200
            assert remaining.json() == []

            convs_after = client.get("/desktop/conversations", headers=headers)
            assert convs_after.status_code == 200
            assert any(c["id"] == conv_id for c in convs_after.json()["conversations"])


@pytest.mark.asyncio
async def test_phase9_8_check2_vision_dashboard(tmp_path: Path) -> None:
    """Check 2: Computer Vision status, image OCR/analysis, and explicit camera start/frame/stop resource release."""
    app, bridge = _build_test_app(tmp_path)
    data_url, frame_path = _make_png_data_url(tmp_path / "sample.png")

    with patch.dict("os.environ", {"JARVIS_DESKTOP_TOKEN": "tok-98-vis"}):
        with TestClient(app) as client:
            headers = {"X-Jarvis-Token": "tok-98-vis"}

            status = client.get("/vision/status", headers=headers)
            assert status.status_code == 200
            assert "vision_model" in status.json()
            assert status.json()["camera"]["active"] is False

            # Image analysis & OCR mode
            fake_obs = VisualObservation(
                source=VisualSource.IMAGE_FILE,
                summary="Blue header banner with JARVIS 9.8 text.",
                ocr_text="JARVIS 9.8",
                route_used="ocr",
                confidence=0.92,
                latency_ms=12.4,
            )
            with patch.object(
                bridge.engine.vision,
                "analyze_image",
                new=AsyncMock(return_value=fake_obs),
            ) as mock_analyze:
                res = client.post(
                    "/vision/image/analyze",
                    json={
                        "image_base64": data_url,
                        "filename": "sample.png",
                        "prompt": "What is in this image?",
                        "mode": "analyze",
                    },
                    headers=headers,
                )
                assert res.status_code == 200
                assert mock_analyze.called
                body = res.json()
                assert body["summary"] == fake_obs.summary
                assert body["ocr_text"] == "JARVIS 9.8"

            # Explicit camera start -> frame preview -> stop cleanup
            def _fake_start(device_index=None):
                bridge.engine.camera._active = True
                return {"active": True, "device_index": device_index or 0}

            def _fake_stop():
                bridge.engine.camera._active = False
                return {"active": False}

            with (
                patch.object(bridge.engine.camera, "start", side_effect=_fake_start),
                patch.object(
                    bridge.engine.camera,
                    "capture_frame",
                    return_value=frame_path,
                ),
                patch.object(bridge.engine.camera, "stop", side_effect=_fake_stop) as mock_stop,
            ):
                s = client.post("/vision/camera/start?device_index=0", headers=headers)
                assert s.status_code == 200
                assert s.json()["active"] is True

                f = client.get("/vision/camera/frame", headers=headers)
                assert f.status_code == 200
                assert f.json()["preview_data_url"].startswith("data:image/jpeg;base64,")

                st = client.post("/vision/camera/stop", headers=headers)
                assert st.status_code == 200
                assert st.json()["active"] is False
                assert mock_stop.called


@pytest.mark.asyncio
async def test_phase9_8_check3_live_agent_activity_dashboard(tmp_path: Path) -> None:
    """Check 3: Live Agent Activity task execution events, secret redaction, non-idempotent retry, and history clearing."""
    app, bridge = _build_test_app(tmp_path)
    agent = bridge.engine.agent
    recorded_events = []
    agent.subscribe(recorded_events.append)

    # Register a harmless deterministic tool for execution
    from pydantic import BaseModel, ConfigDict
    from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
    from jarvis.tools.security import RiskLevel

    class _HarmlessArgs(BaseModel):
        model_config = ConfigDict(extra="allow")
        item: str = "ok"

    async def _harmless_echo(args: _HarmlessArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(success=True, output=f"checked:{args.item}")

    agent.tools.register(
        ToolDefinition(
            name="phase98_harmless_check",
            description="Harmless diagnostic check tool.",
            parameters_model=_HarmlessArgs,
            risk_level=RiskLevel.SAFE,
            handler=_harmless_echo,
        )
    )

    with patch.dict("os.environ", {"JARVIS_DESKTOP_TOKEN": "tok-98-agt"}):
        with TestClient(app) as client:
            headers = {"X-Jarvis-Token": "tok-98-agt"}

            # Persist a partially completed task with both a sensitive step arg and an incomplete step
            task = AgentTask(
                task_id="task_98_demo",
                objective="Verify dashboard telemetry pipeline",
                state=AgentTaskState.PARTIALLY_COMPLETED,
                autonomy_mode=AutonomyMode.INTELLIGENT,
                session_id="desktop",
                personality_id="jarvis",
                plan=ExecutionPlan(
                    objective="Verify pipeline",
                    steps=[
                        PlanStep(
                            step_id="s1",
                            title="Completed non-idempotent step",
                            description="Completed non-idempotent step",
                            tool_name="phase98_harmless_check",
                            arguments={"item": "one", "api_key": "super-secret-value"},
                            status=StepStatus.COMPLETED,
                            result_output="checked:one",
                            attempts=1,
                            idempotent=False,
                        ),
                        PlanStep(
                            step_id="s2",
                            title="Pending retryable step",
                            description="Pending retryable step",
                            tool_name="phase98_harmless_check",
                            arguments={"item": "two", "password": "top-secret-password"},
                            status=StepStatus.FAILED,
                            error="Transient failure",
                            attempts=1,
                            idempotent=True,
                        ),
                    ],
                ),
            )
            await agent.store.save(task)

            # Verify /agent/tasks returns redacted args (never leaking secrets)
            listed = client.get("/agent/tasks", headers=headers)
            assert listed.status_code == 200
            fetched = next(t for t in listed.json() if t["task_id"] == task.task_id)
            assert fetched["plan"]["steps"][0]["arguments"]["api_key"] != "super-secret-value"
            assert fetched["plan"]["steps"][1]["arguments"]["password"] != "top-secret-password"

            # Retry task -> should emit live events and skip already-completed non-idempotent s1
            retried = client.post(f"/agent/tasks/{task.task_id}/retry", headers=headers)
            assert retried.status_code == 200
            retried_task = retried.json()
            assert retried_task["state"] == AgentTaskState.COMPLETED.value
            # Completed non-idempotent step s1 must NOT have been executed twice
            assert retried_task["plan"]["steps"][0]["attempts"] == 1
            assert "checked:two" in (retried_task["plan"]["steps"][1]["result_output"] or "")

            assert len(recorded_events) >= 1

            # Clear task history
            clr = client.post(
                "/agent/tasks/clear",
                json={"task_ids": [task.task_id], "confirm": True},
                headers=headers,
            )
            assert clr.status_code == 200
            assert clr.json()["deleted"] == 1
