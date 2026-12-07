"""Phase 6 live integration tests against real Ollama qwen3:8b."""

from __future__ import annotations

import os
import time
from pathlib import Path

import psutil
import pytest

from jarvis.agent.models import AgentTaskState, AutonomyMode
from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_qwen3_multistep_plan_execute_and_personality_switch(tmp_path: Path) -> None:
    settings = Settings(
        ollama_base_url="http://127.0.0.1:11434",
        model_name="qwen3:8b",
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent_tasks.db"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        authorized_roots=[str(tmp_path)],
        autonomy_mode="intelligent",
        agent_max_steps=8,
        agent_max_tool_calls=12,
        agent_max_replans=2,
        agent_step_timeout_seconds=45.0,
    )
    engine = JarvisEngine(settings)
    engine.tools.authorized_roots.append(tmp_path)
    health = await engine.ollama.check_health()
    if not health.reachable:
        pytest.skip("Ollama server not running locally")

    proc = psutil.Process(os.getpid())
    target_dir = tmp_path / "demo_project"
    target_file = target_dir / "status.txt"

    objective = (
        f"Create the directory {target_dir}, then write 'phase6-ok' into {target_file}, "
        f"and then read {target_file} to verify its contents."
    )

    t0 = time.perf_counter()
    plan = await engine.agent.planner.create_plan(objective)
    planning_latency_s = time.perf_counter() - t0
    assert len(plan.steps) >= 2

    t1 = time.perf_counter()
    task = await engine.agent.create_and_run_task(
        objective,
        session_id="integration_s1",
        personality_id="jarvis",
        autonomy_mode=AutonomyMode.INTELLIGENT,
        prebuilt_plan=plan,
    )
    exec_latency_s = time.perf_counter() - t1
    rss_mb = proc.memory_info().rss / (1024 * 1024)

    print(
        f"\n[Phase 6 Live Metrics] planning={planning_latency_s:.2f}s "
        f"execution={exec_latency_s:.2f}s rss={rss_mb:.1f}MB state={task.state.value} "
        f"error={task.error!r} steps={[(s.step_id, s.tool_name, s.status.value, s.error) for s in (task.plan.steps if task.plan else [])]}"
    )

    assert task.state == AgentTaskState.COMPLETED
    assert target_file.exists()
    assert "phase6-ok" in target_file.read_text(encoding="utf-8")

    # Verify FRIDAY sees the exact same shared task state after personality switch
    await engine.switch_personality("friday")
    shared = await engine.agent.store.get(task.task_id)
    assert shared is not None
    assert shared.task_id == task.task_id
    assert shared.state == AgentTaskState.COMPLETED
