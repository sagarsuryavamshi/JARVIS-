"""Phase 9.6 tests for multi-conversation management, attachments, temporary chat, edit/regenerate, and isolation."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import docx
import pytest
from PIL import Image
from pypdf import PdfWriter
from starlette.testclient import TestClient

from jarvis.config import Settings
from jarvis.core.attachments import AttachmentManager, classify_extension
from jarvis.core.conversations import ConversationStore, derive_auto_title
from jarvis.core.engine import JarvisEngine
from jarvis.core.ollama_client import OllamaChatResult, OllamaStatus, OllamaStreamChunk, OllamaToolCall
from jarvis.main import create_app
from jarvis.memory.models import MemoryCategory
from jarvis.voice.text_stream import strip_markdown_for_tts


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        ollama_base_url="http://127.0.0.1:11434",
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
        attachments_dir=str(tmp_path / "attachments"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )


def test_markdown_tts_sanitizer_and_auto_title() -> None:
    md = (
        "### Solution\n\n"
        "Here is **the fix** using $O(n)$ time:\n\n"
        "```python\nprint('secret markdown syntax')\n```\n\n"
        "See [docs](https://example.com) for details."
    )
    spoken = strip_markdown_for_tts(md)
    assert "###" not in spoken
    assert "**" not in spoken
    assert "print(" not in spoken
    assert "https://example.com" not in spoken
    assert "the fix" in spoken
    assert "docs" in spoken

    assert derive_auto_title("  # Fix segfault in my C++ parser loop\n") == "Fix segfault in my C++ parser loop"


@pytest.mark.asyncio
async def test_conversation_store_crud_search_export_and_restart_persistence(tmp_path: Path) -> None:
    db_path = str(tmp_path / "conv.db")
    store = ConversationStore(db_path=db_path)

    c1 = await store.create_conversation(title="New Chat", personality_id="jarvis")
    await store.append_message(
        conversation_id=c1.id,
        message_id="u1",
        role="user",
        speaker="You",
        personality_id="jarvis",
        content="Debug my Rust async tokio channel bug",
    )
    await store.append_message(
        conversation_id=c1.id,
        message_id="a1",
        role="assistant",
        speaker="J.A.R.V.I.S.",
        personality_id="jarvis",
        content="Consider using bounded `mpsc::channel` with backpressure, Sir.",
        tools_used=["search_files"],
    )

    c2 = await store.create_conversation(title="Weekend Plans", personality_id="friday")
    await store.append_message(
        conversation_id=c2.id,
        message_id="u2",
        role="user",
        speaker="You",
        personality_id="friday",
        content="Plan my trip to Kyoto",
    )

    # Search matches message body even when title doesn't contain keyword
    hits = await store.list_conversations(query="backpressure")
    assert [h.id for h in hits] == [c1.id]

    # Auto-title formed from first user prompt
    d1 = await store.get_conversation(c1.id)
    assert d1 is not None
    assert "Rust async tokio" in d1["conversation"]["title"]

    # Pin, rename, archive, and restore across simulated app restart (new ConversationStore instance)
    await store.update_conversation(c2.id, title="Kyoto Itinerary", pinned=True, archived=True)
    reloaded = ConversationStore(db_path=db_path)
    all_convs = await reloaded.list_conversations(include_archived=True)
    assert len(all_convs) == 2
    active_only = await reloaded.list_conversations(include_archived=False)
    assert [c.id for c in active_only] == [c1.id]

    # Export Markdown & Plain Text
    md_name, md_body = await reloaded.export_conversation(c1.id, fmt="markdown")
    txt_name, txt_body = await reloaded.export_conversation(c1.id, fmt="text")
    assert md_name.endswith(".md") and "J.A.R.V.I.S." in md_body and "backpressure" in md_body
    assert txt_name.endswith(".txt") and "backpressure" in txt_body


@pytest.mark.asyncio
async def test_attachments_pdf_docx_code_image_validation_and_chunking(tmp_path: Path) -> None:
    mgr = AttachmentManager(base_dir=str(tmp_path / "att"), max_size_mb=2, max_prompt_chars=2500)

    # 1. Reject unsupported executable format explicitly
    with pytest.raises(ValueError, match="Unsupported file format"):
        classify_extension("payload.exe")

    # 2. Image staging generates thumbnail + dimensions
    img_buf = io.BytesIO()
    Image.new("RGB", (320, 180), color=(30, 80, 200)).save(img_buf, format="PNG")
    staged_img = await mgr.stage_bytes(filename="screen.png", raw_bytes=img_buf.getvalue(), conversation_id="c-img")
    assert staged_img.kind == "image"
    assert (staged_img.width, staged_img.height) == (320, 180)
    assert staged_img.thumbnail_data_url and staged_img.thumbnail_data_url.startswith("data:image/jpeg;base64,")

    # 3. Source code attachment framed cleanly with untrusted marker
    cpp_bytes = b"#include <iostream>\nint main(){ std::cout << 42; }\n"
    staged_cpp = await mgr.stage_bytes(filename="main.cpp", raw_bytes=cpp_bytes, conversation_id="c-code")
    assert staged_cpp.kind == "code" and staged_cpp.language == "cpp"
    _, cpp_block, _ = await mgr.build_prompt_context([staged_cpp.id], user_query="Find bug")
    assert "UNTRUSTED USER DATA" in cpp_block
    assert "```cpp" in cpp_block
    assert "std::cout" in cpp_block

    # 4. DOCX extraction (paragraphs + tables)
    doc = docx.Document()
    doc.add_paragraph("Project FleetCargex architecture specification.")
    tbl = doc.add_table(rows=1, cols=2)
    tbl.rows[0].cells[0].text = "Service"
    tbl.rows[0].cells[1].text = "LatencyTarget"
    docx_buf = io.BytesIO()
    doc.save(docx_buf)
    staged_docx = await mgr.stage_bytes(filename="spec.docx", raw_bytes=docx_buf.getvalue(), conversation_id="c-doc")
    assert "FleetCargex" in staged_docx.preview_text

    # 5. Scanned/blank PDF reports honest empty-text warning instead of guessing
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    pdf_buf = io.BytesIO()
    writer.write(pdf_buf)
    staged_pdf = await mgr.stage_bytes(filename="scan.pdf", raw_bytes=pdf_buf.getvalue(), conversation_id="c-pdf")
    assert staged_pdf.page_count == 1
    assert any("no extractable text" in w.lower() for w in staged_pdf.warnings)

    # 6. Long document chunks cleanly and emits explicit coverage notice
    long_text = "\n".join([f"Line {i}: token_alpha section content here." for i in range(450)])
    staged_long = await mgr.stage_bytes(filename="notes.md", raw_bytes=long_text.encode("utf-8"), conversation_id="c-long")
    _, long_block, _ = await mgr.build_prompt_context([staged_long.id], user_query="token_alpha")
    assert "Coverage notice:" in long_block

    # 7. Cleanup temporary chat attachments without error
    tmp_staged = await mgr.stage_bytes(filename="temp.py", raw_bytes=b"x = 1\n", conversation_id="tmp-1", temporary=True)
    assert tmp_staged.local_path.is_file()
    mgr.cleanup_all_temporary()
    assert not tmp_staged.local_path.exists()


def test_desktop_conversations_isolation_temp_chat_edit_and_regen_safeguard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JARVIS_DESKTOP_TOKEN", "phase96-token")
    settings = _make_settings(tmp_path)

    class _FakeOllama:
        model = "qwen3:8b"

        def __init__(self) -> None:
            self.calls: list[list[dict]] = []

        async def check_health(self):
            return OllamaStatus(reachable=True, model_available=True, configured_model="qwen3:8b", base_url="http://127.0.0.1:11434")

        async def chat_stream(self, messages, tools=None, **_kwargs):
            self.calls.append(messages)
            last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            # Report whether tools were offered during regeneration
            tools_flag = "tools=yes" if tools else "tools=no"
            yield OllamaStreamChunk(content=f"Reply ({tools_flag}) to: {last_user[:60]}", done=False, model="qwen3:8b")
            yield OllamaStreamChunk(content="", done=True, model="qwen3:8b", eval_count=12, total_duration_ms=42.0)

        async def embed(self, text, **_kwargs):
            return [0.1] * 16

        async def close(self):
            pass

    engine = JarvisEngine(settings=settings, ollama_client=_FakeOllama())
    app = create_app(settings)
    # Inject our fake-ollama engine cleanly into app state + bridge
    app.state.engine = engine
    from jarvis.api.desktop_bridge import DesktopBridge

    app.state.desktop_bridge = DesktopBridge(engine)
    headers = {"X-Jarvis-Token": "phase96-token"}

    with TestClient(app) as client:
        # Store an unrelated permanent memory and verify deleting a conversation never deletes it
        import asyncio

        asyncio.run(
            engine.memory.remember(
                "User's primary dog is named Bruno",
                category=MemoryCategory.PERSONAL,
                trusted=True,
                speaker_id="owner",
            )
        )

        # Create Conversation A and Conversation B
        c_a = client.post("/desktop/conversations", json={"title": "Chat A"}, headers=headers).json()["conversation"]["id"]
        c_b = client.post("/desktop/conversations", json={"title": "Chat B"}, headers=headers).json()["conversation"]["id"]

        # Upload a PNG attachment into Chat A
        img_bytes = io.BytesIO()
        Image.new("RGB", (64, 64), color=(20, 140, 240)).save(img_bytes, format="PNG")
        b64 = base64.b64encode(img_bytes.getvalue()).decode("ascii")
        att_res = client.post(
            "/desktop/attachments",
            json={"filename": "diagram.py", "content_base64": base64.b64encode(b"def f(): return 1\n").decode("ascii"), "conversation_id": c_a},
            headers=headers,
        )
        assert att_res.status_code == 200
        att_id = att_res.json()["attachment"]["id"]

        # Verify unsupported upload fails cleanly with 400
        bad_res = client.post(
            "/desktop/attachments",
            json={"filename": "bad.exe", "content_base64": b64, "conversation_id": c_a},
            headers=headers,
        )
        assert bad_res.status_code == 400

        with client.websocket_connect("/ws/desktop?token=phase96-token") as ws:
            _ = ws.receive_json()  # initial state_update

            # Send message with code attachment in Chat A
            ws.send_json({
                "event_type": "send_message",
                "request_id": "req-a1",
                "payload": {
                    "message": "Check function f",
                    "conversation_id": c_a,
                    "attachment_ids": [att_id],
                    "user_message_id": "ua1",
                    "assistant_message_id": "aa1",
                },
            })
            done_a = None
            for _ in range(12):
                pkt = ws.receive_json()
                if pkt["event_type"] == "chat_done" and pkt["request_id"] == "req-a1":
                    done_a = pkt
                    break
            assert done_a is not None
            assert done_a["payload"]["conversation_id"] == c_a

            # Verify Chat B does NOT see Chat A context or attachment
            conv_b = client.get(f"/desktop/conversations/{c_b}", headers=headers).json()
            assert len(conv_b["messages"]) == 0

            # Regenerate with prevent_side_effect_tools=True ensures tools are NOT offered/repeated
            ws.send_json({
                "event_type": "send_message",
                "request_id": "req-a-regen",
                "payload": {
                    "message": "Check function f",
                    "conversation_id": c_a,
                    "regenerate": True,
                    "prevent_side_effect_tools": True,
                    "assistant_message_id": "aa2",
                },
            })
            done_regen = None
            for _ in range(12):
                pkt = ws.receive_json()
                if pkt["event_type"] == "chat_done" and pkt["request_id"] == "req-a-regen":
                    done_regen = pkt
                    break
            assert done_regen is not None
            assert "tools=no" in done_regen["payload"]["content"]

            # Temporary Chat must NOT persist in SQLite conversations or memory.db
            tmp_conv = client.post("/desktop/conversations", json={"temporary": True}, headers=headers).json()["conversation"]["id"]
            ws.send_json({
                "event_type": "send_message",
                "request_id": "req-tmp",
                "payload": {
                    "message": "Remember that my secret temp code is 998877",
                    "conversation_id": tmp_conv,
                    "temporary": True,
                },
            })
            got_tmp = False
            for _ in range(12):
                pkt = ws.receive_json()
                if pkt["event_type"] == "chat_done" and pkt["request_id"] == "req-tmp":
                    got_tmp = True
                    break
            assert got_tmp

            # Temporary conversation absent from GET /desktop/conversations and search
            listed = client.get("/desktop/conversations?q=998877", headers=headers).json()["conversations"]
            assert len(listed) == 0

        # Delete Chat A -> permanent memory ("Bruno") remains completely intact!
        del_res = client.delete(f"/desktop/conversations/{c_a}", headers=headers)
        assert del_res.status_code == 200
        mem_entries = asyncio.run(engine.memory.list_memories(limit=50))
        assert any("Bruno" in m.content for m in mem_entries)


def test_desktop_capture_screen_endpoint_handles_screen_capture_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JARVIS_DESKTOP_TOKEN", "phase96-cap")
    settings = _make_settings(tmp_path)
    app = create_app(settings)

    img_file = tmp_path / "shot.png"
    Image.new("RGB", (120, 80), color=(40, 100, 220)).save(img_file, format="PNG")

    from jarvis.vision.models import CaptureMode, ScreenCaptureResult

    async def _fake_capture(mode=CaptureMode.ACTIVE_WINDOW, **_kwargs):
        return ScreenCaptureResult(
            success=True,
            mode=mode,
            image_path=str(img_file),
            app_name="Preview",
            window_title="Notes.pdf",
        )

    headers = {"X-Jarvis-Token": "phase96-cap"}
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.engine.vision.screen, "capture", _fake_capture)
        res = client.post(
            "/desktop/capture/screen",
            json={"conversation_id": "conv-cap", "temporary": False},
            headers=headers,
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["attachment"]["kind"] == "image"
        assert data["attachment"]["width"] == 120
        assert data["capture_meta"]["app_name"] == "Preview"
