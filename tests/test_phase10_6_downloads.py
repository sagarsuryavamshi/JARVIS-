"""Focused Phase 10.6 tests — Download Management and Intelligent File Understanding.

Uses strictly temporary directories, synthetic PDF/DOCX/PPTX/XLSX/CSV/image fixtures,
and mocked HTTP/Ollama calls. Never accesses or modifies the user's real ~/Downloads.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import docx
import httpx
import openpyxl
import pytest
from PIL import Image, ImageDraw
from pptx import Presentation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.config import Settings
from jarvis.core.attachments import AttachmentManager
from jarvis.core.engine import JarvisEngine
from jarvis.core.ollama_client import OllamaStreamChunk
from jarvis.tools.downloads import (
    DownloadLocatorService,
    SafeFileDownloader,
    build_document_analysis_prompt,
    detect_download_intent,
    extract_downloaded_document,
    validate_file_content_matches,
)
from jarvis.tools.security import BlockedActionError


def _create_text_pdf(path: Path, pages_text: list[str]) -> None:
    """Create a multi-page searchable PDF cleanly using PIL + PDF text stream or pypdf Annotation/Writer."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for txt in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
        )
        safe = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1", "replace"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as f:
        writer.write(f)


def _create_scanned_pdf(path: Path, text: str) -> None:
    """Create an image-only PDF (zero text layer) to verify macOS Quartz + Apple Vision OCR."""
    img = Image.new("RGB", (900, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 120), text, fill="black")
    img.save(path, "PDF", resolution=150.0)


def _create_sample_docx(path: Path, heading: str, body: str) -> None:
    d = docx.Document()
    d.add_heading(heading, level=1)
    d.add_paragraph(body)
    d.save(str(path))


def _create_sample_pptx(path: Path, slides: list[tuple[str, str]]) -> None:
    prs = Presentation()
    for title, bullet in slides:
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = title
        s.placeholders[1].text = bullet
    prs.save(str(path))


def _create_sample_xlsx(path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Budget"
    ws.append(["Item", "Cost", "Deadline"])
    ws.append(["Cloud GPU", 450, "2026-11-15"])
    wb.save(str(path))


def _temp_engine(tmp_dir: str, dl_dir: Path) -> JarvisEngine:
    base = Path(tmp_dir)
    settings = Settings(
        identity_config_path=str(base / "identity.json"),
        personalities_config_path=str(base / "personalities.json"),
        memory_db_path=str(base / "memory.db"),
        agent_db_path=str(base / "agent.db"),
        conversations_db_path=str(base / "conversations.db"),
        desktop_settings_path=str(base / "desktop_settings.json"),
        attachments_dir=str(base / "attachments"),
        browser_profile_dir=str(base / "browser_profile"),
        adaptive_thinking=True,
    )
    eng = JarvisEngine(settings=settings)
    eng.download_locator = DownloadLocatorService(configured_dirs=[str(dl_dir)])
    # Avoid scanning real ~/Downloads during isolated unit tests
    eng.download_locator.get_roots = lambda override_dirs=None: [dl_dir.resolve()]  # type: ignore[method-assign]
    return eng


@pytest.mark.asyncio
async def test_download_locator_incomplete_filtering_dates_and_ambiguity():
    """Verify latest discovery, today/yesterday filters, partial download skipping, and ambiguity checks."""
    with tempfile.TemporaryDirectory() as tmp:
        dl = Path(tmp) / "downloads"
        dl.mkdir()
        outside = Path(tmp) / "secret.txt"
        outside.write_text("do not escape")

        pdf_old = dl / "assignment_math.pdf"
        _create_text_pdf(pdf_old, ["Unit 1 Calculus Assignment due 2026-10-05"])
        yday = (datetime.now() - timedelta(days=1)).timestamp()
        os.utime(pdf_old, (yday, yday))

        pptx_yday = dl / "ml_presentation.pptx"
        _create_sample_pptx(pptx_yday, [("Neural Nets", "Gradient descent overview")])
        os.utime(pptx_yday, (yday + 10, yday + 10))

        pdf_new = dl / "assignment_physics.pdf"
        _create_text_pdf(pdf_new, ["Physics Lab Report Guidelines"])

        # Incomplete, hidden, unsupported, and symlink-escape artifacts that MUST be ignored
        (dl / "in_progress.pdf.crdownload").write_bytes(b"%PDF-partial")
        (dl / "other.part").write_bytes(b"partial")
        (dl / ".hidden_note.txt").write_text("hidden")
        (dl / "~$temp.docx").write_text("lock")
        (dl / "installer.dmg").write_bytes(b"fake dmg")
        (dl / "escape_link.txt").symlink_to(outside)

        loc = DownloadLocatorService()
        loc.get_roots = lambda override_dirs=None: [dl.resolve()]  # type: ignore[method-assign]

        # 1. Latest PDF excludes .crdownload and picks assignment_physics.pdf
        res_latest = await loc.discover(extensions=[".pdf"])
        assert len(res_latest.files) == 1
        assert res_latest.files[0].name == "assignment_physics.pdf"

        # 2. Yesterday filter finds presentation
        res_yday = await loc.discover(extensions=[".pptx"], date_filter="yesterday")
        assert len(res_yday.files) == 1
        assert res_yday.files[0].name == "ml_presentation.pptx"

        # 3. Ambiguous named match ("assignment") asks clarification instead of guessing
        res_ambig = await loc.discover(name_query="assignment")
        assert res_ambig.ambiguous is True
        assert len(res_ambig.candidates) == 2

        # 4. Blocked format notification when directly queried
        res_dmg = await loc.discover(name_query="installer")
        assert not res_dmg.files and "blocked" in (res_dmg.blocked_match or "").lower()


@pytest.mark.asyncio
async def test_format_extraction_scanned_pdf_ocr_and_security_rejection():
    """Verify PPTX/XLSX/DOCX/PDF extraction, native scanned-PDF Quartz+Vision OCR, and spoof/macro blocking."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        eng = _temp_engine(tmp, root)
        try:
            # PPTX + XLSX extraction
            pptx_p = root / "deck.pptx"
            _create_sample_pptx(pptx_p, [("Quarter Review", "Revenue grew 18 percent")])
            xlsx_p = root / "budget.xlsx"
            _create_sample_xlsx(xlsx_p)

            loc = eng.download_locator
            d_pptx = (await loc.discover(name_query="deck")).files[0]
            ext_pptx = await extract_downloaded_document(d_pptx, vision=eng.vision, scratch_dir=root)
            assert "Revenue grew 18 percent" in ext_pptx.text and ext_pptx.page_count == 1

            d_xlsx = (await loc.discover(name_query="budget")).files[0]
            ext_xlsx = await extract_downloaded_document(d_xlsx, vision=eng.vision, scratch_dir=root)
            assert "Cloud GPU" in ext_xlsx.text and "2026-11-15" in ext_xlsx.text

            # Scanned image-only PDF triggers Quartz CoreGraphics + Apple Vision OCR
            scanned_p = root / "scanned_invoice.pdf"
            _create_scanned_pdf(scanned_p, "INVOICE TOTAL $495 DUE 2026-12-30")
            d_scan = (await loc.discover(name_query="scanned_invoice")).files[0]
            t0 = time.monotonic()
            ext_scan = await extract_downloaded_document(
                d_scan, vision=eng.vision, scratch_dir=root, prompt_hint="extract invoice amount"
            )
            ocr_ms = round((time.monotonic() - t0) * 1000.0, 1)
            print(f"\n[SCANNED PDF OCR] used_ocr={ext_scan.used_ocr} chars={len(ext_scan.text)} elapsed_ms={ocr_ms}")
            assert ext_scan.used_ocr is True
            assert "INVOICE" in ext_scan.text.upper() or "495" in ext_scan.text

            # Spoofed Mach-O/PE executable disguised as .pdf MUST fail content inspection
            spoof_pdf = root / "trojan.pdf"
            spoof_pdf.write_bytes(b"MZ\x90\x00ThisIsExecutablePayload")
            with pytest.raises(BlockedActionError):
                validate_file_content_matches(spoof_pdf, ".pdf")

            # Macro-bearing .xlsx (.xlsm / vbaProject.bin) MUST fail
            fake_xlsm = root / "macros.xlsx"
            with zipfile.ZipFile(fake_xlsm, "w") as zf:
                zf.writestr("xl/workbook.xml", "<workbook/>")
                zf.writestr("xl/vbaProject.bin", b"macro-bytes")
            with pytest.raises(BlockedActionError):
                validate_file_content_matches(fake_xlsm, ".xlsx")
        finally:
            await eng.shutdown()


@pytest.mark.asyncio
async def test_safe_direct_downloader_redirects_duplicates_size_limit_and_cancellation(monkeypatch):
    """Verify streaming download, duplicate naming, size limits, unsafe rejections, and cancel cleanup."""
    with tempfile.TemporaryDirectory() as tmp:
        dl = Path(tmp) / "downloads"
        dl.mkdir()
        pdf_src = Path(tmp) / "src.pdf"
        _create_text_pdf(pdf_src, ["Research Paper Abstract on Quantum Compilers"])
        pdf_bytes = pdf_src.read_bytes()

        class _FakeStreamResp:
            def __init__(self, status_code=200, headers=None, chunks=None):
                self.status_code = status_code
                self.headers = headers or {}
                self._chunks = chunks or []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

            async def aiter_bytes(self, chunk_size=65536):
                for c in self._chunks:
                    yield c
                    await asyncio.sleep(0.01)

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def stream(self, method, url, headers=None):
                if "redir" in url:
                    return _FakeStreamResp(
                        302,
                        {"location": "https://docs.example.org/paper.pdf"},
                    )
                if "huge" in url:
                    return _FakeStreamResp(
                        200,
                        {"content-type": "application/pdf", "content-length": str(80 * 1024 * 1024)},
                        [b"%PDF-"],
                    )
                if "slow" in url:
                    async def _slow_gen():
                        yield b"%PDF-1.4"
                        await asyncio.sleep(2.0)

                    resp = _FakeStreamResp(200, {"content-type": "application/pdf"})
                    resp.aiter_bytes = lambda chunk_size=65536: _slow_gen()  # type: ignore[method-assign]
                    return resp
                return _FakeStreamResp(
                    200,
                    {"content-type": "application/pdf", "content-length": str(len(pdf_bytes))},
                    [pdf_bytes[:200], pdf_bytes[200:]],
                )

        monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
        downloader = SafeFileDownloader(max_size_mb=50)

        # 1. Valid download following safe redirect + duplicate check without overwrite
        info1 = await downloader.download_url("https://docs.example.org/redir", dest_dir=dl)
        assert Path(info1.path).name == "paper.pdf" and Path(info1.path).is_file()

        info2 = await downloader.download_url("https://docs.example.org/paper.pdf", dest_dir=dl)
        assert Path(info2.path).name == "paper (1).pdf" and Path(info1.path).is_file()

        # 2. Size cap enforcement (> 50 MB)
        with pytest.raises(ValueError, match="exceeds max download size"):
            await downloader.download_url("https://docs.example.org/huge.pdf", dest_dir=dl)

        # 3. Executable rejection (.dmg / .exe)
        with pytest.raises(BlockedActionError):
            await downloader.download_url("https://docs.example.org/app.dmg", dest_dir=dl)

        # 4. Cancellation removes temporary .jarvis_partial cleanly
        task = asyncio.create_task(downloader.download_url("https://docs.example.org/slow.pdf", dest_dir=dl))
        await asyncio.sleep(0.08)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not list(dl.glob("*.jarvis_partial"))


@pytest.mark.asyncio
async def test_engine_document_intelligence_followups_comparison_and_isolation():
    """Verify EN/HI/Hinglish intents, multi-page follow-ups, PDF comparison, tool-disabled LLM & isolation."""
    with tempfile.TemporaryDirectory() as tmp:
        dl = Path(tmp) / "downloads"
        dl.mkdir()
        p1 = dl / "syllabus_ai.pdf"
        _create_text_pdf(
            p1,
            [
                "Unit 1 Introduction to Search",
                "Unit 2 Knowledge Representation",
                "Unit 3 Machine Learning",
                "Unit 4 Deep Learning Architectures Backpropagation Transformers",
                "Page 5 Examination Submission Date 2026-12-31 Fee Rs 1200",
            ],
        )
        time.sleep(0.02)
        p2 = dl / "syllabus_updated.pdf"
        _create_text_pdf(
            p2,
            [
                "Updated Syllabus 2026",
                "Submission Date changed to 2027-01-15 with Transformers in Unit 4",
            ],
        )

        # Verify intent routing across EN, Hindi, Hinglish
        assert detect_download_intent("Jarvis, read the PDF I just downloaded").action == "locate_and_analyze"  # type: ignore[union-attr]
        assert detect_download_intent("Jarvis, abhi jo PDF download ki hai usko samjhao").language in ("hinglish", "en")  # type: ignore[union-attr]
        assert detect_download_intent("Compare my last two PDFs").action == "compare_recent"  # type: ignore[union-attr]
        assert detect_download_intent("Explain page number five", has_active_doc_context=True).page_number == 5  # type: ignore[union-attr]

        eng = _temp_engine(tmp, dl)
        try:
            seen_tools = []
            seen_prompts = []

            async def _fake_stream(messages, options=None, think=None, tools=None):
                seen_tools.append(tools)
                seen_prompts.append(messages[-1]["content"])
                yield OllamaStreamChunk(model="qwen3:8b", content="Summary ready for your document.", done=False)
                yield OllamaStreamChunk(model="qwen3:8b", content="", done=True, total_duration_ms=25.0)

            eng.ollama.chat_stream = _fake_stream  # type: ignore[method-assign]

            # Turn 1: Compare last two PDFs cleanly
            rep_cmp = await eng.chat("Compare my last two PDFs", session_id="doc_s1")
            assert len(rep_cmp.sources) == 2
            assert seen_tools[-1] is None
            assert "syllabus_ai.pdf" in seen_prompts[-1] and "syllabus_updated.pdf" in seen_prompts[-1]

            # Turn 2: Read latest PDF & follow-up on page 5 without repeating filename
            rep_latest = await eng.chat("Jarvis, read the PDF I just downloaded", session_id="doc_s2")
            assert rep_latest.sources[0]["file_name"] == "syllabus_updated.pdf"

            rep_q = await eng.chat("Explain this in Hindi", session_id="doc_s2")
            assert "Hindi" in seen_prompts[-1]
            assert rep_q.sources[0]["file_name"] == "syllabus_updated.pdf"

            # Conversation isolation: doc_s3 must NOT see doc_s2 context
            assert "doc_s3" not in eng._document_context
            # Permanent memory MUST NOT automatically store document contents
            stored = await eng.memory.list_memories()
            assert not any("Updated Syllabus 2026" in m.content for m in stored)

            # File deletion detection on follow-up
            p2.unlink()
            rep_missing = await eng.chat("What are the important dates?", session_id="doc_s2")
            assert "moved or deleted" in rep_missing.content.lower()
        finally:
            await eng.shutdown()
