"""Phase 10.10 — Browser intelligence optimization, stabilization, and standalone compatibility tests."""

from __future__ import annotations

import asyncio
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.tools.browser import BrowserManager, extract_browser_request
from jarvis.tools.browser_policy import (
    BrowserDiagnosticsStore,
    BrowserSecurityPolicy,
    SharedHttpClientPool,
)
from jarvis.tools.chrome_tabs import detect_multi_tab_intent
from jarvis.tools.downloads import (
    DownloadFileInfo,
    SafeFileDownloader,
    detect_download_intent,
    extract_downloaded_document,
)
from jarvis.tools.research import ResearchWorkflowService, detect_research_intent
from jarvis.tools.security import BlockedActionError
from jarvis.tools.web_reader import (
    ExtractedWebPage,
    WebPageReaderService,
    detect_webpage_intent,
)
from jarvis.tools.web_search import (
    BaseSearchProvider,
    SearchResult,
    WebSearchService,
    detect_search_intent,
)
from jarvis.tools.youtube_chrome import detect_personal_youtube_intent


@pytest.mark.asyncio
async def test_http_connection_pool_reuse_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pooled async HTTP clients initialize lazily, reuse connections, and close cleanly."""
    created_instances: List[Any] = []
    closed_instances: List[Any] = []

    class _PoolableAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.is_closed = False
            created_instances.append(self)

        async def get(self, url: str, **kwargs: Any) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text="<html><head><title>Pool Doc</title></head><body><main><p>"
                + ("Reusable connection test content word. " * 25)
                + "</p></main></body></html>",
            )

        async def aclose(self) -> None:
            self.is_closed = True
            closed_instances.append(self)

    monkeypatch.setattr(httpx, "AsyncClient", _PoolableAsyncClient)

    reader = WebPageReaderService(allow_private_urls_for_test=False)
    # Lazy initialization: no client created until first request
    assert reader._http_pool._client is None

    await reader.read_url("https://example.org/p1", bypass_cache=True)
    await reader.read_url("https://example.org/p2", bypass_cache=True)
    await reader.read_url("https://example.org/p3", bypass_cache=True)

    assert len(created_instances) == 1
    assert len(closed_instances) == 0

    await reader.close()
    assert len(closed_instances) == 1
    assert reader._http_pool._client is None

    # Mock client without aclose() still works via ephemeral context manager fallback
    ephemeral_enters = 0
    ephemeral_exits = 0

    class _EphemeralOnlyClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_EphemeralOnlyClient":
            nonlocal ephemeral_enters
            ephemeral_enters += 1
            return self

        async def __aexit__(self, *args: Any) -> bool:
            nonlocal ephemeral_exits
            ephemeral_exits += 1
            return False

        async def get(self, url: str, **kwargs: Any) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/html"}, text="<p>Hello</p>")

    monkeypatch.setattr(httpx, "AsyncClient", _EphemeralOnlyClient)
    pool = SharedHttpClientPool()
    async with pool.session() as c:
        await c.get("https://example.org/test")
    assert ephemeral_enters == 1 and ephemeral_exits == 1


@pytest.mark.asyncio
async def test_inflight_request_deduplication_and_cache_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrent identical reads/searches coalesce to 1 external request and respect TTL expiry."""
    fetch_calls = 0
    reader = WebPageReaderService(cache_ttl_seconds=0.06, allow_private_urls_for_test=False)

    async def _slow_fetch(url: str):
        nonlocal fetch_calls
        fetch_calls += 1
        await asyncio.sleep(0.05)
        html_doc = (
            "<html><head><title>Python Concurrency</title></head>"
            "<body><article><h1>Asyncio</h1><p>"
            + ("AsyncIO schedules coroutines efficiently across event loops. " * 20)
            + "</p></article></body></html>"
        )
        return url, 200, html_doc

    monkeypatch.setattr(reader, "_fetch_http_safely", _slow_fetch)

    results = await asyncio.gather(
        reader.read_url("https://docs.example.org/asyncio"),
        reader.read_url("https://docs.example.org/asyncio"),
        reader.read_url("https://docs.example.org/asyncio"),
        reader.read_url("https://docs.example.org/asyncio"),
    )
    assert fetch_calls == 1
    assert len(results) == 4 and all(r.title in ("Python Concurrency", "Asyncio") for r in results)
    assert len(reader._inflight) == 0

    # Immediate repeat hits cache without another fetch
    t_cache0 = time.monotonic()
    cached_res = await reader.read_url("https://docs.example.org/asyncio")
    assert (time.monotonic() - t_cache0) < 0.03
    assert fetch_calls == 1 and cached_res.title in ("Python Concurrency", "Asyncio")

    # Wait past TTL -> triggers fresh fetch
    await asyncio.sleep(0.08)
    await reader.read_url("https://docs.example.org/asyncio")
    assert fetch_calls == 2

    # Concurrent search deduplication
    search_calls = 0

    class _CountingProvider(BaseSearchProvider):
        name = "counting_test"

        async def search(self, query: str, limit: int) -> List[SearchResult]:
            nonlocal search_calls
            search_calls += 1
            await asyncio.sleep(0.05)
            return [
                SearchResult(
                    index=1,
                    title="Python Release Notes",
                    url="https://docs.python.org/3/whatsnew/3.12.html",
                    normalized_url="https://docs.python.org/3/whatsnew/3.12.html",
                    domain="docs.python.org",
                    site_name="Python Docs",
                    snippet="Latest features in Python 3.12 runtime.",
                    provider=self.name,
                )
            ]

    ws = WebSearchService(providers=[_CountingProvider(min_interval_seconds=0.0)])
    s_batch = await asyncio.gather(
        ws.search("Python 3.12 release notes"),
        ws.search("Python 3.12 release notes"),
        ws.search("Python 3.12 release notes"),
    )
    assert search_calls == 1
    assert all(len(s.results) == 1 for s in s_batch)
    assert len(ws._inflight) == 0
    await ws.close()
    await reader.close()


@pytest.mark.asyncio
async def test_bounded_parallel_research_speedup_and_cancellation() -> None:
    """Bounded parallel source reading beats sequential timing while supporting instant cancellation."""

    class _MockProvider(BaseSearchProvider):
        name = "mock_search"

        async def search(self, query: str, limit: int) -> List[SearchResult]:
            return [
                SearchResult(
                    index=i,
                    title=f"Source {i} Python Benchmarks",
                    url=f"https://example.org/article-{i}",
                    normalized_url=f"https://example.org/article-{i}",
                    domain=f"s{i}.example.org",
                    site_name=f"Site {i}",
                    snippet=f"Benchmark data point {i} for Python benchmarks.",
                    provider=self.name,
                )
                for i in range(1, 5)
            ]

    class _DelayedReader(WebPageReaderService):
        def __init__(self) -> None:
            super().__init__()
            self.read_delay = 0.12

        async def read_url(self, raw_url: str, **kwargs: Any) -> ExtractedWebPage:
            await asyncio.sleep(self.read_delay)
            return ExtractedWebPage(
                url=raw_url,
                canonical_url=raw_url,
                domain="example.org",
                site_name="Example",
                title=f"Page {raw_url.rsplit('/', 1)[-1]}",
                main_text=("Benchmark throughput measurements for Python asyncio runtime. " * 20),
                summary_chunks=["Benchmark throughput measurements for Python asyncio runtime."],
                word_count=120,
                status="complete",
            )

    ws_seq = WebSearchService(providers=[_MockProvider(min_interval_seconds=0.0)])
    rd_seq = _DelayedReader()
    svc_seq = ResearchWorkflowService(web_search=ws_seq, web_reader=rd_seq, max_concurrent_reads=1)
    t_seq0 = time.monotonic()
    res_seq = await svc_seq.execute_research(topic="Compare Python asyncio benchmarks", mode="detailed", max_sources_override=4)
    seq_ms = (time.monotonic() - t_seq0) * 1000.0

    ws_par = WebSearchService(providers=[_MockProvider(min_interval_seconds=0.0)])
    rd_par = _DelayedReader()
    svc_par = ResearchWorkflowService(web_search=ws_par, web_reader=rd_par, max_concurrent_reads=2)
    t_par0 = time.monotonic()
    res_par = await svc_par.execute_research(topic="Compare Python asyncio benchmarks", mode="detailed", max_sources_override=4)
    par_ms = (time.monotonic() - t_par0) * 1000.0

    print(f"\n[Phase 10.10 Benchmark] 4-source research read: sequential={seq_ms:.1f}ms -> bounded-parallel(2)={par_ms:.1f}ms")
    assert len(res_seq.evidence) == 4
    assert len(res_par.evidence) == 4
    assert [e.index for e in res_par.evidence] == [1, 2, 3, 4]
    assert par_ms < (seq_ms * 0.72)

    # Mid-execution cancellation stops promptly without hanging
    cancel_ev = asyncio.Event()
    cancel_ev.set()
    res_cancel = await svc_par.execute_research(
        topic="Compare Python asyncio benchmarks",
        mode="standard",
        cancel_event=cancel_ev,
    )
    assert res_cancel.cancelled is True and res_cancel.state == "Cancelled"
    await ws_seq.close()
    await ws_par.close()


def test_lightweight_routing_avoids_playwright_initialization() -> None:
    """Routing detectors classify intents cleanly without booting Chromium/Playwright."""
    mgr = BrowserManager()
    assert mgr._context is None

    assert detect_search_intent("Search for latest AI news") is not None
    assert extract_browser_request("Open GitHub in a new tab") is not None
    assert detect_webpage_intent("Summarize this article https://example.org/post") is not None
    assert detect_multi_tab_intent("What is this Chrome tab about?") is not None
    assert detect_research_intent("Research and compare Python web frameworks") is not None
    assert detect_download_intent("Summarize the latest PDF in Downloads") is not None
    assert detect_personal_youtube_intent("Play Python tutorial on YouTube") is not None

    # Confirm routing classification itself never spawns Playwright
    assert mgr._context is None


@pytest.mark.asyncio
async def test_repeated_request_memory_and_cache_bounds_stability(monkeypatch: pytest.MonkeyPatch) -> None:
    """100+ repeated requests keep caches bounded and leak no uncollected in-flight futures."""
    ws = WebSearchService(providers=[], max_cache_entries=16)

    class _FastProvider(BaseSearchProvider):
        name = "fast_mem_test"

        async def search(self, query: str, limit: int) -> List[SearchResult]:
            return [
                SearchResult(
                    index=1,
                    title=f"Result for {query}",
                    url=f"https://example.org/{query.replace(' ', '-')}",
                    normalized_url=f"https://example.org/{query.replace(' ', '-')}",
                    domain="example.org",
                    site_name="Example",
                    snippet="Compact test snippet.",
                    provider=self.name,
                )
            ]

    ws.providers = [_FastProvider(min_interval_seconds=0.0)]
    reader = WebPageReaderService(max_cache_entries=8)

    async def _fast_http(url: str):
        return url, 200, f"<html><title>{url}</title><body><p>" + ("Word " * 60) + "</p></body></html>"

    monkeypatch.setattr(reader, "_fetch_http_safely", _fast_http)

    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    for i in range(60):
        await ws.search(f"topic query {i}")
        await reader.read_url(f"https://example.org/page-{i}")
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    diff_kb = sum(s.size_diff for s in snap_after.compare_to(snap_before, "lineno") if s.size_diff > 0) / 1024.0
    print(f"[Phase 10.10 Memory] 60 search + 60 read iterations retained net positive diff: {diff_kb:.1f} KiB")

    assert len(ws._cache) <= 16
    assert len(reader._cache) <= 8
    assert len(ws._inflight) == 0
    assert len(reader._inflight) == 0
    assert diff_kb < 2048.0

    await ws.close()
    await reader.close()


@pytest.mark.asyncio
async def test_idle_browser_cleanup_and_engine_shutdown_cleanup(tmp_path: Path) -> None:
    """Idle managed Playwright browsers close past threshold, and engine shutdown frees all Phase 10 pools."""
    mgr = BrowserManager(profile_dir=str(tmp_path / "bp"), headless=True)
    closed_flags = {"context": False, "pw": False}

    class _FakePage:
        def is_closed(self) -> bool:
            return False

    class _FakeBrowser:
        def is_connected(self) -> bool:
            return True

    class _FakeContext:
        browser = _FakeBrowser()
        pages = [_FakePage()]

        async def close(self) -> None:
            closed_flags["context"] = True

    class _FakePlaywright:
        async def stop(self) -> None:
            closed_flags["pw"] = True

    mgr._context = _FakeContext()
    mgr._playwright = _FakePlaywright()
    mgr._last_activity_mono = time.monotonic()

    # Recent activity must stay open
    assert await mgr.cleanup_if_idle(idle_seconds=120) is False
    assert closed_flags["context"] is False

    # Past idle threshold -> closes cleanly without error
    mgr._last_activity_mono = time.monotonic() - 180.0
    assert await mgr.cleanup_if_idle(idle_seconds=120) is True
    assert closed_flags["context"] is True and closed_flags["pw"] is True
    assert mgr._context is None and mgr._playwright is None

    # Engine shutdown clears caches, closes HTTP pools, and leaves zero orphan state
    cfg = Settings(
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conv.db"),
        desktop_settings_path=str(tmp_path / "desktop_settings.json"),
        attachments_dir=str(tmp_path / "att"),
        browser_profile_dir=str(tmp_path / "engine_bp"),
    )
    eng = JarvisEngine(settings=cfg)
    eng.web_search._http_pool._client = object()  # simulate warm state without network
    await eng.shutdown()
    assert eng.web_search._http_pool._client is None
    assert eng.web_reader._http_pool._client is None
    assert eng.file_downloader._http_pool._client is None
    assert len(eng._research_context) == 0
    assert len(eng._document_context) == 0


@pytest.mark.asyncio
async def test_security_policy_and_standalone_app_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 10.9 SSRF/domain protections and standalone OS writable dirs resolve accurately."""
    policy = BrowserSecurityPolicy()
    for bad_url in (
        "http://127.0.0.1:8000/admin",
        "http://localhost:11434/api/tags",
        "http://169.254.169.254/latest/meta-data",
        "file:///etc/passwd",
        "https://user:secret@example.com/",
        "https://accounts.google.com/signin",
    ):
        with pytest.raises(BlockedActionError):
            policy.validate_public_url(bad_url)

    # Standalone OS dirs resolution (no hardcoded dev-CWD "data/..." leaks)
    app_data = tmp_path / "AppSupportData"
    monkeypatch.setenv("JARVIS_USE_OS_DIRS", "1")
    monkeypatch.setenv("JARVIS_DATA_DIR", str(app_data))

    mgr_default = BrowserManager()
    assert mgr_default.profile_dir == app_data / "browser_profile"

    diag_default = BrowserDiagnosticsStore()
    assert diag_default.path == app_data / "browser_diagnostics.json"

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Standalone compatibility check passed.", encoding="utf-8")
    info = DownloadFileInfo(
        name="notes.txt",
        path=str(txt_file),
        ext=".txt",
        kind="document",
        size_bytes=txt_file.stat().st_size,
        created_at="2026-12-26T00:00:00+00:00",
        modified_at="2026-12-26T00:00:00+00:00",
        modified_ts=txt_file.stat().st_mtime,
        timestamp_source="filesystem_mtime",
    )
    ext_doc = await extract_downloaded_document(info)
    assert "Standalone compatibility" in ext_doc.text
    assert (app_data / "vision_tmp").is_dir()
