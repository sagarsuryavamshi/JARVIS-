"""Async client for communicating with the local Ollama REST API."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

logger = logging.getLogger("jarvis.ollama")


class OllamaError(Exception):
    """Base exception for Ollama client failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when the configured model is not installed in Ollama."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an unexpected or error response."""


@dataclass
class OllamaStatus:
    """Health and model availability status for the local Ollama instance."""

    reachable: bool
    base_url: str
    configured_model: str
    model_available: bool = False
    available_models: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class OllamaToolCall:
    """Single function call requested by Ollama."""

    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OllamaChatResult:
    """Result of a non-streaming chat completion."""

    content: str
    model: str
    tool_calls: List[OllamaToolCall] = field(default_factory=list)
    total_duration_ms: Optional[float] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None


@dataclass
class OllamaStreamChunk:
    """Single chunk emitted during a streaming chat completion."""

    content: str
    done: bool = False
    tool_calls: List[OllamaToolCall] = field(default_factory=list)
    model: Optional[str] = None
    total_duration_ms: Optional[float] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None


class OllamaClient:
    """Asynchronous HTTP client for local Ollama inference.

    Uses `trust_env=False` so local requests to 127.0.0.1/localhost bypass any
    system HTTP_PROXY/HTTPS_PROXY environment variables.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3:8b",
        timeout_seconds: float = 120.0,
        keep_alive: str = "10m",
        default_think: bool = False,
        response_timings: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive
        self.default_think = default_think
        self.response_timings = response_timings
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(
                connect=5.0,
                read=self.timeout_seconds,
                write=15.0,
                pool=5.0,
            )
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=timeout,
                trust_env=False,
            )
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def check_health(self) -> OllamaStatus:
        """Verify Ollama is reachable and check whether the configured model is installed."""
        try:
            client = await self._get_client()
            response = await client.get("/api/tags")
            response.raise_for_status()
            payload = response.json()
        except httpx.ConnectError as exc:
            msg = f"Cannot connect to Ollama at {self.base_url}. Is `ollama serve` running?"
            logger.warning(msg)
            return OllamaStatus(
                reachable=False,
                base_url=self.base_url,
                configured_model=self.model,
                error=f"{msg} ({exc})",
            )
        except httpx.HTTPError as exc:
            msg = f"HTTP error while checking Ollama health: {exc}"
            logger.warning(msg)
            return OllamaStatus(
                reachable=False,
                base_url=self.base_url,
                configured_model=self.model,
                error=msg,
            )

        models_raw = payload.get("models", [])
        available = [m.get("name", "") for m in models_raw if m.get("name")]
        model_available = self._is_model_installed(self.model, available)

        if not model_available:
            logger.warning(
                "Configured model '%s' not found in Ollama. Available: %s",
                self.model,
                available,
            )

        return OllamaStatus(
            reachable=True,
            base_url=self.base_url,
            configured_model=self.model,
            model_available=model_available,
            available_models=available,
        )

    @staticmethod
    def _is_model_installed(target: str, available: List[str]) -> bool:
        if target in available:
            return True
        if ":" not in target and f"{target}:latest" in available:
            return True
        return False

    async def list_running_models(self, *, timeout_seconds: float = 0.8) -> List[Dict[str, Any]]:
        """Inspect currently resident Ollama models via `/api/ps` without starting or loading models."""
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=timeout_seconds) as client:
                response = await client.get("/api/ps")
                response.raise_for_status()
                payload = response.json()
        except Exception:
            return []

        running: List[Dict[str, Any]] = []
        for item in payload.get("models", []) or []:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            size_b = int(item.get("size", 0) or 0)
            vram_b = int(item.get("size_vram", 0) or 0)
            running.append(
                {
                    "name": str(item["name"]),
                    "size_gb": round(size_b / (1024 ** 3), 2) if size_b > 0 else 0.0,
                    "size_vram_gb": round(vram_b / (1024 ** 3), 2) if vram_b > 0 else 0.0,
                }
            )
        return running

    def _log_timings(self, data: Dict[str, Any], think: bool) -> None:
        if not self.response_timings:
            return
        # Ollama reports durations in nanoseconds. Never log prompts or generated text.
        def ms(key: str) -> Optional[float]:
            value = data.get(key)
            return round(value / 1_000_000, 1) if isinstance(value, (int, float)) else None

        logger.info("ollama think=%s load_ms=%s prompt_ms=%s generate_ms=%s total_ms=%s",
                    think, ms("load_duration"), ms("prompt_eval_duration"),
                    ms("eval_duration"), ms("total_duration"))

    def _build_chat_payload(
        self,
        messages: List[Dict[str, Any]],
        stream: bool,
        options: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        keep_alive: Optional[Any] = None,
        response_format: Optional[Any] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": self.keep_alive if keep_alive is None else keep_alive,
            "think": self.default_think if think is None else think,
        }
        if options:
            payload["options"] = options
        if tools:
            payload["tools"] = tools
        if response_format is not None:
            payload["format"] = response_format
        return payload

    @staticmethod
    def _parse_tool_calls(message_obj: Dict[str, Any]) -> List[OllamaToolCall]:
        raw_calls = message_obj.get("tool_calls") or []
        parsed: List[OllamaToolCall] = []
        for call in raw_calls:
            fn = call.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            parsed.append(OllamaToolCall(name=str(name), arguments=dict(args)))
        return parsed

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        options: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        keep_alive: Optional[Any] = None,
        response_format: Optional[Any] = None,
    ) -> OllamaChatResult:
        """Send a non-streaming chat request to Ollama."""
        client = await self._get_client()
        target_model = model or self.model
        payload = self._build_chat_payload(
            messages=messages,
            stream=False,
            options=options,
            think=think,
            tools=tools,
            model=target_model,
            keep_alive=keep_alive,
            response_format=response_format,
        )

        try:
            response = await client.post("/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Failed to connect to local Ollama at {self.base_url}. Ensure Ollama is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaResponseError(
                f"Ollama timed out after {self.timeout_seconds}s generating a response."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaResponseError(f"Ollama HTTP error: {exc}") from exc

        if response.status_code == 404:
            raise OllamaModelNotFoundError(
                f"Model '{target_model}' was not found in Ollama. Run `ollama pull {target_model}`."
            )

        if response.status_code >= 400:
            raise OllamaResponseError(
                f"Ollama returned status {response.status_code}: {response.text}"
            )

        data = response.json()
        if "error" in data:
            raise OllamaResponseError(f"Ollama error: {data['error']}")

        msg_obj = data.get("message") or {}
        content = msg_obj.get("content", "")
        tool_calls = self._parse_tool_calls(msg_obj)
        total_ns = data.get("total_duration")
        self._log_timings(data, payload["think"])
        return OllamaChatResult(
            content=content,
            model=data.get("model", target_model),
            tool_calls=tool_calls,
            total_duration_ms=(total_ns / 1_000_000.0) if total_ns else None,
            prompt_eval_count=data.get("prompt_eval_count"),
            eval_count=data.get("eval_count"),
        )

    async def unload_model(self, model_name: Optional[str] = None) -> bool:
        """Request Ollama to unload a model from unified memory (keep_alive=0)."""
        client = await self._get_client()
        target = model_name or self.model
        try:
            resp = await client.post(
                "/api/generate",
                json={"model": target, "prompt": "", "keep_alive": 0, "stream": False},
            )
            return resp.status_code == 200
        except Exception:
            return False

    async def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        options: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[OllamaStreamChunk]:
        """Stream chat completion chunks from Ollama's `/api/chat` NDJSON stream."""
        client = await self._get_client()
        payload = self._build_chat_payload(
            messages=messages,
            stream=True,
            options=options,
            think=think,
            tools=tools,
        )

        try:
            async with client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code == 404:
                    await response.aread()
                    raise OllamaModelNotFoundError(
                        f"Model '{self.model}' was not found in Ollama. "
                        f"Run `ollama pull {self.model}`."
                    )

                if response.status_code >= 400:
                    body = await response.aread()
                    raise OllamaResponseError(
                        f"Ollama returned status {response.status_code}: "
                        f"{body.decode('utf-8', errors='replace')}"
                    )

                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as exc:
                        logger.warning("Skipping malformed Ollama stream line: %s", exc)
                        continue

                    if "error" in data:
                        raise OllamaResponseError(f"Ollama stream error: {data['error']}")

                    msg_obj = data.get("message") or {}
                    content = msg_obj.get("content", "")
                    tool_calls = self._parse_tool_calls(msg_obj)
                    done = bool(data.get("done", False))
                    total_ns = data.get("total_duration")

                    if done:
                        self._log_timings(data, payload["think"])
                    if content or tool_calls or done:
                        yield OllamaStreamChunk(
                            content=content,
                            done=done,
                            tool_calls=tool_calls,
                            model=data.get("model", self.model),
                            total_duration_ms=(
                                (total_ns / 1_000_000.0) if total_ns else None
                            ),
                            prompt_eval_count=data.get("prompt_eval_count"),
                            eval_count=data.get("eval_count"),
                        )
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Failed to connect to local Ollama at {self.base_url}. Ensure Ollama is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaResponseError(
                f"Ollama stream timed out after {self.timeout_seconds}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaResponseError(f"Ollama streaming HTTP error: {exc}") from exc

    async def embed(self, text: str, model: Optional[str] = None) -> List[float]:
        """Generate a local vector embedding via Ollama `/api/embed`."""
        client = await self._get_client()
        embed_model = model or "nomic-embed-text"
        try:
            response = await client.post(
                "/api/embed",
                json={"model": embed_model, "input": text, "keep_alive": self.keep_alive},
            )
            if response.status_code == 404:
                # Fallback for older Ollama versions using /api/embeddings
                response = await client.post(
                    "/api/embeddings",
                    json={"model": embed_model, "prompt": text},
                )
            response.raise_for_status()
            data = response.json()
            if "embeddings" in data and data["embeddings"]:
                return [float(x) for x in data["embeddings"][0]]
            if "embedding" in data and data["embedding"]:
                return [float(x) for x in data["embedding"]]
            raise OllamaResponseError("Ollama returned empty embedding vector.")
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Cannot connect to local Ollama at {self.base_url}."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaResponseError(f"Ollama embed error: {exc}") from exc
