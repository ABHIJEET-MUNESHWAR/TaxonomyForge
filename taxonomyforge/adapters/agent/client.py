"""A minimal chat client for OpenAI-compatible endpoints.

One method, `complete()`. Not a framework, not an abstraction over five vendors -
just the smallest surface that the labeller and the judge need, expressed as a
`Protocol` so both can be tested against a scripted double with no network, no
API key and no non-determinism.

`temperature: 0.0` is not a tuning choice. Two runs over the same corpus must
produce the same labels, or the stable-id guarantee this whole service is built
around becomes untestable.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from ...domain.errors import UpstreamUnavailableError

DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_TOKENS = 300


@runtime_checkable
class ChatClient(Protocol):
    """The only thing the agentic layer is allowed to know about an LLM."""

    async def complete(self, system: str, user: str, *, max_tokens: int = DEFAULT_MAX_TOKENS) -> str: ...


class OpenAICompatibleClient:
    """Talks to any `/chat/completions` endpoint: OpenAI, vLLM, Ollama, LiteLLM."""

    __slots__ = ("_api_key", "_base_url", "_client", "_model", "_timeout")

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        client: Any = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._client = client

    async def _http(self) -> Any:
        if self._client is None:
            import httpx  # noqa: PLC0415

            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    async def complete(self, system: str, user: str, *, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
        client = await self._http()
        try:
            response = await client.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                json={
                    "model": self._model,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
            )
            response.raise_for_status()
            body = response.json()
            return str(body["choices"][0]["message"]["content"]).strip()
        except Exception as exc:
            raise UpstreamUnavailableError("llm request failed", details={"error": str(exc)}) from exc

    async def aclose(self) -> None:
        if self._client is not None:
            close = getattr(self._client, "aclose", None)
            if close is not None:
                await close()


class ScriptedChatClient:
    """A deterministic double: hands back canned responses, then fails on demand.

    `fail_after` exists so a test can prove the *whole* degradation path - the
    breaker opening, the fallback labeller taking over, the metric moving - not
    just the happy path.
    """

    __slots__ = ("_calls", "_fail_after", "_responses")

    def __init__(self, responses: Sequence[str], fail_after: int | None = None) -> None:
        if not responses:
            # A double with no script would silently answer "" and every
            # assertion downstream would be testing the fallback path by
            # accident. Fail at construction instead.
            raise ValueError("ScriptedChatClient needs at least one response")
        self._responses = list(responses)
        self._fail_after = fail_after
        self._calls: list[tuple[str, str]] = []

    @property
    def calls(self) -> list[tuple[str, str]]:
        """Every (system, user) prompt seen, so tests can assert on the prompt."""
        return list(self._calls)

    @property
    def call_count(self) -> int:
        return len(self._calls)

    async def complete(self, system: str, user: str, *, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
        del max_tokens
        index = len(self._calls)
        self._calls.append((system, user))
        if self._fail_after is not None and index >= self._fail_after:
            raise UpstreamUnavailableError("scripted failure")
        return self._responses[min(index, len(self._responses) - 1)]


__all__ = ["ChatClient", "OpenAICompatibleClient", "ScriptedChatClient"]
