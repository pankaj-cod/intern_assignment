"""Minimal client for any OpenAI-compatible chat-completions endpoint (Groq by default).

Written with httpx instead of an SDK so every request field is visible and explainable.
"""

import logging
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

TEMPERATURE = 0.1  # low: we want faithful summaries of the context, not creativity
MAX_OUTPUT_TOKENS = 1024
HTTP_TOO_MANY_REQUESTS = 429


class LLMError(RuntimeError):
    """The LLM provider could not produce an answer (network, auth, rate limit, bad reply)."""


class LLMClient(Protocol):
    """Anything that turns a system + user prompt into a text completion."""

    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class OpenAICompatibleClient:
    """Calls POST {base_url}/chat/completions."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout_seconds: float) -> None:
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._model = model
        self._timeout = timeout_seconds

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send one chat request and return the assistant's text."""
        payload = {
            "model": self._model,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            response = httpx.post(
                self._url, json=payload, headers=self._headers, timeout=self._timeout
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            logger.error("LLM returned %s: %s", status, exc.response.text[:500])
            if status == HTTP_TOO_MANY_REQUESTS:  # free tiers hit this quickly
                raise LLMError("LLM rate limit reached, try again in a minute") from exc
            raise LLMError(f"LLM provider returned HTTP {status}") from exc
        except httpx.HTTPError as exc:
            logger.error("LLM request failed: %s", exc)
            raise LLMError("could not reach the LLM provider") from exc

        try:
            return response.json()["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError) as exc:
            logger.error("unexpected LLM response shape: %s", response.text[:500])
            raise LLMError("LLM provider returned an unexpected response") from exc
