"""Opt-in LLM provider adapters with bounded requests and safe error messages."""

import json
import math
import os
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlsplit

import requests


_MAX_RESPONSE_BYTES = 64 * 1024


class ProviderError(RuntimeError):
    """The provider could not return a usable response."""


class LLMProvider(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> str:
        """Return the model's response text."""


@dataclass(frozen=True)
class ChatProvider:
    kind: str
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout: float

    def generate(self, messages: list[dict[str, str]]) -> str:
        payload = {"model": self.model, "messages": messages, "stream": False}
        if self.kind == "ollama":
            endpoint = "/api/chat"
            payload.update(format="json", options={"num_predict": 350})
        else:
            endpoint = "/chat/completions"
            payload["max_completion_tokens"] = 350
        headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        raw = bytearray()
        try:
            with requests.Session() as session:
                # Only the explicit provider settings supply credentials or the destination.
                session.trust_env = False
                with session.post(
                    self.base_url + endpoint,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                    allow_redirects=False,
                    stream=True,
                ) as response:
                    if not 200 <= response.status_code < 300:
                        raise ProviderError(f"The LLM provider returned HTTP {response.status_code}.")
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise ProviderError("The LLM provider returned an unsupported content encoding.")
                    for chunk in response.iter_content(chunk_size=4096):
                        if len(raw) + len(chunk) > _MAX_RESPONSE_BYTES:
                            raise ProviderError("The LLM provider response exceeded the size limit.")
                        raw.extend(chunk)
        except requests.Timeout as error:
            raise ProviderError("The LLM provider timed out.") from error
        except requests.RequestException as error:
            raise ProviderError("The LLM provider could not be reached.") from error

        try:
            data = json.loads(raw)
            message = data["message"] if self.kind == "ollama" else data["choices"][0]["message"]
            content = message["content"]
        except (IndexError, KeyError, RecursionError, TypeError, ValueError) as error:
            raise ProviderError("The LLM provider returned an unreadable chat response.") from error
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("The LLM provider returned no usable message text.")
        return content


def provider_from_env() -> ChatProvider:
    """Read credentials and server settings only when provider mode is requested."""
    kind = os.environ.get("TICKET_LLM_PROVIDER", "").strip().lower()
    if kind not in {"openai", "ollama"}:
        raise ProviderError("Set TICKET_LLM_PROVIDER to openai or ollama.")
    default = "http://127.0.0.1:11434" if kind == "ollama" else "https://api.openai.com/v1"
    base_url = os.environ.get("TICKET_LLM_BASE_URL", default).strip().rstrip("/")
    try:
        parsed = urlsplit(base_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ProviderError("TICKET_LLM_BASE_URL is invalid.") from error
    local = hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not hostname or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment or port == 0
        or parsed.scheme not in {"http", "https"} or (parsed.scheme == "http" and not local)
    ):
        raise ProviderError("Use an HTTPS provider URL or a loopback HTTP URL without credentials or query parameters.")
    model = os.environ.get("TICKET_LLM_MODEL", "").strip()
    if not model:
        raise ProviderError("Set TICKET_LLM_MODEL to an available chat model.")
    key = os.environ.get("TICKET_LLM_API_KEY", "").strip()
    if kind == "openai" and not key and not local:
        raise ProviderError("Set TICKET_LLM_API_KEY for the OpenAI-compatible endpoint.")
    if any(character.isspace() for character in key):
        raise ProviderError("TICKET_LLM_API_KEY must be a single credential without whitespace.")
    try:
        timeout = float(os.environ.get("TICKET_LLM_TIMEOUT_SECONDS", "20"))
    except ValueError as error:
        raise ProviderError("TICKET_LLM_TIMEOUT_SECONDS must be a number from 1 to 120.") from error
    if not math.isfinite(timeout) or not 1 <= timeout <= 120:
        raise ProviderError("TICKET_LLM_TIMEOUT_SECONDS must be a number from 1 to 120.")
    return ChatProvider(kind, base_url, model, key, timeout)
