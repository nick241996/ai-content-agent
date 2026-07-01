"""
LLM cascade — provider-agnostic router that maps named tasks to a
provider/tier pair per config.yaml.

Design:
  - Two thin clients (DeepSeek, Anthropic) with an identical `chat` shape.
  - A Cascade that owns routing, lazy client construction, cost estimation,
    and per-call sqlite audit logging via agent.db.log_llm_call.
  - Costs are estimated from a static PRICING table. Unknown models fall
    back to a conservative default so we never crash on a new model id.
"""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel

from .config import Settings, get_settings
from .db import get_conn, log_llm_call


# Pricing in USD per 1M tokens: (input, output).
# Update when providers change pricing.
PRICING: dict[str, tuple[float, float]] = {
    "deepseek-chat": (0.14, 0.28),
    "deepseek-reasoner": (0.55, 2.19),
    "claude-haiku-4-5-20251001": (0.80, 4.00),
    "claude-sonnet-4-6": (3.00, 15.00),
}
_UNKNOWN_MODEL_PRICE: tuple[float, float] = (0.5, 2.0)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = PRICING.get(model, _UNKNOWN_MODEL_PRICE)
    return (input_tokens * inp + output_tokens * out) / 1_000_000.0


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    est_cost_usd: float


class LLMError(RuntimeError):
    """Raised for provider/config errors surfaced to the caller."""


# ─── Providers ────────────────────────────────────────────────────────────────


class DeepSeekClient:
    """DeepSeek chat completions via the OpenAI-compatible endpoint."""

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com") -> None:
        if not api_key:
            raise LLMError("DEEPSEEK_API_KEY is not set")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._http = httpx.Client(timeout=60.0)

    def chat(
        self,
        *,
        messages: list[dict],
        model: str,
        max_tokens: int = 2048,
        temperature: float = 0.4,
        json_mode: bool = False,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        r = self._http.post(
            f"{self._base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if r.status_code >= 400:
            raise LLMError(
                f"DeepSeek {r.status_code}: {r.text[:500]}"
            )
        data = r.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage", {}) or {}
            input_tokens = int(usage.get("prompt_tokens", 0))
            output_tokens = int(usage.get("completion_tokens", 0))
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"DeepSeek malformed response: {e}") from e

        return LLMResponse(
            text=text,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            est_cost_usd=estimate_cost_usd(model, input_tokens, output_tokens),
        )


class AnthropicClient:
    """Anthropic Messages API via the official SDK."""

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        # Import lazily so users routing only to DeepSeek don't need the pkg installed.
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key)

    def chat(
        self,
        *,
        messages: list[dict],
        model: str,
        max_tokens: int = 2048,
        temperature: float = 0.4,
        json_mode: bool = False,
    ) -> LLMResponse:
        # Anthropic doesn't take a `system` message inside `messages`; hoist it.
        system_prompt: str | None = None
        anthropic_messages: list[dict] = []
        for m in messages:
            if m.get("role") == "system":
                system_prompt = (
                    (system_prompt + "\n\n" + m["content"])
                    if system_prompt
                    else m["content"]
                )
            else:
                anthropic_messages.append(m)

        # json_mode is a soft hint on Anthropic; we nudge via a system suffix.
        if json_mode:
            hint = "Respond with a single valid JSON object and no prose."
            system_prompt = (
                (system_prompt + "\n\n" + hint) if system_prompt else hint
            )

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": anthropic_messages,
        }
        if system_prompt is not None:
            kwargs["system"] = system_prompt

        resp = self._client.messages.create(**kwargs)

        # Concatenate any text blocks in the response.
        text_parts: list[str] = []
        for block in resp.content:
            btext = getattr(block, "text", None)
            if btext:
                text_parts.append(btext)
        text = "".join(text_parts)

        input_tokens = int(getattr(resp.usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(resp.usage, "output_tokens", 0) or 0)

        return LLMResponse(
            text=text,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            est_cost_usd=estimate_cost_usd(model, input_tokens, output_tokens),
        )


# ─── Cascade ──────────────────────────────────────────────────────────────────


_TIER_ATTR = {"cheap": "cheap_model", "reasoning": "reasoning_model"}


class Cascade:
    """
    Route named tasks (e.g. "ideation") to a provider + tier via settings.llm.

    routing table format: {task_name: "provider/tier"}, e.g. "deepseek/reasoning".
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        cfg = self.settings.llm

        if not cfg.routing:
            raise LLMError("llm.routing is empty — nothing to route")
        if not cfg.providers:
            raise LLMError("llm.providers is empty — no providers configured")

        # Validate routing entries and figure out which providers we actually need.
        needed_providers: set[str] = set()
        for task, route in cfg.routing.items():
            provider, _tier = self._parse_route(task, route)
            if provider not in cfg.providers:
                raise LLMError(
                    f"llm.routing[{task}] references unknown provider "
                    f"'{provider}' — not present in llm.providers"
                )
            needed_providers.add(provider)

        # Fail early if any needed provider is missing its API key.
        for provider in needed_providers:
            key_attr = f"{provider}_api_key"
            if not getattr(self.settings, key_attr, None):
                raise LLMError(
                    f"Provider '{provider}' is used by llm.routing but "
                    f"{key_attr.upper()} is not set in the environment"
                )

        self._needed_providers = needed_providers
        self._clients: dict[str, DeepSeekClient | AnthropicClient] = {}

    @staticmethod
    def _parse_route(task: str, route: str) -> tuple[str, str]:
        if "/" not in route:
            raise LLMError(
                f"llm.routing[{task}] = '{route}' is malformed — expected "
                f"'provider/tier' (e.g. 'deepseek/cheap')"
            )
        provider, tier = route.split("/", 1)
        if tier not in _TIER_ATTR:
            raise LLMError(
                f"llm.routing[{task}] tier '{tier}' unknown — use "
                f"one of: {sorted(_TIER_ATTR)}"
            )
        return provider, tier

    def _get_client(self, provider: str) -> DeepSeekClient | AnthropicClient:
        if provider in self._clients:
            return self._clients[provider]
        pcfg = self.settings.llm.providers[provider]
        if provider == "deepseek":
            client: DeepSeekClient | AnthropicClient = DeepSeekClient(
                api_key=self.settings.deepseek_api_key or "",
                base_url=pcfg.base_url or "https://api.deepseek.com",
            )
        elif provider == "anthropic":
            client = AnthropicClient(api_key=self.settings.anthropic_api_key or "")
        else:
            raise LLMError(f"Unsupported provider '{provider}'")
        self._clients[provider] = client
        return client

    def resolve(self, task: str) -> tuple[str, str]:
        """Return (provider, model) for a task without calling it."""
        cfg = self.settings.llm
        if task not in cfg.routing:
            raise LLMError(
                f"Task '{task}' not in llm.routing — add it to config.yaml"
            )
        provider, tier = self._parse_route(task, cfg.routing[task])
        pcfg = cfg.providers[provider]
        model = getattr(pcfg, _TIER_ATTR[tier])
        return provider, model

    def run(
        self,
        task: str,
        prompt: str | list[dict],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.4,
        json_mode: bool = False,
    ) -> LLMResponse:
        provider, model = self.resolve(task)
        client = self._get_client(provider)

        if isinstance(prompt, str):
            messages: list[dict] = [{"role": "user", "content": prompt}]
        else:
            messages = prompt

        response = client.chat(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=json_mode,
        )

        # Audit trail. Best-effort — a logging failure shouldn't kill the call.
        try:
            with get_conn(self.settings.db_path) as conn:
                log_llm_call(
                    conn,
                    model=response.model,
                    task=task,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    est_cost_usd=response.est_cost_usd,
                )
        except Exception:
            # Deliberately swallowed; the response is still valid to the caller.
            pass

        return response


__all__ = [
    "LLMResponse",
    "LLMError",
    "DeepSeekClient",
    "AnthropicClient",
    "Cascade",
    "PRICING",
    "estimate_cost_usd",
]
