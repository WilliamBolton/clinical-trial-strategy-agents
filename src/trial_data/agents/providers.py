"""Provider adapters for OpenAI and Google Gemini."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

from trial_data.agents.tool_agent import ProviderAdapter, Tool, ToolCall, ToolResult

logger = logging.getLogger(__name__)

# ── Token usage tracking ──

_usage_totals: dict[str, dict[str, int]] = {}


def _track_usage(model: str, input_tokens: int, output_tokens: int, reasoning_tokens: int) -> None:
    """Accumulate token usage per model."""
    if model not in _usage_totals:
        _usage_totals[model] = {
            "input_tokens": 0, "output_tokens": 0,
            "reasoning_tokens": 0, "calls": 0,
        }
    _usage_totals[model]["input_tokens"] += input_tokens
    _usage_totals[model]["output_tokens"] += output_tokens
    _usage_totals[model]["reasoning_tokens"] += reasoning_tokens
    _usage_totals[model]["calls"] += 1

    total_calls = sum(m["calls"] for m in _usage_totals.values())
    if total_calls % 5 == 0:  # Log every 5 calls
        logger.info("API usage so far: %s", get_usage_summary())


def get_usage_summary() -> dict[str, Any]:
    """Get accumulated usage summary with estimated cost."""
    # Approximate pricing (USD per 1M tokens) — OpenRouter/OpenAI gpt-5.4
    pricing = {
        "gpt-5.4": {"input": 2.0, "output": 8.0, "reasoning": 8.0},
        "gpt-4o": {"input": 2.5, "output": 10.0, "reasoning": 0},
    }
    default_price = {"input": 3.0, "output": 12.0, "reasoning": 10.0}

    summary: dict[str, Any] = {}
    total_cost = 0.0

    for model, usage in _usage_totals.items():
        prices = pricing.get(model, default_price)
        cost = (
            usage["input_tokens"] * prices["input"] / 1_000_000
            + usage["output_tokens"] * prices["output"] / 1_000_000
            + usage["reasoning_tokens"] * prices["reasoning"] / 1_000_000
        )
        total_cost += cost
        summary[model] = {
            **usage,
            "estimated_cost_usd": round(cost, 2),
        }

    summary["_total_estimated_cost_usd"] = round(total_cost, 2)
    return summary


def reset_usage() -> None:
    """Reset usage tracking (e.g., between drugs)."""
    _usage_totals.clear()


_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def create_direct_openai_client():
    """Create an OpenAI client that bypasses OpenRouter and uses direct OpenAI API.

    Uses OPENAI_DIRECT_API_KEY env var. Falls back to OPENAI_API_KEY if not set.
    Always uses https://api.openai.com/v1 as base URL.
    """
    import os

    import openai

    api_key = os.environ.get("OPENAI_DIRECT_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("No OpenAI API key found (OPENAI_DIRECT_API_KEY or OPENAI_API_KEY)")

    return openai.OpenAI(
        api_key=api_key,
        base_url="https://api.openai.com/v1",
    )


def _is_reasoning_model(model: str) -> bool:
    """Check if a model is a reasoning model (o-series or gpt-5+)."""
    return any(model.startswith(p) for p in _REASONING_PREFIXES)


class OpenAIAdapter(ProviderAdapter):
    """Adapter for OpenAI's function calling API."""

    def format_tools(self, tools: list[Tool]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.to_json_schema(),
                },
            }
            for t in tools
        ]

    def call(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str | None, list[ToolCall]]:
        try:
            import openai
        except ImportError:
            raise ImportError(
                "openai package required. Install with: uv sync --extra llm"
            )

        # Use direct OpenAI API for OpenAI models, OpenRouter for others
        _openai_prefixes = ("gpt-", "o1", "o3", "o4")
        if any(model.startswith(p) for p in _openai_prefixes):
            client = create_direct_openai_client()
        else:
            client = openai.OpenAI()
        is_reasoning = _is_reasoning_model(model)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        _is_direct_openai = any(model.startswith(p) for p in _openai_prefixes)
        if is_reasoning:
            # Direct OpenAI: reasoning is automatic, no extra params needed
            # OpenRouter: needs extra_body for reasoning effort
            if not _is_direct_openai:
                kwargs["extra_body"] = {"reasoning": {"effort": "high"}}
        else:
            kwargs["temperature"] = temperature
            kwargs["max_tokens"] = max_tokens
        # Force Together as upstream provider for qwen-2.5-7b to bypass the
        # AtlasCloud free-tier 429 throttle that hits the agent path hard.
        if not _is_direct_openai and model == "qwen/qwen-2.5-7b-instruct":
            extra = kwargs.get("extra_body") or {}
            extra["provider"] = {"order": ["Together", "Phala"], "allow_fallbacks": True}
            kwargs["extra_body"] = extra
        if tools:
            kwargs["tools"] = tools

        response = client.chat.completions.create(**kwargs)
        # Track token usage
        if response.usage:
            u = response.usage
            input_t = getattr(u, "prompt_tokens", 0) or 0
            output_t = getattr(u, "completion_tokens", 0) or 0
            reasoning_t = getattr(u, "completion_tokens_details", None)
            reasoning_tokens = 0
            if reasoning_t:
                reasoning_tokens = getattr(reasoning_t, "reasoning_tokens", 0) or 0
            _track_usage(model, input_t, output_t, reasoning_tokens)

        choice = response.choices[0]
        message = choice.message

        # Store the raw message for format_tool_results
        self._last_message = message

        text = message.content
        tool_calls = []
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(
                    ToolCall(id=tc.id, name=tc.function.name, arguments=args)
                )

        return text, tool_calls

    def format_tool_results(
        self, results: list[ToolResult], raw_response: Any | None = None,
    ) -> list[dict]:
        # OpenAI needs: assistant message with tool_calls, then individual tool messages
        msgs: list[dict] = []

        # Reconstruct assistant message with tool_calls
        if hasattr(self, "_last_message") and self._last_message.tool_calls:
            msgs.append(self._last_message.model_dump())

        # Add tool result messages
        for r in results:
            msgs.append({
                "role": "tool",
                "tool_call_id": r.tool_call_id,
                "content": r.content,
            })
        return msgs

    def stream(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str | ToolCall]:
        """Stream OpenAI response, yielding text chunks then ToolCalls."""
        try:
            import openai
        except ImportError:
            raise ImportError(
                "openai package required. Install with: uv sync --extra llm"
            )

        client = openai.OpenAI()
        is_reasoning = _is_reasoning_model(model)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if is_reasoning:
            kwargs["reasoning"] = {"effort": "high"}
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["temperature"] = temperature
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = tools

        try:
            stream_resp = client.chat.completions.create(**kwargs)
        except TypeError:
            if is_reasoning:
                kwargs.pop("reasoning", None)
                stream_resp = client.chat.completions.create(**kwargs)
            else:
                raise

        # Accumulate tool call deltas by index
        tc_buffers: dict[int, dict[str, Any]] = {}
        full_content = ""

        for chunk in stream_resp:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # Stream text chunks immediately
            if delta.content:
                full_content += delta.content
                yield delta.content

            # Accumulate tool call argument deltas
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tc_buffers:
                        tc_buffers[idx] = {
                            "id": tc_delta.id or "",
                            "name": (
                                tc_delta.function.name
                                if tc_delta.function and tc_delta.function.name
                                else ""
                            ),
                            "arguments": "",
                        }
                    buf = tc_buffers[idx]
                    if tc_delta.id:
                        buf["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            buf["name"] = tc_delta.function.name
                        if tc_delta.function.arguments:
                            buf["arguments"] += tc_delta.function.arguments

        # Build synthetic assistant message for format_tool_results()
        if tc_buffers:
            synthetic_tool_calls = []
            for idx in sorted(tc_buffers):
                buf = tc_buffers[idx]
                synthetic_tool_calls.append({
                    "id": buf["id"],
                    "type": "function",
                    "function": {
                        "name": buf["name"],
                        "arguments": buf["arguments"],
                    },
                })

            # Store as a simple namespace-like object for format_tool_results
            class _SyntheticMessage:
                def __init__(self, content: str | None, tool_calls: list[dict]):
                    self.content = content
                    self.tool_calls = tool_calls

                def model_dump(self) -> dict:
                    return {
                        "role": "assistant",
                        "content": self.content,
                        "tool_calls": self.tool_calls,
                    }

            self._last_message = _SyntheticMessage(
                content=full_content or None,
                tool_calls=synthetic_tool_calls,
            )

            # Yield complete ToolCall objects
            for idx in sorted(tc_buffers):
                buf = tc_buffers[idx]
                try:
                    args = json.loads(buf["arguments"])
                except json.JSONDecodeError:
                    args = {}
                yield ToolCall(id=buf["id"], name=buf["name"], arguments=args)
        elif full_content:
            # Text-only response — store for format_tool_results consistency
            class _TextMessage:
                def __init__(self, content: str):
                    self.content = content
                    self.tool_calls = None

                def model_dump(self) -> dict:
                    return {"role": "assistant", "content": self.content}

            self._last_message = _TextMessage(content=full_content)


class DirectOpenAIAdapter(OpenAIAdapter):
    """OpenAI adapter that always uses direct OpenAI API (bypasses OpenRouter).

    Use for Phases 2-4 of agentic pipeline where reasoning=high is critical
    and parallel calls need to be reliable.
    """

    def call(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str | None, list[ToolCall]]:
        client = create_direct_openai_client()
        is_reasoning = _is_reasoning_model(model)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if is_reasoning:
            # Direct OpenAI doesn't support reasoning_effort + tools together
            # Use reasoning_effort only when no tools are present
            if not tools:
                kwargs["reasoning_effort"] = "high"
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["temperature"] = temperature
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = tools

        response = client.chat.completions.create(**kwargs)

        if response.usage:
            u = response.usage
            input_t = getattr(u, "prompt_tokens", 0) or 0
            output_t = getattr(u, "completion_tokens", 0) or 0
            rt = getattr(
                getattr(u, "completion_tokens_details", None),
                "reasoning_tokens", 0,
            ) or 0
            _track_usage(model, input_t, output_t, rt)

        choice = response.choices[0]
        message = choice.message
        self._last_message = message

        text = message.content
        tool_calls = []
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                ))

        return text, tool_calls


class GeminiAdapter(ProviderAdapter):
    """Adapter for Google Gemini's function calling API."""

    def format_tools(self, tools: list[Tool]) -> list[dict]:
        # Gemini uses its own types, but we build the dict representation
        # that google.genai expects
        declarations = []
        for t in tools:
            params = t.to_json_schema()
            declarations.append({
                "name": t.name,
                "description": t.description,
                "parameters": params,
            })
        return declarations

    def call(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str | None, list[ToolCall]]:
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise ImportError(
                "google-genai package required. Install with: uv sync --extra llm"
            )

        client = genai.Client()

        # Convert our messages to Gemini format
        gemini_contents = []
        system_instruction = None
        for msg in messages:
            role = msg["role"]
            if role == "system":
                system_instruction = msg["content"]
                continue
            elif role == "user":
                gemini_contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg["content"])]
                        if isinstance(msg["content"], str)
                        else msg["content"],
                    )
                )
            elif role == "model":
                gemini_contents.append(
                    types.Content(role="model", parts=msg.get("parts", []))
                )
            elif role == "tool_result":
                # Tool results from previous iteration
                gemini_contents.append(msg["_content"])

        # Build tool declarations
        gemini_tools = []
        if tools:
            func_declarations = [
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t["description"],
                    parameters=t["parameters"],
                )
                for t in tools
            ]
            gemini_tools = [types.Tool(function_declarations=func_declarations)]

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            tools=gemini_tools or None,
            system_instruction=system_instruction,
        )

        response = client.models.generate_content(
            model=model,
            contents=gemini_contents,
            config=config,
        )

        self._last_response = response

        # Parse response
        text = None
        tool_calls = []

        for part in response.candidates[0].content.parts:
            if part.text:
                text = (text or "") + part.text
            if part.function_call:
                fc = part.function_call
                tool_calls.append(
                    ToolCall(
                        id=fc.name,  # Gemini uses function name as ID
                        name=fc.name,
                        arguments=dict(fc.args) if fc.args else {},
                    )
                )

        return text, tool_calls

    def format_tool_results(
        self, results: list[ToolResult], raw_response: Any | None = None,
    ) -> list[dict]:
        try:
            from google.genai import types
        except ImportError:
            raise ImportError("google-genai package required.")

        # Append the model's response (with function calls) first
        msgs: list[dict] = []
        if hasattr(self, "_last_response"):
            msgs.append({
                "role": "model",
                "parts": self._last_response.candidates[0].content.parts,
            })

        # Build function response parts
        fn_response_parts = []
        for r in results:
            try:
                output = json.loads(r.content)
            except json.JSONDecodeError:
                output = {"result": r.content}
            fn_response_parts.append(
                types.Part.from_function_response(
                    name=r.tool_call_id,  # Gemini uses function name
                    response=output,
                )
            )

        msgs.append({
            "role": "tool_result",
            "_content": types.Content(
                role="user",
                parts=fn_response_parts,
            ),
        })
        return msgs


def create_adapter(provider: str) -> ProviderAdapter:
    """Factory for provider adapters."""
    if provider == "openai":
        return OpenAIAdapter()
    if provider == "gemini":
        return GeminiAdapter()
    raise ValueError(
        f"Unknown provider: {provider}. Supported: 'openai', 'gemini'"
    )


# Default model per provider
DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-5.4",
    "gemini": "gemini-3.1-pro-preview",
}


def default_model(provider: str) -> str:
    """Return default model for a provider."""
    return DEFAULT_MODELS.get(provider, "gpt-4o")
