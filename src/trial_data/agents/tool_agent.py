"""Provider-agnostic tool-use agent framework.

No external framework dependencies (no LangChain, no CrewAI).
Just stdlib + provider SDKs via lazy imports in adapters.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ToolParam:
    """A single parameter in a tool's JSON schema."""

    name: str
    type: str  # "string", "integer", "boolean", "array", "object"
    description: str
    required: bool = True
    enum: list[str] | None = None


@dataclass
class Tool:
    """A tool that the LLM can call."""

    name: str
    description: str
    parameters: list[ToolParam]
    handler: Callable[..., Any]

    def to_json_schema(self) -> dict:
        """Convert parameters to a JSON Schema object."""
        properties = {}
        required = []
        for p in self.parameters:
            prop: dict[str, Any] = {"type": p.type, "description": p.description}
            if p.enum is not None:
                prop["enum"] = p.enum
            properties[p.name] = prop
            if p.required:
                required.append(p.name)
        schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            schema["required"] = required
        return schema


@dataclass
class ToolCall:
    """A tool call parsed from the LLM response."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    """Result of executing a tool call."""

    tool_call_id: str
    content: str  # JSON-serialized result
    is_error: bool = False


class ProviderAdapter(ABC):
    """Abstract adapter translating between generic format and provider-specific APIs."""

    @abstractmethod
    def format_tools(self, tools: list[Tool]) -> list[dict]:
        """Convert tools to provider-specific tool schema format."""

    @abstractmethod
    def call(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str | None, list[ToolCall]]:
        """Call the LLM. Returns (text_response, tool_calls).

        If the LLM returns text only, tool_calls is empty.
        If the LLM returns tool calls, text may be None.
        """

    @abstractmethod
    def format_tool_results(
        self, results: list[ToolResult], raw_response: Any | None = None,
    ) -> list[dict]:
        """Format tool results as messages to append to the conversation."""

    def stream(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str | ToolCall]:
        """Stream LLM response. Yields text chunks and ToolCall objects.

        Text chunks are yielded as they arrive. ToolCall objects are yielded
        after the stream completes (accumulated from streamed tool_call deltas).

        Default implementation falls back to non-streaming call().
        """
        text, tool_calls = self.call(messages, tools, model, temperature, max_tokens)
        if text:
            yield text
        yield from tool_calls


@dataclass
class ToolAgent:
    """Provider-agnostic tool-use agent with automatic tool dispatch loop."""

    adapter: ProviderAdapter
    tools: list[Tool]
    system_prompt: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 4096
    max_iterations: int = 10
    transcript: list[dict] = field(default_factory=list)

    def run(self, user_message: str) -> str:
        """Run the agent loop until text response or max iterations.

        Returns the final text response from the LLM.
        """
        tool_map = {t.name: t for t in self.tools}
        formatted_tools = self.adapter.format_tools(self.tools)

        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message},
        ]
        self.transcript = list(messages)

        for iteration in range(self.max_iterations):
            print(
                f"  [Agent round {iteration + 1}/{self.max_iterations}]",
                flush=True,
            )

            text, tool_calls = self.adapter.call(
                messages=messages,
                tools=formatted_tools,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            # If no tool calls, we have the final response
            if not tool_calls:
                final_text = text or ""
                self.transcript.append({"role": "assistant", "content": final_text})
                print("  [Agent finished]", flush=True)
                return final_text

            # Log tool calls
            tool_names = [tc.name for tc in tool_calls]
            print(
                f"    Tools: {', '.join(tool_names)} "
                f"({len(tool_calls)} call{'s' if len(tool_calls) > 1 else ''})",
                flush=True,
            )

            # Execute tool calls (parallel when multiple)
            def _exec_tool(tc: ToolCall) -> ToolResult:
                tool = tool_map.get(tc.name)
                if tool is None:
                    return ToolResult(
                        tool_call_id=tc.id,
                        content=json.dumps({"error": f"Unknown tool: {tc.name}"}),
                        is_error=True,
                    )
                try:
                    output = tool.handler(**tc.arguments)
                    if isinstance(output, str):
                        content = output
                    else:
                        content = json.dumps(output, default=str)
                    return ToolResult(tool_call_id=tc.id, content=content)
                except Exception as e:
                    logger.warning("Tool %s error: %s", tc.name, e)
                    return ToolResult(
                        tool_call_id=tc.id,
                        content=json.dumps({"error": str(e)}),
                        is_error=True,
                    )

            if len(tool_calls) > 1:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(len(tool_calls), 10)) as pool:
                    results = list(pool.map(_exec_tool, tool_calls))
            else:
                results = [_exec_tool(tool_calls[0])]

            # Append assistant message with tool calls + tool results to messages
            # The adapter handles provider-specific formatting
            result_messages = self.adapter.format_tool_results(results, raw_response=None)
            messages.extend(result_messages)
            self.transcript.extend(result_messages)

        # Max iterations reached
        logger.warning("Agent reached max iterations (%d)", self.max_iterations)
        return text or "Max iterations reached without a final response."
