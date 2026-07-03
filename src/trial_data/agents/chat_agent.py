"""Interactive chat agent with streaming output and tool dispatch.

Manages a persistent multi-turn conversation. Text streams token-by-token
to a Rich console while tool calls are dispatched automatically.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from rich.console import Console

from trial_data.agents.tool_agent import ProviderAdapter, Tool, ToolCall, ToolResult

logger = logging.getLogger(__name__)


CHAT_SYSTEM_PROMPT = """\
You are a clinical drug development analyst with deep expertise in trial \
strategy and regulatory pathways. You are helping a user explore the {drug_name} \
({slug}) development program.

You have access to:
- {n_trials} clinical trials from ClinicalTrials.gov
- {n_evidence} evidence documents (publications, SEC filings, FDA docs, etc.)
- Lineage graph showing strategic relationships between trials

Available tools:
- get_trial: Look up a specific trial by NCT ID
- get_trial_arms: Get arm/intervention details for a trial
- search_trials: Search trials by keyword (title, condition, drug, acronym)
- get_evidence: Browse evidence items, filter by type or NCT ID
- read_document: Read the full text of a specific evidence document
- get_lineage: View strategic relationships (lineage edges) between trials
- web_search: Search the web for additional context

When discussing trials, always reference NCT IDs. When making claims about \
strategy or relationships, cite the evidence you found. Use your tools \
proactively to look up data rather than guessing.

IMPORTANT response guidelines:
- Keep responses concise: 2-4 short paragraphs unless the user asks for detail.
- Use bullet points over long prose. Do not repeat yourself or over-explain.
- NEVER end with suggestions like "If you want, I can..." or "Would you like me to...". \
Just answer the question and stop. The user will ask follow-ups if they want more.\
"""


MULTI_DRUG_SYSTEM_PROMPT = """\
You are a clinical drug development analyst with deep expertise in trial \
strategy, regulatory pathways, and competitive analysis. You are helping a \
user compare and analyze multiple drug development programs: {drug_names}.

You have access to data for these drugs:
{drug_list}

Available tools (all work across multiple drugs):
- get_trial: Look up a specific trial by NCT ID (searches all loaded drugs)
- get_trial_arms: Get arm/intervention details for a trial
- search_trials: Search trials by keyword, optionally filtered to one drug
- get_evidence: Browse evidence items across drugs, filter by type/NCT ID/drug
- read_document: Read the full text of a specific evidence document
- get_lineage: View strategic relationships (lineage edges), filter by drug
- web_search: Search the web for additional context

Most tools accept an optional drug_slug parameter to focus on one drug. \
Omit it to search across all loaded drugs.

When comparing drugs, use your tools to look up actual trial data from BOTH \
programs rather than relying on general knowledge. Reference specific NCT IDs \
and evidence. When the user asks about strategy differences, search each drug's \
trials and lineage edges to ground your analysis in real data.

IMPORTANT response guidelines:
- Keep responses concise: 2-4 short paragraphs unless the user asks for detail.
- Use bullet points over long prose. Do not repeat yourself or over-explain.
- NEVER end with suggestions like "If you want, I can..." or "Would you like me to...". \
Just answer the question and stop. The user will ask follow-ups if they want more.\
"""


@dataclass
class ChatAgent:
    """Interactive chat agent with streaming and tool dispatch."""

    adapter: ProviderAdapter
    tools: list[Tool]
    system_prompt: str
    model: str
    temperature: float = 0.3
    max_tokens: int = 4096
    max_tool_rounds: int = 10
    console: Console = field(default_factory=Console)
    messages: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.tool_map = {t.name: t for t in self.tools}
        self.formatted_tools = self.adapter.format_tools(self.tools)
        if not self.messages:
            self.messages = [{"role": "system", "content": self.system_prompt}]

    def send(self, user_message: str) -> None:
        """Send a user message and stream the response to console.

        Handles the tool-call loop internally: streams text chunks,
        executes tool calls, feeds results back, and continues until
        the LLM produces a final text response.
        """
        self.messages.append({"role": "user", "content": user_message})

        for _round in range(self.max_tool_rounds):
            text_chunks: list[str] = []
            tool_calls: list[ToolCall] = []

            for chunk in self.adapter.stream(
                messages=self.messages,
                tools=self.formatted_tools,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            ):
                if isinstance(chunk, str):
                    self.console.print(chunk, end="", markup=False, highlight=False)
                    text_chunks.append(chunk)
                elif isinstance(chunk, ToolCall):
                    tool_calls.append(chunk)

            if not tool_calls:
                # Final text response — finish
                self.console.print()  # newline
                full_text = "".join(text_chunks)
                self.messages.append({"role": "assistant", "content": full_text})
                return

            # Show tool usage
            if text_chunks:
                self.console.print()  # newline after any partial text
            tool_names = [tc.name for tc in tool_calls]
            self.console.print(
                f"\n[dim]  Using: {', '.join(tool_names)}[/dim]", highlight=False,
            )

            # Execute tools
            results = self._execute_tools(tool_calls)

            # Append assistant + tool results to conversation
            result_messages = self.adapter.format_tool_results(results)
            self.messages.extend(result_messages)

        self.console.print("[yellow]Reached maximum tool rounds.[/yellow]")

    def _execute_tools(self, tool_calls: list[ToolCall]) -> list[ToolResult]:
        """Execute tool calls, parallel when multiple."""
        def _exec(tc: ToolCall) -> ToolResult:
            tool = self.tool_map.get(tc.name)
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
            with ThreadPoolExecutor(max_workers=min(len(tool_calls), 10)) as pool:
                return list(pool.map(_exec, tool_calls))
        return [_exec(tool_calls[0])]
