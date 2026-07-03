"""Tests for provider adapter formatting (no actual API calls)."""

from trial_data.agents.providers import OpenAIAdapter, create_adapter
from trial_data.agents.tool_agent import Tool, ToolParam, ToolResult


def _sample_tool() -> Tool:
    return Tool(
        name="get_trial",
        description="Get trial details by NCT ID.",
        parameters=[
            ToolParam(name="nct_id", type="string", description="NCT identifier"),
        ],
        handler=lambda nct_id: {"nct_id": nct_id},
    )


class TestOpenAIAdapter:
    def test_format_tools(self):
        adapter = OpenAIAdapter()
        formatted = adapter.format_tools([_sample_tool()])

        assert len(formatted) == 1
        assert formatted[0]["type"] == "function"
        func = formatted[0]["function"]
        assert func["name"] == "get_trial"
        assert func["description"] == "Get trial details by NCT ID."
        assert "nct_id" in func["parameters"]["properties"]

    def test_format_tool_results(self):
        adapter = OpenAIAdapter()
        results = [
            ToolResult(tool_call_id="tc1", content='{"nct_id": "NCT001"}'),
        ]
        msgs = adapter.format_tool_results(results)

        # Should have at least the tool result message
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "tc1"
        assert "NCT001" in tool_msgs[0]["content"]


class TestCreateAdapter:
    def test_openai(self):
        adapter = create_adapter("openai")
        assert isinstance(adapter, OpenAIAdapter)

    def test_unknown_raises(self):
        try:
            create_adapter("unknown_provider")
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "unknown_provider" in str(e)
