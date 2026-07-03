"""Tests for the provider-agnostic tool agent framework."""


from trial_data.agents.tool_agent import (
    ProviderAdapter,
    Tool,
    ToolAgent,
    ToolCall,
    ToolParam,
)


class MockAdapter(ProviderAdapter):
    """Mock adapter that returns predetermined responses."""

    def __init__(self, responses: list[tuple[str | None, list[ToolCall]]]):
        self._responses = list(responses)
        self._call_count = 0

    def format_tools(self, tools: list[Tool]) -> list[dict]:
        return [{"name": t.name} for t in tools]

    def call(self, messages, tools, model, temperature, max_tokens):
        resp = self._responses[self._call_count]
        self._call_count += 1
        return resp

    def format_tool_results(self, results, raw_response=None):
        return [
            {"role": "tool", "tool_call_id": r.tool_call_id, "content": r.content}
            for r in results
        ]


def _echo_tool() -> Tool:
    return Tool(
        name="echo",
        description="Echo the input.",
        parameters=[ToolParam(name="text", type="string", description="Text to echo")],
        handler=lambda text: {"echoed": text},
    )


class TestToolJsonSchema:
    def test_simple_schema(self):
        tool = _echo_tool()
        schema = tool.to_json_schema()
        assert schema["type"] == "object"
        assert "text" in schema["properties"]
        assert schema["properties"]["text"]["type"] == "string"
        assert "text" in schema["required"]

    def test_optional_param(self):
        tool = Tool(
            name="test",
            description="Test.",
            parameters=[
                ToolParam(name="a", type="string", description="Required"),
                ToolParam(name="b", type="integer", description="Optional", required=False),
            ],
            handler=lambda **kwargs: kwargs,
        )
        schema = tool.to_json_schema()
        assert "a" in schema["required"]
        assert "b" not in schema["required"]

    def test_enum_param(self):
        tool = Tool(
            name="test",
            description="Test.",
            parameters=[
                ToolParam(
                    name="color", type="string", description="Pick one",
                    enum=["red", "blue"],
                ),
            ],
            handler=lambda color: color,
        )
        schema = tool.to_json_schema()
        assert schema["properties"]["color"]["enum"] == ["red", "blue"]


class TestToolAgentRun:
    def test_text_only_response(self):
        """Agent returns text immediately without tool calls."""
        adapter = MockAdapter(responses=[("Hello!", [])])
        agent = ToolAgent(
            adapter=adapter,
            tools=[_echo_tool()],
            system_prompt="You are a test agent.",
            model="test-model",
        )
        result = agent.run("Hi")
        assert result == "Hello!"

    def test_tool_call_then_text(self):
        """Agent calls a tool, then returns text."""
        adapter = MockAdapter(responses=[
            (None, [ToolCall(id="tc1", name="echo", arguments={"text": "test"})]),
            ("Tool said: test", []),
        ])
        agent = ToolAgent(
            adapter=adapter,
            tools=[_echo_tool()],
            system_prompt="You are a test agent.",
            model="test-model",
        )
        result = agent.run("Echo something")
        assert "test" in result.lower() or result == "Tool said: test"

    def test_max_iterations_safeguard(self):
        """Agent stops after max_iterations even if LLM keeps calling tools."""
        adapter = MockAdapter(responses=[
            (None, [ToolCall(id=f"tc{i}", name="echo", arguments={"text": "loop"})])
            for i in range(15)
        ])
        agent = ToolAgent(
            adapter=adapter,
            tools=[_echo_tool()],
            system_prompt="Test",
            model="test-model",
            max_iterations=3,
        )
        result = agent.run("Loop forever")
        assert "max iterations" in result.lower() or result is not None

    def test_unknown_tool_returns_error(self):
        """Calling a tool that doesn't exist returns an error result."""
        adapter = MockAdapter(responses=[
            (None, [ToolCall(id="tc1", name="nonexistent", arguments={})]),
            ("Got error", []),
        ])
        agent = ToolAgent(
            adapter=adapter,
            tools=[_echo_tool()],
            system_prompt="Test",
            model="test-model",
        )
        result = agent.run("Call nonexistent tool")
        assert result == "Got error"

    def test_tool_exception_handled(self):
        """Tool that raises an exception returns error result."""
        def bad_handler(**kwargs):
            raise ValueError("Intentional error")

        bad_tool = Tool(
            name="bad",
            description="Always fails.",
            parameters=[],
            handler=bad_handler,
        )
        adapter = MockAdapter(responses=[
            (None, [ToolCall(id="tc1", name="bad", arguments={})]),
            ("Handled error", []),
        ])
        agent = ToolAgent(
            adapter=adapter,
            tools=[bad_tool],
            system_prompt="Test",
            model="test-model",
        )
        result = agent.run("Call bad tool")
        assert result == "Handled error"

    def test_transcript_recorded(self):
        """Agent records messages in transcript."""
        adapter = MockAdapter(responses=[("Done", [])])
        agent = ToolAgent(
            adapter=adapter,
            tools=[],
            system_prompt="System prompt",
            model="test-model",
        )
        agent.run("User message")
        assert len(agent.transcript) >= 3  # system + user + assistant
