import agent_bot_kit
from agent_bot_kit.agent import Agent, ToolOutput
from agent_bot_kit.tools import ToolRegistry


def test_public_api_exports():
    assert agent_bot_kit.__all__, "package exports must be listed"
    assert agent_bot_kit.Agent is Agent
    assert agent_bot_kit.ToolOutput is ToolOutput


def test_handle_dispatches_to_tool():
    seen = {}

    class EchoTool(agent_bot_kit.Tool):
        name = "echo"
        description = "echo back"

        def __call__(self, **kwargs):
            return ToolOutput(text=kwargs["raw"])

        def run(self, raw_args):
            seen["raw"] = raw_args
            return self(raw=raw_args)

    agent = Agent(ToolRegistry([EchoTool()]))
    out = agent.handle("/echo hello world")
    assert seen["raw"] == "hello world"
    assert out.text == "hello world"


def test_non_command_and_unknown_get_help():
    agent = Agent(ToolRegistry([]))
    assert agent.handle("just text").text == agent.help_text
    assert agent.handle("").text == agent.help_text
    out = agent.handle("/nope")
    assert "Unknown command: /nope" in out.text
    assert agent.help_text in out.text


def test_tool_error_is_caught():
    class BoomTool(agent_bot_kit.Tool):
        name = "boom"
        description = "always fails"

        def __call__(self, **kwargs):
            raise ValueError("nope")

        def run(self, raw_args):
            return self()

    agent = Agent(ToolRegistry([BoomTool()]))
    out = agent.handle("/boom")
    assert out.text.startswith("Error running /boom: nope")


def test_execute_programmatic_call_and_missing_tool():
    from agent_bot_kit.tools import ExcelTool

    agent = Agent(ToolRegistry([ExcelTool(output_dir="outputs")]))
    out = agent.execute("excel", rows=[["A"], ["1"]])
    assert out.artifacts and out.artifacts[0].endswith(".xlsx")
    import pathlib

    try:
        agent.execute("missing", rows=[])
    except KeyError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("expected KeyError")
    pathlib.Path(out.artifacts[0]).unlink()
