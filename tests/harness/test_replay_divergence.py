from pydantic_ai.durable_exec import ToolsetCallToolId
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness._replay_divergence import tool_args_fingerprint


def test_only_a_value_matching_the_default_as_json_is_left_out() -> None:
    tool_def = ToolDefinition(
        name='lookup', parameters_json_schema={'type': 'object', 'properties': {'flag': {'default': False}}}
    )

    def fingerprint(args: dict[str, object]) -> str | None:
        return tool_args_fingerprint(
            ToolsetCallToolId('function', toolset_id='tools'), ('lookup', args, None, tool_def)
        )

    assert fingerprint({'flag': False}) == fingerprint({})
    assert fingerprint({'flag': 0}) != fingerprint({})
