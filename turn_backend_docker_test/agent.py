"""An agent whose `CodeMode` turns run in the Docker sandbox.

`agent` is for Pax, with a real model: `uv run pax --agent turn_backend_docker_test.agent:agent`.
`scripted_agent` is for `check.py`, with a model that sends fixed snippets, so it needs no credentials.
"""

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai_harness import CodeMode
from turn_backend_docker_test.backend import DockerBackend

SNIPPETS = [
    'total = await add(a=1, b=2)\nprint("added")\ntotal',
    'total * 10',
    "from pathlib import Path\nPath('/work/hello.txt').write_text('written by the agent')\nPath('/work/hello.txt').read_text()",
]


async def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def build_agent(backend: DockerBackend, model: FunctionModel | str) -> Agent[None, str]:
    return Agent(
        model,
        defer_model_check=True,
        toolsets=[FunctionToolset(tools=[add], id='math')],
        capabilities=[CodeMode(monty_sandbox=backend)],
    )


def _script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    done = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
    if done < len(SNIPPETS):
        return ModelResponse(parts=[ToolCallPart('run_code', {'code': SNIPPETS[done]})])
    return ModelResponse(parts=[TextPart('done')])


backend = DockerBackend()
scripted_agent = build_agent(backend, FunctionModel(_script))
agent = build_agent(backend, 'anthropic:claude-sonnet-4-6')
