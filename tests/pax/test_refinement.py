"""`/refine` reviews the last answer and `/reflect` turns session friction into harness edits."""

import io
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness import DEFAULT_REFINE_OUTPUT_INSTRUCTIONS
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.refinement import REFLECT_INSTRUCTIONS, RefinementPlugin
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.pax_docs import CAPABILITY_ID
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, Transcript, load_plugin
from pydantic_ai_pax.runtime.session_runtime import create_shell

ANSWERED: list[ModelMessage] = [
    ModelRequest.user_text_prompt('Explain the change'),
    ModelResponse(parts=[TextPart('It adds a flag.')]),
]


def _streamed(respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse]) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        for index, part in enumerate(respond(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    return FunctionModel(respond, stream_function=stream)


def refinement(messages: list[ModelMessage], submitted: list[str]) -> LoadedPlugin[None]:
    host = PluginHost[None](
        name='refinement',
        console=Console(file=io.StringIO()),
        settings={},
        conversation=Transcript(messages=messages),
        submit_prompt=submitted.append,
    )
    return load_plugin(RefinementPlugin, host)


async def test_refine_submits_the_review_instructions() -> None:
    submitted: list[str] = []

    assert await refinement(ANSWERED, submitted).commands.execute_async('/refine') == ''

    assert submitted == [DEFAULT_REFINE_OUTPUT_INSTRUCTIONS]


async def test_refine_adds_the_focus_as_typed() -> None:
    submitted: list[str] = []

    assert await refinement(ANSWERED, submitted).commands.execute_async('/refine the "auth" notes') == ''

    assert submitted == [f'{DEFAULT_REFINE_OUTPUT_INSTRUCTIONS}\n\nFocus on: the "auth" notes']


async def test_refine_needs_an_answer() -> None:
    submitted: list[str] = []
    plugin = refinement([ModelRequest.user_text_prompt('Explain the change')], submitted)

    assert await plugin.commands.execute_async('/refine') == 'Nothing to refine: the model has not answered yet.'

    assert submitted == []


async def test_reflect_submits_the_reflection_instructions() -> None:
    submitted: list[str] = []

    assert await refinement(ANSWERED, submitted).commands.execute_async('/reflect') == ''

    assert submitted == [REFLECT_INSTRUCTIONS]


async def test_reflect_adds_the_focus_as_typed() -> None:
    submitted: list[str] = []

    assert await refinement(ANSWERED, submitted).commands.execute_async('/reflect the "flaky" test') == ''

    assert submitted == [f'{REFLECT_INSTRUCTIONS}\n\nFocus on: the "flaky" test']


async def test_reflect_runs_in_a_fresh_session() -> None:
    """`/reflect` submits cleanly with no prior response so cross-session reflection works in a fresh session."""
    submitted: list[str] = []

    assert await refinement([], submitted).commands.execute_async('/reflect test retries') == ''

    assert submitted == [f'{REFLECT_INSTRUCTIONS}\n\nFocus on: test retries']
    assert 'search_conversation_history` is unavailable' in REFLECT_INSTRUCTIONS


async def test_reflect_command_end_to_end_with_repo_recall_in_shell(tmp_path: Path) -> None:
    """In a real Pax shell, `/reflect` runs in a fresh session and recalls earlier sessions in the same repo."""
    repo = (tmp_path / 'repo').resolve()
    (repo / '.git').mkdir(parents=True)
    store = SettingsStore(tmp_path / 'config.db')

    seen_prompts: list[str] = []
    recalled: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        tool_returns = [
            str(part.content)
            for part in last.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'search_conversation_history'
        ]
        if tool_returns:
            recalled.extend(tool_returns)
            return ModelResponse(parts=[TextPart('Proposed AGENTS.md edit based on earlier session.')])
        prompt = next(
            part.content for part in last.parts if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        )
        seen_prompts.append(prompt)
        if prompt.startswith('Reflect on the friction'):
            assert 'search_conversation_history' in {tool.name for tool in info.function_tools}
            return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'obsidian-flake-note'})])
        return ModelResponse(parts=[TextPart(f'Ack: {prompt}')])

    plugins = [p for p in DEFAULT_PLUGINS if p.id in ('coder', 'refinement', 'persistence')]
    shell = create_shell(
        Agent(_streamed(respond), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, code_mode=False),
        store=store,
        builtin_plugins=plugins,
        project=ProjectSettings(),
        workspace=repo,
        headless=True,
    )
    try:
        await shell.loader.load_all()
        shell.send_input('We hit obsidian-flake-note when running pytest.')
        shell.send_input('/new')
        shell.send_input('/reflect pytest flakes')
        shell.send_input('/exit')
        await shell.run()
        assert any(prompt == f'{REFLECT_INSTRUCTIONS}\n\nFocus on: pytest flakes' for prompt in seen_prompts)
        assert any('obsidian-flake-note' in content for content in recalled)
    finally:
        await shell.close('exit')


def test_reflect_loads_the_deferred_docs_before_reading_them() -> None:
    """`PaxDocs` is deferred, so `/reflect` names its load before its tool; a constant, so not a VCR test."""
    load = REFLECT_INSTRUCTIONS.index(f"load_capability('{CAPABILITY_ID}')")
    assert load < REFLECT_INSTRUCTIONS.index("read_pax_docs('customization')")
