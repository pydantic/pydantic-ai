"""`/refine` reviews the last answer and `/reflect` turns session friction into harness edits."""

import io
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai_harness import DEFAULT_REFINE_OUTPUT_INSTRUCTIONS
from pydantic_ai_harness.step_persistence.conversations import (
    ConversationOrder,
    ConversationSummary,
    SavedConversation,
)
from pydantic_ai_pax.builtin_plugins.refinement import REFLECT_INSTRUCTIONS, RefinementPlugin
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionCatalog, Transcript, load_plugin

ANSWERED: list[ModelMessage] = [
    ModelRequest.user_text_prompt('Explain the change'),
    ModelResponse(parts=[TextPart('It adds a flag.')]),
]


class _FakeCatalog:
    def __init__(self, entries: Sequence[ConversationSummary]) -> None:
        self._entries = list(entries)

    @property
    def follows_workspace(self) -> bool:
        return False  # pragma: no cover

    async def listing(
        self,
        *,
        query: str = '',
        limit: int = 200,
        archived: bool | None = False,
        order_by: ConversationOrder = 'updated_at',
    ) -> list[ConversationSummary]:
        return list(self._entries[:limit])

    async def saved(self, conversation_id: str) -> SavedConversation:
        raise LookupError(conversation_id)  # pragma: no cover

    async def rename(self, conversation_id: str, title: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def delete(self, conversation_id: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def fork(self, conversation_id: str) -> ConversationSummary:
        raise NotImplementedError  # pragma: no cover

    async def archive(self, conversation_id: str) -> ConversationSummary:
        raise NotImplementedError  # pragma: no cover

    async def unarchive(self, conversation_id: str) -> ConversationSummary:
        raise NotImplementedError  # pragma: no cover


def refinement(
    messages: list[ModelMessage],
    submitted: list[str],
    *,
    sessions: SessionCatalog | None = None,
    workspace: Path | None = None,
) -> LoadedPlugin[None]:
    host = PluginHost[None](
        name='refinement',
        console=Console(file=io.StringIO()),
        settings={},
        conversation=Transcript(messages=messages),
        submit_prompt=submitted.append,
        sessions=sessions,
        workspace=(lambda: workspace) if workspace is not None else Path.cwd,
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


async def test_reflect_needs_an_answer_when_no_repo_sessions_exist(tmp_path: Path) -> None:
    submitted: list[str] = []
    other_dir = tmp_path / 'other'
    other_dir.mkdir()
    this_dir = tmp_path / 'this'
    this_dir.mkdir()
    catalog = _FakeCatalog(
        [
            ConversationSummary(id='other-conv', workspace=str(other_dir), message_count=4),
            ConversationSummary(id='empty-conv', workspace=str(this_dir), message_count=0),
        ]
    )

    bare = refinement([ModelRequest.user_text_prompt('Hello')], submitted)
    assert await bare.commands.execute_async('/reflect') == 'Nothing to reflect on: the model has not answered yet.'

    with_other_repo = refinement([], submitted, sessions=catalog, workspace=this_dir)
    assert (
        await with_other_repo.commands.execute_async('/reflect')
        == 'Nothing to reflect on: the model has not answered yet.'
    )
    assert submitted == []


async def test_reflect_runs_on_fresh_session_when_earlier_repo_sessions_exist(tmp_path: Path) -> None:
    submitted: list[str] = []
    repo = tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    catalog = _FakeCatalog([ConversationSummary(id='earlier', workspace=str(repo), message_count=4)])

    plugin = refinement([], submitted, sessions=catalog, workspace=repo)
    assert await plugin.commands.execute_async('/reflect test retries') == ''

    assert submitted == [f'{REFLECT_INSTRUCTIONS}\n\nFocus on: test retries']
