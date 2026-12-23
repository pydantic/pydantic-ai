"""`ComputerUse` under a journaling engine: a recovery rebuilds the run's pressed buttons over the journaled calls."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.computer_use import MouseDown, MouseMove, MouseUp
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.computer_use import ComputerUse
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability

from .display_fakes import ScreenProvider


async def test_recovery_after_call_units_releases_the_button_a_call_pressed() -> None:
    journal: dict[tuple[str, int], object] = {}
    requests: list[int] = []
    crash = True
    provider = ScreenProvider()
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # buttons.
    computer_use = ComputerUse(settle_seconds=0)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls = sum(isinstance(part, ToolCallPart) for message in messages for part in message.parts)
        requests.append(calls)
        if calls == 0:
            return ModelResponse(parts=[ToolCallPart('computer', {'actions': [{'type': 'mouse_down'}]})])
        if calls == 1:
            move = {'type': 'mouse_move', 'x': 5, 'y': 5}
            return ModelResponse(parts=[ToolCallPart('computer', {'actions': [move]})])
        if crash:
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        return Agent(
            FunctionModel(model),
            name='computer_use_journal',
            capabilities=[provider.capability(), computer_use, JournalDurability(journal)],
        )

    # The worker crashes on the request after both calls, while the first call's button is still pressed.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Drag.')
    assert provider.actions == [MouseDown(), MouseMove(x=5, y=5), MouseUp()]
    # A worker that crashed never reaches its run's end, so its journal holds no release.
    for key in [key for key in journal if key[0].endswith('.release')]:
        del journal[key]
    provider.actions.clear()

    crash = False
    result = await build().run('Drag.')

    assert result.output == 'done'
    pressed_returns = [
        part.content_items()[0]
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    # The second call started from the button the first call's unit reported, which the run kept between the units.
    assert pressed_returns == [
        'Ran 1 action. The left mouse button is still pressed. Screenshot attached (1280x800).',
        'Ran 1 action. The left mouse button is still pressed. Screenshot attached (1280x800).',
    ]
    # The recovery took both calls and the first two responses from the journal without acting, and rebuilt the
    # pressed buttons over the calls' results: only the request that crashed was sent again, and the run's end
    # released the button.
    assert requests == [0, 1, 2, 2]
    assert provider.actions == [MouseUp()]
