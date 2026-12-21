"""Edit and Retry of an earlier prompt from the browser, which rewind the conversation as the terminal's Esc Esc does."""

from collections.abc import AsyncIterator
from typing import ClassVar

import anyio
import pytest
from starlette.testclient import WebSocketTestSession

from pydantic_ai import Agent
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    PROTOCOL,
    LiveChanged,
    Notice,
    SessionsChanged,
    Snapshot,
    TurnEnded,
    TurnStarted,
    image_id,
)
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.plugins import Plugin, TurnEnd
from pydantic_ai_pax.runtime import image_codec
from pydantic_ai_pax.runtime.image_codec import decode_images
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.pax.test_web import TOKEN, MakeWeb, Web, encoded, make_web, png, receive_until
from tests.pax.test_web_queue import ORIGIN, waiting_agent

__all__ = ['make_web']

BUSY = 'Wait for the running turn, command, or queued input to end.'


class HeldTurnEnd(Plugin):
    """Holds each turn's end until `end` lets it go, as a slow `TurnEnd` hook does."""

    holding: ClassVar[anyio.Event]
    release: ClassVar[anyio.Event]

    @classmethod
    def arm(cls) -> None:
        cls.holding, cls.release = anyio.Event(), anyio.Event()

    async def on_turn_end(self, event: TurnEnd) -> None:
        HeldTurnEnd.holding.set()
        await HeldTurnEnd.release.wait()

    @classmethod
    async def end(cls) -> None:
        """Let the held turn end, and hold the next one's."""
        await cls.holding.wait()
        cls.release.set()
        cls.arm()


HELD = PluginSettings(id='held-turn-end', factory=f'{__name__}:HeldTurnEnd')


def settle(socket: WebSocketTestSession) -> None:
    """Wait for the turn to end and save, after which its history may be rewound."""
    receive_until(socket, TurnEnded)
    receive_until(socket, SessionsChanged)


def test_edit_and_retry_replace_a_prompt_and_every_later_turn(make_web: MakeWeb) -> None:
    """Send A, then B; editing A to A' leaves A' and its answer, with A's image, and B gone; Retry sends it again."""
    web_ = make_web(Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None)))
    [red] = decode_images([encoded(png('red'))])
    with web_.client.websocket_connect(f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers=ORIGIN) as socket:
        socket.receive_text()
        running = web_.run()
        web_.post('/api/input', {'text': 'A', 'images': [encoded(png('red'))]})
        _, started = receive_until(socket, TurnStarted)
        settle(socket)
        web_.post('/api/input', {'text': 'B'})
        settle(socket)

        def prompts() -> list[tuple[str, list[str]]]:
            items = web_.get('/api/state').json()['items']
            return [(item['text'], item['images']) for item in items if item['kind'] == 'user']

        first = next(item for item in web_.get('/api/state').json()['items'] if item['kind'] == 'user')
        assert started.item is not None and started.item.run_id == first['run_id'], 'live and saved prompts agree'
        route = f'/api/sessions/{web_.shell.session.conversation_id}/rewind/{first["run_id"]}'
        for text, status, detail in [
            ('/help', 400, 'Send a prompt in its place, not a /command.'),
            (' Clear ', 400, 'Send a prompt in its place, not a /command.'),
            ('!ls', 400, 'Shell lines (!) run only in the terminal.'),
        ]:
            refused = web_.post(route, {'text': text})
            assert (refused.status_code, refused.json()) == (status, {'detail': detail})
        assert web_.post(route, {}).status_code == 422, 'Retry is asked for with `null`, never by leaving `text` out'
        missing = web_.post('/api/rewind/nope', {'text': 'x'})
        assert (missing.status_code, missing.json()) == (
            404,
            {'detail': 'That prompt can no longer be edited: it left the conversation or predates a compaction.'},
        )
        # Images a terminal draft holds leave no room for the prompt's: the edit is refused, and the history restored.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(image_codec, 'MAX_PENDING_BYTES', 2 * len(red.data) - 1)
            web_.shell.images.attach([red])
            refused = web_.post(route, {'text': "A'"})
            assert (refused.status_code, refused.json()) == (
                400,
                {'detail': "Images waiting in this session's prompt leave no room for these (32 MiB limit)."},
            )
            web_.shell.images.pending.clear()
        assert receive_until(socket, Snapshot)[1].items == [], 'the browser follows the rewind'
        restored = receive_until(socket, Snapshot)[1].items
        assert [item.kind for item in restored] == ['user', 'assistant', 'turn'] * 2, 'the browser gets it back'
        assert prompts() == [('A', [image_id(red)]), ('B', [])], 'a refusal keeps the history'

        assert web_.post(route, {'text': " A' "}).status_code == 204
        assert receive_until(socket, Snapshot)[1].items == [], 'the browser starts over from the rewound history'
        settle(socket)
        assert prompts() == [("A'", [image_id(red)])]

        retried = next(item for item in web_.get('/api/state').json()['items'] if item['kind'] == 'user')
        # Retry sends the prompt as saved, with its image.
        assert web_.post(f'/api/rewind/{retried["run_id"]}', {'text': None}).status_code == 204
        settle(socket)
        items = web_.get('/api/state').json()['items']
        assert [(item['kind'], item.get('text')) for item in items] == [
            ('user', "A'"),
            ('assistant', 'done'),
            ('turn', None),
        ]
        assert items[0]['run_id'] != retried['run_id'] and items[0]['images'] == [image_id(red)]
        web_.post('/api/input', {'text': '/exit'})
        assert running.result(timeout=10) == 'exit'


def test_rewinding_waits_for_the_running_turn(make_web: MakeWeb) -> None:
    """While a turn runs, its history is not rewound; steering, which starts no turn, offers no rewind."""
    agent, started, release = waiting_agent()
    web_ = make_web(agent)
    with web_.client.websocket_connect(f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers=ORIGIN) as socket:
        socket.receive_text()
        running = web_.run()
        web_.post('/api/input', {'text': 'go'})
        _, turn = receive_until(socket, TurnStarted)
        web_.portal.call(started.wait)
        assert turn.item is not None and turn.item.run_id is not None
        busy = web_.post(f'/api/rewind/{turn.item.run_id}', {'text': 'again'})
        assert (busy.status_code, busy.json()) == (409, {'detail': BUSY})
        assert web_.post('/api/steer', {'text': 'focus'}).json()['steered']
        web_.portal.call(release.set)
        settle(socket)
        users = [item for item in web_.get('/api/state').json()['items'] if item['kind'] == 'user']
        assert [(item['text'], item['run_id'] is not None) for item in users] == [
            ('go', True),
            ('A context file the agent found.', False),
            ('focus', False),
        ]
        web_.post('/api/input', {'text': '/exit'})
        assert running.result(timeout=10) == 'exit'


def test_a_session_ending_its_turn_is_busy(make_web: MakeWeb) -> None:
    """The page reads ready while `TurnEnd` hooks run, so `live` says the session is busy until they end (#12603)."""
    HeldTurnEnd.arm()
    web_ = make_web(Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None)), extra=[HELD])
    with web_.client.websocket_connect(f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers=ORIGIN) as socket:
        socket.receive_text()
        running = web_.run()
        web_.post('/api/input', {'text': 'A'})
        _, turn = receive_until(socket, TurnStarted)
        receive_until(socket, TurnEnded)
        _, live = receive_until(socket, LiveChanged)
        assert [(entry.state, entry.busy) for entry in live.sessions] == [('idle', True)]
        assert turn.item is not None and turn.item.run_id is not None
        busy = web_.post(f'/api/rewind/{turn.item.run_id}', {'text': 'again'})
        assert (busy.status_code, busy.json()) == (409, {'detail': BUSY})
        web_.portal.call(HeldTurnEnd.end)
        _, live = receive_until(socket, LiveChanged)
        assert [(entry.state, entry.busy) for entry in live.sessions] == [('idle', False)]
        web_.post('/api/input', {'text': '/exit'})
        assert running.result(timeout=10) == 'exit'


def test_rewinding_waits_for_a_command(make_web: MakeWeb) -> None:
    """A command such as `/compact` replaces the history too, so the history is not rewound while one runs."""
    web_ = make_web(Agent(TestModel(call_tools=[]), deps_type=type(None)))
    started, release = anyio.Event(), anyio.Event()

    async def hold(args: list[str]) -> str:
        started.set()
        await release.wait()
        return 'held'

    web_.shell.commands.register(Command(name='hold', description='Hold until released.', handler=hold))
    with web_.client.websocket_connect(f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers=ORIGIN) as socket:
        socket.receive_text()
        running = web_.run()
        web_.post('/api/input', {'text': 'A'})
        _, turn = receive_until(socket, TurnStarted)
        settle(socket)
        assert turn.item is not None and turn.item.run_id is not None
        web_.post('/api/input', {'text': '/hold'})
        web_.portal.call(started.wait)
        busy = web_.post(f'/api/rewind/{turn.item.run_id}', {'text': 'again'})
        assert (busy.status_code, busy.json()) == (409, {'detail': BUSY})
        web_.portal.call(release.set)
        receive_until(socket, Notice)
        web_.post('/api/input', {'text': '/exit'})
        assert running.result(timeout=10) == 'exit'


def snapshots_before_a_notice(web_: Web, socket: WebSocketTestSession) -> list[Snapshot]:
    """The snapshots browsers got before the notice of a `/missing` sent now, so nothing sent waits forever."""
    web_.post('/api/input', {'text': '/missing'})
    received, _ = receive_until(socket, Notice)
    return [message for message in received if isinstance(message, Snapshot)]


def test_history_replaced_outside_a_turn_reaches_the_browser(make_web: MakeWeb) -> None:
    """A terminal `!` line and a between-turn `commit_messages`, as the terminal's rewind makes, send browsers a snapshot."""
    web_ = make_web(Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None)))
    with web_.client.websocket_connect(f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers=ORIGIN) as socket:
        socket.receive_text()
        running = web_.run()
        web_.post('/api/input', {'text': 'A'})
        settle(socket)
        web_.portal.call(web_.plugin.service.default().session.send_input, '!echo shell-line')
        [shown] = snapshots_before_a_notice(web_, socket)
        assert [item.kind for item in shown.items] == ['user', 'assistant', 'turn', 'tool']
        session = web_.shell.session
        web_.portal.call(session.commit_messages, session.messages[:0])
        [shown] = snapshots_before_a_notice(web_, socket)
        assert shown.items == []
        web_.post('/api/input', {'text': '/exit'})
        assert running.result(timeout=READINESS_WAIT_TIMEOUT) == 'exit'


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize('outcome', ['completed', 'failed', 'cancelled'])
def test_a_turn_that_compacts_its_history_sends_the_browser_a_snapshot(make_web: MakeWeb, outcome: str) -> None:
    """Prompts a turn's compaction drops leave the browser, which no longer offers to edit them, however the turn ends."""

    def compact(messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages[-1:] if len(messages) > 3 else messages

    answered: list[None] = []
    stuck = anyio.Event()

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        answered.append(None)
        if len(answered) == 3 and outcome == 'failed':
            raise RuntimeError('provider down')
        if len(answered) == 3 and outcome == 'cancelled':
            stuck.set()
            await anyio.sleep_forever()
        yield 'done'

    agent = Agent(FunctionModel(stream_function=answer), deps_type=type(None), capabilities=[ProcessHistory(compact)])
    web_ = make_web(agent)

    def turn(text: str) -> list[Snapshot]:
        web_.post('/api/input', {'text': text})
        if text == 'C' and outcome == 'cancelled':
            web_.portal.call(stuck.wait)
            assert web_.post('/api/interrupt').json() == {'interrupted': True}
        receive_until(socket, TurnEnded)
        received, _ = receive_until(socket, SessionsChanged)
        return [message for message in received if isinstance(message, Snapshot)]

    with web_.client.websocket_connect(f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers=ORIGIN) as socket:
        socket.receive_text()
        running = web_.run()
        assert turn('A') == turn('B') == [], 'a turn adding to the history sends none'
        [shown] = turn('C')
        assert [item.text for item in shown.items if item.kind == 'user'] == ['C']
        web_.post('/api/input', {'text': '/exit'})
        assert running.result(timeout=READINESS_WAIT_TIMEOUT) == 'exit'
