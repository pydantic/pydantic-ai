"""The `overlay` that shows a person watching a headed browser where each command acts.

Chrome is `FakeChrome`, whose page overlay answers each call at once, so these cover what the overlay does with the
page's answers, including malformed ones.
"""

from __future__ import annotations

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.cdp_browser import CDPBrowser, CDPDriver, _overlay as overlay_module
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.cdp_browser._driver_helpers import base_snapshot, choice_model, outer_agent_model
from tests.harness.cdp_browser._fake_chrome import FakeChrome

NAVIGATE: dict[str, object] = {'method': 'Page.navigate', 'params': {'url': 'https://example.com/'}}
FOCUS: dict[str, object] = {'method': 'DOM.focus', 'params': {'nodeId': 1}}
CLICK: dict[str, object] = {'method': 'Input.dispatchMouseEvent', 'params': {'type': 'mousePressed', 'x': 10, 'y': 10}}
EVALUATE: dict[str, object] = {'method': 'Runtime.evaluate', 'params': {'expression': '1'}}
SCREENSHOT: dict[str, object] = {'method': 'Page.captureScreenshot', 'params': {}}


async def _run(*turns: list[dict[str, object]]) -> None:
    """Run an agent whose model sends each turn's `browser_cdp` calls together, on a browser with the overlay."""
    pending = iter(turns)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls = next(pending, None)
        if calls is None:
            return ModelResponse(parts=[TextPart(content='ok')])
        return ModelResponse(parts=[ToolCallPart(tool_name='browser_cdp', args=args) for args in calls])

    result = await Agent(FunctionModel(model), capabilities=[CDPBrowser(headless=False, overlay=True)]).run('go')
    assert result.output == 'ok'


class TestOverlay:
    def test_a_headless_browser_refuses_the_overlay(self) -> None:
        with pytest.raises(UserError, match='set headless=False'):
            CDPBrowser(overlay=True)

    async def test_it_shows_each_command_and_hides_for_screenshots(self, chrome: FakeChrome) -> None:
        await _run([NAVIGATE], [FOCUS], [CLICK], [EVALUATE], [NAVIGATE], [SCREENSHOT])
        assert {'arm', 'at', 'disarm', 'place', 'hide', 'show'} <= set(chrome.overlay_ops)
        assert 'DOM.getContentQuads' in [m for _, m, _ in chrome.received]

    async def test_concurrent_commands_disarm_it_once_both_finish(self, chrome: FakeChrome) -> None:
        await _run([EVALUATE, EVALUATE])
        assert [op for op in chrome.overlay_ops if op in ('arm', 'disarm')] == ['arm', 'arm', 'disarm']

    async def test_concurrent_screenshots_show_it_once_both_finish(self, chrome: FakeChrome) -> None:
        await _run([SCREENSHOT, SCREENSHOT])
        assert [op for op in chrome.overlay_ops if op in ('hide', 'show')] == ['hide', 'hide', 'show']

    @pytest.mark.parametrize('quads', [None, [], [[1, 2]]], ids=['missing', 'none', 'short'])
    async def test_a_node_without_a_box_is_focused_without_being_shown(self, chrome: FakeChrome, quads: object) -> None:
        chrome.content_quads = quads
        await _run([FOCUS])
        assert 'at' not in chrome.overlay_ops

    async def test_a_node_whose_box_cannot_be_read_is_focused_without_being_shown(self, chrome: FakeChrome) -> None:
        chrome.errors['DOM.getContentQuads'] = 'No node with given id found'
        await _run([FOCUS])
        assert 'at' not in chrome.overlay_ops
        assert 'DOM.focus' in [m for _, m, _ in chrome.received]

    @pytest.mark.parametrize(
        'disarm',
        [
            'nowhere',
            {},
            {'cursor': 'top left'},
            {'cursor': [1.0, 2.0], 'shownAgo': -5000.0},
            {'cursor': [1.0, 2.0], 'shownAgo': 'forever'},
        ],
        ids=['not-a-dict', 'empty', 'bad-cursor', 'negative-shown-ago', 'non-numeric-shown-ago'],
    )
    async def test_reports_the_page_should_not_send_are_ignored(
        self, chrome: FakeChrome, pauses: list[float], disarm: object
    ) -> None:
        chrome.overlay_disarm = disarm
        await _run([EVALUATE], [NAVIGATE])
        # No valid cursor or show time was reported, so neither pacing nor post-navigation placement runs.
        assert 'place' not in chrome.overlay_ops
        assert pauses == []

    async def test_a_mouse_event_with_bad_coordinates_is_sent_without_being_shown(self, chrome: FakeChrome) -> None:
        bad_click: dict[str, object] = {
            'method': 'Input.dispatchMouseEvent',
            'params': {'type': 'mousePressed', 'x': 'left', 'y': 10},
        }
        await _run([bad_click])
        assert 'at' not in chrome.overlay_ops
        assert 'Input.dispatchMouseEvent' in [m for _, m, _ in chrome.received]

    async def test_a_click_remembers_its_cursor_even_if_disarm_fails(self, chrome: FakeChrome) -> None:
        chrome.overlay_at_answer = True
        chrome.failing_overlay_ops = {'disarm'}
        await _run([CLICK], [NAVIGATE])
        assert 'place' in chrome.overlay_ops

    async def test_an_overlay_that_does_not_answer_in_time_is_no_longer_waited_on(
        self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(overlay_module, 'CALL_TIMEOUT', 0)
        await _run([CLICK], [CLICK])
        assert [m for _, m, _ in chrome.received].count('Input.dispatchMouseEvent') == 2

    async def test_calls_still_in_flight_are_cancelled_when_the_run_ends(self, chrome: FakeChrome) -> None:
        chrome.hanging_overlay_ops = {'show'}
        # Teardown waits for every overlay call it started; one the page never answers ends only if it is cancelled.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await _run([SCREENSHOT])
        assert chrome.overlay_ops.count('show') == 1

    @pytest.fixture
    def pauses(self, monkeypatch: pytest.MonkeyPatch) -> list[float]:
        """Record the pauses the overlay asks for, at its usual delay, without waiting them out."""
        monkeypatch.setattr(overlay_module, 'OVERLAY_DELAY', 0.4)
        recorded: list[float] = []
        sleep = anyio.sleep

        async def record(delay: float) -> None:
            if delay:
                recorded.append(delay)
            await sleep(0)

        monkeypatch.setattr(anyio, 'sleep', record)
        return recorded

    async def test_a_drive_shows_each_interaction_for_the_shorter_driver_delay(
        self, chrome: FakeChrome, pauses: list[float]
    ) -> None:
        chrome.overlay_at_answer = True
        chrome.driver_op_handler = lambda op, element_id, value: (
            base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Go'}])
            if op == 'snapshot'
            else {'x': 5.0, 'y': 5.0}
            if op == 'locate'
            else {}
        )
        cap = CDPBrowser(headless=False, overlay=True, driver=CDPDriver(choice_model(['click_1', 'done'])))
        await Agent(outer_agent_model('Click Go'), capabilities=[cap]).run('go')
        # Every click is shown for `DRIVER_OVERLAY_DELAY`, not the usual `OVERLAY_DELAY` of 0.4 s.
        assert pauses
        assert max(pauses) == pytest.approx(overlay_module.DRIVER_OVERLAY_DELAY)

    async def test_a_click_waits_while_the_page_shows_where_it_lands(
        self, chrome: FakeChrome, pauses: list[float]
    ) -> None:
        chrome.overlay_at_answer = True
        await _run([CLICK])
        assert pauses == [0.4]

    async def test_a_script_command_waits_out_the_rest_of_the_delay(
        self, chrome: FakeChrome, pauses: list[float]
    ) -> None:
        # The page reports that an interaction was shown 100 ms ago, leaving 0.3 s of the 0.4 s delay.
        chrome.overlay_disarm = {'cursor': [12.0, 34.0], 'shownAgo': 100.0}
        await _run([EVALUATE])
        assert pauses == [pytest.approx(0.3)]

    async def test_it_adds_no_page_binding(self, chrome: FakeChrome) -> None:
        await _run([CLICK], [EVALUATE], [CLICK])
        assert 'Runtime.addBinding' not in [m for _, m, _ in chrome.received]

    async def test_a_page_that_goes_away_mid_call_does_not_fail_the_command(self, chrome: FakeChrome) -> None:
        chrome.failing_overlay_ops = {'hide', 'show'}
        await _run([SCREENSHOT])
        assert 'Page.captureScreenshot' in [m for _, m, _ in chrome.received]
