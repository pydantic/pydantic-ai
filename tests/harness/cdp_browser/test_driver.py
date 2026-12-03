"""Tests for the decision-model browser driver (`CDPDriver` / `drive` tool) on `CDPBrowser`.

No VCR cassettes are recorded here: Chrome is driven over a local websocket (`FakeChrome`), so no
external LLM provider requests are made.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai import Agent, AgentRunResult, UsageLimits
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.cdp_browser import CDPBrowser, CDPDriver
from tests.harness.cdp_browser._fake_chrome import FakeChrome


def _choice_model(
    picks: list[str],
    *,
    probabilities: list[dict[str, float] | None] | None = None,
) -> FunctionModel:
    """Fake decision model returning scripted `Choices` picks with optional probability distributions."""
    idx = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal idx
        tool = info.output_tools[0]
        pick = picks[min(idx, len(picks) - 1)]
        probs = probabilities[idx] if probabilities and idx < len(probabilities) else None
        idx += 1
        details: dict[str, object] | None = {'probabilities': {'response': probs}} if probs is not None else None
        return ModelResponse(
            parts=[ToolCallPart(tool_name=tool.name, args={'response': pick})],
            provider_details=details,
        )

    return FunctionModel(respond)


def _text_entry_model(text: str, *, press_enter: bool = False) -> FunctionModel:
    """Fake language model answering `_TextEntry` output tool calls."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={'text': text, 'press_enter': press_enter})])

    return FunctionModel(respond)


def _outer_agent_model(goal: str, *, url: str | None = None, max_steps: int | None = None) -> FunctionModel:
    """Outer agent that calls `drive` once and echoes the returned report."""
    called = False

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal called
        if not called:
            called = True
            args: dict[str, object] = {'goal': goal}
            if url is not None:
                args['url'] = url
            if max_steps is not None:
                args['max_steps'] = max_steps
            return ModelResponse(parts=[ToolCallPart(tool_name='drive', args=args)])
        return ModelResponse(parts=[TextPart(content='finished')])

    return FunctionModel(respond)


def _base_snapshot(
    *,
    url: str = 'https://example.com/',
    title: str = 'Example',
    text: str = 'Welcome',
    elements: list[dict[str, object]] | None = None,
    can_scroll_down: bool = False,
    can_scroll_up: bool = False,
    typing: bool = False,
) -> dict[str, object]:
    return {
        'url': url,
        'title': title,
        'text': text,
        'elements': elements or [],
        'omitted': 0,
        'readyState': 'complete',
        'quietFor': 1000.0,
        'busy': False,
        'canScrollDown': can_scroll_down,
        'canScrollUp': can_scroll_up,
        'typing': typing,
    }


def _drive_report(result: AgentRunResult[str]) -> str:
    for msg in result.all_messages():
        for part in msg.parts:
            if isinstance(part, ToolReturnPart) and part.tool_name == 'drive':
                return str(part.content)
    raise AssertionError('No drive tool return found')


class TestCDPDriver:
    async def test_no_driver_registers_only_browser_cdp(self, chrome: FakeChrome) -> None:
        _ = chrome
        seen_tools: list[str] = []
        seen_instructions: list[str | None] = []

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_tools.extend(t.name for t in info.function_tools)
            seen_instructions.append(info.instructions)
            return ModelResponse(parts=[TextPart(content='ok')])

        agent = Agent(FunctionModel(model), capabilities=[CDPBrowser()])
        await agent.run('go')
        assert seen_tools == ['browser_cdp']
        assert seen_instructions[0] is not None
        assert 'drive' not in seen_instructions[0]

    async def test_driver_shorthand_and_config_register_drive_tool(self, chrome: FakeChrome) -> None:
        _ = chrome
        for cap in (
            CDPBrowser(driver='test'),
            CDPBrowser(driver=CDPDriver('test', max_steps=5)),
        ):
            seen_tools: list[str] = []
            seen_instructions: list[str | None] = []

            def model(
                messages: list[ModelMessage],
                info: AgentInfo,
                _tools: list[str] = seen_tools,
                _inst: list[str | None] = seen_instructions,
            ) -> ModelResponse:
                _tools.extend(t.name for t in info.function_tools)
                _inst.append(info.instructions)
                return ModelResponse(parts=[TextPart(content='ok')])

            agent = Agent(FunctionModel(model), capabilities=[cap])
            await agent.run('go')
            assert seen_tools == ['browser_cdp', 'drive']
            assert seen_instructions[0] is not None
            assert 'drive' in seen_instructions[0]

    async def test_from_spec_accepts_driver_string(self, chrome: FakeChrome) -> None:
        _ = chrome
        seen_tools: list[str] = []

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_tools.extend(t.name for t in info.function_tools)
            return ModelResponse(parts=[TextPart(content='ok')])

        cap: CDPBrowser[None] = CDPBrowser.from_spec(driver='system-one:nimble')
        await Agent(FunctionModel(model), capabilities=[cap]).run('go')
        assert seen_tools == ['browser_cdp', 'drive']

    async def test_drive_click_and_done(self, chrome: FakeChrome) -> None:
        clicked = False

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            nonlocal clicked
            if op == 'snapshot':
                if not clicked:
                    return _base_snapshot(
                        text='Click the button',
                        elements=[{'id': 1, 'role': 'button', 'label': 'Continue'}],
                    )
                return _base_snapshot(url='https://example.com/next', title='Next', text='All done!')
            if op == 'locate':
                clicked = True
                return {'x': 120.0, 'y': 240.0}
            if op == 'text':
                return {'url': 'https://example.com/next', 'title': 'Next', 'text': 'All done!'}
            return {}

        chrome.driver_op_handler = handle_op
        driver_model = _choice_model(['click_1', 'done'])
        agent = Agent(
            _outer_agent_model('Click Continue', url='https://example.com/'),
            capabilities=[CDPBrowser(driver=driver_model)],
        )
        result = await agent.run('go')
        report = _drive_report(result)
        assert 'status: done' in report
        assert 'Navigated to https://example.com/' in report
        assert 'Clicked button "Continue"' in report
        assert 'All done!' in report
        mouse_events = [m for _, m, _ in chrome.received if m == 'Input.dispatchMouseEvent']
        assert len(mouse_events) == 3

    async def test_drive_type_and_select_and_scroll(self, chrome: FakeChrome) -> None:
        step = 0

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            nonlocal step
            if op == 'snapshot':
                step += 1
                return _base_snapshot(
                    text=f'Step {step}',
                    elements=[
                        {'id': 1, 'role': 'textbox', 'label': 'Search', 'editable': True},
                        {
                            'id': 2,
                            'role': 'combobox',
                            'label': 'Country',
                            'options': [{'value': 'us', 'label': 'United States'}],
                        },
                    ],
                    can_scroll_down=True,
                )
            if op == 'locate':
                return {'x': 50.0, 'y': 60.0}
            if op == 'prepare':
                return {}
            if op == 'select':
                assert element_id == 2 and value == 'us'
                return {}
            if op == 'scroll':
                assert element_id == 1
                return {}
            if op == 'text':
                return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Results'}
            return {}

        chrome.driver_op_handler = handle_op
        driver_cfg = CDPDriver(
            model=_choice_model(['type_1', 'select_2_0', 'scroll_down', 'done']),
            text_model=_text_entry_model('pydantic ai', press_enter=True),
        )
        agent = Agent(_outer_agent_model('Search for pydantic ai'), capabilities=[CDPBrowser(driver=driver_cfg)])
        result = await agent.run('go')
        report = _drive_report(result)
        assert 'status: done' in report
        assert 'Typed \'pydantic ai\' into "Search" + Enter' in report
        assert 'Selected "United States" in "Country"' in report
        assert 'Scrolled down' in report
        inserted = [p for _, m, p in chrome.received if m == 'Input.insertText']
        assert inserted == [{'text': 'pydantic ai'}]

    async def test_drive_reports_decision_model_error(self, chrome: FakeChrome) -> None:
        chrome.driver_op_handler = lambda op, element_id, value: (
            _base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Save'}]) if op == 'snapshot' else {}
        )

        def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('bad key')

        result = await Agent(
            _outer_agent_model('Save'), capabilities=[CDPBrowser(driver=CDPDriver(FunctionModel(broken)))]
        ).run('go')
        report = _drive_report(result)
        assert 'status: error' in report
        assert 'Driver model error: UnexpectedModelBehavior: bad key' in report

    async def test_drive_reports_text_model_error(self, chrome: FakeChrome) -> None:
        chrome.driver_op_handler = lambda op, element_id, value: (
            _base_snapshot(elements=[{'id': 1, 'role': 'textbox', 'label': 'Search', 'editable': True}])
            if op == 'snapshot'
            else {}
        )

        def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('no text')

        driver = CDPDriver(model=_choice_model(['type_1']), text_model=FunctionModel(broken))
        result = await Agent(_outer_agent_model('Search'), capabilities=[CDPBrowser(driver=driver)]).run('go')
        report = _drive_report(result)
        assert 'status: error' in report
        assert 'Text model error: UnexpectedModelBehavior: no text' in report

    async def test_drive_tiebreak_when_uncertain(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return _base_snapshot(
                    elements=[
                        {'id': 1, 'role': 'button', 'label': 'Option A'},
                        {'id': 2, 'role': 'button', 'label': 'Option B'},
                    ]
                )
            if op == 'locate':
                assert element_id == 2  # tiebreak overrode click_1 -> click_2
                return {'x': 10.0, 'y': 20.0}
            if op == 'text':
                return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Picked B'}
            return {}

        chrome.driver_op_handler = handle_op
        driver_cfg = CDPDriver(
            model=_choice_model(
                ['click_1', 'done'],
                probabilities=[{'click_1': 0.45, 'click_2': 0.40, 'done': 0.15}, {'done': 0.95, 'click_1': 0.05}],
            ),
            tiebreak_model=_choice_model(['click_2']),
        )
        agent = Agent(_outer_agent_model('Pick Option B'), capabilities=[CDPBrowser(driver=driver_cfg)])
        result = await agent.run('go')
        report = _drive_report(result)
        assert 'status: done' in report
        assert 'Clicked button "Option B" [tiebreak]' in report

    async def test_drive_dismisses_consent_banner(self, chrome: FakeChrome) -> None:
        dismissed = False

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            nonlocal dismissed
            if op == 'snapshot':
                return _base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Buy'}])
            if op == 'locate':
                if not dismissed:
                    return {'error': 'covered', 'detail': 'covered by banner', 'consent': True}
                return {'x': 80.0, 'y': 90.0}
            if op == 'consent':
                dismissed = True
                return {'x': 200.0, 'y': 300.0, 'label': 'Reject all'}
            if op == 'text':
                return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Bought'}
            return {}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            _outer_agent_model('Click Buy'),
            capabilities=[CDPBrowser(driver=_choice_model(['click_1', 'done']))],
        )
        result = await agent.run('go')
        report = _drive_report(result)
        assert 'status: done' in report
        assert 'Dismissed cookie banner (Reject all)' in report
        assert 'Clicked button "Buy"' in report

    async def test_drive_stops_on_repeat_loop(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return _base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Dead'}])
            if op == 'locate':
                return {'x': 10.0, 'y': 10.0}
            if op == 'text':
                return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Unchanged'}
            return {}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            _outer_agent_model('Click Dead'),
            capabilities=[CDPBrowser(driver=_choice_model(['click_1']))],
        )
        result = await agent.run('go')
        report = _drive_report(result)
        assert 'status: stuck' in report
        assert 'repeated' in report

    async def test_drive_respects_max_steps(self, chrome: FakeChrome) -> None:
        counter = 0

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            nonlocal counter
            if op == 'snapshot':
                counter += 1
                return _base_snapshot(
                    text=f'Page {counter}',
                    elements=[{'id': 1, 'role': 'button', 'label': 'Next'}],
                )
            if op == 'locate':
                return {'x': 10.0, 'y': 10.0}
            if op == 'text':
                return {'url': 'https://example.com/', 'title': 'Example', 'text': 'End'}
            return {}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            _outer_agent_model('Keep clicking', max_steps=2),
            capabilities=[CDPBrowser(driver=_choice_model(['click_1']))],
        )
        result = await agent.run('go')
        report = _drive_report(result)
        assert 'status: max_steps' in report
        assert 'Reached max_steps (2)' in report

    async def test_drive_refuses_disallowed_url(self, chrome: FakeChrome) -> None:
        called = False

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal called
            if not called:
                called = True
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='drive', args={'goal': 'open', 'url': 'file:///etc/passwd'})]
                )
            return ModelResponse(parts=[TextPart(content='blocked')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[CDPBrowser(driver=_choice_model(['done']))],
        )
        result = await agent.run('go')
        returns = [p.content for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
        assert returns == ["Only http and https URLs can be opened, got 'file:///etc/passwd'"]

    async def test_drive_answers_js_dialogs(self, chrome: FakeChrome) -> None:
        dialog_sent = False
        chrome.mouse_dialog = 'confirm'

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return _base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Delete'}])
            if op == 'locate':
                return {'x': 10.0, 'y': 10.0}
            if op == 'text':
                return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Deleted'}
            return {}

        chrome.driver_op_handler = handle_op

        def dialog_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tool = info.output_tools[0]
            # Confirm dialog uses bool output; main driver uses Choices.
            if tool.parameters_json_schema.get('properties', {}).get('response', {}).get('type') == 'boolean':
                return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={'response': True})])
            nonlocal dialog_sent
            if not dialog_sent:
                dialog_sent = True
                return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={'response': 'click_1'})])
            return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={'response': 'done'})])

        agent = Agent(
            _outer_agent_model('Delete item'),
            capabilities=[CDPBrowser(driver=FunctionModel(dialog_model))],
        )
        result = await agent.run('go')
        assert 'status: done' in _drive_report(result)
        assert any(m == 'Page.handleJavaScriptDialog' and p == {'accept': True} for _, m, p in chrome.received)

    async def test_user_data_dir_persists_across_launches(self, chrome: FakeChrome, tmp_path: Path) -> None:
        profile_dir = tmp_path / 'persistent-profile'
        profile_dir.mkdir()
        marker = profile_dir / 'Cookies'
        marker.write_text('keep')

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            return (
                _base_snapshot()
                if op == 'snapshot'
                else {'url': 'https://example.com/', 'title': 'Example', 'text': 'ok'}
            )

        chrome.driver_op_handler = handle_op
        agent = Agent(
            _outer_agent_model('Finish'),
            capabilities=[CDPBrowser(user_data_dir=profile_dir, driver=_choice_model(['done']))],
        )
        await agent.run('go')
        assert marker.exists()
        assert any(f'--user-data-dir={profile_dir}' in args for args in chrome.launches)

    async def test_attaches_to_existing_chrome_on_shared_profile(self, chrome: FakeChrome, tmp_path: Path) -> None:
        profile_dir = tmp_path / 'shared-profile'
        profile_dir.mkdir()
        assert chrome.port is not None
        (profile_dir / 'DevToolsActivePort').write_text(f'{chrome.port}\n/devtools/browser/fake\n')

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            return (
                _base_snapshot()
                if op == 'snapshot'
                else {'url': 'https://example.com/', 'title': 'Example', 'text': 'ok'}
            )

        chrome.driver_op_handler = handle_op
        agent = Agent(
            _outer_agent_model('Finish'),
            capabilities=[CDPBrowser(user_data_dir=profile_dir, driver=_choice_model(['done']))],
        )
        await agent.run('go')
        # Attached to existing Chrome rather than launching a second one.
        assert chrome.launches == []
        methods = [m for _, m, _ in chrome.received]
        assert 'Target.createTarget' in methods
        assert 'Target.attachToTarget' in methods
        assert 'Target.closeTarget' in methods
        assert 'Browser.close' not in methods

    async def test_keep_open_and_headless_override(self, chrome: FakeChrome, tmp_path: Path) -> None:
        profile_dir = tmp_path / 'keep-open-profile'
        profile_dir.mkdir()

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            return (
                _base_snapshot()
                if op == 'snapshot'
                else {'url': 'https://example.com/', 'title': 'Example', 'text': 'ok'}
            )

        chrome.driver_op_handler = handle_op
        called = False

        def outer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal called
            if not called:
                called = True
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='drive',
                            args={'goal': 'Open login page', 'headless': False, 'keep_open': True},
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content='left open')])

        agent = Agent(
            FunctionModel(outer),
            capabilities=[
                CDPBrowser(
                    headless=True,
                    allow_headless_override=True,
                    allow_keep_open=True,
                    user_data_dir=profile_dir,
                    driver=_choice_model(['done']),
                )
            ],
        )
        await agent.run('go')
        # First launch was eager (headless=True); headless=False triggered relaunch without --headless=new.
        assert len(chrome.launches) == 2
        assert '--headless=new' in chrome.launches[0]
        assert '--headless=new' not in chrome.launches[1]
        # Last launch was kept open: no Browser.close after the final launch.
        methods = [m for _, m, _ in chrome.received]
        assert methods[-1] != 'Browser.close'
        # Headed launch automatically installs the visual overlay script.
        assert any(
            m == 'Page.addScriptToEvaluateOnNewDocument' and '__agentOverlay' in str(p.get('source', ''))
            for _, m, p in chrome.received
        )

    async def test_headless_override_refused_when_disabled(self, chrome: FakeChrome) -> None:
        calls = 0

        def outer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='browser_cdp',
                            args={
                                'method': 'Page.navigate',
                                'params': {'url': 'https://example.com/'},
                                'headless': False,
                            },
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content='refused')])

        agent = Agent(FunctionModel(outer), capabilities=[CDPBrowser(headless=True)])
        result = await agent.run('go')
        assert result.output == 'refused'
        assert any(
            'headless override is disabled' in str(getattr(part, 'content', ''))
            for msg in result.all_messages()
            for part in getattr(msg, 'parts', ())
        )

    async def test_keep_open_refused_when_disabled(self, chrome: FakeChrome) -> None:
        calls = 0

        def outer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='browser_cdp',
                            args={
                                'method': 'Page.navigate',
                                'params': {'url': 'https://example.com/'},
                                'keep_open': True,
                            },
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content='refused')])

        agent = Agent(FunctionModel(outer), capabilities=[CDPBrowser(headless=True)])
        result = await agent.run('go')
        assert result.output == 'refused'
        assert any(
            'keep_open is disabled' in str(getattr(part, 'content', ''))
            for msg in result.all_messages()
            for part in getattr(msg, 'parts', ())
        )

        calls = 0
        result = await Agent(FunctionModel(outer), capabilities=[CDPBrowser(headless=True, allow_keep_open=True)]).run(
            'go'
        )
        assert any(
            'keep_open requires user_data_dir' in str(getattr(part, 'content', ''))
            for msg in result.all_messages()
            for part in getattr(msg, 'parts', ())
        )

    async def test_overlay_explicit_override(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            return _base_snapshot() if op == 'snapshot' else {}

        chrome.driver_op_handler = handle_op
        # Headed with overlay=False: no overlay script installed.
        await Agent(
            _outer_agent_model('Check'),
            capabilities=[CDPBrowser(headless=False, overlay=False, driver=_choice_model(['done']))],
        ).run('go')
        assert not any(
            m == 'Page.addScriptToEvaluateOnNewDocument' and '__agentOverlay' in str(p.get('source', ''))
            for _, m, p in chrome.received
        )

        # Headless with overlay=True: overlay script IS installed.
        chrome.received.clear()
        await Agent(
            _outer_agent_model('Check'),
            capabilities=[CDPBrowser(headless=True, overlay=True, driver=_choice_model(['done']))],
        ).run('go')
        assert any(
            m == 'Page.addScriptToEvaluateOnNewDocument' and '__agentOverlay' in str(p.get('source', ''))
            for _, m, p in chrome.received
        )

    @pytest.mark.parametrize(
        ('browser', 'staged'),
        [
            (CDPBrowser(), False),
            (CDPBrowser(overlay=True), True),
            (CDPBrowser(headless=False), True),
            (CDPBrowser(headless=False, overlay=False), False),
            # A run can go headed, which turns the overlay on.
            (CDPBrowser(allow_headless_override=True), True),
        ],
    )
    async def test_instructions_say_clicks_are_staged_when_the_overlay_can_be_on(
        self, chrome: FakeChrome, browser: CDPBrowser, staged: bool
    ) -> None:
        """With the overlay on, a JavaScript click happens after its expression, and the model is told."""
        seen: list[str | None] = []

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.instructions)
            return ModelResponse(parts=[TextPart(content='ok')])

        await Agent(FunctionModel(model), capabilities=[browser]).run('go')
        assert ("don't read the result of a click in the same expression" in (seen[0] or '')) is staged

    async def test_staged_clicks_are_asked_for_from_javascript_and_not_for_real_input(self, chrome: FakeChrome) -> None:
        """The page stages `el.click()` in a script; real input is announced from here instead."""
        calls = [
            ToolCallPart('browser_cdp', {'method': 'Runtime.evaluate', 'params': {'expression': 'b.click()'}}),
            ToolCallPart('browser_cdp', {'method': 'DOM.focus', 'params': {'nodeId': 1}}),
        ]

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[calls.pop(0)] if calls else [TextPart(content='ok')])

        await Agent(
            FunctionModel(model),
            capabilities=[CDPBrowser(overlay=True, allowed_methods=['Runtime.evaluate', 'DOM.focus'])],
        ).run('go')
        arms = [
            str(p.get('expression'))
            for _, m, p in chrome.received
            if m == 'Runtime.evaluate' and '__agentOverlay?.("arm"' in str(p.get('expression'))
        ]
        assert [arm.split('(', 1)[1].split(',')[1].strip() for arm in arms] == ['true', 'false']

    async def test_drive_stops_when_request_limit_exhausted(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            return _base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Go'}]) if op == 'snapshot' else {}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            _outer_agent_model('Click Go'),
            capabilities=[CDPBrowser(driver=_choice_model(['click_1', 'done']))],
        )
        # 1 request for outer tool call, 1 reserved for outer reply => 0 left for driver.
        result = await agent.run('go', usage_limits=UsageLimits(request_limit=2))
        report = _drive_report(result)
        assert 'status: stuck' in report
        assert 'no request budget left' in report

    async def test_devtools_active_port_edge_cases(self, chrome: FakeChrome, tmp_path: Path) -> None:
        # 1. DevToolsActivePort is unreadable -> OSError caught, launches fresh Chrome.
        bad_dir = tmp_path / 'p1'
        bad_dir.mkdir()
        port_file = bad_dir / 'DevToolsActivePort'
        port_file.write_text('9222\n/devtools/browser/1\n')
        port_file.chmod(0o000)
        try:
            await Agent(
                _outer_agent_model('Check'),
                capabilities=[CDPBrowser(user_data_dir=bad_dir, driver=_choice_model(['done']))],
            ).run('go')
        finally:
            if port_file.exists():
                port_file.chmod(0o600)
        assert len(chrome.launches) == 1

        # 2. Malformed DevToolsActivePort (non-digit port / missing line) -> launches fresh Chrome.
        bad_file = tmp_path / 'p2'
        bad_file.mkdir()
        (bad_file / 'DevToolsActivePort').write_text('not-a-port\n')
        await Agent(
            _outer_agent_model('Check'),
            capabilities=[CDPBrowser(user_data_dir=bad_file, driver=_choice_model(['done']))],
        ).run('go')
        assert len(chrome.launches) == 2

        # 3. Stale DevToolsActivePort (closed port) -> OSError caught, launches fresh Chrome.
        stale = tmp_path / 'p3'
        stale.mkdir()
        (stale / 'DevToolsActivePort').write_text('1\n/devtools/browser/stale\n')
        await Agent(
            _outer_agent_model('Check'),
            capabilities=[CDPBrowser(user_data_dir=stale, driver=_choice_model(['done']))],
        ).run('go')
        assert len(chrome.launches) == 3

    async def test_drive_select_submit_scroll_stuck_and_describe(self, chrome: FakeChrome) -> None:
        ops: list[tuple[str, int | None, str | None]] = []

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            ops.append((op, element_id, value))
            if op == 'snapshot':
                return _base_snapshot(
                    elements=[
                        {
                            'id': 1,
                            'role': 'combobox',
                            'label': 'Country',
                            'near': 'Address',
                            'called': 'country',
                            'placeholder': 'Pick',
                            'value': 'US',
                            'checked': 'false',
                            'selected': 'true',
                            'expanded': 'false',
                            'offscreen': 'below',
                            'options': [{'value': 'uk', 'label': 'UK'}],
                        }
                    ],
                    typing=True,
                    can_scroll_down=True,
                    can_scroll_up=True,
                )
            if op == 'locate':
                return {'x': 10.0, 'y': 20.0}
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Done'}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            _outer_agent_model('Select UK, scroll, press enter, then stuck'),
            capabilities=[
                CDPBrowser(
                    headless=False,
                    driver=_choice_model(['select_1_0', 'scroll_down', 'scroll_up', 'press_enter', 'stuck']),
                )
            ],
        )
        result = await agent.run('go')
        assert 'status: stuck' in _drive_report(result)
        assert ('select', 1, 'uk') in ops
        assert any(op == 'scroll' for op, _, _ in ops)

    async def test_overlay_and_browser_cdp_keep_open(self, chrome: FakeChrome, tmp_path: Path) -> None:
        step = 0

        def outer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='browser_cdp',
                            args={
                                'method': 'Page.navigate',
                                'params': {'url': 'https://example.com/'},
                                'keep_open': True,
                            },
                        )
                    ]
                )
            if step == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='browser_cdp',
                            args={'method': 'DOM.focus', 'params': {'nodeId': 1}},
                        )
                    ]
                )
            if step == 3:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='browser_cdp',
                            args={'method': 'Page.captureScreenshot', 'params': {}},
                        )
                    ]
                )
            if step == 4:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='browser_cdp',
                            args={
                                'method': 'Input.dispatchMouseEvent',
                                'params': {'type': 'mousePressed', 'x': 10, 'y': 10, 'button': 'left', 'clickCount': 1},
                            },
                        )
                    ]
                )
            if step == 5:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='browser_cdp',
                            args={'method': 'Page.navigate', 'params': {'url': 'https://example.com/2'}},
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content='ok')])

        profile_dir = tmp_path / 'profile'
        agent = Agent(
            FunctionModel(outer),
            capabilities=[CDPBrowser(headless=False, allow_keep_open=True, user_data_dir=profile_dir)],
        )
        result = await agent.run('go')
        assert result.output == 'ok'
        methods = [m for _, m, _ in chrome.received]
        assert 'DOM.getContentQuads' in methods
        assert 'Page.captureScreenshot' in methods
        assert methods[-1] != 'Browser.close'

    async def test_tiebreak_error_falls_back_to_top_choice(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return _base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Save'}])
            return {'x': 10.0, 'y': 10.0} if op == 'locate' else {}

        chrome.driver_op_handler = handle_op
        calls = 0

        def flaky_tiebreak(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                tool = info.output_tools[0]
                return ModelResponse(
                    parts=[ToolCallPart(tool_name=tool.name, args={'response': 'click_1'})],
                    provider_details={'probabilities': {'response': {'click_1': 0.4, 'done': 0.35}}},
                )
            raise UnexpectedModelBehavior('tiebreak unavailable')

        result = await Agent(
            _outer_agent_model('Finish'),
            capabilities=[CDPBrowser(driver=CDPDriver(FunctionModel(flaky_tiebreak), max_steps=1))],
        ).run('go')
        report = _drive_report(result)
        assert 'Clicked button "Save"' in report
        assert 'tiebreak' not in report

    async def test_drive_refuses_malformed_url(self, chrome: FakeChrome) -> None:
        calls = 0

        def bad_url_outer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(parts=[ToolCallPart(tool_name='drive', args={'goal': 'Open', 'url': 'http://['})])
            return ModelResponse(parts=[TextPart(content='refused')])

        res = await Agent(
            FunctionModel(bad_url_outer),
            capabilities=[CDPBrowser(driver=_choice_model(['done']))],
        ).run('go')
        returns = [p.content for m in res.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
        assert returns == ["'http://[' is not a valid URL"]

    async def test_drive_declines_prompt_dialog_and_submits_text(self, chrome: FakeChrome) -> None:
        chrome.mouse_dialog = 'prompt'

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                snap = _base_snapshot(
                    elements=[
                        {'id': 1, 'role': 'button', 'label': 'Ask'},
                        {'id': 2, 'role': 'textbox', 'label': 'Search', 'editable': True},
                    ],
                )
                snap['banner'] = {
                    'id': 1,
                    'role': 'dialog',
                    'text': 'Cookies',
                    'actions': [{'id': 1, 'label': 'Accept'}],
                }
                return snap
            if op == 'locate':
                return {'x': 10.0, 'y': 10.0}
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Done'}

        chrome.driver_op_handler = handle_op
        step = 0

        def prompt_and_submit(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            tool = info.output_tools[0]
            if step == 1:
                return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={'response': 'click_1'})])
            if step == 2:
                return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={'response': 'type_2'})])
            return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={'response': 'done'})])

        res2 = await Agent(
            _outer_agent_model('Ask and search'),
            capabilities=[
                CDPBrowser(
                    driver=CDPDriver(
                        FunctionModel(prompt_and_submit), text_model=_text_entry_model('shoes', press_enter=True)
                    )
                )
            ],
        ).run('go')
        report = _drive_report(res2)
        assert 'status: done' in report
        assert 'Typed \'shoes\' into "Search" + Enter' in report
        assert any(m == 'Page.handleJavaScriptDialog' and p == {'accept': False} for _, m, p in chrome.received)
