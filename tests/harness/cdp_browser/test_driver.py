"""Tests for the decision-model browser driver (`CDPDriver` / `browser_drive` tool) on `CDPBrowser`.

No VCR cassettes are recorded here: Chrome is driven over a local websocket (`FakeChrome`), so no
external LLM provider requests are made.
"""

from __future__ import annotations

import pytest

from pydantic_ai import Agent, UsageLimits
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.cdp_browser import CDPBrowser, CDPDriver, _driver as driver_module
from pydantic_ai_harness.cdp_browser._driver_actions import strip_url_query
from tests.harness.cdp_browser._driver_helpers import (
    base_snapshot,
    choice_model,
    drive_report,
    outer_agent_model,
    text_entry_model,
)
from tests.harness.cdp_browser._fake_chrome import FakeChrome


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
        assert 'browser_drive' not in seen_instructions[0]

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
            assert seen_tools == ['browser_cdp', 'browser_drive']
            assert seen_instructions[0] is not None
            assert 'browser_drive' in seen_instructions[0]

    async def test_from_spec_accepts_driver_string(self, chrome: FakeChrome) -> None:
        _ = chrome
        seen_tools: list[str] = []

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_tools.extend(t.name for t in info.function_tools)
            return ModelResponse(parts=[TextPart(content='ok')])

        cap: CDPBrowser[None] = CDPBrowser.from_spec(driver='system-one:nimble')
        await Agent(FunctionModel(model), capabilities=[cap]).run('go')
        assert seen_tools == ['browser_cdp', 'browser_drive']

    async def test_from_spec_accepts_overlay(self, chrome: FakeChrome) -> None:
        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart(content='ok')])

        cap: CDPBrowser[None] = CDPBrowser.from_spec(headless=False, overlay=True)
        await Agent(FunctionModel(model), capabilities=[cap]).run('go')
        assert any(
            m == 'Page.addScriptToEvaluateOnNewDocument' and '__agentOverlay' in str(p.get('source', ''))
            for _, m, p in chrome.received
        )

    async def test_drive_click_and_done(self, chrome: FakeChrome) -> None:
        clicked = False

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            nonlocal clicked
            if op == 'snapshot':
                if not clicked:
                    return base_snapshot(
                        text='Click the button',
                        elements=[{'id': 1, 'role': 'button', 'label': 'Continue'}],
                    )
                return base_snapshot(url='https://example.com/next', title='Next', text='All done!')
            if op == 'locate':
                clicked = True
                return {'x': 120.0, 'y': 240.0}
            return {'url': 'https://example.com/next', 'title': 'Next', 'text': 'All done!'}

        chrome.driver_op_handler = handle_op
        driver_model = choice_model(['click_1', 'done'])
        agent = Agent(
            outer_agent_model('Click Continue', url='https://example.com/'),
            capabilities=[CDPBrowser(driver=driver_model)],
        )
        result = await agent.run('go')
        report = drive_report(result)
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
                return base_snapshot(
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
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Results'}

        chrome.driver_op_handler = handle_op
        driver_cfg = CDPDriver(
            model=choice_model(['type_1', 'select_2_0', 'scroll_down', 'done']),
            text_model=text_entry_model('pydantic ai', press_enter=True),
        )
        agent = Agent(outer_agent_model('Search for pydantic ai'), capabilities=[CDPBrowser(driver=driver_cfg)])
        result = await agent.run('go')
        report = drive_report(result)
        assert 'status: done' in report
        assert 'Typed \'pydantic ai\' into "Search" + Enter' in report
        assert 'Selected "United States" in "Country"' in report
        assert 'Scrolled down' in report
        inserted = [p for _, m, p in chrome.received if m == 'Input.insertText']
        assert inserted == [{'text': 'pydantic ai'}]

    async def test_drive_reports_decision_model_error(self, chrome: FakeChrome) -> None:
        chrome.driver_op_handler = lambda op, element_id, value: (
            base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Save'}]) if op == 'snapshot' else {}
        )

        def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('bad key')

        result = await Agent(
            outer_agent_model('Save'), capabilities=[CDPBrowser(driver=CDPDriver(FunctionModel(broken)))]
        ).run('go')
        report = drive_report(result)
        assert 'status: error' in report
        assert 'Driver model error: UnexpectedModelBehavior: bad key' in report

    async def test_drive_reports_text_model_error(self, chrome: FakeChrome) -> None:
        chrome.driver_op_handler = lambda op, element_id, value: (
            base_snapshot(elements=[{'id': 1, 'role': 'textbox', 'label': 'Search', 'editable': True}])
            if op == 'snapshot'
            else {}
        )

        def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('no text')

        driver = CDPDriver(model=choice_model(['type_1']), text_model=FunctionModel(broken))
        result = await Agent(outer_agent_model('Search'), capabilities=[CDPBrowser(driver=driver)]).run('go')
        report = drive_report(result)
        assert 'status: error' in report
        assert 'Text model error: UnexpectedModelBehavior: no text' in report

    async def test_drive_tiebreak_when_uncertain(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return base_snapshot(
                    elements=[
                        {'id': 1, 'role': 'button', 'label': 'Option A'},
                        {'id': 2, 'role': 'button', 'label': 'Option B'},
                    ]
                )
            if op == 'locate':
                assert element_id == 2  # tiebreak overrode click_1 -> click_2
                return {'x': 10.0, 'y': 20.0}
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Picked B'}

        chrome.driver_op_handler = handle_op
        driver_cfg = CDPDriver(
            model=choice_model(
                ['click_1', 'done'],
                probabilities=[{'click_1': 0.45, 'click_2': 0.40, 'done': 0.15}, {'done': 0.95, 'click_1': 0.05}],
            ),
            tiebreak_model=choice_model(['click_2']),
        )
        agent = Agent(outer_agent_model('Pick Option B'), capabilities=[CDPBrowser(driver=driver_cfg)])
        result = await agent.run('go')
        report = drive_report(result)
        assert 'status: done' in report
        assert 'Clicked button "Option B" [tiebreak]' in report

    async def test_drive_dismisses_consent_banner(self, chrome: FakeChrome, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(driver_module, 'CONSENT_PAUSE_SECONDS', 0)
        dismissed = False

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            nonlocal dismissed
            if op == 'snapshot':
                return base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Buy'}])
            if op == 'locate':
                if not dismissed:
                    return {'error': 'covered', 'detail': 'covered by banner', 'consent': True}
                return {'x': 80.0, 'y': 90.0}
            if op == 'consent':
                dismissed = True
                return {'x': 200.0, 'y': 300.0, 'label': 'Reject all'}
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Bought'}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            outer_agent_model('Click Buy'),
            capabilities=[CDPBrowser(driver=choice_model(['click_1', 'done']))],
        )
        result = await agent.run('go')
        report = drive_report(result)
        assert 'status: done' in report
        assert 'Dismissed cookie banner (Reject all)' in report
        assert 'Clicked button "Buy"' in report

    async def test_drive_stops_on_repeat_loop(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Dead'}])
            if op == 'locate':
                return {'x': 10.0, 'y': 10.0}
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Unchanged'}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            outer_agent_model('Click Dead'),
            capabilities=[CDPBrowser(driver=choice_model(['click_1']))],
        )
        result = await agent.run('go')
        report = drive_report(result)
        assert 'status: stuck' in report
        assert 'repeated' in report

    async def test_scrolling_an_unchanged_page_again_is_not_a_repeat(self, chrome: FakeChrome) -> None:
        # Scrolling doesn't change the snapshot's text or controls, so the same scroll looks like no progress; it is
        # exempt, since scrolling on to read more is how a long page is read.
        chrome.driver_op_handler = lambda op, element_id, value: (
            {**base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'More'}]), 'canScrollDown': True}
            if op == 'snapshot'
            else {}
        )
        agent = Agent(
            outer_agent_model('Read it all'),
            capabilities=[CDPBrowser(driver=choice_model(['scroll_down', 'scroll_down', 'scroll_down', 'done']))],
        )
        report = drive_report(await agent.run('go'))
        assert report.count('Scrolled down') == 3
        assert 'status: done' in report

    async def test_drive_respects_max_steps(self, chrome: FakeChrome) -> None:
        counter = 0

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            nonlocal counter
            if op == 'snapshot':
                counter += 1
                return base_snapshot(
                    text=f'Page {counter}',
                    elements=[{'id': 1, 'role': 'button', 'label': 'Next'}],
                )
            if op == 'locate':
                return {'x': 10.0, 'y': 10.0}
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'End'}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            outer_agent_model('Keep clicking', max_steps=2),
            capabilities=[CDPBrowser(driver=choice_model(['click_1']))],
        )
        result = await agent.run('go')
        report = drive_report(result)
        assert 'status: max_steps' in report
        assert 'Reached max_steps (2)' in report

    async def test_the_model_cannot_raise_the_configured_step_limit(self, chrome: FakeChrome) -> None:
        chrome.driver_op_handler = lambda op, element_id, value: (
            base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'More'}], text=f'{len(chrome.received)}')
            if op == 'snapshot'
            else {'x': 5.0, 'y': 5.0}
        )
        agent = Agent(
            outer_agent_model('Keep clicking', max_steps=10),
            capabilities=[CDPBrowser(driver=CDPDriver(choice_model(['click_1']), max_steps=2))],
        )
        report = drive_report(await agent.run('go'))
        assert 'Reached max_steps (2)' in report

    async def test_drive_refuses_disallowed_url(self, chrome: FakeChrome) -> None:
        called = False

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal called
            if not called:
                called = True
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='browser_drive', args={'goal': 'open', 'url': 'file:///etc/passwd'})]
                )
            return ModelResponse(parts=[TextPart(content='blocked')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[CDPBrowser(driver=choice_model(['done']))],
        )
        result = await agent.run('go')
        returns = [p.content for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
        assert returns == ["Only http and https URLs can be opened, got 'file:///etc/passwd'"]

    async def test_drive_answers_js_dialogs(self, chrome: FakeChrome) -> None:
        dialog_sent = False
        chrome.mouse_dialog = 'confirm'

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Delete'}])
            if op == 'locate':
                return {'x': 10.0, 'y': 10.0}
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Deleted'}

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
            outer_agent_model('Delete item'),
            capabilities=[CDPBrowser(driver=FunctionModel(dialog_model))],
        )
        result = await agent.run('go')
        assert 'status: done' in drive_report(result)
        assert any(m == 'Page.handleJavaScriptDialog' and p == {'accept': True} for _, m, p in chrome.received)

    async def test_overlay_is_opt_in(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            return base_snapshot() if op == 'snapshot' else {}

        chrome.driver_op_handler = handle_op
        # A headed browser gets no overlay unless asked for, as before `overlay` existed.
        await Agent(
            outer_agent_model('Check'),
            capabilities=[CDPBrowser(headless=False, driver=choice_model(['done']))],
        ).run('go')
        assert not any(
            m == 'Page.addScriptToEvaluateOnNewDocument' and '__agentOverlay' in str(p.get('source', ''))
            for _, m, p in chrome.received
        )

        # `overlay=True` installs it.
        chrome.received.clear()
        await Agent(
            outer_agent_model('Check'),
            capabilities=[CDPBrowser(headless=False, overlay=True, driver=choice_model(['done']))],
        ).run('go')
        assert any(
            m == 'Page.addScriptToEvaluateOnNewDocument' and '__agentOverlay' in str(p.get('source', ''))
            for _, m, p in chrome.received
        )

    async def test_drive_stops_when_request_limit_exhausted(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            return base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Go'}]) if op == 'snapshot' else {}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            outer_agent_model('Click Go'),
            capabilities=[CDPBrowser(driver=choice_model(['click_1', 'done']))],
        )
        # 1 request for outer tool call, 1 reserved for outer reply => 0 left for driver.
        result = await agent.run('go', usage_limits=UsageLimits(request_limit=2))
        report = drive_report(result)
        assert 'status: stuck' in report
        assert 'no request budget left' in report

    async def test_drive_selects_scrolls_presses_enter_then_gives_up(self, chrome: FakeChrome) -> None:
        ops: list[tuple[str, int | None, str | None]] = []

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            ops.append((op, element_id, value))
            if op == 'snapshot':
                return base_snapshot(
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
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Done'}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            outer_agent_model('Select UK, scroll, press enter, then stuck'),
            capabilities=[
                CDPBrowser(
                    headless=False,
                    overlay=True,
                    driver=choice_model(['select_1_0', 'scroll_down', 'scroll_up', 'press_enter', 'stuck']),
                )
            ],
        )
        report = drive_report(await agent.run('go'))
        assert (
            'steps (4):\n  - Selected "UK" in "Country"\n  - Scrolled down\n  - Scrolled up\n  - Pressed Enter\n'
            in report
        )
        assert 'status: stuck' in report
        assert 'detail: The driver determined the goal cannot be completed from this page.' in report
        assert ('select', 1, 'uk') in ops
        assert [(op, element_id) for op, element_id, _ in ops if op == 'scroll'] == [('scroll', 1), ('scroll', -1)]
        keys = [(p['type'], p['key']) for _, m, p in chrome.received if m == 'Input.dispatchKeyEvent']
        assert keys == [('keyDown', 'Enter'), ('keyUp', 'Enter')]

    async def test_tiebreak_error_falls_back_to_top_choice(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Save'}])
            return {'x': 10.0, 'y': 10.0} if op == 'locate' else {}

        chrome.driver_op_handler = handle_op
        tiebreak_calls = 0

        def broken_tiebreak(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal tiebreak_calls
            tiebreak_calls += 1
            raise UnexpectedModelBehavior('tiebreak unavailable')

        unsure = choice_model(['click_1'], probabilities=[{'click_1': 0.4, 'done': 0.35}])
        result = await Agent(
            outer_agent_model('Finish'),
            capabilities=[
                CDPBrowser(driver=CDPDriver(unsure, tiebreak_model=FunctionModel(broken_tiebreak), max_steps=1))
            ],
        ).run('go')
        report = drive_report(result)
        assert tiebreak_calls == 1
        assert 'Clicked button "Save"' in report
        assert 'tiebreak' not in report

    async def test_drive_refuses_malformed_url(self, chrome: FakeChrome) -> None:
        calls = 0

        def bad_url_outer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='browser_drive', args={'goal': 'Open', 'url': 'http://['})]
                )
            return ModelResponse(parts=[TextPart(content='refused')])

        res = await Agent(
            FunctionModel(bad_url_outer),
            capabilities=[CDPBrowser(driver=choice_model(['done']))],
        ).run('go')
        returns = [p.content for m in res.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
        assert returns == ["'http://[' is not a valid URL"]

    async def test_drive_declines_prompt_dialog_and_submits_text(self, chrome: FakeChrome) -> None:
        chrome.mouse_dialog = 'prompt'

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                snap = base_snapshot(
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
            outer_agent_model('Ask and search'),
            capabilities=[
                CDPBrowser(
                    driver=CDPDriver(
                        FunctionModel(prompt_and_submit), text_model=text_entry_model('shoes', press_enter=True)
                    )
                )
            ],
        ).run('go')
        report = drive_report(res2)
        assert 'status: done' in report
        assert 'Typed \'shoes\' into "Search" + Enter' in report
        assert any(m == 'Page.handleJavaScriptDialog' and p == {'accept': False} for _, m, p in chrome.received)

    async def test_drive_stops_for_input_when_cookie_banner_only_offers_accept(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return base_snapshot(elements=[{'id': 1, 'role': 'button', 'label': 'Buy'}])
            if op == 'locate':
                return {'error': 'covered', 'detail': 'covered by banner', 'consent': True}
            if op == 'consent':
                return {'acceptOnly': True, 'label': 'Accept all'}
            return {'url': 'https://example.com/', 'title': 'Example', 'text': 'Banner still up'}

        chrome.driver_op_handler = handle_op
        agent = Agent(
            outer_agent_model('Click Buy'),
            capabilities=[CDPBrowser(driver=choice_model(['click_1', 'done']))],
        )
        report = drive_report(await agent.run('go'))
        assert 'status: stuck' in report
        assert 'Accept all' in report
        assert 'Dismissed cookie banner' not in report
        assert not [m for _, m, _ in chrome.received if m == 'Input.dispatchMouseEvent']

    async def test_drive_strips_url_query_and_fragment_from_model_facing_text(self, chrome: FakeChrome) -> None:
        secret_url = 'https://example.com/callback?token=secret123#access_token=frag456'

        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return base_snapshot(url=secret_url, title='Callback', text='Signed in')
            return {'url': secret_url, 'title': 'Callback', 'text': 'Signed in'}

        chrome.driver_op_handler = handle_op
        seen_prompts: list[str] = []

        def decide(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_prompts.append(str(messages))
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'done'})])

        agent = Agent(
            outer_agent_model('Check login', url=secret_url),
            capabilities=[CDPBrowser(driver=CDPDriver(FunctionModel(decide)))],
        )
        report = drive_report(await agent.run('go'))
        nav_urls = [p.get('url') for _, m, p in chrome.received if m == 'Page.navigate']
        assert nav_urls == [secret_url]
        assert seen_prompts and 'https://example.com/callback' in seen_prompts[0]
        assert 'secret123' not in seen_prompts[0]
        assert 'frag456' not in seen_prompts[0]
        assert 'url: https://example.com/callback' in report
        assert 'Navigated to https://example.com/callback' in report
        assert 'secret123' not in report
        assert 'frag456' not in report

    async def test_drive_strips_url_query_in_navigation_error(self, chrome: FakeChrome) -> None:
        secret_url = 'https://example.com/auth?code=topsecret#frag'
        chrome.driver_op_handler = lambda op, element_id, value: base_snapshot() if op == 'snapshot' else {}
        chrome.redirects = {secret_url: 'http://10.0.0.1/'}
        agent = Agent(
            outer_agent_model('Open auth', url=secret_url),
            capabilities=[CDPBrowser(driver=CDPDriver(choice_model(['done'])))],
        )
        report = drive_report(await agent.run('go'))
        assert 'status: error' in report
        assert 'Navigation to https://example.com/auth failed: net::ERR_BLOCKED_BY_CLIENT' in report
        assert 'topsecret' not in report
        assert 'frag' not in report

    async def test_drive_hides_secret_one_time_code_in_history(self, chrome: FakeChrome) -> None:
        def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
            if op == 'snapshot':
                return base_snapshot(
                    elements=[
                        {
                            'id': 1,
                            'role': 'textbox',
                            'label': 'Verification code',
                            'editable': True,
                            'secret': True,
                            'value': '(filled, hidden)',
                        }
                    ]
                )
            if op == 'locate':
                return {'x': 20.0, 'y': 30.0}
            return {'url': 'https://example.com/verify', 'title': 'Verify', 'text': 'Done'}

        chrome.driver_op_handler = handle_op
        driver_cfg = CDPDriver(
            model=choice_model(['type_1', 'done']),
            text_model=text_entry_model('987654'),
        )
        report = drive_report(
            await Agent(outer_agent_model('Enter code'), capabilities=[CDPBrowser(driver=driver_cfg)]).run('go')
        )
        assert 'status: done' in report
        assert 'Typed (hidden) into "Verification code"' in report
        assert '987654' not in report


@pytest.mark.parametrize(
    ('raw', 'expected'),
    [
        ('https://example.com/path?token=abc#frag', 'https://example.com/path'),
        ('https://example.com/path?token=abc', 'https://example.com/path'),
        ('https://example.com/path#frag', 'https://example.com/path'),
        ('https://example.com/path?', 'https://example.com/path'),
        ('https://example.com/path#', 'https://example.com/path'),
        ('https://example.com/path', 'https://example.com/path'),
        ('about:blank', 'about:blank'),
        ('', ''),
        ('http://[?secret=1#frag', 'http://['),
    ],
)
def test_strip_url_query(raw: str, expected: str) -> None:
    assert strip_url_query(raw) == expected
