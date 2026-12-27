"""`browser_drive` against a recorded decision model, so the probabilities the tiebreak reads come from TypeSafe's Jev.

Every other `browser_drive` test fakes the decision model's `provider_details`. This one pins the layout a real
decision model reports for a `Choices` output, which is what `extract_probabilities` reads, as `jev-latest` answered
it when it resolved to `jev-1.14.0`. Chrome stays `FakeChrome`.

The cassette plays back on method and URI, and its recorded request predates the choices naming elements by number
(`Click element 1`) with the page's labels in the state's `elements`; re-recording it is tracked in
https://github.com/pydantic/pydantic-ai/issues/19577.
"""

from __future__ import annotations

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.cdp_browser import CDPBrowser, CDPDriver
from tests.conftest import try_import
from tests.harness.cdp_browser._driver_helpers import base_snapshot, drive_report, outer_agent_model, page_state
from tests.harness.cdp_browser._fake_chrome import FakeChrome

with try_import() as imports_successful:
    from pydantic_ai.models.typesafe import TypeSafeModel
    from pydantic_ai.providers.typesafe import TypeSafeProvider

pytestmark = [
    pytest.mark.vcr,
    pytest.mark.skipif(not imports_successful(), reason='typesafe-sdk not installed'),
]


async def test_a_split_pick_from_jev_goes_to_the_tiebreak(
    allow_model_requests: None, typesafe_api_key: str, chrome: FakeChrome
) -> None:
    twins: list[dict[str, object]] = [
        {'id': 1, 'role': 'button', 'label': 'Continue'},
        {'id': 2, 'role': 'button', 'label': 'Continue'},
    ]

    def handle_op(op: str, element_id: int | None, value: str | None) -> dict[str, object]:
        if op == 'snapshot':
            return base_snapshot(text='Two buttons that do the same thing.', elements=twins)
        return {'x': 5.0, 'y': 5.0} if op == 'locate' else {}

    chrome.driver_op_handler = handle_op
    offered: list[list[str]] = []

    def tiebreak(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append(sorted(page_state(messages).value['options']))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'click_2'})])

    jev = _Recorded(TypeSafeModel('jev-latest', provider=TypeSafeProvider(api_key=typesafe_api_key)))
    # Bars at 1 send any pick Jev splits between two or more choices to the tiebreak.
    driver = CDPDriver(
        jev, tiebreak_model=FunctionModel(tiebreak), tiebreak_below=1.0, tiebreak_margin=1.0, max_steps=1
    )
    report = drive_report(
        await Agent(outer_agent_model('Click Continue'), capabilities=[CDPBrowser(driver=driver)]).run('go')
    )
    assert offered == [['click_1', 'click_2']]
    assert 'Clicked button "Continue" [tiebreak]' in report
    [answer] = jev.responses
    assert answer.model_name == snapshot('jev-1.14.0')
    assert answer.provider_details is not None
    assert answer.provider_details['probabilities'] == snapshot(
        {'response': {'click_1': 0.73, 'click_2': 0.25, 'done': 0.0, 'stuck': 0.02}}
    )


class _Recorded(WrapperModel):
    """Keeps each response of the wrapped model, so the test can check what the recorded decision model answered."""

    def __init__(self, wrapped: Model) -> None:
        super().__init__(wrapped)
        self.responses: list[ModelResponse] = []

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await super().request(messages, model_settings, model_request_parameters)
        self.responses.append(response)
        return response
