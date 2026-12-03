"""`drive` against a real decision model, recorded, so the probabilities its tiebreak reads come from TypeSafe's Jev.

Every other `drive` test fakes the decision model's `provider_details`. This one pins the layout a real decision model
reports for a `Choices` output, which is what `extract_probabilities` reads. Chrome stays `FakeChrome`.
"""

from __future__ import annotations

import json

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.cdp_browser import CDPBrowser, CDPDriver
from tests.conftest import try_import
from tests.harness.cdp_browser._driver_helpers import base_snapshot, drive_report, outer_agent_model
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
        [prompt] = [p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)]
        assert isinstance(prompt, str)
        offered.append(sorted(json.loads(prompt)['options']))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'click_2'})])

    jev = TypeSafeModel('jev-latest', provider=TypeSafeProvider(api_key=typesafe_api_key))
    # Bars at 1 send any pick Jev splits between two or more choices to the tiebreak.
    driver = CDPDriver(
        jev, tiebreak_model=FunctionModel(tiebreak), tiebreak_below=1.0, tiebreak_margin=1.0, max_steps=1
    )
    report = drive_report(
        await Agent(outer_agent_model('Click Continue'), capabilities=[CDPBrowser(driver=driver)]).run('go')
    )
    assert offered == [['click_1', 'click_2']]
    assert 'Clicked button "Continue" [tiebreak]' in report
