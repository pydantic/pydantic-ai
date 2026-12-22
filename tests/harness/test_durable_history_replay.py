"""Every recorded Temporal history in `tests/harness/durable_histories` must replay on the current code.

A workflow that is in flight when its workers are upgraded replays the history an earlier release recorded, so a change
to the activities a capability case's run schedules, or their order, breaks it. `DurableSteps` pins the names the
current code records; this replays what releases actually recorded: `durable_histories/temporal/<release>/<case>.json`,
written by `tests/harness/record_durable_histories.py` from a checkout of that release. A `Replayer` replays each with
the case's agent built from the current code, with no dev server, and a nondeterminism error fails it.
`agent_docs/capability-conformance.md` ("Durable execution") says what a failure means and how to refresh the corpus.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from ..append_only import skip_unless_installed
from ._contracts import CASES

pytest.importorskip('temporalio')

from temporalio.client import WorkflowHistory
from temporalio.worker import Replayer

from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
from pydantic_ai.exceptions import UserError

from ._temporal_cases import AGENTS, RUNNER, ReplayedCaseWorkflow, case_agent, history_case_directory

HISTORIES = Path(__file__).parent / 'durable_histories' / 'temporal'

pytestmark = [
    # A workspace case's history records the directory it was built in, `HISTORY_CASES_DIRECTORY`, as on Linux.
    pytest.mark.skipif(sys.platform != 'linux', reason='the histories record Linux paths'),
    # `WorkflowHistory.from_json` parses the payloads' standard Base64 with `protobuf`'s URL-safe decoder, which
    # Python 3.15 warns about; it decodes them the same.
    pytest.mark.filterwarnings('ignore:invalid character .* in URL-safe Base64 data:FutureWarning'),
]


@pytest.mark.parametrize('name', sorted({path.stem for path in HISTORIES.glob('*/*.json')}))
async def test_recorded_histories_replay_on_the_current_code(name: str) -> None:
    assert name in CASES, f'a release recorded a history for `{name}`, which is no longer a case: keep its case'
    skip_unless_installed(name, CASES[name].requires)
    assert CASES[name].calls is not None, (
        f'a release recorded a history for `{name}`, which no longer makes calls: keep its calls '
        '(agent_docs/capability-conformance.md, "Durable execution")'
    )
    try:
        agent = case_agent(name, history_case_directory(name))
    # Only a regression in a recorded case gets here.
    except UserError as error:  # pragma: no cover
        pytest.fail(
            f'a release recorded a history for `{name}`, whose agent Temporal now refuses, so its workflows in '
            f'flight across an upgrade fail (agent_docs/capability-conformance.md, "Durable execution"): {error}'
        )
    AGENTS[name] = agent
    replayer = Replayer(
        workflows=[ReplayedCaseWorkflow], plugins=[PydanticAIPlugin(), AgentPlugin(agent)], workflow_runner=RUNNER
    )
    try:
        replays = {
            path.parent.name: await replayer.replay_workflow(
                WorkflowHistory.from_json(name, path.read_text()), raise_on_replay_failure=False
            )
            for path in sorted(HISTORIES.glob(f'*/{name}.json'))
        }
    finally:
        del AGENTS[name]
    failures = [f'{release}: {replay.replay_failure!r}' for release, replay in replays.items() if replay.replay_failure]
    assert not failures, (
        f'`{name}` as these releases recorded it no longer replays, so its workflows in flight across an upgrade fail '
        '(agent_docs/capability-conformance.md, "Durable execution"):\n' + '\n'.join(failures)
    )
