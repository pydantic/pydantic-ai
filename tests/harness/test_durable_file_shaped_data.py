"""`FunctionToolset.returns_file_shaped_data` under each engine still pending `DurableEngineSuite`.

A function tool returns plain dicts shaped like serialized file parts, `FILE_SHAPED_DATA`. Under every engine the
result comes back from the engine's durable unit as the same data it is in process: the model's request after the
call holds it unchanged, with no file part in it, and no file is downloaded. Where the engine's harness can replay the
run from its record, the replayed run's messages are checked the same way.

`TestDBOS` and `TestTemporal` run the scenario with the rest of the suite. Hatchet's is in
`tests/durable_exec/test_hatchet.py`, with that engine's harness. Each engine's support table lists the cell.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec.conformance import Support
from pydantic_ai.messages import ImageUrl, ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models import download_item

from ..capability_cases import (
    FILE_SHAPED_DATA_KEPT,
    Engine,
    Scenario,
    engine_table,
    file_shaped_data_model,
    file_shaped_data_tool,
    file_shaped_data_verdict,
    refusing_file_downloads,
)
from ..conftest import try_import

with try_import() as prefect_imports:
    from prefect import flow

    from pydantic_ai.durable_exec.prefect import PrefectDurability

with try_import() as aws_lambda_imports:
    import aws_durable_execution_sdk_python  # noqa: F401  # pyright: ignore[reportUnusedImport]

    from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable

    from .aws_lambda.conftest import FakeDurableContext

with try_import() as absurd_imports:
    import absurd_sdk

    from pydantic_ai_harness.absurd import AbsurdDurability

    from .absurd._task import reenter_running_task, running_task_context

    # The engine's fixtures, imported so pytest finds them outside their own directory: `absurd` and what it needs.
    from .absurd.conftest import absurd, async_conn, db_dsn, queue_name  # noqa: F401  # pyright: ignore[reportUnusedImport]

with try_import() as pgtask_imports:
    import pgtask  # noqa: F401  # pyright: ignore[reportUnusedImport]

    from pydantic_ai_harness.pgtask import PGTaskDurability

    from .pgtask._task import PGTaskDatabase, run_in_task

    # The engine's fixtures, imported so pytest finds them outside their own directory: `pgtask_db` and what it needs.
    from .pgtask.conftest import pgtask_db, pgtask_dsn  # noqa: F401  # pyright: ignore[reportUnusedImport]

with try_import() as azure_imports:
    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability

    # The engine's fixture, imported so pytest finds it outside its own directory.
    from .azure_durable_task.conftest import durable_worker  # noqa: F401  # pyright: ignore[reportUnusedImport]
    from .azure_durable_task.worker import InMemoryWorker, registered_agent, run_agent

with try_import() as render_imports:
    from render.workflows import Workflows

    from pydantic_ai_harness import RenderWorkflows

    from .render.conftest import RecordingTaskContext, run_agent_in_task


SCENARIO: Scenario = 'FunctionToolset.returns_file_shaped_data'


@pytest.fixture(autouse=True)
def no_file_downloads() -> Iterator[None]:
    """Any attempt to download a file fails the test."""
    with refusing_file_downloads() as attempted:
        yield
    assert attempted == []


def _agent(durability: AbstractCapability[None] | None) -> Agent[None, str]:
    return Agent(
        file_shaped_data_model(),
        name=f'file_shaped_data_{uuid.uuid4().hex[:8]}',
        deps_type=type(None),
        toolsets=[file_shaped_data_tool()],
        capabilities=[] if durability is None else [durability],
    )


def _assert_kept(engine: Engine, verdicts: Sequence[str]) -> None:
    """The engine's table declares the cell `supported`, and every run's data came back unchanged."""
    assert engine_table(engine).support.get(SCENARIO) == Support('supported')
    assert verdicts and list(verdicts) == [FILE_SHAPED_DATA_KEPT] * len(verdicts)


def test_the_verdict_names_a_file_part() -> None:
    """A request holding a file part, however deep in a tool's result, gets a verdict naming it.

    It checks the scenario's own helper, with no provider exchange to record, so it isn't a VCR test.
    """
    image = ImageUrl('https://files.example.test/chart.png')
    messages: list[ModelMessage] = [
        ModelRequest(parts=[ToolReturnPart('work', {'files': (image,)}, tool_call_id='work-call')])
    ]
    verdict = file_shaped_data_verdict(messages)
    assert verdict != FILE_SHAPED_DATA_KEPT
    assert repr(image) in verdict


async def test_a_download_is_refused_and_recorded() -> None:
    """`refusing_file_downloads` stops a file download at the transport and records its URL.

    It checks the scenario's own helper, whose transport answers no request, so it isn't a VCR test.
    """
    with refusing_file_downloads() as attempted, pytest.raises(AssertionError, match='no file may be downloaded'):
        await download_item(ImageUrl('https://files.example.test/chart.png'), data_format='bytes')
    assert attempted == ['https://files.example.test/chart.png']


async def test_in_process() -> None:
    """The bar the engines are held to: without durable execution, the tool's data reaches the model unchanged."""
    result = await _agent(None).run('go')
    assert result.output == FILE_SHAPED_DATA_KEPT
    assert file_shaped_data_verdict(result.all_messages()) == FILE_SHAPED_DATA_KEPT


@pytest.mark.xdist_group(name='prefect')
@pytest.mark.skipif(not prefect_imports(), reason='prefect not installed')
async def test_prefect(prefect_test_server: None) -> None:
    agent = _agent(PrefectDurability[None]())

    @flow
    async def run_flow() -> list[str]:
        result = await agent.run('go')
        return [result.output, file_shaped_data_verdict(result.all_messages())]

    _assert_kept('prefect', await run_flow())


@pytest.mark.skipif(not aws_lambda_imports(), reason='aws-durable-execution-sdk-python not installed')
def test_aws_lambda() -> None:
    """The replay serves the tool's result from the journal the first run wrote."""
    agent = _agent(AWSLambdaDurability[None]())
    context = FakeDurableContext()
    first = run_durable(lambda: agent.run('go'), context=context)
    replayed = run_durable(lambda: agent.run('go'), context=FakeDurableContext(journal=context.operations))
    _assert_kept(
        'aws_lambda',
        [
            first.output,
            file_shaped_data_verdict(first.all_messages()),
            file_shaped_data_verdict(replayed.all_messages()),
        ],
    )


@pytest.mark.skipif(not absurd_imports(), reason='absurd-sdk not installed')
async def test_absurd(absurd: absurd_sdk.AsyncAbsurd) -> None:
    """The retry serves the tool's result from the checkpoint the first run stored."""
    agent = _agent(AbsurdDurability[None]())
    async with running_task_context(absurd) as context:
        first = await agent.run('go')
    async with reenter_running_task(absurd, context.task_id):
        replayed = await agent.run('go')
    _assert_kept(
        'absurd',
        [
            first.output,
            file_shaped_data_verdict(first.all_messages()),
            file_shaped_data_verdict(replayed.all_messages()),
        ],
    )


@pytest.mark.skipif(not pgtask_imports(), reason='pgtask not installed')
async def test_pgtask(pgtask_db: PGTaskDatabase) -> None:
    """The second attempt serves the tool's result from the checkpoint the first one stored."""
    agent = _agent(PGTaskDurability[None]())
    verdicts: list[str] = []

    async def body(attempt: int) -> None:
        result = await agent.run('go')
        verdicts.extend([result.output, file_shaped_data_verdict(result.all_messages())])

    await run_in_task(pgtask_db, body, attempts=2)
    _assert_kept('pgtask', verdicts)


@pytest.mark.skipif(not azure_imports(), reason='durabletask not installed')
def test_azure_durable_task(durable_worker: InMemoryWorker) -> None:
    """The orchestrator replays its history after each activity, so the result it sees is the recorded one."""
    agent = _agent(AzureDurableTaskDurability[None]())
    with registered_agent(durable_worker, agent):
        result = run_agent(durable_worker, agent, 'go', deps=None)
    _assert_kept('azure_durable_task', [result.output, file_shaped_data_verdict(result.all_messages())])


@pytest.mark.skipif(not render_imports(), reason='render not installed')
async def test_render() -> None:
    runtime = RenderWorkflows[None](Workflows())
    output = await run_agent_in_task(_agent(runtime), runtime, RecordingTaskContext())
    _assert_kept('render', [output])
