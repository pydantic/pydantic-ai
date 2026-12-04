"""Record the Temporal history of each capability case's calls, for `test_durable_history_replay.py` to replay.

A release's histories are what its workflows recorded, so record them with that release's code and cases: run this
from a checkout of the release tag, with its own environment, and write into `main`'s corpus:

    git worktree add --detach /tmp/release v2.78.0 && cd /tmp/release
    uv run python -m tests.harness.record_durable_histories \\
        --out <main checkout>/tests/harness/durable_histories/temporal/v2.78.0

It runs every public case with `calls` whose optional dependency is installed, one per response as D1 does, on one
local dev server, and writes `<case>.json` for each that completes. A case Temporal refuses or that fails is reported
and skipped, as D1 exempts it. `--case` records only the cases it names.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

from temporalio.client import Client, WorkflowFailureError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
from pydantic_ai.exceptions import UserError
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.temporal_utils import temporal_dev_server_cache_dir

from ._contracts import CASES, PUBLIC
from ._temporal_cases import AGENTS, RUNNER, TASK_QUEUE, CaseWorkflow, case_agent, history_case_directory

IDENTITY = 'record-durable-histories'
"""The client and worker identity the histories record, in place of the default `<pid>@<host>`."""


async def record(out: Path, names: Sequence[str]) -> dict[str, str]:
    """Record the history of each case in `names` into `out`; return why each case that wasn't recorded wasn't."""
    out.mkdir(parents=True, exist_ok=True)
    skipped: dict[str, str] = {}
    for name in names:
        try:
            AGENTS[name] = case_agent(name, history_case_directory(name))
        except UserError as error:
            skipped[name] = f'Temporal refuses the agent: {error}'
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(
            env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()], identity=IDENTITY
        )
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[CaseWorkflow],
            plugins=[AgentPlugin(agent) for agent in AGENTS.values()],
            workflow_runner=RUNNER,
            identity=IDENTITY,
        ):
            for name in sorted(AGENTS):
                try:
                    await client.execute_workflow(
                        CaseWorkflow.run,
                        name,
                        id=name,
                        task_queue=TASK_QUEUE,
                        execution_timeout=timedelta(seconds=READINESS_WAIT_TIMEOUT),
                    )
                except WorkflowFailureError as error:
                    skipped[name] = f'the workflow fails: {error.cause!r}'
                    continue
                history = await client.get_workflow_handle(name).fetch_history()
                (out / f'{name}.json').write_text(history.to_json() + '\n')
    AGENTS.clear()
    return skipped


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='the release directory to write the histories to')
    parser.add_argument('--case', action='append', dest='cases', help='record only this case (repeatable)')
    args = parser.parse_args(argv)
    names = args.cases or sorted(
        name
        for name, case in CASES.items()
        if case.calls is not None
        and name in PUBLIC
        and (case.requires is None or importlib.util.find_spec(case.requires) is not None)
    )
    for name, reason in asyncio.run(record(args.out, names)).items():
        print(f'skipped {name}: {reason}')


if __name__ == '__main__':
    main()
