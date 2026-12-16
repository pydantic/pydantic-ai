"""Runs a scripted agent whose turns run in the Docker sandbox, and checks where they ran.

    docker compose -f turn_backend_docker_test/docker-compose.yml up -d --build
    uv run --no-sync python -m turn_backend_docker_test.check
"""

import asyncio
import socket
from pathlib import Path

from pydantic_ai import capture_run_messages
from pydantic_ai.messages import ToolReturnPart
from turn_backend_docker_test.agent import backend, scripted_agent


async def main() -> None:
    with capture_run_messages() as messages:
        result = await scripted_agent.run('go')
    returns = [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    assert result.output == 'done', result.output
    assert returns == [{'output': 'added\n', 'result': 3}, 30, 'written by the agent'], returns
    # Fresh snippet, the pause at `add`, its settled result, then the second and third snippets: five turns.
    assert len(backend.hosts) == 5, backend.hosts
    written = Path(__file__).parent / 'workspace' / 'hello.txt'
    assert written.read_text() == 'written by the agent', 'the snippet did not write through the mount'
    assert socket.gethostname() not in backend.hosts, 'a turn ran on the host'
    assert len(set(backend.hosts)) == 1, backend.hosts
    print(f'ok: {len(backend.hosts)} turns ran in container {backend.hosts[0]}; tool returns {returns}')


asyncio.run(main())
