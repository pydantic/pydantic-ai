"""A `TurnBackend` that runs each turn on the `sandbox` server of `docker-compose.yml`."""

from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import TypeAdapter

from pydantic_ai import RunContext
from pydantic_ai_harness.code_mode import MontyTurn, TurnRequest


@dataclass
class DockerBackend:
    """Posts each turn to the sandbox server, and keeps no state: it travels in `MontyTurn.state`."""

    url: str = 'http://127.0.0.1:18765'
    hosts: list[str] = field(default_factory=list[str])
    """The container hostname of each turn that ran, from the server's `X-Sandbox-Host` header."""

    async def run_turn(self, ctx: RunContext[Any], request: TurnRequest) -> MontyTurn:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(f'{self.url}/turn', content=TypeAdapter(TurnRequest).dump_json(request))
        # Raising, not returning a `failed` turn: the model can't fix an unreachable or broken sandbox.
        response.raise_for_status()
        self.hosts.append(response.headers['x-sandbox-host'])
        return TypeAdapter(MontyTurn).validate_json(response.content)
