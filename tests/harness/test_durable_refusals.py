"""Every durable engine's durability capability is refused by `PlaywrightBrowser`, `CDPBrowser`, `Peers` and `IPythonCodeMode`.

Each of the four holds an in-process resource a durable engine can neither record nor replay, so it refuses an agent
with a durability capability when the agent is built, in a `UserError` naming the engine. None of that needs a
browser, a peer, a kernel or an engine server. Each test is skipped, before its body runs, when its engine's SDK
isn't installed.

The last test pins, for every engine, what `ctx.durability` says a run can do while it waits, so a new engine has to
decide.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable
from importlib.util import find_spec
from typing import Literal, assert_never

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import BaseDurabilityCapability, DurabilityEngineSpec
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunDurability
from pydantic_ai_harness.cdp_browser import CDPBrowser
from pydantic_ai_harness.peers import InMemoryPeerNetwork, LocalPeerInbox, PeerInboxReader, Peers
from tests.conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode

with try_import() as playwright_installed:
    from pydantic_ai_harness.playwright import PlaywrightBrowser

_Engine = Literal[
    'dbos', 'temporal', 'prefect', 'aws_lambda', 'absurd', 'pgtask', 'azure_durable_task', 'render', 'hatchet'
]

# The SDK each engine needs, which the durability capability's module imports.
_SDKS: dict[_Engine, str] = {
    'dbos': 'dbos',
    'temporal': 'temporalio',
    'prefect': 'prefect',
    'aws_lambda': 'aws_durable_execution_sdk_python',
    'absurd': 'absurd_sdk',
    'pgtask': 'pgtask',
    'azure_durable_task': 'durabletask',
    'render': 'render',
    'hatchet': 'hatchet_sdk',
}


def _needs_sdk(engine: _Engine) -> pytest.MarkDecorator:
    """Skip the test before its body runs, so no import of the engine's SDK (or a helper using it) can fail it."""
    sdk = _SDKS[engine]
    return pytest.mark.skipif(find_spec(sdk) is None, reason=f'`{sdk}` not installed')


def _durability(engine: _Engine) -> BaseDurabilityCapability[None]:
    """The engine's durability capability, imported only once its SDK is known to be installed."""
    if engine == 'dbos':
        from pydantic_ai.durable_exec.dbos import DBOSDurability

        return DBOSDurability()
    if engine == 'temporal':
        from pydantic_ai.durable_exec.temporal import TemporalDurability

        return TemporalDurability()
    if engine == 'prefect':
        from pydantic_ai.durable_exec.prefect import PrefectDurability

        return PrefectDurability()
    if engine == 'aws_lambda':
        from pydantic_ai_harness.aws_lambda import AWSLambdaDurability

        return AWSLambdaDurability()
    if engine == 'absurd':
        from pydantic_ai_harness.absurd import AbsurdDurability

        return AbsurdDurability()
    if engine == 'pgtask':
        from pydantic_ai_harness.pgtask import PGTaskDurability

        return PGTaskDurability()
    if engine == 'azure_durable_task':
        from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability

        return AzureDurableTaskDurability()
    if engine == 'render':
        from render.workflows import Workflows

        from pydantic_ai_harness.render import RenderWorkflows

        return RenderWorkflows(Workflows())
    if engine == 'hatchet':
        return _hatchet_durability()
    assert_never(engine)


def _hatchet_durability() -> BaseDurabilityCapability[None]:
    """`HatchetDurability` on a client that connects to nothing: building an agent doesn't use the connection.

    The client reads its tenant and server addresses from the token's claims, so the token only needs those.
    """
    from hatchet_sdk import ClientConfig, Hatchet
    from hatchet_sdk.config import ClientTLSConfig

    from pydantic_ai.durable_exec.hatchet import HatchetDurability

    def encode(part: dict[str, str]) -> str:
        return base64.urlsafe_b64encode(json.dumps(part).encode()).rstrip(b'=').decode()

    claims = {'sub': 'tenant', 'server_url': 'http://localhost:8080', 'grpc_broadcast_address': 'localhost:7077'}
    token = f'{encode({"alg": "none"})}.{encode(claims)}.signature'
    return HatchetDurability(Hatchet(ClientConfig(token=token, tls_config=ClientTLSConfig(strategy='none'))))


ENGINES = [pytest.param(engine, marks=_needs_sdk(engine)) for engine in _SDKS]

_REFUSING: dict[str, Callable[[], AbstractCapability[None]]] = {
    'PlaywrightBrowser': lambda: PlaywrightBrowser(),
    'CDPBrowser': CDPBrowser,
    'PeerInboxReader': lambda: PeerInboxReader[None](LocalPeerInbox()),
    'Peers': lambda: Peers[None](InMemoryPeerNetwork()),
    'IPythonCodeMode': lambda: IPythonCodeMode[None](),
}
"""Each capability that refuses durable execution, built offline."""

_REASONS: dict[str, Callable[[DurabilityEngineSpec], str]] = {
    'PlaywrightBrowser': lambda spec: (
        f'a live Chromium browser cannot survive {spec.durable_unit_noun} replay or worker restart'
    ),
    'CDPBrowser': lambda spec: f'a live Chrome cannot survive {spec.durable_unit_noun} replay or worker restart',
    'PeerInboxReader': lambda _: 'inbox reads are not recorded, so a replay could deliver different messages',
    'Peers': lambda _: 'inbox reads and peer sends are not recorded, so a replay could deliver different messages',
    'IPythonCodeMode': lambda _: "a kernel's state cannot be replayed",
}
"""Why each capability refuses, in the engine's words for its durable unit."""

# `PlaywrightBrowser` and `IPythonCodeMode` need extras some lanes install the harness without.
_CAPABILITIES = [
    pytest.param(
        name,
        marks=[
            pytest.mark.skipif(
                name == 'PlaywrightBrowser' and not playwright_installed(), reason='playwright not installed'
            ),
            pytest.mark.skipif(
                name == 'IPythonCodeMode' and not imports_successful(), reason='jupyter-client not installed'
            ),
        ],
    )
    for name in _REFUSING
]


@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('capability', _CAPABILITIES)
def test_a_durable_agent_is_refused_when_it_is_built(engine: _Engine, capability: str) -> None:
    durability = _durability(engine)
    spec = durability.engine_spec
    message = (
        f'`{capability}` does not support durable execution with {spec.engine_name}: {_REASONS[capability](spec)}. '
        f'Use it on an agent that runs outside the {spec.durable_container_noun}.'
    )
    with pytest.raises(UserError, match=f'^{re.escape(message)}$'):
        Agent(
            TestModel(),
            name=f'{engine}_refusal',
            deps_type=type(None),
            capabilities=[_REFUSING[capability](), durability],
        )


_WAITS: dict[_Engine, tuple[bool, bool]] = {
    # Each is `(waits_for_external_events, keeps_tasks_across_waits)`, with why.
    # A signal ends the wait, which `workflow.wait_condition` holds in the running workflow.
    'temporal': (True, True),
    # A DBOS message ends the wait, which `DBOS.recv_async` holds in the workflow's own coroutine.
    'dbos': (True, True),
    # A flow run input ends the wait, which the flow polls for in its own process.
    'prefect': (True, True),
    # A callback ends the wait, but waiting raises `SuspendExecution`, which ends the invocation and the run.
    'aws_lambda': (True, False),
    # An event ends the wait, but waiting raises `SuspendTask`, which ends the run.
    'absurd': (True, False),
    # A signal ends the wait, but waiting raises `TaskSuspended`, which ends the run.
    'pgtask': (True, False),
    # No waiter yet; a timer yields the orchestration, which the SDK replays with its tasks on the next dispatch.
    'azure_durable_task': (False, True),
    # No waiter: Render has no wait for an outside event. A sleep is a plain sleep in the task's process.
    'render': (False, True),
    # No waiter yet (#12975); `aio_sleep_for` waits in the durable task's own coroutine.
    'hatchet': (False, True),
}
"""What a run can do while it waits, under each engine."""


@pytest.mark.parametrize('engine', ENGINES)
def test_what_a_durable_run_can_do_while_it_waits(engine: _Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """`ctx.durability` says whether the engine records a wait for an external event, and whether tasks run on meanwhile.

    Read as in the engine's durable container, without an engine server: both come from the capability itself.
    """
    unbound = _durability(engine)
    agent = Agent(TestModel(), name=f'{engine}_waits', deps_type=type(None), capabilities=[unbound])
    # The agent binds a copy of the capability to itself, as it runs it.
    durability = type(unbound).from_agent(agent)
    assert durability is not None
    monkeypatch.setattr(type(durability), 'in_durable_context', property(lambda self: True))

    run = RunDurability(durability)
    assert (run.waits_for_external_events, run.keeps_tasks_across_waits) == _WAITS[engine]
