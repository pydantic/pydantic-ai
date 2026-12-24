from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import pytest

import pydantic_ai.models
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage
from tests.conftest import Instrumented, try_import
from tests.temporal_utils import release_workflow_references

with try_import() as openai_imports_successful:
    from openai.types import responses

    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.models.openai_codex import OpenAICodexModel
    from pydantic_ai.providers.openai_chatgpt import OpenAIChatGPTProvider
    from pydantic_ai.providers.openai_codex import OpenAICodexProvider
    from tests.models.mock_openai import MockOpenAIResponses, response_message

if TYPE_CHECKING:
    from logfire.testing import CaptureLogfire

# `dirty-equals` matchers are typed as `DirtyEquals[T]`, not `T`, so passing
# them where pydantic-ai expects concrete `str`/`datetime`/etc. fails pyright
# strict. Following pydantic-ai's own conftest, re-export with TYPE_CHECKING
# stubs that pretend the matchers return the concrete type. Tests should
# `from tests.harness.conftest import IsStr, IsDatetime, ...` instead of importing
# from `dirty_equals` directly.
if TYPE_CHECKING:
    MatcherT = TypeVar('MatcherT')

    def IsDatetime(*args: Any, **kwargs: Any) -> datetime: ...
    def IsInstance(expected_type: type[MatcherT], **kwargs: Any) -> MatcherT: ...
    def IsNow(*args: Any, **kwargs: Any) -> datetime: ...
    def IsStr(*args: Any, **kwargs: Any) -> str: ...
    def IsPartialDict(*args: Any, **kwargs: Any) -> dict[Any, Any]: ...
else:
    from dirty_equals import IsDatetime, IsInstance, IsNow, IsPartialDict, IsStr

__all__ = (
    'CountingModel',
    'IsDatetime',
    'IsInstance',
    'IsNow',
    'IsPartialDict',
    'IsStr',
    'agent_run_names',
    'Instrumented',
    'openai_imports_successful',
    'openai_without_token_counting',
)

# Temporal markers live in `tests/harness/_temporal.py`: modules defining workflows must not import
# this file, because the workflow sandbox would re-import it along with `dirty_equals`.

# Prevent accidental real model requests during tests.
pydantic_ai.models.ALLOW_MODEL_REQUESTS = False


@pytest.fixture(autouse=True)
def release_temporal_test_state(request: pytest.FixtureRequest) -> Iterator[None]:
    """Apply `release_workflow_references` to the harness tests marked `temporal`."""
    if request.node.get_closest_marker('temporal'):
        yield from release_workflow_references()
    else:
        yield


def pytest_configure(config: pytest.Config) -> None:
    """Capture the harness's INFO lifecycle lines, such as which sandbox it created, in a live tier's failure report.

    Only the harness logger is raised: raising the root logger with `--log-level=INFO` would also capture SDK lines
    such as httpx's request URLs, which a failure prints into public CI output.
    """
    if str(config.getoption('markexpr')).endswith('_live'):
        logging.getLogger('pydantic_ai_harness').setLevel(logging.INFO)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Fail collection when a `temporal` test lives in a module `test-durable-exec` wouldn't select.

    That job only runs harness modules mentioning Temporal, and every other job deselects `temporal` tests, so such a
    test would otherwise silently never run.
    """
    for module in {item.path for item in items if item.get_closest_marker('temporal')}:
        # `test-durable-exec` selects `test_*.py` files that mention Temporal; pytest also collects `*_test.py`.
        if not module.name.startswith('test_') or 'temporal' not in module.read_text().lower():  # pragma: no cover
            raise pytest.UsageError(
                f'{module} has `temporal` tests but `test-durable-exec` only runs `test_*.py` modules that mention '
                'Temporal.'
            )


@pytest.fixture(scope='session', autouse=True)
def pixeltable_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep Pixeltable's catalog out of `~/.pixeltable`; it reads the variable once per process."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv('PIXELTABLE_HOME', str(tmp_path_factory.mktemp('pixeltable')))
        yield


@pytest.fixture(scope='session')
def pixeltable_catalog(pixeltable_home: None) -> None:
    """Start Pixeltable's catalog, an embedded Postgres server, once per process, outside the per-test time budget.

    The first Pixeltable call in a process starts it, which takes seconds and more on a loaded runner. Started here, it
    isn't charged to whichever test happens to run first.
    """
    import pixeltable as pxt

    pxt.list_tables()


@pytest.fixture(scope='session', autouse=True)
def ipython_profile(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep every IPython kernel a test launches off the developer's profile, its startup scripts and its history.

    Otherwise every kernel on the machine writes its history to `~/.ipython/profile_default/history.sqlite`. A kernel
    that hits a SQLite error there moves the file away, and a kernel whose history thread connects after the move
    writes to a new file with no tables: the thread's error lands in the output of the cell that is running.
    """
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv('IPYTHONDIR', str(tmp_path_factory.mktemp('ipython')))
        yield


@pytest.fixture(scope='session')
def anyio_backend() -> str:
    """The harness suite is asyncio-only: capabilities lean on `asyncio.create_task`, Temporal, Monty and
    other asyncio-native pieces, so `--anyio-backend=trio` does not apply here.

    Session-scoped like the root override so module-scoped async fixtures (`temporal_env`, Modal `session`)
    can depend on it."""
    return 'asyncio'


@pytest.fixture
def test_model() -> TestModel:
    """A fresh `TestModel` instance for each test."""
    return TestModel()


@pytest.fixture
def test_agent(test_model: TestModel) -> Agent[None, str]:
    """A minimal agent wired to `TestModel` for capability tests."""
    return Agent(test_model, name='test-agent')


@pytest.fixture
def tmp_dir(tmp_path: Path) -> Path:
    """Convenience alias for `tmp_path` (useful for store / session tests)."""
    return tmp_path


@pytest.fixture
def allow_model_requests() -> Iterator[None]:
    """Temporarily allow real model requests within a test."""
    with pydantic_ai.models.override_allow_model_requests(True):
        yield


@pytest.fixture
def instrument_all_agents() -> Iterator[None]:
    """Instrument every `Agent` for the test, including ones a capability builds internally.

    Per-agent `instrument=` does not reach agents a capability constructs on its own, so
    this is the only way to observe their run spans.
    """
    Agent.instrument_all(True)
    try:
        yield
    finally:
        Agent.instrument_all(False)


@dataclass(init=False)
class CountingModel(WrapperModel):
    """Wraps a model that has no `count_tokens` (like `TestModel`) to report `input_tokens` for every request.

    A run with `UsageLimits(count_tokens_before_request=True)` on the wrapped model alone fails with
    `NotImplementedError`.
    """

    input_tokens: int

    def __init__(self, wrapped: Model, *, input_tokens: int = 10) -> None:
        super().__init__(wrapped)
        self.input_tokens = input_tokens

    @property
    def provider(self) -> None:
        return None

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        return RequestUsage(input_tokens=self.input_tokens)


def openai_without_token_counting(provider: Literal['openai-codex', 'openai-chatgpt'], text: str) -> Model:
    """A model on `provider`, which can't count tokens, whose mock client streams `text` as every response.

    Neither provider serves `responses/input_tokens`. The mock client keeps every request, and the token refresh
    a real client would make, in the process.
    """
    response = response_message([])
    client = MockOpenAIResponses.create_mock_stream(
        [
            responses.ResponseCreatedEvent(response=response, type='response.created', sequence_number=0),
            responses.ResponseTextDeltaEvent(
                type='response.output_text.delta',
                delta=text,
                item_id='msg_1',
                output_index=0,
                content_index=0,
                logprobs=[],
                sequence_number=1,
            ),
            responses.ResponseCompletedEvent(
                response=response.model_copy(update={'status': 'completed'}),
                type='response.completed',
                sequence_number=2,
            ),
        ]
    )
    if provider == 'openai-codex':
        return OpenAICodexModel('gpt-5.5', provider=OpenAICodexProvider(openai_client=client))
    return OpenAIResponsesModel('gpt-5.5', provider=OpenAIChatGPTProvider(openai_client=client))


def agent_run_names(capfire: CaptureLogfire) -> list[str]:
    """The `agent_name` of every agent run span, in export order.

    Capabilities that build an internal `Agent` must name it, otherwise core infers a name from
    the caller's frame locals and Logfire groups the run under something like `self`.
    """
    return [
        str(span['attributes']['agent_name'])
        for span in capfire.exporter.exported_spans_as_dict()
        if 'agent_name' in span['attributes']
    ]


def enclosing_agent_runs(capfire: CaptureLogfire, agent_name: str) -> list[str]:
    """The `agent_name`s of the agent runs whose spans enclose the `agent_name` run's span, innermost first.

    Walks up all of the span's ancestors, so a run started inside a tool call or model request still counts
    as inside the agent run around them, and a run emitted as its own root has none.
    """
    spans = capfire.exporter.exported_spans_as_dict()
    by_id = {span['context']['span_id']: span for span in spans}
    span = next(span for span in spans if span['attributes'].get('agent_name') == agent_name)
    names: list[str] = []
    while (parent_ref := span['parent']) is not None:
        span = by_id[parent_ref['span_id']]
        if 'agent_name' in span['attributes']:
            names.append(str(span['attributes']['agent_name']))
    return names


@pytest.fixture(scope='session')
def session_event_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """One loop for every sync test that calls `run_sync`, closed when the session ends."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(autouse=True)
def current_event_loop_for_sync_tests(
    request: pytest.FixtureRequest, session_event_loop: asyncio.AbstractEventLoop
) -> Iterator[None]:
    """Give sync tests a current event loop.

    anyio's runner unsets the current loop after each async test. Without one, `Agent.run_sync`
    creates a new loop per call and never closes it, and the leak surfaces as an unraisable
    `ResourceWarning` in an unrelated later test. Async tests are left to anyio's own runner.
    """
    if not inspect.iscoroutinefunction(request.function):
        asyncio.set_event_loop(session_event_loop)
    yield


@pytest.fixture(autouse=True)
def _no_turn_limit_hit(request: pytest.FixtureRequest):  # TEMPORARY: find the test that hits the turn limit
    yield
    try:
        from .azure_durable_task.worker import InMemoryWorker
    except ImportError:
        return
    hits = list(InMemoryWorker.turn_limit_hits)
    InMemoryWorker.turn_limit_hits.clear()
    assert not hits, f'{request.node.nodeid} hit the Durable Task fixture turn limit:\n{hits[0]}'
