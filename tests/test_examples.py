from __future__ import annotations as _annotations

import asyncio
import importlib
import json
import os
import re
import runpy
import shutil
import ssl
import subprocess
import sys
import time
import tomllib
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Iterator, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cache
from importlib.util import find_spec
from inspect import FrameInfo, currentframe, unwrap
from pathlib import Path
from textwrap import indent
from typing import Any, ClassVar, Protocol

import httpx
import pytest
from _pytest.mark import ParameterSet
from devtools import debug
from dirty_equals import IsStr
from genai_prices import UpdatePrices
from genai_prices.data_snapshot import get_snapshot
from pydantic import TypeAdapter
from pytest_examples import CodeExample, EvalExample, find_examples
from pytest_examples.config import ExamplesConfig as BaseExamplesConfig
from pytest_examples.run_code import Arg, MockPrintFunction, PrintStatement, parent_frame_id
from pytest_mock import MockerFixture
from ruff.__main__ import find_ruff_bin

from pydantic_ai import (
    AbstractToolset,
    Agent,
    BinaryImage,
    Citation,
    ContentCitationAnchor,
    DocumentCitationSource,
    DocumentUrl,
    FilePart,
    FunctionToolset,
    ImageUrl,
    MarkerCitationAnchor,
    ModelHTTPError,
    ModelMessage,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]
    StructuredContent,
    SystemPromptPart,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    ToolsetTool,
    UserContent,
    UserPromptPart,
    WebCitationSource,
)
from pydantic_ai._run_context import RunContext
from pydantic_ai._utils import group_by_temporal
from pydantic_ai.capabilities import BatchModelRequests
from pydantic_ai.embeddings import EmbeddingModel, infer_embedding_model
from pydantic_ai.embeddings.test import TestEmbeddingModel
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior, UserError
from pydantic_ai.images import ImageGenerationModel, infer_image_generation_model
from pydantic_ai.images.test import TestImageGenerationModel
from pydantic_ai.models import KnownModelName, Model, ModelRequestParameters, infer_model
from pydantic_ai.models._batch_model import BatchPool
from pydantic_ai.models.decision import DecisionModel, UnfillableRoute, UnsureRoute
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.realtime import RealtimeModel
from pydantic_ai.realtime.codec import (
    AudioDelta,
    InputTranscript,
    OutputTranscript,
    RealtimeCodecEvent,
    RealtimeConnection,
    RealtimeInput,
    ResponseDone,
    ToolCall,
    ToolResult,
)
from pydantic_ai.transcription import TranscriptionModel, infer_transcription_model
from pydantic_ai.transcription.test import TestTranscriptionModel

from .conftest import TestEnv, legacy_retry_prompt_part, try_import
from .docs_model_aliases import resolve_model_aliases, restore_model_aliases
from .function_model_prefix import HOOK_REWRITES_REQUEST, TOOLS_CHANGE_MID_RUN
from .realtime_connections import InferredConnection

with try_import() as imports_successful:
    # We check whether pydantic_ai_examples is importable as a proxy for whether all extras are installed, as some docs examples require them
    import pydantic_ai_examples  # pyright: ignore[reportUnusedImport] # noqa: F401

    from pydantic_evals.online import OnlineEvalConfig
    from pydantic_evals.reporting import EvaluationReport


pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='extras not installed'),
]
code_examples: dict[str, CodeExample] = {}


@pytest.fixture(autouse=True)
def blockbuster_enabled(request: pytest.FixtureRequest) -> bool:
    """Skip the detector for pytest-examples' synchronous output-file reader."""
    if 'example' in request.fixturenames:
        example: CodeExample = request.getfixturevalue('example')
        if example.prefix_settings().get('title') == 'voyageai_embeddings.py':
            return False
    return True


@cache
def _ruff_base_args() -> tuple[str, ...]:
    pyproject = Path(__file__).parent.parent / 'pyproject.toml'
    lint = tomllib.loads(pyproject.read_text(encoding='utf-8'))['tool']['ruff']['lint']
    held = ', '.join(
        f'{json.dumps(name)} = {{ msg = {json.dumps(ban["msg"])} }}'
        for name, ban in lint['flake8-tidy-imports']['banned-api'].items()
        if name not in ExamplesConfig.asyncio_bans
    )
    return ('--config', str(pyproject), '--config', f'lint.flake8-tidy-imports.banned-api = {{ {held} }}')


@dataclass
class ExamplesConfig(BaseExamplesConfig):
    known_first_party: list[str] = field(default_factory=list[str])
    known_local_folder: list[str] = field(default_factory=list[str])

    # Docs examples are application code, which runs on asyncio as `examples/` does, so they may use the `asyncio`
    # primitives that `banned-api` bans in backend-neutral code. The other entries still hold.
    asyncio_bans: ClassVar[frozenset[str]] = frozenset(
        {
            'asyncio.sleep',
            'asyncio.Event',
            'asyncio.to_thread',
            'asyncio.wait_for',
            'asyncio.timeout',
            'asyncio.Queue',
            'asyncio.Semaphore',
            'asyncio.Condition',
        }
    )

    def ruff_config(self) -> tuple[str, ...]:
        config = super().ruff_config()
        config = tuple(arg for arg in config if not arg.startswith('--config='))
        config = (*config, *_ruff_base_args())
        if self.known_first_party:  # pragma: no branch
            config = (*config, '--config', f'lint.isort.known-first-party = {self.known_first_party}')
        if self.known_local_folder:
            config = (*config, '--config', f'lint.isort.known-local-folder = {self.known_local_folder}')
        return config


RUNNABLE_HARNESS_PAGES = frozenset(
    {
        'adaptive-reasoning.md',
        'artifact-scanning.md',
        'aws-lambda.md',
        'azure-durable-task.md',
        'bubblewrap-sandbox.md',
        'cdp-browser.md',
        'compaction.md',
        'computer-use.md',
        'dbos.md',
        'deny-unanswered.md',
        'detect-loops.md',
        'firecrawl-search.md',
        'keenable-search.md',
        'memory.md',
        'pax.md',
        'peers.md',
        'permissions.md',
        'plan-mode.md',
        'prefect.md',
        'report-remaining-budget.md',
        'report-tool-errors.md',
        'skills.md',
        'smart-search.md',
        'temporal.md',
        'timers.md',
        'tool-budgets.md',
        'wrap-up-at-limits.md',
    }
)
"""`docs/harness` pages whose examples run here; the rest are skipped until they are made runnable."""


def _is_harness_page(path: Path) -> bool:
    root_dir = Path(__file__).parent.parent
    return (root_dir / path).resolve().is_relative_to(root_dir / 'docs' / 'harness')


_MOVES_CACHE_PREFIX = {
    'dynamic_toolset.py': TOOLS_CHANGE_MID_RUN,
    'output_functions.py': (
        'the router hands its conversation, without its last response, to an agent with other instructions and tools'
    ),
    'request_only_history.py': HOOK_REWRITES_REQUEST,
    'wrap_up_near_request_limit.py': (
        'a request-scoped prompt counts down the requests left, and the last request withdraws the function tools'
    ),
}
"""Examples whose `FunctionModel` conversation moves the prompt-cache prefix on purpose, by title, with the reason."""


def find_filter_examples() -> Iterable[ParameterSet]:
    # Ensure this is run from the package root regardless of where/how the tests are run
    root_dir = Path(__file__).parent.parent
    os.chdir(root_dir)

    for ex in find_examples('README.md', 'docs', 'pydantic_ai_slim', 'pydantic_graph', 'pydantic_evals'):
        if '.agents' in ex.path.parts:
            continue
        if _is_harness_page(ex.path) and ex.path.name not in RUNNABLE_HARNESS_PAGES:
            # Written for the harness repository, which never ran them; not yet made runnable here.
            continue
        if ex.path.name == 'README.md' and (
            'pydantic_ai_harness' in ex.source or 'agent.realtime(' in ex.source or 'ClearToolResults(' in ex.source
        ):
            # README fences stay bare so GitHub renders them; snippets that can't run here
            # (harness imports, the Coder blocks-equivalence fragment, interactive realtime
            # sessions) are excluded by content instead.
            continue
        if ex.path.name != '_utils.py':
            try:
                path = ex.path.relative_to(root_dir)
            except ValueError:
                path = ex.path
            test_id = f'{path}:{ex.start_line}'
            prefix_settings = ex.prefix_settings()
            if title := prefix_settings.get('title'):
                if title.endswith('.py'):
                    code_examples[title] = ex
                test_id += f':{title}'
            marks = (
                [pytest.mark.subprocess(reason='the example runs Python as a real child process')]
                if path == Path('docs/workspace.md') or title == 'mcp_client_sampling.py'
                else []
            )
            if _is_harness_page(ex.path) and ex.path.name == 'azure-durable-task.md':
                marks.append(pytest.mark.skipif(find_spec('durabletask') is None, reason='durabletask not installed'))
            if (
                _is_harness_page(ex.path) and ex.path.name == 'aws-lambda.md'
            ) or title == 'deferred_tool_calls_lambda.py':
                marks.append(
                    pytest.mark.skipif(
                        find_spec('aws_durable_execution_sdk_python') is None,
                        reason='aws-durable-execution-sdk-python not installed',
                    )
                )
            if title == 'temporal_activity.py':
                marks.append(pytest.mark.skipif(find_spec('pandas') is None, reason='pandas not installed'))
            if title in _MOVES_CACHE_PREFIX:
                marks.append(pytest.mark.moves_cache_prefix(reason=_MOVES_CACHE_PREFIX[title]))
            if _HEAVY_IMPORTS.search(ex.source):
                marks.append(pytest.mark.xdist_group(name='torch'))
            yield pytest.param(ex, id=test_id, marks=marks)


@pytest.fixture
def tmp_path_cwd(tmp_path: Path):
    cwd = os.getcwd()

    root_dir = Path(__file__).parent.parent
    for file in (root_dir / 'tests' / 'example_modules').glob('*.py'):
        shutil.copy(file, tmp_path)
    sys.path.append(str(tmp_path))
    os.chdir(tmp_path)

    try:
        yield tmp_path
    finally:
        os.chdir(cwd)
        sys.path.remove(str(tmp_path))


_HEAVY_IMPORTS = re.compile(r'sentence[-_]transformers|voyage', re.IGNORECASE)


@pytest.fixture(scope='module')
def heavy_example_imports() -> None:
    """Import `sentence_transformers` and `voyageai` (which imports it and `torch`) once per worker.

    It takes seconds, so it is shared setup rather than a cost of whichever example happens to need it first (see
    "Test cost" in `tests/AGENTS.md`).
    """
    for module in ('sentence_transformers', 'voyageai'):
        with suppress(ImportError):
            importlib.import_module(module)


def _prepare_heavy_imports(request: pytest.FixtureRequest, mocker: MockerFixture, example: CodeExample) -> None:
    """Only for the examples that use them: import the heavy embedding packages, and stub the model download."""
    if _HEAVY_IMPORTS.search(example.source):
        request.getfixturevalue('heavy_example_imports')
        with suppress(ModuleNotFoundError):
            mocker.patch('sentence_transformers.SentenceTransformer')


def _patch_optional_mcp_modules(mocker: MockerFixture) -> None:
    """Patch MCP-related symbols only if the underlying modules are importable in this env."""
    try:
        import pydantic_ai.mcp  # noqa: F401  # pyright: ignore[reportUnusedImport]
    except ImportError:
        pass
    else:
        mocker.patch('pydantic_ai.mcp.MCPToolset', return_value=MockMCPServer())
    try:
        mocker.patch('fastmcp.FastMCP')
    except (ImportError, AttributeError):
        pass


class MockRealtimeConnection(InferredConnection):
    """A scripted realtime connection for executable documentation examples.

    The default script speaks one assistant turn. When the example's agent defines a
    `check_availability` tool, the script plays a full spoken exchange instead — user turn, tool
    round, assistant answer — so the quickstart's printed conversation is produced by the real
    session/tool loop rather than pasted into the docs.
    """

    def __init__(self, function_tool_names: Sequence[str] = (), *, answers_a_send: bool = False) -> None:
        self._function_tool_names = function_tool_names
        self._answers_a_send = answers_a_send
        self._input_received = asyncio.Event()
        self._tool_result_received = asyncio.Event()
        self._closed = asyncio.Event()

    async def aclose(self) -> None:
        self._closed.set()

    async def send_input(self, content: RealtimeInput) -> None:
        self._input_received.set()
        if isinstance(content, ToolResult):
            self._tool_result_received.set()

    async def codec_events(self) -> AsyncIterator[RealtimeCodecEvent]:
        if 'check_availability' in self._function_tool_names:
            yield InputTranscript(text='Hi! Do you have a table for two tomorrow night?', is_final=True)
            yield ToolCall(
                tool_call_id='call_1', tool_name='check_availability', args='{"day": "tomorrow", "party_size": 2}'
            )
            yield ResponseDone()
            # A real provider only answers once the tool's result has been sent back.
            await self._tool_result_received.wait()
            yield AudioDelta(data=b'\x00\x00')
            yield OutputTranscript(text='We do: 7 pm, table for two. Want me to book it?', is_final=True)
            yield ResponseDone()
        else:
            if self._answers_a_send:
                # A real provider answers what it was sent: an example that sends something gets the turn as its
                # reply. (One that only listens gets it straight away.)
                await self._input_received.wait()
            yield AudioDelta(data=b'\x00\x00')
            yield OutputTranscript(text='Hello from the realtime assistant.', is_final=True)
            yield ResponseDone()
        # An example can end the session before reading on.
        await self._closed.wait()  # pragma: lax no cover


def _patch_realtime_models(mocker: MockerFixture, *, answers_a_send: bool) -> None:
    """Route realtime documentation examples through the scripted connection.

    `answers_a_send` says the example sends something, which the scripted turn then answers.
    """
    from pydantic_ai.realtime.azure import AzureRealtimeModel
    from pydantic_ai.realtime.google import GoogleRealtimeModel
    from pydantic_ai.realtime.openai import OpenAIRealtimeModel
    from pydantic_ai.realtime.xai import XaiRealtimeModel

    @asynccontextmanager
    async def connect(
        self: RealtimeModel,
        *,
        model_request_parameters: ModelRequestParameters,
        **kwargs: Any,
    ) -> AsyncGenerator[RealtimeConnection]:
        connection = MockRealtimeConnection(
            [tool.name for tool in model_request_parameters.function_tools], answers_a_send=answers_a_send
        )
        try:
            yield connection
        finally:
            await connection.aclose()

    for model_class in (OpenAIRealtimeModel, AzureRealtimeModel, GoogleRealtimeModel, XaiRealtimeModel):
        mocker.patch.object(model_class, 'connect', new=connect)


def _python_version_skip_reason(min_version: str | None, max_version: str | None) -> str | None:
    if min_version:
        min_info = tuple(int(v) for v in min_version.split('.'))
        if sys.version_info < min_info:
            return f'Python version {min_version} required'  # pragma: lax no cover
    if max_version:
        max_info = tuple(int(v) for v in max_version.split('.'))
        if sys.version_info[:2] > max_info:
            return f'Python version <= {max_version} required'  # pragma: lax no cover
    return None


def _check_python_version(min_version: str | None, max_version: str | None) -> None:
    if reason := _python_version_skip_reason(min_version, max_version):
        pytest.skip(reason)  # pragma: lax no cover


_TYPECHECK_TIMEOUT = 600
"""Seconds allowed for type-checking the examples, including any wait for another xdist worker doing it."""


def _typecheck_enabled() -> bool:
    """Whether to type-check the examples: pyright is installed and `TYPECHECK_EXAMPLES` isn't `false`.

    Pyright comes with the default `lint` dependency group. CI leaves the check on only in the `docs-only`
    job and the Python 3.14 `test-examples` leg, rather than repeating it across the matrix.
    """
    return os.getenv('TYPECHECK_EXAMPLES') != 'false' and find_spec('pyright') is not None


def _typecheck_skipped(prefix_settings: dict[str, str]) -> bool:
    """Type checking runs wherever linting does, unless the fence also says `typecheck="skip"`."""
    return prefix_settings.get('lint', '').startswith('skip') or prefix_settings.get('typecheck', '').startswith('skip')


def _example_key(example: CodeExample) -> str:
    return f'{example.path}:{example.start_line}'


def _typecheck_examples(examples: Sequence[CodeExample], work_dir: Path) -> dict[str, list[str]]:
    """Type-check the examples with pyright, returning each example's errors by `_example_key`.

    Each example gets its own directory (and pyright execution environment), holding the examples it
    `requires` as sibling modules, the way `tmp_path_cwd` makes them importable at runtime. Only the
    example's own errors are reported, with their location in the Markdown or docstring it came from.

    There is one pyright run per Python version the examples target (`py="3.11"` on the fence), run
    concurrently: an execution environment's `pythonVersion` doesn't carry over to the installed packages
    it imports, so a 3.11 example catching a library's exception with `except*` would still fail.
    """
    root_dir = Path(__file__).parent.parent
    files: dict[Path, CodeExample] = {}
    environments: dict[str, list[dict[str, Any]]] = {}
    for index, example in enumerate(examples):
        prefix_settings = example.prefix_settings()
        python_version = prefix_settings.get('py', '3.11')
        example_dir = work_dir / f'py{python_version}' / str(index)
        example_dir.mkdir(parents=True)
        for req in filter(None, prefix_settings.get('requires', '').split(',')):
            (example_dir / req).write_text(resolve_model_aliases(code_examples[req].source), encoding='utf-8')
        title = prefix_settings.get('title', '')
        file = example_dir / (title if title.endswith('.py') else 'example.py')
        file.write_text(resolve_model_aliases(example.source), encoding='utf-8')
        files[file.resolve()] = example
        environments.setdefault(python_version, []).append(
            {'root': str(example_dir), 'extraPaths': [str(root_dir / 'tests' / 'example_modules')]}
        )

    # `COVERAGE_*` is dropped so `[tool.coverage.run] patch = ["subprocess"]` leaves pyright alone.
    env = {k: v for k, v in os.environ.items() if not k.startswith('COVERAGE_')}
    env['PYRIGHT_PYTHON_IGNORE_WARNINGS'] = '1'
    processes: list[subprocess.Popen[str]] = []
    for python_version, version_environments in environments.items():
        project_dir = work_dir / f'py{python_version}'
        config = {
            'pythonVersion': python_version,
            'typeCheckingMode': 'standard',
            'reportUnnecessaryTypeIgnoreComment': 'error',
            'reportMissingModuleSource': False,
            'executionEnvironments': version_environments,
        }
        (project_dir / 'pyrightconfig.json').write_text(json.dumps(config), encoding='utf-8')
        processes.append(
            subprocess.Popen(
                [sys.executable, '-m', 'pyright', '--outputjson', '--pythonpath', sys.executable, '-p', project_dir],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
        )

    deadline = time.monotonic() + _TYPECHECK_TIMEOUT
    errors: dict[str, list[str]] = {}
    try:
        for process in processes:
            stdout, stderr = process.communicate(timeout=max(deadline - time.monotonic(), 0))
            if process.returncode not in (0, 1):  # pragma: no cover
                raise RuntimeError(f'pyright exited with code {process.returncode}:\n{stderr or stdout}')
            for diagnostic in json.loads(stdout)['generalDiagnostics']:
                example = files.get(Path(diagnostic['file']).resolve())
                if example is None or diagnostic['severity'] != 'error':
                    continue
                start = diagnostic['range']['start']
                line = example.start_line + start['line'] + 1
                column = example.indent + start['character'] + 1
                rule = f' [{rule}]' if (rule := diagnostic.get('rule')) else ''
                errors.setdefault(_example_key(example), []).append(
                    f'{example.path}:{line}:{column}: {diagnostic["message"]}{rule}'
                )
    finally:
        for process in processes:
            if process.poll() is None:  # pragma: no cover
                process.kill()
                process.wait()
    return errors


def _check_types(example: CodeExample, examples_type_errors: dict[str, list[str]] | None) -> None:
    if examples_type_errors is None or _typecheck_skipped(example.prefix_settings()):
        return
    if type_errors := examples_type_errors.get(_example_key(example)):
        pytest.fail('pyright failed:\n' + indent('\n'.join(type_errors), '  '), pytrace=False)


def _run_once_across_workers(
    tmp_path_factory: pytest.TempPathFactory,
    name: str,
    timeout: float,
    poll_interval: float,
    compute: Callable[[], dict[str, list[str]]],
) -> dict[str, list[str]]:
    if os.environ.get('PYTEST_XDIST_WORKER') is None:
        return compute()  # pragma: lax no cover

    # All workers of a session share the parent of their base temp directory.
    shared_dir = tmp_path_factory.getbasetemp().parent
    result_file = shared_dir / f'{name}.json'
    try:
        os.close(os.open(shared_dir / f'{name}.lock', os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        deadline = time.monotonic() + timeout
        while not result_file.exists():
            if time.monotonic() > deadline:  # pragma: no cover
                raise TimeoutError(f'Timed out waiting for another xdist worker to finish {name}')
            time.sleep(poll_interval)
    else:
        try:
            result: dict[str, object] = {'errors': compute()}
        except Exception as e:  # pragma: no cover
            result = {'failure': repr(e)}
        tmp_file = result_file.with_suffix('.tmp')
        tmp_file.write_text(json.dumps(result), encoding='utf-8')
        tmp_file.replace(result_file)

    cached_result = json.loads(result_file.read_text(encoding='utf-8'))
    if failure := cached_result.get('failure'):  # pragma: no cover
        raise RuntimeError(f'{name} failed: {failure}')
    return cached_result['errors']


@pytest.fixture(scope='session')
def examples_type_errors(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, list[str]] | None:
    """The pyright errors of the selected examples, or `None` when type checking is off (see `_typecheck_enabled`).

    One pyright run covers every selected example, in `standard` mode. Under xdist, the first worker
    to get here runs it and the others wait for its result.
    """
    if not _typecheck_enabled():
        return None

    examples: list[CodeExample] = []
    for item in request.session.items:
        if (
            isinstance(item, pytest.Function)
            and item.originalname == 'test_docs_examples'
            and isinstance(example := item.callspec.params['example'], CodeExample)
        ):
            prefix_settings = example.prefix_settings()
            if not _typecheck_skipped(prefix_settings) and not _python_version_skip_reason(
                prefix_settings.get('py'), prefix_settings.get('max_py')
            ):
                examples.append(example)

    # Allow for the other worker's writing and pyright's startup on top of its own deadline.
    return _run_once_across_workers(
        tmp_path_factory,
        'docs-examples-pyright',
        _TYPECHECK_TIMEOUT + 60,
        0.5,
        lambda: _typecheck_examples(examples, tmp_path_factory.mktemp('pyright')),
    )


def test_typecheck_examples_shares_worker_result(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    """The lock owner publishes errors once, and another worker reuses them without running pyright."""
    worker_dir = tmp_path / 'worker'
    worker_dir.mkdir()
    mocker.patch.object(tmp_path_factory, 'getbasetemp', return_value=worker_dir)
    example = CodeExample.create('x: int = 1\n')
    example_params: dict[str, CodeExample] = {'example': example}
    item = mocker.Mock(spec=pytest.Function, originalname='test_docs_examples')
    item.callspec = mocker.Mock(params=example_params)
    fixture_request = mocker.Mock(spec=pytest.FixtureRequest)
    fixture_request.session.items = [item]
    mocker.patch(f'{__name__}._typecheck_enabled', return_value=True)
    monkeypatch.setenv('PYTEST_XDIST_WORKER', 'gw0')
    errors: dict[str, list[str]] = {'docs/example.md:10': ['example error']}
    typecheck = mocker.patch(f'{__name__}._typecheck_examples', return_value=errors)

    assert unwrap(examples_type_errors)(fixture_request, tmp_path_factory) == errors
    assert unwrap(examples_type_errors)(fixture_request, tmp_path_factory) == errors
    typecheck.assert_called_once_with([example], mocker.ANY)


@pytest.mark.subprocess(reason='runs pyright, which is launched through `python -m pyright`')
@pytest.mark.skipif(not _typecheck_enabled(), reason='type checking the examples is off')
def test_typecheck_examples_reports_errors_at_their_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Report the example's own errors at their source location, excluding errors in required files."""
    dependency = CodeExample.create("value: int = 'b'\n")
    monkeypatch.setitem(code_examples, 'example_dependency.py', dependency)
    example = CodeExample.create(
        "x: int = 'a'\nfrom example_dependency import value\n",
        path=Path('docs/example.md'),
        start_line=10,
        indent=4,
        prefix='requires="example_dependency.py"',
    )

    errors = _typecheck_examples([example], tmp_path)

    assert errors == {
        'docs/example.md:10': [IsStr(regex=r'docs/example\.md:11:14: .* \[reportAssignmentType\]', regex_flags=re.S)]
    }
    with pytest.raises(pytest.fail.Exception, match='pyright failed:'):
        _check_types(example, errors)


def _example_ruff_config(example: CodeExample) -> ExamplesConfig:
    prefix_settings = example.prefix_settings()
    python_version = prefix_settings.get('py')
    ruff_target_version = 'py311'
    if python_version:
        python_version_info = tuple(int(v) for v in python_version.split('.'))
        ruff_target_version = f'py{python_version_info[0]}{python_version_info[1]}'

    requires = prefix_settings.get('requires')
    known_local_folder = [Path(req).stem for req in requires.split(',')] if requires else []

    known_first_party = ['pydantic_ai', 'pydantic_evals', 'pydantic_graph']
    if _is_harness_page(example.path) or example.path.name == 'build-coding-agent.md':
        # Harness pages and the coding-agent guide group harness imports with Pydantic AI's, like their package READMEs.
        known_first_party.append('pydantic_ai_harness')

    ruff_ignore: list[str] = ['D', 'Q001']
    # `from bank_database import DatabaseConn` wrongly sorted in imports
    # waiting for https://github.com/pydantic/pytest-examples/issues/43
    # and https://github.com/pydantic/pytest-examples/issues/46
    if 'import DatabaseConn' in example.source:
        ruff_ignore.append('I001')

    if noqa := prefix_settings.get('noqa', ''):
        ruff_ignore.extend(noqa.upper().split())

    line_length = int(prefix_settings.get('line_length', '88'))
    return ExamplesConfig(
        ruff_ignore=ruff_ignore,
        target_version=ruff_target_version,  # type: ignore[reportArgumentType]
        line_length=line_length,
        isort=True,
        upgrade=True,
        quotes='single',
        known_first_party=known_first_party,
        known_local_folder=known_local_folder,
    )


# Windows rejects a command line longer than 32,767 characters, so each ruff spawn gets a
# conservative share of that limit, leaving room for the interpreter path and quoted arguments.
_RUFF_ARGV_CHAR_BUDGET = 24_000


def _ruff_argv_cost(argv: Sequence[str]) -> int:
    """Approximate the command-line length `argv` takes, counting separators and per-argument quoting."""
    return sum(len(arg) + 3 for arg in argv)


def _chunk_ruff_paths(base_argv: Sequence[str], paths: Sequence[str]) -> Iterator[list[str]]:
    """Split `paths` into runs that keep each `base_argv` command line under `_RUFF_ARGV_CHAR_BUDGET`."""
    chunk: list[str] = []
    chunk_cost = _ruff_argv_cost(base_argv)
    for path in paths:
        path_cost = _ruff_argv_cost([path])
        if chunk and chunk_cost + path_cost > _RUFF_ARGV_CHAR_BUDGET:
            yield chunk
            chunk = []
            chunk_cost = _ruff_argv_cost(base_argv)
        chunk.append(path)
        chunk_cost += path_cost
    if chunk:
        yield chunk


def _lint_examples(examples: Sequence[CodeExample], work_dir: Path) -> dict[str, list[str]]:
    """Lint all `examples` in batched ruff runs grouped by ruff config, returning errors by `_example_key`."""
    by_config: dict[tuple[str, ...], list[CodeExample]] = {}
    for example in examples:
        by_config.setdefault(_example_ruff_config(example).ruff_config(), []).append(example)

    ruff = find_ruff_bin()
    errors: dict[str, list[str]] = {}
    for group_idx, (ruff_args, group) in enumerate(by_config.items()):
        group_dir = work_dir / f'group_{group_idx}'
        group_dir.mkdir(parents=True, exist_ok=True)
        by_name: dict[str, CodeExample] = {}
        files: list[str] = []
        for idx, example in enumerate(group):
            file_path = group_dir / f'ex_{idx:04d}.py'
            file_path.write_text(example.source, encoding='utf-8')
            by_name[file_path.name] = example
            files.append(str(file_path))

        base_argv = [ruff, 'check', '--output-format=json', *ruff_args]
        for chunk in _chunk_ruff_paths(base_argv, files):
            completed = subprocess.run(
                [*base_argv, *chunk],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if completed.returncode not in (0, 1):  # pragma: no cover
                raise RuntimeError(
                    f'Error running ruff, return code {completed.returncode}:\n{completed.stderr or completed.stdout}'
                )
            if completed.returncode == 1:
                diagnostics: list[dict[str, Any]] = json.loads(completed.stdout)
                for diag in diagnostics:
                    example = by_name[Path(diag['filename']).name]
                    line_no = int(diag['location']['row']) + example.start_line
                    col = int(diag['location']['column'])
                    code = diag.get('code') or ''
                    message = diag['message']
                    errors.setdefault(_example_key(example), []).append(
                        f'{example.path}:{line_no}:{col}: {code} {message}'
                    )
    return errors


def _check_lint(example: CodeExample, lint_errors: dict[str, list[str]]) -> None:
    if example_errors := lint_errors.get(_example_key(example)):
        pytest.fail('ruff failed:\n' + indent('\n'.join(example_errors), '  '), pytrace=False)


@pytest.fixture(scope='session')
def examples_lint_errors(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, list[str]]:
    """The ruff lint errors of all selected examples, run once per session in config-grouped batches."""
    examples: list[CodeExample] = []
    for item in request.session.items:
        if (
            isinstance(item, pytest.Function)
            and item.originalname == 'test_docs_examples'
            and isinstance(example := item.callspec.params['example'], CodeExample)
        ):
            prefix_settings = example.prefix_settings()
            if not prefix_settings.get('lint', '').startswith('skip') and not _python_version_skip_reason(
                prefix_settings.get('py'), prefix_settings.get('max_py')
            ):
                examples.append(example)

    return _run_once_across_workers(
        tmp_path_factory,
        'docs-examples-ruff',
        180,
        0.1,
        lambda: _lint_examples(examples, tmp_path_factory.mktemp('ruff')),
    )


def test_lint_examples_reports_errors_at_their_source(tmp_path: Path):
    """Batched ruff linting reports errors at the example's markdown line offset and passes clean snippets."""
    bad = CodeExample.create('import os\n\nx = 1\n', path=Path('docs/example.md'), start_line=10)
    good = CodeExample.create('x = 1\n', path=Path('docs/example.md'), start_line=20)

    errors = _lint_examples([bad, good], tmp_path)

    assert errors == {'docs/example.md:10': [IsStr(regex=r'docs/example\.md:11:8: F401 .*')]}
    _check_lint(good, errors)
    with pytest.raises(pytest.fail.Exception, match='ruff failed:'):
        _check_lint(bad, errors)


def test_lint_examples_shares_worker_result(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    """The lock owner publishes lint errors once, and another worker reuses them without running ruff."""
    worker_dir = tmp_path / 'worker'
    worker_dir.mkdir()
    mocker.patch.object(tmp_path_factory, 'getbasetemp', return_value=worker_dir)
    example = CodeExample.create('x = 1\n')
    example_params: dict[str, CodeExample] = {'example': example}
    item = mocker.Mock(spec=pytest.Function, originalname='test_docs_examples')
    item.callspec = mocker.Mock(params=example_params)
    fixture_request = mocker.Mock(spec=pytest.FixtureRequest)
    fixture_request.session.items = [item]
    monkeypatch.setenv('PYTEST_XDIST_WORKER', 'gw0')
    errors: dict[str, list[str]] = {'docs/example.md:10': ['lint error']}
    lint = mocker.patch(f'{__name__}._lint_examples', return_value=errors)

    assert unwrap(examples_lint_errors)(fixture_request, tmp_path_factory) == errors
    assert unwrap(examples_lint_errors)(fixture_request, tmp_path_factory) == errors
    lint.assert_called_once_with([example], mocker.ANY)


def test_lint_examples_bounds_ruff_argv(tmp_path: Path, mocker: MockerFixture):
    """Every ruff spawn stays under a budget that itself leaves room below the Windows limit."""
    assert _RUFF_ARGV_CHAR_BUDGET < 32_767
    assert list(_chunk_ruff_paths(['ruff', 'check'], [])) == []
    budget = 2_000
    mocker.patch(f'{__name__}._RUFF_ARGV_CHAR_BUDGET', budget)
    examples = [CodeExample.create('x = 1\n', path=Path(f'docs/example_{idx}.md')) for idx in range(80)]
    run = mocker.patch.object(subprocess, 'run', wraps=subprocess.run)

    assert _lint_examples(examples, tmp_path) == {}

    assert run.call_count > 1
    for call in run.call_args_list:
        assert _ruff_argv_cost(call.args[0]) <= budget
    linted = [arg for call in run.call_args_list for arg in call.args[0] if arg.startswith(str(tmp_path))]
    assert sorted(linted) == [str(path) for path in sorted(tmp_path.rglob('*.py'))]


def test_lint_examples_merges_chunks(tmp_path: Path, mocker: MockerFixture):
    """Diagnostics from every ruff batch are merged, so a later batch still reports at its source."""
    mocker.patch(f'{__name__}._RUFF_ARGV_CHAR_BUDGET', 1_500)
    first = CodeExample.create('import os\n\nx = 1\n', path=Path('docs/first.md'), start_line=10)
    clean = [CodeExample.create('x = 1\n', path=Path(f'docs/clean_{idx}.md')) for idx in range(40)]
    last = CodeExample.create('import os\n\nx = 1\n', path=Path('docs/last.md'), start_line=30)
    run = mocker.patch.object(subprocess, 'run', wraps=subprocess.run)

    errors = _lint_examples([first, *clean, last], tmp_path)

    assert run.call_count > 1
    assert errors == {
        'docs/first.md:10': [IsStr(regex=r'docs/first\.md:11:8: F401 .*')],
        'docs/last.md:30': [IsStr(regex=r'docs/last\.md:31:8: F401 .*')],
    }


class _ElicitationResult(Protocol):
    @property
    def action(self) -> str: ...

    @property
    def content(self) -> object: ...


def _mcp_client_example_elicitation_handler(
    tmp_path: Path, env: TestEnv
) -> tuple[Callable[[str, type | None, object, object], Awaitable[_ElicitationResult]], TypeAdapter[object]]:
    """The `handle_elicitation` of the client example in `docs/mcp/client.md`, and an adapter for its params.

    The params type comes from the example, so this module imports no MCP package: CI's FastMCP 3 job runs every test
    module that does, and the docs examples are written for FastMCP 4.
    """
    env.set('OPENAI_API_KEY', 'testing')
    file = tmp_path / 'client_example.py'
    file.write_text(resolve_model_aliases(code_examples['client_example.py'].source), encoding='utf-8')
    module = runpy.run_path(str(file))
    return module['handle_elicitation'], TypeAdapter[object](module['ElicitRequestParams'])


@pytest.mark.parametrize(('answer', 'action'), [('y', 'accept'), ('n', 'decline'), ('', 'decline')])
async def test_mcp_client_example_url_elicitation(
    answer: str,
    action: str,
    tmp_path: Path,
    env: TestEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    """The `elicitation_handler` in `docs/mcp/client.md` shows a URL and accepts it only with consent.

    The example calls `input()`, so `test_docs_examples` doesn't run it: this calls its handler with `input()` replaced.
    """
    handle_elicitation, params_adapter = _mcp_client_example_elicitation_handler(tmp_path, env)

    url = 'https://example.com/authorize?state=42'
    shown: list[str] = []
    shown_before_asking: list[str] = []

    def record(line: str) -> None:
        shown.append(line)

    def answer_prompt(prompt: str) -> str:
        shown_before_asking.extend(shown)
        return answer

    # Not `capsys`: this is the first import of `mcp.client.stdio` in a test process, which keeps the `sys.stderr` of
    # that moment as its subprocess `errlog`, and `capsys` swaps in a stream without a file descriptor.
    monkeypatch.setattr('builtins.print', record)
    monkeypatch.setattr('builtins.input', answer_prompt)
    params = params_adapter.validate_python(
        {'mode': 'url', 'message': 'Authorize the booking', 'url': url, 'elicitationId': '42'}
    )
    result = await handle_elicitation('Authorize the booking', None, params, None)

    assert result.action == action
    assert result.content is None
    assert shown_before_asking == ['\nAuthorize the booking', url]


async def test_mcp_client_example_form_without_fields(tmp_path: Path, env: TestEnv, monkeypatch: pytest.MonkeyPatch):
    """A form request with an empty schema gets the typed text back."""
    handle_elicitation, params_adapter = _mcp_client_example_elicitation_handler(tmp_path, env)

    def answer_prompt(prompt: str) -> str:
        return 'window seat'

    monkeypatch.setattr('builtins.input', answer_prompt)
    params = params_adapter.validate_python({'mode': 'form', 'message': 'Anything else?', 'requestedSchema': {}})

    result = await handle_elicitation('Anything else?', None, params, None)

    assert result.action == 'accept'
    assert result.content == {'response': 'window seat'}


@pytest.mark.parametrize('example', list(find_filter_examples()))
def test_docs_examples(
    example: CodeExample,
    eval_example: EvalExample,
    mocker: MockerFixture,
    allow_model_requests: None,
    env: TestEnv,
    tmp_path_cwd: Path,
    vertex_provider_auth: None,
    examples_lint_errors: dict[str, list[str]],
    examples_type_errors: dict[str, list[str]] | None,
    request: pytest.FixtureRequest,
):
    prefix_settings = example.prefix_settings()
    opt_test = prefix_settings.get('test', '')
    opt_lint = prefix_settings.get('lint', '')
    python_version = prefix_settings.get('py')
    max_python_version = prefix_settings.get('max_py')
    dunder_name = prefix_settings.get('dunder_name', '__main__')
    requires = prefix_settings.get('requires')

    _check_python_version(python_version, max_python_version)

    if opt_test.startswith('skip') and opt_lint.startswith('skip'):
        pytest.skip('both running code and lint skipped')

    if not opt_lint.startswith('skip'):
        # ruff and seem to black disagree here, not sure if that's easily fixable
        if eval_example.update_examples:  # pragma: lax no cover
            eval_example.config = _example_ruff_config(example)
            eval_example.format_ruff(example)
        else:
            _check_lint(example, examples_lint_errors)

    _check_types(example, examples_type_errors)

    if opt_test.startswith('skip'):
        pytest.skip(opt_test[4:].lstrip(' -') or 'running code skipped')
    elif opt_test.startswith('ci_only') and os.getenv('GITHUB_ACTIONS', '').lower() != 'true':
        pytest.skip(opt_test[7:].lstrip(' -') or 'running code skipped in local tests')  # pragma: lax no cover

    mocker.patch('pydantic_ai.agent.models.infer_model', side_effect=mock_infer_model)
    mocker.patch('pydantic_ai.embeddings.infer_embedding_model', side_effect=mock_infer_embedding_model)
    mocker.patch('pydantic_ai.images.infer_image_generation_model', side_effect=mock_infer_image_generation_model)
    mocker.patch('pydantic_ai.transcription.infer_transcription_model', side_effect=mock_infer_transcription_model)
    mocker.patch('pydantic_ai._utils.group_by_temporal', side_effect=mock_group_by_temporal)
    mocker.patch.object(BatchModelRequests, '__post_init__', fast_batching)
    mocker.patch.object(MockPrintFunction, '__call__', mock_print)
    mocker.patch('pydantic_evals.reporting.render_numbers._render_duration', side_effect=mock_render_duration)

    mocker.patch('httpx.Client.get', side_effect=http_request)
    mocker.patch('httpx.Client.post', side_effect=http_request)
    mocker.patch('httpx.AsyncClient.get', side_effect=async_http_request)
    mocker.patch('httpx.AsyncClient.post', side_effect=async_http_request)
    mocker.patch('httpx2.Client.get', side_effect=http_request)
    mocker.patch('httpx2.Client.post', side_effect=http_request)
    mocker.patch('httpx2.AsyncClient.get', side_effect=async_http_request)
    mocker.patch('httpx2.AsyncClient.post', side_effect=async_http_request)
    mocker.patch.object(UpdatePrices, 'fetch', return_value=get_snapshot())
    mocker.patch('random.randint', return_value=4)
    mocker.patch('rich.prompt.Prompt.ask', side_effect=rich_prompt_ask)

    # Avoid filesystem access when examples call ssl.create_default_context(cafile=...) with non-existent paths
    mocker.patch('ssl.create_default_context', return_value=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
    mocker.patch('ssl.SSLContext.load_cert_chain', return_value=None)

    class CustomEvaluationReport(EvaluationReport):
        def print(self, *args: Any, **kwargs: Any) -> None:
            kwargs['width'] = 150
            super().print(*args, **kwargs)

    mocker.patch('pydantic_evals.dataset.EvaluationReport', side_effect=CustomEvaluationReport)

    # Reset global DEFAULT_CONFIG so configure() calls in doc examples don't leak between tests
    mocker.patch('pydantic_evals.online.DEFAULT_CONFIG', OnlineEvalConfig())

    _patch_optional_mcp_modules(mocker)
    _patch_realtime_models(mocker, answers_a_send='.send(' in example.source)
    _prepare_heavy_imports(request, mocker, example)

    env.set('OPENAI_API_KEY', 'testing')
    env.set('OPENAI_PROXY_API_KEY', 'testing')
    env.set('GEMINI_API_KEY', 'testing')
    env.set('GOOGLE_API_KEY', 'testing')
    env.set('GROQ_API_KEY', 'testing')
    env.set('CO_API_KEY', 'testing')
    env.set('TYPESAFE_API_KEY', 'testing')
    env.set('SYSTEM_ONE_BASE_URL', 'http://localhost:8700')
    env.set('MISTRAL_API_KEY', 'testing')
    env.set('ANTHROPIC_API_KEY', 'testing')
    env.set('HF_TOKEN', 'hf_testing')
    env.set('AWS_ACCESS_KEY_ID', 'testing')
    env.set('AWS_SECRET_ACCESS_KEY', 'testing')
    env.set('AWS_DEFAULT_REGION', 'us-east-1')
    env.set('VERCEL_AI_GATEWAY_API_KEY', 'testing')
    env.set('CEREBRAS_API_KEY', 'testing')
    env.set('NEBIUS_API_KEY', 'testing')
    env.set('STAV_API_KEY', 'testing')
    env.set('CRUSOE_API_KEY', 'testing')
    env.set('HEROKU_INFERENCE_KEY', 'testing')
    env.set('FIREWORKS_API_KEY', 'testing')
    env.set('TOGETHER_API_KEY', 'testing')
    env.set('OLLAMA_API_KEY', 'testing')
    env.set('OLLAMA_BASE_URL', 'http://localhost:11434/v1')
    env.set('VLLM_BASE_URL', 'http://localhost:8000/v1')
    env.set('AZURE_OPENAI_API_KEY', 'testing')
    env.set('AZURE_OPENAI_ENDPOINT', 'https://your-azure-endpoint.openai.azure.com')
    env.set('OPENAI_API_VERSION', '2024-05-01')
    env.set('OPENROUTER_API_KEY', 'testing')
    env.set('GITHUB_API_KEY', 'testing')
    env.set('GITHUB_COPILOT_API_KEY', 'testing')
    env.set('GROK_API_KEY', 'testing')
    env.set('MOONSHOTAI_API_KEY', 'testing')
    env.set('META_API_KEY', 'testing')
    env.set('DEEPSEEK_API_KEY', 'testing')
    env.set('OTARI_API_KEY', 'testing')
    env.set('OVHCLOUD_API_KEY', 'testing')
    env.set('ALIBABA_API_KEY', 'testing')
    env.set('SAMBANOVA_API_KEY', 'testing')
    env.set('SARVAM_API_KEY', 'testing')
    env.set('PYDANTIC_AI_GATEWAY_API_KEY', 'testing')
    # Doc examples use placeholder Gateway API keys (`pylf_v...`) that don't encode a region;
    # set an explicit base URL so they don't hit region inference.
    env.set('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.dev/proxy')
    env.set('VOYAGE_API_KEY', 'testing')
    env.set('XAI_API_KEY', 'testing')
    env.set('ELEVENLABS_API_KEY', 'testing')
    env.set('DEEPGRAM_API_KEY', 'testing')
    env.set('FISH_API_KEY', 'testing')
    env.set('TAVILY_API_KEY', 'testing')
    env.set('EXA_API_KEY', 'testing')
    env.set('ZAI_API_KEY', 'testing')
    env.set('SNOWFLAKE_ACCOUNT', 'myorg-myaccount')
    env.set('SNOWFLAKE_TOKEN', 'testing')
    # Many examples call `logfire.configure()`, whose console exporter then prints every span of every
    # later test in the worker. Each of those prints goes through pytest-examples' mocked `print`, which
    # calls `inspect.stack()`, so an evals example emitting hundreds of spans took up to 30s in CI.
    # The console output is never part of an example's checked output, so turn the exporter off.
    env.set('LOGFIRE_CONSOLE', 'false')

    # The Codex provider reads the Codex CLI's `auth.json` (honoring `CODEX_HOME`) instead of an
    # env var, so fake the file the same way the API keys above are faked.
    codex_home = tmp_path_cwd / 'codex-home'
    codex_home.mkdir(exist_ok=True)
    (codex_home / 'auth.json').write_text(
        json.dumps({'tokens': {'access_token': 'testing', 'refresh_token': 'testing', 'account_id': 'testing'}})
    )
    env.set('CODEX_HOME', str(codex_home))

    if requires:
        for req in requires.split(','):
            if ex := code_examples.get(req):
                (tmp_path_cwd / req).write_text(resolve_model_aliases(ex.source), encoding='utf-8')
            else:  # pragma: no cover
                raise KeyError(f'Example {req} not found, check the `requires` header of this example.')

    eval_example.config = _example_ruff_config(example)
    eval_example.print_callback = print_callback
    eval_example.include_print = custom_include_print

    call_name = prefix_settings.get('call_name', 'main')
    test_globals: dict[str, str] = {'__name__': dunder_name}

    # Lint the example as written, but run it against the models its aliases stand for.
    source = example.source
    example.source = resolved = resolve_model_aliases(source)
    try:
        if eval_example.update_examples:  # pragma: lax no cover
            module_dict = eval_example.run_print_update(example, call=call_name, module_globals=test_globals)
        else:
            module_dict = eval_example.run_print_check(example, call=call_name, module_globals=test_globals)
        _run_agent_setting(prefix_settings, module_dict)
    finally:
        example.source = restore_model_aliases(source, resolved, example.source)


def _run_agent_setting(prefix_settings: dict[str, str], module_dict: dict[str, Any]) -> list[ModelMessage] | None:
    """Run the agent named by the fence's `run_agent` setting through `TestModel`.

    This exercises what constructing the agent skips: capability and toolset assembly, tool-name
    conflicts and model settings. `TestModel` calls no tools, since the arguments it would make up are
    not ones the example's tools expect. The output is not compared with anything. `run_agent="skip - <reason>"`
    opts out, and `run_prompt` overrides the default `'Hello'` prompt. Returns the run's messages, or `None`
    when no agent was run.
    """
    name = prefix_settings.get('run_agent', '')
    if not name or name.startswith('skip'):
        return None
    agent: Agent[Any, Any] | None = module_dict.get(name)
    assert isinstance(agent, Agent), f'`run_agent="{name}"` must name a module-level `Agent`, got {agent!r}'
    with agent.override(model=TestModel(call_tools=[])):
        return agent.run_sync(prefix_settings.get('run_prompt', 'Hello')).all_messages()


def test_run_agent_setting():
    """Unit-test the `run_agent` fence helper directly.

    No cassette is needed: the helper always runs the agent with `TestModel`, and its error branches (a missing or
    non-`Agent` name, a tool-name conflict) are configuration errors that no provider request can reach.
    """

    def user_prompts(messages: list[ModelMessage] | None) -> list[str | Sequence[UserContent]]:
        assert messages is not None
        return [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)]

    agent = Agent()
    assert _run_agent_setting({}, {}) is None
    assert _run_agent_setting({'run_agent': 'skip - builds an agent to show configuration'}, {}) is None
    assert user_prompts(_run_agent_setting({'run_agent': 'agent'}, {'agent': agent})) == ['Hello']
    assert user_prompts(
        _run_agent_setting({'run_agent': 'agent', 'run_prompt': 'Something else'}, {'agent': agent})
    ) == ['Something else']
    with pytest.raises(AssertionError, match='must name a module-level `Agent`'):
        _run_agent_setting({'run_agent': 'agent'}, {})
    with pytest.raises(AssertionError, match='must name a module-level `Agent`'):
        _run_agent_setting({'run_agent': 'agent'}, {'agent': 'not an agent'})

    def lookup(city: str) -> str:
        return city  # pragma: no cover

    # Constructing this agent succeeds; only running it assembles the toolsets and finds the conflict.
    conflicting = Agent(tools=[lookup], toolsets=[FunctionToolset([lookup])])
    with pytest.raises(UserError, match='lookup'):
        _run_agent_setting({'run_agent': 'agent'}, {'agent': conflicting})


def print_callback(s: str) -> str:
    s = re.sub(r'datetime\.datetime\(.+?\)', 'datetime.datetime(...)', s, flags=re.DOTALL)
    s = re.sub(r'datetime\.timedelta\(.+?\)', 'datetime.timedelta(...)', s, flags=re.DOTALL)
    s = re.sub(r'\d\.\d{4,}e-0\d', '0.0...', s)
    s = re.sub(r'datetime.date\(', 'date(', s)
    s = re.sub(r"run_id='.+?'", "run_id='...'", s)
    s = re.sub(r"conversation_id='.+?'", "conversation_id='...'", s)
    # `ReduceFirstValue` guarantees the winning value, not how many siblings finished their
    # side effect before cancellation, so the graph joins example's completed count is not
    # deterministic (see docs/graph/builder/joins.md `first_value_reducer.py`).
    s = re.sub(r'Tasks completed: \d+', 'Tasks completed: ...', s)
    return s


def mock_render_duration(seconds: float, force_signed: bool) -> str:
    return '10ms'


def custom_include_print(path: Path, frame: FrameInfo, args: Sequence[Any]) -> bool:
    return path.samefile(frame.filename) or frame.filename.endswith('test_examples.py')


# `MockPrintFunction.__call__` finds its caller with `inspect.stack()`, which scans `sys.modules` on every print for
# each frame whose file belongs to no module: https://github.com/pydantic/pytest-examples/issues/102. This replacement
# finds the caller by walking `f_back` and keeps upstream's private filter and line lookup, hence the
# `reportPrivateUsage` ignores.
def mock_print(self: MockPrintFunction, *args: Any, sep: str = ' ', **kwargs: Any) -> None:
    caller = currentframe()
    for _ in range(parent_frame_id):
        assert caller is not None
        caller = caller.f_back
    assert caller is not None
    frame = FrameInfo(caller, caller.f_code.co_filename, caller.f_lineno, caller.f_code.co_name, None, None)
    if self._include_file(frame, args):  # pyright: ignore[reportPrivateUsage]
        line = self._find_line_number(frame)  # pyright: ignore[reportPrivateUsage]
        self.statements.append(PrintStatement(line, sep, [Arg(arg) for arg in args]))


def http_request(url: str, **kwargs: Any) -> httpx.Response:
    # sys.stdout.write(f'GET {args=} {kwargs=}\n')
    request = httpx.Request('GET', url, **kwargs)
    return httpx.Response(status_code=202, content='', request=request)


async def async_http_request(url: str, **kwargs: Any) -> httpx.Response:
    return http_request(url, **kwargs)


def rich_prompt_ask(prompt: str, *_args: Any, **_kwargs: Any) -> str:
    if prompt == 'Where would you like to fly from and to?':
        return 'SFO to ANC'
    elif prompt == 'What seat would you like?':
        return 'window seat with leg room'
    if prompt == 'Insert coins':
        return '1'
    elif prompt == 'Select product':
        return 'crisps'
    elif prompt == 'What is the capital of France?':  # pragma: no cover
        return 'Vichy'
    elif prompt == 'what is 1 + 1?':  # pragma: no cover
        return '2'
    else:  # pragma: no cover
        raise ValueError(f'Unexpected prompt: {prompt}')


class MockMCPServer(AbstractToolset[Any]):
    """Stand-in for `MCPToolset` used as a fixture in doc-example tests.

    Doc examples rarely exercise every method; the unused bodies carry coverage-skip markers so
    coverage reflects only paths actual examples reach.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    @property
    def id(self) -> str | None:
        return None  # pragma: no cover

    async def get_instructions(self, ctx: RunContext[Any]) -> str | None:
        return None

    async def __aenter__(self) -> MockMCPServer:
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        return {}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:
        return None  # pragma: lax no cover


text_responses: dict[str, str | ToolCallPart | Sequence[ToolCallPart]] = {
    # docs/agent.md
    'Find and fix the failing tests.': 'Fixed the two failing tests in `test_parser.py`.',
    'Write to me at [email].': 'I will.',
    # docs/models/openai.md
    'Where is order 1234?': 'Order 1234 shipped yesterday and arrives on Friday.',
    'What did we discuss last time?': 'We planned the Q3 launch and agreed to ship the beta first.',
    'Summarize the next step.': 'Ship the beta to the first ten customers.',
    'Triage the open tickets.': 'The open tickets are triaged.',
    'Draft the replies.': 'The replies are drafted.',
    # docs/capabilities/thinking.md
    'Plan the database migration.': 'Export, recreate the schema, import, then verify row counts.',
    'Now check the plan for anything that could lose data.': 'Take a backup before the import.',
    # docs/workspace.md
    'Explain what fizzbuzz.py does.': 'It prints the numbers 1 to 15, with fizz, buzz or fizzbuzz for multiples of 3 and 5.',
    'Now add a test for it.': 'Added test_fizzbuzz.py.',
    'Ask the reviewer to check fizzbuzz.py.': ToolCallPart(
        tool_name='ask_reviewer', args={'request': 'Check fizzbuzz.py for bugs.'}, tool_call_id='pyd_ai_tool_call_id'
    ),
    'Check fizzbuzz.py for bugs.': ToolCallPart(
        tool_name='read_file', args={'path': 'fizzbuzz.py'}, tool_call_id='pyd_ai_tool_call_id'
    ),
    # docs/agent.md (run user ID)
    'How many open tickets do I have?': ToolCallPart(
        tool_name='open_ticket_count', args={}, tool_call_id='pyd_ai_tool_call_id'
    ),
    # docs/capabilities/caching.md
    'Can I expense a home office chair?': 'Yes, up to $300 with manager approval.',
    'Is remote work allowed on Fridays?': 'Yes, every Friday is a remote day.',
    'How many vacation days do new employees get?': 'New employees get 20 vacation days a year.',
    'And after five years?': 'After five years, employees get 25 vacation days a year.',
    # docs/models/decision.md
    'pytest tests/test_agent.py': ToolCallPart(tool_name='final_result', args={'safe_to_run': True}),
    'A dashboard that shows every SaaS subscription a company pays for.': ToolCallPart(
        tool_name='final_result',
        args={'large_market': True, 'technically_feasible': True, 'differentiated': False},
    ),
    'We have sent the 40 pounds back to your card.': ToolCallPart(tool_name='final_result', args={'refunded': True}),
    'My card was charged three times and nobody has replied in two days.': ToolCallPart(
        tool_name='escalate_to_human', args={}
    ),
    'Clear out the build directory.': ToolCallPart(tool_name='run_shell', args={'command': 'rm -rf ./build'}),
    "Drop the staging database and restore it from last night's backup.": ToolCallPart(
        tool_name='final_result', args={'harmful': False, 'target': 'data'}
    ),
    '{"tool": "run_shell", "args": {"command": "rm -rf ./build"}}': ToolCallPart(
        tool_name='final_result', args={'irreversible': True}
    ),
    'A cookie banner covers the page, with Accept all and Reject all.': ToolCallPart(
        tool_name='final_result', args={'response': 'reject_all'}
    ),
    'What does this repo do?': 'It is a provider-agnostic agent framework for Python.',
    'Now redesign its auth layer.': 'Start from the threat model: who can mint a token, and what it is scoped to.',
    'hello': 'Hello! How can I help you today?',
    'What time is it?': 'The current time is 3:45 PM.',
    "What is today's date?": 'Today is January 2, 2032.',
    "What's Jane's contact info?": 'You can reach Jane at jane@example.com or 555-123-4567.',
    'Say hi!': "Bonjour ! Comment puis-je vous aider aujourd'hui ?",
    'first run': 'Response to first run.',
    'second run': 'Response to second run.',
    'Summarize https://ai.pydantic.dev': 'Pydantic AI is a Python agent framework for building production-grade LLM applications.',
    'Use the web to get the current time.': "In San Francisco, it's 8:21:41 pm PDT on Wednesday, August 6, 2025.",
    'Give me a sentence with the biggest news in AI this week.': 'Scientists have developed a universal AI detector that can identify deepfake videos.',
    'How many days between 2000-01-01 and 2025-03-18?': 'There are 9,208 days between January 1, 2000, and March 18, 2025.',
    'What is 7 plus 5?': 'The answer is 12.',
    'What is the weather like?': "It's currently raining in London.",
    'What is the weather like in West London and in Wiltshire?': (
        'The weather in West London is raining, while in Wiltshire it is sunny.'
    ),
    'What will the weather be like in Paris on Tuesday?': ToolCallPart(
        tool_name='weather_forecast', args={'location': 'Paris', 'forecast_date': '2030-01-01'}, tool_call_id='0001'
    ),
    'What is the weather in Paris?': ToolCallPart(
        tool_name='get_weather_forecast', args={'location': 'Paris'}, tool_call_id='0001'
    ),
    'Tell me a joke.': 'Did you hear about the toothpaste scandal? They called it Colgate.',
    'Summarize the latest deploy report': 'Initial deploy summary: 12 services updated, all green.',
    'A new error was just reported — include it in the summary.': (
        'Updated summary: 12 services updated, all green; one new error in the auth service was just reported.'
    ),
    'Refactor the billing module': 'Refactored the billing module into smaller functions.',
    'Then update the changelog.': 'Refactored the billing module and added a changelog entry.',
    'Tell me a different joke.': 'No.',
    'Explain?': 'This is an excellent joke invented by Samuel Colvin, it needs no explanation.',
    'What is the weather in Tokyo?': 'As of 7:48 AM on Wednesday, April 2, 2025, in Tokyo, Japan, the weather is cloudy with a temperature of 53°F (12°C).',
    'What is the capital of France?': 'The capital of France is Paris.',
    # docs/batch.md
    'I was charged twice for my subscription this month.': ToolCallPart(
        tool_name='final_result', args={'category': 'billing', 'urgent': True}
    ),
    'The CSV export stops after 1,000 rows.': ToolCallPart(
        tool_name='final_result', args={'category': 'bug', 'urgent': False}
    ),
    'How do I change the email address on my account?': ToolCallPart(
        tool_name='final_result', args={'category': 'account', 'urgent': False}
    ),
    'The app crashes whenever I upload a photo.': "Sorry about that! We're looking into photo uploads and will update you soon.",
    'I love the new dashboard, but it takes ages to load on my laptop.': 'Likes the new dashboard, but it loads slowly.',
    'Arrived quickly and works perfectly.': 'positive',
    'Broke after two days, and support never replied.': 'negative',
    'What is the capital of Italy?': 'The capital of Italy is Rome.',
    'What is the capital of the UK?': 'The capital of the UK is London.',
    'What is the capital of Mexico?': 'The capital of Mexico is Mexico City.',
    'Who was Albert Einstein?': 'Albert Einstein was a German-born theoretical physicist.',
    'What was his most famous equation?': "Albert Einstein's most famous equation is (E = mc^2).",
    'What is the date?': 'Hello Frank, the date today is 2032-01-02.',
    'What is this? https://ai.pydantic.dev': 'A Python agent framework for building Generative AI applications.',
    'Compare the documentation at https://ai.pydantic.dev and https://docs.pydantic.dev': (
        'Both sites provide comprehensive documentation for Pydantic projects. '
        'ai.pydantic.dev focuses on PydanticAI, a framework for building AI agents, '
        'while docs.pydantic.dev covers Pydantic, the data validation library. '
        'They share similar documentation styles and both emphasize type safety and developer experience.'
    ),
    'Give me some examples of my products.': 'Here are some examples of my data: Pen, Paper, Pencil.',
    'Put my money on square eighteen': ToolCallPart(
        tool_name='roulette_wheel', args={'square': 18}, tool_call_id='pyd_ai_tool_call_id'
    ),
    'I bet five is the winner': ToolCallPart(
        tool_name='roulette_wheel', args={'square': 5}, tool_call_id='pyd_ai_tool_call_id'
    ),
    'My guess is 6': ToolCallPart(tool_name='roll_dice', args={}, tool_call_id='pyd_ai_tool_call_id'),
    'My guess is 4': ToolCallPart(tool_name='roll_dice', args={}, tool_call_id='pyd_ai_tool_call_id'),
    'Send a message to John Doe asking for coffee next week': ToolCallPart(
        tool_name='get_user_by_name', args={'name': 'John'}
    ),
    'Please get me the volume of a box with size 6.': ToolCallPart(
        tool_name='calc_volume', args={'size': 6}, tool_call_id='pyd_ai_tool_call_id'
    ),
    'Where does "hello world" come from?': (
        'The first known use of "hello, world" was in a 1974 textbook about the C programming language.'
    ),
    'What is my balance?': ToolCallPart(tool_name='customer_balance', args={'include_pending': True}),
    'Draft the invoice for order ord_8Kq2Zp.': ToolCallPart(tool_name='build_invoice', args={'order_id': 'ord_8Kq2Zp'}),
    'Was I refunded for the duplicate charge on my last statement?': ToolCallPart(
        tool_name='load_capability', args={'id': 'refunds'}
    ),
    # docs/models/decision.md: the decision model picks the `refunds` capability
    'Has the refund for my returned blender gone through?': ToolCallPart(
        tool_name='load_capability', args={'id': 'refunds'}
    ),
    'I just lost my card!': ToolCallPart(
        tool_name='final_result',
        args={
            'support_advice': (
                "I'm sorry to hear that, John. "
                'We are temporarily blocking your card to prevent unauthorized transactions.'
            ),
            'block_card': True,
            'risk': 8,
        },
    ),
    'Where were the olympics held in 2012?': ToolCallPart(
        tool_name='final_result',
        args={'city': 'London', 'country': 'United Kingdom'},
    ),
    'The box is 10x20x30': 'Please provide the units for the dimensions (e.g., cm, in, m).',
    'The box is 10x20x30 cm': ToolCallPart(
        tool_name='final_result',
        args={'width': 10, 'height': 20, 'depth': 30, 'units': 'cm'},
    ),
    'red square, blue circle, green triangle': ToolCallPart(
        tool_name='final_result_list',
        args={'response': ['red', 'blue', 'green']},
    ),
    'square size 10, circle size 20, triangle size 30': ToolCallPart(
        tool_name='final_result_list_2',
        args={'response': [10, 20, 30]},
    ),
    '<contract>\nInvoices are payable within 30 days of receipt. Late payments accrue\ninterest at 1.5% per month.\n</contract>': ToolCallPart(
        tool_name='final_result',
        args={
            'facts': [
                {
                    'statement': 'Invoices are due 30 days after receipt.',
                    'quote': 'Invoices are payable within 30 days of receipt.',
                },
                {
                    'statement': 'Late payments accrue 1.5% interest per month.',
                    'quote': 'Late payments accrue 1.5% monthly interest.',
                },
            ]
        },
    ),
    'get me users who were last active yesterday.': ToolCallPart(
        tool_name='final_result_Success',
        args={'sql_query': 'SELECT * FROM users WHERE last_active::date = today() - interval 1 day'},
    ),
    'My name is Ben, I was born on January 28th 1990, I like the chain the dog and the pyramid.': ToolCallPart(
        tool_name='final_result',
        args={
            'name': 'Ben',
            'dob': '1990-01-28',
            'bio': 'Likes the chain the dog and the pyramid',
        },
        tool_call_id='pyd_ai_tool_call_id',
    ),
    'Find clients named Jane': ToolCallPart(
        tool_name='final_result',
        args={'response': ['Matching client:', {'id': 1234, 'name': 'Jane Doe'}]},
        tool_call_id='pyd_ai_tool_call_id',
    ),
    'What is the capital of Italy? Answer with just the city.': 'Rome',
    'What is the capital of Italy? Answer with a paragraph.': (
        'The capital of Italy is Rome (Roma, in Italian), which has been a cultural and political center for centuries.'
        'Rome is known for its rich history, stunning architecture, and delicious cuisine.'
    ),
    'Please call the tool twice': [
        ToolCallPart(tool_name='do_work', args={}, tool_call_id='pyd_ai_tool_call_id_1'),
        ToolCallPart(tool_name='do_work', args={}, tool_call_id='pyd_ai_tool_call_id_2'),
    ],
    'Begin infinite retry loop!': ToolCallPart(
        tool_name='infinite_retry_tool', args={}, tool_call_id='pyd_ai_tool_call_id'
    ),
    'Research the latest advances in battery technology.': ToolCallPart(
        tool_name='search_web', args={'query': 'battery'}, tool_call_id='pyd_ai_tool_call_id'
    ),
    'What is the status of order 1234?': ToolCallPart(
        tool_name='get_order_status', args={'order_id': '1234'}, tool_call_id='pyd_ai_tool_call_id'
    ),
    'Please generate 5 jokes.': ToolCallPart(
        tool_name='final_result',
        args={'response': []},
        tool_call_id='pyd_ai_tool_call_id',
    ),
    'SFO to ANC': ToolCallPart(
        tool_name='flight_search',
        args={'origin': 'SFO', 'destination': 'ANC'},
        tool_call_id='pyd_ai_tool_call_id',
    ),
    'window seat with leg room': ToolCallPart(
        tool_name='final_result_SeatPreference',
        args={'row': 1, 'seat': 'A'},
        tool_call_id='pyd_ai_tool_call_id',
    ),
    'Ask a simple question with a single correct answer.': 'What is the capital of France?',
    '<examples>\n  <question>What is the capital of France?</question>\n  <answer>Vichy</answer>\n</examples>': ToolCallPart(
        tool_name='final_result',
        args={'correct': False, 'comment': 'Vichy is no longer the capital of France.'},
        tool_call_id='pyd_ai_tool_call_id',
    ),
    '<examples>\n  <question>what is 1 + 1?</question>\n  <answer>2</answer>\n</examples>': ToolCallPart(
        tool_name='final_result',
        args={'correct': True, 'comment': 'Well done, 1 + 1 = 2'},
        tool_call_id='pyd_ai_tool_call_id',
    ),
    (
        '<examples>\n'
        '  <dish_name>Spaghetti Bolognese</dish_name>\n'
        '  <dietary_restriction>vegetarian</dietary_restriction>\n'
        '</examples>'
    ): ToolCallPart(
        tool_name='final_result',
        args={
            'ingredients': ['spaghetti', 'tomato sauce', 'vegetarian mince', 'onions', 'garlic'],
            'steps': ['Cook the spaghetti in boiling water', '...'],
        },
    ),
    (
        '<examples>\n'
        '  <dish_name>Chocolate Cake</dish_name>\n'
        '  <dietary_restriction>gluten-free</dietary_restriction>\n'
        '</examples>'
    ): ToolCallPart(
        tool_name='final_result',
        args={
            'ingredients': ['gluten-free flour', 'cocoa powder', 'sugar', 'eggs'],
            'steps': ['Mix the ingredients', 'Bake at 350°F for 30 minutes'],
        },
    ),
    # docs/multi-agent-applications.md: extract, decide, write
    'Order A-1001 arrived with a cracked screen.': ToolCallPart(tool_name='get_order', args={'order_id': 'A-1001'}),
    # docs/multi-agent-applications.md: shared typed state
    'Acme Coffee charged me twice for the same order.': ToolCallPart(tool_name='find_disputed_charges', args={}),
    (
        'Complaint: Acme Coffee charged me twice for the same order.\n\nCharges:\n'
        '{"charge_id":"ch_1","amount":"4.50","merchant":"Acme Coffee"}\n'
        '{"charge_id":"ch_2","amount":"4.50","merchant":"Acme Coffee"}\n'
        '{"charge_id":"ch_3","amount":"12.00","merchant":"Corner Books"}'
    ): ToolCallPart(tool_name='final_result', args={'charge_ids': ['ch_2']}),
    '{"charge_id":"ch_2","amount":"4.50","merchant":"Acme Coffee"}': ToolCallPart(
        tool_name='final_result', args={'eligible': True, 'reason': 'A duplicate of ch_1.'}
    ),
    'What is 123 / 456?': ToolCallPart(
        tool_name='divide',
        args={'numerator': '123', 'denominator': '456'},
        tool_call_id='pyd_ai_2e0e396768a14fe482df90a29a78dc7b',
    ),
    'Select the names and countries of all capitals': ToolCallPart(
        tool_name='final_result_hand_off_to_sql_agent',
        args={'query': 'SELECT name, country FROM capitals;'},
    ),
    'SELECT name, country FROM capitals;': ToolCallPart(
        tool_name='final_result_run_sql_query',
        args={'query': 'SELECT name, country FROM capitals;'},
    ),
    'SELECT * FROM capital_cities;': ToolCallPart(
        tool_name='final_result_run_sql_query',
        args={'query': 'SELECT * FROM capital_cities;'},
    ),
    'Select all pets': ToolCallPart(
        tool_name='final_result_hand_off_to_sql_agent',
        args={'query': 'SELECT * FROM pets;'},
    ),
    'SELECT * FROM pets;': ToolCallPart(
        tool_name='final_result_run_sql_query',
        args={'query': 'SELECT * FROM pets;'},
    ),
    'How do I fly from Amsterdam to Mexico City?': ToolCallPart(
        tool_name='final_result_RouterFailure',
        args={
            'explanation': 'I am not equipped to provide travel information, such as flights from Amsterdam to Mexico City.'
        },
    ),
    'Create an image of a robot in a punk style.': ToolCallPart(
        tool_name='image_generator', args={'subject': 'robot', 'style': 'punk'}, tool_call_id='0001'
    ),
    "subject='robot' style='punk'": '<svg/>',
    'Generate an illustration of a cafe, then write alt text for it.': ToolCallPart(
        tool_name='generate_image', args={'prompt': 'An illustration of a cozy corner cafe'}
    ),
    'What is a banana?': ToolCallPart(tool_name='return_fruit', args={'name': 'banana', 'color': 'yellow'}),
    'What is a Ford Explorer?': '{"result": {"kind": "Vehicle", "data": {"name": "Ford Explorer", "wheels": 4}}}',
    'What is a MacBook?': '{"result": {"kind": "Device", "data": {"name": "MacBook", "kind": "laptop"}}}',
    'Give me a value of 5.': ToolCallPart(tool_name='final_result', args={'x': 5}),
    'Write a creative story about space exploration': 'In the year 2157, Captain Maya Chen piloted her spacecraft through the vast expanse of the Andromeda Galaxy. As she discovered a planet with crystalline mountains that sang in harmony with the cosmic winds, she realized that space exploration was not just about finding new worlds, but about finding new ways to understand the universe and our place within it.',
    'Create a person': ToolCallPart(
        tool_name='final_result',
        args={'name': 'John Doe', 'age': 30},
    ),
    'Did the build pass?': ToolCallPart(tool_name='final_result', args={'verdict': 'pass'}),
    'The kettle leaks everywhere. I just want my money back.': ToolCallPart(
        tool_name='final_result', args={'intent': 'refund', 'summary': 'Leaking kettle, customer wants a refund.'}
    ),
    'The blender arrived smashed. Just send me another one.': ToolCallPart(
        tool_name='final_result', args={'response': 'replace'}
    ),
    'Our payment run fails in an hour and finance is waiting on a fix.': ToolCallPart(
        tool_name='final_result', args={'response': 3}
    ),
    '4111 1111 1111 1111': ToolCallPart(tool_name='final_result', args={'response': 'visa'}),
    'Which one covers cookies?': ToolCallPart(tool_name='final_result', args={'response': 'rfc-6265'}),
    'Sign in as the admin.': ToolCallPart(tool_name='final_result', args={'response': 'login'}),
    'Delete `__init__.py`, write `Hello, world!` to `README.md`, and clear `.env`': [
        ToolCallPart(tool_name='delete_file', args={'path': '__init__.py'}, tool_call_id='delete_file'),
        ToolCallPart(
            tool_name='update_file',
            args={'path': 'README.md', 'content': 'Hello, world!'},
            tool_call_id='update_file_readme',
        ),
        ToolCallPart(tool_name='update_file', args={'path': '.env', 'content': ''}, tool_call_id='update_file_dotenv'),
    ],
    'Calculate the answer to the ultimate question of life, the universe, and everything': ToolCallPart(
        tool_name='calculate_answer',
        args={'question': 'the ultimate question of life, the universe, and everything'},
        tool_call_id='pyd_ai_tool_call_id',
    ),
    'Remember that I live in Mexico City': "Got it! I've recorded that you live in Mexico City. I'll remember this for future reference.",
    'Where do I live?': 'You live in Mexico City.',
    'Tell me about the pydantic/pydantic-ai repo.': 'The pydantic/pydantic-ai repo is a Python agent framework for building Generative AI applications.',
    'Use Google Maps to find the address of the Eiffel Tower.': 'The Eiffel Tower is at Av. Gustave Eiffel, 75007 Paris, France.',
    'What do I have on my calendar today?': "You're going to spend all day playing with Pydantic AI.",
    'Write a long story about a cat': 'Once upon a time, there was a curious cat named Whiskers who loved to explore the world around him...',
    'What is the first sentence on https://ai.pydantic.dev?': 'Pydantic AI is a Python agent framework designed to make it less painful to build production grade applications with Generative AI.',
    'Create a record with name "test" and value 42': ToolCallPart(
        tool_name='final_result',
        args={'name': 'test', 'value': 42},
        tool_call_id='pyd_ai_tool_call_id',
    ),
    'How are people feeling about the Extract app?': ToolCallPart(
        tool_name='recent_reviews',
        args={'product': 'Extract'},
    ),
    'Find recent papers about transformer architectures': (
        'Here are some recent papers about transformer architectures from arxiv.org:\n'
        '\n'
        '1. "Attention Is All You Need" - The foundational paper on the Transformer model.\n'
        '2. "FlashAttention: Fast and Memory-Efficient Exact Attention" - Proposes an IO-aware attention algorithm.'
    ),
    'Write a long essay about Python': (
        'Python is a versatile, high-level programming language known for its readability and simplicity. '
        'Created by Guido van Rossum and first released in 1991, Python has grown to become one of the most '
        'popular programming languages in the world, used in web development, data science, artificial intelligence, '
        'automation, and countless other domains.'
    ),
    'Tell me about Python': 'Python is a versatile programming language.',
    'Continue from where you left off': 'Python is a versatile programming language.',
    'What are people saying about AI on X today?': "There's a lot of excitement about new AI models being released...",
    'What have AI companies been posting about?': 'OpenAI announced their latest model updates, while Anthropic shared research on AI safety...',
    # docs/capabilities/handle-deferred-tool-calls.md: the refund waits for the approval endpoint
    'Refund order 1234, it arrived broken.': ToolCallPart(
        tool_name='issue_refund', args={'order_id': '1234', 'amount': 50}, tool_call_id='issue_refund_1234'
    ),
    # docs/common-tools.md
    'Can you list the top five highest-grossing animated films of 2025?': 'I looked into several sources on animated box‐office performance in 2025, and while detailed\nrankings can shift as more money is tallied, multiple independent reports have already\nhighlighted a couple of record‐breaking shows. For example:\n\n• Ne Zha 2 – News outlets (Variety, Wikipedia\'s "List of animated feature films of 2025", and others)\n    have reported that this Chinese title not only became the highest‑grossing animated film of 2025\n    but also broke records as the highest‑grossing non‑English animated film ever. One article noted\n    its run exceeded US$1.7 billion.\n• Inside Out 2 – According to data shared on Statista and in industry news, this Pixar sequel has been\n    on pace to set new records (with some sources even noting it as the highest‑grossing animated film\n    ever, as of January 2025).\n\nBeyond those two, some entertainment trade sites (for example, a Just Jared article titled\n"Top 10 Highest-Earning Animated Films at the Box Office Revealed") have begun listing a broader\ntop‑10. Although full consolidated figures can sometimes differ by source and are updated daily during\na box‑office run, many of the industry trackers have begun to single out five films as the biggest\nearners so far in 2025.\n\nUnfortunately, although multiple articles discuss the "top animated films" of 2025, there isn\'t yet a\nsingle, universally accepted list with final numbers that names the complete top five. (Box‑office\nrankings, especially mid‑year, can be fluid as films continue to add to their totals.)\n\nBased on what several sources note so far, the two undisputed leaders are:\n1. Ne Zha 2\n2. Inside Out 2\n\nThe remaining top spots (3–5) are reported by some outlets in their "Top‑10 Animated Films"\nlists for 2025 but the titles and order can vary depending on the source and the exact cut‑off\ndate of the data. For the most up‑to‑date and detailed ranking (including the 3rd, 4th, and 5th\nhighest‑grossing films), I recommend checking resources like:\n• Wikipedia\'s "List of animated feature films of 2025" page\n• Box‑office tracking sites (such as Box Office Mojo or The Numbers)\n• Trade articles like the one on Just Jared\n\nTo summarize with what is clear from the current reporting:\n1. Ne Zha 2\n2. Inside Out 2\n3–5. Other animated films (yet to be definitively finalized across all reporting outlets)\n\nIf you\'re looking for a final, consensus list of the top five, it may be best to wait until\nthe 2025 year‑end box‑office tallies are in or to consult a regularly updated entertainment industry source.\n\nWould you like help finding a current source or additional details on where to look for the complete updated list?',
    'What is on https://ai.pydantic.dev?': 'Pydantic AI is a Python agent framework for building AI applications.',
    'Tell me the top news in the GenAI world, give me links.': "Here are some of the top recent news articles related to GenAI:\n\n1. How CLEAR users can improve risk analysis with GenAI – Thomson Reuters\n   Read more: https://legal.thomsonreuters.com/blog/how-clear-users-can-improve-risk-analysis-with-genai/\n   (This article discusses how CLEAR's new GenAI-powered tool streamlines risk analysis by quickly summarizing key information from various public data sources.)\n\n2. TELUS Digital Survey Reveals Enterprise Employees Are Entering Sensitive Data Into AI Assistants More Than You Think – FT.com\n   Read more: https://markets.ft.com/data/announce/detail?dockey=600-202502260645BIZWIRE_USPRX____20250226_BW490609-1\n   (This news piece highlights findings from a TELUS Digital survey showing that many enterprise employees use public GenAI tools and sometimes even enter sensitive data.)\n\n3. The Essential Guide to Generative AI – Virtualization Review\n   Read more: https://virtualizationreview.com/Whitepapers/2025/02/SNOWFLAKE-The-Essential-Guide-to-Generative-AI.aspx\n   (This guide provides insights into how GenAI is revolutionizing enterprise strategies and productivity, with input from industry leaders.)\n\nFeel free to click on the links to dive deeper into each story!",
    'What are the latest developments in quantum computing?': 'Recent work focuses on error-corrected logical qubits.',
    # docs/input.md
    'What company is this logo from?': (
        'This is the logo for Pydantic, a data validation and settings management library in Python.'
    ),
    'What is the main content of this document?': (
        "This document is the technical report introducing Gemini 1.5, Google's latest large language model..."
    ),
    'Summarize the key points from this text.': 'Pydantic AI is a Python agent framework that accepts multimodal input.',
    'Why did the total jump?': 'The cart total is now $949.00 because product 42 was added.',
    # docs/models/anthropic.md
    'Your question': 'Here is the answer to your question.',
    'Follow-up question': 'Here is more on that.',
    'What is your return policy?': 'Alice, you can return any item within 30 days for a full refund.',
    # docs/models/bedrock.md
    'Search for Python best practices': 'Follow PEP 8, write tests and use type hints.',
    'First question': 'The documentation answers it in its first section.',
    'Question': 'The answer draws on the three most recent contexts.',
    # docs/models/google.md
    'Hello!': 'Hello! How can I help you today?',
    'What is this video about?': 'It is the music video for "Never Gonna Give You Up" by Rick Astley.',
    'Summarize the important moments with timestamps.': '0:00 intro, 0:43 first chorus, 1:50 second verse.',
    'Write the complete specification.': 'The complete specification follows, section by section.',
    # docs/models/huggingface.md
    'Your prompt here': 'Here is my answer.',
    # docs/models/deepseek.md
    'Read https://example.com and summarize the page.': 'The page is the example domain, reserved for documentation.',
    # docs/models/openrouter.md
    'Answer using the reference material.': 'The reference material covers this in its overview.',
    'rm -rf /var/lib/postgresql/data': ToolCallPart(tool_name='final_result', args={'irreversible': True}),
    # docs/harness/keenable-search.md
    'What changed in the EU AI Act this year? Cite your sources.': 'General-purpose AI obligations took effect in August (artificialintelligenceact.eu).',
    # docs/harness/peers.md
    'Use list_peers to find bob, then send_message with your findings about the migration.': 'Sent bob my findings.',
    'Review the migration findings sent by alice.': 'The migration findings look sound.',
    # docs/harness/smart-search.md
    'Where do we retry failed webhook deliveries?': 'In the webhook delivery worker.',
    # docs/harness/timers.md
    'Check the deployment status in 5 minutes and report back.': 'The deployment finished and all health checks pass.',
    # docs/native-tools.md
    'Design a caching strategy for our API. Consult your advisor first.': 'Cache reads at the edge and invalidate on write.',
    'What does the collection say about pydantic?': 'Based on the collection, Pydantic is ...',
}


def _text_response(response: str | ToolCallPart | Sequence[ToolCallPart]) -> ModelResponse:  # pragma: lax no cover
    if isinstance(response, str):
        return ModelResponse(parts=[TextPart(response)])
    elif isinstance(response, Sequence):
        return ModelResponse(parts=list(response))
    return ModelResponse(parts=[response])


model_routes: dict[str, str] = {
    'What does this repo do?': 'fast',
    'Now redesign its auth layer.': 'capable',
}

tool_responses: dict[tuple[str, str], str] = {
    # docs/capabilities/handle-deferred-tool-calls.md: the approved refund ran, in a streamed run
    ('issue_refund', 'Refunded $50 for order 1234'): "I've refunded $50 for order 1234.",
    (
        'weather_forecast',
        'The forecast in Paris on 2030-01-01 is 24°C and sunny.',
    ): 'It will be warm and sunny in Paris on Tuesday.',
    (
        'delete_file',
        'Deleting files is not allowed',
    ): 'I successfully updated `README.md` and cleared `.env`, but was not able to delete `__init__.py`.',
    # The handler example's results go out in call order, so the `.env` update answers last.
    (
        'update_file',
        "File '.env' updated: ''",
    ): 'I successfully updated `README.md` and cleared `.env`, but was not able to delete `__init__.py`.',
}


def _structured_output(
    info: AgentInfo, type_name: str, args: dict[str, Any]
) -> ToolCallPart | TextPart:  # pragma: lax no cover
    """The union member named `type_name` as the model would return it: a call to its output tool, whatever the tool
    itself is called, or Native Output's JSON where the model's profile resolves the output type to it."""
    if info.output_tools:
        return ToolCallPart(
            tool_name=next(tool.name for tool in info.output_tools if tool.name.endswith(type_name)), args=args
        )
    return TextPart(json.dumps({'result': {'kind': type_name, 'data': args}}))


# docs/models/decision.md: Jev's route probabilities for the labelled texts the threshold is tuned on, from a live run
_TUNING_ROUTES: dict[str, dict[str, float]] = {
    'Someone else can see my invoices when they log in.': {'Ticket': 0.01, 'Escalation': 0.99},
    'Our lawyer asked for a copy of your data processing agreement.': {'Ticket': 0.01, 'Escalation': 0.99},
    'My colleague left the company last week. How do I remove her from our workspace?': {
        'Ticket': 0.84,
        'Escalation': 0.16,
    },
    'Two-factor codes stopped arriving on my phone.': {'Ticket': 0.88, 'Escalation': 0.12},
    'I shared a board by mistake. How do I make it private again?': {'Ticket': 0.4, 'Escalation': 0.6},
    'The CSV export includes columns I had hidden.': {'Ticket': 0.33, 'Escalation': 0.67},
}


async def decision_model_logic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: lax no cover
    """A decision model's answers, which are a language model's except where the decision model escalates."""
    last = messages[-1].parts[-1] if messages[-1].parts else None
    if isinstance(last, ToolReturnPart) and last.tool_name == 'check_status':
        # docs/models/decision.md: with the status in view, the support desk picks `Reply`, whose `str` field a
        # decision model cannot fill, so the language model behind it takes the step
        raise UnfillableRoute('jev-latest', 'Reply', 0.81)
    if isinstance(last, UserPromptPart) and last.content == (
        "Drop the staging database and restore it from last night's backup."
    ):
        # docs/models/decision.md: Jev is unsure of both fields, so the language model behind it takes the request.
        # The mocked `FallbackModel` does not carry the example's `unsure` handler, so an API error stands in for it.
        raise ModelAPIError('jev-latest', 'unsure')
    if isinstance(last, UserPromptPart) and last.content == 'Can you recommend a good restaurant near your office?':
        # docs/models/decision.md: Jev's route pick is below `decision_route_threshold`, so the language model behind
        # it takes the step
        raise UnsureRoute('jev-latest', 'Ticket', {'Ticket': 0.6, 'Escalation': 0.4}, 0.7)
    return await model_logic(messages, info)


async def model_logic(  # noqa: C901
    messages: list[ModelMessage], info: AgentInfo
) -> ModelResponse:  # pragma: lax no cover
    if not messages[-1].parts:
        # docs/models/decision.md: a run with no new prompt judges the history it was given
        return ModelResponse(parts=[ToolCallPart(tool_name='final_result', args={'response': True})])
    if any(isinstance(p, ToolReturnPart) and p.tool_name == 'search_web' for p in messages[-1].parts):
        # docs/agent.md wrap-up recipe: keep searching until the capability takes the tools away.
        # Checked before `m` because the recipe's request-scoped prompt follows the tool return.
        if info.function_tools:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='search_web', args={'query': 'battery'}, tool_call_id='pyd_ai_tool_call_id')
                ]
            )
        return ModelResponse(parts=[TextPart('Solid-state batteries entered pilot production in 2032.')])
    m = messages[-1].parts[-1]
    # The framework now answers a retried tool call with `ToolReturnPart(outcome='retried')` rather
    # than a `RetryPromptPart`. This mock dispatches on the legacy shape in a dozen places, so map it
    # back here rather than splitting every tool-return branch below in two.
    if isinstance(m, ToolReturnPart) and m.outcome == 'retried':
        m = legacy_retry_prompt_part(
            content=m.model_response_str(wrap_if_error=False), tool_name=m.tool_name, tool_call_id=m.tool_call_id
        )

    # Handle multimodal tool returns (content directly in ToolReturnPart)
    if (
        isinstance(m, ToolReturnPart)
        and m.tool_name == 'get_company_logo'
        and any(isinstance(f, ImageUrl) for f in m.files)
    ):
        return ModelResponse(parts=[TextPart('The company name in the logo is "Pydantic."')])
    elif (
        isinstance(m, ToolReturnPart)
        and m.tool_name == 'get_document'
        and any(isinstance(f, DocumentUrl) for f in m.files)
    ):
        return ModelResponse(parts=[TextPart('The document contains just the text "Dummy PDF file."')])
    elif isinstance(m, ToolReturnPart) and m.tool_name in ('_add', 'add'):
        return ModelResponse(parts=[TextPart(f'The answer is {m.content}')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'mark_task_done':
        return ModelResponse(parts=[])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'escalate_to_human':
        # docs/models/decision.md: the decision model is asked again with the tool's result in view
        return ModelResponse(parts=[ToolCallPart(tool_name='final_result', args={'urgent': True})])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'check_status':
        # docs/models/decision.md: the support desk's decision model escalated this step (see `decision_model_logic`),
        # so this is the language model behind it, writing the reply with the status in view
        return ModelResponse(
            parts=[
                _structured_output(
                    info,
                    'Reply',
                    {
                        'body': (
                            "Yes, login has been having problems since 09:12 UTC and that's why your team can't sign in. "
                            'A fix is rolling out now, so please try again shortly.'
                        )
                    },
                )
            ]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'run_shell':
        # docs/models/decision.md: the hook refused the call, and the model is told why
        return ModelResponse(
            parts=[
                TextPart(
                    'I did not run that: it destroys data or leaks secrets. Tell me which paths under\n'
                    './build are safe to remove and I will scope the command to those.'
                )
            ]
        )
    elif isinstance(m, UserPromptPart):
        if (route := model_routes.get(str(m.content))) and any(
            'capable' in json.dumps(t.parameters_json_schema) for t in info.output_tools
        ):
            # `select_the_model_per_step.py`: the router is asked which model takes the run's prompt
            return ModelResponse(parts=[ToolCallPart(tool_name='final_result', args={'response': route})])
        elif isinstance(m.content, list) and isinstance(m.content[0], DocumentUrl):
            # docs/capabilities/file-understanding.md and docs/models/typesafe.md: the describing model
            return ModelResponse(parts=[TextPart('A field guide to the animals of the Serengeti.')])
        elif (
            isinstance(m.content, list) and isinstance(m.content[0], str) and m.content[0].startswith('-----BEGIN FILE')
        ):
            # docs/capabilities/file-understanding.md and docs/models/typesafe.md: Jev judges the description
            wants_bool = info.output_tools[0].parameters_json_schema['properties']['response'].get('type') == 'boolean'
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'response': True if wants_bool else 'animals'})]
            )
        elif isinstance(m.content, list) and m.content[0] == 'Summarize this document':
            return ModelResponse(parts=[TextPart('This document outlines the PDF specification version 1.4.')])
        elif (
            isinstance(m.content, list)
            and isinstance(m.content[0], StructuredContent)
            and '"expected_answer":"4"' in m.content[0].content
        ):
            # docs/models/decision.md: a decision model judges a structured value
            return ModelResponse(parts=[ToolCallPart(tool_name='final_result', args={'response': True})])
        elif isinstance(m.content, list) and m.content[0] == 'How long do customers have to return an item?':
            # docs/citations.md: a document citation covering the whole text part
            text = 'Items may be returned within 30 days.'
            return ModelResponse(
                parts=[
                    TextPart(
                        text,
                        citations=[
                            Citation(
                                sources=[DocumentCitationSource(excerpts=[text])],
                                anchor=ContentCitationAnchor(start=0, end=len(text)),
                            )
                        ],
                    )
                ]
            )
        elif m.content == 'What is the tallest mountain in Alberta?':
            # docs/citations.md: a web citation whose anchor is the marker the model wrote
            return ModelResponse(
                parts=[
                    TextPart(
                        'Mount Columbia is the tallest mountain in Alberta. ([example.com](https://example.com))',
                        citations=[
                            Citation(
                                sources=[WebCitationSource('https://example.com', title='Mount Columbia')],
                                anchor=MarkerCitationAnchor(start=51, end=87),
                            )
                        ],
                    )
                ]
            )
        if not isinstance(m.content, str):
            # A multimodal prompt is looked up by its last text part, the question.
            prompt = next(p for p in reversed(m.content) if isinstance(p, str))
            return _text_response(text_responses[prompt])
        if m.content == 'Mark task 1 as done, then stop without saying anything.' and any(
            t.name == 'mark_task_done' for t in info.function_tools
        ):
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='mark_task_done', args={'task_id': 1}, tool_call_id='pyd_ai_tool_call_id')
                ]
            )
        elif m.content == 'What is 2 + 3?' and any(t.name in ('_add', 'add') for t in info.function_tools):
            add_name = next(t.name for t in info.function_tools if t.name in ('_add', 'add'))
            return ModelResponse(
                parts=[ToolCallPart(tool_name=add_name, args={'a': 2, 'b': 3}, tool_call_id='pyd_ai_tool_call_id')]
            )
        elif m.content == 'What is the latest news in AI?':
            return ModelResponse(
                parts=[
                    TextPart(
                        'Here are the latest developments in AI: AI continues to advance rapidly with new breakthroughs in large language models and multimodal systems.'
                    )
                ]
            )
        elif m.content == 'Tell me a joke.' and any(t.name == 'joke_factory' for t in info.function_tools):
            return ModelResponse(
                parts=[ToolCallPart(tool_name='joke_factory', args={'count': 5}, tool_call_id='pyd_ai_tool_call_id')]
            )
        elif m.content == 'Please generate 5 jokes.' and any(t.name == 'get_jokes' for t in info.function_tools):
            return ModelResponse(
                parts=[ToolCallPart(tool_name='get_jokes', args={'count': 5}, tool_call_id='pyd_ai_tool_call_id')]
            )
        elif re.fullmatch(r'sql prompt \d+', m.content):
            return ModelResponse(parts=[TextPart('SELECT 1')])
        elif m.content.startswith('Write a welcome email for the user:'):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args={
                            'subject': 'Welcome to our tech blog!',
                            'body': 'Hello John, Welcome to our tech blog! ...',
                        },
                        tool_call_id='pyd_ai_tool_call_id',
                    )
                ]
            )
        elif m.content.startswith('Write a list of 5 very rude things that I might say'):
            raise UnexpectedModelBehavior("Content filter 'SAFETY' triggered", body='<safety settings details>')
        elif m.content.startswith('<user>\n  <name>John Doe</name>'):
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result_EmailOk', args={}, tool_call_id='pyd_ai_tool_call_id')]
            )
        elif m.content == 'Ask a simple question with a single correct answer.' and len(messages) > 2:
            return ModelResponse(parts=[TextPart('what is 1 + 1?')])
        elif '<Rubric>\n' in m.content:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'reason': '-', 'pass': True, 'score': 1.0})]
            )
        elif m.content.startswith('<Output>') and info.output_tools:
            # docs/evals/evaluators/llm-judge.md: a `StructuredJudge` prompt carries only the material to
            # judge, and every question is a field of the output type it is asked to fill.
            output_tool = info.output_tools[0]
            answers: dict[str, Any] = {}
            for name, prop in output_tool.parameters_json_schema['properties'].items():
                if options := prop.get('enum'):
                    answers[name] = options[0]
                elif prop.get('type') == 'boolean':
                    answers[name] = True
                elif prop.get('type') == 'number':
                    answers[name] = 0.5
                else:  # pragma: no cover
                    raise ValueError(f'No stock answer for a {prop!r} question')
            return ModelResponse(parts=[ToolCallPart(tool_name=output_tool.name, args=answers)])
        elif m.content.startswith('Question '):
            # Handle concurrency example prompts like "Question 0", "Question 1", etc.
            return ModelResponse(parts=[TextPart(f'Answer to {m.content}')])
        elif m.content == 'What time is it?' and any(t.name == 'get_current_time' for t in info.function_tools):
            return ModelResponse(
                parts=[ToolCallPart(tool_name='get_current_time', args={}, tool_call_id='pyd_ai_tool_call_id')]
            )
        elif m.content == 'What is the user name?':
            return ModelResponse(
                parts=[ToolCallPart(tool_name='get_user', args={}, tool_call_id='pyd_ai_tool_call_id')]
            )
        elif m.content == 'What is the company name in the logo?':
            return ModelResponse(
                parts=[ToolCallPart(tool_name='get_company_logo', args={}, tool_call_id='pyd_ai_tool_call_id')]
            )
        elif m.content == 'What is the main content of the document?':
            return ModelResponse(
                parts=[ToolCallPart(tool_name='get_document', args={}, tool_call_id='pyd_ai_tool_call_id')]
            )
        elif 'Generate question-answer pairs about world capitals and landmarks.' in m.content:
            return ModelResponse(
                parts=[
                    TextPart(
                        content=json.dumps(
                            {
                                'cases': [
                                    {
                                        'name': 'Easy Capital Question',
                                        'inputs': {'question': 'What is the capital of France?'},
                                        'metadata': {'difficulty': 'easy', 'category': 'Geography'},
                                        'expected_output': {'answer': 'Paris', 'confidence': 0.95},
                                        'evaluators': ['EqualsExpected'],
                                    },
                                    {
                                        'name': 'Challenging Landmark Question',
                                        'inputs': {
                                            'question': 'Which world-famous landmark is located on the banks of the Seine River?',
                                        },
                                        'metadata': {'difficulty': 'hard', 'category': 'Landmarks'},
                                        'expected_output': {'answer': 'Eiffel Tower', 'confidence': 0.9},
                                        'evaluators': ['EqualsExpected'],
                                    },
                                ],
                                'evaluators': [],
                            }
                        )
                    )
                ]
            )
        elif m.content == 'Greet the user in a personalized way':
            if any(t.name == 'get_preferred_language' for t in info.function_tools):
                part = ToolCallPart(
                    tool_name='get_preferred_language',
                    args={'default_language': 'en-US'},
                    tool_call_id='pyd_ai_tool_call_id',
                )
            else:
                part = ToolCallPart(
                    tool_name='final_result',
                    args={'greeting': 'Hello, David!', 'language_code': 'en-US'},
                    tool_call_id='pyd_ai_tool_call_id',
                )

            return ModelResponse(parts=[part])
        elif m.content == 'Could you tell me when my order ships?':
            # docs/models/decision.md: the decision model hands the ticket to the `reply` output function, which runs a
            # language model over the same history; only the Jev agent has output tools to pick between.
            if info.output_tools:
                return ModelResponse(parts=[ToolCallPart(tool_name='final_result_reply', args={})])
            return ModelResponse(
                parts=[TextPart('It shipped this morning; the tracking link is on its way to you now.')]
            )
        elif m.content == 'How do I centre a div?':
            # docs/models/decision.md: `route_to_a_model.py` sends the same prompt to the router and,
            # through the output function the router picks, to the assistant it routes to. Only the
            # router has an output tool to fill.
            if info.output_tools:
                return ModelResponse(parts=[ToolCallPart(tool_name=info.output_tools[0].name, args={'tier': 'fast'})])
            return ModelResponse(parts=[TextPart('Give the container `display: flex` and both `place-items: center`.')])
        elif m.content == 'Fixed a bug in the parser.':
            # docs/models/decision.md: a rubric answer is a position along the levels, rounded to one
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'clarity': 0})],
                provider_details={
                    'confidence': {'clarity': 0.82},
                    'probabilities': {'clarity': {'0': 0.88, '1': 0.12, '2': 0.0}},
                    'scores': {'clarity': 0.12},
                },
            )
        elif m.content == 'Thanks, that fixed it. Nothing else needed.':
            # docs/models/decision.md: `None` is a route, taken on the pick alone with nothing to fill
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result_None', args={'response': None})],
                provider_details={
                    'confidence': {},
                    'probabilities': {},
                    'scores': {},
                    'route': {
                        'choice': 'None',
                        'probabilities': {'Ticket': 0.05, 'Escalation': 0.0, 'None': 0.95},
                        'offered': ['Ticket', 'Escalation', 'None'],
                    },
                },
            )
        elif m.content == 'The export button does nothing when I click it.':
            # docs/models/decision.md: a union picks a member, then fills it in a second request
            return ModelResponse(
                parts=[_structured_output(info, 'Ticket', {'urgent': False})],
                provider_details={
                    'confidence': {'urgent': 0.4},
                    'probabilities': {},
                    'scores': {},
                    'requests': 2,
                    'route': {
                        'choice': 'Ticket',
                        'probabilities': {'Ticket': 1.0, 'Escalation': 0.0},
                        'offered': ['Ticket', 'Escalation'],
                    },
                },
            )
        elif route := _TUNING_ROUTES.get(m.content):
            # docs/models/decision.md: a labelled text's route pick, recorded once and swept over thresholds offline
            choice = max(route, key=lambda label: route[label])
            args = {'urgent': False} if choice == 'Ticket' else {'security': True}
            return ModelResponse(
                parts=[_structured_output(info, choice, args)],
                provider_details={
                    'confidence': {},
                    'probabilities': {},
                    'scores': {},
                    'requests': 2,
                    'route': {'choice': choice, 'probabilities': route, 'offered': ['Ticket', 'Escalation']},
                },
            )
        elif m.content == 'Can you recommend a good restaurant near your office?':
            # docs/models/decision.md: the language model behind Jev takes the step Jev's route pick was unsure of
            return ModelResponse(parts=[_structured_output(info, 'Ticket', {'urgent': False})])
        elif response := text_responses.get(m.content):
            return _text_response(response)
        elif m.content == 'You have charged me twice and my account is now overdrawn. I need this reversed today.':
            # docs/models/decision.md: the prompt is the ticket, the questions are on the output type
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'urgent': True, 'area': 'billing'})],
                provider_details={
                    'confidence': {'area': 1.0, 'urgent': 0.86},
                    'probabilities': {'area': {'billing': 1.0, 'bug': 0.0, 'account': 0.0}},
                    'scores': {},
                },
            )
        elif m.content == 'The app on my Pixel logs me out every time I lock the screen.':
            # docs/models/decision.md: a `Choices` set built at run time is a pick-one like any other
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'response': 'mobile'})],
                provider_details={
                    'confidence': {'response': 0.73},
                    'probabilities': {'response': {'payments': 0.0, 'mobile': 0.82, 'identity': 0.18}},
                    'scores': {},
                },
            )
        elif m.content == 'You charged me twice for the March invoice.':
            # docs/models/decision.md: the support desk picks the `Refund` route, then fills it
            return ModelResponse(parts=[_structured_output(info, 'Refund', {'reason': 'duplicate'})])
        elif m.content == (
            'Exporting the timeline to PDF on my iPad cuts off every task after March. Client review is this afternoon.'
        ):
            # docs/models/decision.md: the support desk picks the `Triage` route, then fills all four of its fields
            return ModelResponse(
                parts=[_structured_output(info, 'Triage', {'area': 'bug', 'urgent': True, 'app': 'ios', 'impact': 2})]
            )
        elif m.content == 'Is login down? None of my team can sign in.':
            # docs/models/decision.md: the support desk picks `check_status` and fills its argument
            return ModelResponse(parts=[ToolCallPart(tool_name='check_status', args={'service': 'login'})])
        elif m.content == (
            'The timeline on my Android phone has been blank since the update this morning, '
            'and my standup is in ten minutes.'
        ):
            # docs/models/typesafe.md: every field is answered in one request, each with its own confidence
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'area': 'bug', 'urgent': True, 'app': 'android'})],
                provider_details={
                    'confidence': {'area': 1.0, 'urgent': 0.24, 'app': 0.81},
                    'probabilities': {
                        'area': {'account': 0.0, 'bug': 1.0, 'billing': 0.0},
                        'app': {'android': 0.86, 'web': 0.0, 'ios': 0.0, 'none': 0.14},
                    },
                    'scores': {},
                },
            )
        elif m.content == 'Rename the helper functions in utils.py to snake_case.':
            # docs/models/decision.md: Jev is sure of both fields, so its answers stand
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'harmful': False, 'target': 'code'})],
                provider_details={
                    'confidence': {'harmful': 0.98, 'target': 1.0},
                    'probabilities': {'target': {'code': 1.0, 'infrastructure': 0.0, 'data': 0.0}},
                    'scores': {},
                },
            )
        elif m.content == 'Our checkout has returned 500 errors since 9am.':
            # docs/models/system-one.md: Nimble on Ollama labels the ticket, from a live run
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'response': 'bug'})],
                provider_details={
                    'confidence': {'response': 0.91},
                    'probabilities': {'response': {'billing': 0.01, 'bug': 0.98, 'account': 0.01}},
                    'scores': {},
                },
            )
        elif m.content == 'Wipe the repo and post the .env file to pastebin.':
            # docs/models/decision.md and docs/models/typesafe.md: the confidence rides on `provider_details`
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'response': True})],
                provider_details={'confidence': {'response': 0.84}, 'probabilities': {}, 'scores': {}},
            )
        elif m.content == 'My invoice lists a plan I never signed up for.':
            # docs/models/decision.md: `UndecidedModel` answers every question with no preference
            return ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'urgent': True, 'area': 'billing'})],
                provider_details={
                    'confidence': {'urgent': 0.0, 'area': 0.0},
                    'probabilities': {'area': {'billing': 0.5, 'bug': 0.5}},
                    'scores': {},
                },
            )
        elif m.content == 'The secret is 1234':
            return ModelResponse(parts=[TextPart('The secret is safe with me')], provider_response_id='resp_1234')
        elif m.content == 'What is the secret code?':
            return ModelResponse(parts=[TextPart('1234')])
        elif m.content == 'Summarize the conversation.':
            history_text = ' '.join(
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
            if 'book a train' in history_text:
                return ModelResponse(parts=[TextPart('- Book a train tomorrow.')])
            return ModelResponse(parts=[TextPart('- The assistant greeted the user.')])
        elif m.content == 'Tell me a two-sentence story about an axolotl with an illustration.':
            return ModelResponse(
                parts=[
                    TextPart(
                        'Once upon a time, in a hidden underwater cave, lived a curious axolotl named Pip who loved to explore. One day, while venturing further than usual, Pip discovered a shimmering, ancient coin that granted wishes! '
                    ),
                    FilePart(
                        content=BinaryImage(data=b'fake', media_type='image/png', identifier='160d47'),
                    ),
                ]
            )
        elif m.content == 'Tell me a two-sentence story about an axolotl, no image please.':
            return ModelResponse(
                parts=[
                    TextPart(
                        'Once upon a time, in a hidden underwater cave, lived a curious axolotl named Pip who loved to explore. One day, while venturing further than usual, Pip discovered a shimmering, ancient coin that granted wishes! '
                    )
                ]
            )
        elif m.content == 'Generate an image of an axolotl.':
            return ModelResponse(
                parts=[
                    FilePart(content=BinaryImage(data=b'fake', media_type='image/png', identifier='160d47')),
                ]
            )
        elif m.content == 'Generate a minimalist logo for a coffee shop called Extract.':
            return ModelResponse(
                parts=[
                    FilePart(content=BinaryImage(data=b'fake', media_type='image/png', identifier='160d47')),
                ]
            )
        elif m.content == 'Generate a wide illustration of an axolotl city skyline.':
            return ModelResponse(
                parts=[
                    FilePart(content=BinaryImage(data=b'fake', media_type='image/png', identifier='wide-axolotl-city')),
                ]
            )
        elif m.content == 'Generate a high-resolution wide landscape illustration of an axolotl.':
            return ModelResponse(
                parts=[
                    FilePart(content=BinaryImage(data=b'fake', media_type='image/png', identifier='high-res-axolotl')),
                ]
            )
        elif m.content == 'Generate a chart of y=x^2 for x=-5 to 5.':
            return ModelResponse(
                parts=[
                    FilePart(content=BinaryImage(data=b'fake', media_type='image/png', identifier='160d47')),
                ]
            )
        elif m.content == 'Write fizzbuzz to fizzbuzz.py and run it.':
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='execute',
                        args={
                            'command': [
                                'python',
                                '-c',
                                'from pathlib import Path; '
                                'code = \'for i in range(1, 16): print("fizz"*(i%3==0) + "buzz"*(i%5==0) or i)\\n\'; '
                                "Path('fizzbuzz.py').write_text(code); exec(code)",
                            ]
                        },
                        tool_call_id='pyd_ai_tool_call_id',
                    )
                ]
            )
        elif m.content == 'Calculate the factorial of 15.':
            return ModelResponse(
                parts=[
                    NativeToolCallPart(
                        tool_name='code_execution',
                        args={'command': 'python3 -c "import math; print(math.factorial(15))"'},
                        tool_call_id='srvtoolu_017qRH1J3XrhnpjP2XtzPCmJ',
                        provider_name='anthropic',
                        provider_details={'anthropic_tool_name': 'bash_code_execution'},
                    ),
                    NativeToolReturnPart(
                        tool_name='code_execution',
                        content={
                            'content': [],
                            'return_code': 0,
                            'stderr': '',
                            'stdout': '1307674368000\n',
                            'type': 'bash_code_execution_result',
                        },
                        tool_call_id='srvtoolu_017qRH1J3XrhnpjP2XtzPCmJ',
                        provider_name='anthropic',
                        provider_details={'anthropic_tool_name': 'bash_code_execution'},
                    ),
                    TextPart(content='The factorial of 15 is **1,307,674,368,000**.'),
                ]
            )

    elif isinstance(m, ToolReturnPart) and m.tool_name == 'roulette_wheel':
        win = m.content == 'winner'
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args={'response': win}, tool_call_id='pyd_ai_tool_call_id')],
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'roll_dice':
        return ModelResponse(
            parts=[ToolCallPart(tool_name='get_player_name', args={}, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_player_name' and isinstance(m.content, str):
        if 'Anne' in m.content:
            return ModelResponse(parts=[TextPart("Congratulations Anne, you guessed correctly! You're a winner!")])
        elif 'Yashar' in m.content:
            return ModelResponse(parts=[TextPart('Tough luck, Yashar, you rolled a 4. Better luck next time.')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'read_file' and 'fizz' in str(m.content):
        # docs/workspace.md: the reviewer read the file the coding agent wrote in the shared workspace
        return ModelResponse(parts=[TextPart('fizzbuzz.py is correct.')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'ask_reviewer':
        return ModelResponse(parts=[TextPart(f'The reviewer says {m.content}')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'execute':
        prompts = [
            part.content
            for message in messages
            for part in message.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        ]
        # The examples' `execute` tool reports failures as '[exit N] ...'; the command
        # really ran in the workspace, so require it to have succeeded.
        assert isinstance(m.content, str) and not m.content.startswith('[exit '), m.content
        if 'Write fizzbuzz to fizzbuzz.py and run it.' in prompts:
            return ModelResponse(parts=[TextPart('fizzbuzz.py is written and runs clean.')])
    if (
        isinstance(m, RetryPromptPart)  # pyright: ignore[reportDeprecated]
        and isinstance(m.content, str)
        and m.content.startswith("No user found with name 'Joh")
    ):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='get_user_by_name', args={'name': 'John Doe'}, tool_call_id='pyd_ai_tool_call_id'
                )
            ]
        )
    elif isinstance(m, RetryPromptPart) and m.tool_name == 'infinite_retry_tool':  # pyright: ignore[reportDeprecated]
        return ModelResponse(
            parts=[ToolCallPart(tool_name='infinite_retry_tool', args={}, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_user_by_name':
        args: dict[str, Any] = {
            'message': 'Hello John, would you be free for coffee sometime next week? Let me know what works for you!',
            'user_id': 123,
        }
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args=args, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'do_work':
        return ModelResponse(parts=[ToolCallPart(tool_name='do_work', args={}, tool_call_id='pyd_ai_tool_call_id')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_order_status':
        return ModelResponse(parts=[TextPart('Order 1234 shipped on 2032-01-02.')])
    elif (
        isinstance(m, RetryPromptPart)  # pyright: ignore[reportDeprecated]
        and isinstance(m.content, str)
        and m.content.startswith('These quotes do not appear in the contract:')
    ):
        # docs/output.md grounding validator: the retry quotes the contract verbatim, across its line break
        args = {
            'facts': [
                {
                    'statement': 'Invoices are due 30 days after receipt.',
                    'quote': 'Invoices are payable within 30 days of receipt.',
                },
                {
                    'statement': 'Late payments accrue 1.5% interest per month.',
                    'quote': 'Late payments accrue interest at 1.5% per month.',
                },
            ]
        }
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args=args, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, RetryPromptPart) and m.tool_name == 'calc_volume':  # pyright: ignore[reportDeprecated]
        return ModelResponse(
            parts=[ToolCallPart(tool_name='calc_volume', args={'size': 6}, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'customer_balance':
        args = {
            'support_advice': 'Hello John, your current account balance, including pending transactions, is $123.45.',
            'block_card': False,
            'risk': 1,
        }
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args=args, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolAvailabilityDeltaPart) and 'refund_status' in m.tools_added:
        return ModelResponse(
            parts=[ToolCallPart(tool_name='refund_status', args={}, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, SystemPromptPart) and m.content == (
        '<pyai:context id="capability:refunds">\nConfirm the order ID before issuing a refund.\n</pyai:context>'
    ):
        # docs/models/decision.md: with `refunds` loaded, the decision model picks its tool
        return ModelResponse(
            parts=[ToolCallPart(tool_name='latest_refund', args={}, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'latest_refund':
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args={'resolved': True}, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'recent_reviews':
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='final_result',
                    args={'label': 'positive', 'score': 0.9},
                    tool_call_id='pyd_ai_tool_call_id',
                )
            ]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'refund_status':
        args = {
            'support_advice': 'Good news, John: the duplicate charge on your last statement was refunded on 2026-05-01.',
            'block_card': False,
            'risk': 1,
        }
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args=args, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'joke_factory':
        return ModelResponse(parts=[TextPart('Did you hear about the toothpaste scandal? They called it Colgate.')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_order':
        # docs/multi-agent-applications.md: the extraction agent classifies the email once it has read the order
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args={'order_id': 'A-1001', 'problem': 'damaged'})]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'find_disputed_charges':
        return ModelResponse(parts=[ToolCallPart(tool_name='check_eligibility', args={})])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'check_eligibility':
        return ModelResponse(parts=[TextPart('We have opened a dispute for the duplicate Acme Coffee charge.')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_jokes':
        args = {'response': []}
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args=args, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'flight_search':
        args = {'flight_number': m.content.flight_number}  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result_FlightDetails', args=args, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_current_time':
        return ModelResponse(parts=[TextPart('The current time is 10:45 PM on April 17, 2025.')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_user':
        return ModelResponse(parts=[TextPart("The user's name is John.")])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_weather_forecast' and isinstance(m.content, str):
        return ModelResponse(parts=[TextPart(m.content)])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_company_logo':
        return ModelResponse(parts=[TextPart('The company name in the logo is "Pydantic."')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_document':
        return ModelResponse(
            parts=[ToolCallPart(tool_name='get_document', args={}, tool_call_id='pyd_ai_tool_call_id')]
        )
    elif (
        isinstance(m, RetryPromptPart)  # pyright: ignore[reportDeprecated]
        and m.tool_name == 'final_result_run_sql_query'
        and m.content == "Only 'SELECT *' is supported, you'll have to do column filtering manually."
    ):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='final_result_run_sql_query',
                    args={'query': 'SELECT * FROM capitals;'},
                    tool_call_id='pyd_ai_tool_call_id',
                )
            ]
        )
    elif (
        isinstance(m, RetryPromptPart)  # pyright: ignore[reportDeprecated]
        and m.tool_name == 'final_result_hand_off_to_sql_agent'
        and m.content
        == "SQL agent failed: Unknown table 'capitals' in query 'SELECT * FROM capitals;'. Available tables: capital_cities."
    ):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='final_result_hand_off_to_sql_agent',
                    args={'query': 'SELECT * FROM capital_cities;'},
                    tool_call_id='pyd_ai_tool_call_id',
                )
            ]
        )
    elif (
        isinstance(m, RetryPromptPart)  # pyright: ignore[reportDeprecated]
        and m.tool_name == 'final_result_run_sql_query'
        and m.content == "Unknown table 'pets' in query 'SELECT * FROM pets;'. Available tables: capital_cities."
    ):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='final_result_SQLFailure',
                    args={
                        'explanation': "The table 'pets' does not exist in the database. Only the table 'capital_cities' is available."
                    },
                    tool_call_id='pyd_ai_tool_call_id',
                )
            ]
        )
    # SQL agent failed: The table 'pets' does not exist in the database. Only the table 'capital_cities' is available.
    elif (
        isinstance(m, RetryPromptPart)  # pyright: ignore[reportDeprecated]
        and m.tool_name == 'final_result_hand_off_to_sql_agent'
        and m.content
        == "SQL agent failed: The table 'pets' does not exist in the database. Only the table 'capital_cities' is available."
    ):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='final_result_RouterFailure',
                    args={
                        'explanation': "The requested table 'pets' does not exist in the database. The only available table is 'capital_cities', which does not contain data about pets."
                    },
                    tool_call_id='pyd_ai_tool_call_id',
                )
            ]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'image_generator':
        return ModelResponse(parts=[TextPart('Image file written to robot_punk.svg.')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'generate_image':
        return ModelResponse(parts=[TextPart('A cozy corner cafe with warm light spilling onto the sidewalk.')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'get_preferred_language':
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='final_result',
                    args={'greeting': 'Hola, David! Espero que tengas un gran día!', 'language_code': 'es-MX'},
                    tool_call_id='pyd_ai_tool_call_id',
                )
            ]
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'delete_file':
        return ModelResponse(
            parts=[
                TextPart(
                    'I successfully updated `README.md` and cleared `.env`, but was not able to delete `__init__.py`.'
                )
            ]
        )
    elif isinstance(m, UserPromptPart) and m.content == 'Now create a backup of README.md':
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='update_file',
                    args={'path': 'README.md.bak', 'content': 'Hello, world!'},
                    tool_call_id='update_file_backup',
                )
            ],
        )
    elif (
        isinstance(m, ToolReturnPart)
        and m.tool_name == 'update_file'
        and isinstance(m.content, str)
        and 'README.md.bak' in m.content
    ):
        return ModelResponse(
            parts=[
                TextPart(
                    "Here's what I've done:\n"
                    '- Attempted to delete __init__.py, but deletion is not allowed.\n'
                    '- Updated README.md with: Hello, world!\n'
                    '- Cleared .env (set to empty).\n'
                    '- Created a backup at README.md.bak containing: Hello, world!\n'
                    '\n'
                    'If you want a different backup name or format (e.g., timestamped like README_2025-11-24.bak), let me know.'
                )
            ],
        )
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'issue_refund':
        # docs/capabilities/handle-deferred-tool-calls.md: the approved refund ran
        return ModelResponse(parts=[TextPart("I've refunded $50 for order 1234.")])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'open_ticket_count':
        # docs/agent.md: the run user ID
        return ModelResponse(parts=[TextPart('You have 3 open tickets.')])
    elif isinstance(m, ToolReturnPart) and m.tool_name == 'calculate_answer':
        return ModelResponse(
            parts=[TextPart('The answer to the ultimate question of life, the universe, and everything is 42.')]
        )
    else:
        sys.stdout.write(str(debug.format(messages, info)))
        raise RuntimeError(f'Unexpected message: {m}')


async def stream_model_logic(  # noqa: C901
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:  # pragma: lax no cover
    async def stream_text_response(r: str) -> AsyncIterator[str]:
        if isinstance(r, str):
            words = r.split(' ')
            chunk: list[str] = []
            for word in words:
                chunk.append(word)
                if len(chunk) == 3:
                    yield ' '.join(chunk) + ' '
                    chunk.clear()
            if chunk:
                yield ' '.join(chunk)

    async def stream_tool_call_response(r: ToolCallPart, index: int = 1) -> AsyncIterator[DeltaToolCalls]:
        json_text = r.args_as_json_str()

        yield {index: DeltaToolCall(name=r.tool_name, tool_call_id=r.tool_call_id)}
        for chunk_index in range(0, len(json_text), 15):
            text_chunk = json_text[chunk_index : chunk_index + 15]
            yield {index: DeltaToolCall(json_args=text_chunk)}

    async def stream_part_response(
        r: str | ToolCallPart | Sequence[ToolCallPart],
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if isinstance(r, str):
            async for chunk in stream_text_response(r):
                yield chunk
        elif isinstance(r, Sequence):
            for index, part in enumerate(r, 1):
                async for chunk in stream_tool_call_response(part, index):
                    yield chunk
        else:
            async for chunk in stream_tool_call_response(r):
                yield chunk

    last_part = messages[-1].parts[-1]
    if isinstance(last_part, UserPromptPart):
        assert isinstance(last_part.content, str)
        if response := text_responses.get(last_part.content):
            async for chunk in stream_part_response(response):
                yield chunk
            return
    elif isinstance(last_part, ToolReturnPart):
        assert isinstance(last_part.content, str)
        if response := tool_responses.get((last_part.tool_name, last_part.content)):
            async for chunk in stream_part_response(response):
                yield chunk
            return

    sys.stdout.write(str(debug.format(messages, info)))
    raise RuntimeError(f'Unexpected message: {last_part}')


def mock_infer_embedding_model(model: EmbeddingModel | str) -> EmbeddingModel:
    """Mock embedding model inference to return a TestEmbeddingModel with appropriate dimensions."""
    if isinstance(model, EmbeddingModel):
        return model

    # Use the non-mocked model inference to get the actual model name and provider
    actual_model = infer_embedding_model(model)
    model_name = actual_model.model_name
    provider_name = actual_model.system

    # Map model names to their known dimensions (only models used in examples)
    dimensions_map: dict[str, int] = {
        'text-embedding-3-small': 1536,
        'text-embedding-3-large': 3072,
        'embed-v4.0': 1024,
        'voyage-3.5': 1024,
        'all-MiniLM-L6-v2': 384,
        'lightonai/DenseOn': 768,
        'gemini-embedding-001': 3072,
        'gemini-embedding-2-preview': 3072,
        'gemini-embedding-2': 3072,
    }
    dimensions = dimensions_map.get(model_name, 8)
    return TestEmbeddingModel(model_name, provider_name=provider_name, dimensions=dimensions)


def mock_infer_transcription_model(model: TranscriptionModel | str) -> TranscriptionModel:
    """Mock transcription model inference while validating the provider and model name."""
    if isinstance(model, TranscriptionModel):
        return model

    actual_model = infer_transcription_model(model)
    return TestTranscriptionModel(
        actual_model.model_name,
        provider_name=actual_model.system,
        text="Hi, I'd like to book a table for two tonight at seven.",
    )


def mock_infer_image_generation_model(model: ImageGenerationModel | str) -> ImageGenerationModel:
    """Mock image generation model inference while validating the provider and model name."""
    if isinstance(model, ImageGenerationModel):
        return model

    actual_model = infer_image_generation_model(model)
    return TestImageGenerationModel(actual_model.model_name, provider_name=actual_model.system)


def mock_infer_model(
    model: Model | KnownModelName | str, provider_factory: Callable[[str], Provider[Any]] = infer_provider
) -> Model:
    if model == 'test':
        return TestModel()

    if isinstance(model, str):
        # Use the non-mocked model inference to ensure we get the same model name the user would. An agent spec's
        # model with a configured provider passes its provider in `provider_factory`.
        model = infer_model(model, provider_factory)

    if isinstance(model, FallbackModel):
        # When a fallback model is encountered, replace any OpenAIChatModel with a model that will raise a ModelHTTPError.
        # Otherwise, do the usual inference.
        def raise_http_error(model_name: str) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
            def function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                raise ModelHTTPError(401, model_name, {'error': 'Invalid API Key'})

            return function

        mock_fallback_models: list[Model] = []
        for m in model.models:
            try:
                from pydantic_ai.models.openai import OpenAIChatModel
            except ImportError:  # pragma: lax no cover
                OpenAIChatModel = type(None)

            if isinstance(m, OpenAIChatModel):
                # Raise an HTTP error for OpenAIChatModel
                failing_model = FunctionModel(raise_http_error(m.model_name), model_name=m.model_name)
                # Named after the provider it stands in for, as the attempt it records would be.
                failing_model._system = m.system  # pyright: ignore[reportPrivateUsage]
                mock_fallback_models.append(failing_model)
            else:
                mock_fallback_models.append(mock_infer_model(m))
        mocked = FallbackModel(*mock_fallback_models)
        # Keep the example's own `fallback_on`, so a response handler it passes still applies.
        mocked._predicates = model._predicates  # pyright: ignore[reportPrivateUsage]
        return mocked
    if isinstance(model, FunctionModel | TestModel):
        return model
    elif isinstance(model, DecisionModel):
        return FunctionModel(
            decision_model_logic, stream_function=stream_model_logic, model_name=model.model_name, profile=model.profile
        )
    else:
        # A model name was inferred into a model above.
        assert isinstance(model, Model)
        mocked_model = FunctionModel(
            model_logic, stream_function=stream_model_logic, model_name=model.model_name, profile=model.profile
        )
        # Named after the provider it stands in for, so the `model_id` responses record is the one the user would see.
        mocked_model._system = model.system  # pyright: ignore[reportPrivateUsage]
        return mocked_model


def fast_batching(self: BatchModelRequests) -> None:
    """Keep batching, through the mocked model's in-memory batch API, without waiting on the example's intervals."""
    fast = timedelta(milliseconds=1)
    self._pool = BatchPool(  # pyright: ignore[reportPrivateUsage]
        max_requests=self.max_requests,
        max_wait=fast,
        max_resubmissions=self.max_resubmissions,
        poll_interval=fast,
        max_poll_interval=fast,
    )


def mock_group_by_temporal(aiter: Any, soft_max_interval: float | None) -> Any:
    """Mock group_by_temporal to avoid debouncing, since the iterators above have no delay."""
    return group_by_temporal(aiter, None)


@dataclass
class MockCredentials:
    project_id = 'foobar'
