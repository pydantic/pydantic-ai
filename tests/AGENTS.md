# Testing Guidelines

## Testing philosophy

Every `async def` test runs via the anyio pytest plugin automatically (`anyio_mode = "auto"` in
`pyproject.toml`); don't add `@pytest.mark.anyio`. The async backend defaults to asyncio. Use
`uv run pytest <test-path> --anyio-backend=trio --record-mode=none` to run selected portable tests on Trio without duplicating the default suite. During the Trio migration,
run affected concurrency tests once per backend. Keep broad Trio runs manual or periodic; do not add a
second backend to every ordinary CI matrix. The selector does not imply that every test or integration
already supports Trio. `tests/harness` and `tests/pax` pin `anyio_backend` to asyncio in their `conftest.py`;
don't re-override it per file.

VCR + public-API tests are the default. We test through the public API the way a user would (`Agent(...)`, `agent.run(...)`) against real provider responses recorded as cassettes — provider APIs are the ultimate judge of whether the code is correct when run as intended, and that user-facing correctness is what we care about, not behavior in isolated units.

Unit tests still earn their place — for internal behavior that is definitory and worth pinning against drift. That includes behavior you can't reach or reliably trigger through the public API (pre-request guards, defensive branches no real model produces), but also behavior a VCR test wouldn't actually protect: our cassette matchers aren't always sensitive to the request body, so a changed internal payload can still match an existing recording and pass green — a unit test asserting the internal shape directly is what catches that regression. Each unit test should still say why it isn't (or can't be) a VCR test.

When a fix targets behavior of an SDK version other than the version pinned in `uv.lock`, test through the production call site instead of only testing a private helper. Simulate the target SDK behavior at the SDK boundary when CI runs on the locked version, so removing or disconnecting the production call site fails the test.

Recording cassettes needs provider API keys and isn't trivial, so contributors routinely under-test the real behavior — writing the VCR test a contributor couldn't is core maintainer work.

Recorded cassettes also double as a suite-wide prompt-cache prefix regression net. The cache-prefix invariant checks that consecutive requests extend the same serialized provider-cache prefix; tests that deliberately move it through compaction, dynamic tool disclosure, or history rewriting must use `@pytest.mark.moves_cache_prefix(reason=...)` on the test.

`tests/test_history_append_only.py` (core) and `tests/harness/test_history_append_only.py` (Harness) check the same invariant without cassettes, over every capability the packages ship. A new capability is picked up automatically; give it a `CASES` entry in `tests/capability_cases.py` (core) or `tests/harness/capability_cases.py` (Harness) (a `build` if it can't be built with its defaults, or `Unbuildable(reason)` if it can't run offline), and, in `tests/harness/test_history_append_only.py`, a `SCENARIOS` entry if it keeps state the conversation should change. If it contributes a toolset or a tool hook, its case also needs `calls` that run its tools offline, or an exemption with its reason: [Capability Conformance](../agent_docs/capability-conformance.md) lists what each area requires. A prefix move that is a bug goes in `KNOWN`, linked to the issue or PR that fixes it; a move that is documented behavior (compaction, a request-only tail) goes in `ALLOWED`, which pins how far it may move.

Tests without a cassette get the same check from `fail_function_model_prefix_violations` in `tests/conftest.py`: every request a `FunctionModel` or `TestModel` receives is rendered offline as the body `AnthropicModel` would send, and compared with the previous request of its run, or, for a run's first request, with the latest shorter request that starts with the same message. A test whose conversation moves the prefix on purpose (it changes the tools or instructions between steps, compacts or rewrites history, drops a request-scoped prompt, rewinds a fallback continuation) uses `@pytest.mark.moves_cache_prefix(reason=...)`, preferably with one of the shared reasons in `tests/function_model_prefix.py`. A move the framework shouldn't make is a bug, the counterpart of a `KNOWN` entry above: fix it rather than mark the test, or, when the fix belongs in its own PR, mark it with a reason that links the issue tracking the fix. Setting `FUNCTION_MODEL_PREFIX_CHECK=false` turns `fail_function_model_prefix_violations` off; CI sets it on the Python 3.11 `all-extras` shards (where the legacy coverage tracer magnifies its per-test cost) and on all `lowest-versions` legs, while the Python 3.12–3.15 locked `all-extras` legs, the standard `test` legs, and local test runs keep it enabled.

## Test File Structure

```python
from __future__ import annotations

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.models import Model
# ... other imports

pytestmark = pytest.mark.vcr


# fixtures/helpers immediately before their test
@pytest.fixture
def my_helper():
    ...


@pytest.mark.parametrize('model', ['openai', 'anthropic', 'google'], indirect=True)
@pytest.mark.parametrize('stream', [False, True])
async def test_feature(model: Model, stream: bool):
    ...
```

## Parametrization with Expectations

For cartesian product tests, use a dict to map parameter combinations to expected results:

```python
from cassetter import Cassette

from pydantic_ai.models import Model

# expectation can be a dataclass, for more complex cases
EXPECTATIONS: dict[tuple[str, bool], str] = {
    ('openai', False): 'expected output for openai non-streaming',
    ('openai', True): 'expected output for openai streaming',
    ('anthropic', False): 'expected output for anthropic non-streaming',
    ('anthropic', True): 'expected output for anthropic streaming',
}


@pytest.mark.parametrize('model', ['openai', 'anthropic'], indirect=True)
@pytest.mark.parametrize('stream', [False, True])
async def test_feature(model: Model, stream: bool, request: pytest.FixtureRequest, vcr: Cassette):
    """What the test is asserting.

    Use the `request` fixture to access test parameter values.

    Use the `vcr` to make assertions about the HTTP requests if needed.
    To assert what the code actually sent — headers included — take the `request_capture` fixture
    instead. It reads the wire rather than the recording, so it is preferred whenever a transport
    can be injected.
    """
    model_name = request.node.callspec.params['model']
    expected = EXPECTATIONS[(model_name, stream)]

    agent = Agent(model)
    if stream:
        async with agent.run_stream('hello') as result:
            output = await result.get_output()
    else:
        result = await agent.run('hello')
        output = result.output

    assert output == expected
```

Use the `EXPECTATIONS` dict only for a pure cartesian output lookup keyed by `(model, stream)`. For feature-centric files where cases are heterogeneous — different inputs, expectations, and xfails per case, all run through one minimal comprehensive test — use a `@dataclass Case` with sensible defaults plus per-case overrides:

```python
from dataclasses import dataclass, field

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage


@dataclass(frozen=True)
class Case:
    id: str
    model: str
    prompt: str = 'hello'
    instructions: str | None = None
    expected_messages: list[ModelMessage] = field(default_factory=list[ModelMessage])
    marks: tuple[pytest.MarkDecorator, ...] = ()


CASES = [
    Case(
        id='openai',
        model='openai:gpt-5',
        expected_messages=snapshot([...]),
    ),
    Case(
        id='anthropic',
        model='anthropic:claude-sonnet-4-5',
        instructions='be terse',
        expected_messages=snapshot([...]),
        marks=(pytest.mark.skipif(not anthropic_available(), reason='anthropic not installed'),),
    ),
]


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id, marks=c.marks) for c in CASES])
async def test_feature(case: Case):
    agent = Agent(case.model, instructions=case.instructions)
    result = await agent.run(case.prompt)
    assert result.all_messages() == case.expected_messages
```

Each case carries its own snapshot (not the central test body), so a reviewer can read the cases top to bottom and check that every expectation is realistic.

## VCR Workflow

Record cassettes with `--record-mode=rewrite`, verify playback without the flag, and review diffs.
For detailed workflows see `.claude/skills/testing-skill/SKILL.md`.

Every cassette must be recorded by its own test. A cassette at `tests/<dir>/cassettes/<file_stem>/<test>.yaml` comes from a `--record-mode=rewrite` run of `<test>` in `tests/<dir>/<file_stem>.py`. Never copy a cassette from another test, and never edit its requests or responses by hand: replay would then test the code against an exchange no provider produced. To replay one recording in several tests, name it with `@pytest.mark.vcr('<name>.yaml')` and say why in the docstring.

When you record a Temporal history, pass an explicit neutral `identity` to the `Worker` and to the client
that starts the run, as `tests/harness/skills/temporal_main_recorded_name_clash.py` does. When the run
starts through `env.client`, pass it to `WorkflowEnvironment.start_time_skipping` or `start_local`. The
default identity is `<pid>@<host>`, so the fixture would publish your machine's name. Check any other
durable-execution recording for your host name before you commit it.

### Realtime WebSocket and LiveKit cassettes

Realtime cassettes live in `tests/realtime/cassettes/<module>/<test>.yaml`. Record them with
`uv run --env-file .env pytest --record-mode=rewrite <test>`; normal test runs replay them offline.
Unlike HTTP cassettes, WebSocket cassettes (`tests/realtime/ws_cassettes.py`) contain raw WebSocket
frames, and Fish Audio LiveKit transport cassettes (`tests/realtime/livekit_cassettes.py`, stored in
`<module>_and_http` alongside the test's HTTP cassette and identified by a top-level `local_identity:`
key) contain recorded `_LiveKitTransport` events and outbound sends, both with secrets scrubbed and
audio payloads truncated. The testing skill's `parse_cassette.py` is HTTP-only and does not apply to
these cassettes.

### Asserting what goes out on the wire

Four mechanisms, and they are not interchangeable — pick by what the test's claim is about.

**An httpx request hook — the boundary tap, and the first reach.** Request the `request_capture` fixture from `tests/conftest.py`, route the provider through `request_capture.client`, and assert on `request_capture.body(path_suffix)`; see `test_anthropic_code_execution_tool_container_reuse` in `tests/models/test_anthropic.py`. For an Anthropic model the `anthropic_model` factory does the routing, so `anthropic_model('claude-sonnet-4-5', capture=True)` is the whole setup. The fixture's client is an `httpx2.AsyncClient` carrying an `event_hooks={'request': [...]}` recorder, and event hooks run inside `AsyncClient.send`, above cassetter's transport patches, so the hook fires on replay too and observes the request the live code actually built — a field the code stops sending fails the assertion instead of hiding behind a frozen recording. It costs the cassette nothing: matching is untouched, so fields that legitimately vary stay free to vary, and it sees what a cassette will not, headers included (the recording hooks in `tests/cassette_hooks.py` strip `anthropic-*`, so the wire is the only place a test can assert beta gating). Snapshot a projection of the body rather than the body itself — `content_blocks`, `message_shape` and `cache_breakpoints`, in `tests/models/conftest.py`, pin the fields a claim rests on without churning on unrelated conversation-shape changes. The fixture is reachable from anywhere under `tests/`; those three projections are not. A test outside `tests/models/` imports them explicitly (`from tests.models.conftest import message_shape`) rather than re-implementing the comprehension inline. The shared fixture works only when the provider accepts `httpx2.AsyncClient` as its injected client. Check the provider signature before using it. `GroqProvider` requires legacy `httpx.AsyncClient`, and `HuggingFaceProvider` rejects `http_client` in favor of `hf_client`; capture those SDK boundaries with provider-specific clients. A provider on another transport taps its own send-time event for the same reason — see `_capture_bedrock_request_headers` in `tests/models/test_bedrock.py`, a botocore `before-send` handler.

**Snapshot the request body — the review surface.** `single_request_body` in `tests/cassette_utils.py` decodes the request the *cassette* holds, so `assert single_request_body(vcr) == snapshot({...})` puts the whole outbound payload in the test body instead of leaving it buried in a long YAML. What it does not do is catch drift: the recording is frozen, so it keeps passing after the live code stops sending a field, and a recording can already disagree with what the code sends today. Its second job is at re-record time, where a changed payload surfaces as a snapshot diff. Where a hook is attached, snapshot what the hook captured instead — same review surface, and it is the request that is actually going out.

**A per-test matcher — the gate for when you cannot tap the boundary.** Making a field part of the cassette match also fails when the live code drifts: a request that no longer carries the recorded value cannot match its recording, so replay errors instead of quietly passing. Reach for it when the test doesn't build its own model (a shared or `indirect` fixture supplies it), when one guard should cover a whole family of tests, or when the provider isn't on httpx. Opt the test in with `@pytest.mark.vcr(additional_matchers=['body'])`, which adds to the default `method` + `uri` match rather than replacing it; cassetter's matchers are `method`, `uri`, `headers`, `body` and `json_body`, and a module `vcr_config` override can set `match_on` for a whole directory (see `tests/harness/media/conftest.py`) or `ignore_json_paths` for fields that legitimately vary. Match on the fields the test's claim rests on, not on every field you snapshot — matching a field that legitimately varies makes the cassette brittle and buys no information, which is the cost a hook doesn't have.

**Capture the render — for claims no single exchange holds.** When the SDK client is mocked outright so nothing goes over the wire, or the claim is that two renderings are byte-identical rather than that one recorded request looked a certain way, capture what the adapter produces and assert against that; see `test_tool_availability_delta_and_the_tools_cache_section` in `tests/test_tool_availability_portability.py`, and `rendered_requests` in `tests/models/test_anthropic_mid_conversation_system.py` for the per-request form. Where the requests do go out over httpx, the boundary tap gets the same evidence without reaching into adapter internals.

Default for a test that asserts an outbound field: take the capture fixture and assert on what it recorded, snapshotting a projection when the whole payload is worth reviewing. Fall back to snapshotting the cassette body and matching on the field where no hook can be attached. Don't add field-by-field asserts alongside a snapshot — the snapshot already pins them.

## Key Fixtures

### From `conftest.py`

#### Model requests
- `allow_model_requests` - bypasses the default `ALLOW_MODEL_REQUESTS = False`

#### Blocking-call detection
- `blockbuster` (autouse) raises `BlockingError` when a scanned library frame blocks inside the event loop.
- Scanned packages are `pydantic_ai`, `pydantic_ai_harness`, `pydantic_ai_pax`, `pydantic_graph`, `pydantic_evals`, and `clai`.
- Test-only and third-party stacks are ignored. User callbacks remain covered while a scanned library frame is below them.
- Fix blocking calls by offloading with `anyio.to_thread.run_sync`.
- Add legitimate blocking calls to `BLOCKBUSTER_EXEMPTIONS` in `tests/conftest.py` with a reason.
- List a test double that serves a remote service from local files, processes, or SQLite in `BLOCKBUSTER_TEST_DOUBLES`. That exempts every frame in the file, and the code calling it stays checked.
- `pydantic_ai_pax` keeps its own state in small local files and SQLite databases through synchronous functions. List a module that is only such a store in `BLOCKBUSTER_LOCAL_STORES`, and other such synchronous functions in `BLOCKBUSTER_LOCAL_FILES`, with a reason. Every file and database call beneath a listed function is exempt, including in code it calls, so never list an async function. In `BLOCKBUSTER_LOCAL_FILES`, also never list a function an async function calls on the event loop: offload that call instead. The deliberate exceptions, which async code still calls on the loop, are the store modules, `pydantic_ai_pax`'s shell construction and plugin loading, since making them async is a separate redesign, and the status row's read of `spinners.json` on each repaint.
- A test that calls a synchronous API production code runs in a thread should do the same, with `anyio.to_thread.run_sync`, rather than add an exemption.
- List a third-party function in `BLOCKBUSTER_LIBRARY_SETUP` only when it does one-time setup I/O whose exact blocking calls change between dependency versions, such as loading credentials. Give a reason; everything else stays call by call in `BLOCKBUSTER_EXEMPTIONS`.
- Override `blockbuster_excluded_modules` when one integration module intentionally provides synchronous APIs.
- Override `blockbuster_enabled` at the narrowest test or integration-module boundary that intentionally performs blocking work.
- Use the narrowest module or test boundary. Do not replace the autouse `blockbuster` fixture.
- Each pytest worker configures one detector per exclusion set and activates it separately for each test.
- CI enables BlockBuster in Python 3.13 slim, evals, and standard jobs, plus unique compatibility or live-provider jobs.
- The all-extras job disables BlockBuster because its stack-inspection overhead exceeds the seven-minute CI budget. Rebenchmark after [BlockBuster #61](https://github.com/cbornet/blockbuster/pull/61) is released in a compatible version, and re-enable it if the job stays within seven minutes.
- Other Python-version lanes disable BlockBuster because they repeat the same dependency set.
- Lowest-version lanes disable BlockBuster to keep jobs within the seven-minute CI budget. This leaves dependency-version-specific blocking behavior outside CI detection.
- Local targeted tests enable BlockBuster by default.

#### The `model` fixture (use with `indirect=True`)

The `model` fixture takes a string param (e.g. `'openai'`, `'anthropic'`, `'google'`) and returns a configured `Model` instance, using session-scoped API key fixtures that default to `'mock-api-key'` (real keys loaded from env when recording).
See `tests/conftest.py` for the full list of supported param values.

```python
@pytest.mark.parametrize('model', ['openai', 'anthropic'], indirect=True)
async def test_something(model: Model):
    ...
```

#### Environment management
- `env` - `TestEnv` instance for temporary env var changes
  ```python
  def test_missing_key(env: TestEnv):
      env.remove('OPENAI_API_KEY')
      with pytest.raises(UserError):
          ...
  ```

#### Binary content (session-scoped)
- `assets_path` - `Path` to `tests/assets/`
- `image_content` - `BinaryImage` (kiwi.jpg)
- `audio_content` - `BinaryContent` (marcelo.mp3)
- `video_content` - `BinaryContent` (small_video.mp4)
- `document_content` - `BinaryContent` (dummy.pdf)
- `text_document_content` - `BinaryContent` (dummy.txt)

#### SSRF protection for URL downloads
- `disable_ssrf_protection_for_vcr` - required for VCR tests that download URL content (`ImageUrl`, `AudioUrl`, `DocumentUrl`, `VideoUrl` with `force_download=True`)

#### Asserting the outbound request
- `request_capture` - a `RequestCapture` whose `client` records every outbound request; read bodies with `.body(path_suffix)` / `.bodies(path_suffix)` and headers off `.headers`. See "Asserting what goes out on the wire" for when to reach for it

### From `models/conftest.py`

Available to every test under `tests/models/`. See "Asserting what goes out on the wire" for when to reach for them.

- `anthropic_model` - factory for `AnthropicModel`; `capture=True` routes it through `request_capture.client`
  ```python
  async def test_something(
      allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
  ):
      agent = Agent(anthropic_model('claude-sonnet-4-5', capture=True))
      await agent.run('hello')
      assert message_shape(request_capture.body('/v1/messages')) == snapshot([...])
  ```
- `content_blocks(body, block_type)`, `message_shape(body)`, `cache_breakpoints(body)` - plain functions, not fixtures; projections of a captured body to snapshot instead of the whole payload

## Assertion Helpers

### From `conftest.py`
- `IsNow(tz=timezone.utc)` - datetime within 10 seconds of now, plus however long the running test has taken so far
- `IsStr()` - any string, supports `regex=r'...'`
- `IsDatetime()` - any datetime
- `IsBytes()` - any bytes
- `IsInt()` - any int
- `IsFloat()` - any float
- `IsList()` - any list
- `IsInstance(SomeClass)` - instance of class
- `no_leaked_tasks()` - context manager that fails if a task started inside the block is still running at its end

### Additional helpers
- `IsSameStr()` - asserts same string value across multiple uses in one assertion
  ```python
  assert events == [
      {'id': (msg_id := IsSameStr())},
      {'id': msg_id},  # must match first
  ]
  ```

## Best Practices

- Test through public APIs, not private methods (prefixed with `_`) or helpers — validates actual user-facing behavior and prevents brittle tests tied to implementation details
- Prefer feature-centric parametrized test files (e.g. `test_multimodal_tool_returns.py`) over appending to monolithic `test_<provider>.py` files — the legacy per-provider files are large and hard for agents to navigate; new features should get their own test file with a `Case` class and parametrized providers
- Use `snapshot()` for complex structured outputs (objects, message sequences, API responses, nested dicts) — catches unexpected changes more reliably than field-by-field assertions; use `IsStr` and similar matchers for variable values
- Assert the core aspect of the change being introduced — use whatever means necessary: patching clients to inspect request payloads, tapping into pydantic-ai internals, snapshot comparisons. Snapshots are valuable for catching structural drift in objects and message arrays, but only use `result.all_messages()` or output assertions when the structure demonstrates behavior you care about keeping consistent
- Pin recorded facts in the test body, never in the cassette alone — cassettes are long and humans skim them, so a load-bearing fact that only lives in the recording is effectively unreviewed. If a recording demonstrates something worth keeping (a resolved model alias, the actual returned format, an echoed setting), assert it in the test and explain it in the docstring
- Test both positive and negative cases for optional capabilities (model features, server features, streaming) — ensures features work when supported AND fail gracefully when absent
- When a change branches on a model-profile flag (a `profile.get(...)` read), at least one test must pin a model on each side of that flag so both the flag-on and flag-off paths run; if only one side is reachable, say why in the test. This is stricter than the capability bullet above and mechanical: it fires on any profile-flag branch, including a flag that is ambient to the feature under test, and one side alone does not satisfy it. Coverage cannot catch the gap, since the branch line reads at 100% while the on/off combination goes unvisited
- Ensure test assertions match test names and docstrings — tests without proper assertions or that verify opposite behavior create false positives
- Test MCP against real `tests.mcp_server` instance, not mocks — extend test server with helper tools to expose runtime context (instructions, client info, session state)
- Remove stale test docstrings, comments, and historical provider bug notes when behavior changes
- Prefer `instructions=` over `system_prompt=` when the test doesn't specifically need the system-prompt code path — `instructions=` is the canonical entry point for non-system-prompt-specific behavior (cacheable prefix, persona priming, format guidance), and reserving `system_prompt=` for tests that exercise the system-prompt machinery keeps intent legible
- Test async behavior directly, following [Async & Concurrency](../agent_docs/concurrency.md) — assert the cancellation, the ordering, or the cleanup itself rather than the output it happens to produce, order steps with `Event`s instead of sleeps, and prove nothing leaked by asserting the tasks the code under test owns are done
- Never reference line numbers in test docstrings or comments (`lines 872-873`, `L42`, `line 100`) — they go stale on the next edit to the referenced file. Describe the condition or behavior instead
- When testing prompt caching, assert prefix stability, not just a cache hit — `cache_read_tokens > 0` only proves that some prefix was reused, not that the prefix you intended stayed stable as history grows; pin it by asserting the cacheable region (serialized leading blocks up to the breakpoint) is byte-identical across consecutive requests and/or that the cache read covers the full prior prefix, since a per-request injection or serialization that moves with history length silently busts the cache with no error
- When you deprecate a public symbol (add `@deprecated`), add a test asserting the warning fires — a `pytest.warns(PydanticAIDeprecationWarning, match=...)` block whose `match` pins both the symbol name and the migration guidance — so the deprecation is protected against accidental removal or a message rewrite, and any executable docstring/doc example that constructs the symbol is marked `{test="skip - <reason>"}` (it would otherwise fail under `filterwarnings=["error"]`)
- Don't blanket-suppress `reportDeprecated` at file scope — no whole-file `# pyright: ignore` (or `# pyright: basic`) at the top of a file to kill every deprecation static-warning at once, since that also silences the next *unintended* use of a deprecated symbol in the file. Put `# pyright: ignore[reportDeprecated]` on each intentional call instead. (The runtime side is different and conventional: a module-level `warnings.filterwarnings('ignore', message=...)` scoped to one deprecation message, in a file that pervasively constructs the deprecated symbol it tests — see `tests/durable_exec/temporal/test_agent.py` / `tests/durable_exec/test_prefect.py` — is fine, as long as a dedicated `pytest.warns` test still proves the deprecation fires.)
- Gate on a missing optional dependency with `try_import()`, the default. It has two halves and they live in different files: each **test module** wraps its optional imports in `with try_import() as imports_successful:` and applies `pytestmark = pytest.mark.skipif(not imports_successful(), reason='<dep> not installed')` (see `tests/models/anthropic/test_native_tool_filtering.py`); a **`conftest.py`** wraps its own optional imports the same way but carries no skip of its own (see `tests/models/anthropic/conftest.py`) — a conftest's `pytestmark` is not inherited by the modules it serves, so the mark there would gate nothing while `try_import` still keeps the file importable. Reach for `pytest.skip(..., allow_module_level=True)` only when the module cannot import `tests/conftest.py` at all — the Temporal suite can't, because that would pull `cassetter` into a module the workflow sandbox re-imports. In that case the gate goes in the test modules **and any non-test helper they import** (`tests/durable_exec/temporal/_shared.py`), never in the `conftest.py`, which instead stays importable without the dependency by deferring its fixtures' imports into the fixture bodies. Reason: pytest loads the conftest of every command-line argument's directory before collection, and `_importconftest` catches only `Exception` while `Skipped` is a `BaseException`, so a gate there escapes as a traceback with exit 1 the moment someone names that directory (or a node id inside it) instead of a parent. See `tests/durable_exec/temporal/conftest.py` and the guard in `tests/durable_exec/test_temporal_skip_gating.py`
- Keep each test cheap, following "Test cost" below

## Test cost

The suite runs on every push across a matrix of Python versions and install shapes, so a second added to one test is paid thousands of times a day. Coding agents copy the nearest helper, so one expensive pattern in a file soon spreads to every test in it. "Favor integration tests" means real in-process code paths with recorded requests, never process spawns, real waits or huge inputs.

- Call CLI and entry points in-process: invoke the `main()`/`cli()` function or the app object with arguments, `capsys`/`capfd` and `monkeypatch`, instead of `subprocess.run([sys.executable, '-m', ...])`. An interpreter re-imports the project and costs about a second per test
- Inject timeouts, poll intervals, retry delays and chunk sizes through a parameter, setting or `monkeypatch`, and order steps with `anyio.Event`s, so a test never waits out a real timer
- Prove complexity bounds (a regex that must not backtrack, a parser that must stay linear) at small sizes, not by feeding one huge input: patch the limit the code enforces down and shrink the input with it, or assert on operation counts or output size at two or three sizes. Avoid asserting on wall-clock ratios, which flake on shared runners
- Start an expensive server or engine once in a `session`- or `module`-scoped fixture and share it; under `pytest-xdist`, `@pytest.mark.xdist_group` keeps the tests that use it on one worker
- Import heavy optional dependencies (`torch`, `transformers`, `sentence_transformers`, `prefect`, `temporalio`, ...) inside the test or fixture that needs them unless the whole module is about that dependency: collection imports every test module once per worker. Ruff's `TID253` bans the heaviest at module level under `tests/`, and the end-of-run summary names the slowest modules to collect
- Don't add a function-scoped `autouse` fixture to `tests/conftest.py` or a plugin it registers: every test pays for it. Let the tests that need it request it, give it `session` or `module` scope, or use a hook. Never make an `autouse` fixture there async at any scope: every sync test would then set up fixtures on an event loop. `test_fixtures_every_sync_test_sets_up` and `test_fixtures_every_async_test_sets_up` in `tests/test_conftest.py` enforce both
- Scrub `COVERAGE_*` from a required subprocess environment so `[tool.coverage.run] patch = ["subprocess"]` does not instrument the child

`tests/cost_guards.py` enforces this, with two escape hatches that each need a `reason=` a reviewer can check:

- A test that launches a Python interpreter (`sys.executable`, `python*`, a console script, `uv run python`, `multiprocessing` with `spawn`/`forkserver`) fails unless it is marked `@pytest.mark.subprocess(reason='...')`. The marker is right only when the claim depends on the process boundary: what a fresh interpreter imports, behavior without an installed dependency, signals and process trees, a real stdio peer. Launching one while setting up a fixture shared beyond one test needs no marker, and other programs are not guarded. A marker on a module, class or function that no longer covers any launch fails the session with "remove the stale marker"; it is only judged on runs that select every test it covers, and `conditional=True` opts out a test that launches Python only on some platforms or installs
- When `PYTEST_TEST_BUDGET_SECONDS` is set (one CI leg sets it on pull requests; it is off locally), a test whose setup and call together take longer fails unless it is marked `@pytest.mark.slow(reason='...')`. Setup of `module`, `class`, `package` and `session`-scoped fixtures is not counted, so sharing an expensive fixture is never penalized. Reach for the marker only when the duration is inherent to what the test proves; otherwise make the test cheaper with the patterns above

When `PYTEST_COLLECT_BUDGET_SECONDS` is set (on the same CI leg and events), a test module that takes longer to collect in every `pytest-xdist` worker fails the session, with no escape hatch: check whether a heavy dependency is installed with `importlib.util.find_spec` for the skip condition, and import it in the tests that use it, after a `module`-scoped fixture has imported it once outside the per-test budget. `tests/cost_guards.py` imports the dependencies in its `SHARED_DEPENDENCIES` before collection, so no module is charged for being the first to import one. When a module is over the budget only because it is the first to import a dependency that other test modules also import at module level, add that dependency there rather than moving the import, which only moves the charge to the next module.

`scripts/check_test_waits.py` runs in pre-commit and CI. It fails a change that adds one of these to a file under `tests/`:

- A module-level `READINESS_WAIT_TIMEOUT`. Import the shared one from `tests/_timeouts.py`
- A port read from a socket bound to port 0 and used after that socket closes. Take one from `reserve_loopback_port()` in `tests/_ports.py`, or hand the bound socket to the server
- A wait on the real clock whose delay or timeout is a number written in the test module, or a loop that sleeps. When the real wait is what the test proves, mark the line with `# real-wait: <reason>`, at its end or on the line above

### Rewriting `assert`s before the workers start

In CI, `tests/assert_prewarm.py` writes pytest's rewritten `.pyc` files before the `pytest-xdist` workers start, so
that the workers don't each rewrite the same modules. The `assert prewarm:` line in the job log gives its duration,
which the `worker startup and collection` time includes. If it fails, the run is unchanged and the job gets an
`assert prewarm failed` warning: a pytest upgrade that changes the private functions it uses shows up there, and in
`tests/test_assert_prewarm.py`.

### Reading the session telemetry

`tests/session_telemetry.py` reports where each CI test run spent its time and memory, at the end of the job log and in the step summary. Read it before you optimize the suite, instead of guessing from `--durations`:

- "Fixtures most tests set up" lists what nearly every test pays before it does anything. A fixture you add to `tests/conftest.py` with `autouse=True` shows up there.
- "Test modules during which memory grew most" names modules to check for a `module`- or `session`-scoped fixture that holds on to what it no longer needs.
- "From the last test to the end of the session" times each step of the shutdown. Major faults during a step mean that it waited for swapped-out memory.

To see it locally on Linux, set `GITHUB_STEP_SUMMARY` to a scratch file.

## Garbage from earlier tests

`tests/gc_isolation.py` freezes every existing object before each test, so a test's collections, including explicit `gc.collect()` calls, only reach objects created since. Garbage in a reference cycle from an earlier test therefore can't be finalized by this test's collections, or land in its `pytest.warns` record or raise under its `simplefilter('error')`. Don't add per-test `gc.freeze()` calls or filter `ResourceWarning`s out of a record to work around that kind of failure.

- A test still collects its own garbage, so `del obj; gc.collect()` followed by a `weakref` check keeps working for objects the test created. For anything older, including a module-level object, `gc.collect()` does nothing, and only dropping the last reference frees it.
- `gc.get_referrers()` and `gc.get_objects()` don't see frozen objects, so a test that needs them to find something created before it must create that object itself, or run them in a subprocess.
- A leak the suite's `filterwarnings` doesn't ignore fails the test that caused it, in teardown, because each test's own garbage is collected there. Close the resource where it's created.
- A leak can still be blamed on the wrong test, or on none:
  - An object in no cycle is freed as soon as it's dropped, so its warning lands in whichever test drops it.
  - A background thread that outlives its test creates garbage in the next one.
  - A higher-scoped parametrized fixture finishes its old value in the next test's setup, so that test is blamed for it if the value is in no cycle. One in a cycle is reported as described next.
  - An object in a cycle that's still referenced when its test ends, such as one a module-scoped fixture holds, is collected after the last test if it's dropped later. It's reported on stderr as `Leaked by a test, and dropped after it ended`, without failing anything or naming a test. Until then it keeps whatever it holds, so close resources explicitly in higher-scoped fixtures.
  - A leak finalized in an `xfail` test's teardown is reported as `xfail`, not as an error.
- After that last collection, a `pytest-xdist` worker freezes the whole heap, so that the collections pytest and the interpreter run as it exits don't walk it while the controller waits. An object that only becomes cyclic garbage after that, such as one a `pytest_sessionfinish` hook drops, isn't finalized if it was created earlier.

## Restarting from any point

`tests/restart_replay.py` checks the [message history invariant](../pydantic_ai_slim/pydantic_ai/AGENTS.md#message-history-invariant-restart-from-any-point) for what a restart rebuilds from `message_history`; state kept beside the history in a `ConversationStore` isn't covered yet. To check it, add a `Scenario` for the feature to `SCENARIOS` in `tests/test_restart_replay.py`, or call `assert_restart_reproduces_every_request` from the feature's own tests. It restarts a fresh agent from every boundary of a reference conversation and checks each restart sends the request the original run sent there; its module docstring lists the cut points. A scenario that fails on main is a strict `xfail` linked to the issue tracking the fix.

## Property tests

`tests/history_strategies.py` draws message histories with Hypothesis. `tests/history_invariants.py` holds the checkers: plain functions that return a stable code for each violation. `tests/test_history_properties.py` runs the properties, and `tests/test_history_invariants.py` holds the falsifiers.

- Commit a falsifier with every checker code: a hand-built input that triggers exactly that code. A property that no committed input fails checks nothing.
- When a property fails on main for an input in the drawn domain, record it as a known finding: add a `KNOWN_FINDINGS` entry in `tests/test_history_properties.py` that names the `Damage` drawing the input, a hand-built reproducer for each provider it fails on, and, in `tracked_by`, the URL of the GitHub issue tracking it. Open the issue first. The entry leaves the damage out of that property on those providers and pins each reproducer as a strict expected failure. If no `Damage` draws the input alone, add one that does.
- Never mark a property test as an expected failure: it would then stop checking every other input.
- Narrow the strategy only to leave out an input that providers and users never produce, or one whose shape needs its own strategy. List each narrowing with its reason in the `tests/history_strategies.py` module docstring.
- Hypothesis settings are module-local; there is no suite-wide profile. `tests/test_history_properties.py` gives each property its `PROPERTY_SETTINGS`, a derandomized batch of 50 examples, so a run is reproducible, and `PROPERTY_COST`, which exempts the properties from the per-test budget, since their cost is the batch they draw. Hunt for new failures with `HISTORY_PROPERTY_EXAMPLES=1000 uv run pytest tests/test_history_properties.py`, which draws 1000 randomized examples per test.

## Proving a refactor keeps stream events, requests, UI output, realtime behavior, tool plumbing, run event streams, run results, spans and durable execution

A refactor of a streamed response (`StreamedResponse._get_event_iterator`, `__aiter__`, or what feeds them) must leave the events consumers receive unchanged, and a refactor of how a model builds its request must leave the request it sends unchanged. A refactor of a UI adapter under `pydantic_ai/ui/` must leave unchanged the events `UIEventStream.transform_stream` emits, what `load_messages` and `dump_messages` return, and the web API's responses. A refactor of a realtime connection under `pydantic_ai/realtime/` must leave unchanged the frames it sends to the provider, the frames `RealtimeConnection.frames` yields, lifecycle events and `StaleEvent`s included, and what `RealtimeConnection.send` returns. A refactor of a realtime session above its connection (`SessionCore`, `RealtimeSession`, `InferredLifecycle` or `infer_realtime_model`) must leave five things unchanged: what each `SessionCore` call is handed and returns, the events and tap items the session yields, what it holds once it closes, the errors its public calls raise, and the model `infer_realtime_model` returns. A refactor of tool plumbing (the tool manager, toolsets, `MCPToolset` and `MCPSamplingModel`) must leave unchanged the tool hooks a run calls, in order, with what each is handed and returns, the exceptions and warnings tests see, and what `MCPSamplingModel` sends and returns. A refactor of a run's event stream (a capability's `wrap_run_event_stream`, the graph nodes that stream, or `AgentStream`) must leave unchanged the events a run's root capability hands its consumer, in order, and what `AgentStream.stream_text`, `stream_output`, `get_output` and `validate_response_output` yield, return or raise. A refactor of the agent run loop (the graph nodes, tool execution, `AgentRun`, or how a run ends) must leave unchanged what each run ends with: its output, its messages, its usage and the error it raises, and the messages and usage each `run_stream` result holds. A refactor of instrumentation (`capabilities/instrumentation.py` or what it calls) must leave unchanged the spans each run ends: their names, parents, kinds, attributes, statuses and events. A refactor of durable execution under `pydantic_ai/durable_exec/` must leave unchanged the names it registers with Temporal, DBOS and Prefect, the commands each Temporal workflow run issues, the operations each DBOS workflow checks, and the key each Prefect cache policy computes from its inputs. `tests/refactor_capture.py` records the streams each selected test iterates, the requests it sends, what the UI adapters it runs produce, what the realtime connections it runs send and yield, what the realtime sessions it runs do above their connections, the tool hooks its runs call, the event streams its runs hand their consumers, what its `AgentStream` calls yield, return or raise, what its agent runs end with, the spans it ends, the exceptions its `pytest.raises` and `pytest.RaisesGroup` blocks catch, the warnings it raises, the names durable execution registers, the commands its Temporal workflow runs issue, the operations its DBOS workflows check, and the Prefect cache keys it computes, once on a base commit and once on the working tree, and lists the tests whose records differ:

```bash
uv run python -m tests.refactor_capture "$(git merge-base HEAD upstream/main)" <test nodes>
```

Select one or two test nodes that reach each changed line, not whole files. The command exits non-zero when a test's records differ or only one side has them; put its summary in the PR. Check that the summary's per-target counts include the requests your change builds: a request sent through a mocked SDK client is recorded only when `SDK_MOCKS` in `tests/refactor_capture.py` lists the mock's method; a call on `FunctionModel` or `TestModel` counts as a request, recorded with the messages, model settings and model request parameters the model is handed. For a UI adapter refactor, check that the per-UI-target counts include each event stream class, adapter method and web API route your change reaches. For a realtime connection refactor, check that the per-realtime-target counts include the `frames` and `send` of each connection class your change reaches, and the test double each selected test sends its frames through: a cassette's `ReplayWebSocket`, or a socket or `AsyncSession` double under `tests/realtime/`. For a realtime session refactor, check that the per-session-target counts include `infer_realtime_model` and each `SessionCore`, `RealtimeSession` and `InferredLifecycle` method your change reaches. Count an `InferredLifecycle` method only from a test that calls the lifecycle directly. What a connection's lifecycle returns to its `frames` or `send` shows in that connection's `realtime` records. For a tool plumbing refactor, check that the per-hook-target counts include each tool hook your change reaches. For MCP sampling, check that the per-request-target counts include `MCPSamplingModel.request` and the `create_message` of a mocked session: a real session's calls are recorded only where its peer handles them. For a run event stream refactor, check the per-run-event-kind counts, and that the per-agent-stream-target counts include each `AgentStream` method your change reaches. A `stream_text` or `stream_output` call that leaves `debounce_by` set groups its yields by when the events arrive. When a node's records differ only in that grouping, run the node again once the load is down. For an agent run loop refactor, check that the per-run-result-target counts include `Agent.iter`, and `AbstractAgent.run_stream` where your change reaches it. Messages a run adds after its last request show in no other record. Timestamps are normalized, so a change to when a part was created doesn't show. For an instrumentation refactor, check that the per-span-name counts include each span your change ends. A span that isn't recording, like one a sampler drops, records nothing, so the capture can't show a change to what the code does with one. An exception counts only when a `pytest.raises` or `pytest.RaisesGroup` block catches it, and a warning only when the filters let it through while a test runs, so check the exception and warning counts too. For a durable execution refactor, check the durable name, Temporal workflow run, DBOS workflow and cache key counts, and that the per-target counts include each workflow and cache policy your change reaches. A name an agent registers while its module is collected is recorded under the module's node. Temporal's tests skip on Python 3.14 and later, so capture them with the Python 3.13 environment `make install-all-python` creates: `.venv313/bin/python -m tests.refactor_capture "$(git merge-base HEAD upstream/main)" <test nodes>`. The module docstring says what it records and normalizes.

## Dependency floors

Never raise a dependency's minimum version in a `pyproject.toml` without a reason. Give the reason in a comment next to the requirement: what the code now needs from that version. The `test-lowest-versions` CI job installs the declared minimums, so each one is the oldest version the suite tests. A raised minimum moves every user onto the newer version, and without a recorded reason no later change can tell whether it can come down again.

## Directory Structure

```
tests/
├── conftest.py              # shared fixtures
├── cassette_hooks.py        # scrubbing and header filtering applied while recording
├── assets/                  # binary test files
├── cassettes/               # VCR recordings for root tests
├── models/
│   ├── conftest.py          # model-specific fixtures (if needed)
│   ├── cassettes/           # VCR recordings per test file
│   │   ├── test_openai/
│   │   ├── test_anthropic/
│   │   └── ...
│   └── test_*.py
├── providers/
│   └── test_*.py            # provider initialization tests (unit)
├── ui_roundtrip/            # UI adapter round trips through the real JS clients (needs `npm ci --ignore-scripts`)
└── test_*.py                # feature tests (prefer VCR + parametrize)
```
