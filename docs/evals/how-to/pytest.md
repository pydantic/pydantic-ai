# Pytest Integration

Run a [`Dataset`][pydantic_evals.dataset.Dataset] as part of your pytest suite, with the fixtures you already have.

## Use Your Existing Fixtures

Evaluate the dataset in an ordinary test and call
[`report.assert_passed()`][pydantic_evals.reporting.EvaluationReport.assert_passed] on the result. This needs no
pytest plugin: fixtures, parametrization and markers work as in any other test.

```python {title="test_support_eval.py"}
import pytest

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Contains


class SupportApp:
    async def answer(self, question: str, *, model: str) -> str:
        return f'You can request a refund within 30 days. You asked: {question}'


@pytest.fixture
def support_app() -> SupportApp:
    return SupportApp()


@pytest.fixture
def refund_cases() -> Dataset[str, str, None]:
    return Dataset(
        name='refunds',
        cases=[Case(name='window', inputs='Can I get my money back?')],
        evaluators=[Contains(value='30 days')],
    )


@pytest.mark.anyio
@pytest.mark.parametrize('model', ['{{ openai:small }}', '{{ openai:medium }}'])
async def test_refunds(support_app: SupportApp, refund_cases: Dataset[str, str, None], model: str):
    async def answer(question: str) -> str:
        return await support_app.answer(question, model=model)

    report = await refund_cases.evaluate(answer, progress=False)
    report.assert_passed()
```

Each parameter value is its own test, so you can rerun one model by its node ID. The dataset fixture can just as well
load its cases from a file.

[`assert_passed()`][pydantic_evals.reporting.EvaluationReport.assert_passed] raises an `AssertionError` when:

- any task case raised an exception
- no assertions were produced
- the assertion pass rate is below `1.0`
- any evaluator raised an exception
- any report evaluator raised an exception

Its keyword arguments adjust these criteria, for example `report.assert_passed(min_assertion_pass_rate=0.95)`. Call
[`report.print()`][pydantic_evals.reporting.EvaluationReport.print] before it to see the full report.

## Helper Functions

[`assert_evaluation_passes()`][pydantic_evals.pytest.assert_evaluation_passes] and
[`assert_evaluation_passes_sync()`][pydantic_evals.pytest.assert_evaluation_passes_sync] run the evaluation and check
the report in one call, also without enabling the plugin. Compared to `assert_passed()`, their failure message includes
the rendered report and no traceback, and `report_check` runs checks of your own. They need
`pip install 'pydantic-evals[pytest]'`.

```python
import pytest

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected
from pydantic_evals.pytest import assert_evaluation_passes

dataset = Dataset(
    name='uppercase',
    cases=[
        Case(name='basic', inputs='hello', expected_output='HELLO'),
    ],
    evaluators=[EqualsExpected()],
)


@pytest.mark.anyio
async def test_uppercase_eval():
    await assert_evaluation_passes(dataset, str.upper)
```

## Use the `eval` Marker

The optional plugin adds `pytest.mark.eval` to run a dataset as a test and show its report in pytest's terminal summary.

Install it:

```bash
pip install 'pydantic-evals[pytest]'
```

### Enable the Plugin

pytest doesn't load the plugin on its own, so suites that don't use it are unaffected. Enable it in the
`conftest.py` at the root of your tests:

```python {title="conftest.py"}
pytest_plugins = ['pydantic_evals.pytest']
```

Or pass `-p pydantic_evals.pytest` on the command line or in `addopts`:

```toml
[tool.pytest.ini_options]
addopts = "-p pydantic_evals.pytest"
```

The plugin only acts on tests marked with `pytest.mark.eval(dataset, ...)` whose first argument is a
[`Dataset`][pydantic_evals.dataset.Dataset]. An `eval` marker without a dataset is left to your project.

### Mark a Task Function

The recommended pattern is to mark the task function directly. The marked function receives each
[`Case.inputs`][pydantic_evals.dataset.Case.inputs] value as its first positional parameter and returns the task
output. Any other parameters need defaults, as the plugin passes only the inputs; to use pytest fixtures, use a
[task factory](#use-pytest-fixtures). A marked method's `self` comes first, as usual. Apply the marker to each test function: on a class or module, it's a
collection error.

```python
import pytest

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected

dataset = Dataset(
    name='uppercase',
    cases=[
        Case(name='basic', inputs='hello', expected_output='HELLO'),
    ],
    evaluators=[EqualsExpected()],
)


@pytest.mark.eval(dataset)
async def test_uppercase(text: str) -> str:
    return text.upper()
```

Pytest collects this as one test item. The plugin runs [`Dataset.evaluate()`][pydantic_evals.dataset.Dataset.evaluate]
with `progress=False` and fails the test if the evaluation report does not meet the configured criteria.

At the end of the pytest run, the plugin renders each eval report in a `Pydantic Evals` terminal-summary section.
This also works when [`pytest-xdist`](https://pytest-xdist.readthedocs.io/) runs the tests in worker processes.

By default, the test fails when:

- any task case raises an exception
- no assertions are produced
- the assertion pass rate is below `1.0`
- any evaluator raises an exception
- any report evaluator raises an exception

### Configure Pass Criteria

Set marker keyword arguments to adjust the pass criteria and forward evaluation options:

```python
import pytest

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected

dataset = Dataset(
    name='uppercase',
    cases=[
        Case(name='basic', inputs='hello', expected_output='HELLO'),
    ],
    evaluators=[EqualsExpected()],
)


@pytest.mark.eval(
    dataset,
    min_assertion_pass_rate=0.95,
    max_concurrency=5,
    repeat=3,
)
async def test_uppercase(text: str) -> str:
    return text.upper()
```

By default every assertion must pass, and a run whose evaluators produce no assertions fails. Pass
`require_assertions=False` to let such a run pass: without assertions there's no pass rate to check.
The `fail_on_*` arguments control whether task, evaluator and report evaluator failures fail the test, and the
`include_*` arguments control what the report shows. See
[`assert_evaluation_passes`][pydantic_evals.pytest.assert_evaluation_passes] for each criterion.

Every [`Dataset.evaluate()`][pydantic_evals.dataset.Dataset.evaluate] keyword argument except the task can be passed
through the marker, such as `max_concurrency`, `repeat`, `retry_task` and `task_timeout`. The assertion pass rate
counts every assertion of every run once, so `repeat` doesn't change how much each case weighs.

Use `--pydantic-evals-report` to control terminal-summary report rendering:

```bash
pytest --pydantic-evals-report=all      # default: render every eval report
pytest --pydantic-evals-report=failures # render only reports that failed eval criteria
pytest --pydantic-evals-report=none     # disable terminal-summary eval reports
```

Use `report_check` for project-specific checks that need the full
[`EvaluationReport`][pydantic_evals.reporting.EvaluationReport]:

```python
import pytest

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected
from pydantic_evals.reporting import EvaluationReport

dataset = Dataset(
    name='uppercase',
    cases=[
        Case(name='basic', inputs='hello', expected_output='HELLO'),
    ],
    evaluators=[EqualsExpected()],
)


def check_report(report: EvaluationReport[str, str, None]) -> None:
    averages = report.averages()
    assert averages is not None
    assert averages.metrics.get('cost', 0) < 1


@pytest.mark.eval(dataset, report_check=check_report)
async def test_uppercase(text: str) -> str:
    return text.upper()
```

### Use Pytest Fixtures

If the eval task needs pytest fixtures, use `task_factory=True`. In this mode, the marked function receives pytest
fixtures and returns the task callable.

```python
import pytest

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected

dataset = Dataset(
    name='suffix',
    cases=[
        Case(name='basic', inputs='hello', expected_output='hello!'),
    ],
    evaluators=[EqualsExpected()],
)


@pytest.fixture
def suffix() -> str:
    return '!'


@pytest.mark.eval(dataset, task_factory=True)
def test_suffix_eval(suffix: str):
    def task(text: str) -> str:
        return text + suffix

    return task
```

Without `task_factory=True`, the marked function is the task itself, and the plugin raises a usage error if it can't
be called with just the case inputs.

A task factory can also be combined with `pytest.mark.parametrize`, for example to evaluate several implementations of
the same task. Each parameter value is its own pytest test, with its own evaluation report:

```python
from collections.abc import Callable

import pytest

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected

dataset = Dataset(
    name='uppercase',
    cases=[
        Case(name='basic', inputs='hello', expected_output='HELLO'),
    ],
    evaluators=[EqualsExpected()],
)


def uppercase(text: str) -> str:
    return text.upper()


def uppercase_ascii(text: str) -> str:
    return ''.join(chr(ord(char) - 32) if 'a' <= char <= 'z' else char for char in text)


@pytest.mark.eval(dataset, task_factory=True)
@pytest.mark.parametrize('task', [uppercase, uppercase_ascii])
def test_uppercase_eval(task: Callable[[str], str]):
    return task
```

A direct task can't be parametrized, as its only required parameter takes the case inputs.

## Logfire

The plugin does not configure Logfire or OpenTelemetry. To send eval runs to Logfire, configure it yourself, for example
in `conftest.py`:

```python
import logfire

logfire.configure(send_to_logfire='if-token-present')
```

Evals appear in Logfire when a Logfire token is available, for example from a local `.logfire` project configuration or
the `LOGFIRE_TOKEN` environment variable.

Span-based evaluators such as [`HasMatchingSpan`][pydantic_evals.evaluators.HasMatchingSpan] need an OpenTelemetry SDK
tracer provider, which configuring Logfire installs. This is the same as with `Dataset.evaluate()` outside pytest; see
[Span-Based Evaluation](../evaluators/span-based.md).

When Logfire provides a URL for the evaluation run, the pytest terminal summary links to it, clickable in a terminal
that supports links when pytest's output is colored:

```text
Logfire (uppercase): https://logfire-us.pydantic.dev/my-org/my-project/evals/uppercase/compare?experiment=...
```

If your eval task runs Pydantic AI agents and you want agent/model/tool spans inside the eval trace, also call
`logfire.instrument_pydantic_ai()` in your `conftest.py`.
