---
description: "Reference for the evaluators built into Pydantic Evals: exact match, contains, type checks, max duration, LLM judge, G-Eval, span checks and confusion matrices."
---

# Native Evaluators

Pydantic Evals provides several built-in evaluators for common evaluation tasks.

## Comparison Evaluators

### EqualsExpected

Check if the output exactly equals the expected output from the case.

```python
from pydantic_evals.evaluators import EqualsExpected

EqualsExpected()
```

**Parameters:**

- `evaluation_name` (str | None): Custom name for this evaluation in reports

**Returns:** `bool` - `True` if `ctx.output == ctx.expected_output`

**Example:**

```python
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected

dataset = Dataset(
    name='equals_expected_demo',
    cases=[
        Case(
            name='addition',
            inputs='2 + 2',
            expected_output='4',
        ),
    ],
    evaluators=[EqualsExpected()],
)
```

**Notes:**

- Skips evaluation if `expected_output` is `None` (returns empty dict `{}`)
- Because of that skip, a case whose expected output *is* `None` records no assertion at
  all, so it passes whatever the task returns. To assert that the output is `None`, use
  [`Equals(value=None)`](#equals), which takes the value explicitly.
- Uses Python's `==` operator, so works with any comparable types, and `True` matches `1` (unlike [`has_attributes`](span-based.md#attribute-conditions) span queries)
- For structured data, considers nested equality

---

### Equals

Check if the output equals a specific value.

```python
from pydantic_evals.evaluators import Equals

Equals(value='expected_result')
```

**Parameters:**

- `value` (Any): The value to compare against
- `evaluation_name` (str | None): Custom name for this evaluation in reports

**Returns:** `bool` - `True` if `ctx.output == value`. This is Python's `==`, so `True` matches `1`.

**Example:**

```python
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Equals

# Check output is always "success"
dataset = Dataset(
    name='equals_demo',
    cases=[Case(inputs='test')],
    evaluators=[
        Equals(value='success', evaluation_name='is_success'),
    ],
)
```

**Use Cases:**

- Checking for sentinel values
- Validating consistent outputs
- Testing classification into specific categories

---

### Contains

Check if the output contains a specific value or substring.

```python
from pydantic_evals.evaluators import Contains

Contains(
    value='substring',
    case_sensitive=True,
    as_strings=False,
)
```

**Parameters:**

- `value` (Any): The value to search for
- `case_sensitive` (bool): Case-sensitive comparison for strings (default: `True`)
- `as_strings` (bool): Convert both values to strings before checking (default: `False`)
- `evaluation_name` (str | None): Custom name for this evaluation in reports

**Returns:** [`EvaluationReason`][pydantic_evals.evaluators.EvaluationReason] - Pass/fail with explanation

**Behavior:**

Outside of substring checks (a string value in a string output, or `as_strings=True`), list and tuple items and dictionary keys and values are compared with Python's `==`, so `True` matches `1` (unlike [`has_attributes`](span-based.md#attribute-conditions) span queries).

For **strings**: checks substring containment

- `Contains(value='hello', case_sensitive=False)`
  - Matches: "Hello World", "say hello", "HELLO"
  - Doesn't match: "hi there"

For **lists/tuples**: checks membership

- `Contains(value='apple')`
  - Matches: `['apple', 'banana']`, `('apple',)`
  - Doesn't match: `['apples', 'orange']`

For **dicts**: checks key-value pairs

- `Contains(value={'name': 'Alice'})`
  - Matches: `{'name': 'Alice', 'age': 30}`
  - Doesn't match: `{'name': 'Bob'}`

**Example:**

```python
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Contains

dataset = Dataset(
    name='contains_demo',
    cases=[Case(inputs='test')],
    evaluators=[
        # Check for required keywords
        Contains(value='terms and conditions', case_sensitive=False),
        # Check for PII (fail if found)
        # Note: Use a custom evaluator that returns False when PII found
    ],
)
```

**Use Cases:**

- Required content verification
- Keyword detection
- PII/sensitive data detection
- Multi-value validation

---

## Type Validation

### IsInstance

Check if the output is an instance of a type with the given name.

```python
from pydantic_evals.evaluators import IsInstance

IsInstance(type_name='str')
```

**Parameters:**

- `type_name` (str): The type name to check (uses `__name__` or `__qualname__`)
- `evaluation_name` (str | None): Custom name for this evaluation in reports

**Returns:** [`EvaluationReason`][pydantic_evals.evaluators.EvaluationReason] - Pass/fail with type information

**Example:**

```python
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import IsInstance

dataset = Dataset(
    name='isinstance_demo',
    cases=[Case(inputs='test')],
    evaluators=[
        # Check output is always a string
        IsInstance(type_name='str'),
        # Check for Pydantic model
        IsInstance(type_name='MyModel'),
        # Check for dict
        IsInstance(type_name='dict'),
    ],
)
```

**Notes:**

- Matches against both `__name__` and `__qualname__` of the type
- Works with built-in types (`str`, `int`, `dict`, `list`, etc.)
- Works with custom classes and Pydantic models
- Checks the entire MRO (Method Resolution Order) for inheritance

**Use Cases:**

- Format validation
- Structured output verification
- Type consistency checks

---

## Performance Evaluation

### MaxDuration

Check if task execution time is under a maximum threshold.

```python
from datetime import timedelta

from pydantic_evals.evaluators import MaxDuration

MaxDuration(seconds=2.0)
# or
MaxDuration(seconds=timedelta(seconds=2))
```

**Parameters:**

- `seconds` (float | timedelta): Maximum allowed duration

**Returns:** `bool` - `True` if `ctx.duration <= seconds`

**Example:**

```python
from datetime import timedelta

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import MaxDuration

dataset = Dataset(
    name='max_duration_demo',
    cases=[Case(inputs='test')],
    evaluators=[
        # SLA: must respond in under 2 seconds
        MaxDuration(seconds=2.0),
        # Or using timedelta
        MaxDuration(seconds=timedelta(milliseconds=500)),
    ],
)
```

**Use Cases:**

- SLA compliance
- Performance regression testing
- Latency requirements
- Timeout validation

**See Also:** [Concurrency & Performance](../how-to/concurrency.md)

---

## LLM-as-a-Judge

### LLMJudge

Use an LLM to evaluate subjective qualities based on a rubric.

```python
from pydantic_evals.evaluators import LLMJudge

LLMJudge(
    rubric='Response is accurate and helpful',
    model='openai:gpt-5.2',
    include_input=False,
    include_expected_output=False,
    model_settings=None,
    score=False,
    assertion={'include_reason': True},
)
```

**Parameters:**

- `rubric` (str): The evaluation criteria (required)
- `model` (Model | KnownModelName | str | None): Model to use (default: `'openai:gpt-5.2'`)
- `include_input` (bool): Include task inputs in the prompt (default: `False`)
- `include_expected_output` (bool): Include expected output in the prompt (default: `False`)
- `model_settings` (ModelSettings | None): Custom model settings
- `score` (OutputConfig | False): Configure score output (default: `False`)
- `assertion` (OutputConfig | False): Configure assertion output (default: includes reason)

**Returns:** Depends on `score` and `assertion` parameters (see below)

**Output Modes:**

By default, returns a **boolean assertion** with reason:

- `LLMJudge(rubric='Response is polite')`
  - Returns: `{'LLMJudge_pass': EvaluationReason(value=True, reason='...')}`

Return a **score** (0.0 to 1.0) instead. A score outside that range makes the whole evaluator fail, so it is recorded as an [`EvaluatorFailure`][pydantic_evals.evaluators.EvaluatorFailure] and the pass/fail verdict is dropped too:

- `LLMJudge(rubric='Response quality', score={'include_reason': True}, assertion=False)`
  - Returns: `{'LLMJudge_score': EvaluationReason(value=0.85, reason='...')}`

Return **both** score and assertion:

- `LLMJudge(rubric='Response quality', score={'include_reason': True}, assertion={'include_reason': True})`
  - Returns: `{'LLMJudge_score': EvaluationReason(value=0.85, reason='...'), 'LLMJudge_pass': EvaluationReason(value=True, reason='...')}`

**Customize evaluation names:**

- `LLMJudge(rubric='Response is factually accurate', assertion={'evaluation_name': 'accuracy', 'include_reason': True})`
  - Returns: `{'accuracy': EvaluationReason(value=True, reason='...')}`

**Example:**

```python
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import LLMJudge

dataset = Dataset(
    name='llm_judge_demo',
    cases=[Case(inputs='test', expected_output='result')],
    evaluators=[
        # Basic accuracy check
        LLMJudge(
            rubric='Response is factually accurate',
            include_input=True,
        ),
        # Quality score with different model
        LLMJudge(
            rubric='Overall response quality',
            model='{{ anthropic:medium }}',
            score={'evaluation_name': 'quality', 'include_reason': False},
            assertion=False,
        ),
        # Check against expected output
        LLMJudge(
            rubric='Response matches the expected answer semantically',
            include_input=True,
            include_expected_output=True,
        ),
    ],
)
```

**See Also:** [LLM Judge Deep Dive](llm-judge.md)

### StructuredJudge

Ask a judge typed questions about the output and report its answers: a yes or no as an assertion, one of a
set of options as a label, or a score, bounded by the type you pass. Several questions go out in one model
request, one measure per question, named after the question. Where [`LLMJudge`](#llmjudge) grades against a
rubric and explains its verdict, `StructuredJudge` reports the answers themselves, with no prose.

```python
from typing import Literal

from pydantic import BaseModel, Field

from pydantic_evals.evaluators import StructuredJudge

# One question, answered yes or no
StructuredJudge('Is the reply polite?')

# One question with a typed answer: a choice is a label
StructuredJudge(
    'How does the reply treat the customer?',
    output_type=Literal['warm', 'neutral', 'curt'],
    evaluation_name='tone',
)

# A rubric per measure, each answered with a pass/fail assertion
StructuredJudge(
    {
        'follows_policy': 'The reply neither promises a fix date nor blames the customer.',
        'gives_next_step': 'The reply gives the customer a concrete next step.',
    }
)


# Or a model whose fields are the questions, for scores and labels as well as assertions
class ReplyReview(BaseModel):
    """Judge a support reply against the support policy."""

    policy: Literal['compliant', 'violation'] = Field(
        description='Does the reply comply with the policy: no promised fix dates, no blaming the customer?'
    )
    completeness: float = Field(ge=0, le=1, description='How completely does it answer?')


StructuredJudge(ReplyReview, include_input=True)
```

**Parameters:**

- `questions` (str | Mapping[str, str] | type): One question; a mapping of measure name to rubric; or a
  Pydantic model, dataclass or `TypedDict` whose fields are the questions (required)
- `output_type`: The type of a single question's answer: `bool` (default), a `Literal` or `Enum` of
  strings, or a `float` bounded by its type, such as `Annotated[float, Field(ge=0, le=1)]`. A rubric is
  answered yes or no, and a field with its own type, so pass a model of questions as `questions`, not as
  `output_type`
- `model` (Model | KnownModelName | None): Model to use (default: `'openai:gpt-5.2'`)
- `include_input` (bool): Include task inputs in the prompt (default: `False`)
- `include_expected_output` (bool): Include the expected output in the prompt (default: `False`)
- `model_settings` (ModelSettings | None): Custom model settings
- `evaluation_name` (str | None): Custom name for the evaluator, which names a single question's measure
  and the evaluator's failure (default: `'StructuredJudge'`); a rubric or a field is named after its key

**Returns:** the answer to a single question, or a mapping of question name to answer — `bool` as an
assertion, `int`/`float` as a score, `str` as a label, and an `Enum` as whatever its value is. An answer of
`None` is reported as no measure. When the judge reports a confidence for an answer, as a
[decision model](../../models/decision.md) such as [TypeSafe's Jev](../../models/typesafe.md) does, the
confidence is the answer's reason.

One request answering every question also fails as one, and asking the questions together can move the
answers. See [Several Measures in One Request](llm-judge.md#several-measures-in-one-request).

A question answered yes or no and the mapping of rubrics can be written in a YAML or JSON dataset file. Any
other `output_type` and a model of questions are Python types, so a dataset that uses either can't be saved
and is built in Python.

---

### GEval

Chain-of-thought evaluation following the G-Eval method (Liu et al., 2023): the judge applies
explicit evaluation steps and returns an integer score in `score_range` with a reasoning trace.

```python
from pydantic_evals.evaluators import GEval

GEval(
    criteria='coherence',
    evaluation_steps=[
        'Read the output carefully.',
        'Check that each sentence follows logically from the previous one.',
        'Assign a score from 1 (incoherent) to 5 (fully coherent).',
    ],
    score_range=(1, 5),
    include_input=False,
)
```

**Parameters:**

- `criteria` (str): The aspect being evaluated, e.g. `'coherence'` (required)
- `evaluation_steps` (list[str]): Explicit chain-of-thought steps the judge should follow (required)
- `score_range` (tuple[int, int]): Inclusive integer score range (default: `(1, 5)`)
- `include_input` (bool): Include task inputs in the prompt (default: `False`)
- `model` (Model | KnownModelName | str | None): Model to use (default: `'openai:gpt-5.2'`)
- `model_settings` (ModelSettings | None): Custom model settings
- `evaluation_name` (str | None): Custom name for the result (default: `'GEval'`)

**Returns:** `EvaluationReason` with the integer score and the judge's reasoning

When the judge model cannot generate text, like a [decision model](../../models/decision.md) such as
[TypeSafe's Jev](../../models/typesafe.md), the score keeps the requested integer scale and the reason
is `None`. Scoring becomes one question with a level per score, so `score_range` may contain at most
20 levels.

**See Also:** [Standard Quality Metrics](standard-quality-metrics.md)

---

## Span-Based Evaluation

### HasMatchingSpan

Check if OpenTelemetry spans match a query (requires the `logfire` SDK to be configured; no Pydantic Logfire account is needed).

```python
from pydantic_evals.evaluators import HasMatchingSpan

HasMatchingSpan(
    query={'name_contains': 'tool_call'},
    evaluation_name='called_tool',
)
```

**Parameters:**

- `query` ([`SpanQuery`][pydantic_evals.otel.SpanQuery]): Query to match against spans
- `evaluation_name` (str | None): Custom name for this evaluation in reports

**Returns:** `bool` - `True` if any span matches the query. To check a condition on every span, see
[Checking every span](span-based.md#checking-every-span).

**Example:**

```python
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import HasMatchingSpan

dataset = Dataset(
    name='span_check_demo',
    cases=[Case(inputs='test')],
    evaluators=[
        # Check that a specific tool was called
        HasMatchingSpan(
            query={'name_contains': 'search_database'},
            evaluation_name='used_database',
        ),
        # Check for errors
        HasMatchingSpan(
            query={'has_status': 'error'},
            evaluation_name='had_errors',
        ),
        # Every LLM call took at most 2s (assumes the task runs inside a 'task_execution' span)
        HasMatchingSpan(
            query={
                'name_equals': 'task_execution',
                'no_descendant_has': {
                    'name_equals': 'llm_call',
                    'not_': {'max_duration': 2.0},  # seconds
                },
            },
            evaluation_name='llm_fast_enough',
        ),
    ],
)
```

**See Also:** [Span-Based Evaluation](span-based.md)

---

## Native Report Evaluators

In addition to the case-level evaluators above, Pydantic Evals provides report evaluators that
analyze entire experiment results. These are passed via the `report_evaluators` parameter on `Dataset`.

| Report Evaluator | Purpose | Output |
|------------------|---------|--------|
| [`ConfusionMatrixEvaluator`][pydantic_evals.evaluators.ConfusionMatrixEvaluator] | Classification confusion matrix | `ConfusionMatrix` |
| [`PrecisionRecallEvaluator`][pydantic_evals.evaluators.PrecisionRecallEvaluator] | PR curve with AUC | `PrecisionRecall` + `ScalarResult` |
| [`ROCAUCEvaluator`][pydantic_evals.evaluators.ROCAUCEvaluator] | ROC curve with AUC | `LinePlot` + `ScalarResult` |
| [`KolmogorovSmirnovEvaluator`][pydantic_evals.evaluators.KolmogorovSmirnovEvaluator] | KS plot with KS statistic | `LinePlot` + `ScalarResult` |

**See:** [Report Evaluators](report-evaluators.md) for full documentation, parameters, and examples,
including how to write custom report evaluators that produce `ScalarResult` and `TableResult` analyses.

---

## Quick Reference Table

### Case-Level Evaluators

| Evaluator | Purpose | Return Type | Cost | Speed |
|-----------|---------|-------------|------|-------|
| [`EqualsExpected`][pydantic_evals.evaluators.EqualsExpected] | Exact match with expected | `bool` | Free | Instant |
| [`Equals`][pydantic_evals.evaluators.Equals] | Equals specific value | `bool` | Free | Instant |
| [`Contains`][pydantic_evals.evaluators.Contains] | Contains value/substring | `bool` + reason | Free | Instant |
| [`IsInstance`][pydantic_evals.evaluators.IsInstance] | Type validation | `bool` + reason | Free | Instant |
| [`MaxDuration`][pydantic_evals.evaluators.MaxDuration] | Performance threshold | `bool` | Free | Instant |
| [`LLMJudge`][pydantic_evals.evaluators.LLMJudge] | Subjective quality | `bool` and/or `float` | $$ | Slow |
| [`StructuredJudge`][pydantic_evals.evaluators.StructuredJudge] | Typed questions, one request | `bool`, `int`, `float` or `str` per question + confidence | $$ | Slow |
| [`GEval`][pydantic_evals.evaluators.GEval] | Chain-of-thought scoring | `int` + reason | $$ | Slow |
| [`HasMatchingSpan`][pydantic_evals.evaluators.HasMatchingSpan] | Behavioral check | `bool` | Free | Fast |

### Report-Level Evaluators

| Evaluator | Purpose | Output Type | Cost | Speed |
|-----------|---------|-------------|------|-------|
| [`ConfusionMatrixEvaluator`][pydantic_evals.evaluators.ConfusionMatrixEvaluator] | Classification matrix | `ConfusionMatrix` | Free | Instant |
| [`PrecisionRecallEvaluator`][pydantic_evals.evaluators.PrecisionRecallEvaluator] | PR curve with AUC | `PrecisionRecall` | Free | Instant |

## Combining Evaluators

Best practice is to combine fast deterministic checks with slower LLM evaluations:

```python
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import (
    Contains,
    IsInstance,
    LLMJudge,
    MaxDuration,
)

dataset = Dataset(
    name='combined_evaluators',
    cases=[Case(inputs='test')],
    evaluators=[
        # Fast checks first (fail fast)
        IsInstance(type_name='str'),
        Contains(value='required_field'),
        MaxDuration(seconds=2.0),
        # Expensive LLM checks last
        LLMJudge(rubric='Response is helpful and accurate'),
    ],
)
```

This approach:

1. Catches format/structure issues immediately
2. Validates required content quickly
3. Only runs expensive LLM evaluation if basic checks pass
4. Provides comprehensive quality assessment

## Next Steps

- **[LLM Judge](llm-judge.md)** - Deep dive on LLM-as-a-Judge evaluation
- **[Custom Evaluators](custom.md)** - Write your own evaluation logic
- **[Report Evaluators](report-evaluators.md)** - Experiment-wide analyses (confusion matrices, PR curves, etc.)
- **[Span-Based Evaluation](span-based.md)** - Using OpenTelemetry spans for behavioral checks
