---
description: "Get structured output from Pydantic AI agents as validated Pydantic models or text, with tool, native or prompted output modes, validators and streaming."
---

"Output" refers to the final value returned from [running an agent](agent.md#running-agents). This can be either plain text, [structured data](#structured-output), an [image](#image-output), or the result of a [function](#output-functions) called with arguments provided by the model.

The output is wrapped in [`AgentRunResult`][pydantic_ai.agent.AgentRunResult] or [`StreamedRunResult`][pydantic_ai.result.StreamedRunResult] so that you can access other data, like [usage][pydantic_ai.usage.RunUsage] of the run and [message history](message-history.md#accessing-messages-from-results).

Both `AgentRunResult` and `StreamedRunResult` are generic in the data they wrap, so typing information about the data returned by the agent is preserved.

A run ends when the model responds with one of the output types, or, if no output type is specified or `str` is one of the allowed options, when a plain text response is received. A run can also be cancelled if usage limits are exceeded, see [Usage Limits](agent.md#usage-limits). With [`DeferredToolRequests`](deferred-tools.md) or [`PendingModelResponse`](batch.md#ending-a-run-while-it-waits) in the output type, a run can also end early, so you can approve its tools or wait for a model request the provider is still processing, like a batch request, and resume it later.

Here's an example using a Pydantic model as the `output_type`, forcing the model to respond with data matching our specification:

```python {title="olympics.py" line_length="90"}
from pydantic import BaseModel

from pydantic_ai import Agent


class CityLocation(BaseModel):
    city: str
    country: str


agent = Agent('{{ google:medium }}', output_type=CityLocation)
result = agent.run_sync('Where were the olympics held in 2012?')
print(result.output)
#> city='London' country='United Kingdom'
print(result.usage)
#> RunUsage(cost=Decimal('0.0001455'), input_tokens=57, output_tokens=8, requests=1)
```

_(This example is complete, it can be run "as is")_

## Structured output data {#structured-output}

The [`Agent`][pydantic_ai.Agent] class constructor takes an `output_type` argument that takes one or more types or [output functions](#output-functions). It supports simple scalar types, list and dict types (including `TypedDict`s and [`StructuredDict`s](#structured-dict)), dataclasses and Pydantic models, as well as type unions -- generally everything supported as type hints in a Pydantic model. You can also pass a list of multiple choices.

By default, Pydantic AI leverages the model's tool calling capability to make it return structured data. When multiple output types are specified (in a union or list), each member is registered with the model as a separate output tool in order to reduce the complexity of the schema and maximise the chances a model will respond correctly. This has been shown to work well across a wide range of models. If you'd like to change the names of the output tools, use a model's native structured output feature, or pass the output schema to the model in its [instructions](agent.md#instructions), you can use an [output mode](#output-modes) marker class.

When no output type is specified, or when `str` is among the output types, any plain text response from the model will be used as the output data.
If `str` is not among the output types, the model is forced to return structured data or call an output function.

If the output type schema is not of type `"object"` (e.g. it's `int` or `list[int]`), the output type is wrapped in a single element object, so the schema of all tools registered with the model are object schemas.

Structured outputs (like tools) use Pydantic to build the JSON schema used for the tool, and to validate the data returned by the model.

!!! note "Type checking considerations"
    The Agent class is generic in its output type, and this type is carried through to `AgentRunResult.output` and `StreamedRunResult.output` so that your IDE or static type checker can warn you when your code doesn't properly take into account all the possible values those outputs could have.

    Static type checkers like pyright and mypy will do their best to infer the agent's output type from the `output_type` you've specified, but they're not always able to do so correctly when you provide functions or multiple types in a union or list, even though Pydantic AI will behave correctly. When this happens, your type checker will complain even when you're confident you've passed a valid `output_type`, and you'll need to help the type checker by explicitly specifying the generic parameters on the `Agent` constructor. This is shown in the second example below and the output functions example further down.

    Specifically, there are three valid uses of `output_type` where you'll need to do this:

    1. With mypy or Pyright before 1.1.412: when using a type expression that isn't a plain class, like a union `output_type=Foo | Bar`, a `Literal['a', 'b']`, or a constrained `Annotated[float, Field(ge=0, le=1)]`. Pyright 1.1.412 and later accepts these as [PEP 747](https://peps.python.org/pep-0747/) type forms and infers the type they spell, but mypy and older Pyright versions do not consider them a valid value for `output_type`. In addition to the generic parameters on the `Agent` constructor, you'll need to add `# type: ignore` to the line that passes the type expression to `output_type`. For a union, you can alternatively use a list: `output_type=[Foo, Bar]`.
    2. With mypy: When using a list, as a functionally equivalent alternative to a union, or because you're passing in [output functions](#output-functions). Pyright does handle this correctly, and we've filed [an issue](https://github.com/python/mypy/issues/19142) with mypy to try and get this fixed.
    3. With mypy: when using an async output function. Pyright does handle this correctly, and we've filed [an issue](https://github.com/python/mypy/issues/19143) with mypy to try and get this fixed.

Here's an example of returning either text or structured data:

```python {title="box_or_error.py"}

from pydantic import BaseModel

from pydantic_ai import Agent


class Box(BaseModel):
    width: int
    height: int
    depth: int
    units: str


agent = Agent(
    '{{ openai:small }}',
    output_type=[Box, str], # (1)!
    instructions=(
        "Extract me the dimensions of a box, "
        "if you can't extract all data, ask the user to try again."
    ),
)

result = agent.run_sync('The box is 10x20x30')
print(result.output)
#> Please provide the units for the dimensions (e.g., cm, in, m).

result = agent.run_sync('The box is 10x20x30 cm')
print(result.output)
#> width=10 height=20 depth=30 units='cm'
```

1. This could also have been a union: `output_type=Box | str`. However, as explained in the "Type checking considerations" section above, with mypy or older Pyright versions that would've required explicitly specifying the generic parameters on the `Agent` constructor and adding `# type: ignore` to this line in order to be type checked correctly.

_(This example is complete, it can be run "as is")_

Here's an example of using a union return type, which will register multiple output tools and wrap non-object schemas in an object:

```python {title="colors_or_sizes.py"}
from pydantic_ai import Agent

agent = Agent[object, list[str] | list[int]](
    '{{ openai:small }}',
    output_type=list[str] | list[int],  # (1)!
    instructions='Extract either colors or sizes from the shapes provided.',
)

result = agent.run_sync('red square, blue circle, green triangle')
print(result.output)
#> ['red', 'blue', 'green']

result = agent.run_sync('square size 10, circle size 20, triangle size 30')
print(result.output)
#> [10, 20, 30]
```

1. As explained in the "Type checking considerations" section above, with mypy or older Pyright versions, using a union rather than a list requires explicitly specifying the generic parameters on the `Agent` constructor and adding `# type: ignore` to this line in order to be type checked correctly.

_(This example is complete, it can be run "as is")_

### Output functions

Instead of plain text or structured data, you may want the output of your agent run to be the result of a function called with arguments provided by the model, for example to further process or validate the data provided through the arguments (with the option to tell the model to try again), or to hand off to another agent.

Output functions are similar to [function tools](tools.md), but the model is forced to call one of them, the call ends the agent run, and the result is not passed back to the model.

As with tool functions, output function arguments provided by the model are validated using Pydantic (with optional [validation context](#validation-context)), can optionally take [`RunContext`][pydantic_ai.tools.RunContext] as the first argument, and can raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to ask the model to try again with modified arguments (or with a different output type).

Output functions do not support [`ToolFailed`][pydantic_ai.exceptions.ToolFailed], which is reserved for [function-tool failures](tools-advanced.md#tool-failed). Here, `ToolFailed` is treated like any ordinary exception: an [`on_output_process_error` hook](hooks.md#error-hooks) can recover from it, otherwise it aborts the run.

To specify output functions, you set the agent's `output_type` to either a single function (or bound instance method), or a list of functions. The list can also contain other output types like simple scalars or entire Pydantic models.
You typically do not want to also register your output function as a tool (using the `@agent.tool` decorator or `tools` argument), as this could confuse the model about which it should be calling.

Here's an example of all of these features in action:

```python {title="output_functions.py"}
import re

from pydantic import BaseModel

from pydantic_ai import Agent, ModelRetry, RunContext, UnexpectedModelBehavior


class Row(BaseModel):
    name: str
    country: str


tables = {
    'capital_cities': [
        Row(name='Amsterdam', country='Netherlands'),
        Row(name='Mexico City', country='Mexico'),
    ]
}


class SQLFailure(BaseModel):
    """An unrecoverable failure. Only use this when you can't change the query to make it work."""

    explanation: str


def run_sql_query(query: str) -> list[Row]:
    """Run a SQL query on the database."""

    select_table = re.match(r'SELECT (.+) FROM (\w+)', query)
    if select_table:
        column_names = select_table.group(1)
        if column_names != '*':
            raise ModelRetry("Only 'SELECT *' is supported, you'll have to do column filtering manually.")

        table_name = select_table.group(2)
        if table_name not in tables:
            raise ModelRetry(
                f"Unknown table '{table_name}' in query '{query}'. Available tables: {', '.join(tables.keys())}."
            )

        return tables[table_name]

    raise ModelRetry(f"Unsupported query: '{query}'.")


sql_agent = Agent[object, list[Row] | SQLFailure](
    '{{ openai:medium }}',
    output_type=[run_sql_query, SQLFailure],
    instructions='You are a SQL agent that can run SQL queries on a database.',
)


async def hand_off_to_sql_agent(ctx: RunContext, query: str) -> list[Row]:
    """I take natural language queries, turn them into SQL, and run them on a database."""

    # Drop the final message with the output tool call, as it shouldn't be passed on to the SQL agent
    messages = ctx.messages[:-1]
    try:
        result = await sql_agent.run(query, message_history=messages)
        output = result.output
        if isinstance(output, SQLFailure):
            raise ModelRetry(f'SQL agent failed: {output.explanation}')
        return output
    except UnexpectedModelBehavior as e:
        # Bubble up potentially retryable errors to the router agent
        if (cause := e.__cause__) and isinstance(cause, ModelRetry):
            raise ModelRetry(f'SQL agent failed: {cause.message}') from e
        else:
            raise


class RouterFailure(BaseModel):
    """Use me when no appropriate agent is found or the used agent failed."""

    explanation: str


router_agent = Agent[object, list[Row] | RouterFailure](
    '{{ openai:medium }}',
    output_type=[hand_off_to_sql_agent, RouterFailure],
    instructions='You are a router to other agents. Never try to solve a problem yourself, just pass it on.',
)

result = router_agent.run_sync('Select the names and countries of all capitals')
print(result.output)
"""
[
    Row(name='Amsterdam', country='Netherlands'),
    Row(name='Mexico City', country='Mexico'),
]
"""

result = router_agent.run_sync('Select all pets')
print(repr(result.output))
"""
RouterFailure(explanation="The requested table 'pets' does not exist in the database. The only available table is 'capital_cities', which does not contain data about pets.")
"""

result = router_agent.run_sync('How do I fly from Amsterdam to Mexico City?')
print(repr(result.output))
"""
RouterFailure(explanation='I am not equipped to provide travel information, such as flights from Amsterdam to Mexico City.')
"""
```

#### Text output

If you provide an output function that takes a string, Pydantic AI will by default create an output tool like for any other output function. If instead you'd like the model to provide the string using plain text output, you can wrap the function in the [`TextOutput`][pydantic_ai.output.TextOutput] marker class.

If desired, this marker class can be used alongside one or more [`ToolOutput`](#tool-output) marker classes (or unmarked types or functions) in a list provided to `output_type`.

Like other output functions, text output functions can optionally take [`RunContext`][pydantic_ai.tools.RunContext] as the first argument, and can raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to ask the model to try again with modified arguments (or with a different output type).

The text is passed as a `str`. A function whose argument is a Pydantic model, dataclass or `TypedDict` instead, even one with a single `str` field, raises a [`UserError`][pydantic_ai.exceptions.UserError] when the agent is created. To turn the text into a model, take a `str` and build the model inside the function. An alias on the `str` argument must not be another argument's name: the text goes to that argument instead, and the run fails when the `str` argument has no default or is positional-only.

Some models cannot write text at all, and say so through [`supports_text_output=False`][pydantic_ai.profiles.ModelProfile.supports_text_output] on their profile — [decision models](models/decision.md) such as [TypeSafe's Jev](models/typesafe.md) are. On those, any `output_type` that leaves text output available raises a [`ModelFeatureUnsupportedError`][pydantic_ai.exceptions.ModelFeatureUnsupportedError], which is also a [`UserError`][pydantic_ai.exceptions.UserError], before a request is sent: the default `str`, a `str` among several output types, a `TextOutput` function, and [`PromptedOutput`](#prompted-output), which asks for its structured data as text. Give such a model a structured `output_type`, such as a `BaseModel` or a union of them, instead. Or add a [`ModelFallback`](capabilities/model-fallback.md) to a model that writes text, and the run moves on to it.

!!! note
    When streaming, [`stream_text()`][pydantic_ai.result.StreamedRunResult.stream_text] does **not** apply the `TextOutput` function. To stream the value it produces, use [`stream_output()`][pydantic_ai.result.StreamedRunResult.stream_output] instead. See [Streaming Text](#streaming-text) for details.

```python {title="text_output_function.py"}
from pydantic_ai import Agent, TextOutput


def split_into_words(text: str) -> list[str]:
    return text.split()


agent = Agent(
    '{{ openai:medium }}',
    output_type=TextOutput(split_into_words),
)
result = agent.run_sync('Who was Albert Einstein?')
print(result.output)
#> ['Albert', 'Einstein', 'was', 'a', 'German-born', 'theoretical', 'physicist.']
```

_(This example is complete, it can be run "as is")_

#### Handling partial output in output functions

When streaming with `run_stream()` or `run_stream_sync()`, output functions are called **multiple times** — once for each partial output received from the model, and once for the final complete output.

You should check the [`RunContext.partial_output`][pydantic_ai.tools.RunContext.partial_output] flag when your output function has **side effects** (e.g., sending notifications, logging, database updates) that should only execute on the final output.

When streaming, `partial_output` is `True` for each partial output and `False` for the final complete output.
For all [other run methods](agent.md#running-agents), `partial_output` is always `False` as the function is only called once with the complete output.

```python {title="output_function_with_side_effects.py"}
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext


class DatabaseRecord(BaseModel):
    name: str
    value: int | None = None  # Make optional to allow partial output


def save_to_database(ctx: RunContext, record: DatabaseRecord) -> DatabaseRecord:
    """Output function with side effect - only save final output to database."""
    if ctx.partial_output:
        # Skip side effects for partial outputs
        return record

    # Only execute side effect for the final output
    print(f'Saving to database: {record.name} = {record.value}')
    #> Saving to database: test = 42
    return record


agent = Agent('{{ openai:medium }}', output_type=save_to_database)


async def main():
    async with agent.run_stream('Create a record with name "test" and value 42') as result:
        async for output in result.stream_output(debounce_by=None):
            print(output)
            #> name='test' value=None
            #> name='test' value=42
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

### Output modes

Pydantic AI implements three different methods to get a model to output structured data:

1. [Tool Output](#tool-output), where tool calls are used to produce the output.
2. [Native Output](#native-output), where the model is required to produce text content compliant with a provided JSON schema.
3. [Prompted Output](#prompted-output), where a prompt is injected into the model instructions including the desired JSON schema, and we attempt to parse the model's plain-text response as appropriate.

#### Tool Output

In the default Tool Output mode, the output JSON schema of each output type (or function) is provided to the model as the parameters schema of a special output tool. This is the default as it's supported by virtually all models and has been shown to work very well.

If you'd like to change the name of the output tool, pass a custom description to aid the model, or turn on or off [strict mode](tools-advanced.md#strict-mode), you can wrap the type(s) in the [`ToolOutput`][pydantic_ai.output.ToolOutput] marker class and provide the appropriate arguments. Note that by default, the description is taken from the docstring specified on a Pydantic model or output function, so specifying it using the marker class is typically not necessary.

Field descriptions reach the model as in [tool schemas](tools.md#docstrings), including a Pydantic model's field docstrings when it sets `use_attribute_docstrings`. An `Enum` that mixes in [`UseEnumMemberDocstrings`][pydantic_ai.UseEnumMemberDocstrings] additionally describes each of its options by the docstring written under that member, wherever the enum appears — in an output model, in a tool parameter, or as a bare `Enum` `output_type`. Without the mix-in the docstrings are ignored; see [enum options](tools.md#enum-options).

When using output tools, each tool gets its own retry counter — the output side of the agent retry budget (set with [`AgentRetries`][pydantic_ai.agent.AgentRetries] via `Agent(retries={'output': N})`, or per-run via `agent.run(retries={'output': N})`) is the *default per-tool limit*. To override the limit for an individual output tool, pass [`max_retries`][pydantic_ai.output.ToolOutput.max_retries] on `ToolOutput`: `ToolOutput(Fruit, max_retries=2)`. See [How output retries are enforced](agent.md#how-output-retries-are-enforced) for the relationship to the text-output path's global budget.

To dynamically modify or filter the available output tools during an agent run, you can define an agent-wide `prepare_output_tools` function that will be called ahead of each step of a run. This function should be of type [`ToolsPrepareFunc`][pydantic_ai.tools.ToolsPrepareFunc], which takes the [`RunContext`][pydantic_ai.tools.RunContext] and a list of [`ToolDefinition`][pydantic_ai.tools.ToolDefinition], and returns the output tool definitions to expose for that step. Return `[]` to expose no output tools. This is analogous to the [`prepare_tools` function](tools-advanced.md#prepare-tools) for non-output tools.

```python {title="tool_output.py"}
from pydantic import BaseModel

from pydantic_ai import Agent, ToolOutput


class Fruit(BaseModel):
    name: str
    color: str


class Vehicle(BaseModel):
    name: str
    wheels: int


agent = Agent(
    '{{ openai:medium }}',
    output_type=[ # (1)!
        ToolOutput(Fruit, name='return_fruit'),
        ToolOutput(Vehicle, name='return_vehicle'),
    ],
)
result = agent.run_sync('What is a banana?')
print(repr(result.output))
#> Fruit(name='banana', color='yellow')
```

1. If we were passing just `Fruit` and `Vehicle` without custom tool names, we could have used a union: `output_type=Fruit | Vehicle`. However, as `ToolOutput` is an object rather than a type, we have to use a list.

_(This example is complete, it can be run "as is")_

##### Output tool parts in message history {#output-tool-parts-in-message-history}

An output tool's call, and the result answering it, are recorded in the [message history](message-history.md) like any other tool's. To tell them apart from function tool calls, for example to leave them out of a history you hand to another agent, don't match on the tool's name: both parts carry [`tool_kind`][pydantic_ai.messages.ToolPartKind] `'output'`, whatever the tool is called, and [`is_output_tool_part()`][pydantic_ai.output.is_output_tool_part] checks it for you.

```python {title="output_tool_parts.py"}
from pydantic import BaseModel

from pydantic_ai import Agent, ToolOutput
from pydantic_ai.output import is_output_tool_part


class Fruit(BaseModel):
    name: str
    color: str


agent = Agent('{{ openai:medium }}', output_type=ToolOutput(Fruit, name='return_fruit'))
result = agent.run_sync('What is a banana?')
output_parts = [part for message in result.all_messages() for part in message.parts if is_output_tool_part(part)]
print([part.part_kind for part in output_parts])
#> ['tool-call', 'tool-return']
```

_(This example is complete, it can be run "as is")_

Message histories stored by earlier versions of Pydantic AI don't mark output tool parts, so `is_output_tool_part()` recognizes an unmarked part by the default output tool name, [`DEFAULT_OUTPUT_TOOL_NAME`][pydantic_ai.output.DEFAULT_OUTPUT_TOOL_NAME] (`'final_result'`). An unmarked part of an output tool with a custom name, or a suffixed one like `final_result_Fruit`, looks like a function tool's, and a function tool you named `final_result` yourself looks like an output tool.

#### Native Output

Native Output mode uses a model's native "Structured Outputs" feature (aka "JSON Schema response format"), where the model is forced to only output text matching the provided JSON schema. Note that this is not supported by all models, and sometimes comes with restrictions. For example, [Gemini 3](https://ai.google.dev/gemini-api/docs/structured-output#structured_outputs_with_tools) supports Native Output alongside function and native tools, while earlier Gemini models cannot combine Native Output with function tools. [Groq](models/groq.md#structured-output) also cannot combine Native Output with function tools. On [Anthropic](models/anthropic.md#schema-complexity-limits), the schema is compiled into a grammar with complexity limits that a large schema can exceed, and on a request that thinks, a structured `output_type` uses Native Output even without the marker class, unless its schema is over those limits or Anthropic rejects it as too complex, in which case the run uses Tool Output instead, except inside a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] (see [Schema complexity limits](models/anthropic.md#schema-complexity-limits)). On [OpenAI](models/openai.md#structured-output-schemas), a schema over the strict-mode size limits is sent without strict mode.

To use this mode, you can wrap the output type(s) in the [`NativeOutput`][pydantic_ai.output.NativeOutput] marker class that also lets you specify a `name` and `description` if the name and docstring of the type or function are not sufficient.

```python {title="native_output.py" requires="tool_output.py"}
from pydantic_ai import Agent, NativeOutput

from tool_output import Fruit, Vehicle

agent = Agent(
    '{{ openai:medium }}',
    output_type=NativeOutput(
        [Fruit, Vehicle], # (1)!
        name='Fruit_or_vehicle',
        description='Return a fruit or vehicle.'
    ),
)
result = agent.run_sync('What is a Ford Explorer?')
print(repr(result.output))
#> Vehicle(name='Ford Explorer', wheels=4)
```

1. This could also have been a union: `output_type=Fruit | Vehicle`. However, as explained in the "Type checking considerations" section above, with mypy or older Pyright versions that would've required explicitly specifying the generic parameters on the `Agent` constructor and adding `# type: ignore` to this line in order to be type checked correctly.

_(This example is complete, it can be run "as is")_

#### Prompted Output

In this mode, the model is prompted to output text matching the provided JSON schema through its [instructions](agent.md#instructions) and it's up to the model to interpret those instructions correctly. This is usable with all models, but is often the least reliable approach as the model is not forced to match the schema.

While we would generally suggest starting with tool or native output, in some cases this mode may result in higher quality outputs, and for models without native tool calling or structured output support it is the only option for producing structured outputs.

If the model API supports the "JSON Mode" feature (aka "JSON Object response format") to force the model to output valid JSON, this is enabled, but it's still up to the model to abide by the schema. Pydantic AI will validate the returned structured data and tell the model to try again if validation fails, but if the model is not intelligent enough this may not be sufficient.

To use this mode, you can wrap the output type(s) in the [`PromptedOutput`][pydantic_ai.output.PromptedOutput] marker class that also lets you specify a `name` and `description` if the name and docstring of the type or function are not sufficient. Additionally, `template` lets you specify a custom instructions template to be used instead of the [default][pydantic_ai.profiles.ModelProfile.prompted_output_template], or `template=False` to disable the schema prompt entirely.

```python {title="prompted_output.py" requires="tool_output.py"}
from pydantic import BaseModel

from pydantic_ai import Agent, PromptedOutput

from tool_output import Vehicle


class Device(BaseModel):
    name: str
    kind: str


agent = Agent(
    '{{ openai:medium }}',
    output_type=PromptedOutput(
        [Vehicle, Device], # (1)!
        name='Vehicle or device',
        description='Return a vehicle or device.'
    ),
)
result = agent.run_sync('What is a MacBook?')
print(repr(result.output))
#> Device(name='MacBook', kind='laptop')

agent = Agent(
    '{{ openai:medium }}',
    output_type=PromptedOutput(
        [Vehicle, Device],
        template='Gimme some JSON: {schema}'
    ),
)
result = agent.run_sync('What is a Ford Explorer?')
print(repr(result.output))
#> Vehicle(name='Ford Explorer', wheels=4)
```

1. This could also have been a union: `output_type=Vehicle | Device`. However, as explained in the "Type checking considerations" section above, with mypy or older Pyright versions that would've required explicitly specifying the generic parameters on the `Agent` constructor and adding `# type: ignore` to this line in order to be type checked correctly.

_(This example is complete, it can be run "as is")_

#### Tool calls alongside a final result {#parallel-output-tool-calls}

A run ends when the model produces a final result. That result usually comes from an [output tool](#tool-output) call, but it can also come from [Native Output](#native-output), [Prompted Output](#prompted-output), plain text, or [image output](#image-output). When the model emits *other* tool calls in the same response, the agent's [`end_strategy`][pydantic_ai.agent.Agent.end_strategy] decides what happens to them. Most agents never need to think about this, since most responses don't mix a final result with other tool calls — but when one does, `end_strategy` controls how those calls run and which one becomes the final result.

!!! warning "Priority of output and deferred tools in streaming methods"
    The [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] and [`run_stream_sync()`][pydantic_ai.agent.AbstractAgent.run_stream_sync] methods will consider the first output that matches the [output type](output.md#structured-output) (which could be text, an [output tool](output.md#tool-output) call, or a [deferred](deferred-tools.md) tool call) to be the final output of the agent run, even when the model generates (additional) tool calls after this "final" output.

    This means that if the model streams text (with an output type like `str | Foo`, see [Streamed Results](#streamed-results)) or calls deferred tools before output tools when using these methods, that text or those deferred tool calls determine the agent run's final output, while the other [run methods](agent.md#running-agents) would have prioritized the tool output. Regardless of `end_strategy`, these methods commit the first matching output the instant it streams, so they behave like `'early'`: that result is locked in, and the [retry-after-tool-failure](#retrying-after-a-tool-failure) behavior below does not apply.

    A deferred tool call that is the first matching output is the exception when a capability can resolve deferred calls, such as a [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler (see [Resolving deferred calls with a handler](deferred-tools.md#resolving-deferred-calls-with-a-handler)). The call doesn't end the run when it streams: these methods hand it to the handlers first, like the other run methods, and end the run on [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] only if no handler resolves it.

| Strategy | Output tools | Function tools — output succeeded | Function tools — every output failed |
|---|---|---|---|
| `'graceful'` (default) | Run in emission order; first success is the final result, later output tools skipped | Run, in parallel where possible, in emission order | Run; the run continues |
| `'early'` | Run in emission order; the run ends at the first success | Skipped | Run; the run continues |
| `'exhaustive'` | All run, in parallel; first valid result by emission order wins | Run, in parallel | Run; the run continues |

`'graceful'` is the default and the right choice for most agents: function tools the model requested alongside an output tool still run, so their side effects happen and their results are available to the model if the run continues. Only the first successful output tool is used; later output tools are skipped so their side effects don't fire more than once.

Choose `'early'` to end the run the instant an output tool succeeds — function tools requested in the same response are then skipped entirely. This is the fastest option when you never need those function tools to run once you have a result.

Choose `'exhaustive'` to run every tool, including additional output tools whose results won't be used. This gives the model full visibility that each tool ran, at the cost of executing output-tool side effects that are ultimately discarded.

A call that is skipped this way gets a return with [`outcome='skipped'`][pydantic_ai.messages.BaseToolReturnPart.outcome], whose content says the tool wasn't executed. The model sees it as an ordinary result, and it isn't an error outcome, so you and [UI adapters](ui/overview.md) can tell skipped calls from executed ones by the field instead of matching the text.

When *every* output tool fails, function tools run and the run continues under all three strategies: there is no result to end on, so the output failures go back to the model as retries and the function tools the model also asked for are run, letting it react to both on the next round.

A [deferred tool](deferred-tools.md) call in a response that ends on a final result still gets a result in the message history, since providers reject a tool call without one. A call deferred by its tool's kind, like a tool with `requires_approval=True`, didn't run, so its result says it wasn't executed. A call its tool deferred while running, by raising [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] or [`CallDeferred`][pydantic_ai.exceptions.CallDeferred], may have started work elsewhere first, so its result only says the run ended before its result was collected.

!!! note "A list split across output tool calls"
    The first successful output tool call is the final result even when the model calls the same output tool several times in one response. With an output type that holds a list, some models split the list across such calls, one item per call, so the run ends with only the first call's items. To get the whole list back in one piece, use [Native Output](#native-output), or set [`parallel_tool_calls=False`][pydantic_ai.settings.ModelSettings.parallel_tool_calls] in the [model settings](agent.md#model-run-settings) on a model that supports it, so the model makes at most one tool call per response. That setting applies to function tools too, so a model that would have called several tools at once makes one request per call instead.

!!! note "Native, prompted, and image output alongside tool calls"
    When your `output_type` uses [Native Output](#native-output), [Prompted Output](#prompted-output), or [image output](#image-output), the final result comes from the text or image the model returns rather than an output tool call. Because the model is asked to produce that output directly, it usually returns it on its own — but some models occasionally return it *and* a [function tool](tools.md#function-tools) call in the same response. Under `'early'`, a *valid* output ends the run and the co-emitted function tools are skipped, just like a successful output tool; output that fails validation falls through to normal tool execution instead. Under `'graceful'` and `'exhaustive'`, the function tools run and (outside [streaming](#parallel-output-tool-calls)) the run continues, so their results can inform the model's eventual output.

    This applies only to *function* tools. If the response also contains an [output tool](#tool-output) call or a [deferred tool](deferred-tools.md) call, that call takes precedence: the output tool still produces the final result, and a deferred call is still surfaced as `DeferredToolRequests`.

    **Plain text output is treated differently.** With `output_type=str` or [`TextOutput`](#text-output) — including a `str` fallback in a larger output type — the model is *not* told that its text will be treated as the final result, so text it emits alongside a tool call is usually narration before it acts ("Let me look that up…"), not a finished answer. Ending the run on it would silently skip the tool, so plain text never preempts a co-emitted function tool: the tool runs under `'early'` exactly as it would under `'graceful'`. (The [streaming methods](#parallel-output-tool-calls) still commit the first text as it streams, as noted above.)

##### Retrying after a tool failure

Under the `'graceful'` and `'exhaustive'` [end strategies](#parallel-output-tool-calls), function tools requested alongside an output tool still run. If one of them raises [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] (or its arguments fail validation) in the same response as a successful output tool, the output result is **not** used as the final result. Instead, the retry is sent back to the model so it can correct the problem, since the output may have been based on the failed tool call. This does not apply under `'early'`, where function tools don't run once an output succeeds, nor when [streaming](#parallel-output-tool-calls), where the first matching output is committed immediately.

##### Output while work or messages are pending {#output-while-work-is-pending}

An output tool call doesn't end the run while the run is still waiting for something:

- [`'drain'` work](capabilities/custom.md#in-flight-work) is running, such as a background tool or a delegated sub-agent task;
- or content [enqueued](message-history.md#injecting-messages-mid-run) for the model hasn't reached it yet.

The output was produced without that work's result or that content, so, like an output beside a retried tool above, it isn't used.

- This applies under every end strategy. Under `'graceful'` and `'exhaustive'`, work that a function tool in the same response starts counts. Under `'early'` those tools run only if the output is refused or fails, so an output that's refused for work or content from earlier steps lets them run, and what they start or queue counts toward the next one.
- The model gets a retry for the call, with [`cause='unavailable_tool'`][pydantic_ai.messages.ToolRetryCause], saying what's pending. It doesn't use up the output tool's retries. Calls in the same response that need approval or are deferred stay pending, as they would without the output.
- When the work or content was already pending as the output tool's turn came, the call is refused before your output function or [output validators](#output-validator-functions) run. When a function tool in the same response started the work after the output tool ran, as can happen under `'exhaustive'`, the output function has already run and its result is discarded, so give output functions with side effects a way to run twice safely.
- An output a function tool [submits](#submit-output) while work or content is pending is refused too, before it's processed: `submit_output()` returns as usual, and the tool's return stays in the history with its content replaced by the refusal.
- Queued content goes into the next model request, whatever its priority.
- With only work pending, the refusal goes back at once, so the model can do something else meanwhile. If it gives an output again while work it was refused for is still running, the next request waits until work queues a result or finishes, and goes out with what was queued, so the model doesn't spend more turns on the same refusal.

A plain text output already works this way: a model that ends its turn with text while `'drain'` work runs gets another turn once the work's result is queued. [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] checks before it commits a streamed output tool call, so it refuses one for work or content pending when the call streams in. Work a function tool in the same response starts later doesn't stop the commit: that output ends the run. It doesn't commit a streamed text output while content is queued either: the model gets another turn with that content, as in `run()`, and its answer is the output you stream. Content queued once `run_stream()` has committed an output, such as what `'drain'` work queues while the run waits for it, isn't delivered, and isn't in the result's messages. `run_stream()` doesn't give you that content yet ([#19683](https://github.com/pydantic/pydantic-ai/issues/19683)).

To let an output win over a piece of work, start that work with `on_end='cancel'` (cancelled when the run ends), or register it with `on_end='detach'` (left running).

##### Controlling output tool parallelism

Like function tools, [output tools](#tool-output) run concurrently. Under the `'exhaustive'` [end strategy](#parallel-output-tool-calls), where multiple output tools can run in parallel, you can make an output tool a barrier with [`ToolOutput(sequential=True)`][pydantic_ai.output.ToolOutput] — useful when you want all of a response's function tools to finish before the output tool runs. This is the output-tool counterpart of the `sequential=True` flag for function tools; see [Parallel tool calls & concurrency](tools-advanced.md#parallel-tool-calls-concurrency) for how the barrier behaves and how to run an entire run's tools serially.

### Submitting output from a tool {#submit-output}

Sometimes a tool already has everything the final output needs, such as records with long opaque IDs it just fetched. Rather than return them to the model and have it copy them into its output, which costs a model request and risks mistyped IDs, the tool can submit the output itself with [`RunContext.submit_output()`][pydantic_ai.tools.RunContext.submit_output]:

```python {title="submit_output.py"}
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext


class Invoice(BaseModel):
    order_id: str
    customer_id: str
    total_cents: int


agent = Agent('{{ openai:medium }}', output_type=Invoice)


@agent.tool
async def build_invoice(ctx: RunContext, order_id: str) -> str:
    """Build the invoice for an order and submit it as the final output."""
    order = {'id': order_id, 'customer': 'cus_Q8fZ3kLmW2', 'lines': [1250, 4999]}  # (1)!
    await ctx.submit_output(
        'final_result',
        {'order_id': order['id'], 'customer_id': order['customer'], 'total_cents': sum(order['lines'])},
    )
    return 'Invoice submitted.'


result = agent.run_sync('Draft the invoice for order ord_8Kq2Zp.')
print(result.output)
#> order_id='ord_8Kq2Zp' customer_id='cus_Q8fZ3kLmW2' total_cents=6249
print(len(result.all_messages()))  # (2)!
#> 3
```

1. In a real application, this would come from your database or an API.
2. The user prompt, the model's `build_invoice` call, and the tool's return. There's no further model request.

The names and arguments a tool can submit are in [`RunContext.output_tools`][pydantic_ai.tools.RunContext.output_tools], one [`ToolDefinition`][pydantic_ai.tools.ToolDefinition] per output type, keyed by name like [`RunContext.tools`][pydantic_ai.tools.RunContext.tools]. They're the same whatever the [output mode](#output-modes): with [Tool Output](#tool-output) they're the agent's output tools, as the current step's [`prepare_output_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_output_tools] hooks left them (before the run's first step, as they're declared, though a submission is still checked against what those hooks leave), and with [Native Output](#native-output) or [Prompted Output](#prompted-output) they're the output tools Tool Output would have used. With a union output type, the name picks the member, so a tool never has to say which type a value is meant to be. Plain text output has one that takes the text as `response`. [Image output](#image-output) and [`DeferredToolRequests`](deferred-tools.md) can't be submitted.

A submission is processed like output the model produces in the run's output mode: it goes through the same validation, [output functions](#output-functions), [output validators](#output-validator-functions), and [output validation](hooks.md#output-validation-hooks) and [processing](hooks.md#output-processing-hooks) hooks. So a run that ends on a submission still ends on output that matches `output_type`. Once it's accepted, the tool returns as usual, its result goes into message history, and its call counts as an output tool call at its position in the model's response: the run ends after the response's tool calls, as decided by the [`end_strategy`](#parallel-output-tool-calls). If the tool raises an error or asks for a retry after submitting, the submission is dropped.

A rejected submission uses up one of the agent's output retries, like rejected output from the model. `submit_output()` then raises [`ToolRetryError`][pydantic_ai.exceptions.ToolRetryError] carrying the validation errors. Let it propagate, and the model gets them as the result of the tool call, without the call counting against the tool's own retries. The errors say which fields failed and why, but not the values the tool submitted, which could hold data the tool didn't otherwise give the model. If your tool catches exceptions broadly, re-raise it: a tool that swallows it returns as if it succeeded, and the model never sees the errors.

A capability's [tool execution hooks](hooks.md) for a tool call (`before_tool_execute`, `after_tool_execute` and `wrap_tool_execute`) can submit output on its behalf: their `ctx` belongs to that tool call, so the submission works exactly as if the tool made it. If a hook then skips the call's execution with [`SkipToolExecution`][pydantic_ai.exceptions.SkipToolExecution], as a guardrail blocking it does, the submission is discarded: only a call that ran can end the run with its output.

Other [capability hooks](capabilities/custom.md) can submit output too, such as a `before_model_request` hook that decides the run has what it needs, or an `after_model_request` hook that builds the output from the response. Such a submission isn't tied to a tool call, so the run ends with it at the next point it would otherwise continue:

- Before the next model request is sent, from `before_model_request`, `prepare_model_request`, or any hook that runs before them, such as `before_run`, `wrap_run` before it calls its handler, or a node hook after the step's tool calls. That request isn't sent, but it stays in message history, so the tool returns it carries still answer their calls. A submission made before the step starts, such as from `before_run` or a node hook, ends the run before any of the step's request hooks run, including a `wrap_model_request` guard.
- From `after_model_request`, as an output tool call at the start of the model's response, so the [`end_strategy`](#parallel-output-tool-calls) decides what happens to the response's tool calls and every one of them is answered.

If a later hook then retries the step with [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], or asks for another attempt with [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest], the submission is discarded along with the request or response it may have been built from.

There's no tool call to answer, so a rejected submission doesn't use up an output retry. Instead, `submit_output()` raises [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] carrying the validation errors: catch it to submit again, or let it propagate to have the hook's usual `ModelRetry` behavior apply, such as a model retry from a model request hook. Only one submission from outside a tool call can be accepted per run, and not once the run has its final result. Output functions, output validators and output hooks can't submit output, as they run while output is being processed.

!!! note "Durable execution"
    A tool can only submit output from the code that runs the agent, because a durable engine replays a durable unit's recorded result without running it again, and the replay wouldn't submit the output. `submit_output()` raises a [`UserError`][pydantic_ai.exceptions.UserError] when the tool runs in a [Temporal](harness/temporal.md) activity, a [DBOS](harness/dbos.md) step or a [Prefect](harness/prefect.md) task, including a step or task the tool's own code runs. Function tools run in their own activity with Temporal and their own task with Prefect, so opt a tool that submits output out of that with [`metadata={'temporal': False}`](harness/temporal.md#per-tool-activity-config) or [`metadata={'prefect': False}`](harness/prefect.md#tool-wrapping), which requires an `async` tool. DBOS runs function tools in the workflow, so they can submit output as they are. Alternatively, return the data for the model to copy into its output.

### Custom JSON schema {#structured-dict}

If it's not feasible to define your desired structured output object using a Pydantic `BaseModel`, dataclass, or `TypedDict`, for example when you get a JSON schema from an external source or generate it dynamically, you can use the [`StructuredDict()`][pydantic_ai.output.StructuredDict] helper function to generate a `dict[str, Any]` subclass with a JSON schema attached that Pydantic AI will pass to the model.

By default, Pydantic AI doesn't validate the received JSON object, so it's up to the model to correctly interpret the schema and any constraints expressed in it, like required fields or integer value ranges, and the output type is a `dict[str, Any]` your code should read defensively.

Pass `validate=True` to validate the output against the schema and send any mismatch back to the model to fix, like other [output validation errors](#output-validator-functions). It needs the [`jsonschema`](https://python-jsonschema.readthedocs.io/) package, installed with the `jsonschema` extra (`pip install "pydantic-ai[jsonschema]"`, or `"pydantic-ai-slim[jsonschema]"`):

```python
from pydantic_ai import Agent, StructuredDict

Verdict = StructuredDict(
    {
        'type': 'object',
        'properties': {'verdict': {'enum': ['pass', 'fail']}},
        'required': ['verdict'],
        'additionalProperties': False,
    },
    validate=True,
)
agent = Agent('{{ openai:medium }}', output_type=Verdict)
result = agent.run_sync('Did the build pass?')
print(result.output)
#> {'verdict': 'pass'}
```

Values aren't converted: the output holds exactly the JSON the model sent, so `"42"` where the schema asks for an integer is an error rather than `42`. A few things to know about how the schema is applied:

- It follows the schema's `$schema` dialect (Draft 2020-12 when it doesn't declare one), and a schema that isn't valid for that dialect raises a `UserError` when the `StructuredDict` is created.
- String `format`s aren't checked.
- [Streamed](#streaming-structured-output) partial outputs aren't checked, since a partial object rarely meets the schema yet; the final output is.
- References inside the schema are resolved, but a remote `$ref` is never fetched.
- `pattern` and `patternProperties` are checked with a linear-time regex engine, so crafted output can't stall a run. Up to v2.78.0, validating against a schema with a top-level `$schema` and a `$ref` to its own root (`'$ref': '#'`) checked the patterns it reached through that reference with Python's backtracking `re` instead. A pattern that uses lookarounds or backreferences, which that engine doesn't support, raises a `UserError` when the `StructuredDict` is created, as do `unevaluatedProperties` combined with `patternProperties`, and a `$schema` in a subschema.

Along with the JSON schema, you can optionally pass `name` and `description` arguments to provide additional context to the model:

```python
from pydantic_ai import Agent, StructuredDict

HumanDict = StructuredDict(
    {
        'type': 'object',
        'properties': {
            'name': {'type': 'string'},
            'age': {'type': 'integer'}
        },
        'required': ['name', 'age']
    },
    name='Human',
    description='A human with a name and age',
)

agent = Agent('{{ openai:medium }}', output_type=HumanDict)
result = agent.run_sync('Create a person')
#> {'name': 'John Doe', 'age': 30}
```

### Choices known only at run time {#choices}

Sometimes the model has to pick one of a set that doesn't exist until the run is under way: the actions available on the screen in front of an agent, the records a search returned. A `Literal` or an `Enum` (with [`UseEnumMemberDocstrings`][pydantic_ai.UseEnumMemberDocstrings] to describe its members) covers a set you know when you write the code, and gives you exhaustiveness checking that a run-time set cannot. For everything else there is [`Choices()`][pydantic_ai.output.Choices], which takes a mapping from each option to what it means:

```python {title="choices.py"}
from pydantic_ai import Agent, Choices

Intent = Choices(
    {
        'refund': 'The customer wants their money back.',
        'replace': 'The customer wants a working unit instead.',
        'escalate': 'Nobody on this tier can resolve it.',
    },
    name='customer_intent',
    description='What the customer is asking for.',
)

agent = Agent('{{ openai:medium }}', output_type=Intent)
result = agent.run_sync('The blender arrived smashed. Just send me another one.')
print(result.output)
#> replace
```

The descriptions are what make this worth a helper: each option carries its meaning into the schema the model receives, and the output is one of the keys, validated, and typed `str`. Passing a sequence of keys instead of a mapping describes nothing and asks the same question with a plain `enum`. The keys can also be whole numbers, all of them rather than some, and then the output is the number, typed `int`.

For ordered levels on one scale, such as how urgent a ticket is, use [`Rubric()`][pydantic_ai.output.Rubric] instead: `Rubric(['It can wait.', 'Handle it today.', 'Money is at risk.'])`, or a mapping from whole numbers to descriptions when the scale does not start at 0. It is typed `int` and works the same way as a field or parameter, and a [decision model](models/decision.md#what-each-field-type-does) scores it along the levels where it picks one of a `Choices` set.

Like [`StructuredDict()`](#structured-dict), `Choices()` returns a type, so the same value works as an `output_type`, as a field of a Pydantic model, and as a [tool](tools.md) parameter. A type checker won't accept a type built at runtime in an annotation, though, so as a field or a parameter, put either one in `Annotated` on the type of the value it gives back: `Annotated[str, Intent]` for choices that don't [stand for something else](#choices-that-stand-for-something-else) (with `int` in place of `str` when the keys are whole numbers), and `Annotated[dict[str, Any], Person]` for a `StructuredDict()`. Pydantic reads the schema and validation from the metadata, and the type checker sees a plain `str` or `dict`:

```python {title="choices_annotated.py"}
from typing import Annotated

from pydantic import BaseModel

from pydantic_ai import Agent, Choices

Intent = Choices(
    {
        'refund': 'The customer wants their money back.',
        'replace': 'The customer wants a working unit instead.',
        'escalate': 'Nobody on this tier can resolve it.',
    }
)


class Triage(BaseModel):
    intent: Annotated[str, Intent]
    summary: str


agent = Agent('{{ openai:medium }}', output_type=Triage)


@agent.tool_plain
def open_ticket(intent: Annotated[str, Intent], summary: str) -> str:
    """Open a ticket with the team that handles this intent."""
    return f'Opened a {intent} ticket.'


result = agent.run_sync('The kettle leaks everywhere. I just want my money back.')
print(result.output)
#> intent='refund' summary='Leaking kettle, customer wants a refund.'
```

#### Choices that stand for something else

An option can stand for a value instead of its own key, by giving [`Choice`][pydantic_ai.output.Choice] the value alongside the description. The model still picks a key, and the output is what that key stands for:

```python {title="choices_value.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, Choice, Choices


@dataclass
class Doc:
    id: str
    title: str


docs = [
    Doc(id='rfc-6265', title='HTTP State Management Mechanism'),
    Doc(id='rfc-9110', title='HTTP Semantics'),
]

agent = Agent('{{ openai:medium }}')
result = agent.run_sync(
    'Which one covers cookies?',
    output_type=Choices({doc.id: Choice(doc.title, value=doc) for doc in docs}),
)
print(result.output)
#> Doc(id='rfc-6265', title='HTTP State Management Mechanism')
```

#### Choices that do something

When the value is a callable, picking it *calls* it, the way an [output function](#output-functions) is called, so the run's output is what the action returned and there is no dispatch table between the model's answer and the thing it meant:

```python {title="choices_action.py"}
from functools import partial

from pydantic_ai import Agent, Choice, Choices


class Screen:
    def click(self, target: str) -> str:
        return f'clicked {target}'

    async def observe(self) -> str:
        return 'the login page'


screen = Screen()
targets = {'login': 'The Login button, top right.', 'forgot': 'The "forgot password" link.'}

actions = {
    target: Choice(description, value=partial(screen.click, target))
    for target, description in targets.items()
}
actions['reobserve'] = Choice('Look again before deciding.', value=screen.observe)

agent = Agent('{{ openai:medium }}')
result = agent.run_sync(
    'Sign in as the admin.',
    output_type=Choices(actions, description='Which action to take on the screen.'),
)
print(result.output)
#> clicked login
```

The action takes no arguments, so bind what it needs with `functools.partial` or a closure, and it may be `async`. Like an output function it can raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to send the model back for another pick.

!!! note
    A callable value only means something as an `output_type`, as that is the only place Pydantic AI can call it. Using such a set as a model field or a tool parameter raises a [`UserError`][pydantic_ai.exceptions.UserError] rather than handing back the function itself.

    When [streaming](#streamed-results), the action runs once, for the final output; the partial outputs before it are the key the model picked.

!!! note
    In a module with `from __future__ import annotations`, a `Choices` type can only be used in an annotation if it's reachable by name where the annotation is evaluated, so a module-level assignment works and one built inside a function does not. This applies to [`StructuredDict()`](#structured-dict) too, and not to the `output_type=` argument, which takes a value rather than an annotation.

### Validation context {#validation-context}

Some validation relies on an extra Pydantic [context](https://docs.pydantic.dev/latest/concepts/validators/#validation-context) object. You can pass such an object to an `Agent` at definition-time via its [`validation_context`][pydantic_ai.agent.Agent.__init__] parameter. It will be used in the validation of both structured outputs and [tool arguments](tools-advanced.md#tool-retries).

This validation context can be either:

- the context object itself (`Any`), used as-is to validate outputs, or
- a function that takes the [`RunContext`][pydantic_ai.tools.RunContext] and returns a context object (`Any`). This function will be called automatically before each validation, allowing you to build a dynamic validation context.

!!! warning "Don't confuse this _validation_ context with the _LLM_ context"
    This Pydantic validation context object is only used internally by Pydantic AI for tool arg and output validation. In particular, it is **not** included in the prompts or messages sent to the language model.

```python {title="validation_context.py"}
from dataclasses import dataclass

from pydantic import BaseModel, ValidationInfo, field_validator

from pydantic_ai import Agent


class Value(BaseModel):
    x: int

    @field_validator('x')
    def increment_value(cls, value: int, info: ValidationInfo):
        return value + (info.context or 0)


agent = Agent(
    '{{ google:medium }}',
    output_type=Value,
    validation_context=10,
)
result = agent.run_sync('Give me a value of 5.')
print(repr(result.output))  # 5 from the model + 10 from the validation context
#> Value(x=15)


@dataclass
class Deps:
    increment: int


agent = Agent(
    '{{ google:medium }}',
    output_type=Value,
    deps_type=Deps,
    validation_context=lambda ctx: ctx.deps.increment,
)
result = agent.run_sync('Give me a value of 5.', deps=Deps(increment=10))
print(repr(result.output))  # 5 from the model + 10 from the validation context
#> Value(x=15)
```

_(This example is complete, it can be run "as is")_

### Output validators {#output-validator-functions}

Some validation is inconvenient or impossible to do in Pydantic validators, in particular when the validation requires IO and is asynchronous. Pydantic AI provides a way to add validation functions via the [`agent.output_validator`][pydantic_ai.agent.Agent.output_validator] decorator.

Each [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] raised here consumes one unit of the run's output retry budget. The budget defaults to `1` and can be set on the agent with [`AgentRetries`][pydantic_ai.agent.AgentRetries] via `Agent(retries={'output': N})`, on a single run via `agent.run(retries={'output': N})`, or per output tool via [`ToolOutput(max_retries=N)`](#tool-output). Inside the validator, [`ctx.max_retries`][pydantic_ai.tools.RunContext.max_retries] reflects the limit that will actually stop you (the global budget on the text path, or the per-tool limit on the tool path) and [`ctx.retry`][pydantic_ai.tools.RunContext.retry] is the global retry counter, so it stays consistent across output-tool switches within a single run. See [How output retries are enforced](agent.md#how-output-retries-are-enforced) for the full enforcement model.

Output validators do not support [`ToolFailed`][pydantic_ai.exceptions.ToolFailed]. Raise `ModelRetry` to ask the model for another output. Here, `ToolFailed` is treated like any ordinary exception: an [`on_output_process_error` hook](hooks.md#error-hooks) can recover from it, otherwise it aborts the run.

If you want to implement separate validation logic for different output types, it's recommended to use [output functions](#output-functions) instead, to save you from having to do `isinstance` checks inside the output validator.
If you want the model to output plain text, do your own processing or validation, and then have the agent's final output be the result of your function, it's recommended to use an [output function](#output-functions) with the [`TextOutput` marker class](#text-output).

Here's a simplified variant of the [SQL Generation example](examples/sql-gen.md):

```python {title="sql_gen.py"}
from fake_database import DatabaseConn, QueryError
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext, ModelRetry


class Success(BaseModel):
    sql_query: str


class InvalidRequest(BaseModel):
    error_message: str


Output = Success | InvalidRequest
agent = Agent[DatabaseConn, Output](
    '{{ google:medium }}',
    output_type=Output,
    deps_type=DatabaseConn,
    instructions='Generate PostgreSQL flavored SQL queries based on user input.',
)


@agent.output_validator
async def validate_sql(ctx: RunContext[DatabaseConn], output: Output) -> Output:
    if isinstance(output, InvalidRequest):
        return output
    try:
        await ctx.deps.execute(f'EXPLAIN {output.sql_query}')
    except QueryError as e:
        raise ModelRetry(f'Invalid query: {e}') from e
    else:
        return output


result = agent.run_sync(
    'get me users who were last active yesterday.', deps=DatabaseConn()
)
print(result.output)
#> sql_query='SELECT * FROM users WHERE last_active::date = today() - interval 1 day'
```

_(This example is complete, it can be run "as is")_

#### Handling partial output in output validators

When streaming with `run_stream()` or `run_stream_sync()`, output validators are called **multiple times** — once for each partial output received from the model, and once for the final complete output.

You should check the [`RunContext.partial_output`][pydantic_ai.tools.RunContext.partial_output] flag when you want to **validate only the complete result**, not intermediate partial values.

When streaming, `partial_output` is `True` for each partial output and `False` for the final complete output.
For all [other run methods](agent.md#running-agents), `partial_output` is always `False` as the validator is only called once with the complete output.

```python {title="partial_validation_streaming.py" line_length="120"}
from pydantic_ai import Agent, ModelRetry, RunContext

agent = Agent('{{ openai:medium }}')


@agent.output_validator
def validate_output(ctx: RunContext, output: str) -> str:
    if ctx.partial_output:
        return output

    if len(output) < 50:
        raise ModelRetry('Output is too short.')
    return output


async def main():
    async with agent.run_stream('Write a long story about a cat') as result:
        async for message in result.stream_text():
            print(message)
            #> Once upon a
            #> Once upon a time, there was
            #> Once upon a time, there was a curious cat
            #> Once upon a time, there was a curious cat named Whiskers who
            #> Once upon a time, there was a curious cat named Whiskers who loved to explore
            #> Once upon a time, there was a curious cat named Whiskers who loved to explore the world around
            #> Once upon a time, there was a curious cat named Whiskers who loved to explore the world around him...
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

#### Checking quoted evidence against the source {#grounding-validators}

When an agent extracts facts from text you hold, such as a document, a web page, or a tool result, have each fact carry a verbatim quote of the text it rests on, and check in an output validator that every quote appears in the source. A quote that doesn't appear was paraphrased, misremembered, or made up. Raising [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] sends the model back to quote the source exactly or leave the fact out. The check is a substring test, so a grounded output costs no extra request.

Collapse whitespace on both sides before comparing, so that a quote can span a line break in the source:

```python {title="grounding_validator.py"}
from pydantic import BaseModel, Field

from pydantic_ai import Agent, ModelRetry, RunContext


class Fact(BaseModel):
    statement: str
    quote: str = Field(description='The source text that supports the statement, copied verbatim.')


class Extraction(BaseModel):
    facts: list[Fact]


def normalize(text: str) -> str:
    return ' '.join(text.split())


agent = Agent(
    '{{ openai:medium }}',
    output_type=Extraction,
    deps_type=str,
    instructions='Extract the payment terms from the contract. Quote the supporting text for each fact verbatim.',
)


@agent.output_validator
def check_quotes(ctx: RunContext[str], output: Extraction) -> Extraction:
    if ctx.partial_output:  # when streaming, check only the complete output
        return output
    source = normalize(ctx.deps)
    unsupported = [fact.quote for fact in output.facts if normalize(fact.quote) not in source]
    if unsupported:
        raise ModelRetry(
            f'These quotes do not appear in the contract: {unsupported}. '
            'Copy the supporting text exactly, or leave the fact out.'
        )
    return output


contract = """\
Invoices are payable within 30 days of receipt. Late payments accrue
interest at 1.5% per month."""

result = agent.run_sync(f'<contract>\n{contract}\n</contract>', deps=contract)
for fact in result.output.facts:
    print(fact.quote)
    #> Invoices are payable within 30 days of receipt.
    #> Late payments accrue interest at 1.5% per month.
print(result.usage.requests)  # here the first output paraphrased the second quote, and the validator asked for a retry
#> 2
```

_(This example is complete, it can be run "as is")_

Normalizing more, such as case or curly quotes, accepts more text the source doesn't contain verbatim, so add only the normalization your sources need. A quote that appears in the source proves the text exists, not that it supports the statement: to check that, use a second model as a judge, or measure it with [Pydantic Evals](evals.md).

#### Don't gate actions on model-reported confidence {#model-reported-confidence}

It's tempting to add a `confidence` field to an output type, or a `risk` argument to a tool, and act on the number: run the side effect above 0.8, ask a person below it. A score the model reports about its own output is not calibrated across models, prompts, or days, so a threshold on it doesn't mean what it says, and an output that is confidently wrong passes it.

Gate on what your code can check instead:

- **Verifiable outputs and arguments**: a quote that appears in the source, as [above](#grounding-validators), an id that exists in your database, an amount under a policy limit. Check outputs in an output validator and tool arguments in an [`args_validator`](tools-advanced.md#args-validator) or the tool itself.
- **Policy on the action**: which tool is called, with which arguments, in which context. Mark a tool `requires_approval=True` or raise [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] when the arguments cross your policy, as in the [tool approval example](deferred-tools.md#human-in-the-loop-tool-approval).

If you keep a score, for instance to order work in a review queue, measure what it means before acting on it: build a dataset of cases with known answers using [Pydantic Evals](evals.md), check how often outputs at each score are right for the model and prompt you run, and measure again when either changes. The same goes for the confidence a [decision model](models/decision.md) reports in `provider_details`: [tune any threshold on your own labelled data](models/decision.md#tuning-a-threshold-on-your-own-data).

The Pydantic AI Harness [`ApprovalReviewer`](harness/approval-reviewer.md#risk-tiers) follows the same rule: it asks the reviewing model one question about a tool call, answered `yes`, `no`, or `unsure`, instead of grading risk on a scale against a threshold.

#### Checking complete coverage of a large input {#coverage-validators}

When an agent is asked to process every item of a large input (rows of a statement, files in a diff, records in an export), it can skip items and still return a confident answer. On small inputs (around 20 chunks), frontier models often cover every item without a check; on hundreds of items, omissions are common.

Have your code list the expected IDs, ask the agent for one typed disposition per item, and use an [output validator](#output-validator-functions) to verify that every ID appears exactly once and that numeric totals reconcile. If anything is missing, duplicated, or off, raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] naming the exact gap:

```python {title="coverage_validator.py"}
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from pydantic_ai import Agent, ModelRetry, RunContext


@dataclass
class ExpectedInput:
    ids: list[str]
    total_amount: Decimal


class ItemDisposition(BaseModel):
    id: str
    outcome: Literal['approved', 'flagged', 'skipped']
    amount: Decimal


class BatchReview(BaseModel):
    items: list[ItemDisposition]


agent = Agent(
    'openai:gpt-5.2',
    deps_type=ExpectedInput,
    output_type=BatchReview,
    instructions='Return one disposition for every item id provided.',
)


@agent.output_validator
def check_coverage(ctx: RunContext[ExpectedInput], output: BatchReview) -> BatchReview:
    expected = set(ctx.deps.ids)
    counts = Counter(item.id for item in output.items)

    missing = sorted(expected - counts.keys())
    extra = sorted(counts.keys() - expected)
    duplicates = sorted(item_id for item_id, count in counts.items() if count > 1)
    if missing or extra or duplicates:
        problems = []
        if missing:
            problems.append(f'missing ids: {missing}')
        if extra:
            problems.append(f'unexpected ids: {extra}')
        if duplicates:
            problems.append(f'duplicate ids: {duplicates}')
        raise ModelRetry('Coverage check failed: ' + '; '.join(problems))

    total = sum((item.amount for item in output.items), Decimal('0'))
    if total != ctx.deps.total_amount:
        raise ModelRetry(
            f'Total mismatch: got {total}, expected {ctx.deps.total_amount}. '
            'Check the amount for each item.'
        )

    return output
```

This checks completeness and arithmetic in code instead of trusting the model to report what it covered.

## Image output

Some models can generate images as part of their response, for example those that support the [Image Generation native tool](native-tools.md#image-generation-tool) and OpenAI models using the [Code Execution native tool](native-tools.md#code-execution-tool) when told to generate a chart.

To use the generated image as the output of the agent run, you can set `output_type` to [`BinaryImage`][pydantic_ai.messages.BinaryImage]. If no image-generating native tool is explicitly specified, the [`ImageGenerationTool`][pydantic_ai.native_tools.ImageGenerationTool] will be enabled automatically.

```py {title="image_output.py"}
from pydantic_ai import Agent, BinaryImage

agent = Agent('openai-responses:{{ openai:medium.name }}', output_type=BinaryImage)

result = agent.run_sync('Generate an image of an axolotl.')
assert isinstance(result.output, BinaryImage)
```

_(This example is complete, it can be run "as is")_

If an agent does not need to always generate an image, you can use a union of `BinaryImage` and `str`. If the model generates both, the image will take precedence as output and the text will be available on [`ModelResponse.text`][pydantic_ai.messages.ModelResponse.text]:

```py {title="image_output_union.py"}
from pydantic_ai import Agent, BinaryImage

agent = Agent('openai-responses:{{ openai:medium.name }}', output_type=BinaryImage | str)

result = agent.run_sync('Tell me a two-sentence story about an axolotl, no image please.')
print(result.output)
"""
Once upon a time, in a hidden underwater cave, lived a curious axolotl named Pip who loved to explore. One day, while venturing further than usual, Pip discovered a shimmering, ancient coin that granted wishes!
"""

result = agent.run_sync('Tell me a two-sentence story about an axolotl with an illustration.')
assert isinstance(result.output, BinaryImage)
print(result.response.text)
"""
Once upon a time, in a hidden underwater cave, lived a curious axolotl named Pip who loved to explore. One day, while venturing further than usual, Pip discovered a shimmering, ancient coin that granted wishes!
"""
```

## Optional output (allowing `None`) {#optional-output}

Some agents perform their work entirely through tool calls and don't need to produce a final output — for example, an agent that updates a record via a tool and then stops. But with `str` in the `output_type` — including the default — the model is required to end its final turn with text. If it considers its work finished and has nothing left to say, it will return an empty response, or one containing only [thinking](capabilities/thinking.md) content (as [Anthropic](models/anthropic.md) models notably do), and Pydantic AI will ask it to produce text anyway.

Include `None` in the `output_type` when finishing without a final message is a valid outcome for your agent, and you'd rather receive `None` than have the model say something for the sake of saying it:

```python {title="optional_output.py"}
from pydantic_ai import Agent

agent = Agent('{{ anthropic:large }}', output_type=str | None)


@agent.tool_plain
def mark_task_done(task_id: int) -> str:
    """Mark the task as done."""
    return f'Task {task_id} marked done.'


result = agent.run_sync('Mark task 1 as done, then stop without saying anything.')
print(result.output)
#> None
```

When the model returns an empty response and `None` is an allowed output type, the agent will return `None` instead of retrying. [Output validator functions](#output-validator-functions) still run with `None` as the argument, so you can raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to reject it if needed.

`output_type=str | None` is the canonical case: it's handled as regular text output, and the **only** way the model signals `None` is by returning a response with no text output — an empty response, one whose text parts are all empty strings (as some OpenAI-compatible gateways produce), or one containing only [thinking](capabilities/thinking.md) content, which some reasoning models emit after completing their work through a tool call. There's no output tool or structured schema involved. This mirrors how plain `str` is already treated specially as free-form text output rather than a structured tool call.

`None` is also supported in the other output modes, with an extra structured commit path in addition to (or in place of) the empty-response fallback:

- **Bare unions including `None` that use tool mode** — e.g. `output_type=int | None`, `output_type=[int, float, None]`, or `output_type=[ToolOutput(Foo), None]`: a dedicated `final_result_None` output tool is exposed alongside the other output tools, so the model can commit to `None` through a tool call. An empty, blank-text, or thinking-only model response is still also treated as `None`, as with `str | None`.
- **Explicit output mode markers** — e.g. `output_type=ToolOutput(int | None)`, `output_type=NativeOutput([int, None])`, or `output_type=PromptedOutput([int, None])`: `None` is included as a branch of the structured schema the wrapper generates. The model commits by calling the tool with `null` (for `ToolOutput`) or by selecting the `None` branch of the discriminated schema (for `NativeOutput`/`PromptedOutput`). An empty response is **not** accepted — once you've opted into an explicit structured output mode, the model is expected to commit through the schema.

!!! note
    `output_type=None` on its own is not valid — at least one other output type must be provided alongside `None`.

!!! note
    When using [`agent.run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] with an optional output type, an empty model response has no intermediate values to yield, so [`stream_output()`][pydantic_ai.result.StreamedRunResult.stream_output] produces an empty iterator in this case. Use [`get_output()`][pydantic_ai.result.StreamedRunResult.get_output] to retrieve the final `None` value instead.

## Output cut off by the token limit {#truncated-output}

A response that reaches the [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens] model setting, or the model's own output limit, is cut off by the provider, and its [`finish_reason`][pydantic_ai.messages.ModelResponse.finish_reason] is `'length'`.

Text output, such as `str` or a [`TextOutput`](#text-output) function, has no shape to check, so text that was cut off is the run's output like any other. When a complete answer matters, check the finish reason of the response it came from:

```python {title="truncated_text_output.py"}
from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


def cut_off(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # A deterministic stand-in for a model that reaches `max_tokens` mid-sentence.
    return ModelResponse(
        parts=[TextPart('The three largest cities are Tokyo, Delhi and')], finish_reason='length'
    )


agent = Agent(FunctionModel(cut_off))
result = agent.run_sync('Name the three largest cities.', model_settings={'max_tokens': 10})
print(result.output)
#> The three largest cities are Tokyo, Delhi and
if result.response.finish_reason == 'length':
    print('The answer was cut off.')
    #> The answer was cut off.
```

Structured output is validated, so output that was cut off is usually caught:

- With [`NativeOutput`](#native-output) or [`PromptedOutput`](#prompted-output), text that was cut off into JSON that doesn't parse raises [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded] with a message naming the token limit, in [`run()`][pydantic_ai.agent.AbstractAgent.run] and [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] alike. The model isn't asked to try again, as it would run into the same limit. Text that was cut off but still parses is validated as usual, so it's the output when it's valid, and is retried when the schema or an [output validator](#output-validator-functions) rejects it.
- With [tool output](#tool-output), an output tool call whose arguments were cut off into JSON that doesn't parse, or that came back with no arguments at all (as Anthropic returns a cut-off tool call), raises [`IncompleteToolCall`][pydantic_ai.exceptions.IncompleteToolCall] right away, in `run()` and `run_stream()` alike. Arguments that were cut off but still parse are validated as usual, and are retried when the schema or an output validator rejects them.
- A response that was cut off before it produced any output, say while the model was [thinking](capabilities/thinking.md), raises `OutputTokenLimitExceeded`.

To get the whole answer, raise `max_tokens`, ask for a shorter one, or have [another model take over](capabilities/model-fallback.md#token-limit).

## Streamed Results

There two main challenges with streamed results:

1. Validating structured responses before they're complete, this is achieved by "partial validation" which was recently added to Pydantic in [pydantic/pydantic#10748](https://github.com/pydantic/pydantic/pull/10748).
2. When receiving a response, we don't know if it's the final response without starting to stream it and peeking at the content. Pydantic AI streams just enough of the response to sniff out if it's a tool call or an output, then streams the whole thing and calls tools, or returns the stream as a [`StreamedRunResult`][pydantic_ai.result.StreamedRunResult].

!!! note
    As the `run_stream()` method will consider the first output matching the `output_type` to be the final output,
    it will stop running the agent graph and will not execute any tool calls made by the model after this "final" output.

    That first output can be text. With an output type that allows both text and [tool output](#tool-output), like `output_type=str | Foo`,
    text the model streams before it calls the output tool becomes the run's output, and the output tool call is not used.
    [`agent.run()`][pydantic_ai.agent.AbstractAgent.run], `run_stream_events()` and `iter()` return the output tool's result.

    If you want to always run the agent graph to completion and stream all events from the model's streaming response and the agent's execution of tools,
    use [`agent.run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] ([docs](agent.md#streaming-all-events)) or [`agent.iter()`][pydantic_ai.agent.AbstractAgent.iter] ([docs](agent.md#streaming-all-events-and-output)) instead.

### Streaming Text

Example of streamed text output:

```python {title="streamed_hello_world.py" line_length="120"}
from pydantic_ai import Agent

agent = Agent('{{ google:medium }}')  # (1)!


async def main():
    async with agent.run_stream('Where does "hello world" come from?') as result:  # (2)!
        async for message in result.stream_text():  # (3)!
            print(message)
            #> The first known
            #> The first known use of "hello,
            #> The first known use of "hello, world" was in
            #> The first known use of "hello, world" was in a 1974 textbook
            #> The first known use of "hello, world" was in a 1974 textbook about the C
            #> The first known use of "hello, world" was in a 1974 textbook about the C programming language.
```

1. Streaming works with the standard [`Agent`][pydantic_ai.Agent] class, and doesn't require any special setup, just a model that supports streaming (currently all models support streaming).
2. The [`Agent.run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] method is used to start a streamed run, this method returns a context manager so the connection can be closed when the stream completes.
3. Each item yield by [`StreamedRunResult.stream_text()`][pydantic_ai.result.StreamedRunResult.stream_text] is the complete text response, extended as new data is received.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

The optional `debounce_by` argument of [`stream_text()`][pydantic_ai.result.StreamedRunResult.stream_text] controls how long Pydantic AI groups incoming chunks before yielding. The default `0.1` groups chunks for up to 0.1 seconds; pass `None` to yield as soon as each chunk arrives. Debouncing is especially helpful for long structured responses, where it reduces the overhead of validating each chunk as it arrives.

We can also stream text as deltas rather than the entire text in each item:

```python {title="streamed_delta_hello_world.py"}
from pydantic_ai import Agent

agent = Agent('{{ google:medium }}')


async def main():
    async with agent.run_stream('Where does "hello world" come from?') as result:
        async for message in result.stream_text(delta=True):  # (1)!
            print(message)
            #> The first known
            #> use of "hello,
            #> world" was in
            #> a 1974 textbook
            #> about the C
            #> programming language.
```

1. [`stream_text`][pydantic_ai.result.StreamedRunResult.stream_text] will error if the response is not text.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

!!! warning "Output message not included in `messages`"
    The final output message will **NOT** be added to result messages if you use `.stream_text(delta=True)`,
    see [Messages and chat history](message-history.md) for more information.

!!! note "`stream_text()` skips `TextOutput` functions"
    [`stream_text()`][pydantic_ai.result.StreamedRunResult.stream_text] does **not** apply [`TextOutput`](#text-output) functions. With `delta=False` it applies [output validators](#output-validator-functions) to each accumulated text snapshot, so a validator can transform what's yielded; with `delta=True` it yields the raw text deltas and skips validators. To stream the value produced by your `TextOutput` function, use [`stream_output()`][pydantic_ai.result.StreamedRunResult.stream_output] instead.

### Streaming Structured Output

Here's an example of streaming a user profile as it's built:

```python {title="streamed_user_profile.py" line_length="120"}
from datetime import date
from typing import NotRequired

from typing_extensions import TypedDict

from pydantic_ai import Agent


class UserProfile(TypedDict):
    name: str
    dob: NotRequired[date]
    bio: NotRequired[str]


agent = Agent(
    '{{ openai:medium }}',
    output_type=UserProfile,
    instructions='Extract a user profile from the input',
)


async def main():
    user_input = 'My name is Ben, I was born on January 28th 1990, I like the chain the dog and the pyramid.'
    async with agent.run_stream(user_input) as result:
        async for profile in result.stream_output():
            print(profile)
            #> {'name': 'Ben'}
            #> {'name': 'Ben'}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes'}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes the chain the '}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes the chain the dog and the pyr'}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes the chain the dog and the pyramid'}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes the chain the dog and the pyramid'}
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

#### Making structured responses appear faster

If a structured response takes a long time to appear in your application, make sure you stream validated partial output rather than waiting for the full run to finish. [`stream_output()`][pydantic_ai.result.StreamedRunResult.stream_output] yields the accumulated output as the model produces it, with partial validation applied to each snapshot and full validation applied to the final output.

When you also need events from intermediate model requests and tool calls, use [`agent.iter()`][pydantic_ai.agent.AbstractAgent.iter]. Iterate over each `AgentStream` until the model starts producing the final result, then switch to `stream_output()` for validated partial output:

```python {title="stream_structured_output_and_events.py"}
from pydantic import BaseModel

from pydantic_ai import Agent, AgentStreamEvent, FinalResultEvent


class Client(BaseModel):
    id: int
    name: str


agent = Agent(
    '{{ openai:medium }}',
    output_type=list[str | Client],
    instructions='Find the requested clients and explain each match.',
)


def record_event(event: AgentStreamEvent) -> None:
    ...


def render_output(output: list[str | Client]) -> None:
    ...


async def main():
    async with agent.iter('Find clients named Jane') as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    final_result_started = False
                    async for event in stream:
                        record_event(event)
                        if isinstance(event, FinalResultEvent):
                            final_result_started = True
                            break

                    if final_result_started:
                        async for output in stream.stream_output():
                            render_output(output)
            elif Agent.is_call_tools_node(node):
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        record_event(event)
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

Each value from `stream_output()` is an accumulated snapshot, not a delta. An incomplete field or list item may be absent until enough data has arrived for it to pass partial validation, so update the rendered value from each snapshot rather than appending every yield.

`AgentStream` is a single iterator. Once you switch to `stream_output()`, it consumes the remaining final-output events while validating them, so those raw events are not also yielded to the preceding loop. If you need to retain every raw event, use [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] and reconstruct and validate the output yourself.

As setting an `output_type` uses the [Tool Output](#tool-output) mode by default, this will only work if the model supports streaming tool arguments. For models that don't, try [Native Output](#native-output) or [Prompted Output](#prompted-output) instead. With Gemini 3, use Native Output; with earlier Gemini models that also use function tools, use Prompted Output.

### Streaming Model Responses

If you want fine-grained control of validation, you can use the following pattern to get the entire partial [`ModelResponse`][pydantic_ai.messages.ModelResponse]:

```python {title="streamed_user_profile.py" line_length="120"}
from datetime import date

from pydantic import ValidationError
from typing_extensions import TypedDict

from pydantic_ai import Agent


class UserProfile(TypedDict, total=False):
    name: str
    dob: date
    bio: str


agent = Agent('{{ openai:medium }}', output_type=UserProfile)


async def main():
    user_input = 'My name is Ben, I was born on January 28th 1990, I like the chain the dog and the pyramid.'
    async with agent.run_stream(user_input) as result:
        async for message in result.stream_response(debounce_by=0.01):  # (1)!
            try:
                profile = await result.validate_response_output(  # (2)!
                    message,
                    allow_partial=message.state == 'incomplete',
                )
            except ValidationError:
                continue
            print(profile)
            #> {'name': 'Ben'}
            #> {'name': 'Ben'}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes'}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes the chain the '}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes the chain the dog and the pyr'}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes the chain the dog and the pyramid'}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes the chain the dog and the pyramid'}
            #> {'name': 'Ben', 'dob': date(1990, 1, 28), 'bio': 'Likes the chain the dog and the pyramid'}
```

1. [`stream_response`][pydantic_ai.result.StreamedRunResult.stream_response] streams the data as [`ModelResponse`][pydantic_ai.messages.ModelResponse] objects, thus iteration can't fail with a `ValidationError`.
2. [`validate_response_output`][pydantic_ai.result.StreamedRunResult.validate_response_output] validates the data, `allow_partial=True` enables pydantic's [`experimental_allow_partial` flag on `TypeAdapter`][pydantic.type_adapter.TypeAdapter.validate_json].

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

### Cancelling Streams

Sometimes you need to stop a streaming response before it completes: a user clicks "stop generating" in a chat UI, you've received enough data to make a decision, or you want to avoid receiving more tokens. [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] and [`iter()`][pydantic_ai.agent.Agent.iter] support explicit cancellation by closing the underlying model stream. [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] is an async context manager, so cleanup runs deterministically when you stop consuming events — leaving the `async with` block cancels the background run task. To stop a non-streaming run, see [Cancelling a Run](agent.md#cancelling-a-run); to bound how long a single step may take, see [Timeouts](timeouts.md).

!!! note "Model support"
    The Google, xAI, and Hugging Face SDKs expose streaming only as async iterators, without documented per-stream transport handles. Pydantic AI safely interrupts its active iterator pulls, but the SDKs do not guarantee that closing the local iterator immediately stops remote generation or billing. See the [Google](models/google.md#streaming-cancellation), [xAI](models/xai.md#streaming-cancellation), and [Hugging Face](models/huggingface.md#streaming-cancellation) provider notes.

#### Cleaning up `run_stream_events`

[`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] is an async context manager that yields an async iterator over events:

```python {title="stream_cancel_stream_events.py"}
from pydantic_ai import Agent, FinalResultEvent, PartStartEvent

agent = Agent('{{ openai:medium }}')


async def main():
    async with agent.run_stream_events('Write a long essay about Python') as events:
        async for event in events:
            if isinstance(event, PartStartEvent):
                print(f'Started: {event.part!r}')
                #> Started: TextPart(content='Python is a ')
            elif isinstance(event, FinalResultEvent):
                break  # (1)!
```

1. Breaking out of the loop leaves the `async with` block, which cancels the background run task and closes the HTTP connection.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

The yielded [`AgentRunEvents`][pydantic_ai.agent.AgentRunEvents] handle exposes `cancel()` to cancel the whole run (see [Cancelling a Run](agent.md#cancelling-a-run)); continued iteration then raises [`RunCancelled`][pydantic_ai.exceptions.RunCancelled]. It also provides `all_messages()`, `new_messages()`, `usage`, and the completed `result`. From inside a tool or `event_stream_handler`, use [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel] instead. As a response-level alternative, [`StreamedRunResult.cancel()`][pydantic_ai.result.StreamedRunResult.cancel] from `run_stream()` stops only the current model response.

#### Cancelling `run_stream`

Call `cancel()` on the [`StreamedRunResult`][pydantic_ai.result.StreamedRunResult] to cancel the stream:

```python {title="stream_cancel_stream.py"}
from pydantic_ai import Agent

agent = Agent('{{ openai:medium }}')


async def main():
    async with agent.run_stream('Write a long essay about Python') as result:
        text = ''
        async for chunk in result.stream_text(delta=True):
            text += chunk
            if len(text) > 100:  # (1)!
                await result.cancel()  # (2)!
                break
        print(result.cancelled)  # (3)!
        #> True
        print(result.response.state == 'interrupted')  # (4)!
        #> True
```

1. Check a condition during streaming, for example whether enough text has been received.
2. `cancel()` tells the model provider to stop generating tokens and closes the HTTP connection when the model integration supports it.
3. The `cancelled` property reflects the cancellation state.
4. The final [`ModelResponse`][pydantic_ai.messages.ModelResponse] is marked with `state='interrupted'` so that downstream code can identify incomplete responses.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

After `cancel()`, `get_output()` and `stream_output()` raise a [`UserError`][pydantic_ai.exceptions.UserError] like `result` does, as an interrupted response has no output to validate; `stream_text()` and `stream_response()` are unaffected. If the provider had already finished the response when `cancel()` arrived, it isn't interrupted: it is recorded in `all_messages()` and `result` becomes available once the stream is consumed, e.g. with `get_output()`.

If you `break` out of `stream_text()` and then leave the surrounding `async with` block, the stream is cleaned up as the context exits. Use `cancel()` when you want to stop generation immediately instead of only stopping local consumption.

!!! warning "Interrupted tool calls"
    Cancelling or breaking out of a model response stream can leave the final [`ModelResponse`][pydantic_ai.messages.ModelResponse] with incomplete tool-call arguments. Pydantic AI records the response with `state='interrupted'`, and when the history is reused in another run the partial tool calls are [repaired automatically](message-history.md#making-histories-provider-valid). If you are controlling the graph with [`agent.iter()`][pydantic_ai.agent.Agent.iter], call [`agent_run.cancel()`][pydantic_ai.run.AgentRun.cancel] to stop the whole run as well, or check `response.state == 'interrupted'` before allowing the run to continue into tool execution. A run resumed from such a history without a new prompt doesn't run those calls either: it closes them out and sends a new request, as [message history](message-history.md#making-histories-provider-valid) describes.

#### Cancelling with `iter`

When using [`agent.iter()`][pydantic_ai.agent.Agent.iter] for fine-grained control over the agent graph, you can cancel the [`AgentStream`][pydantic_ai.result.AgentStream] inside a `ModelRequestNode.stream()` context:

```python {title="stream_cancel_iter.py"}
from pydantic_ai import Agent, FinalResultEvent

agent = Agent('{{ openai:medium }}')


async def main():
    async with agent.iter('Write a long essay about Python') as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        if isinstance(event, FinalResultEvent):
                            await stream.cancel()  # (1)!
                            break
```

1. `AgentStream.cancel()` cancels the stream at the model request level.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

To abort the run itself rather than just the current response -- and for how cancellation is recorded in message history -- see [Cancelling a Run](agent.md#cancelling-a-run).

## Examples

The following examples demonstrate how to use streamed responses in Pydantic AI:

- [Stream markdown](examples/stream-markdown.md)
- [Stream Whales](examples/stream-whales.md)
