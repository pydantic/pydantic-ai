---
description: "Advanced Pydantic AI function tools: return images and files, custom schemas, strict mode, dynamic tools, tool choice, retries, parallel calls and tool search."
---

# Advanced Tool Features

This page covers advanced features for function tools in Pydantic AI. For basic tool usage, see the [Function Tools](tools.md) documentation.

## Tool Output {#function-tool-output}

Tools can return anything that Pydantic can serialize to JSON, as well as audio, video, image or document content depending on the types of [multi-modal input](input.md) the model supports:

```python {title="function_tool_output.py"}
from datetime import datetime

from pydantic import BaseModel

from pydantic_ai import Agent, DocumentUrl, ImageUrl
from pydantic_ai.models.openai import OpenAIResponsesModel


class User(BaseModel):
    name: str
    age: int


agent = Agent(model=OpenAIResponsesModel('{{ openai:medium.name }}'))


@agent.tool_plain
def get_current_time() -> datetime:
    return datetime.now()


@agent.tool_plain
def get_user() -> User:
    return User(name='John', age=30)


@agent.tool_plain
def get_company_logo() -> ImageUrl:
    return ImageUrl(url='https://iili.io/3Hs4FMg.png')


@agent.tool_plain
def get_document() -> DocumentUrl:
    return DocumentUrl(url='https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf')


result = agent.run_sync('What time is it?')
print(result.output)
#> The current time is 10:45 PM on April 17, 2025.

result = agent.run_sync('What is the user name?')
print(result.output)
#> The user's name is John.

result = agent.run_sync('What is the company name in the logo?')
print(result.output)
#> The company name in the logo is "Pydantic."

result = agent.run_sync('What is the main content of the document?')
print(result.output)
#> The document contains just the text "Dummy PDF file."
```

_(This example is complete, it can be run "as is")_

Some models (e.g. Gemini) natively support semi-structured return values, while some expect text (OpenAI) but seem to be just as good at extracting meaning from the data. If a Python object is returned and the model expects a string, the value will be serialized to JSON. A value whose JSON form is a string, such as a `datetime`, `UUID` or `Decimal`, is sent as that string without JSON quotes, which is also what it reloads as after you [store and load the message history](message-history.md#storing-and-loading-messages-to-json), so the model sees the same text either way.

### Where a returned file is sent {#tool-return-file-provenance}

This applies to a file a tool returns on its own and to each file in a list or tuple it returns, such as `return caption, image`. Whether a file can travel inside the tool result depends on the model **and** the file's media type:

- **Inside the tool result**, where the API and the media type both allow it: Anthropic and OpenAI Responses for images and documents, Gemini 3 for the types listed in its [`GoogleModelProfile`][pydantic_ai.profiles.google.GoogleModelProfile]'s `google_supported_mime_types_in_tool_returns`, and Bedrock for the media kinds a model family supports.
- **On the user channel** — the same channel the person talking to your agent uploads on — for everything else: OpenAI Chat Completions, Groq, Mistral, xAI, Hugging Face and Gemini 2.5 and earlier accept only text in a tool result, and Gemini 3 and Bedrock fall back here for a media type they can't carry (audio and video on Gemini 3, or a kind outside a Bedrock family's set).
- **As a note in its place**, where the model can't read that kind of file at all, or that media type, as its [profile](models/overview.md#inspecting-a-models-profile)'s file-input flags say. For example: an image in a format outside JPEG, PNG, GIF and WebP on Claude, OpenAI and Groq models, such as HEIC, a GIF on xAI, audio other than WAV and MP3 on OpenAI Chat Completions, documents other than text on Chat Completions providers without file input, such as Azure and vLLM, audio and video on Anthropic, OpenAI Responses, Mistral and xAI, video on OpenAI Chat Completions, audio on OpenAI's models without `audio` in their name, images on Codestral, Voxtral and GLM-5.3 (but not GLM-5.3 Flash) on Mistral, audio on Bedrock and video on Bedrock outside Nova, anything but images on Groq and Hugging Face, and any file on Cohere, as well as documents other than PDF and plain text on Anthropic, and other than PDF and text formats on Mistral.

To keep the model from reading a tool's output as something the user attached, a file taking the user channel is framed with the call it came from:

```text
<pyai:tool_result tool_name="get_photo" tool_call_id="call_9cQx" file_id="d9a13f">
[the image]
</pyai:tool_result>
```

The tool result itself carries `See file d9a13f.` in place of the file, and each file gets its own tags, so the model can match every file to the call that produced it even when several tools return media in the same step. A failed Gemini tool return is the one exception: its result is Gemini's native `error` string, which takes no file references, so there the tags alone carry the attribution. Realtime sessions frame tool-produced files the same way. This mirrors how a mid-conversation [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] is framed as `<system>...</system>` for a model whose API has no place to put one.

The framing is applied while the request is built and is never stored: the file stays on the [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] in your message history, so the same history replayed against a model that takes files natively puts them in the tool result with no framing at all.

Because it is ordinary prompt text, the framing tells the model where content came from rather than proving it — see [the trust boundary](message-history.md#trust-boundary-for-client-supplied-history).

A file the model can't read would fail the request if it were sent, which is out of proportion for something the model asked a tool for, so it is replaced in the tool result by a note naming it, and the run goes on:

```text
File d9a13f (audio/mpeg, 48,213 bytes) was not sent: this model cannot read audio files.
```

The model can then tell the user, or try another tool. Like the framing, the note is only in the request: the file stays on the `ToolReturnPart` in your message history, and each model a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] tries decides for itself, so one that can read the file is sent it. With the [File Understanding](capabilities/file-understanding.md) capability, the file is described in text by a model that can read it instead. A file in a user prompt, or in [`ToolReturn.content`](#advanced-tool-returns), is sent as it is, and a model that can't take it still fails the request: you or your user chose to send it. Files in [capability data](message-history.md#capability-parts) from a source with no authority, such as a background tool's result or the `ToolReturn.content` of a capability [lowered to `'none'`](capabilities/custom.md#where-the-content-came-from), get the note too, inside the data's `<pyai:data>` frame: nobody who could choose to send them did.

### Advanced Tool Returns

For scenarios where you need more control over both the tool's return value and the content sent to the model, you can use [`ToolReturn`][pydantic_ai.messages.ToolReturn]. This is particularly useful when you want to:

- Separate the structured return value from additional content sent to the model
- Explicitly send content as a separate user message (rather than in the tool result)
- Include additional metadata that shouldn't be sent to the LLM
- Reveal deferred tools by name for the next model request

Here's an example of a computer automation tool that captures screenshots and provides visual feedback:

```python {title="advanced_tool_return.py"}
from pydantic_ai import Agent, BinaryContent, ToolReturn
from pydantic_ai.models.test import TestModel

agent = Agent(TestModel())

@agent.tool_plain
def click_and_capture(x: int, y: int) -> ToolReturn:
    """Click at coordinates and show before/after screenshots."""
    before_screenshot = BinaryContent(data=b'\x89PNG', media_type='image/png')
    # perform_click(x, y)
    after_screenshot = BinaryContent(data=b'\x89PNG', media_type='image/png')
    return ToolReturn(
        return_value=f'Successfully clicked at ({x}, {y})',
        content=[
            'Before:',
            before_screenshot,
            'After:',
            after_screenshot,
        ],
        metadata={
            'coordinates': {'x': x, 'y': y},
            'action_type': 'click_and_capture',
        },
    )

# The model receives the rich visual content for analysis
# while your application can access the structured return_value and metadata
result = agent.run_sync('Click on the submit button and tell me what happened')
print(result.output)
#> {"click_and_capture":"Successfully clicked at (0, 0)"}
```

- **`return_value`**: The actual return value used in the tool response. This is what gets serialized and sent back to the model as the tool's result. Can include multimodal content directly (see [Tool Output](#function-tool-output) above).
- **`tools`**: Names of tools marked with `defer_loading=True` that this call made available. Pydantic AI records them in a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] immediately after this call's [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart], in the same [`ModelRequest`][pydantic_ai.messages.ModelRequest]. The names remain revealed when history is resumed, while the current tool definitions still come from the agent.
- **`content`**: Content sent as a **separate user message** after the tool result. Use this when you explicitly want content to appear outside the tool result, or when combining structured return values with rich content. It is sent as you wrote it — this is you adding user content deliberately, so it is not framed the way a file the model API couldn't take is (see [Where a returned file is sent](#tool-return-file-provenance)).
- **`metadata`**: Optional metadata that your application can access but is not sent to the LLM. Useful for logging, debugging, or additional processing. Some other AI frameworks call this feature 'artifacts'.

This separation allows you to provide rich context to the model while maintaining clean, structured return values for your application logic. For multimodal content that should be sent natively in the tool result (when supported by the model), return it directly from the tool function or include it in `return_value` (see [Tool Output](#function-tool-output) above).

## Custom Tool Schema

If you have a function that lacks appropriate documentation (i.e. poorly named, no type information, poor docstring, use of \*args or \*\*kwargs and suchlike) then you can still turn it into a tool that can be effectively used by the agent with the [`Tool.from_schema`][pydantic_ai.tools.Tool.from_schema] function. With this you provide the name, description, JSON schema, and whether the function takes a `RunContext` for the function directly:

```python
from pydantic_ai import Agent, Tool
from pydantic_ai.models.test import TestModel


def foobar(**kwargs) -> str:
    return kwargs['a'] + kwargs['b']

tool = Tool.from_schema(
    function=foobar,
    name='sum',
    description='Sum two numbers.',
    json_schema={
        'additionalProperties': False,
        'properties': {
            'a': {'description': 'the first number', 'type': 'integer'},
            'b': {'description': 'the second number', 'type': 'integer'},
        },
        'required': ['a', 'b'],
        'type': 'object',
    },
    takes_ctx=False,
)

test_model = TestModel()
agent = Agent(test_model, tools=[tool])

result = agent.run_sync('testing...')
print(result.output)
#> {"sum":0}
```

Pydantic AI does not validate tool arguments here; it passes them as keyword arguments.

[`Tool.from_schema`][pydantic_ai.tools.Tool.from_schema] also accepts the tool options available on [`Tool`][pydantic_ai.tools.Tool], such as `strict`, `max_retries`, `prepare`, `requires_approval`, `metadata`, `timeout`, `defer_loading`, `tool_kind`, `annotations`, `durable`, `ui_visibility`, and `include_return_schema`. The options that only make sense when the schema is generated from the function itself — `docstring_format`, `require_parameter_descriptions`, `schema_generator`, and `function_schema` — are not applicable here.

## Strict Mode {#strict-mode}

Some providers support a *strict* mode for tool calls that constrains the model so its tool-call arguments always conform to the tool's JSON schema. Rather than letting the model generate arguments freely and validating them after the fact, the provider restricts generation so that out-of-schema arguments aren't produced in the first place. This is controlled by the `strict` flag, available on every tool registration mechanism ([`@agent.tool`][pydantic_ai.agent.Agent.tool], [`@agent.tool_plain`][pydantic_ai.agent.Agent.tool_plain], [`Tool`][pydantic_ai.tools.Tool], [`Tool.from_schema`][pydantic_ai.tools.Tool.from_schema], [`FunctionToolset.add_function`][pydantic_ai.toolsets.function.FunctionToolset.add_function], etc.) and on [`ToolDefinition`][pydantic_ai.tools.ToolDefinition]:

```python
from pydantic import BaseModel

from pydantic_ai import Agent


class Reservation(BaseModel):
    restaurant: str
    party_size: int
    outdoor_seating: bool
    dietary_notes: list[str]


agent = Agent('{{ openai:medium }}')


@agent.tool_plain(strict=True)
def book_table(reservation: Reservation) -> str:
    return f'Booked a table for {reservation.party_size} at {reservation.restaurant}.'
```

Strict mode earns its keep on structured arguments like this: without it the model might emit `party_size` as a string, omit `outdoor_seating`, or invent an extra property — strict generation rules those out up front rather than relying on a validation retry.

Because strict mode guarantees the arguments match the schema exactly, not every schema can be represented under it: some providers require every property to be listed in `required` and objects to set `additionalProperties: false`. A schema that can't be represented this way may be transformed lossily or have the flag ignored for that tool — which is why `strict=True` is best read as a request to *force* strict mode wherever the provider can honor it.

Pydantic AI translates the `strict` flag into a native schema-enforcement feature for **OpenAI**, **Anthropic**, **Google**, **Mistral**, and **Bedrock** models; other providers ignore it. Each provider's underlying feature differs:

| Provider | Behavior |
|---|---|
| OpenAI | Strict tool definitions. Enabled automatically when the tool's schema is strict-compatible; `strict=True` forces it. |
| Anthropic | Strict tool definitions. Off unless you opt in with `strict=True`. Some constraints reach the model only as description text, and Pydantic AI warns when that happens; see [Constraints in strict schemas](models/anthropic.md#strict-schema-constraints). |
| Bedrock | Strict tool spec, on supported models. Off unless you opt in with `strict=True`. |
| Mistral | Strict tool definitions. Off unless you opt in with `strict=True`. Not sent to models whose [profile](models/overview.md#inspecting-a-models-profile) sets a `json_schema_transformer`, such as GLM-5.3. |
| Google (Gemini) | Gemini's [`VALIDATED` function-calling mode](https://ai.google.dev/gemini-api/docs/function-calling#function_calling_config), which ensures the model adheres to the declared schema. On **Gemini 2.5 and newer it is enabled by default** — `VALIDATED` needs no schema changes, so it's a free improvement — and you can opt out with `strict=False`. Gemini's mode is request-wide: any function or output tool with `strict=False` keeps the whole request on `AUTO`. `VALIDATED` is a preview Gemini feature. |

### Strictness values

The `strict` flag is a `bool | None`:

- `True` — force strict mode wherever the provider supports it for the tool's schema.
- `False` — never use strict mode for the tool. On Google, any tool (function or output) with `strict=False` keeps the whole request on `AUTO` rather than `VALIDATED`.
- `None` (**default**) — decide per provider: OpenAI enables strict when the schema is strict-compatible; Google defaults to `VALIDATED` on supported models; Anthropic, Bedrock and Mistral leave it off unless you explicitly opt in with `strict=True`.

To turn strict mode on for many tools at once, use [agent-wide dynamic tools](#prepare-tools) to set `strict=True` on each [`ToolDefinition`][pydantic_ai.tools.ToolDefinition].

### A strict Pydantic model argument

A tool's `strict` flag asks the provider to follow the schema. It is unrelated to Pydantic's own [strict mode](https://pydantic.dev/docs/validation/latest/concepts/strict_mode/), which you enable on a model with `ConfigDict(strict=True)`.

When a tool declares a strict Pydantic model as the only parameter the LLM can fill in, its arguments are validated as Python values rather than as JSON. It then refuses values that JSON can only write as strings, such as a `date` given as `"2026-11-03"`. Unless an [`on_tool_validate_error`][pydantic_ai.capabilities.AbstractCapability.on_tool_validate_error] hook repairs the arguments, the LLM is asked to retry if the tool has retries left. A tool that declares another such parameter, of any type, accepts these values when its arguments arrive as a JSON string. This is a [known limitation](https://github.com/pydantic/pydantic-ai/issues/19575).

```python
from datetime import date

from pydantic import BaseModel, ConfigDict


class Launch(BaseModel):
    model_config = ConfigDict(strict=True)

    when: date


def record_launch(launch: Launch) -> str:
    return f'Launching on {launch.when}.'
```

Any of these accepts such values:

- Turn strict mode off for the field that needs it, such as `when: date = Field(strict=False)` with `Field` imported from `pydantic`, keeping it on the rest of the model.
- Use a model without strict mode.

## Dynamic Tools {#tool-prepare}

Tools can optionally be defined with another function: `prepare`, which is called at each step of a run to
customize the definition of the tool passed to the model, or omit the tool completely from that step.

A `prepare` method can be registered via the `prepare` kwarg to any of the tool registration mechanisms:

- [`@agent.tool`][pydantic_ai.agent.Agent.tool] decorator
- [`@agent.tool_plain`][pydantic_ai.agent.Agent.tool_plain] decorator
- [`Tool`][pydantic_ai.tools.Tool] dataclass

The `prepare` method has type [`ToolPrepareFunc`][pydantic_ai.tools.ToolPrepareFunc]. It receives [`RunContext`][pydantic_ai.tools.RunContext] and a pre-built [`ToolDefinition`][pydantic_ai.tools.ToolDefinition]. It can return that definition unchanged, return a modified copy built with [`dataclasses.replace`][dataclasses.replace], or return `None` to omit the tool for that step.

!!! warning "Modify the definition you're given, don't build a new one"
    A [`ToolDefinition`][pydantic_ai.tools.ToolDefinition] carries more than a name and a parameters schema: `description`, `strict`, `sequential`, `kind`, `metadata`, `annotations`, `timeout`, `durable`, `ui_visibility`, `defer_loading`, and `toolset_id` all arrive pre-filled. Constructing a fresh one inside a `prepare` function silently resets every field you don't pass back to its default, so modify the definition you were handed or copy it with [`dataclasses.replace`][dataclasses.replace] instead.

    `kind` is the field that bites: it is how [`requires_approval=True`](deferred-tools.md#human-in-the-loop-tool-approval) reaches the agent run. A definition that loses it describes a tool that runs immediately, without pausing for approval. If you'd rather not depend on every `prepare` function preserving it, [`ApprovalRequiredToolset`](toolsets.md#requiring-tool-approval) enforces approval when the tool is called, independently of how its definition was prepared.

Here's a simple `prepare` method that only includes the tool if the value of the dependency is `42`.

As with the previous example, we use [`TestModel`][pydantic_ai.models.test.TestModel] to demonstrate the behavior without calling a real model.

```python {title="tool_only_if_42.py"}

from pydantic_ai import Agent, RunContext, ToolDefinition

agent = Agent('test', deps_type=int)


async def only_if_42(
    ctx: RunContext[int], tool_def: ToolDefinition
) -> ToolDefinition | None:
    if ctx.deps == 42:
        return tool_def


@agent.tool(prepare=only_if_42)
def hitchhiker(ctx: RunContext[int], answer: str) -> str:
    return f'{ctx.deps} {answer}'


result = agent.run_sync('testing...', deps=41)
print(result.output)
#> success (no tool calls)
result = agent.run_sync('testing...', deps=42)
print(result.output)
#> {"hitchhiker":"42 a"}
```

_(This example is complete, it can be run "as is")_

The following example changes the `name` parameter's description based on the value of `deps`.

For the sake of variation, we create this tool using the [`Tool`][pydantic_ai.tools.Tool] dataclass.

```python {title="customize_name.py"}
from __future__ import annotations

from typing import Literal

from pydantic_ai import Agent, RunContext, Tool, ToolDefinition
from pydantic_ai.models.test import TestModel


def greet(name: str) -> str:
    return f'hello {name}'


async def prepare_greet(
    ctx: RunContext[Literal['human', 'machine']], tool_def: ToolDefinition
) -> ToolDefinition | None:
    d = f'Name of the {ctx.deps} to greet.'
    tool_def.parameters_json_schema['properties']['name']['description'] = d
    return tool_def


greet_tool = Tool(greet, prepare=prepare_greet)
test_model = TestModel()
agent = Agent(test_model, tools=[greet_tool], deps_type=Literal['human', 'machine'])

result = agent.run_sync('testing...', deps='human')
print(result.output)
#> {"greet":"hello a"}
assert test_model.last_model_request_parameters is not None
print(test_model.last_model_request_parameters.function_tools)
"""
[
    ToolDefinition(
        name='greet',
        parameters_json_schema={
            'additionalProperties': False,
            'properties': {
                'name': {'type': 'string', 'description': 'Name of the human to greet.'}
            },
            'required': ['name'],
            'type': 'object',
        },
        toolset_id='<agent>',
    )
]
"""
```

_(This example is complete, it can be run "as is")_

### Agent-wide Dynamic Tools {#prepare-tools}

In addition to per-tool `prepare` methods, you can also define an agent-wide `prepare_tools` function. This function is called at each step of a run and allows you to filter or modify the list of all tool definitions available to the agent for that step. This is especially useful if you want to enable or disable multiple tools at once, or apply global logic based on the current context.

The `prepare_tools` function should be of type [`ToolsPrepareFunc`][pydantic_ai.tools.ToolsPrepareFunc], which takes the [`RunContext`][pydantic_ai.tools.RunContext] and a list of [`ToolDefinition`][pydantic_ai.tools.ToolDefinition], and returns the tool definitions to expose for that step. Return the `tool_defs` argument to keep every tool as-is, or `[]` to expose no tools. As with per-tool `prepare`, modify the definitions you were given or copy them with [`dataclasses.replace`][dataclasses.replace] rather than constructing new ones.

!!! note
    The list of tool definitions passed to `prepare_tools` includes both regular function tools and tools from any [toolsets](toolsets.md) registered on the agent, but not [output tools](output.md#tool-output).
To modify output tools, you can set a `prepare_output_tools` function instead.

Here's an example that makes all tools strict if the model's [profile](models/overview.md#inspecting-a-models-profile) says it supports JSON schema output, with [`supports_json_schema_output`][pydantic_ai.profiles.ModelProfile.supports_json_schema_output]. That flag describes native structured output, not strict tool definitions; it stands in here because there's no provider-agnostic strict-tools flag:

```python {title="agent_prepare_tools_customize.py" noqa="I001"}
from dataclasses import replace

from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import PrepareTools
from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile


async def turn_on_strict_if_supported(
    ctx: RunContext, tool_defs: list[ToolDefinition]
) -> list[ToolDefinition]:
    if isinstance(ctx.model, Model) and ctx.model.profile.get('supports_json_schema_output', False):
        return [replace(tool_def, strict=True) for tool_def in tool_defs]
    return tool_defs


test_model = TestModel()
agent = Agent(test_model, capabilities=[PrepareTools(turn_on_strict_if_supported)])


@agent.tool_plain
def echo(message: str) -> str:
    return message


agent.run_sync('testing...')
assert test_model.last_model_request_parameters is not None
assert test_model.last_model_request_parameters.function_tools[0].strict is None

structured_model = TestModel(profile=ModelProfile(supports_json_schema_output=True))
agent.run_sync('testing with JSON schema output...', model=structured_model)
assert structured_model.last_model_request_parameters is not None
assert structured_model.last_model_request_parameters.function_tools[0].strict
```

_(This example is complete, it can be run "as is")_

Here's another example that conditionally filters out the tools by name if the dependency (`ctx.deps`) is `True`:

```python {title="agent_prepare_tools_filter_out.py" noqa="I001"}

from pydantic_ai import Agent, RunContext, Tool, ToolDefinition
from pydantic_ai.capabilities import PrepareTools


def launch_potato(target: str) -> str:
    return f'Potato launched at {target}!'


async def filter_out_tools_by_name(
    ctx: RunContext[bool], tool_defs: list[ToolDefinition]
) -> list[ToolDefinition]:
    if ctx.deps:
        return [tool_def for tool_def in tool_defs if tool_def.name != 'launch_potato']
    return tool_defs


agent = Agent(
    'test',
    tools=[Tool(launch_potato)],
    capabilities=[PrepareTools(filter_out_tools_by_name)],
    deps_type=bool,
)

result = agent.run_sync('testing...', deps=False)
print(result.output)
#> {"launch_potato":"Potato launched at a!"}
result = agent.run_sync('testing...', deps=True)
print(result.output)
#> success (no tool calls)
```

_(This example is complete, it can be run "as is")_

You can use `prepare_tools` to:

- Dynamically enable or disable tools based on the current model, dependencies, or other context
- Modify tool definitions globally (e.g., set all tools to strict mode, change descriptions, etc.)

If both per-tool `prepare` and agent-wide `prepare_tools` are used, the per-tool `prepare` is applied first to each tool, and then `prepare_tools` is called with the resulting list of tool definitions.

## Tool Choice {#tool-choice}

The `tool_choice` setting in [`ModelSettings`][pydantic_ai.settings.ModelSettings] controls which tools the model can use during a request. This is useful for disabling tools, forcing tool use, or restricting which tools are available.

Pydantic AI distinguishes between **[function tools](tools.md)** (tools you register via `@agent.tool`, [toolsets](toolsets.md), or [MCP](mcp/client.md)), and **output tools** (internal tools used for [structured output](output.md#tool-output)).

### Options

| Value | Description |
|-------|-------------|
| `'auto'` (default) | Model decides whether to use tools. All tools available. |
| `'none'` | Disable function tools. Model can respond with text or use output tools. |
| `'required'` | Force the model to use a function tool. Excludes output tools, so set dynamically via a [capability](#dynamic-tool-choice-via-capabilities) or use [direct model requests](direct.md); raises an error when set statically in `agent.run()`. |
| `['tool_a', ...]` | Force a call to one of the named function and/or output tools. A static list must name an output tool so an agent run can finish. |
| [`ToolOrOutput`][pydantic_ai.settings.ToolOrOutput]`(function_tools=['...'])` | Restrict function tools while auto-including all output tools. |

A list can force one specific output tool among several. Give each output tool a stable name with
[`ToolOutput(..., name=...)`](output.md#tool-output) and name it in the list: with
`output_type=[ToolOutput(Fruit, name='return_fruit'), ToolOutput(Vehicle, name='return_vehicle')]`,
`tool_choice=['return_fruit']` forces the model to return a `Fruit`. In contrast, `'required'` excludes output tools, while `ToolOrOutput` keeps the
selected function tools plus all output tools available and also allows text or image output.

Tools hidden by [deferred loading](#tool-search) interact with `tool_choice`: a tool that is still
hidden is ignored when forcing by name, and an explicit choice raises only when every requested
tool is hidden. `'required'` raises when every function
tool is hidden.

Whether a deferred tool can be forced by name depends on how its definition reaches the model:

- A tool *declared* with its schema deferred, such as a [tool search](#tool-search) corpus member
  on a model with native tool search, is not ignored: Pydantic AI sends a `tool_choice` naming it as
  is. Anthropic accepts the force where it supports forcing (see [Provider Support](#provider-support)).
  On OpenAI Responses, the API rejects it with a 400 while nothing has revealed the tool, and after
  the model's own server-executed tool search reveals it. After a [`ToolReturn.tools`][pydantic_ai.messages.ToolReturn] reveal, GPT-5.6
  and later accept the force and earlier models return the same 400.
- On OpenAI Responses, a tool withheld until revealed, such as an on-demand capability's tool or a
  tool search corpus member on a model without native tool search, travels in the
  `additional_tools` item alone once `load_capability` or another tool's `ToolReturn.tools` reveals
  it, as does a tool that [appears mid-run](#mid-run-tool-additions). Such a tool can be named in
  `tool_choice` on every model unless `openai_previous_response_id` or `openai_conversation_id` is
  set. GPT-5.6 and later accept the name as is. On earlier models, Pydantic AI declares the tool in
  `tools` for the request whose `tool_choice` names it, so that one request misses the prompt cache. With either setting, Pydantic AI keeps the tool in the item alone:
  earlier models reject the name with a 400 (`Tool choice '<name>' not found in 'tools' parameter.`),
  and so does GPT-5.6 once a stored response holds the item.

### Example

```python
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ToolOrOutput

agent = Agent(TestModel())


@agent.tool_plain
def get_weather(city: str) -> str:
    return f'Sunny in {city}'


@agent.tool_plain
def get_time(city: str) -> str:
    return f'12:00 in {city}'


# Pass tool_choice via model_settings
result = agent.run_sync('Hello', model_settings={'tool_choice': 'none'})

# Use ToolOrOutput to restrict to specific function tools while allowing output
result = agent.run_sync(
    'Hello', model_settings={'tool_choice': ToolOrOutput(function_tools=['get_weather'])}
)
```

### Dynamic tool choice via capabilities {#dynamic-tool-choice-via-capabilities}

`tool_choice='required'` excludes output tools, so setting it *statically* would force a function tool call on every step and leave the agent unable to produce a final response. A static list has the same problem when it names no output tool, even when plain text output is allowed, because the list requires a named tool call on every step. `agent.run()` raises a `UserError` for these values on the static baseline (the `model_settings` argument of [`Agent.run`][pydantic_ai.agent.AbstractAgent.run], the agent's own `model_settings`, or the underlying model's defaults). A static list that names at least one output tool is accepted.

To vary `tool_choice` *per step* — for example, to force a specific tool on the first step and then let the model decide — return a callable from a capability's [`get_model_settings`][pydantic_ai.capabilities.AbstractCapability.get_model_settings]. The callable receives a [`RunContext`][pydantic_ai.tools.RunContext] with full access to `ctx.messages` and `ctx.run_step`, so it can inspect what has already happened in the run and adapt.

```python {title="force_first_call.py"}
from pydantic_ai import Agent, ModelSettings, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelRequest, ToolReturnPart


class RequireFirstCall(AbstractCapability):
    """Force `tool_name` to be called successfully before anything else."""

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name

    def get_model_settings(self):
        def settings(ctx: RunContext) -> ModelSettings:
            called = any(
                isinstance(part, ToolReturnPart) and part.tool_name == self.tool_name
                for message in ctx.messages
                if isinstance(message, ModelRequest)
                for part in message.parts
            )
            if called:
                return ModelSettings()
            return ModelSettings(tool_choice=[self.tool_name])

        return settings


agent = Agent('{{ openai:medium }}', capabilities=[RequireFirstCall('get_weather')])


@agent.tool_plain
def get_weather(city: str) -> str:
    return f'Sunny in {city}'
```

Because capability-supplied settings are resolved per step, the callable's returned `tool_choice` is trusted to change across steps and is not rejected by the baseline validator. For a single model request without an agent loop, use [`pydantic_ai.direct.model_request`][pydantic_ai.direct.model_request] instead.

### Provider Support

All providers support `'auto'` and `'none'`. Key differences for other options:

| Provider | `'required'` | Specific tools | Notes |
|----------|:------------:|:--------------:|-------|
| OpenAI | ✓ | ✓ | Full support |
| Anthropic | ⚠️ | ⚠️ | Not supported with extended thinking, or on Claude Opus 5.5, Sonnet 5.5, Fable 5.1 and 5.2, and Mythos 5.1 and 5.2; adaptive thinking accepts forcing but answers without thinking |
| Google | ✓ | ✓ | |
| Bedrock | ✓ | Single only | Multiple tools fall back to 'any' mode. Converse has no `'none'` mode, so `'none'` drops the tools. Once the history has a tool call, Converse requires them, so they stay: Claude gets its native `'none'`, while other models aren't prevented from calling them ([#10435](https://github.com/pydantic/pydantic-ai/issues/10435)). See [thinking and structured output](models/bedrock.md#thinking-and-structured-output) for thinking compatibility |
| Groq/HuggingFace | ✓ | Single only | Multiple tools fall back to 'required' mode |
| Mistral | ✓ | ✓ | Maps `'required'` to `'any'` mode |
| Cohere | ✓ | ✓ | Maps `'required'` to `'REQUIRED'`; a named subset is applied by trimming the tools array |
| xAI | ✓ | ✓ | |

With adaptive thinking, Claude answers a forced tool choice with only the tool call and no thinking, so Pydantic AI
only sends one you asked for explicitly: forcing it inferred itself falls back to `'auto'` while the request thinks.

The model classes built on `OpenAIChatModel` — Cerebras, Crusoe, GitHub Copilot, Ollama, OpenRouter, Snowflake, Z.AI and Bedrock Mantle Chat — follow the OpenAI row unless the model profile restricts forcing. Ollama ignores `tool_choice`, and OpenRouter has [its own rules](models/openrouter.md#forced-tool-choice).

Whether a model can be forced to call a tool is a property of the model, set on its [profile](models/overview.md) by [`supports_forced_tool_choice`][pydantic_ai.profiles.ModelProfile.supports_forced_tool_choice] and [`supports_forced_tool_choice_with_thinking`][pydantic_ai.profiles.ModelProfile.supports_forced_tool_choice_with_thinking], so it applies on every provider that serves the model: Claude Opus 5.5 rejects forcing on OpenRouter just as it does on the Anthropic API. Where forcing isn't available, an explicit `'required'` or list of tools raises a [`UserError`][pydantic_ai.exceptions.UserError], while forcing that Pydantic AI inferred itself, for example from an [output tool](output.md#tool-output), falls back to `'auto'`. On OpenRouter, explicitly requested thinking on an Anthropic model makes forcing unavailable, since OpenRouter would otherwise silently drop the reasoning. Thinking enabled by default alone does not add that restriction; the model's own forcing limits still apply. On OpenRouter routes other than Anthropic's that return a 400 for forcing while the model reasons, such as Qwen3.8 Flash, the error is a [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError], which [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] falls back on.

Some OpenAI-compatible APIs, such as Meta's Model API, accept only `tool_choice='auto'` and reject a forced choice with a 400 that names `tool_choice`, which `OpenAIChatModel` raises as a [`ModelFeatureUnsupportedError`][pydantic_ai.exceptions.ModelFeatureUnsupportedError] with `feature='tool_choice'`. When Pydantic AI forced the choice itself, for example to call an [output tool](output.md#tool-output) because the output type rules out text, the request is sent once more with `'auto'`, and the rest of the run's requests to that model are sent without forcing. That request may answer with text the output type doesn't allow: the run rejects it and asks the model again, so when you stream the run's events, discard any text that precedes a [`ModelResponseRejectedEvent`][pydantic_ai.messages.ModelResponseRejectedEvent]. An explicit forcing `tool_choice` from you still raises the error, which [`ModelFallback`](capabilities/model-fallback.md) and [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] fall back on, so the next model in the chain can force tool use.

### Prompt caching implications {#tool-choice-caching}

Restricting the available tool set via `tool_choice` can invalidate provider prompt caches because most provider APIs cache on the full tools array. Pydantic AI restricts the tool set in two ways:

- **API-level filtering** (cache-preserving): the full tools array is sent and the provider is told to only allow a subset. Used by OpenAI Responses and OpenAI Chat through `OpenAIProvider` (`allowed_tools`), Google (`allowed_function_names`), and Bedrock and Mistral when forcing a single tool.
- **Client-side filtering** (breaks cache): the tools array is trimmed before the request. Used when the provider API has no native filter for the given case.

The table below covers the cases where Pydantic AI must change the tools array client-side and therefore breaks cache:

| Provider | Cache-breaking case |
|----------|---------------------|
| Anthropic | `tool_choice` is a list of multiple tools, OR a single tool with extended thinking or on a model that doesn't support forcing |
| OpenAI Chat | Only where `openai_chat_supports_allowed_tools` is off, as for OpenAI-compatible providers other than [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider]: `tool_choice` is a list of multiple tools, OR a single tool on a model that doesn't support forcing. `OpenAIProvider` (including through a custom `base_url`) handles these cases natively with `allowed_tools`; a compatible server that rejects or ignores it opts out with `openai_chat_supports_allowed_tools=False` in the model's [profile](models/overview.md#models-and-providers) |
| Bedrock | `tool_choice` is a list of multiple tools, OR a single tool with extended thinking or on a model that doesn't support forcing, OR `'none'` while the history has no tool calls |
| Groq / HuggingFace | `tool_choice` is a list of multiple tools |
| Mistral | `tool_choice` is a list of multiple tools — the API can only force a single named tool |
| Cohere | `tool_choice` is a list (any size) — the API doesn't accept specific tool names |
| xAI | `tool_choice` is a list of multiple tools, OR a single tool on a model that doesn't support forcing |
| OpenAI Responses | On models before GPT-5.6, a `tool_choice` (list or `ToolOrOutput`) naming a tool that only the `additional_tools` item declares, such as one `load_capability` revealed or one that [appeared mid-run](#mid-run-tool-additions): that request declares it in `tools`, unless `openai_previous_response_id` or `openai_conversation_id` is set, in which case the API rejects the request (see [Tool Choice](#tool-choice)). `allowed_tools` handles every other case natively |
| Google | Never — `allowed_function_names` handles all cases natively |

If preserving cache hits matters, prefer providers/cases marked "Never", or use `ToolOrOutput` (which keeps the full set) instead of a restrictive list.

## Tool Execution, Retries, and Failures {#tool-retries}

When a tool is executed, its arguments (provided by the LLM) are first validated against the function's signature using Pydantic (with optional [validation context](output.md#validation-context)). If validation fails (e.g., due to incorrect types or missing required arguments), a `ValidationError` is raised, and the framework automatically answers the call with a [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] carrying the validation details and `outcome='retried'`. That result is sent back to the LLM on the provider's error channel, informing it of the error and allowing it to correct the parameters and retry the tool call.

Some models send an object or array argument as a string holding that JSON, like `{"group": "{\"name\": \"x\"}"}` for a `group` parameter typed as a model, or send the whole arguments as one JSON string. When the arguments as sent fail validation, a string that starts with `{` or `[` where the schema expects an object or array is decoded, and the arguments are validated again. If they pass, the tool runs with them and they replace the call's arguments in the message history, with the model's original arguments kept in the call's `provider_details['original_args']` when it came from a provider; if not, the original validation error goes back to the model as above. Arguments that validate as sent are never changed, including those of a tool that doesn't check its schema, like an MCP tool, which receives the string.

If a tool's own logic cannot produce a normal result, choose the exception based on what you want the model to do next:

- Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] when the model should try the tool call again with corrected arguments or a different approach.
- Raise [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] when the tool call should be reported to the model as a failed result, without consuming the tool's retry budget.

Any other exception propagates out of the agent run and is not sent back to the model.

### Requesting a Tool Retry

Raising `ModelRetry` answers the call with a [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] carrying the exception message and `outcome='retried'`. That result is sent back to the LLM so it can correct the tool call, choose another tool, or try a different approach.

```python
from pydantic_ai import ModelRetry


def my_flaky_tool(query: str) -> str:
    if query == 'bad':
        # Tell the LLM the query was bad and it should try again
        raise ModelRetry("The query 'bad' is not allowed. Please provide a different query.")
    # ... process query ...
    return 'Success!'
```

Both `ValidationError` and `ModelRetry` respect the configured retry limit — set per-tool via [`Tool(max_retries=N)`][pydantic_ai.tools.Tool] (or `@agent.tool(retries=N)`), per-toolset via [`FunctionToolset(max_retries=N)`][pydantic_ai.toolsets.FunctionToolset], or agent-wide via [`Agent(retries={'tools': N})`][pydantic_ai.agent.Agent.__init__], applied in that order of precedence. The agent-wide default can also be overridden per run via [`agent.run(retries={'tools': N})`][pydantic_ai.agent.Agent.run] (and `run_sync`/`run_stream`/`iter`, or for a block of runs via [`agent.override()`][pydantic_ai.agent.Agent.override]); a per-run value replaces the agent-wide default at the bottom of the precedence chain, so explicit per-tool and per-toolset limits still win. A bare `int` at these run-time call sites overrides both budgets (matching construction) — pass a dict such as `retries={'tools': N}` or `retries={'output': N}` to change just one.

Tool retries are tracked **per tool**: every function tool has its own counter, with no global 'tool call' budget shared across the run. When a tool raises `ModelRetry` or its arguments fail validation, only that tool's counter advances. Inside a tool function, [`ctx.max_retries`][pydantic_ai.tools.RunContext.max_retries] reflects that tool's enforcement limit and [`ctx.retry`][pydantic_ai.tools.RunContext.retry] is that tool's own counter. The tool's [`prepare`](#tool-prepare) function reads the same counter, also when its toolset is [prefixed](toolsets.md#prefixing-tool-names) or [renamed](toolsets.md#renaming-tools), unless `prepare` renames the tool itself (it then reads the counter for the name the tool would otherwise have) or another wrapper in the chain renames the tools too. When a tool exhausts its counter, the run raises [`ToolRetriesExceeded`][pydantic_ai.exceptions.ToolRetriesExceeded], a subclass of [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], with message `'Tool {name!r} exceeded max retries count of {N}. Consider raising the retry limit, or see the docs on tool retries: https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#tool-retries'`. User-provided toolsets inherit the agent-wide tool-retry default — or its per-run override — as their default when no per-toolset value is set.

### Which retry limit wins

Two independent budgets — the **tool** budget (per function/output tool) and the **output** budget (output validation) — each resolve through the same layered precedence. The first layer that sets a value wins; unset layers fall through to the next:

| Precedence (highest first) | How to set it | Budget it sets |
|----------------------------|---------------|----------------|
| 1. Per-tool limit | `@agent.tool(retries=N)` / [`Tool(max_retries=N)`][pydantic_ai.tools.Tool]; [`ToolOutput(max_retries=N)`][pydantic_ai.output.ToolOutput.max_retries] for an output tool | that one tool |
| 2. Per-toolset limit | [`FunctionToolset(max_retries=N)`][pydantic_ai.toolsets.FunctionToolset] or [`MCPToolset(max_retries=N)`][pydantic_ai.mcp.MCPToolset] | tools in that toolset |
| 3. Override block | [`agent.override(retries=...)`][pydantic_ai.agent.Agent.override] | tool and/or output |
| 4. Per-run argument | [`agent.run(retries=...)`][pydantic_ai.agent.Agent.run] (and `run_sync`/`run_stream`/`iter`) | tool and/or output |
| 5. Per-run spec | `agent.run(spec={'retries': ...})` | tool and/or output |
| 6. Agent-wide default | [`Agent(retries=...)`][pydantic_ai.agent.Agent.__init__] | tool and/or output |
| 7. Built-in default | — | `1` |

At layers 3–6, a bare `int` sets **both** budgets to that value, while an [`AgentRetries`][pydantic_ai.agent.AgentRetries] dict sets only the keys it names (`{'tools': N}`, `{'output': N}`, or both). Layers 3–5 override the agent-wide default (layer 6) but never a more specific per-tool (layer 1) or per-toolset (layer 2) limit.

### Reporting a Failed Tool Result {#tool-failed}

Not every tool failure is a correction request. When the call is complete but unsuccessful — the resource doesn't exist, the operation isn't supported, the upstream service returned a definitive error — you usually want the model to *see* the failed result and decide what to do next. Raise `ToolFailed` for this:

```python
from pathlib import Path

from pydantic_ai import ToolFailed


def read_file(path: str) -> str:
    file_path = Path(path)
    if not file_path.is_file():
        raise ToolFailed(f'File not found: {path}')
    return file_path.read_text(encoding='utf-8')
```

The exception message is recorded in message history as a [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] with `outcome='failed'`. Where the model API has a native error or failed-status field for tool results, Pydantic AI uses it. For APIs without a native error channel, the model-visible content is JSON-framed as `{"error": ...}` so the failure is still explicit. The failed outcome is preserved in Pydantic AI message history; protocol adapters may need their own carrier when that history is round-tripped, as described for [AG-UI](ui/ag-ui.md#preserving-failed-tool-outcomes). The call is traced as an error in telemetry.

Unlike `ModelRetry`, `ToolFailed` does **not** consume the per-tool retry budget; bounding repeated failures is the job of [`UsageLimits`][pydantic_ai.usage.UsageLimits] at the run level — specifically [`request_limit`][pydantic_ai.usage.UsageLimits.request_limit], since [`tool_calls_limit`][pydantic_ai.usage.UsageLimits.tool_calls_limit] only counts successful tool invocations.

Rule of thumb: raise `ModelRetry` when you want the model to try again with corrections; raise `ToolFailed` when the call is done and the result is a failure. For MCP server tool errors, the same choice is available as the [`tool_error_behavior`](mcp/client.md#tool-errors) configuration.

You can also raise `ModelRetry` or `ToolFailed` from tool validation and execution hooks. This is useful for converting third-party exceptions without repeating `try`/`except` in every tool; see [Error hooks](hooks.md#error-hooks) and [Tool execution hooks](hooks.md#tool-execution-hooks).

`ToolFailed` is handled for function tools, their `args_validator`, and tool validation or execution hooks. A tool that [Code Mode](harness/code-mode.md) calls from a snippet reports an uncaught `ToolFailed` the same way, as a failed `run_code` result. [Output functions](output.md#output-functions) and [output validators](output.md#output-validator-functions) use `ModelRetry` when the model should try again; there, `ToolFailed` is an ordinary exception that aborts the run unless an output-process error hook recovers from it.

### Tool Timeout

You can set a timeout for tool execution to prevent tools from running indefinitely. If a tool exceeds its timeout, it is treated as a retryable failure and the call is answered with a retried tool result (counting towards the retry limit).

```python
import asyncio

from pydantic_ai import Agent

# Set a default timeout for the agent's own tools
agent = Agent('test', tool_timeout=30)


@agent.tool_plain
async def slow_tool() -> str:
    """This tool will use the agent's default timeout (30 seconds)."""
    await asyncio.sleep(10)
    return 'Done'


@agent.tool_plain(timeout=5)
async def fast_tool() -> str:
    """This tool has its own timeout (5 seconds) that overrides the agent default."""
    await asyncio.sleep(1)
    return 'Done'
```

- **Agent-level timeout**: Set `tool_timeout` on the [`Agent`][pydantic_ai.agent.Agent] to apply a default timeout to the tools registered on it.
- **Per-tool timeout**: Set `timeout` on individual tools via [`@agent.tool`][pydantic_ai.agent.Agent.tool], [`@agent.tool_plain`][pydantic_ai.agent.Agent.tool_plain], or the [`Tool`][pydantic_ai.tools.Tool] dataclass. This overrides the agent-level default.

When a timeout occurs, the tool is treated as a retryable failure and the model receives a retried tool result with the message `"Timed out after {timeout} seconds."`. This counts towards the tool's retry limit just like validation errors or explicit [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] exceptions.

Both settings are enforced by [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset], which is what backs the agent's own tools. Tools served by an [MCP server](mcp/client.md), an [external toolset](deferred-tools.md), or a custom [`AbstractToolset`][pydantic_ai.toolsets.AbstractToolset] do not read them — bind those deadlines at the server or transport level instead. See [Timeouts](timeouts.md#bounding-how-long-a-step-takes) for how tool timeouts relate to the other deadlines in a run.

### Cancelling the Run from a Tool

A tool can abort the entire run by calling [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel] -- e.g. when it discovers that further work is pointless, or a stop signal reaches your application while a tool holds the `RunContext`. From outside the run, pass a [`CancellationToken`][pydantic_ai.CancellationToken] to any run method. The run requests cancellation of whatever is in flight and raises [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] to the caller. Async tool tasks executing [in parallel](#parallel-tool-calls-concurrency) are cancelled and drained, but Python cannot forcibly stop a synchronous tool's worker thread; cancellation may wait for the worker or let it finish in the background. Either way, its eventual result is discarded while any side effects remain. Tool calls that already completed keep their results in the message history, and a tool call that never produced a result is repaired automatically when that history is reused. Both cancellation surfaces require being in the same process as the run, so they do not cross a [durable execution](durable_execution/overview.md) serialization boundary such as a Temporal activity.

See [Cancelling a Run](agent.md#cancelling-a-run) for the full picture, including cancelling from outside the run and accessing the cancelled run's state.

### Custom Args Validator {#args-validator}

The `args_validator` parameter lets you define custom validation that runs after Pydantic schema validation but before the tool executes. This is useful for business logic validation, cross-field validation, or validating arguments before requesting [human approval](deferred-tools.md) for deferred tools.

The validator receives [`RunContext`][pydantic_ai.tools.RunContext] as its first argument, followed by the same parameters as the tool function. Return `None` on success, raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to ask the model to correct the arguments and try again, raise [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] to report a terminal failure the model should adapt to instead of retrying, or raise [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] / [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] to [defer the call](deferred-tools.md) (see below).

When the tool has positional-only or `*args` parameters, the validator can declare them the same way and is called the way the tool function is, unless it can take every argument by keyword (as through `**kwargs`). Then it gets them all by keyword, the `*args` one under its name.

```python {title="args_validator_approval.py"}
from pydantic_ai import Agent, DeferredToolRequests, ModelRetry, RunContext

agent = Agent('test', deps_type=int, output_type=[str, DeferredToolRequests])


def validate_sum_limit(ctx: RunContext[int], x: int, y: int) -> None:
    """Validate that the sum doesn't exceed the limit from deps."""
    if x + y > ctx.deps:
        raise ModelRetry(f'Sum of x and y must not exceed {ctx.deps}')


# Validation runs *before* approval is requested, so the model can
# fix bad args without bothering the user.
@agent.tool(requires_approval=True, args_validator=validate_sum_limit)
def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
    """Add two numbers (sum must not exceed the configured limit)."""
    return x + y


result = agent.run_sync('add 5 and 3', deps=100)
assert isinstance(result.output, DeferredToolRequests)
# The validated args are ready for the user to approve
print(result.output.validated_args[result.output.approvals[0].tool_call_id])
#> {'x': 0, 'y': 0}
```

_(This example is complete, it can be run "as is")_

When schema validation fails, or an `args_validator` raises `ModelRetry`, the error message is sent back to the LLM as a retried tool result and respects the tool's `retries` setting. When an `args_validator` raises `ToolFailed`, the model instead receives a failed tool result it should adapt to rather than retry, and the retry budget is left untouched. For [deferred tools](deferred-tools.md), validation runs at deferral time — only tool calls with valid arguments are deferred.

A validator can defer the call itself, just like the tool function can — and it's the better place to make that decision, since bad arguments are rejected before a human is asked to approve them. A validator that raises `ApprovalRequired` or `CallDeferred` doesn't consume the retry budget either: the arguments were valid, so the deferral is a deliberate decision rather than a failure. The tool function is not executed, and the call joins the run's other [deferred tool calls](deferred-tools.md): it's resolved inline by a [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler if you have one, or surfaced in the run's `DeferredToolRequests` output. Once the call is [approved](deferred-tools.md#human-in-the-loop-tool-approval), the validator runs again — this time with [`RunContext.tool_call_approved`][pydantic_ai.tools.RunContext.tool_call_approved] set to `True` — and the tool executes.

Here, an impossible amount is rejected outright while a large one is put in front of a human:

```python {title="args_validator_conditional_approval.py"}
from pydantic_ai import (
    Agent,
    ApprovalRequired,
    DeferredToolRequests,
    ModelMessage,
    ModelResponse,
    ModelRetry,
    RunContext,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

agent = Agent(deps_type=int, output_type=[str, DeferredToolRequests])


def validate_transfer(ctx: RunContext[int], amount: int) -> None:
    if amount > ctx.deps:
        raise ModelRetry(f'Amount must not exceed {ctx.deps}')  # (1)!
    if amount > 100 and not ctx.tool_call_approved:
        raise ApprovalRequired()  # (2)!


@agent.tool(args_validator=validate_transfer)
def transfer_funds(ctx: RunContext[int], amount: int) -> str:
    return f'Transferred {amount}'


def call_transfer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('transfer_funds', {'amount': 500})])
    return ModelResponse(parts=[TextPart('done')])


result = agent.run_sync('transfer 500', deps=1000, model=FunctionModel(call_transfer))
assert isinstance(result.output, DeferredToolRequests)
print(result.output.approvals[0].args)
#> {'amount': 500}
```

1. The model can fix an impossible amount itself, without a human ever seeing the call.
2. Only calls that made it past validation are put in front of a human.

_(This example is complete, it can be run "as is")_

The `args_validator` parameter is available on [`@agent.tool`][pydantic_ai.agent.Agent.tool], [`@agent.tool_plain`][pydantic_ai.agent.Agent.tool_plain], [`Tool`][pydantic_ai.tools.Tool], [`Tool.from_schema`][pydantic_ai.tools.Tool.from_schema], and [`FunctionToolset`][pydantic_ai.toolsets.function.FunctionToolset]. Validators can be sync or async functions.

Under [durable execution](durable_execution/overview.md), a tool with an `args_validator` gets a dedicated validation activity, step, or task wherever the engine wraps that toolset. The validator may perform I/O and can retry, fail, or defer the call. Tools without an `args_validator` schedule no extra durable unit.

The validation result is exposed via the `args_valid` field on [`FunctionToolCallEvent`][pydantic_ai.messages.FunctionToolCallEvent]. This reflects all validation — both schema validation and custom `args_validator` validation (if configured): `True` means all validation passed, `False` means validation failed, and `None` means validation was not performed (e.g. tool calls skipped due to the `'early'` end strategy, or deferred tool calls resolved without execution).

### Parallel tool calls & concurrency {#parallel-tool-calls-concurrency}

When a model returns multiple tool calls in one response, Pydantic AI schedules them concurrently using `asyncio.create_task`, executing them in the order the model emitted them.

To stop a specific tool from overlapping with other tools in the same run, mark it `sequential=True` — it acts as a barrier within that run: tools emitted before it finish first, it runs alone, and tools emitted after it start once it finishes.

```python {title="sequential_tool.py"}
from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

agent = Agent()

calls: list[str] = []


@agent.tool_plain
def fetch_record(record_id: int) -> str:
    calls.append(f'fetch_record({record_id})')
    return f'record-{record_id}'


@agent.tool_plain(sequential=True)
def write_to_database(record: str) -> str:
    calls.append(f'write_to_database({record!r})')
    return 'written'


def call_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:  # first request: ask for both tools at once
        return ModelResponse(
            parts=[
                ToolCallPart('fetch_record', {'record_id': 1}),
                ToolCallPart('write_to_database', {'record': 'data'}),
            ]
        )
    return ModelResponse(parts=[TextPart('done')])


result = agent.run_sync('store the record', model=FunctionModel(call_tools))
print(result.output)
#> done
# `write_to_database` waited for `fetch_record` to finish before running.
print(calls)
#> ['fetch_record(1)', "write_to_database('data')"]
```

You can pass the [`sequential`][pydantic_ai.tools.ToolDefinition.sequential] flag when registering any function tool, and the same barrier is available for [output tools](output.md#tool-output) via [`ToolOutput(sequential=True)`][pydantic_ai.output.ToolOutput] (see [Controlling output tool parallelism](output.md#controlling-output-tool-parallelism)). To run an entire run's tools serially regardless of which tools were called, wrap the run in the [`with agent.parallel_tool_call_execution_mode('sequential')`][pydantic_ai.agent.AbstractAgent.parallel_tool_call_execution_mode] context manager, or set `parallel_tool_calls=False` on the [model settings][pydantic_ai.settings.ModelSettings].

Async functions run on the event loop; sync functions run on worker threads. Prefer `async def` unless you're doing blocking I/O that has no non-blocking alternative, or CPU-bound work (like `numpy` or `scikit-learn`), so lightweight functions aren't offloaded to threads unnecessarily.

!!! warning "Sync tools run concurrently on worker threads"
    Because sync tools run on worker threads, keep two things in mind:

    - **Thread safety**: Parallel tool calls within one run and concurrent agent runs can call the same sync function (or different sync tools sharing state) at the same time. Your function, shared `deps`, and any libraries it calls must be thread-safe — especially on free-threaded Python. `sequential=True` only prevents overlap within a single run, not across concurrent runs.

        To use non-thread-safe code, guard calls with a `threading.Lock`. If a library also requires single-thread affinity, make the tool `async def` and dispatch just those library calls to a module-level [`ThreadPoolExecutor(max_workers=1)`][concurrent.futures.ThreadPoolExecutor] shared by all calls via `await asyncio.get_running_loop().run_in_executor(...)` (wrap the call with `contextvars.copy_context().run` if it also needs context variables).
    - **Context variables and asyncio**: Writes to a [`contextvars.ContextVar`][contextvars.ContextVar] don't propagate back out of the worker thread (which affects libraries like tracing and logging integrations), and asyncio APIs like `asyncio.get_running_loop()` fail because the worker thread has no event loop. Reading context variables still works. Make the tool `async def` if you need either.

    The same applies to any other sync function the agent runs for you, including [hooks](hooks.md), system prompt functions, output functions, and history processors.

#### Thread executor for long-running servers

By default, sync functions are offloaded to threads using [`anyio.to_thread.run_sync`][anyio.to_thread.run_sync], which creates ephemeral threads on demand. In long-running servers (e.g. FastAPI), these threads can accumulate under sustained traffic, leading to memory growth.

To control thread lifecycle, provide a bounded [`ThreadPoolExecutor`][concurrent.futures.ThreadPoolExecutor] using the [`UseThreadExecutor`][pydantic_ai.capabilities.UseThreadExecutor] capability (per-agent) or the [`Agent.using_thread_executor()`][pydantic_ai.agent.AbstractAgent.using_thread_executor] context manager (global):

```python
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from pydantic_ai import Agent
from pydantic_ai.capabilities import UseThreadExecutor

# Per-agent: pass as a capability
executor = ThreadPoolExecutor(max_workers=16, thread_name_prefix='agent-worker')
agent = Agent('{{ openai:medium }}', capabilities=[UseThreadExecutor(executor)])

# Global: wrap your server lifespan
@asynccontextmanager
async def lifespan(app):
    executor = ThreadPoolExecutor(max_workers=16)
    with Agent.using_thread_executor(executor):
        yield
    executor.shutdown(wait=True)
```

!!! note "Limiting tool executions"
    You can cap tool executions within a run using [`UsageLimits(tool_calls_limit=...)`](agent.md#usage-limits). The counter increments only after a successful tool invocation. Output tools (used for [structured output](output.md)) are not counted in the `tool_calls` metric.

#### Output Tool Calls

When a model produces a final result — an [output tool](output.md#tool-output) call, or structured [native](output.md#native-output)/[prompted](output.md#prompted-output) or [image](output.md#image-output) output — in parallel with other tools, the agent's [`end_strategy`][pydantic_ai.agent.Agent.end_strategy] parameter controls how these tool calls are executed.
The default `'graceful'` strategy ensures all function tools are executed even after a final result is found, while skipping remaining output tools. The `'exhaustive'` strategy goes further and also executes all output tools. Both are useful when tools have side effects (like logging, sending notifications, or updating metrics) that should always execute.

For more information on how `end_strategy` works with function tools, output tools, and non-tool output, see [Tool calls alongside a final result](output.md#parallel-output-tool-calls).

## Tool Search

Agents with many tools (e.g. [MCP servers](mcp/client.md) exposing dozens of endpoints) can spend a lot of input tokens on tool definitions before any work happens, and tool selection accuracy noticeably degrades past ~30–50 available tools. Marking tools for deferred loading hides them from the model's initial context; the model discovers hidden tools by keyword when it needs them.

For workflow *bundles* — instructions, tools, model settings, and hooks that travel together — see [on-demand capabilities](capabilities/on-demand.md), which build on the same machinery but disclose at the bundle level rather than the individual-tool level.

Reach for it when:

* the agent exposes ~10+ tools or more than ~10k tokens of tool definitions
* tools cover distinct domains (e.g. multiple MCP servers) and only a subset is relevant per request
* the toolset is growing and you want headroom

Skip it when you have a small, hot toolset where every tool is used most turns — deferring everything would just add a discovery round-trip for no benefit. As a rule of thumb, keep your handful of most-used tools eagerly loaded; defer the long tail.

To opt in, choose which tools are searchable in one place with [`ToolSearch(tools=...)`][pydantic_ai.capabilities.ToolSearch.tools], which takes `'all'`, a list of tool names, a metadata dict, or a callable (see [`ToolSelector`][pydantic_ai.tools.ToolSelector]):

```python {title="tool_search_select.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ToolSearch

# Every tool is searchable.
agent = Agent('{{ anthropic:medium }}', capabilities=[ToolSearch(tools='all')])

# Only these tools are searchable; the rest stay visible.
agent = Agent('{{ anthropic:medium }}', capabilities=[ToolSearch(tools=['crm_lookup', 'crm_update'])])

# Tools whose metadata contains `{'searchable': True}` are searchable.
agent = Agent('{{ anthropic:medium }}', capabilities=[ToolSearch(tools={'searchable': True})])
```

Output tools and the framework's own `search_tools` and `load_capability` tools are never made searchable. A bare `ToolSearch()` defers nothing: it only configures how search runs.

You can also set `defer_loading=True` on individual [`Tool`][pydantic_ai.tools.Tool] / [`@agent.tool`][pydantic_ai.agent.Agent.tool] / [`@agent.tool_plain`][pydantic_ai.agent.Agent.tool_plain] registrations, or use [`.defer_loading()`][pydantic_ai.toolsets.AbstractToolset.defer_loading] on a whole toolset (including [`MCPToolset`][pydantic_ai.mcp.MCPToolset]) — pass a list of tool names to hide specific ones, or `None` to hide all. These add up: a tool is deferred if any of them selects it.

Once deferred tools exist, search is handled by the auto-injected [`ToolSearch`][pydantic_ai.capabilities.ToolSearch] capability:

* **Native provider search** on supporting models (Anthropic Sonnet 4.5+, Opus 4.5+, Haiku 4.5+ via [BM25/regex](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool); OpenAI Responses on GPT-5.4+ except GPT-5.4 nano). Deferred tools are sent to the provider with `defer_loading` on the wire and the provider manages their visibility.
* **Custom callable** via [`ToolSearch(strategy=...)`][pydantic_ai.capabilities.ToolSearch] — a user-supplied search function. Executed on our side, but routed through the provider's client-executed native surface (Anthropic `tool_reference` blocks, OpenAI `execution='client'`) where supported so the model sees a tool-search call rather than a regular function tool.
* **Local fallback** on every other model: a `search_tools` function tool matches keywords against tool names and descriptions.

Pydantic AI prefers native search whenever available because the discovery exchange happens append-only (a `tool_search_call` + `tool_search_output` pair) while each tool's authored `defer_loading` value remains stable, so prompt caching is preserved across rounds. On the local fallback, revealed tools are tracked separately from their stable definitions and sent only once discovered.

Every searchable deferred tool remains in the search corpus for the whole run, including tools the model has already discovered. Repeating a search is safe and lets the model recover a tool after its earlier discovery is no longer visible, such as after [compaction](capabilities/compaction.md). With the default keyword strategy, undiscovered matches always rank ahead of already-available ones, so when `max_results` trims the list, an already-available tool never displaces an undiscovered match — it only fills leftover slots.

Toolsets that aggregate or wrap deferred definitions can check visibility with [`ctx.is_tool_available(tool_def)`][pydantic_ai.tools.RunContext.is_tool_available] inside `get_tools`. A definition is available when it is not deferred or its name has been revealed in history. Pass the definition the toolset is holding; the name form applies the same test to the current resolved [`ctx.tools`][pydantic_ai.tools.RunContext.tools] snapshot and is intended for model-request hooks and tool execution.

Tools gated as a bundle are covered by [on-demand capabilities](capabilities/on-demand.md); they are not part of the searchable corpus.

Each recorded reveal also surfaces as a [`ToolAvailabilityDeltaEvent`][pydantic_ai.messages.ToolAvailabilityDeltaEvent] in the agent event stream and as the corresponding persistent Vercel AI data chunk or AG-UI activity snapshot.

Provider adapters project each availability delta onto their supported history-based reveal mechanism. Anthropic declares each revealed definition in `tools` with `defer_loading=True` — up front in capability-only runs (no search surface can expose them), appended at reveal in mixed runs, which withhold capability-owned definitions until then — and references it from a native `tool_addition` block in the same request. OpenAI Responses carries a revealed definition in an appended `additional_tools` input item: a tool that was never declared travels in the item alone (on models before GPT-5.6, a request whose `tool_choice` names it declares it in `tools` instead and misses the cache, while with `openai_previous_response_id` or `openai_conversation_id` set it gets a 400; see [Tool Choice](#tool-choice)), while a tool already declared as a deferred `tools` entry keeps that entry and the item reveals it. Other models announce the newly available tools when their schemas are already visible, or receive a synthesized tool-search exchange when its result must reveal a withheld schema.

For the model to find tools well, give them descriptive names with consistent prefixes (`github_*`, `slack_*`, `mortgage_*`) and put the keywords a user might search for in the tool's description. A search returns a handful of matches at a time, so the model may iterate (search → discover → call → search again) — instructions can nudge it: "Search by topic when you don't see a tool you need."

```python {title="tool_search.py"}
from pydantic_ai import Agent

agent = Agent('{{ anthropic:medium }}')


@agent.tool_plain(defer_loading=True)
def mortgage_calculator(principal: float, rate: float, years: int) -> str:
    """Calculate monthly mortgage payment for a home loan."""
    monthly_rate = rate / 100 / 12
    n_payments = years * 12
    payment = principal * (monthly_rate * (1 + monthly_rate) ** n_payments) / ((1 + monthly_rate) ** n_payments - 1)
    return f'${payment:.2f}/month'
```

For MCP servers, use [`.defer_loading()`][pydantic_ai.toolsets.AbstractToolset.defer_loading] to hide all tools behind search:

```python {title="tool_search_mcp.py" lint="skip"}
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

mcp = MCPToolset('http://localhost:8000/mcp')
agent = Agent('{{ anthropic:medium }}', toolsets=[mcp.defer_loading()])
```

### Configuring `ToolSearch`

Pass an explicit [`ToolSearch`][pydantic_ai.capabilities.ToolSearch] capability to control the strategy or provide a custom search function:

```python {title="tool_search_custom.py"}
from collections.abc import Sequence

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import ToolSearch
from pydantic_ai.tools import ToolDefinition


def fuzzy_search(
    ctx: RunContext, queries: Sequence[str], tools: Sequence[ToolDefinition]
) -> list[str]:
    """Match tools whose name or description contains any query word."""
    needles = [n for q in queries for n in q.lower().split()]
    return [
        t.name
        for t in tools
        if any(n in t.name.lower() or n in (t.description or '').lower() for n in needles)
    ]


agent = Agent('{{ anthropic:medium }}', capabilities=[ToolSearch(strategy=fuzzy_search)])


@agent.tool_plain(defer_loading=True)
def mortgage_calculator(principal: float, rate: float, years: int) -> str:
    """Calculate monthly mortgage payment for a home loan."""
    monthly_rate = rate / 100 / 12
    n_payments = years * 12
    payment = principal * (monthly_rate * (1 + monthly_rate) ** n_payments) / ((1 + monthly_rate) ** n_payments - 1)
    return f'${payment:.2f}/month'
```

Available strategy values:

| `strategy` | Algorithm | Behavior |
|---|---|---|
| `None` (default) | Provider's native algorithm where available, else local keyword matching | Anthropic native BM25 on Sonnet 4.5+/Opus 4.5+/Haiku 4.5+ (native regex on the [legacy Bedrock client](models/anthropic.md#aws-bedrock)), OpenAI server-executed `tool_search` on GPT-5.4+ except GPT-5.4 nano, local keyword matching elsewhere. |
| `'keywords'` | Local keyword-overlap | The keyword algorithm runs on our side, but the wire shape adapts: client-executed native (Anthropic, OpenAI) where supported so the prompt cache stays warm, regular `search_tools` function tool elsewhere. |
| `'bm25'` / `'regex'` | Anthropic native | Server-executed by Anthropic. The request fails on other providers (OpenAI, Google, etc.) rather than silently substituting a different algorithm. |
| Callable `(ctx, queries, tools) -> names` | User-defined | Same execution-mode handling as `'keywords'`: client-executed native on supporting providers, local `search_tools` function tool elsewhere. |

The execution mode (server-executed, client-executed-native, or local fallback) is auto-derived from the chosen algorithm and the current provider — users don't pick it directly. Native execution is preferred whenever available because it keeps the model-facing tool list stable across discovery rounds, which preserves Anthropic and OpenAI prompt caching.

To force the local `keywords` algorithm on a provider that natively supports tool search, override [`ModelProfile.supported_native_tools`][pydantic_ai.profiles.ModelProfile.supported_native_tools] to exclude `ToolSearchTool` — the capability then falls through to the local `search_tools` function tool.

!!! note "Cross-provider history replay"
    A turn can run on one provider and the next on another (e.g. via [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] or by switching `model=` between runs). Discovered-tool state is preserved across the switch:

    * Local-shape `search_tools` history rendered onto a native-supporting provider (Anthropic, OpenAI) is promoted to the provider's native tool-search wire so the discovered tools' schemas get unlocked from `defer_loading=True` without forcing the model to re-search.
    * Native-shape `tool_search` history rendered onto another provider — whether or not the target has its own native tool search — is translated to the provider-agnostic `search_tools` exchange first, then rendered in the target's supported shape. Where the model's profile sets [`rejects_unpaired_tool_calls`][pydantic_ai.profiles.ModelProfile.rejects_unpaired_tool_calls], the translation pairs the calls with their results: a result whose ID names no earlier call, as in history OpenAI recorded with an output item's ID, is matched to the oldest call in its response still waiting for one, and a call whose result never arrived, as when Anthropic ends a response on a client tool call, gets the synthesized interrupted result described in [Making histories provider-valid](message-history.md#making-histories-provider-valid). The OpenAI provider and the Claude API's own Anthropic client set it, directly or through the [Pydantic AI Gateway](gateway.md); other endpoints get the history as translated, and one that rejects an unpaired tool call opts in with `profile={'rejects_unpaired_tool_calls': True}`. A provider's own native history retains its exact replay shape. The exception is the legacy [`AsyncAnthropicBedrock` client](models/anthropic.md#aws-bedrock), where recorded `bm25` calls replay as `regex` unless the run uses `ToolSearch(strategy='bm25')`.

#### Tool-availability history portability

Stored history can describe a tool becoming callable as either a model-driven search or an
application-driven availability change. Pydantic AI preserves that distinction when the history is
replayed against a different model:

| Stored representation | Anthropic with `tool_addition_mode='by_reference'` | Anthropic with `tool_addition_mode=None` | OpenAI Responses with native search and `tool_addition_mode='with_definitions'` | First-party OpenAI Responses without native search, `tool_addition_mode='with_definitions'` | OpenAI-compatible Responses with `tool_addition_mode=None` | Gemini (`tool_addition_mode=None`) | OpenAI Chat Completions (`tool_addition_mode=None`) |
|---|---|---|---|---|---|---|---|
| Local `search_tools` call and result | Native search | Native search | Native search | Local search + `additional_tools` | Local search | Local search | Local search |
| Anthropic native search | Native search | Native search | Native search | Local search + `additional_tools` | Local search | Local search | Local search |
| OpenAI native search | Native search | Native search | Native search | Local search + `additional_tools` | Local search | Local search | Local search |
| [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] | `tool_addition` | Native search | `additional_tools` | `additional_tools` | Announcement or local search | Announcement | Announcement |
| `search_tools` result with `metadata['discovered_tools']` | Native search | Native search | Native search | Local search | Local search | Local search | Local search |

Here, **native search** means a paired provider-native search call and result plus the native search
tool. Searchable deferred tools remain in the deferred corpus. **Local
search** means a paired `search_tools` function call and result plus the local search tool; the
revealed tool is present as an eager function tool — except on a `with_definitions` target, where a
structured search result additionally rides an `additional_tools` item and the revealed definition
travels there instead of occupying a `tools` entry (a plain-text legacy result, the last row, has no
structured discovery to carry, so it stays plain local search). For a capability-only corpus, a provider-native
availability change includes neither a search exchange nor a search tool. In a mixed corpus, the
search tool stays on the wire for the tools that remain searchable; an Anthropic capability tool is
appended as a deferred definition when its `tool_addition` is emitted.

A genuine search is evidence of what the model did: it chose a query and received matches. Rewriting
that exchange as `tool_addition` or `additional_tools` would incorrectly turn model-driven discovery
into application-driven control. Provider-native availability changes are therefore used only for
[`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart]. On targets without
that control primitive, a mid-conversation system instruction announces
`The following tool(s) are now available: {names}` when the schemas are already visible, naming only
identifier-shaped tool names (`[A-Za-z0-9_-]{1,64}`) and counting any others instead
(`{count} more tool(s) are now available`). A complete
local search exchange is synthesized only when its result must reveal a schema that is actually
withheld, so the tool does not remain locked behind `defer_loading`.

!!! note "Tool discovery and message history"
    Discovered tools are tracked in typed message parts — search call/result pairs and [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart]s. If a [history processor](message-history.md#processing-message-history) strips that evidence, the tools revert to hidden on the next request; see [Processing Message History](message-history.md#processing-message-history) for the preservation contract.

See [`ToolDefinition.defer_loading`][pydantic_ai.tools.ToolDefinition.defer_loading] and [Deferred Loading](toolsets.md#deferred-loading) for more details.

### Tool search and prompt caching {#tool-search-caching}

Prompt caching keys on a **stable prefix**: providers cache the longest unchanged run of tokens from the start of the request, in roughly the order tool definitions → system/instructions → message history. A change at any layer invalidates the cache for that layer and everything after it — so on most providers **changing, adding, removing, or reordering a tool definition invalidates the cache**, because tool definitions sit at the very front. A tool that [appears mid-run](#mid-run-tool-additions) is the exception on OpenAI Responses and Anthropic, which receive it outside `tools[]`.

Tool search works on **every model**, but it only *preserves* the cache where discovery leaves the tool definitions untouched: on models with native tool search — Anthropic Sonnet 4.5+, Opus 4.5+, and Haiku 4.5+, and OpenAI Responses on GPT-5.4+ except GPT-5.4 nano — and on first-party OpenAI Responses models without it, whose local fallback reveals each discovered tool in an `additional_tools` input item. There, discovery is [append-only](#tool-search) and the deferred tools never enter the prompt prefix, so an identical prefix is re-read from cache across discovery rounds. On every other model — including Google, older Anthropic models, OpenAI Chat Completions, and OpenAI-compatible Responses endpoints — the local `search_tools` fallback reveals a discovered tool by adding it to the tools array, which **invalidates the cached prefix from the tool definitions onward on each discovery turn** (on Google, a stable `system_instruction` sits ahead of the tool block and can still be reused — see [Related caching controls](#related-caching-controls) below).

!!! note "Why Gemini tool search never keeps the prefix warm"
    Native tool search preserves the cache by handing discovery off to a provider-side primitive that keeps the discovered tools out of the request prefix. Gemini's API exposes no such primitive — unlike Anthropic's `bm25`/`regex` tool search or OpenAI Responses' `tool_search` — so tool search on Gemini always falls back to the local `search_tools` function tool, which reveals each match by adding it to the tools array. Because Gemini caches on the request prefix and tool definitions sit at its front, every discovery turn that reveals a new tool invalidates the cache from the tool block onward. This is a missing-primitive limitation, not a version gate: with Anthropic and OpenAI a newer model *does* support native tool search, but no Gemini model does.

!!! note "Deferring saves context — it is not dynamic registration"
    With either strategy, every tool the model can ever reach must be **declared on the agent or toolset up front**. Deferring keeps unused definitions out of the model's context (and, natively, out of the cached prefix); it does not let you register a brand-new tool the agent was never configured with. Where a provider can append a tool declaration mid-conversation — OpenAI Responses' `additional_tools` item — a tool that was never in the request's `tools` block can still become callable without touching the prefix, because the declaration travels as an appended input item.

For [on-demand capabilities](capabilities/on-demand.md#on-demand-capabilities), loading a capability that reveals no new tool definitions — instructions or model settings only — preserves the cache on every provider, even without native tool search. Anthropic excludes deferred entries from its cache key, so a load appends the capability's tools as deferred entries outside the cached prefix. No Anthropic capability load introduces the deferred preamble midway through a run, and neither does a tool that [appears mid-run](#mid-run-tool-additions) without a load, such as one from a capability's dynamic toolset: a run with a deferred capability that has tools declares a [placeholder deferred tool](models/anthropic.md#deferred-tools-and-the-cache-prefix) from its first request, so the preamble is already in the prefix. First-party OpenAI Responses appends the reveal as an `additional_tools` input item without changing `tools[]`. Elsewhere the revealed tool enters the tool-definitions prefix, as does a native tool, and as does a deferred capability's `prepare_output_tools` hook, or its `prepare_tools` hook when it rewrites tools other than its own, on load. See [Cache implications](capabilities/on-demand.md#cache-implications) for the full breakdown.

#### Tools that appear mid-run {#mid-run-tool-additions}

A tool can also join a run without being searched for or loaded. It might be added to a [`FunctionToolset`](toolsets.md#function-toolset) from inside another tool, returned by a [dynamically built toolset](toolsets.md#dynamically-building-a-toolset), listed by an MCP server after it sends `notifications/tools/list_changed`, or let through by a [`prepare_tools`](#prepare-tools) function. Pydantic AI compares the immediately available function tools at each step with the ones the run started with, and records each new one in the message history as a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart]. A new tool with `defer_loading=True` isn't recorded: it joins the [tool search](#tool-search) corpus and is revealed when a search finds it. A recorded tool then reaches the model the same way a revealed deferred tool does:

| Provider | How the new tool arrives | Cache prefix |
|---|---|---|
| First-party OpenAI Responses (`OpenAIProvider`) | An `additional_tools` input item carrying its definition | **Stable**: `tools[]` is unchanged, except on models before GPT-5.6 for a request whose `tool_choice` names the new tool (see [Tool Choice](#tool-choice)) |
| Anthropic models with tool search (Sonnet 4.5+, Opus 4.5+, Haiku 4.5+) | A `defer_loading` declaration plus a `tool_addition` block (or a `tool_reference` result on models without mid-conversation tool changes) | **Stable** once the request already declares a deferred tool, which a run with a [deferred capability that has tools](models/anthropic.md#deferred-tools-and-the-cache-prefix) does from its first request. Otherwise, on some models (Claude Opus 4.8, for example) the first deferred declaration adds a one-time preamble, which moves the prefix on that request only |
| Everything else, including older Anthropic models, OpenAI-compatible Responses endpoints (Azure, OpenRouter, and so on), and OpenAI Chat Completions | Added to `tools[]`, plus a note in the conversation that it's now available | **Breaks** from the tool definitions onward on the request where it appears |

There is one exception: when nothing the model was already given is left to keep stable, because the run started with no plainly visible tools (text output and only deferred tools, say, or an MCP server with an empty list) or every tool it started with has since left, the tools present go into `tools[]` directly and aren't recorded as new. This also keeps a request from carrying only deferred tools, which Anthropic rejects.

The record lives in the message history, so a retried request or a later run over the same history doesn't announce the tool again. When [compaction](capabilities/compaction.md) summarizes the record away during the run, the tool is announced once more without changing `tools[]`. A later run that starts after the compaction no longer sees the record, so it declares the tool in `tools[]` from its first request, like any tool it starts with.

Only tools that appear within a single run are detected. A tool that's new to a later run over the same history, such as one unlocked after a [tool approval](deferred-tools.md#human-in-the-loop-tool-approval), is sent in `tools[]` from that run's first request. Tools whose definition changes under the same name are also sent as-is. Tools that leave are covered [next](#mid-run-tool-removals).

Under [durable execution](durable_execution/overview.md), drive mid-run changes from code that runs as part of the workflow, such as a `prepare_tools` function or a dynamically built toolset that reads run state. On Temporal, tools run in activities, which aren't re-executed when the workflow is replayed, so a tool that calls `add_function()` makes a change that replay won't reproduce.

For a genuinely open-ended tool universe, route everything through a single, stable tool. The harness [`CodeMode`](https://pydantic.dev/docs/ai/harness/code-mode/) capability collapses many tools into one `run_code` tool whose definition stays byte-stable; newly discovered tools are surfaced as callables inside the sandbox rather than as new tool schemas, keeping the tool-definitions prefix — and its cache — intact across discoveries.

#### Tools that leave mid-run {#mid-run-tool-removals}

A tool can also leave a run: a [`prepare_tools`](#prepare-tools) function or a tool's own `prepare` stops letting it through once it has done its job, a [dynamically built toolset](toolsets.md#dynamically-building-a-toolset) stops returning it, an MCP server stops listing it, or a `before_model_request` hook leaves it out of the request. When a function tool the model has been given is no longer among the step's tools, including when a later run over the same history doesn't define it, Pydantic AI records it in the message history in the `tools_removed` field of a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] on that step's request, the same way it records a tool that appears, and:

- **The model is told.** Every model gets a note appended to the conversation where the removal is recorded, "The following tool(s) are no longer available: ...", including those that receive new tools through a native channel, since none of them is used to express a removal yet ([#6985](https://github.com/pydantic/pydantic-ai/issues/6985)). Earlier messages aren't rewritten.
- **A call to it is refused.** A model that calls the tool anyway, from memory of the earlier conversation, gets a tool error saying it's no longer available, and the tool isn't run. Like other availability refusals, the first one doesn't count against the tool's [retries](#tool-retries).
- **Its definition leaves `tools[]`,** as it always has, which on every provider changes the tool definitions and so the cached prefix from that request on.

A tool that comes back later is a new tool again: it's recorded as added and reaches the model [the way any tool that appears mid-run does](#mid-run-tool-additions), and calls to it run again. A deferred tool that's still in the [tool search](#tool-search) corpus hasn't left. Unloading an [on-demand capability](capabilities/on-demand.md#unloading-from-code) records its tools as removed the same way.

A tool counts as given to the model if the message history shows it: a `ToolAvailabilityDeltaPart` or a [tool search](#tool-search) revealed it, or the model called it and got a result. A tool the current run sends in `tools[]` counts too. A tool that was only ever in an earlier run's `tools[]` leaves no trace, so a later run that doesn't define it records nothing. The record lives in the history, so a retry or a restart from any point of it records the same removals once, and keeps refusing calls until the tool is added again or a [compaction](capabilities/compaction.md) summarizes the record away.

!!! note "Passing a conversation to an agent with different tools"
    A hand-off to another agent, a router that runs a model with other tools, or a redeploy that dropped a tool records the tools the model had and no longer has, and tells the model. Handing the conversation back to an agent that has them adds them again, so the records alternate with each hand-off. A conversation whose tools don't change gets no record.

When the client holds the conversation, only a reveal it sends is discounted: the [UI adapters](ui/overview.md), through [`sanitize_messages`][pydantic_ai.messages.sanitize_messages], mark it, so it neither counts as given nor lifts a withdrawal. A call with a result counts whoever wrote it, so a client can make the model hear that a tool the agent doesn't define is gone, named only if the name is a plain identifier. A removal isn't sent to the client, so each later turn over a client-held history records and announces it again; see [Tool visibility](ui/overview.md#tool-visibility).

Under a capability that moves the agent's tools behind a tool of its own, such as [Code Mode](harness/code-mode.md), [IPython Code Mode](harness/ipython-code-mode.md) or the [Tool Bridge](harness/tool-bridge.md), loaded or deferred, no removal is recorded and an earlier withdrawal of a tool it still defines isn't enforced: a tool it moved leaves the tools the model is sent without leaving the run, so a call to a tool that really left is refused as an unknown tool.

#### Seeing it in a trace

With native tool search the deferred catalog never enters the cached prefix, so an identical request prefix is re-read from cache on the next turn — `cache_read_tokens` stays warm even as the model discovers new tools:

/// public-trace | https://logfire-us.pydantic.dev/public-trace/243f9aa5-dd9d-4de4-a36a-5818611892f1?spanId=28a1621e429ce027
    title: 'Anthropic: cached tool + system prefix re-read from cache, with deferred tools declared'
///

Change a single tool definition, and the whole prefix is re-created instead — the [same request with one tool's description edited](https://logfire-us.pydantic.dev/public-trace/c3205dc9-6251-40fa-9d0a-ed647be9ba30?spanId=38ef4635ecaf3e0b) records no cache read.

#### Related caching controls

- Restricting the *active* tools with [`tool_choice`](#tool-choice) can also invalidate the cache when Pydantic AI has to trim the array client-side — see [Prompt caching implications](#tool-choice-caching) for the per-provider breakdown and the cache-preserving alternatives (`allowed_tools`, `allowed_function_names`, `ToolOrOutput`).
- To place explicit cache breakpoints on messages, use [`CachePoint`][pydantic_ai.messages.CachePoint] (honored by Anthropic, Bedrock, and OpenRouter). Anthropic's tool, system, and instruction caching settings are documented under [Anthropic prompt caching](models/anthropic.md#prompt-caching).
- On providers that cache tool definitions at the front of the prefix — Anthropic, OpenAI, and xAI — editing a single tool's description invalidates the cached prefix. Google's *implicit* cache is prefix-based on a different layout (its `system_instruction` is a separate field ahead of the tool block), so a large stable system instruction can keep cache hits even when the tool list changes; an explicit [`CachedContent`](models/google.md) instead fixes the tools as an immutable part of the cache by construction.

## Typed Tool Parts {#typed-tool-parts}

A tool's name is chosen by whoever wrote or configured it, and can be renamed or prefixed (for example by [`PrefixTools`][pydantic_ai.capabilities.PrefixTools]), so code that needs to recognize a particular tool should not compare names. Instead, a tool can declare what it is with a [`ToolKind`][pydantic_ai.messages.ToolKind]. Its call and return parts carry the kind's [`id`][pydantic_ai.messages.ToolKind.id] as their [`tool_kind`][pydantic_ai.messages.BaseToolCallPart.tool_kind] and are promoted to typed subclasses of [`ToolCallPart`][pydantic_ai.messages.ToolCallPart] and [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart]. A hook or history processor can then match the tool with `isinstance`, whatever it is called. Core's tool search and deferred-capability tools work this way: [`ToolSearchCallPart`][pydantic_ai.messages.ToolSearchCallPart] and [`LoadCapabilityReturnPart`][pydantic_ai.messages.LoadCapabilityReturnPart] are examples.

A kind has a namespace and a name, and optionally the shapes of the tool's arguments (`args`) and result (`content`), typically `TypedDict`s. Its id is `'{namespace}.{name}'`: the namespace keeps kinds from different packages apart, which matters because the id is stored in every message history. Typed parts are registered for a kind with the `kind` class argument, the way [capability events](capabilities/overview.md#capability-events) are defined, and need no `@dataclass` decorator. Their base class is parameterized with the kind's shape, which types their `typed_args` and `typed_content`. A tool then declares its kind with `tool_kind`, here on [`@agent.tool_plain`][pydantic_ai.agent.Agent.tool_plain]:

```python {title="typed_tool_part.py"}
from typing_extensions import TypedDict

from pydantic_ai import Agent, ToolKind
from pydantic_ai.messages import ToolCallPart, ToolReturnPart


class LookupArgs(TypedDict):
    sku: str


class LookupResult(TypedDict):
    in_stock: bool


lookup = ToolKind('inventory', 'lookup', args=LookupArgs, content=LookupResult)


class LookupCallPart(ToolCallPart[LookupArgs], kind=lookup):
    pass


class LookupReturnPart(ToolReturnPart[LookupResult], kind=lookup):
    pass


agent = Agent('test')


@agent.tool_plain(tool_kind=lookup)
def check_stock(args: LookupArgs) -> LookupResult:
    return {'in_stock': args['sku'].startswith('A')}


result = agent.run_sync('Is A-1 in stock?')
call = result.all_messages()[1].parts[0]
tool_return = result.all_messages()[2].parts[0]
assert isinstance(call, LookupCallPart) and isinstance(tool_return, LookupReturnPart)
print(call.tool_kind)
#> inventory.lookup
print(call.typed_args)
#> {'sku': 'a'}
print(tool_return.typed_content)
#> {'in_stock': False}
```

A tool function can take the kind's arguments as its one parameter, as `check_stock` does: the model still sees the shape's fields (here `sku`) as the tool's parameters, and the function receives them validated as one `LookupArgs`. It can also take them as separate parameters, as in `def check_stock(sku: str) -> LookupResult`. Given a `ToolKind`, the tool decorators make type checkers check the function's return type against the kind's `content`. Type checkers can't tell a single parameter of the wrong shape from a function with separate parameters, so the parameters are checked when the agent collects its tools (see below).

`typed_args` returns the arguments validated against the kind's `args`, or `None` while they are still streaming in or if they don't validate. `args` itself keeps the base type, as it may still hold the raw JSON string. Likewise, `typed_content` returns the content validated against the kind's `content`, or `None` if it doesn't fit. `content` itself is kept as it was sent, even when it's a JSON string, so a stored history and what's sent back to the model don't change. A part is only promoted when its arguments, once they are a dictionary, fit the shape; a return part only when its [`outcome`][pydantic_ai.messages.BaseToolReturnPart.outcome] is `'success'` and its content fits, as the content of any other return is an error rather than the typed result. A kind doesn't have to declare a shape: without one, any arguments or content are promoted, and the typed part's base class is left unparameterized. A base class parameterized with a different shape than the kind's is an error, both for type checkers and when the class is defined.

Any part whose kind has a typed part is promoted as soon as its [`ModelResponse`][pydantic_ai.messages.ModelResponse] or [`ModelRequest`][pydantic_ai.messages.ModelRequest] is built, whether by a model, by loading a stored history, or by hand, so `ModelResponse(parts=[ToolCallPart('lookup_v2', {'sku': 'A-1'}, tool_kind='inventory.lookup')]).parts[0]` is a `LookupCallPart` too. This applies to core's own kinds (`'tool-search'`, `'capability-load'`) as well. Under [Temporal](harness/temporal.md), whose workflow sandbox re-imports your modules, a part promoted in workflow code is an instance of the class workflow code imported, so the same `isinstance` checks work there too.

A tool declares its kind with the `tool_kind` argument of [`Tool`][pydantic_ai.tools.Tool] and the tool decorators, or by setting [`ToolDefinition.tool_kind`][pydantic_ai.tools.ToolDefinition.tool_kind], for example in a toolset's `get_tools` or a [`prepare`](#tool-prepare) function. Either takes the `ToolKind` or its id. When a run collects its tools, it raises [`UserError`][pydantic_ai.exceptions.UserError] for a kind that isn't defined, so the module defining it must be imported; a stored `ToolDefinition` with such a kind (for example in durable execution history) still loads. It also raises `UserError` when the tool's parameters don't fit the kind's `args`, or its return type doesn't fit the kind's `content`: every field the shape requires must be a required field of the tool's, and where both give a field a JSON type, those types must overlap. A return type that can't be compared field by field, such as a union, is accepted. This is a sanity check rather than full JSON Schema comparison.

A kind can also declare, with `metadata=`, the shape of the `metadata` its tool returns through [`ToolReturn`][pydantic_ai.messages.ToolReturn]. Metadata stays in the message history for your code and is never sent to the model. The typed return part then takes both shapes, as in `ToolReturnPart[LookupResult, LookupMetadata]`. Its [`typed_metadata`][pydantic_ai.messages.BaseToolReturnPart.typed_metadata] returns the validated metadata, or `None` if the metadata doesn't fit the shape. A result whose content fits is still promoted when its metadata is missing.

A typed subclass may only add properties; adding a field of its own raises `UserError` when the class is defined. That restriction lets a part fall back to its base class without losing anything. A history recorded with a kind that the current process doesn't define (because the defining module isn't imported, or was removed) still loads: the part stays a plain `ToolCallPart` / `ToolReturnPart` that keeps its `tool_kind`, and becomes the typed part again wherever the kind is defined.

### Superseding a tool by kind {#unless-tool-kind}

A capability sometimes offers its own tool for something a more general tool on the agent can also do, such as a tool that reads the notes it keeps in the workspace when the agent can read files anyway. Setting [`ToolDefinition.unless_tool_kind`][pydantic_ai.tools.ToolDefinition.unless_tool_kind] to a kind makes the tool step aside whenever another tool in the run step has that kind, whatever that tool is called. It's the counterpart of [`unless_native`][pydantic_ai.tools.ToolDefinition.unless_native], which does the same for a native tool the model supports.

Instructions and tool results that mention such a tool shouldn't hard-code its name either. [`RunContext.tool_name_for_kind`][pydantic_ai.tools.RunContext.tool_name_for_kind] returns the name of the tool with a kind in the current step, including any prefix, or `None` when there is none:

```python {title="unless_tool_kind.py"}
from dataclasses import replace

from pydantic_ai import Agent, AgentRunResult, ModelRequest, RunContext, Tool, ToolKind
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset

file_read = ToolKind('workspace', 'file_read')


def read_file(path: str) -> str:
    """Read a file in the workspace."""
    return f'contents of {path}'


def read_notes() -> str:
    """Read the notes kept in `notes.md`."""
    return 'notes'


def unless_file_reader(ctx: RunContext, tool_def: ToolDefinition) -> ToolDefinition:
    return replace(tool_def, unless_tool_kind=file_read)


agent = Agent('test', tools=[Tool(read_notes, prepare=unless_file_reader)])


@agent.instructions
def notes_instructions(ctx: RunContext) -> str:
    if reader := ctx.tool_name_for_kind(file_read):
        return f'Your notes are in `notes.md`. Read them with `{reader}`.'
    return 'Read your notes with `read_notes`.'


def sent_instructions(result: AgentRunResult[str]) -> str | None:
    request = result.all_messages()[0]
    assert isinstance(request, ModelRequest)
    return request.instructions


result = agent.run_sync('What do my notes say?')
print(sent_instructions(result))
#> Read your notes with `read_notes`.
print(result.output)
#> {"read_notes":"notes"}

file_tools = FunctionToolset([Tool(read_file, tool_kind=file_read)])
result = agent.run_sync('What do my notes say?', toolsets=[file_tools])
print(sent_instructions(result))
#> Your notes are in `notes.md`. Read them with `read_file`.
print(result.output)
#> {"read_file":"contents of a"}
```

The decision is made when the run step's tools are collected, after any [`prepare_tools`](#prepare-tools) function, so a tool left out is neither sent to the model nor callable, and `tool_name_for_kind` doesn't return it. A tool hidden by [deferred loading](#tool-search) counts as present: the answer, and instructions built from it, stay the same when that tool is revealed, which keeps the prompt cacheable. A tool is only left out in favor of a tool that stays, so if a third tool supersedes the general one, the capability's tool comes back. When tools would each be left out in favor of the other, the one of them listed first in the step's tools stays and every tool whose kind it names steps aside. Some cycles can't meet every rule at once (A unless B, B unless C, C unless A). A tool is still never left out unless a tool it names stays, so in such a cycle a tool can stay beside one whose kind it names; the result is the same for the same tools in the same order. Unlike `tool_kind`, `unless_tool_kind` doesn't need the kind to be defined: only ids are compared, so a capability can step aside for another package's tool by its kind id without importing that package, and a kind no tool has means there is nothing to step aside for.

When several tools have the kind, `tool_name_for_kind` returns the first in the order of [`RunContext.tools`][pydantic_ai.tools.RunContext.tools], which is the order the step's toolsets list them in, and which you can iterate to see them all. Instruction functions, model request hooks and tools see the current step's tools, including a tool running in a Temporal activity, which answers from a snapshot of the step's tools taken when the activity was dispatched. A toolset's `get_tools` and `prepare_tools` functions run while those are still being collected, so there it answers from the previous step.

A model adapter sometimes needs the tools of a kind that the model can call on the current request. [`ModelRequestParameters.available_tool_names_for_kind`][pydantic_ai.models.ModelRequestParameters.available_tool_names_for_kind] returns their names. It leaves out a tool with `defer_loading=True` until the message history reveals it.

## See Also

- [Function Tools](tools.md) - Basic tool concepts and registration
- [Toolsets](toolsets.md) - Managing collections of tools
- [Deferred Tools](deferred-tools.md) - Tools requiring approval or external execution
- [Third-Party Tools](third-party-tools.md) - Integrations with external tool libraries
