# Computer Use

`ComputerUse` lets your agent use a desktop. It adds one tool, `computer`, that the model calls with mouse and keyboard
actions. The actions run on the screen of the run's [workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/), and the tool returns a screenshot of
the result.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/computer_use/)

```mermaid
flowchart TB
    accTitle: Computer Use: control a workspace desktop through the computer tool
    accDescr: The model sends mouse and keyboard actions to the computer tool provided by ComputerUse, which exposes either the provider's native computer use tool or a function tool. ComputerUse runs the actions on the workspace display, such as DockerContainer(desktop=True), captures a PNG screenshot, and returns that screenshot to the model.
    model(["model"])
    cap["ComputerUse()<br/>computer tool<br/>native or function"]:::capability
    display["workspace display<br/>e.g. DockerContainer(desktop=True)"]:::external
    model -->|"mouse and keyboard<br/>actions"| cap
    cap -->|"act()"| display
    display -->|"PNG screenshot"| cap
    cap -->|"screenshot result"| model
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Get started

uv:

```bash
uv add "pydantic-ai-harness[anthropic]"
```

pip:

```bash
pip install "pydantic-ai-harness[anthropic]"
```

Use your model provider's extra instead of `anthropic`. Set `ANTHROPIC_API_KEY`, and have Docker running.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import ComputerUse, DockerContainer

agent = Agent('anthropic:claude-sonnet-5-5', capabilities=[DockerContainer(desktop=True), ComputerUse()])

result = agent.run_sync('Open Firefox and find the current Python release on python.org.')
print(result.output)
```

The first run builds a desktop image with Firefox, which takes a few minutes. The agent then looks at the screen,
clicks and types until it has the answer, and prints it. The container keeps running afterwards; to remove it, see
[Clean up](../docker_container/#clean-up).

## Models

The model must accept images. On the models listed under [OpenAI](https://pydantic.dev/docs/ai/models/openai/#computer-use), [Anthropic](https://pydantic.dev/docs/ai/models/anthropic/#computer-use) and [Google](https://pydantic.dev/docs/ai/models/google/#computer-use), it gets its provider's own computer use
tool. Every other model, and any model with `ComputerUse(native=False)`, gets `computer` as a regular function
tool.

## Sandboxes

| Sandbox | Turn on its screen |
|---|---|
| Docker | [`DockerContainer(desktop=True)`](../docker_container/#give-the-agent-a-desktop) |
| boxd | [`BoxdSandbox(desktop=True)`](../boxd_sandbox/#give-the-agent-a-desktop) |
| BoxLite | [`BoxLiteSandbox(desktop=True)`](../boxlite_sandbox/#give-the-agent-a-desktop) |
| Daytona | [`DaytonaSandbox(desktop=True)`](../daytona_sandbox/#give-the-agent-a-desktop) |
| E2B | [`E2BSandbox(desktop=True)`](../e2b_sandbox/#give-the-agent-a-desktop) |
| Fly.io Sprites | [`SpritesSandbox(desktop=True)`](../sprites_sandbox/#give-the-agent-a-desktop) |
| Kubernetes | [`KubernetesSandbox(warm_pool=..., desktop=True)`](../kubernetes_sandbox/#give-the-agent-a-desktop) |
| Modal | [`ModalSandbox(desktop=True)`](../modal_sandbox/#give-the-agent-a-desktop) |
| OpenSandbox | [`OpenSandbox(image=..., desktop=True)`](../opensandbox_sandbox/#give-the-agent-a-desktop) |
| Render | [`RenderSandbox(desktop=True)`](../render_sandbox/#give-the-agent-a-desktop) |
| smolvm | [`SmolSandbox(desktop=True)`](../smol_sandbox/#give-the-agent-a-desktop) |

For any other workspace, see [Your own display](#your-own-display).

### What the display needs

[Daytona](../daytona_sandbox/#give-the-agent-a-desktop) and [boxd](../boxd_sandbox/#give-the-agent-a-desktop) start their own
desktops. Every other sandbox above needs these programs:

- Xvfb, unless an X server is already running
- `xdotool`
- `xwininfo` (Debian's `x11-utils`)
- `scrot`
- `setsid`
- `fluxbox`, `tint2` and `xterm`, for the windows, the panel and its terminal, on every sandbox but
  [E2B](../e2b_sandbox/#give-the-agent-a-desktop), which uses its template's XFCE desktop (`startxfce4`) instead

The first use of the display installs any that are missing with `apt-get`, as root or with passwordless `sudo`. Add
them to your image so the first use doesn't wait for the install. If one of the first five can't be installed, the run
ends with a `WorkspaceUnavailableError` naming what's missing. Without the last three, the screen works without the
panel. To give the agent a browser, install one in your image, such as `firefox-esr`.

Drags move the pointer in steps with short pauses, so a web page's drag-and-drop sees them. Now and then a
page still misses one.

## Safety

The model controls a real screen, and anything it clicks or types happens. Run it in a sandbox that holds only what
the task needs. To approve each call that does more than look at the screen, raise `ApprovalRequired` from a
[`before_tool_execute` hook](https://pydantic.dev/docs/ai/core-concepts/hooks/):

```python {title="computer_use_ask_before_acting.py"}
from pydantic_ai import ApprovalRequired
from pydantic_ai.capabilities import Hooks
from pydantic_ai.computer_use import COMPUTER_KIND

hooks = Hooks()


@hooks.on.before_tool_execute
async def ask_before_acting(ctx, *, call, tool_def, args):
    looking = {'screenshot', 'zoom', 'wait', 'cursor_position'}
    if tool_def.tool_kind == COMPUTER_KIND.id and not ctx.tool_call_approved:
        if any(action.type not in looking for action in args['actions']):
            raise ApprovalRequired
    return args
```

Gemini can flag an action for a person to approve. `ComputerUse` then asks for approval itself, after your hooks run,
so no hook can skip it. If your own hook already asked and the call was approved, that approval counts.
A Gemini agent without a way to resolve the approval fails at the first flagged action; see
[Google](https://pydantic.dev/docs/ai/models/google/#actions-that-need-approval) for the handler to add.

> [!WARNING]
> An [`ApprovalReviewer`](https://pydantic.dev/docs/ai/harness/approval-reviewer/) whose `tools` include `computer`
> (true for the default `'all'`) also answers approvals Gemini flagged for a person. If its model approves, Gemini is
> told the action was confirmed even though no person saw it. On Gemini, give the `ApprovalReviewer` a `tools` list that
> excludes `computer`, so flagged actions still reach a person.

A read-only workspace gets no `computer` tool, since actions on the screen can change anything the workspace holds.

## Events

`ComputerUse` emits two [capability events](https://pydantic.dev/docs/ai/capabilities/overview/#capability-events) in
the `computer_use` namespace so your app can follow the screen. Each event's `tool_call_id` names its `computer` call.

- `ActionsPerformedEvent`: a call finished with a screenshot.
  `result` is the call's [`ComputerResult`](https://pydantic.dev/docs/ai/api/pydantic-ai/computer_use/#pydantic_ai.computer_use.ComputerResult).
- `DisplayRestartedEvent`: the display restarted and open windows are gone. Emitted just before `ActionsPerformedEvent`
  when the result sets `display_restarted` (the call that restarted the display, or the next succeeding call on the same
  backend object). The model isn't told; it sees the new screen in the screenshot.

Every sandbox above except boxd reports restarts; custom displays don't. Because the pending restart lives on the
backend object, durable runs (fresh backend per step) report only restarts during a succeeding `computer` call, not
those from a shell command or failed attempt. Daytona also requires the same backend object to have seen the desktop
running, so durable runs report only restarts during a `computer` call. An image built from a snapshot of an X11 sandbox
whose display already ran reports a restart on its first call.

## Durable execution

Use `TemporalDurability` or `PrefectDurability`; the deprecated `TemporalAgent`, `PrefectAgent` and `DBOSAgent` can't
run `ComputerUse`. Each `computer` call is one [durable](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/) step, and a step cut off
before it was recorded can run again. On Temporal, set these on `TemporalDurability`:

- `activity_config=ActivityConfig(start_to_close_timeout=..., retry_policy=RetryPolicy(maximum_attempts=1))`: a
  timeout longer than your longest call (the default is 60 seconds), and one attempt so a call never runs twice (the
  default retries without limit).
- `model_activity_config=ActivityConfig(retry_policy=RetryPolicy())`, and `toolset_activity_config` for other tools:
  this gives them back the retries the line above takes away.
- [External storage](https://pydantic.dev/docs/ai/harness/temporal/#large-payloads): after a few steps, the screenshots pass
  Temporal's 2 MB payload limit.

## Your own display

To give your own workspace backend a screen, implement
`SupportsDisplay`: a `display` property that returns the same
`Display` every time, or `None` for no screen, without doing I/O. A
`Display` has `display_size()`, `screenshot()`, which returns PNG bytes, and `act()`, which runs one
`DisplayAction`. Positions are in screenshot pixels. Raise
`UnsupportedActionError` for an action it can't do exactly.
For the `zoom` and `cursor_position` actions, also implement
`SupportsZoom` and
`SupportsCursorPosition`. See the
[API reference](#api-reference).

## Errors and limits

- If the workspace is gone, for example because its sandbox was deleted, the run ends with
  [`WorkspaceUnavailableError`](https://pydantic.dev/docs/ai/api/pydantic-ai/workspaces/#pydantic_ai.workspaces.WorkspaceUnavailableError).
- Each `computer` call takes one model request, so a long task can reach the default `request_limit` of 50. To allow
  more, pass higher [`UsageLimits`](https://pydantic.dev/docs/ai/api/pydantic-ai/usage/#pydantic_ai.usage.UsageLimits).
- Every request sends all the earlier screenshots again. They are the main cost, which `ComputerUse` lowers by turning
  on prompt caching, and a long run can reach a provider's image limit: Claude refuses a request with more than 100
  images on its models with a 200k-token context.
- A 1280x800 screen suits every model. A larger one costs more tokens per screenshot.
- On Claude, a screenshot over the model's image size limit fails the request or makes clicks miss; see
  [Anthropic](https://pydantic.dev/docs/ai/models/anthropic/#computer-use).
- If the screen changes size, a call that gives positions is refused until the model takes a new screenshot.
- When one `computer` call in a model response fails, the response's later `computer` calls don't run, and the model
  is told so.
- A drag must finish within one run, approvals included: when a run ends, or `ComputerUse` is unloaded, held mouse buttons are released.
- A run that has a shell tool is told how to start programs from it, in an append-mode instruction block, so a
  shell that joins mid-run arrives as a change and the instructions the conversation started with stay the same.
  Every `ComputerUse` run's history therefore holds an
  [`InstructionBaselinePart`](https://pydantic.dev/docs/ai/api/pydantic-ai/messages/#pydantic_ai.messages.InstructionBaselinePart),
  as a [`LabelCrossModelHistory`](https://pydantic.dev/docs/ai/harness/label-cross-model-history/) run's does: code
  that calls [`Model.compact_messages`](https://pydantic.dev/docs/ai/api/pydantic-ai/models/#pydantic_ai.models.Model.compact_messages)
  directly should pass it
  [`model.prepare_messages(...)`](https://pydantic.dev/docs/ai/api/pydantic-ai/models/#pydantic_ai.models.Model.prepare_messages)
  first.

## Telemetry

Core's tool-call spans record each `computer` call. `ComputerUse` adds one span of its own, for starting the display.

- **Events.** `ActionsPerformedEvent` and `DisplayRestartedEvent`, in the `computer_use` namespace, as listed under [Events](#events). They are sent from workflow code, so a retried durable step doesn't send them twice.
- **`computer_use display start`** (span). The first use starts the display (Xvfb) and installs missing packages with `apt-get`, which can take minutes, usually while the tool is prepared, outside any tool call. The span covers that start, and a restart after the display was lost, on a sandbox backend's display. `pydantic_ai.computer_use.display_restarted` is `true` when the start replaced a display that ran before, so the windows open on it are gone. A failed start marks the span as an error, with `error.type` set to the exception's class. It records no content. A backend object checks for the display on its first use, so a durable run, whose steps each get their own backend, opens one span per durable step that uses the screen; when the display already runs, that check is quick and `display_restarted` is `false`. A start that a shell command causes is inside that command's span instead, and a display of your own that doesn't build on the harness's display starter records nothing.
- **Logging.** If releasing a pressed mouse button at the end of a run fails, a warning is logged through `logging`.

## API reference

::: pydantic_ai_harness.computer_use.ComputerUse

::: pydantic_ai_harness.computer_use.ActionsPerformedEvent

::: pydantic_ai_harness.computer_use.DisplayRestartedEvent

::: pydantic_ai_harness.computer_use.Display

::: pydantic_ai_harness.computer_use.SupportsDisplay

::: pydantic_ai_harness.computer_use.SupportsZoom

::: pydantic_ai_harness.computer_use.SupportsCursorPosition

::: pydantic_ai_harness.computer_use.DisplayAction

::: pydantic_ai_harness.computer_use.UnsupportedActionError
