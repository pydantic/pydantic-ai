# Writing Pax plugins

How to write a Pax plugin: what it declares, what its `PluginHost` reaches, and how to test it.
Installing, enabling, and the built-in plugins are in [PLUGINS.md](../PLUGINS.md).

## The first plugin: give the agent web search

Pydantic AI Harness ships capabilities that are plugins as they are. `ExaSearch`
adds `web_search` and `get_page` tools backed by [Exa](https://exa.ai). Install
the extra and set the key, then add the class by name. (For search without a
key, enable the built-in [`web_search`](../PLUGINS.md#web_search-keyless-web-search-through-keenable)
instead; its tools have the same names, so use one or the other.)

```sh
pip install 'pydantic-ai-harness[exa]'
export EXA_API_KEY=...
```

With `uv tool`, extra packages installed using `--with` must be added again after
`/update now`. See [Updating](reference.md#updating) for how Pax installs updates.

```text
/plugins add exa pydantic_ai_harness.exa:ExaSearch '{"max_results": 8}'
```

The JSON is passed to the constructor, so any keyword `ExaSearch` accepts that
JSON can express works here; an option that takes a Python object, like
`client`, needs the file form below. Ask the agent something that needs the web on the next prompt and it has
the tools. `/plugins disable exa` takes them away again.

The same thing as a plugin file, `~/.config/pydantic-ai-pax/plugins/search.py`,
which is the shape to start from when you want more than one capability, or a
`/command`, or a hook alongside it:

```python
from collections.abc import Sequence

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.exa import ExaSearch

from pydantic_ai_pax.plugins import Plugin


class Search(Plugin):
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (ExaSearch(max_results=8, text_summary=True),)
```

A plugin is a subclass of `Plugin`, declared the way a Pydantic AI
[capability](https://pydantic.dev/docs/ai/core-concepts/capabilities/) is: each
thing it contributes has a `get_*` method, and a plugin overrides only the ones it
needs. Pax builds one instance when the plugin loads, calls each `get_*` method
once, and keeps what they returned until the plugin is unloaded or Pax quits.
Any Pydantic AI capability goes in `get_capabilities`, so `YouSearch` from
`pydantic_ai_harness.youdotcom`, core's `WebSearch`, or one you wrote yourself
all work the same way.

A module that defines exactly one public `Plugin` subclass can be named on its
own (`/plugins add search my_package.search`). Name the class with
`module:Class` when a module defines several. `module:Class` may also name a
capability class, as `ExaSearch` does above, and the JSON settings become its
constructor's keyword arguments. Pax checks only that they fit the constructor's
parameters, reporting a mismatch as a settings error; it doesn't validate their values,
and this form has no settings menu and no `requires`. Write a `Plugin` for those.

## Reacting to a moment

Plugins are not only for tools. This one rings the terminal bell when a turn
finishes, so you can tab away during a long run:

```python
from pydantic_ai_pax.plugins import Plugin, TurnEnd


class Bell(Plugin):
    async def on_turn_end(self, event: TurnEnd) -> None:
        self.host.console.bell()
```

## What a plugin declares

Everything a plugin can contribute is a method on `Plugin`, with a default that
contributes nothing:

| Method | Contributes |
|---|---|
| `prepare()` | reading what the `get_*` methods need, such as files, once per load |
| `get_capabilities()` | capabilities (or per-run capability functions) added to every agent run |
| `get_commands()` | `/commands` |
| `render(event)` | a drawing for a main-run stream event, or `None` for the default |
| `render_task(event)` | a drawing for a delegated task's stream event (`TaskProgress`), or `None` to leave it out |
| `get_status_segments()` | text or links in the main footer's configurable `plugins` group |
| `background_work()` | work Pax lists after Esc, and stops on Ctrl+X |
| `get_spinners()` | working animations offered by `/spinner` |
| `get_model_providers()` | `PREFIX:NAME` models Pax can run |
| `get_logins()` | sign-ins added to `/login` |
| `get_side_panels()` | pages the web UI shows beside the conversation |
| `settings_menu()` | the settings menu `/plugins` opens, declared so any surface can show it |
| `configure()` | opens the declared menu; call it, but don't override it: overriding it raises `TypeError` |
| `on_session_start` / `on_session_end` / `on_turn_start` / `on_turn_end` / `on_conversation_changed` / `on_conversation_deleted` / `on_history_replaced` / `on_command_end` / `on_plugin_load_failed` / `on_task_progress` / `on_fork_end` / `on_install_progress` / `on_transcript_selection` | handlers for Pax's own moments |

The class says what settings it takes, and `self.host` is what it can reach at
runtime: the console, the conversation, the status row, the full screen, its
saved settings, the prompt through `send_input`/`interrupt`/`complete`, the
saved `sessions`, and the session's folder, `directory`. Set up state in `__init__`;
call `super().__init__(host, settings)` first. Each live session gets its own
instance unless the class sets `scope = 'process'`; see
[Several live sessions](#several-live-sessions).

### React to Pax's moments: `on_session_start`, `on_session_end`, `on_turn_start`, `on_turn_end`, `on_conversation_changed`, `on_conversation_deleted`, `on_history_replaced`, `on_command_end`, `on_plugin_load_failed`, `on_task_progress`, `on_fork_end`, `on_install_progress`, `on_transcript_selection`

Thirteen `async` methods fire outside the agent run, in the shell:

| Method | When | Event fields | Can change things? |
|---|---|---|---|
| `on_session_start` | Pax has started, before the first prompt, or the plugin loaded mid-session; for a session-scoped plugin, also when a live session opens (`host.live.open` or `new`, as the web UI does) or moves to another folder under `pax --web` ([Several live sessions](#several-live-sessions)); it fires on every load | `agent`, `conversation_chosen`, `reason`: `startup`, `enabled`, `reloaded`, or `requested` | no |
| `on_session_end` | Pax is quitting, also on `SIGTERM` or `SIGHUP`, with `reason='exit'`, or the plugin is unloading; for a session-scoped plugin, also when its session closes (idle for an hour, or `host.live.close`, with `reason='exit'`) or moves to another folder under `pax --web` ([Several live sessions](#several-live-sessions)) | `reason`: `exit`, `eof`, or `error` | no |
| `on_turn_start` | you pressed Enter on a prompt, a plugin sent one with `send_input`, a background task woke the session, or a resumed session continues a pending approval or question | `text`, `automated` | yes: edit `event.text`, or `event.cancel()`; after the hook, any `$MODEL[+EFFORT]`/`+EFFORT` word left in `text` applies for that turn and is removed before the model sees the prompt |
| `on_turn_end` | the turn finished, failed, or was interrupted | `text`, `outcome`, `result`, `error` | no |
| `on_conversation_changed` | the shell switched conversations, or the current one got a new title | `conversation_id`, `title` | no |
| `on_conversation_deleted` | a saved conversation was deleted, or a new conversation claimed an explicit unused ID | `conversation_id`, `reason`: `deleted` or `reused`, `directory`, `repository` | no |
| `on_history_replaced` | the current conversation's saved history changed other than by a turn adding to its end | `conversation_id` | no |
| `on_command_end` | a `/command` finished | `text`, `output`, `error` | no |
| `on_plugin_load_failed` | startup loading finished, once per reported plugin failure | `plugin`, `error` | no |
| `on_task_progress` | a delegated task of the current conversation started, streamed an event, or finished | `task`, `event` | no |
| `on_fork_end` | a background `/fork` finished, failed, or was cancelled | `fork`, `output`, `error` | no |
| `on_install_progress` | `/update now` started installing a newer Pax, uv printed a line, or the install ended | `stage`, `target`, `text` | no |
| `on_transcript_selection` | the user selected assistant text with the mouse; a handler still running when the session closes is cancelled | `block`, `start`, `end`, `text` | no |

Every event but `TurnStart` is frozen: assigning to its fields raises `FrozenInstanceError`.

`SessionStart.reason` says why the plugin loaded: `startup` with the session; `enabled` by
`/plugins enable` or `add`, another session's change, or a plugin that included it being
unloaded; `reloaded` when it was loaded here just before, as with `/plugins reload`, after
its settings changed, after `/reload`, or when the session moves to another folder; or
`requested` when the model loaded it. Work that must happen once, such as a greeting or
restoring a conversation, checks `event.reason == 'startup'`.

Use these hooks for Pax's side: the terminal, settings, and conversations. Anything that
affects the model or the run, such as instructions, tools, `before_run` or
`before_model_request`, belongs on the plugin's capability, so it carries over when that
capability runs outside Pax.

`on_plugin_load_failed` receives a `PluginLoadFailed` event with the failed plugin's
name and original exception. Every successfully loaded plugin receives it, regardless
of load order. It covers startup loading, not individual `/plugins` actions. Declarations
whose own module is not installed stay quiet, as on the terminal; a missing dependency
inside an available plugin is reported. A handler failure is printed without stopping
startup or preventing other handlers from running.

`on_conversation_changed` receives a `ConversationChanged` event after `/new`, `/clear`,
and `/resume`, when the first prompt of a new conversation gives it a title, and when
background naming, `/rename`, a rename in the `/resume` browser, or `host.sessions.rename` retitles the
current conversation.
`title` is `None` until the first prompt or a `/rename` is saved. A startup `--resume SESSION-ID`, a `--continue`
that finds a session, `--session-id`, or `--fork-session` is applied before plugins load, so `on_session_start` already sees that
conversation in `host.conversation`, and `SessionStart.conversation_chosen` says so; a session
picked from the `--resume` browser arrives as this event. The event fires once per change,
never for a background `/fork`, and a name from background naming waits until no turn or
command is running.

`on_conversation_deleted` receives a `ConversationDeleted` event with `conversation_id`,
`reason`, `directory`, and `repository`. The directory is the deleted conversation's `Path` for `'deleted'`,
the claiming session's for `'reused'`, or `None` if unknown. `repository` is the deleted conversation's saved
common Git directory, or `None`. Pax sends `'deleted'`
after a saved conversation is deleted in `/resume` (once the browser closes) or through
`host.sessions.delete`, and `'reused'` when `--session-id`, `Session.clear(id)`, or a fork with an
explicit ID claims an unused ID (after startup plugins load when `--session-id` ran before them),
so a plugin that keeps state per conversation can drop any rows left under that ID while plugins
tracking real deletions can check `event.reason == 'deleted'`. A failure is printed and Pax goes on.

`on_history_replaced` receives a `HistoryReplaced` event with the `conversation_id` whose saved history
changed other than by a turn adding to its end: after `/compact`, a turn whose compaction replaced older
messages, the terminal's rewind, a terminal `!` line, and any other `host.conversation.commit_messages`.
Read `host.conversation.messages` for the history now saved. The web UI uses it to redraw open pages.

`on_command_end` receives a `CommandEnd` event once a `/command` has run, typed at the prompt,
opened mid-turn, or entered with `host.send_input`: `text` is the command as entered, `output`
the text the command returned, which the shell printed (empty when it returned none, as for a
menu closed without changes, or a silent one-line no-op such as `API key unchanged.`; what the
command printed itself, such as the history `/resume` replays, is not in it), and `error` the exception it failed with, which the shell showed
instead, including a `/plugins` command refused while delegated tasks run. A command cancelled
with Esc or Ctrl+C fires nothing; a finished one fires after Esc stops reaching it, so a slow
handler cannot cancel it. Use it to show command results somewhere other than
the terminal; the shell has already printed them.

`on_task_progress` receives a `TaskProgress` for everything a task the agent delegated does, and its
descendants: `task` is a `TaskInfo` (see `host.tasks` below) as it is now, and `event` the event
from the task's own run (text, thinking, tool calls and results), its `DelegationStartedEvent` or
`DelegationFinishedEvent`, one of its `sub_agents` task events, such as `TaskQuestionAskedEvent` when it asks
its parent, or `None` when only the task changed, such as when it started, finished, or began
waiting for an answer. Its own run's events never reach the main run's hooks: they are the feed
`/tasks` shows. Its `sub_agents` task events also go into the stream of the run that delegated it,
which is the main run for a task the agent delegated directly. It fires for every stream event of
every running task, down to each text and thinking delta, and the task waits for it, so keep the
handler cheap, such as queueing the event for elsewhere. A failure is printed and the task goes on.

`on_fork_end` receives a `ForkEnd` event once a background `/fork` has ended, right after its
`on_turn_end`: `fork` is a `ForkInfo` as `/forks` lists it (`id`, `model`, `prompt`, `status` of
`done`, `failed`, or `cancelled`, `elapsed` seconds, and the `session_id` `/resume` continues it
in, once saved), `output` its answer once `done` (`str` of a structured output), and `error` why
it `failed`. It fires when the fork ends, while the terminal holds the answer until no turn or
command runs. A failure is printed and Pax goes on.

`on_transcript_selection` receives a `TranscriptSelection`; `host.transcript_blocks()` lists the answers
the transcript shows. See "Acting on selected text" in
[PLUGINS.md](../PLUGINS.md#acting-on-selected-text).

`on_install_progress` receives an `InstallProgress` event while `/update now` installs a newer Pax with
uv: `target` is the version, or on the `main` channel the short commit, being installed, and
`stage` says how far it got: `installing` first, then `output` for each line uv prints, with the
line in `text`, then `failed` when uv failed, `installed` when Pax must be started again by hand,
or `restarting` when Pax is about to exit and start the new build in its place, and
`on_session_end` follows. `output` comes only while the web UI serves: reading uv's output turns
its progress bars into plain lines, which Pax still prints, so it does that only for a page that
has no terminal to watch. Nothing fires when there is nothing to install, or on Windows, where the
install runs after Pax exits.

Ctrl+C during an agent run keeps the prompt and captured partial messages in
conversation history for the next turn. Cancellation still reaches the running
tools for cleanup; it does not undo completed side effects or retry the run.
Retained failed turns and restored interrupted sessions are marked interrupted so
core can close unanswered tool calls on the next prompt without replaying them. A
call the turn left running instead gets a result from Pax saying its outcome is
unknown (or what its recorded tool effect says), so it never runs again.
A prompt cancelled by `on_turn_start` never starts an agent run and is not retained.
For a batched post-interrupt turn, `on_turn_start` fires once per entry (primary plus
each batched follow-up) and `on_turn_end` fires once with `TurnEnd.text` holding the
accepted entries joined by `\n`; any extra entry whose `TurnStart` fired but that does
not join the batch (cancelled, failed, blank, overridden, or edited/removed while hooks
awaited) gets a matching `TurnEnd(outcome='cancelled')` and, if still queued, runs on
its own turn later.
`/fork` fires both handlers for its background run too: an `on_turn_start` that cancels
the prompt refuses the fork, and `on_turn_end` runs when the fork finishes.

Codex token-refresh failures show `/login openai-codex` recovery advice, including
when the SDK wraps them as connection errors. This changes only the terminal
message: `TurnEnd.error` still contains the original exception and its chain.
Headless runs show the same advice on stderr and exit with code 1. Other
connection failures similarly append the model, transport phase, and underlying
transport cause to the terminal and stderr message while leaving `TurnEnd.error`
unchanged.

### Hook into the agent run: return a `Hooks` capability

Everything that happens inside an agent run is a Pydantic AI lifecycle hook, so
a plugin hooks it the way any agent does: return a
[`Hooks`](https://pydantic.dev/docs/ai/core-concepts/hooks/) capability, or your
own `AbstractCapability` subclass, from `get_capabilities`.

```python
from collections.abc import Sequence

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AgentCapability, Hooks, ValidatedToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition

from pydantic_ai_pax.plugins import Plugin


class Audit(Plugin):
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        hooks = Hooks[None]()

        @hooks.on.before_tool_execute
        async def log_call(
            ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
        ) -> ValidatedToolArgs:
            self.host.console.print(f'calling {call.tool_name}')
            return args

        return (hooks,)
```

The ones people reach for:

| `hooks.on.` | When |
|---|---|
| `before_run` / `after_run` | an agent run starts / finishes |
| `before_model_request` | just before the model is called; you can edit the request |
| `before_tool_execute` | a tool is about to run; raise to stop it |
| `after_tool_execute` | a tool has returned |
| `tool_execute_error` | a tool raised something Pax does not [report to the model](../PLUGINS.md#tool-errors) |
| `event` | every stream event, or only the classes you name |

The full list and every signature are in the
[hooks reference](https://pydantic.dev/docs/ai/core-concepts/hooks/).

Which tools a `Hooks` checks can't be read before the run, so with any `Hooks`
bound, [code mode](reference.md#code-mode-and-speculative-execution) does
not mount the workspace: `pathlib` in `run_code` can't read or write files a
`before_tool_execute` hook would have stopped, and file access goes through the
file tools. A plugin that only observes keeps the mount by returning its own
`AbstractCapability` subclass, with `@on_event` or the hook method, instead of a
`Hooks`.

### React to a typed event: `hooks.on.event(EventClass)`

Tools and capabilities emit typed events (a shell started, a file was written).
Name the classes you want:

```python
from collections.abc import Sequence

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AgentCapability, Hooks
from pydantic_ai_harness.file_system import FileWrittenEvent

from pydantic_ai_pax.plugins import Plugin


class WriteLog(Plugin):
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        hooks = Hooks[None]()

        @hooks.on.event(FileWrittenEvent)
        async def log_write(ctx: RunContext[None], event: FileWrittenEvent) -> None:
            self.host.console.print(f'wrote {event.path}')

        return (hooks,)
```

A capability class of your own can do the same with core's `@on_event(EventClass)`
method decorator. Some events let you say no. If the event has a `cancel()`
method, calling it stops the action before it happens (for example
`FileChangeRequestedEvent`).

### Add a `/command`: `get_commands()`

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import Command, Plugin


class Greet(Plugin):
    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='greet',
                description='Say hello',
                handler=lambda args: 'Hello ' + (' '.join(args) or 'there'),
            ),
        )
```

The handler gets the arguments as a list of strings and returns the text to show.
Pax displays results and errors as plain text. It escapes control characters except for
newlines (`\n`) and tabs (`\t`), so ANSI colours appear as literal escape sequences.
This only affects display: `CommandEnd.output` and `CommandEnd.error` keep the original values.
Return `''` when there is nothing to report, such as a menu closed without
changes: the shell prints nothing rather than blank lines. A one-line result
ending in ` unchanged.` (for example `GitHub settings unchanged.`) is treated
the same way, so no-op notices stay out of the transcript.
Arguments are split like a shell command line, so quotes group words. Pass
`raw=True` to receive the unsplit argument text as one string instead (an empty
list when there is none); `/fork` does this so prompts keep their apostrophes.
It may be `async`. Add `complete=` to offer Tab suggestions. The registry filters
command names and returned candidates by case-sensitive substring, replacing the
whole typed fragment when selected. Return full candidates, not just suffixes.
Command names are listed exact match first, then names that start with the typed
fragment; the first is highlighted as you type. Candidates keep the order
`complete=` returns them in, and none is highlighted until Tab or Up/down picks one.
Set `available=` to a zero-argument callable returning a boolean to gate dispatch,
help, and completion on live session state. It defaults to always available.
Unavailable commands retain their registered names and ownership, so they still
participate in duplicate checks and are removed on plugin unload.
Names are letters, digits, underscores, and hyphens, and must be unique;
clashing with a built-in is an error at startup, not a silent override. A command
named after something the user names, such as a skill, sets `overridable=True`:
it gives way to any other command with its name, registered before or after it,
and Pax prints one line saying which command is hidden.

For a command with fixed single-word subcommands, `Command.subcommands(name, description, handlers, *, default=None, usage=None, ...)`
builds the handler, Tab completion, and usage error from a mapping of subcommand
names to zero-argument sync or async callables. Pass `default='status'` to run
that subcommand on a bare `/NAME`, a callable to run it on bare `/NAME` (such as
`self.configure`), or `None` to show the usage line. Other `Command` options such
as `during_turn`, `args_during_turn`, `during_turn_subcommands` (subcommands whose bare form also runs
mid-turn), `ahead`, `available`, `live`, `overridable`, and
`menu` pass through as keyword arguments. Call `await command.run(args)` to invoke
any `Command`'s handler uniformly whether it returns `str` or `Awaitable[str]`.

A command whose bare form opens a menu can declare `menu=`, a zero-argument callable
returning a `SettingsMenu` (see
[Offer a settings menu](#offer-a-settings-menu-def-settings_menuself)) over what the
command changes. The terminal still runs `handler`, and its own menu may offer more;
the web UI shows the declared menu in the page when the bare command is typed there,
with its actions asking through the page's dialogs, so its edits must save and apply as
the command's do. `/set` declares the `/set` menu itself; `/theme` and `/spinner`
declare its `display.theme` and `display.spinner` rows, without the terminal pickers'
previews or `/spinner`'s speed. `/model` declares the saved models, each opening the
menu `/model settings NAME` shows, without its picker's fallback-chain editors, and
`/effort` the active model's `/model settings` menu.
`/keys`, `/accounts`, and `/login` declare theirs too: their actions ask through
`Dialogs` in the terminal and the page alike.
A plugin's own settings belong in `settings_menu`, which the plugins panel shows and
which loads the plugin again after an edit; `menu=` is for a command's menu over
something else.

A command can start a turn with `self.host.submit_prompt(text)`: the text runs
as the next prompt once the command returns, ahead of anything queued in the
editor, and goes through `on_turn_start` like typed input, without being echoed.
Cancelling the command, with Ctrl+C or Esc, discards the prompt. Call it only from a command handler, and not from a `during_turn` command opened
over a running turn: anywhere else it raises `RuntimeError`.
It is always a prompt, even when it starts with `/` or `!`. The built-in skill
commands use it to send the command line, which the skill then replaces or follows. For example:

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import Command, Plugin


class Standup(Plugin):
    def get_commands(self) -> Sequence[Command]:
        def standup(args: list[str]) -> str:
            self.host.submit_prompt('Summarise what changed in this repository since yesterday.')
            return ''

        return (Command(name='standup', description='Ask for a standup summary', handler=standup),)
```

`submit_prompt` raises `RuntimeError` on a host built without a shell, such as
in a test, unless you pass `submit_prompt=` to `PluginHost`.

`host.append_to_draft(text)` appends text to the prompt's draft instead, for the user to edit and send; it returns
`False` when no editor holds a draft, as in a headless run, or when the draft is a `!` or `/` line.

### Type at the prompt from elsewhere: `host.send_input`, `host.wake`, `host.can_wake`, `host.idle`, `host.process_idle`, `host.interrupt`, `host.complete`, `host.command_menu`, `host.sessions`, `host.setting`, `host.default_model`, `host.default_model_name`, `host.plugins`, `host.tasks`

A plugin that is another way to use Pax, such as a remote UI, drives the same
prompt the keyboard does:

- `self.host.send_input(text)` enters `text` as Enter at the prompt does, at any time from the
  shell's event loop: it is trimmed, a bare `clear` runs `/clear`, and blank text does nothing. A
  prompt runs as a turn and a `/command` as a command, each echoed in the transcript; while a turn
  runs it queues behind it like a typed follow-up, and a `during_turn` command such as `/plugins`
  opens over it at once. Input entered before the prompt opens, such as from `on_session_start`,
  waits for it. Results arrive through the usual moments (`on_turn_start`, `on_turn_end`,
  `on_command_end`, `on_conversation_changed`), so switching sessions is `send_input('/resume ID')`.
  A bare command that opens a menu, such as `/model` or `/resume`, opens it in the terminal,
  where only the keyboard or `interrupt()` closes it; send `/model NAME` or `/resume ID` instead,
  or show the menu the command declares (`command_menu`, below) yourself.
  `send_input(text, images=[...])` attaches `BinaryContent` images to a prompt, as images pasted at
  the prompt are: the model gets them after the text, which may be blank. It raises `ValueError` for
  a `/command` or `!` line, which take no images, and when images waiting to be sent would pass 32 MiB.
  A headless `-p` run reads no prompts, so what it is sent never runs. It raises `RuntimeError` on a host with no
  prompt to type at: one built without `send_input=`, or a Pax whose output is not a terminal,
  which reads its prompts line by line. A `PluginHost` you build yourself calls its `send_input=`
  callback with two arguments, the text and the images, `(text, images)`.
- `self.host.wake()` wakes an idle interactive prompt to start an automated turn
  (`agent.run(None, ...)`) with no user prompt, for a plugin whose capability delivers a
  `DataCapabilityPart` asynchronously (such as a scheduled timer firing between turns). Unlike
  `submit_prompt`, it adds no user prompt text to the conversation history. It returns `True` when
  a wake was signalled, and `False` when the host cannot wake an idle prompt: a headless `-p` run,
  a non-TTY line-mode prompt, or a `PluginHost` built without `wake=`. Check `self.host.can_wake`
  before exposing tools or instructions that depend on waking an idle prompt.
- `self.host.idle` is `True` only while nothing runs or waits in the session: no turn, command,
  queued input, background `/fork`, or delegated task, so restarting it loses nothing.
  `self.host.process_idle` is `True` only while every live session of the process is idle, as
  restarting Pax needs. Nothing notifies a change; read them when needed. A `PluginHost` built
  without `idle=` is always idle.
- `self.host.setting(KEY)` reads the effective value of a Pax setting, such as
  `run.code_mode`, as `/set KEY` shows it; change one as the user would, with
  `send_input('/set KEY VALUE')`. It raises `KeyError` for an unknown key, and on a host without
  Pax's settings, such as one built in a test without `setting=`.
- `await self.host.default_model()` is the model a new session starts with: the saved `model`
  setting, resolved as `/model NAME` does, else the agent's own. Use it for an agent of your own
  that works for the whole process rather than one session. It returns `None` on a host without
  Pax's settings, such as one built in a test without `default_model=`. To show that model,
  `await self.host.default_model_name()` names it as `/model` does (`chain:NAME`,
  `PROVIDER@PROFILE:NAME`) without building it, so it needs no sign-in and cannot fail.
- `self.host.command_menu(NAME)` builds the `SettingsMenu` bare `/NAME` opens, as the command
  declares it with `Command.menu`, or returns `None` for a command that declares none, an unknown
  or unavailable one, and on a host without a shell. Edit it as the terminal would, through its
  `source` (`problem`, `apply`, `reset`, off the event loop) and its `actions` with your own
  `Dialogs`; edits apply at once, as the terminal's menu applies them.
- `await self.host.resolve_model(NAME)` resolves an explicit model ID, account, or saved chain
  through the session's model providers, without changing its selected model. Use this for an
  independent agent that needs the same credentials and chain rules. A standalone host without
  `resolve_model=` returns the name unchanged for core to resolve.
- `await self.host.expand_model(NAME)` lists the models a chain or account pool runs on, in order,
  each on one account; any other name is returned alone. It raises `UserError` for an unknown chain,
  as `resolve_model` does. A standalone host without `expand_model=` returns the name alone.
- `self.host.model_settings(NAME)` returns defaults and saved settings for that model or chain,
  excluding the parent's run overrides. A standalone host without `model_settings=` returns `None`.
  A process-scoped host resolves these three services in the session being handled.
- `self.host.interrupt()` cancels the running turn or command as Esc does, and returns
  `False` when nothing was running. A menu open over the cancelled turn or command closes with
  it, as it does for Ctrl+C; a headless `-p` run is not cancelled. As after Esc, automated
  wake-ups and peer messages then wait for the next prompt; `interrupt(hold=False)` leaves them
  running, so the next peer message starts a turn. A standalone host without
  `interrupt_without_hold=` cancels for `interrupt(hold=False)` with its `interrupt=`, which holds them.
- `await self.host.complete(text)` returns what Tab offers for `text`: termflow `Completion`s
  for command names (with their descriptions), their arguments, and `@` paths. As in the
  editor, they are computed in a worker thread, at most 100 of them, and none when a completer
  fails.
- `self.host.sessions` is the saved conversations `/resume` lists, or `None` without session
  persistence: `listing(query='', limit=200, archived=False, order_by='updated_at', backfill_names=True)`, `saved(ID)` for one with its history,
  `rename(ID, TITLE)`, `fork(ID)` to save a copy under a new ID, and `delete(ID)`, which refuses
  the current conversation and one running in another Pax. `archive(ID)` hides a session from
  `listing` and `/resume` without deleting anything, refusing the same two, and returns its
  `ConversationSummary` (with `archived_at` set); `unarchive(ID)` lists it again, and so do
  resuming it (not `--fork-session`) and a new turn in it. `listing(archived=True)` lists only
  archived sessions, and `archived=None` both. `listing(order_by='created_at')` lists the most
  recently created instead of the most recently active, as the web sidebar does. As in `/resume`,
  a fork gets its own copy of the session's Monty state, and a deleted session's state is deleted
  with it. Like opening `/resume`, `listing` queues the newest untitled sessions for background
  naming, which calls the naming model when `sessions.naming` is on (the default); pass
  `backfill_names=False` for a background read that shows no titles. Without
  `sessions.naming_model` or a saved `sessions.naming true`, only sessions held with the current model are named
  or listed in a naming prompt. Renaming the current
  conversation fires `on_conversation_changed` at once, even while a turn runs, unlike background
  naming; deleting one fires `on_conversation_deleted`.
  `follows_workspace` says whether `/resume ID` moves the session into the directory it was saved
  in (its `host.directory`; the process's working directory never changes), as under
  `pax --web`, rather than refusing a session saved elsewhere.
- `self.host.plugins` is what `/plugins` manages, or `None` on a host built outside the loader:
  `listing()` returns a `PluginInfo` per plugin (name, description, origin, source, status,
  `included_in` the plugin that includes it, `yielded_to` the one it yields a capability to, error,
  `notice` about saved settings this build ignored, what it provides, whether it declares a settings
  menu (`settings_menu`), and, while it is on, its settings model
  and saved settings); `enable(NAME)`, `disable(NAME)`, and `reload(NAME)` act as the `/plugins`
  subcommands do, saved at once, but `enable` opens no settings menu; and
  `save_settings(NAME, SETTINGS)` saves a loaded plugin's settings, an instance of its own settings
  model, as its menu would with `host.save_settings`, then loads it again if they changed.
  `settings_menu(NAME)` is a loaded plugin's declared `SettingsMenu`, or `None`; `side_panels()`
  maps each loaded plugin that declares side panels to them, in load order; and
  `await edit_settings(NAME, edit)` runs `edit(menu)` (apply or reset a row through its
  `source`, or run one of its `actions` with your own `Dialogs`), then loads the plugin again if
  its settings changed; it refuses while that plugin's menu is open elsewhere. Adding and removing
  declarations go through the prompt: `send_input('/plugins add ...')`.
- `self.host.tasks` is what `/tasks` shows: the tasks the agent delegated in the current
  conversation. It is a property, `None` while no task owner runs them: before the prompt opens,
  such as in `on_session_start`, and after it closes, such as in `on_session_end`; in a headless
  `-p` run; with an agent other than Pax's stock one; and on a host built outside the shell. Read
  it each time you need it rather than keeping it. `listing()` returns a `TaskInfo` per task,
  each parent before its children: its ID, `parent_id`, `agent`, `model`, `prompt`, `status`
  (`running` or `finished`), `outcome`, start and finish times, whether it runs in the
  `background`, whether `background(ID)` can act on it (`backgroundable`), whether it is
  `resumable`, its last `activity`, and its `usage`. `history(ID)` is
  its messages so far. `stop(ID)`, `background(ID)`, and `resume(ID)` act as `/tasks stop`,
  `background`, and `resume` do; `resume` enters the prompt asking the agent to resume it, as
  `send_input` would. `await prompt(ID, TEXT)` runs a finished task again with `TEXT` as the
  user's message, on its own, as the web UI's Workers tree does: it continues the task's saved
  history with the agent, tools, and model it ran with, saves what it does there, and returns
  once the task runs, its progress arriving as `on_task_progress`. Nothing of it reaches the
  conversation or the agent, and no turn waits for it, so `background` refuses it. It raises
  `ValueError` for blank `TEXT`, for a task that is running, starting from a prompt, or cannot
  resume, such as an `Explore` or `Plan` one, and for one its agent no longer delegates to or
  whose delegate call fails or is denied, and
  `RuntimeError` when this Pax cannot prompt a task on its own; the task stays as it was.
  `steer(ID, TEXT)` sends a running task a message, which it reads at its next model request,
  and returns `False` once it has finished, when `prompt` or `resume` is the way to go on. An ID
  from another conversation raises `LookupError`.

| | `send_input(text)` | `submit_prompt(text)` |
|---|---|---|
| Called from | anywhere on the shell's event loop | a `/command` handler, between turns |
| Runs | a prompt as a turn, a `/command` as a command | always a prompt, after the command returns |
| Echoed in the transcript | yes, like typed input | no |

Path-like input is not dispatched to commands. A slash, dot, or backslash in the
first token after the leading `/` makes it a prompt instead, so screenshot paths
such as `/Users/me/Desktop/Screen Shot.png` appear as follow-ups in the queue.
For path text not converted to an image attachment by the editor, surrounding
whitespace is trimmed and the remaining text reaches the agent without further
rewriting. Quoted paths are prompts too. Unknown command-shaped names such as
`/missing` still report an error. Routing itself does not read files; the editor's
separate image-paste handling can attach existing images before routing. See
[Image input](../PLUGINS.md#image-input) for the resulting hook payloads.

### Give the agent tools or instructions: `get_capabilities()`

```python
from collections.abc import Sequence

from pydantic_ai.capabilities import AgentCapability, Capability

from pydantic_ai_pax.plugins import Plugin


class Words(Plugin):
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        tools = Capability[None](instructions='Prefer British spelling.')

        @tools.tool_plain
        def word_count(text: str) -> int:
            return len(text.split())

        return (tools,)
```

An entry may also be a function that takes a `RunContext` and returns a
capability (or `None`), for tools that should only exist in some runs, or that
read settings saved since the plugin loaded.

Such a function may return a workspace of its own, such as a sandbox, so Pax
lets a workspace it returns take over from the session's directory. If yours
never does, you can say so by wrapping it in `WorkspacelessCapability` from
`pydantic_ai_pax.plugins`. Pax then attaches the session's directory up
front, and a run whose function returns a workspace anyway fails instead of
running somewhere else. A plain function works too; the wrapper only rules that
case out.

### Draw an event yourself: `render(event)`

Built-in tool rendering shows one summary line per call by default, clipped to
the terminal width, then any result row, then a blank line. Tool names are pink; arguments
and bullet markers are muted grey. Successful file writes and edits show their
diffs even with `display.tool_output` off. A finished shell command always adds one result row
(`⎿ exit 0 · 23 lines`, red when it fails), and a failed or refused call
whose result a renderer does not claim gets a red row with the reason. Other shell output and grep
results are hidden from the terminal, not from the model; in the interactive prompt, Ctrl+O shows
a command's returned output under its row. Consecutive calls of the read-only file tools
(`read_file`, `file_info`, `list_directory`, `list_files`, `find_files`, `search_files`, and
`grep`) that no renderer claims share one `● Explored …` line there, and Ctrl+O lists them
under it. Set `/set display.tool_output true` to show those details; `display.shell_lines`
and `display.grep_lines` then control preview lengths (20 lines each by default). This
setting does not suppress file diffs, plugin renderers, or interactive questions. With
`/set display.tool_calls grouped`,
calls no renderer claims are counted by tool on one line instead, except `edit_file` and
`write_file`, which still print their summary and diff; `display.tool_output` has no effect, and anything a renderer draws ends that line. With
`/set display.transcript compact`, `display.transcript` owns the turn's process layout instead of
`display.tool_calls`: thinking, intermediate assistant text, tool calls, and file diffs fold into a
bounded process block between the user prompt and the final reply that Ctrl+O expands in full, while
plugin renderers still draw their own renderables between process blocks.

Pax shows unknown tool calls as `● tool_name`, with the name in pink. To show something
better, return a Rich renderable (a `str` is fine). Return `None` to say "not mine,
use the default".

```python
from pydantic_ai import AgentStreamEvent
from pydantic_ai_harness.file_system import FileWrittenEvent
from rich.console import RenderableType

from pydantic_ai_pax.plugins import Plugin


class Writes(Plugin):
    def render(self, event: AgentStreamEvent) -> RenderableType | None:
        if isinstance(event, FileWrittenEvent):
            return f'wrote {event.path}'
        return None
```

Pax flushes any streaming text before it prints what you return, so your output
never lands in the middle of a paragraph. Renderers run in load order and stop at
the first non-`None` renderable; a renderer may also record lightweight display
state for a `get_status_segments()` fragment alongside what it draws (noting that
an earlier plugin's renderer claiming the event skips later renderers).

Override `render_task(self, event: TaskProgress) -> RenderableType | None` to draw
a delegated task's stream event in the transcript the same way. Pax skips
`PartStartEvent`, `PartDeltaEvent`, and `PartEndEvent` (so text and thinking deltas
never invoke task renderers), consults loaded plugins' `render_task` hooks in load
order, stops at the first non-`None` renderable, releases any held task start row
first, and prints through the active turn's `StreamRenderer` (or straight to the
console when idle). Return `None` to leave the event out.

`/resume` shows the restored conversation through the same renderers. It sends
`FunctionToolCallEvent` and `FunctionToolResultEvent` built from the saved
messages, so a renderer for those also draws resumed turns. Events that only
streamed, such as `FileWrittenEvent`, are not saved and are not sent again.

### Ask in the composer: `await self.host.ask_in_composer(request)`

A plugin that answers `ask_user` questions or held calls itself, such as a replacement
for the built-in `ask_user`, asks in the session's composer with
`await self.host.ask_in_composer(request)`. The request waits above the draft without
taking its focus; the configured question key (F2 by default) focuses it. Pass `approval=True` for a held call, which only a
choice made with that focus answers, and `preamble` for text printed in the transcript
just before the request appears, such as the held command. A session the terminal does
not show keeps the request until the terminal shows it, so race it with another way to
answer, as the `web` plugin does, and cancel the call once that one answers. It returns
`None` when no composer serves the session, as while the user keeps questions in the picker
(`input.questions`, the default), on a host built outside the shell, before the editor opens, or in a
Pax with no terminal or one that reads lines: ask in a picker of your own then. With the picker, a session
the terminal does not show gets `None` only once the terminal shows it, so your picker never reads keys
typed for another session.
`TerminalAnswerer(full_screen=self.host.full_screen, console=self.host.console, composer=self.host.ask_in_composer)`
does all of this, including resolving the asking session's console in a process-scoped plugin.

### Take the whole screen mid-run: `async with self.host.full_screen()`

A widget opened from inside a tool call, including the inline `ask_user` picker,
has to wait for streamed text to finish and the editor and status row to
get out of the way. `host.full_screen()` flushes pending output, suspends the
editor's input reader, and restores the editor and its draft when the block exits.
The editor remains active during agent turns. By default
(`input.busy_delivery=next-checkpoint`), Enter steers a busy composer prompt into the
active run through the same native enqueue path described below, whatever is already
queued; the steer key (Alt+Enter by default) queues it as a separate turn with its own
`on_turn_start` and `on_turn_end` hooks instead. `input.busy_delivery=after-turn` swaps the two.
After an interrupted turn, Pax announces `Interrupted. Sending N queued message(s)...`
and sends consecutive plain queued prompts in one turn as separate user parts (stopping
at a command, `!` line, `$MODEL`/`+EFFORT` override, held edit, or `on_turn_start`
cancellation); a stray Esc within 1.5 seconds of starting that queued turn warns instead
of cancelling it, and prompts cancelled before `Session.prompt` finishes are still
persisted as interrupted history.
The configured queue key (F4 by default) shows the saved delivery
mode; `m` changes it, including when no input is queued. Current tool work finishes
before the next feasible model request receives that input. It never answers
questions or grants approval. A prompt the run does not take (it has ended or is not
accepting steering) is queued once after older entries, with the reason in the footer
until the turn ends; no menu opens and nothing is dropped.
Commands and shell lines keep their explicit routing and are never steered. Changing
the mode does not promote existing entries. Accepted checkpoint input joins the
active run and transcript, not the editable after-turn queue. Plugin `send_input`
and browser submissions keep their existing queue behavior. See
[Prompt area](reference.md#prompt-area).

A held queue edit shows **Editing - won't send while you edit it** and is left out
of the terminal's pending count; `LiveSession.queue` still lists it at its place.
Save/requeue restores its stable ID and reserved ordering slot. Stop editing (Esc) restores the
unchanged entry, or removes it if cleared; explicit Steer/send is a different action.

Enter (or, with `input.busy_delivery=after-turn`, Alt+M, Option+M when the terminal sends
Option as Alt, or Alt+Enter, Ctrl+Enter on Windows) sends the typed
draft to the active run, and the steer key with an empty draft sends the oldest queued
follow-up, through core's `RunContext.enqueue(priority='asap')`. Ctrl+N in the terminal prompt
steers the oldest queued follow-up while preserving the draft, and its hint
appears only when queued input exists and the row has room. Accepted steering messages
appear immediately in the transcript and are enqueued for the next model request,
without starting another turn, interrupting the current response, or cancelling
tools. Each press sends one message. Slash commands, `!` shell
commands, and exit signals are never steered: such a draft, or any draft the run
does not accept, is taken as Enter would take it, and such a queued message stays
queued and is not skipped over. When idle, Enter starts a turn. Shift+Enter inserts
a newline when the terminal distinguishes it from Enter. Ctrl+J inserts a newline
on terminals that do not, including GNOME Terminal/VTE on Ubuntu; on Windows it
steers, since terminals there send Ctrl+Enter as Ctrl+J. xterm and Kitty
keyboard reporting is enabled only while the editor owns input and released for
menus and on exit.
Option+Backspace (Alt+Backspace) deletes the word before the cursor, like Ctrl+W,
including trailing whitespace. Spaces, tabs, and newlines separate words. Text
after the cursor is preserved. Your terminal must send Option as Alt/Meta for
this shortcut; legacy and modified-key encodings are supported.

Down past the newest history entry restores a nonempty original draft, even after
editing recalled text; undo recovers the edit. See [Input history](reference.md#input-history)
for the empty-draft behavior and queued-message editing.

Completion rows remain visible while a replacement lookup runs, but stale results
cannot be selected. Popup height changes reuse available space without adding
blank transcript lines on each key. Completion providers should be read-only.
Their errors are shown in the footer rather than ending the session; on menu
handoff or shutdown, a blocked synchronous lookup may finish in the background
and its result is ignored. A single daemon worker and a latest-only queue bound
this work; a stuck provider delays further lookups, not input or process exit.
While work or turn lifecycle
hooks are active, a `Working` label and spinner appear in the editor's top border.
The spinner uses the same pink `ACCENT` as tool names, while the label and border
stay muted. The indicator appears
without adding an input row or changing the draft. The indicator uses the editor's refresh cycle, adds no
background task, and is hidden while a full-screen interface owns the terminal.
The editor and transcript share a Termflow live cell buffer on the alternate
screen. Only changed cells paint. PageUp/PageDown and mouse-wheel input scroll
output without changing the draft. New output does not move a scrolled view.
A mouse drag selects painted cells, a double-click a word, and a triple-click a line, and
releasing the button copies them to the clipboard, with no line break where the panel wrapped a line.
An answer's code block wider than the panel pans sideways under a scrollbar; copies and selections leave the scrollbar out.
On exit, the retained transcript prints into native terminal scrollback.
Resize, theme changes, and returning from a menu repaint from the transcript.
Assistant Markdown renders again at the new width and theme once its part
ends; tool and command output rewraps, and a theme change repaints its colours
role by role. Output
coloured with `theme.color(...)` or the theme's diff and syntax colours follows
`/theme`; other colours stay as printed. The transcript includes startup and
plugin lifecycle output. `/reload` preserves it, including when a running session
upgrades from the older scrollback implementation. It keeps styling, not arbitrary
terminal controls.
Use `self.host.full_screen()` for widgets instead of printing cursor-control
sequences into the transcript. `run_worker` temporarily leaves the live panel
for full-screen widgets; output continues into the transcript without painting
until the widget closes. Inline questions keep the panel on screen.
The Termflow smoothing defaults match Code Puppy: responses use 12 ms ticks, a 0.5-second
catch-up window, and at least one character per tick; thinking uses 20 ms ticks,
a 0.4-second window, and at least two characters per tick, and renders as dimmed
Markdown after the `Thinking` heading on the same row. Plugins do not need their own redraw logic. Pending message previews appear
above the editor in execution order (`Follow-up:` for messages, `Command:` for
slash commands), and disappear when consumed. The preview is read-only; clipping
and flattening multiline text for display do not change the submitted text.
Control bytes are escaped in command results and errors, completion labels, queued previews, and prompt echoes
rather than being executed as terminal commands.
Esc in the live editor cancels active work, including turn lifecycle hooks,
without clearing the draft or requesting exit. While a plugin owns the screen,
its menu retains control of Esc.
Slash-command handlers already
run with the editor suspended; tool-driven widgets must take the screen explicitly:

```python
from pydantic_ai_pax.plugins import Plugin


class Chooser(Plugin):
    async def choose(self) -> str:
        async with self.host.full_screen():
            return await show_my_menu()
```

When no terminal shows the session and stdin is not a terminal either, as for
`pax --web` started from a script, a slash command's `run_worker` raises
`ValueError` saying the command needs a terminal, which the page shows as the
command's error. Built-in plugins call the internal helper `require_terminal()`
from `pydantic_ai_pax.ui.menus.menu_worker` before a prompt that reads the
terminal, such as a prompt_toolkit `PromptSession` (`instead='/NAME'` names a
command the page can run instead); this is an internal UI helper, not a stable
third-party API.

When no editor or stream is active, taking the screen is a no-op. It only settles
the screen; drawing, and restoring the terminal afterwards, is the widget's job. One
widget owns the screen at a time: a second `full_screen()` (from a parallel tool
call, say) waits for the first block to exit. Do not nest it inside itself.

### Declare your settings: `Plugin[Model]`

The JSON passed to `plugins add` is validated against the model named as the
class's first type parameter, and the result is `self.settings`. A parameter that is not a
pydantic `BaseModel` raises `TypeError` when the class is defined:

```python
from pydantic import BaseModel

from pydantic_ai_pax.plugins import Plugin, TurnEnd


class NotifySettings(BaseModel):
    sound: bool = True


class Notify(Plugin[NotifySettings]):
    async def on_turn_end(self, event: TurnEnd) -> None:
        if self.settings.sound:
            self.host.console.bell()
```

A plugin with no type parameter takes no settings (`NoSettings`), and rejects
any it is given. Bad or missing values fail at startup with a message naming
your plugin. A plugin with an agent dependency type names it second, as
`Plugin[NotifySettings, MyDeps]`.

`self.settings` is what the plugin loaded with. To edit settings from inside the
plugin, call `self.host.save_settings(model)` (see
[settings menu](#offer-a-settings-menu-def-settings_menuself));
`self.current_settings()` returns the latest validated settings from then on
without repeating the settings model class (outside a `Plugin` method, such as
in a `FieldSource`, call `host.settings(Model)`). Read them per run (for
example in a capability function returned from `get_capabilities`) so an edit
also reaches the next turn from a plugin command, without a reload.
`google_workspace` is a worked example. Pax ignores unknown names in its own
saved settings and preserves their values for other versions or branches. This
does not relax validation of plugin declarations, `self.current_settings()`, or
`self.host.settings(Model)`.

### Settings that need a feature: `Plugin.requires`

Every Pax on a machine shares one settings database, whatever code it runs: other
worktrees, branches, and installs. When a setting's valid values or meaning depend
on code that other builds may lack, declare the feature tags on your `Plugin`
subclass:

```python
class Fancy(Plugin[Options]):
    requires = {'mode': ['fancy-mode']}
```

`Plugin.from_host` passes `cls.requires` to `host.settings(cls.settings_type, requires=...)`
automatically, so subclasses do not need to override `from_host` just to tag
settings. When tags depend on the saved values themselves (as in `MCPPlugin`),
override `from_host` and pass `host.settings` a function that returns the tags
for the settings it is given:

```python
def tags(options: Options) -> dict[str, list[str]]:
    return {'mode': ['fancy-mode']} if options.mode == 'fancy' else {}


class Fancy(Plugin[Options]):
    @classmethod
    def from_host(cls, host: PluginHost[None]) -> Self:
        return cls(host, host.settings(Options, requires=tags))
```

Pax calls the function again for every later save, so a setting is tagged for the
value being saved. A dict passed as `requires` is fixed until the plugin loads
again, so never compute one from the settings.

The contract:

- **Feature names** are lowercase words joined by hyphens, such as
  `stock-bound-delegation`. A build lists the ones it supports in
  `SUPPORTED_FEATURES` (`pydantic_ai_pax/config/features.py`). Never rename or reuse one.
- **Keys** are the saved names, aliases included. An unknown key or a badly formed
  name raises `ValueError` at activation, or from `host.save_settings` when a
  function returns it for the settings being saved.
- **Writers attach tags for you.** `host.save_settings`, `/plugins add`,
  `/plugins enable` and `disable`, and the settings menus store them beside the
  declaration, in their own table. Your settings JSON never holds them.
- **A build that lacks a feature, or does not know its name, ignores that one
  setting.** It uses the built-in declaration's value, or your model's default,
  and keeps your other settings. It says so in the plugin's `/plugins` row and in
  the result of `/plugins enable` or `reload`, not at startup:
  `coder: ignored saved sub_agents (needs stock-bound-delegation); using defaults.`
  Reading never rewrites the database, and saving from that build keeps the
  ignored value and its tag. A tag goes away only when its value changes.
- **Tag only settings whose default is the safe choice.** Dropping a value means
  using the default, so a default must never be looser than what it replaces.
- **Builds older than tags ignore them** and apply every setting as before.
  Tags cannot protect those builds.

A capability class declared as `module:Class` has no `Plugin` subclass; Pax lists its
tags in `CAPABILITY_REQUIREMENTS`, keyed by that factory string.

If an untagged setting still makes a capability that Pax built from a
`module:Class` declaration (such as `coder`) raise `UserError` while a run is
set up, that turn fails closed with the plugin named, and Pax leaves that
capability out of later turns; `/plugins reload NAME` brings it back. Nothing is
retried, so no other capability is set up twice. Errors from the model, from tools, or
from a raising plugin handler still fail the turn as before, and capabilities an
`get_capabilities` returns, or that contain a `Hooks`, are never left out.

### Keep secrets in `/keys`: `KeyReference`, `SavedKey`, `host.save_settings`

Plugin settings are stored in plaintext SQLite, so a token, API key, or client
secret must never be one of them. Keep the secret in the named API key store that
`/keys` manages, and put only its name in your settings. Use the conventional
uppercase variable name as the label, such as `GITHUB_TOKEN` or `SLACK_BOT_TOKEN`,
so plugins that need the same credential share one key; replacing it in `/keys`
reaches all of them. The label does not export or read an environment variable.

```python
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.capabilities import AgentCapability

from pydantic_ai_pax.plugins import KeyReference, Plugin, SavedKey


class MySettings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    token: KeyReference = Field(default_factory=lambda: KeyReference(name='MY_SERVICE_TOKEN'))


class MyPlugin(Plugin[MySettings]):
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        auth = SavedKey(name=self.settings.token.name, setup='Add MY_SERVICE_TOKEN in /keys.')
        return (MyService(auth=auth),)  # your capability, taking an `auth` function
```

`SavedKey` is a capability `auth` function. It looks the key up on every run and
raises with `setup` when the key is missing, so a deleted key fails closed rather
than falling back to something else. To let the user choose a key, call
`choose_key` (below): it returns a `KeyReference` to a saved key or to a new one
it saved, or `None` when cancelled. Then call `self.host.save_settings(settings)`
with the new reference. It saves your plugin's declaration as `plugins add`
would, and `self.current_settings()` (or `self.host.settings(Model)`) returns the
new values from then on.

### Offer a settings menu: `def settings_menu(self)`

Return a `SettingsMenu` from `settings_menu` to give the plugin a settings menu.
Pax opens it when the plugin is turned on (Enter or Space in `/plugins`, `/plugins enable`,
or `/plugins add`), on `c` in `/plugins`, and on `/plugins configure NAME`, with
the shared field editor `/set` uses. Searchable terminal lists that offer Space
cycling use `/` to start searching. While searching, printable characters,
including Space and `R`, are query text. Enter ends search and keeps the matches,
so hotkeys act on them; `/` resumes search. Esc clears the search or retained
filter first; with no filter, Esc closes. Searchable lists without eligible rows
filter as you type and keep uppercase `R` as the reset key.

Outside search, Space cycles rows with more than one declared `FieldRow.choices`
value, excluding rows mapped in `SettingsMenu.actions` or `SettingsMenu.menus`.
Space selects the next choice in declaration order, wrapping from the last to
the first. An unset or unlisted current value starts at the first choice. Each
change saves immediately, keeping the selection and scroll position. Model,
theme, spinner, and other declared option lists participate. Free-text rows,
rows without choices, and single-choice rows do not cycle; action and submenu
rows retain their Enter-only flow. Enter still opens the row's editor or choices.
`R` resets the highlighted row (`r` in nonsearchable menus, which have no search).
**Save & close** only leaves with edits already saved. The menu is declared,
not run, so it is not tied to the terminal.

A `SettingsMenu` (from `pydantic_ai_pax.plugins`) has:

- `source`, your `FieldSource`: its `title`, its `rows()` (a `FieldRow` each), and
  `current`, `problem`, `apply`, and `reset` for a row. Each method is synchronous
  and may block, such as on the keyring, so Pax calls them off the event loop.
  The typed editor opens holding `current(row)` unless it equals the row's `default`,
  so return text the user could type back, or the default, and mark a row whose
  value must stay hidden `secret=True`.
  `apply` and `reset` save the change with `self.host.save_settings(model)` as the
  user makes it and return a line to show.

  For a Pydantic settings model, use `ModelFieldSource` (from `pydantic_ai_pax.plugins`
  or `pydantic_ai_pax.plugins.menus`) instead of writing a `FieldSource` by hand:
  `ModelFieldSource(self.host, MySettings, title='My Plugin', rows=...)` reads and
  saves through `host.settings` and `host.save_settings`, formats `current`, validates
  typed text in `problem`, coerces `bool` and JSON fields from the model's field types,
  and implements `apply` and `reset`. In `current`, an unset (`None`) value shows the
  row's `default` when the model field defaults to `None` and `(not set)` otherwise; a
  non-`None` value on a `secret=True` row shows `(hidden)`; non-string values are
  formatted as JSON (for example, `tags` shows as `["a", "b"]`). Pass `rows` as a
  sequence or a zero-argument callable, or subclass `ModelFieldSource[MySettings]` and
  override `rows`, `current`, `parse`, `updated`, `apply`, `reset`, or `save` for custom
  rows.
- `actions`, for rows that need more than one value typed or picked, such as
  choosing a `/keys` entry or signing in: the row's key maps to an async function
  that takes a `Dialogs`, asks through it, saves, and returns the lines to show.
  Return them as a `CloseMenu` (`return CloseMenu(['Installing…'])`) to close the
  terminal's menu as well, for an action that starts what the menu is for, as
  `/update`'s **Update…** does; the web UI shows the lines as after any action.
- `menus`, for rows that open another `SettingsMenu`, such as each saved model's
  settings in `/model`'s menu: the row's key maps to a zero-argument callable that
  builds it when it opens. Leaving it returns to this menu, in the terminal and in
  the web UI, which shows it beneath the row. `actions` and `menus` are looked up each
  time a row is chosen: a plain `dict` keeps the rows it was built with, so a row an
  action adds meanwhile opens its menu once the menu is built again, while a `Mapping`
  that computes its keys when read gives that row its menu at once.
- `searchable`, whether the terminal list can be filtered (default `True`): `/`
  starts search when the list offers Space cycling; otherwise, typing filters.

In the terminal, the titles, labels, descriptions, and notes you give a menu, and the titles, labels,
placeholders, descriptions, `check` reasons, and `wait` and `view` text you pass to `Dialogs`, are
plain text: control characters other than line breaks and tabs, colour codes included, are shown
escaped. A `FieldRow`'s `preview` keeps its colours.

`Dialogs` asks the user wherever the menu was opened, and every method waits for the
answer. Backing out returns `None` or `False`, never raises:

| Method | Asks for |
|---|---|
| `choose(title=..., options=[Option(value=..., label=..., description=...)], current=..., description=...)` | one of the options; returns its `value` |
| `text(title=..., label=..., placeholder=..., initial=..., secret=..., check=..., description=..., multiline=...)` | typed text, masked when `secret`; `check` says why non-empty text is not acceptable, and `description` says more above the input, such as where to find the value. `multiline=True` takes text with line breaks, never masked: `$VISUAL`, `$EDITOR`, or a built-in editor in the terminal (reopened with `check`'s reason until it accepts the text), a text area in the web UI |
| `confirm(title=..., yes=..., no=..., description=...)` | `yes` or `no`, with `no` selected first |
| `wait(title=..., description=..., task=...)` | nothing: it runs `task(show)` behind a screen the user can cancel, showing the latest text passed to `show` (a sign-in link, a code), and returns whether it finished |
| `view(title=..., text=...)` | nothing: it shows `text` read-only, scrollable (a pager in the terminal), until the user closes it |

A `FieldRow` with an action may set `button`, what the web UI's button for it says, such as
`View…`; otherwise it says **Change…** for a row with a value or a secret, else **Open…**. A
`Dialogs` of your own, such as one passed to
`host.command_menu`'s actions, needs `view` and `text`'s `multiline` too.

```python
from functools import partial

from anyio import to_thread

from pydantic_ai_pax.plugins import Dialogs, FieldRow, ModelFieldSource, Option, Plugin, SettingsMenu

_SOUND = FieldRow(key='sound', label='Sound', description='Alert sound.', default='bell')
_ROWS = (
    _SOUND,
    FieldRow(
        key='enabled',
        label='Enabled',
        description='Play sound on completion.',
        default='true',
        choices=('true', 'false'),
        allow_custom=False,
    ),
)


class Notify(Plugin[NotifySettings]):
    def settings_menu(self) -> SettingsMenu:
        source = ModelFieldSource(self.host, NotifySettings, title='Notify', rows=_ROWS)
        return SettingsMenu(source=source, actions={'sound': partial(self._pick_sound, source)})

    async def _pick_sound(self, source: ModelFieldSource[NotifySettings], dialogs: Dialogs) -> list[str]:
        current = await to_thread.run_sync(lambda: source.settings.sound)
        sound = await dialogs.choose(
            title='Notification sound',
            options=[Option(value='bell', label='Bell'), Option(value='chime', label='Chime')],
            current=current,
        )
        if sound is None:
            return []
        return [await to_thread.run_sync(source.apply, _SOUND, sound)]
```

When the saved settings changed, Pax loads the plugin again after the menu closes,
so a fresh instance is built from them. The built-in `compaction` plugin is a
complete example. In the terminal the whole menu, its actions' dialogs included,
keeps the screen to itself until it closes.

Declare every menu with `settings_menu()`; an action can open further dialogs through
the `Dialogs` it is given. Calling `self.configure()` opens the declared menu, as a
command can. Before 1.0 a plugin could override `configure()` to show a terminal-only
menu; from 1.0 defining a plugin class that overrides it raises `TypeError`.

Plugin settings are plaintext SQLite. Never save a token, API key, or client
secret in them: keep it in `/keys` with `choose_key` or `save_key`, save only
its name as a `KeyReference`, and call `resolve_key` when connecting, so a key
replaced in `/keys` applies and a deleted one fails closed. Name a new key with
the conventional environment-style label (`GITHUB_TOKEN`, `ORDINAL_ACCESS_TOKEN`)
so plugins that need the same credential share it. The label is only a name; it
does not export or read an environment variable.

For a token row, `await choose_key(name=..., label=..., dialogs=...)` (from `pydantic_ai_pax.plugins`)
offers the saved `/keys` by name, or a masked input when no keys are saved. Pass
the `Dialogs` your settings menu action receives, so it asks wherever the menu was
opened. `check`, if given, raises `ValueError` for a picked or typed value the
service would reject. It runs in a worker thread, so it must be a blocking,
thread-safe callable, and it is abandoned if the user cancels. It saves a new
value under `name` only after confirming a replacement, and returns a
`KeyReference` to persist in place of the secret, or `None` when the user backed
out. The built-in `slack` plugin is a complete
example.

When a plugin keeps its chosen key name in Pax's credential store rather than in
plugin settings, `pydantic_ai_pax.plugins.keys.KeySlot(account, *, default_name, service, setup)`
stores only the reference under `plugin-key-<account>`, separate from provider
logins and built-in slots. Pick a lowercase `account` unique to your plugin
(letters, digits, hyphens, and underscores, such as the plugin's own name) so two
plugins do not share or clear one slot. `/keys` discovers every slot, refuses to
rename a key it uses, and shows `setup` in save and rename errors. A `KeyReference`
saved in plugin settings is protected from renames the same way:

- `.load()` returns the saved `KeyReference | None`.
- `.resolve()` returns the key's current value, failing closed with `UserError`
  if the key was deleted from `/keys`.
- `.save(ref)` saves a reference under the `/keys` lock.
- `.clear()` forgets the slot reference without touching `/keys`.
- `await .choose(dialogs, *, label=None, check=...)` runs `choose_key` (forwarding
  optional `label` and `check`, which runs in a worker thread as there) and saves
  the picked reference.
- `.pick_action(*, label, chosen, unchanged=(), check=...)` returns a settings menu
  action that runs `.choose` and answers `[chosen(reference)]`, `unchanged` when the
  user backed out, or the error when the key was rejected or deleted meanwhile.
- `.display(*, unset, invalid=...)` returns the chosen key's name for a row, `unset`
  when none is chosen, or `invalid` when the saved choice cannot be read.
- `.note(unset=...)` returns a short status line for a settings menu `FieldRow`:
  `unset` (default `''`) when no key is chosen, `''` when the key is present in
  `/keys`, or a short note when the key is missing, invalid, or unreadable.

Users can clear an orphaned slot left behind by a removed plugin with
`/keys forget <account>`.

### Sign in only when the user asks: `plugins.sign_in`

Pax waits for every plugin to load before the first prompt, and a prompt waits
for its tools. A browser sign-in started there that the user cannot finish holds
everything up. So a plugin signs in only when the user asks, from its settings
menu or a command, and runs use only what is already stored.
`pydantic_ai_pax.plugins` (and `pydantic_ai_pax.plugins.sign_in`) provides one way to do that:

- A `SignInMethod` is one service's sign-in: `service`, `setup` (the command that
  signs in), `signed_in()`, `async sign_in(show=...)`, and `sign_out()`.
  `OAuthSignIn(name=..., service=..., setup=..., url=...)` (from `pydantic_ai_pax.plugins`) is
  the one for an MCP server with OAuth (FastMCP's flow, with tokens in the keyring
  as `/mcp` keeps them). Its `client()` builds a run's connection, which uses and
  refreshes the stored tokens and raises `SignInRequiredError` instead of opening a
  browser. `method.for_run(build)` returns a per-run capability function that returns
  `None` while signed out and `build(method.client())` once signed in.
- `await is_signed_in(method)` checks `method.signed_in()` off the event loop and
  returns `bool` (`False` when unreadable).
- `await sign_in_now(method, dialogs)` signs in behind a waiting screen that shows
  what `sign_in` passes to `show` (a link, a code). Esc cancels it. It returns the
  message to show: signed in, cancelled, or why it failed. Pass the `Dialogs` your
  settings menu action receives, so the screen shows wherever the menu was opened;
  without one, it shows in the terminal. In the terminal, each URL in that text is a
  clickable link, and a line that holds one is folded at the pane's width, so put the
  URL on its own line. URLs over 2,048 characters, or with control characters, stay
  plain text. While the screen is open, the session being handled reports the
  user wait `SIGNING_IN` (`'a sign-in'`), so its `LiveSession.waiting_for` reads
  that value and the web UI and live registry show it as waiting.
- `sign_in_command('NAME', method)` is `/NAME [login | logout | status]`, with
  `during_turn=True` so bare `/NAME` reports sign-in status mid-turn.
  `sign_in_subcommands(method, *, dialogs=None)` returns that handler dict
  (accepting a `SignInMethod` or a zero-argument callable returning one) for
  merging into `Command.subcommands` when a command adds or overrides
  subcommands of its own.
- `await run_subcommand(method, args, dialogs=None)` is the arg-list form of the
  same words (with `[]` mapping to `status`, and `None` for any other words) for
  commands that parse `args` themselves alongside `SUBCOMMANDS`.
- In `on_session_start`, `await warn_if_signed_out(method, host.console)` prints
  how to sign in. Return `method.for_run(build)` (or a per-run capability factory
  that returns `None` while `await is_signed_in(method)` is false) from
  `get_capabilities`, so signing in applies to the next prompt.

The built-in `day_ai` plugin is a short, complete example.

### Sign in through the browser: `PKCESignIn`

For a service whose OAuth needs a registered app but accepts PKCE instead of a
client secret (a public client), describe the app once and let Pax run the
authorization-code flow, keep the tokens, and renew them:

```python
from pydantic_ai_pax.plugins import PKCESignIn, PublicClient

client = PublicClient(
    authorize_url='https://example.com/oauth/authorize',
    token_url='https://example.com/oauth/token',
    client_id=settings.client_id,  # public: plugin settings may hold it
    redirect_uri='http://localhost:53119/example/callback',  # registered with the app, fixed port
    scopes=('read',),
)
sign_in = PKCESignIn(client=client, account='example-oauth', service='Example', setup='/plugins configure example')
```

`await browser_sign_in(sign_in, dialogs)` (from `pydantic_ai_pax.plugins`) signs in from a settings
menu behind a waiting screen that shows the URL, through the `Dialogs` the menu's
action receives, and returns `False` when the user presses Esc. Outside a menu, `await sign_in.sign_in()` opens the browser directly.
Before each run, `await sign_in.token()` returns an access token, refreshing it
first when it expires within five minutes and saving a rotated refresh token. It
raises `UserError` naming `setup` when there is no usable sign-in, so a plugin can
turn its tools off with that message. Refreshes are serialized across Pax
processes, because a service that rotates refresh tokens invalidates the old one.
Token responses may report errors the standard way or, like Slack, with HTTP 200
and an `error` field; both are handled. The tokens are stored under `account` in
the credential store with the scopes the service granted, tied to the Client ID.
Changing the app, or asking for scopes the sign-in did not grant, means signing in
again. Services with Dynamic Client Registration need none of this: add them as
`/mcp` servers with OAuth.

### Forget them on removal: `Plugin.credentials`

List the `KeySlot`s and `SignInMethod`s your plugin keeps in its `credentials` class
attribute. `/plugins remove` clears each slot and signs out of each sign-in, unless
another enabled or loaded plugin lists the same one. `/plugins disable` keeps them, so turning the
plugin on again needs no new sign-in. Pax reads the list from the loaded plugin, or
from the class a module declaration names (a built-in, or one added with
`/plugins add NAME module`), importing it if needed. A drop-in file, a Git checkout
or a project's declaration that is not loaded is never imported, so removing it
forgets nothing and, while it is enabled, it keeps nothing; run `/NAME logout`
first. Removing a drop-in file only disables it, so it keeps them. Removing a
built-in resets it, so it stays, and forgets them all the same.

```python
class ExamplePlugin(Plugin):
    credentials = (KEY_SLOT, sign_in)
```

### Stay on under `freehand`: `Plugin.shapes_context`

While the `freehand` plugin is on in purist mode, every other plugin that changes what the model is sent (instructions,
tools, history, requests, or prompts) stays off, shown as `included in freehand (purist mode)`. A plugin counts as one unless its class
sets `shapes_context = False`, as one that only shows, reports, or records should. A drop-in file or a project's
declaration is not imported to read it, so it always counts.

```python
class ExamplePlugin(Plugin):
    shapes_context = False
```

### Reach the conversation and the status row: `host.conversation`, `host.status`

`host.conversation` is the retained history: `messages` is a snapshot,
`auxiliary_usage` returns a tuple of `AuxiliaryUsage` entries (exported from
`pydantic_ai_pax.plugins`, with `source: str`, `usage: RunUsage`, and
`unpriced: tuple[str, ...]` naming models whose responses had no price data),
`await record_usage(source, messages, *, conversation_id=None)` aggregates usage and
unpriced models from the `ModelResponse`s in `messages` (such as `(response,)` or
`result.all_messages()`) into `/cost`, `/usage`, and the footer cost without
modifying `messages`, `await commit_messages(...)` persists and swaps history between turns,
`await compact_history(*, focus=None, reason='manual', capabilities=())` compacts retained
history through the conversation's agent (`AbstractAgent.compact_history`) and commits only
when a capability compacts (`result.compactions` is non-empty) (`capabilities` is typed
`AgentCapability[object]` because deps are contravariant, so pass a capability that does not
depend on deps, such as an inline `NativeCompaction()`, or construct a deps-typed one, such as
one stored from `get_capabilities`, so it infers as `object` here),
`model` is the model chosen for this conversation or `None` for Pax's unchosen default (the value
recorded as `ConversationSummary.model`, for comparing against saved summaries), and `await resolved_model()`
is what the next prompt actually runs on. A capability that selects a model, such as
Logfire's `AgentControl`, can replace Pax's default per request; `resolved_model()` and the
status row still name the selected one, and `/compact` and session naming (without a
`sessions.naming_model`) run on it. It isn't entered: `async with` it around requests you send,
so its client closes after them, unless `model` is `None`: the agent's own model may be in use by a
run or task, so never enter that one. `conversation_id` is the ID `--resume` restores it by, and
`title` its saved title (`None` until the first prompt or a `/rename` is saved); `on_conversation_changed` says
when either changes. `await resume(conversation_id)` switches to a saved conversation and
shows its history, as `/resume ID` does, returning the notice to show: it only restores
history, never runs the model or replays a tool. Call it between turns, for example from
`on_session_start`; it raises `RuntimeError` during a run, `LookupError` for an unknown ID,
and `ValueError` for a conversation saved in another directory or when persistence is not
configured.
`resume(conversation_id, allow_other_directory=True)` continues a conversation saved in another
directory in this one instead, as confirming it in the `/resume` browser does: tools then run
in this directory, and the saved conversation keeps its original one. A conversation
still running in another process is not taken over: the newest unarchived copy Pax made to
continue it that no other process runs is resumed, else a new copy, and the notice says which.
When the conversation or its title changed, every loaded plugin, the caller included, then
receives `on_conversation_changed`; when the ID changed, the status row starts afresh.
Resuming the conversation already held only shows its history again. An in-memory
`Transcript` has nothing saved, so its `resume` raises `LookupError`.

A captured `!command` runs locally or in the conversation's `/workspace` sandbox, and is refused, running
nothing, when the workspace the conversation last worked in isn't available. A command that runs appends a
`ModelRequest` with one `ShellOutputPart` (`pax.shell_output`) holding the completion status,
stdout and stderr. Match
`ShellOutputPart` from `pydantic_ai_pax.runtime.shell_parts` to read the output from `host.conversation`. Its `command` and `exit_code`
fields identify the run, and its source is `ToolResultSource(tool_name='user_shell')`.
On the next prompt the model receives the output as framed, untrusted data, not user text.

Commands that take over the terminal (`!!command` or a full-screen program such as `!vim`)
save the same part with only the completion status. Neither kind of shell
line starts an agent turn or fires turn hooks.

`host.session_id` is the current saved conversation ID, following `/clear` and
`/resume`. During a run it identifies that run's conversation, including a
background fork. It is `None` while startup resume is selecting a conversation,
or for a host without session persistence. Custom hosts can supply a
`session_id` callback to read their current ID.

`host.settings_database` is the exact settings file this process uses (`--database`,
or the default `config.db`). A host built outside the shell has `None` unless it
supplies `settings_database=`. Process-scoped plugins see the same path in every
session; it does not follow `host.live.current()`.

`host.default_settings` holds the settings of Pax's built-in declaration with this plugin's id, when its
factory matches the loaded one: `DEFAULT_PLUGINS`' for custom launchers, `STOCK_PLUGINS`' for the CLI. It is
never a repository's `.pax/settings.json` declaration, and it is empty for every other plugin. A settings menu can
reset a row to it rather than to the model's default, as `coder`'s does.

`host.directory` is the directory the session works in: where its runs' file and
shell tools work, and where its `AGENTS.md`, skills, `.pax/settings.json`, and MCP
project files are read. Never read `Path.cwd()` or call `os.chdir`: Pax does not
change the process's working directory after startup, and under `pax --web` each
session has its own directory. Resolve a relative path against `host.directory`,
and start a subprocess with `cwd=host.directory`. A host built outside the shell,
such as in a test, has the current directory, unless it was built with
`directory=`, a function returning another.

`host.warn(message)` and `host.info(message)` print a themed warning or
informational notice to `host.console`. Rich markup is not read, and control
characters other than line breaks and tabs are shown escaped, colour codes
included.

`host.status` is the footer's state: `context_tokens` and `context_window`
render as compact used/max, such as `128k/1m`; `None` renders as `?`. Only set
`context_window` for a known capacity, not an assumed fallback. Set
`context_alert` to paint the figure in the warning colour. The built-in
`compaction` plugin fills these fields from Harness usage events, including an
explicit window override, and clears the window when unloaded. Until a turn on the
selected model has run in the conversation, a `None` `context_window` shows
`model_window`, that model's known window, which the shell sets; an empty
conversation reads `0`, and a resumed one its last response's context. A host built
outside the shell gets an in-memory `Transcript` and a detached `Status`, so
tests need no special case. The status row itself is Pax's; a plugin adds to it
with `get_status_segments`. `cost` is the combined retained-history and auxiliary cost; when retained
or auxiliary responses omitted usage information, the shell sets `cost_is_lower_bound` and the
row prefixes the value with `>=`. While the main run waits on a sub-agent, the row
shows that sub-agent's figures instead, unless the turn is stopping after an interrupt.
These fields keep the main conversation's values meanwhile and show again when it
settles. Plugin fragments stay with the main footer's `plugins` field, subject to its
visibility and position.

`interrupting` says whether the turn is stopping after Esc, Ctrl+C or `interrupt()`:
`None` when it isn't, `''` before a cleanup stage is named, else the stage
(`'saving turn'`, `'closing model'` or `'stopping tasks'`). While it is set, `activity`
reads `interrupting` or `interrupting: <stage>`. The shell owns it: read it, but don't
call `set_interrupting`, which holds `activity` until the shell releases it.

The shell owns `assistant_age`, the optional time since nonempty main-assistant
text. Thinking, tools, user messages, and descendants do not reset it, even while
a sub-agent's figures are focused. `FooterActivity` in `runtime/footer_activity.py`
persists the locally observed live text time in `ModelResponse.metadata` under
`pax_last_text_at` only while `assistant_age` is enabled, without changing the
response timestamp or provider payload. Disabling the field stops those writes
without erasing existing metadata.
Resume, rewind, and conversation switches restore it from the retained textual
response; older history without that metadata falls back to that response's
timestamp. No textual response means no age figure. This uses the existing editor
refresh cycle, not a plugin timer. See the [status-line reference](reference.md#status-line)
for layout controls and all built-in fields.

Task duration labels in the panel, completion rows, and `/tasks` use at most three
nonzero units; days omit seconds. Zero and negative durations show `0s`. From 30
days, a known start shows its local `%b %d` date, such as `Jan 02`. A completed
task's duration stops at its finish time. `TaskInfo` timestamps, event durations,
and task expiry retain their machine-readable values and lifecycle semantics.

The double-Esc rewind menu also uses `commit_messages` between turns. It removes
the selected prompt and later history, but does not undo plugin state, file
changes, or other tool side effects. It never replays tools or fires turn hooks.

### Add to the status row: `get_status_segments()`

Each segment is a function that takes no arguments and returns a short string,
or a `StatusLink` to show a link.
All plugin fragments form the `plugins` group in `display.footer_fields`, in
registration order. The default layout places it after `activity`. Users can
hide or move the group without unloading plugins; individual fragments do not
have layout keys. A fragment is dropped when its plugin unloads. The built-in
row accents output-token counts and tool names using the selected theme;
reordering preserves those styles, and plugin fragments stay muted.

See the [status-line reference](reference.md#status-line) for layout controls,
defaults, validation, cross-build compatibility, and direct JSON examples.

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import Plugin, StatusSegment


class Where(Plugin):
    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (lambda: self.host.directory.name,)
```

The row is repainted about ten times a second while Pax works and once a second
while the editor sits idle, so `fn` runs that often: keep it cheap, synchronous,
and free of blocking IO. Return `''` to contribute nothing for a frame.
When the row is too narrow, the `plugins` group is hidden after the output count,
cost, working directory, and other optional fields, and before the model; see the
[status-line reference](reference.md#status-line). Fragments are readable
text only; the colours in the row belong to Pax. A fragment that raises shows
its error name in the row instead, so one broken plugin cannot take the footer
down.

Return `StatusLink(text=..., url=...)` from `pydantic_ai_pax.plugins`
to show a link. The row shows the text followed by `↗`, and a click on it opens
the `http` or `https` URL in your browser. Other places that show the row, such
as the line prompt, show only the text. The built-in `workspace` plugin uses one
for `watch live ↗` while computer use is on.

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import Plugin, StatusLink, StatusSegment


class Docs(Plugin):
    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (lambda: StatusLink(text='docs', url='https://pydantic.dev/docs/ai/'),)
```

### Let the user stop background work: `background_work()`

Return a `BackgroundWork` for each thing the plugin has running or scheduled for the current conversation. After Esc,
Pax lists them with its own background tasks and shell jobs, and [Ctrl+X](reference.md#interrupting-a-turn) awaits
each one's `stop`. Pax calls the method for the list and for each Ctrl+X, so read live state and don't block. The same
work must keep its `id` between calls. The built-in `timers` plugin lists its pending timers this way.

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import BackgroundWork, Plugin


class Watch(Plugin):
    watching = False

    def background_work(self) -> Sequence[BackgroundWork]:
        if not self.watching:
            return ()
        return (BackgroundWork(id='watch', kind='file watch', plural='file watches', name='src/', stop=self.stop),)

    async def stop(self) -> None:
        self.watching = False
```

### Show a page beside the conversation: `get_side_panels()`

The [web UI](../PLUGINS.md#web-this-session-in-your-browser) shows each `SidePanel` as a button at the top
right that opens a resizable panel on the right. A panel names itself (`id`, `title`, and
`icon`, `panel` or `traces`) and has a `view`: an async function returning a `PanelView`, an
`http` or `https` `url` to show, or a `note` saying why there is none, such as how to set the
plugin up. With no `url`, the panel shows the note and a button that opens the plugin's settings.

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import PanelView, Plugin, SidePanel


class Dashboard(Plugin):
    def get_side_panels(self) -> Sequence[SidePanel]:
        return (SidePanel(id='board', title='Dashboard', view=self.board),)

    async def board(self) -> PanelView:
        return PanelView(url=f'https://dash.example.com/sessions/{self.host.session_id}')
```

The page asks for every view when it connects, when the conversation changes, when a turn starts
or ends, after each command, and, while a turn runs with a panel or its window open, every few
seconds, so the page can follow the conversation. Keep `view` quick: cache what needs the network.
A view that raises, or takes more than ten seconds, shows that in the panel instead, and a `url`
that is not a well-formed `http` or `https` address with a host is refused.

Only `https` pages, or `http` pages on `127.0.0.1` or `localhost`, can be framed: the web UI's
own `Content-Security-Policy` allows no others. For those, the server reads the response headers,
at the page's address without the query, until it has them once, and frames the page only when
its `Content-Security-Policy` `frame-ancestors`, or without one its `X-Frame-Options`, lets the
web UI's address show it; a browser would draw an error box instead. The server follows no
redirect, so a page that redirects or answers an error is not framed, nor one that does not
answer within five seconds; those are read again next time. Otherwise the panel offers to open the page in a
window beside Pax's, and points that window at the view's new `url` as it changes.

### Offer a spinner: `get_spinners()`

Adds a working animation to `/spinner`. The user selects it there or with
`/set display.spinner NAME`; offering it does not select it.

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import Plugin, Spinner, build_spinner


class Wave(Plugin):
    def get_spinners(self) -> Sequence[Spinner]:
        return (build_spinner('wave', ['~   ', ' ~  ', '  ~ ', '   ~'], interval=0.1, description='a small wave'),)
```

Frames are capped at 40 characters and padded to one terminal width, and
`interval` is clamped to 0.02-1 seconds per frame (0.2 by default). A blank or
spaced name, an empty frame list, or a control character in a frame raises
`ValueError` during activation. A plugin spinner replaces a builtin of the same
name; the user's `spinners.json` replaces both. Unloading the plugin removes it,
and a selected spinner that is gone shows the default `working`.

### Run models under your own prefix: `get_model_providers()`

Makes `PREFIX:NAME` a model Pax can run, for a Pydantic AI `Model` that no core
provider builds, such as one authenticated with a subscription login:

```python
from collections.abc import Sequence

from pydantic_ai.models import Model

from pydantic_ai_pax.plugins import ModelProvider, Plugin


def resolve(name: str) -> Model:
    return MyModel(name, provider=MyProvider())


class MyService(Plugin):
    def get_model_providers(self) -> Sequence[ModelProvider]:
        return (ModelProvider(prefix='my-service', resolve=resolve, models=('fast', 'smart')),)
```

`models` are listed under the prefix in `/model add` and completed by `/set model`
and `/model add`; any other `my-service:NAME` can still be typed. `resolve` gets
`NAME` without the prefix. Pax calls it in a worker thread before every run with
one of these models, so reading the keyring there is fine, and a sign-in made
since the last run applies. Pax enters the model it returns and closes it when
the run ends, or, while tasks the run delegated still run, after a later run or
when the session ends; one built for `/compact` or session naming closes when
that request ends. Raise `UserError` naming the setup step when it cannot build
the model; the run fails with that message, unless a pool runs on other accounts
(see below).

The prefix starts with a lowercase letter, followed by lowercase letters, digits,
and hyphens. It cannot be one Pydantic AI or Pax already runs, aliases included
(`anthropic`, `openai-chat`, `azure`, `openai-codex`, `openai-compatible`, `vllm`, `deepinfra`,
`orcarouter`, `refuseless`, `synthetic`, ...): that raises
`ValueError` during activation. Only a name with a colon is looked up, so a bare
`my-service` is never routed to the plugin. When two plugins register one prefix, the later one
wins. Unloading the plugin removes the prefix; a saved model under it stays in
`/model`, and runs with it fail as an unknown provider until the plugin is enabled
again. Users can remove an unused model and its saved settings with **Ctrl+D** or **Delete** in
`/model`, after confirmation. The current model, the saved default, and models
`sessions.naming_model` or `run.decision_model` names are protected; select another
model or change the setting with `/set KEY VALUE` first. Deleting
a model does not unload its plugin or delete provider credentials.

`/model settings` offers generic controls (max tokens, temperature, custom
parameters) for plugin models. When `resolve` returns a model class of a provider
Pax knows, such as an `AnthropicModel` subclass, set `settings_from='anthropic'`
(or `'openai'`, `'openai-chat'`, `'google'`) on the `ModelProvider` and these
models get that provider's controls instead, such as Claude's thinking mode and
effort, and the status row shows that provider's known context window for them
before a turn measures one. Any other value raises `ValueError`.

When Pax resolves a `claude-code` model, directly, through a profile or in a chain,
and it is an `AnthropicModel` using `AsyncAnthropic`, Pax adds a response hook to
its HTTP client. Existing hooks remain in place. Pax keeps the same client and
authentication, and leaves the SDK's normal retry budget unchanged.

The hook stays for that client's lifetime. It also applies to Messages API requests
the plugin makes on its own with that client, outside the resolved model. When a
`POST` to `/v1/messages` or `/v1/messages/count_tokens` gets a 429 asking for a wait of
over 60 seconds, the hook sets `x-should-retry: false`. The SDK then raises at once
instead of sleeping. The typed error keeps the status, body and other headers,
including `Retry-After` and quota/reset headers. Its `x-should-retry` value is Pax's
local veto, not the provider's original retry decision. Other requests on the client,
such as account usage, are unchanged.

Pax does not add this hook for other prefixes or preconstructed models that bypass
resolution. Sharing an already-decorated HTTP client also shares its policy. A
configured fallback chain can advance normally; without one, Pax ends the turn
visibly and keeps its history.

The built-in `/effort [VALUE|reset]` shortcut uses the active model's
`/model settings` effort control, including a plugin provider's `settings_from`
mapping. It saves values under the plugin model identifier, not the mapped provider.
Custom effort body parameters take precedence; `/effort` identifies these overrides
and asks you to remove them before saving a native effort value.

### Add a sign-in to `/login`: `get_logins()`

`/login NAME` signs in to a subscription: `openai-codex`, `github-copilot`, and
`claude-agent` ship with Pax, named after the model prefix each one unlocks (the
earlier `codex` and `copilot` still work), and bare `/login` asks which one to run. A plugin whose
models need a sign-in adds its own name next to them, ideally its model prefix:

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import ModelProvider, Plugin, PluginLogin

PROVIDER = ModelProvider(prefix='my-service', resolve=resolve, models=('fast', 'smart'))


async def sign_in() -> str:
    ...  # run the OAuth flow, save tokens to the keyring
    return 'Signed in to My Service.'


class MyService(Plugin):
    def get_model_providers(self) -> Sequence[ModelProvider]:
        return (PROVIDER,)

    def get_logins(self) -> Sequence[PluginLogin]:
        return (PluginLogin(name='my-service', handler=sign_in, models=PROVIDER.names),)
```

`/login my-service` awaits `sign_in` and shows the message it returns, and `/login`
completes the name. Raise `UserError` when signing in fails, and keep tokens in the
keyring, never in plugin settings. The name uses the same format as a model prefix
and cannot be one of Pax's sign-ins, which raises `ValueError`; when two plugins
add one name, the later one wins. Unloading the plugin removes it.

Once the sign-in succeeds, `models` (as `PREFIX:NAME`, such as the provider's
`names`) are added to the saved model list, so `/model` and `/model settings`
offer them without adding them first. A failed sign-in adds nothing.

### Ask for one line under printed output: `read_line`

A sign-in often prints a URL and then asks for something to paste back, such as
the address the browser ended on. Print with `host.console`, then ask with
`read_line` from `pydantic_ai_pax.plugins`:

```python
from pydantic_ai_pax.plugins import PluginHost, read_line


async def sign_in(host: PluginHost, authorization_url: str) -> str:
    host.console.print(authorization_url, markup=False, highlight=False)
    pasted = await read_line(
        'Or paste the address your browser ended on (Esc cancels): ', console=host.console, hidden=True
    )
    if pasted is None:
        return 'Sign-in cancelled.'
    ...
```

The prompt and the typed answer are pinned under the transcript, the way
`ask_user` shows its questions, so the URL stays on screen above them. It returns
the answer when the user presses Enter, and `None` on Esc or Ctrl+C. Pasting
works, and pasted line breaks are dropped. Pass `hidden=True` to show how many
characters were typed instead of the text, for an answer that carries a secret
such as an authorization code. Cancelling the task that awaits it, because the
browser's callback won the race, closes the prompt. A slash command or
`/login` handler can call it directly; a tool or hook asking mid-run takes the
screen first, inside `async with host.full_screen()`. Without the live editor it
is a plain terminal prompt. Where Pax has no terminal and the web UI runs, it is
a dialog in the page, titled with the prompt; what you printed is not shown there.
Esc cancels that dialog too, so keep any other terminal-only key hint out of the
prompt.

Do not draw a prompt yourself from a `run_worker` operation. By default
`run_worker` takes the live panel, and the transcript with your URL, off the
screen while the operation runs.

### Several accounts: `resolve_profile` and `profile_handler`

Users can sign in to more than one account per provider. An account other than
the default is a profile: `/login NAME@PROFILE` signs in to it, and
`PREFIX@PROFILE:MODEL` runs on it. A fallback chain (made in `/model`) can then pool
accounts, moving to the next one when a request fails. To support profiles, set
both optional fields:

```python
PROVIDER = ModelProvider(
    prefix='my-service', resolve=resolve, resolve_profile=resolve_profile, models=('fast', 'smart')
)
PluginLogin(name='my-service', handler=sign_in, profile_handler=sign_in_profile, models=PROVIDER.names)
```

`resolve_profile(NAME, PROFILE)` builds the model for that account, in a worker
thread like `resolve`. `profile_handler(PROFILE)` signs in to it; on success the
`models` are saved with the profile, as `PREFIX@PROFILE:NAME`. Keep each profile's
tokens apart, for example one keyring entry per profile, and keep the default
profile where it was so existing sign-ins still work. A profile name is 1 to 32
lowercase letters, digits, hyphens, or underscores, and never `default`, so you can
keep the default account under that name. Pax checks it before calling you. Without these fields, a model or sign-in naming a profile fails with a
message saying the plugin has one account.

Each successful `/login NAME` or `/login NAME@PROFILE` puts the account in
`/accounts`, under your first model's prefix, whatever NAME is, so
users can add, order, and pick your accounts without typing a profile, and
`PREFIX@*:MODEL` tries them in that order. So does `PREFIX:MODEL` once two or more
are listed, if the user turns `accounts.pool` on; `PREFIX@default:MODEL`
reaches your `resolve`, never `resolve_profile`. Pax cannot see your tokens, so it
lists an account from the time it signed in until the user removes it there;
removing one does not sign it out of your plugin, and the menu says so. Offer your
own logout for that. A `@*` or pooled run builds each of your accounts' models first:
a `UserError` from `resolve` or `resolve_profile` leaves that account out, and the
first such error is raised when none is left. The user's `accounts.list` setting can also name your accounts:
they are then listed, in its order, before their first sign-in (Enter signs in through
your `/login`), they stay until the setting drops them, and `PREFIX@*:MODEL` and a pooled
`PREFIX:MODEL` try only those, even one, failing when none is signed in.

The web UI's **Keys & accounts** section lists your accounts too, and renames,
reorders, and removes them there. `handler` and `profile_handler` take no `Dialogs`,
so signing in to your accounts from the page asks the user to run `/login NAME` in
the terminal instead.

### Account usage: `usage`

Set `usage` on your `PluginLogin` to show each account's current usage in
`/accounts`, as Pax does for ChatGPT/Codex and Copilot. Pax calls
`usage(PROFILE)` (`None` for the default account) in the background while the
menu is open, every account at once, and stops waiting after a few seconds.
Return an `AccountUsage`: its `windows` (each a `UsageWindow` with a short
`label`, `used_percent` from 0 to 100, and an optional timezone-aware
`resets_at`), most pressing first, and its `plan` when you know it. Raise
`UserError` with a short reason when usage is unavailable; the menu shows it.

```python
from pydantic_ai_pax.plugins import AccountUsage, PluginLogin, UsageWindow


async def usage(profile: str | None) -> AccountUsage:
    limits = await my_service.limits(profile)  # your own client, with your tokens
    return AccountUsage(
        windows=(UsageWindow(label='5h', used_percent=limits.session, resets_at=limits.session_resets),),
    )


PluginLogin(name='my-service', handler=sign_in, models=PROVIDER.names, usage=usage)
```

The row shows the first two windows, such as `5h 92% · 7d 43%`; the details
panel shows a bar and reset time for each.

## Rules that keep plugins predictable

- Handlers are `async`. There is no sync variant of anything.
- `get_*` methods are called once, when the plugin loads. Return what the plugin
  offers; do not do slow or blocking work there. Read what they depend on, such
  as files that decide which commands exist, in `async def prepare(self)`, which
  runs just before them; a failure there fails the load. Other setup goes in
  `on_session_start`. Keep both asynchronous: they run on the event loop, so
  offload blocking work with `anyio.to_thread.run_sync` or a worker.
- Pax's `on_*` handlers return `None`. Core hooks keep their exact core return
  contracts: for example `before_model_request` must return its `ModelRequestContext`.
  For cancelable host events, edit the event or call `event.cancel()`.
- Raising in `on_turn_start` prevents the turn. Raising in core `before_tool_execute`
  fails the agent run, not only that tool. Use core's documented tool-denial
  mechanisms when the model should recover instead of ending the run, such as
  `pydantic_ai.exceptions.SkipToolExecution` for skipping an individual tool.
- Startup plugins load built-ins first, in `DEFAULT_PLUGINS` order, then the rest by ID. Pax's `on_*` handlers run in
  load order, while `/plugins list` remains alphabetical. Core hook ordering
  follows core composition, including reverse order for `after_*` hooks. The first renderer that returns something wins. A
  plugin loaded later goes to the end of the line.
- Anything you print, print through `self.host.console`, so it stays in step with
  streaming output.
- Follow the rules in [Several live sessions](#several-live-sessions): Pax may run
  your plugin in many sessions at once.

## Several live sessions

The terminal runs one session at a time. The web UI (`pax --web`, or `/web` from a
terminal) keeps several sessions live in one Pax process, each with its own
conversation, folder, plugins, queued input, and running turn. A plugin that follows
these rules works the same in both.

1. **An instance belongs to one live session.** Pax builds one instance of your
   plugin for each live session, so under the web UI several exist at once. Each is
   loaded and unloaded on its own: `on_session_start` when its session opens or the
   plugin is turned on, `on_session_end` when its session closes or the plugin is
   turned off. Under `pax --web`, moving a session to another folder (`/resume ID`,
   `/cd`) ends and starts its instances again. A session closes after it has sat idle for an hour: no turn, no queued
   input, no fork or delegated task, and no browser or terminal showing it (a page counts as showing
   the last five sessions it showed). Only the
   session `pax --web` started with never closes this way. Opening a closed session
   again resumes it in a new session, with new instances.
2. **Use `host.directory`, never the process's directory.** Each session works in its
   own folder. Pax never changes the process's working directory after startup, so
   `Path.cwd()` is the folder Pax started in, not the session's. Never call
   `os.chdir`: it would move every session at once. Resolve a relative path against
   `self.host.directory`, and start a subprocess with `cwd=self.host.directory`. That is for shell-side
   work, such as commands and status; tool-side work belongs in a capability and uses `ctx`'s workspace,
   which may be a sandbox.
3. **No module-level mutable state.** An installed module is imported once per
   process, so a dict, list, cache, or client at module level is shared by every live
   session. A drop-in or Git plugin file runs again for each session, so its module
   state is not shared at all. Either way, keep state on `self`, set up in `__init__`
   or `on_session_start`. When sessions
   should share one thing, make the plugin process-scoped (below). A part or event kind a single-file
   drop-in defines is the same kind in every session and after `/plugins reload`. One defined in a drop-in
   package, or in a module a single-file drop-in imports, can't be redefined in a running process: reloading the
   drop-in, or loading it in another session, is refused until you restart Pax. A reload of a single-file
   drop-in that adds, removes or renames one of its kind's fields, inherited ones
   included, is refused until you restart Pax, because a history may still hold parts made with the earlier
   fields. Only field names are compared: a reload that only changes a field's type goes through, so restart
   Pax yourself after one.
4. **Do not assume a terminal.** A session the browser opened may have none: its
   console writes to a log or nowhere, and nobody can press a key in it. Check
   `self.host.console.is_terminal` before reading keys or drawing on the screen, such
   as a menu in `host.full_screen()`, and skip that work when it is `False`. The
   built-in `ask_user` and `herdr` plugins do this.
5. **`on_session_end` may come from idle closing.** An idle session closes with
   `reason='exit'`, as quitting does, while Pax and the other sessions go on. Keep
   cleanup quick: stop what the instance started and wait for no one. Leave the saved
   conversation alone; the user may resume it later.
6. **Keep background tasks bounded per instance.** A task, timer, or connection an
   instance starts runs once per live session, so a hundred sessions run a hundred of
   them. Start each in `on_session_start` (or when a command needs it) and stop it in
   `on_session_end`. A plugin that connects to an MCP server over HTTP has one
   connection per live session.

### One instance for the whole process: `scope = 'process'`

Some things should exist once per process, whatever the number of sessions: one
server on one port, one global tracing setup, one registry every session shares. Set
`scope = 'process'` on the class. The built-in `web`, `observability`, and `worktrees`
plugins are process-scoped. Any other plugin should keep the default, `'session'`. Any other
value raises `ValueError` when the class is defined.

```python
from collections import Counter
from collections.abc import Sequence

from pydantic_ai_pax.plugins import NoSettings, Plugin, PluginHost, StatusSegment, TurnEnd


class Turns(Plugin):
    """Count finished turns across every live session, per folder, and show how many run now."""

    scope = 'process'

    def __init__(self, host: PluginHost[None], settings: NoSettings) -> None:
        super().__init__(host, settings)
        self.finished: Counter[str] = Counter()  # One instance, so every session adds to it.

    async def on_turn_end(self, event: TurnEnd) -> None:
        # Fires for each session's turns; `host.directory` is the folder of the session that ran it.
        self.finished[str(self.host.directory)] += 1

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (self._running,)

    def _running(self) -> str:
        live = self.host.live
        running = 0 if live is None else sum(session.running for session in live.listing())
        return f'{running} running, {sum(self.finished.values())} done'
```

What changes for a process-scoped plugin:

- **One start, one end.** The first session that loads it builds it and runs
  `on_session_start`. Every other live session, and each one opened later, joins that
  same instance without another `on_session_start`. `on_session_end` runs once: when
  the plugin is turned off (after every running turn that uses it ends), or when the
  last session closes, as when Pax quits. One session closing for being idle does not
  end it.
- **Its contributions join every session.** Its capabilities, commands, status
  segments, and renderers are in every live session. Turning it off, reloading it, or
  changing its settings applies to all of them at once. A session where another plugin
  already has one of its commands leaves it out: that session reports the error once,
  and `/plugins` shows the plugin as failed there.
- **Other moments come once per session.** `on_turn_start`, `on_turn_end`,
  `on_conversation_changed`, `on_command_end`, `on_task_progress`, and the rest reach it
  each time any session fires them. `self.host.live.current()` names that session.
- **The host follows the session being handled.** `self.host.session_id`, `directory`,
  `tasks`, `plugins`, `setting`, `send_input`, `submit_prompt`, `append_to_draft`, `transcript_blocks`, `wake`, `can_wake`,
  `idle`, `interrupt`, `full_screen`, `ask_in_composer`, `resolve_model`, `expand_model`, and `model_settings` act on
  `host.live.current()`: the session whose moment, command, or agent run is being
  handled. A task started meanwhile, such as a server started from a command, keeps
  that session. Outside one, they act on the session that loaded the plugin; a status
  segment, painted outside any moment, sees that session too. `console`, `conversation`, `status`,
  `sessions`, `complete`, `command_menu`, `default_model`, `default_model_name`, and `process_idle`
  belong to the session that loaded it. Once that one closes, both move to the oldest live session
  holding the plugin, so a closed session is not kept. While no live session holds it, `console`,
  `conversation`, `status`, `sessions`, `complete`, and `command_menu` are detached: output to
  `console` is dropped, `conversation` is an empty `Transcript`, `sessions` is `None`, and there
  are no commands. The rest then act on the oldest live session outside a handled one. The next session to load the plugin takes them all back.
  (`TerminalAnswerer` follows the asking session's console automatically when given
  `composer=self.host.ask_in_composer`).
  Reach any other session through `host.live`.

`self.host.live` is a `LiveSessions`; a plugin with the default scope gets `None`:

| Member | Does |
|---|---|
| `listing()` | every live session, oldest first, each a `LiveSession` |
| `get(live_id)` | the live session with that `LiveSession.id`; raises `LookupError` when none is live |
| `current()` | the session being handled now, or `None` outside a moment, command, or run |
| `await open(conversation_id)` | the live session holding that saved conversation; when none does, resumes it in a new live session in the folder it was saved in. Concurrent calls for one conversation get the same session. A conversation another process runs continues in a fork of it, reusing one saved before, so the session's `conversation.conversation_id` differs from the one passed. Raises `LookupError` for an unknown conversation, `ValueError` when its folder is gone, and `RuntimeError` where Pax opens no other sessions |
| `await new(directory=None)` | a new live session with a new conversation, in `directory`, by default the folder Pax started in. Raises `ValueError` unless `directory` is an existing absolute folder, and `RuntimeError` where Pax opens no other sessions |
| `await close(live_id)` | close a live session, cancelling its turn; its plugins end with `'exit'`. Raises `LookupError` when none is live, and `ValueError` for a session its own driver runs: the one the terminal shows, or the one `pax --web` or `pax -p` started with. A host built outside Pax's shell raises `RuntimeError` |
| `subscribe(listener)` | call `listener()` whenever a session opens or closes, or its running, queued (including an edit of its queue), waiting-for-user, or watched state may change; returns a function that unsubscribes. It is called synchronously, from the session's own loop, so it must be quick and must not raise |

Never await `open` or `new` from `on_session_start`: the new session waits for the
plugins still loading.

A `LiveSession` is one live session:

| Member | Is or does |
|---|---|
| `id` | its ID, stable while it is live, even when its conversation changes with `/new` or `/resume` |
| `session_id` | its current saved conversation's ID, as its `host.session_id` reads it |
| `directory` | the folder it works in |
| `conversation` | its history, as its `host.conversation` |
| `status` | its status row |
| `sessions` | the saved conversations its `/resume` lists |
| `tasks` | its delegated tasks, or `None` |
| `forks` | its background `/fork` runs, oldest first, each a `ForkInfo` as `/forks` lists it |
| `running` | whether a turn runs in it now |
| `busy` | whether it handles input now (a turn, a command, or the terminal's rewind) or has input queued; check it before replacing its history between turns |
| `idle` | whether nothing runs or waits in it: no turn, command, queued input, background `/fork`, delegated task, or peer message held after an interrupt, so closing or restarting it loses nothing |
| `waiting_for` | the most recent open user wait's reason, or `None` when none is open; Pax tracks `ask_user` questions and its built-in approval prompts automatically |
| `wait_for_user(reason)` | mark a user wait, such as an approval dialog, until you call the idempotent function it returns; pair the call with `finally` so cancellation cannot leave a stale wait |
| `setting(key)` | a Pax setting's value in it, as its `host.setting` reads it, with its own `model` and `run.*` |
| `command_menu(name)` | the menu bare `/NAME` opens in it, built now, as its `host.command_menu` builds it |
| `queued` | how many inputs wait for its running turn or command to end |
| `queue` | those inputs, oldest first, each a `QueuedInput` with an `id` (stable while it waits, also when the terminal starts or stops showing the session) and its `text`; the same queue the terminal lists above its prompt. An input the terminal is editing (recalled with Up) keeps its place in the list but does not run until the edit ends, so the run takes the inputs around it; if nothing else is queued when the session goes idle, it leaves the queue and becomes the terminal's unsent draft |
| `edit_queued(input_id, text)` | rewrite a waiting input in place, as Enter on a recalled one at the prompt does; raises `LookupError` once it has run, was removed, or became the terminal's draft, and `ValueError` for blank text |
| `remove_queued(input_id)` | drop a waiting input; raises `LookupError` once it has run or was removed. Removing one the terminal is editing ends the edit and leaves the edited text in the terminal's input, unsent |
| `steer(text)` | send `text` to its running turn now, as steering at the prompt does; its model reads it at its next request. `False` when nothing takes it: no turn runs, or it is a `/command` or `!` shell line |
| `watchers` | how many `watch()` calls have not stopped yet |
| `watch()` | count a watcher, such as a browser showing it, until you call the function it returns; a watched session is never closed for being idle |
| `send_input(text, images=())` | enter `text` at its prompt, with `images` attached, as its `host.send_input` does |
| `send_message(text, sender=, steer=False)` | deliver `text` as the peer `sender`'s words with no authority, never as typed input: `'started'` on an idle session that is not paused after a user interrupt, or on one whose running turn is being cancelled or whose run reads no more input (it starts the next turn), else `'queued'` until its run would end or the user resumes, or `'steered'` into its next model request. Raises `RuntimeError` where it takes no messages (a line-mode or headless prompt, or `sessions.accept_messages` off) and `ValueError` for blank or oversized text or a full queue |
| `interrupt(hold=True)` | cancel its running turn or command; `False` when nothing was running. As after Esc, automated wake-ups and peer messages then wait for the next prompt, so follow it with `send_input`, not `send_message`, to redirect the session. With `hold=False`, as for an agent that drives the session with `send_message`, they don't: its next message starts a turn |
| `await complete(text)` | what Tab offers at its prompt for `text` |

Process-scoped plugins can read `waiting_for` through `host.live.listing()`, `get(id)`, or
`current()`. `host.live.subscribe()` notifies them when a wait starts or ends. Pax reports
`ask_user` waits and its built-in approval prompts automatically; a plugin can mark another
user interaction without depending on a concrete runtime class:

```python
from collections.abc import Awaitable, Callable

from pydantic_ai_pax.plugins import LiveSession


async def confirm_with_status(session: LiveSession, *, confirm: Callable[[], Awaitable[bool]]) -> bool:
    finished = session.wait_for_user('an approval')
    try:
        return await confirm()
    finally:
        finished()
```

The callback ends only its own wait, even if another interaction starts meanwhile. Call it
in `finally`, including when the interaction is cancelled. `waiting_for` becomes `None` once
all waits have ended.

With one session, as in a terminal where the web UI opened no other, `host.live`
lists just that one. `open` and `new` raise `RuntimeError` only where Pax opens no
other sessions, such as a headless `pax -p` run.

## Testing a plugin

`load_plugin(PluginClass, host)` builds a plugin and collects its contributions,
exactly as the loader does. `PluginHost` is an ordinary object: build one with a
`Console` writing to a `StringIO`, then send hand-made events through
`dispatch`. No terminal, no model, no network.

```python
from io import StringIO

from rich.console import Console

from pydantic_ai_pax.plugins import PluginHost, TurnEnd, load_plugin

host = PluginHost(name='notify', console=Console(file=StringIO()), settings={})
plugin = load_plugin(Notify, host)
await plugin.dispatch(TurnEnd(text='hi', outcome='completed'))
assert plugin.capabilities == ()
```

`plugin.commands`, `plugin.status_segments`, and the rest hold what the plugin
declared. A plugin that reads the history gets a `Transcript` by default; pass
`conversation=Transcript(messages=[...], model=TestModel())` to seed it.

`load_plugin` cannot await `prepare`, so it raises `TypeError` for a plugin that
has one. Load that plugin with `prepare_plugin`, which awaits it:

```python
from pydantic_ai_pax.plugins import prepare_plugin

loaded = await prepare_plugin(PluginClass, host)
```
