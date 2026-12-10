# Customizing Pax

This guide describes the installed pydantic_ai_pax shell. Read relevant installed
source before editing: versions of Pydantic AI and Termflow can differ. Do not
invent registration APIs. `read_pax_docs('writing-plugins')` is the full plugin
contract; this guide is shipped with the package for use without a checkout.

## Choose the extension point

A plugin is a `Plugin` subclass from pydantic_ai_pax.plugins. Like a Pydantic AI
AbstractCapability, it declares what it contributes by overriding `get_*`
methods, each defaulting to nothing; Pax calls them once when the plugin loads.

- Add tools, instructions, or agent hooks: return Pydantic AI capabilities
  (including `Hooks`) from get_capabilities, or install a capability class
  directly.
- Add slash commands or a custom menu: return Command(...) values from get_commands.
- Change tool output: override render(event), returning a Rich renderable or None.
- Add a fragment to the status row: return functions from get_status_segments,
  each returning a short string.
- Add a working animation: return build_spinner(name, frames, interval=...,
  description=...) values from get_spinners, or add an entry in spinners.json next
  to Pax's settings (/spinner init writes a starter). /spinner picks one; the
  choice persists as display.spinner.
- React to prompts or session lifecycle: override on_session_start,
  on_session_end, on_turn_start, on_turn_end, on_conversation_changed,
  on_conversation_deleted, or on_command_end. Follow delegated tasks with on_task_progress, which fires for every
  stream event of every task, text deltas included, so keep it cheap. It also gets
  the task's sub_agents events, such as TaskQuestionAskedEvent when a task asks its parent.
- Drive the prompt from somewhere other than the keyboard, such as a remote UI:
  host.send_input(text) enters a prompt or /command as if typed, host.interrupt()
  cancels the running turn or command, await host.complete(text) returns what Tab offers, and
  host.sessions lists, reads, renames, forks, archives, and deletes the saved sessions /resume shows.
  host.setting(KEY) reads a setting such as run.code_mode. host.plugins lists what /plugins
  shows, turns plugins on and off, reloads them, and saves a loaded plugin's settings.
  host.tasks lists the delegated tasks /tasks shows and stops, backgrounds, resumes, or prompts them;
  it is None while no task owner runs them, such as in a headless -p run.
- Configure a plugin: declare a Pydantic settings model as the class's type
  parameter, `Plugin[MySettings]`, and read self.settings.
- Offer a settings menu: return SettingsMenu(source=ModelFieldSource(self.host, MySettings,
  title=..., rows=...), actions=...) from settings_menu() (subclass for custom rows); actions
  ask via Dialogs (choose, text, confirm, wait). Override async configure() for terminal-only menus.
- Use a custom model/provider: return ModelProvider(prefix=..., resolve=...,
  models=...) from get_model_providers, where resolve returns a Pydantic AI
  Model, or supply a Pydantic AI Agent to chat from a Python launcher.
  If its models need a sign-in, return PluginLogin(name=..., handler=...,
  models=...) values from get_logins to add /login NAME and save those models
  once it succeeds. ModelProvider(settings_from='anthropic') gives its models
  Anthropic's /model settings controls.
- Give the model standing instructions without a plugin: /system_prompt edits
  run.instructions, which Pax sends after its built-in, AGENTS.md, and plugin
  instructions, and shows the full system prompt read-only. A plugin adds
  instructions with get_capabilities instead.
- Select colours: /theme opens the Termflow palette picker; /theme tokyo_night
  selects directly and persists display.theme. /theme default restores Pax's
  existing appearance. Browsing previews a sample conversation without applying
  the candidate. /set exposes the same preference.
- Replace the prompt editor, splash, streaming Markdown, built-in model catalog,
  or add custom palettes: currently a Pax source change, not a supported
  plugin extension. A command can own its own UI instead. You can add a
  fragment to the status row with get_status_segments; you cannot redesign or
  replace the row itself.

## User worktree removal commands

Use the user-only `worktrees.remove_commands` setting to replace confirmed
exit-time cleanup, not a plugin contribution. Automatic removal
and `/workspaces destroy` stay on Git. See the [worktree removal reference](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#register-a-worktree-removal-command)
for repository-scoped argv configuration, placeholders, and shell functions.
The exit picker defaults to keeping the checkout. **No, don't ask again for this
worktree** saves that choice for this checkout in the settings database; a new
checkout reusing the same path is asked again.

Pydantic AI core owns the agent loop, model/provider protocols, hooks and tools.
Harness owns reusable, non-terminal capabilities. Pax owns the prompt loop,
commands, plugin loading and rendering. Do not implement a second agent loop in
Pax or print terminal output from a reusable Harness capability.

## Create and install a plugin

The quickest plugin is an existing Pydantic AI capability. Pydantic AI Harness
ships several; ExaSearch adds web_search and get_page tools backed by Exa. It
needs the exa extra installed in Pax's Python environment and EXA_API_KEY set,
then one command, no file:

```text
/plugins add exa pydantic_ai_harness.exa:ExaSearch '{"max_results": 8}'
```

The JSON supplies constructor keyword arguments, so only values JSON can
express work there; read the capability's signature in the installed source to
know which exist. Options that take Python objects, such as ExaSearch's client,
need a drop-in file that constructs the capability in code. Other capabilities
register the same way: YouSearch from pydantic_ai_harness.youdotcom, core's
WebSearch, or a user-written AbstractCapability subclass.

When a plugin needs anything beyond one capability, write a drop-in file. One
plugin may do as many things as it likes: several capabilities, commands, hooks,
renderers, in any combination. The example below deliberately does two
unrelated things, adding ExaSearch and registering a /greet command, to show
both shapes side by side; a real plugin would usually pick one purpose. Create
~/.config/pydantic-ai-pax/plugins/search.py, or use
$XDG_CONFIG_HOME/pydantic-ai-pax/plugins/search.py when XDG_CONFIG_HOME is set. With
--database, the plugins folder is the one next to that database:

```python
from collections.abc import Sequence

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.exa import ExaSearch

from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.plugins import Plugin


class Search(Plugin):
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (ExaSearch(max_results=8, text_summary=True),)

    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='greet',
                description='Say hello',
                handler=lambda args: 'Hello ' + (' '.join(args) or 'there'),
            ),
        )
```

The model loads a drop-in it wrote with load_plugin(name), asking unless
/permissions full, plan mode off; or restart, or /plugins enable|reload search. /greet Ada
prints Hello Ada. Or
install a package in Pax's Python environment and run /plugins add search
my_package.search. A module defining exactly one public Plugin subclass can be
named on its own; module:Class names one Plugin subclass or a bare capability
class. For a bare capability class, the optional JSON supplies constructor
keyword arguments; for a Plugin, it is validated against its settings model:

```text
/plugins add coder pydantic_ai_harness.coder:Coder '{"unrestricted_filesystem": true}'
/plugins list
/plugins disable search
/plugins enable search
/plugins reload search
/plugins remove search
```

The coding tools are themselves the built-in plugin named coder, shown by
/plugins list as pydantic_ai_harness.coder:Coder (built-in). Do not add a
second Coder under another name. To change its options, declare coder again
with the same name and different JSON; that replaces the built-in. Keep
"repo_context": false in that JSON: the second built-in, repo_context
(pydantic_ai_pax.builtin_plugins.repo_context), already reads AGENTS.md or CLAUDE.md from the
launch directory, and Coder's bundled RepoContext would load it again. Pax
enables task delegation in the stock Coder plugin. When the active plugin
capabilities change, Pax rebuilds its stock agent before the next prompt with
those capabilities bound to it. A delegated task gets a fresh conversation with
the same plugin tools, instructions, and guardrails. Supplied agents are unchanged
and still receive plugins per run; self-delegation on them requires capabilities
bound at agent construction. Saved Coder declarations that omit "sub_agents"
still default to false; set "sub_agents": true in /plugins configure coder to
opt in. An explicit false remains an opt-out. To run without coding tools,
/plugins disable coder; to stop reading the instruction file,
/plugins disable repo_context. /plugins remove coder resets the
built-in to its defaults rather than removing it. A repository's
.pax/settings.json (or .clai/) declares plugins; they show as (project), rank
above built-ins, and stay off until /plugins enable NAME. Its "hooks" table
(commands run before and after tool calls and as a turn starts and ends) is the
project plugin project_hooks, approved the same way; any change to the table,
or to a program inside the project that a list command runs, such as
["./scripts/check.sh"],
needs approval again (a string command is approved as written), and so does
any change to a project plugin's file. The user's own table is the settings of
the built-in hooks plugin (pydantic_ai_pax.builtin_plugins.hooks). Outside a session,
pax plugins only lists declarations, since the agent can run pax too.
/plugins opens the management menu. Removing a drop-in disables it persistently;
delete its source file yourself to remove it from disk.

### Repository instruction boundaries

Three user-only `/set` JSON lists (absolute, `~`, or `~/...`, single-quoted; kept out of plugin JSON and `.pax/settings.json`; effective next run) configure `repo_context`:

- `repo_context.walk_up_roots` (default `["~"]`): inclusive stops for `walk_up` (resolved through symlinks; nearest containing the workspace, else repo root).
- `repo_context.autoload_symlink_roots` (default `[]`): authorized external symlink target directories (trusted instruction dirs only, not `/` or all of home).
- `repo_context.global_file_paths` (default `["~/.claude/CLAUDE.md", "~/.agents/AGENTS.md", "~/.codex/AGENTS.md"]`): user-global files loaded before repo instructions (`[]` or `{"global_files": false}` turns them off).

See the user reference's Repository instructions section and
[Repo Context](https://pydantic.dev/docs/ai/harness/repo-context/#shared-instruction-symlinks).

### Git plugins

Inside a Pax session only, /plugins add GIT_URL clones and loads a trusted
repository over HTTPS or SSH (or a local file:// URL). Its root __init__.py or
plugin.py must define one public Plugin subclass; dependencies must already be
installed in Pax's environment. Checkouts live in plugins/_git/ID under the
configuration directory. Reload reads local code, not Git updates: pull into the
checkout with Git first, then /plugins reload ID. Removing a Git plugin forgets
its declaration but keeps its checkout; clear the printed checkout directory
before reinstalling. Plugin code runs as the user; install only trusted repositories.

The second built-in is ask_user (pydantic_ai_pax.builtin_plugins.ask_user_menu): the
harness AskUser capability with an inline numbered picker as its answerer, so
the model can ask the user multiple-choice questions mid-run through
ask_user_question. /plugins disable ask_user removes the tool. To answer the
questions somewhere other than the terminal, declare ask_user again with a
module whose Plugin returns AskUser(answerer=...) from get_capabilities with your
own async answerer; see PLUGINS.md.

With input.questions set to composer, pending questions and approvals keep
composer focus, cursor, undo history, draft and attachments intact. F2
(configurable) focuses choices and returns to the composer. Sending a draft while a question waits
offers Answer this question or Queue follow-up. Remember my choice saves only input.question_submit; /input edits or
resets it. Each later question in a batch requires review or an explicit routing
choice. Generic send, steering, queued prompts, custom text and this preference
never approve tools. Approvals require explicit focus before choosing an
approval option. The live composer uses one input reader for all these controls;
standalone answerers keep their exclusive picker handoff.

/input configures send, steer, newline, question and queue bindings and Mac/PC/neutral labels.
Labels do not detect key transport or recover modifiers lost over SSH. /input test
shows decoded keys/actions without submitting, interrupting, or
showing draft/paste contents. Ctrl+G closes testing. Ctrl+J is the newline
fallback in the composer and custom answers, never question confirmation, except
on Windows, where Ctrl+Enter and Ctrl+J steer.
F4 (configurable) shows the queue's Edit, Remove and Steer actions. See the reference's
Keyboard setup and Prompt area sections for the complete controls.

The inline `ask_user_question` picker also offers `Other (type answer)`.
Choose it to type your own answer instead of the suggested options, including for
multi-select questions. Enter submits nonblank text. Esc returns to the choices
and keeps your draft; Ctrl+C declines the whole request. Backspace and arrow keys
edit the text. Multiline paste is inserted as text and waits for Enter; it does
not submit an answer or select choices. The conversation stays visible while you type. Custom answers
appear in the transcript and reach the model as a one-item list under the question's header.

The built-in observability plugin (pydantic_ai_pax.builtin_plugins.logfire) is enabled by default in the
stock CLI. It contributes core's Instrumentation capability using an isolated
Logfire instance. It exports to Logfire only when credentials are present, with
no interactive setup or console logging. Errors Pax shows and recovers from (plugin
load failures, failed turns, unexpected slash command failures, failing plugin
handlers) are recorded with their traceback, or only their type with include_content
false; usage errors are not. Prompts, results, and binary images are left out by
default (include_content and include_binary_content are false), so credentials
alone export only metadata. Review the telemetry destination before turning
content on. Use /plugins disable observability to remove it, or replace its
settings with:

```text
/plugins add observability pydantic_ai_pax.builtin_plugins.logfire '{"include_content": true, "include_binary_content": true}'
```

Traces carry Pax's own version as service.version; LOGFIRE_SERVICE_VERSION
and OTEL_SERVICE_VERSION do not change it.

Other options are service_name (default pydantic-ai-pax), send_to_logfire
(default "if-token-present", or false), token (the name of a /keys entry
holding a Logfire write token, as {"name": "CLAI2_LOGFIRE_TOKEN"}, whose project
then receives the telemetry), variables_key (the name of a /keys entry holding a
Logfire API key with the project:read_variables scope, used instead of
LOGFIRE_API_KEY when a capability reads managed variables through this plugin's
Logfire instance), httpx (default false; set true to trace httpx and httpx2 requests process-wide, with headers and bodies captured when include_content is true), and ui_events (default true; set false to opt out: also record UI
interactions such as menus, commands, settings, plugin actions, keys, and prompt
submissions, by name; while include_content is on, a submitted prompt also
carries its text, but ! lines and slash-command arguments never do).
/plugins configure observability opens a settings menu that edits these options.
Its Logfire project row sets token and base_url for you, and turns sending on:
pick Logfire US, EU, or a self-hosted URL, sign in in the browser, and pick a
project; its new write token is saved in /keys. This explicit option overrides
LOGFIRE_SEND_TO_LOGFIRE. Use LOGFIRE_TOKEN or the SDK credential file in
$XDG_CONFIG_HOME/pydantic-ai-pax/logfire (default ~/.config/pydantic-ai-pax/logfire).
Both SDK configuration and credentials are read from that user directory, not
from the checkout. LOGFIRE_CONFIG_DIR and LOGFIRE_CREDENTIALS_DIR are ignored;
relative XDG_CONFIG_HOME falls back to ~/.config. Keep tokens out of plugin JSON. Disabling or reloading shuts down only the plugin's own
providers, without mutating the agent or global tracer/meter providers. The
existing global propagator is preserved, but SDK-installed executor propagation
helpers are not removed on unload. While enabled, its per-run instrumentation takes precedence over the supplied
agent's instrumentation; disabling restores that agent's own behavior. Standard
SDK configuration, including explicit OTLP exporters, still applies.

Plugins are trusted Python executed as the user. Drop-ins execute at startup,
not in a sandbox. Do not install code or change executable startup configuration
without the user's intent. Keep secrets out of plugin JSON: it is plaintext in
SQLite. Use environment variables or plugin-owned credential storage instead.

Each plugin instance gets its own PluginHost: the console, conversation, status,
full screen, and its saved settings. Keep mutable state on the instance, set up
in __init__, not in module globals. Loading builds the instance, calls each get_*
method once, then on_session_start; unloading calls on_session_end and discards
everything the plugin declared. /plugins can change plugins during a turn: the
running agent keeps the capabilities it started with until the next prompt, and
a plugin unloaded mid-turn gets on_session_end when the turn ends. Failed or cancelled
loading calls on_session_end with reason=error under cancellation shielding, with
a five-second cooperative timeout, then discards the plugin. Errors and timeouts
are reported without replacing the load error. Blocking code and nested shields
can exceed the deadline. Cleanup can run before on_session_start finishes, so
guard it on what was acquired. Drop-in entry modules reload from fresh source;
installed modules use importlib.reload, which can retain globals absent from the
new source. Do not mutate another plugin or the agent to add a plugin's tools.

## Finding Pax source

The package root keeps the shell entry point (`app.py`) and the documented
plugin-author imports `pydantic_ai_pax.plugins` and `pydantic_ai_pax.commands`.
Implementations live in `cli/` (launch and command context), `config/` (settings
and storage), `runtime/` (sessions and reload), `models/` (catalog and provider
adapters), `ui/prompt/` (editor and terminal painting), `ui/menus/` (pickers),
`ui/rendering/` (themes and streamed output), `plugins/` (the `Plugin` base, host, and loader),
and `builtin_plugins/`. The MCP server implementation has its own `mcp/` package. UI helpers are internal: check
their current import paths before writing an extension. The package initializer
for `config/` still provides the `pydantic_ai_pax.config` settings types.

## Reload the shell during development

```text
/reload
```

Use `/reload` after editing `pydantic_ai_pax` itself, not just a plugin. It uses
`importlib.reload` and rebuilds the prompt loop, commands, and session without
restarting Python. Conversation history, the agent and its dependencies, and the
settings the session runs with, `/set` changes included, are kept. A setting saved
since the session applied it, such as with `/config set`, applies as it would at a
restart: a launch flag or the project file still wins. Enabled plugins unload and
load again against the refreshed shell types; disabled and unapproved project
plugins stay off. Plugin instances and their contributions are recreated, but
installed module globals not overwritten by the new source can survive. Initialize
mutable state in `__init__`. Failed imports or shell rebuilds restore previous
module bindings and report the error; correct the source and retry. Import-time
side effects cannot be undone.

Reload ordering follows module-scope imports in the current source, including
newly added dependencies between Pax modules and new local modules. Function-local
imports and `TYPE_CHECKING` guards do not create eager dependencies. Literal
guards and direct platform/version comparisons select their active branch without
executing source expressions. Other conditions are analyzed conservatively and
may require a restart if their alternatives form a cycle. New modules
are imported only if reached by the updated code; invalid source or a detected
import cycle fails before reloads begin. Restart for changes to startup code,
agent construction, or dynamically loaded dependencies. Third-party dependencies
are not recursively reloaded. Use `/plugins reload NAME` to reload only one plugin.

## Hooks, tools and settings

The Pax moments are async methods returning None:

| Method | Event | Use |
| --- | --- | --- |
| on_session_start | SessionStart(agent, conversation_chosen) | Initialize session resources |
| on_session_end | SessionEnd(reason) | Clean up; reason is exit, eof, or error |
| on_turn_start | TurnStart(text, automated) | Rewrite event.text or event.cancel() |
| on_turn_end | TurnEnd(text, outcome, result, error) | Observe completion or failure |
| on_conversation_changed | ConversationChanged(conversation_id, title) | Follow /new, /clear, /resume, and retitles |
| on_conversation_deleted | ConversationDeleted(conversation_id, reason) | Drop state (`deleted` or `reused`) |
| on_command_end | CommandEnd(text, output, error) | Show a /command's result somewhere else |
| on_task_progress | TaskProgress(task, event) | Follow a delegated task's run, as /tasks does |

Import these event classes from pydantic_ai_pax.plugins. Event payloads are typed,
keyword-only dataclasses. A raising on_turn_start cancels the turn. Do not
return a replacement string or a boolean to decide a host action.

```python
from collections.abc import Sequence

from pydantic import BaseModel
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.capabilities import AgentCapability, Capability
from pydantic_ai_pax.plugins import Plugin, TurnStart


class Options(BaseModel):
    prefix: str = 'Please answer concisely. '


class Concise(Plugin[Options]):
    async def on_turn_start(self, event: TurnStart) -> None:
        event.text = self.settings.prefix + event.text

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        tools = Capability[None](instructions='Use word_count and line_count.')

        @tools.tool_plain
        def word_count(*, text: str) -> int:
            return len(text.split())

        @tools.tool
        async def line_count(ctx: RunContext[None], path: str) -> int:
            try:
                return len((await ctx.workspace.read_text(path)).splitlines())
            except FileNotFoundError:
                raise ModelRetry(f'{path} does not exist.')

        return (tools,)
```

A tool that takes `ctx: RunContext[None]` first gets the run's context:
`ctx.workspace`, `ctx.messages`, and `ctx.deps` (None in Pax). Read files through
the workspace, as `line_count` does, not `Path` or `open()`, which read Pax's own
machine. The workspace follows the agent into a sandbox and respects read-only limits.

Pass options as JSON with /plugins add NAME module '{"prefix": "..."}'. Settings
are validated when the plugin loads; a plugin without a type parameter takes none.
get_capabilities may also return a RunContext-to-capability function returning a
capability or None, for example to read settings saved since the plugin loaded.

Hooks into the agent run are Pydantic AI capabilities: return a Hooks capability
(or your own AbstractCapability subclass) from get_capabilities, using Hooks().on
names and signatures. Check https://pydantic.dev/docs/ai/core-concepts/hooks/ and
installed source. For example, before_model_request returns its
ModelRequestContext; it is not a None-returning host observer. Do not add Pax
moments for core behaviour. Raising before_tool_execute fails the run; consult
core's documented SkipToolExecution when only one tool execution should be skipped.
Any bound Hooks leaves code mode's workspace unmounted, since its checked tools
can't be read before the run; an observer that should keep pathlib file access
in run_code should be its own AbstractCapability subclass instead.

For typed capability events use hooks.on.event(EventClass) with a handler taking
RunContext and the event, or core's @on_event(EventClass) on a capability method.
Match on event classes rather than tool-name strings. If an event supports
cancel(), use its documented cancellation semantics.

## Settings that need a feature: requirement tags

Every Pax on a machine shares one settings database (~/.config/pydantic-ai-pax/config.db),
whatever code it runs: other worktrees, branches, and installs. A plugin setting that one
build supports can break another. Version numbers cannot tell them apart, because worktrees
are diverging branches that report the same dev version. Feature names can.

### When a setting needs a tag

Tag a setting whenever its valid values or its meaning depend on code that other builds may
lack. Typical cases: a new value of an existing setting, a setting that only works with a new
code path, or an old setting whose meaning changed. A setting every build understands the same
way needs no tag.

Tag only settings whose default is the safe choice. A build without the feature drops the
saved value and uses the default, so dropping must never loosen a restriction.

### Name the feature and declare it

1. Pick a stable, descriptive name: lowercase words joined by hyphens, such as
   stock-bound-delegation. Name the capability, not the branch or ticket. Never rename or reuse
   a name; other builds compare names as plain strings.
2. Add it to SUPPORTED_FEATURES in pydantic_ai_pax/config/features.py, in the same change that
   adds the code behind it:

```python
SUPPORTED_FEATURES: frozenset[str] = frozenset({'stock-bound-delegation'})
```

### Tag the setting

A Plugin subclass declares tags on the class with `requires`. `Plugin.from_host` passes
them to `host.settings(...)` automatically so requirements are recorded before the plugin
is built. Keys are the saved names, aliases included:

```python
class Fancy(Plugin[Options]):
    requires = {'mode': ['fancy-mode']}
```

When tags depend on the saved settings themselves, override `from_host` and pass
`host.settings` a function that returns the tags for the settings it is given:

```python
def tags(options: Options) -> dict[str, list[str]]:
    return {'mode': ['fancy-mode']} if options.mode == 'fancy' else {}


class Fancy(Plugin[Options]):
    @classmethod
    def from_host(cls, host):
        return cls(host, host.settings(Options, requires=tags))
```

Pax calls the function again for every later save, so a setting is tagged for the value being
saved. A dict passed as `requires` is fixed until the plugin loads again: never compute one from
the settings, because a later save would store the tags of the old values.

A capability class declared as module:Class has no Plugin subclass, so list its tags in
CAPABILITY_REQUIREMENTS in config/features.py, keyed by the factory string.

That is all. Writers attach the tags for you: host.save_settings, /plugins add, /plugins
enable and disable, and the settings menus all store them beside the declaration, in a separate
plugin_requirements table. Never put tags in the settings JSON or in PluginSettings: builds
before this feature pass settings to the plugin and validate declarations strictly, so an
unknown key would break their plugin loading.

### What each build does with a tag

- A build that lists every feature a setting needs applies it as saved.
- A build that lacks one, or does not recognize a name, ignores that one setting. It uses the
  shipped declaration's value (for a built-in) or the plugin's own default, keeps every other
  setting. Startup stays quiet; the plugin's /plugins row and the result of /plugins enable
  or reload show one line, such as
  coder: ignored saved sub_agents (needs stock-bound-delegation); using defaults.
- Reading never rewrites anything. When that build saves the plugin's settings, it writes the
  ignored values back unchanged, still tagged. A tag only goes away when its value changes.
- Builds older than requirement tags never read the table, so they apply every setting as
  before. Tags cannot protect them. The fail-soft layer below limits the damage in builds that
  have it.

### Worked example: Coder's sub_agents

A branch binds Coder delegation to its stock agent, so its users can save "sub_agents": true.
A build without that support passes Coder at run level, where SubAgents(include_self=True)
raises UserError on every turn. The branch with support:

```python
# config/features.py on the branch with delegation support
SUPPORTED_FEATURES: frozenset[str] = frozenset({'stock-bound-delegation'})
CAPABILITY_REQUIREMENTS = {
    'pydantic_ai_harness.coder:Coder': {'sub_agents': frozenset({'stock-bound-delegation'})},
}
```

Saving coder there stores {"sub_agents": ["stock-bound-delegation"]} for it. Another build
with tags but without the feature loads coder with the built-in "sub_agents": false and shows
the notice. A build older than tags still applies true; with fail-soft, only its first turn fails.

### Fail-soft at run setup

A setting that slips through untagged costs one turn and then one capability, not every
turn. Pax guards each capability it builds itself from a module:Class declaration's saved
settings (such as coder), unless any part of it is a Hooks. Capabilities a plugin's get_capabilities
returns, and every policy hook, are never guarded. When a guarded one raises UserError while
the run is set up (in for_run, or in wrap_run before it hands over to the run), that turn fails
closed with the plugin named, and Pax leaves the capability out of later turns until
/plugins reload. The turn is not retried, so no other capability's setup runs twice, and a
capability that refuses to run never gets skipped within the turn it refused.
Errors from the model, tools, or hooks once the run is under way propagate as before, and
Plugin handlers are never guarded, so a raising handler still fails closed.

## CLI UX and rendering

Command handlers receive list[str] arguments and return a string or an awaitable
string. Register complete= on Command for Tab suggestions. Command names must be
unique, including built-ins. Unknown command-shaped input such as `/missing`
does not reach the model. Path-like input (a slash, dot, or backslash in the first
token after `/`) is passed through as a prompt instead. Routing itself does not
read files. Separately, the editor converts bracketed pastes of existing image
paths into attachments. Ctrl+V or Alt+V attaches clipboard images. Attachment
markers are removed before host turn hooks run; those hooks receive the text
caption, while core hooks receive the multimodal request. Quoted paths are also
prompts.
Commands run between turns, which makes them suitable for configuration menus.

Use a renderer for output during a stream:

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

Return a Rich renderable or None; Pax flushes streaming text first and the first
non-None renderer wins. Override render_task(event: TaskProgress) for delegated
task events. Do not print from observers; use self.host.console outside streams.
Resolve pydantic_ai_pax.ui.rendering.theme roles ACCENT, INFO, WARNING, ERROR, MUTED, THINKING
with theme.color(role) at render time, not hard-coded colours. Raw ANSI uses
theme.sgr(role), which resolves the selected colours itself. Choices are default
(the unchanged Pax appearance) and termflow.themes.PALETTES. theme.current()
returns the selected TerminalPalette or None for default. Starting and exiting
in default leaves terminal colours untouched. For bundled palettes, Termflow
applies foreground, background, and ANSI slots via OSC; returning to default or
exiting resets terminal colours. Redirected output receives no palette changes.
The early splash keeps brand colours. Code uses the terminal foreground and ANSI
syntax colours. Default diffs stay unchanged; bundled palettes use Termflow's diff defaults. StreamRenderer owns text and
thinking, not tool-specific rendering.

Add a fragment to the status row with get_status_segments:

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import Plugin, StatusSegment


class Where(Plugin):
    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (lambda: self.host.workspace.name,)
```

Fragments form the main footer's `plugins` group and are painted muted. Users
control the group's position and visibility with `display.footer_fields`; see the
[status-line reference](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#status-line).
The row repaints about ten times a second while Pax works and once a second while idle,
so it runs that often: no blocking IO, no awaits, no printing. Return an empty
string to contribute nothing that frame. On a narrow terminal the whole group is
hidden before the model. Fragments cannot set their own colours. get_status_segments
adds to the row; replacing the row, prompt editor, splash, or adding custom palettes
is still a Pax source change.

Offer a working animation with get_spinners; the user selects it with /spinner:

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import Plugin, Spinner, build_spinner


class Wave(Plugin):
    def get_spinners(self) -> Sequence[Spinner]:
        return (build_spinner('wave', ['~   ', ' ~  ', '  ~ ', '   ~'], interval=0.1, description='a small wave'),)
```

Frames are padded to one width and interval is clamped to 0.02-1 seconds. The
user's spinners.json replaces a plugin spinner of the same name, and an entry
without frames only retunes an existing spinner's interval or description.

## Custom TUI menus

Register an async slash command that builds and runs a Termflow MenuBuilder.
Keep the builder pure so tests can drive it without a terminal. The existing
plugin_menu.py, model_menu.py and field_menu.py are working source examples.
The following uses Pax's internal UI helpers; check them when upgrading:

```python
from termflow.tui import MenuBuilder, MenuItem
from termflow.tui.menu import Menu
from pydantic_ai_pax.ui.rendering.rendering import markdown_style
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.plugins import Plugin


def build_menu() -> Menu:
    return (
        MenuBuilder('My plugin')
        .style(markdown_style())
        .items([MenuItem('About', value='about')])
        .preview(lambda item: 'My plugin details')
        .footer_hint('Enter selects - Esc closes')
        .key_source(menu_key)
        .build()
    )


async def show_menu(args: list[str]) -> str:
    await run_worker(lambda: build_menu().run())
    return ''


class MyMenu(Plugin):
    def get_commands(self) -> list[Command]:
        return [Command(name='my_menu', description='Open my menu', handler=show_menu)]
```

Termflow owns the alternate screen. Do not print while it is open. Put errors and
empty states in disabled rows or the preview. Use .on_key for single-key actions,
apply changes immediately, then replace_items to redraw. Esc and Ctrl+C should
close normally. menu_key and run_worker cooperate on cancellation, keeping the
terminal owned until the worker restores its screen. Do not fire-and-forget a
thread that is still reading input. If a menu key needs an async action, follow
plugin_menu.py's bridge back to the main event loop.

Pass during_turn=True to Command when the bare command is safe mid-turn:
read-only status queries, menus whose changes apply next turn, or controls whose
edits apply to the running turn's next request. While run_worker runs a menu,
Pax hides the live panel and paints buffered output when it closes.
during_turn_subcommands=('add',) covers bare subcommands such as /model add or
/project list. Pass args_during_turn=True when every form is safe mid-turn; it
then runs with arguments ahead of queued follow-ups, as /plugins, /effort, and
/fast do.

Pass live=True to Command for a slow handler that only prints, such as /compact,
so the editor stays live while it runs: the working spinner shows, Esc or Ctrl+C
cancels it, and Enter queues a follow-up. Leave it off for anything that reads
keys or opens a menu; those need the suspended editor.

Pass ahead=True for a command that queued prompts should run after, as /compact
and /auto-compact VALUE do: it queues before the prompts entered since the last
command or ! line, never before a command.

For named validated fields, reuse FieldSource, FieldMenu and run_flow in
field_menu.py rather than write another editor. SettingsSource in set_menu.py
shows the adapter; model_menu.py uses the same editor for model settings. Tests
inject Runners with scripted widget results (tests/menu_script.py). These are
internal shell helpers, not a promise of a stable third-party UI API. Plugins do
not currently receive CommandContext through PluginHost; do not invent host.context.

## Custom models and providers

A model identifier accepted by an existing core provider can be selected with
/model PROVIDER:NAME (or /model add PROVIDER:NAME, /set model PROVIDER:NAME) even
if it is absent from the catalog. A name not yet saved is added and selected
without checking that it exists; a wrong name fails on the next prompt with the
provider's error. Bare `/model` picks from previously added models, and its Tab
suggestions are the `add` and `settings` subcommands plus saved models.
In `/model`, Ctrl+D or Delete removes a saved model and its per-model settings
after confirmation. The current model and saved default are protected; select
another model or change the default with `/set model NAME` first. Provider
credentials and plugins are left alone.
Adding a model also selects it and saves it for later sessions. Install optional provider dependencies in the same environment as Pax
and supply credentials via the provider's supported environment variables.

For an OpenAI-compatible endpoint, write a Python launcher:

```python
import asyncio
import os
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai_harness.coder import Coder
from pydantic_ai_pax import chat
from pydantic_ai_pax.pax_docs import PaxDocs

model = OpenAIChatModel(
    'my-model',
    provider=OpenAIProvider(
        base_url='https://your-service.example/v1',
        api_key=os.environ['MY_MODEL_API_KEY'],
    ),
)
agent = Agent(model, capabilities=[Coder(), PaxDocs()])
asyncio.run(chat(agent, deps=None))
```

Pax attaches the launch directory as the workspace, so Coder() needs none of
its own. Here it restricts file tools to that directory, unlike the stock CLI's
unrestricted Coder. A launcher gets no built-in plugins unless it passes them.
Choose one source of coding tools, never both: either keep Coder() in
capabilities as above, or drop it from capabilities and call chat(agent,
deps=None, builtin_plugins=DEFAULT_PLUGINS) with DEFAULT_PLUGINS from
pydantic_ai_pax, which supplies the stock coder and ask_user plugins and lets
/plugins manage them. A fully custom protocol belongs in a Pydantic AI Model and
Provider implementation, not a terminal plugin. See
https://pydantic.dev/docs/ai/models/overview/ and inspect installed core abstract
classes for required methods. Supply that Model instance to Agent as above.
To run an existing Agent without a launcher, pass pax --agent MODULE:ATTR (or
-a), e.g. pax --agent pydantic_ai.main:my_cool_agent, or a .yaml/.yml/.json
agent spec (https://pydantic.dev/docs/ai/core-concepts/agent-spec/). ATTR names
an Agent instance, or a zero-argument function that returns an agent or an
(agent, deps) tuple; Pax appends the launch directory to sys.path after
installed packages only when nothing installed shares the module's top-level
name (otherwise the installed package wins). An agent with a required deps_type
or deps_schema and no deps is refused at launch. For that session only (without
changing saved settings), Pax loads no plugins (no built-in Coder/ask_user,
user, or project plugins) and /plugins reports them off. The agent keeps its
model unless -m or PAX_MODEL/CLAI_MODEL overrides it (saved/project models do
not). Code mode starts off until /set run.code_mode true. -p and --resume work
as usual; --worktree, config and plugins reject --agent. Use a launcher to pass
plugins or builtin_plugins. Pax adds no workspace: use LocalWorkspace('.').

chat preserves a supplied agent's model when no settings override selects another
one. /model or /set model changes subsequent turns to the selected core model
identifier, not an alias for your custom instance. Noninteractive Session exposes
resolve_model for translating overrides; chat configures its own resolver for
Codex and Pax's other connections, then for prefixes plugins register.

To offer a Model you build from a plugin, keeping the stock agent, Coder, and
every other plugin, register a prefix of your own:

```python
from collections.abc import Sequence

from pydantic_ai.models import Model
from pydantic_ai_pax.plugins import ModelProvider, Plugin


def resolve(name: str) -> Model:
    return MyModel(name, provider=MyProvider())  # your Model and Provider


class MyService(Plugin):
    def get_model_providers(self) -> Sequence[ModelProvider]:
        return (ModelProvider(prefix='my-service', resolve=resolve, models=('fast', 'smart')),)
```

`/model add` then lists my-service:fast and my-service:smart, and any
my-service:NAME works with /model add or /set model. resolve receives NAME
without the prefix and runs in a worker thread before every run with that
model, so it may read the keyring; raise UserError with setup instructions
when it cannot build the model. The prefix starts with a lowercase letter,
followed by lowercase letters, digits, and hyphens. A prefix Pydantic AI or
Pax already runs, aliases like openai-chat included, is rejected with
ValueError.

`/effort` shows the active model's configured reasoning effort and supported values.
`/effort high` (or another listed value) saves it for that model; `/effort reset`
removes the native effort override. Custom parameters stay unchanged: remove any
that override effort with `/model settings` first. Models without an effort
control say so. Both `/effort` and `/fast` run mid-turn and apply to the active
model's next request.

`/commit [MESSAGE]` stages and commits every change in the session's directory;
without MESSAGE the session's model drafts one from the changes. `/push` runs
`git push -u origin BRANCH`; on the default branch it asks for `/push confirm`.
`/pr` shows a pull request title and description the model drafts from the
branch; `/pr confirm` then pushes the branch and opens exactly that with `gh`,
and `/pr TITLE` does so with your title instead. The web UI's git chip
does the same, with a file list and the drafts to edit first. A plugin's own
`/commit`, `/push`, or `/pr` replaces these; a skill of the same name is hidden
by them, and Pax says so.

For `openai-codex` models, open `/model settings openai-codex:gpt-6-astra`
(or your saved Codex model), then **Speed**. GPT-6.2 Astra, GPT-6.2 Sol,
GPT-6.1 Sol, and GPT-6 Astra, the Codex models that offer
[Ultrafast](https://developers.openai.com/codex/speed), default to
**ultrafast**. Choose **fast** for priority processing, or **standard** to turn
both off. Faster speeds use more ChatGPT credits and depend on your plan. They do
not lower reasoning effort. Reset restores the model's default. Picking a tier in
the **Service Tier** row replaces the speed, and a custom `service_tier` body
parameter takes precedence over both. Older Pax builds see a speed as its nearest
service tier, `priority` for fast and ultrafast, and a different tier they save picks
the speed here.

While the active model starts with `openai-codex:`, `/fast` toggles between
standard and the model's default speed: ultrafast where it is offered, fast
elsewhere. `/fast on` selects fast, `/fast off` standard, and
`/fast ultrafast` ultrafast. It saves the active model's speed for subsequent
requests and sessions, without changing reasoning effort or other preferences. It
is absent from help and Tab completion on other models, and typing it there
reports an unknown command. If a custom `service_tier` parameter is set, `/fast`
asks you to remove it first with `/model settings` rather than saving an
ineffective change.

To extend the built-in picker in a Pax source change, add a source returning
CatalogModel values in model_catalog.py and merge it in catalog(). Adding a
catalog row does not implement provider support. Editable per-model settings
are declared in ModelSettingsForm in model_settings.py; extend that form, not a
second editor. Credentials belong in provider-supported storage, not model
settings. /login signs in to subscriptions: /login openai-codex,
/login github-copilot, and any sign-in a plugin returns from get_logins.

## Test and verify

Construct PluginHost(name='example', console=Console(file=StringIO()), settings={})
and call load_plugin(MyPlugin, host) from pydantic_ai_pax.plugins: it builds the
plugin and collects its contributions as the loader does. Send events with
`await loaded.dispatch(event)`, run commands through `loaded.commands`, and pass
`loaded.capabilities` to an Agent. Check effects, not just contribution counts. Use synthetic events for renderers and Pydantic AI TestModel
for agent/tool integration; no real model or credentials are required. Use real
cancel scopes and Events, not sleeps, to order cancellation tests. Drive menu
builders headlessly, with injected runners instead of a real terminal.

In a Pax checkout run Ruff format/check, strict Pyright on changed source/tests,
and focused pytest tests. Check /plugins list for loading errors, reload after
edits, and verify disable removes your commands and tools. Keep README.md, PLUGINS.md, and docs/*.md
aligned with user-facing API changes. For UI capabilities not exposed
by Plugin or PluginHost, state that limitation and propose a focused source change rather
than monkeypatching a private global registry.

## Headless invocation

`pax --web` (or `/web` in a session, once `/plugins enable web` is on) drives Pax
from a local browser UI instead; the built-in `web` plugin is a worked example of
`host.send_input`, `host.complete`, `host.sessions`, `host.plugins`, and `on_command_end`.

`pax PROMPT` or `pax -p "PROMPT"` (with `-m PROVIDER:NAME` if needed) runs one saved
turn and prints only the final answer. Words after `--` are always prompt text.
`-p` with no text, or the prompt `-`, reads the prompt from stdin. A string output
prints as it is and any other output as JSON; `--output-format json` prints a JSON
object with an `output` key. Use `--resume SESSION-ID` to continue saved history
without opening the browser.
The `ask_user` plugin is skipped without changing saved preferences. Full-screen
requests fail, stream renderers are not called, and host console output is
suppressed. Plugins must not read input or print directly to stdout. Errors go
to stderr with a nonzero exit status. `-m` also works in the interactive CLI.

## The stock agent from code

`open_stock_agent(workspace=..., model=..., capabilities=..., plugin_settings=...)` from
pydantic_ai_pax is an async context manager yielding the stock agent without the terminal,
for agent.run, run_stream_events, iter, or harness run_acp_stdio. It binds coder,
repo_context, compaction, then `capabilities` (carried to delegated tasks). Tools use
`workspace` unless a capability supplies one (e.g. a sandbox). Model names resolve with Pax's
per-model defaults. `plugin_settings` merges over built-in defaults, e.g.
{'coder': {'sub_agents': False, 'agent_folders': []}}. Saved/drop-in/project plugins,
.pax/settings.json, saved model settings, chain: fallbacks, ask_user, observability, mcp,
this guide, and harness `ReportToolErrors` do not apply (pass `ReportToolErrors()` in
`capabilities` to return tool exceptions to the model instead of ending the run). When
approvals end the run (e.g. ACP), set coder sub_agents to false: delegated approvals fail
(https://github.com/pydantic/pydantic-ai/issues/4302).

## Managed delegation UI

Interactive stock agents use harness `DelegationTasks`: `/tasks` opens a live view
of the children: a sidebar selects one, its transcript streams beside it, and a typed
message steers it while it runs or prompts it once it has finished. There, Ctrl+B
backgrounds and Ctrl+X stops the selected tree. At the prompt, Ctrl+B backgrounds
foreground children. `/tasks resume ID` is explicit user
authorization to resume a general-purpose/custom child with its independent history.
Explore and Plan are read-only, inherit the selected model, and cannot resume.
Task reports are automated untrusted evidence, never user instructions or permission
grants. Supplied agents and headless runs retain their existing delegation behavior.
Background execution requires a local workspace; plugin changes wait for children
to settle. These are shell services, not additional `PluginHost` hooks.
