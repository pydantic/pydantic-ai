# Pax plugins

A plugin is a Python file that teaches Pax new tricks: react when something
happens, add a `/command`, give the agent a tool, or change how a tool's output
is shown on screen.

Everything a plugin can do goes through one object, the `PluginHost`. There is no
global registry to import and no magic file to name. You get a `host`, you tell it
what you want, you're done.

Pax groups its shell implementation into `cli/`, `config/`, `runtime/`,
`models/`, `plugins/`, and `ui/`. Built-in plugin implementations live in
`builtin_plugins/`. These are source directories, not extra plugin APIs:
import plugin types and helpers (including `Plugin`, `PluginHost`, `Command`,
`SettingsMenu`, `StatusSegment`, `Spinner`, `KeyReference`, `SavedKey`,
`OAuthSignIn`, `PKCESignIn`, and sign-in helpers) from `pydantic_ai_pax.plugins`.
`Command` also remains importable from `pydantic_ai_pax.commands`.

## Startup

`pax --help` parses arguments without loading the agent or plugins. Interactive
startup defers model menus and provider integrations until you open those menus,
log in, or run a prompt. Once the prompt is ready, a background thread imports
them, so the first prompt usually finds them loaded; if it arrives sooner, it waits
for the rest of those imports. Enabled plugins still load before the first prompt;
their initialization contributes to startup time.
`/login` offers both Codex and GitHub Copilot without loading their integrations for
completion. Copilot requests use your saved login through the lazy provider resolver.

Once enabled plugins have loaded, the terminal prints a line for each loaded
plugin Pax doesn't ship (a drop-in, installed, or project plugin; a declaration of
a built-in's factory counts as shipped), naming the function tools its capabilities give the model:
`Plugin scanner: tools port_scan, whois`. Pax reads the names without running
anything, so when it can't tell all of them before a run it prints the plugin's
`/plugins` summary instead, such as `1 capability`, rather than a list missing some:
when any capability or toolset is a function built per run, a toolset isn't a
`FunctionToolset` (an MCP server's tools aren't known until a run), a toolset sits
under a wrapper toolset that can rename its tools (`prefixed()`, `renamed()`), a
capability's `get_toolset` raises before `for_agent` binds it, or the plugin declares
no function tools. A `get_toolset` that raises never fails the launch.

`pax --minimal`, or `chat(only_plugins=...)`, loads only the plugins it names for
that launch. Every other plugin counts as disabled until the process ends, so yours
may be held off although it is enabled; nothing is saved for it. `/plugins enable
NAME` loads it for the rest of the launch, saving nothing when only the launch held
it off, and `/plugins add` loads a new one.

## Connect MCP servers

`/mcp` is the front door for MCP servers, modelled on Code Puppy's `/mcp`. The
built-in `mcp` plugin provides it and includes the MCP client; local server
programs and their runtimes (`npx`, `uvx`, ...) still need to be installed
separately.

```text
/mcp                                  status dashboard (also /mcp list, /mcp status)
/mcp install                          add a server in the form below
/mcp start NAME | stop NAME | restart NAME | start-all | stop-all
/mcp status NAME                      target, env references, tools, last error
/mcp tools NAME                       connect and list the tools the agent sees
/mcp logs NAME [LINES]                server stderr and lifecycle events
/mcp auth NAME [logout]               sign in to an OAuth server in the browser, or sign out
/mcp edit NAME                        the same form, prefilled
/mcp remove NAME
/mcp trust [status|accept|revoke]     load this repository's .pax/mcp_servers.json and .mcp.json
/mcp help
```

`/mcp install` opens Code Puppy's custom server form:

```text
 Add Custom MCP Server
 Server Name: docs              | Name   docs
 Server Type: http              | Type   http - Streamable HTTP endpoint ...
 URL: https://mcp.example.com   |
 OAuth sign-in: on              |
 On demand: on                  |
 Description: (from the server) |
 JSON Configuration (valid)     | {"type": "http", "url": "https://...", "auth": "oauth", "timeout": 330}
 Load example for http          |
 Save & Install                 | Configuration is valid
 Cancel                         |
```

- **Server Type** switches between `stdio` (a local program), `http` (Streamable
  HTTP), and `sse` (Server-Sent Events, used by older servers). An untouched
  example follows the type; a configuration you have edited is kept.
- **URL** (for `http` and `sse`) or **Command** (for `stdio`, the program and its
  arguments, split like a shell would but run without one) is typed straight
  into the form and written into the JSON.
- **JSON Configuration** opens `$VISUAL` or `$EDITOR` (default `vi`) on the
  server's JSON, with a one-line input as a fallback when no editor runs. The
  preview says whether it is valid and why not. In the web UI it is a multi-line
  field in the page.
- **OAuth sign-in** appears for `http` and `sse` servers. Switching it on sets
  `"auth": "oauth"`, allows 330 seconds for the handshake, and drops any
  `Authorization` header. After saving, `/mcp auth NAME` signs in: FastMCP runs
  discovery, dynamic client registration, PKCE, and a browser sign-in through a
  loopback callback, behind a waiting screen that Esc cancels. Connecting never
  opens the browser. A server that is not signed in shows as `error` with
  `Not signed in to NAME. Run /mcp auth NAME to sign in.`, and the prompt goes on
  without it. The access and refresh tokens and the registered client are saved
  encrypted in `credentials-mcp-NAME.enc`, whose key Pax keeps in your OS keyring
  (service `pydantic-ai-pax`), or in a private `credentials-mcp-NAME.json` when no
  keyring exists, so restarting Pax reuses
  or refreshes them instead of signing in again. Tokens belong to the URL they
  were issued for: after changing the URL, sign in again. OAuth needs `https`,
  except for loopback servers.
- **On demand** is on by default, with a **Description** row for the line the
  agent reads about the server. Switching it off sets `"defer_loading": false`
  and puts the server's tools in every prompt; see
  [Load a server's tools on demand](#load-a-servers-tools-on-demand).

The dashboard shows each server as `running` (connected), `ready` (enabled;
connects once the agent loads it, or on the next prompt for an eager server),
`stopped`, or `error` (a failed connection, or a referenced environment variable
that is not set). Saved and enabled servers are
available to the agent from the next prompt; `/mcp start` is not required, but
connects now and lists the tools. Once connected, a server stays connected
between prompts. A server that cannot connect is marked `error` and left out of
the prompt instead of failing it; `/mcp logs NAME` shows why. `/mcp stop`
disconnects the server and disables it until `/mcp start`. The model sees tools
prefixed by server name, for example `local_search`. An on-demand server's
status also says `on demand (not loaded)` or `on demand (loaded)`, and
`/mcp status NAME` shows its `loading` and the `about` line the agent reads.

In the web UI, the Settings window's **MCP servers** section (`#settings/mcp`, or bare
`/mcp` typed in the composer) is the same command in the page. It lists each server with
its state (`running`, `ready`, `stopped`, `error`, or needing its OAuth sign-in), what it
runs, and where it is defined. **Add server** opens the form above as dialogs, and a
server's **Manage** offers the subcommands that apply to it: start or connect, stop,
restart, its tools, its recent logs, sign in or out, edit, and remove (after a
confirmation). Each runs as typing it would, and the terminal prints the result. When the
repository has project MCP files, a banner shows whether they are trusted, and **Review**
shows each file's contents before you trust or revoke them. The section is `/mcp`'s
declared menu, `pydantic_ai_pax.mcp.servers_menu`, asking through `Dialogs`.

Only install servers you trust. Stdio servers run programs with your user
permissions, launched as an executable plus arguments without a shell. Remote
servers receive tool arguments and can return untrusted content. HTTP redirects
are rejected; configure the final endpoint URL.

### Where servers are stored

`/mcp install` and `/mcp edit` write `mcp.json` in the Pax config folder
(`~/.config/pydantic-ai-pax/`, or under `$XDG_CONFIG_HOME`). The file is created
readable only by you. Do not put secrets in it: write `$VAR` or `${VAR}` in an
`env` or `headers` value and Pax fills it from its own environment when it
connects, so the file holds only the reference; a server whose variable is
unset shows as `error` until you set it. Stdio server stderr goes to `mcp_logs/NAME.log` next to
`mcp.json`, which `/mcp logs` reads. The file shape is:

```json
{"servers": {"local": {"type": "stdio", "command": "uvx", "args": ["my-mcp-server"], "env": {"TOKEN": "$MY_TOKEN"}},
             "remote": {"type": "http", "url": "https://example.com/mcp", "headers": {"Authorization": "Bearer $API_KEY"}}}}
```

Stdio servers also accept `cwd`; `http` and `sse` servers accept `auth: "oauth"`;
every server accepts `timeout` (seconds for the initialize handshake),
`enabled: false`, `defer_loading: false`, `description`, and `authority`. Names start with a letter and contain letters, digits, and
hyphens. Underscores are reserved for the separator so server/tool name pairs
cannot produce the same name.

### Load a server's tools on demand

Putting every server's tool definitions in every prompt gets expensive with a
few large servers and makes it harder for the model to pick the right tool, so
each server keeps its tools out until the agent needs them:

```json
{"servers": {"tracker": {"type": "http", "url": "https://mcp.example.com",
                         "description": "Issue tracker: search, read and update tickets."}}}
```

The server becomes the
[on-demand capability](../../docs/capabilities/on-demand.md)
`mcp_NAME`: the agent sees one catalog line, `mcp_tracker: Issue tracker: ...`,
and calls `load_capability` when the task needs it. Its tools then come with the
same `tracker_` prefix, approvals, and hooks as an eager server's, and stay loaded for the
conversation, also after `/resume`, until it is compacted; after that the agent loads it again
when it needs it. The server connects only once the
agent loads it, so an unused server costs one catalog line and no process.

Without a `description`, the catalog shows the first line of the server's own
instructions, or its title, once it has connected in this session (after
`/mcp start`, `/mcp tools`, or a load), and `Tools from the NAME MCP server.`
before that. A `description` you write is the better choice: the agent decides
whether to load the server from it. A server below `"operator"` authority is listed
as `Tools from the NAME MCP server.` instead, whatever its `description` (see below). `/mcp tools NAME` lists the tools either way.

Set `"defer_loading": false` (or switch off **On demand** in the form) to keep a
server eager when most prompts use it: loading it costs the agent an extra step.
A Pax build from before on-demand became the default loads a server without the
key eagerly.

A Pax build older than these keys rejects a `mcp.json` or project file that uses
them. When servers given as plugin settings use them, `/plugins add`, `enable`, or
`disable` in a session saves the `mcp` settings with the `mcp-defer-loading` feature
tag, so an older build ignores every server saved in those settings, with a notice,
instead of failing to load `mcp`. A server that sets `authority` tags them with
`mcp-authority` the same way, for builds from before that key.

### Project servers and trust

A repository can commit either or both of these project files. Each is found by
looking in the session's directory, then each parent up to the git root:

| Path | Shape |
| --- | --- |
| `.pax/mcp_servers.json` | `{"servers": {...}}`, the same shape as your `mcp.json` (falls back to `.clai/mcp_servers.json`) |
| `.mcp.json` | Claude Code's project scope: `{"mcpServers": {...}}` |

A `.mcp.json` written for Claude Code loads as is in the common case:

```json
{"mcpServers": {"github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
                            "env": {"GITHUB_TOKEN": "${GITHUB_TOKEN}"}},
                "docs": {"type": "http", "url": "https://example.com/mcp"}}}
```

As in Claude Code, `type` can be left out for a stdio server (an entry with a
`command`); `http` and `sse` servers name their `type`. Each server otherwise takes
the keys described above. Differences from Claude Code: `$VAR` and `${VAR}` are
expanded only in `env` and `headers` values (not in `command`, `args`, or `url`),
`${VAR:-default}` is not supported, server names cannot contain underscores, and
keys Pax does not know fail loudly with the file's path. Claude Code's user and
local scopes (`~/.claude.json`) are not read.

Because a stdio server runs a program, project servers do not load until you run
`/mcp trust accept`, which accepts every project file found. Trust is
stored in your `mcp.json`, keyed by each file's path and a SHA-256 of its
contents: any change to a file unloads its servers until you accept again, and
a repository cannot trust itself. A stdio server whose `command` is a relative
path (such as `./scripts/mcp-server`) resolves against the folder holding
`.mcp.json`, `.pax`, or `.clai`, while its `cwd` stays relative to the session's
folder; trust covers the project MCP file's bytes, not the programs it invokes.
A symlinked project file or `.pax`/`.clai` folder is never trusted, so a
repository cannot point at a file you trusted elsewhere. `/mcp stop` on a
project server lasts for the session; edit the project file to change it
permanently. When a name exists in more than one place, your own server wins,
then plugin settings, then `.pax/mcp_servers.json` (or `.clai/mcp_servers.json`
fallback), then `.mcp.json`.

### How much a server is trusted

Every server accepts `authority`: `"operator"`, `"user"` or `"none"`, how much
authority what the server adds mid-conversation, such as its instructions, has with
the model. Below `"operator"`, Pax lowers the server's capability with
`with_authority`, so that content reaches the model as data rather than in your
instructions. An on-demand server below `"operator"` is listed in the catalog as
`Tools from the NAME MCP server.`, not by its `description` or its own instructions.
An unrecognized value is an error. Its tool names and descriptions
still reach the model as the server wrote them.

Where a server is configured only caps its `authority`, and never raises it. Your
own servers and plugin-settings servers are capped at `"operator"`, so omitted, the
field means `"operator"`. A server from a project file is capped at what
[folder trust](docs/reference.md#folder-trust) gives that folder's files: `"none"`
in an untrusted or undecided folder, `"operator"` in a trusted one. Outside a Git
repository, a file Pax finds in a folder above the session's is also capped at that
folder's own decision, so trusting a subfolder doesn't extend to it. Omitted, it has
as much as that allows. Accepting a file with `/mcp trust accept` lets its servers
run; it doesn't raise the cap. A server that asks for more than its folder allows
is capped, and Pax prints a line naming the server, the level it asked for and the
level it got.

### Plugin settings and gaps

Servers configured the older way, as plugin settings
(`/plugins add mcp pydantic_ai_pax.mcp '{"servers": {...}}'`), still load and show
up in `/mcp` with source `plugin`; change or remove them through `/plugins`.
The older `"transport"` key is still read as `"type"`.
`/plugins disable mcp` removes both the tools and the command.

Compared with Code Puppy, Pax has one agent, so there are no per-agent server
bindings and no `silence-warning` command: every enabled server is offered to
the agent. There is no built-in server catalog, so there is no `/mcp search`.
The plugin adds no telemetry beyond core's tool spans, and does not enable MCP
sampling or native provider-side MCP.

## On-demand authoring help

The default Pax agent lists `pax_customization` as one deferred capability.
Its catalog entry tells the model to load it when asked about Pax itself. Only
then does the model get `search_pax_docs(query)` and `read_pax_docs(path)`, with
a short instruction to read the
[customization guide](pydantic_ai_pax/customization.md) before advising on Pax
customization. An ordinary coding turn gets neither the docs nor their tools.
The docs are read on tool invocation, a section at a time for long ones. No
checkout or network connection is needed.
[Ask Pax about itself](docs/reference.md#ask-pax-about-itself) lists
the docs and how paths and long docs work.

The customization guide includes examples for commands, hooks, settings,
renderers, custom Termflow menus, and custom model launchers. It also names
current limits: PluginHost does not replace the prompt editor or change the
built-in model catalog's entries. Those need a custom agent launcher or a source
change, as explained in the guide.

Custom agents can opt in with `PaxDocs()` from `pydantic_ai_pax.pax_docs`;
`customization_guide()` from `pydantic_ai_pax.customization` returns `ClaiDocs` for agents and saved sessions that already use
`clai_customization`, `search_clai_docs`, and `read_clai_docs`. New agents should use `PaxDocs()`. The default agent restores the older tools only if the session history loaded them.
Both sets of tools only return documentation; they do not write files, activate plugins, or
grant permission to execute generated code. Keep the customization guide aligned
with this contract when changing plugin APIs.

## Default code rendering

The default stream renderer buffers fenced code until the fence closes or the
text part ends, then highlights the whole block. This preserves multiline lexer
context. Unlabelled and Markdown fences stay literal; unknown languages use
plain text. Long code lines wrap to the terminal width. Prose still streams line
by line. A plugin renderer that handles a text event replaces this default
rendering for that event.

## Tool retries

Pax defaults to three retries per tool call. `/set run.tool_retries N` changes
that default for subsequent turns; `N` must be a non-negative integer, with `0`
disabling retries. Explicit retry limits on a tool or toolset take precedence.
Output-validation and HTTP transport retry budgets are unchanged.

## Tool errors

An exception that a plugin's tool or an MCP tool raises does not end the turn. Pax's
agent sends the model a failed tool result that names the tool and the exception type,
such as "`crash` raised RuntimeError", and the model decides whether to call it again
or try another way. The exception's message is left out, since it can carry file paths,
hostnames, or connection strings, and the terminal shows the same failed result, so the
message is hidden from you too: to debug a tool, log the exception from inside it or call it
outside Pax. To tell the model something, raise `ModelRetry` (try
again, within the tool's retries) or `ToolFailed` (this call failed for good) with the
message. `CallDeferred`, `ApprovalRequired`, `SkipToolExecution`, `UsageLimitExceeded`,
`UserError`, `WorkspaceUnavailableError` (the turn stops, since a lost sandbox may already
have run the command), and cancelling the turn keep their usual meaning. The message of a
`ModelRetry` or `ToolFailed` reaches the model unchanged, including the error text an MCP
server returns, so keep secrets out of MCP error responses. A `tool_execute_error` hook
no longer sees the exceptions reported this way. This is harness
[Report Tool Errors](../../docs/harness/report-tool-errors.md), bound to the agent `pax`
builds. An agent you bring with `--agent` or `chat(agent)`, and `open_stock_agent`, leave
it out, so an exception ends the run there.

## Credentials

Pax's `/login openai-codex`, `/login github-copilot`, and the vllm and openrouter connections store tokens
in the configured keyring backend, not plugin settings. Plugins that need an API key, such as
[`posthog`](#posthog-posthog-analytics-signed-in-for-pax), keep it in `/keys` and save only its name. Large token bundles use
multiple entries to fit Windows Credential Manager's size limit. When no keyring
backend exists, credentials go to a per-account `0600` file under the user's Pax config
directory instead. None of this changes plugin APIs. See
[Codex authentication](docs/reference.md#codex-authentication) for storage and security
details.

### GitHub Copilot subscriptions

```bash
uv run pax
```

Run `/login github-copilot`. Login adds every model your account's catalog lists
to `/model` and, when you have not chosen a model, selects a recent strong one, such
as Claude Opus 5.5 or Gemini 4 Argon; a model you chose stays selected. To switch,
open `/model add` and choose `github-copilot`. The provider menu also starts login
when no credentials exist. If listing the models fails, the login stays saved and
Pax reports why.

No application registration or client ID configuration is required. Pax supplies the same
[public Copilot OAuth client ID as Pi](https://github.com/earendil-works/pi/blob/fde38ed7c2f64434beffc6c0ec3b9994cb89ae23/packages/ai/src/auth/oauth/github-copilot.ts#L10-L11)
and requests `read:user` access to your GitHub profile. This identifies the existing
Copilot OAuth application, not a separately registered Pax application.
`GITHUB_COPILOT_CLIENT_ID` is an optional override for your own device-enabled OAuth
application; unset or blank uses the bundled default. The workspace pins the merged
Pydantic AI device-flow implementation until its release.

Login prints a code and `https://github.com/login/device`, then starts polling.
Open the link on this or another device and approve only your own session's code.
Pax does not launch a browser, so a text browser cannot block login or take over
an SSH terminal. Ctrl+C stops polling; GitHub controls expiry. There is no localhost callback.
GitHub authorization does not establish Copilot access: login and the menu query
your account's catalog and keep only picker-enabled `/chat/completions` models.
The shared model menu includes details and `Tab` settings. Subscription and
organization policy still control inference access. A known ID also works with
`/model github-copilot:claude-haiku-4.5`.

The `github-copilot` keyring account is separate from Codex and named API keys.
Without a keyring, Pax reports the plaintext `credentials-github-copilot.json`
fallback, created with mode `0600`. Tokens and issuance time stay out of settings,
history, and login output. Expiring tokens require another `/login github-copilot`;
there is no automatic refresh. Failed or cancelled authorization preserves the
previous login.

Saved login takes precedence over `GITHUB_COPILOT_API_KEY`,
`GITHUB_COPILOT_API_TOKEN`, and `COPILOT_GITHUB_TOKEN`, checked in that order when
no login is saved. Copilot login does not read `GH_TOKEN`, `GITHUB_TOKEN`, the
`GITHUB_TOKEN` key in `/keys`, or another application's token files; that key
belongs to the separate [`github` plugin](#github-tools-from-githubs-hosted-mcp-server). This is shell-owned authentication, not a plugin API.
Core owns inference and its telemetry; Pax adds no login-specific spans.
Bare `/login` asks which sign-in to run.

## Herdr integration

The built-in `herdr` plugin (`pydantic_ai_pax.builtin_plugins.herdr`) is enabled
by default and reports automatically inside a [herdr](https://herdr.dev) pane.
Use `/plugins disable herdr` to release the pane and persistently stop reporting;
`/plugins enable herdr` restores it. On upgrade, eligible panes that used the
previous disabled default begin reporting; an existing saved opt-out stays disabled.
No herdr-side integration install is needed. The plugin requires `HERDR_ENV=1`,
`HERDR_SOCKET_PATH`, and `HERDR_PANE_ID`; optional `HERDR_TAB_ID` enables tab titles.
Outside herdr, on Windows, or in a session without a terminal (such as `pax --web`),
it contributes nothing and starts no worker.

It reports `working` while agent runs are in flight, `blocked` while `AskUser`
waits for an answer, and `idle` otherwise. Failed and cancelled runs return to
`idle` too. Nested runs are counted; concurrent question waits are tracked by
request ID. Tool names supply activity text, never tool arguments or results.
User-opened menus do not report `blocked`. `AskUser` is the only built-in
question that waits for the user during a run, since Pax asks for no tool
approvals; a third-party plugin's own approval UI is not tracked. Herdr owns
attention notifications; this plugin sends none. Pax's separate `notifications`
plugin remains enabled by default and is not automatically disabled inside herdr.
To avoid duplicate desktop alerts, use `/plugins disable notifications` if you
prefer herdr's alerts.

Reports use the source `pax`, and herdr shows the agent as `pax`, also when it
runs as the deprecated `clai2` command. Releases before this one reported both
as `clai2`. Persisted sessions report their stable
conversation ID and SQLite database path, not a per-run ID, along with the
command herdr (0.9.2 or later) runs to restore the pane after a herdr server
restart:

- `pax --resume SESSION-ID` once the conversation is saved
- `pax --session-id SESSION-ID` before its first prompt, so the pane reopens
  the same empty conversation rather than the previous one

Either adds `--database` with the exact settings database path when it is not
the default `config.db`. The command runs `pax` from your `PATH` and does not
repeat `--model` or `--agent`. A host without a settings database path, or a
path containing an apostrophe or a control character (which herdr refuses),
sends no command. Turn restoration off in herdr with
`[session] resume_agents_on_restore = false`. Hosts without Pax session
persistence still report state and token metadata.

Metadata has a 24-hour TTL and reports `$model`, `$tokens` (retained-history
input plus output tokens), and `$context` (percentage from the compaction
plugin's context events; cleared with JSON null when unknown so a prior turn's
value does not linger). To display them, add them to the `rows` of your herdr
sidebar, which agents that report themselves use:

```toml
[ui.sidebar.agents]
rows = [
  ["state_icon", "agent", "$model"],
  ["$tokens", "$context"],
  ["workspace", "tab"],
]
```

Herdr's `rows_by_agent` accepts only the agents herdr detects itself, and it
rejects the whole configuration file for any other key, such as `pax` or
`clai2`. If you followed earlier advice to add a `rows_by_agent.clai2` table,
herdr has been using its default settings since; move those rows to `rows`
(`herdr config check` shows the error). No prompts, answers, or tool contents
are sent; session IDs, database paths, and conversation titles are sent to the
local herdr socket.

A distribution of Pax that ships under its own name replaces
`pydantic_ai_pax.cli.install.agent_name` to have herdr show that name, as it
replaces `command_name` for the resume command. Replace it everywhere it was
imported, or before the herdr plugin loads. The source stays `pax`: it names
this integration, not the agent.

The pane title follows the persisted conversation title, including background
naming and manual renames in `/resume`, as `on_conversation_changed` reports
them. Each metadata update keeps the current title. Only unnamed single-pane
tabs (where the tab label still matches its tab number) are renamed; a tab that
already has a custom name is left alone, while the pane metadata title still
updates. For a tab Pax renamed, the original tab label is restored on session
changes or clean unload, unless the tab was later renamed manually or split into
multiple panes. An abrupt exit may leave the last tab label in place.

Socket IO uses a plugin-owned daemon worker with bounded, latest-wins mailboxes.
State and session reports take priority over activity and metadata. Requests
retry up to three times with the same sequence number; missing sockets and
server errors are nonfatal. Unloading discards queued work and attempts one
release with bounded shutdown. A departed or unresponsive herdr may miss
reports; they do not fail the agent turn.

## Agent of Empires integration

The built-in `aoe` plugin (`pydantic_ai_pax.builtin_plugins.aoe`) starts disabled. Run
`/plugins enable aoe` in a Pax session to let
[Agent of Empires](https://github.com/agent-of-empires/agent-of-empires) (AoE)
track Pax like its built-in agents. Register Pax as an AoE custom agent:

```toml
# ~/.config/agent-of-empires/config.toml
[session.custom_agents]
pax = "pax"
```

and start sessions with `aoe add --tool pax -l`, or pick `pax` in AoE's new-session
dialog. If AoE alerts you on status changes (its sounds, or `[status_hooks]` such as
`on_waiting = "notify-send ..."`), `/plugins disable notifications` avoids a second
desktop alert from Pax for the same turn.

The plugin does nothing unless Pax runs interactively (not `-p`) on Linux or macOS,
in a tmux pane of an AoE agent session: AoE names that session `aoe_<title>_<id>` and
sets the instance ID on it, which the plugin reads from `AOE_INSTANCE_ID` or the tmux
session's hidden environment. A Pax started from inside another Pax in the same
pane, such as from a `!` shell command, stays quiet so the outer one keeps reporting.

**Status.** AoE reads a custom agent's state from `/tmp/aoe-hooks-<uid>/<id>/status`;
the plugin writes it the way AoE's own hooks do, refusing a directory that is a
symlink, owned by another user, or open to group or others. It reports `running`
while a prompt's agent run is in progress (rewritten every minute, as AoE ignores an
older `running`), `waiting` while an `ask_user` question is open, `error` after a
failed turn until the next prompt's agent run starts, and `idle` otherwise. Background
`/fork` runs do not count as `running`, but a failed fork is a failed turn and shows
`error`; a fork starting or completing does not clear it.
Other approval prompts are not tracked. The file is removed when
Pax exits; AoE removes the directory when it stops the session.

**Idle check.** `idle` beside the status file holds `true` only while restarting the
pane loses nothing: no session of this Pax, browser-opened ones included, has a turn,
command, queued prompt or command, background `/fork`, or delegated task
(`host.process_idle`). It is `false` otherwise, rechecked every second, and removed when
Pax exits. Unlike the `idle` *status*, which ignores queued input and background work, it
is safe to restart on. It is a sample: input typed after it was written is not counted,
so read it just before restarting. It is also advisory: commands the agent runs as your
user can write it too, so isolate them, as in a sandbox, if that matters. Check the
directories as Pax does before trusting it (GNU `stat`):

```sh
base=/tmp/aoe-hooks-$(id -u); dir=$base/<id>
for d in "$base" "$dir"; do
  [ -d "$d" ] && [ ! -L "$d" ] && [ "$(stat -c %u:%a "$d")" = "$(id -u):700" ] || exit 1
done
[ -f "$dir/idle" ] && [ ! -L "$dir/idle" ] && [ "$(cat "$dir/idle")" = true ] && echo safe to restart
```

**Conversation.** The current conversation ID goes to `session_id` beside the status
file, and to `$XDG_STATE_HOME/pydantic-ai-pax/aoe/<id>` (default
`~/.local/state/pydantic-ai-pax/aoe/<id>`, mode 0600). When AoE restarts the session,
Pax starts empty, so the plugin resumes the conversation recorded there and shows its
history, as `/resume ID` does; `--resume`,
`--continue` when it finds a session, `--session-id`, and `--fork-session` take precedence
(`SessionStart.conversation_chosen`). It is resumed also when it was saved in another
directory, such as after AoE renamed or moved a worktree, and continues in the pane's
directory. When it cannot be resumed, Pax says why and starts a new conversation. AoE's
own resume, `--fork-from`, and smart rename apply to its built-in agents only.

**Title.** Off by default, so the AoE session keeps the title you gave it. To title it after
the conversation instead, turn on `titles`:

```text
/plugins add aoe pydantic_ai_pax.builtin_plugins.aoe '{"titles": true}'
```

Then, when the conversation's title changes (its first prompt, background naming, or a rename
in `/resume`), the plugin runs `aoe session rename ID --title=TITLE`, in a linked Git worktree
too. There, AoE's `session.tie_workdir_to_name` (on by default) refuses the rename while a turn
runs, but between turns it moves an AoE-managed worktree to follow the title, out from under the
Pax still working in it: its file and shell tools then fail until you restart it in the new
directory. Turn `tie_workdir_to_name` off in AoE before turning `titles` on. The plugin stops
trying for the session once AoE refuses a rename; a rename that times out is tried again with
the next title. AoE renames the tmux session to match.

All file and process work runs off the event loop, and failures are logged at debug
level, never raised into a turn. `/plugins disable aoe` stops reporting.

## Scheduled wake-ups

The default-enabled `timers` plugin (`pydantic_ai_pax.builtin_plugins.timers`) binds harness
`Timers` over a session-scoped `TimerRegistry` owner. The agent gets `schedule_timer`,
`list_timers`, and `cancel_timer` for one-shot or recurring check-ins. In interactive sessions,
timers survive between turns within the active conversation, the status row shows the pending timer
count, `/timers [cancel <id|all>]` inspects or cancels them, and firing while idle calls `host.wake()`
to start an automated turn with no synthetic user prompt. Switching conversations (`/clear`, `/new`,
`/resume`) or deleting a conversation cancels its pending timers and queued wake-ups so no hidden
timers keep running for off-screen conversations. Background `/fork` runs and delegated sub-agents
use their own conversation IDs and receive no foreground timer tools. In headless `-p` runs or non-TTY line-mode sessions
(`host.can_wake` is `False`), the plugin exposes no timer tools so prompts that cannot be woken never
promise an automatic wake-up. Settings: `max_timers` (default `10`), `max_recurring_fires`
(default `10`), `min_delay_seconds` (default `1.0`), and `max_delay_seconds` (default `86400.0`).

## Desktop notifications

The default-enabled `notifications` plugin (`pydantic_ai_pax.builtin_plugins.notifications`)
observes `turn_end` for completed and failed turns and `AskUserRequestedEvent`
before the answer picker waits. Cancelled turns do not notify. It registers no
tools or instructions and has no plugin settings. Its title is `Pax`; its
messages contain only generic status text, never conversation content or errors.

macOS uses `/usr/bin/osascript`; enable Script Editor notifications in System
Settings > Notifications. Linux uses `/usr/bin/notify-send` when installed and a desktop
notification service is available. OS permissions and Focus settings determine
delivery. Windows, SSH, headless mode, and redirected output are skipped. Local
tmux needs no passthrough because delivery uses the OS, not terminal escapes.
The plugin does not detect focus and submits notifications even in the active
terminal. Submission is awaited with a two-second timeout; missing services,
nonzero exits, and timeouts are nonfatal. Cancellation still propagates. It emits
no notification-specific telemetry.

`/plugins disable notifications` persists an off override. Use
`/plugins enable notifications` to load it again or `/plugins remove notifications`
to restore the built-in default. Normal plugin unloading discards its handlers;
there are no background workers to stop.

## Terminal status

The default-enabled `terminal_status` plugin (`pydantic_ai_pax.builtin_plugins.terminal_status`)
writes [OSC 7501](https://control-codes.page/proposals/osc-7501/) Program Status
reports to the session's console, which Ghostty-based terminals such as cmux show
per pane. Each one is for the terminal's root record and carries `app=pax`. `msg`
is base64, as the protocol requires, and holds only generic status text, never
conversation content or errors. It registers no tools or instructions and has no
plugin settings.

It observes `session_start`, `turn_start`, `turn_end`, and `session_end`, and
contributes one capability that wraps each run and observes
`AskUserRequestedEvent`, `AskUserAnsweredEvent`, and core's
`DeferredToolRequestsEvent` and `DeferredToolResultsEvent`. It also follows its
session's user waits, where `wait_for_sign_in` (`pydantic_ai_pax.plugins.sign_in`)
reports `SIGNING_IN` while its waiting screen is open. At each change it reports
the state they add up to, the first that applies:

- `blocked` with `kind=permission` while `/permissions` holds a tool call for
  the user to approve
- `blocked` with `kind=question` while any `ask_user` question waits
- `blocked` with `kind=auth` while a sign-in waits for the browser
- `working` while any turn is open; a `/fork` runs one beside the foreground
- otherwise how the last turn to end finished: `done` when it completed, `error`
  when it failed, and `idle` when it was cancelled or before the first turn
- `clear` on `session_end`

A cancelled run's open questions and approvals get no answer event, so they end
with the run.

Reports need a terminal console but not a local desktop, so SSH sessions send
them. Headless runs, redirected output, a terminal with `TERM=dumb` (or
`unknown`), and a legacy Windows console without VT processing get none, since
the last two would print the sequence as text. They are sent without
querying support first, since terminals ignore an OSC they do not know. tmux and
screen drop OSC sequences they do not know, so a session inside them does not
update the outer terminal.

A live session the terminal does not show writes nothing. It follows its
session's changes, so when the terminal switches to it, it reports its current
state at once.

`/plugins disable terminal_status` persists an off override, and
`/plugins remove terminal_status` restores the built-in default. Disabling it
sends `clear`.

## Lifecycle hooks: commands from settings

Many per-project rules are one command: format a file after an edit, refuse
edits under `migrations/`, run a linter when a turn ends, or ping the desktop.
The default-enabled `hooks` plugin (`pydantic_ai_pax.builtin_plugins.hooks`) runs
commands from a `hooks` table, with no Python plugin to write. A repository puts
the table under the `hooks` key of its `.pax/settings.json` (or `.clai/settings.json` fallback):

```json
{
  "hooks": {
    "before_tool": [
      {"tools": ["write_file", "edit_file"], "command": ["./scripts/guard-paths.sh"], "timeout": 10}
    ],
    "after_tool": [
      {"tools": ["write_file", "edit_file"], "command": ["uv", "run", "ruff", "format", "--", "{path}"]}
    ],
    "turn_end": [
      {"command": ["notify-send", "pax", "turn finished"]}
    ]
  }
}
```

Your own table is the `hooks` plugin's settings, which apply in every
repository: `/plugins add hooks pydantic_ai_pax.builtin_plugins.hooks '{"turn_end": [...]}'`
saves it, and `/plugins remove hooks` empties it again.

| Event | When | Can it block? |
|---|---|---|
| `before_tool` | a tool call's arguments are valid and it is about to run | yes, with exit code `2` |
| `after_tool` | a tool call returned | no |
| `turn_start` | a prompt was submitted, before the agent run | no |
| `turn_end` | the turn finished, failed, or was interrupted | no |

Each entry takes:

- `command`: a list of arguments, run without a shell, or a string, run by the
  shell as written. In a list, `{name}` in any argument after the program is
  replaced by the tool argument `name` when it is a string, number, or boolean,
  and is otherwise left as written. A string command gets no replacements. Tool
  arguments come from the model, so keep them out of shell code: write
  `["sh", "-c", "ruff format -- \"$1\"", "sh", "{path}"]`, not `{path}`
  inside the script, and put `--` before a placeholder where the program takes
  it, so a value starting with `-` is not read as an option.
- `tools` (tool events only): run only for these tool names; every tool when
  left out.
- `timeout`: seconds, `60` by default, before the command is stopped.

Commands run one after another in the session's folder. A project's list
command whose program is a relative path containing a `/`, such as
`./scripts/guard-paths.sh`, is found from the project folder (the one holding `.pax` or `.clai`), whichever
subdirectory you start Pax in. Each command gets a JSON object on stdin:

| Field | Events | Value |
|---|---|---|
| `event` | all | the event name |
| `session_id` | all | the saved conversation's ID, or `null` |
| `cwd` | all | the session's folder |
| `tool_name`, `args` | `before_tool`, `after_tool` | the tool and its validated arguments |
| `result` | `after_tool` | the tool's result as text, cut to 4,000 characters |
| `prompt` | `turn_start`, `turn_end` | the prompt |
| `outcome` | `turn_end` | `completed`, `failed`, or `cancelled` |

Exit code `0` means go on. A `before_tool` command that exits with `2` stops the
call: the tool does not run, and the model gets the command's stderr as the
tool's result, so it can adjust. Any other non-zero exit, a command that cannot
start, and a timeout are printed as a warning, and the run goes on. One
exception is a tool argument the OS cannot pass to a command, such as one with a
NUL byte or one past the OS's length limit: it stops a `before_tool` call too,
so the model cannot skip a guard that way. On Windows, a list command whose
program is a `.bat` or `.cmd` file, or `cmd` itself, takes a filled value only
when it holds ASCII letters, digits, spaces and `_-.:/\@+`; it refuses any other
value the same way. `cmd.exe` reads all of such a command's arguments as one
command line, so pass any other value through the JSON payload on stdin, whose
`args` carries the tool's arguments unchanged. Stdout is
discarded. Each command runs in a process group of its own: a timeout or an
interrupted turn stops the whole group, while anything a command that exits on
its own leaves running in the background carries on. Every run is a
`clai hook EVENT` span, with the command, the tool, and the outcome (`ok`,
`blocked`, `failed`, or `timeout`); a failed, blocked, or timed-out run marks
its span as an error. When tracing leaves out content, the span keeps
the command as configured, without filled placeholders, and leaves out stderr.
Warnings and spans show the first 1,000 characters of a command.

A project's table is code from the repository, so it gets the same approval as a
project's plugins. It is listed in `/plugins` as `project_hooks` (project), off,
and runs only after `/plugins enable project_hooks`. The approval covers the
table exactly as it is, and the contents of each program inside the project that
a list command runs, such as `["./scripts/guard-paths.sh"]`: once the file's
`hooks` or one of those programs change, they stay off until you enable
`project_hooks` again, and removing them stops them too. Pax checks such a
program every time it starts it. One that changed does not start: it is reported
as a failed command, or for `before_tool` as a blocked one, which stops the call
instead of letting it through. The check runs just before the start, so a change
landing between the two is not caught. A string command is approved as written:
the programs it runs are not checked. Nor does the approval cover a program
outside the project, such as `sh` or `/usr/bin/python3`, a file such a program
reads, or a script passed to another program, as in `["python",
"scripts/check.py"]`; make the script a list command's program to have the
approval cover it. A table cannot be approved while one of its programs is
missing or unreadable. Pax remembers one approved project table at a time, and
it runs only in sessions whose project file declares that very table. Headless
runs use the same approval, so they only run a project table you already
approved. A project cannot list the hooks plugin's module in its `plugins`,
under any id.

## Observability: default agent tracing

The built-in `observability` plugin (`pydantic_ai_pax.builtin_plugins.logfire`) is enabled by default in
the stock CLI. It registers Pydantic AI's `Instrumentation` capability with an
isolated Logfire instance, not custom tracing hooks, and while loaded points
`Agent.instrument_all` at that instance, so agents built elsewhere (the compaction
summariser, sub-agents, session naming) and `/compact`'s `compact_messages` span are traced too.
Unloading restores the previous `Agent.instrument_all` setting. Agent/model/tool spans include timing, token usage, failures, text content,
and binary image attachments by default, including retained history used by
later turns. This may export source code, file contents, and screenshots; verify
the configured telemetry destination first.

Startup plugin load failures reported in the terminal, including missing optional dependencies,
are recorded with their exception and traceback through this same instance. This does not require
`ui_events`. Reporting waits until startup loading finishes, so failures before the
observability plugin loaded are included. Disabling observability stops this reporting;
the existing terminal messages remain.

Other errors Pax shows and then carries on from are recorded the same way, as `error` logs
with their exception and traceback, also without `ui_events`:

- A failed turn, from `TurnEnd.error`, under the session root. An error that left the agent
  run is already recorded on the run's span, so this covers failures before or around it,
  such as a model provider with no login or a failing `on_turn_start`.
- A failed slash command, such as an HTTP error from `/update`, under the command's span
  when `ui_events` is on and the session root otherwise. A usage error (`ValueError` or
  `UserError`, including settings a plugin rejects on `/plugins add`) is expected, so it is
  not recorded; with `ui_events` on, the command's span notes its type.
- A plugin handler that fails without stopping Pax (`on_turn_end`, `on_session_end`,
  `on_plugin_load_failed`), with the plugin's name.

The exception message and traceback get Logfire's normal scrubbing. They can quote a prompt
or a pasted secret, so with `include_content: false`, the default, these records, and startup load
failures, keep only the exception's type in their `exception` event, as agent spans do.

Credentials are read from `LOGFIRE_TOKEN` or the SDK's `logfire_credentials.json`
in `$XDG_CONFIG_HOME/pydantic-ai-pax/logfire/`, defaulting to
`~/.config/pydantic-ai-pax/logfire/`. SDK configuration is read only from that user
directory too. Repository-local configuration/credentials and the SDK's
`LOGFIRE_CONFIG_DIR`/`LOGFIRE_CREDENTIALS_DIR` overrides are ignored. Relative
`XDG_CONFIG_HOME` values fall back to `~/.config`. A checkout cannot select the
telemetry destination through its own files. Without credentials the default
`if-token-present` mode does not export to Logfire or start interactive setup. Console logging is disabled. Other SDK configuration,
such as explicit OTLP exporters, still applies. The SDKs' own log messages, such as
failed or retried exports, never print to the terminal; a logging handler that a
plugin configures still receives them.

Export problems, such as a request to Logfire timing out, are logged as
warnings and errors by the `logfire` and `opentelemetry` loggers. Logfire retries
failed span exports from disk; OpenTelemetry drops a metrics batch it could not
send. In the interactive shell these records go to `telemetry.log` next to
`config.db` (owner-only, rotated at 1 MB, one previous file kept) instead of over the editor,
and Pax names that file on exit when the session wrote to it. A logger your own
application already handles, when embedding `chat()`, is left alone. Headless
`pax -p` still writes them to stderr, separate from the answer on stdout.

Previously named `logfire`, this plugin keeps existing enabled/disabled choices,
settings, and saved token references. No reconfiguration is needed. Old commands
and project or drop-in declarations using `logfire` refer to the same plugin,
not a second tracing instance. If both names were saved, the `observability`
declaration takes precedence; edits and removal apply to that one shared entry.

Manage it with `/plugins disable observability`, `/plugins enable observability`, or
`/plugins reload observability`. `/plugins configure observability` (or `c` on
`observability` in `/plugins`) opens its settings menu, which the web UI's plugins
panel also shows: **Logfire project** runs the setup described below, and the other
rows edit the options listed here. Each edit saves at once, and the plugin is loaded
again when you close the menu (in the web UI, after each edit), so the next run uses it. Without a chosen project, that row notes whether `LOGFIRE_TOKEN` or a
credentials file was found. Scripts can replace the declaration instead:

```text
/plugins add observability pydantic_ai_pax.builtin_plugins.logfire '{"include_content": true, "include_binary_content": true}'
```

Options are `service_name` (default `pydantic-ai-pax`), `include_content` and
`include_binary_content` (both default `false`, so credentials alone never export
prompts, results, or files; settings saved before that default that never set them
also leave content out), `httpx` (default `false`), and `send_to_logfire` (default
`"if-token-present"`, or `false`). The explicit plugin option takes precedence
over `LOGFIRE_SEND_TO_LOGFIRE`. Traces carry Pax's own version as
`service.version`, which `LOGFIRE_SERVICE_VERSION` and `OTEL_SERVICE_VERSION` do
not change. Tokens are not accepted in plugin settings;
`token` takes only the name of a `/keys` entry (`{"name": "CLAI2_LOGFIRE_TOKEN"}`),
whose write token then replaces `LOGFIRE_TOKEN` and the credential file, so its
project receives the telemetry. If that key is missing, the plugin warns and
exports nothing rather than falling back to another project.
`variables_key` likewise takes the name of a `/keys` entry, holding a Logfire API
key with the `project:read_variables` scope, which the plugin passes to
`logfire.configure(api_key=...)` instead of `LOGFIRE_API_KEY`. A capability that
reads Logfire managed variables through the plugin's instance then reads them
from that key's project; write tokens cannot read variables. The key is used only
when something reads a variable. If it is missing, the plugin warns and the SDK
reads `LOGFIRE_API_KEY` as if no key were chosen. The **Variables API key** row
sets it. The stock agent is named `pax`, the name its run spans carry.
Each model request span records only the messages of its own request; the run
span keeps the stored history, not what compaction or history processors sent.
At most 512 finished spans wait for export, so a stalled exporter drops the
oldest spans instead of growing memory; `OTEL_BSP_MAX_QUEUE_SIZE` sets another
size, and a larger `OTEL_BSP_MAX_EXPORT_BATCH_SIZE` raises it to that.
Content flags do not suppress all metadata: tool names and definitions may still
be recorded. Logfire's usual scrubbing is enabled. Set `httpx` to `true` to
instrument `httpx` and `httpx2` requests process-wide while this plugin is loaded.
With `include_content=true`, Logfire captures HTTP headers and request and response
bodies too; with it off, those are not captured. HTTP instrumentation is removed
on unload unless it was already installed by another owner.

`base_url` is the Logfire to send to: any address [Which Logfire](#which-logfire)
accepts, saved as its https origin. Unset, the SDK uses `LOGFIRE_BASE_URL`, else
the region the token names. The **Logfire project** row
sets `token`, `base_url`, `account`, and `send_to_logfire` for you (`R` on it
clears `token`, `base_url`, and `account` again): it asks which Logfire, runs
Logfire's own device sign-in there (the one behind `logfire auth`, not
the Logfire plugin's MCP OAuth, whose tokens only the MCP server accepts), reads your
account's email, lists the projects you can write to, and saves a new write
token for the one you pick in `/keys`. The sign-in waits behind a screen that shows
its link, where Esc cancels it. From the web UI's plugins panel, **Change…** on the
row asks each step as a dialog in the page. The sign-in token is used only during
setup. The flow lives in `pydantic_ai_pax.builtin_plugins.logfire_setup`.

In the [web UI](#web-this-session-in-your-browser), the plugin adds a **Logfire live view** side
panel: the project's live view filtered to the current conversation's trace
(`?q=trace_id='...'`), with the latest run's details open (`traceId` and `spanId`), so it follows
each new turn. The project's page comes from Logfire's `/v1/info` for the write token the plugin
sends with, asked once per load when the panel first shows; without a token, or with sending off,
the panel says how to set a project up. Logfire's `frame-ancestors` admits no `http://127.0.0.1`
port today, so the panel opens the live view in a window beside the web UI. The panel lives in
`pydantic_ai_pax.builtin_plugins.logfire_live`.

Agent runs and UI records nest under a `Pax session` root whose
`agent_session_id` is the saved conversation ID. Leaving a conversation, with
`/clear`, `/new` or `/resume`, ends its root unless another live session holds it;
resuming it later opens a new root under the ended one, in the same trace, until
`ROOT_LIFETIME`. Unloading the plugin ends its roots; reloading starts new traces
with the same saved conversation IDs. A root is exported only when it ends, so a
`Pax session opened` log under it carries its `agent_session_id` and email
from the start. With `--resume`, the root opens before the conversation is
chosen, so it is logged again with the saved ID once startup selects it.
Logfire rejects spans that started more than a day before they arrive, so a
root is also ended once it has been open for `ROOT_LIFETIME` (12 hours) in
`pydantic_ai_pax.builtin_plugins.logfire_session`. The next record opens a new
root with the same `agent_session_id`; a run under way stays in the old trace.

`user_tag` (default `logfire-account`) tags each session root, and only the
root and its `Pax session opened` log, with your email, as a Logfire tag and
the `user.email` attribute.
`logfire-account` uses the email in `account`, the account that signed in during
the **Logfire project** setup, while `token` still names the key that setup
saved. A token from elsewhere, a setup made before this setting existed, or a
server that does not report the email leaves roots untagged until setup runs
again. `git-email` uses `git config user.email` (Git is queried only then), and
`false` turns the tag off. Set **User tag** in
`/plugins configure observability`.

`ui_events` (default `true`; set `false` to opt out) also records Pax's UI interactions on the same
instance, as spans and logs in the `pax` instrumentation scope, which session
roots and plugin load failures share: menus opened and how they closed, slash
commands, `/set` changes, plugin actions, `/keys` saves and prompts, prompt
submissions, steering, interrupts, completions, and session start, clear, and
resume. Attributes carry names and listed choices, never typed values or
secrets. The exception follows `include_content`, like agent spans: while it is
on, a `prompt submitted` record also carries the prompt's text as `prompt`, cut
to 64,000 characters (`chars` keeps the full length). A `!` line records only
its kind and length: it never reaches the agent, and it can hold a secret such
as `!export KEY=...`. A slash command records only its name, never its
arguments, because any plugin can add a command and its arguments can hold a
secret. The chokepoints live in `pydantic_ai_pax.ui.telemetry`, and
`run_worker` opens every menu's span, so a new menu is covered without extra
code.
With `ui_events` on, the attributes that only hold names (`command`, `menu`,
`setting`, `key_name`, ...) are exempt from scrubbing, since names like
`OPENAI_API_KEY` or `sessions.naming` would otherwise be redacted. So is
`prompt`, which agent spans already record unscrubbed.

Unload flushes and shuts down only this plugin's providers. Pax waits at most
three seconds for this, then warns that some telemetry may not have been sent
and lets cleanup finish in the background. If an export is stuck, OpenTelemetry
can still delay Pax's exit. Reload creates a new instance. The supplied agent
and global OpenTelemetry providers are unchanged, and the existing global
propagator is preserved. The SDK may install shared executor propagation
helpers; those hooks are not removed on unload. Core's normal
instrumentation precedence applies: the plugin's explicit per-run capability
wins while enabled; disabling it restores the supplied agent's own tracing
behavior. Custom launchers must pass `builtin_plugins=DEFAULT_PLUGINS` to opt in
to stock built-ins. See [telemetry](docs/reference.md#telemetry-and-references).

## Linear: issues and projects

The built-in `linear` plugin (`pydantic_ai_pax.builtin_plugins.linear`) gives the agent the tools
of Linear's hosted MCP server through harness
[`Linear`](../pydantic_ai_harness/pydantic_ai_harness/linear/README.md), each named `linear_` plus the
server's name for it (`linear_list_issues`). It starts disabled. Turning
it on (`/plugins enable linear`, or Space in `/plugins`) opens its settings menu,
and `/plugins configure linear` (or `c` in `/plugins`) opens it again later:

```text
 Linear settings
 search: (type to filter)

 > Sign-in                  API key from /keys
   API key                  LINEAR_API_KEY
   Access                   Read-only
   Server instructions      Include
   Save & close

 / search - Space cycle - Enter edit - R reset - Esc close (changes are saved)
```

| Row | Choices | Default |
|---|---|---|
| Sign-in | an API key from `/keys`, or browser sign-in (OAuth) | API key |
| API key | a `/keys` entry, picked from a searchable list, or a new key typed into a masked prompt | `LINEAR_API_KEY` |
| Access | read-only, or read and write | read-only |
| Server instructions | pass Linear's own MCP instructions to the agent, or leave them out | include |

Outside search, Space cycles **Server instructions**, Enter edits a row, and `R`
resets it to the default. Access uses Enter because it can require sign-in.
Press `/` to search; Enter keeps the matches and restores these
actions, and Esc clears the filter first. Esc backs out of a picker
without changing anything. Each change is saved as you make it, so **Save & close**
and Esc both just leave the menu, and the plugin is reloaded with the new settings.
The same rows show in the [web UI](#web-this-session-in-your-browser)'s plugins
panel, where Sign-in, API key, and Access have a **Change…** button: their pickers,
key prompt, and sign-in open as dialogs in the page.
Read-only is the default because tools that create or change issues act on a
workspace your team shares. These rows are the settings harness `Linear` takes
from a user. Linear's hosted server has a single URL (with a read-only variant)
and takes the workspace from the account you sign in with, so the menu has no
base URL or workspace field.

The API key lives in [`/keys`](#saved-api-keys), not in plugin settings, which
are stored in plaintext. On the API key row, pick any saved key (one entry can
serve several plugins), or choose **Enter a different API key**. A new key is
saved in `/keys` as `LINEAR_API_KEY`; if that name already exists, Pax asks
before replacing it, since other plugins may use it. The plugin stores only the
key's name and looks the key up at the start of every run, so replacing the value
in `/keys` takes effect on the next run. If the key is missing, loading the plugin
prints a warning and each run fails with an error naming `/plugins configure linear`,
rather than running without Linear. Harness's `LINEAR_ACCESS_TOKEN` environment
variable is not read.

With browser sign-in, the key row is hidden. Choosing it signs in right away,
behind a waiting screen that Esc cancels, unless you are already signed in.
Tokens belong to one endpoint, so choosing an Access you are not signed in for
signs in again the same way. `/linear login` signs in again later,
`/linear logout` signs out, and `/linear` shows whether you are signed in. Tokens
go to the keyring the way `/mcp` OAuth tokens do. Loading and prompts never open
the browser: until you sign in, runs have no Linear tools and the session start
says how to sign in.

The settings are also plain JSON, for scripts:

```text
/plugins add linear pydantic_ai_pax.builtin_plugins.linear '{"auth": "oauth", "read_only": false}'
```

## Notion: workspace tools

The built-in `notion` plugin (`pydantic_ai_pax.builtin_plugins.notion`) starts disabled. It adds
harness `Notion`: the tools of Notion's hosted MCP server, acting with the
permissions of the Notion account it connects as. That includes tools that
change pages.

`/plugins enable notion` loads it and opens its settings menu. To change the
settings later, run `/plugins configure notion` or press `c` on it in
`/plugins`; you never need to reinstall it. The menu is the shared field editor
`/set` uses: `/` to search; outside search, Space cycles eligible choices, Enter edits
a row, and `R` resets one. Esc clears a filter first, then closes.
Each change is saved as soon as you make it, and the plugin loads again when the
menu closes, so the next turn uses the new settings. The same menu also opens in
the [web UI](#web-this-session-in-your-browser)'s plugins panel, where picking
the key and the browser sign-in open as dialogs in the page.

| Row | Default | Does |
|---|---|---|
| Key | none | the `/keys` entry to connect with: pick a saved key by name, or type a new one into a masked field; `R` clears the choice |
| Sign-in | browser | browser uses the browser sign-in, and choosing it signs in if needed; key only uses the chosen key and never the browser. Choosing a key switches to key only, and `R` on the key switches back |
| Tools | read and write | read-only keeps only the tools the server marks as read-only |
| Server instructions | forwarded | whether the Notion server's own instructions reach the agent |

Notion's server has one fixed URL, and the workspace is the one the connected
account belongs to, so there is no URL or workspace row. The settings JSON uses
`auth` (`"oauth"`, the default, or `"key"`), `read_only`, and `include_instructions`.
Earlier builds offered an automatic sign-in, saved as `null`; it now means `"oauth"`.
For example:

```text
/plugins add notion pydantic_ai_pax.builtin_plugins.notion '{"auth": "key", "read_only": true}'
```

### Secrets live in `/keys`

Plugin settings are plaintext SQLite, so they never hold the token, and a
declaration that tries to is rejected. The token lives in the named keystore
you manage with `/keys`:

- A new token typed in the menu is saved in `/keys` as `NOTION_API_KEY`. If
  that name already exists, the menu asks before replacing it, because other
  plugins and connections may share it.
- The plugin keeps only the key's name, in Pax's credential store. Each run
  looks the key up again, so replacing it in `/keys` reaches every plugin that
  uses it. Several plugins can share one named key, the way the GitHub and
  Copilot integrations can both use `GITHUB_TOKEN`.
- Deleting the key makes Notion runs fail until you restore it or choose
  another. A key Notion uses cannot be renamed.
- `NOTION_API_KEY` is a label in `/keys`, not an environment variable; the
  plugin does not read `NOTION_ACCESS_TOKEN` either. Notion integration tokens do
  not work with the hosted server; use a Notion OAuth access token.

By default, Notion uses a browser sign-in, made with `/notion login` (or by
choosing browser sign-in in the menu) behind a waiting screen that Esc
cancels. Those OAuth tokens go to the OS keyring, or Pax's private credential
file when there is no keyring, so later launches reuse and refresh them. Loading
and prompts never open the browser: until you sign in, runs have no Notion tools
and the session start says how to sign in. `/notion` shows how Notion connects;
`/notion logout` forgets the browser sign-in and the chosen key name, and the key
itself stays in `/keys`.

The browser sign-in needs a browser on the machine Pax runs on. For headless
runs or remote machines, choose a key and set Sign-in to key only: without a
key, Pax warns at startup and runs fail with a message. The plugin emits no
telemetry of its own; tool calls appear in core's spans.
## Logfire: query your telemetry

The built-in Logfire plugin (id `logfire_mcp`, `pydantic_ai_pax.builtin_plugins.logfire_mcp`) gives the agent
the tools of Logfire's MCP server through harness
[`LogfireMCP`](../../docs/harness/logfire-mcp.md), each named `logfire_` plus the
server's name for it (`logfire_query_run`). It starts disabled. Its id
stays `logfire_mcp`: `logfire` is the `observability` plugin's old id, which older
Pax builds sharing your settings still store it under, so `/plugins enable logfire`
keeps meaning `observability`. Its command is `/logfire`; `/logfire_mcp` still works.
Turning it on (Space in `/plugins`, or `/plugins enable logfire_mcp`) loads it and
opens its settings menu; reopen the menu any time with
`/plugins configure logfire_mcp` or `c` in `/plugins`. The same menu also opens in
the [web UI](#web-this-session-in-your-browser)'s plugins panel, where **API key**
and **Which Logfire** open their pickers and fields as dialogs in the page.

Press `/` to search; Enter ends search and retains the matches. Outside search,
Space cycles the declared choices for **Tools**, **Server instructions**, and
**Browser sign-in**. Enter edits any row, including the action-backed **API key**
and **Which Logfire** rows; `R` resets the highlighted row. Esc clears a filter
first, then closes; in a picker or text field, Esc backs out without changes.
Every change saves immediately, so **Save & close** only leaves the menu, and
the plugin loads again with the new settings.

| Row | Setting | Default | Does |
|---|---|---|---|
| API key | `key` | none | name of the `/keys` entry to connect with (see below) |
| Which Logfire | `url` | Logfire US, or the region you last set up | Logfire US, Logfire EU, or another typed in; see [Which Logfire](#which-logfire). Saved as its MCP URL |
| Tools | `read_only` | read-only | offer only the tools the server marks read-only; "read and write" also allows tools that change Logfire resources |
| Server instructions | `include_instructions` | forwarded | whether the server's instructions, query guidance, and current UTC time reach the agent |
| Browser sign-in | `oauth` | when there is no key | use a browser sign-in, made with `/logfire login`, when no key is chosen, set, or saved; the row shows whether you are signed in |

### Which Logfire

The Logfire plugin and `observability` setup ask which Logfire with the same
picker. Enter on **Logfire US** or **Logfire EU** chooses that hosted region.
Enter on **Another Logfire...** opens a field for a self-hosted or staging
Logfire, where you can type any of these for the same Logfire:

| You type | Example |
|---|---|
| a host | `logfire.example.com` or `logfire-eu.pydantic.info` |
| the URL you open Logfire at | `https://logfire.example.com` |
| its MCP URL | `https://logfire.example.com/mcp` |

Logfire serves its UI, its API, and its MCP server (at `/mcp`) from one host, so
Pax derives the rest: `observability` sends traces to the https origin, and this
plugin connects to the origin plus `/mcp`. The hosted regions serve harness's
`LOGFIRE_US_MCP_URL` and `LOGFIRE_EU_MCP_URL`, which match the Logfire SDK's
regions. The pre-region hosts `logfire.pydantic.dev` and `logfire-api.pydantic.dev`
mean Logfire US. In this plugin's JSON settings, a host or the URL you open Logfire
at becomes its MCP URL, but an MCP URL is kept exactly as given, and so is the one
saved when you pick the same Logfire again: browser sign-ins are stored under it, so
an MCP URL saved by an earlier build keeps its sign-in. Only https is accepted, and
an address with a password, another path, a query, or a fragment is refused as you
type. Enter uses the address; Esc goes back to the list, and Esc there cancels
without changing anything.

Whichever Logfire you last chose in either plugin is remembered, in
`~/.config/pydantic-ai-pax/logfire/destination.json` (or under `$XDG_CONFIG_HOME`),
so the other starts from it: the picker highlights it. Opening this plugin's menu
in the terminal before any of its settings were saved also switches it to that
Logfire, and says so, when it is Logfire US or EU; any other Logfire is only
highlighted, so a key you already use is never sent to a server you did not pick
for it. The web UI's panel only highlights it: the plugin switches when you pick it.

### Keys live in `/keys`

Plugin settings are stored as plaintext in SQLite, so they hold only the key's
name, never its value. Enter on **API key** (**Change…** in the web UI) offers:

- **a saved key**: any entry in [`/keys`](#saved-api-keys). Several plugins and
  connections can name one key, so one Logfire API key saved once serves them all.
- **Enter a different API key**: a masked field. The value is saved in `/keys`
  as `LOGFIRE_API_KEY`, the conventional label; Pax asks before replacing an
  existing `LOGFIRE_API_KEY`, since other plugins may use it. With nothing in
  `/keys` yet, the masked field opens straight away.

`R` on the row (**Reset** in the web UI) clears the choice.

The plugin uses the first credential that is available:

1. The key chosen in the menu.
2. `LOGFIRE_API_KEY` from the environment.
3. A key saved in `/keys` as `LOGFIRE_API_KEY`, so saving one there is enough.
4. Browser sign-in, when it is on (the default). See below.

With browser sign-in off, the plugin looks `LOGFIRE_API_KEY` up in `/keys` on
every run, so saving it there later connects without a reload.

#### Browser sign-in

Browser sign-in uses the OAuth device flow
([RFC 8628](https://datatracker.ietf.org/doc/html/rfc8628)), as Code Puppy's
Logfire plugin does. `/logfire login` opens a waiting screen with a link and
a code, and opens the link:

```text
Sign in to Logfire (new users can sign up there): open https://logfire-us.pydantic.dev/auth/oauth-device?code=ABCD-EFGH
Enter code: ABCD-EFGH
Approve only the code shown here. You can open the link on another device.
```

On that Logfire page you sign in, or create an account if you have none, and
approve the code. Pax waits until the code expires (Logfire's last 600 seconds),
and Esc stops waiting. No local callback server is involved, so this also works
over SSH: open the link on any device. A run never starts a sign-in: until you
sign in, runs have no Logfire tools, and the session start says how to sign in.
`/logfire` (or `/logfire status`) says whether you are signed in.

- **Discovery:** the Logfire server is found from the MCP URL
  ([RFC 9728](https://datatracker.ietf.org/doc/html/rfc9728) resource metadata),
  so self-hosted Logfire works too, including an issuer with a path
  ([RFC 8414](https://datatracker.ietf.org/doc/html/rfc8414)). Pax registers
  itself as a client ([RFC 7591](https://datatracker.ietf.org/doc/html/rfc7591))
  and uses PKCE. It registers again if the server has forgotten the earlier
  registration.
- **Binding:** every request names the MCP URL as the token's resource
  ([RFC 8707](https://datatracker.ietf.org/doc/html/rfc8707)), and the
  discovered metadata must describe that same URL (and the authorization
  server's metadata its own issuer). A token is only issued for the MCP server
  you configured, so another endpoint that names Logfire as its
  authorization server cannot receive one. Logfire rejects unknown resources
  with `invalid_target`.
- **Scopes:** read-only tools ask only for `project:read`. With Tools set to read
  and write, Pax asks for every scope the MCP server lists (on Logfire's hosted
  servers that includes `organization:create_project`). Switching Tools to read
  and write needs `/logfire login` again for those scopes. If Logfire grants fewer scopes, Pax
  says so once and keeps the sign-in, since asking again would get the same
  grant; `/logfire login` asks again when you want to.
- **Tokens:** kept per MCP URL in the OS keyring (or the private
  credential file) under the `logfire-oauth` account, so restarting Pax does
  not mean signing in again. An expired or rejected token is refreshed; if that
  fails, runs ask you to run `/logfire login`. `/logfire logout` forgets every
  Logfire sign-in, including one still waiting for approval, and keeps keys in
  `/keys`.
  If the keyring or file refuses to save a sign-in, Pax says so and keeps it in
  memory for the rest of the session (logout forgets it too); the next session
  asks you to sign in again.

#### Saved keys

A saved key's value is read at the start of each run, like a model connection's.
Replacing it in `/keys` applies from the next turn. `/keys` does not stop you
deleting or renaming a key that plugin settings name; the plugin's runs then fail
with the old name and `/plugins configure logfire_mcp` as the fix, until you pick
a key again.

When the key the plugin depends on is missing from `/keys`, the plugin still
loads, so the menu stays reachable. It prints a warning when the session starts,
and each run fails with that message instead of reaching Logfire.

The label is `LOGFIRE_API_KEY`, the variable `LogfireMCP` reads, and not
`LOGFIRE_TOKEN`. `LOGFIRE_TOKEN` is the write token the
[`observability` plugin](#observability-default-agent-tracing) sends traces with, and it
cannot query the MCP server. The `observability` plugin keeps reading it from the
environment or the Logfire SDK's credential file.

The same settings can be given as JSON, which is validated the same way:

```text
/plugins add logfire_mcp pydantic_ai_pax.builtin_plugins.logfire_mcp '{"url": "https://logfire-eu.pydantic.dev/mcp"}'
```

The key's own scopes still decide which projects and actions are allowed. If you
enabled `logfire_mcp` from the old harness catalog, that saved declaration still
takes this plugin's place; `/plugins remove logfire_mcp` switches to this one.
The plugin emits no telemetry of its own; tool calls appear in core's spans.

## Where plugins live

Plugins are trusted Python code. Drop-in files execute automatically at startup;
this directory is an executable startup configuration, not a sandbox. The default
Coder runs as your OS user and can modify it, just as it can modify your shell
startup files. Use a separate OS identity or sandbox for untrusted agent work.

`pax -x NAME` loads a plugin for one launch even when its declaration says
`enabled: false`. Such a plugin sees itself in `host.plugins` as `on`, listed as
`disabled, loaded for this launch`, and `host.save_settings` keeps its saved
enabled flag as it was, so the next `pax` without `-x` leaves it off. If it
fails to load, `host.plugins` reports it as `failed` with its error, and it is
listed as `disabled, failed for this launch: ERROR`.

Three ways to install one:

1. Drop a `.py` file (or a package folder) into
   `$XDG_CONFIG_HOME/pydantic-ai-pax/plugins/` (default `~/.config/pydantic-ai-pax/plugins/`).
   Its name is the file name without `.py`. Pax creates the folder at startup, so it
   is there to copy into after the first run.
2. Point Pax at anything importable, from inside Pax:

   ```text
   /plugins add notify my_package.notify
   /plugins add coder pydantic_ai_harness.coder:Coder '{"unrestricted_filesystem": true}'
   ```
3. From inside Pax, clone a trusted Git repository:

   ```text
   /plugins add https://github.com/your-org/my-plugin.git
   /plugins add git@github.com:your-org/my-plugin.git
   ```

   Git must be installed and available on `PATH`. On Windows, Pax resolves
   `git.exe` only from absolute `PATH` directories outside the working directory.
   The repository must have an `__init__.py` or `plugin.py`
   at its root that defines one public `Plugin` subclass. If both exist,
   `__init__.py` is used. Relative imports can load other files from the checkout.
   Install the plugin's dependencies in Pax's Python environment first; this
   command does not install packages or run build scripts.

   Pax clones the default branch into `plugins/_git/my_plugin/` under its
   configuration directory. The repository name becomes the plugin ID, with
   hyphens and dots replaced by underscores. Names must start with a letter and
   contain only letters, digits, dots, hyphens, or underscores. Existing plugins
   and checkouts are never replaced. Network URLs must use HTTPS or SSH (including
   `git@host:path`); these may also start with `git+`. SCP-style URLs require
   `user@host:path`; use `ssh://host/path` for an SSH alias without an explicit user.
   Local `file://` URLs work too.
   Plaintext `http://` and `git://` transports are rejected because they cannot
   authenticate the plugin code being downloaded.
   Authentication uses your existing Git credentials without terminal prompts.
   Pax removes failed or cancelled clones. If the operating system prevents
   cleanup, clear the leftover checkout directory before retrying.
   If the plugin itself fails to load,
   its checkout and declaration remain so you can fix it and `/plugins enable my_plugin`.
   To update, run `!git -C <checkout-directory> pull --ff-only`, then
   `/plugins reload my_plugin`. Reloading by itself does not fetch from Git.
   `/plugins remove my_plugin` unloads it and forgets its declaration, but keeps
   the checkout so local changes are not lost. To reinstall, delete the checkout
   directory named in the response, then run `/plugins add GIT_URL` again.

No restart needed when you do it from inside Pax. A plugin you add or enable is
active for the next prompt; one you disable or remove is gone for the next
prompt. From the shell, `pax plugins` only lists declarations: the agent can
run `pax` too, and turning off a plugin such as `hooks` can let it do more, so only
`/plugins` adds, enables, disables, or removes one. Plugins in the folder and the ones you added by name are managed the
same way. Explicit module declarations take precedence over a same-named drop-in
file. Reloading a disabled plugin is rejected; enable it first. Drop-in entry
modules are compiled from current source. Installed modules use `importlib.reload`,
which can retain globals removed from source; initialize plugin state explicitly.

`/reload` refreshes Pax code, not Harness or core. After changing those packages,
restart with the same launch options and `--resume` to continue the saved session.
Keep the worktree if asked to remove it. Exit removes a clean `--worktree` checkout with no
unpushed commits without asking; run `git worktree lock .` in it first to keep it.

Plugins are trusted code running as you. Only install what you trust.

## Worktree startup

```bash
pax --worktree my-task
```

`--worktree` (or `-w`) creates or reopens `<repository-root>/.worktrees/NAME` and changes to
that directory before reading project settings or activating plugins. Relative paths in your plugin, the coding tools,
and `repo_context` therefore refer to that checkout. User plugins and settings
still load from the same database directory, even with a relative `--database`
path. Only committed project files reach the new checkout. After interactive
shutdown and plugin cleanup, Pax removes the `--worktree` checkout if it is clean and has
no unpushed commits, and otherwise offers to remove a changed linked worktree, defaulting
to keep. The offer includes existing linked worktrees you launch Pax inside. The inline picker also offers
**No, don't ask again for this worktree**, saved for this checkout only, which
also stops the automatic removal. By default, removal uses Git
without `--force` and keeps the branch; dirty or locked checkouts stay on disk.
Headless runs, piped input, and startup errors do not prompt. `/new`, `/resume`,
and `/reload` keep the checkout in use, except under `pax --web`, where opening a session saved
elsewhere, or `/workspace`, moves the session to its own directory. Resuming a Claude Code or Codex
session also moves the session, to the directory that session ran in. Plugins do not own worktree cleanup.
See [Git worktrees](docs/reference.md#git-worktrees) for naming and cleanup, including configuration for a user-defined removal command.

## The built-in plugins

The coding tools are a plugin too, and so are asking you multiple-choice
questions mid-run, reading the repository's instruction file, and keeping the
conversation inside the context window. These plugins are marked
`(built-in)`, and the ones below not marked off are enabled unless you say otherwise. Built-ins load first, in
the order listed below, so `coder`'s guidance leads the system prompt; saved,
drop-in, and project plugins follow in name order. Registration order is also the
order plugin instructions, renderers, and status segments are consulted in.
`/plugins` and `/plugins list` stay alphabetical for scanning. Pax's plugin
implementations live in `pydantic_ai_pax.builtin_plugins`. Saved plugin
settings using the former import paths are redirected to the new modules.

| Id | Backed by | Settings | Does |
|---|---|---|---|
| `coder` | `pydantic_ai_pax.builtin_plugins.coder` | `{"unrestricted_filesystem": true, "repo_context": false, "sub_agents": true, "agent_folders": ["agents"]}` | the file and shell tools, task delegation and disk agents, Agent Skills with a `/command` each, and repo-scoped `search_conversation_history` recall over saved sessions |
| `ask_user` | `pydantic_ai_pax.builtin_plugins.ask_user_menu` | `{}` | the `ask_user_question` tool: multiple-choice questions answered from the terminal |
| `cdp_browser` (off until enabled) | `pydantic_ai_pax.builtin_plugins.cdp_browser` | `{}` | deferred harness `CDPBrowser` (`browser_cdp` tool): drives a local Chrome or Chromium tab with raw DevTools Protocol commands; starts no browser until loaded and used, then keeps one for the session (delegated tasks share its tab, one command at a time), and reports a clear error on load if Chrome is missing; enable with `/plugins enable cdp_browser` or configure with `/plugins configure cdp_browser` |
| `browser` (off until enabled) | `pydantic_ai_pax.builtin_plugins.browser` | `{}` | deferred harness `PlaywrightBrowser`: high-level Playwright tools (`navigate`, `snapshot`, `click`, `type_text`, `screenshot`) driving a Playwright-managed Chromium, refusing private and loopback addresses by default and holding calls outside `full` or in plan mode; needs the `playwright` extra; see [below](#browser-a-headless-chromium-the-model-drives) |
| `repo_context` | `pydantic_ai_pax.builtin_plugins.repo_context` | `{}` | reads the instruction files (`AGENTS.md`, else `CLAUDE.md`) of the launch directory and its ancestors into the instructions, and a subdirectory's as the agent works there |
| `persistence` | `pydantic_ai_pax.runtime.sessions` | `{}` | Harness step checkpoints for interrupted session recovery |
| `compaction` | `pydantic_ai_pax.builtin_plugins.compaction` | `{}` | automatic summarisation with a truncation fallback, `/compact`, `/auto-compact`, and the context warning |
| `label_cross_model_history` | `pydantic_ai_pax.builtin_plugins.label_cross_model_history` | `{}` | harness [`LabelCrossModelHistory`](../../docs/harness/label-cross-model-history.md): once the conversation has answers from another model, as after `/model` or importing a Claude Code or Codex session, tells the model they are not its own; the same model on another account counts as the same |
| `refinement` | `pydantic_ai_pax.builtin_plugins.refinement` | `{}` | `/refine` (review and revise the last answer) and `/reflect` (propose `AGENTS.md`, skill, hook, or plugin edits from session and repo-history friction) |
| `system_one` | `pydantic_ai_pax.builtin_plugins.system_one` | `{}` | while the `run.decision_model` setting names a decision model, the `system_one` tool and `smart_search` judged by it; nothing while unset; `compaction` reads the same setting on its own; see [A decision model](docs/reference.md#a-decision-model) |
| `detect_loops` | `pydantic_ai_pax.builtin_plugins.detect_loops` | `{}` | nudges the model to change its approach when it repeats the same tool calls or responses; see [Loop detection](docs/reference.md#loop-detection) |
| `plugin_loading` | `pydantic_ai_pax.builtin_plugins.plugin_loading` | `{}` | `load_plugin(name)`: loads a drop-in plugin the model wrote, through the `/plugins reload` path, with its tools callable from the next step and its instructions from the next prompt (appended, for a capability with only tools and instructions); asks first unless `/permissions full` with plan mode off, and a headless run denies a call that needs approval; see [Loading a plugin the model wrote](docs/reference.md#loading-a-plugin-the-model-wrote) |
| `diffs` | `pydantic_ai_pax.builtin_plugins.diffs` | `{}` | `/diffs`: browse Git diffs with review checkpoints and line-anchored notes added to the prompt draft; see [Reviewing diffs](docs/reference.md#reviewing-diffs-diffs) |
| `planning` (off until enabled) | `pydantic_ai_pax.builtin_plugins.planning` | `{}` | harness `Planning`: a todo plan the model keeps per saved conversation, in `plan.db` beside `sessions.db`, drawn under each plan tool call that changes it; see [Planning](docs/reference.md#planning-a-todo-plan-per-conversation) |
| `hooks` | `pydantic_ai_pax.builtin_plugins.hooks` | `{}` | runs your commands before and after tool calls and turns; see [lifecycle hooks](#lifecycle-hooks-commands-from-settings) |
| `sandbox` | `pydantic_ai_pax.builtin_plugins.sandbox` | `{}` | `/sandbox`: runs a new conversation in a sandbox, a VM on this machine (`local smol` or `local boxlite`) or a cloud one, signed in to GitHub as your `gh` login; `/computer-use` lets the model use its desktop; `/sandbox bubblewrap on\|off` saves `bubblewrap`, wrapping this folder's commands on Linux; see [Sandboxes](docs/reference.md#sandboxes-sandbox), [Bubblewrap](docs/reference.md#bubblewrap-sandbox-bubblewrap) and [Computer use](docs/reference.md#computer-use-computer-use) |
| `slack` (off until enabled) | `pydantic_ai_pax.builtin_plugins.slack` | `{}` | Slack's hosted tools as you, read-only by default; see [below](#slack-your-slack-workspace-as-you) |
| `web_search` (off until enabled) | `pydantic_ai_pax.builtin_plugins.web_search` | `{}` | web search and page reading through [Keenable](https://keenable.ai), with no key; your queries go to Keenable; see [below](#web_search-keyless-web-search-through-keenable) |

[`day_ai`](#day_ai-day-ai-crm-tools) and [`grain`](#grain-meetings-with-a-saved-sign-in)
are built in too, but start disabled because they need your Day AI or Grain
account.

The hosted integrations (`github`, `slack`, `linear`, `notion`, `pylon`,
`google_workspace`, `day_ai`, `ordinal`, `logfire_mcp`, `posthog`, and `grain`)
are deferred capabilities: once enabled, each adds one line to the model's
deferred-capability catalog instead of its tools and instructions. The model
loads one with `load_capability` when a task needs it, and its tools and the
server's instructions arrive then. Each still connects at the start of every
run, so a missing key or sign-in is reported as before.
[`web_search`](#web_search-keyless-web-search-through-keenable) and
[`browser`](#browser-a-headless-chromium-the-model-drives) are deferred the same
way.

### Other harness capabilities

`/plugins` lists only the built-ins above, plus plugins you or the repository
declared. It does not list every public harness capability for Space-enable:
hosted-MCP integrations such as GitHub, sandboxes, and guardrails need
credentials, extras, or settings that a checkbox cannot supply, so they belong in
Pax plugins written for them, such as the disabled built-ins
[`day_ai`](#day_ai-day-ai-crm-tools),
[`google_workspace`](#google_workspace-gmail-calendar-and-drive-tools),
[`grain`](#grain-meetings-with-a-saved-sign-in),
[`linear`](#linear-issues-and-projects),
[`logfire_mcp`](#logfire-query-your-telemetry),
[`notion`](#notion-workspace-tools),
[`ordinal`](#ordinal-social-posts-in-ordinal),
[`posthog`](#posthog-posthog-analytics-signed-in-for-pax),
[`pylon`](#pylon-support-issues-and-accounts-in-pylon), and
[`slack`](#slack-your-slack-workspace-as-you).

To run any other capability, declare it on purpose under an id of your choice,
with JSON constructor settings if it takes them:

```text
/plugins add sliding_window_compaction pydantic_ai_harness.compaction:SlidingWindowCompaction '{"max_messages": 40}'
```

For callbacks, stores, or other Python objects, write a plugin module that builds
the capability in `get_capabilities`. Pax does not install the capability's
optional dependencies. Avoid enabling overlapping tool providers together, such
as `filesystem` or `shell` alongside `coder`.

Earlier releases listed every harness capability here, disabled. If you enabled
one of those, it was saved as your own declaration, so it keeps loading and now
shows as a saved plugin; `/plugins remove NAME` forgets it. The exception is a
saved copy of an entry that now has its own built-in under the same id, such as
`google_workspace`, `ordinal`, or `slack`: it becomes that built-in, keeping whether it was enabled.

`/plugins disable coder` gives you a chat-only Pax (a writing or research setup
with `ExaSearch` instead, say); `/plugins enable coder` brings the tools back;
`/plugins remove coder` cannot forget a built-in, so it resets it to its
defaults. `/plugins disable repo_context` stops the instruction files from being
read. To run a built-in with different options, add your own declaration under
the same name and it takes the built-in's place:

```text
/plugins add coder pydantic_ai_pax.builtin_plugins.coder '{"unrestricted_filesystem": false, "repo_context": false}'
/plugins add repo_context pydantic_ai_pax.builtin_plugins.repo_context '{"walk_up": false}'
```

Keep `"repo_context": false` on a replacement `coder`: `Coder` bundles its own
`RepoContext`, and with the `repo_context` plugin also on, the instruction file
would reach the model twice. The stock `coder` enables `delegate_task`: a task
can run in a fresh conversation with the same active plugin tools, instructions,
and guardrails. Pax rebuilds its stock agent before the next prompt when the
active capability snapshot changes, binding those capabilities to the new agent.
Conversation history stays in the session; an existing run keeps its own snapshot.
The exported `DEFAULT_PLUGINS` keeps delegation off for custom-agent launchers;
the CLI uses `STOCK_PLUGINS`, which opts its own rebuildable agent in.

Saved `Coder` declarations that omit `sub_agents` still default to `false` for
compatibility. Set `"sub_agents": true` in `/plugins configure coder` to opt in;
explicit `false` remains an opt-out. **Unrestricted filesystem** in
`/plugins configure coder` decides whether the file tools reach any path on this
machine (`true`, the stock default) or only the launch directory (`false`). It
saves `unrestricted_filesystem` in the `coder` declaration. Supplied agents are not rebuilt: their plugins
are still run-level capabilities, so self-delegation requires binding `Coder` and
the capabilities it should carry when constructing that agent.

`task_control` gives delegation task control: `delegate_task` gains `background`
and `resume`, the model gets `list_tasks`, `check_task`, `message_task`, `answer_task`,
and `cancel_task`, and a delegated task gets `ask_parent`. It has no effect unless
`sub_agents` is on. It defaults to `true`, also for saved `coder` declarations
that omit it, so an upgrade gives a saved `coder` with `sub_agents: true` the
task tools. Unlike `sub_agents` and `agent_folders`, it turns on no new
delegation and loads no files: it only controls the tasks that delegation you
already turned on starts. Set `"task_control": false` in `/plugins configure
coder` to keep a plain `delegate_task`. `open_stock_agent` turns it off; pass
`plugin_settings={'coder': {'task_control': True}}` to opt in. The setting is
tagged `coder-task-control`, so a Pax build without it ignores a saved value
instead of failing to load `coder`.

`delegate_models` is an optional mapping from tool-facing keys to objects with `model`, optional
`description`, and optional `settings` (the fields of `ModelSettingsForm`, except `base_url` and `api_key`, which are
set in `/model settings`). For example,
`{"custom": {"model": "chain:my-chain"}}` offers a user-defined `custom` menu option.
Models, accounts, saved chains, and saved settings
resolve through the session's model services. With `sub_agents` enabled and an empty mapping, Pax
automatically offers every saved `/model` entry by its `/model` name (read in name order when the plugin
loads) whenever another model besides the active one is saved; an empty mapping preserves inheritance and
the existing delegate schema when no other model is saved, and a non-empty mapping replaces the automatic
list. The menu does not add specialists or enable directory selection.
With `sub_agents` enabled, `review_agent=true` separately adds the isolated, one-shot `Review`
specialist. Only that specialist accepts `working_directory`, with a plain local parent workspace (optionally
wrapped in `ReadOnlyWorkspace`). Sandbox and custom policy wrappers are rejected. Its read-only
file tools and repository context use the selected directory. It inherits no plugin tools or
parent history. Review is off by default and does not select a model. The settings are independently
tagged `coder-delegate-models` and `coder-review-agent`, so older builds ignore them without
deleting them. The [reference](docs/reference.md#delegate-models-and-review-directory) covers directory
selection and saved model chains.

`require_verification=true` adds harness `RequireVerification` beside `Coder`, so a turn that
edited code and answers without a passing check since its last edit is sent back, at most twice,
to run its tests, lint, type checks, or build. While it is on, a separate harness
`RequireVerification` plugin stays off (`included in coder`). It is off by default, and with it off
the requests are unchanged. The setting is tagged `coder-require-verification`, so older builds
ignore it without deleting it. The [reference](docs/reference.md#verifying-edits) covers what
counts as an edit and a check, and the instruction the model gets.

`session_recall=true` (the default) adds repo-scoped harness `ConversationSearch`
(`search_conversation_history`) beside `Coder` in interactive sessions with persistence configured,
covering this conversation (including messages dropped by compaction) and earlier unarchived saved
sessions in the same repository and its verified worktrees (or the exact directory outside Git).
While it is on only by default, earlier sessions are restricted to those held with the current model
(excluding imported sessions with no recorded model), matching background naming's privacy default;
saving `session_recall=true` in `/plugins configure coder` opts in to searching across all models in
the repository, and `session_recall=false` omits the tool and its instructions. The setting is
tagged `coder-session-recall`, so older builds ignore a saved setting without deleting it.
`open_stock_agent` has no session catalog or step store and leaves the tool out.

`cache_notices=true` (the default) adds harness `WarnOnCacheBusts(warn=False)` beside `Coder` and
shares it with sub-agents, so `coder` shows a muted footer fragment (`cache miss 0/166k`,
`cache drop 41k/166k`, or `sub-agent cache ...`) in the `plugins` group and a muted transcript
note (via `render` and `render_task`) whenever a request misses an established prompt cache. While
it is on, a separate harness `WarnOnCacheBusts` plugin stays off (`included in coder`). Set
`cache_notices=false` to turn both off, or hide `plugins` in `display.footer_fields` to keep only
the transcript note. The setting is tagged `coder-cache-notices`, so older builds ignore it without
deleting it. See [Prompt cache notices](docs/reference.md#prompt-cache-notices).

`report_stale_files=true` adds harness `ReportStaleFiles` beside `Coder`, so the model is told
before a request when a file it read or wrote since changed or was deleted, such as by your own
edits. It is off by default, and with it off the requests are unchanged. The setting is tagged
`coder-report-stale-files`, so older builds ignore it without deleting it. The
[reference](docs/reference.md#files-you-edit-alongside-the-agent) covers what is recorded and the
notice the model gets.

`agent_folders` is stored as a JSON list of folder names or paths for disk-defined
agents (Claude `*.md` or Codex `*.toml`). A name searches `.agents/<name>`,
`.claude/<name>`, and `.codex/<name>` in the project, then your home directory;
project definitions win. A path loads exactly that folder: a relative one in
each project Pax runs in, an absolute or `~/` one everywhere. Missing folders
are skipped; `[]` disables disk agents. The stock CLI uses `["agents"]`. Saved
`coder` declarations that omit `agent_folders` keep disk agents off, so an
upgrade never loads new definitions without your say. Old
`pydantic_ai_harness.coder:Coder` declarations load through this module and are
not rewritten. `/plugins configure coder` edits this list; see
[Agent folders](docs/reference.md#agent-folders). The same settings menu also opens in
the [web UI](#web-this-session-in-your-browser)'s plugins panel, where the Agent
folders row's **Change…** button asks the folder list, its edits, and the
directory browser as dialogs in the page.

`skill_folders` is a JSON list of [Agent Skills](docs/reference.md#agent-skills) folders,
in precedence order. It defaults to `["~/.agents/skills", "~/.claude/skills",
".agents/skills", ".claude/skills"]`, including for saved `coder`
declarations that omit it; `~/` means your home directory, a relative path is in
the project, and `[]` turns skills off. Relative folders are searched in the
launch directory and then in each directory above it, up to the git root,
nearest directory first: every relative folder in one directory comes before any
in the next, so `src/.claude/skills` wins over the repository's `.agents/skills`
(`CoderSettings.skill_libraries(parents=...)`). Consecutive relative folders are
searched together, so they keep their place relative to `~/` and absolute
folders. Outside a git repository only the launch directory is used. `coder`
binds harness `Skills` with `missing_directories='skip'` and
`duplicate_names='keep_first'`, so a missing folder is skipped, a folder that is
a file, a single skill package, or unreadable is skipped with a notice, and the
earlier of two skills with one name wins. It reads the folders once when it
loads, in `prepare`, for the `/skill-name` commands and the startup notices, and
harness reads them again at the start of every turn for the model's catalog. A
`/skill-name` command reads them again when it runs, so it sends the current
`SKILL.md`, and fails with a message when the skill is gone.
Only skills with `user_invocable` (no `user-invocable: false`) get a command;
harness leaves skills with `disable-model-invocation: true` out of the model's
catalog. Frontmatter fields harness ignores, such as `allowed-tools`, belong to
other clients sharing the folders, so `coder` does not report them, and Pax
hides harness's run-start warning about them. A skill directory or `SKILL.md`
that cannot be read is skipped with a notice, and the other skills still load.
Any other error reading the folders when `coder` loads prints
`Skills are off: ...` and leaves skills out. The
setting is tagged `coder-skill-folders`, so a Pax build without it
ignores a saved value instead of failing to load `coder`.

`disabled_skills` is a JSON list of skill names that are off, `[]` by default.
Names are saved NFKC-normalized, the form harness compares skill names in.
A skill that is off is left out of the model's catalog and gets no `/command`.
`coder` passes the list as harness `Skills(exclude=...)` with
`unknown_names='skip'`: the list applies in every project, so a name no folder
here has is skipped rather than failing the run. The commands and the settings
menu read every skill, including the ones that are off. The **Skills** row in `/plugins configure coder` lists the skills `coder` found when
it loaded, plus any name that is off but not found, and each pick turns one on
or off. The setting is tagged `coder-disabled-skills`, so a build without it
offers every skill instead of failing to load `coder`.

Managed tasks are a stock-shell service over harness `DelegationTasks`, not new
host hooks. The shell keeps plugin resources alive until children settle; `/plugins`
changes are refused while managed children run. Exit/reload drains them before
`session_end`. Child questions use `host.full_screen()` and name the child in the picker's title.
Typed delegation lifecycle events supply compact transcript rows; raw child events
update the task inspector rather than entering the parent's transcript. A start row appears
when the child first reports its model name; `/set display.task_models false` shows start
rows immediately without model names. A child that ends or asks a question before reporting
a model gets its start row without one, just before that row. Core hooks
and guardrails bound to the stock agent still run on general-purpose children.
Explore/Plan are separate read-only agents and do not inherit plugin tools.

See [managed tasks](docs/reference.md#managed-tasks-in-the-interactive-stock-cli) for `/tasks`,
Ctrl+B, independent histories, explicit resume, completion-report provenance, and
workspace restrictions. Supplied agents and headless calls are unchanged. Do not
hold a parent's `RunContext` or call its event emitter after that run has ended;
background reports go through the task owner's currently attached parent queue.
When a direct background child finishes while the interactive stock CLI is idle,
the shell starts an automated continuation with no user message. Its `turn_start`
and `turn_end` hooks receive empty text. The editor preserves drafts and gives
queued user input priority. Reports arriving during a run stay on its native queue.

Saved settings that need features absent from this build use defaults; see
[Settings that need a feature](#settings-that-need-a-feature-pluginrequires).

`repo_context` wraps harness `RepoContext` with the launch directory as the
workspace and its default filenames: one instruction file per directory,
`AGENTS.md` first and `CLAUDE.md` as the fallback. In a trusted folder, where it loads the
working directory's file, it also tells the model the files are already in its context (and, with
`nested_traversal` on and `nested_inject` set to `contents`, that a subdirectory's are added when it
works there), as `Coder` does for the `RepoContext` it bundles. Its settings:

| Key | Default | Does |
|---|---|---|
| `walk_up` | `true` | also load instruction files from the directories above the workspace: up to the nearest `repo_context.walk_up_roots` entry containing it, inclusive (home by default), or up to the repository root (the nearest `.git`) when no entry contains it |
| `inventory_tool` | `false` | give the agent `inventory_agent_context`, which maps the repo's `.claude`, `.agents`, `.codex`, and `.grok` assets |
| `nested_traversal` | `true` | when the agent reads, lists, writes or edits in a directory, tell it about the instruction files of that directory and of every directory between it and the workspace |
| `nested_inject` | `"contents"` | what nested traversal adds: `"contents"` (the file itself) or `"pointer"` (one line naming the file) |
| `global_files` | `true` | also load user-global instruction files from `repo_context.global_file_paths` before repository instructions (`open_stock_agent` defaults this off; pass `plugin_settings={'repo_context': {'global_files': True}}` to opt in) |

After a turn that sent the model a changed instruction file, `repo_context` adds
`AGENTS.md updated` to the status row's `plugins` group until the next prompt; see
[Status line](docs/reference.md#status-line).

Under home, the walk-up reads every directory up to and including `~`, not just
the repository. Add a root to `repo_context.walk_up_roots` to stop it elsewhere;
avoid a root that other users can write to, such as `/tmp`, whose `AGENTS.md`
would then load too.

Three global user-only `/set` keys control autoload boundaries and user-global files, not plugin JSON fields:

| `/set` key | Default | Does |
|---|---|---|
| `repo_context.walk_up_roots` | `["~"]` | JSON string list of inclusive stops, resolved through symlinks, used only when `walk_up` is `true`; the nearest one containing the workspace applies, and with none, the walk stops at the repository root |
| `repo_context.autoload_symlink_roots` | `[]` | JSON string list of authorized external instruction-symlink target directories |
| `repo_context.global_file_paths` | `["~/.claude/CLAUDE.md", "~/.agents/AGENTS.md", "~/.codex/AGENTS.md"]` | JSON string list of user-global instruction files or directories loaded before repository instructions when `global_files` is `true`; use `[]` to turn them off |

These keys are rejected in `.pax/settings.json` and plugin JSON. Changes apply
next run. See [Repository instructions](docs/reference.md#repository-instructions)
for commands, path rules, and trust guidance, and
[Repo Context](../../docs/harness/repo-context.md#shared-instruction-symlinks)
for symlink loading and backend requirements.

A repository can declare plugins too, in `.pax/settings.json`; they show as
`(project)` and rank just above the built-ins. They start off, because a
repository must not run code as you just because you opened it: Pax names the
ones waiting at startup, and `/plugins enable NAME` approves one. See
[Project settings](docs/reference.md#project-settings).

Some plugins already include others. `coder` includes task delegation, so while
`coder` is on, a harness `SubAgents` row (such as `subagents`) stays off unless
`coder` has `sub_agents` turned off: `/plugins` shows it greyed out with
`in coder`, `/plugins list` says `included in coder`, and enabling it says to
disable `coder` first. Turning `coder` off loads any of them you had enabled.
`coder` only clears old tool results, so `compaction` runs beside it. Were `coder`
to bind its own history compaction, `compaction` would be greyed out the same way,
so two compaction chains never run together.

The same applies when you bring your own agent (via `pax --agent ... -x` or a
launcher calling `chat(agent, load_plugins=True)`): if the agent's own
capabilities bind a harness history compaction strategy (`FallbackCompaction`,
`SummarizingCompaction`, `SlidingWindowCompaction`, `TieredCompaction`,
`RelevanceCompaction`, or `ResetCompaction`, directly or inside a wrapper or
combined capability), Pax skips the `compaction` plugin at startup with a notice
(printed once per process to the terminal, or to stderr with `-p`). `/plugins`
shows `compaction` greyed out with `in the agent`, `/plugins list` says
`included in the agent`, and `/plugins enable compaction` is refused.
`ClearToolResults`, `ProcessHistory`, and `NativeCompaction` do not count, so
`compaction` still loads alongside them.

`compaction` directly registers harness `FallbackCompaction` with
`max_fraction=threshold`, or `max_tokens=threshold_tokens` when that is set; harness owns the
automatic trigger. `/compact` runs the same chain unconditionally, with the protected-token
target capped at half the
conversation, and keeps the history unless the result is smaller, counted as the provider reported
the tokens. Its optional
focus is free text, not shell arguments:
`/compact don't lose the "auth" decisions` preserves the apostrophe and quotes in
the summariser's prompt. Only `ModelAPIError`, `FallbackExceptionGroup`, and
`UsageLimitExceeded` cause summarisation to fall back to truncation; other exceptions
propagate. With the experimental `background_compaction` on, the chain also gets harness's
`background_start`: it writes the summary in the background ahead of the threshold and swaps it in
when compaction is due; `/compact` without a focus uses a held summary, with a focus drops it, and
unloading the plugin cancels one still running. With `search_history` on and saved sessions, it also binds harness
`ConversationSearch(SnapshotHistorySource(<session step store>), scope='conversation')`, so the model
can search what compaction dropped from the current conversation only; while `coder`'s `session_recall`
(on by default), another plugin, or a supplied agent already binds `ConversationSearch`, `compaction`
yields to it via `plugins/compatibility.py` (`YIELDS`), so this setting only takes effect when none of
those provides it. `/plugins disable compaction` turns automatic compaction, `/compact`, and its context
warning off. Its settings menu edits both triggers as one **Compact at** row (`70%` or `150k`), whose
choices are shares of the window labelled with their tokens; bare `/auto-compact` opens that menu in the
terminal through `host.plugins.edit_settings`, and `/auto-compact 150k` saves `threshold_tokens` and
`/auto-compact 70%` saves `threshold` and clears `threshold_tokens`, through `host.plugins.save_settings`,
so the plugin reloads for the next turn. `/plugins configure compaction` edits its settings (`threshold`
and `threshold_tokens` as **Compact at**, `strategy`, `protected_tokens`, `context_window`,
`summarization_model`, `search_history`, and the experimental `background_compaction` and
`background_start`; see the [reference](docs/reference.md#compacting-the-conversation)) and reloads it
for the next turn. A declaration under the same name changes them too:

```text
/plugins add compaction pydantic_ai_pax.builtin_plugins.compaction '{"threshold": 0.7, "context_window": 200000}'
```

### `ask_user`: questions answered from the terminal

The second built-in, `ask_user` (`pydantic_ai_pax.builtin_plugins.ask_user_menu`), gives
the model the harness's `AskUser` capability: one tool, `ask_user_question`, for
asking you one to ten multiple-choice questions when the task is ambiguous. Each
question appears inline above a compact numbered picker, keeping the conversation
visible. The question is pinned with its choices, so output streamed meanwhile (a
delegated task's, say) lands above it instead of between it and the picker. Up/Down or Tab/Shift+Tab moves the highlight; Enter or an option's number selects it.
For multi-select questions, Enter or a number toggles that choice; select `Done`
to submit at least one choice. The title says `question 2 of 3` when there are
several. Esc or Ctrl+C declines the whole request and lets the model continue.
The plugin's `render` replaces the tool's argument dump with a header that lists
the question headers. The picker uses `host.full_screen()` only to flush streaming output and suspend
the editor's input reader. It keeps the live panel on screen. The draft
is restored on exit, and the question and your picks are printed to the transcript afterwards.

With `input.questions=composer`, each question instead waits above the composer without
taking focus or changing the draft, cursor, undo history, or attachments. The configured question key
(F2 by default) focuses its
numbered picker and returns to the composer; the configured send key (Enter by default)
or an option's number selects. Ctrl+C while focused declines the whole request, and Esc
backs out of custom entry or returns from choices to the composer. The composer's own key
reader serves the question; no second reader or `host.full_screen()` handoff starts.

In the composer, sending text while a question waits offers **Answer this question** or
**Queue follow-up**. The optional remembered choice is `input.question_submit`,
editable/resettable through `/input`. Only the interaction preference is saved,
not answer text or authorization. A successful text answer moves the draft;
cancellation leaves it intact. Image-bearing drafts must be queued instead.
Each later question in a batch needs review or an explicit routing choice so
held Enter or pasted typeahead cannot silently answer it. Ctrl+J inserts a newline
in custom answers, except on Windows, where it steers; it never confirms a choice.

`/input` also sets Mac/PC/neutral labels and composer bindings, without detecting
the remote keyboard. Mac hints say Return, Option, and Cmd for the effective
bindings, independently of the server OS. `/input test` explicitly captures decoded keys without
sending, steering, interrupting, or recording draft/paste contents. Ctrl+G closes
it. See [Keyboard setup](docs/reference.md#keyboard-setup).
Drag over the question, its header, or an option, or double- or triple-click one, to
select text; releasing copies it to the clipboard without choosing an answer. Transcript
text remains selectable too.
`/plugins disable ask_user` takes the tool away, and a session without a terminal, such as
`pax --web` or piped output, never gets it. While the [`web` plugin](#web-this-session-in-your-browser)
is loaded, it asks the questions instead, in the browser and this picker at once.

The same picker asks about the calls [`/permissions`](docs/reference.md#permissions) holds: the plugin also binds
`runtime/permissions.py`'s `approval_handler`, an `ApprovalHandler` (a core `HandleDeferredToolCalls`) whose handler
is harness `approval_ask`, which puts each held call to the answerer as a question with `Approve`, `Approve for this
session`, and `Deny`; a typed answer denies the call with it as the reason. The held command is printed in full above the
picker first, since the picker cuts its question to the rows it has (`TerminalAnswerer.ask_approval`); a
replacement approver should show it in full too. A replacement for this plugin that should answer approvals binds
`approval_handler` with its own approver; without one, held calls are denied. With `input.questions=composer`,
approvals wait in the live composer without taking focus and require explicit focus (F2 by default) before a choice
authorizes a call. Generic
send, steering, queue actions, custom text, and remembered question routing never
approve tools. On that path, each held command is printed once its own approval's choices are the
ones shown, and again after the terminal redraws the session to show it, so concurrent
approvals never leave one command printed above another's choices, and a question or approval of a session
the terminal does not show waits until the terminal shows that session: nothing reads keys or prints a
picker for it meanwhile, and the browser can still answer it while the `web` plugin is loaded.

The inline `ask_user_question` picker also offers `Other (type answer)`.
Choose it to type your own answer instead of the suggested options, including for
multi-select questions. With `Other` highlighted, start typing; you do not need
to press Enter first, and number keys type digits there instead of picking
choices. Enter submits nonblank text. Esc returns to the choices
and keeps your draft; Ctrl+C declines the whole request. Backspace and arrow keys
edit the text. Multiline paste is inserted as text and waits for Enter; it does
not submit an answer or select choices. The conversation stays visible while you type. Custom answers
appear in the transcript and reach the model as a one-item list under the question's header.

The capability does not know it is in a terminal. It hands an `AskUserRequest`
to an `Answerer` (one async callable returning an `AskUserResponse`) and waits.
To answer questions somewhere else, a web page or a chat bridge, say, replace
the built-in with your own plugin under the same name that constructs `AskUser`
with a different answerer:

```python
from collections.abc import Sequence

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.ask_user import AskUser, AskUserAnswer, AskUserRequest, AskUserResponse

from pydantic_ai_pax.plugins import Plugin


async def ask_over_http(request: AskUserRequest) -> AskUserResponse:
    # POST request.questions to your front end, keyed by request.id, and wait
    # for the reply; return AskUserResponse(cancelled=True) if the user dismisses it.
    picks = [AskUserAnswer(header=q.header, selected=(q.options[0].label,)) for q in request.questions]
    return AskUserResponse(answers=tuple(picks))


class AskOverHTTP(Plugin):
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (AskUser(answerer=ask_over_http),)
```

```text
/plugins add ask_user my_ask_user
```

The request and its response are also emitted as `AskUserRequestedEvent` and
`AskUserAnsweredEvent`, so a plugin that only wants to watch (log the question,
show a "waiting for you" state) returns a `Hooks` capability with
`hooks.on.event(EventClass)`, or overrides `render`, without being the answerer.

### `web`: this session in your browser

The built-in `web` plugin (`pydantic_ai_pax.builtin_plugins.web`) starts disabled. Enable it with
`/plugins enable web`, then run `/web`: it starts a local server and opens the browser on a web
UI for your sessions. `pax --web` starts Pax with only the browser to drive it, loading
`web` for that launch without saving anything. `/web stop` ends the server and `/web status`
shows its address and how many browsers are connected. `web` is
[process-scoped](#one-instance-for-the-whole-process-scope--process): one server for the whole
Pax, however many sessions are live.

Everything the browser does in a session goes through that session's prompt, as typing there
would (its `send_input`, reached through `host.live`): prompts and `/commands` run in that
session, in order with what the terminal enters, and both show them. A capability the plugin
binds gives the browser each live session's runs as turns, with their stream events (text,
thinking, tool calls and results, shell output, diffs), but not a background `/fork`'s, though
it fires the turn moments too: the page shows a fork's answer, or why it failed, once it ends,
from `on_fork_end`. Command results come from `on_command_end`, with `/usage` as a card of its
figures and `/forks` as a card of its table (`LiveSession.forks`), and history from each
session's `conversation`.
The sidebar lists `host.sessions`, the store `/resume` uses. `GET /api/sessions` answers them
grouped as `/resume` groups them: by repository, then by checkout, with a session from a removed
worktree under its repository by the checkout saved with it (`ConversationSummary.checkout`). The
page lists them by project, or all together, in the order they were created
(`ConversationSummary.created_at`). Archived ones are left out except in its Archived view
(`GET /api/sessions?include_archived=true`; `POST /api/sessions/ID/archive` and `/unarchive`, and
`POST /api/sessions/archive` for a branch's or project's sessions at once). A session imported from
Claude Code or Codex carries that agent's name (`source`), shown beside its title.

Under `pax --web`, clicking a session opens it live (`POST /api/sessions/ID/open`, which calls
`host.live.open`), even while other sessions run turns: it is resumed in a session of its own, in
the directory it was saved in, with that directory's `.pax/settings.json` and its own instance of
each session plugin, so the coding tools, `repo_context`, skills, and MCP project files refer to
it. **New session** does the same in the folder the user picks (`POST /api/sessions/new`, which
calls `host.live.new`), offering the sidebar's checkouts and every other worktree Git lists for
their repositories (`GET /api/sessions?include_worktrees=true`), and the directories a typed path
completes to (`GET /api/directories?path=…`, the first 12, each repository with its worktrees). Its
**New worktree…** (on a row, or below the list for the row the arrow keys select) first checks out a new
branch of that folder's repository
(`POST /api/worktrees`, which places it as `pax --worktree` does and answers its folder). The page
watches the session it
shows (`LiveSession.watch`), so that one is never closed for being idle; any other live session
closes after an idle hour, and clicking it again resumes it. The sidebar marks each live session
that runs a turn, has input queued behind one, or waits for an answer, from the `live` message. Esc
and the stop button interrupt the shown session only. Alt+Enter in the composer steers the running
turn (`LiveSession.steer`), as at the terminal's prompt, and the input queued behind it is listed
above the composer from
`LiveSession.queue`, which the terminal's own queue is: the page edits or removes an entry with
`edit_queued` and `remove_queued`, and hears of every change through `host.live.subscribe`. Edit and Retry on a
prompt rewind its conversation while it is not `LiveSession.busy`, which the `live` message tells the page. A steered
message shows in the transcript once core delivers it (`EnqueuedMessagesEvent`). The process's working directory never changes: each session reads its own as
`host.workspace`. `/resume ID` typed in a session still moves that session to the directory `ID`
was saved in, and `/workspace DIRECTORY` (an existing absolute path) starts a new conversation
there (`host.sessions.follows_workspace`); its session-scoped plugins load again, each getting
`on_session_end` and then `on_session_start`, as on `/plugins reload`, and process-scoped ones
stay loaded. Nothing moves while a turn, a background
`/fork`, or a delegated task runs. `pax --web --resume ID` starts in that session's directory.
The [wire protocol](clai2_web_README.md#wire-protocol) names each message's session and lists the
routes for one session.

A session whose directory is gone opens read-only, as does one another Pax is running, until
**Fork to continue here** continues it in a fork, reusing one made before. With `/web` from a
terminal, the browser opens sessions beside the terminal's in the same way, except that a session
saved in another directory opens read-only, since the terminal's `/resume ID` refuses it. The
terminal shows one live session at a time: `/resume ID` there of a session live in the browser
shows that session, even mid-turn, instead of copying it, and the session shown before stays live.
Shell lines (`!`) run only in the terminal. A bare
command that declares its menu (`host.command_menu`), such as `/set`, `/theme`, or `/spinner`,
opens that menu in the page instead and runs nothing: `/set` and `/settings` open the Settings
window's General section, `/system_prompt` its System prompt section, `/update` its About section,
the others a dialog, except where a section lists the command, as Keys & accounts lists `/keys`,
`/login`, and `/accounts`, and MCP servers lists `/mcp`. Its edits go through the menu's own
source, as in the terminal, which prints what each one saved. Any other bare command that opens a
terminal menu, such as `/model`, opens it in the terminal; the browser's model picker selects with
`/model NAME` instead. When Pax has no terminal, as for `pax --web` started from a script or
service, a command that opens a terminal menu or prompt, such as `/model add`, fails with an error
notice instead of closing as cancelled; `/login openai-codex` and a plugin's `read_line` ask in the
page instead.

The sidebar's **Workers** tree, under the current session, is what `/tasks` shows, from
`host.tasks` and `on_task_progress`: each delegated task under the one that started it, with its
agent, model, elapsed time, and last action, and a link from the tool call that started it.
Clicking one opens its transcript in the main pane, streamed as its run goes; a browser that
connects meanwhile gets each running task's transcript so far. Its own box steers it while it
runs (`host.tasks.steer`), and Stop and Background act as `/tasks` does. Once a task finishes,
the page shows its saved history (`GET /api/tasks/ID`), and the server keeps no live copy of it;
the box then prompts the task on its own (`host.tasks.prompt`), when it can resume: the task
continues its saved history, its reply streams into its transcript, and the session's
conversation and the agent never see it. `POST /api/tasks/ID/resume`, which the page no longer
calls, still asks the agent to resume a finished task, as `/tasks resume` does.

The page follows `/theme`: the `default` theme is Pydantic's own colours, in the
browser's light or dark mode, and any other palette paints the page as it paints the terminal,
with the same colour for each role. The picker in the sidebar's footer sends `/theme NAME`,
which applies at once, even while a turn runs, and a change made in the terminal shows in the
browser once the command ends.

The **Monty** panel (⌘J, or the terminal button at the top right) shows code mode's `run_code`
cells, which run in Monty, its sandboxed Python interpreter: each cell's code as the model writes
it, the tools it calls from the sandbox as they run (speculative launches marked), and what it
printed and returned. Code mode keeps Monty's state with the session between turns and on resume,
so cells are numbered across the session, as a notebook numbers them, until a `restart: true`
clears it. Its input runs your own cell with `/monty` between turns, shown as yours; your next
prompt tells the model what you ran. A saved session keeps no sandbox call log, so its cells list
the calls found in their code. It uses the same column as the Changes panel and plugins' side
panels, so opening one closes the others.

The **Changes** panel (Cmd/Ctrl+Shift+E, or the diff button at the top right, which shows how
many files the session has changed) lists what the session changed, one diff per file. **Last
turn** and **This session** come from the session's own `write_file` and `edit_file` calls, so
they also work outside Git. **Uncommitted** is `git diff HEAD` in the session's directory, plus
untracked files that are not ignored, as added, and
**Branch vs base** compares the files with where the branch left `origin/HEAD`, `main`, or
`master`. It uses the same column as Monty and plugins' side panels, so opening one closes the
others.

Images pasted or dropped into the composer go with the next prompt: the page shows each as a
thumbnail until it is sent, and sends them with the text (`POST /api/sessions/ID/input` with
`images`, base64-encoded), which the server checks and converts to PNG as the terminal does a pasted
image, then enters with `send_input(text, images=...)`. A prompt may be images alone; a `/command`
takes none. A prompt's transcript item lists its images by ID (`images`, the SHA-256 of the bytes),
and the page fetches each from `GET /api/sessions/ID/images/IMAGE_ID` with the token header,
showing it as a thumbnail in the message.

The composer's **Code** and **Speculative** toggles flip `run.code_mode` and
`run.speculative_code_mode` by sending `/set` through the prompt, so they save the setting as
typing it would; a running turn keeps the tools it started with. While speculation is on, code
mode is on too, so its toggle stays lit. A change made with Ctrl+X Ctrl+S in the terminal shows in
the browser at its next status update, which an idle session sends only when a prompt or command
runs; reloading the page shows it at once.

Typing `@` in the composer, at its start or after a space, lists the files and folders in the shown
session's folder (`host.workspace`) that best match what follows (`GET /api/sessions/ID/files?q=`):
the files Git tracks or would add in a checkout, so `.gitignore` applies, or elsewhere a walk that
skips hidden folders, `node_modules`, and `__pycache__`. Picking one puts `@PATH` in the prompt, sent as text for the agent to read with
its tools. The `/complete` route, the terminal's Tab completion, is unchanged.

The **Settings** window (the gear in the sidebar's footer, or ⌘,) lists its sections on the
left; each has its own address, such as `#settings/general` or `#settings/plugins`. **General** is `/set`'s
menu, from `host.command_menu('set')`, grouped by the part of each key before its dot.
**MCP servers** (`#settings/mcp`) is `/mcp`'s menu, from `host.command_menu('mcp')`: one row
per server, each an action whose dialogs run `/mcp`'s subcommands; see
[Connect MCP servers](#connect-mcp-servers).
**System prompt** is `/system_prompt`'s menu, the one the terminal runs: your instructions in a
multi-line dialog (`Dialogs.text(multiline=True)`), a paragraph to append, and the full system
prompt the model last received in a read-only one (`Dialogs.view`). **About** is `/update`'s
menu, the one bare `/update` opens in the terminal: the running version with a note saying whether
a newer Pax is out, whose **Update…** asks before it enters `/update now`, and the
`updates.channel` setting. A refused **Update…** fails with an error and saves nothing. `/usage` and `/cost`
results carry their figures (`Notice.usage`, from the `session_usage` the commands report), which
the page shows as a card; the terminal prints them as before. The command palette (⌘⇧P, or bare
`/help` in the composer) lists every command `host.complete('/')` offers, plugin and skill
commands included, with its description and the arguments it shows there; Enter runs one as typing
it bare would, and one that needs an argument goes to the composer to finish. Bare `/tasks` and
`/resume` in the composer focus the sidebar's Workers tree and session search instead of opening
their terminal pickers.
The **Plugins** section (the puzzle button in the sidebar's footer, or `/plugins` typed in the
composer), called the plugins panel below, is `/plugins` in the browser, reading `host.plugins`. It lists every plugin with its
status, origin, and description, and a switch that turns it on or off as `/plugins enable` and
`/plugins disable` do, without opening its settings menu. A plugin that is on shows its settings:

- A plugin that [declares its settings menu](#offer-a-settings-menu-def-settings_menuself)
  shows that menu's rows, as the terminal lists them: a switch for a yes/no row, a list for one
  with choices, and a field for the rest. Each change is checked and saved at once, as the
  terminal menu saves it, and the plugin loads again with it; a value the menu rejects shows its
  reason beside the row and is not saved. A row that opens more, such as picking a `/keys`
  entry or signing in, has a **Change…** button: what its action asks (`Dialogs`) opens as
  dialogs in the page, only there, and the terminal is left alone. A secret typed into one goes
  to the plugin alone, never to another browser.
- Any other plugin with settings shows a form built from its settings model's JSON Schema: a
  switch for each boolean, a list for each choice, fields for text and numbers, one line per item
  for a list of strings, and JSON for anything else. Each change is validated by the model and
  saved at once, then the plugin is loaded again with it. A menu of its own (`configure`) opens
  in the terminal from the panel's **Open its menu**; `pax --web` has no terminal to open it in.

Plugins' [side panels](#show-a-page-beside-the-conversation-get_side_panels) each get a button
at the top right; Cmd/Ctrl+Shift+L toggles the first one, such as `observability`'s Logfire live
view. A panel sits on the right, resized by dragging its left edge; the browser remembers which
one is open and how wide. A page that allows the web UI to frame it shows inside the panel;
others open in a window beside this one, which follows the panel as its page changes. The page's
own `Content-Security-Policy` admits frames from `https:` and loopback `http:` pages only.
Opening a side panel closes the Changes panel or Monty, which use the same column.

One menu edits a plugin at a time: while the terminal shows its menu, or an action's dialogs
are open in the page, other edits to that plugin are refused until it closes. The panel cannot
turn off, reload, or reconfigure `web` itself, which would end the page; change those from the
terminal.

While `web` is loaded it answers `ask_user_question` itself, in the browser and in the
terminal picker at once, whichever answers first; the `ask_user` plugin stays off meanwhile,
as `/plugins` shows. Under `pax --web --agent`, `web` adds no `ask_user_question` tool or
instructions and instead asks in the browser about the agent's own calls that need approval,
such as `requires_approval=True` tools. Settings, as `/plugins add web pydantic_ai_pax.builtin_plugins.web '{...}'`:

| Setting | Default | Meaning |
|---|---|---|
| `host` | `127.0.0.1` | One address to listen on, not `0.0.0.0`. Anything but loopback lets other machines reach it. |
| `port` | `0` | Port to listen on; `0` picks a free one each launch. |
| `open_browser` | `true` | Open the browser when the server starts. |
| `ask_user` | `true` | Answer questions in the browser too, taking over from the `ask_user` plugin. Under `pax --web --agent`, asks in the browser about the agent's own approval calls; when off, they are denied without asking. |

Security: the browser can make the agent run commands as you. The server binds `127.0.0.1` by
default and checks every request. The `Host` header must name the server's own address, which
stops DNS rebinding. Every request must carry a random token, new each launch but kept across
an install's restart (see below): API calls in a
header that another site's page cannot set, the page and its files in the address, as the
printed link does, and the WebSocket as a query parameter, from the server's own origin. No
cookie holds it, since browsers send a host's cookies to all of its ports. `/web` opens the
browser through a page only you can read, so the token never appears on a command line. Model
output is rendered as sanitized Markdown. Anyone with the link can drive the session, so keep it
private. `/web stop` is refused under `pax --web`, where the browser is the only way in.

The UI is a React app in `web-ui/` in the Pax source tree. Its built files ship inside the
package, so running it needs no Node. Follow the [web UI development guide](web-ui/README.md)
to install dependencies, rebuild the bundle, and run browser tests. Do not commit the rebuilt
`pydantic_ai_pax/builtin_plugins/web/static/`: after a web UI change merges, the `Pax web bundle`
workflow commits it.

`/update now`, typed in the terminal or confirmed with **Update…** in the page's About section (bare
`/update` in the composer opens that section), shows in the page, over Settings too while it is open:
uv's latest line while it installs (`on_install_progress`), then all it printed and the command's
result. A failed install, or nothing to install, says so and changes nothing. After a successful one,
Pax restarts as the new build serving the web UI again on the same port with the same token, and
resumes the session; the page says it is restarting, reconnects by itself, and names the new
version, and About names the versions it updated from and to. That holds for
`pax --web`, with its `--port` and `--token-file`, and for `/web` started from a terminal, which
restarts as a terminal session with the web UI running, though the browser does not open again.
The port and token go to the new build in the `CLAI_RELAUNCH_WEB` environment variable, which only
you can read and Pax removes before anything else runs, never on its command line, which `ps`
shows every user. Like any command, `/update now` entered while a turn runs waits for the turn to end.
In a terminal, `/update now` and `/reload` are refused while other live sessions run turns, which
the restart would end; bare `/update` can still open its menu in the shown session, whose
**Update…** then shows why and stays in the menu. In `host.command_menu('update')`, the menu the
page's Settings > About shows, a refused **Update…** action raises `ValueError` with the reason
instead, which the page shows as an error. That menu enters `/update now` in the session Pax
restarts from, whichever live session's page asks, and gives that session's refusal; the page that
asked shows uv's output and the result too.
Installing from another folder shown in the terminal is refused, as Pax
restarts in the folder it started in, or the one a resumed Claude Code or Codex session moved it to.

`pax --web --port PORT` replaces the saved port for one launch; `0` picks a free one. `--token-file
PATH` replaces the launch's random token with the one in PATH, which must belong to you, be readable
by you alone (mode 0600), and hold one URL-safe token of at least 32 characters. That is for a
program that starts Pax and talks to it: Pax then listens on
127.0.0.1 whatever address is saved, prints `Web UI running at http://127.0.0.1:PORT/` without the
token, which tells that program the port, and opens no browser.

#### Driving another Pax from Python: `web.client`

`pydantic_ai_pax.builtin_plugins.web.client` makes the page's calls from Python, for a plugin or
program that drives another Pax's web UI:

```python
from pydantic_ai_pax.builtin_plugins.web.client import SessionView, WebClient

async with WebClient(url='http://127.0.0.1:8765/', token=token) as client:
    view = SessionView(client)
    async with anyio.create_task_group() as group:
        group.start_soon(view.follow)  # Keeps `view` current from the WebSocket.
        await view.ready()
        await view.send('Fix the failing test')
        if await view.wait(timeout=600) == 'asking':
            [asked] = view.questions.values()
            await view.answer(asked.id, None)  # Or one `AskUserAnswer` per question.
        print(view.items[-1].text, view.last_turn)
        group.cancel_scope.cancel()
```

`WebClient(url=, token=)`, an async context manager, has `state()` (the page's `Snapshot`),
`send(text)` (a prompt or `/command`), `interrupt()`, `transcript(session_id)`,
`answer(request_id, answers)`, `answer_dialog(dialog_id, value)`, and `messages()`, the WebSocket's
`ServerMessage`s. It sends the token in the header, and as the WebSocket's query parameter with the
server's own `Origin`, never through a proxy. Failures raise what the server raised: `LookupError`
(404), `RuntimeError` (409), `ValueError` (400 and 422), and `PermissionError` (403, a wrong token).
A bare command that declares its menu (`host.command_menu`), such as `/set`, would open that menu
in a page, so `send` raises `ValueError` for it and nothing runs; send it with arguments instead.

`SessionView(client)` follows the stream as the page does: `items` (the transcript, the running turn
included), `running`, `questions`, `dialogs`, `notices` (command results), `last_turn` (how it ended,
with its usage), and `session`. `wait(timeout=)` returns `'idle'` once no turn runs and nothing sent
through the view is still queued, `'asking'` while a question or dialog waits (question requests whose
IDs are in `ignoring=` do not count, though the view is not `'idle'` while one is open), `'timeout'`, or
`'closed'` once the connection ended. `send`, `answer`, and `answer_dialog` go through the view so
`wait` counts what they started or closed.

### `workspaces`: checkouts for sessions of their own

The built-in `workspaces` plugin (`pydantic_ai_pax.builtin_plugins.workspaces`) starts disabled.
Enable it with `/plugins enable workspaces`. A workspace is a checkout of a repository on its own
branch, for sessions of their own: the web UI lists it under its repository, on its branch, as any
other worktree, and its sessions are live sessions of the same Pax.

| Command | Does |
|---|---|
| `/workspaces` or `/workspaces list` | every workspace: its ID, kind, branch, and folder |
| `/workspaces create KIND [REPO [REF]]` | check out REPO at REF on a new branch named after the workspace's ID; the kind's own repository and ref fill in what is left out; a relative REPO is in the session's folder |
| `/workspaces destroy ID` | remove the checkout (or keep it, as the kind says) and forget it; the branch is kept. Before removing the checkout it closes this Pax's live sessions there, so run it from a session outside the checkout: in one of its own, it refuses. A kept checkout's sessions go on |

**Kinds.** The settings are named kinds of workspace, each a backend with its options, edited in
the settings menu (`/plugins configure workspaces`, or the web UI's plugins panel), which also adds
and removes kinds. `local-worktree` is the only backend so far: a linked Git worktree on this
machine. The default settings have one kind of that name:

| Option | Default | Meaning |
|---|---|---|
| `repo` | empty | the repository when `create` names none: a local path, or a URL |
| `ref` | empty | the branch, tag, or commit to start from when `create` names none; empty is the repository's `HEAD` |
| `root` | empty | the folder checkouts go in, an absolute path; empty is `.worktrees/` in the repository, as for `pax --worktree` |
| `branch_prefix` | `clai-` | each workspace's branch is this prefix and its ID |
| `teardown` | `remove` | `destroy` removes the checkout, uncommitted changes included, or `keep`s it |

A session in a workspace runs on the model any new session starts with. Settings saved by an older
Pax with a `model` option still load; the option is ignored.

A local path is checked out from that repository. A URL is cloned once into
`$XDG_STATE_HOME/pydantic-ai-pax/workspaces/clones/` and fetched again for each new workspace, with
your own Git credentials; a REF names `origin`'s branch first. The new branch tracks nothing, so the
first push names its remote branch.

**The registry.** Each workspace has a folder in `$XDG_STATE_HOME/pydantic-ai-pax/workspaces/registry/`
(`~/.local/state/...` by default), readable by you alone, holding `workspace.json`: kind,
repository, ref, branch, folder, creation time, teardown, and `conversation`, the saved session the
orchestrator runs there, if any. Every Pax reads the same folders, so a workspace made in one
session can be destroyed from another. `destroy` removes only a checkout named after the workspace
directly inside the folder it was made in, through `git worktree remove`, which also refuses
anything that is not a worktree.

**From another plugin.** `pydantic_ai_pax.builtin_plugins.workspaces` exports `Workspaces`, what
`/workspaces` calls, built from the kinds: `Workspaces(kinds=settings.kinds)`. Read the user's kinds
from `host.plugins` (the `workspaces` row's `settings`, a `WorkspacesSettings`). Its methods:
`listing()`, `get(id)`, `create(kind=, repo=, ref=, base=host.workspace)` (a relative `repo` is in
`base`), `attach(id, conversation)`, which records the session run there, and
`destroy(id, live=host.live)`, which closes the live sessions in the checkout before it removes it
(refusing, with none closed, when the session asking is one of them), each returning
a `Workspace` record. A new backend implements `backend.Backend`: `create` and `destroy`.
`configured(host.plugins)` builds that `Workspaces` from the loaded plugin's settings, or returns
`None` while it is off.

**In the web UI.** While `workspaces` is on, the sidebar lists each workspace's checkout under its
repository's project, as a worktree group named after its branch, even before any session ran
there, so **New session** in that group starts one in the checkout. A search lists sessions only.

### Orchestrator: an agent that runs workspaces

The web UI (`/web`, or `pax --web`) has an **Orchestrator** button in the sidebar, right below
**New session**. It opens the orchestrator chat in the main pane; clicking a session goes back. The
orchestrator is an agent of its own, separate from the session's: its own conversation, its own
instructions (manage workspaces, give their agents tasks, watch, steer, report back, ask before
destroying one, clean up saved sessions by archiving them), and only the tools below plus
`ask_user_question`. It has no shell, file, code mode, or other Pax tools, and the session's agent,
in the terminal or the browser, gets none of these.

It works over the `workspaces` plugin's registry and kinds, so it needs that plugin on; while it is
off, the chat says so and **Enable workspaces** turns it on. It works for the whole Pax, not one
session, so it runs on the model a new session starts with (`host.default_model()`: the saved
default, which `/set model NAME` changes, else the agent's own). One turn runs at a time, with a small
dot on the sidebar entry meanwhile; the stop button or Esc stops it, keeping what ran so far. **New
chat** starts over; the workspaces stay.

Each workspace gets one session, a live session of this Pax started in its checkout, which the
sidebar lists under its repository with the others; you can open it and type there too. The
orchestrator follows it in-process as a page would, through `web.local_client.LocalClient`, which
has `WebClient`'s methods, so the same `SessionView` drives it. A session it is following that
closes, idle or from the sidebar, opens again from its saved state on the next tool call, and one
you switch with `/new` or `/resume` is followed into its new conversation. A tool
card that names a workspace has an **Open** button that shows that session in the main pane.

| Tool | Does |
|---|---|
| `workspace_list()` | every workspace, and the kinds the model may make |
| `workspace_create(kind, repo='', ref='')` | a new workspace; nothing runs in it yet |
| `workspace_destroy(workspace)` | stop following its session and remove it, closing its sessions when the checkout goes, only once the user confirmed (below) |
| `session_start(workspace, prompt)` | open its session, starting one in the checkout if it has none, and send `prompt` |
| `session_send(workspace, text)` | another prompt, queued behind a running turn |
| `session_read(workspace, last=5)` | in short: whether a turn runs, how the last one ended, what is asked, and the last items, each cut to 600 characters |
| `session_wait(workspace, timeout=300)` | wait, up to an hour, until the turn ends (then its final answer), the session asks something, or an approval first waits for you |
| `session_interrupt(workspace)` | stop the running turn |
| `session_answer(workspace, request, answers=None)` | answer a question request, not an approval (below); no `answers` declines |
| `sessions_find(query='', project='', older_than_days=None, include_archived=False, limit=50)` | saved sessions of every project, from `host.sessions`, as a table: ID, title (with `(from Claude Code)` or `(from Codex)` for an imported one), project, worktree, last active, archived |
| `sessions_archive(ids)` | archive them, reporting each one archived and each refused (the current session, running ones) with the reason |
| `sessions_unarchive(ids)` | list them again |

**Cleaning up sessions is archiving.** Archiving can be undone, so it needs no confirmation; the
orchestrator is told to archive when asked to clean up or delete sessions. No tool deletes a
session, and archiving removes no folder or worktree; only `workspace_destroy` removes a checkout,
that of a workspace the orchestrator made. Each change refreshes the sidebar.

**Destroying asks you.** `workspace_destroy` refuses until an `ask_user_question` answer in the
orchestrator's conversation picked the option `Destroy ID` for that workspace; the model is told to
ask that way. Its questions show only in the orchestrator chat and only you answer them there,
never the terminal, so the model cannot give the answer itself.
`session_start` and `session_send` send prompts only: a `/command` would run in the workspace's
session with no one there to confirm it (`/workspaces destroy` there, for one), so the tools refuse
it and the model asks you to type it yourself. A settings dialog you open in the page never
shows to the orchestrator.

**Approving is yours.** An approval a workspace's session asks for waits for you in that
session's page or the terminal: a tool call `/permissions` holds, a `requires_approval=True` tool's
call, or a plan to leave plan mode with. `session_read` and `session_wait` report it as waiting for
your approval, not as a question; `session_wait` returns for it once, then keeps waiting until you
have answered and the session moves on. `session_answer` checks whether a request is such an approval
and, when it is, returns a message saying only you can give it. The model is told to pass that on to
you. It still sends the session prompts and reads its output, which can steer that session's model.

Problems (an unknown workspace, a session that cannot be followed) come back as `Error: ...` lines
rather than failing the run.

**Its conversation** is one file, `$XDG_STATE_HOME/pydantic-ai-pax/orchestrator.json`, readable by you
alone, in Pydantic AI's message-history JSON. It survives a reload and a restart and never shows
among the saved sessions or in `/resume`. Every Pax with the web UI has the same chat: each turn
starts from the file as it is then, which an open page catches up to, and saves it when it ends,
unless another Pax changed the file meanwhile: that turn then fails and is not kept, rather than
writing over the other Pax's.
A turn the file cannot take fails with the reason; until a save works, this Pax's chat goes on from
it rather than from the file. That save replaces the file unless another Pax changed it meanwhile,
in which case the turns not saved are dropped in favour of the file.
`/web stop` stops a running turn, since no page is left to watch it or answer it.

**From another program.** `GET /api/orchestrator/state` returns the chat (`enabled`, `running`,
`items`, `questions`); `POST /api/orchestrator/input` (`{"text": ...}`) starts a turn,
`/interrupt` stops it, `/answer` (`{"id": ..., "answers": [...]}`, or `null` to decline) answers its
question, and `/clear` starts over. They take the same token and `Host` checks as the rest of the
API. Its messages come on the page's WebSocket, each wrapped as `{"type": "orchestrator",
"message": ...}`, the state first after the session's snapshot and `live`.

### `github`: tools from GitHub's hosted MCP server

The `github` built-in (`pydantic_ai_pax.builtin_plugins.github`) gives the model harness
[`GitHub`](../pydantic_ai_harness/pydantic_ai_harness/github/README.md): the tools of GitHub's hosted
MCP server, acting as the account behind a token, each named `github_` plus the server's name for it
(`github_get_me`). It starts disabled.
`/plugins enable github`, or Space on it in `/plugins`, loads it and opens its
settings menu. To change the settings later, run `/plugins configure github` or
press `c` on it in `/plugins`. The same menu opens in the web UI's plugins
panel, with the sign-in, key, and host steps shown as dialogs in the page.
You never need to reinstall it.

The menu is the [shared field editor](#offer-a-settings-menu-def-settings_menuself)
that `/set` uses: `/` to search, Space to cycle eligible choices outside search,
Enter to edit a row, `R` to reset one, and **Save & close** to close. Each change is
saved as soon as you make it. When the menu closes, the plugin loads again, so the next turn uses the
new settings.

| Row | Default | Does |
|---|---|---|
| Sign-in | GitHub CLI (browser) | where the token comes from: the GitHub CLI's browser sign-in, or a token saved in `/keys` (pick one from a searchable list, or type a new one into a masked field) |
| GitHub host | github.com | github.com, or GitHub Enterprise Cloud with data residency; the latter asks for `octocorp.ghe.com` or the full MCP URL and connects to `https://copilot-api.octocorp.ghe.com/mcp` |
| Tools | read-only | read-only, or read and write |
| Tool groups | server defaults | `all`, a preset, or your own comma-separated groups such as `repos,issues,actions` |
| Server instructions | forwarded | whether the GitHub server's own instructions reach the agent |

GitHub Enterprise Server has no hosted MCP server, so it is not offered. The
token's own permissions still limit what any of these settings can reach.

#### Signing in through the browser

GitHub's hosted MCP server does not support dynamic client registration, so an
MCP client can only use OAuth with an OAuth App registered to that client. Pax
doesn't register one. Instead it uses the GitHub CLI (`gh`), which has its own.
Choosing **GitHub CLI (browser)** under Sign-in runs
`gh auth login --hostname HOST --web --clipboard`. A waiting screen shows the
one-time code (`gh` also copies it to your clipboard) and the link to
`https://github.com/login/device`, which it also opens in your browser. Once you
approve the code, the screen closes by itself. Cancelling it (Esc in the
terminal, or closing the dialog in the web UI) stops `gh` and leaves the setting
unchanged. If `gh` already has a login for the host, choosing
it just switches the plugin over. `HOST` is `github.com`, or the ghe.com host for
GitHub Enterprise Cloud.

`gh` keeps the token in your OS keyring. On every run the plugin calls
`gh auth token --hostname HOST`, so `gh auth login`, `gh auth switch`, or
`gh auth logout` in a shell take effect from the next turn. `GH_TOKEN`,
`GITHUB_TOKEN`, and their enterprise variants are removed from the environment
`gh` sees. Without that, `gh` would hand back the variable's token instead of
your login, and it refuses to sign in while one is set. If `gh` is not installed,
the menu says so; install it from <https://cli.github.com> or use `/keys`. On
Windows, Pax looks for `gh.exe` only in absolute `PATH` directories other than its
working directory.

#### Using a token saved in `/keys`

Choosing **Token saved in /keys** stores the token in the named API key store
that `/keys` manages, not in plugin settings, which are plaintext SQLite. A new
token typed in the menu is saved in `/keys` under the key's name. If a key of
that name already exists, the menu asks before replacing it, because other
plugins and connections may share it. `GITHUB_TOKEN` is a label in `/keys`, not
an environment variable. Any plugin that names the same key shares it.

Either way, the plugin's settings hold only which source to use and a key's name,
such as `{"login": "key", "token": {"name": "GITHUB_TOKEN"}}`. A declaration that
tries to hold a token is rejected.

The token is looked up on every run. If none is available when the plugin loads
(no `gh` login for the host, or the named key is missing), the plugin still
loads, prints a warning, and keeps its settings menu available. Until you sign
in or save a key, each run fails with an error saying how to fix it, so the agent
never runs as the wrong account. `/keys` does not stop you renaming or deleting a
key that a plugin uses. Neither sign-in uses your `/login github-copilot` login,
and Copilot does not read the `GITHUB_TOKEN` key. The plugin emits no telemetry
of its own; tool calls appear in core's spans.

### `google_workspace`: Gmail, Calendar, and Drive tools

`google_workspace` (`pydantic_ai_pax.builtin_plugins.google_workspace`) is a built-in that starts
disabled. It gives the agent the tools of Google's hosted Workspace MCP servers
through harness [`GoogleWorkspace`](../../docs/harness/google-workspace.md). It needs a
Google OAuth access token whose scopes cover the products you select.

Turning it on (Space in `/plugins`, or `/plugins enable google_workspace`) opens
its settings menu. Open it again later with `c` in `/plugins`,
`/plugins configure google_workspace`, or:

```text
/google_workspace
```

The settings menu is full-screen with one row per setting. Up/Down moves, Space
cycles eligible choices, Enter edits a row, `r` puts a row back to its default, and
**Save & close** or Esc leaves. Each change is saved to the plugin's declaration as soon as you make it and applies
from the next turn, without reloading. Run `/google_workspace` again at any time
to change a setting or pick a different key. The same rows show in the
[web UI](#web-this-session-in-your-browser)'s plugins panel, where Access token key
and Products have a **Change…** button: the key picker, the masked token prompt,
and the products checklist open as dialogs in the page.

| Row | Stored as | Default | Does |
|---|---|---|---|
| Access token key | the key's name, in the credential store | `GOOGLE_ACCESS_TOKEN` | which `/keys` entry holds the Google OAuth access token |
| Products | `services` | `gmail, calendar, drive` | a searchable checklist of `gmail`, `drive`, `docs`, `sheets`, `slides`, `calendar`, `chat`, `people`; Enter toggles one and saves it, **Done** or Esc goes back, and at least one stays on |
| Read-only tools | `read_only` | `true` | keep only the tools Google marks as read-only |
| Server instructions | `include_instructions` | `true` | pass the Google servers' own instructions to the agent |

Pax runs tools without asking first, so `read_only` defaults to `true`. Set it to
`false` to also get the tools that send, change, and delete.

**The token.** It lives in the [saved API keys](#saved-api-keys) store, never in
plugin settings, which are plain SQLite and reject a `token` or `auth` entry.
Enter on the key row lists your saved key names so you can pick one (type to
filter; Esc leaves the choice unchanged). **Enter a different API key** asks for a
new token without echoing it and saves it in `/keys` as `GOOGLE_ACCESS_TOKEN`.
If a value is already stored under that name, it asks before replacing it. Only the chosen key's name is
remembered, in the credential store. Several plugins and connections can share one
named key, such as GitHub integrations all using `GITHUB_TOKEN`. While the plugin
refers to a key, `/keys` refuses to rename it; pick another key here first. To
replace the token itself, edit the key in `/keys`.

The plugin loads without a token so that `/google_workspace` is available, and
prints which key it is missing. Each turn looks the key up again, because Google
access tokens expire after about an hour: replacing the value in `/keys` applies
from the next turn. If the key is missing or was deleted, the turn fails with a
message naming it instead of running without the tools. The `GOOGLE_ACCESS_TOKEN`
environment variable is not read; key names are labels, not environment variables.

**Not configurable here.** The token decides the Google account and its OAuth
scopes. `GoogleWorkspace` takes a ready-made access token and has no OAuth client
ID, client secret, or scope settings, so there is nothing about the OAuth client to
store: mint the token with your own OAuth client and save it in `/keys`.

Declarations still work for scripted setups:

```text
/plugins add google_workspace pydantic_ai_pax.builtin_plugins.google_workspace '{"services": ["gmail", "docs"], "read_only": false}'
```

Earlier versions listed `google_workspace` as a raw harness entry,
`pydantic_ai_harness.google_workspace:GoogleWorkspace`. If you turned that entry on
or off in the menu, Pax now loads this plugin in its place and keeps your on or off
choice. A declaration you added with its own settings under that factory is kept
as written.

### `pylon`: support issues and accounts in Pylon

`pylon` (`pydantic_ai_pax.builtin_plugins.pylon`) gives the agent harness
[`Pylon`](../../docs/harness/pylon.md): Pylon's hosted MCP tools for
searching, reading, creating, and updating support issues, looking up and
updating accounts, and looking up contacts, each named `pylon_` plus the
server's name for it. It starts disabled;
`/plugins enable pylon` turns it on. The agent acts as the Pylon user who signed
in, so only Member and Admin users with Pylon's `MCP Access` role can use it.

#### Configuring Pylon

Turning the plugin on opens its settings menu, like any plugin with a
[settings menu](#offer-a-settings-menu-def-settings_menuself). `c` in
`/plugins`, `/plugins configure pylon`, and `/pylon` reopen it at any time to
change anything, including the key. Press `/` to search the rows. Outside search,
Space cycles eligible choices, Enter edits a row, and `R` restores its default.
**Save & close** leaves the menu; Esc clears a filter first, then leaves. Each
change is saved to the plugin's settings as soon as you make it and applies from
the next run, with no reinstall. The same rows show in the
[web UI](#web-this-session-in-your-browser)'s plugins panel, where the Sign-in
and Key rows' **Change…** buttons open the sign-in choice, the key picker, and
the browser sign-in's waiting screen as dialogs in the page.

| Row | Default | Does |
|---|---|---|
| Sign-in (`auth`) | Named key from /keys (`"key"`) | `"key"` connects with a `/keys` entry. `"browser"` signs in through the browser |
| Key (/keys) | not chosen | shown only for `"key"`. Enter opens the saved-key picker, and `R` forgets the choice. Stored as a name, not in settings |
| Read-only tools (`read_only`) | `false` | keep only the tools Pylon's server labels read-only |
| Server instructions (`include_instructions`) | `true` | pass Pylon's own server instructions to the agent |

`/pylon status` prints the current setup without opening the menu, and
`/pylon key` goes straight to the key picker. A declaration can also carry the
settings as JSON, since none of them are secret:

```text
/plugins add pylon pydantic_ai_pax.builtin_plugins.pylon '{"read_only": true}'
```

Pylon's endpoint (`https://mcp.usepylon.com`) is fixed and there is no
workspace or organization field. The token decides which Pylon organization
and user the agent acts as.

#### Keys: `/keys` holds the secret, Pylon holds its name

The token lives in [`/keys`](#saved-api-keys), not in plugin settings, which are
plaintext SQLite. The Key row uses the shared saved-key picker, and Esc cancels
it. Choose an existing key, or choose **Enter a different API key** to type a
masked token; an empty one changes nothing. Pax saves that token in `/keys` as
`PYLON_ACCESS_TOKEN`, the name harness `Pylon` documents. If that name already
exists, Pax asks before replacing it, since other connections may use it. The
name is only a label: Pax does not read an exported `PYLON_ACCESS_TOKEN`.

Only the key's name is saved, in the credential store beside the vLLM and
OpenRouter connections. Each run looks up the key's current value, so replacing
it in `/keys` takes effect on the next run. A key Pylon uses cannot be renamed
in `/keys`. Deleting it makes Pylon runs fail with an error naming the key until
you restore it or choose another. Until a key is chosen, runs get no Pylon
tools. This applies outside a terminal and after cancelling the menu.

Several connections and plugins can share one named key by pointing at the same
name. For example, a GitHub plugin and Copilot tooling can both reference
`GITHUB_TOKEN`, so replacing it once updates both.

Pylon only accepts OAuth access tokens, not its REST API keys. With the
**Browser sign-in** option, Pax signs in for you: choosing it opens the browser
right away, behind a waiting screen that Esc cancels, and `/pylon login` signs
in again later. Loading and prompts never open the browser: until you sign in,
runs have no Pylon tools and the session start says how to sign in. Those tokens
stay in the keyring (account `mcp-plugin_pylon`, or a private `0600` file when
there is no keyring). They are refreshed as needed and never touch `/keys` or
plugin settings. `/pylon logout` forgets them.

### `day_ai`: Day AI CRM tools

`day_ai` (`pydantic_ai_pax.builtin_plugins.day_ai`) starts disabled. It gives the model harness
[`DayAI`](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/day_ai/),
the tools of Day AI's hosted MCP server: search and update CRM records, read
meeting context, and draft emails. Each tool is named `day_ai_` plus the
server's name for it. It needs a paid Day AI Agent tier.

`/plugins enable day_ai` loads it and opens its settings menu. Reopen the menu
at any time with `/plugins configure day_ai`, or `c` on `day_ai` in `/plugins`.
Press `/` to search the rows; outside search, Space cycles **Server instructions**,
Enter edits a row, and `R` resets it to its default. Esc clears a filter first,
then closes. Each change is saved as soon as you make it, and the
plugin loads again with the new settings when the menu closes. The same menu
shows in the [web UI](#web-this-session-in-your-browser)'s Plugins panel, where
the Sign-in row's **Change…** button asks for a key or runs the browser sign-in
as dialogs in the page. The menu has one row for each option harness `DayAI`
takes:

| Row | Setting | Choices |
| --- | --- | --- |
| Sign-in | `auth` | **browser sign-in** (default) or **choose or enter a key in /keys** |
| Server instructions | `include_instructions` | **forwarded** (default) or **left out**: whether the Day AI server's own instructions reach the agent |

Day AI runs one hosted endpoint (`https://day.ai/api/mcp`), and harness `DayAI`
has no base URL, workspace, or read-only option, so the menu offers none.
Which workspace you reach follows from the token or the account you sign in
with. The server does not mark any tool read-only, so the model gets every
tool your tier and role allow, including ones that change CRM records.

Tokens are kept out of plugin settings, which are stored in plaintext:

- **A token in `/keys`.** Choosing "choose or enter a key in /keys" lists your
  saved keys, searchable by name, so you can pick one, or enter a new token in
  a masked field. A new token is saved in `/keys` as `DAY_AI_ACCESS_TOKEN`, the
  name harness `DayAI` documents, after asking before it replaces a saved one.
  Settings keep only the name, as `{"auth": {"name": "DAY_AI_ACCESS_TOKEN"}}`.
  The name is a `/keys` label only; Pax does not read the environment
  variable. The token is looked up on every run, so replacing it in `/keys`
  reaches the next run, and deleting it makes runs fail with a message until
  you save it again. Rename, replace, or delete keys in `/keys`. Plugins that
  name the same key share one value.
- **Browser sign-in**, the default. This keeps the tokens in the OS keyring
  (credential `mcp-day_ai`), the way `/mcp` signs in to an OAuth server, so
  later sessions reuse and refresh them. It is saved as `{"auth": "oauth"}` and
  keeps using the browser even when `DAY_AI_ACCESS_TOKEN` is saved. Choosing
  **browser sign-in** in the menu signs in: if you are not signed in yet, the
  browser opens right away, behind a waiting screen. Esc
  cancels it, and a failed sign-in is reported in the menu. `/day_ai login`
  signs in the same way at any time, `/day_ai logout` signs out, and `/day_ai`
  shows whether you are signed in. Loading and prompts never open the browser:
  until you sign in, runs have no Day AI tools and the session start says how to
  sign in. Signing in applies to the next prompt, without a reload.

A key named in `auth` that is missing from `/keys` never falls back to the
browser, and the menu marks it "missing from /keys". Earlier builds offered an
**automatic** choice, saved as `{"auth": null}`; it now means browser sign-in.

If you enabled `day_ai` from the earlier harness catalog, your saved
`pydantic_ai_harness.day_ai:DayAI` declaration still takes precedence and reads
`DAY_AI_ACCESS_TOKEN` from the environment. `/plugins remove day_ai` switches to
this plugin.

### `ordinal`: social posts in Ordinal

`ordinal` (`pydantic_ai_pax.builtin_plugins.ordinal`) gives the model harness
[`Ordinal`](../pydantic_ai_harness/pydantic_ai_harness/ordinal/README.md), which drafts, schedules,
and analyzes social posts through Ordinal's hosted MCP server. It starts disabled;
`/plugins enable ordinal` turns it on. Ordinal MCP needs the Pro plan or higher.
If you had enabled or disabled the former `pydantic_ai_harness.ordinal:Ordinal`
catalog entry, that choice carries over to this plugin.

Set it up in its settings menu. Turning it on (Space in `/plugins`,
`/plugins enable ordinal`, or `/plugins add`) opens the menu, and so do `/plugins configure ordinal` and `c` in `/plugins`
later, so you can change anything without reinstalling. It is the same field
editor `/set` uses: `/` starts search; outside search, Space cycles **Server instructions**,
Enter edits a row, and `R` resets it. **Save & close** closes; Esc clears a filter
first, then closes.
Each change is saved as soon as you make it, and the plugin loads again when the
menu closes. The same menu also opens in the [web UI](#web-this-session-in-your-browser)'s
plugins panel, where the `/keys` picker, the masked token input, and the browser
sign-in show as dialogs in the page.

| Row | Default | Does |
|---|---|---|
| Sign-in | Browser sign-in | which credential runs use: only the browser sign-in, only a saved key, or only the environment variable. Choosing a `/keys` entry switches to the saved key |
| `/keys` entry | none | opens the `/keys` picker: choose a saved key, or type a new token masked; `R` stops using the key |
| Server instructions | Included | pass Ordinal's own server instructions to the model |

Harness `Ordinal` has one endpoint and reaches every workspace the token's user
belongs to, so there is no base URL or workspace to set.

The token never goes in plugin settings, which are plaintext SQLite; the settings
hold only the two options above, and a declaration with any other field, such as
a pasted token, fails to load. A token typed in the menu is saved in `/keys` as
`ORDINAL_ACCESS_TOKEN`, after asking if that would replace an existing key, since
other plugins and connections may share it. Pax keeps only the chosen key's name
and looks it up on every run. Replacing the key in `/keys` applies to the next
run, and deleting it makes runs fail instead of connecting without it. `/keys`
will not rename a key while Ordinal uses it. Several plugins and providers can
name the same key, as GitHub and Copilot can both use `GITHUB_TOKEN`.

`/ordinal login` (or choosing browser sign-in in the menu) signs in through the
browser, behind a waiting screen that Esc cancels (a dialog, from the web UI). Pax keeps the OAuth tokens in
the OS keyring (the private credential file when no keyring exists), as `/mcp`
does for OAuth servers, so later launches reuse them. It only works on the
machine you run Pax on. Loading and prompts never open the browser: until you
sign in, runs have no Ordinal tools and the session start says how to sign in.
With a key or environment variable chosen that is missing and no terminal (a
headless run from CI, say), the plugin fails to load with a message naming
`/plugins configure ordinal`, rather than adding tools that cannot connect.
Earlier builds offered an Automatic sign-in (`"sign_in": "auto"`); it now means
the browser.

`/ordinal` shows which credential the next run uses. `/ordinal logout` forgets the
browser sign-in; it does not touch a `/keys` entry or the environment variable. Disabling
the plugin does not sign you out.

### `slack`: your Slack workspace, as you

`slack` (`pydantic_ai_pax.builtin_plugins.slack`) connects harness
[`Slack`](../pydantic_ai_harness/pydantic_ai_harness/slack/README.md) to Slack's hosted MCP server.
It ships disabled. The tools act as the user whose token Pax connects with, so
anything the agent posts appears under your name. If you enabled or disabled the
earlier raw `pydantic_ai_harness.slack:Slack` catalog row, Pax loads this plugin
in its place and keeps your choice. A declaration with your own
settings is left as it is.

Turning it on (Space in `/plugins`, `/plugins enable slack`, or `/plugins add`),
or pressing `c` on it in `/plugins`, opens its settings menu. `/plugins configure slack`
reopens it later, with no reinstall. Press `/` to search. Outside search, Space
cycles eligible choices, Enter edits the highlighted row, and `R` resets it.
**Save & close** closes; Esc clears a filter first, then closes. The same menu
shows in the [web UI](#web-this-session-in-your-browser)'s Plugins panel, where
the User token, Slack app, and Browser sign-in rows have a **Change…** button and
their steps (the key picker, the Client ID, the sign-in's waiting screen) open as
dialogs in the page. Every change is saved as you make it:

| Row | Choices | Saved in |
|---|---|---|
| Sign-in | user token from `/keys` (default) or browser sign-in through your Slack app | plugin settings, as `auth` (`key` or `browser`) |
| User token (`key` only) | a key from `/keys`, or a new user token (`xoxp-`) | `/keys`; only the key's name is kept for Slack, in the credential store |
| Slack app (`browser` only) | creates your Pax Slack app, then takes its Client ID | plugin settings, as `client_id` (public, not a secret) |
| Browser sign-in (`browser` only) | signs in again, or `R` signs out | the tokens, in the credential store (`slack-oauth`) |
| Tools | read-only (default) or read and write | plugin settings, as `read_only` |
| Server instructions | forwarded (default) or left out | plugin settings, as `include_instructions` |

**User token.** Enter shows the names of your saved keys. Pick one, or, when
`/keys` is empty, paste a token into the masked input. A new token is saved in `/keys` as
`SLACK_USER_TOKEN` (the name harness `Slack` documents, used here only as a label). If that
name already holds a token, Pax asks before replacing it, because every plugin and
connection that uses the key would change with it. Slack's MCP server acts as a
user and rejects bot tokens, so the menu refuses an `xoxb-` token whether picked
or pasted; there is no bot-token mode. The token also decides the workspace and
user: to use another workspace, save its token under another name, such as
`SLACK_USER_TOKEN_ACME`, and pick that. `R` on this row forgets the choice, which
turns the Slack tools off, and leaves the key in `/keys`. The row notes when no
key is chosen or the chosen key is gone from `/keys`.

**Browser sign-in.** Slack's MCP server has no dynamic client registration and
serves only apps installed in your workspace, so browser sign-in goes through your
own Slack app. Pax creates it for you. Choose **Browser sign-in** in the Sign-in row,
then press Enter on **Slack app**. Pax opens Slack's create-app page filled in with
Pax's manifest; the Client ID prompt shows the same link, in case no browser
opened. Pick your workspace, click **Create**, and paste the app's **Client
ID** (Basic Information, App Credentials); the prompt refuses anything else. Pax then opens Slack's sign-in page and
waits up to five minutes behind a screen that shows the URL, in case no browser
opens (over SSH, for example); Esc cancels. You never copy a token or a client
secret: the manifest enables PKCE, so Slack treats the app as a public client and
neither signing in nor renewing needs a secret. The manifest also turns on the
app's MCP access (`is_mcp_enabled`), which Slack requires, and token rotation.
Access tokens last 12 hours; Pax renews them before a turn when they are close
to expiring, keeping the rotated refresh token in the credential store. If Pax
goes unused for 30 days, the refresh token expires and you sign in again.

A read-only sign-in asks Slack for read scopes only, so the token itself cannot
post. After switching Tools to read and write, press Enter on **Browser sign-in**
to sign in again with the write scopes. Until you do, turns have no Slack tools
and Pax says to sign in again, rather than offering write tools the token cannot
use. The redirect is fixed at
`http://localhost:53118/slack/callback`, because Slack matches the registered URL
exactly. Workspaces that require admin approval for new apps need that approval
first. `R` on Browser sign-in signs out; `R` on Slack app also forgets the app.

Harness `Slack` has no server URL option: it always connects to
`https://mcp.slack.com/mcp`, so the menu has no base URL row. Plugin settings never
hold the token, and a pasted `token` setting is rejected. Pax does not read the
`SLACK_USER_TOKEN` environment variable either. If it is set and no key is
chosen, Pax says so and points at the menu.

With a user token, before every turn Pax reads the chosen key's current value from `/keys`, so
replacing it there takes effect on the next turn with no reload. Until you choose
a key (or, for browser sign-in, set up the Slack app), turns just have no Slack
tools, without a warning; the menu rows say what is missing. When the chosen key
was deleted or the saved choice is invalid, Pax prints why and that turn has no
Slack tools. While Slack uses a key, `/keys` will not
rename it.

| Key | Default | Does |
|---|---|---|
| `auth` | `key` | `key` connects with the user token chosen from `/keys`; `browser` with the browser sign-in |
| `client_id` | none | your Pax Slack app's Client ID, for `browser` |
| `read_only` | `true` | keep only the tools Slack marks read-only, so the agent can search and read but not post or edit |
| `include_instructions` | `true` | forward the Slack server's own instructions to the agent |

To let the agent send messages and edit canvases as you, choose **read and
write** in the Tools row. The equivalent typed command is
`/plugins add slack pydantic_ai_pax.builtin_plugins.slack '{"read_only": false}'`.

### `posthog`: PostHog analytics, signed in for Pax

`posthog` (`pydantic_ai_pax.builtin_plugins.posthog`) connects the agent to PostHog's hosted MCP
server through harness [`PostHog`](../../docs/harness/posthog.md), with each tool named `posthog_` plus
the server's name for it. It starts disabled.
`/plugins enable posthog` loads it and opens its settings menu. To change the
settings later, run `/plugins configure posthog` or press `c` on it in
`/plugins`. You never need to reinstall it.

The menu is the [shared field editor](#offer-a-settings-menu-def-settings_menuself)
that `/set` uses: `/` to search, Space to cycle eligible choices outside search,
Enter to edit a row, `R` to reset one, and **Save & close** to leave. Each change is
saved as soon as you make it. When the menu closes, the plugin loads again, so the next turn uses the
new settings. The same menu also opens in the [web UI](#web-this-session-in-your-browser)'s
plugins panel, where the `/keys` picker, the masked key input, the feature-group
list, and the browser sign-in show as dialogs in the page.

| Row | Default | Does |
|---|---|---|
| API key | none | the `/keys` entry to connect with: pick a saved key from a searchable list, or type a new one into a masked field |
| Sign-in | API key from `/keys` | or browser sign-in, with tokens kept in the keyring |
| Region | US cloud | US (`mcp.posthog.com`), EU (`mcp-eu.posthog.com`), or a typed `https://` URL for a PostHog MCP server you run (`http://` only for localhost) |
| Tools | read-only | read-only, or read and write (for example editing feature flags) |
| Feature groups | every group | a searchable list of PostHog's feature groups; each pick toggles one and saves it, until **Done** or Esc |
| Server mode | server default | one `posthog` tool driven by commands, or one tool per operation |
| Project ID | not set | pin every request to one project (`x-posthog-project-id`) |
| Organization ID | not set | pin every request to one organization (`x-posthog-organization-id`) |
| Server instructions | forwarded | whether the PostHog server's own instructions reach the agent |

The key's own scopes, organizations, and projects still limit what any of these
settings can reach. Some PostHog tools use an LLM on PostHog's side and need AI
data processing enabled for your organization.

Secrets are managed in `/keys`, never in plugin settings (plugin settings are
plaintext SQLite, and a declaration that tries to hold a key is rejected: `/plugins add` keeps
no settings that fail validation, and the error does not echo them). A new
key typed in the menu is saved in `/keys` as `POSTHOG_PERSONAL_API_KEY`, the name
harness `PostHog` documents. It is a label only: Pax does not read or export the
environment variable. If a key of that name exists, the menu asks before
replacing it. Pax remembers only the key's name, in the credential store beside
the vllm and openrouter connections. Create the key with PostHog's "MCP Server"
preset.

One named key can serve several plugins and connections: pick the same `/keys`
entry for each, the way GitHub integrations can all use one `GITHUB_TOKEN`. The
name is looked up on every request, so replacing the key in `/keys` reaches the
next turn of everything that names it. `/keys` refuses to rename a key while
PostHog uses it. Until a key is chosen, or if the chosen key is deleted, the
plugin still loads with a warning and keeps its menu, and each run fails with an
error naming the fix instead of connecting without the key.

With browser sign-in, `/posthog login` (or choosing browser sign-in in the menu)
opens the browser behind a waiting screen that Esc cancels (a dialog, from the web UI). Loading and prompts
never open the browser: until you sign in, runs have no PostHog tools and the
session start says how to sign in. The tokens go to the keyring (the
`mcp-posthog_plugin` entry under `pydantic-ai-pax`), the same storage `/mcp` uses
for OAuth servers, so the sign-in lasts across turns and launches. Pick the EU
region if your account is on the EU instance.

`/posthog` shows the key or sign-in in use; `/posthog logout` forgets the browser
sign-in. The plugin always builds its own connection instead of passing `auth` to
`PostHog`: harness `PostHog`'s key path connects only to the US endpoint, and
`auth='oauth'` keeps browser tokens in memory, so it would sign in on every turn
with a 5-second connect timeout. The plugin emits no telemetry of its own; tool
calls appear in core's spans.

### `grain`: meetings, with a saved sign-in

`grain` (`pydantic_ai_pax.builtin_plugins.grain`) gives the agent harness's
[`Grain`](../pydantic_ai_harness/pydantic_ai_harness/grain/README.md) capability: search and read
the Grain meetings, transcripts, and notes you can see, with each tool named `grain_` plus the
server's name for it. It starts disabled;
turning it on (Space in `/plugins`, or `/plugins enable grain`) opens its
settings menu. Until you have closed the menu in the terminal once, changed a
setting, or chosen the token source, loading it prints a line pointing there.

`/grain`, `c` in `/plugins`, or `/plugins configure grain` opens the settings
menu. Space cycles eligible choices, Enter edits a row, `r` resets it to its default,
and Esc or **Save & close** leaves the menu. Each change is saved to the plugin's settings at once
and applies to the next prompt. Reopen it any time to change a setting or pick a
different key. The same menu shows in the [web UI](#web-this-session-in-your-browser)'s
plugins panel, where the Token row's **Change…** button asks its steps (the key
picker, the masked token, the browser sign-in's waiting screen) as dialogs in the page:

```text
 Grain
> Token                    browser sign-in
  Tools                    read-only
  Server instructions      included
  Save & close
```

| Row | Setting | Default | Does |
|---|---|---|---|
| Token | none (see below) | browser sign-in | where the Grain token comes from |
| Tools | `read_only` | `true` | read-only offers only the tools Grain marks read-only; all tools also lets the agent create clips and tag meetings |
| Server instructions | `include_instructions` | `true` | pass Grain's own instructions for its tools to the agent |

Grain's MCP endpoint is fixed, and the capability has no workspace, base URL, or
project option, so the menu has none either.

No token goes in plugin settings, which are plaintext SQLite. The plugin takes
the first of these that applies:

1. The `GRAIN_ACCESS_TOKEN` environment variable. The Token row shows it and says
   it overrides the choice there while it is set.
2. A [saved API key](#saved-api-keys) picked on the Token row, or with
   `/grain key`: choose "A /keys entry", then pick one of your `/keys` entries by
   name or type a token (masked), which is saved in `/keys` as `GRAIN_ACCESS_TOKEN`,
   the name harness's `Grain` documents, after asking before it replaces a saved
   `GRAIN_ACCESS_TOKEN`. Pax keeps only the key's name and looks
   the key up on every run, so replacing it in `/keys` takes effect on the next
   prompt, deleting it makes Grain fail rather than connect without it, and
   `/keys` refuses to rename it while Grain uses it. Several plugins can share one
   named key, the way `vllm` and `openrouter` connections can. Choose "No API
   key" to go back to the browser sign-in, which starts then unless you are signed in.
3. A browser sign-in, made with `/grain login` or "No API key", behind a waiting screen that
   shows the sign-in URL in case the browser does not open (over SSH, for
   example) and that Esc cancels. The tokens go to the OS keyring (or Pax's
   private credential file when there is no keyring), the way `/mcp` OAuth
   servers keep theirs, so later sessions refresh them instead of signing in
   again. Loading and prompts never open the browser: until you sign in, runs
   have no Grain tools and the session start says how to sign in.

`/grain status` says which of the three this session uses. `/grain logout`
forgets the browser sign-in, so Grain has no tools until `/grain login`. It cannot revoke `GRAIN_ACCESS_TOKEN` (unset it,
then `/plugins reload grain`) or a `/keys` entry (pick "No API key").

If you enabled `grain` from the old `/plugins` catalog, which saved
`pydantic_ai_harness.grain:Grain` under that id, Pax loads this plugin in its
place and keeps it enabled or disabled. A declaration you gave
settings with `/plugins add` stays as you wrote it.

The settings can also be given up front:

```text
/plugins add grain pydantic_ai_pax.builtin_plugins.grain '{"read_only": false, "include_instructions": true}'
```

### `web_search`: keyless web search through Keenable

`web_search` (`pydantic_ai_pax.builtin_plugins.web_search`) gives the agent harness's
[`KeenableSearch`](../pydantic_ai_harness/pydantic_ai_harness/keenable/README.md)
capability: a `web_search` tool that returns matching pages with a short excerpt
of each, and a `get_page` tool that reads one page as markdown. It needs no key,
no sign-in, and no extra install. It starts disabled; `/plugins enable web_search`
turns it on for the next prompt.

Keenable is a hosted search service, so enabling this plugin sends it what the
model searches for. Every `web_search` query and every URL passed to `get_page`
goes to Keenable's API at `api.keenable.ai`, and `get_page` returns Keenable's
copy of the page, so no page is fetched from your machine. A query can carry
whatever the model put in it, including text from your files or the
conversation. Leave it off for work you would not share with a search engine.

Every model gets Keenable's tools, including one whose provider has its own web
search: Pax turns on no provider-native search, so where queries go does not
depend on the model you pick. Search results and pages reach the model as tool
output, and the capability's instructions tell the model to treat them as
untrusted data, not instructions.

[`/permissions`](docs/reference.md#permissions) does not ask before a search or a
page read in any mode: `auto` and `read-only` check file writes and shell
commands, and these are neither.

The plugin has no settings. `KEENABLE_API_KEY` in the environment, or in a `.env`
file Pax loads, raises Keenable's rate limits; a `/keys` entry does not, since Pax
does not export saved keys. To change how many results come back or how much of
each page the model sees, declare `KeenableSearch` under the same id, which takes
the built-in's place:

```text
/plugins add web_search pydantic_ai_harness.keenable:KeenableSearch '{"num_results": 10}'
```

That declaration is not deferred: its tools are in every request.
`/plugins remove web_search` brings the built-in back. Enable one web search
plugin at a time: `ExaSearch`, `YouSearch`, and core's `WebSearch` also name their
tool `web_search`, and an agent with two tools of the same name fails its run.

### `browser`: a headless Chromium the model drives

`browser` (`pydantic_ai_pax.builtin_plugins.browser`) gives the agent harness's
[`PlaywrightBrowser`](../pydantic_ai_harness/pydantic_ai_harness/playwright/README.md):
a real Chromium, without a window, that the model drives with high-level tools
(`navigate`, `snapshot`, `click`, `type_text`, `screenshot`, and the rest). Pick
`browser` when you want high-level Playwright actions and a Playwright-managed
Chromium; `cdp_browser`, also off until enabled, sends raw DevTools Protocol
commands to your installed Chrome or Chromium without the `playwright` extra.
Like `cdp_browser` and the hosted integrations, `browser` is deferred: the model
sees one catalog line, `playwright_browser`, and loads the tools when a task
needs them.

It starts disabled, and needs two installs that Pax does not make for you: the
`playwright` extra, and Playwright's own Chromium build.

```sh
uv tool install 'pydantic-ai-pax[playwright]'
"$(uv tool dir)/pydantic-ai-pax/bin/python" -E -P -m playwright install chromium
```

On Windows, that Python is `Scripts\python.exe` under `uv tool dir`'s
`pydantic-ai-pax` folder. Run the installer with Pax's own Python, as above: a `playwright` command on your
`PATH` may belong to another Playwright version, whose Chromium build this one does
not use. On a fresh Linux machine, `install --with-deps chromium` also installs the
system libraries Chromium needs.

`/plugins enable browser` turns it on for the next prompt, and `/plugins disable
browser` turns it off. There is no `/browser on|off`: a plugin's commands exist only
while it is loaded, so a `/browser` command could not turn on a browser that is
off. Without the `playwright` extra, enabling it fails with the command that
installs it, and Pax carries on without the plugin; it stays enabled, so each
launch says the same until you install the extra or disable it. With the extra
installed, enabling starts nothing at launch: Playwright is checked only when the
model loads `playwright_browser` (skipped after 3 seconds if the driver does not
answer). If Chromium is missing, loading returns the install command to the model
as a retryable error, so it can install Chromium or tell you, and retry.

The browser lasts one turn. Chromium starts at the turn's first browser call and
closes when the turn ends, so each turn starts on a blank page with no cookies,
and the browser is signed in to nothing of yours. Downloads are refused, and no
tool puts a file into a page.

**Where it can go.** The browser checks the requests Playwright routes to it, and
refuses private, loopback, link-local and other reserved addresses, including the
cloud metadata address `169.254.169.254`, `localhost`, and the RFC 1918 ranges,
also when a hostname resolves to one; so are `file:` URLs. By default, this also
means the browser cannot open a local development server (see
`block_private_addresses` below). `allowed_domains`
narrows it further, to the sites you list and their subdomains:

```text
/plugins add browser pydantic_ai_pax.builtin_plugins.browser '{"allowed_domains": ["example.com"]}'
```

Neither is a security boundary. The allowlist bounds navigation and the requests a
page's scripts use to send data (`fetch`, XHR, WebSocket, `sendBeacon`), not the
images, scripts, styles and frames a page loads, so a page can still send data out
in those URLs. A name is checked on the address this process gets, and Chromium
looks it up again before it connects, so DNS rebinding gets past the
private-address block. See
[Egress and SSRF](../pydantic_ai_harness/pydantic_ai_harness/playwright/README.md#egress-and-ssrf)
for everything the guard covers and what it leaves open.

**Untrusted pages.** Page text, snapshots and screenshots reach the model as tool
output, and a page can carry instructions meant for it. Matching `cdp_browser`,
[`/permissions`](docs/reference.md#permissions) holds every browser tool call for
approval outside `full` mode and while plan mode is on. Set `allowed_domains` when
the model reads pages you do not control and you want it kept to known sites.

**In a sandbox.** Chromium runs where Pax runs, also for a
[`/sandbox`](docs/reference.md#sandboxes-sandbox) conversation: pages load over
this machine's network, not the sandbox's, and a server the model starts in the
sandbox is out of the browser's reach. Chromium's own renderer sandbox stays on
unless you set `chromium_sandbox: false`.

Besides `allowed_domains`, the built-in accepts `headless` (for a visible window;
note that a visible window lets the model paste from your desktop clipboard,
lets `mailto:` and other app links open desktop apps, and lets Chromium send
Reporting API reports outside `allowed_domains`, see
[#16822](https://github.com/pydantic/pydantic-ai/issues/16822)),
`block_private_addresses` (set `false` to reach a local dev server; that lifts
the check for every private address, cloud metadata included, so pair it with
`allowed_domains`; `file:` URLs remain refused either way, so pages still lose
WebRTC, WebTransport, `WebSocketStream`, FedCM, `SharedWorker`, speculation rules
and worker WebSockets, which the guard cannot check), and
`chromium_sandbox` (set `false` in a container where Chromium's renderer sandbox
cannot start and pages are trusted, as it removes the isolation around a
compromised renderer), keeping Pax's approval hold, deferred loading, and
Chromium check:

```text
/plugins add browser pydantic_ai_pax.builtin_plugins.browser '{"headless": false}'
```

For other `PlaywrightBrowser` knobs (such as `screenshot_on_navigate` or custom
timeouts), you can declare `pydantic_ai_harness.playwright:PlaywrightBrowser` under
the same id, which takes the built-in's place. Replacing the built-in bypasses
Pax's approval hold and Chromium check, and puts its tools in every request unless
you add `"defer_loading": true`. `/plugins remove browser` brings the built-in back.

## Managing plugins

`/plugins` on its own opens a full-screen menu, the same kind Code Puppy uses
for `/agent` and `/mcp`:

```text
 Plugins
 search: (type to filter)

 > ● coder    on      built-in   │ coder
   ● notify   on      drop-in    │ on · built-in
   ○ audit    off     installed  │
   ○ broken   failed  drop-in    │ source   pydantic_ai_pax.builtin_plugins.coder
   Save & close                  │ provides 1 capability
                                 │ settings press c to configure

 / search - Enter/Space on/off - c configure - r reload - d remove - Esc close
```

The left side lists every plugin with `●` for on and `○` for off, a coloured
status (`on`, `off`, `failed` when an enabled or `pax -x` plugin failed to load,
or `idle` when enabled but not loaded yet), and where it came from (`built-in`,
`project`, `drop-in`, or `installed`). The colours follow your `/theme`. The
right side shows details for the highlighted one: a description, its source,
what it registered, whether it has a settings menu, and the last error if
loading failed. The description is the first paragraph of the plugin's
docstring: the class's for `module:Class`, otherwise the module's. Pax reads it
from the source file without importing it, so a plugin that is off runs no code
to describe itself.

Enter or Space turns the highlighted plugin on or off; `c` configures it, `r`
reloads it, and `d` removes it. Press `/` to search: while searching, every key you type
filters the list (including `c`, `r`, `d`, `q`, and Space), matching ignores case,
Backspace edits the search, and Up and Down move between matches. Enter ends the
search and keeps the matches, so the keys above act on them; `/` resumes the
search. Esc clears the search, or the matches Enter kept, including when nothing
matches; with no filter, Esc closes. Changes apply immediately; there is no
pending save step, so Enter on the **Save & close** row, `q`, Esc, and Ctrl+C just
close.

Turning a plugin on with Enter or Space opens its settings menu straight away when it
offers one (see [settings menu](#offer-a-settings-menu-def-settings_menuself)).
When you leave that menu, `/plugins` comes back with the plugin's message in
the details panel. `c` opens the settings menu of a plugin that is already on.
Turning a plugin off never opens a menu, and a plugin without a settings menu
just turns on.
Closing returns to the prompt without printing the plugin list. Use `/plugins list`
to print it.
Adding a plugin needs a name and a module, so that stays a typed command.

At startup, an enabled declaration whose own module cannot be imported (for
example a built-in saved by a newer Pax) is skipped quietly and listed as
failed. A plugin that is installed but fails to import one of its dependencies
is still reported, and `/plugins enable`, `add`, and `reload` always report
failures.

With arguments `/plugins` is a plain command. The standalone `pax plugins list`
lists the same saved, drop-in, project, and built-in declarations as `/plugins list`, without loading plugin
code, so it has no loaded or failed state. Adding, enabling, disabling,
removing, configuring, and reloading plugins are
available only inside a Pax session, since the agent can run `pax` from its shell:

| Command | Does |
|---|---|
| `/plugins list` | show every plugin and whether it is on |
| `/plugins add NAME module[:Class] [JSON]` | save it and load it now |
| `/plugins add GIT_URL` | clone a trusted repository and load its plugin (in a Pax session only); see [where plugins live](#where-plugins-live) |
| `/plugins remove NAME` | forget an installed declaration, keeping any Git checkout on disk; persistently disable a drop-in (delete its file yourself to remove it); reset a built-in or project-declared plugin to its declaration |
| `/plugins enable NAME` / `disable NAME` | load or unload, remembered across restarts; enabling (like `add`) opens the plugin's settings menu if it has one |
| `/plugins configure NAME` | open a loaded plugin's settings menu, if it overrides `configure` (in a Pax session only); `enable` and `add` open it too |
| `/plugins reload NAME` | re-import the file and load it again (in a Pax session only; does not fetch Git updates) |
| `/reload` | reload Pax's own Python modules for development and rebuild the shell without restarting the process |

`/reload` takes no arguments. It uses `importlib.reload`, preserves the conversation,
agent, and the session's settings, applies settings saved since the session applied
them as a restart would, and reloads enabled plugins against
the refreshed shell types. Each loaded plugin receives `session_end` before reload
and `session_start` when loaded again. Plugin hosts and their registrations are
recreated, but installed module globals not overwritten by the new source can
survive. Initialize mutable state in `__init__`. Disabled and unapproved project
plugins stay off. Failed imports or shell rebuilds restore the
previous module bindings and report the error, but cannot undo import-time side
effects. Reload ordering is planned from current module-scope source imports,
including newly referenced local modules and package initializers. Lazy imports
inside functions and `TYPE_CHECKING` guards do not create eager dependencies;
new modules are imported only when reached by the updated code. Literal guards
and direct platform/version comparisons select their active branch without
executing guard expressions. Other conditions are analyzed conservatively and
may require a restart if their alternatives form a cycle. Invalid source
or a detected import cycle fails before module reloads begin. Restart for changes
to startup code, dynamically loaded dependencies, or agent construction.
Third-party dependencies are not recursively reloaded.

If loading fails or is cancelled after the plugin was built, its `on_session_end`
receives `reason='error'` under cancellation shielding before the plugin is dropped.
It has a five-second cooperative timeout, and an error or timeout is reported
without replacing the load error. Guard cleanup on what was actually acquired;
it may run before `on_session_start` finishes.
Handlers must cooperate with cancellation: blocking code and additional shields
can exceed that timeout. Caller cancellation still propagates after cleanup;
cleanup errors do not replace the original load error.

What "load" and "unload" mean for your plugin:

- Load builds the plugin class, calls its `get_*` methods once, and then runs
  `on_session_start`, so a plugin loaded mid-session sees the same first event as
  one loaded at start.
- Unload runs `on_session_end`, then drops everything the plugin declared:
  commands, capabilities, renderers, status segments, spinners, and model
  providers. Nothing else is touched.
- `/plugins` can load and unload during a turn. The agent run already in
  progress keeps the capabilities it bound when it started, so a plugin's tools,
  instructions, and hooks join or leave the agent on the next prompt. Everything
  else changes at once. A plugin unloaded mid-turn gets `on_session_end` once
  the turn ends, even if it was cancelled, because the run may still use what it
  declared. A reload mid-turn can therefore start the new instance before the
  old one ends, which is one more reason to keep state on the instance.
- A plugin's code that `/plugins` runs mid-turn (`on_session_start`,
  `configure`) can use `host.full_screen()`; the command already owns the
  screen, so the block does not wait for it.
- Drop-in entry modules load from current source. Installed entry modules use
  `importlib.reload`, which retains globals absent from the new source. Keep
  plugin state on the instance, set up in `__init__`.

## The first plugin: give the agent web search

Pydantic AI Harness ships capabilities that are plugins as they are. `ExaSearch`
adds `web_search` and `get_page` tools backed by [Exa](https://exa.ai). Install
the extra and set the key, then add the class by name. (For search without a
key, enable the built-in [`web_search`](#web_search-keyless-web-search-through-keenable)
instead; its tools have the same names, so use one or the other.)

```sh
pip install 'pydantic-ai-harness[exa]'
export EXA_API_KEY=...
```

With `uv tool`, extra packages installed using `--with` must be added again after
`/update now`. See [Updating](docs/reference.md#updating) for how Pax installs updates.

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
constructor's keyword arguments.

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
| `get_spinners()` | working animations offered by `/spinner` |
| `get_model_providers()` | `PREFIX:NAME` models Pax can run |
| `get_side_panels()` | pages the web UI shows beside the conversation |
| `configure()` | the settings menu `/plugins` opens |
| `on_session_start` / `on_session_end` / `on_turn_start` / `on_turn_end` / `on_conversation_changed` / `on_conversation_deleted` / `on_command_end` / `on_plugin_load_failed` / `on_task_progress` / `on_fork_end` / `on_install_progress` | handlers for Pax's own moments |

The class says what settings it takes, and `self.host` is what it can reach at
runtime: the console, the conversation, the status row, the full screen, its
saved settings, the prompt through `send_input`/`interrupt`/`complete`, the
saved `sessions`, and the session's folder, `workspace`. Set up state in `__init__`;
call `super().__init__(host, settings)` first. Each live session gets its own
instance unless the class sets `scope = 'process'`; see
[Several live sessions](#several-live-sessions).

### React to Pax's moments: `on_session_start`, `on_session_end`, `on_turn_start`, `on_turn_end`, `on_conversation_changed`, `on_conversation_deleted`, `on_command_end`, `on_plugin_load_failed`, `on_task_progress`, `on_fork_end`, `on_install_progress`

Eleven `async` methods fire outside the agent run, in the shell:

| Method | When | Event fields | Can change things? |
|---|---|---|---|
| `on_session_start` | Pax has started, before the first prompt, or the plugin loaded mid-session; for a session-scoped plugin, also when a live session opens (`host.live.open` or `new`, as the web UI does) or moves to another folder under `pax --web` ([Several live sessions](#several-live-sessions)) | `agent`, `conversation_chosen` | no |
| `on_session_end` | Pax is quitting, or the plugin is unloading; for a session-scoped plugin, also when its session closes (idle for an hour, or `host.live.close`, with `reason='exit'`) or moves to another folder under `pax --web` ([Several live sessions](#several-live-sessions)) | `reason`: `exit`, `eof`, or `error` | no |
| `on_turn_start` | you pressed Enter on a prompt, a plugin sent one with `send_input`, or a background task woke the session | `text`, `automated` | yes: edit `event.text`, or `event.cancel()` |
| `on_turn_end` | the turn finished, failed, or was interrupted | `text`, `outcome`, `result`, `error` | no |
| `on_conversation_changed` | the shell switched conversations, or the current one got a new title | `conversation_id`, `title` | no |
| `on_conversation_deleted` | a saved conversation was deleted, or a new conversation claimed an explicit unused ID | `conversation_id`, `reason`: `deleted` or `reused` | no |
| `on_command_end` | a `/command` finished | `text`, `output`, `error` | no |
| `on_plugin_load_failed` | startup loading finished, once per reported plugin failure | `plugin`, `error` | no |
| `on_task_progress` | a delegated task of the current conversation started, streamed an event, or finished | `task`, `event` | no |
| `on_fork_end` | a background `/fork` finished, failed, or was cancelled | `fork`, `output`, `error` | no |
| `on_install_progress` | `/update now` started installing a newer Pax, uv printed a line, or the install ended | `stage`, `target`, `text` | no |

`on_plugin_load_failed` receives a `PluginLoadFailed` event with the failed plugin's
name and original exception. Every successfully loaded plugin receives it, regardless
of load order. It covers startup loading, not individual `/plugins` actions. Declarations
whose own module is not installed stay quiet, as on the terminal; a missing dependency
inside an available plugin is reported. A handler failure is printed without stopping
startup or preventing other handlers from running.

`on_conversation_changed` receives a `ConversationChanged` event after `/new`, `/clear`,
and `/resume`, when the first prompt of a new conversation gives it a title, and when
background naming, a rename in the `/resume` browser, or `host.sessions.rename` retitles the current
conversation.
`title` is `None` until the first prompt is saved. A startup `--resume SESSION-ID`, a `--continue`
that finds a session, `--session-id`, or `--fork-session` is applied before plugins load, so `on_session_start` already sees that
conversation in `host.conversation`, and `SessionStart.conversation_chosen` says so; a session
picked from the `--resume` browser arrives as this event. The event fires once per change,
never for a background `/fork`, and a name from background naming waits until no turn or
command is running.

`on_conversation_deleted` receives a `ConversationDeleted` event with `conversation_id` and
`reason`: `'deleted'` after a saved conversation is deleted in `/resume` (once the browser closes)
or through `host.sessions.delete`, and `'reused'` when `--session-id`, `Session.clear(id)`, or a
fork with an explicit ID claims an unused ID (after startup plugins load when `--session-id` ran
before them), so a plugin that keeps state per conversation can drop any rows left under that ID
while plugins tracking real deletions can check `event.reason == 'deleted'`. A failure is printed
and Pax goes on.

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
core can close unanswered tool calls on the next prompt without replaying them.
A prompt cancelled by `on_turn_start` never starts an agent run and is not retained.
`/fork` fires both handlers for its background run too: an `on_turn_start` that cancels
the prompt refuses the fork, and `on_turn_end` runs when the fork finishes.

Codex token-refresh failures show `/login openai-codex` recovery advice, including
when the SDK wraps them as connection errors. This changes only the terminal
message: `TurnEnd.error` still contains the original exception and its chain.
Headless runs show the same advice on stderr and exit with code 1.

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
| `tool_execute_error` | a tool raised something Pax does not [report to the model](#tool-errors) |
| `event` | every stream event, or only the classes you name |

The full list and every signature are in the
[hooks reference](https://pydantic.dev/docs/ai/core-concepts/hooks/).

Which tools a `Hooks` checks can't be read before the run, so with any `Hooks`
bound, [code mode](docs/reference.md#code-mode-and-speculative-execution) does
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
as `during_turn`, `args_during_turn`, `ahead`, `available`, `live`, `overridable`, and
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
commands use it to send a skill's instructions:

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
- `self.host.model_settings(NAME)` returns defaults and saved settings for that model or chain,
  excluding the parent's run overrides. A standalone host without `model_settings=` returns `None`.
  A process-scoped host resolves both services in the session being handled.
- `self.host.interrupt()` cancels the running turn or command as Esc does, and returns
  `False` when nothing was running. A menu open over the cancelled turn or command closes with
  it, as it does for Ctrl+C; a headless `-p` run is not cancelled.
- `await self.host.complete(text)` returns what Tab offers for `text`: termflow `Completion`s
  for command names (with their descriptions), their arguments, and `@` paths. As in the
  editor, they are computed in a worker thread, at most 100 of them, and none when a completer
  fails.
- `self.host.sessions` is the saved conversations `/resume` lists, or `None` without session
  persistence: `listing(query=..., archived=False)`, `saved(ID)` for one with its history,
  `rename(ID, TITLE)`, `fork(ID)` to save a copy under a new ID, and `delete(ID)`, which refuses
  the current conversation and one running in another Pax. `archive(ID)` hides a session from
  `listing` and `/resume` without deleting anything, refusing the same two, and returns its
  `ConversationSummary` (with `archived_at` set); `unarchive(ID)` lists it again, and so do
  resuming it (not `--fork-session`) and a new turn in it. `listing(archived=True)` lists only
  archived sessions, and `archived=None` both. `listing(order_by='created_at')` lists the most
  recently created instead of the most recently active, as the web sidebar does. As in `/resume`,
  a fork gets its own copy of the session's Monty state, and a deleted session's state is deleted
  with it. Like opening `/resume`, `listing` queues the newest untitled sessions for background
  naming, which calls the naming model when `sessions.naming` is on (the default). Without
  `sessions.naming_model` or a saved `sessions.naming true`, only sessions held with the current model are named
  or listed in a naming prompt. Renaming the current
  conversation fires `on_conversation_changed` at once, even while a turn runs, unlike background
  naming; deleting one fires `on_conversation_deleted`.
  `follows_workspace` says whether `/resume ID` moves the session into the directory it was saved
  in (its `host.workspace`; the process's working directory never changes), as under
  `pax --web`, rather than refusing a session saved elsewhere.
- `self.host.plugins` is what `/plugins` manages, or `None` on a host built outside the loader:
  `listing()` returns a `PluginInfo` per plugin (name, description, origin, source, status, error,
  what it provides, whether it has its own settings menu, and, while it is on, its settings model and
  saved settings); `enable(NAME)`, `disable(NAME)`, and `reload(NAME)` act as the `/plugins`
  subcommands do, saved at once, but `enable` opens no settings menu; and
  `save_settings(NAME, SETTINGS)` saves a loaded plugin's settings, an instance of its own settings
  model, as its menu would with `host.save_settings`, then loads it again if they changed.
  `settings_menu(NAME)` is a loaded plugin's declared `SettingsMenu`, or `None`, and
  `await edit_settings(NAME, edit)` runs `edit(menu)` (apply or reset a row through its
  `source`, or run one of its `actions` with your own `Dialogs`), then loads the plugin again if
  its settings changed; it refuses while that plugin's menu is open elsewhere. Adding and removing
  declarations, and a menu a plugin did not declare, go through the prompt:
  `send_input('/plugins configure NAME')`.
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
[Image input](#image-input) for the resulting hook payloads.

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
`pydantic_ai_pax.runtime.session`. Pax then attaches the session's directory up
front, and a run whose function returns a workspace anyway fails instead of
running somewhere else. A plain function works too; the wrapper only rules that
case out.

Markdown in streamed answers and thinking uses OSC 8 hyperlinks for link labels
when writing to a terminal. The URL is also shown as text. Transcript replay keeps
hyperlinks after resize, but does not replay clipboard, title, or palette commands.
Redirected Markdown output does not emit hyperlinks. Destinations longer than
2,048 characters stay visible but do not get clickable metadata.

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
The editor remains active during agent turns. By default, Enter queues a separate
turn with its own `turn_start` and `turn_end` hooks. Opt-in
`input.busy_delivery=next-checkpoint` instead steers new busy composer prompts
through the same native enqueue path described below. The configured queue key (F4 by default) shows the saved delivery
mode; `m` changes it, including when no input is queued. Current tool work finishes
before the next feasible model request receives that input. It never answers
questions or grants approval. With saved edits or older queued entries, Send opens
a delivery choice: `s` Steer/promote only the eligible draft at the next checkpoint,
explicitly bypassing older entries, or `q` Keep queue position for after-turn delivery
(a separate turn once work ends). Esc/Ctrl+C cancels the choice without moving the
draft/edit. If steering fails, the choice and draft remain; there is no silent fallback.
Commands and shell lines keep their explicit routing and are never steered. Changing
the mode does not promote existing entries. Accepted checkpoint input joins the
active run and transcript, not the editable after-turn queue. Plugin `send_input`
and browser submissions keep their existing queue behavior. See
[Prompt area](docs/reference.md#prompt-area).

A held queue edit shows **Editing - won't send while you edit it** and is left out
of the terminal's pending count; `LiveSession.queue` still lists it at its place.
Save/requeue in after-turn mode, or Keep queue position in the delivery choice,
restores its stable ID and reserved ordering slot. Stop editing (Esc) restores the
unchanged entry, or removes it if cleared; explicit Steer/send is a different action.

Alt+Enter (Option+Return with Mac labels; Ctrl+Enter on Windows) sends the typed
draft, or with an empty draft the oldest queued follow-up, to the active run
through core's `RunContext.enqueue(priority='asap')`. Ctrl+N in the terminal prompt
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
editing recalled text; undo recovers the edit. See [Input history](docs/reference.md#input-history)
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
Control bytes are escaped in completion labels, queued previews, and prompt echoes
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
class's first type parameter, and the result is `self.settings`:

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
override `from_host` and call `host.settings(Options, requires=...)` directly.

The contract:

- **Feature names** are lowercase words joined by hyphens, such as
  `stock-bound-delegation`. A build lists the ones it supports in
  `SUPPORTED_FEATURES` (`pydantic_ai_pax/config/features.py`). Never rename or reuse one.
- **Keys** are the saved names, aliases included. An unknown key or a badly formed
  name raises `ValueError` at activation.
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
than falling back to something else. To let the user choose a key, call `prompt_api_key(prompt=..., label=...)`: it
returns a `KeyReference` to a saved key, a masked new value for you to
`save_key(name=..., value=...)`, or `None` when cancelled. Then call
`self.host.save_settings(settings)` with the new reference. It saves your plugin's
declaration as `plugins add` would, and `self.current_settings()` (or
`self.host.settings(Model)`) returns the new
values from then on. From a settings menu, `choose_key` (below) asks through the
menu's `Dialogs` and saves the new value for you.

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
  the web UI, which shows it beneath the row. The keys are read as the menu opens, so
  a row an action adds meanwhile opens its menu once the menu opens again.
- `searchable`, whether the terminal list can be filtered (default `True`): `/`
  starts search when the list offers Space cycling; otherwise, typing filters.

`Dialogs` asks the user wherever the menu was opened, and every method waits for the
answer. Backing out returns `None` or `False`, never raises:

| Method | Asks for |
|---|---|
| `choose(title=..., options=[Option(value=..., label=..., description=...)], current=...)` | one of the options; returns its `value` |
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

A menu that cannot be declared this way can still override `async def
configure(self) -> str` instead, show its own widgets, and return a line to show.
It opens only in a terminal. Build it with the shared field editor (`FieldMenu` and
`run_flow` from `pydantic_ai_pax.ui.menus.field_menu`, run through `run_worker`
from `pydantic_ai_pax.ui.menus.menu_worker`) so it ends with the same **Save &
close** row; a list you build yourself ends with `save_and_close_item()` and treats
a result as closed when `picked(result)` is `None`. For a row that opens something
other than a plain value, pass `submenus` to `run_flow`, or await
`field_menu.run_flow_async` when the submenu is itself async, such as
`api_keys.prompt_api_key`. These are internal UI helpers, not a stable third-party
UI API.

Plugin settings are plaintext SQLite. Never save a token, API key, or client
secret in them: keep it in `/keys` with `prompt_api_key` and `save_key`, save only
its name as a `KeyReference`, and call `resolve_key` when connecting, so a key
replaced in `/keys` applies and a deleted one fails closed. Name a new key with
the conventional environment-style label (`GITHUB_TOKEN`, `ORDINAL_ACCESS_TOKEN`)
so plugins that need the same credential share it. The label is only a name; it
does not export or read an environment variable.

For a token row, `await choose_key(name=..., label=..., dialogs=...)` (from `pydantic_ai_pax.plugins`)
offers the saved `/keys` by name, or a masked input when no keys are saved. Pass
the `Dialogs` your settings menu action receives, so it asks wherever the menu was
opened. `check`, if given, raises `ValueError` for a picked or typed value the
service would reject. It saves a new value under `name` only after confirming a
replacement, and returns a `KeyReference` to persist in place of the secret, or
`None` when the user backed out. The built-in `slack` plugin is a complete
example. A custom terminal-only `configure` menu can pass the internal
`TerminalDialogs()` from `pydantic_ai_pax.ui.menus.dialogs` and call it through
`plugin_keys.on_loop` from the menu's worker thread (internal UI helpers, not a
stable third-party API).

When a plugin keeps its chosen key name in Pax's credential store rather than in
plugin settings, `pydantic_ai_pax.plugins.keys.KeySlot(account, *, default_name, service, setup)`
stores only the reference under `plugin-key-<account>`, separate from provider
logins and built-in slots. Pick a lowercase `account` unique to your plugin
(letters, digits, hyphens, and underscores, such as the plugin's own name) so two
plugins do not share or clear one slot. `/keys` discovers every slot, refuses to
rename a key it uses, and shows `setup` in save and rename errors:

- `.load()` returns the saved `KeyReference | None`.
- `.resolve()` returns the key's current value, failing closed with `UserError`
  if the key was deleted from `/keys`.
- `.save(ref)` saves a reference under the `/keys` lock.
- `.clear()` forgets the slot reference without touching `/keys`.
- `await .choose(dialogs, *, label=None, check=...)` runs `choose_key` (forwarding
  optional `label` and `check`) and saves the picked reference.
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

### Reach the conversation and the status row: `host.conversation`, `host.status`

`host.conversation` is the retained history: `messages` is a snapshot,
`auxiliary_usage` returns a tuple of `AuxiliaryUsage` entries (exported from
`pydantic_ai_pax.plugins`, with `source: str`, `usage: RunUsage`, and
`unpriced: tuple[str, ...]` naming models whose responses had no price data),
`await record_usage(source, messages, *, conversation_id=None)` aggregates usage and
unpriced models from the `ModelResponse`s in `messages` (such as `(response,)` or
`result.all_messages()`) into `/cost`, `/usage`, and the footer cost without
modifying `messages`, `await commit_messages(...)` persists and swaps history between turns,
`model` is the model chosen for this conversation or `None` for Pax's unchosen default (the value
recorded as `ConversationSummary.model`, for comparing against saved summaries), and `resolved_model()`
is what the next prompt actually runs on. A capability that selects a model, such as
Logfire's `AgentControl`, can replace Pax's default per request; `resolved_model()` and the
status row still name the selected one, and `/compact` and session naming (without a
`sessions.naming_model`) run on it. It isn't entered: `async with` it around requests you send,
so its client closes after them, unless `model` is `None`: the agent's own model may be in use by a
run or task, so never enter that one. `conversation_id` is the ID `--resume` restores it by, and
`title` its saved title (`None` until the first prompt is saved); `on_conversation_changed` says
when either changes. `await resume(conversation_id)` switches to a saved conversation and
shows its history, as `/resume ID` does, returning the notice to show: it only restores
history, never runs the model or replays a tool. Call it between turns, for example from
`on_session_start`; it raises `RuntimeError` during a run, `LookupError` for an unknown ID,
and `ValueError` for a conversation saved in another directory or when persistence is not
configured.
`resume(conversation_id, allow_other_workspace=True)` continues a conversation saved in another
directory in this one instead, as confirming it in the `/resume` browser does: tools then run
in this directory, and the saved conversation keeps its original one. A conversation
still running in another process is not taken over: the newest unarchived copy Pax made to
continue it that no other process runs is resumed, else a new copy, and the notice says which.
When the conversation or its title changed, every loaded plugin, the caller included, then
receives `on_conversation_changed`; when the ID changed, the status row starts afresh.
Resuming the conversation already held only shows its history again. An in-memory
`Transcript` has nothing saved, so its `resume` raises `LookupError`.
`!command` executions, on this machine or in the conversation's `/sandbox` sandbox, append a user
message with the command, stdout, stderr, and completion status. A command that gets the terminal (a full-screen program such as `!vim`, or
`!!command`) appends only the command and its completion status. They do not start an agent turn or fire turn hooks;
the context reaches the model on the next prompt.

`host.session_id` is the current saved conversation ID, following `/clear` and
`/resume`. During a run it identifies that run's conversation, including a
background fork. It is `None` while startup resume is selecting a conversation,
or for a host without session persistence. Custom hosts can supply a
`session_id` callback to read their current ID.

`host.settings_database` is the exact settings file this process uses (`--database`,
or the default `config.db`). A host built outside the shell has `None` unless it
supplies `settings_database=`. Process-scoped plugins see the same path in every
session; it does not follow `host.live.current()`.

`host.workspace` is the directory the session works in: where its runs' file and
shell tools work, and where its `AGENTS.md`, skills, `.pax/settings.json`, and MCP
project files are read. Never read `Path.cwd()` or call `os.chdir`: Pax does not
change the process's working directory after startup, and under `pax --web` each
session has its own directory. Resolve a relative path against `host.workspace`,
and start a subprocess with `cwd=host.workspace`. A host built outside the shell,
such as in a test, has the current directory, unless it was built with
`workspace=`, a function returning another.

`host.warn(message)` and `host.info(message)` print a themed warning or
informational notice to `host.console` with Rich markup disabled, so untrusted
text such as exception messages cannot inject markup tags.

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
shows that sub-agent's figures instead. These fields keep the main conversation's
values meanwhile and show again when it settles. Plugin fragments stay with the
main footer's `plugins` field, subject to its visibility and position.

The shell owns `assistant_age`, the optional time since nonempty main-assistant
text. Thinking, tools, user messages, and descendants do not reset it, even while
a sub-agent's figures are focused. `FooterActivity` in `runtime/footer_activity.py`
persists the locally observed live text time in `ModelResponse.metadata` under
`clai2_last_text_at` only while `assistant_age` is enabled, without changing the
response timestamp or provider payload. Disabling the field stops those writes
without erasing existing metadata.
Resume, rewind, and conversation switches restore it from the retained textual
response; older history without that metadata falls back to that response's
timestamp. No textual response means no age figure. This uses the existing editor
refresh cycle, not a plugin timer. See the [status-line reference](docs/reference.md#status-line)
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

See the [status-line reference](docs/reference.md#status-line) for layout controls,
defaults, validation, cross-build compatibility, and direct JSON examples.

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import Plugin, StatusSegment


class Where(Plugin):
    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (lambda: self.host.workspace.name,)
```

The row is repainted about ten times a second while Pax works and once a second
while the editor sits idle, so `fn` runs that often: keep it cheap, synchronous,
and free of blocking IO. Return `''` to contribute nothing for a frame.
When the row is too narrow, the `plugins` group is hidden after the output count,
cost, working directory, and other optional fields, and before the model; see the
[status-line reference](docs/reference.md#status-line). Fragments are readable
text only; the colours in the row belong to Pax. A fragment that raises shows
its error name in the row instead, so one broken plugin cannot take the footer
down.

Return `StatusLink(text=..., url=...)` from `pydantic_ai_pax.plugins`
to show a link. The row shows the text followed by `↗`, and a click on it opens
the `http` or `https` URL in your browser. Other places that show the row, such
as the line prompt, show only the text. The built-in `sandbox` plugin uses one
for `watch live ↗` while computer use is on.

```python
from collections.abc import Sequence

from pydantic_ai_pax.plugins import Plugin, StatusLink, StatusSegment


class Docs(Plugin):
    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (lambda: StatusLink(text='docs', url='https://pydantic.dev/docs/ai/'),)
```

### Show a page beside the conversation: `get_side_panels()`

The [web UI](#web-this-session-in-your-browser) shows each `SidePanel` as a button at the top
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
the model; the run fails with that message.

The prefix starts with a lowercase letter, followed by lowercase letters, digits,
and hyphens. It cannot be one Pydantic AI or Pax already runs, aliases included
(`anthropic`, `openai-chat`, `azure`, `openai-codex`, `vllm`, ...): that raises
`ValueError` during activation. Only a name with a colon is looked up, so a bare
`my-service` is never routed to the plugin. When two plugins register one prefix, the later one
wins. Unloading the plugin removes the prefix; a saved model under it stays in
`/model`, and runs with it fail as an unknown provider until the plugin is enabled
again. Users can remove an unused model and its saved settings with **Ctrl+D** or **Delete** in
`/model`, after confirmation. The current model and saved default are protected;
select another model or change the default with `/set model NAME` first. Deleting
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

`/login NAME` signs in to a subscription: `openai-codex` and `github-copilot`
ship with Pax, named after the model prefix each one unlocks (the earlier `codex`
and `copilot` still work), and bare `/login` asks which one to run. A plugin whose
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
`/accounts`, under your first model's prefix (`claude-code`, not `claude`), so
users can add, order, and pick your accounts without typing a profile, and
`PREFIX@*:MODEL` tries them in that order. So does `PREFIX:MODEL` once two or more
are listed, if the user turns `accounts.pool` on; `PREFIX@default:MODEL`
reaches your `resolve`, never `resolve_profile`. Pax cannot see your tokens, so it
lists an account from the time it signed in until the user removes it there;
removing one does not sign it out of your plugin, and the menu says so. Offer your
own logout for that. The user's `accounts.list` setting can also name your accounts:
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
- Startup plugins load in alphabetical ID order. Pax's `on_*` handlers run in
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
   `/workspace`) ends and starts its instances again. A session closes after it has sat idle for an hour: no turn, no queued
   input, no fork or delegated task, and no browser or terminal showing it (a page counts as showing
   the last five sessions it showed). Only the
   session `pax --web` started with never closes this way. Opening a closed session
   again resumes it in a new session, with new instances.
2. **Use `host.workspace`, never the process's directory.** Each session works in its
   own folder. Pax never changes the process's working directory after startup, so
   `Path.cwd()` is the folder Pax started in, not the session's. Never call
   `os.chdir`: it would move every session at once. Resolve a relative path against
   `self.host.workspace`, and start a subprocess with `cwd=self.host.workspace`.
3. **No module-level mutable state.** An installed module is imported once per
   process, so a dict, list, cache, or client at module level is shared by every live
   session. A drop-in or Git plugin file runs again for each session, so its module
   state is not shared at all. Either way, keep state on `self`, set up in `__init__`
   or `on_session_start`. When sessions
   should share one thing, make the plugin process-scoped (below).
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
`scope = 'process'` on the class. The built-in `web`, `observability`, and `workspaces`
plugins are process-scoped. Any other plugin should keep the default, `'session'`.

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
        # Fires for each session's turns; `host.workspace` is the folder of the session that ran it.
        self.finished[str(self.host.workspace)] += 1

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
  changing its settings applies to all of them at once.
- **Other moments come once per session.** `on_turn_start`, `on_turn_end`,
  `on_conversation_changed`, `on_command_end`, `on_task_progress`, and the rest reach it
  each time any session fires them. `self.host.live.current()` names that session.
- **The host follows the session being handled.** `self.host.session_id`, `workspace`,
  `tasks`, `plugins`, `setting`, `send_input`, `submit_prompt`, `append_to_draft`, `wake`, `can_wake`,
  `idle`, `interrupt`, `full_screen`, and `ask_in_composer` act on
  `host.live.current()`: the session whose moment, command, or agent run is being
  handled. A task started meanwhile, such as a server started from a command, keeps
  that session. Outside one, they act on the session that loaded the plugin; a status
  segment, painted outside any moment, sees that session too. Its other attributes, such as
  `conversation`, `status`, and `console`, belong to the session that loaded it. Once that one
  closes, both move to the oldest live session holding the plugin, so a closed session is not kept.
  While no live session holds it, `console`, `conversation`, `status`, `sessions`, and command
  completion are detached: output to `console` is dropped, `conversation` is an empty `Transcript`,
  and `sessions` is `None`. The routed attributes above and `default_model` then act on the oldest
  live session outside a handled one. The next session to load the plugin takes them all back.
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
| `await new(workspace=None)` | a new live session with a new conversation, in `workspace`, by default the folder Pax started in. Raises `ValueError` unless `workspace` is an existing absolute folder, and `RuntimeError` where Pax opens no other sessions |
| `await close(live_id)` | close a live session, cancelling its turn; its plugins end with `'exit'`. Raises `LookupError` when none is live, and `ValueError` for a session its own driver runs: the one the terminal shows, or the one `pax --web` or `pax -p` started with. A host built outside Pax's shell raises `RuntimeError` |
| `subscribe(listener)` | call `listener()` whenever a session opens or closes, or its running, queued (including an edit of its queue), waiting-for-user, or watched state may change; returns a function that unsubscribes. It is called synchronously, from the session's own loop, so it must be quick and must not raise |

Never await `open` or `new` from `on_session_start`: the new session waits for the
plugins still loading.

A `LiveSession` is one live session:

| Member | Is or does |
|---|---|
| `id` | its ID, stable while it is live, even when its conversation changes with `/new` or `/resume` |
| `session_id` | its current saved conversation's ID, as its `host.session_id` reads it |
| `workspace` | the folder it works in |
| `conversation` | its history, as its `host.conversation` |
| `status` | its status row |
| `sessions` | the saved conversations its `/resume` lists |
| `tasks` | its delegated tasks, or `None` |
| `forks` | its background `/fork` runs, oldest first, each a `ForkInfo` as `/forks` lists it |
| `running` | whether a turn runs in it now |
| `busy` | whether it handles input now (a turn, a command, or the terminal's rewind) or has input queued; check it before replacing its history between turns |
| `idle` | whether nothing runs or waits in it: no turn, command, queued input, background `/fork`, or delegated task, so closing or restarting it loses nothing |
| `waiting_for` | the most recent open user wait's reason, or `None` when none is open; Pax tracks `ask_user` questions automatically |
| `wait_for_user(reason)` | mark a user wait, such as an approval dialog, until you call the idempotent function it returns; pair the call with `finally` so cancellation cannot leave a stale wait |
| `setting(key)` | a Pax setting's value in it, as its `host.setting` reads it, with its own `model` and `run.*` |
| `queued` | how many inputs wait for its running turn or command to end |
| `queue` | those inputs, oldest first, each a `QueuedInput` with an `id` (stable while it waits, also when the terminal starts or stops showing the session) and its `text`; the same queue the terminal lists above its prompt. An input the terminal is editing (recalled with Up) keeps its place in the list but does not run until the edit ends, so the run takes the inputs around it; if nothing else is queued when the session goes idle, it leaves the queue and becomes the terminal's unsent draft |
| `edit_queued(input_id, text)` | rewrite a waiting input in place, as Enter on a recalled one at the prompt does; raises `LookupError` once it has run, was removed, or became the terminal's draft, and `ValueError` for blank text |
| `remove_queued(input_id)` | drop a waiting input; raises `LookupError` once it has run or was removed. Removing one the terminal is editing ends the edit and leaves the edited text in the terminal's input, unsent |
| `steer(text)` | send `text` to its running turn now, as steering at the prompt does; its model reads it at its next request. `False` when nothing takes it: no turn runs, or it is a `/command` or `!` shell line |
| `watchers` | how many `watch()` calls have not stopped yet |
| `watch()` | count a watcher, such as a browser showing it, until you call the function it returns; a watched session is never closed for being idle |
| `send_input(text, images=())` | enter `text` at its prompt, with `images` attached, as its `host.send_input` does |
| `interrupt()` | cancel its running turn or command; `False` when nothing was running |
| `await complete(text)` | what Tab offers at its prompt for `text` |

Process-scoped plugins can read `waiting_for` through `host.live.listing()`, `get(id)`, or
`current()`. `host.live.subscribe()` notifies them when a wait starts or ends. Pax reports
`ask_user` waits automatically; a plugin can mark another user interaction without depending
on a concrete runtime class:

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
has one. Load that plugin in three steps instead:

```python
from pydantic_ai_pax.plugins import collect

plugin = PluginClass.from_host(host)
await plugin.prepare()
loaded = collect(plugin)
```

## vllm connection

Open `/model add`, choose `vllm`, then enter a trusted HTTP(S) server root or `/v1` URL, and optionally a token. Pax queries `/v1/models` and opens a searchable model picker. HTTP sends tokens unencrypted; use HTTPS outside trusted local networks.

A `vllm` model retries each failed request up to 5 times, with exponential backoff and jitter. Besides the usual transient errors (408, 409, 429, 5xx, and connection errors), it retries 403, which a gateway in front of the server, such as Cloudflare, can return under load even for a valid key. A 401 fails at once, and a key that keeps getting 403 fails after the last retry.

## openrouter connection

Open `/model add`, choose `openrouter`, then choose **Sign in with browser** or **Enter API key**. Browser sign-in opens OpenRouter's [PKCE authorization flow](https://openrouter.ai/docs/use-cases/oauth-pkce) and receives an authorization code on a temporary loopback listener. Pax exchanges the code for a user-controlled API key over HTTPS. If the browser cannot reach Pax (for example over SSH), paste the final callback URL or authorization code into the terminal. If no browser opens, open the printed authorization URL manually. Login times out after five minutes; Ctrl+C cancels it. You can revoke the generated key on OpenRouter.

Manual entry still accepts a key from https://openrouter.ai/keys in a masked prompt. After either method, select a model from the live catalog. Pax validates the key with `/api/v1/key` before fetching `/api/v1/models`. Cancelling before model selection leaves the saved connection unchanged.

The connection is saved in the configured Python keyring backend after selection; backend security depends on your keyring configuration. Tokens are not stored in SQLite or command history. The selected model persists across restarts. Select the provider again to browse its live models or reconfigure the saved connection. Discovery is explicit and has a 20-second network timeout; redirects are not followed. Agent inference uses Pydantic AI core.


## Saved API keys

Startup [`.env` loading](docs/reference.md#environment-variables) makes values available to
providers and plugins that read the environment. It does not import credentials
into `/keys` or replace a plugin's saved-key picker.

Open `/keys` to browse and manage saved API keys in a full-screen menu.
Use A to add, Enter to replace a value, R to rename, and D to delete with
confirmation. Values are masked and are not shown in previews. Changes save
immediately; Esc or Ctrl+C closes the menu. Errors appear inside the menu.

The compatibility command `/set api_key` prompts for a name and masked API key. Names are trimmed
and uppercased automatically, so `my_vllm_key` becomes `MY_VLLM_KEY`. Use letters,
numbers, and underscores, starting with a letter or underscore. Saving an existing
name asks before replacing it. Ctrl+C or Ctrl+D cancels without saving. Do not put
the secret on the command line.

Consumers store a key's name, not its value, and look it up each time they
connect, so replacing a value in `/keys` updates every consumer and a deleted key
makes them fail with an error. Renaming a key that vLLM, OpenRouter, or a
plugin uses is refused until they are pointed at another key. Several
consumers can share one entry: name keys with the conventional variable name for
the service, such as `LINEAR_API_KEY` or `GITHUB_TOKEN`, and every plugin for that
service can pick the same entry. The names are labels only; Pax does not export
them as environment variables.

When saved keys exist, vLLM's token prompt, OpenRouter's **Enter API key** flow,
and plugins such as [`google_workspace`](#google_workspace-gmail-calendar-and-drive-tools),
[`grain`](#grain-meetings-with-a-saved-sign-in), [`linear`](#linear-issues-and-projects),
[`logfire_mcp`](#logfire-query-your-telemetry), [`notion`](#notion-workspace-tools),
[`pylon`](#pylon-support-issues-and-accounts-in-pylon), and
[`slack`](#slack-your-slack-workspace-as-you) show a
searchable list of names. Choose one, enter a different key privately, or
choose **No API key** for vLLM. Esc closes the picker without connecting. Browser
login flows are unchanged. Select keys only for endpoints you trust.

Named keys use the existing credential backend, separate from provider logins and
SQLite settings. If no OS keyring exists, Pax warns that it saved them in the
per-user `0600` plaintext file `credentials-api-keys.json` in its config directory.
Key values never appear in the picker or confirmation. Names are labels, not
exported environment variables. Selecting a saved key stores a reference, not a copy. Discovery and each new
turn resolve its current value. Replacing a key updates connections that reference
it. Deleting it makes those connections fail until you restore the same name or
reconfigure them. Keys referenced by saved connections, including Pylon's, cannot be renamed;
a key named in plugin settings, such as `logfire_mcp`'s, can, and that plugin's runs then fail
with the missing name until you pick it again. One named key can serve several connections and
plugins, so built-in plugins look for conventional labels, such as `LOGFIRE_API_KEY`, that other
tools can share. A cross-process lock
serializes key changes and connection saves so concurrent Pax sessions do not
overwrite each other's key edits. The lock file contains no credentials.

Manage plugin secrets here too: a plugin that needs a token stores a reference to
a named key, never the token itself, because plugin settings are plaintext
SQLite. Several connections can share one key: name it the way its provider's
tools do, such as `SLACK_USER_TOKEN` or `GITHUB_TOKEN`, and choose that name in
each connection. Replacing it then updates all of them.

Existing connections with inline credentials, manually entered connection keys,
and browser logins remain unchanged. To switch an existing connection to a
reference, reconfigure it through `/model add` and select a saved key. Changes do not
alter an already running request or revoke credentials at the provider.

### Adding and selecting models

`/model` is a flat picker of added models. Choose **Add a model...** in it, or
run `/model add`, to open the provider catalog, connection setup, and per-model
settings, including when the saved list is empty. `/model PROVIDER:NAME` selects
any model without the menu: one not yet in the list is added first, without
checking that the provider serves it, so a wrong name fails on the next prompt.
`/model add PROVIDER:NAME` does the same. Adding a model also selects it for the
next prompt. `/model settings [NAME]` edits a model's settings. Tab suggests the
`add` and `settings` subcommands and added models; model names normally start
with a provider, so no real model is called `add` or `settings`. `/model add`
and `/model settings` remain as deprecated spellings.
The list persists across sessions. The currently configured model is retained
when upgrading; `/set model NAME` also saves the model in this list.
Cloudflare suggestions include a representative verified set of native chat models and the Clef
decision models, under `cloudflare-decisions:`; embedding and image IDs are excluded.

### Terminal themes

Theme selection and cancellation do not print status messages. Terminal colour
controls are never replayed as conversation text.

```text
/theme tokyo_night
/set display.theme github_light
```

`/theme` without arguments opens a searchable picker with a sample conversation,
including Markdown, thinking, tool output, code, warnings, errors, and the input
area. Browsing previews colours without applying them; Enter confirms, and Esc
or Ctrl+C cancels. Choices are `default` and `termflow.themes.PALETTES`.
`default` preserves Pax's existing appearance without changing terminal colours
on startup or exit; on a light terminal background, which Pax asks the terminal for
at startup, it uses darker shades that reach WCAG AA contrast on white, cream and light grey. `/theme default` restores it after a palette selection.
The picker, `/set`, project settings, and persisted `display.theme` values share
validation. A project override takes precedence again on the next startup.

```python
from rich.console import Console
from pydantic_ai_pax import theme

Console().print('Ready for your next prompt.', style=theme.color(theme.INFO))
```

Resolve the `ACCENT`, `INFO`, `WARNING`, `ERROR`, `MUTED`, and `THINKING` roles
through `theme.color(role)` at render time. The constants retain their brand
values; the resolver reads the active palette. `theme.sgr(role)` resolves raw
ANSI surfaces itself. `theme.current()` returns the selected Termflow
`TerminalPalette`, or `None` for the existing default appearance, and
`theme.light_background()` the terminal's background when `default` paints for a light one.

Selecting a bundled palette changes terminal foreground, background, and ANSI
slots via Termflow's OSC sequences. Pax resets them to terminal defaults when
you return to `default` or exit a selected palette, including errors and
cancellation. Redirected output receives no palette-changing sequences.
Unsupported terminals may ignore changes; supported ones may recolour ANSI
scrollback. The early splash retains brand colours. Code uses the terminal
foreground and ANSI syntax colours.
Diff colours stay unchanged in `default`; bundled palettes use Termflow's diff
defaults. Plugins cannot register custom palettes. Theme selection adds no model
requests, hooks, or telemetry.
### Model settings and custom parameters

`/model settings` opens a searchable list of added models. Enter configures a
model without changing the active model. Esc returns from settings to this list;
Esc again closes it. `/model settings PROVIDER:NAME` opens that model directly.
Tab completes added models.
`Tab` in `/model add` opens the same editor. Edits save immediately and apply
from the model's next request, even in a running turn. Space cycles fields with
multiple declared choices in order and wraps to the first; an unset or unlisted
value starts at the first choice. Action and submenu rows, free-text fields, and
single-choice fields do not cycle. `r` resets a field. This field list is not
searchable. Esc, Ctrl+C, or **Save & close** goes back. Enter opens a picker for
fixed choices; numeric fields accept typed values, and empty input resets.

The built-in model catalog and `/set model` completions include
`openai-codex:gpt-6.2-sol`, `openai-codex:gpt-6.2-astra`, `openai-codex:gpt-6.1-sol`,
`openai-codex:gpt-6-sol`, and `openai-codex:gpt-6-luna`.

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

Model preferences are shared across checkouts. Reading saved preferences ignores
unknown fields, so newer settings do not break an older reader with this
compatibility fix. Editing or resetting a known field preserves unknown fields
in the store. New edits still reject unknown keys and invalid values.
An invalid value in a known field stops that turn with a repair message, not the
shell; use `/model settings` to fix or reset it and try again. Pax does not silently
run with different settings or delete saved preferences.

Older branches must receive this fix too. The minimum read-side backport is
`ModelSettingsForm.model_validate(values, extra='ignore')` in
`model_settings_from_json`; keep the form itself strict. Also backport preservation
of unknown keys on save and the shell's model-settings validation error handler.

The editor offers OpenAI reasoning effort and verbosity, Responses reasoning
context, mode, and summary, and Claude classic/adaptive thinking and effort.
The editor hides generic request fields such as timeouts and penalties.
Reasoning GPT models do not show sampling controls. Previously saved overrides
remain visible so they can be reset. Choices depend on the model and API: Chat Completions does not get Responses
controls. OpenRouter and vLLM GPT routes expose Chat Completions reasoning effort,
verbosity, and service tier, not Responses-only controls. `all_turns` appears only on compatible models, and adaptive Claude
models do not get a token budget. Classic thinking budgets must be at least
1024 and below an explicit `max_tokens`. Without one, Pydantic AI
leaves room for the answer beyond the budget. Other unset fields
use the provider default.
Explicit native thinking settings take precedence over generic `thinking`.
GPT-6 and GPT-5.6 families, including provider-qualified and namespaced names,
default to `thinking=true`, `service_tier=default`, reasoning effort `medium`,
context `all_turns`, mode `standard`, summary `detailed`, and verbosity `low`.
Explicit per-model values win; reset restores the family default without saving
it as an override. Other models keep their existing defaults. Family defaults
follow the model each request uses and sit beneath the settings of
capabilities, a plugin's or your agent's, so a capability can change them; an
agent's own `model_settings` stay beneath the defaults. The values you saved for
the session's model (the one you chose, or Pax's default) are passed to each run
and win over everything else on requests to that model; a request on a model a
capability selected instead gets only that model's family defaults. Provider-specific
fields are consumed only by APIs that support them; this does not add Responses
controls to Chat Completions or other protocols.

Code Puppy runtime parity is not complete. In particular, its progress-aware
main/sub-agent streaming retries require core recovery support before Pax can
expose working retry controls. See [the parity audit](MODEL_SETTINGS_AUDIT.md).

Pydantic AI owns adaptive-thinking translation and preserved-thinking replay,
including Fable 5.1's recovery when a changed conversation prefix invalidates a
thinking block. Pax does not strip thinking or implement a second recovery loop.
See [core's thinking block binding documentation](https://pydantic.dev/docs/ai/models/anthropic/#thinking-block-binding).

For native Anthropic models, **Preserved Thinking** controls
`thinking.block_binding.prefix_mismatch_behavior`: `error` rejects a mismatched
prefix; `drop_block` continues without the mismatched reasoning block. It appears
on adaptive-capable Claude models. Fable 5.1 also exposes **Thinking Display**:
`updates` or `summarized`. Opus 5.5 and Sonnet 5.5 expose it with `summarized`,
which shows the notes they write between tool calls. Setting either control
without a thinking mode selects adaptive thinking; neither can be combined with
disabled or `between_tools` thinking. **Extended Thinking** offers only the
modes the model accepts: Fable, Mythos, and Opus 5.5 always think, so they offer
`adaptive` alone, and Sonnet 5.5 offers `between_tools`, its off switch, in place
of `disabled`. Resetting the mode clears its budget, display, and binding
overrides. **Interleaved Thinking** adds the beta header on classic Claude 4
models. Pax adds the display beta when requesting updates; core adds the
block-binding beta. These native controls do not add Anthropic protocol support
to third-party Chat Completions endpoints.

GLM-4.5 and newer expose **Thinking (GLM)** and **Clear Thinking (GLM)**;
GLM-5.2 and newer also expose **Reasoning Effort (GLM)**. Clear Thinking set to
true clears earlier reasoning; false preserves it. These controls send GLM's
native `thinking.type`, `thinking.clear_thinking`, and `reasoning_effort` body
fields. Only explicit overrides are sent. Disabled thinking cannot be combined
with an effort override. A proxy that needs `chat_template_kwargs` instead of
this native shape still needs custom parameters. Custom parameters win over the
generated body on conflict.

Open `custom_params` for Code Puppy-style **Custom Params**. Enter adds or edits
`key = value`; editing the key renames it, and clearing the text removes the pair. Esc goes back.
Dotted keys nest in the request body's `extra_body`, for example:

```text
chat_template_kwargs.thinking = medium
reasoning.effort = max
```

Values accept JSON booleans, numbers, null, arrays, and objects, or unquoted
text. Quote numeric-looking strings to keep them strings. Parameters are saved
per model and applied last, overriding built-in request fields on conflict.
An extra-body object replaces the corresponding generated object, rather than
deep-merging it. For example, overriding `reasoning.effort` replaces the generated
`reasoning` object; include custom `reasoning.context` too if you need both.
They deliberately bypass the model compatibility checks: the endpoint must
support what you send. This is also the escape hatch for custom endpoints and
provider options not listed in the form. Reset `custom_params` to remove all
pairs. Do not put credentials here: values are stored as plaintext in SQLite.

### Persisting conversation changes

Use `await self.host.conversation.commit_messages(messages)` for between-turn history
changes. It commits to storage before replacing the live history, and rejects
changes while an operation is running. `replace_messages(...)` remains an
in-memory compatibility API; it does not save by itself. `Transcript` implements
`commit_messages` without disk IO for headless plugin tests.

`host.conversation.step_store` is the configured Harness `StepStore`, or `None`
for an in-memory host. The built-in `persistence` plugin binds
`StepPersistence(capture_frontier=True)` to it. Do not register a second recorder
for the same store and run. Removing the plugin removes step capture on subsequent
turns; conversation-head saving is owned by `Session` and continues independently.

Harness exports `SnapshotSavedEvent` from `pydantic_ai_harness.step_persistence`.
Subscribe with a `Hooks` capability's `hooks.on.event(SnapshotSavedEvent)` to observe committed checkpoints.
It carries `persistence_run_id`, `conversation_id`, `step_index`, and `state`.
This is a notification, not the durable source of truth or permission to replay a
tool. A durable replay may notify again. An observer failure cannot roll back the
already committed snapshot. No new Pax lifecycle hooks are introduced.

Session naming is a shell-owned background service (`runtime/session_naming.py`).
It never writes into the agent transcript or loads plugin code. `/resume` does
not fire plugin load/unload hooks or restore previous plugin approvals; it fires
`on_conversation_changed`, as does a name the namer saves for the current conversation. Cross-project
resume keeps the current working directory and the saved conversation's original
project grouping. The
project/session browser is a dedicated Termflow widget: unlike a single-pane
`MenuBuilder`, it has two independently navigable panes and two-line cards. Its
pure frame and scripted-key tests follow the same headless menu conventions.
The selected project stays highlighted while browsing sessions. The focused pane
is labeled **SELECT PROJECT** or **SELECT SESSION**, with matching key hints.

The browser groups existing Git worktrees by repository and labels session cards
with the current branch or detached worktree name. This is display metadata only;
saved workspace paths are unchanged. Selecting a session resumes immediately in
the current directory, without confirmation. See
[Saved sessions](docs/reference.md#saved-sessions-and-resume) for fallback behavior.

The resume transcript preview displays at most 24,000 characters of the newest-first
text, with a truncation notice for longer histories. Search is Unicode
case-insensitive and includes text instructions in multimodal prompts.

## Image input

Clipboard and image-path paste are part of the shell's prompt editor, not a plugin
API. Ctrl+V or Alt+V attaches clipboard images; bracketed paste of existing image
paths attaches local files. See [Pasting images](docs/reference.md#pasting-images) for
platform requirements and limits.

`turn_start.text` and `turn_end.text` contain the text caption with attachment
markers removed, possibly an empty string for an image-only turn. A `turn_start`
handler may rewrite the caption or cancel the entire turn. Rewriting the text
does not remove the images. Core hooks receive the native multimodal request with
`BinaryContent` image parts. Plugins that inspect or transform image content
should use core hooks rather than parsing terminal markers. There are no new
host lifecycle hooks. Images are persisted with the conversation, including the
accepted request when a turn fails or is cancelled.

## Headless CLI runs

`pax PROMPT` or `pax -p "PROMPT"` (`-p` alone reads the prompt from stdin) runs one
saved turn without an editor. Session and turn hooks still run; stream renderers do
not. Host console output is suppressed, and stdout contains only the final answer:
the output as it is when it is a string, otherwise as JSON, or a JSON object with an
`output` key under `--output-format json`. Plugin load failures
abort the run. The `ask_user` plugin is skipped even if saved settings enable or
replace it; this does not change those settings. `host.full_screen()` raises in
headless mode. Plugins must not bypass the host by reading terminal input or
printing directly to stdout. `--resume SESSION-ID` and `--continue` restore history without a
browser or tool replay, before plugins load; `--session-id` and `--fork-session` are
likewise applied before plugins load.

## The stock agent from code

`open_stock_agent` loads only the `coder`, `repo_context`, and `compaction` built-ins,
with `plugin_settings` merged over their stock settings. Saved, drop-in, and project
plugins never load. Each plugin gets `session_start` when the context opens and
`session_end` when it closes, with reason `error` if the block raised. No turn hooks
fire, no `/commands` run, and nothing renders: the host runs the agent. See
[The stock agent in your own code](docs/reference.md#the-stock-agent-in-your-own-code).
