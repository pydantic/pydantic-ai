# Pax plugins

A plugin is a Python file that teaches Pax new tricks: react when something
happens, add a `/command`, give the agent a tool, or change how a tool's output
is shown on screen.

It is a `Plugin` subclass that declares what it contributes: Pax calls its
`get_*` methods and `on_*` handlers, and `self.host`, a `PluginHost`, reaches the
session. There is no global registry to import and no magic file to name.

Pax groups its shell implementation into `cli/`, `config/`, `runtime/`,
`models/`, `plugins/`, and `ui/`. Built-in plugin implementations live in
`builtin_plugins/`. These are source directories, not extra plugin APIs:
import plugin types and helpers (including `Plugin`, `PluginHost`, `Command`,
`SettingsMenu`, `StatusSegment`, `Spinner`, `KeyReference`, `SavedKey`,
`OAuthSignIn`, `PKCESignIn`, and sign-in helpers) from `pydantic_ai_pax.plugins`.
`Command` also remains importable from `pydantic_ai_pax.commands`.
The terminal shows command results and errors as plain text, escaping control characters
except newlines and tabs. `CommandEnd.output` and `CommandEnd.error` retain the original values.

## Startup

`pax --help` parses arguments without loading the agent or plugins. Interactive
startup defers model menus and provider integrations until you open those menus,
log in, or run a prompt. Once the prompt is ready, a background thread imports
them, so the first prompt usually finds them loaded; if it arrives sooner, it waits
for the rest of those imports. Enabled plugins still load before the first prompt;
their initialization contributes to startup time.
`/login` offers Codex, GitHub Copilot and Claude Code without loading their integrations for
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
 Description: (server name)     |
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
- **JSON Configuration** opens `$VISUAL` or `$EDITOR` (default `vi`; on Windows
  a backslash in a path is kept, a path with spaces needs quotes, and a UNC
  path works only in single quotes) on the
  server's JSON, with a one-line input as a fallback when no editor runs. The
  preview says whether it is valid and why not. In the web UI it is a multi-line
  field in the page.
- **OAuth sign-in** appears for `http` and `sse` servers. Switching it on sets
  `"auth": "oauth"`, allows 330 seconds for the handshake, and drops any
  `Authorization` header. After saving, `/mcp auth NAME` signs in: FastMCP runs
  discovery, dynamic client registration, PKCE, and a browser sign-in through a
  loopback callback, behind a waiting screen that Esc cancels. On Windows, the
  sign-in stops when any browser Python's `webbrowser` could try is a program
  named without a folder, such as `firefox` or `C:firefox`, as `BROWSER` can
  name one, and its file is in the folder Pax runs in: move it out, or start Pax
  from another folder. Connecting
  never opens the browser. A server that is not signed in shows as `error` with
  `Not signed in to NAME. Run /mcp auth NAME to sign in.`, and the prompt goes on
  without it. The access and refresh tokens and the registered client are saved
  encrypted in `credentials-mcp-NAME.enc`, whose key Pax keeps in your OS keyring
  (service `pydantic-ai-pax`), or in a private `credentials-mcp-NAME.json` when
  no keyring exists, so restarting Pax reuses or refreshes them instead of
  signing in again. Tokens belong to the URL they were issued for: after changing
  the URL, sign in again. OAuth needs `https`, except for loopback servers.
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
shows each file's contents before you trust or revoke them, with unprintable characters as
escapes; the files are unchanged. The section is `/mcp`'s declared menu,
`pydantic_ai_pax.mcp.servers_menu`, asking through `Dialogs`.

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
`mcp.json`, which `/mcp logs` reads and `/mcp remove` deletes. A log over 1 MB moves to `NAME.log.1` when
the server next starts, replacing the previous one. The file shape is:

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

Without a `description`, the catalog line is `Tools from the NAME MCP server.`, and
it stays the same when the server connects or fails: the catalog is part of the
agent's instructions, so it never carries the server's own instructions or title.
Write a `description`: the agent decides whether to load the server from it.
A server below `"operator"` authority is not in the catalog: its entry goes out as a block
of framed data at the server's authority, reading `Tools from the NAME MCP server.` whatever
its `description` (see below). `/mcp tools NAME` lists the tools either way.

Set `"defer_loading": false` (or switch off **On demand** in the form) to keep a
server eager when most prompts use it: loading it costs the agent an extra step.
A Pax build from before on-demand became the default loads a server without the
key eagerly.

A Pax build older than these keys rejects a `mcp.json` or project file that uses
them. When servers given as plugin settings use them, `/plugins add`, `enable`, or
`disable` in a session saves the `mcp` settings with a feature tag for each:
`mcp-defer-loading` for `defer_loading` or `description`, and `mcp-authority` for
`authority`. An older build then ignores every server saved in those settings, with
a notice, instead of failing to load `mcp`.

### Project servers and trust

A repository can commit either or both of these project files. Each is found by
looking in the session's directory, then each parent up to the git root (outside a
Git repository, only in the session's directory):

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
folder. Trust also covers the contents of the repository files a stdio server
runs: its `command` when that is a path inside the project, and each argument
that names a file there, such as the script in `python scripts/server.py` or
`uv run server.py`. A change to one unloads the servers the same way. That
includes a file the server writes, such as `./data.db` in
`--db-path ./data.db`: keep such a file outside the repository, or pass it in
one word, as in `--db-path=./data.db`, which names no file and is not checked.
A file accepted before Pax checked the files its servers run shows as untrusted
until you accept it again. In the `/mcp` menu, trust covers the bytes you
reviewed, not the file as it is when you accept.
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
instructions. An on-demand server below `"operator"` is left out of the catalog: its entry goes out as
framed data at its authority, reading `Tools from the NAME MCP server.` rather than its
`description` or its own instructions, and the model still loads it by its id.
An unrecognized value is an error. Below `"operator"` (at `"user"` or `"none"`), the server's tool
names and descriptions don't reach the model as tool definitions either: it gets
one `call_mcp_<hash>_tool` gate tool (named by a hash of the server id, which stays out of tool definitions) and the server's tools as a catalog sent as data.
Because the model calls them through that gate tool, the server's tools are no longer
callable from code mode's `run_code` or through `ToolBridge`.

Where a server is configured only caps its `authority`, and never raises it. Your
own servers and plugin-settings servers are capped at `"operator"`, so omitted, the
field means `"operator"`. A server from a project file is capped at what
[folder trust](docs/reference.md#folder-trust) gives that folder's files: `"none"`
in an untrusted or undecided folder, `"operator"` in a trusted one. For `.mcp.json` and
`.pax/mcp_servers.json` (including the `.clai` fallback) from the session folder
up to the repository root, or in the session folder alone outside a Git repository,
Pax uses the session folder's trust level, even when a `/workspace` conversation runs
in a sandbox. A project file never gets more trust than its own folder's: with your
home folder under Git, its file gets `"none"` in a session below it, since trust is
never kept for your home folder. If you omit `authority`, the server gets the maximum
its folder allows. Accepting a file with `/mcp trust accept` lets its servers run; it
doesn't raise the cap. A server that asks for more than its folder allows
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

Pax's `/login openai-codex`, `/login github-copilot`, and the openai-compatible, anthropic-compatible, and openrouter connections store tokens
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

It reports `working` while agent runs are in flight, `blocked` while `/permissions`
holds a tool call for approval or `AskUser` waits for an answer, and `idle` otherwise.
Failed and cancelled runs return to `idle` too. Nested runs are counted; concurrent
approval and question waits are tracked per run. Tool names supply activity text, never
tool arguments or results. User-opened menus do not report `blocked`. Only `/permissions`
approvals are tracked; other approval prompts, built-in or from a third-party plugin, are
not. Herdr owns
attention notifications; this plugin sends none. Pax's separate `notifications`
plugin remains enabled by default and is not automatically disabled inside herdr.
To avoid duplicate desktop alerts, use `/plugins disable notifications` if you
prefer herdr's alerts.

Reports use the source `pax`, and herdr shows the agent as `pax`. Persisted
sessions report their stable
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
rejects the whole configuration file for any other key, such as `pax`. If you
added a `rows_by_agent` table for Pax, herdr has been using its default
settings since; move those rows to `rows` (`herdr config check` shows the
error). No prompts, answers, or tool contents
are sent; session IDs, database paths, and conversation titles are sent to the
local herdr socket.

A distribution of Pax that ships under its own name replaces
`pydantic_ai_pax.cli.install.agent_name` to have herdr show that name, as it
replaces `command_name` for the resume command. Replace it everywhere it was
imported, or before the herdr plugin loads. The source stays `pax`: it names
this integration, not the agent.

The pane title follows the persisted conversation title, including background
naming, `/rename` and renames in `/resume`, as `on_conversation_changed` reports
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
older `running`), `waiting` while a `/permissions` approval or `ask_user` question is open, `error` after a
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
`~/.local/state/pydantic-ai-pax/aoe/<id>`, mode 0600), which deleting the conversation removes. When AoE restarts the session,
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
count, `/timers [cancel <id|all>]` inspects or cancels them, Ctrl+X after Esc stops them with the other background work, and firing while idle calls `host.wake()`
to start an automated turn with no synthetic user prompt. Switching conversations (`/clear`, `/new`,
`/resume`) or deleting a conversation cancels its pending timers and queued wake-ups so no hidden
timers keep running for off-screen conversations. Background `/fork` runs and delegated sub-agents
use their own conversation IDs and receive no foreground timer tools. In headless `-p` runs or non-TTY line-mode sessions
(`host.can_wake` is `False`), the plugin exposes no timer tools so prompts that cannot be woken never
promise an automatic wake-up. Settings: `max_timers` (default `10`), `max_recurring_fires`
(default `10`), `min_delay_seconds` (default `1.0`), and `max_delay_seconds` (default `86400.0`).

## Desktop notifications

The default-enabled `notifications` plugin (`pydantic_ai_pax.builtin_plugins.notifications`)
observes `turn_end` for completed and failed turns, `AskUserRequestedEvent`
before the answer picker waits, and `DeferredToolRequestsEvent` when `/permissions`
holds a tool call for approval. Cancelled turns do not notify. It registers no
tools or instructions and has no plugin settings. Its title is `Pax`; its
messages contain only generic status text, never conversation content or errors.

macOS uses `/usr/bin/osascript`; enable Script Editor notifications in System
Settings > Notifications. Linux uses `/usr/bin/notify-send` when installed and a desktop
notification service is available. OS permissions and Focus settings determine
delivery. Over SSH (`SSH_CONNECTION` or `SSH_TTY`), on Windows, or when the
local OS notifier is missing, times out, or exits nonzero (such as in a
container without D-Bus), the plugin falls back to an OSC 9 terminal
notification written to `host.console.file` (wrapped in tmux DCS passthrough
when `$TMUX` is set). Redirected output, headless mode, `TERM=dumb`, and legacy
Windows consoles receive no OSC 9 escapes. Local desktop sessions where the OS
notifier succeeds do not also emit OSC 9.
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
writes terminal-emulator status escape sequences to `host.console.file`:
[OSC 7501](https://control-codes.page/proposals/osc-7501/) Program Status reports,
OSC 0 tab/window titles, and OSC 9;4 tab progress bars. It registers no tools or
instructions and exposes `TerminalStatusSettings` (`status: bool = True`,
`title: Literal['auto', 'on', 'off'] = 'auto'`,
`progress: Literal['auto', 'on', 'off'] = 'auto'`, tagged with
`terminal-status-osc` in `SUPPORTED_FEATURES`) through `/plugins configure terminal_status`.

It observes `session_start`, `conversation_changed`, `turn_start`, `turn_end`,
and `session_end`, and contributes one capability that wraps each run and observes
`AskUserRequestedEvent`, `AskUserAnsweredEvent`, core's
`DeferredToolRequestsEvent` and `DeferredToolResultsEvent`, and harness
`PlanCreatedEvent`, `PlanUpdatedEvent`, and `PlanDeletedEvent` for the current
conversation. It also follows its session's user waits, where `wait_for_sign_in`
(`pydantic_ai_pax.plugins.sign_in`) reports `SIGNING_IN` while its waiting screen
is open.

- **OSC 7501 (`status`)**: reports the root record with `app=pax` and generic
  base64 `msg` (never conversation content or errors) in precedence order:
  `blocked` (`permission`, `question`, `auth`), `working`, `done`/`error`/`idle`
  after the last running turn ends, and `clear` on `session_end`.
- **OSC 0 (`title`)**: saves the shell's title (`CSI 22;0t`) before setting the
  tab title to the active plan step (while a turn runs) or the conversation title,
  or always to a title the user typed (`/rename`, `r` in `/resume`),
  and restores it (`CSI 23;0t`) when cleared or on `session_end`. In `auto` mode
  it is sent only to terminals known to honour the title stack (Ghostty, WezTerm,
  iTerm2, Kitty, VS Code/xterm.js, Windows Terminal, VTE 0.56+, xterm). Under
  `title='on'` on terminals that ignore `CSI 22;0t`/`23;0t` (such as Apple
  Terminal), inside tmux with `set-titles on`, or if Pax is killed before
  `on_session_end`, the last title stays on the tab until the shell prompt next
  sets one. Sent unwrapped inside tmux.
- **OSC 9;4 (`progress`)**: sends `4;4` (paused) while blocked, `4;1;<pct>` from
  completed non-cancelled plan steps or `4;3` (indeterminate) while working,
  `4;2;100` (error) after a failed turn, and `4;0` (clear) when idle, completed,
  cancelled, or on `session_end`. In `auto` mode it is sent only to terminals
  known to draw it (explicitly excluding iTerm2 before 3.6.6); inside tmux it
  sends both DCS passthrough and raw sequences.

A cancelled run's open questions and approvals get no answer event, so they end
with the run.

Reports need a terminal console (`terminal_writable`), not a local desktop, so
SSH sessions and containers send them. Headless runs, redirected output
(including under `FORCE_COLOR`), `TERM=dumb`, and legacy Windows consoles get
none. tmux and screen drop OSC sequences they do not know: OSC 7501 is sent
unwrapped and does not reach the outer terminal through tmux or screen, while
OSC 9;4 (and OSC 9 in `notifications`) wrap in tmux DCS passthrough, which
requires `allow-passthrough on` in tmux (tmux 3.7+ also forwards raw OSC 9;4
for the active pane). A live session the terminal does not show writes nothing;
when the terminal switches to it, it reports its current status, progress, and
title (restoring any previous session's title if the newly shown session is
untitled).

`/plugins disable terminal_status` persists an off override, and
`/plugins remove terminal_status` restores the built-in default. Disabling it
clears status/progress and restores any saved title.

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
  it, so a value starting with `-` is not read as an option. On Windows, a
  list's program named without a folder, such as `ruff` or `C:ruff`, is looked for only in
  absolute `PATH` directories other than Pax's working directory, as
  `ruff.exe` unless it names an extension. A string command runs through
  `cmd.exe` there, which looks for its program in the session's folder before
  `PATH`.
- `tools` (tool events only): run only for these tool names; every tool when
  left out.
- `timeout`: seconds, `60` by default, before the command is stopped.
- `pin`: in a project's table, run a list command's program or script from a copy of
  the approved bytes; off by default (see below). A string command, or your own
  table, cannot set it, and Pax 0.81 and earlier reject a project table that sets
  it, so they do not start in that repository.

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
| `prompt` | `turn_start`, `turn_end` | the prompt as submitted (for `turn_end`, the same text `turn_start` saw, override words included) |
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
`pax hook EVENT` span, with the command, the tool, and the outcome (`ok`,
`blocked`, `failed`, or `timeout`); a failed, blocked, or timed-out run marks
its span as an error. When tracing leaves out content, the span keeps
the command as configured, without filled placeholders, and leaves out stderr.
Warnings and spans show the first 1,000 characters of a command.

A project's table is code from the repository, so it gets the same approval as a
project's plugins. It is listed in `/plugins` as `project_hooks` (project), off,
and runs only after `/plugins enable project_hooks`. The approval covers the
table exactly as it is, and the contents of each file inside the project that a
command runs: a list command's program, such as `["./scripts/guard-paths.sh"]`,
and each word of a command naming a file there, such as the script in
`["python", "scripts/check.py"]` or `"sh scripts/check.sh"`. Once the file's
`hooks` or one of those files change, they stay off until you enable
`project_hooks` again, and removing them stops them too. Pax checks those files
every time it starts the command, taking a word from the session's folder; a
word a tool call's argument filled in is the call's, so it is not checked. A
file passed as a plain argument, such as `["ruff", "check", "src/app.py"]`, needs
approving again after every edit too: pass a file the agent edits through a
`{name}` placeholder or name its folder instead. One that changed, or a file
that appeared since, does not start: it is reported as a failed command, or for
`before_tool` as a blocked one, which stops the call instead of letting it
through. The check runs just before the start, so a change landing between the
two is not caught, unless a list command sets `"pin": true`. Its program, or
else the script written right after a shell, Python, Node, Ruby, Perl, PHP,
PowerShell or Lua program, as in `["sh", "scripts/guard.sh"]`, then runs from a
copy of the bytes checked, made with the rest of its folder and its
subfolders unless that is the project's top folder. Pinning holds or refuses: a
pinned command does not run, refused like a changed file, when it has no such
program or script, as with an option before its script
(`["bash", "-e", "guard.sh"]`; use `set -e` inside instead), when its program or
script is a symlink, when it names another project file, as in
`["./bin/run", "scripts/guard.sh"]`, or when the copied folder holds more than
1,000 files and folders, 10 MiB, or 10 levels of subfolders, or anything but
files, folders and symlinks. Files the script finds beside itself are copied
unchecked, so keep a pinned script whole, in a small folder of its own. The
copies are in Pax's state folder under `hooks/`, removed once the command ends;
one left by a Pax that was killed mid-run can be deleted. The agent's shell
runs as you, so it could rewrite a copy before it runs: outside
`/permissions full`, a file write to that folder, or a shell command that names
it other than to read it, asks you first, as for Pax's settings, but one
reaching it another way, such as a path a script builds, is not caught. A
pinned script's `$0` or `__file__` is its copy's path, so a script that finds
the project or a top-level sibling from its own path, or a program that finds
files beside it, such as `.venv/bin/python`, breaks when pinned. Nor does the
approval cover a program outside the project, such as `sh` or
`/usr/bin/python3`, a file such a program reads without naming it, such as a
module it imports, or a path a shell string builds at run time. A table cannot
be approved while one of the project files its commands run is missing or
unreadable. Pax remembers one approved project table at a time, and it runs
only in sessions whose project file declares that very table. Headless runs use
the same approval, so they only run a project table you already approved. A
project cannot list the hooks plugin's module in its `plugins`, under any id.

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
`token` takes only the name of a `/keys` entry (`{"name": "PAX_LOGFIRE_TOKEN"}`),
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
opens the `/keys` picker to select a saved key or paste a new one as `LOGFIRE_API_KEY`. The stock agent is named `pax`, the name its run spans carry.
Each model request span records only the messages of its own request; the run
span keeps the stored history, not what compaction or history processors sent.
At most 512 finished spans wait for export, so a stalled exporter drops the
oldest spans instead of growing memory; `OTEL_BSP_MAX_QUEUE_SIZE` sets another
size, and a larger `OTEL_BSP_MAX_EXPORT_BATCH_SIZE` raises it to that.
Content flags do not suppress all metadata: tool names and definitions may still
be recorded. Logfire's usual scrubbing is enabled. Set `httpx` to `true` to
instrument `httpx` and `httpx2` requests process-wide while this plugin is loaded.
With `include_content=true`, Logfire captures HTTP headers and request and response
bodies too; with it off, those are not captured, and a failed request's exception
keeps only its type, unless HTTPX was already instrumented by another owner. HTTP
instrumentation is removed on unload unless it was already installed by another owner.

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
`/clear`, `/new` or `/resume`, or closing its live session, ends its root unless
another live session holds it, so it is exported at once; resuming it later
opens a new root under the ended one, in the same trace, until `ROOT_LIFETIME`.
Unloading the plugin ends its roots; reloading starts new traces with the same
saved conversation IDs. A root is exported only when it ends, so a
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
again. `git-email` uses `git config user.email` (Git is queried only then), in
each live session's workspace, so sessions in different repositories get their
own email; a root that opened before Git answered is tagged then, with a second
`Pax session opened` log. `false` turns the tag off. Set **User tag** in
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
`/linear logout` signs out, and `/linear` shows how Linear connects, key or sign-in. Tokens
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
permissions of the Notion account it connects as. By default it keeps only
the tools the server marks as read-only (`readOnlyHint`), and drops any tool
the server leaves unmarked. Switch the Tools row to read and write to get
the rest. Settings saved before read-only became the default keep the
choice they were saved with, so check the Tools row after upgrading.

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
| Tools | read-only | read-only keeps only the tools the server marks as read-only |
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
Replacing it in `/keys` applies from the next turn. `/keys` refuses to rename a
key that plugin settings name. Deleting one makes the plugin's runs fail with the
old name and `/plugins configure logfire_mcp` as the fix, until you pick a key again.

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
   /plugins add exa pydantic_ai_harness.exa:ExaSearch '{"max_results": 5}'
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
which can retain globals removed from source; initialize plugin state explicitly. A
single-file drop-in that adds, removes or renames a field of a part or event kind
it already registered is the exception: `/plugins reload`, another session loading
it and `load_plugin` refuse it until you restart Pax, because a history may still
hold values made with the earlier fields. Only field names are compared: a reload
that only changes a field's type goes through, so restart Pax yourself after one.
A part or event kind defined in a drop-in package, or in a module a single-file
drop-in imports, can't be redefined in a running process: `/plugins reload` and
another session loading the drop-in refuse it, saying to restart Pax.

A plugin loaded before a conversation's first request, at startup or by `/plugins enable` before you
have sent anything, is part of the instructions every request carries. One that loads once the
conversation has begun (`/plugins enable`, `/plugins reload`, `load_plugin`, or another live
session's change) is bound as an [on-demand
capability](https://pydantic.dev/docs/ai/capabilities/on-demand/) group, `pax_plugin_<name>`, that Pax
loads from code on the next prompt: its instructions are appended to the conversation. Capability
ids that start with `pax_plugin_` are reserved for these groups. On
`--resume`, Pax restores the group from the saved load or, even before the next prompt, from the
conversation's plugin modes in the same settings database. Each request also saves, in its
message's metadata, which plugins its instructions were built with. A plugin enabled elsewhere while
this conversation was closed isn't among them, so resuming appends it too, as does a fork whose
history ends before the load. A history without that record, from an older Pax or just
compacted down to a summary, takes every plugin loaded at its next request into the instructions,
which can change the cached prefix once. Reloading it appends what changed; disabling it appends a withdrawal
note, which doesn't remove the earlier text from the history. Only a capability that contributes
instructions alone joins the group; one returned as a function, deferred itself, with tools,
declaring a class authority below operator, or overriding any hook stays bound as before, since a
group member's hooks apply only while the group is loaded. A `Capability`'s `@capability.state`
keys join the group with it too, and are stated once the group loads. An instance lowered via `with_authority`
can join, but its instructions still arrive as framed data. Unloading or reloading a plugin loaded
before the conversation began still changes the instructions. With `--agent`, an agent that has no
on-demand capability gains the `load_capability` tool when the first such group is bound, which
moves the prefix once.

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
elsewhere, or `/cd`, moves the session to its own directory. Resuming a Claude Code or Codex
session also moves the session, to the directory that session ran in. Plugins do not own worktree cleanup.
See [Git worktrees](docs/reference.md#git-worktrees) for naming and cleanup, including configuration for a user-defined removal command.

## The built-in plugins

The coding tools are a plugin too, and so are asking you multiple-choice
questions mid-run, reading the repository's instruction file, and keeping the
conversation inside the context window. These plugins are marked
`(built-in)`, and the ones below not marked off are enabled unless you say otherwise. Built-ins load first, in
the order listed below; `compaction` adds no instructions by default (its opt-in `search_history`, which runs only while `coder`'s `conversation_search` is off, adds one ahead of `coder`'s), so `coder`'s guidance leads the system prompt; saved,
drop-in, and project plugins follow in name order. Registration order is also the
order plugin instructions, renderers, and status segments are consulted in.
`/plugins` and `/plugins list` stay alphabetical for scanning. Pax's plugin
implementations live in `pydantic_ai_pax.builtin_plugins`. Saved plugin
settings using the former import paths are redirected to the new modules.

| Id | Backed by | Settings | Does |
|---|---|---|---|
| `freehand` (off until enabled) | `pydantic_ai_pax.builtin_plugins.freehand` | `{}` | minimal coding harness (`Freehand`): one `shell` tool, short descriptive prompt, self-managed `transcript.json` (in git-ignored `.pydantic-ai-harness/` with full prompts and tool output), and per-turn status meter; while it is on, `coder` and `compaction` stay off (`included in freehand`), so no file tools, skills, sub-agents, Review, conversation search, or automatic compaction, and code mode (`run.code_mode`, `run.speculative_code_mode`) reads off: turning it on is refused until `freehand` is off. Its `purist` setting (off by default) holds off every other plugin that changes what the model is sent too (`included in freehand (purist mode)`), so no instruction files, MCP servers, or integrations; display, telemetry, `workspace`, `hooks`, and `spend_limits` stay on. With `ask_user` held off, a command that needs approval is denied unless `/permissions full` is set. Nothing saved changes: turning either off restores the plugins and code mode as they were, and a plugin or code mode turned off meanwhile stays off |
| `compaction` | `pydantic_ai_pax.builtin_plugins.compaction` | `{}` | automatic summarisation with a truncation fallback, `/compact`, `/auto-compact`, and the context warning |
| `coder` | `pydantic_ai_pax.builtin_plugins.coder` | `{"unrestricted_filesystem": true, "repo_context": false, "sub_agents": false, "agent_folders": ["agents"]}` | the file and shell tools, task delegation and disk agents, Agent Skills with a `/command` each, and `search_conversation_history` recall over saved sessions; `pax`'s own agent turns on `sub_agents` |
| `ask_user` | `pydantic_ai_pax.builtin_plugins.ask_user_menu` | `{"questions": true, "question_timeout_seconds": null}` | the `ask_user_question` tool: multiple-choice questions answered from the terminal |
| `browser` (off until enabled) | `pydantic_ai_pax.builtin_plugins.cdp_browser` | `{}` | deferred harness `CDPBrowser` (`browser_cdp` tool): drives a local Chrome or Chromium tab with Chrome DevTools Protocol commands; starts no browser until loaded and used, then keeps one for the session (delegated tasks share its tab, one command at a time); uploads files from the workspace, and asks first, in any mode, for a file outside it; reports a clear error on load if Chrome is missing; enable with `/plugins enable browser` or configure with `/plugins configure browser`; see [below](#browser-drive-a-local-chrome-or-chromium-tab) |
| `repo_context` | `pydantic_ai_pax.builtin_plugins.repo_context` | `{}` | reads the instruction files (`AGENTS.override.md`, else `AGENTS.md`, else `CLAUDE.md`, else `.claude/CLAUDE.md`) of the launch directory and its ancestors into the instructions, and a subdirectory's as the agent works there |
| `current_time` | `pydantic_ai_pax.builtin_plugins.current_time` | `{}` | harness `AnnounceCurrentTime` in this machine's time zone: today's date, appended to the history when it changes |
| `label_cross_model_history` | `pydantic_ai_pax.builtin_plugins.label_cross_model_history` | `{}` | harness [`LabelCrossModelHistory`](../../docs/harness/label-cross-model-history.md): once the conversation has answers from another model, as after `/model` or importing a Claude Code or Codex session, tells the model they are not its own; the same model on another account counts as the same |
| `refinement` | `pydantic_ai_pax.builtin_plugins.refinement` | `{}` | `/refine` (review and revise the last answer) and `/reflect` (propose `AGENTS.md`, skill, hook, or plugin edits from session and repo-history friction) |
| `advisor` (off until enabled) | `pydantic_ai_pax.builtin_plugins.advisor` | `{}` | an `advisor` tool the model calls to consult a second model you choose, built from your saved keys and sign-ins; see [below](#advisor-consult-a-second-model) |
| `memory` (off until enabled) | `pydantic_ai_pax.builtin_plugins.memory` | `{}` | harness [`Memory`](../../docs/harness/memory.md) with a `FileMemoryStore` in Pax's state folder, one per project (a repository's main checkout, so its worktrees share it), and `/memory`, which shows where; none in your home folder or `/`, nor on Windows; see [Memory across sessions](docs/reference.md#memory-across-sessions) |
| `system_one` | `pydantic_ai_pax.builtin_plugins.system_one` | `{}` | while the `run.decision_model` setting names a decision model, the `system_one` tool and `smart_search` judged by it; nothing while unset; `compaction` reads the same setting on its own; see [A decision model](docs/reference.md#a-decision-model) |
| `detect_loops` | `pydantic_ai_pax.builtin_plugins.detect_loops` | `{}` | nudges the model to change its approach when it repeats the same tool calls or responses; see [Loop detection](docs/reference.md#loop-detection) |
| `plugin_loading` | `pydantic_ai_pax.builtin_plugins.plugin_loading` | `{}` | `load_plugin(name)`: loads a drop-in plugin the model wrote, through the `/plugins reload` path, with its tools callable from the next step and its instructions from the next prompt (appended, for a capability with only tools and instructions); asks first unless `/permissions full` with plan mode off, and a headless run denies a call that needs approval; see [Loading a plugin the model wrote](docs/reference.md#loading-a-plugin-the-model-wrote) |
| `planning` (off until enabled) | `pydantic_ai_pax.builtin_plugins.planning` | `{}` | harness `Planning`: a todo plan the model keeps per saved conversation, in `plan.db` beside `sessions.db`, drawn under each plan tool call that changes it; see [Planning](docs/reference.md#planning-a-todo-plan-per-conversation) |
| `persistence` | `pydantic_ai_pax.runtime.sessions` | `{}` | Harness step checkpoints for interrupted session recovery |
| `timers` | `pydantic_ai_pax.builtin_plugins.timers` | `{}` | harness `Timers`: one-shot or recurring check-ins the agent schedules; see [Scheduled wake-ups](#scheduled-wake-ups) |
| `diffs` | `pydantic_ai_pax.builtin_plugins.diffs` | `{}` | `/diffs`: browse Git diffs with review checkpoints and line-anchored notes added to the prompt draft; see [Reviewing diffs](docs/reference.md#reviewing-diffs-diffs) |
| `observability` | `pydantic_ai_pax.builtin_plugins.logfire` | `{}` | traces agent runs to Logfire; see [Observability](#observability-default-agent-tracing) |
| `notifications` | `pydantic_ai_pax.builtin_plugins.notifications` | `{}` | desktop notifications when a turn ends or waits for you; see [Desktop notifications](#desktop-notifications) |
| `terminal_status` | `pydantic_ai_pax.builtin_plugins.terminal_status` | `{}` | terminal title, status, and progress escape sequences; see [Terminal status](#terminal-status) |
| `hooks` | `pydantic_ai_pax.builtin_plugins.hooks` | `{}` | runs your commands before and after tool calls and turns; see [lifecycle hooks](#lifecycle-hooks-commands-from-settings) |
| `mcp` | `pydantic_ai_pax.mcp` | `{}` | `/mcp` and the MCP client; see [Connect MCP servers](#connect-mcp-servers) |
| `github` (off until enabled) | `pydantic_ai_pax.builtin_plugins.github` | `{}` | GitHub's hosted MCP tools; see [below](#github-tools-from-githubs-hosted-mcp-server) |
| `pylon` (off until enabled) | `pydantic_ai_pax.builtin_plugins.pylon` | `{}` | Pylon support issues and accounts; see [below](#pylon-support-issues-and-accounts-in-pylon) |
| `google_workspace` (off until enabled) | `pydantic_ai_pax.builtin_plugins.google_workspace` | `{}` | Gmail, Calendar, and Drive tools; see [below](#google_workspace-gmail-calendar-and-drive-tools) |
| `day_ai` (off until enabled) | `pydantic_ai_pax.builtin_plugins.day_ai` | `{}` | Day AI CRM tools; see [below](#day_ai-day-ai-crm-tools) |
| `ordinal` (off until enabled) | `pydantic_ai_pax.builtin_plugins.ordinal` | `{}` | Ordinal social posts; see [below](#ordinal-social-posts-in-ordinal) |
| `notion` (off until enabled) | `pydantic_ai_pax.builtin_plugins.notion` | `{}` | Notion's hosted MCP tools; see [Notion](#notion-workspace-tools) |
| `slack` (off until enabled) | `pydantic_ai_pax.builtin_plugins.slack` | `{}` | Slack's hosted tools as you, read-only by default; see [below](#slack-your-slack-workspace-as-you) |
| `logfire_mcp` (off until enabled) | `pydantic_ai_pax.builtin_plugins.logfire_mcp` | `{}` | Logfire's MCP tools to query your telemetry; see [Logfire](#logfire-query-your-telemetry) |
| `posthog` (off until enabled) | `pydantic_ai_pax.builtin_plugins.posthog` | `{}` | PostHog analytics tools; see [below](#posthog-posthog-analytics-signed-in-for-pax) |
| `grain` (off until enabled) | `pydantic_ai_pax.builtin_plugins.grain` | `{}` | Grain meeting tools; see [below](#grain-meetings-with-a-saved-sign-in) |
| `linear` (off until enabled) | `pydantic_ai_pax.builtin_plugins.linear` | `{}` | Linear's hosted MCP tools; see [Linear](#linear-issues-and-projects) |
| `pydantic_ai_docs` (off until enabled) | `pydantic_ai_pax.builtin_plugins.pydantic_ai_docs` | `{}` | the `read_pyai_docs` tool: a Pydantic AI docs page on demand, from the repository's own `docs/` in a Pydantic AI checkout; see [below](#pydantic_ai_docs-pydantic-ai-docs-on-demand) |
| `web_search` (off until enabled) | `pydantic_ai_pax.builtin_plugins.web_search` | `{}` | web search and page reading through [Keenable](https://keenable.ai), with no key; your queries go to Keenable; see [below](#web_search-keyless-web-search-through-keenable) |
| `macroscope` (off until enabled) | `pydantic_ai_pax.builtin_plugins.macroscope` | `{}` | deferred harness `Macroscope` (`run_macroscope_review` tool, held outside `full` or in plan mode) and `/review`: runs the local `macroscope` CLI on the current branch, uploading its diff to Macroscope; see [below](#macroscope-local-code-review-through-macroscope) |
| `herdr` | `pydantic_ai_pax.builtin_plugins.herdr` | `{}` | reports status inside a herdr pane; see [Herdr integration](#herdr-integration) |
| `aoe` (off until enabled) | `pydantic_ai_pax.builtin_plugins.aoe` | `{}` | lets Agent of Empires track Pax; see [Agent of Empires integration](#agent-of-empires-integration) |
| `web` (off until enabled) | `pydantic_ai_pax.builtin_plugins.web` | `{}` | this session in your browser; see [below](#web-this-session-in-your-browser) |
| `worktrees` (off until enabled) | `pydantic_ai_pax.builtin_plugins.workspaces` | `{}` | checkouts for sessions of their own; see [below](#worktrees-checkouts-for-sessions-of-their-own) |
| `workspace` | `pydantic_ai_pax.builtin_plugins.sandbox` | `{}` | `/workspace` (deprecated alias `/sandbox`): runs a new conversation in a sandbox, a VM on this machine (`local smol` or `local boxlite`) or a cloud one, signed in to GitHub as your `gh` login; `/computer-use` lets the model use its desktop; `/workspace bubblewrap on\|off` saves `bubblewrap`, wrapping this folder's commands on Linux; see [Sandboxes](docs/reference.md#sandboxes-workspace), [Bubblewrap](docs/reference.md#bubblewrap-workspace-bubblewrap) and [Computer use](docs/reference.md#computer-use-computer-use) |
| `spend_limits` (off until enabled) | `pydantic_ai_pax.builtin_plugins.spend_limits` | `{}` | stops a run or conversation once it has spent its budget, and shows the totals in the status row; see [below](#spend_limits-a-budget-per-run-or-conversation) |

The hosted integrations (`github`, `slack`, `linear`, `notion`, `pylon`,
`google_workspace`, `day_ai`, `ordinal`, `logfire_mcp`, `posthog`, and `grain`)
are deferred capabilities: once enabled, each adds one line to the model's
deferred-capability catalog instead of its tools and instructions. The model
loads one with `load_capability` when a task needs it, and its tools and the
server's instructions arrive then. Each still connects at the start of every
run, so a missing key or sign-in is reported as before.
[`web_search`](#web_search-keyless-web-search-through-keenable),
[`browser`](#browser-drive-a-local-chrome-or-chromium-tab),
[`macroscope`](#macroscope-local-code-review-through-macroscope), and
[`pydantic_ai_docs`](#pydantic_ai_docs-pydantic-ai-docs-on-demand) are deferred
the same way.

Once the agent has loaded a hosted integration's tools, each later prompt connects
to its MCP server again. If the server fails then, for example with an HTTP error,
that prompt goes on without that integration's tools and Pax prints one warning
naming it (`GitHub tools are off for this prompt: ...`); it doesn't warn again until
a prompt has connected. A load that fails is reported to the agent instead, which
goes on without the tools.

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
saves `unrestricted_filesystem` in the `coder` declaration. Resetting a row (`R`) in that menu restores
the launch's built-in value (`unrestricted_filesystem: true`, `agent_folders: ["agents"]`, and `sub_agents`
as `STOCK_PLUGINS` or `DEFAULT_PLUGINS` sets it), not the model's default; the menu also has **Task control**
(`task_control`) and **Instructions** (`instructions`) rows; Instructions opens a multi-line editor. Supplied agents are not rebuilt: their plugins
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

`sub_agent_models` (saved as `delegate_models`, which older builds read) is an optional mapping from tool-facing keys to objects with `model`, optional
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
deleting them. The [reference](docs/reference.md#sub-agent-models-and-review-directory) covers directory
selection and saved model chains.

`require_verification=true` adds harness `RequireVerification` beside `Coder`, so a turn that
edited code and answers without a passing check since its last edit is sent back, at most twice,
to run its tests, lint, type checks, or build. While it is on, a separate harness
`RequireVerification` plugin stays off (`included in coder`). It is off by default, and with it off
the requests are unchanged. The setting is tagged `coder-require-verification`, so older builds
ignore it without deleting it. The [reference](docs/reference.md#verifying-edits) covers what
counts as an edit and a check, and the instruction the model gets.

`conversation_search=true` (the default) adds harness `ConversationSearch`
(`search_conversation_history`) beside `Coder` in interactive sessions with persistence configured,
covering this conversation (including messages dropped by compaction) and every earlier unarchived
saved session, whatever its repository, through harness `SqliteIndexedHistorySource`'s FTS5 index in
`sessions.db` (`PaxProcess.search_index`). The index is built in the background from session start,
by one Pax process at a time (`sessions.db.search-index.lock`), committing as it goes, so a build cut
short resumes. Before competing for that lock, each session's process warms the index for its own
repository (the newest sessions `RepoHistorySource` selects, for any model), so repository recall is
served from the index for those conversations, and the current one, once that scoped pass finishes,
while the full build of every other repository's sessions goes on (in this process or another holding the
lock). A search reaching past the repository, and the whole repository until its scoped pass finishes,
scans this conversation and the sessions in the same repository and its verified worktrees (or the exact
directory outside Git) as before, loading runs newest first for at most 30 seconds and ranking what it
loaded, with the result saying older messages were not searched (`HistoryMatches(total_messages=None)`).
An empty repository stays scoped to the current conversation rather than becoming a whole-store search,
and a scoped warm-up that is cancelled or fails leaves its repository scanning until a later build warms it.
Sessions with no step records (imports that were never continued) are only reached by that scan.
While it is on only by default, earlier sessions are restricted to those held with the current model
(excluding imported sessions with no recorded model), matching background naming's privacy default;
saving `conversation_search=true` in `/plugins configure coder` opts in to searching across all models:
in any repository once the index is built, and in this repository until then.
`conversation_search=false` omits the tool and its instructions. The setting is tagged
`coder-session-recall`, so older builds ignore a saved setting without deleting it.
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
run's local workspace directory (the launch directory unless the run works
elsewhere, such as an ACP session) and then in each directory above it, up to the git root,
nearest directory first: every relative folder in one directory comes before any
in the next, so `src/.claude/skills` wins over the repository's `.agents/skills`
(`CoderSettings.skill_libraries(parents=...)`). Consecutive relative folders are
searched together, so they keep their place relative to `~/` and absolute
folders. Outside a git repository only that directory is used. A non-local
workspace, or a `Skills` combined with `coder`'s, keeps the launch directory's
folders. `coder`
binds harness `Skills` with `missing_directories='skip'` and
`duplicate_names='keep_first'`, so a missing folder is skipped, a folder that is
a file, a single skill package, or unreadable is skipped with a notice, and the
earlier of two skills with one name wins. It reads the folders once when it
loads, in `prepare`, from the launch directory, for the `/skill-name` commands
and the startup notices, and harness reads them again at the start of every turn for the model's catalog. A
`/skill-name` command reads them again when it runs, so it sends the current
`SKILL.md`, and fails with a message when the skill is gone. It submits the command
line as the prompt; the next turn you start, whatever an `on_turn_start` makes of its text, reads
the skill once more when its run starts, with the line's arguments as the shell left them (`+high`
and image markers out), or the command's own if a plugin rewrote the line. A skill that is yours
takes the line's place in the prompt, as before. One whose `SKILL.md` has less than `'operator'`
authority leaves the line and follows it as a `SkillCommandPart` with its `WorkspaceSource`, as
data. A skill outside the repository (the git root above the launch directory), such as a personal
one, is yours unless a `workspace.untrusted_paths` entry covers it; one linking into the repository
has its target's authority there. A run in another workspace, such
as a sandbox's, judges the `SKILL.md` in the launch directory with the folder's trust
(`run_folder_authority`) and lowered paths. A cancelled turn sends nothing later.
`TurnStart.text` is the command line (`/review app.py`), not the rendered `SKILL.md`, so `on_turn_start`
hooks see what you typed. Text a plugin adds after the line stays after the skill. Only the turn's own run
sends the skill, never another run of the agent already going, such as a background delegate's.
Only skills with `user_invocable` (no `user-invocable: false`) get a command;
harness leaves skills with `disable-model-invocation: true` out of the model's
catalog. Frontmatter fields harness ignores, such as `allowed-tools`, belong to
other clients sharing the folders, so `coder` does not report them, and Pax
hides harness's run-start warning about them. A skill directory or `SKILL.md`
that cannot be read is skipped with a notice, and the other skills still load.
Any other error reading the folders when `coder` loads prints
`Skills are off: ...` and leaves skills out of runs in the launch directory; a
run elsewhere still loads its own, and if those fail it emits a Python warning
(`Skills are off: ...`, written to `pax.log` during an interactive session when
warnings are enabled) and leaves skills out of that run only. The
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
and `turn_end` hooks receive empty text. Resuming a session that stopped at a
pending approval or question likewise continues it in a no-prompt turn (a question is asked again; an approval
is checked again under the current permissions), so that
turn also reports `automated=True` with empty text. The editor preserves drafts and gives
queued user input priority. Reports arriving during a run stay on its native queue.

Saved settings that need features absent from this build use defaults; see
[Settings that need a feature](docs/writing-plugins.md#settings-that-need-a-feature-pluginrequires).

`repo_context` wraps harness `RepoContext` with the launch directory as the
workspace and the filenames Codex and Claude Code read: one instruction file per directory,
the first of `AGENTS.override.md`, `AGENTS.md`, `CLAUDE.md`, and `.claude/CLAUDE.md`. In a trusted folder, where it loads the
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
| `repo_context.global_file_paths` | `["~/.claude/CLAUDE.md", "~/.agents/AGENTS.md", "~/.codex/AGENTS.md"]` | JSON string list of user-global instruction files or directories loaded before repository instructions when `global_files` is `true`; use `[]` to turn them off; `~/.codex/AGENTS.override.md`, when it exists, loads in place of `~/.codex/AGENTS.md`, as in Codex; with an absolute `CODEX_HOME`, a `~/.codex/AGENTS.md` entry loads that folder's file instead |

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
`coder` only clears old tool results, so `compaction` runs beside it, listed first: the first
compaction handler to answer a request wins, and `coder`'s tool-result clearing answers whenever it has old tool results to clear, which in a tool loop is almost every time. Were `coder`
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
propagate. With `strategy` `reset`, the chain is harness `ResetCompaction` alone: `run.decision_model` adds no
`RelevanceCompaction` ahead of it, and `/compact` runs it too. The plugin also binds harness `WorkLog`, the same
instance `ResetCompaction` names in its notice, over a `SessionWorkLogStore` (`builtin_plugins/work_logs.py`):
each conversation's log in a `FileWorkLogStore` in `work-logs/` beside the settings database (in memory on a
host that saves no conversations, such as `pax acp`), and a delegated task's, an ID `host.tasks` lists or
`on_task_progress` reported running, in a folder beside the log of the conversation shown as it started, which
the session deletes with that conversation's log once `on_conversation_deleted` stops writing them, keeping in memory what a task this session still
runs logs after that. With another strategy, a capability function binds that `WorkLog` for each run whose history
holds a `ResetNoticePart`, since an earlier reset's notice still names its tools. A fork's log starts with the entries its source logged up to the last one
whose run the fork kept, copied when the session shows the fork (`on_session_start`, `on_conversation_changed`), or
at its first run in a `before_run` hook for a fork that runs unshown. The source is read from the conversation ID
the fork's copied messages carry, since no plugin moment reports a fork. The session deletes a
conversation's log whatever the strategy, also with `compaction` off. A saved `reset` is tagged `compaction-reset` (only that value, so a
build without it keeps the others). `sliding_window` is saved as `truncation`, its earlier name,
which every build reads. With `summarization` and `native` on (the default, tagged
`compaction-native`), core `NativeCompaction` leads the chain, and `/compact` without a focus first runs it
through `host.conversation.compact_history`, so the provider's compaction request reads the conversation's
prompt cache; it declines on a model without `supports_compaction_on_demand`, a `FallbackModel`, or a focus,
and a provider error falls back to the summary. With `summarization` and `in_context` on (off by default, tagged
`compaction-in-context`), harness `InContextCompaction` comes just before the summary in the automatic chain, so the
conversation's model writes the record from its own cached request; `/compact` leaves it out, so a focus still
reaches the summary. With `search_history` on and saved sessions, it also binds
harness `ConversationSearch(<session step store's search index>, scope='conversation')`, which indexes the
current conversation's changed runs on each search, so the model can search what compaction dropped from the
current conversation only; it starts no build of every conversation's index, which only `coder`'s search needs.
While `coder`'s `conversation_search` (on by default), another plugin, or a supplied agent already binds
`ConversationSearch`, `compaction` yields to it via `plugins/compatibility.py` (`YIELDS`), so this setting only
takes effect when none of those provides it, whatever the strategy. `/plugins disable compaction` turns automatic compaction, `/compact`,
and its context warning off. Its `threshold`, `threshold_tokens`, `protected_tokens` and `context_window` also
bound the web orchestrator's chat, which truncates whatever the `strategy`, and at the defaults while the plugin
is off (see **Its conversation** under the web plugin). Its settings menu edits both triggers as one **Compact at** row (`70%` or `150k`), whose
choices are shares of the window labelled with their tokens; bare `/auto-compact` opens that menu in the
terminal through `host.plugins.edit_settings`, and `/auto-compact 150k` saves `threshold_tokens` and
`/auto-compact 70%` saves `threshold` and clears `threshold_tokens`, through `host.plugins.save_settings`,
so the plugin reloads for the next turn. `/plugins configure compaction` edits its settings (`threshold`
and `threshold_tokens` as **Compact at**, `strategy`, `protected_tokens`, `context_window`,
`summarization_model`, `search_history` and `native`; see the [reference](docs/reference.md#compacting-the-conversation)) and reloads it
for the next turn. A declaration under the same name changes them too:

```text
/plugins add compaction pydantic_ai_pax.builtin_plugins.compaction '{"threshold": 0.7, "context_window": 200000}'
```

#### Custom tool guardrails

To apply a custom Python policy to Pax's stock `Coder` agent alongside
[`/permissions`](docs/reference.md#permissions), return a harness
`ToolGuardrail` from a small plugin module and target the stock shell tool name
`shell` (not `run_command` or `run_shell`):

```python
from collections.abc import Sequence

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.guardrails import GuardrailResult, ToolCallInfo, ToolGuardrail

from pydantic_ai_pax.plugins import Plugin


def block_prod_kubectl(call: ToolCallInfo) -> GuardrailResult:
    # Illustrative check only; parse flags/context properly for real enforcement.
    command = str(call.args.get('command', ''))
    if 'kubectl' in command and 'prod' in command:
        return GuardrailResult.block('Production kubectl commands are blocked by shell_gate.')
    return GuardrailResult.allow()


class ShellGate(Plugin):
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (ToolGuardrail(guard=block_prod_kubectl, tools=['shell']),)
```

Register an importable module with `/plugins add` (or drop the file into
`~/.config/pydantic-ai-pax/plugins/`):

```text
/plugins add shell_gate my_package.shell_gate:ShellGate
```

Loaded plugin capabilities bind onto the stock agent on the next prompt,
including `self` delegations, and `ToolGuardrail` still runs even after a
`/permissions` prompt is approved. When your policy is already an external CLI
program, use a [`before_tool` hook](#lifecycle-hooks-commands-from-settings) in
settings instead of wrapping a subprocess in Python: exit code `2` blocks the
call and sends stderr back to the model.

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
bindings, independently of the server OS. Transcript navigation, task controls, and
generic dialogs use those labels too. Neutral navigation hints include compact Mac
alternatives such as Fn+↓ for Page Down. `/input test` explicitly captures decoded keys without
sending, steering, interrupting, or recording draft/paste contents. Ctrl+G closes
it. See [Keyboard setup](docs/reference.md#keyboard-setup).
Drag over the question, its header, or an option, or double- or triple-click one, to
select text; releasing copies it to the clipboard without choosing an answer. Transcript
text remains selectable too.
`/plugins disable ask_user` takes the tool away and the approval picker with it, and a session
without a terminal, such as `pax --web` or piped output, never gets the tool. Settings: `questions`
(default `true`; `false` keeps the approval picker but offers no `ask_user_question`, for a session
nobody watches) and `question_timeout_seconds` (default empty, wait for an answer; harness
`AskUser.timeout`, per `ask_user_question` call, which never applies to approvals). They apply to
this picker only: while the [`web` plugin](#web-this-session-in-your-browser) is loaded, it asks the
questions instead, in the browser and this picker at once, and its own `ask_user` setting decides
whether the model may ask.

The same picker asks about the calls [`/permissions`](docs/reference.md#permissions) holds: the plugin also binds
`runtime/permissions.py`'s `approval_handler`, an `ApprovalHandler` (a core `HandleDeferredToolCalls`) whose handler
uses harness `ask_permissions` to put each held call to the answerer as a question with `Approve`, `Approve for this
session`, and `Deny`. A typed answer denies the call with that reason. For `auto` reviews, the session remembers
commands you deny in this conversation, even after compaction. The held command is printed in full above the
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
[process-scoped](docs/writing-plugins.md#one-instance-for-the-whole-process-scope--process): one server for the whole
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
`POST /api/sessions/archive` for a branch's or project's sessions at once). Archiving or deleting one an idle
live session holds closes it first, even while a browser keeps it; the terminal's, the launch, and the
default session (the one a page opened or started last), one a page shows, and a busy one, are refused (`LiveEntry.kept`). A session imported from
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
`host.directory`. `/resume ID` typed in a session still moves that session to the directory `ID`
was saved in, and `/cd DIRECTORY` (an existing absolute path) starts a new conversation
there (`host.sessions.follows_workspace`); its session-scoped plugins load again, each getting
`on_session_end` and then `on_session_start`, as on `/plugins reload`, and process-scoped ones
stay loaded. Nothing moves while a turn, a background
`/fork`, or a delegated task runs. `pax --web --resume ID` starts in that session's directory.
The [wire protocol](WEB_UI.md#wire-protocol) names each message's session and lists the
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
window's General section, `/system-prompt` its System prompt section, `/update` its About section,
the others a dialog, except where a section lists the command, as Keys & accounts lists `/keys`,
`/login`, and `/accounts`, and MCP servers lists `/mcp`. Its edits go through the menu's own
source, as in the terminal, which prints what each one saved. Any other bare command that opens a
terminal menu, such as `/model`, opens it in the terminal; the browser's model picker selects with
`/model NAME` instead. When Pax has no terminal, as for `pax --web` started from a script or
service, a command that opens a terminal menu or prompt, such as `/model add`, fails with an error
notice instead of closing as cancelled; `/login openai-codex` and a plugin's `read_line` ask in the
page instead.

In a restored transcript, a captured `!command` shows its saved output without running again.
Pax saves the command and its output as one untrusted `ShellOutputPart`.
See [reading the conversation](docs/writing-plugins.md#reach-the-conversation-and-the-status-row-hostconversation-hoststatus).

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
`master`. No scope honours `git update-index --assume-unchanged` or `--skip-worktree`, so an agent
can't hide an edit with them; only a `skip-worktree` path absent from disk (sparse checkout) keeps
its bit. It uses the same column as Monty and plugins' side panels, so opening one closes the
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
session's folder (`host.directory`) that best match what follows (`GET /api/sessions/ID/files?q=`):
the files Git tracks or would add in a checkout, so `.gitignore` applies, or elsewhere a walk that
skips hidden folders, `node_modules`, and `__pycache__`. Picking one puts `@PATH` in the prompt, sent as text for the agent to read with
its tools. The `/complete` route, the terminal's Tab completion, is unchanged.

The **Settings** window (the gear in the sidebar's footer, or ⌘,) lists its sections on the
left; each has its own address, such as `#settings/general` or `#settings/plugins`. **General** is `/set`'s
menu, from `host.command_menu('set')`, grouped by the part of each key before its dot.
**MCP servers** (`#settings/mcp`) is `/mcp`'s menu, from `host.command_menu('mcp')`: one row
per server, each an action whose dialogs run `/mcp`'s subcommands; see
[Connect MCP servers](#connect-mcp-servers).
**System prompt** is `/system-prompt`'s menu, the one the terminal runs: your instructions in a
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

- A plugin that [declares its settings menu](docs/writing-plugins.md#offer-a-settings-menu-def-settings_menuself)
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
  saved at once, then the plugin is loaded again with it. A deprecated `configure()` override opens
  in the terminal from the panel's **Open its menu**; `pax --web` has no terminal to open it in.

Plugins' [side panels](docs/writing-plugins.md#show-a-page-beside-the-conversation-get_side_panels) each get a button
at the top right; Cmd/Ctrl+Shift+L toggles the first one, such as `observability`'s Logfire live
view. A panel sits on the right, resized by dragging its left edge; the browser remembers which
one is open and how wide. A page that allows the web UI to frame it shows inside the panel;
others open in a window beside this one, which follows the panel as its page changes. The page's
own `Content-Security-Policy` admits frames from `https:` and loopback `http:` pages only.
Opening a side panel closes the Changes panel or Monty, which use the same column. The page lists the
panels of the session it shows (`GET /api/sessions/ID/panels`), each view awaited as that session's.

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
The port and token go to the new build in the `CLAI_RELAUNCH_WEB` environment variable (a build reads
`PAX_RELAUNCH_WEB` first; the legacy name lets a downgrade take them over), which only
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
included), `turn_items` (the items since the last turn the view saw start; after a snapshot of the same
conversation that follows that turn's end, still that turn's items, also as `ended_turn`), `running`, `queue` (the
input the server holds for later), `questions`, `dialogs`, `notices` (command results, the latest 100), `last_turn` (how
it ended, with its usage), and `session`. `wait(timeout=)` returns `'idle'` once no turn runs, nothing
sent through the view is still queued, and the server's queue is empty, `'asking'` while a question
or dialog waits (question requests whose IDs are in `ignoring=` do not count, though the view is not
`'idle'` while one is open), `'timeout'`, or `'closed'` once the connection ended. `send`, `answer`,
and `answer_dialog` go through the view so `wait` counts what they started or closed. A program that
delivers a message to the session itself, with `LiveSession.send_message`, passes what it returned to
`sent_message(delivery)`, so `wait` counts a turn the message starts.

### `worktrees`: checkouts for sessions of their own

The built-in `worktrees` plugin (`pydantic_ai_pax.builtin_plugins.workspaces`) starts disabled.
Enable it with `/plugins enable worktrees`. A worktree is a checkout of a repository on its own
branch, for sessions of their own: the web UI lists it under its repository, on its branch, as any
other worktree, and its sessions are live sessions of the same Pax.

| Command | Does |
|---|---|
| `/worktrees` or `/worktrees list` | every worktree: its ID, kind, branch, and folder |
| `/worktrees create KIND [REPO [REF]]` | check out REPO at REF on a new branch named after the worktree's ID; the kind's own repository and ref fill in what is left out; a relative REPO is in the session's folder |
| `/worktrees destroy ID` | remove the checkout (or keep it, as the kind says) and forget it; the branch is kept. Before removing the checkout it closes this Pax's live sessions there, so run it from a session outside the checkout: in one of its own, it refuses. A kept checkout's sessions go on |

**Kinds.** The settings are named kinds of worktree, each a backend with its options, edited in
the settings menu (`/plugins configure worktrees`, or the web UI's plugins panel), which also adds
and removes kinds. `local-worktree` is the only backend so far: a linked Git worktree on this
machine. The default settings have one kind of that name:

| Option | Default | Meaning |
|---|---|---|
| `repo` | empty | the repository when `create` names none: a local path, or a URL |
| `ref` | empty | the branch, tag, or commit to start from when `create` names none; empty is the repository's `HEAD` |
| `root` | empty | the folder checkouts go in, an absolute path; empty is `.worktrees/` in the repository, as for `pax --worktree` |
| `branch_prefix` | `pax-` | each worktree's branch is this prefix and its ID |
| `teardown` | `remove` | `destroy` removes the checkout, uncommitted changes included, or `keep`s it |

A session in a workspace runs on the model any new session starts with. Settings saved by an older
Pax with a `model` option still load; the option is ignored.

A local path is checked out from that repository. A URL is cloned once into
`$XDG_STATE_HOME/pydantic-ai-pax/workspaces/clones/` and fetched again for each new workspace, with
your own Git credentials; a REF names `origin`'s branch first. Destroying the last workspace checked out
from a clone deletes the clone, unless a branch, tag, stash or detached `HEAD` there holds commits no remote branch has, or Git cannot tell. The new branch tracks nothing, so the
first push names its remote branch.

**The registry.** Each workspace has a folder in `$XDG_STATE_HOME/pydantic-ai-pax/workspaces/registry/`
(`~/.local/state/...` by default), readable by your account alone, holding `workspace.json`: kind,
repository, ref, branch, folder, creation time, teardown, and `conversation`, the saved session the
orchestrator runs there, if any. Every Pax reads the same folders, so a workspace made in one
session can be destroyed from another. `destroy` removes only a checkout named after the workspace
directly inside the folder it was made in, and only when `git worktree list` shows that folder as a
linked worktree, through `git worktree remove`. A `create` whose record fails to save, or is cancelled, removes its
checkout and deletes its new branch.

**From another plugin.** `pydantic_ai_pax.builtin_plugins.workspaces` exports `Workspaces`, what
`/worktrees` calls, built from the kinds: `Workspaces(kinds=settings.kinds)`. Read the user's kinds
from `host.plugins` (the `worktrees` row's `settings`, a `WorkspacesSettings`). Its methods:
`listing()`, `get(id)`, `create(kind=, repo=, ref=, base=host.directory)` (a relative `repo` is in
`base`), `attach(id, conversation)`, which records the session run there, and
`destroy(id, live=host.live)`, which closes the live sessions in the checkout before it removes it
(refusing, with none closed, when the session asking is one of them), each returning
a `Workspace` record. A new backend implements `backend.Backend`: `create` and `destroy(workspace, *, branch=False)`,
which with `branch=True`, as a failed or cancelled `create` calls it, also deletes the new branch.
`configured(host.plugins)` builds that `Workspaces` from the loaded plugin's settings, or returns
`None` while it is off.

**In the web UI.** While `worktrees` is on, the sidebar lists each worktree's checkout under its
repository's project, as a worktree group named after its branch, even before any session ran
there, so **New session** in that group starts one in the checkout. A search lists sessions only.

### Orchestrator: an agent that runs workspaces

The web UI (`/web`, or `pax --web`) has an **Orchestrator** button in the sidebar, right below
**New session**. It opens the orchestrator chat in the main pane; clicking a session goes back. The
orchestrator is an agent of its own, separate from the session's: its own conversation, its own
instructions (manage workspaces, give their agents tasks, watch, follow up, report back, ask before
destroying one, clean up saved sessions by archiving them), and only the tools below plus
`ask_user_question`. It has no shell, file, code mode, or other Pax tools, and the session's agent,
in the terminal or the browser, gets none of these.

It works over the `worktrees` plugin's registry and kinds, so it needs that plugin on; while it is
off, the chat says so and **Enable workspaces** turns it on. It works for the whole Pax, not one
session, so it runs on the model a new session starts with (`host.default_model()`: the saved
default, which `/set model NAME` changes, else the agent's own). One turn runs at a time, with a small
dot on the sidebar entry meanwhile. The chat takes no message until it ends; the stop button or Esc
stops it, keeping what ran so far. **New chat** starts over; the workspaces stay.

Each workspace gets one session, a live session of this Pax started in its checkout, which the
sidebar lists under its repository with the others; you can open it and type there too. The
orchestrator follows it in-process as a page would, through `web.local_client.LocalClient`, which
has `WebClient`'s methods, so the same `SessionView` drives it. It follows a workspace's session only
while a tool call uses it or a turn it sent runs, so an idle one can close or be archived; **New chat**
stops following them all. A session that closed, idle or from the sidebar, opens again from its saved
state on the next tool call, and one you switch with `/new` or `/resume` is followed into its new
conversation. A tool
card that names a workspace has an **Open** button that shows that session in the main pane.

`session_start` and `session_send` track the session's work on the run's `ctx.in_flight` as detached
work (kind `pax_session_turn`), settled once that session is no longer busy. The run lists it but
neither waits for nor cancels it; a later run that prompts the same workspace takes it over.

| Tool | Does |
|---|---|
| `workspace_list()` | every workspace, and the kinds the model may make |
| `workspace_create(kind, repo='', ref='')` | a new workspace; nothing runs in it yet |
| `workspace_destroy(workspace)` | stop following its session and remove it, closing its sessions when the checkout goes, only once the user confirmed (below) |
| `session_start(workspace, prompt)` | open its session, starting one in the checkout if it has none, and send `prompt` |
| `session_send(workspace, text)` | another prompt, which a running turn reads before it ends; one that is interrupted or fails first leaves it for the next turn |
| `session_read(workspace, last=5)` | in short: whether a turn runs, how the last one ended, what is asked, and the last items, each cut to 600 characters |
| `session_wait(workspace, timeout=300)` | wait, up to an hour, until the turn ends (then its final answer, or its error), the session asks something, or an approval first waits for you; also names the other workspaces this run prompted that are still busy |
| `session_interrupt(workspace)` | stop the running turn, with `LiveSession.interrupt(hold=False)`: unlike after Esc, the session doesn't wait for your next prompt, so the next `session_send` starts a turn |
| `session_answer(workspace, request, answers=None)` | answer a question request, not an approval (below); no `answers` declines |
| `sessions_find(query='', project='', older_than_days=None, include_archived=False, limit=50)` | saved sessions of every project, from `host.sessions`, as a table: ID, title (with `(from Claude Code)` or `(from Codex)` for an imported one), project, worktree, last active, live state (`no` when not live), archived; `(kept open)` after the title marks a session the terminal or a page shows, or the launch or default one |
| `sessions_archive(ids)` | archive them, closing an idle live one first as the sidebar does, reporting each one archived and each refused (`(kept open)` ones, busy ones) with the reason |
| `sessions_unarchive(ids)` | list them again |

**Cleaning up sessions is archiving.** Archiving can be undone, so it needs no confirmation; the
orchestrator is told to archive when asked to clean up or delete sessions. No tool deletes a
session, and archiving removes no folder or worktree; only `workspace_destroy` removes a checkout,
that of a workspace the orchestrator made. Each change refreshes the sidebar.

**Destroying asks you.** `workspace_destroy` refuses until an `ask_user_question` answer in the
orchestrator's current turn picked the option `Destroy ID`, without `Keep ID`, for that workspace;
the model is told to ask that way. Its questions show only in the orchestrator chat and only you
answer them there, never the terminal. An answer saved in the chat file from an earlier turn
counts for nothing.
A workspace's session can write the saved chat file and the
registry like any file of yours, so outside `/permissions full` a session's write to either asks you
first, and under `full` it does not.
**It speaks as itself.** `session_start` and `session_send` deliver the prompt with
`LiveSession.send_message` as a message from the peer `orchestrator`, as `pax sessions send` does,
never as your typed input, and `session_answer` answers with `AskUserResponse.answering_agent` set,
so the session's model reads both as the orchestrator's words, not yours, and never as your consent or
approval. A prompt is at most 16 KiB of UTF-8, and a session holds at most 50 unread messages. A
session with `sessions.accept_messages` off takes none of its prompts: the tool says so, and the
orchestrator asks you to turn it on or prompt the session yourself. Its prompts don't
title the session, and the session's page doesn't show them yet; its terminal does.
`session_start` and `session_send` send prompts only: a `/command` or a `!` shell line would reach the
session's model as the orchestrator's text, never run, so the tools refuse both before starting a
session, and the model asks you to run it yourself. A settings dialog you open in the page never shows to the orchestrator.

**Approving is yours.** An approval a workspace's session asks for waits for you in that
session's page or the terminal: a tool call `/permissions` holds, a `requires_approval=True` tool's
call, or a plan to leave plan mode with. `session_read` and `session_wait` report it as waiting for
your approval, not as a question, with the tool, action, and command or plan it would allow;
`session_wait` returns for it once, then keeps waiting until you have answered and the session
moves on. `session_answer` checks whether a request is such an approval
and, when it is, returns a message saying only you can give it. The model is told to pass that on to
you. It still sends the session prompts and reads its output, which can steer that session's model.

Problems (an unknown workspace, a session that cannot be followed) come back as `Error: ...` lines
rather than failing the run.

**Its conversation** is one file, `$XDG_STATE_HOME/pydantic-ai-pax/orchestrator.json`, readable by your
account alone, in Pydantic AI's message-history JSON. It survives a reload and a restart and never shows
among the saved sessions or in `/resume`. Every Pax with the web UI has the same chat: each turn
starts from the file as it is then, which an open page catches up to, and saves it when it ends,
unless another Pax changed the file meanwhile: that turn then fails and is not kept, rather than
writing over the other Pax's, and the page shows the other Pax's chat. Saves take a lock beside the file,
so two Pax processes never both save over the same chat.
Past the threshold the `compaction` plugin's saved settings set (its defaults while it is off), against
the context window `/model settings` saved for the model, the orchestrator drops its oldest messages,
leaving a note in their place, so the file and its context stay bounded.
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
`/github` says where the token comes from, or why there is none.
You never need to reinstall it.

The menu is the [shared field editor](docs/writing-plugins.md#offer-a-settings-menu-def-settings_menuself)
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
never runs as the wrong account. `/keys` refuses to rename the key the plugin's
`token` names, but does not stop you deleting it. Neither sign-in uses your `/login github-copilot` login,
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
/google-workspace
```

The settings menu is full-screen with one row per setting. Up/Down moves, Space
cycles eligible choices, Enter edits a row, `r` puts a row back to its default, and
**Save & close** or Esc leaves. Each change is saved to the plugin's declaration as soon as you make it and applies
from the next turn, without reloading. Run `/google-workspace` again at any time
to change a setting or pick a different key; `/google-workspace status` shows the key and options without opening it. The same rows show in the
[web UI](#web-this-session-in-your-browser)'s plugins panel, where Access token key
and Products have a **Change…** button: the key picker, the masked token prompt,
and the products checklist open as dialogs in the page.

| Row | Stored as | Default | Does |
|---|---|---|---|
| Access token key | the key's name, in the credential store | `GOOGLE_ACCESS_TOKEN` | which `/keys` entry holds the Google OAuth access token |
| Products | `services` | `gmail, calendar, drive` | a searchable checklist of `gmail`, `drive`, `docs`, `sheets`, `slides`, `calendar`, `chat`, `people`; Enter toggles one and saves it, **Done** or Esc goes back, and at least one stays on |
| Read-only tools | `read_only` | `true` | keep only the tools Google marks as read-only |
| Server instructions | `include_instructions` | `true` | pass the Google servers' own instructions to the agent |

Pax runs MCP tools without asking first, so `read_only` defaults to `true`. Set it to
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

The plugin loads without a token so that `/google-workspace` is available, and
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
[settings menu](docs/writing-plugins.md#offer-a-settings-menu-def-settings_menuself). `c` in
`/plugins` and `/plugins configure pylon` reopen it at any time to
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
| Read-only tools (`read_only`) | `true` | keep only the tools Pylon's server labels read-only; settings saved before read-only became the default keep the choice they were saved with |
| Server instructions (`include_instructions`) | `true` | pass Pylon's own server instructions to the agent |

`/pylon` (or `/pylon status`) prints the current setup without opening the menu, and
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

Only the key's name is saved, in the credential store beside the compatible-server and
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
  you save it again. Replace or delete keys in `/keys`; a key Day AI uses
  cannot be renamed. Plugins that name the same key share one value.
- **Browser sign-in**, the default. This keeps the tokens in the OS keyring
  (credential `mcp-day_ai`), the way `/mcp` signs in to an OAuth server, so
  later sessions reuse and refresh them. It is saved as `{"auth": "oauth"}` and
  keeps using the browser even when `DAY_AI_ACCESS_TOKEN` is saved. Choosing
  **browser sign-in** in the menu signs in: if you are not signed in yet, the
  browser opens right away, behind a waiting screen. Esc
  cancels it, and a failed sign-in is reported in the menu. `/day-ai login`
  signs in the same way at any time, `/day-ai logout` signs out, and `/day-ai`
  shows whether you are signed in, or which key a key setup uses. Loading and prompts never open the browser:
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
reopens it later, with no reinstall, and `/slack` shows how Slack connects. Press `/` to search. Outside search, Space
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

The menu is the [shared field editor](docs/writing-plugins.md#offer-a-settings-menu-def-settings_menuself)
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
the openai-compatible and openrouter connections. Create the key with PostHog's "MCP Server"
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

`c` in `/plugins` or `/plugins configure grain` opens the settings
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
   named key, the way `openai-compatible` and `openrouter` connections can. Choose "No API
   key" to go back to the browser sign-in, which starts then unless you are signed in.
3. A browser sign-in, made with `/grain login` or "No API key", behind a waiting screen that
   shows the sign-in URL in case the browser does not open (over SSH, for
   example) and that Esc cancels. The tokens go to the OS keyring (or Pax's
   private credential file when there is no keyring), the way `/mcp` OAuth
   servers keep theirs, so later sessions refresh them instead of signing in
   again. Loading and prompts never open the browser: until you sign in, runs
   have no Grain tools and the session start says how to sign in.

`/grain` (or `/grain status`) says which of the three this session uses. `/grain logout`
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

### `advisor`: consult a second model

`advisor` (`pydantic_ai_pax.builtin_plugins.advisor`) gives the model harness's
[`Advisor`](../pydantic_ai_harness/pydantic_ai_harness/advisor/README.md): an `advisor` tool it
calls to ask a second model, usually a stronger one, about a hard or high-impact decision. The
model decides when to call it; ask for a consultation in your prompt when you want one. It starts
disabled. Turning it on (Space in `/plugins`, or `/plugins enable advisor`) opens its settings menu,
and `/plugins configure advisor` (or `c` in `/plugins`) opens it again later.

| Row | Setting | Default | Does |
|---|---|---|---|
| Advisor model | `model` | not set | the model to consult, named as in `/model`: `PROVIDER[@ACCOUNT]:MODEL` or `chain:NAME` |

Until a model is set, the plugin adds no tool and loading it prints a line naming
`/plugins configure advisor`.

Pax builds the advisor model at the start of every prompt the way `/model` builds a model, so
a `/keys` entry saved for it in `/model settings`, a `/login` sign-in, an account (`@work`), a
plugin's model prefix, or a saved chain all work, and a change to any of them applies to the next
prompt. What `/model settings` saved for that model, such as its effort, temperature, or a
`custom_params` entry like `store: false`, applies to every consultation Pax sends as a separate
request. The exception is an `anthropic:` or `openrouter:` advisor the provider's own advisor tool
runs (see below), which takes none of them.
A name Pax cannot build, such as a chain that no longer exists, fails the prompt with an error
that names the model and `/plugins configure advisor`. `/plugins add` with
`pydantic_ai_harness.advisor:Advisor` would instead build the model from environment variables
alone.

What the advisor sees, and where it goes:

- Usually the model writes a consultation prompt, and Pax sends only that prompt to the advisor
  model's provider, with the advisor's own instructions and none of the agent's tools. That prompt
  can carry anything from the conversation the model chooses to include, so choosing an advisor on
  another provider sends that text to that provider too.
- When the advisor is named as `anthropic:MODEL` or `openrouter:MODEL` with no key, endpoint, or
  account saved for it, and the conversation's model runs on the same service and supports it, that
  service's own advisor tool runs inside the model's request instead. It sees the whole transcript.
  On Anthropic, nothing leaves Anthropic; on OpenRouter, the transcript goes through OpenRouter to
  the advisor model's upstream provider.

A consultation's requests and tokens count toward the run's usage and its `run.request_limit`, as
the agent's own requests do. `/cost`, `/usage`, and the status row's cost are read from the
conversation's saved responses, and a consultation's response is not one of them, so they leave
out what consultations cost.

The setting can also be given up front:

```text
/plugins add advisor pydantic_ai_pax.builtin_plugins.advisor '{"model": "anthropic:claude-opus-4-8"}'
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
/plugins add web_search pydantic_ai_harness.keenable:KeenableSearch '{"max_results": 10}'
```

That declaration is not deferred: its tools are in every request.
`/plugins remove web_search` brings the built-in back. Enable one web search
plugin at a time: `ExaSearch`, `YouSearch`, and core's `WebSearch` also name their
tool `web_search`, and an agent with two tools of the same name fails its run.

### `browser`: drive a local Chrome or Chromium tab

`browser` (`pydantic_ai_pax.builtin_plugins.cdp_browser`, formerly `cdp_browser`)
gives the agent harness's
[`CDPBrowser`](../pydantic_ai_harness/pydantic_ai_harness/cdp_browser/README.md):
Chrome DevTools Protocol commands (`browser_cdp`) on your installed Chrome or
Chromium, with no extra Python dependency. Like the hosted integrations, `browser`
is deferred: the model sees one catalog line, `browser`, and loads `browser_cdp`
when a task needs it.

It starts disabled. `/plugins enable browser` turns it on for the next prompt,
`/plugins disable browser` turns it off, and `/plugins configure browser` opens
its settings menu (`headless`, `chrome_path`, `chrome_sandbox`,
`allowed_domains`, and `block_private_addresses`). Enabling it starts no browser
at launch; Chrome availability is checked only when the model loads `browser`,
returning setup guidance if no Chrome or Chromium binary is found.

Once used, one browser instance stays open for the session (delegated tasks share
its tab one command at a time) and closes when the session ends or the plugin
unloads. It can upload files from the workspace; uploading a file outside the
workspace, or any upload in a `/workspace` sandbox conversation, asks for approval
in every permission mode.

**Where it can go.** By default the browser refuses private, loopback, link-local,
and other reserved addresses (`block_private_addresses: true`). Set
`allowed_domains` to limit top-level navigation and page data requests (`fetch`,
XHR, EventSource, `sendBeacon`, WebSocket) to specific domains and their
subdomains, or set `block_private_addresses: false` to reach a local dev server.
Neither setting is a security boundary: `allowed_domains` does not limit passive
subresources (images, scripts, styles) or sub-frame documents, so a page can still
send data out in those URLs, and speculative connections, `103 Early Hints`, and
non-HTTP/WebSocket traffic remain outside the guard. See
[Egress and SSRF](../pydantic_ai_harness/pydantic_ai_harness/cdp_browser/README.md#egress-and-ssrf)
for everything the guard covers (including its local SOCKS5 proxies against DNS
rebinding) and what it leaves open.

**Untrusted pages.** [`/permissions`](docs/reference.md#permissions) holds every
browser tool call for approval outside `full` mode and while plan mode is on.
Chrome runs where Pax runs, including for a
[`/workspace`](docs/reference.md#sandboxes-workspace) conversation: pages load
over this machine's network, not the sandbox's, so a server the model starts in
the sandbox is out of the browser's reach. Chrome's renderer sandbox stays on
unless you set `chrome_sandbox: false`. Saved `cdp_browser` settings carry over
automatically; legacy Playwright `browser` declarations preserve their settings
(migrating `chromium_sandbox` to `chrome_sandbox`) but start disabled so you opt
in explicitly with `/plugins enable browser` given `CDPBrowser`'s session-long
browser state and workspace uploads in `full` mode.

### `macroscope`: local code review through Macroscope

`macroscope` (`pydantic_ai_pax.builtin_plugins.macroscope`) gives the agent harness's
[`Macroscope`](../pydantic_ai_harness/pydantic_ai_harness/macroscope/README.md)
capability (`run_macroscope_review` tool), deferred under the `macroscope` catalog
entry, plus a `/review [base or focus]` command that asks the model to run a
review on the current branch, validate each finding against the real code, and fix
confirmed issues.

It starts disabled; `/plugins enable macroscope` turns it on for the next prompt. Like the
browser built-ins, the review tool is held for approval outside `full` permission mode or
while plan mode is on. It needs the `macroscope` CLI installed and signed in, in the workspace
(run `macroscope` once to finish setup). The harness runs it through a POSIX `sh`, so the
workspace needs one. Loading never installs the CLI or opens a sign-in flow, and a missing or
unsigned-in CLI surfaces harness `UserError` when the tool runs.
Running a review uploads the current branch's diff to Macroscope's service.

The plugin has no settings. To pass `Macroscope` options such as `base`, `command`,
or `timeout`, declare `pydantic_ai_harness.macroscope:Macroscope` under the same id
(which replaces the built-in and its `/review` command, and is eager unless you add
`"defer_loading": true`); `/plugins remove macroscope` brings the built-in back.

### `spend_limits`: a budget per run or conversation

`spend_limits` (`pydantic_ai_pax.builtin_plugins.spend_limits`) gives the agent harness's
[`SpendLimits`](../pydantic_ai_harness/pydantic_ai_harness/spend_limits/README.md) capability,
built with `SpendLimits.from_spec` from the budgets you save. It starts disabled; turning it on
(Space in `/plugins`, or `/plugins enable spend_limits`) opens its settings menu, and `c` in
`/plugins` or `/plugins configure spend_limits` opens it again.

| Row | Setting | Default | Does |
|---|---|---|---|
| Budgets | `budgets` | `[]` | a JSON list of budgets, each with a `window` and a `usd` or `tokens` ceiling |
| Unpriced models | `on_unpriced` | `zero` | what a response from a model with no known price does: `zero` counts it as $0 and marks the total, `raise` stops the run |

Each budget takes these keys:

| Key | Meaning |
|---|---|
| `window` | `run` (one prompt, with its tool calls, retries and delegated tasks) or `conversation`; required |
| `usd` | ceiling in US dollars, as a string or a number |
| `tokens` | ceiling in total tokens |
| `name` | tells apart two budgets on one window, such as a strict and a loose one |

A task the model delegates with `delegate_task` is charged to the prompt and conversation that
started it, whichever agent runs it, so one prompt and its delegated tasks share one `run` budget.

A budget with neither ceiling only counts. `day`, `month` and `total` windows are refused when you
save them: Pax keeps the counters in memory, so their counts would start again from zero whenever
Pax restarts. For the same reason a `conversation` total covers what this live session spent on the
conversation: resuming it after a restart or after its session closed idle (an hour with no
activity), or changing these settings, starts its count again.
Harness's own checks run when you save, too, so two `usd` ceilings on one counter are refused with
the reason.

```text
/plugins add spend_limits pydantic_ai_pax.builtin_plugins.spend_limits '{"budgets": [{"usd": "2", "window": "run"}, {"usd": "10", "window": "conversation"}]}'
```

Prices come from [genai-prices](https://github.com/pydantic/genai-prices), one response at a
time. Once a recorded response reaches a ceiling, the next model request is refused: the request
that crossed it completes, so a total can end a little past its ceiling. The turn then fails with
harness's `SpendLimitExceeded` message, such as `Budget 'default' exhausted for this run: spent
$2.0125 of $2`, and a line pointing to `/plugins configure spend_limits`. A headless `pax -p` run
prints the message on stderr and exits with status 1. The next prompt starts a new run, so a `run`
budget applies to it afresh.

The status row shows each budget's spend in the shown conversation against its ceiling, as
`spend: run $0.0125/$2.0000, conversation $0.3100/$10.0000`; a token ceiling reads `1,050/5,000
tokens`. A response with no known price, from a local or custom model, counts as $0 under
`zero`, so a USD total is marked as a lower bound, `>=$0.0000/$2.0000 (1 unpriced)`; a token count
is exact either way. With no
budgets the plugin adds nothing to the row. The row's own [`cost`](docs/reference.md#usage-and-cost) figure is
the retained history's price, which a rewind or compaction changes; these totals count every
billed response and never go down.

### `pydantic_ai_docs`: Pydantic AI docs on demand

`pydantic_ai_docs` (`pydantic_ai_pax.builtin_plugins.pydantic_ai_docs`) gives the agent harness's
[`PydanticAIDocs`](../pydantic_ai_harness/pydantic_ai_harness/pydantic_ai_docs/README.md)
capability: a `read_pyai_docs` tool that returns one Pydantic AI docs page
(capabilities, hooks, tools, advanced tools, toolsets, or the agent) as markdown,
for writing or changing Pydantic AI code without relying on what the model
remembers. It starts disabled; `/plugins enable pydantic_ai_docs` turns it on for
the next prompt. Once enabled, the model sees one catalog line and loads the tool
with `load_capability` when it needs it.

Where the pages come from is decided at the start of each run:

- When the repository the session works in has a `docs/` folder at its root (the
  folder with `.git`, or the session's folder outside a repository) holding every
  page the tool serves, as a Pydantic AI checkout does, the pages are read from
  it, so they match the code you are working on. A `docs/` with only some of
  them, such as a project's own `docs/agent.md`, does not count.
- Otherwise the capability's defaults apply: the checkout the
  `PYDANTIC_AI_HARNESS_DOCS_PATH` environment variable names, else the page on
  GitHub at the tag of the installed `pydantic_ai` release, which needs network
  access.

A page the local `docs/` lacks, or that a [sandbox](docs/reference.md#sandboxes-workspace)
conversation cannot see, is fetched from GitHub the same way. Pages reach the
model as tool output, the same as a file `read_file` returns, whether or not you
[trust the folder](docs/reference.md#folder-trust); the tool's instructions are
fixed text, and nothing from the repository goes into them.

The plugin has no settings. To read another Git ref of the GitHub docs, such as
`main`, declare `PydanticAIDocs` under the same id, which takes the built-in's place:

```text
/plugins add pydantic_ai_docs pydantic_ai_harness.pydantic_ai_docs:PydanticAIDocs '{"remote_ref": "main"}'
```

That declaration is not deferred: its tool is in every request.
`/plugins remove pydantic_ai_docs` brings the built-in back.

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
offers one (see [settings menu](docs/writing-plugins.md#offer-a-settings-menu-def-settings_menuself)).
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
| `/plugins remove NAME` | forget an installed declaration, keeping any Git checkout on disk; persistently disable a drop-in (delete its file yourself to remove it); reset a built-in or project-declared plugin to its declaration. Removing a built-in, a module declaration (loaded or not), or a loaded Git or project plugin also forgets the key choices and sign-ins its `credentials` lists, which `disable` keeps; a drop-in removal is a disable, so it keeps them |
| `/plugins enable NAME` / `disable NAME` | load or unload, remembered across restarts; enabling (like `add`) opens the plugin's settings menu if it has one |
| `/plugins configure NAME` | open a loaded plugin's settings menu, if it has one (in a Pax session only); `enable` and `add` open it too |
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
  one loaded at start; its `reason` (`startup`, `enabled`, `reloaded`, or
  `requested`) says which.
- Unload drops everything the plugin declared (commands, capabilities,
  renderers, status segments, spinners, and model providers), then runs
  `on_session_end`. Nothing else is touched.
- `/plugins` can load and unload during a turn. The agent run already in
  progress keeps the capabilities it bound when it started, so a plugin's tools,
  instructions, and hooks join or leave the agent on the next prompt. Everything
  else changes at once. A plugin unloaded mid-turn gets `on_session_end` once
  the turn ends, even if it was cancelled, because the run may still use what it
  declared. A reload mid-turn can therefore start the new instance before the
  old one ends, which is one more reason to keep state on the instance.
- A plugin's code that `/plugins` runs mid-turn (`on_session_start`,
  a deprecated `configure()` override) can use `host.full_screen()`; the command already owns the
  screen, so the block does not wait for it.
- Drop-in entry modules load from current source. Installed entry modules use
  `importlib.reload`, which retains globals absent from the new source. Keep
  plugin state on the instance, set up in `__init__`.

## Writing plugins

How to write a plugin, everything it can declare, and how to test it: see
[Writing Pax plugins](docs/writing-plugins.md). Defining a plugin class checks it: a `scope`
other than `'session'` or `'process'` raises `ValueError`, and a `Plugin[...]` settings argument
that is not a pydantic `BaseModel` raises `TypeError`. Every moment's event but `TurnStart` is frozen.
For a batched post-interrupt turn, `on_turn_start` fires once per entry (primary plus each batched
follow-up) and `on_turn_end` fires once with `TurnEnd.text` set to the accepted entries joined by
`\n`; any extra entry whose `TurnStart` fired but that does not join the batch (cancelled, failed,
blank, overridden, or edited/removed while hooks awaited) gets a matching
`TurnEnd(outcome='cancelled')` and, if still queued, runs on its own turn later.

## OpenAI- and Anthropic-compatible servers

Open `/model add`, choose `openai-compatible` for a server with OpenAI's Chat Completions API, such as vLLM, SGLang, or LiteLLM, or `anthropic-compatible` for one with Anthropic's Messages API, then enter a trusted HTTP(S) server root or `/v1` URL, and optionally a token. Pax queries `/v1/models` and opens a searchable model picker. HTTP sends tokens unencrypted; use HTTPS outside trusted local networks.

An `openai-compatible` model retries each failed request up to 5 times, with exponential backoff and jitter. Besides the usual transient errors (408, 409, 429, 5xx, and connection errors), it retries 403, which a gateway in front of the server, such as Cloudflare, can return under load even for a valid key. A 401 fails at once, and a key that keeps getting 403 fails after the last retry. An `anthropic-compatible` model uses the Anthropic SDK's default retries, which do not retry 403, and refuses to run while `ANTHROPIC_CUSTOM_HEADERS` is set, since the SDK would send those headers, which may hold another service's token, to this server.

An `openai-compatible` model gets Pydantic AI's [OpenAI-compatible model profile](https://ai.pydantic.dev/models/compatible-apis/#other-endpoints), picked from the model name.

`vllm` is the deprecated earlier name of `openai-compatible`: saved `vllm` connections, `/login vllm@PROFILE`, and `vllm:` models keep working, and `/model add` offers a saved `vllm` connection to reuse for `openai-compatible`. A `vllm:` model keeps vLLM's model profile, which sends no file content parts and sends `include_reasoning: false` when thinking summaries are off.

## openrouter connection

Open `/model add`, choose `openrouter`, then choose **Sign in with browser** or **Use or enter API key**. Browser sign-in opens OpenRouter's [PKCE authorization flow](https://openrouter.ai/docs/use-cases/oauth-pkce) and receives an authorization code on a temporary loopback listener. Pax exchanges the code for a user-controlled API key over HTTPS. If the browser cannot reach Pax (for example over SSH), paste the final callback URL or authorization code into the terminal. If no browser opens, open the printed authorization URL manually. Login times out after five minutes; Ctrl+C cancels it. You can revoke the generated key on OpenRouter.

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
and uppercased automatically, so `my_lab_key` becomes `MY_LAB_KEY`. Use letters,
numbers, and underscores, starting with a letter or underscore. Saving an existing
name asks before replacing it. Ctrl+C or Ctrl+D cancels without saving. Do not put
the secret on the command line.

Consumers store a key's name, not its value, and look it up each time they
connect, so replacing a value in `/keys` updates every consumer and a deleted key
makes them fail with an error. Renaming a key that a compatible server, OpenRouter, a hosted
endpoint login (`/login deepinfra` and the like), a model's `api_key`, or a plugin uses is refused
until they are pointed at another key. Several
consumers can share one entry: name keys with the conventional variable name for
the service, such as `LINEAR_API_KEY` or `GITHUB_TOKEN`, and every plugin for that
service can pick the same entry. The names are labels only; Pax does not export
them as environment variables.

When saved keys exist, a compatible server's token prompt, OpenRouter's **Use or enter API key** flow,
and plugins such as [`google_workspace`](#google_workspace-gmail-calendar-and-drive-tools),
[`grain`](#grain-meetings-with-a-saved-sign-in), [`linear`](#linear-issues-and-projects),
[`logfire_mcp`](#logfire-query-your-telemetry), [`notion`](#notion-workspace-tools),
[`pylon`](#pylon-support-issues-and-accounts-in-pylon), and
[`slack`](#slack-your-slack-workspace-as-you) show a
searchable list of names. Choose one, enter a different key privately, or
choose **No API key** for a compatible server. When `/keys` is empty, a compatible server still
offers **Enter an API key** and **No API key**, and names the entry a typed key is saved as.
Esc closes the picker without connecting. Browser
login flows are unchanged. Select keys only for endpoints you trust.

Named keys use the existing credential backend, separate from provider logins and
SQLite settings. If no OS keyring exists, Pax warns that it saved them in the
per-user `0600` plaintext file `credentials-api-keys.json` in its config directory.
Key values never appear in the picker or confirmation. Names are labels, not
exported environment variables. Selecting a saved key stores a reference, not a copy. Discovery and each new
turn resolve its current value. Replacing a key updates connections that reference
it. Deleting it makes those connections fail until you restore the same name or
reconfigure them. Keys referenced by saved connections, `/model settings`, or plugin settings,
such as Pylon's or `logfire_mcp`'s, cannot be renamed. One named key can serve several connections and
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
with a provider, so no real model is called `add` or `settings`. `/add_model`
and `/model_settings` remain as deprecated spellings of `/model add` and
`/model settings`.
Choose **Custom model...** to enter a provider, its model ID, and an optional
display label without inline command syntax. The terminal opens the new model's
settings for its endpoint, API key, and request parameters before selecting it.
Cancelling before creation saves nothing. **Ctrl+E** in `/model` edits an ordinary
model's settings; **Ctrl+R** edits its display label; **Ctrl+Y** copies its saved
settings to a new model under a new ID and opens the copy's settings (terminal
picker only). The copy keeps the source's provider and account exactly as written,
so only the model ID changes, and a pooled (`@*`) model can neither be copied nor
created by duplicating. To use another provider or account, add the model by hand.
The copy keeps the source's display label and inherited endpoint or key. Pax
refuses the duplicate, changing nothing, when the new ID is already in use on
that provider, on any account; choose another ID or add the model by hand. The
check covers models in use in this Pax process or saved in the database, not a
model that another running Pax process takes only from its project file.
Chain rows keep their chain editing and renaming actions.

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
from pydantic_ai_pax.ui.rendering import theme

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
If it is neither saved nor the configured decision model, Pax asks **Create model**
or **Cancel**. Creating it saves it and opens its settings without changing the
active model; **Cancel** or Esc leaves it unsaved. A missing provider SDK or unknown
fallback chain is reported before the prompt opens.
Tab completes added models. **Display label** changes menu text while requests keep
using the provider-qualified ID.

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
controls. OpenRouter and `openai-compatible` GPT routes expose Chat Completions reasoning effort,
verbosity, and service tier, not Responses-only controls. `all_turns` appears only on compatible models, and adaptive Claude
models do not get a token budget. Classic thinking budgets must be at least
1024 and below an explicit `max_tokens`. Without one, Pydantic AI
leaves room for the answer beyond the budget. Other unset fields
use the provider default.
Explicit native thinking settings take precedence over generic `thinking`.
GPT-6 and GPT-5.6 families, including provider-qualified and namespaced names,
default to `thinking=true`, `service_tier=default`, reasoning effort `medium`,
context `all_turns`, mode `standard`, summary `detailed`, and verbosity `low`.
Claude models that support adaptive thinking default to `thinking=true` on the Anthropic API,
the Pydantic AI Gateway, and Claude Code, under any profile. Pydantic AI sends that as adaptive
thinking at Anthropic's default effort; **Extended Thinking** or **Effort** set for the model take
precedence over it.
Explicit per-model values win; reset restores the family default without saving
it as an override. Other models keep their existing defaults. Family defaults
follow the model each request uses and sit beneath the settings of
capabilities, a plugin's or your agent's, so a capability can change them. The values you saved for
the session's model (the one you chose, or Pax's default) are passed to each run
and win over everything else on requests to that model; a request on a model a
capability selected instead gets only that model's family defaults. An agent you
supply (`pax --agent`, `Agent.to_cli()`) keeps its own `model_settings`: the family
defaults and saved values only fill what it leaves unset, including provider-specific settings
that would override its unified `thinking`, `thinking_summary`, `cache` or `service_tier`.
Saved custom parameters keep only the request-body fields the agent's own settings don't
set, such as provider routing. `/model settings` and `/fast` then change only what the
agent leaves unset. Provider-specific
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
in-memory compatibility API; it does not save by itself.
`await self.host.conversation.compact_history(focus=..., reason='manual', capabilities=())`
runs core's `AbstractAgent.compact_history` with the session's agent, model, settings,
and instructions, committing and persisting the result only when a capability compacts
the history. `capabilities` is typed
`AgentCapability[object]` (deps are contravariant), so pass a capability that does not
depend on deps, such as an inline `NativeCompaction()`; a capability typed for the
session's deps, such as one stored from `get_capabilities`, must be constructed so it
infers as `object` here or it will not type-check. `Transcript` implements
`commit_messages` and `compact_history` (against an isolated `Agent` on `model`)
without disk IO for headless plugin tests.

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

### Acting on selected text

Override `on_transcript_selection` to hear when the user selects part of an answer with the mouse.
`event.block.response` and `event.block.part_index` name the message part, and `event.start` and
`event.end` give the selected range of its Markdown source, snapped to whole words; `event.text` is
that source. A selection over several parts calls the method once per part.

```python
from pydantic_ai_pax.plugins import Plugin, TranscriptSelection


class QuoteSelection(Plugin):
    async def on_transcript_selection(self, event: TranscriptSelection) -> None:
        self.host.append_to_draft(f'> {event.text}\n')
```

`host.transcript_blocks()` lists the answers of this conversation that the transcript shows, each
with its response, part index, and part. Both cover finished assistant text only: not thinking,
tool output, or a part still streaming (a part counts once it ends, even while its response and the turn go on), and not text the compact view folded into its summary.
`Session.locate_part(part)` finds the response and part index of a `TextPart`: the response holding that very part, else the latest holding an equal one (after a resume or compaction copy).
A handler still running when the session closes is cancelled. Unloading a plugin while its handler runs ends the plugin after the handler finishes. Mouse selection exists only on the alternate screen, and a selection whose words Pax cannot find in
the Markdown source is not reported, nor is one made while a question or a line prompt is open. The selection is copied to the clipboard either way.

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

## Serving over ACP

`pax acp` loads the user's enabled saved plugins, drop-in plugins, and `-x` / `--plugin`
launches using the same `SessionPlugins` loader as the shell, excluding `ask_user` and
`project_hooks`, without reading project `.pax/settings.json` (each ACP session opens a folder of its own).
`coder`'s `sub_agents` is overridden to `false` unless the user-only `acp.sub_agents`
setting is `true`. Pass `--stock` to opt out to `open_stock_agent` alone.

What applies under `pax acp`:

- `prepare()`, `get_capabilities()` (tools, instructions, agent-run hooks, and workspaces;
  a plugin-supplied workspace is preserved instead of replaced by a local workspace), and
  `get_model_providers()`
- Loaded per ACP session with `host.directory` set to the folder the client opened
  (`session.cwd`): `on_session_start` fires when the session opens (once for process-scoped
  plugins) and `on_session_end` fires on `session/close` or when the ACP server stops

What does not apply under `pax acp`:

- `ask_user` (skipped before loading), plus any plugin `ApprovalHandler` (such as `web`'s) or
  `AskUser` capability (including wrapped, combined, or per-run callable capabilities), which are
  stripped; other `HandleDeferredToolCalls` capabilities stay active for external `CallDeferred`
  calls, with `approvals` masked so held writes and commands always reach the ACP client
- `get_commands()`, `render()`, `render_task()`, `get_status_segments()`, `background_work()`, `get_spinners()`,
  `get_side_panels()`, `get_logins()`, `settings_menu()`, and `configure()`
- Shell-owned moments (`on_turn_start`, `on_turn_end`, `on_conversation_changed`, `on_conversation_deleted`,
  `on_history_replaced`, `on_command_end`, `on_task_progress`, `on_fork_end`, `on_install_progress`,
  `on_transcript_selection`), so plugins
  that rely on them (such as `hooks`'s turn hooks, `persistence`, and `notifications`) are inert
- Project `.pax/settings.json` declarations and overrides, including previously approved `project_hooks`
  (skipped before loading and rejected via `-x project_hooks`)

See [Serving it over ACP](docs/reference.md#serving-it-over-acp).
