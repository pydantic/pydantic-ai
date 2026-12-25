---
description: "Chat with LLMs from your terminal using clai, Pydantic AI's legacy command line interface."
---

# Legacy CLI

`clai` (pronounced "clay") is Pydantic AI's legacy command line interface for chatting with LLMs from
the terminal. This page is the reference: how to install and run it, every flag, choosing a model, loading MCP
servers from a configuration file, running a custom agent, and reusing message history.

!!! warning "`clai` is deprecated in favour of Pax"
    `clai` (and its `pai` alias) warns when it starts and will be removed in Pydantic AI v3. [Pax](harness/pax.md)
    (`uv tool install pydantic-ai-pax`) runs any Pydantic AI agent or [agent spec](agent-spec.md) file with
    `pax --agent module:agent` (`--web` for your browser), and one prompt with `pax -p "..."`.
    [`Agent.to_cli()`](#custom-agents), which opens Pax when it is installed, and [`Agent.to_web()`](web.md) are not
    deprecated.

## Moving to Pax {#moving-to-pax}

`clai` and `clai web` will be removed in Pydantic AI v3. Each flag and command, and its Pax equivalent:

| `clai` | Pax |
|--------|-----|
| `prompt` | `pax "..."` or `pax -p "..."`; `pax -p -` reads stdin |
| `-m`, `--model` | `pax -m provider:model`, or `/model` in a session |
| `-a`, `--agent` | `pax --agent module:variable`, or an [agent spec](agent-spec.md) file |
| `-t`, `--code-theme` | `/theme` picks a Pax palette (no Pygments themes) |
| `--no-stream` | Not supported: Pax streams every turn; for scripting, `pax -p` prints only the answer |
| `--mcp-config` | Not supported: add servers with `/mcp`, or put them in a repository's `.mcp.json` or `.pax/mcp_servers.json` and run `/mcp trust accept`; with `--agent`, add `-x mcp` |
| `-l`, `--list-models` | Not supported: `/model add` lists each provider's models |
| `--version` | `pax --version` |
| `/exit` | `/exit` |
| `/markdown` | Not supported |
| `/multiline` | <kbd>Shift</kbd>+<kbd>Enter</kbd> or <kbd>Ctrl</kbd>+<kbd>J</kbd> (not on Windows) inserts a newline |
| `/cp` | Not supported yet: select the text to copy it |
| `/usage` | `/usage`, a row per turn and a total |
| `/usage --json` | Not supported |
| `clai web -a`, `--agent` | `pax --agent module:variable --web` |
| `clai web --port` | `pax --web --port PORT` |
| `clai web -m` | `pax -m provider:model --web` (one model) |
| `clai web --host` | `/plugins add web pydantic_ai_pax.builtin_plugins.web '{"host": "ADDRESS"}'`: one interface's address, as `0.0.0.0` and `::` are refused. Anyone who reaches it with the token can run commands as you |
| `clai web -t`, `-i`, repeated `-m`, `--html-source`, `--allowed-host` | Not supported |
| `Agent.to_cli()` `prog_name`, `message_history`, `model`, `model_settings`, an active `override()` | Not supported: they keep running `clai`, and will be removed with it in v3; use `await pydantic_ai_pax.chat(agent, deps=...)` (`asyncio.run(...)` from sync code) with the model set in Pax |

## Installation

You can run the `clai` using [`uvx`](https://docs.astral.sh/uv/guides/tools/):

```bash
uvx clai
```

Or install `clai` globally [with `uv`](https://docs.astral.sh/uv/guides/tools/#installing-tools):

```bash
uv tool install clai
...
clai
```

Or with `pip`:

```bash
pip install clai
...
clai
```

## CLI Usage {#cli-usage}

<!-- clai/README.md links here for full docs -->

You'll need to set an environment variable depending on the provider you intend to use.

E.g. if you're using OpenAI, set the `OPENAI_API_KEY` environment variable:

```bash
export OPENAI_API_KEY='your-api-key-here'
```

Then running `clai` will start an interactive session where you can chat with the AI model. Special commands available in interactive mode:

- `/exit`: Exit the session
- `/markdown`: Show the last response in markdown format
- `/multiline`: Toggle multiline input mode (use Ctrl+D to submit)
- `/cp`: Copy the last response to clipboard
- `/usage`: Show cumulative token usage for the session (turns, input, output, requests, tool calls); add `--json` for a single-line JSON object

When streaming (the default), any tool the agent calls is shown as it runs and marked done once its
result arrives, so you can follow a tool-using agent without leaving the terminal. Pass `--no-stream`
to print only the final answer.

### CLI Options

| Option | Description |
|--------|-------------|
| `prompt` | AI prompt for one-shot mode (positional). If omitted, starts interactive mode. |
| `-m`, `--model` | Model to use in `provider:model` format (e.g., `{{ openai:medium }}`) |
| `-a`, `--agent` | Custom agent: a `module:variable` path or a YAML/JSON [agent spec](agent-spec.md) file |
| `-t`, `--code-theme` | Syntax highlighting theme (`dark`, `light`, or [pygments theme](https://pygments.org/styles/)) |
| `--no-stream` | Disable streaming from the model |
| `--mcp-config` | Path to [MCP servers configuration file](mcp/client.md#loading-mcp-toolsets-from-configuration) (JSON, using the same `mcpServers` shape as Claude Desktop, Claude Code, and Cursor) |
| `-l`, `--list-models` | List all available models and exit |
| `--version` | Show version and exit |

### Choose a model

You can specify which model to use with the `--model` flag:

```bash
clai --model {{ anthropic:medium }}
```

(a full list of models available can be printed with `clai --list-models`)

### MCP Servers

You can connect to [MCP servers](mcp/client.md#loading-mcp-toolsets-from-configuration) using the `--mcp-config` flag with a JSON configuration file that uses the same `mcpServers` shape as Claude Desktop, Claude Code, and Cursor:

```bash
clai --mcp-config mcp_servers.json
```

!!! warning "Treat configuration files as trusted input"
    A configuration file names executables to spawn as subprocesses and expands `${VAR}` references against the full process environment, so anyone who can write it can run arbitrary commands and read any environment variable. Only pass `--mcp-config` a file you control.

```json {title="mcp_servers.json"}
{
  "mcpServers": {
    "my-stdio-server": {
      "command": "uvx",
      "args": ["mcp_server"]
    },
    "my-http-server": {
      "url": "http://localhost:8000/sse"
    }
  }
}
```

### Custom Agents

You can specify a custom agent using the `--agent` flag with a module path and variable name:

```python {title="custom_agent.py"}
from pydantic_ai import Agent

agent = Agent('{{ openai:medium }}', instructions='You always respond in Italian.')
```

Then run:

```bash
clai --agent custom_agent:agent "What's the weather today?"
```

The value is either `module:variable`, where:

- `module` is the importable Python module path
- `variable` is the name of the Agent instance in that module

or the path to a YAML or JSON [agent spec](agent-spec.md) file (ending in `.yaml`, `.yml` or `.json`), which is loaded with [`Agent.from_file()`][pydantic_ai.agent.Agent.from_file]:

```bash
clai --agent agent.yml "What's the weather today?"
```

Additionally, you can directly launch CLI mode from an `Agent` instance using `Agent.to_cli_sync()`:

```python {title="agent_to_cli_sync.py" test="skip - opens an interactive prompt that waits on stdin" hl_lines=4}
from pydantic_ai import Agent

agent = Agent('{{ openai:medium }}', instructions='You always respond in Italian.')
agent.to_cli_sync()
```

You can also use the async interface with `Agent.to_cli()`:

```python {title="agent_to_cli.py" test="skip - opens an interactive prompt that waits on stdin" hl_lines=6}
from pydantic_ai import Agent

agent = Agent('{{ openai:medium }}', instructions='You always respond in Italian.')

async def main():
    await agent.to_cli()
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

With [Pax](harness/pax.md) installed (`pydantic-ai-pax`), both open Pax's terminal on the agent with no Pax
plugins, code mode off (as `pax --agent` has it) and no model-generated session names. The session follows Pax's own
behaviour (workspace trust prompt, saved sessions, `!` shell lines). `prog_name`, `message_history`, `model`,
`model_settings` and an active `agent.override()` have no Pax equivalent, so any of them, or not having Pax, runs the
same chat interface as `clai`: an agent with tools shows each call as it runs and marks it done
when the result arrives, exactly as described under [CLI Usage](#cli-usage).

### Message History

Both `Agent.to_cli()` and `Agent.to_cli_sync()` support a `message_history` parameter, allowing you to continue an existing conversation or provide conversation context:

```python {title="agent_with_history.py" test="skip - opens an interactive prompt that waits on stdin"}
from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

agent = Agent('{{ openai:medium }}')

# Create some conversation history
message_history: list[ModelMessage] = [
    ModelRequest([UserPromptPart(content='What is 2+2?')]),
    ModelResponse([TextPart(content='2+2 equals 4.')])
]

# Start CLI with existing conversation context
agent.to_cli_sync(message_history=message_history)
```

The CLI will start with the provided conversation history, allowing the agent to refer back to previous exchanges and maintain context throughout the session.

## Web Chat UI

`clai web` serves Pydantic AI's browser chat UI. It and
[`Agent.to_web()`][pydantic_ai.agent.Agent.to_web] are documented together on
[Web Chat UI](web.md), including [the `clai web` options](web.md#clai-web).
