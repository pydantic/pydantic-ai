# Permissions

Ask a person before the agent writes files or runs commands, by permission mode, and allow, ask about, or deny tool calls and shell commands by rule.

> [!NOTE]
[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/permissions/)

```mermaid
flowchart TB
    accTitle: Permissions: allow, ask, or deny tool calls
    accDescr: The model issues a tool call, which Permissions checks against rules, then the permission mode and remembered approvals. Allowed or remembered calls run. An ask raises ApprovalRequired: file writes and shell commands go to the approver via approval_ask, while other tools go to the next handler. Approved calls run; calls denied by a rule or by the approver do not run and return a denial tool result to the model.
    model(["model"])
    perms["Permissions<br/>rules, mode, remembered"]:::capability
    ask["ApprovalRequired"]
    approver["approver<br/>via approval_ask"]:::external
    other["next handler"]
    run["tool runs"]
    denied["denied<br/>tool result to model"]:::blocked
    model -->|"tool call"| perms
    perms -->|"allow or<br/>remembered"| run
    perms -->|"ask"| ask
    ask -->|"file write or<br/>command"| approver
    ask -->|"other tools"| other
    approver -->|"approve"| run
    approver -.-x|"deny"| denied
    perms -.-x|"deny rule"| denied
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

> [!WARNING]
> **Best effort, not a security boundary.** `Permissions` checks a call's tool name, arguments and command text against your rules and mode. It keeps an agent from writing files or running commands without a person noticing, but it doesn't stop an agent that works around it: a command can have the same effect through a spelling, flag or program that no rule names, and an allowed command can start others. For work you don't trust, run the agent in a [sandboxed workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/#your-machine-or-a-sandbox), and authorize sensitive actions inside the tool itself.

## The problem

A coding agent's [`FileSystem`](https://pydantic.dev/docs/ai/harness/filesystem/) and [`Shell`](https://pydantic.dev/docs/ai/harness/shell/) tools run with your permissions as soon as the model calls them. Sometimes that is what you want; sometimes you want to watch what the agent does and stop a `rm -rf` or a `git push` before it happens. Marking each tool `requires_approval=True` asks about every call, including the harmless `ls`, so the person stops reading the requests.

## The solution

`Permissions` holds the calls a permission mode asks about and lets the rest run:

| Mode | File writes | Commands and IPython cells | Tools that are not read-only | `CodeMode` `'read-write'` mounts |
|---|---|---|---|---|
| `'full'` (default) | run | run | run | writable |
| `'auto'` | run | run, unless they match `ask_commands` | ask | writable |
| `'read-only'` | ask | ask | ask | read-only |

A call that asks raises [`ApprovalRequired`](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#human-in-the-loop-tool-approval), so it uses the same deferred approval flow as `requires_approval=True`. Without a handler the run ends with the call in its `DeferredToolRequests` output. To ask a person inside the run instead, add a [`HandleDeferredToolCalls`](https://pydantic.dev/docs/ai/capabilities/handle-deferred-tool-calls/) whose handler is `approval_ask` with an approver:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import HandleDeferredToolCalls, LocalWorkspace
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.permissions import (
    PermissionDecision,
    PermissionRequest,
    Permissions,
    approval_ask,
)
from pydantic_ai_harness.shell import Shell


async def approve(request: PermissionRequest) -> PermissionDecision:
    answer = input(f'{request.reason}\n  {request.subject}\nRun it? [y/N/always] ')
    return PermissionDecision(approved=answer in ('y', 'always'), remember=answer == 'always')


agent = Agent(
    'anthropic:claude-sonnet-5-5',
    capabilities=[
        LocalWorkspace('.'),
        FileSystem(),
        Shell(),
        Permissions('auto'),
        HandleDeferredToolCalls(approval_ask(approve)),
    ],
)
```

`approval_ask` asks the approver about each held call in turn and returns its answers in place. A denied call does not run; the model receives a tool result saying the user denied it, with the person's `reason` when given. Approvals that other capabilities ask for, such as a tool registered with `requires_approval=True`, are left for the next handler.

A `PermissionDecision` with `remember=True` lets later calls of the same tool on the same command, path, or arguments run without asking for the rest of the conversation (keyed by `conversation_id`). An approval holds only in the workspace it was given in, so after a move to another workspace the call asks again. In-process, a file write's approval also holds only for the file it reached, with symlinks followed, so a link pointed elsewhere asks again. Inside durable execution a write is remembered by its path and workspace only, and an approval recorded before approvals named a workspace holds in any.

- **In-process runs**: remembered approvals live in the `remembered` set. Pass your own set to share it, clear it, or drop it with the conversation.
- **Durable execution workflows**: remembered approvals are stored in message history, under the reserved `__pydantic_ai__` key of the approved call's `ToolReturnPart` metadata. They hold across workflow replays and in later runs given that history. Because a history marker skips asking, only pass trusted history: `sanitize_messages` drops that key from a client-held history, so a call asks again there, and compaction that drops the part makes the call ask again too. A history written before this key was used holds its approvals under a plain `permissions` key, which isn't read, so each such call asks once more.

In a [durable](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/) run, `approval_ask` takes a resume token so the engine can record its answer:

- **Temporal** ([`TemporalDurability`](https://pydantic.dev/docs/ai/harness/temporal/)) and **Absurd** ([`AbsurdDurability`](https://pydantic.dev/docs/ai/harness/absurd/#waiting-for-approvals-and-answers)): `approval_ask` runs in the activity or step that records its answer, so the approver must return quickly.
- **AWS Lambda** ([`AWSLambdaDurability`](https://pydantic.dev/docs/ai/harness/aws-lambda/#approvals)): `approval_ask` runs in the step that records its answer, so the approver must return quickly; the callback created for the wait stays open until it expires, so set `HandleDeferredToolCalls(..., timeout=...)`. To wait for a person instead, write a handler that takes the token and hands it off, and call `permission_requests` to extract the held calls. Resolving the token can approve or deny calls; record the person's approvals, and `remember=True`, with `approval_metadata` (see [Who approved](#who-approved)).
- **Other durable engines**: refuse resume-token handlers with a `UserError` (see [Engines](https://pydantic.dev/docs/ai/capabilities/handle-deferred-tool-calls/#engines)). Pass the two-parameter handler `HandleDeferredToolCalls(lambda ctx, requests: ask_permissions(requests, approve))` instead.

## Who approved

Every approval records who gave it in its call's metadata: `ask_permissions` and `approval_ask` record the person's answers as `'person'`, and [`ApprovalReviewer`](https://pydantic.dev/docs/ai/harness/approval-reviewer/) records its own as `'agent'`. `approved_by(ctx.tool_call_metadata)` reads the record in a tool, or `approved_by(results.metadata[call_id])` from a handler's results.

A call only a person may approve (`PermissionRequest.person_only`: a [protected change](#protected-paths), a [managed rule or `max_mode`](#limits-from-outside-the-run)) runs only on an approval recorded as `'person'`. An `'agent'` approval leaves it held for a person, and an approval that records no one refuses it, with a denial telling the model so. When your own code collects the person's answer, as a UI adapter or a token resolver does, add the record to the results:

```python {test="skip - fragment: adapter is your UI adapter, and the top-level await runs inside its request handler" lint="skip"}
from pydantic_ai.tools import ToolApproved
from pydantic_ai_harness.permissions import approval_metadata

results = adapter.deferred_tool_results  # what the person answered in the UI
if results is not None:
    for call_id, answer in results.approvals.items():
        if answer is True or isinstance(answer, ToolApproved):
            results.metadata[call_id] = approval_metadata('person')
await adapter.run_stream(deferred_tool_results=results)
```

`approval_metadata('person', remember=True)` also remembers the approval, as `PermissionDecision(remember=True)` does. The record is a claim by the code that answered, not proof that a person did: authorize whoever answers before recording them as the person, and build the record yourself rather than passing on metadata a client sent.

## Which calls are checked

- **File writes** are the `FileSystem` tools `write_file`, `edit_file`, and `create_directory`, recognized by their tool kind, so a renamed or prefixed tool is still recognized. They only reach files inside the file system's root, so `'auto'` lets them run. The exception is the ACP editor's `write_file`: it writes through the client, which decides its reach, yet `'auto'` still lets it run. Use `'read-only'` or `protected_paths` to gate it.
- **Commands** are the tools whose metadata declares `code_arg_language='shell'` and a `code_arg_name`, the argument holding the command, as the `Shell` tools that take a command (`run_command`, `start_command`, and `shell`) do.
- **IPython cells** are the `run_code` calls of [`IPythonCodeMode`](https://pydantic.dev/docs/ai/harness/ipython-code-mode/), recognized by their tool kind. A cell can write files and run `!` shell lines, so it asks as a command does: `'read-only'` asks before every cell, and `'auto'` before a cell whose code matches `ask_commands`. `ask_commands` searches the cell's whole code, Python included, so a name such as `dd` (as in `import dask.dataframe as dd`) or a string naming `ssh` makes `'auto'` ask too. A rule's `command`, `protected_paths`, and `protected_commands` don't look inside a cell.
- **Tools that are not read-only** are any other tools annotated `ToolAnnotations(read_only=False)`, such as a mutating MCP tool. `'auto'` and `'read-only'` ask before them, unless a rule allows the call; with `review` set, `'auto'` asks the review first. A tool with no annotation, or `read_only=True`, is not checked this way: an unset hint never changes behavior. The held request's `action` is `'tool'` and its `subject` is the call as `name(args)`, so it can be approved for the session like a command. Its arguments show as they serialize, so secrets stay masked and excluded fields out; when that hides a difference, such as a secret's value, a fingerprint keyed to the process follows, so two calls share a subject only when their arguments do. Under an `'auto'` `max_mode`, such a call is held as the person's own `'auto'` holds it: reviewed first, and an approval for the session covers it.
- **[`CodeMode`](https://pydantic.dev/docs/ai/harness/code-mode/) mounts** can't ask before each write, so in `'read-only'` a `'read-write'` mount is read-only for the run's code, as [`PlanMode`](https://pydantic.dev/docs/ai/harness/plan-mode/) makes it, and a write through it fails. `'full'` and `'auto'` leave mounts as configured, and writes through them aren't checked against `protected_paths`.
- **Sub-agents** run only the capabilities that reach them. A delegate does not see a `Permissions` passed to the parent's run, so pass it in [`SubAgents(shared_capabilities=[permissions, handler])`](https://pydantic.dev/docs/ai/harness/subagents/) to check delegates too.
- Every other tool runs in every mode, unless a [rule](#rules) matches it. Gate a tool of your own with `requires_approval=True`, a [`ToolGuardrail`](https://pydantic.dev/docs/ai/harness/guardrails/), or a [`ToolCallJudge`](https://pydantic.dev/docs/ai/harness/tool-call-judge/).
- With `defer_loading=True` on its own, `Permissions` does nothing until the model loads it, and it warns about that. Keep it always on, or defer it inside the `CombinedCapability` of the tools it guards.

`ask_commands` is a list of regular expressions, each searched for anywhere in the command, ignoring case, as macOS and Windows find programs by default: `SUDO ls` asks like `sudo ls`. Each is also searched for in the command with the options `git` takes before its subcommand removed, quoted or backslash-escaped values included, so `git -C repo push` and `git --no-pager clean` ask like `git push` and `git clean`. A command in a form that removal does not follow, such as an unquoted `$(git rev-parse --show-toplevel)` value or a line continuation, can still hide the subcommand. A pattern that exempts an exact spelling with a negative lookahead, such as `^(?!git -C repo status$).+`, does not exempt the command without the options, so that command asks. In `DEFAULT_ASK_COMMANDS`, a program's name may also end in `.exe`, `.cmd` or `.bat`, or a closing quote, so `git.exe push` and `& "C:\Program Files\Git\bin\git.exe" push` ask like `git push`. `DEFAULT_ASK_COMMANDS` asks about forced or recursive deletes (`rm -rf`), `git push`, `git reset --hard` and `git clean`, `sudo`, network clients (`curl`, `wget`, `ssh`, and others), package installs, `dd`, and `mkfs`. It is a convenience, not a sandbox: a command can do the same thing in a form no pattern matches, such as a script it writes first. The default list is not exhaustive: DNS lookups such as `dig` or `ping` (which can carry data out in the hostname) and infrastructure deletes such as `terraform destroy` or `kubectl delete` do not match, so `'auto'` runs them; add patterns for the ones you need to `ask_commands`. Use a [sandbox](https://pydantic.dev/docs/ai/core-concepts/workspace/) when the agent must not reach something.

## Reviewing what `'auto'` lets through

`review` is an async function that decides, in `'auto'`, the calls no rule allows: the commands no `ask_commands` pattern matches, which otherwise run, and the tools annotated `ToolAnnotations(read_only=False)`, which otherwise ask the person. IPython cells aren't reviewed. It gets the run context and the call, and returns `True` to run the call or `False` to hold it for the person like any other ask. To have a second model decide, use [`ApprovalReviewer.review`](https://pydantic.dev/docs/ai/harness/approval-reviewer/):

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import ToolCallPart
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.shell import Shell

reviewer = ApprovalReviewer(
    'anthropic:claude-haiku-5-5',
    question='Could this command delete or overwrite data, leak secrets, or reach the network?',
    tools=[],
)


async def review(ctx: RunContext[object], call: ToolCallPart) -> bool:
    return (await reviewer.review(ctx, call)).decision == 'approve'


agent = Agent(
    'anthropic:claude-sonnet-5-5',
    capabilities=[LocalWorkspace('.'), Shell(), Permissions('auto', review=review)],
)
```

Calls approved or remembered before aren't reviewed again. A call whose arguments validation or a hook changed goes to the person unreviewed, so the review judges exactly what runs. A cleared call still needs any approval its tool requires. Pax's `auto` mode uses this with its harm question and runs a call on `no` or `unsure`, asking the person on `yes` or a failed review.

`review` runs in `before_tool_execute`, which a durable run executes in workflow code, so a model review there must be a durable operation. `ApprovalReviewer.review` is one when the reviewer is also one of the agent's capabilities, with an `id`: add it to `capabilities`, and keep `tools=[]` so its own approval handler doesn't approve the commands `Permissions` holds for the person.

## Rules

`rules` allow, ask about, or deny calls by tool, arguments, and shell command, before the mode decides. A call no rule matches follows the mode:

```python
from pydantic_ai_harness.permissions import PermissionRule, Permissions

permissions = Permissions(
    'read-only',
    rules=[
        PermissionRule('allow', command='git status'),
        PermissionRule('allow', command='rg'),
        PermissionRule('ask', command='git push'),
        PermissionRule('deny', command='rm -rf', reason='Delete files one at a time.'),
        PermissionRule('allow', tools=['write_file'], args={'path': 'docs/*'}),
        PermissionRule('ask', tools=['deploy'], args={'env': 'prod*'}),
    ],
)
```

A `PermissionRule` matches a call when every field it sets matches:

- `tools` is a [`ToolSelector`](https://pydantic.dev/docs/ai/api/pydantic-ai/tools/#pydantic_ai.tools.ToolSelector), as for other tool-scoped capabilities: `'all'` (the default), a list of names, a metadata match, or a predicate.
- `args` maps argument names to globs for their string values. Each value is matched as given and as a normalized path, so `notes/../secrets/key` is also matched as `secrets/key`. An ask or deny rule ignores case, as macOS and Windows file systems do by default, and on a `'windows'` workspace an allow rule does too. There both forms use `/` for separators. An allow rule needs both forms to match. An ask or deny rule needs either, and also matches the end of a longer path, so `secrets/*` covers `/project/secrets/key` and `../secrets/key`. On a `FileSystem` tool's `path`, an ask or deny rule also matches the file the call reaches: the path resolved against the working directory, and where it leads with symlinks followed, each relative to the working directory when inside it, so `secrets/*` also covers a link into `secrets/` but not a workspace that is itself inside a `secrets` folder. An allow rule matches only the path as given, so resolving never widens what it allows. Values over 4096 characters aren't globbed: ask and deny rules match them, and allow rules don't. A function tool's arguments are matched by their Python names, and only a string matches an allow rule. An ask or deny rule also matches the text the model sent, which covers a parameter's alias and a value validation turns into another type, such as a URL, a UUID or a `Path`, and matches a path or an enum member by its string. It also matches the default the tool's schema gives an argument the call leaves out, as the tool runs with it even where its arguments aren't validated before it runs, as for an MCP tool or a dynamic tool under durable execution. An allow rule matches only the arguments as given. A missing argument or another non-string value, such as a number, matches no glob, so an ask or deny rule whose `tools` is a list of names guards against a rule that could never fire:
    - When the agent prepares its tools, it raises `UserError` if one of those tools is offered and its schema types one of the rule's `args` as something other than a string.
    - On a call to one of those tools, an argument no glob can match and that none of those tools declares counts as matching, so the rule asks or denies. That is a misspelled name, or an aliased parameter named by its Python name whose value isn't text or `None`. A tool declares the names in its schema's `properties`, and any name when its schema sets `additionalProperties` to anything but `false`; a named tool the step doesn't offer counts as declaring every name.

    A rule with `'all'`, a metadata match, or a predicate is checked neither way, since its `args` may be what picks among the tools it covers.
- `command` is the words of a shell command, described below. An allow rule that globs a shell tool's command argument through `args` never matches, since a glob would let `git status; python evil.py` through `git *`: use `command` to allow commands.

When several rules match, `'deny'` beats `'ask'`, which beats `'allow'`, whatever their order, so a broad allow rule cannot override a deny rule.

- **`'allow'`** runs the call without the `'read-only'` mode asking. A command that matches `ask_commands` still asks in `'auto'` and `'read-only'`: remove a pattern from `ask_commands` to let it run.
- **`'ask'`** holds the call like the mode does. A file write or command goes to the approver of `approval_ask` or `ask_permissions` with the rule's `reason`. A call to any other tool is held with a plain `ApprovalRequired`, like `requires_approval=True`, with the rule's `reason` in its metadata. The approver is not asked about it, which is left for another handler, so add one, as shown below.
- **`'deny'`** refuses the call without running it, even when it was approved, for example by another capability's approval. The model gets a tool result with `outcome='denied'` saying a permission rule refused it, with the rule's `reason`. A call that needs approval for another reason, such as `requires_approval=True`, is put to the person before the rule refuses it.

A second handler answers the asks `ask_permissions` leaves. A two-parameter handler like this one runs before a handler that takes a resume token, such as `approval_ask`, whatever their order in the capabilities list, so it skips the calls `permission_requests` returns and leaves them to `approval_ask`:

```python
from pydantic_ai import DeferredToolRequests, DeferredToolResults, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai_harness.permissions import permission_requests


async def approve_other_calls(ctx: RunContext, requests: DeferredToolRequests) -> DeferredToolResults:
    held = {request.call.tool_call_id for request in permission_requests(requests)}
    return DeferredToolResults(
        approvals={
            call.tool_call_id: input(f'Run {call.tool_name}({call.args_as_dict()})? [y/N] ') == 'y'
            for call in requests.approvals
            if call.tool_call_id not in held
        }
    )


other_calls = HandleDeferredToolCalls(handler=approve_other_calls)
```

A `command` rule only matches tools that declare a shell command argument (see [Which calls are checked](#which-calls-are-checked)), and judges a compound command by each of its simple commands, split at `;`, `&&`, `||`, `|`, and `&`:

- A command runs by rule only when an `'allow'` rule matches every simple command in it. An allow rule matches a simple command that starts with its words and has no redirection other than to `/dev/null` or a file descriptor. So `PermissionRule('allow', command='git status')` lets `ls && git status --short` run when `ls` is allowed too, but not `git status > ~/.bashrc` or `FOO=1 git status`.
- An `'ask'` or `'deny'` rule matches a simple command that contains its first word followed by its other words in order, other words allowed in between. A short-option cluster such as `-rf` matches the same options in any grouping or case (`-fr`, `-Rf`, `-r -f`). So `sudo rm -rf /` and `ls; rm -fr /` match `'rm -rf'`, `git -C repo push` matches `'git push'`, and so does `RM -rf /`, since words are compared ignoring case. Its first word also matches a path ending in it, with or without a `.exe`, `.cmd` or `.bat` suffix, such as `/bin/rm` or `C:\tools\rm.exe`, and a pattern with a literal character matches the words it could expand to, so `sudo /bin/r[m] -rf x` matches too, while a bare `*` matches no rule word.
- A rule also matches the text inside one quoted word, as in `sh -c "rm -rf /"`. That text may be data, such as a commit message or a search pattern, so a deny rule matched only there asks instead, and `git commit -m "push the fix"` doesn't match `'git push'`, whose words come from two places.

Some commands are too complex to split: those with `$` (expansions, substitutions, and `$'...'` quoting), backticks, quoted or escaped operators (`echo '|'`), brace expansion (`{rm,-rf,x}`), a pattern in a command name (`/bin/r[m]`), process substitution, subshells, here-documents, line breaks or carriage returns, or unbalanced quotes. Every command on a `'windows'` workspace falls into this category too, because PowerShell quotes differently; there a backslash separates folders rather than escaping. For these commands:

- **Allow rules**: no `command` rule allows the command.
- **Ask and deny rules**: the command text is checked with quotes removed, so `python -c 'a(); rm -rf x'` still matches `'rm -rf'` (as an ask, since the match is inside quotes).
- **Shell expansions and unbalanced quotes**: when the shell expands part of the command (`$` or a backtick outside single quotes, brace expansion, a line continuation, or a pattern in a command name), or its quotes don't balance outside a comment on a POSIX workspace, a rule's words could be hidden. A `#` starts a comment only at the start of a word, as in the shell, so `echo a\ #; ls` still runs `ls`. On a `'windows'` workspace, where PowerShell quotes and comments differently, a `$` or backtick counts anywhere, even in quotes or a comment, and so does a program that the call operator `&` or dot-sourcing `.` runs from an expression, script block or string, as in `& ('cu'+'rl')`, and a `<#` comment, which can stand between `&` and what it runs. The call asks whenever ask or deny command rules apply to the tool.
- **No rule matches**: without either (or when no ask or deny command rules apply to the tool), the permission mode decides. For example, `grep -E 'a|b' x.py` or a multi-line script runs in `'full'` when only a deny rule is configured.

An allow rule trusts everything after its words, so allowing `find` also allows `find . -delete`: allow the narrowest commands you can. Deny rules match words, not behavior, so `rm --recursive --force` does not match `'rm -rf'`. Rules are checked when a call is about to run, so calls to [external tools](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#external-tool-execution), which your application runs, are not checked. Like `ask_commands`, rules are a convenience, not a sandbox.

In an agent spec, `rules` is a list of mappings of these fields (`PermissionRuleSpec`), with `tools` limited to the serializable forms.

### Rules as strings

`parse_permission_rules` builds rules from strings by verdict, in the style of Claude Code's permission rules, for settings files that people write by hand:

```python
from pydantic_ai_harness.permissions import Permissions, parse_permission_rules

permissions = Permissions(
    'read-only',
    rules=parse_permission_rules(
        {
            'allow': ['Bash(git status:*)', 'write_file(docs/*)'],
            'ask': ['Bash(git push)', 'deploy(env=prod*)'],
            'deny': ['Bash(rm -rf)'],
        }
    ),
)
```

- `Bash(git push:*)` (or `Shell(...)`) is `command='git push'`, and so is Claude Code's `Bash(git push *)`. `Bash` alone, or `Bash(*)`, matches every shell command. A `*` anywhere else in a command raises `UserError`, since a command rule matches words, not wildcards.
- `Bash(git push)`, without `:*`, is the same rule in `'ask'` and `'deny'`. In `'allow'` it raises `UserError`: Claude Code reads it as that exact command, while a command rule allows every command starting with its words, so the string must say `:*`.
- A command pattern that joins commands or redirects, such as `Bash(git add . && git push)` or `Bash(git push > out)`, raises `UserError`: a call is judged by each of its simple commands, without their redirections, so write one rule per command. So does Claude Code's `Bash(run_in_background:*)`, which no command matches here: name the tools that start background jobs, such as `start_command`.
- `write_file` is every call to that tool, `write_file(docs/*)` globs its `path` argument, and `deploy(env=prod*)` globs a named one. A pattern without a name always globs `path`, so it matches nothing on a tool without a `path` argument: write `web_fetch(url=https://example.com/*)`, not `web_fetch(https://example.com/*)`. A `*` matches across `/` here, so `docs/*` and `docs/**` mean the same thing. Spaces around `=` are dropped, and a named argument's glob, such as `url=http://localhost:*`, matches the argument's text as written, not as a parsed URL, and in an allow rule case and all (so restrict where `web_fetch` goes with its `allowed_domains` or `blocked_domains`); a name with no glob, such as `deploy(env=)`, raises `UserError`. Anchor an `allow` to a directory, like `docs/**`: a bare `*.md` matches any `.md` path the tool can reach. A glob matches the path as given, not a symlink's target; to keep files unreadable, use `FileSystem.denied_patterns`, which checks the resolved path.
- A leading `./` on a `path` glob is dropped, and so is a leading `**/` in `'ask'` and `'deny'`, which match the end of a longer path anyway: `**/.env` would otherwise miss the top-level `.env`. In `'ask'` and `'deny'`, a `path` glob of only `./`, such as `list_directory(./)`, is `**`; in `'allow'` it raises `UserError`, since `**` would allow every path, not only the working directory.
- Any other `path` glob ending in `/` raises `UserError`: in Claude Code it names a directory and everything under it, which no one glob matches here without also matching a sibling such as `secrets-old`. Write `secrets/**` for what is under the directory, and add `secrets` to cover the directory itself. A `path` glob with a `\` raises `UserError`, since a Windows path is matched with `/` separators. A `path` glob starting with `/`, `~` or a drive such as `C:` raises `UserError`: Claude Code reads those against the project or home folder, while a relative glob here already matches the end of a longer path in `'ask'` and `'deny'`, and in `'allow'` matches only a call that passes a relative path.
- A key other than `allow`, `ask` or `deny`, or anything but a list of strings under one, such as a single string, raises `UserError`.
- A wildcard in a tool name, such as `mcp__github__*`, raises `UserError`, and so does Claude Code's rule for a whole MCP server, such as `mcp__github`: a rule names each tool in full, as the agent sees it.
- Claude Code's own tool names (`Read`, `Edit`, `MultiEdit`, `Write`, `Glob`, `Grep`, `WebFetch`, `WebSearch`, `PowerShell`) raise `UserError` naming the tool to use instead, such as `edit_file` or `Shell`, since a rule naming them would match nothing.
- A `path` pattern ending in `:*` on any name but `Bash` or `Shell`, such as `docs(x:*)`, raises `UserError` too: as a `path` glob it would match nothing. So does a `path` pattern on a shell tool's lowercase name, such as `bash(rm -rf)` or `run_command(rm -rf)`, whose calls have no `path`: write `Bash(rm -rf)`.

`parse_permission_rule(rule, verdict)` parses one string.

## Protected paths

`protected_paths` names paths only a person may approve a change to, such as the agent's own settings, as globs. `protected_commands` names commands that change them, such as the agent's own settings command, as words like an ask rule's `command`. Outside `'full'`, a call that changes one always asks. Writes through a `CodeMode` mount and the code of an IPython cell aren't checked against them:

```python
from pydantic_ai_harness.permissions import Permissions

permissions = Permissions(
    'auto',
    protected_paths=['/home/me/.config/my-agent', '.git/hooks'],
    protected_commands=['my-agent config set'],
)
```

- A **file write** to a matching path asks. The path is matched as resolved against the working directory and, where the workspace can follow symlinks, as where it leads. A hard link isn't followed, but making one names the protected file, so that asks. A relative glob also matches the end of a path, so `.git/hooks` covers every repository's hooks. A glob that matches a folder also covers everything in it, as in `.gitignore`. Case is ignored, as macOS and Windows file systems do by default. On a Windows workspace, a write to a path that is on neither a local drive nor the working directory's own drive, such as another network share or a device path like `\\?\GLOBALROOT\...`, isn't resolved, since resolving it would connect to the share and could send the user's credentials to its host. It asks for a person instead, whatever it matches.
- A **command** asks when one of its words names a matching path or the folder that directly holds one, as `cp x .git/` may write `.git/config`, or when it matches one of `protected_commands`, by the same word matching as an ask rule's `command`. Words are split as the shell would, so quotes and, on POSIX, backslash escapes keep a space in a path, and on Windows backslashes are separators.
    - **Every word counts**: redirection targets, `--option=value` values, a value attached to a short option, as in `-o.pax/x` or `-vt.git/hooks`, a PowerShell parameter's `-Path:value`, and the parts of an interpreter's one-liner, as in `python -c "open('.pax/x', 'w')"`. So do the words of a script a shell runs with `-c`, as in `sh -c '...'`, or one `eval` runs. On Windows, so do those of a script `pwsh` or `powershell` runs, with `-Command` or, with none, as the words that are no switch up to a `-File`, as Windows PowerShell reads them, that `cmd` runs with `/c`, `/k` or `/r`, or that `Invoke-Expression` or `iex` runs, which includes a string piped into `iex`. The base64 script of a PowerShell's `-EncodedCommand`, spelled as `-e` and any longer prefix of its name, or `-ec`, is decoded and counts too, and a value that is not base64 UTF-16LE text counts as protected. This is best effort. `~` and environment variables are expanded as in this process, except `$PWD`, which is the working directory, so a variable the shell sets differently, as `Shell(env=...)` can, is not seen. A recursive `**/` may stand for any folders, none included, as in zsh or with bash's `globstar`.
    - **Wildcards and braces**: a word with wildcards, such as `.git/hook?/pre-commit` or `.pa[x]/x`, asks when a path it could expand to matches, and on POSIX braces are expanded, as in `.pa{x,y}/x`. As in POSIX shells by default, a wildcard doesn't match a name's leading `.`, so `cp dist/* out/` runs while `cp dist/.* out/` asks, but a pattern's group, such as bash's `@(...)` or zsh's `*(D)`, may match one. On Windows, PowerShell's wildcards match a leading `.`, so any wildcard may.
    - **A command that can't be checked asks**: one too long, one whose words expand to too much text, one nesting scripts too deep, one with a word holding too many short options or wildcards, or braces that expand to too many words, or with too many words holding a wildcard, one with a wildcard that could expand to `.` or `..`, such as `.*`, as it changes where the rest of the path leads, and one that mentions an option letting wildcards match a leading `.`, such as `dotglob`, `GLOBIGNORE` or zsh's `globdots`, as a persistent shell keeps it for the commands after. Inside a durable run, where a replay may run in a process with another environment, nothing is expanded, so a command with a word that would need it asks too.
    - **Reading commands run**: a command made only of programs that read the files they name (`cat`, `grep`, `head`, `ls`, and a few more), run by name rather than by a path such as `./cat` and without redirection.
    - **Not seen**: a program that walks into folders itself, as `find . -delete` or `rm -r` on a folder above one does, a path a command builds at run time, as with `cd .git && ...`, a relative path in a folder an earlier approved `cd` left a persistent shell (`Shell(persist_cwd=True)`) in, a `$(...)` substitution, a variable the command sets itself, or a script the agent wrote, and an option letting wildcards match a leading `.` that was set some other way, as by a shell's rc file or an earlier command a person approved. Nor are, on any platform, a script read from standard input, as in `echo ... | sh` or `pwsh -Command -`, a script file, and a script handed to another program, as `su -c`, `watch`, `script -c`, `forfiles` or `Start-Process` do. On Windows, a script block in braces, as in `pwsh -Command {...}`, and the backtick and caret escapes are not seen either.
- A rule's allow does not let such a call run, and a rule's deny still refuses it. The call is held as soon as its arguments are valid, before a tool registered with `requires_approval=True` or another capability defers it. The held request's `PermissionRequest.person_only` is `True`, its `protected_matches` lists each `ProtectedMatch`, a glob of `protected_paths` with the location it matched (for a command, maybe the folder holding a protected path or where a copied file would land), its `protected_command` is the one of `protected_commands` a command matched (only one when several match, and `None` for a command too long to check, which still asks), and an [`ApprovalReviewer`](https://pydantic.dev/docs/ai/harness/approval-reviewer/) never reviews it. A `PermissionDecision(remember=True)` doesn't cover later calls either, so a person approves each one.

The check is best effort, by the command's text. It keeps an agent from changing these paths without a person noticing, and is not a sandbox: use [one](https://pydantic.dev/docs/ai/core-concepts/workspace/) when the agent must not reach a path.

## Limits from outside the run

When one party configures an agent and another runs it, such as an organization rolling a coding agent out to its developers, `max_mode` and `managed_rules` set limits that the person running it can't loosen with `mode` or `rules`:

```python
from pydantic_ai_harness.permissions import PermissionRule, Permissions

permissions = Permissions(
    'full',
    max_mode='read-only',
    managed_rules=[
        PermissionRule('deny', command='curl', reason='Use the corporate proxy.'),
        PermissionRule('ask', command='git push'),
        PermissionRule('allow', command='git status'),
    ],
)
```

- **`max_mode`** is the widest mode `mode` may take, or a function returning it for a run. `mode_for()` returns the stricter of the two, so with the example above the agent runs in `'read-only'`, and the managed `'allow'` lets `git status` through without asking. A wider `mode` acts as `max_mode`. Like `mode`, it holds only file writes and commands, so add a managed `'ask'` or `'deny'` for other tools that can change things, such as a code execution tool.
- **`managed_rules`** are checked before `rules`. A managed `'deny'` refuses a call even when it was approved, and a managed `'ask'` holds a call even when a rule in `rules` allows it. A managed `'deny'` matched only inside quoted text, as in `sh -c "curl ..."`, still refuses the call instead of asking, so a commit message that names a denied command is refused too. A command too long to check, over 64 KiB, is refused while any managed `'deny'` about commands applies, with a reason saying so, since it can't be checked against one.
- Every `'deny'`, managed or not, is checked before any `'ask'`, so approving a call never runs one that a rule in `rules` denies: the person running the agent can still make it stricter.
- `max_mode` is checked on its own, before the `'ask'` rules in `rules` and before the person's `mode`, so what it holds stays for a person only. Only an `'allow'` in `managed_rules` skips the blanket ask of a `'read-only'` `max_mode`, and it doesn't skip a `'deny'` or `'ask'` in `rules`, a stricter `mode`, or `protected_paths`.
- A call held by a managed rule or by `max_mode` is `person_only`, like a change to a protected path, and is held the same way, as soon as its arguments are valid, so a tool registered with `requires_approval=True` is held for a person too: an [`ApprovalReviewer`](https://pydantic.dev/docs/ai/harness/approval-reviewer/) never reviews it, and `remember=True` doesn't cover later calls. It runs only on an approval recorded as the person's: see [Who approved](#who-approved). A managed `'ask'` on a tool that is neither a command nor a file write takes the plain approval flow, with `{'permissions': {'person_only': True}}` in its deferred request's metadata. `person_only_request(metadata)` reads that flag from a call's metadata, for a handler that doesn't go through `PermissionRequest`.
- Several `Permissions` on one agent each check every call, so a second `Permissions('full')` can't loosen the first. A run-level capability with the same explicit `id` replaces the agent-level one instead, so keep managed capabilities' IDs, and what may replace them, under the operator's control.

Output tools, such as a `ToolOutput` function, end the run instead of calling a tool, so no rule checks them: keep side effects a managed rule must reach in function tools. `SubAgents` holds the delegates it runs in this process to these limits, and their own delegates, whether or not it shares the `Permissions`: it adds the managed layer, `max_mode`, `managed_rules` and the `ask_commands` they use, to each delegate's run. The person's own `mode` and `rules` reach a delegate only through `SubAgents(shared_capabilities=[...])`. A `max_mode` function is read once per delegation, with the parent run's context, and the delegate gets the mode it returned. A `tools` predicate in `managed_rules` is called with the delegate's run context. Under durable execution, a delegation's child workflow, task or activity can't see the run's capabilities, so `Permissions` carries the layer, with the `max_mode` it read, into the units each tool call starts, only when there is one, and `SubAgents` passes it on to the delegate, the delegate's own delegations included, on every engine. Inside a unit, what was carried is added to the agent's own limits, so it can only narrow them, and a `max_mode` function the unit's context can't answer reads as `'read-only'`. It travels with the call's run context, not its arguments, so the model can't write it, and a run without managed limits records the same calls as before. The layer lands in the engine's record of the call: it's policy configuration, not a secret. A rule whose `tools` is a predicate, or a metadata match JSON would change, can't be carried, so a durable delegation under one raises `UserError`; a tool a `DynamicToolset` provides, which may build a delegation only inside its unit, raises it only if it does delegate. A remote sub-agent runs its own agent on its worker, out of the parent's reach, so `SubAgents` refuses a delegation to one with `UserError` while a managed layer applies. Like the rest of `Permissions`, they are checked in the agent's process, on a machine the person running it may control: they keep an agent within an organization's settings, and are not a sandbox.

## Changing the mode during a run

`mode` can be a function of the run context. It is read on every call, so an application can switch modes while a run is going, and the run's next call follows the new mode:

```python
from pydantic_ai_harness.permissions import PermissionMode, Permissions

current: PermissionMode = 'read-only'
permissions = Permissions(lambda ctx: current)
```

In a durable run, a `mode` or `max_mode` function runs in workflow code and is read again on replay, so it must be deterministic: pass a value that can change, such as a clock, a file or remote configuration, through `deps` or a durable step.

## Telemetry

`Permissions` opens no spans of its own. It records each decision as attributes on core's `execute_tool` span for the call, so a denied or held call can be told apart from one that ran. A run that is not instrumented records nothing:

| Attribute | Value |
| --- | --- |
| `pydantic_ai.permissions.decision` | `allow`, `ask`, or `deny` |
| `pydantic_ai.permissions.source` | what decided: `rule`, `protected` (a call that changes a protected path or runs a protected command), `mode`, `approved` (a held call a person approved, or a person-only call refused because its approval records no person), `remembered` (an approval given with `remember=True`), or `reviewed` (a command `review` cleared). A command `review` didn't clear is `decision='ask'` with `source='mode'` |
| `pydantic_ai.permissions.mode` | the permission mode in effect |
| `pydantic_ai.permissions.reason` | the rule's reason, or why the mode asks, only when `trace_include_content` is on |

A held call also shows up in the run's deferred tool requests and results, which carry the request's `subject` and `reason` as metadata. A call a rule denies shows up in the history as a `ToolReturnPart` with `outcome='denied'`.

## Related

- [Approval Reviewer](https://pydantic.dev/docs/ai/harness/approval-reviewer/): let a second model approve the low-risk calls that need approval.
- [Tool Call Judge](https://pydantic.dev/docs/ai/harness/tool-call-judge/): let a second model block calls.
- [Ask User](https://pydantic.dev/docs/ai/harness/ask-user/): let the model ask a person multiple-choice questions.
