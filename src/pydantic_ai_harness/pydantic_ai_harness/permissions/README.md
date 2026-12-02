# Permissions

Ask a person before the agent writes files or runs commands, by permission mode, and allow, ask about, or deny tool calls and shell commands by rule.

> [!NOTE]
> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](https://pydantic.dev/docs/ai/harness/#version-policy).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/permissions/)

## The problem

A coding agent's [`FileSystem`](https://pydantic.dev/docs/ai/harness/filesystem/) and [`Shell`](https://pydantic.dev/docs/ai/harness/shell/) tools run with your permissions as soon as the model calls them. Sometimes that is what you want; sometimes you want to watch what the agent does and stop a `rm -rf` or a `git push` before it happens. Marking each tool `requires_approval=True` asks about every call, including the harmless `ls`, so the person stops reading the requests.

## The solution

`Permissions` holds the calls a permission mode asks about and lets the rest run:

| Mode | File writes | Commands |
|---|---|---|
| `'full'` (default) | run | run |
| `'auto'` | run | run, unless they match `ask_commands` |
| `'read-only'` | ask | ask |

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

`approval_ask` asks the approver about each held call in turn, and returns its answers in place. A denied call does not run, and the model gets a tool result saying the user denied it, with the person's `reason` when they gave one. A `PermissionDecision` with `remember=True` also lets later calls of the same tool on the same command or path run without asking, for the rest of the conversation (by the run's `conversation_id`). That memory is the `remembered` set, which you can pass in to own: share it, clear it, or drop it with the conversation. It lives in this process, so inside a durable execution workflow the approval is kept in the message history instead, in the metadata of the approved call's `ToolReturnPart`: it holds when the workflow replays, and in a later run given that history. Since a marker in the history skips asking, only pass in history you trust; compaction that drops the part makes the call ask again.

Approvals that other capabilities ask for, such as a tool registered with `requires_approval=True`, are left for the next handler.

In a [durable](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/) run, `approval_ask` takes a resume token, so the engine records its answer. Only AWS Lambda durable functions with [`AWSLambdaDurability`](https://pydantic.dev/docs/ai/harness/aws-lambda/#approvals) support that so far; other engines refuse a handler that takes a token with a `UserError` (see [Engines](https://pydantic.dev/docs/ai/capabilities/handle-deferred-tool-calls/#engines)), so there pass the two-parameter handler `HandleDeferredToolCalls(lambda ctx, requests: ask_permissions(requests, approve))` instead. On Lambda, `approval_ask` runs in the step that records its answer, so its approver must answer quickly, and the callback created for the wait stays open: set `HandleDeferredToolCalls(..., timeout=...)` so it expires. To wait for a person there, write a handler that takes the token and hands it on, and use `permission_requests` to find the held calls in the requests it gets. The answer it resolves the token with can approve or deny them, but not remember an approval for the conversation: only `ask_permissions` and `approval_ask` record `remember=True`.

## Which calls are checked

- **File writes** are the `FileSystem` tools `write_file`, `edit_file`, and `create_directory`, recognized by their tool kind, so a renamed or prefixed tool is still recognized. They only reach files inside the file system's root, so `'auto'` lets them run.
- **Commands** are the tools whose metadata declares `code_arg_language='shell'` and a `code_arg_name`, the argument holding the command, as the `Shell` tools that take a command (`run_command`, `start_command`, and `shell`) do.
- **Sub-agents** run only the capabilities that reach them. A delegate does not see a `Permissions` passed to the parent's run, so pass it in [`SubAgents(shared_capabilities=[permissions, handler])`](https://pydantic.dev/docs/ai/harness/subagents/) to check delegates too.
- Every other tool runs in every mode, unless a [rule](#rules) matches it. Gate a tool of your own with `requires_approval=True`, a [`ToolGuardrail`](https://pydantic.dev/docs/ai/harness/guardrails/), or a [`ToolCallJudge`](https://pydantic.dev/docs/ai/harness/tool-call-judge/).

`ask_commands` is a list of regular expressions, each searched for anywhere in the command. `DEFAULT_ASK_COMMANDS` asks about forced or recursive deletes (`rm -rf`), `git push`, `git reset --hard` and `git clean`, `sudo`, network clients (`curl`, `wget`, `ssh`, and others), package installs, `dd`, and `mkfs`. It is a convenience, not a sandbox: a command can do the same thing in a form no pattern matches, such as a script it writes first. Use a [sandbox](https://pydantic.dev/docs/ai/core-concepts/workspace/) when the agent must not reach something.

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
- `args` maps argument names to globs for their string values. Each value is matched as given and as a normalized path, so `notes/../secrets/key` is also matched as `secrets/key`. On a `'windows'` workspace both forms are compared case-insensitively, with `/` for separators. Symlinks are not resolved. An allow rule needs both forms to match. An ask or deny rule needs either, and also matches the end of a longer path, so `secrets/*` covers `/project/secrets/key` and `../secrets/key`. Values over 4096 characters aren't globbed: ask and deny rules match them, and allow rules don't.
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
- An `'ask'` or `'deny'` rule matches a simple command that contains its first word followed by its other words in order, other words allowed in between. A short-option cluster such as `-rf` matches the same options in any grouping or case (`-fr`, `-Rf`, `-r -f`). So `sudo rm -rf /` and `ls; rm -fr /` match `'rm -rf'`, `git -C repo push` matches `'git push'`, its first word also matches a path ending in it, such as `/bin/rm`, and a pattern with a literal character matches the words it could expand to, so `sudo /bin/r[m] -rf x` matches too, while a bare `*` matches no rule word.
- A rule also matches the text inside one quoted word, as in `sh -c "rm -rf /"`. That text may be data, such as a commit message or a search pattern, so a deny rule matched only there asks instead, and `git commit -m "push the fix"` doesn't match `'git push'`, whose words come from two places.
- Some commands are too complex to split: those with `$` (expansions, substitutions, and `$'...'` quoting), backticks, quoted or escaped operators (`echo '|'`), brace expansion (`{rm,-rf,x}`), a pattern in a command name (`/bin/r[m]`), process substitution, subshells, here-documents, line breaks or carriage returns, or unbalanced quotes. Any command on a `'windows'` workspace is one too, since PowerShell quotes differently, and its words are compared ignoring case. No `command` rule allows such a command. Its text is checked against the ask and deny rules with quotes removed, so `python -c 'a(); rm -rf x'` still matches `'rm -rf'`, as an ask since the match is in quoted text. When part of it is expanded by the shell (`$` or a backtick outside single quotes, brace expansion, a line continuation, or a pattern in a command name), a rule's words could be hidden, so it asks whenever ask or deny command rules apply to the tool. Otherwise, with no rule matching, the mode decides, so `grep -E 'a|b' x.py` or a multi-line script runs in `'full'` with only a deny rule.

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
- `write_file` is every call to that tool, `write_file(docs/*)` globs its `path` argument, and `deploy(env=prod*)` globs a named one. A pattern without a name always globs `path`, so it matches nothing on a tool without a `path` argument: write `web_fetch(url=https://example.com/*)`, not `web_fetch(https://example.com/*)`. A `*` matches across `/` here, so `docs/*` and `docs/**` mean the same thing. Spaces around `=` are dropped, and a named argument's glob, such as `url=http://localhost:*`, matches as written; a name with no glob, such as `deploy(env=)`, raises `UserError`. A leading `./` on a `path` glob is dropped, and so is a leading `**/` in `'ask'` and `'deny'`, which match the end of a longer path anyway: `**/.env` would otherwise miss the top-level `.env`. In `'ask'` and `'deny'`, a `path` glob of only `./`, such as `list_directory(./)`, is `**`; in `'allow'` it raises `UserError`, since `**` would allow every path, not only the working directory. Any other `path` glob ending in `/` raises `UserError`: in Claude Code it names a directory and everything under it, which no one glob matches here without also matching a sibling such as `secrets-old`. Write `secrets/**` for what is under the directory, and add `secrets` to cover the directory itself. A `path` glob starting with `/` or `~` raises `UserError`: Claude Code reads those against the project or home folder, while a relative glob here already matches the end of a longer path.
- A key other than `allow`, `ask` or `deny`, or anything but a list of strings under one, such as a single string, raises `UserError`.
- A wildcard in a tool name, such as `mcp__github__*`, raises `UserError`, and so does Claude Code's rule for a whole MCP server, such as `mcp__github`: a rule names each tool in full, as the agent sees it.
- Claude Code's own tool names (`Read`, `Edit`, `MultiEdit`, `Write`, `Glob`, `Grep`, `WebFetch`, `WebSearch`) raise `UserError` naming the tool to use instead, such as `edit_file`, since a rule naming them would match nothing.
- A `path` pattern ending in `:*` on any name but `Bash` or `Shell`, such as `docs(x:*)`, raises `UserError` too: as a `path` glob it would match nothing. So does a `path` pattern on a shell tool's lowercase name, such as `bash(rm -rf)` or `run_command(rm -rf)`, whose calls have no `path`: write `Bash(rm -rf)`.

`parse_permission_rule(rule, verdict)` parses one string.

## Protected paths

`protected_paths` names paths only a person may approve a change to, such as the agent's own settings, as globs. `protected_commands` names commands that change them, such as the agent's own settings command, as words like an ask rule's `command`. Outside `'full'`, a call that changes one always asks:

```python
from pydantic_ai_harness.permissions import Permissions

permissions = Permissions(
    'auto',
    protected_paths=['/home/me/.config/my-agent', '.git/hooks'],
    protected_commands=['my-agent config set'],
)
```

- A **file write** to a matching path asks. The path is matched as resolved against the working directory and, where the workspace can follow symlinks, as where it leads. A relative glob also matches the end of a path, so `.git/hooks` covers every repository's hooks. A glob that matches a folder also covers everything in it, as in `.gitignore`. Case is ignored, as macOS and Windows file systems do by default.
- A **command** asks when one of its words names a matching path, or when it matches one of `protected_commands`, by the same word matching as an ask rule's `command`. Words are split as the shell would, so quotes and, on POSIX, backslash escapes keep a space in a path, and on Windows backslashes are separators.
    - **Every word counts**: redirection targets, `--option=value` values, a value attached to a short option, as in `-o.pax/x` or `-vt.git/hooks`, a PowerShell parameter's `-Path:value`, and the parts of an interpreter's one-liner, as in `python -c "open('.pax/x', 'w')"`. So do the words of a script a shell runs with `-c`, as in `sh -c '...'`, or one `eval` runs. `~` and environment variables are expanded as in this process.
    - **Wildcards and braces**: a word with wildcards, such as `.git/hook?/pre-commit` or `.pa[x]/x`, asks when a path it could expand to matches, and on POSIX braces are expanded, as in `.pa{x,y}/x`. As in POSIX shells by default, a wildcard doesn't match a name's leading `.`, so `cp dist/* out/` runs while `cp dist/.* out/` asks, but a pattern's group, such as bash's `@(...)` or zsh's `*(D)`, may match one. On Windows, PowerShell's wildcards match a leading `.`, so any wildcard may.
    - **A command that can't be checked asks**: one too long, one nesting scripts too deep, one with a word holding too many short options or wildcards, or braces that expand to too many words, or with too many words holding a wildcard, one with a wildcard that could expand to `.` or `..`, such as `.*`, as it changes where the rest of the path leads, and one that mentions an option letting wildcards match a leading `.`, such as `dotglob`, `GLOBIGNORE` or zsh's `globdots`, as a persistent shell keeps it for the commands after. Inside a durable run, where a replay may run in a process with another environment, nothing is expanded, so a command with a word that would need it asks too.
    - **Reading commands run**: a command made only of programs that read the files they name (`cat`, `grep`, `head`, `ls`, and a few more), run by name rather than by a path such as `./cat` and without redirection.
    - **Not seen**: a path a command builds at run time, as with `cd .git && ...`, a `$(...)` substitution, a variable the command sets itself, or a script the agent wrote, and an option letting wildcards match a leading `.` that was set some other way, as by a shell's rc file or an earlier command a person approved.
- A rule's allow does not let such a call run, and a rule's deny still refuses it. The call is held as soon as its arguments are valid, before a tool registered with `requires_approval=True` or another capability defers it. The held request's `PermissionRequest.person_only` is `True`, and an [`ApprovalReviewer`](https://pydantic.dev/docs/ai/harness/approval-reviewer/) never reviews it. A `PermissionDecision(remember=True)` doesn't cover later calls either, so a person approves each one.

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

- **`max_mode`** is the widest mode `mode` may take, or a function returning it for a run. `mode_for()` returns the stricter of the two, so with the example above the agent runs in `'read-only'`, and the managed `'allow'` lets `git status` through without asking. A wider `mode` acts as `max_mode`.
- **`managed_rules`** are checked before `rules`. A managed `'deny'` refuses a call even when it was approved, and a managed `'ask'` holds a call even when a rule in `rules` allows it. A managed `'deny'` matched only inside quoted text, as in `sh -c "curl ..."`, still refuses the call instead of asking, so a commit message that names a denied command is refused too. A command too long to check, over 64 KiB, is refused while any managed `'deny'` about commands applies, with a reason saying so, since it can't be checked against one.
- Every `'deny'`, managed or not, is checked before any `'ask'`, so approving a call never runs one that a rule in `rules` denies: the person running the agent can still make it stricter.
- `max_mode` is checked on its own, before the `'ask'` rules in `rules` and before the person's `mode`, so what it holds stays for a person only. Only an `'allow'` in `managed_rules` skips the blanket ask of a `'read-only'` `max_mode`, and it doesn't skip a `'deny'` or `'ask'` in `rules`, a stricter `mode`, or `protected_paths`.
- A call held by a managed rule or by `max_mode` is `person_only`, like a change to a protected path, and is held the same way, as soon as its arguments are valid, so a tool registered with `requires_approval=True` is held for a person too: an [`ApprovalReviewer`](https://pydantic.dev/docs/ai/harness/approval-reviewer/) never reviews it, and `remember=True` doesn't cover later calls. When an earlier hold on the same call, such as a first `Permissions`' own, is approved by the reviewer, the `person_only` hold holds the call again, for a person. Only `ApprovalReviewer` marks the approvals it gives, so an approval from any other handler, including one that answers in code or asks a model, counts as the person's: an application that approves calls automatically shouldn't answer `person_only` requests. A managed `'ask'` on a tool that is neither a command nor a file write takes the plain approval flow, with `{'permissions': {'person_only': True}}` in its deferred request's metadata. `person_only_request(metadata)` reads that flag from a call's metadata, for a handler that doesn't go through `PermissionRequest`.
- Several `Permissions` on one agent each check every call, so a second `Permissions('full')` can't loosen the first.

`SubAgents` holds the delegates it runs in this process to these limits, and their own delegates, whether or not it shares the `Permissions`: it adds the managed layer, `max_mode`, `managed_rules` and the `ask_commands` they use, to each delegate's run. The person's own `mode` and `rules` reach a delegate only through `SubAgents(shared_capabilities=[...])`. A `max_mode` function is read once per delegation, with the parent run's context, and the delegate gets the mode it returned. A `tools` predicate in `managed_rules` is called with the delegate's run context. Inside a durable unit, whose context carries the agent but not the run's capabilities, `SubAgents` reads the agent's own capabilities, since a durable engine refuses a `Permissions` added per run. The deprecated `TemporalAgent` with a custom six-argument `temporalize_toolset_func` builds its toolsets without the agent, so a delegation there can't carry the managed layer. A remote sub-agent runs its own agent on its worker, out of the parent's reach, so `SubAgents` refuses a delegation to one with `UserError` while a managed layer applies, as it does a child-workflow delegation from an agent whose own `Permissions` sets one. A durable engine's child workflow, task or activity reads its agent's own capabilities, not a layer its run was given, so while a managed layer applies, `SubAgents` also refuses a delegation to a delegate bound to any durable execution engine that has its own `SubAgents` or `SubAgentToolset`, or a `DynamicCapability` or `DynamicToolset` that could build one, but no `Permissions` with the same `max_mode` and `managed_rules`, even one that would never delegate again ([#14944](https://github.com/pydantic/pydantic-ai/issues/14944)). Under a `max_mode` other than `'full'`, the same layer also needs the same `ask_commands`. A `max_mode` function counts as the same only for an `include_self` delegate, since another agent's child workflow would call it with that agent's context. Like the rest of `Permissions`, they are checked in the agent's process, on a machine the person running it may control: they keep an agent within an organization's settings, and are not a sandbox.

## Changing the mode during a run

`mode` can be a function of the run context. It is read on every call, so an application can switch modes while a run is going, and the run's next call follows the new mode:

```python
from pydantic_ai_harness.permissions import PermissionMode, Permissions

current: PermissionMode = 'read-only'
permissions = Permissions(lambda ctx: current)
```

## Telemetry

`Permissions` emits no spans of its own. It records each decision as attributes on core's `execute_tool` span for the call, whatever the content settings, so a denied or held call can be told apart from one that ran:

| Attribute | Value |
| --- | --- |
| `permissions.decision` | `allow`, `ask`, or `deny` |
| `permissions.source` | what decided: `rule`, `protected` (a call that changes a protected path or runs a protected command), `mode`, `approved` (a held call a person approved), or `remembered` (an approval given with `remember=True`) |
| `permissions.mode` | the permission mode in effect |
| `permissions.reason` | the rule's reason, or why the mode asks, only when `trace_include_content` is on |

A held call also shows up in the run's deferred tool requests and results, which carry the request's `subject` and `reason` as metadata. A call a rule denies shows up in the history as a `ToolReturnPart` with `outcome='denied'`.

## Related

- [Approval Reviewer](https://pydantic.dev/docs/ai/harness/approval-reviewer/): let a second model approve the low-risk calls that need approval.
- [Tool Call Judge](https://pydantic.dev/docs/ai/harness/tool-call-judge/): let a second model block calls.
- [Ask User](https://pydantic.dev/docs/ai/harness/ask-user/): let the model ask a person multiple-choice questions.
