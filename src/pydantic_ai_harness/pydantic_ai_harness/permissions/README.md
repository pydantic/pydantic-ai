# Permissions

Ask a person before the agent writes files or runs commands, by permission mode, and allow, ask about, or deny tool calls and shell commands by rule.

> [!NOTE]
> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](https://pydantic.dev/docs/ai/harness/#version-policy).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/permissions/)

```mermaid
flowchart TB
    accTitle: Permissions: allow, ask about, or deny each tool call
    accDescr: Permissions checks each tool call against the rules, then the permission mode. An allowed call runs. A file write or command that asks is held with ApprovalRequired and goes to the approver through approval_ask; an approved call runs. Other held calls are left for the next handler. A call denied by a rule or by the approver does not run, and the model gets a tool result saying so.
    call["tool call"]
    perms["Permissions<br/>rules, then mode"]:::capability
    held["held with<br/>ApprovalRequired"]
    person["approver<br/>through approval_ask"]:::external
    run["call runs"]
    denied["denied by a rule<br/>or by the approver"]:::blocked
    call --> perms
    perms -->|"allow"| run
    perms -->|"ask (file write<br/>or command)"| held --> person
    person -->|"approved"| run
    person -.-x denied
    perms -.-x denied
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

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

`approval_ask` asks the approver about each held call in turn, and returns its answers in place. A denied call does not run, and the model gets a tool result saying the user denied it, with the person's `reason` when they gave one.

A `PermissionDecision` with `remember=True` also lets later calls of the same tool on the same command or path run without asking, for the rest of the conversation (by the run's `conversation_id`):

- Outside durable execution, the approval is kept in the `remembered` set, in this process. Pass your own set in to share it, clear it, or drop it with the conversation.
- Inside a durable execution workflow, the approval is kept in the message history, in the metadata of the approved call's `ToolReturnPart`. It holds when the workflow replays, and in a later run given that history. Since a marker in the history skips asking, only pass in history you trust. Compaction that drops the part makes the call ask again.

Approvals that other capabilities ask for, such as a tool registered with `requires_approval=True`, are left for the next handler.

In a [durable](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/) run, `approval_ask` takes a resume token, so the engine records its answer:

- **AWS Lambda**: [`AWSLambdaDurability`](https://pydantic.dev/docs/ai/harness/aws-lambda/#approvals) is the only engine that supports this so far. `approval_ask` runs in the step that records its answer, so its approver must answer quickly. The callback created for the wait stays open, so set `HandleDeferredToolCalls(..., timeout=...)` to make it expire. To wait for a person, write a handler that takes the token and hands it on, and use `permission_requests` to find the held calls in the requests it gets. The answer it resolves the token with can approve or deny them, but not remember an approval: only `ask_permissions` and `approval_ask` record `remember=True`.
- **Other engines** refuse a handler that takes a token with a `UserError` (see [Engines](https://pydantic.dev/docs/ai/capabilities/handle-deferred-tool-calls/#engines)). Pass the two-parameter handler `HandleDeferredToolCalls(lambda ctx, requests: ask_permissions(requests, approve))` instead.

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

A command that is too complex to split is judged differently. It is one when it has `$` (expansions, substitutions, and `$'...'` quoting), backticks, quoted or escaped operators (`echo '|'`), brace expansion (`{rm,-rf,x}`), a pattern in a command name (`/bin/r[m]`), process substitution, subshells, here-documents, line breaks or carriage returns, or unbalanced quotes. Every command on a `'windows'` workspace is too, since PowerShell quotes differently; its words are compared ignoring case. For such a command:

- No `command` rule allows it.
- Its text, with quotes removed, is checked against the ask and deny rules. So `python -c 'a(); rm -rf x'` still matches `'rm -rf'`, as an ask since the match is in quoted text.
- When the shell expands part of it (`$` or a backtick outside single quotes, brace expansion, a line continuation, or a pattern in a command name), the expansion could hide a rule's words. So it asks whenever ask or deny command rules apply to the tool.
- Otherwise, when no rule matches, the mode decides. So `grep -E 'a|b' x.py` or a multi-line script runs in `'full'` with only a deny rule.

An allow rule trusts everything after its words, so allowing `find` also allows `find . -delete`: allow the narrowest commands you can. Deny rules match words, not behavior, so `rm --recursive --force` does not match `'rm -rf'`. Rules are checked when a call is about to run, so calls to [external tools](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#external-tool-execution), which your application runs, are not checked. Like `ask_commands`, rules are a convenience, not a sandbox.

In an agent spec, `rules` is a list of mappings of these fields (`PermissionRuleSpec`), with `tools` limited to the serializable forms.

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
| `permissions.source` | what decided: `rule`, `mode`, `approved` (a held call a person approved), or `remembered` (an approval given with `remember=True`) |
| `permissions.mode` | the permission mode in effect |
| `permissions.reason` | the rule's reason, or why the mode asks, only when `trace_include_content` is on |

A held call also shows up in the run's deferred tool requests and results, which carry the request's `subject` and `reason` as metadata. A call a rule denies shows up in the history as a `ToolReturnPart` with `outcome='denied'`.

## Related

- [Approval Reviewer](https://pydantic.dev/docs/ai/harness/approval-reviewer/): let a second model approve the low-risk calls that need approval.
- [Tool Call Judge](https://pydantic.dev/docs/ai/harness/tool-call-judge/): let a second model block calls.
- [Ask User](https://pydantic.dev/docs/ai/harness/ask-user/): let the model ask a person multiple-choice questions.
