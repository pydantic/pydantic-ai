# Permissions

Ask a person before the agent writes files or runs commands, by permission mode, and allow, ask about, or deny tool calls and shell commands by rule.

> [!NOTE]
> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](https://pydantic.dev/docs/ai/harness/#version-policy).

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

`approval_ask` asks the approver about each held call in turn and returns its answers in place. A denied call does not run; the model receives a tool result saying the user denied it, with the person's `reason` when given. Approvals that other capabilities ask for, such as a tool registered with `requires_approval=True`, are left for the next handler.

A `PermissionDecision` with `remember=True` lets later calls of the same tool on the same command or path run without asking for the rest of the conversation (keyed by `conversation_id`):

- **In-process runs**: remembered approvals live in the `remembered` set. Pass your own set to share it, clear it, or drop it with the conversation.
- **Durable execution workflows**: remembered approvals are stored in message history, in the metadata of the approved call's `ToolReturnPart`. They hold across workflow replays and in later runs given that history. Because a history marker skips asking, only pass trusted history; compaction that drops the part makes the call ask again.

In a [durable](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/) run, `approval_ask` takes a resume token so the engine can record its answer:

- **Temporal** ([`TemporalDurability`](https://pydantic.dev/docs/ai/capabilities/durable_execution/temporal/)) and **Absurd** ([`AbsurdDurability`](https://pydantic.dev/docs/ai/harness/absurd/#waiting-for-approvals-and-answers)): `approval_ask` runs in the activity or step that records its answer, so the approver must return quickly.
- **AWS Lambda** ([`AWSLambdaDurability`](https://pydantic.dev/docs/ai/harness/aws-lambda/#approvals)): `approval_ask` runs in the step that records its answer, so the approver must return quickly; the callback created for the wait stays open until it expires, so set `HandleDeferredToolCalls(..., timeout=...)`. To wait for a person instead, write a handler that takes the token and hands it off, and call `permission_requests` to extract the held calls. Resolving the token can approve or deny calls, but cannot remember approvals: only `ask_permissions` and `approval_ask` record `remember=True`.
- **Other durable engines**: refuse resume-token handlers with a `UserError` (see [Engines](https://pydantic.dev/docs/ai/capabilities/handle-deferred-tool-calls/#engines)). Pass the two-parameter handler `HandleDeferredToolCalls(lambda ctx, requests: ask_permissions(requests, approve))` instead.

## Which calls are checked

- **File writes** are the `FileSystem` tools `write_file`, `edit_file`, `create_directory`, and the opt-in `delete_file`, `move_file`, and `copy_file`, recognized by their tool kind, so a renamed or prefixed tool is still recognized. They only reach files inside the file system's root, so `'auto'` lets them run. A move or copy is asked about by both paths, `"source" -> "destination"`, so a remembered approval covers only that source and destination.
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

`move_file` and `copy_file` take a `source` and a `destination` rather than a `path`, so an ask or deny rule that globs `path` is also checked against each of them, as its `path`. For example, `PermissionRule('deny', args={'path': 'private.txt'})` refuses moving or copying `private.txt`, in either direction, before anything is read or written. Allow rules aren't applied this way: allowing a `path` doesn't allow moving or copying it. Each endpoint is matched on its own, as `path` with no other arguments, so a rule whose `args` also names another argument doesn't match it this way: `args={'path': 'private.txt', 'destination': 'export/*'}` doesn't refuse copying `private.txt` to `export/report.txt`. To match a specific endpoint, or to combine conditions on both, use the real argument names, `source` and `destination`, as in `args={'source': 'private.txt', 'destination': 'export/*'}`. An allow rule for a move or copy uses them too.

With `FileSystem(create_parents=True)`, `write_file`, `move_file`, and `copy_file` create missing parent directories without a `create_directory` call, so the ask and deny rules for that `FileSystem`'s own `create_directory` tool, whatever it is named, are also checked against each parent it would create, matched as its `path` relative to its root: one that asks holds the call and one that denies refuses it, with a reason naming the directory. Only a destination the `FileSystem` accepts is checked, so a path outside its root or denied by its patterns gets its usual error. Such a call's subject also names the directories, as in `out/report.txt (creates "out")`, and `PermissionRequest.creates` lists them. A remembered approval holds only for the same file and directories, so one for the file alone does not cover creating them, and an approval given through `ask_permissions` or `approval_ask` covers only the directories it showed: if the call needs to create another by the time it runs, it is held again. An allow rule for the write, move, or copy itself also covers creating its missing parents, as that is part of carrying out the call it allows; to require approval for directories a call creates implicitly, add an ask rule for `create_directory`, or leave `create_parents` off.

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

Some commands are too complex to split: those with `$` (expansions, substitutions, and `$'...'` quoting), backticks, quoted or escaped operators (`echo '|'`), brace expansion (`{rm,-rf,x}`), a pattern in a command name (`/bin/r[m]`), process substitution, subshells, here-documents, line breaks or carriage returns, or unbalanced quotes. Every command on a `'windows'` workspace falls into this category too, because PowerShell quotes differently; its words are compared case-insensitively. For these commands:

- **Allow rules**: no `command` rule allows the command.
- **Ask and deny rules**: the command text is checked with quotes removed, so `python -c 'a(); rm -rf x'` still matches `'rm -rf'` (as an ask, since the match is inside quotes).
- **Shell expansions**: when the shell expands part of the command (`$` or a backtick outside single quotes, brace expansion, a line continuation, or a pattern in a command name), a rule's words could be hidden. The call asks whenever ask or deny command rules apply to the tool.
- **No rule matches**: without a shell expansion (or when no ask or deny command rules apply to the tool), the permission mode decides. For example, `grep -E 'a|b' x.py` or a multi-line script runs in `'full'` when only a deny rule is configured.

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

A held file write's `PermissionRequest.operation` says which change it makes, such as `'delete'`, `'move'`, or `'copy'`, so an approver can ask "Delete report.txt?" rather than presenting every change as a write. A held call also shows up in the run's deferred tool requests and results, which carry the request's `subject` and `reason` as metadata. A call a rule denies shows up in the history as a `ToolReturnPart` with `outcome='denied'`.

## Related

- [Approval Reviewer](https://pydantic.dev/docs/ai/harness/approval-reviewer/): let a second model approve the low-risk calls that need approval.
- [Tool Call Judge](https://pydantic.dev/docs/ai/harness/tool-call-judge/): let a second model block calls.
- [Ask User](https://pydantic.dev/docs/ai/harness/ask-user/): let the model ask a person multiple-choice questions.
