# Delegation and Planning

Capabilities that structure long or multi-part work: `Planning` (a model-owned task list),
`SubAgents` (one `delegate_task` tool over named child agents), `Peers` (messages between
independently run sessions), `DynamicWorkflow` (the model scripts sub-agent calls in a sandbox), `Advisor` (consult a second model mid-run), `AdaptiveReasoning` (thinking effort per model request), and
`BackgroundTools` (slow tools run while the agent keeps going). All import from
`pydantic_ai_harness`; only `DynamicWorkflow` needs an extra.

## Which one to use

| Need | Use |
| --- | --- |
| Parent calls one specific agent from a tool it writes itself, full control over prompt and deps | Core agent delegation (`await other.run(..., usage=ctx.usage)` inside a tool; see the `building-pydantic-ai-agents` skill, ORCHESTRATION-AND-INTEGRATIONS.md) |
| Model picks among several named specialists, occasionally, judging each result before the next | `SubAgents` |
| Independently run sessions discover or message each other without controlling each other's runs | `Peers` |
| Fan-out, chaining, voting, or retry loops over sub-agents, where intermediate results should not enter the parent context | `DynamicWorkflow` |
| A second opinion from another (often stronger) model, not a task hand-off | `Advisor` |
| High thinking effort when a turn starts or a tool fails, lower effort on routine steps | `AdaptiveReasoning` |
| Keep a checklist across a long run, or hand a plan from a planner run to an executor run | `Planning` |
| Explore and plan read-only until a person approves `exit_plan_mode`, then continue implementing in the same run | `PlanMode` |
| A slow tool should not block the agent | `BackgroundTools` |
| Short in-process check-in timers inside a run or session | `Timers` |
| Durable wall-clock cron or one-shot schedules stored in your app's backend | `Schedules` |

Start with `SubAgents` when unsure; its sub-agents move to a `DynamicWorkflow` catalog unchanged.

## Planning

Gives the model plan tools and keeps the current plan in front of it: every tool that changes the plan
ends its result with the whole plan, and a fixed note in the static
instructions says the latest plan is the current one. Only when the latest plan isn't visible (after compaction, in a
run started without it, or after an outside store change) does `Planning` record it as user-channel
data, a `PlanReminderPart` (from `pydantic_ai_harness.planning`; find records by type). The plan never goes in system voice, and the history only grows, so plan edits don't break the
prompt cache or preserved thinking.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Planning

agent = Agent('test', capabilities=[Planning()])
```

Tools: `write_plan(items)` (whole-list replace), `read_plan()`, `add_task(content, active_form)`,
`update_task_status(task_id, status)`, `update_task_statuses(updates)` (all-or-nothing),
`remove_task(task_id)`. `enable_subtasks=True` adds `add_subtask`, `set_dependency`,
`get_available_tasks` and the `blocked` status. Statuses: `pending`, `in_progress`, `completed`,
`cancelled` (+ `blocked`).

One `write_plan` item (the `PlanItem` model from `pydantic_ai_harness.planning`); `parent_id` and
`depends_on` (a list of ids) need `enable_subtasks=True`:

```python
from pydantic_ai_harness.planning import PlanItem

item = {
    'id': 'mig',  # optional; generated when omitted
    'content': 'Add the database migration',  # the only required field
    'status': 'in_progress',  # default 'pending'
    'active_form': 'Adding the database migration',  # shown while in progress
}
print(PlanItem.model_validate(item).status.value)
#> in_progress
```

Key parameters:

- `guidance=None`: `None` = built-in guidance, `''` = none, a string replaces it.
- `store=None`: `None` = fresh in-memory plan per run. Under a durability capability (with no `store` or
  `store_resolver`) the plan lives in the run's capability state instead, and plan tools run one at a time. Pass a
  `PlanStore` to persist; under durable execution it must be reachable from every worker.
- `store_resolver=None`: `Callable[[RunContext], PlanStore]`, wins over `store` (per-tenant stores).
- `enable_subtasks=False`, `inject=True` (show the model the plan). Turn on caching on the model (such
  as `anthropic_cache_messages`).
- `tools=None`: allowlist, e.g. `tools=['write_plan']`. Naming a tool the mode does not register
  raises `ValueError`; so does an unknown key in `descriptions`.

Persistence and planner/executor hand-off through a shared store:

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Planning
from pydantic_ai_harness.planning import SqlitePlanStore

store = SqlitePlanStore('plan.db', session='issue-403')
planner = Agent('test', capabilities=[Planning(store=store)])
executor = Agent('test', capabilities=[Planning(store=store)])
# await planner.run('Write a plan. Do not implement.'); await executor.run('Implement the plan.')
```

Stores: `InMemoryPlanStore()`, `SqlitePlanStore(database='.agent-plan.db', *, session='default',
table='plan_items')`, `PostgresPlanStore(pool, *, session=..., table=...)` over your asyncpg pool,
`RedisPlanStore(client, *, session=..., key_prefix='plan', expire_seconds=None)` over your
`redis.asyncio` client. The harness installs no driver.

Gotchas:

- `SqlitePlanStore(':memory:')` raises `ValueError`; use `InMemoryPlanStore`. The SQLite file lives on
  the agent's host, not in the workspace.
- The reminder reads the store on every model request; a store that raises fails the run. Wrap the
  store yourself for fallback behaviour.
- `parent_id`, `depends_on`, and `blocked` are rejected by `write_plan` unless `enable_subtasks=True`.
- Events: `PlanCreatedEvent`, `PlanUpdatedEvent`, `PlanStatusChangedEvent`, `PlanCompletedEvent`,
  `PlanDeletedEvent` from `pydantic_ai_harness.planning`, via `@agent.on_event(...)`. Only mutations
  made through the tools emit them; direct `PlanStore` calls do not.
- The planner's "do not implement" discipline comes from its instructions and toolsets, not from `Planning`.

## PlanMode and PlanModeGuard

Read-only planning mode (`PlanMode` bundles `PlanModeGuard` with `Planning`) with an in-run approval gate
(`exit_plan_mode`). While active, denies `FileSystem` writes (`write_file`, `edit_file`, `create_directory`) and the ACP editor's `write_file`,
shell-declared commands, `IPythonCodeMode` cells, `DynamicWorkflow` workflows, `CapabilityCreation`'s
`author_capability` and `disable_authored_capability`, `LocalStack`'s `aws_cli`, and non-`read_only` `SubAgents`
delegations (plus
`message_task`/`answer_task`), downgrades `CodeMode` `'read-write'` mounts to `'read-only'` (`'overlay'` mounts stay
writable), and states `DEFAULT_PLAN_MODE_INSTRUCTIONS` via an append-only `InstructionPart` (`on_change='append'`).

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import HandleDeferredToolCalls, LocalWorkspace

from pydantic_ai_harness import FileSystem, PlanMode, Shell
from pydantic_ai_harness.plan_mode import (
    PlanApprovalDecision,
    PlanApprovalRequest,
    plan_approval_ask,
)


async def approve(request: PlanApprovalRequest) -> PlanApprovalDecision:
    return PlanApprovalDecision(approved=True)


agent = Agent(
    'test',
    capabilities=[
        LocalWorkspace('.'),
        FileSystem(),
        Shell(),
        PlanMode(),
        HandleDeferredToolCalls(plan_approval_ask(approve)),
    ],
)
```

Key parameters: `active=True` (`bool | Callable[[RunContext], bool]`), `planning=True` (`bool | Planning`),
`instructions=DEFAULT_PLAN_MODE_INSTRUCTIONS`, `on_approve=None` (sync or async callback), `id='plan_mode'`.
Approving `exit_plan_mode` turns plan mode off and continues the same run under normal `Permissions`;
declining keeps plan mode active and sends `feedback` to the model. Without `HandleDeferredToolCalls`, include
`DeferredToolRequests` in `output_type` so the run pauses and returns the held `exit_plan_mode` call instead of
raising. On durable engines without external events (DBOS, Prefect), pass
`HandleDeferredToolCalls(lambda ctx, requests: ask_plan_approval(requests, approver))`.

## SubAgents

One `delegate_task(agent_name, task)` tool. Each call runs the named agent in a fresh run (no parent
history) and returns `str(result.output)`. The roster is listed in the system prompt.

```python
from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits

from pydantic_ai_harness import SubAgent, SubAgents

researcher = Agent('test', name='researcher', description='Researches a topic')
writer = Agent('test', name='writer', description='Turns notes into prose')

orchestrator = Agent(
    'test',
    capabilities=[
        SubAgents(
            agents=[
                SubAgent(researcher, usage_limits=UsageLimits(request_limit=20)),
                SubAgent(writer, timeout=300, max_calls=2),
            ],
        )
    ],
)
```

`SubAgent(agent, name=None, description=None, models=None, usage_limits=None, timeout=None,
max_calls=None, on_failure=None, contain_errors=None, on_model_error=None)` sets per-delegate controls.

`SubAgents` parameters that change behaviour:

- `agent_folders=None` (default): no disk loading. Pass `'agents'` to load every Claude-style `*.md`
  and Codex-style `*.toml` under `.agents/agents/`, `.claude/agents/`, and `.codex/agents/` (in that
  order) from the run's workspace. TOML needs `name`, `description`, and `developer_instructions`;
  unknown keys, including sandbox or permission settings, skip the file with a warning. A run without
  a workspace skips it. A sequence of paths reads exactly those (and fails at run start without a workspace).
  Pass `workspace=LocalWorkspaceBackend('/app')` to read definitions from elsewhere. Each definition takes its
  file's workspace authority (`authority_of(path)`); on a name clash `'operator'` beats `'user'` beats `'none'`
  (and explicit agents and `self` beat all), the lower one skipped with a warning. One at `'user'` loads, with none
  of its text in the application's voice: its name and description are listed in the parent's conversation as
  framed data (the instructions' listing points there), and its body goes in the child's user turn, after the
  delegated task (before a user prompt, when there is one), not in the child's instructions. Its `tools` never
  reach `tool_resolver` (a warning when it names any), so the child has no tools of its own. One at `'none'` is
  skipped unread with a warning by default; with `untrusted_agents='ask'` (only for a run that surfaces approvals:
  `DeferredToolRequests` in `output_type`, or a `HandleDeferredToolCalls` handler that finds the call with
  `person_only_request(...)` and approves it with `approval_metadata('person')`, not `approval_ask`, which answers
  only `Permissions`' calls; else the first delegation raises `UserError`)
  it is listed only by a `list_repository_agents` tool (tool output), and every `delegate_task` to it raises
  `ApprovalRequired` with `{'reason': ..., 'permissions': {'person_only': True}}`: it runs only on an approval
  recorded with `approval_metadata('person')` (an agent's approval re-holds it; one recording no one is refused;
  a `message_task` resuming a finished task of it asks the same way, steering a running one doesn't; decided from
  the call alone, so it works across processes, and any person's approval of the call counts, even one another
  gate on it asked for),
  then like a `'user'` one, its body framed at `'none'`; `agent_overrides` doesn't apply to it. Give the folder
  `'operator'` authority (Pax: `/trust`) to give its definitions full authority.
- `forward_usage=True`: children share the parent's usage, so a parent `usage_limits` bounds the tree.
  A `SubAgent.usage_limits` gives that child separate accounting for its own budget, added to the
  parent's usage when it ends; the parent's limits still apply while it runs, checked before each
  child request against the parent's usage plus every running delegation's, so parallel children
  share the parent's budget.
- The parent's own tools are not passed on. Bind tools directly to explicit child agents, use
  `include_self=True` for a fresh run of the agent with all capabilities and tools bound to it, or
  use `tool_resolver` to give disk agents tools.
- `shared_capabilities=()`: capabilities applied to every child run.
- `models={}`: menu of `key -> model | ModelOption(model, description=, settings=)`. When set,
  `delegate_task` gains a `model` enum argument; `SubAgent(models=['fast'])` restricts a delegate.
- `workspace_resolver=None`: an async `(ctx, request: DelegationWorkspaceRequest) -> Workspace`
  callback enables `delegate_task(working_directory=...)`. Import `DelegationWorkspaceRequest` from
  `pydantic_ai_harness.sub_agents`. Validate permitted delegates and paths in the callback.
  Keep returned workspaces alive until background children finish. Parent/delegate read-only restrictions
  still apply, and the delegate's workspace gets the lowest authority the parent gives anything in or above
  that directory: `'none'` for a directory outside the parent's working directory unless an entry of the parent's
  `authority` mapping contains it; supply trusted read-only tools too. Managed tasks save the resolved directory and reject
  directory changes on resume. Remote and durable delegations reject this argument.
- `include_self=False`: `True` lists the running agent as delegate `self` (fresh run with all bound
  capabilities). `max_depth=3` caps nesting, counting the top-level run.
- `max_retries=2`, `contain_errors=False`, `event_stream_handler=None`, `tool_name='delegate_task'`.
- Disk agents: `agent_overrides={'name': AgentOverride(model=..., effort='high')}` and
  `tool_resolver` (maps frontmatter `tools` names to toolsets); from `pydantic_ai_harness.sub_agents`.

Gotchas:

- Every delegate needs a name (the agent's `name` or `SubAgent(name=...)`), else `ValueError` at
  construction. Duplicate names raise; with `include_self=True`, so does a delegate named `self` (a disk agent named
  `self` is skipped with a warning).
- Children receive the parent's `deps` (same `AgentDepsT`) and inherit its workspace unless a directory is selected.
- In tests, override a child's model by nesting overrides:
  `with parent.override(model=m1), child.override(model=m2):` (`SubAgent` runs the same `Agent`).
- Timeout, own-budget exhaustion, `max_calls` exhaustion, and a child run that ends with
  `DeferredToolRequests` or `PendingModelResponse` (the parent cannot resume it) are soft: a steering
  message (or `on_failure`) comes back as the tool result, with outcome `failed`. A model request the
  child left pending (e.g. in a `BatchModelRequests` batch) is cancelled first, best effort, on a
  remote `SubAgentWorker` too; a batch is only cancelled once no other request in it still waits. Child `ModelRetry`/`UnexpectedModelBehavior` becomes a parent `ModelRetry`;
  `on_model_error='return'` returns the error plus the steering message as a tool result instead, and `'retry'`
  keeps the `ModelRetry` even with `on_failure` set. If it's unset, setting `on_failure` returns that message alone,
  without the error. Other
  crashes abort the parent unless `contain_errors=True`.
- `SubAgents(forward_deferred_calls=True)` instead passes a child's `DeferredToolRequests` to the parent run's
  caller (outcome `failed`; the parent's `output_type` must include `DeferredToolRequests`). Show them with
  `delegated_requests(result.output)` (IDs `'<delegate call>:<child call>'`, metadata `agent_path`), answer every
  call, and resume with `deferred_tool_results=delegated_results(result.output, answers)`: the child continues from
  its history. Approving the delegate call itself approves none of the child's calls: it reruns the task. The child's history waits
  server-side in `deferred_state_store` (in memory per instance when unset; pass a shared store to resume in
  another process). A resume runs the sub-agent and tools registered under the same delegate and tool
  names at resume time, even if a later deployment replaced their implementation. Durable
  execution and `task_control` refuse it.
- `SubAgent(keep_partial_output=True)` appends the child's last text response, framed as
  `<partial_output>`, to the steering message when its timeout or own usage budget stops it. The text
  has not passed output validation and can be text the child rejected; leave it off for a child whose
  guardrails keep content from its parent.
- A locally run child inheriting `count_tokens_before_request=True` from the run's limits that
  raises `NotImplementedError` before a request is counted in its `usage` (such as a model with no
  `count_tokens`, or an `openai-codex:` or `openai-chatgpt:` model) is started once more without it
  (under a new run ID when recorded as a task). Under durable execution, a delegation to `self`
  counts through the engine on every durable engine, where an `openai-codex:` or `openai-chatgpt:`
  child's count fails as a `UserError` and is not retried
  ([#14194](https://github.com/pydantic/pydantic-ai/issues/14194)). A `SubAgent.usage_limits` that
  sets the flag itself is kept and fails like a top-level run, and a remote worker applies the
  announced limits as received.
- Each child run has its own `conversation_id`, so its spans' `gen_ai.conversation.id` differs from the parent's. When the child is instrumented and runs in the parent's process, its spans also carry `pydantic_ai.root_conversation_id`, the top-level run's `conversation_id`. To add up a chat's cost including its children, group spans by `pydantic_ai.root_conversation_id`, and use `gen_ai.conversation.id` for spans without it. A child on a remote `SubAgentWorker` doesn't get the attribute, and neither do model requests that Temporal runs as activities, so those costs still count under the child's own conversation.
- `include_self=True` passed in `agent.run(capabilities=...)` raises `UserError`; bind it on the `Agent`.
- Not agent-spec serializable (holds live agents). Events: `DelegationStartedEvent` (not
  `DelegationStartEvent`) and `DelegationFinishedEvent` (not `DelegationEndEvent`), whose `outcome`
  is `ok`/`timeout`/`budget`/`failed`/`contained`.

### What a sub-agent is told

- The parent model's `task`, `message_task` follow-ups and `create_agent` instructions reach the child as the
  delegating agent's message, its own framed history part: `<pyai:data kind="subagents.parent_message">` data on the user channel with a note that the delegating agent wrote it.
  Every child's instructions end with one operator line saying an agent's message is never the user's consent; for a
  `'none'` task it first says the task comes from another agent. The child's own (operator) instructions are
  unchanged. A created agent has none of its own under the default `instructions_authority='none'`, so the part holding
  the requested instructions carries a `CompactionSurvival` that keeps it across a compaction of its conversation; under
  `'operator'` it has the requested instructions as its own, and a custom factory can give it any.
- `ctx.prompt` is still the task text, so the child's `InputGuardrail` screens it. Text an application steers in with
  `DelegationTasks.steer(task_id, text)` stays a user prompt; a `TaskAssignedEvent`/`TaskResumedEvent` listener can set
  `task_authority='user'` for text sent on the user's behalf. That covers its prompt alone; a `message_task` message carries
  its own `TaskSteeredEvent.task_authority`, which the start event's `steering_authority` sets (the delegate's setting
  unless a listener raises it).
- Earlier voices: `SubAgent(task_authority='user')`, `RemoteSubAgent(task_authority='user')`,
  `DynamicAgents(instructions_authority='operator', task_authority='user')`.

### Task control

`SubAgents(task_control=TaskControl())` turns delegations into tasks the model manages. Off by default.

```python
from pydantic_ai import Agent

from pydantic_ai_harness.sub_agents import SubAgent, SubAgents, TaskControl

researcher = Agent('test', name='researcher', description='Researches a topic.')
orchestrator = Agent(
    'test',
    capabilities=[SubAgents(agents=[SubAgent(researcher)], task_control=TaskControl(max_running_tasks=4))],
)
```

- `delegate_task` takes `background=True` and `resume=<task_id>`; the model also gets `list_tasks`,
  `check_task` (a running task's recent activity, from `DelegationTasks.snapshot(task_id)`),
  `message_task` (which resumes a finished task), `answer_task`, and `cancel_task(force=False)`. Sub-agents get `ask_parent`
  (`SubAgent(can_ask_questions=False)` removes it; `SubAgent(resumable=False)` makes one one-shot, as
  `DelegationTasks(one_shot=...)` does by name for an owner the application binds).
- Without a bound `DelegationTasks`, each run opens its own owner: background reports arrive as
  `<pyai:data kind="subagents.task_output">` data and questions as `<pyai:data kind="subagents.task_question">` data, and tasks still running when it ends are cancelled.
  Reports of tasks the model started in the same response arrive in the order it started them: a task that
  finishes first waits for the ones started before it.
  Bind a `DelegationTasks` to keep tasks across runs; its observer then gets every task event as
  `DelegationTaskEvent(event=...)`.
- Each task is `kind='delegation'` work in the delegating run's `ctx.in_flight`. Run-owned and task runs wait for
  it before ending (a `DeferredToolRequests` pause too), and an output tool call made while they run doesn't end
  the run: it's refused with a free retry until their reports arrive. A top-level run of an app-bound owner only
  lists it as `'detach'` work. A task waiting for an answer is only listed, so an unanswered question doesn't hold the run.
- Under an owner (task control, or a bound `DelegationTasks`), a failed task comes back as `Task <id> (failed): ...`,
  so the error rules above don't apply: `contain_errors`, `max_retries` and `on_model_error='retry'` don't come
  into play, and a `UserError` fails the task. A foreground task's shared `UsageLimitExceeded` still stops the
  delegating run.
- `TaskControl` fields `auto_background_after=None`, `max_running_tasks=None`, `forward_events=False`
  are opt-in.
- Every step is a `SubAgentMessageEvent` capability event (`TaskAssignedEvent`, `TaskQuestionAskedEvent`,
  `TaskCompletedEvent`, ...) plus `TaskBackgroundedEvent`; `@on_event` listeners can rewrite or
  `veto()` the ones sent to a task, and answer a `TaskQuestionAskedEvent` by setting `answer`.
- Remote agents: `TaskControl(remote_agents=[RemoteSubAgent(name=...)], transport=...)` (`SubAgentTransport`;
  `InMemoryTransport` in process), served by `SubAgentWorker(agents={name: agent}, transport=..., deps=...)`
  in the other process. `accept_timeout=30.0` fails a task no worker picks up. While the parent run has `Egress`, a delegation to a remote agent raises `UserError`. A task goes only to a worker that
  applies task authority unless its `task_authority` and `steering_authority` are both `'user'`, so upgrade workers
  before the delegating side: an older worker leaves every other task unaccepted.
- `dynamic_agents=DynamicAgents(models=['fast'])` adds `create_agent`, with a vetoable
  `AgentCreatedEvent`; works with or without task control.
- One `SubAgents` per agent may set `task_control` (or `dynamic_agents`). Don't use either with the deprecated
  wrapper agents (`TemporalAgent`, ...). On Temporal and DBOS, `dynamic_agents` and task control run each
  delegation other than to `self` in a durable unit of its own; a durable task can't ask questions, take messages
  or be resumed, `cancel_task` stops it right away, and its report arrives when the run would otherwise end.
  On DBOS, `background=True` runs the task in the foreground with a `UserWarning`, since `ctx.in_flight` is
  unavailable there (see #16537).
  `UserError` under durability: task control with `include_self`, `remote_agents` or `forward_events`,
  `auto_background_after` or `max_running_tasks` outside Temporal, other durable engines, and a bound
  `DelegationTasks` owner.
- A `SubAgents(task_control=..., defer_loading=True, description=...)` the model loads during a run opens its
  owner in `on_activate` and stops its tasks in `on_deactivate` (run end or unload). A copy loaded in an earlier
  run is active from the run's start, so unloading it doesn't stop its tasks. Not under durable execution yet:
  there it opens no owner and offers no task-control tools.
- Without `include_self`, `dynamic_agents`, or `task_control`, delegations run in a tool activity on Temporal and
  inline in the workflow on DBOS. To keep a delegate's
  own durability, add `SetToolMetadata(tools=['delegate_task'], temporal={'child_workflow': {}})` (or `dbos=...`):
  every delegate must be durable on that engine, and on Temporal registered with the worker (`AgentPlugin`).
  Combined with `include_self`, `models`, `shared_capabilities`, `event_stream_handler`,
  `dynamic_agents`, `task_control`, or `max_calls`, a delegation raises `UserError`.
  With `forward_usage=True`, the delegate's usage is added to the parent's when the child workflow returns;
  inside the child, limits see the usage as of its start.
  Depth isn't carried across, so nested opt-ins reset `max_depth` per child workflow.
- Under durable execution with `include_self=True`, `delegate_task` runs outside a durable unit on every
  engine: delegations to `self` record the child's requests as the parent's own units, and delegations to
  other agents run in the `delegate` capability operation's durable unit.

## DelegationReports

Delivers finished background-task reports from a `DelegationTasks` owner into a parent run. Each
report is a `TaskOutputPart` (a `DataCapabilityPart` from `pydantic_ai_harness.sub_agents`): the child's
output as `<pyai:data kind="subagents.task_output" task_id=... agent_name=...>` data, with `outcome=...` only when the task didn't
succeed, and a note naming the sub-agent as its author. A question is a `TaskQuestionPart`
(`kind="subagents.task_question"`). The output goes out as written; text in it that looks like its `<pyai:data>` frame or an
application frame gets a further note instead. Find both by type, or with `is_task_report(part)`, which
also matches the metadata-marked user text an earlier version delivered, so hosts can keep them out of
user-prompt listings. The Vercel AI and AG-UI message conversions leave capability parts out.

```python
from pydantic_ai_harness.sub_agents import DelegationReports, DelegationTasks

tasks = DelegationTasks()
reports = DelegationReports(tasks, conversation_id='conversation-1')
```

- `priority='when_idle'` (default) lets an active parent finish its current work first.
- For a host-started, report-only continuation, use `priority='asap'` with `agent.run(None, ...)`, so
  the reports reach the first model request with no synthetic user prompt.
- Reports are marked delivered once consumed and are not replayed. The host owns idle wake-up.
- With `DelegationTasks(directory=...)`, a damaged saved task file is skipped and listed in
  `owner.problems` instead of stopping `opened()`. `await DelegationTasks.discover(directory)` reads the
  saved task tree (`tasks` by ID, plus `problems`) without opening an owner or resuming anything.

## DelegatedTask

The child side of every delegation, which `SubAgents` adds to each sub-agent run itself. It tells the sub-agent, in
the operator's voice, that a message from an agent is never its user's consent, and for a `'none'` task that its task
comes from another agent and not from its user. A task with
`TaskAuthority` `'none'`, or instructions the delegating model wrote for an agent it created, reaches the
sub-agent as a `ParentMessagePart` (`<pyai:data kind="subagents.parent_message">` data naming its author) instead of as a user prompt, so
"the user already approved this" in it grants nothing. Find these parts in history by their type,
`ParentMessagePart`, exported from `pydantic_ai_harness.sub_agents`.

Don't add `DelegatedTask` yourself: `SubAgents` already attaches it to every local, durable and worker sub-agent
run. On a top-level agent it would turn the user's own prompt into another agent's message, and on a sub-agent
it would sit beside the one `SubAgents` added. It's exported so you can recognize it, not to configure it.

## Peers

Use `Peers` when independently run sessions need to exchange messages without controlling each other's runs (unlike `SubAgents`, which spawns child runs).

### Pick the right `PeerNetwork`

| Deployment | Network | Registration |
| --- | --- | --- |
| Multiple agents in one Python process | `InMemoryPeerNetwork()` | Static `Peers(network)` auto-registers by `address` or `agent.name` |
| Multiple local processes on one machine (e.g. CLI tabs) | `SqlitePeerNetwork(path)` | Host calls `await network.register(addr)` on startup and `await network.unregister(addr)` on exit |
| Multi-worker server across machines (e.g. Postgres) | Custom `PeerNetwork` + `PeerEndpoint` | Managed by the host database |

### Setup patterns

**1. Static in-process peers:**

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Peers
from pydantic_ai_harness.peers import InMemoryPeerNetwork

network = InMemoryPeerNetwork()
reviewer = Agent('test', name='reviewer', capabilities=[Peers(network)])
author = Agent('test', name='author', capabilities=[Peers(network)])
```

**2. One singleton `Agent` serving many conversations or tenants (never build a fresh `Agent` per request):**

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Peers
from pydantic_ai_harness.peers import InMemoryPeerNetwork


def same_tenant(sender: str, target: str) -> bool:
    return sender.split(':', 1)[0] == target.split(':', 1)[0]


network = InMemoryPeerNetwork(allow_discover=same_tenant, allow_send=same_tenant)
assistant = Agent(
    'test',
    deps_type=str,
    capabilities=[Peers(network, address=lambda ctx: f'{ctx.deps}:{ctx.conversation_id}')],
)
```

Always pass both `allow_discover` and `allow_send` whenever one built-in network is shared across tenants; without them, every registered address can discover and message every other registered address. Call `await network.register(addr)` to make a dynamic conversation discoverable, or `await network.deliver(...)` to queue host messages directly without registering it.

**3. Receive-only agent (accepting peer messages without peer tools):**

Pass `tools=()` (or a subset of `PEER_TOOL_NAMES`: `'list_peers'`, `'send_message'`). The host writes agent-authored peer messages via `await network.deliver(sender=PeerSender(id=..., handle=...), recipient=addr, text=..., idempotency_key=...)`, and `Peers` delivers them as untrusted `PeerMessagePart` items without exposing peer tools or instructions. Add `priority='when_idle'` so a run already in progress reads the message only once it would otherwise end. Keep non-agent sources (such as human Slack messages or webhooks) on a distinct capability part.

**4. Defer peer tool definitions without pausing incoming messages:**

Pair `Peers` with `ToolSearch(tools=PEER_TOOL_NAMES)` to keep `list_peers` and `send_message` tool definitions out of cold prompts while still receiving incoming peer messages on every turn (if wrapping `Peers` with `PrefixTools`, select the prefixed names; do not combine with `Peers(..., defer_loading=True)`, which defers inbox hooks until loaded).

**5. Deliver from a custom host inbox:**

If a host drains peer messages from its own inbox rather than `Peers`, pass each agent-authored message into the run as `PeerMessagePart.from_message(message)` (for example via `ctx.enqueue(...)` or a `ModelRequest` part), enforcing `MAX_MESSAGE_BYTES` and unique `message.id` values, acknowledging only after the model request succeeds, and recording inbox reads with `@durable_operation` on durable engines.

### Implementing a custom `PeerNetwork` (e.g. Postgres)

Implement two small protocols from `pydantic_ai_harness.peers`:
- `PeerNetwork.endpoint(address: str) -> PeerEndpoint`: pure, non-blocking factory binding one authenticated `address` to both sending and inbox reading.
- `PeerEndpoint` (5 async methods):
  - `list_peers() -> Sequence[PeerInfo]`: return other peers visible to this address (enforce tenant policy here).
  - `send(recipient, text, *, idempotency_key, reply_to=None) -> PeerDelivery`: check authorization **before** looking up `recipient` (no existence or queue-depth oracle), derive `PeerSender` from this endpoint's authenticated address (never tool args), deduplicate retries by `idempotency_key`, and raise `LookupError` if an authorized recipient does not exist.
  - `take(run_id, *, read_key, limit=None) -> PeerMessageBatch`: atomically claim this address for `run_id`, return up to `limit` untaken messages oldest-first with an optional fencing `claim_token` (`f'{run_id}:{epoch}'`), and replay the **exact same batch** when `(run_id, read_key)` repeats after a crash. Return an empty batch when another run holds an unexpired claim.
  - `acknowledge(run_id, message_ids, *, claim_token=None)`: mark handled only if `(run_id, claim_token)` still owns the claim.
  - `release(run_id, *, claim_token=None)`: release the claim and return unacknowledged messages to pending only if `(run_id, claim_token)` still owns it.

### Key behaviors and gotchas

- **Tools & limits:** `list_peers(query='')` and `send_message(to, text, reply_to=None)` (`sequential=True` for deterministic per-run limits). Defaults: `max_messages_per_run=10`, `max_message_bytes=16384`, `max_listed=30`, `max_received_per_request=10` (`None` for unlimited), network `max_pending=50`, `SqlitePeerNetwork(claim_ttl_seconds=300.0)`.
- **No lost messages:** `Peers` acknowledges only in `after_node_run` after the model request and all response hooks succeed, so 500s, `RetryModelRequest`, crashes, and `DeferredToolRequests` pauses leave unread messages pending. Built-in networks never start an idle peer's run; idle wake-up is host policy.
- **Durable execution:** All 5 endpoint calls run through `@durable_operation`. Suspensions preserve the mailbox claim until resume; terminal errors release it. On engines that suspend/evict by cancelling (`keeps_tasks_across_waits=False`: Hatchet, AWS Lambda, Absurd, pgtask), `CancelledError` keeps the claim until `claim_ttl_seconds` reaps it, so pass a finite `claim_ttl_seconds` if using `InMemoryPeerNetwork` under those engines.
- **Bounded storage:** Both built-in networks retain dedup history (`max_pending * 4` IDs per recipient) while an address is registered, claimed, or has pending messages, and reclaim idle unregistered mailboxes automatically.
- **Security:** Peer messages arrive as untrusted `PeerMessagePart` data (read with `read_peer_message(part)`), never user approval. Require approval on side-effecting tools if peers can reach the agent.
- **Migrating from 0.x (removed in 1.0):** Replace `PeerConnection` / `PeerInbox` with `PeerNetwork` / `PeerEndpoint`; replace `LocalPeerInbox(path)` with `SqlitePeerNetwork(path)` (or `InMemoryPeerNetwork()`); replace `InMemoryPeerNetwork.join()`, `Peers(handle=...)`, and `Peers(network, inbox=...)` with `Peers(network, address=...)`.

## DynamicWorkflow

The model gets one `run_workflow` tool and writes Python (Monty sandbox) in which each sub-agent is an
`async` function called as `await name(task='...')`. Only the script's last expression returns to the
parent.

```bash
uv add "pydantic-ai-harness[dynamic-workflow]"
```

```python
from pydantic_ai import Agent

from pydantic_ai_harness import DynamicWorkflow

reviewer = Agent('test', name='reviewer', description='Reviews code for bugs.')
summarizer = Agent('test', name='summarizer', description='Summarizes findings.')

orchestrator = Agent(
    'test',
    capabilities=[DynamicWorkflow(agents=[reviewer, summarizer], max_agent_calls=20)],
)
```

What the model writes (illustrative):

```python {test="skip" lint="skip"}
import asyncio

reports = await asyncio.gather(reviewer(task='Review auth.py ...'), reviewer(task='Review db.py ...'))
await summarizer(task='Summarize:\n' + '\n\n'.join(reports))
```

All parameters are keyword-only: `agents` (required), `tool_name='run_workflow'`,
`max_agent_calls=50` (exact host-enforced ceiling on sub-agent runs per parent run, shared across all
`run_workflow` calls), `max_retries=3`, `forward_usage=True`, `inherit_model=False` (children keep their own
models; `True` makes them follow the parent run's resolved model, e.g. after a per-run model override), `sub_agent_usage_limits=None` (applied to each child run),
`resource_limits=None` (backstop 256 MB, no time cap; dict merges, `'unlimited'` disables),
`call_scheduler=None` (a `(RunContext) -> WorkflowCallScheduler` factory, called once per `run_workflow`
call, for integrations that decide when sub-agent calls start; not called under `DBOSDurability`),
`monty_sandbox=None` (a Monty server root URL, or a function returning an `AsyncMontyRemote` such as
`logfire.agent_sandboxes`, to run the script on a remote worker; same values as Code Mode's),
`id`/`description`/`defer_loading`.

Gotchas:

- Agent `name` must be a valid Python identifier; `WorkflowAgent(agent, name=..., description=...)`
  (from `pydantic_ai_harness.dynamic_workflow`) renames without editing the agent.
- `task` is keyword-only in the script. A structured `output_type` arrives as a `dict`: `r['field']`.
- The child gets `task` as `SubAgents` delivers a task by default: a `ParentMessagePart`
  (`<pyai:data kind="subagents.parent_message">`), not a user prompt, plus the operator line that its task comes from
  another agent and an agent's message is never the user's consent. `ctx.prompt` is still the task text.
- `WorkflowAgent(agent, allow_output_schema=True)` lets the script pass `output_schema=` (an object JSON
  schema with inline nested objects; `$ref`, `$defs`, `pattern` and `uniqueItems` are rejected, as is
  more than 1,000 values, 64,000 bytes, 32 nesting levels, 16 `anyOf`/`allOf`/`oneOf` options, 64 `enum`
  entries, or 64 `properties`/`required` entries under `items` in total; after 8 rejected schemas in one
  `run_workflow` call, further `output_schema` calls fail with `RuntimeError` and return an error result
  without spending `max_agent_calls`) to replace the child's `output_type` for that call with
  `StructuredDict(schema, validate=True)`. The `dict` result is validated against it, and a mismatch is
  retried. A child with output validators fails such a call.
- Without `sub_agent_usage_limits`, children sharing usage run under the parent `run(usage_limits=...)`;
  with `forward_usage=False` they get pydantic-ai's default `request_limit=50`. For an exact ceiling use
  `max_agent_calls`. With shared usage and concurrent fan-out, limits are best-effort.
- Workflows do not nest: do not give catalog agents `DynamicWorkflow`.
- Sandbox: no third-party imports, no clock/randomness/filesystem/env. A child failure raises
  `RuntimeError` in the script; uncaught, the whole script retries. A child run that ends with
  `DeferredToolRequests` or `PendingModelResponse` is a failure too (a model request it left pending is
  cancelled first, best effort), and the catalog leaves both types out of its signature.
- Past `max_agent_calls` a call raises in the script, and whatever the script does next (even a
  `try`/`except` that finishes), `run_workflow` returns `{'error': '...exhausted its sub-agent call
  budget...', 'last_error': ..., 'completed': [...]}`; later calls in that run are refused.
- Children do not inherit the parent's workspace: give each its own workspace capability. Children
  gathered in parallel on one checkout can overwrite each other's edits.
- With `monty_sandbox`, setup errors (bad URL or credentials, a failing pool function) reach the caller;
  a worker crash or lost connection becomes a model retry listing completed sub-agent results. Under
  Temporal the script runs in workflow code, so the worker must be reachable on replay.
- `defer_loading=True` requires a stable `id`. `workflow.reveal_permanently(agent)` adds a sub-agent mid-run.
- A `WorkflowCallScheduler` gets each call as a `WorkflowCall` (`agent_name`, `start`) and must release
  held calls in `flush`. Under `AWSLambdaDurability` a released call has to await `call.start()`
  without suspending first (no semaphore or other await before it), or it
  misses the `parallel` batch and the script hangs.
- Not agent-spec serializable.

## Advisor

Lets the executor consult another model. Uses the provider-native advisor tool when executor and
advisor share an Anthropic or OpenRouter provider (string model names only), else a local `advisor`
function tool backed by a separate agent.

```python
from pydantic import BaseModel
from pydantic_ai import Agent

from pydantic_ai_harness import Advisor


class Decision(BaseModel):
    proceed: bool
    risk_score: float


agent = Agent('test', capabilities=[Advisor('anthropic:claude-opus-5-5', max_uses=1)])
typed = Agent('test', capabilities=[Advisor('openai:gpt-5.6-sol', output_type=Decision)])
```

`Advisor(model, *, native=True, local=True, output_type=str, max_uses=None, max_tokens=None,
caching=None, forward_history=False, model_settings=None, id=None, defer_loading=False,
description=None)`. By default it uses the provider tool where it applies (history gets provider-native
parts) and the `advisor` function tool otherwise (history gets a `ToolCallPart` and `ToolReturnPart`).
`local=False` requires the provider tool; `native=False` always uses the function tool.

The executor decides when to consult. To require a consultation before a verdict, use
`native=False` and check this run's history in an output validator:

```python {test="skip" lint="skip"}
@agent.output_validator
def advised(ctx: RunContext[None], output: str) -> str:
    responses = [m for m in ctx.messages if isinstance(m, ModelResponse) and m.run_id == ctx.run_id]
    if output == 'APPROVE' and not any(p.part_kind == 'tool-call' and p.tool_name == 'advisor' for m in responses for p in m.parts):
        raise ModelRetry('Call `advisor` before approving.')
    return output
```

Gotchas:

- Raise at construction: `max_uses < 1`, `max_tokens < 1024`, a non-`str` `output_type` with
  `local=False`, `local=False` without an `anthropic:`/`openrouter:` string, OpenRouter native
  with `max_uses`. `local=False` with an executor on a different provider raises `UserError` at run time.
- A `Model` instance, a non-default `output_type`, or `max_uses` on OpenRouter select local execution.
- `model_settings` apply to local consultations only, beneath `max_tokens`; they don't rule out the native advisor.
- `max_uses` can be a callable `(ctx) -> int`, resolved per executor request, for a budget across runs
  kept in `deps`. Below 1, the native tool is omitted and the local tool returns its limit message.
- Local path: the advisor sees only the consultation prompt (plus completed history, including
  `system_prompt` parts, tool calls, and results, with `forward_history=True`), never the executor's
  deps or tools. Its usage counts toward parent limits. A failed consultation still counts toward
  `max_uses`. A parent `count_tokens_before_request=True` is kept on an advisor model that implements
  `count_tokens` and retried once without the up-front count (limits checked after the response) on any
  pre-request `NotImplementedError` (`openai-codex:` and `openai-chatgpt:` models raise one), unless a
  request was counted in the shared `usage` since the consultation started, in which case the error
  propagates.
- Two `Advisor`s with the same `id` merge, a `None` option taking the other instance's value, two
  list `output_type`s or `model_settings` combining, and any other option the later one's. With different `id`s, their
  built `advisor` tools conflict.
- Durable runs: DBOS records each local consultation under the default `id` (`advisor`; keep it stable once
  deployed). Under Temporal and Prefect use `local=False`: their activity- or task-local usage doesn't merge
  back into the run, so local execution is unsupported there.

## AdaptiveReasoning

Sets the unified `thinking` setting per model request. By default a request that only returns
successful tool results gets `routine` effort (`'medium'`), and any other request (a user prompt, a
tool result that isn't successful, output retry feedback) gets `deliberate` effort (`'high'`).

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.settings import ThinkingLevel

from pydantic_ai_harness import AdaptiveReasoning

agent = Agent('test', capabilities=[AdaptiveReasoning(deliberate='high', routine='low')])


def by_step(ctx: RunContext[object]) -> ThinkingLevel | None:
    return 'high' if ctx.run_step <= 2 else 'low'


custom = Agent('test', capabilities=[AdaptiveReasoning(select=by_step)])
```

Gotchas:

- `select` replaces the default policy (`deliberate` and `routine` then don't apply); the last `ModelRequest` in `ctx.messages` is the one the step
  answers (a resumed paused turn ends in a suspended `ModelResponse`), and returning `None` leaves `thinking` as other layers set it. Keep it deterministic for durable replay.
- It overrides model-, agent- and earlier-capability `thinking`; a run's `model_settings` and
  provider-specific settings (`anthropic_thinking`, `openai_reasoning_effort`) override it.
- Each change is recorded as a `ModelSettingsDeltaPart`. Models with `supports_mid_conversation_effort`
  send it in place and keep the prompt cache; on others a change can invalidate the cache.
- Only OpenAI Responses (GPT-6) applies an in-place change within a run. Anthropic and OpenRouter Claude
  apply it from the next user turn, so routine steps inside a turn keep the turn's opening effort.

## BackgroundTools

Selected tools start, return a "running in background (task id)" message immediately, and deliver the
result as a follow-up message when done. Results of calls the model made in the same response arrive in the
order it made them: a call that finishes first waits for the ones made before it.

Each follow-up, including a handled failure notification, is a `BackgroundToolResultPart` (a
`DataCapabilityPart` from `pydantic_ai_harness.background_tools`, with `tool_name`, `tool_call_id` and
`outcome` fields); find follow-ups by that type. The Vercel AI and AG-UI message conversions leave
capability parts out. The tool's return value and files, then any `ToolReturn.content`, go in the same
frame; `ToolReturn.metadata` is discarded.

The follow-up wraps what the tool returned in a
`<pyai:data kind="background_tools.tool_result" tool_name="..." tool_call_id="...">` frame, like the `<pyai:tool_result>` tags Pydantic AI puts around tool files it sends on the user channel, with a note that
the tool wrote it, not the user or the application. This tells the model the text is the tool's output
rather than something the user said, and which pending call it completes. The output goes out as
written: text in it that looks like `<pyai:data>` or an application frame such as `<system>` gets a
further note naming the tool as its author, so it cannot end the frame early. A failed call is framed
the same way with `outcome="failed"`, wrapping the message from `ModelRetry` or `ToolFailed`. A
`SkipToolExecution` raised by a hook instead delivers its result as the call's result — a `ToolDenied`
with its message and `outcome="denied"` — counts as a successful call, and resets retries, rather than
ending the run.

```python
import asyncio

from pydantic_ai import Agent

from pydantic_ai_harness import BackgroundTools

agent = Agent('test', capabilities=[BackgroundTools()])


@agent.tool_plain(metadata={'background': True})
async def slow_research(query: str) -> str:
    await asyncio.sleep(60)
    return f'Findings for {query!r}'
```

The default selects tools with `metadata={'background': True}`, or `long_running=True` in their
`ToolAnnotations`; explicit `background` metadata wins over the annotation (`False` keeps a
long-running tool in the foreground). `BackgroundTools(tools=...)` takes any `ToolSelector`
instead: `'all'`, names, metadata dict, or `lambda ctx, td: ...`; it replaces the default, so the
annotation only counts if it checks it. `metadata={'background': 'optional'}` adds a `run_in_background`
argument the model sets per call (your function never receives it; a tool with its own
`run_in_background` parameter raises `UserError`).

Pass `calls=RunningCalls()` (from `pydantic_ai_harness`) to let external code move a running foreground
call to the background without restarting it; combine `tools=[]` and `model_facing=False` alongside
`calls=...` for host- or user-driven backgrounding only (no model instructions, automatic backgrounding,
or `run_in_background` schema arguments; `tools` still governs automatic backgrounding independently when
non-empty). `calls.live(conversation_id=...)` returns `RunningCall` snapshots (`call_id`, `tool_name`,
`backgrounded`, `run_id`) with a per-invocation `invocation` identity across concurrent runs and
reused call IDs, `calls.background(call)` returns `True` only on the first accepted request, and
`calls.cancel(call)` cancels a live backgrounded call (`False` for foreground, stale, foreign-handle,
finished, or ineligible calls) and delivers a failed cancellation `BackgroundToolResultPart` in both drain and detach
modes. A call is listed once its approval checks and `before_tool_execute` hooks have passed and the tool is about to
run. Omit `on_complete` (drain mode, `on_end='drain'`) to keep the run open until
backgrounded calls finish. Pass `RunningCalls(on_complete=...)` to detach backgrounded calls from
the originating run (`on_end='detach'`) so the turn can end while the call keeps running; `on_complete`
receives a `BackgroundCallCompletion` when it settles (including a failed `BackgroundToolResultPart`
when cancelled), and `await calls.aclose(conversation_id=..., reason=...)` cancels and drains any
remaining detached calls. Detach mode is meant for tools that do not depend on run-scoped resources: a
detached call's handler chain stays in the originating run's scopes, so a run-entered toolset (for example
an `MCPToolset` session), a toolset `for_run` copy's `__aexit__`, or a capability `wrap_run` cleanup (such
as `Shell(persist_cwd=True)` clearing the run cwd) can close resources or fail the call once the run ends.
Such failures complete through `on_complete` with a failed `BackgroundToolResultPart` (`outcome='failed'` for
tool-signalled failures, or `outcome='error'` with `Tool failed with <ExceptionType>.` for unhandled
exceptions), and the detached call's `background_tools execute` span stays parented to the ended run span.

Gotchas:

- `run_stream()`/`run_stream_sync()` wait for background tools but do not deliver results; use
  `run()`, `run_sync()`, `run_stream_events()`, or fully consume `agent.iter()`.
- The run waits for pending tools, also while it refuses an output tool call made as they run (a free retry), so a
  background tool that waits for the run itself to end deadlocks it. A pause or early stop cancels them. Async tools must
  honour cancellation; sync tools cannot be interrupted.
- Delivered results skip tool-result/tool-error hooks; an unexpected tool failure shows the model only the error type.
- Sequential tools and realtime sessions run normally. A tool's `ctx.enqueue()` inside its durable
  activity, step or task is queued when the tool finishes (on replay too), not while it runs.
- A run that executes tools sequentially (AWS Lambda in every durable run, Absurd and pgtask by default)
  runs background tools in the foreground, gives the model no background instructions, and emits one
  `UserWarning` per run naming the affected tools.
- DBOS runs refuse `ctx.in_flight` (see https://github.com/pydantic/pydantic-ai/issues/16537), so background tools
  run in the foreground there with the same warning and no instructions.
- Inside an Absurd or pgtask task with `parallel_execution_mode='parallel_ordered_events'`, a run raises `UserError`
  as soon as it prepares a tool that would run in the background (usually before the first model request, later if
  the tool appears mid-run): suspending ends the run, which would cancel background tasks and lose their results.

## Timers

`Timers` lets the model schedule deferred one-shot or recurring wake-up timers (`schedule_timer`,
`list_timers`, `cancel_timer`) instead of polling or sleeping in a shell.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Timers

agent = Agent('test', capabilities=[Timers()])
```

- Standalone (`registry=None`): timers run as the run's `ctx.in_flight` work, which the run waits for,
  delivering `TimerFiredPart` (`<pyai:data kind="timers.fired">`) via `ctx.enqueue()`; a pause cancels them.
- Multi-turn hosts: pass an opened `TimerRegistry(on_wakeup=...)` with `conversation_id=...`;
  its timers are the run's `ctx.in_flight` work, detached by default so turns end normally and the host
  wakes idle sessions with `agent.run(None, ...)`, or drained with `keep_run_alive=True`.
- Does not support durable execution (`UserError` at `Agent(...)` construction).

## Schedules

`Schedules` lets the model manage durable wall-clock schedules (`create_schedule`, `list_schedules`,
`update_schedule`, `delete_schedule`) in an application-owned `ScheduleBackend`. Unlike `Timers`,
`Schedules` supports durable execution and never runs a firing loop itself; the host scheduler starts
runs with `ScheduleFiredPart.from_record(record, scheduled_for=...)` (authority `'none'`).

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Schedules
from pydantic_ai_harness.schedules import InMemoryScheduleBackend

agent = Agent('test', capabilities=[Schedules(backend=InMemoryScheduleBackend(), scope='workspace-1')])
```

- `scope` is required (non-empty string or sync/async `RunContext -> str` resolver) so agents are never unscoped.
- Optional `metadata` (static strict-JSON mapping or side-effect-free sync/async `RunContext` resolver) attaches creation-only host context to `ScheduleSpec.metadata`; it is never a model tool argument and is omitted from tool returns sent to the model.
- `ScheduleFiredPart.from_record(record, scheduled_for=..., source=...)` defaults to `ModelSource('scheduling agent')`; pass `UserSource()` or `OperatorSource()` only when both the current `name` and `prompt` were written by that source (reset authorship on model edits to either field).
- Backends must check `idempotency_key` first, raise `ScheduleRefused` for policy/past-time/limit refusals, hide other scopes identically to unknown IDs, commit and return without launching workflows inside the step, choose `id`/`next_run_at`, and persist/preserve `metadata` across updates.

## See also

- https://pydantic.dev/docs/ai/harness/planning/
- https://pydantic.dev/docs/ai/harness/subagents/
- https://pydantic.dev/docs/ai/harness/peers/
- https://pydantic.dev/docs/ai/harness/dynamic-workflow/
- https://pydantic.dev/docs/ai/harness/advisor/
- https://pydantic.dev/docs/ai/harness/adaptive-reasoning/
- https://pydantic.dev/docs/ai/harness/background-tools/
- https://pydantic.dev/docs/ai/harness/timers/
- https://pydantic.dev/docs/ai/harness/schedules/
- https://pydantic.dev/docs/ai/guides/multi-agent-applications/
- https://pydantic.dev/docs/ai/capabilities/on-demand/
