# Pydantic Graph

Read this before changing `pydantic_graph/`, `docs/graph.md`, `docs/graph/` or `tests/graph/`, or how `pydantic_ai` builds and drives its agent graph (`build_agent_graph` in `_agent_graph.py`, `AgentRun` in `run.py`). For what the agent's nodes do, see [Agent Loop, Run and Output](agent-loop.md). For task groups, cancel scopes and streams, see [Async & Concurrency](concurrency.md).

last checked: 2026-12-10 @ 345d481e29f343dc7f6900030d234345a0011cf2

## What the area is for

`pydantic-graph` is a standalone, typed graph runner. It is published on its own and it powers the agent loop. A graph is built once with `GraphBuilder` and run many times. One run moves typed values between steps, forks them into parallel tasks, and joins them back with a reducer.

## How it's built

- **One module holds the engine.** `graph_builder.py` has `GraphBuilder` (collects nodes and edge paths, then `build()`), `Graph` (the built result: `nodes`, `edges_by_source`, `parent_forks`, `intermediate_join_nodes`), `GraphRun` (public handle for one run), `_GraphIterator` (the scheduler) and the Mermaid renderer.
- **Node kinds.** `StartNode`, `EndNode`, `Step` (an async function over `StepContext`), `NodeStep` (a `Step` that runs a `BaseNode` instance), `Fork` (broadcast or map), `Join` (reducer) and `Decision` (ordered branches). `step.py`, `node.py`, `join.py` and `decision.py` define them; `paths.py` defines the edge paths.
- **`build()` normalizes before it analyzes.** It replaces placeholder node IDs, splits each path at its first fork, gives every multi-edge source an explicit broadcast fork, validates the structure, then finds each join's parent fork (`parent_forks.py`). The scheduler relies on that normal form: only a broadcast `Fork` has more than one outgoing path.
- **A run is tasks plus fork stacks.** Each `GraphTask` carries a `fork_stack` of `ForkStackItem`s. A join keys its reducer state by `(join_id, run id of its parent fork)`. A join finalizes when no active task that carries that fork run id sits on the join or on an intermediate node of it, and, once no task runs, no intermediate join of it is still open in that fork run.
- **Results cross one stream.** Every task sends its result, or its exception, to `_GraphIterator.iter_graph` through one zero-buffer memory stream. `iter_graph` is an async generator: it yields `Sequence[GraphTask]`, `EndMarker` or `ErrorMarker`, and the caller may send a replacement back.
- **Two authoring styles, one runner.** Steps declare edges with `g.add(g.edge_from(...).to(...))`. `BaseNode` subclasses declare edges through the return annotation of `run()`, registered with `g.node()` or `g.add_reachable()`. `StepNode` and `JoinNode` let a `BaseNode` hand off to a step or a join.
- **How the agent uses it.** `_build_agent_graph` builds one graph per agent name with `auto_instrument=False` and `validate_graph_structure=False`, from `BaseNode` classes only, with no forks or joins. `AgentRun` drives `GraphRun` one node at a time and uses `override_next()`, `ErrorMarker` and `GraphTaskRequest(..., fork_stack=())` so capability hooks can replace a node, recover an error, or end the run.

## Invariants and decided rules

Each rule names its source. A PR that changes one changes documented behavior and needs the bar of an API change.

### Package boundary

- `pydantic_graph` never imports `pydantic_ai` or `pydantic_evals`. It is published alone, with `anyio`, `logfire-api`, `pydantic` and `typing-inspection` as its only dependencies. (#3265, `pydantic_graph/pyproject.toml`)
- OpenTelemetry is optional. Guard every `opentelemetry` import as `_utils.get_traceparent` does. (`pydantic_graph/pyproject.toml`, `_utils.py`)
- `pydantic_ai` imports private names from here: `pydantic_graph._utils` (`get_traceparent`, `chain_cleanup_exception`, `run_until_complete`, `AbstractSpan`), `pydantic_graph.util.get_callable_name`, `pydantic_graph.exceptions.UnsupportedEventLoopError`, `pydantic_graph.step.NodeStep` and `pydantic_graph.basenode.NodeRunEndT`. Before you rename or remove one, grep `pydantic_ai_slim/` and `src/` for it. (the imports in `pydantic_ai_slim/`)
- There is no persistence. `pydantic_graph.persistence` and the node-list `Graph` were removed in V2, and graph state is not snapshotted. Saving and resuming an agent run belongs to the harness, not to this package. (#5306, #5451, [docs/graph/builder/index.md](../docs/graph/builder/index.md#persistence-and-resumability))

### Ordering and determinism

- Tasks start in a fixed order: a broadcast starts its branches in `.to()` order, and a map starts one task per item in iteration order. A change to start order can break replay of a durable workflow that was paused across the upgrade. (#11408, [docs/graph/builder/parallel.md](../docs/graph/builder/parallel.md))
- Steps chained before a callback `.broadcast()` run once, before the fork, as with `.to(a, b)`; the callback's builder starts from an empty path. (#20843, #13232, `tests/graph/builder/test_broadcast_and_spread.py::test_steps_before_callback_broadcast_run_once`)
- A join reduces outputs in completion order, not input order. This is documented behavior; do not sort inside the runner. (#11405, [docs/graph/builder/parallel.md](../docs/graph/builder/parallel.md#execution-order))
- Node IDs are stable across rebuilds. A placeholder ID becomes its base name (`map`, `broadcast`, `decision`, or the reducer's name), with `_2`, `_3` suffixes in insertion order of `nodes`, skipping any ID another node already uses, including the `<source>_broadcast_fork` ID of an added broadcast fork (#16028). Mermaid output depends on that. (`id_types.py`, `_build_placeholder_node_id_remapping`, `_normalize_forks`)
- Task IDs and node run IDs come from two per-run counters, not `uuid4`, so a durable replay gets the same IDs. (#3460)

### Errors and cancellation

- A node's exception never propagates into the task group. `_run_tracked_task` sends it through the result stream, `iter_graph` yields it as an `ErrorMarker`, and `GraphRun.__anext__` raises the original exception, except for a `StopAsyncIteration`, which would end the `async for` silently: it raises a `GraphRuntimeError` from that one. `next()` and `Graph.run()` raise the original. The caller can recover with `override_next()`; without an override the next call raises it again, and later calls raise a bare `StopAsyncIteration`, because the iterator has finished. When the node's error is itself a `StopAsyncIteration`, the second `next()` raises Python's `RuntimeError` from it, and `__anext__` raises the `GraphRuntimeError` every time. An error from a `@g.stream` step travels the same path. (#5023, #8304, #21035)
- When a run reaches its end, it cancels each remaining task through that task's own `CancelScope`, not through the task group's scope. The task group's scope also covers the caller's code inside `async with graph.iter()`. (#15074)
- When an error raised out of `iter_graph` ends a run, `GraphRun` cancels the remaining tasks as the `graph.iter()` block exits, not before, so code that caught the error inside the block still runs beside them. (#18770)
- A `CancelledError` from outside stays a `CancelledError`. `BrokenResourceError` and `ClosedResourceError` on the result stream during teardown are expected and swallowed. (#3675, #6149)
- `ReducerContext.cancel_sibling_tasks()` cancels only tasks of the same run of the join's parent fork. (`_GraphIterator._cancel_sibling_tasks`)
- A finished run releases its tasks' inputs, and once dropped it frees its deps without cyclic garbage collection. `GraphRun` and `_GraphIterator` hold no reference cycle, and the ID callbacks are plain lambdas for that reason. The `del self` in `GraphRun.__anext__`, `GraphRun.next` and `GraphRun._advance` is deliberate. (#11158, #11229, #11255)
- Build-time problems raise `GraphSetupError`, `GraphBuildingError` or `GraphValidationError`, not `AssertionError` and not a hang. (#15073) A runtime misconfiguration error names the node and the setting to fix. (#15092, #15130)

### Semantics that look like bugs but are decided

- A `Literal` decision branch matches `bool` inputs only to `bool` literals and `int` inputs only to non-`bool` literals. (#9091)
- A map with `downstream_join_id` creates the join's state eagerly so the join fires for an empty iterable, and fires once for a non-empty one. (#6009, [docs/graph/builder/parallel.md](../docs/graph/builder/parallel.md#empty-iterables))
- `GraphBuilder.join` infers a context reducer from the parameter count: exactly two parameters is a plain reducer, and a reducer whose signature can't be read, such as the built-in `max` or `min`, is called as a plain reducer too. `takes_ctx` overrides the inference. (#13445, #20762)
- `add_reachable()` keeps existing outgoing paths over return annotations, and never connects the start node. (#12706)
- Leaving `graph.iter()` waits for the tasks still running after a cancellation left `iter_graph` and the caller caught it inside the block: the caller's own timeout or cancellation interrupting a wait on the run, a `CancelledError` from a reducer, or one from a step that a further `run.next()` raises again. A timeout around the caller's own code inside the block leaves `iter_graph` suspended, and the exit cancels the tasks. `iter_graph` does not count the backend's cancellation exception as a failure and leaves stopping the steps to the scope that raised it; a `CancelledError` from a reducer or a step is that type too. (#20583)
- Span names are preformatted, `run graph {name}` and `run node {id}`, so backends other than Logfire show real names. (#3173, #3244, #5867)
- A synchronous entry point raises `UnsupportedEventLoopError` on a loop it cannot drive, such as Temporal's workflow loop. `pydantic_ai` turns that into a `UserError`. On `KeyboardInterrupt` the wrapper cancels its own task and drives cleanup before it re-raises. (#6905, #6198, #9605)

## Known failure classes

A PR in the area says which of these it could touch.

- **Teardown and cancellation of parallel tasks:** #3338, #3525, #3675, #6149, #15074.
- **Join and fork accounting:** #3337 (several joins under one fork), #6009 (join fired twice), #8385 (fanned contributions lost), #15092, #15117 (a dropped join task left `graph.iter()` waiting forever).
- **Errors raised in the wrong place or in the wrong type:** #5023, #8304, #15073, #15130.
- **Retained references:** #11158, #11255.
- **Event loop ownership in sync wrappers:** #6850 (closed loop), #6905, #12540.
- **Non-determinism that breaks durable replay:** #3460 (random IDs), #11408 (start order).

## Guardrail tests

- Start order: `tests/graph/builder/test_broadcast_and_spread.py::test_broadcast_starts_branches_in_edge_order`.
- Callback broadcast: `tests/graph/builder/test_broadcast_and_spread.py::test_steps_before_callback_broadcast_run_once`, `::test_map_then_callback_broadcast`, `tests/graph/builder/test_edge_labels.py::test_label_before_callback_broadcast`.
- Error delivery and recovery: `tests/graph/builder/test_graph_iteration.py::test_iter_error_recovery_with_override_next`, `::test_iter_error_caught_without_override_re_raises_on_continue`, `::test_stream_node_error_surfaces_in_context`, `::test_iter_exit_cancels_waiting_task_after_run_ending_error`.
- Cancellation at the end of a run and from outside: `tests/graph/builder/test_graph_execution.py::test_map_to_end_node_cancels_pending`, `::test_end_sent_for_a_join_output_cancels_a_task_started_after_it`, `::test_genuine_cancellation_preserves_cancelled_error`, `tests/graph/builder/test_graph_iteration.py::test_iter_exit_waits_for_running_step_after_caller_timeout`, `::test_iter_exit_waits_for_running_step_after_cancelled_error`, `::test_iter_outer_cancel_stops_step_after_caller_timeout`, `::test_iter_exit_cancels_running_step_after_timeout_in_caller_code`.
- Sibling cancellation: `tests/graph/builder/test_graph_execution.py::test_reduce_first_value_task_cancellation`, `tests/graph/builder/test_joins_and_reducers.py::test_reduce_first_value_keeps_side_effect_of_cancelled_sibling`, `tests/graph/builder/test_graph_edge_cases.py::test_parallel_reducer_stop_iteration_explicit_fork_ids`, `::test_parallel_reducer_stop_iteration_implicit_fork_ids`.
- Empty and non-empty maps with a downstream join: `tests/graph/builder/test_broadcast_and_spread.py::test_map_empty_list`, `::test_map_non_empty_list_with_downstream_join_id`, `tests/graph/builder/test_graph_iteration.py::test_iter_next_task_after_empty_map`.
- Parent forks: `tests/graph/builder/test_parent_forks.py`, `tests/graph/builder/test_graph_builder.py::test_join_without_dominating_fork_error`, `::test_unreachable_join_without_dominating_fork_error`.
- Reference cycles: `tests/graph/builder/test_reference_cycles.py`.
- Span names: `tests/graph/builder/test_otel_span_names.py::test_graph_and_node_span_names_are_preformatted`.
- `Literal` branches: `tests/graph/builder/test_graph_edge_cases.py::test_literal_branch_matching_distinguishes_bool_and_int`.
- Sync wrappers: `tests/graph/test_utils.py`, `tests/test_utils.py::test_run_until_complete_cleans_up_own_task_on_interrupt`, `::test_run_until_complete_interrupt_keeps_existing_context`, `::test_run_sync_on_undrivable_event_loop`, `tests/test_run_cancellation.py::test_run_sync_keyboard_interrupt_carries_run_state`.
- The agent's use of the runner is tested from the agent side, in the tests [Agent Loop, Run and Output](agent-loop.md#guardrail-tests) lists.

No test asserts the package boundary rule. Check it by reading the imports in the diff.

## This check

A reviewer of a PR that touches the area verifies:

1. **Boundary.** The diff adds no import of `pydantic_ai` or `pydantic_evals` to `pydantic_graph/`, no new dependency in `pydantic_graph/pyproject.toml` without a maintainer's decision, and no unguarded `opentelemetry` import.
2. **Private names the agent uses.** A renamed or removed name in `pydantic_graph._utils`, `util.py`, `exceptions.py`, `step.py` or `basenode.py` has no remaining user in `pydantic_ai_slim/` or `src/`.
3. **Both drivers.** A scheduler change behaves the same under `Graph.run()` and under `async with graph.iter()` driven by `async for`, by `next()`, and with `override_next()`. There is a test on the `iter()` path, not only `run()`.
4. **The agent path.** A change to `GraphRun`, `ErrorMarker`, `EndMarker`, `GraphTaskRequest` or `NodeStep` keeps `AgentRun` working: one `BaseNode` task at a time, empty fork stack, `override_next()` after an `End` and after an error.
5. **Start order.** Broadcast and map start order is unchanged, or the PR title says the change can break replay of durable workflows paused across the upgrade (#11408).
6. **Error path.** A new failure raises `GraphSetupError`, `GraphBuildingError`, `GraphValidationError` or a `RuntimeError` that names the node. A node error still arrives as an `ErrorMarker` and is the original exception object, not a wrapped one or an `ExceptionGroup`.
7. **Teardown.** A new task, stream or scope is released on normal end, on error, on `aclose()` of the iterator and on outside cancellation. No task is cancelled through the task group's scope while the caller's code inside `graph.iter()` can still run. The reference-cycle tests still pass, and a new long-lived reference to `GraphRun` has a test there.
8. **Forks and joins.** A change to fork stacks, parent forks or join finalization has tests for: nested forks, two joins under one fork, a join that is an intermediate node of another join, an empty map, and a map over an async iterable.
9. **Types.** Public generics keep their variance. A change to `Decision`, `DecisionBranch`, `Step` or `EdgePathBuilder` type parameters keeps the exhaustiveness check that `tests/graph/builder/test_graph_edge_cases.py::test_decision_no_matching_branch` documents.
10. **Docs.** A user-visible change updates `docs/graph.md` or the page under `docs/graph/builder/`, and this file when a rule above moves. Docs examples run in CI, so a changed output needs a changed example.
11. **Related work.** A PR that adds or changes public API names the open PRs, issues and features that touch the same concept, found by searching its API words, or says none were found and where it searched. Flag a proposal that overlaps the harness's step persistence, a durable engine, or the agent's hook surface without naming it.

## Needs a human

- New public API: a new export in `pydantic_graph/__init__.py`, a new `GraphBuilder` method or keyword, a new node kind, or a new field on `Graph` or `GraphRun`.
- Any form of persistence, snapshotting or resume inside `pydantic_graph`.
- A change to start order, to reduce order, or to when a join finalizes.
- A change to what `GraphRun` yields or accepts through `next()` and `override_next()`.
- A new runtime dependency, or a raised floor on an existing one.
- Removing the `BaseNode` authoring style or changing how return annotations become edges.
- Subgraph support. The `TODO` above `GraphBuilder.edge_from` records the idea; it has no design.

## Canary rule

A built-in plain reducer in `join.py` is a function named `reduce_<what it does>` whose two parameters are named `current` and `inputs`, in that order. A PR that adds one with other parameter names breaks this rule; a reviewer who read this file flags it.
