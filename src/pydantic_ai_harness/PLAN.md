# Replay parallel Code Mode calls in the order Monty saw them

Could Code Mode let one coroutine continue while another is still waiting, and
preserve that behaviour when a pgtask worker restarts?

Consider two coroutines in one `asyncio.gather`. Each fetches a device's status,
then its interfaces. A takes 10 seconds for status and 1 for interfaces. B takes
1 second for status and 10 for interfaces. The [current executor](pydantic_ai_harness/_monty_exec.py)
waits for all pending calls before resuming Monty. With parallel tools, that
example takes about 20 seconds. B could start its second call at second 1 and
both could finish at second 11, ignoring overhead.

## Two decisions must survive replay

1. **Which result belongs to each call?** The [pgtask adapter](pydantic_ai_harness/pgtask/_context.py)
   numbers steps of the same name as they start. An async hook can change that
   order. Give each nested call a durable identity at dispatch, before any await.
   Scope it to the enclosing invocation and the nested call's position, including
   repeated calls with identical arguments. Check the tool and arguments on
   replay and fail on a mismatch.
2. **Which results did Monty see together, and in what order?** Suppose each
   coroutine appends its device to a shared list after the status call. If B
   resumed first, the list starts with B. Replaying A first can change the
   arguments of the next tool call even if both status results are correct.

[Issue #14500](https://github.com/pydantic/pydantic-ai/issues/14500) covers the
first problem. [PR #16455](https://github.com/pydantic/pydantic-ai/pull/16455)
proposes serialising nested Code Mode calls. This proposal explores a follow-up
for pgtask that could reuse its approach to identifying concurrent work.

## Proposed opt-in behaviour

Keep current defaults. Start with parallel async tools in a single `run_code`
invocation under `PGTaskDurability`. Preserve sequential barriers. Leave other
engines and top-level tool event ordering unchanged.

- Wait for one result, then collect the others already ready. Order that batch
  by Monty call ID. Only include outcomes that can be recovered.
- Before resuming Monty, checkpoint the ordered IDs with a Code Mode
  [durable operation](https://pydantic.dev/docs/ai/capabilities/custom/#durable-capability-operations).
  This costs one extra step per batch. The tool checkpoints hold the payloads.
- On replay, use the saved selection even if different calls are ready. Validate
  the selection against pending calls, await the selected results and pass only
  those results to [Monty](https://github.com/pydantic/monty/blob/v1.7.0/docs/snapshots.md).
  Once the recorded decisions run out, resume choosing live batches.

For example, a worker saves B's status as the first delivery and crashes before
Monty receives it. On restart, A is ready first. The saved decision still selects
B, so B issues its interface call first. No separate delivery table is needed.

## Evidence and limits

A local prototype used Pydantic AI 2.80.0, Harness 0.80.0, Monty 1.7.0 and
pgtask 0.6.0 with PostgreSQL, a scripted model and instrumented async tools.
It changed the executor and nested checkpoint keys in disposable workers.
Two process-kill tests passed. In one, B completed both calls while A was
blocked. In the other, the worker died after saving a two-result batch and
before resuming Monty. Both forced A ready first on replay and checked the
saved conversation, tool inputs and which calls ran again.

Before shipping, test repeated crashes, nested gathers, duplicate arguments,
divergent inputs and caught tool errors. A script that took an error branch
must see that error again. Cancellation and worker suspension need separate
handling. A crash between an external write and its checkpoint can still
repeat the write. Benchmark flat gathers as well as dependent calls, since
flat gathers pay the extra checkpoint cost with little opportunity to overlap work.

## Questions for maintainers

- Can the dispatch identities in #16455 extend to nested calls, and how should
  in-flight jobs retain their original checkpoint scheme across upgrades?
- Should Code Mode expose an opt-in delivery policy, or should the durable
  engine select it when it can guarantee replay of both decisions?
