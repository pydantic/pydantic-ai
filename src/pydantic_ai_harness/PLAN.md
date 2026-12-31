# Adaptive result delivery and durable parallel execution in Code Mode

Two decisions for maintainers, each suitable for a separate implementation PR:

1. **When should Code Mode resume a coroutine?** Let users opt into receiving ready results while slower calls are still running. This is useful even without a durable engine.
2. **What must survive a worker restart?** Under `PGTaskDurability`, preserve which result belongs to each call and which results Monty saw together. This matters even with full batches.

Keep the current defaults. The first change can ship for ordinary runs independently. Enable adaptive delivery under pgtask only once replay can reproduce those decisions.

## 1. Let independent coroutines make progress

Two coroutines in one `asyncio.gather` each fetch a device's status and then its interfaces. B needs only its own status to start its second call. Today the [Monty executor](pydantic_ai_harness/_monty_exec.py) waits for every pending call in the batch before returning any results. B spends nine seconds waiting for A.

```mermaid
gantt
    title Full batch vs adaptive delivery (seconds)
    dateFormat HH:mm:ss
    axisFormat %S
    tickInterval 2second
    section Full batch
    A status      :a1, 00:00:00, 10s
    A interfaces  :a2, 00:00:10, 1s
    B status      :b1, 00:00:00, 1s
    B waiting     :crit, waitb, 00:00:01, 9s
    B interfaces  :b2, 00:00:10, 10s
    section Adaptive
    A status      :a3, 00:00:00, 10s
    A interfaces  :a4, 00:00:10, 1s
    B status      :b3, 00:00:00, 1s
    B interfaces  :b4, 00:00:01, 10s
```

The example takes 20 seconds with full batches and 11 with independent progress, ignoring overhead. These are illustrative timings. Both policies preserve the argument order of the final `gather` result.

| Delivery policy | When Monty resumes | Cost for a flat gather of N calls |
| --- | --- | --- |
| Full batch (current) | All pending results are ready | One resumption |
| Individual | Each time a result is ready | N resumptions |
| Adaptive (proposed) | As soon as one is ready, with every other result already ready | Between one and N resumptions |

**Proposal.** In parallel Code Mode, wait for the first completion, collect the ready results without a timer, and deliver them in Monty call ID order within that batch. Leave outstanding calls running. Preserve sequential tool barriers and top-level event ordering. A single ready result already gets individual delivery, so start with one opt-in policy.

A flat gather has little to gain. Extra resumptions cost time, and earlier delivery can change shared state, exception timing and which side effects start. Benchmark flat and dependent gathers separately. Test failure and cancellation with siblings still running.

**Decision:** Is an opt-in Code Mode policy worthwhile given the change in observable scheduling?

## 2. Replay the same calls and deliveries after a crash

[Issue #14500](https://github.com/pydantic/pydantic-ai/issues/14500) covers concurrent step identity. [PR #16455](https://github.com/pydantic/pydantic-ai/pull/16455) proposes running nested Code Mode calls sequentially. This is a possible follow-up for parallel async tools in one `run_code` invocation under pgtask.

**Call identity.** The [pgtask adapter](pydantic_ai_harness/pgtask/_context.py) numbers repeated steps as they start. Two calls to the same tool can start in reverse order on recovery and read each other's results. Assign each call an identity at [dispatch](pydantic_ai_harness/code_mode/_toolset.py), before any await. Scope it to the enclosing invocation and nested position. Keep repeated calls with identical arguments distinct. Reject a saved result if the requested tool or arguments differ.

**Delivery order.** Suppose each coroutine appends its device to a shared list after receiving status. If B resumes first, the list starts with B. Replaying A first can change a later tool's input even when both status results are correct. Full batches also need a reproducible order within each batch.

| Point in execution | Ready at the host | What Monty receives |
| --- | --- | --- |
| Original delivery | B | B, after the host checkpoints the selection |
| Restart with A ready first | A | The host waits for B's saved result and delivers B first |
| Restart after saving a batch of A and B | A | The host waits for both and delivers the original ordered batch |

**Proposal.** Keep payloads in tool checkpoints. Before each resumption, use a Code Mode [durable operation](https://pydantic.dev/docs/ai/capabilities/custom/#durable-capability-operations) to checkpoint the ordered list of selected call IDs. This adds one step per batch. On replay, verify that the saved IDs are pending, await their recorded outcomes and pass that batch to [Monty](https://github.com/pydantic/monty/blob/v1.7.0/docs/snapshots.md). Resume live selection when the saved decisions run out.

**Decision:** Can the identity mechanism in #16455 cover nested calls? How should in-flight jobs retain their original checkpoint scheme during upgrades?

## What the prototype established

Two local tests killed and restarted real pgtask workers using PostgreSQL, a scripted model and instrumented async tools. The prototype changed the executor and nested checkpoint keys in disposable workers. It used Pydantic AI 2.80.0, Harness 0.80.0, Monty 1.7.0 and pgtask 0.6.0.

- **Independent progress.** B completed both calls while A was blocked. After restart A was ready first, but the recorded selections still delivered B's results first.
- **Batch replay.** The worker died after checkpointing a two-result batch and before resuming Monty. On restart only A was initially ready. The original batch reached Monty together.

Both tests checked which tools ran again, the pinned agent instructions and the reopened conversation. They demonstrate feasibility for those schedules. Before shipping, cover repeated crashes, nested gathers, duplicate arguments, replay mismatches and suspension. Record errors observed by the script so recovery takes the same branch. A crash between an external write and its checkpoint can still repeat the write.
