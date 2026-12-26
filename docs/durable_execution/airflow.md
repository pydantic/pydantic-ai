---
description: "Run a Pydantic AI agent as a durable Apache Airflow task that resumes from its last completed model request or tool call instead of replaying the run."
---

# Durable Execution with Apache Airflow

[Apache Airflow](https://airflow.apache.org) is a workflow orchestrator. Its Pydantic AI integration is provided by the [`apache-airflow-providers-common-ai`](https://airflow.apache.org/docs/apache-airflow-providers-common-ai/stable/index.html) package through `airflow.providers.common.ai`, rather than by `pydantic_ai.durable_exec`.

Unlike the wrapper-object integrations on this page, Airflow's durable unit is an **Airflow task**. You author a normal Pydantic AI agent and run it as a task; Airflow's retry machinery plus a step-level cache resume the agent from its last completed model request or tool call instead of replaying the whole run.

## Durable Execution

When an agent runs as a durable Airflow task, Airflow records each completed **model request** and **tool call** as a cache entry. On a retry, Airflow replays these entries to skip completed work: each entry stores a fingerprint of the request that produced it, and if that fingerprint no longer matches (the conversation diverged since the previous attempt), the step re-runs live instead of returning a stale result. On Airflow 3.3 and above (with `apache-airflow-providers-common-ai` 0.7.0 or newer) the cache is Airflow's own per-task-instance task state store, so it needs no storage configuration. It is cleared when the task succeeds, and any entries left by a run that ultimately fails are removed when the DAG run is deleted. On Airflow older than 3.3, or with `apache-airflow-providers-common-ai` older than 0.7.0, the cache instead lives in object storage (local, S3, GCS, or Azure) that you configure.

For example, imagine an agent calls a model, gets a useful response, starts a tool call, and then the worker crashes. Without durable execution, Airflow's normal retry restarts the task from the top and repeats the model request and any later side effects. With durable execution, the retry replays the run, reuses the cached result for the already-completed model request, and continues from the first operation that has not completed.

This is useful for long-running agents and for runs where a repeated model request or external tool call would cost money, take time, or duplicate a side effect.

## Durable Agent

You make an agent durable by running it through Airflow's `AgentOperator` (or the `@task.agent` decorator). On Airflow 3.3 and above with `apache-airflow-providers-common-ai` 1.3.0 or newer, durable execution is on by default for any of these tasks that can retry, except in the [cases where it cannot apply](https://airflow.apache.org/docs/apache-airflow-providers-common-ai/stable/durable_execution.html#durable-not-journaled). `durable=True` turns it on for every Airflow version, even with no retries, and `durable=False` turns it off. Install the provider alongside Airflow:

```bash
uv add "apache-airflow-providers-common-ai"
```

The agent's model and credentials come from an Airflow connection (the examples use `pydanticai_default`). See [Pydantic AI connection](https://airflow.apache.org/docs/apache-airflow-providers-common-ai/stable/connections/pydantic_ai.html) for how to configure one.

On Airflow 3.3 and above (with `apache-airflow-providers-common-ai` 0.7.0 or newer) durable execution needs no storage configuration. The step cache is kept in Airflow's task state store, scoped to the task instance. By default these entries are stored in the Airflow metadata database. Values above `[state_store] max_value_storage_bytes` (64 KB by default) are not rejected for worker writes. They log a warning and are stored anyway, so a large tool result can land in the metadata database. To offload large payloads to external storage, set `[workers] state_store_backend`.

Otherwise, on Airflow older than 3.3 or with `apache-airflow-providers-common-ai` older than 0.7.0, you need to give durable execution a place to store its step cache. Point `[common.ai] durable_cache_path` at an object-storage location:

```ini title="airflow.cfg"
[common.ai]
durable_cache_path = s3://my-bucket/airflow-agent-cache
```

Here is the smallest durable Pydantic AI agent as an Airflow task:

```python {title="durable_agent_dag.py" test="skip - needs Airflow, which the docs tests do not install" lint="skip"}
from datetime import timedelta

from airflow.providers.common.ai.operators.agent import AgentOperator
from airflow.sdk import dag


@dag(default_args={"retries": 3, "retry_delay": timedelta(seconds=30)})
def durable_agent_dag():
    AgentOperator(
        task_id="researcher",
        prompt="Summarize quantum error correction.",
        llm_conn_id="pydanticai_default",
        durable=True,
    )


durable_agent_dag()
```

`AgentOperator` does not replace the underlying Pydantic AI agent. It builds the agent from your connection and toolsets, then wraps the model and toolsets so that, while the task runs, it records recoverable operations:

* model requests;
* Pydantic AI tool calls.

The same applies to the `@task.agent` decorator, where the decorated function returns the prompt:

```python {title="durable_agent_decorator.py" test="skip - needs Airflow, which the docs tests do not install" lint="skip"}
from datetime import timedelta

from airflow.providers.common.ai.toolsets.sql import SQLToolset
from airflow.sdk import dag, task


@dag(default_args={"retries": 3, "retry_delay": timedelta(seconds=30)})
def durable_agent_decorator():
    @task.agent(
        llm_conn_id="pydanticai_default",
        system_prompt="You are a data analyst. Use tools to answer questions.",
        durable=True,
        toolsets=[SQLToolset(db_conn_id="postgres_default", allowed_tables=["orders"])],
    )
    def analyze(question: str) -> str:
        return f"Answer this question about our orders data: {question}"

    analyze("What was our total revenue last month?")


durable_agent_decorator()
```

The agent's retries are Airflow task retries: configure them with the task's `retries` and `retry_delay`. On each retry the cached steps are replayed and the run continues from the first operation that has not completed. For the full reference, see the Airflow [durable execution docs](https://airflow.apache.org/docs/apache-airflow-providers-common-ai/stable/durable_execution.html).

To make a Pydantic AI agent you build yourself in a plain `@task` durable, attach Airflow's [`AirflowDurability`](https://airflow.apache.org/docs/apache-airflow-providers-common-ai/stable/durable_execution.html) capability to it. It's the capability `AgentOperator` and `@task.agent` attach for you.

## Tools and side effects

Durable execution caches the result of each Pydantic AI tool call, including tools backed by Airflow toolsets (`SQLToolset`, `HookToolset`, `MCPToolset`, and others). On replay the cached result is returned without re-invoking the tool, so a tool that writes to an external system runs at most once per completed step across all retries of a run.

## Human-in-the-loop

Airflow's `AgentOperator` has a human-in-the-loop review mode (`enable_hitl_review=True`) that pauses an agent run for human approval, rejection, or change requests through Airflow's HITL UI. With `apache-airflow-providers-common-ai` 1.2.0 or newer, it works with durable execution, as do tools that need approval. See Airflow's [tool approval and HITL review](https://airflow.apache.org/docs/apache-airflow-providers-common-ai/stable/durable_execution.html#durable-approvals) docs for how a retry handles answers already given.

## Streaming

With `apache-airflow-providers-common-ai` 1.0.0 or newer, streamed model requests are recorded and replayed like other model requests.

## Requirements and Constraints

When running a Pydantic AI agent as a durable Airflow task:

* The durable unit is the Airflow task; recovery happens through Airflow task retries, so set `retries` (and a `retry_delay`) on the task.
* Define the agent with a concrete model, for example via a connection that resolves to `Agent('{{ openai:small }}', ...)`. The model must be set when `durable=True`.
* On Airflow 3.3 and above with `apache-airflow-providers-common-ai` 0.7.0 or newer, no cache storage configuration is needed, since the step cache uses the task state store. Otherwise (older Airflow, or an older provider), set `[common.ai] durable_cache_path` to an object-storage location the workers can read and write.
* On a retry, a cached model request or tool call is replayed when its stored fingerprint matches the current request, and re-runs live when it diverges. Requests that can't be serialized to a fingerprint fall back to unverified positional replay, so keep runs deterministic across retries.
* [Batched model requests](../batch.md#durable-execution) aren't cached, so a retry submits a request that was waiting on its batch again, in a new batch that's billed too.
* The step cache is scoped to a single task instance and is deleted when the task succeeds. On Airflow 3.3 and above it lives in the task state store, and entries left by a run that ultimately fails are removed when the DAG run is deleted.
