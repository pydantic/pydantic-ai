---
title: Input, Output & Tool Guardrails
description: "Add input, output, and tool call guardrails to a Pydantic AI agent: block, redact, retry, or require approval, with built-in secret and PII detectors."
---

# Input, Output & Tool Guardrails

Guardrails run a callable you supply on the user prompt before the model sees it, on each tool call and its result, and on the final output before the caller sees it. Use them to redact secrets or PII, cheaply refuse off-topic prompts, vet or approve tool calls, or require citations. The callable allows, blocks, redacts, retries, or (for tool calls) defers for approval.

```mermaid
flowchart TB
    accTitle: Guardrails: check the prompt, the tool calls and the output
    accDescr: The user prompt passes InputGuardrail(guard=...) in wrap_model_request before the model. A tool call from the model passes ToolGuardrail(guard=...) in before_tool_execute before your tool, and the result passes ToolGuardrail(result_guard=...) in after_tool_execute before the model. The final output passes OutputGuardrail(guard=...) in after_output_process before the caller.
    prompt["user prompt"]
    input["InputGuardrail(guard=...)<br/>wrap_model_request"]:::capability
    model(["model"])
    toolguard["ToolGuardrail(guard=...)<br/>before_tool_execute"]:::capability
    tool["your tool"]
    resultguard["ToolGuardrail(result_guard=...)<br/>after_tool_execute"]:::capability
    output["OutputGuardrail(guard=...)<br/>after_output_process"]:::capability
    caller["caller"]
    prompt --> input
    input --> model
    model -->|"tool call"| toolguard
    toolguard --> tool
    tool -->|"result"| resultguard
    resultguard --> model
    model -->|"final output"| output
    output --> caller
    classDef capability stroke:#E520E9,stroke-width:2px
```

## How it works

`InputGuardrail`, `OutputGuardrail`, and `ToolGuardrail` each wrap a `guard` callable that inspects a value and returns one of five outcomes. A fourth, `StreamGuardrail`, screens each streamed part (see [Streaming](#streaming)). At the run's two edges:

| Outcome | `InputGuardrail` | `OutputGuardrail` |
|---|---|---|
| **allow** | send the prompt to the model | return the output to the caller |
| **block** | skip the model call; a refusal message becomes the response | raise `OutputBlocked` |
| **replace** | rewrite the prompt sent to the model (redaction) | substitute a sanitized output |
| **retry** | not valid for input | send the output back to the model to try again |
| **approve** | not valid for input | not valid for output |

`ToolGuardrail` uses the same outcomes on both sides of a tool call; see [Tool calls](#tool-calls). A guard that raises an exception instead propagates it as a hard failure. Input `block` refuses gracefully because it spends no tokens. Output `block` raises because the model already produced something you do not want exposed, so the caller must decide what to do next.

## Usage

`pydantic_ai_harness` exports everything in `pydantic_ai_harness.guardrails` except `detectors`: the four capabilities, `GuardrailResult`, the guard aliases, the types they take, and the exceptions. Import `detectors` from `pydantic_ai_harness.guardrails`:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import GuardrailResult, InputGuardrail, OutputGuardrail


def no_secrets(prompt: str) -> bool:
    return 'api_key' not in prompt.lower()


def no_pii(output: object) -> GuardrailResult:
    if 'SSN' in str(output):
        return GuardrailResult.block('The response contained personal data.')
    return GuardrailResult.allow()


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        InputGuardrail(guard=no_secrets),
        OutputGuardrail(guard=no_pii),
    ],
)
```

A guard returns `True` (allow), `False` (block), or a `GuardrailResult`, and may be async, for example to call a moderation API. A sync guard runs in a worker thread, as a sync tool does, so slow work in it does not block the event loop. Any other return value raises `UserError`, since a classifier label such as `'unsafe'` read for truthiness would let the value through. Wrap NumPy or tensor score comparisons in `bool(...)`.

`OutputGuardrail` receives the output unchanged, not stringified. A typed output arrives as the Pydantic model instance, so read a field or call `output.model_dump_json()`; `str(MyModel(...))` gives a repr that hides field contents from regex checks.

`InputGuardrail` checks the run's user prompt on the first model request. A run without one, such as `agent.run(None)`, checks the latest user prompt in its history. It skips peer messages (recognized by their metadata) and the background results `SubAgents` and `BackgroundTools` deliver as capability parts, so do not treat those as checked user input. Tool and sub-agent output reaches the model as data noting who wrote it, so it is not screened as a prompt either. To screen a `BackgroundTools` result, screen it in the tool itself.

Beyond the prompt, `InputGuardrail` screens every part at the user's authority that enters a model request, each once, when it first enters: a message queued for the run (`ctx.enqueue` with user content, or `AgentRun.enqueue`), and a system prompt a client sent that `sanitize_messages(max_authority='user')` lowered to the user's authority, which comes with the history it is in. A lowered system prompt is screened once: the guard records it in the reserved `__pydantic_ai__` metadata of the request that holds it, so a run that continues the history you kept doesn't screen it again. The record is kept under the guard's `id`, or, without one, under the module-level functions it runs: a guard without an `id` whose function is built in a function, such as a lambda or a configured detector, keeps none and screens such prompts on every run. `sanitize_messages` drops that record from a history a client sends, so a client can't mark its own system prompts as screened.

A message a capability's `before_model_request` hook queues joins that request and is screened before the model reads it; one queued by a hook that runs after the guard's waits for the next request, which screens it. A message queued from outside the run while the request is being prepared, such as with `AgentRun.enqueue` while the guard awaits a verdict, waits for the next model request, which screens it; without an `InputGuardrail`, it would join the request being prepared.

A `block` ends the request as it does for the prompt, but the blocked part's text is also replaced by `[Withheld by input guardrail.]`, in the request and in the history (a blocked multimodal message loses its attachments too), so the history you read with `all_messages()` or save to a conversation store holds the placeholder; the run's own blocked prompt, by contrast, stays as it is in the history. A `replace` is written over the part, in the request and in the history. Operator and system text, tool results and other data below the user's authority are not screened. A user's speech with audio and no transcript can't be screened, so a request that carries it raises a `UserError` instead of reaching the model unchecked: send the transcript with it, or leave `InputGuardrail` off that agent. Speech the guard screens reaches the model as its transcript only, in the request and in the history: the guard reads text, so the recording and word timings, which a model that takes audio would be sent instead, are dropped.

Model-backed compaction, such as `SummarizingCompaction`, runs before `InputGuardrail`, so it can read a lowered client system prompt or a queued message that the guard has not screened yet; if the turn is replaced by the summary, the guard never sees it. It does not screen the earlier user turns of the history passed in, so an application that accepts a client-held history should keep the turns it has already screened on the server, or screen the imported turns itself. Parts with the same text entering one request are screened once, and each distinct text costs one guard call, outside the agent's request limits: an application that accepts a client-held history should bound how many messages and how much text it accepts, which also bounds the model tokens it pays for. The instructions of a capability lowered to the user's authority with `with_authority('user')`, such as an `MCP` server's, are not screened yet ([#18828](https://github.com/pydantic/pydantic-ai/issues/18828)): they reach the model as instructions rather than as a part.

History passed in `message_history` is trusted as the caller's own, metadata included. Load untrusted client history with a [UI adapter](../ui/overview.md), which never puts client metadata on message content, or [`sanitize_messages`][pydantic_ai.messages.sanitize_messages], which resets `TextContent.metadata` on user prompts.

## Several guards at once

`InputGuardrail.guard` and `OutputGuardrail.guard` take one callable or a sequence run in order; `ToolGuardrail`'s `guard` and `result_guard` take one callable each. In a chain:

| Verdict | Effect on the chain |
|---|---|
| `allow` | move on to the next guard |
| `replace` | the rest of the chain inspects the substituted value |
| `block` / `retry` | the chain ends there, since neither leaves a value to judge |

Since `replace` threads forward, put a redactor first and every later guard sees the cleaned text.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import InputGuardrail
from pydantic_ai_harness.guardrails.detectors import blocked_keywords, redact_secrets

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[InputGuardrail(guard=[redact_secrets, blocked_keywords(['internal-only'])])],
)
```

Unlike two separate `InputGuardrail` capabilities, a chain has one place in the capability list and one set of spans, and threads a redaction into the next check.

A redaction reaches the message history only if the chain finishes: a later `block` ends it before the cleaned prompt is written back, so the original stays in the history. Put the redactor last when that matters, at the cost of earlier checks seeing the original text.

An empty sequence, a set (no order), or an iterator (spent after one run) raises `UserError` when the guardrail first runs, not at construction: on the first model request for `InputGuardrail`, on the final output for `OutputGuardrail`.

## Ready-made detectors

`pydantic_ai_harness.guardrails.detectors` holds plain functions returning a `GuardrailResult`, so they go into a chain beside your own guards:

```python
from pydantic_ai_harness.guardrails import detectors

detectors.redact_secrets  # rewrites vendor API keys, tokens, and whole private-key blocks out of text
detectors.redact_personal_data  # rewrites emails, card numbers, IBANs, US SSNs
detectors.blocked_keywords(['internal-only'])  # refuses text containing any of them
```

The redactors rewrite rather than refuse: an agent that quoted a key back has still done the work, and blocking would lose it while leaving the key in the history. Text NFKC normalization lengthens by more than `max_added_chars` is blocked instead (see below). They are `secret_data()` and `personal_data()` with defaults; call the factories to narrow or extend them:

```python
from pydantic_ai_harness.guardrails.detectors import secret_data

secret_data(only=['aws_access_key', 'private_key'])
secret_data(extra={'internal_ticket': r'INT-\d{4}'})
secret_data(placeholder='***')  # the default is `[redacted:{name}]`, which says what it removed
```

Detectors read text. Replacing a model-instance output with a scrubbed string would change its type, so `for_text` makes you choose:

```python
from pydantic_ai_harness import OutputGuardrail
from pydantic_ai_harness.guardrails.detectors import for_text, redact_secrets

OutputGuardrail(guard=for_text(redact_secrets))  # raises on a non-string output
OutputGuardrail(guard=for_text(redact_secrets, on_other='allow'))  # skips it deliberately
```

A tool result guard receives `ToolResultInfo`, not a bare value. `for_tool_result_text` adapts a detector to a string result or to the text channels of a [`ToolReturn`][pydantic_ai.messages.ToolReturn]:

```python
from pydantic_ai_harness import ToolGuardrail
from pydantic_ai_harness.guardrails.detectors import for_tool_result_text, redact_secrets

ToolGuardrail(result_guard=for_tool_result_text(redact_secrets))
```

It checks a string `return_value` and all text in `content`, which core sends as a separate user-prompt part. Adjacent text parts are also scanned joined, so a secret split across two parts is caught; an image or document separates parts, a `CachePoint` does not. A redaction spanning multiple parts merges them into one part keeping the first part's metadata. `ToolReturn` metadata, kind, and non-text parts are kept.

A non-text result raises by default. `on_other='allow'` skips the whole result, including the `content` of a `ToolReturn` whose `return_value` is not a string; if that `content` may be sensitive, keep the default and apply the detector to a field instead.

On the input side, a prompt made of content items reaches the guard as text: its `str` and `TextContent` items as their text, a `StructuredContent` item as its text plus its value as JSON, and any other item, such as an image, as its repr, joined with spaces (a prompt with no text items at all arrives as the list's repr), and `InputGuardrail` refuses a `replace` for it rather than drop the attachments (see [Redaction](#redaction-replace)). Guard the output when prompts can carry attachments.

**Where a shape is not enough.** `email` matches anything shaped like an address:

```python
from pydantic_ai_harness.guardrails.detectors import redact_personal_data

redact_personal_data('git clone git@github.com:pydantic/pydantic-ai.git')
# replaces `git@github.com`, leaving a command that no longer runs
```

An input guard rewrites the prompt in place, so the model receives the broken command. On an agent that handles code or paths, use `personal_data(only=['us_ssn', 'credit_card', 'iban'])`, or put the detector on the output. Other pattern limits:

- `credit_card` matches 13 to 19 digits in any grouping, starting with 2 to 6 and passing Luhn. Some digit runs pass by chance, so a list of numbers can lose a value.
- `iban` matches a country code and two check digits, allows spaces only where the printed form puts them, and verifies the ISO 7064 mod-97 check digits.
- A card number or IBAN is also found when digit groups or words beside it widen the match, as a date after a card number does: a search starts at every group and redacts the longest piece that passes its check. Such a piece of a card number needs at least four digits in every group but the last and does not start with 20 or 21, though lists of 4-digit or 5-digit numbers, and a long number beside a short one, can still lose values because they look like card grouping.
- An AWS *secret* access key is not in the defaults: forty prefix-less base64 characters would match ordinary base64. Pass a pattern anchored on the name beside it (`aws_secret_access_key = ...`) through `extra=` if keys reach your agent that way.
- Every pattern matches the input before any redaction, and overlapping matches become one placeholder named for the match that starts first, with list order breaking a tie. A spaced IBAN starts with its country code, so it is labelled `iban`, not `credit_card`. `only=` selects patterns without reordering them. Overlapping `extra=` patterns merge too: `extra={'a': 'ab', 'b': 'bc'}` turns `abc` into one `[redacted:a]`. Redaction runs in several passes, and a value redacted first can shorten a longer match around it, so part of that match can stay in the text.
- `private_key` matches real newlines or the escaped `\n` of a JSON or `.env` file, and covers a block pasted without its `END` marker.

**What these do not do.** A regex finds credentials by shape. It does not find prompt injection, which is ordinary language, or understand context, so a redactor will sometimes take a string that only looks like a key. Use detectors as one layer among other controls.

Detectors match text as a reader sees it: NFKC-normalized, with default-ignorable characters such as a zero-width space or a soft hyphen removed, so full-width letters or an invisible character inside a match do not hide it. A combining mark that would make more than 30 in a row, counted after decomposition, does not compose with its letter ([Unicode's Stream-Safe Text Format](https://www.unicode.org/reports/tr15/#Stream_Safe_Text_Format)), which keeps folding linear. A redaction replaces the original span, hidden characters included. An encoded value, such as base64 or hex, still gets past any regex.

Each detector blocks, without scanning, text that NFKC normalization lengthens by more than its `max_added_chars`, 1,000,000 by default: one character can fold to 18, so the bound keeps a match over the fold from taking seconds. The added length is measured in slices, so it can come out a little high. Text that does not grow, or grows less, is scanned whatever its length. Pass a larger `max_added_chars` to the factory if you expect more.

## `GuardrailResult`

Construct a `GuardrailResult` with its classmethods, not the raw fields:

```python
from pydantic_ai_harness import GuardrailResult

GuardrailResult.allow()  # let the value through
GuardrailResult.block('reason')  # refuse; omit the reason to use a default message
GuardrailResult.replace('cleaned')  # substitute a sanitized value and continue
GuardrailResult.retry('instruction')  # ask the model to redo the output or the tool call
GuardrailResult.approve()  # ToolGuardrail arguments only: defer the call for human approval
```

The block or retry message is built when the guard decides, so it can carry the guard's reasoning.

## Redaction (`replace`)

`GuardrailResult.replace(value)` sanitizes instead of refusing: `InputGuardrail` rewrites the prompt sent to the model, `OutputGuardrail` the output returned to the caller. The replacement is not validated against `output_type`, so for a structured output return the same type, such as `output.model_copy(update=...)`.

```python
import re

from pydantic_ai import Agent
from pydantic_ai_harness import GuardrailResult, InputGuardrail, OutputGuardrail
from pydantic_ai_harness.guardrails.detectors import for_text

EMAIL_RE = re.compile(r'[\w.+-]+@[\w-]+(?:\.[\w-]+)+')


def scrub_emails(text: str) -> GuardrailResult:
    cleaned = EMAIL_RE.sub('[email]', text)
    return GuardrailResult.replace(cleaned) if cleaned != text else GuardrailResult.allow()


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        InputGuardrail(guard=scrub_emails),  # before the model sees it
        OutputGuardrail(guard=for_text(scrub_emails)),  # before the caller sees it
    ],
)
```

Input `replace` raises `UserError` in three cases. Under `parallel=True`, the model call has already started with the original prompt. On a multimodal prompt (`agent.run_sync(['describe this', BinaryContent(...)])`), which the guard sees rendered as text, one string written back would drop the attached images, documents and audio; this includes a text copy sent to the model whose history original is multimodal. On a run resuming from a request with several prompt parts, the guard screens them together, as `ctx.prompt` reports them, and one replacement cannot be written back over them. Return `allow` or `block` for those prompts, or guard the output.

## Retry (`retry`)

From an `OutputGuardrail`, `GuardrailResult.retry(instruction)` sends a bad output back to the model with the instruction as the retry prompt. It uses Pydantic AI's normal retry mechanism and counts against the run's output-retry budget.

```python
from pydantic_ai_harness import GuardrailResult, OutputGuardrail


def has_citations(output: object) -> bool:
    return 'Source:' in str(output)


def must_cite_sources(output: object) -> GuardrailResult:
    if not has_citations(output):
        return GuardrailResult.retry('Include at least one source citation.')
    return GuardrailResult.allow()


OutputGuardrail(guard=must_cite_sources)
```

## Accessing run context

A guard may take a [`RunContext`][pydantic_ai.tools.RunContext] first for run state, such as `deps` for tenant- or role-aware policy or message history. It is detected from the signature:

- A required second positional parameter, or `*args` alongside another parameter, means `RunContext` comes first.
- If the second parameter has a default, the first one's annotation decides: `RunContext` (also in a union or `Annotated`) means the run context, any other type the guarded value. No annotation, `Any`, `object`, or an unresolvable type raises `UserError`, unless the unresolved annotation names `RunContext`: annotate the first parameter.
- Keyword-only parameters are left to the guard. A guard that needs only the prompt declares no `RunContext`.

```python
from dataclasses import dataclass

from pydantic_ai import RunContext
from pydantic_ai_harness import InputGuardrail


@dataclass
class MyDeps:
    tier: str


def tenant_policy(ctx: RunContext[MyDeps], prompt: str) -> bool:
    return ctx.deps.tier == 'pro' or 'advanced-feature' not in prompt


InputGuardrail(guard=tenant_policy)
```

## Parallel input guards

Run sequentially, a slow guard (an LLM classifier, a network call) adds its latency to every turn. `parallel=True` runs it concurrently with the model call, so it adds no latency when it allows, and cancels the model call as soon as it blocks.

```python
from pydantic_ai_harness import InputGuardrail


async def slow_async_classifier(prompt: str) -> bool:
    return 'internal-only' not in prompt  # stands in for an LLM or moderation API call


InputGuardrail(guard=slow_async_classifier, parallel=True)
```

Parallel mode trades tokens for latency: if the guard blocks after the model has responded, those tokens are spent, while sequential mode never calls the model. Keep fast local checks (regex, keyword lookup) sequential. `replace` is not available under `parallel=True`.

Tools wait for the verdict: the guard holds the model request until it decides, and tool dispatch starts after it. A request that raises first, such as a `ModelRetry` from an `after_model_request` hook or a model error before streaming, also waits, and a block takes its place. In a streamed run, a block that cuts the response short is reported with a [`ModelResponseRejectedEvent`](../agent.md#rejected-responses) before the block message streams, and a block that lands after the whole response has streamed (as after that `ModelRetry`) is raised as `SkipModelRequest` (see [Streaming](#streaming)). [`CodeMode`](code-mode.md#eager-execution) with `eager=True` or `speculate` starts nested tool calls while the model streams; each waits for the verdict, so a blocked prompt runs none of them and an allowed one releases them at once. [`DetectLoops`](detect-loops.md#loops-within-a-response) also waits for the verdict before acting on a loop it finds mid-stream, so a blocked prompt isn't retried.

## Hard-fail path

`block` is graceful. To make the caller handle an exception, raise from the guard:

```python
from pydantic_ai_harness import InputBlocked
from pydantic_ai_harness.guardrails.detectors import redact_secrets


def contains_credentials(prompt: str) -> bool:
    return redact_secrets(prompt).action != 'allow'


def strict_guard(prompt: str) -> bool:
    if contains_credentials(prompt):
        raise InputBlocked('credentials detected')
    return True
```

Guard exceptions propagate as-is: raise `InputBlocked`, `OutputBlocked`, `ToolBlocked` (with `tool_name` and an optional `reason`), or your own types. Under Temporal your own types fail the guard's activity instead; see [Durable execution](#durable-execution).

## Tool calls

`InputGuardrail` screens only the user prompt, on a run's first model request, so tool arguments and results pass unchecked without a `ToolGuardrail`. A `ToolGuardrail`'s `guard` sees the validated arguments before the tool runs; `result_guard` sees the return value before the model does.

`result_guard` also screens the message of a `ModelRetry` or `ToolFailed` raised while the tool runs, including inside `CodeMode`, since that text reaches the model; a screened failure stays a failure. A `ToolGuardrail` `retry` verdict is the guard's own instruction and is not screened.

```python
import re
from pathlib import Path

import httpx2
from pydantic_ai import Agent
from pydantic_ai_harness import GuardrailResult, ToolCallInfo, ToolGuardrail
from pydantic_ai_harness.guardrails.detectors import for_tool_result_text

WORKSPACE = Path('/workspace')
SECRET_RE = re.compile(r'\bsk-[A-Za-z0-9_-]{20,}')


def stay_in_the_workspace(call: ToolCallInfo) -> GuardrailResult:
    if call.name == 'write_file':
        # Resolve first: a prefix test on the raw string accepts `/workspace/../etc/passwd`.
        target = Path(str(call.args['path'])).resolve()
        if not target.is_relative_to(WORKSPACE):
            return GuardrailResult.block(f'{target} is outside the workspace.')
    return GuardrailResult.allow()


def scrub_secrets(text: str) -> GuardrailResult:
    cleaned = SECRET_RE.sub('[redacted]', text)
    return GuardrailResult.replace(cleaned) if cleaned != text else GuardrailResult.allow()


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        ToolGuardrail(
            guard=stay_in_the_workspace,
            # Scrubs plain strings and `ToolReturn[str]` (such as `shell`), keeping `metadata`.
            result_guard=for_tool_result_text(scrub_secrets, on_other='allow'),
        )
    ],
)


@agent.tool_plain
def write_file(path: str, content: str) -> str:
    Path(path).write_text(content, encoding='utf-8')
    return f'wrote {path}'


@agent.tool_plain
def fetch_page(url: str) -> str:
    return httpx2.get(url).text
```

`for_tool_result_text` scrubs plain strings and the text channels of a [`ToolReturn`][pydantic_ai.messages.ToolReturn] (such as [`Shell`](shell.md)'s `shell` tool), keeping `metadata` like `exit_code`. A custom `result_guard` that inspects `ToolResultInfo` directly should handle `ToolReturn` alongside `str` and rebuild it with `dataclasses.replace(result, return_value=...)` rather than returning a bare string.

The outcomes map onto Pydantic AI control flow:

| Outcome | `guard` (arguments) | `result_guard` (result) |
|---|---|---|
| **allow** | run the tool | return the result unchanged (the guard gets the tool's own object: use `replace`, don't mutate it) |
| **block** | skip execution; the refusal message becomes the tool result, recorded with `outcome='denied'` (`SkipToolExecution(ToolDenied(...))`); in [`CodeMode`](code-mode.md) or [`IPythonCodeMode`](ipython-code-mode.md) code the call raises an error carrying it, as a `Permissions` denial does | the refusal message replaces the result |
| **replace** | run the tool with substituted arguments (a mapping); the message history keeps the model's original arguments. Keys are not checked against the tool's signature: an unknown one raises a bare `TypeError` naming neither the tool nor the guard | substitute a sanitized result |
| **retry** | ask the model to redo the call (`ModelRetry`) | same, but the tool has already run, so its side effects happened and the retry runs it again |
| **approve** | defer the call for human approval (`ApprovalRequired`) | not valid (the tool has already run) |

`block` is graceful at both stages: the agent sees the refusal as the tool result and can explain or try another approach. To fail the run, raise `ToolBlocked`. This holds for tools called from [`CodeMode`](code-mode.md) or [`IPythonCodeMode`](ipython-code-mode.md) code too: the code gets only a short error, even if it catches it, and the run ends with the `ToolBlocked` once the code stops.

Both guards get `args` as a read-only `MappingProxyType` over a deep copy made per guard call, so large arguments are copied every time. For several tool checks, stack `ToolGuardrail` capabilities: they share the innermost tier in list order, so argument guards run first to last and result guards last to first.

### Human in the loop

`approve` uses Pydantic AI's approval round trip: a call raising [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] is held back, the run ends with a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output, and you resume it with the human's answers. Guard approvals and tools marked `requires_approval=True` arrive in the same place.

```python
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, ToolDenied
from pydantic_ai.messages import ToolCallPart
from pydantic_ai_harness import GuardrailResult, ToolCallInfo, ToolGuardrail


def operator_says_yes(call: ToolCallPart) -> bool:
    return input(f'Run {call.tool_name}({call.args})? [y/N] ') == 'y'


def confirm_production(call: ToolCallInfo) -> GuardrailResult:
    if call.args.get('env') == 'prod':
        return GuardrailResult.approve()
    return GuardrailResult.allow()


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[ToolGuardrail(guard=confirm_production)],
    output_type=[str, DeferredToolRequests],
)


@agent.tool_plain
def deploy(env: str) -> str:
    return f'deployed to {env}'


deferred = await agent.run('deploy the new build')
if isinstance(deferred.output, DeferredToolRequests):
    results = DeferredToolResults(
        approvals={
            call.tool_call_id: True if operator_says_yes(call) else ToolDenied('not on a Friday')
            for call in deferred.output.approvals
        }
    )
    final = await agent.run(message_history=deferred.all_messages(), deferred_tool_results=results)
```

A denial reaches the model as the tool result. On the resumed run the guard runs again and `approve` is a no-op for a call the human cleared, but every other verdict applies, so a changed policy can still block an approved call. An `InputGuardrail` also runs again: with no new prompt, it screens the most recent prompt in the history.

Two shapes of approval:

| | Deferred (`GuardrailResult.approve()`) | In-process (an async guard) |
|---|---|---|
| The run | ends, then resumes from `message_history` | stays open; the tool call awaits |
| Fits | HTTP APIs, queues, durable execution, anything that cannot hold a process open | CLIs, TUIs, desktop apps, a websocket to an operator |
| Human answer | `DeferredToolResults` (`True`, `ToolDenied`, or `ToolApproved(override_args=...)`) | whatever the guard returns |

For the in-process shape, an async guard awaits the human directly:

```python
import asyncio
from collections.abc import Mapping
from typing import Any

from pydantic_ai_harness import GuardrailResult, ToolCallInfo, ToolGuardrail


async def operator_approves(name: str, args: Mapping[str, Any]) -> bool:
    answer = await asyncio.to_thread(input, f'Allow {name}({dict(args)})? [y/N] ')
    return answer == 'y'


async def ask_the_operator(call: ToolCallInfo) -> GuardrailResult:
    if await operator_approves(call.name, call.args):
        return GuardrailResult.allow()
    return GuardrailResult.block('The operator declined this action.')


ToolGuardrail(guard=ask_the_operator)
```

Without a guard, use `requires_approval=True` on a tool, or `ApprovalRequiredToolset` for a synchronous predicate over a toolset. Use `ToolGuardrail` when the decision is async, needs `deps`, or sits alongside other verdicts.

Two fields narrow what a guard sees:

```python
from pathlib import Path

from pydantic_ai_harness import ToolCallInfo, ToolGuardrail


def stay_in_the_workspace(call: ToolCallInfo) -> bool:
    return Path(str(call.args.get('path', '/workspace'))).resolve().is_relative_to('/workspace')


ToolGuardrail(
    guard=stay_in_the_workspace,
    tools=['write_file', 'run_shell'],  # guard only these; None (default) guards every tool
    hidden=['delete_everything'],  # withhold these from the model entirely
)
```

A hidden tool is dropped from the definitions sent to the model, so it costs no tokens and a call to it is rejected as an unknown tool; a blocked tool stays visible and the model learns it was refused. `hidden` is a static name list; for policy that depends on `deps` or arguments, use `guard`.

After a successful run, `ToolGuardrail` warns about each `hidden` name no offered tool matched, and each unmatched `tools` name when `guard` or `result_guard` is set. It waits for the run's end because a dynamic toolset may offer a tool only on later steps. This catches typos like `tools=['send_monye']`, which leaves the intended tool unguarded, or a misspelled `hidden` name, which leaves the tool visible.

### What a tool guard does not see

Three kinds of call never reach the execution hooks, so neither guard sees them:

- **Output tools**, which produce structured output. Use `OutputGuardrail`.
- **External and deferred tools**, which the run hands back to your application in `DeferredToolRequests` before any execution hook runs, so check their arguments where your application executes them. `hidden` still covers them, since it works on tool definitions.
- **Provider-side builtin tools** such as web search, which run at the provider and return builtin call/return parts.

## Streaming

`OutputGuardrail` inspects only the final output. Under `run_stream()`, partial chunks reach the caller first, and `block` or `replace` cannot un-send them. Use `run()` or `run_sync()` when no output may be exposed unscreened, or `StreamGuardrail` below to screen each streamed part. `retry` is not supported under `run_stream()`, since Pydantic AI does not retry output during streaming; it raises [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior].

`InputGuardrail` behaves the same in streamed and non-streamed runs, except with `parallel=True`: chunks sent before the guard blocks reach the caller before the block message replaces them, with a [`ModelResponseRejectedEvent`](../agent.md#rejected-responses) between the two. A block after the whole response has streamed raises `SkipModelRequest` without that event, since nothing takes the response's place.

### Screening streamed parts

`StreamGuardrail` holds back each text, thinking and tool-call part of the run's event stream until the part is complete, then passes the whole `TextPart`, `ThinkingPart` or `ToolCallPart` to its `guard`. `allow` releases the part's events as they arrived, `block` raises `OutputBlocked` before any of them reach the caller, and `replace` releases one start and one end event carrying the replacement part, which must be of the same type. `retry` and `approve` raise `UserError`, as does `replace` for a tool call, whose original arguments the run would still execute: rewrite those with `ToolGuardrail`. Events that arrive while a part is held wait with it, so the caller sees them in their original order.

```python
from dataclasses import replace

from pydantic_ai import Agent
from pydantic_ai.messages import TextPart
from pydantic_ai_harness import GuardrailResult, StreamGuardrail, StreamGuardrailPart


def no_ssn(part: StreamGuardrailPart) -> GuardrailResult:
    if isinstance(part, TextPart) and 'SSN' in part.content:
        return GuardrailResult.replace(replace(part, content='[redacted]'))
    return GuardrailResult.allow()


agent = Agent('{{ openai:medium }}', capabilities=[StreamGuardrail(guard=no_ssn)])
```

A text or thinking part is complete at its end event, so its first chunk is delayed by the part's generation time plus the guard's latency. A tool call is complete only when the model response ends, since a provider can still stream its arguments after another part starts; it is then released as one start and one end event carrying the screened part. A delta arriving after its part was released is dropped, since the guard never saw it.

The guard screens the event stream: `run_stream_events()`, `event_stream_handler`, `node.stream()` under `iter()`, and the UI adapters built on them. It does not screen:

- **`run_stream()`**: `stream_text()`, `stream_output()`, and `stream_response()` read the accumulated response, which never carries a replacement and can expose the start of a part before the guard decides. A `block` still ends the run with `OutputBlocked`.
- **`ProcessEventStream` capabilities and `on_event` hooks**: both see each event before the guard.

A replacement changes only the event stream, not message history or run output: add `OutputGuardrail` and `ToolGuardrail` for those.

A [`ModelResponseRejectedEvent`](../agent.md#rejected-responses) passes with its response's text, thinking, and tool-call parts removed (the stream already carried what the guard released) and its `provider_details` and retry feedback `content` left empty, since those could quote screened parts.

Adding `StreamGuardrail` makes `run()` and `run_sync()` stream every model request, so the guard runs (and `block` raises) even when nothing reads the events. A model that cannot stream fails with `UserError`.

`StreamGuardrail` raises `UserError` under durable execution, where model requests stream to the durability handler before any capability wraps them, and in realtime sessions, whose single event stream lasts the whole session so holding a tool call would stall every later event.

## Durable execution

In a durable workflow or flow (Temporal, DBOS, Prefect), each guard chain is a durable operation, checkpointed as `<agent>__capability__<id>.guard` (and `.result_guard` for a `ToolGuardrail` result guard). Replay reuses the recorded verdict, so a classifier is paid for once and cannot decide differently on recovery.

- The guarded value and the verdict cross the engine's serializer, so keep them serializable.
- An `InputGuardrail(parallel=True)` guard runs in a [unit of its own](dbos.md#parallel-tool-execution) on DBOS, Absurd and pgtask, which number steps in the order they start, so recovery can't swap its steps with the model request's. On AWS Lambda and Hatchet, which can't, it runs before the model request, as in sequential mode.
- On a JSON transport such as Temporal, a structured output or tool result (including a `ToolReturn`) reaches the guard as plain JSON data, so serialize it with `pydantic_core.to_json(value)`, not a model method. A replacement of the original value's type is rebuilt as that type.
- Under Temporal the guard's `RunContext` carries only its serialized fields, without `messages` or `prompt`.
- `GuardrailError`, `InputBlocked`, `OutputBlocked`, `ToolBlocked`, `ApprovalRequired` and `ModelRetry` raised by a guard reach the run on every engine; only these exact types are carried, not subclasses. Under Temporal any other exception type, including a subclass, fails the activity, which is retried under its retry policy (unbounded by default).

Each guardrail on a durable-capable agent needs an explicit, distinct `id`, which addresses its operations: `InputGuardrail(guard=no_secrets, id='input-guard')`. Without one, Pydantic AI refuses to bind the agent and names the fix. Outside durable execution `id` is optional.

## Telemetry

`block`, `replace`, `approve` and an output `retry` are recorded as spans on the run's tracer, so a guardrail decision shows up in [Logfire](https://pydantic.dev/logfire) traces with `pydantic_ai.guardrail.*` attributes:

| Span | Recorded when |
| --- | --- |
| `guardrail blocked input`, `guardrail blocked output`, `guardrail blocked stream`, `guardrail blocked tool args`, `guardrail blocked tool result` | a guard returns `block` |
| `guardrail redacted input`, `guardrail redacted output`, `guardrail redacted stream`, `guardrail redacted tool args`, `guardrail redacted tool result` | a guard returns `replace` |
| `guardrail retried output` | an `OutputGuardrail` guard returns `retry` |
| `guardrail deferred tool args` | a `ToolGuardrail` argument guard returns `approve` |

| Attribute | On | Value |
| --- | --- | --- |
| `pydantic_ai.guardrail.direction` | every span | `input`, `output`, `stream`, `tool args` or `tool result` |
| `pydantic_ai.guardrail.action` | every span | the verdict: `block`, `replace`, `retry` or `approve` |
| `pydantic_ai.guardrail.guard` | every span except a redaction, which several guards can make together. A replayed durable verdict names the guard now at its recorded position, so a different one if the chain was reordered since, and none if the chain is now shorter | the deciding guard's qualified name, such as `no_secrets` (a `functools.partial` is named by the function it wraps, a callable object by its class name) |
| `pydantic_ai.guardrail.position` | `InputGuardrail`, `OutputGuardrail` and `StreamGuardrail` spans except a redaction; a tool guardrail stage takes a single guard | the deciding guard's index in its chain, starting at 0 |
| `gen_ai.tool.name` | tool spans, and stream spans for a tool call | the tool's name |
| `gen_ai.tool.call.id` | `guardrail deferred tool args` | the call id, to correlate with the `DeferredToolRequests` the application answers |
| `pydantic_ai.guardrail.message` | blocked and retried spans, content only | the refusal or retry message |
| `pydantic_ai.guardrail.replacement` | redacted spans, content only | the replacement value: text as is, anything else as JSON |
| `pydantic_ai.guardrail.arguments` | `guardrail deferred tool args`, content only | the call's arguments as JSON |

Content attributes are attached only when `RunContext.trace_include_content` is enabled, since they can quote the content the guard exists to keep out of traces. A guardrail span never records the value a redaction removed. Core spans can still record it when content capture is on: the call's `execute_tool` span records the tool arguments it was called with, before the guard replaces them, and the model request span records the response before `OutputGuardrail` rewrites it. A `retry` on tool arguments or a tool result records no guardrail span: core records the retry on the call's `execute_tool` span, with `pydantic_ai.tool.retry.*` attributes.

In an instrumented run, the call's `execute_tool` span also records the deferral, with `pydantic_ai.tool.deferral.name`; `guardrail deferred tool args` adds which guard asked for approval.

`OutputGuardrail` declares `position='outermost', wrapped_by=[Instrumentation]`, so an enclosing `Instrumentation` span captures its spans whatever the list order.

## Capability ordering

`InputGuardrail` declares `position='innermost'`, so capabilities that rewrite the user prompt (a prompt rewriter, a history processor) run first and the guard sees the rewritten text. A `UserPromptPart` another capability adds to the request only, such as a `SystemReminders` reminder or a `Planning` plan, is neither screened nor rewritten. When an outer capability sends the model a copy of the prompt part, a redaction also reaches the original in the message history, which later steps replay:

- Every copy with the same text gets the same replacement.
- For a copy with changed text, the guard runs again on the original's text, so a guard with side effects or per-call cost runs twice for that request. Only a redaction from that call is written to the history; `allow` leaves the original, and `block` blocks the run before anything is rewritten.
- For a request rebuilt with a new prompt part, only the part sent to the model is rewritten.

`ToolGuardrail` is also `position='innermost'`: last among argument hooks, so it sees arguments after every other capability modified them, and first among result hooks, so it sees the raw result before a capability such as [`ToolOutputLimits`](tool-output-limits.md) truncates or offloads it. Its `result_guard` also screens `ModelRetry` messages from capabilities ordered inside it (such as another `position='innermost'` capability listed after it), except those from their error hooks; retries from capabilities ordered outside it are not screened.

With `defer_loading=True` on its own, `ToolGuardrail` does nothing until the model loads it, and it warns about that. Keep it always on, or defer it inside the `CombinedCapability` of the tools it guards.

## Relationship to `pydantic-ai-shields`

[`pydantic-ai-shields`](https://github.com/vstorm-co/pydantic-ai-shields), a community package by [Vstorm](https://vstorm.co/), ships each detector as its own capability. Here they are functions, so several can run as one chain, share a redaction, and sit beside your own guard.

Two of its capabilities have no equivalent. `PromptInjection` matches phrases like "ignore previous instructions", which misses paraphrased or translated instructions and can flag text quoting an attack; for untrusted content, see [Prompt Injection Defender](prompt-injection-defender.md) for tool results and [Artifact Scanning](artifact-scanning.md) for persisted memory and skills. `NoRefusals` blocks the model from declining, a policy on what an agent may say rather than a check on data.

## API

```python {test="skip - type listing for reference, not runnable code"}
InputGuardrailFunc = (
    Callable[[str], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
    | Callable[[RunContext[AgentDepsT], str], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
)
OutputGuardrailFunc = (
    Callable[[object], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
    | Callable[[RunContext[AgentDepsT], object], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
)
StreamGuardrailPart = TextPart | ThinkingPart | ToolCallPart
StreamGuardrailFunc = (
    Callable[[StreamGuardrailPart], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
    | Callable[[RunContext[AgentDepsT], StreamGuardrailPart], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
)
ToolGuardrailFunc = (
    Callable[[ToolCallInfo], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
    | Callable[[RunContext[AgentDepsT], ToolCallInfo], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
)
ToolResultGuardrailFunc = (
    Callable[[ToolResultInfo], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
    | Callable[[RunContext[AgentDepsT], ToolResultInfo], bool | GuardrailResult | Awaitable[bool | GuardrailResult]]
)


@dataclass(frozen=True, kw_only=True)
class GuardrailResult:
    action: Literal['allow', 'block', 'replace', 'retry', 'approve']
    message: str | None = None
    replacement: object = ...  # unset by default, so `replace(None)` is valid
    # classmethods: allow(), block(message=None), replace(value), retry(message), approve()


@dataclass
class InputGuardrail(AbstractCapability[AgentDepsT]):
    guard: InputGuardrailFunc[AgentDepsT] | Sequence[InputGuardrailFunc[AgentDepsT]]
    parallel: bool = False


@dataclass
class OutputGuardrail(AbstractCapability[AgentDepsT]):
    guard: OutputGuardrailFunc[AgentDepsT] | Sequence[OutputGuardrailFunc[AgentDepsT]]


@dataclass
class StreamGuardrail(AbstractCapability[AgentDepsT]):
    guard: StreamGuardrailFunc[AgentDepsT] | Sequence[StreamGuardrailFunc[AgentDepsT]]


@dataclass
class ToolGuardrail(AbstractCapability[AgentDepsT]):
    guard: ToolGuardrailFunc[AgentDepsT] | None = None
    result_guard: ToolResultGuardrailFunc[AgentDepsT] | None = None
    tools: Sequence[str] | None = None
    hidden: Sequence[str] = field(default_factory=tuple)


@dataclass(frozen=True, kw_only=True)
class ToolCallInfo:
    name: str
    args: Mapping[str, Any]
    tool_call_id: str


@dataclass(frozen=True, kw_only=True)
class ToolResultInfo(ToolCallInfo):
    result: object
```

Each guard takes the inspected value (the prompt, the output, each completed streamed part for `StreamGuardrail`, or a `ToolCallInfo` or `ToolResultInfo`), optionally preceded by a `RunContext`. `InputGuardrailFunc`, `OutputGuardrailFunc`, `StreamGuardrailFunc`, `ToolGuardrailFunc`, and `ToolResultGuardrailFunc` are the signature aliases; `GuardrailError` is the base of `InputBlocked`, `OutputBlocked`, and `ToolBlocked`.

Source: [`pydantic_ai_harness/guardrails/`](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/guardrails/).
