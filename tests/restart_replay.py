"""Restart a conversation from every boundary in its history, and check the model is told the same thing.

The invariant this checks: everything a run tells the model comes from its message history plus state stored with
it, never from memory only the original process had. A fresh agent restarted from any prefix of the history has to
send the request the original run sent at that point.

The limit: restarts hand over `message_history` only. State stored beside the history, such as a `Conversation` in a
`ConversationStore`, can't be handed over yet, so a restart that depends on it isn't covered.

`assert_restart_reproduces_every_request` does the whole check. It runs a reference conversation, a list of `Turn`s,
on one agent built by `make_agent`, the way an application reuses its agent across runs. A `FunctionModel` answers
with `respond` and records every request it is sent: the messages, the function and output tools, the native
tools, the output mode and structured output schema, whether text output is allowed, the instructions and the model
settings. Then, at each cut point, it builds a fresh agent from `make_agent`, so no in-memory state is shared,
restarts it from the history up to the cut, loaded back from JSON as a fresh process would load it, and checks the
first request the restart sends equals the one the reference run sent there. The cut points, for each request of each
turn, are:

- before the request: the history the request was built from, a turn's input history or a response whose tool calls
  are still to run. A turn's first request restarts with that turn's prompt and `deferred_tool_results`, so a
  pending deferred call or approval is cut there, and so is a turn that rewinds to an earlier prefix (`fork_at`).
- the stored request: the history as stored once the request was sent, up to and including the request. After a
  compaction, or a capability that rewrites stored history, that is the compacted history.

Requests are compared as JSON, with the timestamps, run ids and conversation ids a run stamps afresh replaced by
placeholders. A failure names each cut that differs and shows a diff of the two requests.

The building blocks are public for a check that isn't equality with the reference run, such as a restart by an agent
that no longer has a tool: `record_reference` runs the reference conversation, `cuts_at_every_message` cuts a history
at every message boundary without one, and `restart_at` restarts from a `Cut` and returns the request it sent and the
history it stored.

To add a capability or feature to the restart matrix, add a `Scenario` to `SCENARIOS` in
`tests/test_restart_replay.py`: an agent factory that installs it, a `respond` function that drives the model through
everything it adds to the history (a load, a search, a compaction, an approval), and turns that end, resume and
rewind runs around it, and say how to tell the conversation went through the feature. A scenario that fails on main is
a real violation of the invariant: mark it `xfail(strict=True)` with a reason naming the violation, and link the issue
tracking the fix.
"""

from __future__ import annotations

import copy
import difflib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import JsonValue, TypeAdapter
from pydantic_core import to_jsonable_python

from pydantic_ai import Agent, ModelRequestNode, capture_run_messages
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelRequest, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionDef, FunctionModel
from pydantic_ai.native_tools import AbstractNativeTool
from pydantic_ai.output import OutputMode, OutputObjectDefinition
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolResults, ToolDefinition
from pydantic_graph import End

__all__ = (
    'AgentFactory',
    'Cut',
    'Reference',
    'Restart',
    'SentRequest',
    'Turn',
    'assert_restart_reproduces_every_request',
    'cuts_at_every_message',
    'record_reference',
    'restart_at',
)

AgentFactory = Callable[[FunctionModel], Agent[Any, Any]]
"""Builds the agent under test around the model the helper drives it with, which it may rewrap, as in a `FunctionModel`
subclass. Called for the reference conversation and again for every restart, so it builds everything fresh: tools,
toolsets, capabilities."""

MODEL_NAME = 'restart-replay'
"""The name of every model the helper builds, so the reference and the restarts stamp responses alike."""

_VOLATILE_KEYS = frozenset({'timestamp', 'run_id', 'conversation_id'})
"""Fields a run stamps afresh on each message and part, which the model isn't told: a run with no history starts a new
conversation. Only those message and part fields are replaced, never a tool's schema or the data in a part."""

_TOOL_DEFINITIONS = TypeAdapter(list[ToolDefinition])
_RUN_LOCAL_CAPABILITY_ID = re.compile(r'^<([a-z0-9_]+):[0-9a-f]{6}>$')
"""The random suffix core gives an unnamed capability's `capability_id`, which differs on every agent instance."""


def _comparable_tools(tools: list[ToolDefinition]) -> list[JsonValue]:
    dumped: list[dict[str, JsonValue]] = _TOOL_DEFINITIONS.dump_python(tools, mode='json')
    result: list[JsonValue] = []
    for tool in dumped:
        cap_id = tool.get('capability_id')
        if isinstance(cap_id, str) and (match := _RUN_LOCAL_CAPABILITY_ID.fullmatch(cap_id)) is not None:
            tool = {**tool, 'capability_id': f'<{match.group(1)}:*>'}
        result.append(tool)
    return result


@dataclass(frozen=True)
class Turn:
    """One run of the reference conversation."""

    prompt: str | None = None
    """The run's user prompt, `None` to resume without one."""
    deferred_tool_results: DeferredToolResults | None = None
    """The results or approvals of the calls the previous run deferred."""
    fork_at: int | None = None
    """Start from the first `fork_at` messages of the previous run's history instead of all of it: a rewind."""
    append: tuple[ModelMessage, ...] = ()
    """Messages added to the end of the history the turn starts from: history the application holds that no run of the
    agent made, such as an exchange the model couldn't have made."""


@dataclass
class SentRequest:
    """A request the model was sent: the messages, tools, output configuration, instructions and settings.

    The rest of `ModelRequestParameters` is derived from these on every request, and `ModelSettings` is compared as
    given: both are what the model is told, so a restart that changes either is a difference.
    """

    messages: list[ModelMessage]
    function_tools: list[ToolDefinition]
    output_tools: list[ToolDefinition]
    instructions: str | None
    native_tools: list[AbstractNativeTool] = field(default_factory=list[AbstractNativeTool])
    output_mode: OutputMode | None = None
    output_object: OutputObjectDefinition | None = None
    allow_text_output: bool = True
    model_settings: ModelSettings | None = None

    @classmethod
    def of(cls, messages: list[ModelMessage], info: AgentInfo) -> SentRequest:
        return cls(
            messages=copy.deepcopy(messages),
            function_tools=copy.deepcopy(info.function_tools),
            output_tools=copy.deepcopy(info.output_tools),
            instructions=info.instructions,
            native_tools=copy.deepcopy(info.model_request_parameters.native_tools),
            output_mode=info.model_request_parameters.output_mode,
            output_object=copy.deepcopy(info.model_request_parameters.output_object),
            allow_text_output=info.allow_text_output,
            model_settings=copy.deepcopy(info.model_settings),
        )

    @property
    def tool_names(self) -> set[str]:
        """The names of the function tools the model was offered."""
        return {tool.name for tool in self.function_tools}

    def comparable(self) -> JsonValue:
        """The request as JSON, with the fields every run stamps afresh replaced by placeholders."""
        return {
            'instructions': self.instructions,
            'function_tools': _comparable_tools(self.function_tools),
            'output_tools': _comparable_tools(self.output_tools),
            'native_tools': to_jsonable_python(self.native_tools),
            'output_mode': self.output_mode,
            'output_object': to_jsonable_python(self.output_object),
            'allow_text_output': self.allow_text_output,
            'model_settings': to_jsonable_python(self.model_settings),
            'messages': _without_volatile(ModelMessagesTypeAdapter.dump_python(self.messages, mode='json')),
        }


@dataclass
class Cut:
    """A point to restart from: a history and the input that resumes it."""

    name: str
    """Where in the reference conversation this is, for failure output."""
    history: list[ModelMessage]
    prompt: str | None = None
    deferred_tool_results: DeferredToolResults | None = None
    expected: SentRequest | None = None
    """The request the reference run sent from here, if there was one."""


@dataclass
class Reference:
    """A recorded reference conversation."""

    histories: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])
    """Each turn's `all_messages()`."""
    requests: list[SentRequest] = field(default_factory=list[SentRequest])
    """Every request the model was sent, in order."""
    cuts: list[Cut] = field(default_factory=list[Cut])
    """Every point to restart from, each with the request the reference run sent from it."""

    @property
    def history(self) -> list[ModelMessage]:
        """The last turn's history."""
        return self.histories[-1]


def _without_volatile(messages: list[JsonValue]) -> list[JsonValue]:
    """Replace the fields a run stamps afresh on each message and part, and leave the data in the parts alone."""

    def stamped(item: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return {key: f'<{key}>' if key in _VOLATILE_KEYS else value for key, value in item.items()}

    result: list[JsonValue] = []
    for message in messages:
        assert isinstance(message, dict)
        message = stamped(message)
        parts = message['parts']
        assert isinstance(parts, list)
        stamped_parts: list[JsonValue] = []
        for part in parts:
            assert isinstance(part, dict)
            stamped_parts.append(stamped(part))
        message['parts'] = stamped_parts
        result.append(message)
    return result


def _turns(turns: Sequence[Turn | str]) -> list[Turn]:
    return [Turn(prompt=turn) if isinstance(turn, str) else turn for turn in turns]


async def record_reference(make_agent: AgentFactory, respond: FunctionDef, turns: Sequence[Turn | str]) -> Reference:
    """Run the reference conversation on one agent and record every request and the cuts in front of each.

    A string turn is a prompt. Each turn continues from the previous turn's history, or from a prefix of it with
    `Turn.fork_at`, followed by `Turn.append`.
    """
    reference = Reference()

    async def recording(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        reference.requests.append(SentRequest.of(messages, info))
        response = respond(messages, info)
        return response if isinstance(response, ModelResponse) else await response

    agent = make_agent(FunctionModel(recording, model_name=MODEL_NAME))
    previous: list[ModelMessage] = []
    for turn_index, turn in enumerate(_turns(turns), start=1):
        start = [*(previous if turn.fork_at is None else previous[: turn.fork_at]), *copy.deepcopy(turn.append)]
        async with agent.iter(
            turn.prompt, message_history=start, deferred_tool_results=turn.deferred_tool_results
        ) as run:
            node = run.next_node
            request_index = 0
            while not isinstance(node, End):
                if not isinstance(node, ModelRequestNode):
                    node = await run.next(node)
                    continue
                before = copy.deepcopy(run.all_messages())
                sent_before = len(reference.requests)
                node = await run.next(node)
                sent = reference.requests[sent_before:]
                assert sent, f'turn {turn_index}: a request node did not ask the model'
                request_index += 1
                where = f'turn {turn_index} ({turn.prompt!r}), request {request_index}'
                first = request_index == 1
                reference.cuts.append(
                    Cut(
                        name=f'{where}: from the history before it'
                        + (' with the turn input' if first else ', its tool calls still to run'),
                        history=before,
                        prompt=turn.prompt if first else None,
                        deferred_tool_results=turn.deferred_tool_results if first else None,
                        expected=sent[0],
                    )
                )
                stored = copy.deepcopy(run.all_messages())
                assert isinstance(stored[-1], ModelResponse), f'{where}: the stored history ends without its response'
                stored = stored[:-1]
                rewritten = stored[: len(before)] != before
                reference.cuts.append(
                    Cut(
                        name=f'{where}: from the stored request'
                        + (' (history rewritten, e.g. compacted)' if rewritten else ''),
                        history=stored,
                        expected=sent[-1],
                    )
                )
        assert run.result is not None
        previous = run.result.all_messages()
        reference.histories.append(copy.deepcopy(previous))
    return reference


def cuts_at_every_message(history: Sequence[ModelMessage], *, prompt: str = 'restart') -> list[Cut]:
    """Cut a history with no reference run after every message.

    A cut after a response that needs nothing more is resumed with `prompt`; any other cut without one, including
    one after a suspended response, which the model continues.
    """
    cuts: list[Cut] = []
    for end in range(1, len(history) + 1):
        tail = history[end - 1]
        # A suspended response expects a continuation, not a new prompt, as does one with tool calls to answer.
        done = (
            isinstance(tail, ModelResponse)
            and tail.state != 'suspended'
            and not any(isinstance(part, ToolCallPart) for part in tail.parts)
        )
        kind = 'request' if isinstance(tail, ModelRequest) else 'response'
        cuts.append(
            Cut(
                name=f'cut after message {end} (a {kind})',
                history=list(history[:end]),
                prompt=prompt if done else None,
            )
        )
    return cuts


class _Stop(Exception):
    """Ends a restarted run once its first request is captured."""


@dataclass
class Restart:
    """What a run restarted from a cut did up to its first request."""

    request: SentRequest
    """The first request it sent the model."""
    history: list[ModelMessage]
    """Its stored history once it sent that request, as `all_messages()` reads it, which may hold parts the model was
    sent rendered differently, such as a tool availability delta."""


async def restart_at(cut: Cut, make_agent: AgentFactory) -> Restart:
    """Restart a fresh agent from `cut` and stop it at its first request to the model."""
    captured: list[SentRequest] = []

    def capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.append(SentRequest.of(messages, info))
        raise _Stop

    agent = make_agent(FunctionModel(capture, model_name=MODEL_NAME))
    # Through JSON, as a fresh process would load the history, so nothing held only in memory survives the cut.
    stored = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(cut.history))
    with capture_run_messages() as history:
        try:
            await agent.run(cut.prompt, message_history=stored, deferred_tool_results=cut.deferred_tool_results)
        except _Stop:
            pass
    assert captured, f'{cut.name}: the restarted run ended without sending a request'
    return Restart(request=captured[0], history=copy.deepcopy(history))


def _request_diff(cut: Cut, expected: SentRequest, actual: SentRequest) -> str | None:
    expected_lines = json.dumps(expected.comparable(), indent=2, sort_keys=True).splitlines()
    actual_lines = json.dumps(actual.comparable(), indent=2, sort_keys=True).splitlines()
    if expected_lines == actual_lines:
        return None
    diff = difflib.unified_diff(expected_lines, actual_lines, 'original run', 'restart', lineterm='', n=4)
    return f'{cut.name}:\n' + '\n'.join(diff)


async def assert_restart_reproduces_every_request(
    make_agent: AgentFactory, respond: FunctionDef, turns: Sequence[Turn | str]
) -> Reference:
    """Run the reference conversation, restart a fresh agent from every cut, and check each sends the same request.

    Every failing cut is reported, each with a diff of the original run's request against the restart's.
    """
    reference = await record_reference(make_agent, respond, turns)
    failures: list[str] = []
    for cut in reference.cuts:
        assert cut.expected is not None
        diff = _request_diff(cut, cut.expected, (await restart_at(cut, make_agent)).request)
        if diff is not None:
            failures.append(diff)
    if failures:
        raise AssertionError(
            f'{len(failures)} of {len(reference.cuts)} restarts sent a different request than the original run:\n\n'
            + '\n\n'.join(failures)
        )
    return reference
