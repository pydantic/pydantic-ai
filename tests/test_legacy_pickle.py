"""Objects durable engines stored pickled before a `default_factory` field existed load with its default."""

from __future__ import annotations as _annotations

import io
import pickle
from typing import Any

from pydantic import TypeAdapter

from pydantic_ai import Agent
from pydantic_ai._agent_graph import GraphAgentState
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults


def legacy_pickle(obj: object, missing: dict[type, set[str]]) -> bytes:
    """Pickle `obj` as a version from before the `missing` fields of each class existed."""

    class Pickler(pickle.Pickler):
        def reducer_override(self, o: object) -> Any:
            if (names := missing.get(type(o))) is None:
                return NotImplemented
            return object.__new__, (type(o),), {k: v for k, v in o.__dict__.items() if k not in names}

    buffer = io.BytesIO()
    Pickler(buffer).dump(obj)
    return buffer.getvalue()


def test_agent_run_result_from_before_state_fields():
    result = Agent(TestModel()).run_sync('Hello')
    legacy: AgentRunResult[str] = pickle.loads(
        legacy_pickle(result, {GraphAgentState: {'appended_messages', 'compactions', 'conversation_id'}})
    )

    assert legacy.compactions == []
    assert legacy.conversation.messages == result.all_messages()
    assert legacy.conversation_id == legacy.conversation.conversation_id
    assert TypeAdapter(AgentRunResult[str]).validate_json(TypeAdapter(AgentRunResult[str]).dump_json(legacy)).output
    assert pickle.loads(pickle.dumps(legacy)).conversation.messages == result.all_messages()


def test_deferred_tools_from_before_kinds_and_answered_by():
    external = ToolCallPart('external', tool_call_id='external')
    approval = ToolCallPart('approval', tool_call_id='approval')
    requests: DeferredToolRequests = pickle.loads(
        legacy_pickle(DeferredToolRequests(calls=[external], approvals=[approval]), {DeferredToolRequests: {'_kinds'}})
    )
    results: DeferredToolResults = pickle.loads(
        legacy_pickle(DeferredToolResults(approvals={'approval': True}), {DeferredToolResults: {'answered_by'}})
    )

    assert requests.kind('external') == 'external'
    assert requests.remaining(results) == DeferredToolRequests(calls=[external])
    results.update(DeferredToolResults(calls={'external': 1}, answered_by={'external': 'bot'}))
    assert results == DeferredToolResults(
        calls={'external': 1}, approvals={'approval': True}, answered_by={'external': 'bot'}
    )
    assert pickle.loads(pickle.dumps(requests)) == requests
    assert pickle.loads(pickle.dumps(results)) == results
