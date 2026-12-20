"""Tests for `pydantic_ai_harness.freehand`: single shell tool, self-managed `transcript.json`, meter, and telemetry."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, ModelHTTPError, ModelMessagesTypeAdapter, RunContext
from pydantic_ai.capabilities import AbstractCapability, Instrumentation, LocalWorkspace, WindowsWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    OperatorSource,
    OperatorText,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness import FREEHAND_INSTRUCTIONS, Freehand, FreehandMeterPart, FreehandTranscriptNotePart
from pydantic_ai_harness.freehand import DEFAULT_MAX_OUTPUT_CHARS
from pydantic_ai_harness.freehand._instructions import FreehandGuidance, resolve_transcript_path, safe_segment
from pydantic_ai_harness.freehand._meter import TurnMeter, format_meter_line
from pydantic_ai_harness.freehand._transcript import (
    _ensure_transcript_path,
    _strip_request_scoped_parts,
    _validate_edited_messages,
    _with_revert_note,
)
from tests.function_model_prefix import REQUEST_SCOPED_PROMPT_DROPPED


def _workspace_cap(root: Path) -> LocalWorkspace[None]:
    return WindowsWorkspace[None](root) if sys.platform == 'win32' else LocalWorkspace[None](root)


def _find_transcript(root: Path) -> Path:
    found = list((root / '.pydantic-ai-harness' / 'freehand').rglob('transcript.json'))
    assert len(found) == 1
    return found[0]


def _meter_texts(messages: Sequence[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, FreehandMeterPart)
    ]


def _note_texts(messages: Sequence[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, FreehandTranscriptNotePart)
    ]


def _rendered_texts(messages: Sequence[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


def _finished_spans(capfire: Any, name: str) -> list[Any]:
    return [
        span
        for span in capfire.exporter.exported_spans
        if span.name == name and (span.attributes or {}).get('logfire.span_type') != 'pending_span'
    ]


@dataclass
class _RecordCacheSetting(AbstractCapability[None]):
    seen: list[object] = field(default_factory=list[object])

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.seen.append((request_context.model_settings or {}).get('cache'))
        return request_context


class TestFreehandConstruction:
    def test_validation_errors(self) -> None:
        with pytest.raises(UserError, match='must not be empty'):
            Freehand(transcript_path='   ')
        with pytest.raises(UserError, match='does not expand `~`'):
            Freehand(transcript_path='~/transcript.json')
        with pytest.raises(UserError, match='default_timeout'):
            Freehand(default_timeout=0)
        with pytest.raises(UserError, match='max_output_chars'):
            Freehand(max_output_chars=0)
        with pytest.raises(UserError, match='context_window'):
            Freehand(context_window=0)

    def test_safe_segment_normalizes_unsafe_names(self) -> None:
        assert safe_segment('conv-123') == 'conv-123'
        assert safe_segment('..') == '_'
        assert safe_segment('a/b:c') == 'a_b_c'
        assert resolve_transcript_path(None, None) == '.pydantic-ai-harness/freehand/transcript.json'
        assert resolve_transcript_path('custom.json', 'conv-1') == 'custom.json'

    def test_from_spec_and_subclass_from_spec(self, tmp_path: Path) -> None:
        instance = Freehand.from_spec(
            working_dir=str(tmp_path),
            instructions='Be brief.',
            transcript_path='state/t.json',
            default_timeout=15.0,
            max_output_chars=10_000,
            meter=False,
            context_window=128_000,
            caching=False,
            strict=None,
        )
        assert isinstance(instance, Freehand)

        class CustomFreehand(Freehand[None]):
            pass

        sub = CustomFreehand.from_spec(meter=False)
        assert isinstance(sub, CustomFreehand)

    async def test_requires_workspace(self) -> None:
        agent = Agent(TestModel(call_tools=[]), capabilities=[Freehand()])
        with pytest.raises(UserError, match='`Freehand` needs a workspace'):
            await agent.run('hello')


class TestFreehandBasics:
    async def test_exposes_only_shell_tool_and_minimal_instructions(self, tmp_path: Path) -> None:
        seen_tools: list[str] = []
        seen_strict: dict[str, bool | None] = {}
        seen_instructions: list[str | None] = []
        cache_spy = _RecordCacheSetting()

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_tools[:] = [t.name for t in info.function_tools]
            seen_strict.update({t.name: t.strict for t in info.function_tools})
            seen_instructions.append(info.instructions)
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[_workspace_cap(tmp_path), Freehand(instructions='Prefer pytest.'), cache_spy],
        )
        result = await agent.run('hi', conversation_id='conv-basic')

        assert result.output == 'done'
        assert seen_tools == ['shell']
        assert seen_strict == {'shell': False}
        assert cache_spy.seen == [True]
        assert seen_instructions[0] is not None
        assert '.pydantic-ai-harness/freehand/conv-basic/transcript.json' in seen_instructions[0]
        assert 'Prefer pytest.' in seen_instructions[0]
        assert 'status meter' in seen_instructions[0]
        assert 'Tool: `shell`.' in FREEHAND_INSTRUCTIONS
        assert DEFAULT_MAX_OUTPUT_CHARS == 40_000
        assert (tmp_path / '.pydantic-ai-harness' / '.gitignore').read_text() == '*\n'

        transcript_file = _find_transcript(tmp_path)
        persisted = ModelMessagesTypeAdapter.validate_json(transcript_file.read_bytes())
        assert len(persisted) == 2
        assert isinstance(persisted[0], ModelRequest)
        assert isinstance(persisted[1], ModelResponse)
        assert all(not isinstance(p, FreehandMeterPart) for p in persisted[0].parts)
        assert len(persisted[0].parts) == 1

    async def test_respects_existing_cache_setting_and_strict_options(self, tmp_path: Path) -> None:
        cache_spy = _RecordCacheSetting()
        seen_strict: list[bool | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_strict.append(info.function_tools[0].strict)
            return ModelResponse(parts=[TextPart('ok')])

        agent = Agent(
            FunctionModel(respond),
            model_settings={'cache': False},
            capabilities=[_workspace_cap(tmp_path), Freehand(strict=True, meter=False), cache_spy],
        )
        await agent.run('hi')
        assert cache_spy.seen == [False]
        assert seen_strict == [True]

    async def test_caching_false_and_strict_none(self, tmp_path: Path) -> None:
        cache_spy = _RecordCacheSetting()
        seen_strict: list[bool | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_strict.append(info.function_tools[0].strict)
            return ModelResponse(parts=[TextPart('ok')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[_workspace_cap(tmp_path), Freehand(caching=False, strict=None, meter=False), cache_spy],
        )
        await agent.run('hi')
        assert cache_spy.seen == [None]
        assert seen_strict == [None]

    @pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED)
    async def test_large_shell_output_spills_without_adding_spill_tool(self, tmp_path: Path) -> None:
        seen_tools: list[str] = []
        step = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            seen_tools[:] = [t.name for t in info.function_tools]
            if step == 1:
                cmd = f'{sys.executable} -c "print(\'x\' * 500)"'
                return ModelResponse(parts=[ToolCallPart('shell', {'command': cmd})])
            return ModelResponse(parts=[TextPart('spilled')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[_workspace_cap(tmp_path), Freehand(max_output_chars=120)],
        )
        result = await agent.run('produce big output')
        assert result.output == 'spilled'
        assert seen_tools == ['shell']
        spill_files = list((tmp_path / '.pydantic-ai-harness' / 'tool-output').rglob('*'))
        assert any(p.is_file() for p in spill_files)


class TestFreehandMeter:
    @pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED)
    async def test_meter_reports_turn_context_tokens_cost_and_elapsed(self, tmp_path: Path) -> None:
        base_time = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
        step = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[ToolCallPart('shell', {'command': 'echo hello'})],
                    usage=RequestUsage(input_tokens=1000, cache_read_tokens=400, output_tokens=50),
                    timestamp=base_time + timedelta(seconds=30),
                )
            return ModelResponse(parts=[TextPart('done')], timestamp=base_time + timedelta(seconds=90))

        agent = Agent(
            FunctionModel(respond),
            capabilities=[_workspace_cap(tmp_path), Freehand(context_window=10_000)],
        )
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('first')], timestamp=base_time),
            ModelResponse(
                parts=[TextPart('reply')],
                usage=RequestUsage(input_tokens=500, cache_read_tokens=100, output_tokens=20),
                timestamp=base_time + timedelta(seconds=60),
            ),
        ]
        result = await agent.run('second', message_history=history)
        assert result.output == 'done'
        meters = _meter_texts(result.all_messages())
        assert len(meters) == 2
        assert 'turn 1 | context ' in meters[0]
        assert '/ 10,000 tokens' in meters[0]
        assert 'turn 2 | context ' in meters[1]
        assert 'total in 1,000 (cached 400) out 50' in meters[1]

    async def test_meter_without_known_window_and_with_cost(self, tmp_path: Path) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('ok')])

        agent = Agent(FunctionModel(respond), capabilities=[_workspace_cap(tmp_path), Freehand()])
        result = await agent.run('hi')
        assert result.output == 'ok'
        meters = _meter_texts(result.all_messages())
        assert len(meters) == 1
        assert 'turn 1 | context ' in meters[0]
        assert '/ ' not in meters[0]
        assert '0.0 min' in meters[0]

        class _FakeUsage:
            input_tokens = 200
            cache_read_tokens = 50
            output_tokens = 25
            cost = Decimal('0.125')

        class _FakeCtx:
            run_step = 3
            usage = _FakeUsage()

        class _FakeReq:
            messages: list[ModelMessage] = [
                ModelRequest(parts=[UserPromptPart('hi')], timestamp=datetime(2026, 1, 1, tzinfo=UTC))
            ]
            model = TestModel()
            model_request_parameters = None

        line = format_meter_line(_FakeCtx(), _FakeReq(), context_window=200_000)  # type: ignore[arg-type]
        assert 'turn 3' in line
        assert '$0.12' in line or '$0.13' in line
        assert '/ 200,000 tokens' in line

        resumed_req = _FakeReq()
        resumed_req.messages = [ModelResponse(parts=[TextPart('paused')])]
        assert await TurnMeter[None]().before_model_request(_FakeCtx(), resumed_req) is resumed_req  # type: ignore[arg-type]

    async def test_meter_disabled_omits_meter_part_and_prompt_sentence(self, tmp_path: Path) -> None:
        seen_instructions: list[str | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_instructions.append(info.instructions)
            return ModelResponse(parts=[TextPart('ok')])

        agent = Agent(FunctionModel(respond), capabilities=[_workspace_cap(tmp_path), Freehand(meter=False)])
        result = await agent.run('hi')
        assert _meter_texts(result.all_messages()) == []
        assert seen_instructions[0] is not None
        assert 'status meter' not in seen_instructions[0]


class TestFreehandEditableTranscript:
    @pytest.mark.moves_cache_prefix(reason='Freehand lets the model intentionally rewrite earlier transcript entries.')
    async def test_model_edits_transcript_via_shell_and_keeps_current_turn_tail(
        self, tmp_path: Path, capfire: Any
    ) -> None:
        transcript_rel = 'custom/transcript.json'
        observed_requests: list[list[ModelMessage]] = []
        step = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            observed_requests.append(list(messages))
            if step == 1:
                return ModelResponse(parts=[ToolCallPart('shell', {'command': 'echo BIG_NOISY_OUTPUT'})])
            if step == 2:
                (tmp_path / 'edit.py').write_text(
                    'import json, pathlib\n'
                    f'p = pathlib.Path({transcript_rel!r})\n'
                    'data = json.loads(p.read_text("utf-8"))\n'
                    'data[2]["parts"][0]["content"] = "SHORTENED"\n'
                    'p.write_text(json.dumps(data), "utf-8")\n'
                    'print("pruned")\n',
                    encoding='utf-8',
                )
                return ModelResponse(parts=[ToolCallPart('shell', {'command': f'{sys.executable} edit.py'})])
            return ModelResponse(parts=[TextPart('finished')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[
                Instrumentation(),
                _workspace_cap(tmp_path),
                Freehand(transcript_path=transcript_rel, meter=False),
            ],
        )
        result = await agent.run('prune context')
        assert result.output == 'finished'
        assert step == 3

        req3 = observed_requests[2]
        assert len(req3) == 5
        assert isinstance(req3[2], ModelRequest)
        tool_ret = next(p for p in req3[2].parts if isinstance(p, ToolReturnPart))
        assert tool_ret.content == 'SHORTENED'
        assert _note_texts(result.all_messages()) == [
            'Loaded edited transcript (3 -> 3 messages; kept 2 current-turn message(s) after it).'
        ]

        spans = _finished_spans(capfire, 'freehand transcript edited')
        assert len(spans) == 1
        assert spans[0].attributes['pydantic_ai.freehand.messages_before'] == 3
        assert spans[0].attributes['pydantic_ai.freehand.messages_after'] == 3
        assert spans[0].attributes['pydantic_ai.freehand.tail_messages'] == 2

    @pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED)
    async def test_invalid_json_and_invalid_structure_keep_previous_transcript(
        self, tmp_path: Path, capfire: Any
    ) -> None:
        transcript_rel = 'transcript.json'
        step = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                (tmp_path / 'bad1.py').write_text(
                    f'import pathlib\npathlib.Path({transcript_rel!r}).write_text("{{broken", "utf-8")\n',
                    encoding='utf-8',
                )
                return ModelResponse(parts=[ToolCallPart('shell', {'command': f'{sys.executable} bad1.py'})])
            if step == 2:
                return ModelResponse(parts=[ToolCallPart('shell', {'command': 'echo noop'})])
            if step == 3:
                (tmp_path / 'bad2.py').write_text(
                    'import json, pathlib\n'
                    f'pathlib.Path({transcript_rel!r}).write_text('
                    'json.dumps([{"kind": "response", "parts": [{"part_kind": "text", "content": "hi"}]}]), "utf-8")\n',
                    encoding='utf-8',
                )
                return ModelResponse(parts=[ToolCallPart('shell', {'command': f'{sys.executable} bad2.py'})])
            return ModelResponse(parts=[TextPart('recovered')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[
                Instrumentation(),
                _workspace_cap(tmp_path),
                Freehand(transcript_path=transcript_rel, meter=False),
            ],
        )
        result = await agent.run('test bad edits')
        assert result.output == 'recovered'
        notes = _note_texts(result.all_messages())
        assert len(notes) == 2
        assert 'could not be loaded' in notes[0]
        assert 'transcript must start with a request message' in notes[1]

        rejected = _finished_spans(capfire, 'freehand transcript edit rejected')
        assert [s.attributes['pydantic_ai.freehand.reason'] for s in rejected] == snapshot(
            ['validation_error', 'invalid_structure']
        )

    @pytest.mark.moves_cache_prefix(reason='Freehand reverts an edited transcript after a provider 400 error.')
    async def test_api_400_after_edit_reverts_and_retries_once(self, tmp_path: Path, capfire: Any) -> None:
        transcript_rel = 'revert.json'
        seen_prompts: list[str] = []
        seen_rendered: list[list[str]] = []
        step = 0
        failed_once = False

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step, failed_once
            step += 1
            first_req = messages[0]
            assert isinstance(first_req, ModelRequest)
            first_user = next(p for p in first_req.parts if isinstance(p, UserPromptPart))
            seen_prompts.append(str(first_user.content))
            seen_rendered.append(_rendered_texts(messages))

            if step == 1:
                (tmp_path / 'bad_edit.py').write_text(
                    'import json, pathlib\n'
                    f'p = pathlib.Path({transcript_rel!r})\n'
                    'd = json.loads(p.read_text("utf-8"))\n'
                    'd[0]["parts"][0]["content"] = "BAD_FOR_PROVIDER"\n'
                    'p.write_text(json.dumps(d), "utf-8")\n',
                    encoding='utf-8',
                )
                return ModelResponse(parts=[ToolCallPart('shell', {'command': f'{sys.executable} bad_edit.py'})])
            if step == 2 and not failed_once:
                failed_once = True
                raise ModelHTTPError(status_code=400, model_name='test', body='rejected edited message')
            if step == 3:
                return ModelResponse(parts=[ToolCallPart('shell', {'command': 'echo after_revert'})])
            return ModelResponse(parts=[TextPart('ok')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[
                Instrumentation(),
                _workspace_cap(tmp_path),
                Freehand(transcript_path=transcript_rel, meter=False),
            ],
        )
        result = await agent.run('ORIGINAL_PROMPT')
        assert result.output == 'ok'
        assert seen_prompts == ['ORIGINAL_PROMPT', 'BAD_FOR_PROVIDER', 'ORIGINAL_PROMPT', 'ORIGINAL_PROMPT']
        assert any('rejected your edited transcript' in text for text in seen_rendered[2])

        restored = ModelMessagesTypeAdapter.validate_json((tmp_path / transcript_rel).read_bytes())
        assert isinstance(restored[0], ModelRequest)
        first_part = next(p for p in restored[0].parts if isinstance(p, UserPromptPart))
        assert first_part.content == 'ORIGINAL_PROMPT'

        reverted_spans = _finished_spans(capfire, 'freehand transcript reverted')
        assert len(reverted_spans) == 1
        assert reverted_spans[0].attributes['pydantic_ai.freehand.status_code'] == 400

    async def test_non_400_error_propagates_without_revert(self, tmp_path: Path) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(status_code=500, model_name='test', body='server error')

        agent = Agent(FunctionModel(respond), capabilities=[_workspace_cap(tmp_path), Freehand(meter=False)])
        with pytest.raises(ModelHTTPError) as exc_info:
            await agent.run('hi')
        assert exc_info.value.status_code == 500

    async def test_deleted_transcript_is_rewritten_cleanly(self, tmp_path: Path) -> None:
        transcript_rel = 'gone.json'
        step = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                (tmp_path / 'unlink.py').write_text(
                    f'import pathlib\npathlib.Path({transcript_rel!r}).unlink()\n',
                    encoding='utf-8',
                )
                return ModelResponse(parts=[ToolCallPart('shell', {'command': f'{sys.executable} unlink.py'})])
            return ModelResponse(parts=[TextPart('ok')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[_workspace_cap(tmp_path), Freehand(transcript_path=transcript_rel, meter=False)],
        )
        result = await agent.run('delete transcript')
        assert result.output == 'ok'
        assert (tmp_path / transcript_rel).exists()

    def test_validate_edited_messages_edge_cases(self) -> None:
        req = ModelRequest(parts=[UserPromptPart('hi')])
        call_resp = ModelResponse(parts=[ToolCallPart('shell', {'command': 'ls'}, tool_call_id='c1')])
        ret_req = ModelRequest(parts=[ToolReturnPart('shell', 'ok', tool_call_id='c1')])
        wrong_ret = ModelRequest(parts=[ToolReturnPart('shell', 'ok', tool_call_id='c2')])
        extra_ret = ModelRequest(
            parts=[
                ToolReturnPart('shell', 'ok', tool_call_id='c1'),
                ToolReturnPart('shell', 'ok', tool_call_id='c2'),
            ]
        )

        assert _validate_edited_messages([], []) == 'transcript must contain at least one message'
        assert _validate_edited_messages([ModelRequest(parts=[])], []) == 'each message must contain at least one part'
        assert _validate_edited_messages([ModelResponse(parts=[TextPart('x')])], []) == (
            'transcript must start with a request message'
        )
        assert _validate_edited_messages([req, call_resp, ModelResponse(parts=[TextPart('x')])], []) == (
            'unanswered tool call(s) before next assistant response'
        )
        assert _validate_edited_messages([req, call_resp, wrong_ret], []) == (
            'missing tool return(s) for call id(s): c1'
        )
        assert _validate_edited_messages([req, call_resp, extra_ret], []) == (
            'unexpected tool return(s) without matching tool call: c2'
        )
        assert _validate_edited_messages([req, ret_req], []) == 'tool return(s) without preceding tool call: c1'
        assert _validate_edited_messages([req, call_resp], []) == 'transcript ends with unanswered tool call(s)'
        assert _validate_edited_messages([req, call_resp, ret_req], []) is None

        with_note = _with_revert_note([ModelResponse(parts=[TextPart('a')])], 't.json', 'bad')
        assert isinstance(with_note[-1], ModelRequest)
        assert isinstance(with_note[-1].parts[0], FreehandTranscriptNotePart)

        meter_only = ModelRequest(
            parts=[FreehandMeterPart(content=OperatorText('m'), source=OperatorSource(), scope='request')]
        )
        assert _strip_request_scoped_parts([meter_only]) == []

    async def test_guidance_and_transcript_path_without_conversation_id(self, tmp_path: Path) -> None:
        class _NoConvCtx:
            conversation_id = None

        guidance = FreehandGuidance[None]()
        assert await guidance.for_run(_NoConvCtx()) is guidance  # type: ignore[arg-type]

        backend = _workspace_cap(tmp_path).get_workspace(_NoConvCtx(), ref=None)  # type: ignore[arg-type]
        assert backend is not None
        path = await _ensure_transcript_path(Workspace(backend), None, None)
        assert path.endswith('transcript.json')
