"""Every reader that turns a message history into text is listed here, so a new one is a decision and not an accident.

A history's content comes from the user, tools and models, so a reader that writes it into another model's prompt as
role-prefixed lines or joined text lets a line in a tool result pass for the user's. The ones that hand a history to
another model do it with `render_history_as_data`; the rest are listed below, each with why it is not that. The scan
covers `SOURCES`: Pydantic AI, Pydantic AI Harness and Pax.

Not a VCR test: it only scans the repository's source with `ast`, so there is no provider request to record.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

# Keep both checks on one worker so they share a single scan.
pytestmark = pytest.mark.xdist_group(name='history-readers')

ROOT = Path(__file__).parents[2]
SOURCES = [
    ROOT / 'pydantic_ai_slim' / 'pydantic_ai',
    ROOT / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness',
    ROOT / 'src' / 'pydantic_ai_pax' / 'pydantic_ai_pax',
]

_HISTORY_ANNOTATION = re.compile(r'Model(Message|Request|Response)|Part\b')
_PART_NAMES = {'UserPromptPart', 'TextPart', 'ToolReturnPart', 'user_prompt_text', 'user_prompt_texts'}
_ROLE_LINE = re.compile(r'^\s*(user|assistant|system|human|ai)\s*:\s*$', re.IGNORECASE)

# `path:function` -> why it is not a reader that hands a history to a model. The `TrajectoryJudge` and the decision
# model render JSON entries keyed by who spoke, which can't forge a speaker; the judge's goal-pinning clamp has no
# general `keep` mode (#16538).
READERS: dict[str, str] = {
    'pydantic_ai/_capability_parts.py:_authored_texts': 'finds lowered text again after rendering, not a prompt',
    'pydantic_ai/_capability_parts.py:lowered_text_in_system_voice': 'finds lowered text again after rendering, not a prompt',
    'pydantic_ai/durable_exec/conformance.py:_prompts': 'records the prompts a conformance scenario observed, not a prompt',
    'pydantic_ai/_enqueue.py:hand_built_capability_speech': 'names what a capability built by hand, not a prompt',
    'pydantic_ai/_history_data.py:_file_elements': 'part of `render_history_as_data`',
    'pydantic_ai/_utils.py:guard_tool_call_id': 'a tool call id, no history text',
    'pydantic_ai/models/decision.py:_prompt_text': 'the text of one prompt, in a JSON entry keyed by who spoke',
    'pydantic_ai/realtime/_session.py:_user_prompt_text': 'the text of one prompt, sent to the session as the user',
    'pydantic_ai/realtime/_session.py:_deliver_tool_result': 'tool names its reveal records, no history text',
    'pydantic_ai/realtime/openai_live.py:_prompt_text': 'the text of one prompt, seeded into the session as the user',
    'pydantic_ai/result.py:_output_text': "the model's own output text, validated as output",
    'pydantic_ai/ui/ag_ui/_event_stream.py:_tool_return_content': 'serialized for the UI event stream',
    'pydantic_ai_harness/_message_text.py:user_prompt_text': 'text of one part, a building block',
    'pydantic_ai_harness/conversation_search/_toolset.py:_format_request_part': 'search excerpt returned to the agent as its own tool output',
    'pydantic_ai_harness/code_mode/_toolset.py:_describe_started_calls': 'names the nested calls a code run started',
    'pydantic_ai_harness/code_mode/_toolset.py:_returned_outcome': 'how one nested call of a code run settled',
    'pydantic_ai_harness/step_persistence/conversations.py:conversation_text': 'stored search text; the namer uses `_naming_transcript`',
    'pydantic_ai_harness/compaction/_relevance_compaction.py:_user_text': 'the user prompts, escaped into the judge prompt',
    'pydantic_ai_harness/compaction/_shared.py:harness_data_origin': "reads a part's origin metadata, no history text",
    'pydantic_ai_harness/compaction/_summarizing_compaction.py:_request_part_element': '#16538',
    'pydantic_ai_harness/guardrails/_capability.py:_screened_text': 'the text of one user-level part, for the guard to screen',
    'pydantic_ai_harness/detect_loops/_capability.py:_result_digest': 'a digest to compare calls, not a prompt',
    'pydantic_ai_harness/detect_loops/_capability.py:_start_part': 'a digest to compare calls, not a prompt',
    'pydantic_ai_harness/planning/_capability.py:_latest_plan': "reads the agent's own plan from its tool returns",
    'pydantic_ai_harness/system_reminders/_capability.py:_first_user_text': 'the goal, quoted in a `reminder_goal` element',
    'pydantic_ai_harness/system_reminders/_capability.py:_recent_texts': 'renders with `render_history_as_data`',
    'pydantic_ai_harness/trajectory_judge/_capability.py:_steering_judge': 'names the judge a steering part came from',
    'pydantic_ai_pax/runtime/rewind.py:_context_reason': 'a fixed reason string',
    # Already one escaped element per part with a role; moving them to the shared helper is #16538.
    'pydantic_ai_harness/compaction/_summarizing_compaction.py:_response_part_element': '#16538',
    'pydantic_ai_pax/runtime/imported_history.py:final_answer': 'resume text for the user, not a model prompt',
    'pydantic_ai_pax/runtime/rewind.py:_last_response_text': 'rewind text for the user, not a model prompt',
    'pydantic_ai_pax/builtin_plugins/web/protocol.py:tool_result_text': 'rendering for the web UI',
    'pydantic_ai_pax/builtin_plugins/web/protocol.py:user_text': 'rendering for the web UI',
    'pydantic_ai_pax/ui/menus/task_view.py:transcript_blocks': 'rendering for the terminal UI',
    'pydantic_ai_pax/ui/rendering/history.py:prompt_text': 'rendering for the terminal UI',
    'pydantic_ai/_token_estimate.py:_request_part_text': 'token estimate',
    'pydantic_ai/_token_estimate.py:_response_part_text': 'token estimate',
    'pydantic_ai/_token_estimate.py:capability_part_text': 'token estimate',
    'pydantic_ai/_token_estimate.py:tool_return_text': 'token estimate',
    'pydantic_ai/_token_estimate.py:user_prompt_texts': 'token estimate',
    'pydantic_ai/models/__init__.py:_file_texts': 'the file identifiers and notes to check for lookalikes, not a prompt',
    'pydantic_ai_harness/compaction/_in_context_compaction.py:_tool_names': 'tool names only, no history text',
    'pydantic_ai_harness/conversation_search/_toolset.py:format_message': 'search excerpt returned to the agent as its own tool output',
    'pydantic_ai_harness/planning/_capability.py:_nested_plan': "reads the agent's own plan from a tool return's metadata",
    'pydantic_ai_pax/runtime/session.py:_steering_text': 'steering text for the session, not a model prompt',
    'pydantic_ai_pax/ui/menus/task_view.py:_part_block': 'rendering for the terminal UI',
    'pydantic_ai_pax/ui/menus/task_view.py:_settled_output_block': 'rendering for the terminal UI',
}

# `path:text` -> why a role-prefixed line of that text is not a history handed to a model.
ROLE_LINES: dict[str, str] = {
    'pydantic_ai_harness/conversation_search/_toolset.py:User: ': 'search excerpt, returned to the agent as tool output',
    'pydantic_ai_harness/conversation_search/_toolset.py:System: ': 'search excerpt, returned to the agent as tool output',
    'pydantic_ai_harness/conversation_search/_toolset.py:Assistant: ': 'search excerpt, returned to the agent as tool output',
    'pydantic_ai_harness/step_persistence/conversations.py:assistant: ': 'stored search text, never a prompt',
    'pydantic_ai_harness/step_persistence/conversations.py:user: ': 'stored search text, never a prompt',
}


@pytest.fixture(scope='module')
def history_scan() -> tuple[set[str], set[str]]:
    """Scan one module at a time. Keep only the locations, not the syntax trees."""
    readers: set[str] = set()
    role_lines: set[str] = set()
    for source in SOURCES:
        for path in sorted(source.rglob('*.py')):
            relative = f'{source.name}/{path.relative_to(source).as_posix()}'
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'), filename=str(path))):
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _reads_history_as_text(node):
                    readers.add(f'{relative}:{node.name}')
                elif isinstance(node, ast.JoinedStr) and (prefix := _role_prefix(node)):
                    role_lines.add(f'{relative}:{prefix}')
    return readers, role_lines


def _reads_history_as_text(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    # The return type first: it is the cheapest check and rules out most functions.
    if node.returns is None or ast.unparse(node.returns) not in ('str', 'str | None', 'list[str]'):
        return False
    arguments = [a.annotation for a in (*node.args.args, *node.args.kwonlyargs) if a.annotation is not None]
    if not any(_HISTORY_ANNOTATION.search(ast.unparse(a)) for a in arguments):
        return False
    return any(
        (isinstance(n, ast.Name) and n.id in _PART_NAMES) or (isinstance(n, ast.Attribute) and n.attr in _PART_NAMES)
        for n in ast.walk(node)
    )


def _role_prefix(node: ast.JoinedStr) -> str | None:
    if (
        node.values
        and isinstance(first := node.values[0], ast.Constant)
        and isinstance(first.value, str)
        and _ROLE_LINE.match(first.value)
        and any(isinstance(v, ast.FormattedValue) for v in node.values)
    ):
        return first.value
    return None


def test_every_reader_that_turns_a_history_into_text_is_listed(history_scan: tuple[set[str], set[str]]) -> None:
    found, _ = history_scan

    assert sorted(found - READERS.keys()) == [], (
        'A function turns messages into text. If it hands the text to a model, render the history with '
        '`render_history_as_data` instead; otherwise list it in READERS with the reason.'
    )
    assert sorted(READERS.keys() - found) == [], 'These listed readers no longer exist: remove them from READERS.'
    assert all(reason.strip() for reason in READERS.values()), 'Say why each listed reader is not one.'


def test_no_unlisted_code_writes_a_role_line(history_scan: tuple[set[str], set[str]]) -> None:
    _, found = history_scan

    assert sorted(found - ROLE_LINES.keys()) == [], (
        'A role-prefixed line (`user: ...`) lets a line in a tool result pass for the user. Use '
        '`render_history_as_data` to hand a history to a model; otherwise list it in ROLE_LINES with the reason.'
    )
    assert sorted(ROLE_LINES.keys() - found) == [], 'These listed role lines no longer exist: remove them.'
