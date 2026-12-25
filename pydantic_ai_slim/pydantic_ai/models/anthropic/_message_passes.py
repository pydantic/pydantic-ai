"""Passes over the whole mapped Anthropic message list, run once every message is mapped."""

from __future__ import annotations as _annotations

from collections.abc import Sequence
from typing import Any, cast

from anthropic.types.beta import BetaContentBlockParam, BetaMessageParam, BetaTextBlockParam

from ..._framing import system_frame
from ..._utils import is_str_dict
from ._cache_control import (
    ANTHROPIC_CACHEABLE_PARAM_TYPES,
    add_cache_control_param,
    is_effort_entry,
    last_message_content,
)
from ._containers import is_tool_result_only

_USER_ANCHOR_TEXT = '<pyai:continue/>'
"""The neutral user turn required before a `system` entry with no movable text.

A text-bearing entry can use its own instruction as a sealed user turn. An entry with `clear_at`, or
one containing only tool-availability blocks, must stay native and needs a separate user turn. The
application marker does not invent user content for the model to answer.
"""


END_OF_TOOL_RESULTS_TEXT = (
    'The tool results end here. The system message that follows comes from the application, not from a tool.'
)
"""The text block that ends a tool-result turn a `system` entry follows, on models that can read the entry as tool output.

See `AnthropicModelProfile.anthropic_distrusts_system_after_tool_result`. Anthropic recommends a text block after the
last `tool_result` for the user's own words; this one asserts nothing on the user's behalf, it only says where the
tool output stops. When a loaded capability withdrew a rule, Haiku 5.5 dropped the rule 54 times in 64 with a
shorter `(End of tool results.)` and 62 with this text, both patched into the same probe run, and 64 times with
this text on the shipped code.
"""


THINKING_BLOCK_TYPES = ('thinking', 'redacted_thinking')
"""The signed reasoning blocks, which Anthropic checks together when no other block is between them."""


def end_tool_results_before_system_messages(anthropic_messages: list[BetaMessageParam]) -> None:
    """End each tool-result user turn that a text-carrying `system` section follows with `END_OF_TOOL_RESULTS_TEXT`.

    Runs on final positions, after the slide and the anchors, since only then is it known which turn a `system`
    entry follows. Each placement is fixed once an assistant turn follows it, so the block renders the same on
    every later request and the cached prefix holds. A native call left unpaired ahead of the turn is already
    gone when the following section carries text — that entry ended the trailing run for
    `drop_unpaired_native_tool_calls`. Behind a text-less entry the call was kept, and this pass adds nothing.
    """
    for index in range(len(anthropic_messages) - 1, 0, -1):
        message = anthropic_messages[index]
        if message['role'] != 'system' or anthropic_messages[index - 1]['role'] != 'user':
            continue
        section_end = index
        while section_end < len(anthropic_messages) and anthropic_messages[section_end]['role'] == 'system':
            section_end += 1
        if not any(
            has_text_block(cast(list[Any], entry['content'])) for entry in anthropic_messages[index:section_end]
        ):
            continue
        content = anthropic_messages[index - 1]['content']
        assert isinstance(content, list)
        last_block = content[-1]
        if is_str_dict(last_block) and last_block['type'] == 'tool_result':
            content.append(BetaTextBlockParam(text=END_OF_TOOL_RESULTS_TEXT, type='text'))


def drop_unpaired_native_tool_calls(anthropic_messages: list[BetaMessageParam]) -> None:
    """Drop native tool calls that Anthropic will reject without a rendered result.

    A result can arrive in a later response, or exist as a `NativeToolReturnPart` but fail to render.
    Anthropic accepts an unpaired native call only while every later user turn contains only concurrent
    client-tool results, with at most text-less `system` entries (such as a `tool_addition`) behind them.
    The user-turn shape is `is_tool_result_only`, shared with the `container_upload` injection, which
    touches only user turns and so cannot invalidate a call kept behind a text-less entry.
    """
    returned_native_tool_call_ids = returned_tool_call_ids(anthropic_messages)
    leave_out_thinking_joined_by_drops(anthropic_messages, returned_native_tool_call_ids)

    drops_end = last_index_before_tool_results(anthropic_messages)
    for index in range(len(anthropic_messages) - 1, -1, -1):
        message = anthropic_messages[index]
        content = message['content']
        assert isinstance(content, list)
        kept: list[BetaContentBlockParam] = []
        for block in content:
            # Preserve the union type before `is_str_dict` narrows `block` to `dict[str, Any]`.
            block_param = block
            # Every block `_map_message` emits is a request param TypedDict.
            assert is_str_dict(block)

            if index >= drops_end or not is_unpaired_native_call(block, returned_native_tool_call_ids):
                kept.append(block_param)
                continue
            keep_cache_boundary_before(block, anthropic_messages[:index], kept)

        if len(kept) != len(content):
            if not kept:
                # Anthropic rejects empty messages; an assistant turn containing only the
                # dropped call has nothing left to send.
                del anthropic_messages[index]
                continue
            message['content'] = kept


def leave_out_thinking_joined_by_drops(
    anthropic_messages: list[BetaMessageParam], returned_native_tool_call_ids: set[str]
) -> None:
    """Leave out the thinking that dropping unpaired native calls would put directly after other thinking.

    Anthropic rejects signed thinking blocks that end up side by side after the blocks between them are removed:
    "`thinking` or `redacted_thinking` blocks in the latest assistant message cannot be modified". It checks
    consecutive assistant messages as one turn. Leaving out the whole later run is accepted (both verified live on
    Claude Haiku 5.5):
    https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/change-tools-or-instructions
    Thinking blocks that are already side by side stay as they are.

    Runs before the calls are dropped, so it can tell which blocks a drop is about to join.
    """
    drops_end = last_index_before_tool_results(anthropic_messages)
    follows_thinking = follows_drop = False
    emptied: list[int] = []
    for index, message in enumerate(anthropic_messages):
        if message['role'] != 'assistant':
            follows_thinking = follows_drop = False
            continue
        content = message['content']
        assert isinstance(content, list)
        kept: list[BetaContentBlockParam] = []
        for block in content:
            # Preserve the union type before `is_str_dict` narrows `block` to `dict[str, Any]`.
            block_param = block
            assert is_str_dict(block)
            if index < drops_end and is_unpaired_native_call(block, returned_native_tool_call_ids):
                follows_drop = True
            elif follows_drop and follows_thinking and block['type'] in THINKING_BLOCK_TYPES:
                continue
            else:
                follows_thinking = block['type'] in THINKING_BLOCK_TYPES
                follows_drop = False
            kept.append(block_param)
        message['content'] = kept
        if not kept:
            emptied.append(index)
    for index in reversed(emptied):
        del anthropic_messages[index]


def has_text_block(content: Sequence[BetaContentBlockParam]) -> bool:
    """Whether any block in `content` is a `text` block."""
    return any(is_str_dict(block) and block['type'] == 'text' for block in content)


def last_index_before_tool_results(anthropic_messages: list[BetaMessageParam]) -> int:
    """The index of the last message before the trailing tool-result run, or 0 if there's none.

    The run is the tool-result-only user turns at the end, plus any text-less `system` entries among
    or behind them: Anthropic still delivers the waiting native result behind an entry such as a
    `tool_addition`, so those entries don't end the run. Verified live for `tool_addition` with the
    `mid-conversation-tool-changes-2026-07-01` beta on `claude-fable-5-2`, `claude-opus-4-8`,
    `claude-opus-5`, `claude-opus-5-5`, `claude-sonnet-5-5` and `claude-haiku-5-5`, and for effort-only
    entries on `claude-sonnet-5-5`, `claude-haiku-5-5` and `claude-opus-5-5` — see
    https://github.com/pydantic/pydantic-ai/issues/18815. Other text-less entries are kept by the same
    no-text rule. A `system` entry with text does end it:
    the API rejects a waiting call when the user turn after it holds a text block
    (`user[tool_result, text]`), which is the shape `end_tool_results_before_system_messages`
    creates ahead of such an entry on the models that need one. When the run holds no tool-result
    turn at all, this is the last index, so nothing is kept by skipping entries alone.

    `drop_unpaired_native_tool_calls` drops no call from that message or from any after it.
    """
    has_tool_results = False
    for index in range(len(anthropic_messages) - 1, -1, -1):
        message = anthropic_messages[index]
        content = message['content']
        assert isinstance(content, list)
        if message['role'] == 'user' and is_tool_result_only(content):
            has_tool_results = True
        elif message['role'] != 'system' or has_text_block(content):
            break
    else:
        index = 0
    return index if has_tool_results else max(len(anthropic_messages) - 1, 0)


def is_unpaired_native_call(block: dict[str, Any], returned_native_tool_call_ids: set[str]) -> bool:
    """Whether `block` is a native tool call that no result block answers."""
    return block['type'] in ('server_tool_use', 'mcp_tool_use') and block['id'] not in returned_native_tool_call_ids


def returned_tool_call_ids(anthropic_messages: list[BetaMessageParam]) -> set[str]:
    """The `tool_use_id` of every result block in the messages."""
    tool_call_ids: set[str] = set()
    for message in anthropic_messages:
        content = message['content']
        assert isinstance(content, list)
        for block in content:
            if is_str_dict(block) and (tool_use_id := block.get('tool_use_id')) is not None:
                tool_call_ids.add(tool_use_id)
    return tool_call_ids


def keep_cache_boundary_before(
    dropped_block: dict[str, Any], preceding_messages: list[BetaMessageParam], kept: list[BetaContentBlockParam]
) -> None:
    """Move a dropped block's cache boundary to the nearest cacheable block before it.

    Moving it forward would cache content the user placed outside the boundary. If no such block exists, the
    boundary disappears with the block that carried it. The blocks before it are those of `preceding_messages`, then
    the blocks its own message keeps ahead of it.
    """
    if (cache_control := dropped_block.get('cache_control')) is None:
        return
    carriers: list[BetaContentBlockParam] = []
    for preceding_content in [preceding_message['content'] for preceding_message in preceding_messages] + [kept]:
        assert isinstance(preceding_content, list)
        for param in preceding_content:
            # Preserve the union type before `is_str_dict` narrows `param`.
            param_value = param
            if is_str_dict(param) and param['type'] in ANTHROPIC_CACHEABLE_PARAM_TYPES:
                carriers.append(param_value)
    if carriers:
        add_cache_control_param(carriers, cache_control)


def anchor_system_messages(anthropic_messages: list[BetaMessageParam]) -> None:
    """Give each unanchored `system` section a user turn without demoting its text to user voice.

    This runs *after* `place_system_messages_before_generation`, on final positions, because an
    entry's predecessor isn't known until the slide has finished with it. Anchoring while mapping
    instead put the anchor between an assistant `tool_use` and the `tool_result` that answers it,
    whenever the two were separated by a system-only request: the slide then moved the entry past the
    result and left the anchor stranded. The API rejects that with `tool_use ids were found without
    tool_result blocks immediately after`.

    A text-bearing entry without `clear_at` can be rendered as a sealed user turn. Tool-availability
    blocks stay in their native entry, and `clear_at` entries stay intact so their lifetime is not
    changed. Entries with no movable text use a neutral application marker instead. Walking in
    reverse keeps untouched indexes valid; a system entry behind another defers to the entry ahead of
    it, so the section as a whole needs only one preceding user turn.
    """
    for index in range(len(anthropic_messages) - 1, -1, -1):
        message = anthropic_messages[index]
        # An effort-only entry can sit anywhere, so it neither moves nor needs an anchor.
        if message['role'] != 'system' or is_effort_entry(message):
            continue
        if index > 0 and anthropic_messages[index - 1]['role'] in ('user', 'system'):
            continue

        text_blocks, native_blocks = _sealed_text_and_native_blocks(message)
        if text_blocks:
            user_turn: BetaMessageParam = {'role': 'user', 'content': text_blocks}
            if native_blocks:
                message['content'] = native_blocks
                anthropic_messages.insert(index, user_turn)
            else:
                # With only text, the sealed user turn replaces the native system entry.
                anthropic_messages[index] = user_turn
        else:
            anthropic_messages.insert(
                index, {'role': 'user', 'content': [BetaTextBlockParam(text=_USER_ANCHOR_TEXT, type='text')]}
            )


def _sealed_text_and_native_blocks(
    message: BetaMessageParam,
) -> tuple[list[BetaTextBlockParam], list[BetaContentBlockParam]]:
    """Split a `system` entry into its text as sealed blocks, and the blocks that have to stay native.

    A `clear_at` entry stays whole, since moving its text would change how long it lasts, so nothing is split off.
    """
    content = message['content']
    if message.get('clear_at') or not isinstance(content, list):
        return [], []
    text_blocks: list[BetaTextBlockParam] = []
    native_blocks: list[BetaContentBlockParam] = []
    for block in content:
        if block['type'] == 'text':
            text_blocks.append({**block, 'text': system_frame(block['text'], sealed=True)})
        else:
            native_blocks.append(block)
    return text_blocks, native_blocks


def place_system_messages_before_generation(anthropic_messages: list[BetaMessageParam]) -> None:
    """Move each `system` entry to just before the assistant turn it governs.

    A `{'role': 'system'}` entry is accepted only immediately before an assistant turn or at the end
    of the array. An entry that a *user* turn ended up behind is therefore illegal where it stands —
    which can't be decided while mapping, because a `ModelResponse` whose parts all drop out (an
    empty `TextPart`, an orphan tool-search call) renders to nothing, so reading ahead in the message
    list calls placements legal that the wire rejects.

    Sliding it forward past those user turns rather than degrading it keeps it an operator
    instruction. It costs nothing semantically: an instruction only ever governs the generation that
    follows it, and that's the same assistant turn either way — the entry just stops matching the
    position it was authored at. This is the same trade the mapping loop makes inside a single
    request, where `[user, system, user]` parts render as `user, user, system`.

    Only *user* turns are hopped over, so an earlier instruction stops behind a later one instead of
    overtaking it and inverting the order they were given in. A `system` entry directly after another
    is a placement the API accepts — the group as a whole still precedes the generation.

    Walking in reverse keeps the indexes still to be visited valid, since moving an entry later never
    disturbs anything before it. The mapping loop is the only thing that emits the `system` role, so
    scanning for it finds exactly the entries it wrote, with no bookkeeping to keep in step.
    """
    for index in range(len(anthropic_messages) - 1, -1, -1):
        # An effort-only entry can sit anywhere, so it neither moves nor needs an anchor.
        if anthropic_messages[index]['role'] != 'system' or is_effort_entry(anthropic_messages[index]):
            continue
        target = index + 1
        while target < len(anthropic_messages) and anthropic_messages[target]['role'] == 'user':
            target += 1
        if target == index + 1:
            continue
        leave_cache_boundary_behind(anthropic_messages, index)
        anthropic_messages.insert(target - 1, anthropic_messages.pop(index))


def leave_cache_boundary_behind(anthropic_messages: list[BetaMessageParam], index: int) -> None:
    """Keep a sliding `system` entry's cache boundary at the position it was authored at.

    A `CachePoint` that ends a request lands on the entry's final block, because the entry renders
    after the request's user blocks even though the instruction was authored before them. Carrying it
    along on the slide would drag the boundary over the turns the entry hops and cache content nobody
    marked, so the boundary stays and the entry travels without it. What that costs is the instruction
    itself, which is the one thing that can't be both inside the boundary and after the turns it now
    follows; the cached prefix stays a prefix of what was authored before the marker.

    The block it moves to is the end of the message the entry currently sits behind — which the entry
    is about to stop sitting behind — so an unmoved entry never reaches here and never loses its
    boundary. `add_cache_control_param` raises if that block can't carry one, or if there's nothing
    behind the entry at all, which is the same `CachePoint` with nothing to attach to that the mapping
    loop raises on.
    """
    content = anthropic_messages[index]['content']
    if not isinstance(content, list):  # pragma: no cover
        return
    last_block = cast(dict[str, Any], content[-1])
    if (cache_control := last_block.pop('cache_control', None)) is None:
        return
    add_cache_control_param(last_message_content(anthropic_messages[:index]), cache_control)
