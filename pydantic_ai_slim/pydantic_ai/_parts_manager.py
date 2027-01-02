"""This module provides functionality to manage and update parts of a model's streamed response.

The manager tracks which parts (in particular, text and tool calls) correspond to which
vendor-specific identifiers (e.g., `index`, `tool_call_id`, etc., as appropriate for a given model),
and produces Pydantic AI-format events as appropriate for consumers of the streaming APIs.

The "vendor-specific identifiers" to use depend on the semantics of the responses of the responses from the vendor,
and are tightly coupled to the specific model being used, and the Pydantic AI Model subclass implementation.

This `ModelResponsePartsManager` is used in each of the subclasses of `StreamedResponse` as a way to consolidate
event-emitting logic.
"""

from __future__ import annotations as _annotations

from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    _OUTPUT_TOOL_PART_KIND,  # pyright: ignore[reportPrivateUsage]
    Citation,
    ModelResponsePart,
    ModelResponseStreamEvent,
    NativeToolCallPart,
    PartDeltaEvent,
    PartStartEvent,
    ProviderDetailsDelta,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolPartKind,
    ToolUIVisibility,
)

from ._special_tokens import StreamRestorer
from ._text_tag_scanner import Segment, TagBody, TagEnd, TagSpec, TagStart, Text, TextTagScanner
from ._utils import generate_tool_call_id as _generate_tool_call_id

if TYPE_CHECKING:
    from .models import ModelRequestParameters
    from .tools import ToolDefinition

VendorId = Hashable
"""
Type alias for a vendor identifier, which can be any hashable type (e.g., a string, UUID, etc.)
"""


def tool_def_ui_visibility(tool_def: ToolDefinition, *, approved: bool = False) -> ToolUIVisibility | None:
    """The `ui_visibility` a call to `tool_def` is stamped with, or `None` when the tool sets none.

    A tool's own [`ui_visibility`][pydantic_ai.tools.ToolDefinition.ui_visibility], except that an external tool's
    result comes from the client and an output tool's arguments are the run's answer, so both are `'public'`, and a
    `'private'` call that needs approval, or that the user `approved`, is `'redacted'`, since the user can't approve a
    call they can't see.
    """
    if (visibility := tool_def.ui_visibility) is None:
        return None
    if tool_def.kind in ('external', 'output'):
        return 'public'
    if visibility == 'private' and (approved or tool_def.kind == 'unapproved'):
        return 'redacted'
    return visibility


def tool_part_kinds(model_request_parameters: ModelRequestParameters) -> dict[str, ToolPartKind]:
    """The `tool_kind` a call to each tool gets: a function tool's declared kind, and `'output'` for an output tool."""
    kinds = {td.name: td.tool_kind for td in model_request_parameters.function_tools if td.tool_kind is not None}
    kinds.update(output_tool_part_kinds(model_request_parameters))
    return kinds


def output_tool_part_kinds(model_request_parameters: ModelRequestParameters) -> dict[str, ToolPartKind]:
    """The `tool_kind` a call to each output tool gets: `'output'`, unless its definition declares a kind."""
    return {td.name: td.tool_kind or _OUTPUT_TOOL_PART_KIND for td in model_request_parameters.output_tools}


def ui_visibility_stamps(model_request_parameters: ModelRequestParameters) -> dict[str, ToolUIVisibility]:
    """The `ui_visibility` a call to each function or output tool is stamped with, for the tools that set one."""
    return {
        name: visibility
        for name, tool_def in model_request_parameters.tool_defs.items()
        if (visibility := tool_def_ui_visibility(tool_def)) is not None
    }


def stamp_and_type_call_part(
    part: ToolCallPart,
    tool_kind_by_name: Mapping[str, ToolPartKind],
    ui_visibility_by_name: Mapping[str, ToolUIVisibility],
) -> ToolCallPart:
    """Stamp a call with its tool's `ui_visibility`, and promote a base part to its typed subclass via `tool_kind`.

    Safe no-op for unknown tool names (model hallucinations) and for tool defs
    without a `ui_visibility` or `tool_kind`.
    """
    if part.ui_visibility is None and (visibility := ui_visibility_by_name.get(part.tool_name)) is not None:
        part = replace(part, ui_visibility=visibility)
    if part.tool_kind is None and (tool_kind := tool_kind_by_name.get(part.tool_name)) is not None:
        part = ToolCallPart.narrow_type(part, tool_kind=tool_kind)
    return part


ManagedPart = ModelResponsePart | ToolCallPartDelta
"""
A union of types that are managed by the ModelResponsePartsManager.
Because many vendors have streaming APIs that may produce not-fully-formed tool calls,
this includes ToolCallPartDelta's in addition to the more fully-formed ModelResponsePart's.
"""

PartT = TypeVar('PartT', bound=ManagedPart)


@dataclass
class _EmbeddedThinkingState:
    """What the manager keeps for a vendor ID whose text is scanned for thinking tags."""

    scanner: TextTagScanner
    part_index: int | None = None
    """The `ThinkingPart` being streamed from between the thinking tags, if one is open."""
    provider_name: str | None = None
    ignore_leading_whitespace: bool = False
    id: str | None = None
    provider_details: dict[str, Any] | None = None
    citations: list[Citation] | None = None
    """The settings of the latest delta, for the text released without one. The citations are only kept until
    some text carries them."""


@dataclass
class ModelResponsePartsManager:
    """Manages a sequence of parts that make up a model's streamed response.

    Parts are generally added and/or updated by providing deltas, which are tracked by vendor-specific IDs.
    """

    model_request_parameters: ModelRequestParameters
    """Active request context. The manager gives streamed tool call parts their tool's kind (an output
    tool's is `'output'`) and promotes them to the kind's typed subclass based on `ToolDefinition.tool_kind` — so
    `isinstance(part, ToolSearchCallPart)` is true from the first `PartStartEvent` rather
    than only after a post-stream pass — and stamps them with their tool's `ui_visibility`, so a
    UI adapter can hide a call from its first event.
    """

    special_token_restorer: StreamRestorer | None = field(default=None, init=False, repr=False, compare=False)
    """Removes the joiner from the special tokens in the response, for a model whose requests have them."""

    _parts: list[ManagedPart] = field(default_factory=list[ManagedPart], init=False)
    """A list of parts (text or tool calls) that make up the current state of the model's response."""
    _vendor_id_to_part_index: dict[VendorId, int] = field(default_factory=dict[VendorId, int], init=False)
    """Maps a vendor's "part" ID (if provided) to the index in `_parts` where that part resides."""
    _tool_call_id_to_part_index: dict[str, int] = field(
        default_factory=dict[str, int], init=False, repr=False, compare=False
    )
    """Maps a tool call's ID to the index of the first part that carried it, for deltas on an unmapped vendor ID."""
    _ambiguous_tool_call_ids: set[str] = field(default_factory=set[str], init=False, repr=False, compare=False)
    """Tool call IDs more than one part has carried, which the `tool_call_id` fallback never resolves."""
    _fallback_aliases: dict[VendorId, tuple[int, str]] = field(
        default_factory=dict[VendorId, tuple[int, str]], init=False, repr=False, compare=False
    )
    """Vendor IDs the `tool_call_id` fallback resolved, with the part index and the ID they were resolved by.

    Kept apart from `_vendor_id_to_part_index` so `handle_tool_call_part` and `handle_part` never replace a part
    through one, and checked on every use, so an alias whose part was replaced or that a delta for another call
    arrives on is dropped rather than followed.
    """
    _string_buffers: dict[int, list[str]] = field(
        default_factory=dict[int, list[str]], init=False, repr=False, compare=False
    )
    """Unmaterialized string deltas, keyed by part index."""
    _tool_kind_by_name: dict[str, ToolPartKind] = field(default_factory=dict[str, ToolPartKind], init=False, repr=False)
    """Cached `{tool_name: tool_kind}` for the function and output tools, built at construction time."""
    _ui_visibility_by_name: dict[str, ToolUIVisibility] = field(
        default_factory=dict[str, ToolUIVisibility], init=False, repr=False
    )
    """Cached `ui_visibility_stamps(model_request_parameters)`, built at construction time."""

    _embedded_thinking: dict[VendorId | None, _EmbeddedThinkingState] = field(
        default_factory=dict[VendorId | None, _EmbeddedThinkingState], init=False, repr=False, compare=False
    )
    """The thinking-tag scanners of the vendor IDs that have text with `thinking_tags`, which hold back text that may
    be the start of a tag."""
    _holding_thinking: dict[VendorId | None, _EmbeddedThinkingState] = field(
        default_factory=dict[VendorId | None, _EmbeddedThinkingState], init=False, repr=False, compare=False
    )
    """The entries of `_embedded_thinking` whose scanner holds text back, so releasing it on every delta doesn't
    walk the scanners of all the response's text parts."""

    def __post_init__(self) -> None:
        self._tool_kind_by_name = tool_part_kinds(self.model_request_parameters)
        self._ui_visibility_by_name = ui_visibility_stamps(self.model_request_parameters)

    def __repr__(self) -> str:
        return (
            f'{type(self).__qualname__}('
            f'model_request_parameters={self.model_request_parameters!r}, '
            f'_parts={self._materialized_parts()!r}, '
            f'_vendor_id_to_part_index={self._vendor_id_to_part_index!r})'
        )

    def __eq__(self, other: object) -> bool:
        if other.__class__ is self.__class__:
            assert isinstance(other, ModelResponsePartsManager)
            return (
                self.model_request_parameters,
                self._materialized_parts(),
                self._vendor_id_to_part_index,
                self._tool_kind_by_name,
            ) == (
                other.model_request_parameters,
                other._materialized_parts(),
                other._vendor_id_to_part_index,
                other._tool_kind_by_name,
            )
        return NotImplemented

    def _stamp_and_type(self, part: ToolCallPart) -> ToolCallPart:
        """Stamp a call with its tool's `ui_visibility`, and promote a base part to its typed subclass via `tool_kind`."""
        return stamp_and_type_call_part(part, self._tool_kind_by_name, self._ui_visibility_by_name)

    def _stamp_and_type_after_delta(self, part: ToolCallPart, delta: ToolCallPartDelta) -> ToolCallPart:
        """`_stamp_and_type` for a call that `delta` just changed."""
        if delta.tool_name_delta:
            # A name streamed in pieces can first match another tool, whose stamp the grown name mustn't keep:
            # stamp it again from the tool it names now. The output kind is only ever inferred, so it's redone too.
            output_kind = part.tool_kind == _OUTPUT_TOOL_PART_KIND
            part = replace(part, ui_visibility=None, tool_kind=None if output_kind else part.tool_kind)
        return self._stamp_and_type(part)

    def get_parts(self) -> list[ModelResponsePart]:
        """Return only model response parts that are complete (i.e., not ToolCallPartDelta's).

        Returns:
            A list of ModelResponsePart objects. ToolCallPartDelta objects are excluded.
        """
        for part_index in tuple(self._string_buffers):
            if not isinstance(self._parts[part_index], ToolCallPartDelta):
                self._materialize_and_cache_part(part_index)
        restorer = self.special_token_restorer
        if restorer is None:
            return [p for p in self._parts if not isinstance(p, ToolCallPartDelta)]
        return [
            restorer.restore_part_so_far(index, p)
            for index, p in enumerate(self._parts)
            if not isinstance(p, ToolCallPartDelta)
        ]

    def get_part(self, index: int) -> ManagedPart:
        """Return the part its `PartStartEvent` gave `index`, restored as `get_parts()` restores it.

        `index` counts a tool call that has no name yet, which `get_parts()` leaves out: this returns one as its
        `ToolCallPartDelta`.
        """
        part = self._materialize_and_cache_part(index)
        if self.special_token_restorer is None:
            return part
        return self.special_token_restorer.restore_part_so_far(index, part)

    def get_part_by_vendor_id(self, vendor_id: VendorId) -> ManagedPart | None:
        """Return a part by its vendor ID.

        Args:
            vendor_id: The vendor-specific ID of the part.

        Returns:
            The part corresponding to the vendor ID, or None if not found.
        """
        part_index = self._vendor_id_to_part_index.get(vendor_id)
        if part_index is not None:
            return self._materialize_and_cache_part(part_index)
        return None

    def handle_text_delta(
        self,
        *,
        vendor_part_id: VendorId | None,
        content: str,
        id: str | None = None,
        provider_name: str | None = None,
        provider_details: dict[str, Any] | None = None,
        citations: list[Citation] | None = None,
        thinking_tags: tuple[str, str] | None = None,
        ignore_leading_whitespace: bool = False,
    ) -> Iterator[ModelResponseStreamEvent]:
        """Handle incoming text content, creating or updating a TextPart in the manager as appropriate.

        When `vendor_part_id` is None, the latest part is updated if it exists and is a TextPart;
        otherwise, a new TextPart is created. When a non-None ID is specified, the TextPart corresponding
        to that vendor ID is either created or updated.

        Args:
            vendor_part_id: The ID the vendor uses to identify this piece
                of text. If None, a new part will be created unless the latest part is already
                a TextPart.
            content: The text content to append to the appropriate TextPart.
            id: An optional id for the text part.
            provider_name: An optional provider name for the text part.
            provider_details: An optional dictionary of provider-specific details for the text part.
            citations: Citations to attach to the text part.
            thinking_tags: If provided, will handle content between the thinking tags as thinking parts. The tags
                are only recognized at the start of a text part (after any whitespace), as `<think>` further into the
                text may be an example in code. They are found however the stream is chunked, so when split across deltas
                the text that may be the start of a tag is held back until the next delta (or `flush_text_tags`).
            ignore_leading_whitespace: If True, will ignore leading whitespace in the content.

        Yields:
            The events for the text, and for each thinking part it contains: usually a `PartStartEvent` if a new part
            was created or a `PartDeltaEvent` if an existing part was updated, but none if no event should be emitted
            (e.g., the first text part was all whitespace, or the text is held back).

        Raises:
            UnexpectedModelBehavior: If attempting to apply text content to a part that is not a TextPart.
        """
        # Text held back for another vendor ID came first, so it's released before this delta's text is added.
        yield from self.release_held_text(keep=(vendor_part_id,))
        # Once empty-start thinking has begun, a new vendor ID (e.g. after a tool call) resumes plain text.
        empty_open_already_started = (
            thinking_tags is not None
            and not thinking_tags[0]
            and vendor_part_id not in self._embedded_thinking
            and any(not existing.scanner.awaiting_empty_open for existing in self._embedded_thinking.values())
        )
        if thinking_tags is None or empty_open_already_started:
            yield from self._handle_plain_text_delta(
                vendor_part_id, content, id, provider_name, provider_details, citations, ignore_leading_whitespace
            )
            return

        state = self._embedded_thinking.get(vendor_part_id)
        if state is None:
            state = self._embedded_thinking[vendor_part_id] = _EmbeddedThinkingState(
                TextTagScanner([TagSpec.literal(*thinking_tags, start_only=True)])
            )
        elif (
            thinking_tags[0]
            and state.scanner.streaming_spec is None
            and not state.scanner.holding
            and self._existing_text_part(vendor_part_id) is None
        ):
            # This text starts a new part (say after a tool call), where the thinking tags are recognized again.
            # Nothing is held back or open, so flushing only resets the scanner to the start of the text.
            state.scanner.flush()
        state.provider_name = provider_name
        state.ignore_leading_whitespace = ignore_leading_whitespace
        state.id = id
        state.provider_details = provider_details
        segments: list[Segment] = state.scanner.feed(content)
        if state.scanner.holding:
            self._holding_thinking[vendor_part_id] = state
        else:
            self._holding_thinking.pop(vendor_part_id, None)
        if (
            not content
            and not state.scanner.awaiting_empty_open
            and (state.scanner.streaming_spec is not None or not state.scanner.holding)
        ):
            # A delta without text still carries metadata, which goes to the part the text would have been part of.
            segments = [TagBody(spec, '') if (spec := state.scanner.streaming_spec) else Text('')]
        # The citations are for the text of this delta, wherever it ends up: released now or held back.
        state.citations = None if any(isinstance(segment, Text) for segment in segments) else citations
        yield from self._handle_embedded_thinking_segments(
            vendor_part_id,
            state,
            segments,
            id=id,
            provider_name=provider_name,
            provider_details=provider_details,
            citations=citations,
        )

    def flush_text_tags(self) -> Iterator[ModelResponseStreamEvent]:
        """Release the text that `handle_text_delta` held back in case it was the start of a thinking tag.

        Call this when the response has ended, so no more text is coming. A thinking part that is still open ends here.
        """
        for vendor_part_id, state in tuple(self._embedded_thinking.items()):
            yield from self._flush_embedded_thinking(vendor_part_id, state, end_tag=True)

    def release_held_text(self, *, keep: tuple[VendorId | None, ...] = ()) -> Iterator[ModelResponseStreamEvent]:
        """Release held-back text, as it can't be the start of a tag once another part has started.

        `handle_text_delta`, `handle_thinking_delta` and `handle_tool_call_delta_events` call this themselves.
        `handle_part`, `handle_tool_call_part` and `handle_tool_call_delta` return a single event and don't, so call
        it first when one of them may run while text is held back. Call it first for any handler when the vendor ID
        you pass depends on the parts the released text starts.

        Args:
            keep: The vendor IDs whose text stays held back, as the part that started is theirs.
        """
        for vendor_part_id, state in tuple(self._holding_thinking.items()):
            if vendor_part_id not in keep:
                yield from self._flush_embedded_thinking(vendor_part_id, state, end_tag=False)

    def _flush_embedded_thinking(
        self, vendor_part_id: VendorId | None, state: _EmbeddedThinkingState, *, end_tag: bool
    ) -> Iterator[ModelResponseStreamEvent]:
        segments = state.scanner.flush(end_tag=end_tag)
        self._holding_thinking.pop(vendor_part_id, None)
        yield from self._handle_embedded_thinking_segments(
            vendor_part_id,
            state,
            segments,
            id=state.id,
            provider_name=state.provider_name,
            provider_details=state.provider_details,
            citations=state.citations,
        )
        state.citations = None

    def _handle_embedded_thinking_segments(
        self,
        vendor_part_id: VendorId | None,
        state: _EmbeddedThinkingState,
        segments: list[Segment],
        *,
        id: str | None = None,
        provider_name: str | None = None,
        provider_details: dict[str, Any] | None = None,
        citations: list[Citation] | None = None,
    ) -> Iterator[ModelResponseStreamEvent]:
        """Turn the segments the thinking-tag scanner found into text and thinking part events."""
        for segment in segments:
            if isinstance(segment, Text):
                yield from self._handle_plain_text_delta(
                    vendor_part_id,
                    segment.text,
                    id,
                    provider_name,
                    provider_details,
                    citations,
                    state.ignore_leading_whitespace,
                )
                citations = None
            elif isinstance(segment, TagStart):
                event = self._handle_embedded_thinking_start(vendor_part_id, provider_name, provider_details)
                state.part_index = event.index
                yield event
            elif isinstance(segment, TagBody):
                assert state.part_index is not None
                existing_part = self._parts[state.part_index]
                assert isinstance(existing_part, ThinkingPart)
                yield from self._handle_embedded_thinking_content(
                    existing_part, state.part_index, segment.text, provider_name, provider_details
                )
            else:
                assert isinstance(segment, TagEnd)
                # When we see the thinking end tag, we're done with the thinking part and the next text delta will need a new part
                self._handle_embedded_thinking_end(vendor_part_id)
                state.part_index = None

    def _existing_text_part(self, vendor_part_id: VendorId | None) -> tuple[TextPart, int] | None:
        """The `TextPart` that text for `vendor_part_id` is appended to, if there is one."""
        if vendor_part_id is None:
            # If the vendor_part_id is None, check if the latest part is a TextPart to update
            return self._latest_part_if_of_type(TextPart)
        # Otherwise, attempt to look up an existing TextPart by vendor_part_id
        part_index = self._vendor_id_to_part_index.get(vendor_part_id)
        if part_index is None:
            return None
        existing_part = self._parts[part_index]
        if isinstance(existing_part, TextPart):
            return existing_part, part_index
        existing_part = self._materialize_and_cache_part(part_index)
        raise UnexpectedModelBehavior(f'Cannot apply a text delta to {existing_part=}')

    def _handle_plain_text_delta(
        self,
        vendor_part_id: VendorId | None,
        content: str,
        id: str | None,
        provider_name: str | None,
        provider_details: dict[str, Any] | None,
        citations: list[Citation] | None,
        ignore_leading_whitespace: bool,
    ) -> Iterator[ModelResponseStreamEvent]:
        """Append text to the `TextPart` of `vendor_part_id`, creating it if there is none yet."""
        existing_text_part_and_index = self._existing_text_part(vendor_part_id)

        if existing_text_part_and_index is None:
            # This is a workaround for models that emit `<think>\n</think>\n\n` or an empty text part ahead of tool calls (e.g. Ollama + Qwen3),
            # which we don't want to end up treating as a final result when using `run_stream` with `str` a valid `output_type`.
            if ignore_leading_whitespace and (len(content) == 0 or content.isspace()):
                return

            # There is no existing text part that should be updated, so create a new one
            part = TextPart(
                content=content,
                id=id,
                provider_name=provider_name,
                provider_details=provider_details,
                citations=citations,
            )
            new_part_index = self._append_part(part, vendor_part_id)
            yield PartStartEvent(index=new_part_index, part=part)
        else:
            # Update the existing TextPart with the new content delta
            existing_text_part, part_index = existing_text_part_and_index

            part_delta = TextPartDelta(
                content_delta=content,
                provider_name=self._resolve_provider_name(existing_text_part, provider_name),
                provider_details=provider_details,
                citations_delta=citations,
            )
            updated_part = self._apply_metadata_or_copy_provider_details(
                existing_text_part, part_delta, apply_metadata=_text_delta_needs_apply(existing_text_part, part_delta)
            )
            if content:
                self._buffer_string_delta(part_index, existing_text_part.content, content)
            self._parts[part_index] = updated_part
            yield PartDeltaEvent(index=part_index, delta=part_delta)

    def handle_thinking_delta(
        self,
        *,
        vendor_part_id: Hashable | None,
        content: str | None = None,
        id: str | None = None,
        signature: str | None = None,
        provider_name: str | None = None,
        provider_details: ProviderDetailsDelta = None,
    ) -> Iterator[ModelResponseStreamEvent]:
        """Handle incoming thinking content, creating or updating a ThinkingPart in the manager as appropriate.

        When `vendor_part_id` is None, the latest part is updated if it exists and is a ThinkingPart;
        otherwise, a new ThinkingPart is created. When a non-None ID is specified, the ThinkingPart corresponding
        to that vendor ID is either created or updated.

        Args:
            vendor_part_id: The ID the vendor uses to identify this piece
                of thinking. If None, a new part will be created unless the latest part is already
                a ThinkingPart.
            content: The thinking content to append to the appropriate ThinkingPart.
            id: An optional id for the thinking part.
            signature: An optional signature for the thinking content.
            provider_name: An optional provider name for the thinking part.
            provider_details: Either a dict of provider-specific details, or a callable that takes
                the existing part's `provider_details` and returns the updated details. Callables
                allow provider-specific update logic without the parts manager knowing the details.

        Yields:
            A `PartStartEvent` if a new part was created, or a `PartDeltaEvent` if an existing part was updated.

        Raises:
            UnexpectedModelBehavior: If attempting to apply a thinking delta to a part that is not a ThinkingPart.
        """
        yield from self.release_held_text()
        existing_thinking_part_and_index: tuple[ThinkingPart, int] | None = None

        if vendor_part_id is None:
            # If the vendor_part_id is None, check if the latest part is a ThinkingPart to update
            existing_thinking_part_and_index = self._latest_part_if_of_type(ThinkingPart)
        else:
            # Otherwise, attempt to look up an existing ThinkingPart by vendor_part_id
            part_index = self._vendor_id_to_part_index.get(vendor_part_id)
            if part_index is not None:
                existing_part = self._parts[part_index]
                if not isinstance(existing_part, ThinkingPart):
                    existing_part = self._materialize_and_cache_part(part_index)
                    raise UnexpectedModelBehavior(f'Cannot apply a thinking delta to {existing_part=}')
                existing_thinking_part_and_index = existing_part, part_index

        if existing_thinking_part_and_index is None:
            if content is not None or signature is not None or provider_details is not None:
                # There is no existing thinking part that should be updated, so create a new one
                # Resolve provider_details if it's a callback (with None since there's no existing part)
                resolved_details: dict[str, Any] | None
                resolved_details = provider_details(None) if callable(provider_details) else provider_details
                part = ThinkingPart(
                    content=content or '',
                    id=id,
                    signature=signature,
                    provider_name=provider_name,
                    provider_details=resolved_details,
                )
                new_part_index = self._append_part(part, vendor_part_id)
                yield PartStartEvent(index=new_part_index, part=part)
            else:
                raise UnexpectedModelBehavior(
                    'Cannot create a ThinkingPart with no content, signature, or provider_details'
                )
        else:
            existing_thinking_part, part_index = existing_thinking_part_and_index

            # Skip if nothing to update
            if content is None and signature is None and provider_name is None and provider_details is None:
                return

            part_delta = ThinkingPartDelta(
                content_delta=content,
                signature_delta=signature,
                provider_name=self._resolve_provider_name(existing_thinking_part, provider_name),
                provider_details=provider_details,
            )
            apply_metadata = (
                signature is not None
                or part_delta.provider_name is not None
                or provider_details is not None
                or existing_thinking_part.provider_details == {}
            )
            if apply_metadata and callable(provider_details):
                buffer = self._string_buffers.get(part_index)
                buffer_length = len(buffer) if buffer is not None else 0
                resolved_details = provider_details(existing_thinking_part.provider_details)
                metadata_delta = replace(part_delta, content_delta=None, provider_details=resolved_details)
                updated_part = metadata_delta.apply(existing_thinking_part)
                if buffer is None:
                    self._string_buffers.pop(part_index, None)
                else:
                    del buffer[buffer_length:]
                    self._string_buffers[part_index] = buffer
            else:
                updated_part = self._apply_metadata_or_copy_provider_details(
                    existing_thinking_part, part_delta, apply_metadata=apply_metadata
                )
            if content:
                self._buffer_string_delta(part_index, updated_part.content, content)
            self._parts[part_index] = updated_part
            yield PartDeltaEvent(index=part_index, delta=part_delta)

    def handle_tool_call_delta(
        self,
        *,
        vendor_part_id: Hashable | None,
        tool_name: str | None = None,
        args: str | dict[str, Any] | None = None,
        tool_call_id: str | None = None,
        provider_name: str | None = None,
        provider_details: dict[str, Any] | None = None,
    ) -> ModelResponseStreamEvent | None:
        """Handle or update a tool call, creating or updating a `ToolCallPart`, `NativeToolCallPart`, or `ToolCallPartDelta`.

        Managed items remain as `ToolCallPartDelta`s until they have at least a tool_name, at which
        point they are upgraded to `ToolCallPart`s.

        If `vendor_part_id` is None, updates the latest matching ToolCallPart (or ToolCallPartDelta)
        if any. Otherwise, a new part (or delta) may be created.

        A streamed response's `_get_event_iterator` can use `handle_tool_call_delta_events` instead, which yields
        the event, so there is no `None` to check.

        Args:
            vendor_part_id: The ID the vendor uses for this tool call.
                If None, the latest matching tool call may be updated.
            tool_name: The name of the tool. If None, the manager does not enforce
                a name match when `vendor_part_id` is None.
            args: Arguments for the tool call, either as a string, a dictionary of key-value pairs, or None.
            tool_call_id: An optional string representing an identifier for this tool call.
            provider_name: An optional provider name for the tool call part.
            provider_details: An optional dictionary of provider-specific details for the tool call part.

        Returns:
            - A `PartStartEvent` if a new ToolCallPart or NativeToolCallPart is created.
            - A `PartDeltaEvent` if an existing part is updated.
            - `None` if no new event is emitted (e.g., the part is still incomplete).

        Raises:
            UnexpectedModelBehavior: If attempting to apply a tool call delta to a part that is not
                a ToolCallPart, NativeToolCallPart, or ToolCallPartDelta.
        """
        existing_matching_part_and_index: tuple[ToolCallPartDelta | ToolCallPart | NativeToolCallPart, int] | None = (
            None
        )

        if vendor_part_id is None:
            # vendor_part_id is None, so check if the latest part is a matching tool call or delta to update
            # When the vendor_part_id is None, if the tool_name is _not_ None, assume this should be a new part rather
            # than a delta on an existing one. We can change this behavior in the future if necessary for some model.
            if tool_name is None:
                existing_matching_part_and_index = self._latest_part_if_of_type(
                    ToolCallPart, NativeToolCallPart, ToolCallPartDelta
                )
        else:
            # vendor_part_id is provided, so look up the corresponding part or delta. An args delta can
            # arrive under an index the manager never saw (a second choice entry, or a provider that
            # re-indexes a call mid-stream), so fall back to the `tool_call_id` the delta carries.
            # Without the fallback the args would land on an orphan `ToolCallPartDelta` that
            # `get_parts()` excludes, and the call would silently keep empty args.
            part_index = self._part_index_for_delta(vendor_part_id, tool_name, tool_call_id)
            if part_index is not None:
                existing_part = self._parts[part_index]
                if not isinstance(existing_part, ToolCallPartDelta | ToolCallPart | NativeToolCallPart):
                    existing_part = self._materialize_and_cache_part(part_index)
                    raise UnexpectedModelBehavior(f'Cannot apply a tool call delta to {existing_part=}')
                existing_matching_part_and_index = existing_part, part_index

        if existing_matching_part_and_index is None:
            # No matching part/delta was found, so create a new ToolCallPartDelta (or ToolCallPart if fully formed)
            delta = ToolCallPartDelta(
                tool_name_delta=tool_name,
                args_delta=args,
                tool_call_id=tool_call_id,
                provider_name=provider_name,
                provider_details=provider_details,
            )
            part = delta.as_part() or delta
            if isinstance(part, ToolCallPart):
                part = self._stamp_and_type(part)
            new_part_index = self._append_part(part, vendor_part_id)
            # Only emit a PartStartEvent if we have enough information to produce a full ToolCallPart
            if isinstance(part, ToolCallPart | NativeToolCallPart):
                return PartStartEvent(index=new_part_index, part=part)
        else:
            # Update the existing part or delta with the new information
            existing_part, part_index = existing_matching_part_and_index
            delta = ToolCallPartDelta(
                tool_name_delta=tool_name,
                args_delta=args,
                tool_call_id=tool_call_id,
                provider_name=self._resolve_provider_name(existing_part, provider_name),
                provider_details=provider_details,
            )
            buffer = self._string_buffers.get(part_index)
            buffer_length = len(buffer) if buffer is not None else 0
            try:
                updated_part = self._apply_tool_call_delta(part_index, existing_part, delta)
                if isinstance(updated_part, ToolCallPart):
                    updated_part = self._stamp_and_type_after_delta(updated_part, delta)
            except Exception:
                self._parts[part_index] = existing_part
                if buffer is None:
                    self._string_buffers.pop(part_index, None)
                else:
                    del buffer[buffer_length:]
                    self._string_buffers[part_index] = buffer
                raise
            self._unindex_tool_call_id(part_index, existing_part)
            self._parts[part_index] = updated_part
            self._index_tool_call_id(part_index, updated_part)
            if isinstance(updated_part, ToolCallPart | NativeToolCallPart):
                if isinstance(existing_part, ToolCallPartDelta):
                    # We just upgraded a delta to a full part, so emit a PartStartEvent
                    return PartStartEvent(index=part_index, part=updated_part)
                else:
                    # We updated an existing part, so emit a PartDeltaEvent
                    if updated_part.tool_call_id and not delta.tool_call_id:
                        delta = replace(delta, tool_call_id=updated_part.tool_call_id)
                    return PartDeltaEvent(index=part_index, delta=delta)

    def handle_tool_call_delta_events(
        self,
        *,
        vendor_part_id: Hashable | None,
        tool_name: str | None = None,
        args: str | dict[str, Any] | None = None,
        tool_call_id: str | None = None,
        provider_name: str | None = None,
        provider_details: dict[str, Any] | None = None,
    ) -> Iterator[ModelResponseStreamEvent]:
        """Handle or update a tool call like `handle_tool_call_delta`, yielding its event instead of returning it.

        A streamed response forwards these events the way it forwards those of `handle_text_delta` and
        `handle_thinking_delta`, with no `None` check.

        Args:
            vendor_part_id: The ID the vendor uses for this tool call.
                If None, the latest matching tool call may be updated.
            tool_name: The name of the tool. If None, the manager does not enforce
                a name match when `vendor_part_id` is None.
            args: Arguments for the tool call, either as a string, a dictionary of key-value pairs, or None.
            tool_call_id: An optional string representing an identifier for this tool call.
            provider_name: An optional provider name for the tool call part.
            provider_details: An optional dictionary of provider-specific details for the tool call part.

        Yields:
            A `PartStartEvent` if a new ToolCallPart or NativeToolCallPart was created, or a `PartDeltaEvent` if an
            existing part was updated. Yields nothing while the part is still incomplete.

        Raises:
            UnexpectedModelBehavior: If attempting to apply a tool call delta to a part that is not
                a ToolCallPart, NativeToolCallPart, or ToolCallPartDelta.
        """
        yield from self.release_held_text()
        event = self.handle_tool_call_delta(
            vendor_part_id=vendor_part_id,
            tool_name=tool_name,
            args=args,
            tool_call_id=tool_call_id,
            provider_name=provider_name,
            provider_details=provider_details,
        )
        if event is not None:
            yield event

    def handle_tool_call_part(
        self,
        *,
        vendor_part_id: Hashable | None,
        tool_name: str,
        args: str | dict[str, Any] | None,
        tool_call_id: str | None = None,
        id: str | None = None,
        provider_name: str | None = None,
        provider_details: dict[str, Any] | None = None,
    ) -> ModelResponseStreamEvent:
        """Immediately create or fully-overwrite a ToolCallPart with the given information.

        This does not apply a delta; it directly sets the tool call part contents.

        Args:
            vendor_part_id: The vendor's ID for this tool call part. If not
                None and an existing part is found, that part is overwritten.
            tool_name: The name of the tool being invoked.
            args: The arguments for the tool call, either as a string, a dictionary, or None.
            tool_call_id: An optional string identifier for this tool call.
            id: An optional identifier for this tool call part.
            provider_name: An optional provider name for the tool call part.
            provider_details: An optional dictionary of provider-specific details for the tool call part.

        Returns:
            ModelResponseStreamEvent: A `PartStartEvent` indicating that a new tool call part
            has been added to the manager, or replaced an existing part.
        """
        new_part = ToolCallPart(
            tool_name=tool_name,
            args=args,
            tool_call_id=tool_call_id or _generate_tool_call_id(),
            id=id,
            provider_name=provider_name,
            provider_details=provider_details,
        )
        new_part = self._stamp_and_type(new_part)
        if vendor_part_id is None:
            # vendor_part_id is None, so we unconditionally append a new ToolCallPart to the end of the list
            new_part_index = self._append_part(new_part)
        else:
            # vendor_part_id is provided, so find and overwrite or create a new ToolCallPart.
            maybe_part_index = self._vendor_id_to_part_index.get(vendor_part_id)
            existing_part = self._parts[maybe_part_index] if maybe_part_index is not None else None
            if maybe_part_index is not None and isinstance(existing_part, ToolCallPart):
                new_part_index = maybe_part_index
                self._replace_part(new_part_index, new_part)
            else:
                new_part_index = self._append_part(new_part)
            self._vendor_id_to_part_index[vendor_part_id] = new_part_index
        return PartStartEvent(index=new_part_index, part=new_part)

    def handle_part(
        self,
        *,
        vendor_part_id: Hashable | None,
        part: ModelResponsePart,
    ) -> ModelResponseStreamEvent:
        """Create or overwrite a ModelResponsePart.

        Args:
            vendor_part_id: The vendor's ID for this tool call part. If not
                None and an existing part is found, that part is overwritten.
            part: The ModelResponsePart.

        Returns:
            ModelResponseStreamEvent: A `PartStartEvent` indicating that a new part
            has been added to the manager, or replaced an existing part.
        """
        if vendor_part_id is None:
            # vendor_part_id is None, so we unconditionally append a new part to the end of the list
            new_part_index = self._append_part(part)
        else:
            # vendor_part_id is provided, so find and overwrite or create a new part.
            maybe_part_index = self._vendor_id_to_part_index.get(vendor_part_id)
            existing_part = self._parts[maybe_part_index] if maybe_part_index is not None else None
            if maybe_part_index is not None and isinstance(existing_part, type(part)):
                new_part_index = maybe_part_index
                self._replace_part(new_part_index, part)
            else:
                new_part_index = self._append_part(part)
            self._vendor_id_to_part_index[vendor_part_id] = new_part_index
        return PartStartEvent(index=new_part_index, part=part)

    def _part_index_for_delta(
        self, vendor_part_id: VendorId, tool_name: str | None, tool_call_id: str | None
    ) -> int | None:
        """Find the part a delta belongs to, by vendor index and then, for a nameless delta, by `tool_call_id`.

        A delta that names a tool starts a new call, so it never falls back. A part found by `tool_call_id` is
        aliased to `vendor_part_id` too: after a call's first chunk, Chat Completions sends its args under the
        `index` alone, without the ID, so later chunks on that index can only be matched by it.
        """
        part_index = self._vendor_id_to_part_index.get(vendor_part_id)
        if part_index is not None or tool_name is not None:
            return part_index
        part_index = self._fallback_alias(vendor_part_id, tool_call_id)
        if part_index is None and tool_call_id is not None and tool_call_id not in self._ambiguous_tool_call_ids:
            part_index = self._tool_call_id_to_part_index.get(tool_call_id)
            if part_index is not None:
                self._fallback_aliases[vendor_part_id] = (part_index, tool_call_id)
        return part_index

    def _fallback_alias(self, vendor_part_id: VendorId, tool_call_id: str | None) -> int | None:
        """The part a fallback alias points at, if it still holds the call it was resolved by and the delta is for it."""
        alias = self._fallback_aliases.get(vendor_part_id)
        if alias is None:
            return None
        part_index, alias_id = alias
        part = self._parts[part_index]
        if (
            isinstance(part, ToolCallPartDelta | ToolCallPart | NativeToolCallPart)
            and part.tool_call_id == alias_id
            and alias_id not in self._ambiguous_tool_call_ids
            and tool_call_id in (None, alias_id)
        ):
            return part_index
        del self._fallback_aliases[vendor_part_id]
        return None

    def _index_tool_call_id(self, part_index: int, part: ManagedPart) -> None:
        """Record the part's `tool_call_id`, if it's a tool call that has one not seen before."""
        if isinstance(part, ToolCallPartDelta | ToolCallPart | NativeToolCallPart) and part.tool_call_id:
            if self._tool_call_id_to_part_index.setdefault(part.tool_call_id, part_index) != part_index:
                self._ambiguous_tool_call_ids.add(part.tool_call_id)

    def _unindex_tool_call_id(self, part_index: int, part: ManagedPart) -> None:
        """Forget the `tool_call_id` of *part*, the part at *part_index* that is about to be replaced."""
        if (
            isinstance(part, ToolCallPartDelta | ToolCallPart | NativeToolCallPart)
            and part.tool_call_id
            and self._tool_call_id_to_part_index.get(part.tool_call_id) == part_index
        ):
            del self._tool_call_id_to_part_index[part.tool_call_id]

    def _stop_tracking_vendor_id(self, vendor_part_id: VendorId | None) -> None:
        """Stop tracking a vendor_part_id (no-op if None or not tracked)."""
        if vendor_part_id is not None:  # pragma: no branch
            self._vendor_id_to_part_index.pop(vendor_part_id, None)

    def _append_part(self, part: ManagedPart, vendor_part_id: VendorId | None = None) -> int:
        """Append a part, optionally track vendor_part_id, return new index."""
        new_index = len(self._parts)
        self._parts.append(part)
        self._index_tool_call_id(new_index, part)
        if vendor_part_id is not None:
            self._vendor_id_to_part_index[vendor_part_id] = new_index
        return new_index

    def _apply_tool_call_delta(
        self,
        part_index: int,
        existing_part: ToolCallPartDelta | ToolCallPart | NativeToolCallPart,
        delta: ToolCallPartDelta,
    ) -> ToolCallPartDelta | ToolCallPart | NativeToolCallPart:
        """Apply a tool call delta while buffering string arguments."""
        args = delta.args_delta
        if not isinstance(args, str):
            should_materialize = isinstance(args, dict) or (
                isinstance(existing_part, ToolCallPartDelta) and delta.tool_name_delta is not None
            )
            if should_materialize and part_index in self._string_buffers:
                materialized_part = self._materialize_and_cache_part(part_index)
                assert isinstance(materialized_part, ToolCallPartDelta | ToolCallPart | NativeToolCallPart), (
                    f'Expected a tool call, got {materialized_part!r}'
                )
                existing_part = materialized_part
            return delta.apply(existing_part)

        if isinstance(existing_part, ToolCallPartDelta):
            return self._apply_string_delta_to_incomplete_tool_call(part_index, existing_part, delta, args)
        return self._apply_string_delta_to_tool_call(part_index, existing_part, delta, args)

    def _apply_string_delta_to_incomplete_tool_call(
        self, part_index: int, existing_part: ToolCallPartDelta, delta: ToolCallPartDelta, args: str
    ) -> ToolCallPartDelta | ToolCallPart | NativeToolCallPart:
        """Apply a buffered string delta to an incomplete tool call."""
        current_args = existing_part.args_delta
        if isinstance(current_args, dict):
            return delta.apply(existing_part)

        if delta.tool_name_delta is not None:
            materialized_part = self._materialize_and_cache_part(part_index)
            assert isinstance(materialized_part, ToolCallPartDelta), (
                f'Expected an incomplete tool call, got {materialized_part!r}'
            )
            return delta.apply(materialized_part)

        if not args and part_index not in self._string_buffers:
            return delta.apply(existing_part)

        updated_part = existing_part
        if delta.tool_call_id or delta.provider_name or delta.provider_details:
            metadata_delta = replace(delta, args_delta=None)
            updated_part = metadata_delta.apply(existing_part)
            assert isinstance(updated_part, ToolCallPartDelta), (
                f'Expected an incomplete tool call, got {updated_part!r}'
            )
        elif updated_part.provider_details is not None:
            updated_part = replace(updated_part, provider_details=updated_part.provider_details.copy())
        self._buffer_string_delta(part_index, current_args, args)
        return updated_part

    def _apply_string_delta_to_tool_call(
        self, part_index: int, existing_part: ToolCallPart | NativeToolCallPart, delta: ToolCallPartDelta, args: str
    ) -> ToolCallPart | NativeToolCallPart:
        """Apply a buffered string delta to a complete tool call."""
        current_args = existing_part.args
        if isinstance(current_args, dict):
            return delta.apply(existing_part)

        if not args and part_index not in self._string_buffers:
            return delta.apply(existing_part)

        updated_part = existing_part
        if delta.tool_name_delta or delta.tool_call_id or delta.provider_name or delta.provider_details:
            metadata_delta = replace(delta, args_delta=None)
            updated_part = metadata_delta.apply(existing_part)
        elif updated_part.provider_details is not None:
            updated_part = replace(updated_part, provider_details=updated_part.provider_details.copy())
        self._buffer_string_delta(part_index, current_args, args)
        return updated_part

    def _apply_metadata_or_copy_provider_details(
        self,
        existing_part: TextPart | ThinkingPart,
        part_delta: TextPartDelta | ThinkingPartDelta,
        *,
        apply_metadata: bool,
    ) -> TextPart | ThinkingPart:
        """Apply a metadata-only delta to `existing_part`, else defensively copy its `provider_details`.

        The content delta is reset so only provider metadata is applied; the string content is carried
        separately by the buffer. When there is no metadata to apply, `provider_details` is copied so a
        previously-emitted snapshot of the part cannot alias the manager's mutable state.
        """
        if apply_metadata:
            content_reset = '' if isinstance(part_delta, TextPartDelta) else None
            metadata_delta = replace(part_delta, content_delta=content_reset)
            return metadata_delta.apply(existing_part)
        if existing_part.provider_details:
            return replace(existing_part, provider_details=existing_part.provider_details.copy())
        return existing_part

    def _buffer_string_delta(self, part_index: int, current_value: str | None, delta: str) -> None:
        """Buffer a string append while preserving a `None`-to-empty transition.

        Invariant: `''.join(buffer)` in `_materialized_part` must equal the result of applying each
        buffered delta in turn via `TextPartDelta.apply`/`ThinkingPartDelta.apply`/`ToolCallPartDelta.apply`,
        which combine string content by plain concatenation (`part.content + delta`). This buffered
        assembly duplicates that concatenation logic from `messages.py`, and no test would catch the two
        copies diverging: if a `*Delta.apply` ever combined content by anything other than `a + b`
        (normalization, trimming, dedup), the buffered path would silently produce different output. Keep
        the two in lockstep.
        """
        if not delta:
            return
        buffer = self._string_buffers.get(part_index)
        if buffer is None:
            buffer = self._string_buffers[part_index] = [current_value or '']
        buffer.append(delta)

    def _materialized_part(self, part_index: int) -> ManagedPart:
        """Compute the materialized form of a part without mutating any buffered state."""
        part = self._parts[part_index]
        buffer = self._string_buffers.get(part_index)
        if buffer is None:
            return part

        value = ''.join(buffer)
        if isinstance(part, TextPart | ThinkingPart):
            return replace(part, content=value)
        if isinstance(part, ToolCallPartDelta):
            assert not isinstance(part.args_delta, dict), (
                'Cannot materialize string arguments onto dictionary arguments'
            )
            return replace(part, args_delta=value)
        if isinstance(part, ToolCallPart | NativeToolCallPart):
            assert not isinstance(part.args, dict), 'Cannot materialize string arguments onto dictionary arguments'
            materialized = replace(part, args=value)
            if isinstance(materialized, ToolCallPart):
                materialized = self._stamp_and_type(materialized)
            return materialized
        raise AssertionError(f'Cannot materialize string deltas for {part!r}')  # pragma: no cover

    def _materialize_and_cache_part(self, part_index: int) -> ManagedPart:
        """Materialize buffered string deltas for one part, caching the result in `_parts`."""
        part = self._materialized_part(part_index)
        if part_index in self._string_buffers:
            del self._string_buffers[part_index]
            self._parts[part_index] = part
        return part

    def _materialized_parts(self) -> list[ManagedPart]:
        """Return the fully materialized parts without mutating buffered state.

        Used by `__eq__`/`__repr__` so that reading the manager never flushes its buffers as a
        side effect.
        """
        if not self._string_buffers:
            return self._parts
        return [self._materialized_part(index) for index in range(len(self._parts))]

    def _replace_part(self, part_index: int, part: ManagedPart) -> None:
        """Fully replace a part and discard any buffered deltas."""
        self._string_buffers.pop(part_index, None)
        self._unindex_tool_call_id(part_index, self._parts[part_index])
        self._parts[part_index] = part
        self._index_tool_call_id(part_index, part)

    def _latest_part_if_of_type(self, *part_types: type[PartT]) -> tuple[PartT, int] | None:
        """Get the latest part and its index if it's an instance of the given type(s)."""
        if self._parts:
            part_index = len(self._parts) - 1
            latest_part = self._parts[part_index]
            if isinstance(latest_part, part_types):
                return latest_part, part_index
        return None

    def _handle_embedded_thinking_start(
        self, vendor_part_id: VendorId | None, provider_name: str | None, provider_details: dict[str, Any] | None
    ) -> PartStartEvent:
        """Handle <think> tag - create new ThinkingPart."""
        self._stop_tracking_vendor_id(vendor_part_id)
        part = ThinkingPart(content='', provider_name=provider_name, provider_details=provider_details)
        new_index = self._append_part(part, vendor_part_id)
        return PartStartEvent(index=new_index, part=part)

    def _handle_embedded_thinking_content(
        self,
        existing_part: ThinkingPart,
        part_index: int,
        content: str,
        provider_name: str | None,
        provider_details: dict[str, Any] | None,
    ) -> Iterator[ModelResponseStreamEvent]:
        """Handle content inside <think>...</think>."""
        part_delta = ThinkingPartDelta(
            content_delta=content,
            provider_name=self._resolve_provider_name(existing_part, provider_name),
            provider_details=provider_details,
        )
        apply_metadata = (
            part_delta.provider_name is not None
            or part_delta.provider_details is not None
            or existing_part.provider_details == {}
        )
        updated_part = self._apply_metadata_or_copy_provider_details(
            existing_part, part_delta, apply_metadata=apply_metadata
        )
        if content:
            self._buffer_string_delta(part_index, existing_part.content, content)
        self._parts[part_index] = updated_part
        yield PartDeltaEvent(index=part_index, delta=part_delta)

    def _handle_embedded_thinking_end(self, vendor_part_id: VendorId | None) -> None:
        """Handle </think> tag - stop tracking so next delta creates new part."""
        self._stop_tracking_vendor_id(vendor_part_id)

    def _resolve_provider_name(
        self, existing_part: ModelResponsePart | ToolCallPartDelta, provider_name: str | None
    ) -> str | None:
        """Return the provider name if it has not been set on previous parts."""
        if existing_part.provider_name is None or provider_name != existing_part.provider_name:
            return provider_name
        return None

    def apply_event(self, event: ModelResponseStreamEvent) -> None:
        """Apply a replayed stream event to the managed parts, so `get_parts()` reflects it."""
        if isinstance(event, PartStartEvent):
            # A shallow copy, so assigning to the event part's fields doesn't change the managed part.
            self.handle_part(vendor_part_id=event.index, part=replace(event.part))
        elif isinstance(event, PartDeltaEvent):
            part_index = self._vendor_id_to_part_index.get(event.index)
            part = self._parts[part_index] if part_index is not None else None
            delta = event.delta
            if part_index is not None and type(part) is TextPart and type(delta) is TextPartDelta:
                # Keep replay snapshots independent while buffering their text.
                updated_part = self._apply_metadata_or_copy_provider_details(
                    part, delta, apply_metadata=_text_delta_needs_apply(part, delta)
                )
                self._buffer_string_delta(part_index, part.content, delta.content_delta)
                self._parts[part_index] = updated_part
                return

            part = self.get_part_by_vendor_id(event.index)
            assert part is not None
            assert not isinstance(part, ToolCallPartDelta)
            self.handle_part(vendor_part_id=event.index, part=event.delta.apply(part))


def _text_delta_needs_apply(part: TextPart, delta: TextPartDelta) -> bool:
    """Whether `delta` must be applied to `part`, rather than only buffering its content.

    That's when the delta carries metadata, or when `part.provider_details` is `{}`, which applying turns into `None`.
    """
    return (
        delta.provider_name is not None
        or delta.provider_details is not None
        or delta.citations_delta is not None
        or part.provider_details == {}
    )
