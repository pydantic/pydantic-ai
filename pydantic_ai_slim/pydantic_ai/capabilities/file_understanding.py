from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import KW_ONLY, dataclass, replace
from typing import TYPE_CHECKING, TypeGuard, TypeVar

from pydantic_ai._file_descriptions import FRAMEWORK_METADATA_KEY, NAMESPACE_KEY, file_identity, own_namespace, str_dict
from pydantic_ai._file_input import SendableFile, inferred_media_type, unsupported_file_input
from pydantic_ai._usage_reservations import reserved_usage_limits
from pydantic_ai._utils import format_inlined_text_file, gather, is_str_dict, is_text_like_media_type
from pydantic_ai.messages import (
    BinaryContent,
    DocumentUrl,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import (
    KnownModelName,
    Model,
    _open_request_download_budget,  # pyright: ignore[reportPrivateUsage]
    download_item,
)
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.usage import RequestUsage, RunUsage

from ._internal_agent import parent_egress, parent_instrumentation
from .abstract import AbstractCapability
from .durable_operation import durable_operation

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext, ModelRequestParameters

_T = TypeVar('_T')

_DEFAULT_INSTRUCTIONS = (
    'Describe this file in detail, so that someone who cannot see it can answer questions about it. '
    'Reply with the description only.'
)


@dataclass
class FileUnderstanding(AbstractCapability[AgentDepsT]):
    """Describe the files the agent's model cannot read, with a model that can.

    Before each attempt at a request, every image, document, audio file or video in a user prompt or a tool
    result that the [`ModelProfile`][pydantic_ai.profiles.ModelProfile] of the model serving that attempt says
    it does not accept is replaced by a text description of it, written by `fallback_subagent_model`. The model
    sees the description in the file's place; files it accepts are sent as they are. With
    [`ModelFallback`][pydantic_ai.capabilities.ModelFallback], each candidate is judged by its own profile, so
    one that reads the file gets it and only one that can't gets the description. Without this capability, a
    file a tool returned that the model cannot read is replaced by a note saying so instead.

    ```python
    from pydantic_ai import Agent, DocumentUrl
    from pydantic_ai.capabilities import FileUnderstanding

    agent = Agent(
        'typesafe:jev-latest',
        output_type=bool,
        instructions='Is this document about animals?',
        capabilities=[FileUnderstanding(fallback_subagent_model='openai:gpt-5.6-sol')],
    )
    result = agent.run_sync([DocumentUrl('https://example.com/whatever.pdf')])
    ```

    A text-like document (plain text, CSV, JSON, XML, YAML) is not described but inlined as it is, the way models
    that read text files do. A provider file reference ([`UploadedFile`][pydantic_ai.messages.UploadedFile]) is left alone.

    A file is described once per conversation. A file given by URL is identified by its URL, and bytes by their
    content and media type. The description is recorded in the message history, under the framework's reserved
    `__pydantic_ai__` namespace in the [`metadata`][pydantic_ai.messages.ModelRequest.metadata] of the request
    that holds the file (which is not sent to the model), and later requests use that text instead of describing
    the file again. The downloaded text of a text document given by URL is recorded the same way, so it is not
    downloaded again. A turn that continues from `message_history`, another worker serving the next turn, and a
    durable run replaying its history all see the same description, so earlier requests keep the same content and
    the describer is not paid for twice. The UI adapters leave that namespace out of the history they send to a
    client, and [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] drops it from history a client sends
    back, so a conversation whose history the client holds describes the file again each turn, and a new
    description can differ, which changes earlier requests and costs the cached prefix.

    The distinct files a request needs described are described concurrently, while the text documents given by URL
    are downloaded one after another. These downloads and the ones the describing requests make share one total of
    500 MiB per request, one download at a time (under a durable engine that runs each operation from its serialized
    inputs, such as Temporal, only the 50 MiB per-file limit applies). Each describing call is a run of its own, but
    its requests, tokens and cost are added to the agent run's [usage][pydantic_ai.usage.RunUsage], and the run's
    [usage limits][pydantic_ai.usage.UsageLimits] apply to it: the request limit is checked before any is sent, as if
    the describing requests were the run's next ones, and the token and cost limits as each file is described. With
    `count_tokens_before_request`, a describing model that can't count tokens is used without the count.
    """

    fallback_subagent_model: Model | KnownModelName | str
    """The model of the subagent that describes the files, with its provider: `'openai:gpt-5.6-sol'`, or a `Model`.

    Named like `ImageGeneration` and `XSearch`'s `fallback_subagent_model`: a separate agent run, not a
    replacement for the agent's model.
    """

    _: KW_ONLY

    instructions: str | None = None
    """What to write about each file. The default asks for a description someone who cannot see the file could answer questions from."""

    id: str | None = 'file_understanding'
    """One-off: an agent describes files one way, so the id is fixed by default.

    Two of them resolve to one via [`combine`][pydantic_ai.capabilities.AbstractCapability.combine],
    which keeps the last. Pass a distinct `id` to keep both, or `id=None` for derived ids.
    """

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Describe the files the model serving this attempt can't read, and send the descriptions in their place.

        Each attempt is judged by its own model, so with `ModelFallback` a candidate that reads a file gets the file
        and only one that can't gets its description.
        """
        try:
            profile = request_context.model.profile
        except NotImplementedError:
            # A `FallbackModel` has no profile of its own; which of its models answers is not known.
            return request_context

        # Every file is found first, so the distinct ones can be described at once rather than one after another.
        recorded = self._recorded_descriptions([*ctx.messages, *request_context.messages])
        found = _split_unaccepted_files(request_context.messages, profile, recorded)
        if found is None:
            return request_context
        descriptions, pending = found

        if pending:
            await self._describe_pending(ctx, pending, descriptions)
            new = {identity: descriptions[identity] for identity in pending}
            # Through `ctx.messages`, which persists, unlike `request_context`: a description depends on the file and
            # `instructions`, not on the attempt, so a later attempt, request or turn reuses it.
            self._record(ctx.messages, new)

        messages = [_substitute(message, profile, descriptions) for message in request_context.messages]
        return replace(request_context, messages=messages)

    @property
    def _metadata_key(self) -> str:
        """This capability's key in its `metadata` namespace: one per `id`, as instructions can differ."""
        return self.id or 'default'

    def _recorded_descriptions(self, messages: list[ModelMessage]) -> dict[str, str]:
        """The descriptions recorded in `messages`, by file identity."""
        recorded: dict[str, str] = {}
        for message in messages:
            if isinstance(message, ModelRequest) and message.metadata:
                recorded.update(str_dict(own_namespace(message.metadata).get(self._metadata_key)))
        return recorded

    def _record(self, history: list[ModelMessage], described: dict[str, str]) -> None:
        """Record `described` in the run's history, on the request that holds each file.

        `RunContext.messages` is the run's persistent history, so this is what the next request, the next turn
        and a replay read back. A file that is only in this request's messages, not in the history (a history
        processor can add one), is recorded on the latest request instead.
        """
        requests = [i for i, message in enumerate(history) if isinstance(message, ModelRequest)]
        if not requests:
            return
        by_index: dict[int, dict[str, str]] = {}
        for identity, description in described.items():
            holder = next((i for i in requests if identity in _identities(history[i])), requests[-1])
            by_index.setdefault(holder, {})[identity] = description
        for index, new in by_index.items():
            message = history[index]
            assert isinstance(message, ModelRequest)
            metadata = message.metadata or {}
            framework = metadata.get(FRAMEWORK_METADATA_KEY)
            framework = framework if is_str_dict(framework) else {}
            own = own_namespace(metadata)
            own = {**own, self._metadata_key: {**str_dict(own.get(self._metadata_key)), **new}}
            # Other framework keys and the application's own keys are kept as they are.
            metadata = {**metadata, FRAMEWORK_METADATA_KEY: {**framework, NAMESPACE_KEY: own}}
            # A new message rather than a changed one, since the caller's `message_history` may hold this object.
            history[index] = replace(message, metadata=metadata)

    async def _describe_pending(
        self, ctx: RunContext[AgentDepsT], pending: dict[str, SendableFile], descriptions: dict[str, str]
    ) -> None:
        """Describe the `pending` files at once into `descriptions`, adding what that costs to the run."""
        if (usage_limits := ctx.usage_limits) is not None:
            # The run checked its limits for this step's request before this hook, so the describing requests go
            # in front of it: a limit without room for all of them and the request itself stops the run before
            # any is sent.
            requests = sum(1 for item in pending.values() if _text_media_type(item) is None)
            if requests:
                usage_limits.check_before_request(ctx.usage + RunUsage(requests=requests))

        # One total for the text documents and every file the describing runs' requests download, one download at a
        # time. The model request this hook prepares opens another for the files it downloads. A durable engine that
        # runs each operation from its serialized inputs, such as Temporal, runs `_describe` where this total doesn't
        # reach, so each download there has the per-file limit only.
        with _open_request_download_budget(shared=True):
            results = await gather(*(self._describe(ctx, item) for item in pending.values()))
        for identity, (description, usage) in zip(pending, results):
            # usage-attribution: ok, the run's total only; the describing run's own span reports these requests
            ctx.usage.incr(usage)
            descriptions[identity] = description

    @durable_operation(name='describe')
    async def _describe(self, ctx: RunContext[AgentDepsT], item: SendableFile) -> tuple[str, RunUsage]:
        """The file as text, with the usage it cost.

        A text-like document is its own content, at no cost; anything else is described by `fallback_subagent_model`. The
        describing run counts on the run's own usage in place, and returns none. Inside a durable unit it counts on
        a copy and returns the difference for the caller to add: the unit's recorded result is what carries it back,
        and parallel descriptions on one counter would record each other's.
        """
        from pydantic_ai.agent import Agent

        if isinstance(item, DocumentUrl) and _text_media_type(item) is not None:
            return (await download_item(item, data_format='text'))['data'], RunUsage()

        capabilities: list[AbstractCapability[object]] = [*parent_instrumentation(ctx), *parent_egress(ctx)]
        if ctx.usage_limits is not None and ctx.usage_limits.count_tokens_before_request:
            capabilities.append(_CountTokensIfSupported())
        agent: Agent[object, str] = Agent(
            self.fallback_subagent_model,
            output_type=str,
            instructions=self.instructions or _DEFAULT_INSTRUCTIONS,
            capabilities=capabilities,
        )
        if not ctx._in_durable_unit:  # pyright: ignore[reportPrivateUsage]
            return (await agent.run_side(ctx, [item])).output, RunUsage()

        usage = deepcopy(ctx.usage)
        parent = replace(ctx, usage=usage, usage_limits=reserved_usage_limits(ctx.usage, ctx.usage_limits))
        result = await agent.run_side(parent, [item])
        return result.output, usage - ctx.usage


class _UncountedIfUnsupportedModel(WrapperModel):
    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        try:
            return await super().count_tokens(messages, model_settings, model_request_parameters)
        except NotImplementedError:
            return RequestUsage()


class _CountTokensIfSupported(AbstractCapability[object]):
    """Lets a model that can't count tokens run under `count_tokens_before_request`, decided before anything is sent."""

    async def before_model_request(
        self, ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        request_context.model = _UncountedIfUnsupportedModel(request_context.model)
        return request_context


def _split_unaccepted_files(
    messages: list[ModelMessage], profile: ModelProfile, recorded: dict[str, str]
) -> tuple[dict[str, str], dict[str, SendableFile]] | None:
    """The descriptions and the files still to describe, by identity, of the files in `messages` the model doesn't accept.

    A file `recorded` holds a description of is not described again. `None` when the model accepts every file.
    """
    descriptions: dict[str, str] = {}
    pending: dict[str, SendableFile] = {}
    unaccepted = False
    for content in _file_content(messages):
        if (item := _unaccepted_file(content, profile)) is None:
            continue
        unaccepted = True
        if _is_text_bytes(item):
            # Decoded where it is inlined: that costs nothing, so it isn't described or cached.
            continue
        identity = file_identity(item)
        if identity in descriptions or identity in pending:
            continue
        if (found := recorded.get(identity)) is not None:
            descriptions[identity] = found
        else:
            pending[identity] = item
    return (descriptions, pending) if unaccepted else None


def _file_content(messages: list[ModelMessage]) -> Iterator[object]:
    """The items of every user prompt and of every tool result that carries files."""
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
                    yield from part.content
                elif isinstance(part, ToolReturnPart) and part.files:
                    yield from part.content_items()


def _identities(message: ModelMessage) -> set[str]:
    """The identities of the files in `message`."""
    return {file_identity(item) for item in _file_content([message]) if isinstance(item, SendableFile)}


def _substitute(message: ModelMessage, profile: ModelProfile, descriptions: dict[str, str]) -> ModelMessage:
    if not isinstance(message, ModelRequest):
        return message

    original_parts = list(message.parts)
    parts: list[ModelRequestPart] = []
    for part in original_parts:
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
            part = replace(part, content=[_text_for(item, profile, descriptions) for item in part.content])
        elif isinstance(part, ToolReturnPart) and part.files:
            items = [_text_for(item, profile, descriptions) for item in part.content_items()]
            part = replace(part, content=items if isinstance(part.content, (list, tuple)) else items[0])
        parts.append(part)
    return replace(message, parts=parts) if parts != original_parts else message


def _text_for(content: _T, profile: ModelProfile, descriptions: dict[str, str]) -> _T | str:
    if (item := _unaccepted_file(content, profile)) is None:
        return content
    # What goes back is prose about the file, so it is text whatever the file was. A text-like document is
    # inlined as its own content instead of described, and that one keeps the media type it came with.
    media_type = _text_media_type(item) or 'text/plain'
    if _is_text_bytes(item):
        description = item.data.decode('utf-8')
    else:
        description = descriptions[file_identity(item)]
    return format_inlined_text_file(description, media_type=media_type, identifier=item.identifier)


def _unaccepted_file(item: object, profile: ModelProfile) -> SendableFile | None:
    """The file in `item` the model doesn't take as it is, or `None`; text and anything but a file is left alone."""
    if isinstance(item, SendableFile) and unsupported_file_input(item, profile) is not None:
        return item
    return None


def _text_media_type(item: SendableFile) -> str | None:
    """The media type of a text-like file, or `None`; a URL whose media type can't be inferred counts as not text."""
    media_type = inferred_media_type(item)
    return media_type if media_type is not None and is_text_like_media_type(media_type) else None


def _is_text_bytes(item: SendableFile) -> TypeGuard[BinaryContent]:
    return isinstance(item, BinaryContent) and is_text_like_media_type(item.media_type)
