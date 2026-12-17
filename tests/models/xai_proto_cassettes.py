"""Proto cassette utilities for xAI SDK (gRPC) tests.

Why this exists:
- The HTTP cassettes only record HTTP. The xAI SDK uses gRPC, so they can't record/replay model calls.
- However, xAI responses are protobuf messages. We can serialize them and store them in YAML cassettes.

This is intentionally minimal for now:
- supports `chat.create(...).sample()` (non-streaming) responses
- supports `chat.create(...).stream()` by recording only `chunk.proto` bytes and reconstructing the aggregated
  `Response` via `Response.process_chunk()` during replay
- supports `files.upload(...)` with deterministic IDs for tests that pass `DocumentUrl`

Cassette Format:
    The cassette stores an ordered list of request/response interactions for human readability.
    Each interaction pairs a request with its response, using `_sample` or `_stream` suffixes
    to align with the SDK methods (`chat.sample()` and `chat.stream()`).

    version: 1
    interactions:
    - request_sample:
        json: {...}    # Human-readable request (optional, for debugging)
        raw: !!binary  # Protobuf bytes (lossless)
      response_sample:
        json: {...}    # Human-readable response (optional, for debugging)
        raw: !!binary  # Protobuf bytes (lossless)
    - request_stream:
        json: {...}
        raw: !!binary
      response_stream:
        chunks_json: [{...}, ...]  # Human-readable chunks (optional)
        chunks_raw: [!!binary, ...]  # Protobuf chunk bytes (lossless)
"""

from __future__ import annotations as _annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, TypeAlias, cast

from ..cassette_utils import load_cassette_yaml
from ..conftest import try_import

with try_import() as imports_successful:
    import grpc
    import xai_sdk.chat as chat_types
    import yaml
    from google.protobuf.json_format import MessageToDict
    from xai_sdk import AsyncClient
    from xai_sdk.aio.image import ImageResponse
    from xai_sdk.proto import chat_pb2, collections_pb2, image_pb2


# ---------------------------------------------------------------------------
# Interaction dataclasses for v2 cassette format
# ---------------------------------------------------------------------------


@dataclass
class SampleInteraction:
    """A single `chat.sample()` request/response pair."""

    request_raw: bytes
    response_raw: bytes
    request_json: dict[str, Any] | None = None
    response_json: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    """The gRPC status `code` name and `details` of a request the API refused, in place of a response."""


def _sample_error(
    request_raw: bytes, request_json: dict[str, Any] | None, e: grpc.aio.AioRpcError
) -> SampleInteraction:
    return SampleInteraction(
        request_raw=request_raw,
        response_raw=b'',
        request_json=request_json,
        error={'code': e.code().name, 'details': e.details() or ''},
    )


def _replayed_response(interaction: SampleInteraction) -> chat_types.Response:
    """The recorded response, or the recorded refusal raised again."""
    if interaction.error is not None:
        raise grpc.aio.AioRpcError(
            grpc.StatusCode[interaction.error['code']],
            grpc.aio.Metadata(),
            grpc.aio.Metadata(),
            details=interaction.error['details'],
        )
    proto = chat_pb2.GetChatCompletionResponse()
    proto.ParseFromString(interaction.response_raw)
    return chat_types.Response(proto, index=None)


@dataclass
class StreamInteraction:
    """A single `chat.stream()` request/response pair."""

    request_raw: bytes
    chunks_raw: list[bytes]
    request_json: dict[str, Any] | None = None
    chunks_json: list[dict[str, Any]] | None = None


ImageMethod = Literal['sample', 'sample_batch']
_BINARY_PLACEHOLDER_RE = re.compile(r'<(bytes|data URL) len=(\d+)>')
SanitizedValue: TypeAlias = str | int | float | bool | None | list['SanitizedValue'] | dict[str, 'SanitizedValue']


@dataclass
class ImageMethodInteraction:
    """A single `client.image.sample()` or `sample_batch()` call."""

    method: ImageMethod
    response_raw: bytes
    response_count: int
    request_json: dict[str, SanitizedValue] | None = None
    response_json: dict[str, Any] | None = None


CollectionsMethod = Literal['create', 'upload_document', 'delete']
CollectionsResponseProtoType = Literal['CollectionMetadata', 'DocumentMetadata', '']


@dataclass
class CollectionsMethodInteraction:
    """A single `client.collections.<method>(...)` call.

    Captures the returned proto so replay can reconstruct an equivalent object offline.
    `response_raw` is `b''` for `delete` (the SDK method returns None).
    `request_json` holds the method kwargs (with `bytes` values stripped) for debuggability;
    it parallels the `request_json` field on `SampleInteraction`/`StreamInteraction` so generic
    cassette iteration can reach it uniformly.
    """

    method: CollectionsMethod
    response_proto_type: CollectionsResponseProtoType
    response_raw: bytes
    request_json: dict[str, Any] | None = None
    response_json: dict[str, Any] | None = None


# Union type for interactions (used for type hints in the ordered list)
Interaction = SampleInteraction | StreamInteraction | ImageMethodInteraction | CollectionsMethodInteraction


class XaiAsyncClientLike(Protocol):
    """A minimal protocol matching what `pydantic_ai` needs from an xAI client.

    We can't reliably type this as `xai_sdk.AsyncClient` because cassette replay uses a duck-typed client.
    """

    @property
    def chat(self) -> Any: ...

    @property
    def files(self) -> Any: ...

    @property
    def image(self) -> Any: ...

    @property
    def collections(self) -> Any: ...


ProtoCassetteRecordMode = Literal['none', 'once', 'new_episodes', 'rewrite', 'all']


def _truthy_env(name: str) -> bool:
    v = __import__('os').getenv(name, '')
    return v.lower() in {'1', 'true', 'yes'}


def _normalize_record_mode(mode: str | None) -> ProtoCassetteRecordMode | None:
    """Normalize cassetter/VCR-ish record modes to a small supported set.

    Notes:
    - VCR uses: `none`, `once`, `new_episodes`, `all`
    - This repo frequently uses `rewrite` as a synonym for "overwrite cassette".
    """
    if mode is None:
        return None
    m = mode.strip().lower()
    if m in {'none', 'once', 'new_episodes', 'rewrite', 'all'}:
        return cast(ProtoCassetteRecordMode, m)
    raise ValueError(f'Unknown record mode: {mode!r}')


def _proto_cassette_plan(
    *,
    cassette_exists: bool,
    record_mode: str | None,
    env_record_flag: bool,
) -> Literal['replay', 'record', 'hybrid', 'error_missing']:
    """Decide replay vs record behavior for proto cassettes.

    This is intentionally pure/side-effect-free so it can be unit tested without xai-sdk.
    """
    normalized = _normalize_record_mode(record_mode)

    # Back-compat: previous behavior was a simple boolean env flag which meant "rewrite".
    if normalized is None and env_record_flag:
        normalized = 'rewrite'

    # Default behavior (when neither pytest flag nor env var is set) is "replay only".
    if normalized is None:
        normalized = 'none'

    if normalized == 'none':
        return 'replay' if cassette_exists else 'error_missing'
    if normalized == 'once':
        return 'replay' if cassette_exists else 'record'
    if normalized == 'new_episodes':
        return 'hybrid' if cassette_exists else 'record'
    if normalized in {'rewrite', 'all'}:
        return 'record'

    # This should be unreachable since `_normalize_record_mode` validates inputs.
    raise AssertionError(f'Unhandled record mode: {normalized!r}')  # pragma: no cover


@dataclass
class XaiProtoCassette:
    """Cassette storing an ordered list of request/response interactions.

    Each interaction pairs a request with its response, using `SampleInteraction`
    for `chat.sample()` calls and `StreamInteraction` for `chat.stream()` calls.
    """

    interactions: list[Interaction] = field(default_factory=list[Interaction])
    version: int = 1

    @classmethod
    def load(cls, path: Path) -> XaiProtoCassette:
        data = load_cassette_yaml(path.read_text(encoding='utf-8'))

        interactions: list[Interaction] = []
        for item in data.get('interactions', []):
            if 'request_sample' in item:
                req = item['request_sample']
                resp = item['response_sample']
                interactions.append(
                    SampleInteraction(
                        request_raw=req['raw'],
                        response_raw=resp.get('raw', b''),
                        request_json=req.get('json'),
                        response_json=resp.get('json'),
                        error=resp.get('error'),
                    )
                )
            elif 'request_stream' in item:
                req = item['request_stream']
                resp = item['response_stream']
                interactions.append(
                    StreamInteraction(
                        request_raw=req['raw'],
                        chunks_raw=resp['chunks_raw'],
                        request_json=req.get('json'),
                        chunks_json=resp.get('chunks_json'),
                    )
                )
            elif 'collections_method' in item:
                block = item['collections_method']
                interactions.append(
                    CollectionsMethodInteraction(
                        method=block['method'],
                        response_proto_type=block.get('response_proto_type', ''),
                        response_raw=block.get('response_raw', b''),
                        request_json=block.get('request_json'),
                        response_json=block.get('response_json'),
                    )
                )
            elif 'image_method' in item:
                block = item['image_method']
                interactions.append(
                    ImageMethodInteraction(
                        method=block['method'],
                        response_raw=block['response_raw'],
                        response_count=block['response_count'],
                        request_json=block.get('request_json'),
                        response_json=_sanitize_image_response_json(block.get('response_json')),
                    )
                )
        return cls(interactions=interactions)

    def dump(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        interactions_data: list[dict[str, Any]] = []

        for interaction in self.interactions:
            if isinstance(interaction, SampleInteraction):
                # Build request_sample: json first (if present), then raw
                req: dict[str, Any] = {}
                if interaction.request_json:
                    req['json'] = interaction.request_json
                req['raw'] = interaction.request_raw

                # Build response_sample: json first (if present), then raw
                resp: dict[str, Any] = {}
                if interaction.error is not None:
                    resp['error'] = interaction.error
                else:
                    if interaction.response_json:
                        resp['json'] = interaction.response_json
                    resp['raw'] = interaction.response_raw

                interactions_data.append(
                    {
                        'request_sample': req,
                        'response_sample': resp,
                    }
                )

            elif isinstance(interaction, StreamInteraction):
                # Build request_stream: json first (if present), then raw
                req = {}
                if interaction.request_json:
                    req['json'] = interaction.request_json
                req['raw'] = interaction.request_raw

                # Build response_stream: chunks_json first (if present), then chunks_raw
                resp = {}
                if interaction.chunks_json:
                    resp['chunks_json'] = interaction.chunks_json
                resp['chunks_raw'] = interaction.chunks_raw

                interactions_data.append(
                    {
                        'request_stream': req,
                        'response_stream': resp,
                    }
                )

            elif isinstance(interaction, CollectionsMethodInteraction):
                block: dict[str, Any] = {
                    'method': interaction.method,
                    'response_proto_type': interaction.response_proto_type,
                }
                if interaction.request_json:
                    block['request_json'] = interaction.request_json
                if interaction.response_json:
                    block['response_json'] = interaction.response_json
                block['response_raw'] = interaction.response_raw
                interactions_data.append({'collections_method': block})

            elif isinstance(interaction, ImageMethodInteraction):
                block = {
                    'method': interaction.method,
                    'response_count': interaction.response_count,
                }
                if interaction.request_json:
                    block['request_json'] = interaction.request_json
                if interaction.response_json:
                    block['response_json'] = interaction.response_json
                block['response_raw'] = interaction.response_raw
                interactions_data.append({'image_method': block})

        data: dict[str, Any] = {
            'version': self.version,
            'interactions': interactions_data,
        }
        path.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
            encoding='utf-8',
        )


# Backwards compatibility alias
XaiSampleProtoCassette = XaiProtoCassette


@dataclass
class _CassetteChatInstance:
    _client: XaiProtoCassetteClient
    _expected_type: Literal['sample', 'stream']

    async def sample(self) -> chat_types.Response:
        if self._expected_type != 'sample':
            raise RuntimeError(
                f'Cassette expects a stream() call at interaction {self._client.interaction_idx}, '
                f'but sample() was called.'
            )
        interaction = self._client.next_interaction()
        if not isinstance(interaction, SampleInteraction):  # pragma: no cover
            raise RuntimeError(f'Expected SampleInteraction, got {type(interaction).__name__}')
        return _replayed_response(interaction)

    def stream(self) -> Any:
        if self._expected_type != 'stream':
            raise RuntimeError(
                f'Cassette expects a sample() call at interaction {self._client.interaction_idx}, '
                f'but stream() was called.'
            )
        interaction = self._client.next_interaction()

        async def _aiter():
            if not isinstance(interaction, StreamInteraction):  # pragma: no cover
                raise RuntimeError(f'Expected StreamInteraction, got {type(interaction).__name__}')

            # Reconstruct the aggregated response by applying each chunk, mirroring the SDK behavior.
            aggregated = chat_types.Response(chat_pb2.GetChatCompletionResponse(), index=None)
            for chunk_bytes in interaction.chunks_raw:
                chunk_proto = chat_pb2.GetChatCompletionChunk()
                chunk_proto.ParseFromString(chunk_bytes)
                aggregated.process_chunk(chunk_proto)
                yield aggregated, chat_types.Chunk(chunk_proto, index=None)

        return _aiter()


@dataclass
class XaiProtoCassetteClient:
    """Drop-in-ish xAI SDK client for replaying recorded protobuf responses."""

    cassette: XaiProtoCassette
    # Index into the ordered interactions list.
    interaction_idx: int = 0
    # The `messages` each `chat.create()` was called with, as the code built them; see `get_sent_request_messages`.
    sent_messages: list[list[chat_pb2.Message]] = field(default_factory=list[list['chat_pb2.Message']])

    @classmethod
    def from_path(cls, path: Path) -> XaiProtoCassetteClient:
        return cls(cassette=XaiProtoCassette.load(path))

    def next_interaction(self) -> Interaction:
        if self.interaction_idx >= len(self.cassette.interactions):
            raise IndexError(
                f'Cassette exhausted at interaction {self.interaction_idx}.\n'
                'Re-record this cassette with:\n'
                '  XAI_API_KEY=... uv run pytest --record-mode=rewrite <test> -v'
            )
        interaction = self.cassette.interactions[self.interaction_idx]
        self.interaction_idx += 1
        return interaction

    def peek_interaction_type(self) -> Literal['sample', 'stream']:
        """Peek at the next interaction type without consuming it."""
        if self.interaction_idx >= len(self.cassette.interactions):
            raise IndexError(
                f'Cassette exhausted at interaction {self.interaction_idx}.\n'
                'Re-record this cassette with:\n'
                '  XAI_API_KEY=... uv run pytest --record-mode=rewrite <test> -v'
            )
        interaction = self.cassette.interactions[self.interaction_idx]
        if isinstance(interaction, SampleInteraction):
            return 'sample'
        if isinstance(interaction, StreamInteraction):
            return 'stream'
        raise RuntimeError(
            f'Cassette out of order at interaction {self.interaction_idx}: expected chat.sample()/stream(), '
            f'got {type(interaction).__name__}. Re-record the cassette.'
        )

    @property
    def chat(self) -> Any:
        # We don't need to validate kwargs yet, but we keep the signature compatible.
        return type('Chat', (), {'create': self._chat_create})

    @property
    def files(self) -> Any:
        return type('Files', (), {'upload': self._files_upload})

    @property
    def image(self) -> Any:
        return _CassetteImageStub(self)

    @property
    def collections(self) -> Any:
        return _CassetteCollectionsStub(self)

    def _chat_create(self, *_args: Any, **kwargs: Any) -> _CassetteChatInstance:
        self.sent_messages.append(list(kwargs.get('messages', [])))
        expected_type = self.peek_interaction_type()
        return _CassetteChatInstance(self, expected_type)

    async def _files_upload(self, data: bytes, filename: str) -> Any:
        # Deterministic ID; good enough for replay since we don't actually call the backend.
        # Keeping similar shape to the real SDK return value.
        file_id = f'file-{abs(hash((len(data), filename))) % 1_000_000:06d}'
        return type('UploadedFile', (), {'id': file_id})()


@dataclass
class _CassetteImageStub:
    """Replay-only stub for `client.image.sample()` and `sample_batch()`."""

    _client: XaiProtoCassetteClient

    def _consume(
        self, expected_method: ImageMethod, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> ImageMethodInteraction:
        interaction = self._client.next_interaction()
        if not isinstance(interaction, ImageMethodInteraction) or interaction.method != expected_method:
            raise RuntimeError(
                f'Cassette out of order at interaction {self._client.interaction_idx - 1}: '
                f'expected image.{expected_method}(), got {type(interaction).__name__}'
                + (f' (method={interaction.method})' if isinstance(interaction, ImageMethodInteraction) else '')
                + '. Re-record the cassette.'
            )
        _validate_image_request(interaction, self._client.interaction_idx - 1, args, kwargs)
        return interaction

    async def sample(self, *args: Any, **kwargs: Any) -> ImageResponse:
        interaction = self._consume('sample', args, kwargs)
        proto = image_pb2.ImageResponse.FromString(interaction.response_raw)
        return ImageResponse(proto, 0)

    async def sample_batch(self, *args: Any, **kwargs: Any) -> list[ImageResponse]:
        interaction = self._consume('sample_batch', args, kwargs)
        proto = image_pb2.ImageResponse.FromString(interaction.response_raw)
        return [ImageResponse(proto, index) for index in range(interaction.response_count)]


@dataclass
class _CassetteCollectionsStub:
    """Replay-only stub for `client.collections.*` async methods.

    Each method consumes the next `CollectionsMethodInteraction` from the cassette and
    reconstructs the proto return value. Kwargs from the test body are ignored.
    """

    _client: XaiProtoCassetteClient

    def _consume(self, expected_method: CollectionsMethod) -> CollectionsMethodInteraction:
        if self._client.interaction_idx >= len(self._client.cassette.interactions):
            raise IndexError(
                f'Cassette exhausted at interaction {self._client.interaction_idx}.\n'
                'Re-record this cassette with:\n'
                '  XAI_API_KEY=... uv run pytest --record-mode=rewrite <test> -v'
            )
        interaction = self._client.cassette.interactions[self._client.interaction_idx]
        if not isinstance(interaction, CollectionsMethodInteraction) or interaction.method != expected_method:
            raise RuntimeError(
                f'Cassette out of order at interaction {self._client.interaction_idx}: '
                f'expected collections.{expected_method}(), got {type(interaction).__name__}'
                + (f' (method={interaction.method})' if isinstance(interaction, CollectionsMethodInteraction) else '')
                + '. Re-record the cassette.'
            )
        self._client.interaction_idx += 1
        return interaction

    async def create(self, *_args: Any, **_kwargs: Any) -> collections_pb2.CollectionMetadata:
        interaction = self._consume('create')
        return collections_pb2.CollectionMetadata.FromString(interaction.response_raw)

    async def upload_document(self, *_args: Any, **_kwargs: Any) -> collections_pb2.DocumentMetadata:
        interaction = self._consume('upload_document')
        return collections_pb2.DocumentMetadata.FromString(interaction.response_raw)

    async def delete(self, *_args: Any, **_kwargs: Any) -> None:
        self._consume('delete')
        return None


@dataclass
class XaiProtoCassetteHybridClient:
    """Replay from an existing cassette but record "new episodes" when the cassette runs out."""

    _inner: AsyncClient
    cassette: XaiProtoCassette
    include_debug_json: bool = False
    interaction_idx: int = 0
    dirty: bool = False
    sent_messages: list[list[chat_pb2.Message]] = field(default_factory=list[list['chat_pb2.Message']])

    def _can_replay(self) -> bool:
        """Check if there are more recorded interactions to replay."""
        return self.interaction_idx < len(self.cassette.interactions)

    def _peek_interaction(self) -> Interaction | None:
        """Peek at the next interaction without consuming it."""
        if self.interaction_idx < len(self.cassette.interactions):
            return self.cassette.interactions[self.interaction_idx]
        return None

    def _consume_interaction(self) -> Interaction:
        """Consume and return the next interaction."""
        interaction = self.cassette.interactions[self.interaction_idx]
        self.interaction_idx += 1
        return interaction

    def peek_interaction(self) -> Interaction | None:
        """Return the next interaction without consuming it."""
        return self._peek_interaction()

    def consume_interaction(self) -> Interaction:
        """Consume and return the next interaction."""
        return self._consume_interaction()

    @property
    def inner_image(self) -> Any:
        """Return the real SDK image sub-client."""
        return self._inner.image

    @property
    def chat(self) -> Any:
        return type('Chat', (), {'create': self._chat_create})

    @property
    def files(self) -> Any:
        return type('Files', (), {'upload': self._inner.files.upload})

    @property
    def image(self) -> Any:
        return _HybridImageStub(self)

    @property
    def collections(self) -> Any:
        raise NotImplementedError(
            'hybrid mode not supported for collections.* — '
            'use --record-mode=rewrite or new_episodes on a fresh cassette'
        )

    def _chat_create(self, *args: Any, **kwargs: Any) -> Any:
        self.sent_messages.append(list(kwargs.get('messages', [])))
        inner_chat = self._inner.chat.create(*args, **kwargs)
        include_debug_json = self.include_debug_json
        client = self

        class _HybridChatInstance:
            async def sample(self) -> chat_types.Response:
                # Replay if we have a recorded SampleInteraction at this index.
                peeked = client._peek_interaction()
                if isinstance(peeked, SampleInteraction):
                    interaction = client._consume_interaction()
                    assert isinstance(interaction, SampleInteraction)
                    return _replayed_response(interaction)

                # Otherwise record a new episode.
                request_raw = inner_chat.proto.SerializeToString()
                request_json: dict[str, Any] | None = None
                if include_debug_json:
                    request_json = MessageToDict(inner_chat.proto, preserving_proto_field_name=True)

                try:
                    response = await inner_chat.sample()
                except grpc.aio.AioRpcError as e:
                    client.cassette.interactions.append(_sample_error(request_raw, request_json, e))
                    client.interaction_idx += 1
                    client.dirty = True
                    raise
                response_raw = response.proto.SerializeToString()

                response_json: dict[str, Any] | None = None
                if include_debug_json:
                    response_json = MessageToDict(response.proto, preserving_proto_field_name=True)

                client.cassette.interactions.append(
                    SampleInteraction(
                        request_raw=request_raw,
                        response_raw=response_raw,
                        request_json=request_json,
                        response_json=response_json,
                    )
                )
                client.interaction_idx += 1
                client.dirty = True
                return response

            def stream(self) -> Any:
                async def _aiter():
                    # Replay if we have a recorded StreamInteraction at this index.
                    peeked = client._peek_interaction()
                    if isinstance(peeked, StreamInteraction):
                        interaction = client._consume_interaction()
                        assert isinstance(interaction, StreamInteraction)

                        aggregated = chat_types.Response(chat_pb2.GetChatCompletionResponse(), index=None)
                        for chunk_bytes in interaction.chunks_raw:
                            chunk_proto = chat_pb2.GetChatCompletionChunk()
                            chunk_proto.ParseFromString(chunk_bytes)
                            aggregated.process_chunk(chunk_proto)
                            yield aggregated, chat_types.Chunk(chunk_proto, index=None)
                        return

                    # Otherwise record a new streaming episode.
                    request_raw = inner_chat.proto.SerializeToString()
                    request_json: dict[str, Any] | None = None
                    if include_debug_json:
                        request_json = MessageToDict(inner_chat.proto, preserving_proto_field_name=True)

                    chunks_raw: list[bytes] = []
                    chunks_json: list[dict[str, Any]] = []
                    try:
                        async for response, chunk in inner_chat.stream():
                            chunks_raw.append(chunk.proto.SerializeToString())
                            if include_debug_json:
                                chunks_json.append(
                                    {
                                        'chunk': MessageToDict(
                                            chunk.proto,
                                            preserving_proto_field_name=True,
                                        )
                                    }
                                )
                            yield response, chunk
                    finally:
                        client.cassette.interactions.append(
                            StreamInteraction(
                                request_raw=request_raw,
                                chunks_raw=chunks_raw,
                                request_json=request_json,
                                chunks_json=chunks_json if include_debug_json else None,
                            )
                        )
                        client.interaction_idx += 1
                        client.dirty = True

                return _aiter()

        return _HybridChatInstance()


@dataclass
class _HybridImageStub:
    """Replay existing image interactions and record new episodes."""

    _client: XaiProtoCassetteHybridClient

    def _replay(self, method: ImageMethod, args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[ImageResponse] | None:
        interaction = self._client.peek_interaction()
        if not isinstance(interaction, ImageMethodInteraction):
            return None
        if interaction.method != method:
            raise RuntimeError(
                f'Cassette out of order at interaction {self._client.interaction_idx}: '
                f'expected image.{interaction.method}(), got image.{method}(). Re-record the cassette.'
            )
        _validate_image_request(interaction, self._client.interaction_idx, args, kwargs)
        self._client.consume_interaction()
        proto = image_pb2.ImageResponse.FromString(interaction.response_raw)
        return [ImageResponse(proto, index) for index in range(interaction.response_count)]

    async def sample(self, *args: Any, **kwargs: Any) -> ImageResponse:
        if responses := self._replay('sample', args, kwargs):
            return responses[0]

        response = await self._client.inner_image.sample(*args, **kwargs)
        self._record('sample', [response], args, kwargs)
        return response

    async def sample_batch(self, *args: Any, **kwargs: Any) -> list[ImageResponse]:
        if responses := self._replay('sample_batch', args, kwargs):
            return responses

        responses = list(await self._client.inner_image.sample_batch(*args, **kwargs))
        self._record('sample_batch', responses, args, kwargs)
        return responses

    def _record(
        self,
        method: ImageMethod,
        responses: list[ImageResponse],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        self._client.cassette.interactions.append(
            _make_image_interaction(method, responses, args, kwargs, self._client.include_debug_json)
        )
        self._client.interaction_idx += 1
        self._client.dirty = True


@dataclass
class XaiProtoRecorder:
    """Record `chat.sample()` and `chat.stream()` responses as protobuf bytes.

    Usage:
        recorder = XaiProtoRecorder(real_client)
        ... run agent using recorder.client ...
        recorder.dump(path)
    """

    _inner: AsyncClient
    cassette: XaiProtoCassette = field(default_factory=XaiProtoCassette)
    include_debug_json: bool = False
    sent_messages: list[list[chat_pb2.Message]] = field(default_factory=list[list['chat_pb2.Message']])

    @property
    def client(self) -> Any:
        return self

    @property
    def chat(self) -> Any:
        return type('Chat', (), {'create': self._chat_create})

    @property
    def files(self) -> Any:
        return type('Files', (), {'upload': self._inner.files.upload})

    @property
    def image(self) -> Any:
        return _RecorderImageStub(self._inner.image, self.cassette, self.include_debug_json)

    @property
    def collections(self) -> Any:
        return _RecorderCollectionsStub(
            inner_collections=self._inner.collections,
            cassette=self.cassette,
            include_debug_json=self.include_debug_json,
        )

    def dump(self, path: Path) -> None:
        self.cassette.dump(path)

    def _chat_create(self, *args: Any, **kwargs: Any) -> Any:
        self.sent_messages.append(list(kwargs.get('messages', [])))
        inner_chat = self._inner.chat.create(*args, **kwargs)
        recorder = self
        include_debug_json = recorder.include_debug_json

        class _RecorderChatInstance:
            async def sample(self) -> chat_types.Response:
                request_raw = inner_chat.proto.SerializeToString()
                # Use MessageToDict for request JSON to get proper enum names
                request_json: dict[str, Any] | None = None
                if include_debug_json:
                    request_json = MessageToDict(inner_chat.proto, preserving_proto_field_name=True)
                try:
                    response = await inner_chat.sample()
                except grpc.aio.AioRpcError as e:
                    recorder.cassette.interactions.append(_sample_error(request_raw, request_json, e))
                    raise
                response_raw = response.proto.SerializeToString()

                response_json: dict[str, Any] | None = None
                if include_debug_json:
                    response_json = MessageToDict(response.proto, preserving_proto_field_name=True)

                recorder.cassette.interactions.append(
                    SampleInteraction(
                        request_raw=request_raw,
                        response_raw=response_raw,
                        request_json=request_json,
                        response_json=response_json,
                    )
                )
                return response

            def stream(self) -> Any:
                async def _aiter():
                    request_raw = inner_chat.proto.SerializeToString()
                    # Use MessageToDict for request JSON to get proper enum names
                    request_json: dict[str, Any] | None = None
                    if include_debug_json:
                        request_json = MessageToDict(inner_chat.proto, preserving_proto_field_name=True)
                    chunks_raw: list[bytes] = []
                    chunks_json: list[dict[str, Any]] = []
                    try:
                        async for response, chunk in inner_chat.stream():
                            chunks_raw.append(chunk.proto.SerializeToString())
                            if include_debug_json:
                                chunks_json.append(
                                    {
                                        'chunk': MessageToDict(
                                            chunk.proto,
                                            preserving_proto_field_name=True,
                                        )
                                    }
                                )
                            yield response, chunk
                    finally:
                        # Ensure data is persisted even if the consumer stops early.
                        recorder.cassette.interactions.append(
                            StreamInteraction(
                                request_raw=request_raw,
                                chunks_raw=chunks_raw,
                                request_json=request_json,
                                chunks_json=chunks_json if include_debug_json else None,
                            )
                        )

                return _aiter()

        return _RecorderChatInstance()


@dataclass
class _RecorderImageStub:
    """Record-mode stub for `client.image.sample()` and `sample_batch()`."""

    inner_image: Any
    cassette: XaiProtoCassette
    include_debug_json: bool = False

    async def sample(self, *args: Any, **kwargs: Any) -> ImageResponse:
        response = await self.inner_image.sample(*args, **kwargs)
        self.cassette.interactions.append(
            _make_image_interaction('sample', [response], args, kwargs, self.include_debug_json)
        )
        return response

    async def sample_batch(self, *args: Any, **kwargs: Any) -> list[ImageResponse]:
        responses = list(await self.inner_image.sample_batch(*args, **kwargs))
        self.cassette.interactions.append(
            _make_image_interaction('sample_batch', responses, args, kwargs, self.include_debug_json)
        )
        return responses


@dataclass
class _RecorderCollectionsStub:
    """Record-mode stub for `client.collections.*` async methods.

    Delegates to the real inner client's `collections` and captures the final proto return value.
    `upload_document` is multi-step inside the SDK (stream upload + add + poll) but this
    intentionally records only the settled `DocumentMetadata` so replay returns it instantly.
    """

    inner_collections: Any
    cassette: XaiProtoCassette
    include_debug_json: bool = False

    async def create(self, *args: Any, **kwargs: Any) -> collections_pb2.CollectionMetadata:
        response = await self.inner_collections.create(*args, **kwargs)
        self._append('create', 'CollectionMetadata', args, kwargs, response)
        return response

    async def upload_document(self, *args: Any, **kwargs: Any) -> collections_pb2.DocumentMetadata:
        response = await self.inner_collections.upload_document(*args, **kwargs)
        self._append('upload_document', 'DocumentMetadata', args, kwargs, response)
        return response

    async def delete(self, *args: Any, **kwargs: Any) -> None:
        await self.inner_collections.delete(*args, **kwargs)
        self.cassette.interactions.append(
            CollectionsMethodInteraction(
                method='delete',
                response_proto_type='',
                response_raw=b'',
                request_json=_sanitize_kwargs(args, kwargs),
                response_json=None,
            )
        )
        return None

    def _append(
        self,
        method: CollectionsMethod,
        proto_type: CollectionsResponseProtoType,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        response: Any,
    ) -> None:
        response_json: dict[str, Any] | None = None
        if self.include_debug_json:
            response_json = MessageToDict(response, preserving_proto_field_name=True)
        self.cassette.interactions.append(
            CollectionsMethodInteraction(
                method=method,
                response_proto_type=proto_type,
                response_raw=response.SerializeToString(),
                request_json=_sanitize_kwargs(args, kwargs),
                response_json=response_json,
            )
        )


def _sanitize_kwargs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, SanitizedValue]:
    """Return a JSON-friendly snapshot of method args for cassette debuggability.

    Strips binary payloads (`bytes`) and replaces non-serializable values with their repr so
    large proto/config objects still show up in a readable form.
    """
    sanitized: dict[str, SanitizedValue] = {}
    if args:
        sanitized['_args'] = [repr(a) for a in args]
    for key, value in kwargs.items():
        sanitized[key] = _sanitize_value(value)
    return sanitized


def _validate_image_request(
    interaction: ImageMethodInteraction,
    interaction_idx: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    """Reject a replay request that differs from the recorded image request."""
    if interaction.request_json is None:
        return

    actual_request = _sanitize_kwargs(args, kwargs)
    if not _matches_sanitized_request(interaction.request_json, actual_request):
        raise RuntimeError(
            f'Cassette request mismatch at interaction {interaction_idx}: '
            f'expected {interaction.request_json!r}, got {actual_request!r}. Re-record the cassette.'
        )


def _matches_sanitized_request(recorded: SanitizedValue, actual: SanitizedValue) -> bool:
    """Compare request snapshots while treating binary-content placeholders as opaque.

    The content is opaque, but its length is not: reference images are fixed repo assets encoded by
    pure stdlib base64, so pinning the length catches a swapped image that the kind alone would miss.
    """
    if isinstance(recorded, str) and (recorded_match := _BINARY_PLACEHOLDER_RE.fullmatch(recorded)):
        return (
            isinstance(actual, str)
            and (actual_match := _BINARY_PLACEHOLDER_RE.fullmatch(actual)) is not None
            and (recorded_match.groups() == actual_match.groups())
        )
    if isinstance(recorded, dict) and isinstance(actual, dict):
        return recorded.keys() == actual.keys() and all(
            _matches_sanitized_request(recorded[key], actual[key]) for key in recorded
        )
    if isinstance(recorded, list) and isinstance(actual, list):
        return len(recorded) == len(actual) and all(
            _matches_sanitized_request(recorded_value, actual_value)
            for recorded_value, actual_value in zip(recorded, actual, strict=True)
        )
    return recorded == actual


def _make_image_interaction(
    method: ImageMethod,
    responses: list[ImageResponse],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    include_debug_json: bool,
) -> ImageMethodInteraction:
    if not responses:
        raise RuntimeError(f'xAI image.{method}() returned no responses')

    proto = responses[0].proto
    response_json = (
        _sanitize_image_response_json(MessageToDict(proto, preserving_proto_field_name=True))
        if include_debug_json
        else None
    )
    return ImageMethodInteraction(
        method=method,
        response_raw=proto.SerializeToString(),
        response_count=len(responses),
        request_json=_sanitize_kwargs(args, kwargs),
        response_json=response_json,
    )


def _sanitize_image_response_json(response_json: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep image response debug JSON useful without duplicating large or temporary payloads."""
    if response_json is None:
        return None

    images = response_json.get('images')
    if isinstance(images, list):
        for image in cast(list[Any], images):
            if not isinstance(image, dict):
                continue
            image_dict = cast(dict[str, Any], image)
            if isinstance(encoded := image_dict.get('base64'), str):
                image_dict['base64'] = f'<base64 image len={len(encoded)}>'
            if isinstance(image_dict.get('url'), str):
                image_dict['url'] = '<image URL redacted>'

    return response_json


def _sanitize_value(value: Any) -> SanitizedValue:
    if isinstance(value, bytes):
        return f'<bytes len={len(value)}>'
    if isinstance(value, str) and value.startswith('data:'):
        return f'<data URL len={len(value)}>'
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        items: list[Any] = list(cast(list[Any], value))
        return [_sanitize_value(v) for v in items]
    if isinstance(value, dict):
        raw: dict[Any, Any] = cast(dict[Any, Any], value)
        return {str(k): _sanitize_value(v) for k, v in raw.items()}
    return repr(value)


@dataclass
class XaiProtoCassetteSession:
    """A session that provides an xAI client and optionally records to a cassette."""

    client: XaiAsyncClientLike
    cassette_path: Path
    cassette: XaiProtoCassette | None = None
    dirty_check: Any | None = None
    real_client: AsyncClient | None = None

    def dump_if_recording(self) -> None:
        if self.cassette is None:
            return
        if self.dirty_check is None or bool(self.dirty_check()):
            self.cassette.dump(self.cassette_path)

    async def aclose(self) -> None:
        if self.real_client is not None:
            await self.real_client.close()


def xai_proto_cassette_session(
    cassette_path: Path,
    record_mode: str | None = None,
    include_debug_json: bool = False,
) -> XaiProtoCassetteSession:
    """Create a cassette session (replay if cassette exists, otherwise record if enabled).

    Env vars:
    - `XAI_API_KEY`: required in record mode.
    - `XAI_BASE_URL`: optional; passed to `AsyncClient` if supported (useful for gateways/proxies).
    """

    if not xai_sdk_available():  # pragma: no cover
        raise RuntimeError('xai-sdk is not installed')

    plan = _proto_cassette_plan(
        cassette_exists=cassette_path.exists(),
        record_mode=record_mode,
        env_record_flag=_truthy_env('XAI_PROTO_CASSETTE_RECORD'),
    )
    if plan == 'replay':
        cassette = XaiProtoCassette.load(cassette_path)
        return XaiProtoCassetteSession(
            client=cast(XaiAsyncClientLike, XaiProtoCassetteClient(cassette=cassette)),
            cassette_path=cassette_path,
            cassette=None,
        )

    if plan == 'error_missing':
        raise RuntimeError(
            'Missing xAI proto cassette.\n'
            f'Expected: {cassette_path}\n\n'
            'To record it (requires xai-sdk + network + creds):\n\n'
            'Example:\n'
            '  XAI_API_KEY=... [XAI_BASE_URL=...] uv run pytest --record-mode=rewrite <test> -v'
        )

    os = __import__('os')
    base_url = os.getenv('XAI_BASE_URL')
    try:
        api_key = os.environ['XAI_API_KEY']
    except KeyError as e:  # pragma: no cover
        raise RuntimeError('Set `XAI_API_KEY` to record xAI proto cassettes.') from e

    # Best-effort support for SDK variants with/without `base_url`.
    try:
        real_client = AsyncClient(api_key=api_key, base_url=base_url) if base_url else AsyncClient(api_key=api_key)  # type: ignore[call-arg]
    except TypeError:
        real_client = AsyncClient(api_key=api_key)

    if plan == 'hybrid':
        cassette = XaiProtoCassette.load(cassette_path)
        hybrid = XaiProtoCassetteHybridClient(real_client, cassette=cassette, include_debug_json=include_debug_json)
        return XaiProtoCassetteSession(
            client=cast(XaiAsyncClientLike, hybrid),
            cassette_path=cassette_path,
            cassette=cassette,
            dirty_check=lambda: hybrid.dirty,
            real_client=real_client,
        )
    else:
        # plan == 'record'
        recorder = XaiProtoRecorder(real_client, include_debug_json=include_debug_json)
        return XaiProtoCassetteSession(
            client=cast(XaiAsyncClientLike, recorder.client),
            cassette_path=cassette_path,
            cassette=recorder.cassette,
            real_client=real_client,
        )


def get_recorded_request_messages(async_client: AsyncClient) -> list[list[dict[str, Any]]]:
    """Return each recorded/replayed `chat.sample()` request's `messages` as dicts.

    Parallels `get_mock_chat_create_kwargs` for live proto cassettes: it lets a real-API test
    assert the exact request wire shape sent to xAI — e.g. that a reasoning trace and the tool
    calls it produced are grouped onto a single assistant message. Works against both the replay
    client and the recorder, which each hold the `cassette` whose `SampleInteraction`s carry the
    serialized request protos.
    """
    if not isinstance(async_client, (XaiProtoCassetteClient, XaiProtoRecorder, XaiProtoCassetteHybridClient)):
        raise RuntimeError('Not a cassette-backed xAI client')  # pragma: no cover
    requests: list[list[dict[str, Any]]] = []
    for interaction in async_client.cassette.interactions:
        if isinstance(interaction, SampleInteraction):
            proto = chat_pb2.GetCompletionsRequest()
            proto.ParseFromString(interaction.request_raw)
            requests.append([MessageToDict(m, preserving_proto_field_name=True) for m in proto.messages])
    return requests


def get_sent_request_messages(async_client: AsyncClient) -> list[list[dict[str, Any]]]:
    """Return the `messages` of each chat request the code built, as dicts, in replay and record mode alike.

    Unlike `get_recorded_request_messages`, which reads the requests frozen in the cassette, this reads what
    `XaiModel` passed to `chat.create()` in this run, so a test fails if the code stops sending what it asserts.
    """
    if not isinstance(async_client, (XaiProtoCassetteClient, XaiProtoRecorder, XaiProtoCassetteHybridClient)):
        raise RuntimeError('Not a cassette-backed xAI client')  # pragma: no cover
    return [
        [MessageToDict(m, preserving_proto_field_name=True) for m in messages]
        for messages in async_client.sent_messages
    ]


def xai_sdk_available() -> bool:
    return imports_successful()
