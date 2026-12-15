"""Fish Audio Agents provider for realtime voice sessions.

Fish Audio Hosted Voice Agents run either a cascaded pipeline (ASR + LLM + Fish TTS) or Fish's Live 3
full-duplex speech engine behind a pre-provisioned agent, reached over LiveKit WebRTC after creating a
session via `POST /v1/agent/sessions`. The model wraps that *hosted agent*, addressed by its `agent_id`,
and Pydantic AI takes ownership of as much of the conversation as Fish Audio allows per session:

- Instructions (`system_prompt`), first-message settings, voice, language, ASR model, and LLM fallback
  configuration are pushed through the `overrides` object of `POST /v1/agent/sessions`. Every overridable
  field is gated by `overrides_allowed` on the agent; the connect-time preflight fetches the agent and
  raises a [`UserError`][pydantic_ai.exceptions.UserError] naming the required permission when an override
  the session needs is not allowed. (The raw `fishaudio_agents_overrides` escape hatch skips this check
  by design and is validated by the server instead.) When the Pydantic AI agent defines no instructions,
  the Fish Audio-side prompt is inherited silently.
- Client tools are workspace entities attached to the agent's published version and cannot be declared
  inline per session. By default the preflight *errors on mismatch* between the session's
  [`ToolDefinition`][pydantic_ai.tools.ToolDefinition]s and the live version's client tools; the opt-in
  `fishaudio_agents_tool_sync='sync'` setting reconciles workspace tools (updating only Pydantic AI-owned
  fields so provider-side settings like timeouts and mocks are preserved), verifies that the agent's draft
  has no unrelated unpublished edits (`config_hash` check), and atomically publishes a new live version
  using `expected_config_hash`.
- Turn-taking, knowledge bases, and server-side webhook/MCP/system tools stay owned by
  the Fish Audio agent configuration (audio recording defaults to the agent's configuration and can be
  overridden per session via `fishaudio_agents_record_audio`).

Requires the `livekit` package, available via the `fishaudio-agents-realtime` optional group (REST calls
use Pydantic AI's own HTTP client):

    pip install "pydantic-ai-slim[fishaudio-agents-realtime]"
"""

from __future__ import annotations as _annotations

import asyncio
import contextlib
import json
import math
import re
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Generator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, assert_never, cast

import anyio
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import to_json, to_jsonable_python
from typing_extensions import TypeAliasType, TypedDict

try:
    from livekit import rtc
    from livekit.rtc.participant import PublishDataError, PublishTrackError
except ImportError as _import_error:
    raise ImportError(
        'Please install the `livekit` package to use the Fish Audio Agents realtime model, '
        'you can use the `fishaudio-agents-realtime` optional group - '
        '`pip install "pydantic-ai-slim[fishaudio-agents-realtime]"`'
    ) from _import_error

from .. import _utils
from .._json_schema import JsonSchema, JsonSchemaTransformer
from ..exceptions import UserError
from ..messages import (
    AudioUrl,
    BinaryAudio,
    BinaryContent,
    CachePoint,
    DocumentUrl,
    ImageUrl,
    ModelMessage,
    NativeToolCallPart,
    NativeToolReturnPart,
    PartEndEvent,
    PartStartEvent,
    RealtimeSessionErrorEvent,
    RealtimeSessionReconnectEvent,
    TextContent,
    UploadedFile,
    VideoUrl,
)
from ..models import ModelRequestParameters, get_user_agent
from ..models._tool_choice import ResolvedToolChoice
from ..native_tools import MCPServerTool
from ..profiles.fishaudio import fishaudio_agents_realtime_model_profile
from ..providers import Provider, infer_provider
from ..tools import ToolDefinition
from ..usage import RequestUsage
from ._inferred_lifecycle import InferredLifecycle
from ._lifecycle import LifecycleEvent, RealtimeFrame, ResponseEnded
from ._rest import (
    REST_TRANSPORT_ERRORS as _REST_TRANSPORT_ERRORS,
    RemoteClientTool,
    deep_merge as _deep_merge,
    loads_obj as _loads_obj,
    map_rest_errors as _shared_map_rest_errors,
    partition_workspace_tools as _partition_workspace_tools,
    raise_for_status as _raise_for_status,
    set_override as _set_override,
    tool_mismatches as _shared_tool_mismatches,
)
from ._utils import (
    inject_trace_context,
    reject_forced_tool_choice,
    require_pcm_audio,
    resolve_advertised_tools,
    session_instructions,
)
from .codec import (
    AudioDelta,
    CancelResponse,
    InputTranscript,
    OutputTranscript,
    RealtimeCodecEvent,
    RealtimeConnection,
    RealtimeInput,
    ResponseDone,
    SessionUsage,
    TextContext,
    ToolCall,
    ToolResult,
)
from .model import RealtimeError, RealtimeModel
from .profiles import RealtimeModelProfile, RealtimeModelProfileSpec, merge_realtime_profile
from .settings import RealtimeModelSettings

if TYPE_CHECKING:
    from .._http import AsyncHTTPClient
    from ..providers.fishaudio import FishAudioProvider

__all__ = (
    'FishAudioAgentsRealtimeModel',
    'FishAudioAgentsRealtimeModelSettings',
    'FishAudioAgentsContextSettings',
    'FishAudioAgentsRealtimeConnection',
)

_PROVIDER_LABEL = 'Fish Audio Agents'
_AGENT_EVENT_TOPIC = 'agent-event'
_CLIENT_EVENT_TOPIC = 'client-event'
_TRANSCRIPTION_TOPIC = 'lk.transcription'
_AGENT_STATE_ATTR = 'lk.agent.state'
_AGENT_READY_ATTR = 'fish.agent.ready'
_SEGMENT_ID_ATTR = 'lk.segment_id'
_TRANSCRIPTION_FINAL_ATTR = 'lk.transcription_final'

_AGENT_JOIN_TIMEOUT = 15.0
"""How long `connect()` waits for the remote Fish Audio agent participant to join the room, in seconds."""

_AGENT_READY_FALLBACK = 8.0
"""How long `connect()` waits for `fish.agent.ready` after the agent joins before assuming an older runtime."""

_MAX_TOOL_RESULT_PAYLOAD_BYTES = 60 * 1024
"""Conservative LiveKit data-channel packet cap for `client_tool.result` frames (Fish Audio protocol ~60 KB limit)."""

_MAX_PAGINATION_PAGES = 100
"""Upper bound on paginated Fish Audio REST listings so runaway `has_more=true` cursors fail instead of looping."""

_TOOL_NAME_PATTERN = re.compile(r'^[a-zA-Z][a-zA-Z0-9_-]{0,63}$')
"""Fish Audio client tool naming rule (`^[a-zA-Z][a-zA-Z0-9_-]{0,63}$`)."""

_AGENT_ID_FORBIDDEN_CHARS = frozenset('/\\?#%')

_TOOL_CALL_BATCH_WINDOW = 0.05
"""How long a reply's tool calls wait for a sibling before their response ends, in seconds."""

_TRANSCRIPT_TAIL_GRACE = 0.5
"""How long a spoken reply whose `lk.agent.state` left `'speaking'` waits for its open transcript stream to close."""

_UNSPOKEN_REPLY_GRACE = 5.0
"""How long a closed agent transcript that arrived while `'listening'` waits for `'speaking'` before finalizing."""

_SESSION_END_REST_TIMEOUT = 5.0
"""Bound in seconds on best-effort `POST /v1/agent/sessions/{id}/end` teardown so slow networks cannot stall cancel."""

_ERROR_END_REASONS = frozenset({'conversation_timeout', 'internal_error'})
"""Documented `session.ended` error reasons; treated as an open set so unrecognized reasons end cleanly."""

_LIVEKIT_RUNTIME_ERRORS = (rtc.StreamError, RuntimeError, OSError)
"""LiveKit SDK and transport runtime errors surfaced during room I/O and teardown."""

_PUBLISH_TRACK_ERRORS = (PublishTrackError, RuntimeError, OSError)
"""LiveKit errors raised when publishing the local microphone track during connect or `send_audio`."""


class FishAudioAgentsContextSettings(TypedDict, total=False):
    """Per-session overrides for Fish Audio agent context switches."""

    current_time: bool
    """Whether to inject the current date and time into the session (`context.current_time`)."""


class FishAudioAgentsRealtimeModelSettings(RealtimeModelSettings, total=False):
    """Settings specific to Fish Audio Agents realtime sessions.

    Override settings (`fishaudio_agents_first_message*`, `fishaudio_agents_voice_id`,
    `fishaudio_agents_language`, `fishaudio_agents_asr_model`, `fishaudio_agents_llm_fallback`)
    require the matching entry in the agent's `overrides_allowed` allowlist; the connect-time
    preflight raises [`UserError`][pydantic_ai.exceptions.UserError] naming the missing permission
    otherwise.

    Of the shared settings, `output_modality='text'` sends `"audio": false` on every `user.message`
    so the agent replies over `lk.transcription` without synthesizing speech. `turn_detection=False`
    raises because Fish Audio owns turn-taking server-side. Forced or restrictive `tool_choice` raises
    because Fish Audio has no per-session tool-restriction override. `max_tokens`,
    `parallel_tool_calls`, `async_tool_calls`, `thinking`, `input_transcription_model`, and `reconnect`
    have no per-session surface and are ignored (`parallel_tool_calls=False` and `reconnect` warn with
    [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning]).
    """

    fishaudio_agents_voice_id: str
    """Voice used for audio output (`overrides.voice_id`). Requires `'voice_id'` in `overrides_allowed`."""
    fishaudio_agents_language: str
    """Conversation language code, e.g. `'ja'` (`overrides.language`). Requires `'language'` in `overrides_allowed`."""
    fishaudio_agents_first_message: str
    """Verbatim opening message (`overrides.first_message`). Mutually exclusive with `fishaudio_agents_first_message_prompt`."""
    fishaudio_agents_first_message_prompt: str
    """Prompt to generate the opening message (`overrides.first_message_prompt`). Shares the `'first_message'` override switch."""
    fishaudio_agents_first_message_start: Literal['agent_first', 'wait_for_caller']
    """When the opening message starts (`overrides.first_message_start`). Shares the `'first_message'` override switch."""
    fishaudio_agents_first_message_max_wait_ms: int
    """How long `wait_for_caller` waits before speaking anyway, 1000–5000 ms (`overrides.first_message_max_wait_ms`)."""
    fishaudio_agents_first_message_interruptible: bool
    """Whether the caller can interrupt the opening message (`overrides.first_message_interruptible`)."""
    fishaudio_agents_asr_model: str
    """Speech recognition model override (`overrides.asr.model`), e.g. `'deepgram:nova-3'`. Requires `'asr.model'` in `overrides_allowed`."""
    fishaudio_agents_llm_fallback: dict[str, Any]
    """LLM fallback configuration override (`overrides.llm.fallback`). Requires `'llm.fallback'` in `overrides_allowed`.
    Scrubbed from OTel/Logfire spans because custom fallback entries may carry `api_key`s."""
    fishaudio_agents_dynamic_variables: dict[str, str | int | float | bool]
    """Up to 50 values substituted into `{{placeholders}}` in prompts and messages. Scrubbed from OTel/Logfire spans."""
    fishaudio_agents_llm_extra_body: dict[str, Any]
    """JSON object (up to 16 KB) forwarded to a custom LLM endpoint as `fishaudio_extra_body`. Scrubbed from OTel/Logfire spans."""
    fishaudio_agents_end_user_id: str
    """End-user identifier (up to 256 chars) stored on the session record and echoed in webhooks/custom LLM requests."""
    fishaudio_agents_session_name: str
    """Display name for the session in the Fish Audio console Conversations list (up to 128 chars)."""
    fishaudio_agents_timezone: str
    """IANA timezone (e.g. `'Asia/Tokyo'`) for the agent's sense of local time."""
    fishaudio_agents_client_timezone: str
    """Hint IANA timezone from the end user's device; used only when neither `timezone` nor the agent's timezone is set."""
    fishaudio_agents_context: FishAudioAgentsContextSettings
    """Per-session overrides of the agent's context switches (`context`)."""
    fishaudio_agents_metadata: dict[str, Any]
    """Opaque key-value metadata stored and returned verbatim on session queries and webhooks."""
    fishaudio_agents_tool_events: bool
    """Whether Fish Audio streams `tool.started`/`tool.completed`/`tool.failed` payloads on `agent-event`.
    Defaults to `True` on Fish Audio (exposing tool inputs/outputs on the client channel); set `False` to suppress them."""
    fishaudio_agents_record_audio: bool
    """Whether Fish Audio records this session's audio. When unset, the agent's `conversation.record_audio` setting
    applies; set `False` where callers have not consented to audio recording."""
    fishaudio_agents_tool_sync: Literal['error', 'sync', 'off']
    """How to reconcile the session's tools with the agent's live published client tools at connect time.

    - `'error'` (default): raise [`UserError`][pydantic_ai.exceptions.UserError] describing every
      difference between the session's [`ToolDefinition`][pydantic_ai.tools.ToolDefinition]s and the
      live version's client tools.
    - `'sync'`: reconcile workspace client tools over REST (patching only Pydantic AI-owned fields),
      check that the agent's draft has no unrelated unpublished changes (`config_hash`), and atomically
      publish a new live version with `expected_config_hash`.
    - `'off'`: skip the check and trust the agent's published tool definitions.
    """
    fishaudio_agents_overrides: dict[str, Any]
    """Raw override keys deep-merged last into `overrides`, mirroring `elevenlabs_agents_config_override`.
    Not preflight-checked against `overrides_allowed`; validated by the server."""


# --- REST payload models -------------------------------------------------------------------------


class _AgentSummary(BaseModel):
    """Subset of `GET /v1/agent/agents/{agent_id}` read during connect preflight."""

    model_config = ConfigDict(extra='allow')

    agent_id: str
    publication_state: str = 'draft'
    overrides_allowed: list[str] = Field(default_factory=list[str])


class _AgentToolsConfig(BaseModel):
    model_config = ConfigDict(extra='allow')

    enabled: bool = True
    tool_ids: list[str] = Field(default_factory=list[str])


class _AgentConfigSnapshot(BaseModel):
    model_config = ConfigDict(extra='allow')

    tools: _AgentToolsConfig | None = None


class _AgentDraftConfig(BaseModel):
    """Subset of `GET /v1/agent/agents/{agent_id}/config`."""

    model_config = ConfigDict(extra='allow')

    config_hash: str
    tools: _AgentToolsConfig | None = None

    @property
    def tool_ids(self) -> list[str]:
        return list(self.tools.tool_ids) if self.tools is not None else []

    @property
    def config_snapshot(self) -> dict[str, Any]:
        """All draft fields except volatile hash/timestamp metadata, to detect concurrent edits."""
        return self.model_dump(exclude={'config_hash', 'updated_at'})


class _AgentVersionSummary(BaseModel):
    model_config = ConfigDict(extra='allow')

    version_number: int
    config_hash: str
    is_live: bool = False


class _AgentVersionsResponse(BaseModel):
    model_config = ConfigDict(extra='allow')

    versions: list[_AgentVersionSummary] = Field(default_factory=list[_AgentVersionSummary])
    has_more: bool = False
    next_cursor: str | None = None


class _AgentVersionDetail(BaseModel):
    model_config = ConfigDict(extra='allow')

    version_number: int
    config_hash: str
    is_live: bool = False
    config: _AgentConfigSnapshot | None = None

    @property
    def tool_ids(self) -> list[str]:
        if self.config is None or self.config.tools is None:
            return []
        return list(self.config.tools.tool_ids)


class _WorkspaceToolSummary(BaseModel):
    model_config = ConfigDict(extra='allow')

    tool_id: str
    name: str
    tool_type: str = 'webhook'
    description: str | None = None


class _WorkspaceToolsResponse(BaseModel):
    model_config = ConfigDict(extra='allow')

    tools: list[_WorkspaceToolSummary] = Field(default_factory=list[_WorkspaceToolSummary])
    has_more: bool = False
    next_cursor: str | None = None


class _WorkspaceToolDetail(BaseModel):
    model_config = ConfigDict(extra='allow')

    tool_id: str
    name: str
    description: str | None = None
    tool_type: str = 'webhook'
    parameters: dict[str, Any] | None = None
    parameter_mode: str | None = None
    expects_response: bool | None = None


class _ToolDependentAgent(BaseModel):
    model_config = ConfigDict(extra='allow')

    agent_id: str


class _ToolDependentAgentsResponse(BaseModel):
    model_config = ConfigDict(extra='allow')

    agents: list[_ToolDependentAgent] = Field(default_factory=list[_ToolDependentAgent])
    total: int = 0


class _SessionCreateResponse(BaseModel):
    """Response from `POST /v1/agent/sessions`.

    `transport` is validated explicitly against `'livekit'` so any new transport arm fails fast
    with a clear error per Fish Audio's protocol contract.
    """

    model_config = ConfigDict(extra='allow')

    session_id: str
    transport: str
    livekit_url: str | None = None
    token: str | None = Field(default=None, repr=False)
    max_duration_seconds: int | None = None


# --- Wire event models (`agent-event` data channel) ----------------------------------------------


class _ClientToolCallEvent(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: Literal['client_tool.call']
    call_id: str = Field(alias='callId')
    tool_name: str = Field(alias='toolName')
    params: dict[str, Any] | str | None = None
    expects_response: bool = Field(default=True, alias='expectsResponse')


class _ToolStartedEvent(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: Literal['tool.started']
    call_id: str = Field(alias='callId')
    tool_name: str = Field(alias='toolName')
    tool_source: str = Field(default='unknown', alias='toolSource')
    input: str | None = None
    input_truncated: bool = Field(default=False, alias='inputTruncated')


class _ToolCompletedEvent(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: Literal['tool.completed']
    call_id: str = Field(alias='callId')
    tool_name: str = Field(alias='toolName')
    tool_source: str = Field(default='unknown', alias='toolSource')
    input: str | None = None
    output: str | None = None
    output_truncated: bool = Field(default=False, alias='outputTruncated')


class _ToolFailedEvent(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: Literal['tool.failed']
    call_id: str = Field(alias='callId')
    tool_name: str = Field(alias='toolName')
    tool_source: str = Field(default='unknown', alias='toolSource')
    input: str | None = None
    error: str | None = None


class _AgentErrorEvent(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: Literal['error']
    code: str = 'unknown'


class _SessionEndedEvent(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: Literal['session.ended']
    reason: str = 'unknown'


# --- LiveKit transport seam ----------------------------------------------------------------------


class _LiveKitTransportError(Exception):
    """Raised when sending or connecting over the LiveKit room transport fails."""


@dataclass(frozen=True)
class _LiveKitSession:
    """Validated LiveKit session credentials returned by `POST /v1/agent/sessions`."""

    session_id: str
    livekit_url: str
    token: str = field(repr=False)


@dataclass(frozen=True)
class _DataEvent:
    """Reliable data packet received on the room."""

    topic: str | None
    payload: bytes


@dataclass(frozen=True)
class _AudioChunkEvent:
    """Mono PCM16 audio frame received from the agent's audio track."""

    data: bytes


@dataclass(frozen=True)
class _TranscriptionEvent:
    """Transcription chunk or completed stream received on `lk.transcription`."""

    participant_identity: str
    segment_id: str | None
    text: str
    is_final: bool
    is_delta: bool
    stream_started: bool = False
    stream_closed: bool = False


@dataclass(frozen=True)
class _AgentStateEvent:
    """Sticky `lk.agent.state` attribute change on the agent participant."""

    state: str


@dataclass(frozen=True)
class _ReconnectEvent:
    """LiveKit transport reconnection lifecycle event."""

    phase: Literal['reconnecting', 'reconnected']


@dataclass(frozen=True)
class _DisconnectEvent:
    """LiveKit room disconnected permanently."""

    reason: str | None = None


_TransportEvent = TypeAliasType(
    '_TransportEvent',
    _DataEvent | _AudioChunkEvent | _TranscriptionEvent | _AgentStateEvent | _ReconnectEvent | _DisconnectEvent,
)


class _LiveKitTransport(Protocol):
    """Injectable LiveKit transport seam so protocol and simulator tests run deterministically offline."""

    @property
    def local_identity(self) -> str: ...

    @property
    def is_connected(self) -> bool: ...

    @property
    def is_reconnecting(self) -> bool: ...

    async def publish_data(self, payload: bytes, *, topic: str) -> None: ...

    async def send_audio(self, pcm: bytes) -> None: ...

    async def next_event(self) -> _TransportEvent: ...

    async def close(self) -> None: ...


class _LiveKitRoomTransport:
    """Production `_LiveKitTransport` backed by `livekit.rtc.Room`."""

    def __init__(
        self,
        *,
        input_sample_rate: int,
        output_sample_rate: int,
        publish_audio: bool,
    ) -> None:
        self._room = rtc.Room()
        self._input_sample_rate = input_sample_rate
        self._output_sample_rate = output_sample_rate
        self._publish_audio = publish_audio
        self._audio_source: rtc.AudioSource | None = None
        self._audio_streams_by_key: dict[object, rtc.AudioStream] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._events_send, self._events_receive = anyio.create_memory_object_stream[_TransportEvent](math.inf)
        self._agent_joined = anyio.Event()
        self._agent_ready = anyio.Event()
        self._disconnected_event = anyio.Event()
        self._connected = False
        self._reconnecting = False
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._local_identity = ''
        self._agent_identity: str | None = None
        self._agent_kind: rtc.ParticipantKind.ValueType | None = None
        self._agent_state_emitted = False

    @property
    def agent_identity(self) -> str | None:
        return self._agent_identity

    @property
    def agent_kind(self) -> rtc.ParticipantKind.ValueType | None:
        return self._agent_kind

    def _enqueue(self, event: _TransportEvent) -> None:
        with contextlib.suppress(anyio.ClosedResourceError, anyio.BrokenResourceError):
            self._events_send.send_nowait(event)

    def _resolve_local_identity(self) -> str:
        if not self._local_identity:
            # `livekit.rtc.Room.local_participant` raises bare `Exception("cannot access local
            # participant before connecting")` until the join finishes; events wired before
            # `connect()` can still fire right as the join completes, before `connect()` sets
            # `self._local_identity`.
            with contextlib.suppress(Exception):
                self._local_identity = self._room.local_participant.identity
        return self._local_identity

    @property
    def local_identity(self) -> str:
        return self._resolve_local_identity()

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed

    @property
    def is_reconnecting(self) -> bool:
        return self._reconnecting

    async def connect(self, url: str, token: str, *, connect_timeout: float) -> None:
        self._wire_handlers()
        deadline = asyncio.get_running_loop().time() + connect_timeout
        # `livekit.rtc.Room.connect` is not cancellation-safe (livekit/python-sdks#784): cancelling it mid-join
        # strands the native FFI handshake and can SIGTERM the process. Wait via `asyncio.wait` (never
        # `asyncio.shield`, see `agent_docs/concurrency.md`) and if cancelled, finish settling the join inside a
        # shielded scope so `connect()` owns the task through teardown and `close()` disconnects cleanly.
        connect_task: asyncio.Task[None] = asyncio.create_task(
            self._room.connect(
                url,
                token,
                options=rtc.RoomOptions(auto_subscribe=True, connect_timeout=connect_timeout),
            )
        )
        pending_exc: BaseException | None = None
        try:
            await asyncio.wait((connect_task,))
            connect_task.result()
            self._connected = True
            self._local_identity = self._room.local_participant.identity
            self._seed_existing_participants()
            if self._publish_audio:
                await self._publish_microphone_track()
            await self._wait_for_agent_ready(deadline=deadline)
        except (_LiveKitTransportError, rtc.ConnectError, *_PUBLISH_TRACK_ERRORS) as e:
            # Settle `close()` outside the handler: an awaited cleanup inside `except` keeps `e`
            # (and its traceback) alive in the frame and can be interrupted by a cancellation
            # that would replace the connect failure.
            if isinstance(e, _LiveKitTransportError):
                pending_exc = e
            else:
                wrapped = _LiveKitTransportError(f'LiveKit connect failed: {e}')
                wrapped.__cause__ = e
                pending_exc = wrapped
        except BaseException as exc:
            pending_exc = exc
        if pending_exc is not None:
            try:
                # Settle the uncancelled SDK join and read its outcome outside any `except` block so no
                # reference cycle forms through `pending_exc`'s traceback (see `agent_docs/concurrency.md`).
                if not connect_task.done():
                    with anyio.CancelScope(shield=True):
                        await asyncio.wait((connect_task,))
                if not connect_task.cancelled():
                    connect_task.exception()
                await self.close()
                raise pending_exc
            finally:
                del pending_exc

    async def _wait_for_event_or_disconnect(self, event: anyio.Event, *, timeout: float) -> bool:
        """Wait for `event` or room disconnect up to `timeout` seconds; return `True` if `event` fired."""
        if event.is_set():
            return True
        if self._disconnected_event.is_set():
            raise _LiveKitTransportError('LiveKit room disconnected before the Fish Audio agent became ready.')

        with anyio.move_on_after(max(0.0, timeout)):
            async with anyio.create_task_group() as tg:

                async def _wait(target: anyio.Event) -> None:
                    await target.wait()
                    tg.cancel_scope.cancel()

                tg.start_soon(_wait, event)
                tg.start_soon(_wait, self._disconnected_event)

        if self._disconnected_event.is_set() and not event.is_set():
            raise _LiveKitTransportError('LiveKit room disconnected before the Fish Audio agent became ready.')
        return event.is_set()

    async def _wait_for_agent_ready(self, *, deadline: float) -> None:
        """Wait for the Fish Audio agent participant to join and publish `fish.agent.ready`.

        LiveKit data packets sent before the agent joins and registers its handlers are silently lost.
        Follows Fish Audio's protocol: wait up to 15s (bounded by `handshake_timeout`) for a remote
        participant, then wait up to 8s for `fish.agent.ready` (falling back for older runtimes that
        only set `lk.agent.state`).
        """
        loop = asyncio.get_running_loop()
        join_timeout = min(max(0.0, deadline - loop.time()), _AGENT_JOIN_TIMEOUT)
        if not await self._wait_for_event_or_disconnect(self._agent_joined, timeout=join_timeout):
            raise _LiveKitTransportError(
                'Timed out waiting for the Fish Audio agent participant to join the LiveKit room.'
            )
        ready_timeout = min(max(0.0, deadline - loop.time()), _AGENT_READY_FALLBACK)
        await self._wait_for_event_or_disconnect(self._agent_ready, timeout=ready_timeout)

    def _wire_handlers(self) -> None:
        # Register all handlers BEFORE connecting: Fish Audio may already be speaking on join,
        # and sticky `lk.agent.state` / `fish.agent.ready` attributes arrive on join.
        # `livekit.rtc.Room.on` annotates `callback` with bare `Callable` (partially unknown in strict mode).
        on: Callable[..., Any] = self._room.on  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        on('data_received', self._on_data_received)
        on('participant_connected', self._on_participant_connected)
        on('participant_disconnected', self._on_participant_disconnected)
        on('participant_attributes_changed', self._on_attributes_changed)
        on('track_subscribed', self._on_track_subscribed)
        on('track_unsubscribed', self._on_track_unsubscribed)
        on('reconnecting', self._on_reconnecting)
        on('reconnected', self._on_reconnected)
        on('disconnected', self._on_disconnected)
        self._room.register_text_stream_handler(_TRANSCRIPTION_TOPIC, self._on_transcription_stream)

    def _is_pinned_agent(self, participant: rtc.Participant | None) -> bool:
        """Accept and pin the first remote `PARTICIPANT_KIND_AGENT`; ignore all other participants."""
        if participant is None:
            return False
        identity = participant.identity
        if not identity or identity == self._resolve_local_identity():
            return False
        if participant.kind != rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            return False
        if self._agent_identity is None:
            self._agent_identity = identity
            self._agent_kind = participant.kind
            return True
        return identity == self._agent_identity

    def _has_pinned_agent(self) -> bool:
        if self._agent_identity is None:
            return bool(self._room.remote_participants)
        return any(
            p.identity == self._agent_identity and p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT
            for p in self._room.remote_participants.values()
        )

    def _inspect_remote_participant(self, participant: rtc.RemoteParticipant) -> None:
        if not self._is_pinned_agent(participant):
            return
        self._agent_joined.set()
        if _AGENT_READY_ATTR in participant.attributes:
            self._agent_ready.set()
        if not self._agent_state_emitted and (state := participant.attributes.get(_AGENT_STATE_ATTR)) is not None:
            self._agent_state_emitted = True
            self._enqueue(_AgentStateEvent(state=state))
        for publication in participant.track_publications.values():
            if (track := publication.track) is not None and track.kind == rtc.TrackKind.KIND_AUDIO:
                self._start_audio_stream(track)

    def _seed_existing_participants(self) -> None:
        for participant in self._room.remote_participants.values():
            self._inspect_remote_participant(participant)

    def _on_participant_connected(self, participant: rtc.RemoteParticipant) -> None:
        self._inspect_remote_participant(participant)

    def _on_participant_disconnected(self, _participant: rtc.RemoteParticipant) -> None:
        self._spawn(self._check_agent_departed())

    async def _check_agent_departed(self) -> None:
        # Wait one event-loop tick so a concurrent full reconnect (which also clears remote_participants)
        # marks `_reconnecting` before we treat an empty roster as an unannounced agent hangup.
        await anyio.lowlevel.checkpoint()
        if self.is_connected and not self._reconnecting and not self._has_pinned_agent():
            self._connected = False
            self._disconnected_event.set()
            self._enqueue(_DisconnectEvent(reason='agent_hangup'))

    async def _publish_microphone_track(self) -> None:
        source = rtc.AudioSource(sample_rate=self._input_sample_rate, num_channels=1)
        track = rtc.LocalAudioTrack.create_audio_track('microphone', source)
        options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        await self._room.local_participant.publish_track(track, options)
        self._audio_source = source

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        if self._closed:
            coro.close()
            return
        task: asyncio.Task[None] = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self._enqueue(_DisconnectEvent(reason=f'background task error: {exc}'))

    def _on_data_received(self, packet: rtc.DataPacket) -> None:
        if not self._is_pinned_agent(packet.participant):
            return
        self._enqueue(_DataEvent(topic=packet.topic, payload=packet.data))

    def _on_attributes_changed(self, changed: dict[str, str], participant: rtc.Participant) -> None:
        if not self._is_pinned_agent(participant):
            return
        self._agent_joined.set()
        if _AGENT_READY_ATTR in changed:
            self._agent_ready.set()
        if _AGENT_STATE_ATTR in changed:
            self._agent_state_emitted = True
            self._enqueue(_AgentStateEvent(state=changed[_AGENT_STATE_ATTR]))

    def _on_track_subscribed(
        self, track: rtc.Track, _publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ) -> None:
        if not self._is_pinned_agent(participant):
            return
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            self._start_audio_stream(track)

    def _on_track_unsubscribed(
        self, track: rtc.Track, _publication: rtc.RemoteTrackPublication, _participant: rtc.RemoteParticipant
    ) -> None:
        stream = self._audio_streams_by_key.pop(self._track_key(track), None)
        if stream is not None:
            self._spawn(self._close_audio_stream(stream))

    async def _close_audio_stream(self, stream: rtc.AudioStream) -> None:
        with contextlib.suppress(*_LIVEKIT_RUNTIME_ERRORS):
            await stream.aclose()

    @staticmethod
    def _track_key(track: rtc.Track) -> object:
        return track.sid or id(track)

    def _start_audio_stream(self, track: rtc.Track) -> None:
        if self._closed:
            return
        track_key = self._track_key(track)
        if track_key in self._audio_streams_by_key:
            return
        stream = rtc.AudioStream.from_track(track=track, sample_rate=self._output_sample_rate, num_channels=1)
        self._audio_streams_by_key[track_key] = stream
        self._spawn(self._pump_audio_stream(stream, track_key))

    async def _pump_audio_stream(self, stream: rtc.AudioStream, track_key: object) -> None:
        try:
            async for frame_event in stream:
                if self._closed:
                    break
                pcm = frame_event.frame.data.tobytes()
                if pcm:
                    self._enqueue(_AudioChunkEvent(data=pcm))
        except _LIVEKIT_RUNTIME_ERRORS as e:
            self._enqueue(_DisconnectEvent(reason=f'audio stream error: {e}'))
        finally:
            if self._audio_streams_by_key.get(track_key) is stream:
                del self._audio_streams_by_key[track_key]
            with contextlib.suppress(*_LIVEKIT_RUNTIME_ERRORS):
                await stream.aclose()

    def _on_transcription_stream(self, reader: rtc.TextStreamReader, participant_identity: str) -> None:
        self._spawn(self._pump_transcription_stream(reader, participant_identity))

    async def _pump_transcription_stream(self, reader: rtc.TextStreamReader, participant_identity: str) -> None:
        attrs = reader.info.attributes or {}
        segment_id = attrs.get(_SEGMENT_ID_ATTR)
        is_user = participant_identity == self._resolve_local_identity()
        if not is_user and (self._agent_identity is None or participant_identity != self._agent_identity):
            return
        if is_user:
            await self._read_user_transcription(reader, participant_identity, segment_id)
        else:
            await self._read_agent_transcription(reader, participant_identity, segment_id)

    async def _read_user_transcription(
        self, reader: rtc.TextStreamReader, participant_identity: str, segment_id: str | None
    ) -> None:
        try:
            text = await reader.read_all()
        except rtc.StreamError:
            return
        attrs = reader.info.attributes or {}
        final_segment_id = attrs.get(_SEGMENT_ID_ATTR, segment_id)
        is_final = attrs.get(_TRANSCRIPTION_FINAL_ATTR) == 'true'
        self._enqueue(
            _TranscriptionEvent(
                participant_identity=participant_identity,
                segment_id=final_segment_id,
                text=text,
                is_final=is_final,
                is_delta=False,
                stream_closed=True,
            )
        )

    async def _read_agent_transcription(
        self, reader: rtc.TextStreamReader, participant_identity: str, segment_id: str | None
    ) -> None:
        chunks: list[str] = []
        started = False
        try:
            async for chunk in reader:
                if not chunk:
                    continue
                chunks.append(chunk)
                self._enqueue(
                    _TranscriptionEvent(
                        participant_identity=participant_identity,
                        segment_id=segment_id,
                        text=chunk,
                        is_final=False,
                        is_delta=True,
                        stream_started=not started,
                    )
                )
                started = True
        except rtc.StreamError:
            if started:
                self._enqueue(
                    _TranscriptionEvent(
                        participant_identity=participant_identity,
                        segment_id=segment_id,
                        text='',
                        is_final=False,
                        is_delta=False,
                        stream_closed=True,
                    )
                )
            return
        attrs = reader.info.attributes or {}
        final_segment_id = attrs.get(_SEGMENT_ID_ATTR, segment_id)
        # LiveKit populates `reader.info.attributes` from the opening stream header, where Fish Audio
        # sets `lk.transcription_final='false'` on agent TTS streams even after normal EOF. Treat a
        # cleanly completed stream with non-empty chunks as final.
        is_final = bool(chunks) or attrs.get(_TRANSCRIPTION_FINAL_ATTR) == 'true'
        self._enqueue(
            _TranscriptionEvent(
                participant_identity=participant_identity,
                segment_id=final_segment_id,
                text=''.join(chunks),
                is_final=is_final,
                is_delta=False,
                stream_started=not started,
                stream_closed=True,
            )
        )

    def _on_reconnecting(self) -> None:
        self._reconnecting = True
        self._enqueue(_ReconnectEvent(phase='reconnecting'))

    def _on_reconnected(self) -> None:
        self._reconnecting = False
        # A full LiveKit reconnect creates a new local participant and drops prior track streams.
        with contextlib.suppress(Exception):
            self._local_identity = self._room.local_participant.identity
        stale_streams = list(self._audio_streams_by_key.values())
        self._audio_streams_by_key.clear()
        for stream in stale_streams:
            self._spawn(self._close_audio_stream(stream))
        self._enqueue(_ReconnectEvent(phase='reconnected'))
        if not self._has_pinned_agent():
            self._connected = False
            self._disconnected_event.set()
            self._enqueue(_DisconnectEvent(reason='agent_hangup'))
        else:
            self._agent_state_emitted = False
            self._seed_existing_participants()

    def _on_disconnected(self, reason: Any = None) -> None:
        self._connected = False
        self._reconnecting = False
        self._disconnected_event.set()
        if reason is None:
            reason_str = None
        elif isinstance(reason, int):
            enum_value = rtc.DisconnectReason.DESCRIPTOR.values_by_number.get(reason)
            reason_str = enum_value.name if enum_value is not None else str(reason)
        else:
            reason_str = str(reason)
        self._enqueue(_DisconnectEvent(reason=reason_str))

    async def publish_data(self, payload: bytes, *, topic: str) -> None:
        if not self.is_connected or self._reconnecting:
            raise _LiveKitTransportError(
                'LiveKit data channel is unavailable while disconnected or reconnecting (Fish Audio does not replay dropped data-channel messages).'
            )
        if self._agent_identity is None:
            raise _LiveKitTransportError(
                'LiveKit data channel cannot publish before a Fish Audio agent participant has been pinned.'
            )
        try:
            await self._room.local_participant.publish_data(
                payload,
                reliable=True,
                destination_identities=[self._agent_identity],
                topic=topic,
            )
        except (PublishDataError, rtc.StreamError, OSError, RuntimeError) as e:
            raise _LiveKitTransportError(f'Failed to publish data on topic {topic!r}: {e}') from e

    async def send_audio(self, pcm: bytes) -> None:
        if not self.is_connected or self._reconnecting:
            raise _LiveKitTransportError('LiveKit audio track is unavailable while disconnected or reconnecting.')
        if not pcm:
            return
        if len(pcm) % 2 != 0:
            raise UserError('PCM16 audio chunks must contain an even number of bytes (2 bytes per sample).')
        if self._audio_source is None:
            try:
                await self._publish_microphone_track()
            except _PUBLISH_TRACK_ERRORS as e:
                raise _LiveKitTransportError(f'Failed to publish audio track: {e}') from e
        source = self._audio_source
        assert source is not None
        frame = rtc.AudioFrame(
            data=pcm,
            sample_rate=self._input_sample_rate,
            num_channels=1,
            samples_per_channel=len(pcm) // 2,
        )
        try:
            await source.capture_frame(frame)
        # `livekit.rtc.AudioSource.capture_frame` raises bare `Exception` on FFI errors.
        except Exception as e:
            raise _LiveKitTransportError(f'Failed to capture audio frame: {e}') from e

    async def next_event(self) -> _TransportEvent:
        try:
            return await self._events_receive.receive()
        except (anyio.EndOfStream, anyio.ClosedResourceError):
            return _DisconnectEvent(reason='transport closed')

    async def close(self) -> None:
        if self._close_task is None:
            self._closed = True
            self._connected = False
            self._reconnecting = False
            self._disconnected_event.set()
            streams = list(self._audio_streams_by_key.values())
            self._audio_streams_by_key.clear()
            self._events_send.close()
            with contextlib.suppress(ValueError, *_LIVEKIT_RUNTIME_ERRORS):
                self._room.unregister_text_stream_handler(_TRANSCRIPTION_TOPIC)
            self._close_task = asyncio.create_task(self._close_resources(streams))
        cancel_err: asyncio.CancelledError | None = None
        close_exc: BaseException | None = None
        try:
            with anyio.CancelScope(shield=True):
                while not self._close_task.done():
                    try:
                        await asyncio.wait((self._close_task,))
                    except asyncio.CancelledError as e:
                        cancel_err = e
                # Retrieve the outcome inside the shield, then check for an outer `anyio.CancelScope`
                # cancel right after unshielding (`CancelScope.__exit__` defers delivery until the
                # next checkpoint, so without this `close_exc` or returning into callers masks it).
                if not self._close_task.cancelled():
                    close_exc = self._close_task.exception()
            if cancel_err is not None:
                raise cancel_err
            await anyio.lowlevel.checkpoint_if_cancelled()
            if close_exc is not None:
                raise close_exc
        finally:
            del cancel_err, close_exc

    async def _close_resources(self, streams: list[rtc.AudioStream]) -> None:
        try:
            for stream in streams:
                with contextlib.suppress(*_LIVEKIT_RUNTIME_ERRORS):
                    await stream.aclose()
            if self._tasks:
                await _utils.cancel_and_drain(*list(self._tasks))
                self._tasks.clear()
            if self._audio_source is not None:
                with contextlib.suppress(*_LIVEKIT_RUNTIME_ERRORS):
                    await self._audio_source.aclose()
                self._audio_source = None
            with contextlib.suppress(*_LIVEKIT_RUNTIME_ERRORS):
                await self._room.disconnect()
        finally:
            self._events_receive.close()


@asynccontextmanager
async def _connect_livekit(
    url: str,
    token: str,
    *,
    input_sample_rate: int,
    output_sample_rate: int,
    connect_timeout: float,
    publish_audio: bool,
) -> AsyncGenerator[_LiveKitTransport]:
    """Open and cleanly tear down a LiveKit room transport."""
    transport = _LiveKitRoomTransport(
        input_sample_rate=input_sample_rate,
        output_sample_rate=output_sample_rate,
        publish_audio=publish_audio,
    )
    await transport.connect(url, token, connect_timeout=connect_timeout)
    try:
        yield transport
    finally:
        await transport.close()


# --- REST & schema helpers -----------------------------------------------------------------------


@contextmanager
def _map_rest_errors(model_name: str) -> Generator[None]:
    """Map REST transport failures to [`RealtimeError`][pydantic_ai.realtime.RealtimeError]."""
    with _shared_map_rest_errors(model_name, 'Fish Audio', redact=True):
        yield


class _FishAudioSchemaTransformer(JsonSchemaTransformer):
    """Inline `$defs`/`$ref` so stored Fish Audio tool schemas compare and sync cleanly."""

    def __init__(self, schema: JsonSchema) -> None:
        super().__init__(schema, prefer_inlined_defs=True, simplify_nullable_unions=False)

    def transform(self, schema: JsonSchema) -> JsonSchema:
        return schema


def _prepared_parameters(schema: dict[str, Any]) -> dict[str, Any]:
    prepared = dict(_FishAudioSchemaTransformer(schema).walk())
    prepared.setdefault('type', 'object')
    prepared.setdefault('properties', {})
    return prepared


def _normalize_schema_for_compare(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize harmless server/client JSON Schema defaults for tool comparison."""
    normalized: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ('title', '$schema') or (value is None and key != 'const'):
            continue
        if key == 'const' and value is None:
            normalized[key] = None
        elif (entry := _normalize_schema_value(key, value)) is not None:
            normalized[key] = entry
    return normalized


def _normalize_schema_item(item: Any) -> Any:
    return _normalize_schema_for_compare(cast('dict[str, Any]', item)) if isinstance(item, dict) else item


def _normalize_schema_value(key: str, value: Any) -> Any:
    if key == 'required' and isinstance(value, list):
        return sorted(str(item) for item in cast('list[Any]', value)) or None
    if key == 'properties' and isinstance(value, dict):
        return {str(name): _normalize_schema_item(schema) for name, schema in cast('dict[str, Any]', value).items()}
    if key == 'items' and isinstance(value, dict):
        return _normalize_schema_for_compare(cast('dict[str, Any]', value))
    if key in ('anyOf', 'oneOf', 'allOf', 'prefixItems') and isinstance(value, list):
        return [_normalize_schema_item(item) for item in cast('list[Any]', value)]
    return value


def _schemas_match(local: dict[str, Any], remote: dict[str, Any]) -> bool:
    return _normalize_schema_for_compare(local) == _normalize_schema_for_compare(remote)


def _validate_client_tools_for_sync(tools: Sequence[ToolDefinition]) -> dict[str, dict[str, Any]]:
    """Validate tool names and prepare owned client-tool payloads before any workspace mutation."""
    problems: list[str] = []
    payloads: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if not _TOOL_NAME_PATTERN.fullmatch(tool.name):
            problems.append(
                f'tool name {tool.name!r} does not match Fish Audio client tool naming rules '
                '(must start with a letter and use 1–64 letters, digits, `_`, or `-`)'
            )
            continue
        payloads[tool.name] = {
            'name': tool.name,
            'description': tool.description or '',
            'parameters': _prepared_parameters(tool.parameters_json_schema),
            'parameter_mode': 'strict',
            'expects_response': True,
        }
    if problems:
        raise UserError('Cannot sync Fish Audio client tools:\n' + '\n'.join(f'- {p}' for p in problems))
    return payloads


def _tool_mismatches(local: Sequence[ToolDefinition], remote: Sequence[_WorkspaceToolDetail]) -> list[str]:
    """Describe every difference between the session's tools and the live version's client tools."""
    return _shared_tool_mismatches(
        local,
        [
            RemoteClientTool(
                name=tool.name,
                description=tool.description,
                parameters=tool.parameters,
                expects_response=tool.expects_response,
            )
            for tool in remote
        ],
        prepare_local=_prepared_parameters,
        schemas_match=_schemas_match,
    )


def _parse_json_or_str(raw: str | None) -> Any:
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return raw


# --- Model ---------------------------------------------------------------------------------------


@dataclass(init=False)
class FishAudioAgentsRealtimeModel(RealtimeModel):
    """Fish Audio Hosted Voice Agents realtime model, wrapping a hosted agent addressed by its `agent_id`.

    Args:
        agent_id: The Fish Audio agent to converse with. The agent must have a published version.
        provider: The provider to use for authentication and API access. Defaults to `'fishaudio'`
            (reads `FISH_API_KEY`); pass a [`FishAudioProvider`][pydantic_ai.providers.fishaudio.FishAudioProvider]
            for a custom key, HTTP client, or base URL.
        settings: [Model settings][pydantic_ai.realtime.fishaudio_agents.FishAudioAgentsRealtimeModelSettings]
            used as defaults for realtime sessions.
        profile: Optional override for the [realtime model profile][pydantic_ai.realtime.RealtimeModelProfile],
            merged over the provider's.
    """

    agent_id: str
    _: KW_ONLY
    settings: RealtimeModelSettings | None = field(default=None, repr=False)
    unsupported_settings = frozenset({'max_tokens', 'parallel_tool_calls', 'input_transcription_model', 'reconnect'})
    _provider: FishAudioProvider = field(init=False, repr=False)

    def __init__(
        self,
        agent_id: str,
        *,
        provider: Provider[AsyncHTTPClient] | str = 'fishaudio',
        settings: RealtimeModelSettings | None = None,
        profile: RealtimeModelProfileSpec | None = None,
    ) -> None:
        super().__init__(settings=settings, profile=profile)
        self._validate_agent_id(agent_id)
        self.agent_id = agent_id
        from ..providers.fishaudio import FishAudioProvider

        if isinstance(provider, str):
            provider = infer_provider(provider)
        if not isinstance(provider, FishAudioProvider):
            raise UserError(
                f"`FishAudioAgentsRealtimeModel` requires a `FishAudioProvider` or `provider='fishaudio'`; "
                f'got {provider.name!r}.'
            )
        self._provider = provider

    @staticmethod
    def _is_safe_path_segment(value: str) -> bool:
        """Return whether `value` is a single safe URL path segment."""
        return (
            bool(value)
            and value not in ('.', '..')
            and not any(ch in _AGENT_ID_FORBIDDEN_CHARS or ch.isspace() for ch in value)
        )

    @classmethod
    def _validate_agent_id(cls, agent_id: str) -> None:
        """Ensure `agent_id` is a single safe URL path segment before interpolating it into REST URLs."""
        if not cls._is_safe_path_segment(agent_id):
            raise UserError(f'Invalid Fish Audio `agent_id` {agent_id!r}: expected a non-empty single path segment.')

    @property
    def model_name(self) -> str:
        """The agent id; Fish Audio Agents has no realtime model id apart from the agent."""
        return self.agent_id

    @property
    def system(self) -> str:
        return 'fishaudio'

    def _adjust_provider_profile(self, profile: RealtimeModelProfile) -> RealtimeModelProfile:
        return merge_realtime_profile(profile, fishaudio_agents_realtime_model_profile(self.model_name))

    # --- OTel span scrubbing ----------------------------------------------------------------------

    def _recorded_model_settings(self, model_settings: RealtimeModelSettings) -> RealtimeModelSettings:
        """Exclude secret-bearing Fish Audio settings from OTel/Logfire span attributes."""
        recorded = FishAudioAgentsRealtimeModelSettings(**model_settings)
        recorded.pop('fishaudio_agents_llm_extra_body', None)
        recorded.pop('fishaudio_agents_dynamic_variables', None)
        recorded.pop('fishaudio_agents_llm_fallback', None)
        raw_overrides = recorded.get('fishaudio_agents_overrides')
        if not isinstance(raw_overrides, Mapping):
            return recorded
        raw_overrides_map = cast('Mapping[str, Any]', raw_overrides)
        raw_llm = raw_overrides_map.get('llm')
        llm_section = (
            dict(cast('Mapping[str, Any]', raw_llm))
            if isinstance(raw_llm, Mapping)
            else to_jsonable_python(raw_llm, fallback=str)
        )
        if not isinstance(llm_section, dict) or 'fallback' not in llm_section:
            return recorded
        cleaned_overrides = dict(raw_overrides_map)
        cleaned_llm = {k: v for k, v in cast('dict[str, Any]', llm_section).items() if k != 'fallback'}
        if cleaned_llm:
            cleaned_overrides['llm'] = cleaned_llm
        else:
            cleaned_overrides.pop('llm', None)
        if cleaned_overrides:
            recorded['fishaudio_agents_overrides'] = cleaned_overrides
        else:
            recorded.pop('fishaudio_agents_overrides', None)
        return recorded

    # --- REST helpers -----------------------------------------------------------------------------

    @property
    def _http_client(self) -> AsyncHTTPClient:
        return self._provider.client

    def _rest_headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {
            'Authorization': f'Bearer {self._provider.api_key}',
            'User-Agent': get_user_agent(),
        }
        if json_body:
            headers['Content-Type'] = 'application/json'
        # Propagate W3C trace context (`traceparent`) on every REST request.
        inject_trace_context(headers)
        return headers

    async def _fetch_agent(self) -> _AgentSummary:
        with _map_rest_errors(self.agent_id):
            response = await self._http_client.get(
                f'{self._provider.base_url}/v1/agent/agents/{self.agent_id}', headers=self._rest_headers()
            )
        _raise_for_status(response, self.agent_id)
        return _AgentSummary.model_validate_json(response.content)

    async def _fetch_live_version(self) -> _AgentVersionSummary:
        """Find the currently live published version of this agent."""
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(_MAX_PAGINATION_PAGES):
            params: dict[str, Any] = {'page_size': 100}
            if cursor is not None:
                params['cursor'] = cursor
            with _map_rest_errors(self.agent_id):
                response = await self._http_client.get(
                    f'{self._provider.base_url}/v1/agent/agents/{self.agent_id}/versions',
                    params=params,
                    headers=self._rest_headers(),
                )
            _raise_for_status(response, self.agent_id)
            page = _AgentVersionsResponse.model_validate_json(response.content)
            for version in page.versions:
                if version.is_live:
                    return version
            if not page.has_more or not page.next_cursor or page.next_cursor in seen_cursors:
                break
            seen_cursors.add(page.next_cursor)
            cursor = page.next_cursor
        else:
            raise RealtimeError(
                model_name=self.agent_id,
                message=(
                    f'Fish Audio agent {self.agent_id!r} version listing exceeded '
                    f'{_MAX_PAGINATION_PAGES} pages without finding a published version.'
                ),
            )
        raise UserError(
            f'The Fish Audio agent {self.agent_id!r} has no published version yet. '
            'Publish the agent in the Fish Audio console or via `POST /v1/agent/agents/{agent_id}/publish` '
            'before connecting.'
        )

    async def _fetch_version_detail(self, version_number: int) -> _AgentVersionDetail:
        with _map_rest_errors(self.agent_id):
            response = await self._http_client.get(
                f'{self._provider.base_url}/v1/agent/agents/{self.agent_id}/versions/{version_number}',
                headers=self._rest_headers(),
            )
        _raise_for_status(response, self.agent_id)
        return _AgentVersionDetail.model_validate_json(response.content)

    async def _fetch_draft_config(self) -> _AgentDraftConfig:
        with _map_rest_errors(self.agent_id):
            response = await self._http_client.get(
                f'{self._provider.base_url}/v1/agent/agents/{self.agent_id}/config', headers=self._rest_headers()
            )
        _raise_for_status(response, self.agent_id)
        return _AgentDraftConfig.model_validate_json(response.content)

    async def _fetch_tool_detail(self, tool_id: str) -> _WorkspaceToolDetail | None:
        with _map_rest_errors(self.agent_id):
            response = await self._http_client.get(
                f'{self._provider.base_url}/v1/agent/tools/{tool_id}', headers=self._rest_headers()
            )
        if response.status_code == 404:
            return None
        _raise_for_status(response, self.agent_id)
        return _WorkspaceToolDetail.model_validate_json(response.content)

    async def _resolve_attached_tools(self, tool_ids: Sequence[str]) -> dict[str, _WorkspaceToolDetail]:
        if not tool_ids:
            return {}
        details = await _utils.gather(*(self._fetch_tool_detail(tool_id) for tool_id in tool_ids))
        return {tool_id: detail for tool_id, detail in zip(tool_ids, details, strict=True) if detail is not None}

    async def _workspace_tool_listing(self) -> dict[str, _WorkspaceToolSummary]:
        workspace_tools: dict[str, _WorkspaceToolSummary] = {}
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(_MAX_PAGINATION_PAGES):
            params: dict[str, Any] = {'page_size': 100}
            if cursor is not None:
                params['cursor'] = cursor
            with _map_rest_errors(self.agent_id):
                response = await self._http_client.get(
                    f'{self._provider.base_url}/v1/agent/tools', params=params, headers=self._rest_headers()
                )
            _raise_for_status(response, self.agent_id)
            page = _WorkspaceToolsResponse.model_validate_json(response.content)
            workspace_tools.update({tool.tool_id: tool for tool in page.tools})
            if not page.has_more or not page.next_cursor or page.next_cursor in seen_cursors:
                break
            seen_cursors.add(page.next_cursor)
            cursor = page.next_cursor
        else:
            raise RealtimeError(
                model_name=self.agent_id,
                message=f'Fish Audio workspace tool listing exceeded {_MAX_PAGINATION_PAGES} pages.',
            )
        return workspace_tools

    async def _tool_used_elsewhere(self, tool_id: str) -> bool:
        with _map_rest_errors(self.agent_id):
            response = await self._http_client.get(
                f'{self._provider.base_url}/v1/agent/tools/{tool_id}/agents', headers=self._rest_headers()
            )
        _raise_for_status(response, self.agent_id)
        page = _ToolDependentAgentsResponse.model_validate_json(response.content)
        return page.total > len(page.agents) or any(agent.agent_id != self.agent_id for agent in page.agents)

    async def _create_client_tool(self, owned_payload: dict[str, Any]) -> str:
        body = {'tool_type': 'client', **owned_payload}
        with _map_rest_errors(self.agent_id):
            response = await self._http_client.post(
                f'{self._provider.base_url}/v1/agent/tools',
                headers=self._rest_headers(json_body=True),
                content=to_json(body).decode(),
            )
        _raise_for_status(response, self.agent_id)
        return _WorkspaceToolDetail.model_validate_json(response.content).tool_id

    async def _patch_client_tool(self, tool_id: str, owned_payload: dict[str, Any]) -> None:
        """Update only Pydantic AI-owned fields so provider-side fields (timeouts, mocks) are never clobbered."""
        with _map_rest_errors(self.agent_id):
            response = await self._http_client.patch(
                f'{self._provider.base_url}/v1/agent/tools/{tool_id}',
                headers=self._rest_headers(json_body=True),
                content=to_json(owned_payload).decode(),
            )
        _raise_for_status(response, self.agent_id)

    async def _publish_tools(
        self,
        *,
        expected_config_hash: str,
        target_tool_ids: list[str],
        draft_tool_ids: list[str],
    ) -> None:
        """Atomically apply `tools.tool_ids` (if changed) and publish, guarded by `expected_config_hash`."""
        payload: dict[str, Any] = {
            'expected_config_hash': expected_config_hash,
            'version_title': 'Sync client tools from Pydantic AI',
        }
        if target_tool_ids != draft_tool_ids:
            payload['config'] = {'tools': {'tool_ids': target_tool_ids}}
        with _map_rest_errors(self.agent_id):
            response = await self._http_client.post(
                f'{self._provider.base_url}/v1/agent/agents/{self.agent_id}/publish',
                headers=self._rest_headers(json_body=True),
                content=to_json(payload).decode(),
            )
        if response.status_code == 409:
            raise UserError(
                f'Cannot publish synced tools for Fish Audio agent {self.agent_id!r}: the agent draft changed '
                'concurrently (HTTP 409). Retry connecting; any newly created matching tools will be adopted '
                'automatically.'
            )
        _raise_for_status(response, self.agent_id)

    async def _create_session(self, payload: dict[str, Any]) -> _LiveKitSession:
        with _map_rest_errors(self.agent_id):
            response = await self._http_client.post(
                f'{self._provider.base_url}/v1/agent/sessions',
                headers=self._rest_headers(json_body=True),
                content=to_json(payload).decode(),
            )
        _raise_for_status(response, self.agent_id)
        try:
            session = _SessionCreateResponse.model_validate_json(response.content)
        except ValidationError:
            raise RealtimeError(
                model_name=self.agent_id,
                message='Fish Audio Agents session response did not match the expected schema.',
            ) from None
        if not self._is_safe_path_segment(session.session_id):
            raise RealtimeError(
                model_name=self.agent_id,
                message='Fish Audio Agents session response returned an invalid `session_id`.',
            )
        if session.transport != 'livekit':
            await self._end_session_rest(session.session_id)
            raise RealtimeError(
                model_name=self.agent_id,
                message=(
                    f'Unsupported Fish Audio Agents session transport {session.transport!r}; '
                    "only 'livekit' is supported. Upgrade `pydantic-ai` to support newer transports."
                ),
            )
        if not session.livekit_url or not session.token:
            await self._end_session_rest(session.session_id)
            raise RealtimeError(
                model_name=self.agent_id,
                message="Fish Audio Agents session response for transport 'livekit' is missing `livekit_url` or `token`.",
            )
        if not session.livekit_url.lower().startswith('wss://'):
            await self._end_session_rest(session.session_id)
            raise RealtimeError(
                model_name=self.agent_id,
                message='Fish Audio Agents session response returned a non-TLS `livekit_url`; expected a `wss://` URL.',
            )
        return _LiveKitSession(
            session_id=session.session_id,
            livekit_url=session.livekit_url,
            token=session.token,
        )

    # --- Settings, overrides, and tool reconciliation ---------------------------------------------

    def _check_settings(self, settings: FishAudioAgentsRealtimeModelSettings) -> None:
        if settings.get('turn_detection') is False:
            raise UserError(
                'Fish Audio Agents own turn-taking server-side, so `turn_detection` cannot be disabled per session. '
                'Remove the setting.'
            )
        if (
            settings.get('fishaudio_agents_first_message') is not None
            and settings.get('fishaudio_agents_first_message_prompt') is not None
        ):
            raise UserError(
                '`fishaudio_agents_first_message` and `fishaudio_agents_first_message_prompt` are mutually exclusive; '
                'set only one.'
            )

    @staticmethod
    def _check_tool_choice(
        tools: Sequence[ToolDefinition],
        advertised_tools: Sequence[ToolDefinition],
        tool_choice: ResolvedToolChoice | None,
    ) -> None:
        reject_forced_tool_choice(
            tool_choice,
            "A realtime session can't force a tool call: Fish Audio Agents have no per-response tool choice, "
            "so `tool_choice='required'` or a list of tool names is not supported.",
        )
        restricts = tool_choice == 'none' or (isinstance(tool_choice, tuple) and len(advertised_tools) < len(tools))
        if restricts:
            raise UserError(
                'Fish Audio Agents do not support per-session `tool_choice` restrictions (`none` or an allow-list '
                'that excludes attached tools). Configure the tools on the agent or remove `tool_choice`.'
            )

    @staticmethod
    def _requested_overrides(
        instructions: str, settings: FishAudioAgentsRealtimeModelSettings
    ) -> list[tuple[tuple[str, ...], str, Any, str]]:
        """Each override as `(override_path, permission_name, value, source_label)`."""
        requested: list[tuple[tuple[str, ...], str, Any, str]] = []
        if instructions:
            requested.append((('system_prompt',), 'system_prompt', instructions, 'the agent instructions'))
        mapping: tuple[tuple[str, tuple[str, ...], str], ...] = (
            ('fishaudio_agents_first_message', ('first_message',), 'first_message'),
            ('fishaudio_agents_first_message_prompt', ('first_message_prompt',), 'first_message'),
            ('fishaudio_agents_first_message_start', ('first_message_start',), 'first_message'),
            ('fishaudio_agents_first_message_max_wait_ms', ('first_message_max_wait_ms',), 'first_message'),
            ('fishaudio_agents_first_message_interruptible', ('first_message_interruptible',), 'first_message'),
            ('fishaudio_agents_voice_id', ('voice_id',), 'voice_id'),
            ('fishaudio_agents_language', ('language',), 'language'),
            ('fishaudio_agents_asr_model', ('asr', 'model'), 'asr.model'),
            ('fishaudio_agents_llm_fallback', ('llm', 'fallback'), 'llm.fallback'),
        )
        for setting_key, path, permission in mapping:
            if (value := settings.get(setting_key)) is not None:
                requested.append((path, permission, value, f'the `{setting_key}` setting'))
        return requested

    def _check_override_permissions(
        self,
        agent: _AgentSummary,
        requested: Sequence[tuple[tuple[str, ...], str, Any, str]],
    ) -> None:
        allowed = set(agent.overrides_allowed)
        disallowed = [
            f'- `{permission}` (requested by {source})'
            for _, permission, _, source in requested
            if permission not in allowed
        ]
        if disallowed:
            details = '\n'.join(disallowed)
            raise UserError(
                f'The Fish Audio agent {self.agent_id!r} does not allow the following session overrides:\n'
                f'{details}\n'
                "Add them to the agent's `overrides_allowed` in the Fish Audio console or via "
                '`PATCH /v1/agent/agents/{agent_id}`, or remove the corresponding instructions/settings.'
            )

    def _session_payload(
        self,
        *,
        requested: Sequence[tuple[tuple[str, ...], str, Any, str]],
        settings: FishAudioAgentsRealtimeModelSettings,
    ) -> dict[str, Any]:
        overrides: dict[str, Any] = {}
        for path, _, value, _ in requested:
            _set_override(overrides, path, value)
        if raw_overrides := settings.get('fishaudio_agents_overrides'):
            _deep_merge(overrides, raw_overrides)

        payload: dict[str, Any] = {'agent_id': self.agent_id}
        if overrides:
            payload['overrides'] = overrides
        top_level_map: tuple[tuple[str, str], ...] = (
            ('fishaudio_agents_session_name', 'name'),
            ('fishaudio_agents_timezone', 'timezone'),
            ('fishaudio_agents_client_timezone', 'client_timezone'),
            ('fishaudio_agents_context', 'context'),
            ('fishaudio_agents_dynamic_variables', 'dynamic_variables'),
            ('fishaudio_agents_end_user_id', 'end_user_id'),
            ('fishaudio_agents_metadata', 'metadata'),
            ('fishaudio_agents_llm_extra_body', 'llm_extra_body'),
            ('fishaudio_agents_tool_events', 'tool_events'),
            ('fishaudio_agents_record_audio', 'record_audio'),
        )
        for setting_key, wire_key in top_level_map:
            if (value := settings.get(setting_key)) is not None:
                payload[wire_key] = value
        return payload

    async def _reconcile_tools(
        self,
        agent: _AgentSummary,
        tools: list[ToolDefinition],
        settings: FishAudioAgentsRealtimeModelSettings,
    ) -> None:
        tool_sync = settings.get('fishaudio_agents_tool_sync', 'error')
        if tool_sync == 'off':
            if agent.publication_state != 'live':
                raise UserError(
                    f'The Fish Audio agent {self.agent_id!r} has no published version yet. '
                    'Publish the agent before connecting.'
                )
            return
        live_version = await self._fetch_live_version()
        live_detail = await self._fetch_version_detail(live_version.version_number)
        resolved = await self._resolve_attached_tools(live_detail.tool_ids)
        live_client_tools = [tool for tool in resolved.values() if tool.tool_type == 'client']
        match tool_sync:
            case 'error':
                if mismatches := _tool_mismatches(tools, live_client_tools):
                    details = '\n'.join(f'- {mismatch}' for mismatch in mismatches)
                    raise UserError(
                        f'The tools of the Fish Audio agent {self.agent_id!r} (live v{live_version.version_number}) '
                        f'do not match this agent run:\n{details}\n'
                        "Update the agent's client tools and publish a new version, opt into "
                        "`fishaudio_agents_tool_sync='sync'` to sync and publish from Pydantic AI, "
                        "or set `fishaudio_agents_tool_sync='off'` to trust the agent."
                    )
            case 'sync':
                if not _tool_mismatches(tools, live_client_tools):
                    return
                await self._sync_and_publish_tools(live_version, tools, resolved)
            case _:
                assert_never(tool_sync)

    async def _sync_and_publish_tools(
        self,
        live_version: _AgentVersionSummary,
        tools: Sequence[ToolDefinition],
        live_resolved: dict[str, _WorkspaceToolDetail],
    ) -> None:
        # Validate every local tool BEFORE making any workspace mutation.
        owned_payloads = _validate_client_tools_for_sync(tools)

        # Refuse loudly if the draft already has unrelated unpublished edits compared to the live version.
        draft = await self._fetch_draft_config()
        if draft.config_hash != live_version.config_hash:
            raise UserError(
                f'Cannot sync tools for Fish Audio agent {self.agent_id!r}: the agent draft '
                f'(config_hash {draft.config_hash!r}) already has unpublished changes compared to the live version '
                f'(v{live_version.version_number}, config_hash {live_version.config_hash!r}). '
                "Publish or revert those draft edits in Fish Audio before using `fishaudio_agents_tool_sync='sync'`."
            )

        workspace_tools = await self._workspace_tool_listing()
        draft_tool_ids = draft.tool_ids
        preserved_ids, attached_client_ids, adoptable = _partition_workspace_tools(
            draft_tool_ids,
            workspace_tools,
            is_client=lambda t: t.tool_type == 'client',
            tool_name=lambda t: t.name,
        )
        target_tool_ids = list(preserved_ids)
        patched_attached = False
        for tool in tools:
            payload = owned_payloads[tool.name]
            existing_id = attached_client_ids.get(tool.name)
            if existing_id is None:
                target_tool_ids.append(await self._adopt_or_create_tool(tool, payload, adoptable))
                continue
            remote = live_resolved.get(existing_id) or await self._fetch_tool_detail(existing_id)
            if remote is not None and _tool_mismatches([tool], [remote]):
                if await self._tool_used_elsewhere(existing_id):
                    # Shared across agents: create a dedicated tool rather than mutating the shared one.
                    target_tool_ids.append(await self._create_client_tool(payload))
                    continue
                await self._patch_client_tool(existing_id, payload)
                patched_attached = True
            target_tool_ids.append(existing_id)

        expected_hash = await self._resolve_publish_hash(draft, patched_attached=patched_attached)
        await self._publish_tools(
            expected_config_hash=expected_hash,
            target_tool_ids=target_tool_ids,
            draft_tool_ids=draft_tool_ids,
        )

    async def _resolve_publish_hash(self, draft: _AgentDraftConfig, *, patched_attached: bool) -> str:
        if not patched_attached:
            return draft.config_hash
        refreshed = await self._fetch_draft_config()
        if refreshed.config_snapshot != draft.config_snapshot:
            raise UserError(
                f'Cannot sync tools for Fish Audio agent {self.agent_id!r}: the agent draft changed during '
                'tool sync. Publish or revert those concurrent draft edits before retrying.'
            )
        return refreshed.config_hash

    async def _adopt_or_create_tool(
        self,
        tool: ToolDefinition,
        owned_payload: dict[str, Any],
        adoptable_by_name: dict[str, list[_WorkspaceToolSummary]],
    ) -> str:
        for candidate in adoptable_by_name.get(tool.name, []):
            if await self._tool_used_elsewhere(candidate.tool_id):
                continue
            detail = await self._fetch_tool_detail(candidate.tool_id)
            if detail is not None and detail.tool_type == 'client' and not _tool_mismatches([tool], [detail]):
                return candidate.tool_id
        return await self._create_client_tool(owned_payload)

    async def _end_session_rest(self, session_id: str) -> None:
        """Best-effort server-side session teardown via REST when LiveKit join or hangup could not complete."""
        with anyio.move_on_after(_SESSION_END_REST_TIMEOUT, shield=True), contextlib.suppress(*_REST_TRANSPORT_ERRORS):
            await self._http_client.post(
                f'{self._provider.base_url}/v1/agent/sessions/{session_id}/end',
                headers=self._rest_headers(),
            )

    def _open_transport(
        self,
        url: str,
        token: str,
        *,
        input_sample_rate: int,
        output_sample_rate: int,
        connect_timeout: float,
        publish_audio: bool,
    ) -> AbstractAsyncContextManager[_LiveKitTransport]:
        return _connect_livekit(
            url,
            token,
            input_sample_rate=input_sample_rate,
            output_sample_rate=output_sample_rate,
            connect_timeout=connect_timeout,
            publish_audio=publish_audio,
        )

    @asynccontextmanager
    async def connect(
        self,
        *,
        messages: Sequence[ModelMessage],
        model_settings: RealtimeModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> AsyncGenerator[FishAudioAgentsRealtimeConnection]:
        settings = cast('FishAudioAgentsRealtimeModelSettings', self._merge_model_settings(model_settings) or {})
        self._check_settings(settings)
        instructions = session_instructions(messages, model_request_parameters)
        tools = model_request_parameters.function_tools or []
        advertised_tools, tool_choice = resolve_advertised_tools(tools, settings.get('tool_choice'))
        self._check_tool_choice(tools, advertised_tools, tool_choice)

        agent = await self._fetch_agent()
        requested_overrides = self._requested_overrides(instructions, settings)
        self._check_override_permissions(agent, requested_overrides)
        await self._reconcile_tools(agent, tools, settings)

        session_payload = self._session_payload(requested=requested_overrides, settings=settings)
        session = await self._create_session(session_payload)

        profile = self.profile
        text_output = settings.get('output_modality', 'audio') == 'text'
        handshake_timeout = settings.get('handshake_timeout', 30.0)
        opening = self._open_transport(
            session.livekit_url,
            session.token,
            input_sample_rate=profile.get('audio_input_sample_rate', 24000),
            output_sample_rate=profile.get('audio_output_sample_rate', 24000),
            connect_timeout=handshake_timeout,
            publish_audio=not text_output,
        )
        connection: FishAudioAgentsRealtimeConnection | None = None
        async with contextlib.AsyncExitStack() as stack:

            async def _end_if_unclean() -> None:
                if connection is None or not connection._ended_cleanly:  # pyright: ignore[reportPrivateUsage]
                    await self._end_session_rest(session.session_id)

            stack.push_async_callback(_end_if_unclean)
            try:
                transport = await stack.enter_async_context(opening)
            except (_LiveKitTransportError, OSError) as e:
                raise RealtimeError(model_name=self.agent_id, message=str(e)) from e
            connection = FishAudioAgentsRealtimeConnection(
                transport,
                session_id=session.session_id,
                text_output=text_output,
            )
            yield connection


# --- Connection & Codec --------------------------------------------------------------------------


class _FishAudioLifecycle(InferredLifecycle):
    """Inferred lifecycle for Fish Audio Agents (ASR/Live 3 transcribes before or alongside replies)."""

    transcripts_lag_replies = False
    untranscribed_audio_is_a_turn = False


class FishAudioAgentsRealtimeConnection(RealtimeConnection):
    """A live LiveKit WebRTC connection to a Fish Audio Agents session."""

    transport_errors = (_LiveKitTransportError, OSError)

    def __init__(
        self,
        transport: _LiveKitTransport,
        *,
        session_id: str,
        text_output: bool = False,
    ) -> None:
        self._transport = transport
        self._session_id = session_id
        self._text_output = text_output
        self._lifecycle = _FishAudioLifecycle()
        self._fire_and_forget_tool_call_ids: set[str] = set()
        self._native_calls: set[str] = set()
        self._native_part_index = 0
        self._response_open = False
        self._response_spoke = False
        self._calls_open = False
        self._calls_batch_deadline: float | None = None
        self._turn_interrupted = False
        self._agent_state: str | None = None
        self._active_agent_segments: set[str] = set()
        self._abandoned_agent_segments: set[str] = set()
        self._transcript_tail_deadline: float | None = None
        self._unspoken_reply_deadline: float | None = None
        self._pending_tool_results: set[str] = set()
        self._awaiting_post_tool_reply = False
        self._post_filler_thinking = False
        self._session_ended = False
        self._hangup_sent = False

    @property
    def model_name(self) -> str | None:
        """Always `None`: Fish Audio Agents reports no per-turn LLM id over LiveKit, so responses carry the agent id."""
        return None

    @property
    def session_id(self) -> str:
        """The server-assigned Fish Audio session id, for post-hoc lookup via `GET /v1/agent/sessions/{session_id}`."""
        return self._session_id

    @property
    def _ended_cleanly(self) -> bool:
        """Whether the server announced `session.ended` or the connection delivered `user.hangup`."""
        return self._session_ended or self._hangup_sent

    @property
    def reconnect_restores_in_flight_state(self) -> bool:
        """`False`: LiveKit reconnects at transport level, but Fish Audio does not replay dropped data-channel frames."""
        return False

    @property
    def _speech_spans_tool_calls(self) -> bool:
        # Fish Audio emits `client_tool.call` while still streaming a filler sentence (checked live),
        # so a tool call must not split the active `SpeechPart` mid-sentence.
        return True

    def _tool_call_unanswered(self, tool_call_id: str) -> None:
        self._pending_tool_results.discard(tool_call_id)

    async def send(self, content: RealtimeInput) -> Sequence[LifecycleEvent]:
        """Send audio, text turns, interrupts, or client tool results to the Fish Audio agent."""
        with self._lifecycle.sending(content) as input_id:
            sent = await self._send(content)
        if not sent:
            self._lifecycle.input_unanswerable(input_id)
        return self._lifecycle.take_pending()

    async def _send(self, content: RealtimeInput) -> bool:
        if isinstance(content, BinaryAudio):
            require_pcm_audio(content, provider_name=_PROVIDER_LABEL)
            await self._transport.send_audio(content.data)
            return True
        if isinstance(content, str):
            payload: dict[str, Any] = {'type': 'user.message', 'text': content}
            if self._text_output:
                payload['audio'] = False
            await self._publish_client_event(payload)
            self._awaiting_post_tool_reply = False
            return True
        if isinstance(content, CancelResponse):
            await self._publish_client_event({'type': 'user.interrupt'})
            self._awaiting_post_tool_reply = False
            if self._response_open:
                self._turn_interrupted = True
            return True
        if isinstance(content, ToolResult):
            return await self._send_tool_result(content)
        if isinstance(content, TextContext):
            raise UserError(
                f'{_PROVIDER_LABEL} does not support non-responding context (`respond=False`); '
                'send text with `respond=True` instead.'
            )
        raise UserError(f'{_PROVIDER_LABEL} does not support {type(content).__name__} input.')

    async def _send_tool_result(self, content: ToolResult) -> bool:
        if content.tool_call_id in self._fire_and_forget_tool_call_ids:
            self._fire_and_forget_tool_call_ids.discard(content.tool_call_id)
            return False
        result = self._render_tool_output(content)
        payload: dict[str, Any] = {
            'type': 'client_tool.result',
            'callId': content.tool_call_id,
            'result': result,
        }
        if content.failed:
            payload['isError'] = True
        encoded = to_json(payload)
        if len(encoded) > _MAX_TOOL_RESULT_PAYLOAD_BYTES:
            # Fish Audio's LiveKit data channel rejects packets over ~60 KB. Raising `UserError` lets
            # `RealtimeSession` send the fixed generic error result and record that same failure in
            # history, matching the media-rejection precedent in `_render_tool_output`.
            raise UserError(
                f'Tool result exceeded {_PROVIDER_LABEL} data-channel size limit '
                f'({len(encoded)} bytes > {_MAX_TOOL_RESULT_PAYLOAD_BYTES} bytes).'
            )
        await self._transport.publish_data(encoded, topic=_CLIENT_EVENT_TOPIC)
        self._pending_tool_results.discard(content.tool_call_id)
        if not self._text_output and not self._response_open and not self._pending_tool_results:
            self._awaiting_post_tool_reply = True
        return True

    def _render_tool_output(self, result: ToolResult) -> Any:
        output = result.output
        if not result.content:
            return _parse_json_or_str(output)
        text_content: list[str] = []
        for item in result.content:
            if isinstance(item, str):
                text_content.append(item)
            elif isinstance(item, TextContent):
                text_content.append(item.content)
            elif isinstance(item, CachePoint):
                continue
            elif isinstance(item, (ImageUrl, AudioUrl, DocumentUrl, VideoUrl, BinaryContent, UploadedFile)):
                raise UserError(
                    f'{_PROVIDER_LABEL} tool results are text-only, so `{type(item).__name__}` content '
                    'attached to a tool return cannot be delivered. Return text instead, or use a realtime '
                    'provider that supports tool-result media.'
                )
            else:
                assert_never(item)
        return '\n\n'.join(part for part in (output, *text_content) if part)

    async def _publish_client_event(self, payload: dict[str, Any]) -> None:
        await self._transport.publish_data(to_json(payload), topic=_CLIENT_EVENT_TOPIC)

    async def _end_session(self) -> AsyncIterator[SessionUsage]:
        """Send a best-effort graceful `user.hangup` before closing the LiveKit room."""
        if not self._session_ended and self._transport.is_connected and not self._transport.is_reconnecting:
            with contextlib.suppress(*self.transport_errors):
                await self._publish_client_event({'type': 'user.hangup'})
                self._hangup_sent = True
        return
        yield  # pragma: no cover

    # --- Receive loop & event mapping -------------------------------------------------------------

    async def frames(self) -> AsyncIterator[RealtimeFrame]:
        read: asyncio.Task[_TransportEvent] | None = None
        try:
            while True:
                if read is None:
                    read = asyncio.create_task(self._transport.next_event())
                timeout = self._next_timeout()
                if timeout is not None and timeout <= 0.0:
                    yield self._frame(self._on_timeout())
                    continue
                done, _ = await asyncio.wait({read}, timeout=timeout)
                if not done:
                    yield self._frame(self._on_timeout())
                    continue
                finished, read = read, None
                try:
                    transport_event = finished.result()
                except self.transport_errors as e:
                    yield self._connection_lost(str(e))
                    return
                frame, stop = self._handle_transport_event(transport_event)
                if frame:
                    yield frame
                if stop:
                    return
        finally:
            if read is not None:
                await _utils.cancel_and_drain(read)

    def _next_timeout(self) -> float | None:
        deadlines = [
            d
            for d in (self._calls_batch_deadline, self._transcript_tail_deadline, self._unspoken_reply_deadline)
            if d is not None
        ]
        if not deadlines:
            return None
        return max(0.0, min(deadlines) - asyncio.get_running_loop().time())

    def _abandon_active_segments(self) -> None:
        self._abandoned_agent_segments.update(self._active_agent_segments)
        self._active_agent_segments.clear()

    def _on_timeout(self) -> list[RealtimeCodecEvent]:
        if self._calls_batch_deadline is not None:
            return self._end_calls()
        if self._transcript_tail_deadline is not None:
            self._transcript_tail_deadline = None
            self._abandon_active_segments()
            return self._finish_open_turn(interrupted=self._turn_interrupted)
        self._unspoken_reply_deadline = None
        return self._finish_open_turn(interrupted=self._turn_interrupted)

    def _handle_transport_event(self, event: _TransportEvent) -> tuple[RealtimeFrame, bool]:
        if isinstance(event, _DisconnectEvent):
            if self._session_ended:
                return [], True
            detail = f' ({event.reason})' if event.reason else ''
            return self._connection_lost(f'LiveKit room disconnected{detail}'), True
        if isinstance(event, _ReconnectEvent):
            return self._handle_reconnect(event), False
        if isinstance(event, _DataEvent):
            return self._handle_data_event(event)
        if isinstance(event, _AudioChunkEvent):
            return self._handle_audio_chunk(event), False
        if isinstance(event, _TranscriptionEvent):
            return self._handle_transcription(event), False
        if isinstance(event, _AgentStateEvent):
            return self._handle_agent_state(event), False
        assert_never(event)

    def _handle_reconnect(self, event: _ReconnectEvent) -> RealtimeFrame:
        if event.phase == 'reconnecting':
            return []
        # LiveKit reconnected at transport level, but Fish Audio guarantees no data-channel replay.
        ended = self._end_calls() if self._calls_open else []
        self._reset_turn_state()
        return self._name_session(
            [
                *(self._lifecycle.frame_for(ended) if ended else []),
                *self._lifecycle.connection_lost(),
                RealtimeSessionReconnectEvent(state_restored=False),
            ]
        )

    def _handle_data_event(self, event: _DataEvent) -> tuple[RealtimeFrame, bool]:
        if event.topic != _AGENT_EVENT_TOPIC:
            return [], False
        try:
            data = _loads_obj(event.payload)
            parsed = self._parse_agent_event(data)
            if isinstance(parsed, _ClientToolCallEvent) and not isinstance(parsed.params, str):
                # Validate JSON serialization before mutating any turn/lifecycle state so deeply
                # nested `params` (pydantic-core raises `PydanticSerializationError`, a `ValueError`)
                # surface as a recoverable session error instead of crashing `frames()`.
                parsed = parsed.model_copy(update={'params': to_json(parsed.params or {}).decode()})
        except (UnicodeDecodeError, ValueError, RecursionError) as e:
            # Frame validation failed BEFORE any turn/lifecycle state was mutated.
            error_event = RealtimeSessionErrorEvent(
                message=f'Failed to parse {_PROVIDER_LABEL} event: {e}', recoverable=True
            )
            return self._frame([error_event]), False
        if parsed is None:
            # Unknown event type: ignore per Fish Audio forward-compatibility rules.
            return [], False
        if isinstance(parsed, _SessionEndedEvent):
            return self._handle_session_ended(parsed), True
        if (
            isinstance(parsed, (_ToolStartedEvent, _ToolCompletedEvent, _ToolFailedEvent))
            and parsed.tool_source == 'client'
        ):
            # Fish Audio emits `tool.*` alongside `client_tool.call` when `tool_events=True`;
            # ignore client-sourced lifecycle events before flushing parallel `_calls_open`.
            return [], False
        ended = (
            self._end_calls()
            if self._calls_open and not self._response_open and not isinstance(parsed, _ClientToolCallEvent)
            else []
        )
        mapped = self._apply_agent_event(parsed)
        return (self._frame([*ended, *mapped]) if ended or mapped else []), False

    @staticmethod
    def _parse_agent_event(
        data: dict[str, Any],
    ) -> (
        _ClientToolCallEvent
        | _ToolStartedEvent
        | _ToolCompletedEvent
        | _ToolFailedEvent
        | _AgentErrorEvent
        | _SessionEndedEvent
        | None
    ):
        event_type = data.get('type')
        if event_type == 'client_tool.call':
            return _ClientToolCallEvent.model_validate(data)
        if event_type == 'tool.started':
            return _ToolStartedEvent.model_validate(data)
        if event_type == 'tool.completed':
            return _ToolCompletedEvent.model_validate(data)
        if event_type == 'tool.failed':
            return _ToolFailedEvent.model_validate(data)
        if event_type == 'error':
            return _AgentErrorEvent.model_validate(data)
        if event_type == 'session.ended':
            return _SessionEndedEvent.model_validate(data)
        return None

    def _apply_agent_event(
        self,
        event: _ClientToolCallEvent | _ToolStartedEvent | _ToolCompletedEvent | _ToolFailedEvent | _AgentErrorEvent,
    ) -> list[RealtimeCodecEvent]:
        if isinstance(event, _ClientToolCallEvent):
            return self._map_client_tool_call(event)
        if isinstance(event, _ToolStartedEvent):
            return self._map_tool_started(event)
        if isinstance(event, _ToolCompletedEvent):
            return self._map_tool_completed(event)
        if isinstance(event, _ToolFailedEvent):
            return self._map_tool_failed(event)
        if isinstance(event, _AgentErrorEvent):
            return [
                RealtimeSessionErrorEvent(
                    message=f'{_PROVIDER_LABEL} error: {event.code}',
                    # `internal_error` means the agent runtime itself failed, so a retry hits the same failure.
                    recoverable=event.code != 'internal_error',
                )
            ]
        assert_never(event)

    def _map_client_tool_call(self, call: _ClientToolCallEvent) -> list[RealtimeCodecEvent]:
        # Keep `_response_open` when the agent is mid-filler (`speaking`) so the rest of the filler
        # stays in this same tool-calling response instead of starting a premature post-tool reply.
        if self._agent_state != 'speaking':
            self._response_open = False
            self._response_spoke = False
        self._turn_interrupted = False
        self._transcript_tail_deadline = None
        self._unspoken_reply_deadline = None
        self._awaiting_post_tool_reply = False
        self._post_filler_thinking = False
        if call.expects_response:
            self._pending_tool_results.add(call.call_id)
        else:
            self._fire_and_forget_tool_call_ids.add(call.call_id)
        assert isinstance(call.params, str)
        args = call.params
        self._calls_open = True
        if not self._response_open and self._calls_batch_deadline is None:
            self._calls_batch_deadline = asyncio.get_running_loop().time() + _TOOL_CALL_BATCH_WINDOW
        return [ToolCall(tool_call_id=call.call_id, tool_name=call.tool_name, args=args, response_usage_follows=True)]

    @staticmethod
    def _native_tool_name(tool_source: str, tool_name: str) -> str:
        if tool_source == 'mcp':
            return MCPServerTool.kind
        return f'{tool_source}:{tool_name}' if tool_source else tool_name

    @staticmethod
    def _native_tool_args(tool_source: str, tool_name: str, raw_input: str | None) -> Any:
        empty: dict[str, Any] = {}
        parsed_input: Any = _parse_json_or_str(raw_input) or empty
        if tool_source == 'mcp':
            return {'action': 'call_tool', 'tool_name': tool_name, 'tool_args': parsed_input}
        return parsed_input

    def _map_tool_started(self, event: _ToolStartedEvent) -> list[RealtimeCodecEvent]:
        self._native_calls.add(event.call_id)
        part = NativeToolCallPart(
            tool_name=self._native_tool_name(event.tool_source, event.tool_name),
            args=self._native_tool_args(event.tool_source, event.tool_name, event.input),
            tool_call_id=event.call_id,
            provider_name='fishaudio',
        )
        return self._native_part(part)

    def _map_tool_completed(self, event: _ToolCompletedEvent) -> list[RealtimeCodecEvent]:
        tool_name = self._native_tool_name(event.tool_source, event.tool_name)
        events = self._ensure_native_call(event.call_id, event.tool_source, event.tool_name, event.input)
        return_part = NativeToolReturnPart(
            tool_name=tool_name,
            content=_parse_json_or_str(event.output),
            tool_call_id=event.call_id,
            provider_name='fishaudio',
            outcome='success',
        )
        return [*events, *self._native_part(return_part)]

    def _map_tool_failed(self, event: _ToolFailedEvent) -> list[RealtimeCodecEvent]:
        tool_name = self._native_tool_name(event.tool_source, event.tool_name)
        events = self._ensure_native_call(event.call_id, event.tool_source, event.tool_name, event.input)
        return_part = NativeToolReturnPart(
            tool_name=tool_name,
            content=event.error or 'Tool execution failed',
            tool_call_id=event.call_id,
            provider_name='fishaudio',
            outcome='failed',
        )
        return [*events, *self._native_part(return_part)]

    def _ensure_native_call(
        self, call_id: str, tool_source: str, raw_tool_name: str, raw_input: str | None
    ) -> list[RealtimeCodecEvent]:
        if call_id in self._native_calls:
            self._native_calls.discard(call_id)
            return []
        # Missed `tool.started` (e.g. after reconnect with no replay): synthesize call part from terminal fields.
        call_part = NativeToolCallPart(
            tool_name=self._native_tool_name(tool_source, raw_tool_name),
            args=self._native_tool_args(tool_source, raw_tool_name, raw_input),
            tool_call_id=call_id,
            provider_name='fishaudio',
        )
        return self._native_part(call_part)

    def _native_part(self, part: NativeToolCallPart | NativeToolReturnPart) -> list[RealtimeCodecEvent]:
        self._response_open = True
        index = self._native_part_index
        self._native_part_index += 1
        return [PartStartEvent(index=index, part=part), PartEndEvent(index=index, part=part)]

    def _flush_calls_before_agent_speech(self, *, spoke: bool, has_content: bool = True) -> list[RealtimeCodecEvent]:
        if not self._calls_open or self._response_open:
            return []
        if self._pending_tool_results:
            # While any client tool result is still unsent, incoming agent output is pre-tool filler
            # for the same response rather than the post-tool reply; keep it with the open calls.
            if has_content:
                self._calls_batch_deadline = None
                if spoke:
                    self._response_open = True
                    self._response_spoke = True
                    self._unspoken_reply_deadline = None
            return []
        return self._end_calls()

    def _handle_audio_chunk(self, event: _AudioChunkEvent) -> RealtimeFrame:
        # LiveKit's remote agent audio track continuously emits silent PCM frames while idle, listening,
        # or thinking; gate playback on `lk.agent.state == 'speaking'` so idle silence never opens a turn.
        if self._text_output or self._agent_state != 'speaking' or not event.data:
            return []
        ended = self._flush_calls_before_agent_speech(spoke=True)
        self._response_open = True
        self._response_spoke = True
        self._unspoken_reply_deadline = None
        return self._frame([*ended, AudioDelta(data=event.data)])

    def _handle_transcription(self, event: _TranscriptionEvent) -> RealtimeFrame:
        if event.participant_identity == self._transport.local_identity:
            return self._handle_user_transcription(event)
        return self._handle_agent_transcription(event)

    def _handle_user_transcription(self, event: _TranscriptionEvent) -> RealtimeFrame:
        ended: list[RealtimeCodecEvent] = []
        if self._calls_open and not self._response_open:
            ended.extend(self._end_calls())
        self._awaiting_post_tool_reply = False
        if self._post_filler_thinking:
            self._post_filler_thinking = False
            self._abandon_active_segments()
            ended.extend(self._finish_open_turn(interrupted=self._turn_interrupted))
        # Fish Audio's LiveKit protocol emits no wire-level voice-barge-in marker (checked live:
        # voice barge-in and normal completion close `lk.transcription` and flip `lk.agent.state`
        # identically, while agent transcripts can run ahead of audio playback). Never infer an
        # interruption from user transcription alone; only explicit `CancelResponse` or non-clean
        # `session.ended` marks a response interrupted.
        transcript = InputTranscript(
            text=event.text,
            is_final=event.is_final,
            item_id=event.segment_id,
            cumulative=True,
        )
        return self._frame([*ended, transcript])

    def _handle_agent_transcription(self, event: _TranscriptionEvent) -> RealtimeFrame:
        segment_key = event.segment_id or '__default__'
        if segment_key in self._abandoned_agent_segments:
            if event.stream_closed:
                self._abandoned_agent_segments.discard(segment_key)
            return []
        ended = self._flush_calls_before_agent_speech(spoke=False, has_content=bool(event.text))
        if event.stream_started:
            self._active_agent_segments.add(segment_key)
        if event.stream_closed:
            self._active_agent_segments.discard(segment_key)

        mapped = self._map_agent_transcript_delta(event) if event.is_delta else self._map_agent_transcript_end(event)
        codec_events = [*ended, *mapped]
        return self._frame(codec_events) if codec_events else []

    def _map_agent_transcript_delta(self, event: _TranscriptionEvent) -> list[RealtimeCodecEvent]:
        if not event.text:
            return []
        self._response_open = True
        if self._agent_state == 'speaking':
            self._response_spoke = True
            self._unspoken_reply_deadline = None
        return [
            OutputTranscript(
                text=event.text,
                is_final=False,
                output_text=self._text_output,
                item_id=event.segment_id,
            )
        ]

    def _map_agent_transcript_end(self, event: _TranscriptionEvent) -> list[RealtimeCodecEvent]:
        if not event.is_final:
            if event.stream_closed and self._transcript_tail_deadline is not None and not self._active_agent_segments:
                self._transcript_tail_deadline = None
                return self._finish_open_turn(interrupted=self._turn_interrupted)
            return []
        events: list[RealtimeCodecEvent] = []
        if event.text:
            self._response_open = True
            if self._agent_state == 'speaking':
                self._response_spoke = True
                self._unspoken_reply_deadline = None
        if self._response_open or event.text:
            events.append(
                OutputTranscript(
                    text=event.text,
                    is_final=True,
                    output_text=self._text_output,
                    item_id=event.segment_id,
                )
            )
        should_finalize = not self._active_agent_segments and (
            self._text_output
            or self._transcript_tail_deadline is not None
            or (self._response_spoke and self._agent_state in ('listening', 'idle'))
        )
        if should_finalize:
            self._transcript_tail_deadline = None
            self._unspoken_reply_deadline = None
            events.extend(self._finish_open_turn(interrupted=self._turn_interrupted))
        elif (
            not self._text_output
            and not self._active_agent_segments
            and self._response_open
            and not self._response_spoke
            and self._agent_state in ('listening', 'idle')
        ):
            # Fixed openers can deliver and close `lk.transcription` while `lk.agent.state` is still
            # `'listening'`, before `'speaking'` and audio begin. Wait for `'speaking'` → `'listening'`
            # rather than splitting transcript and audio across two responses, with a bounded fallback
            # in case a reply never enters `'speaking'`.
            self._unspoken_reply_deadline = asyncio.get_running_loop().time() + _UNSPOKEN_REPLY_GRACE
        return events

    def _starting_new_reply(self, state: str) -> bool:
        return state == 'speaking' or (self._text_output and state == 'thinking')

    def _finished_reply(self, previous: str | None, state: str) -> bool:
        if previous == 'speaking' and state in ('listening', 'idle', 'thinking'):
            return True
        return (
            (self._text_output or self._post_filler_thinking)
            and previous == 'thinking'
            and state in ('listening', 'idle')
        )

    def _close_reply_on_state_change(self, previous: str | None, state: str) -> list[RealtimeCodecEvent]:
        if not self._response_open or not self._finished_reply(previous, state):
            return []
        if (
            state == 'thinking'
            and self._awaiting_post_tool_reply
            and not self._calls_open
            and not self._turn_interrupted
        ):
            # Audio-mode `client_tool.result` sent before pre-tool filler arrived: the filler finishes
            # with `speaking -> thinking` while the post-tool answer is prepared, so keep the turn
            # open until `'listening'`/`'idle'` instead of closing the filler as a solo turn.
            self._awaiting_post_tool_reply = False
            self._post_filler_thinking = True
            return []
        self._post_filler_thinking = False
        if self._active_agent_segments and not self._starting_new_reply(state):
            self._transcript_tail_deadline = asyncio.get_running_loop().time() + _TRANSCRIPT_TAIL_GRACE
            return []
        self._abandon_active_segments()
        return self._finish_open_turn(interrupted=self._turn_interrupted)

    def _handle_agent_state(self, event: _AgentStateEvent) -> RealtimeFrame:
        previous = self._agent_state
        self._agent_state = event.state
        ended = self._flush_calls_before_agent_speech(spoke=True) if event.state == 'speaking' else []
        if self._transcript_tail_deadline is not None and self._starting_new_reply(event.state):
            # New reply starting before an earlier hung transcript segment closed: close the previous turn now
            # so the old deadline cannot fire mid-speech and split the new turn.
            self._abandon_active_segments()
            ended.extend(self._finish_open_turn(interrupted=self._turn_interrupted))
        if self._response_open and event.state == 'speaking':
            self._response_spoke = True
            self._unspoken_reply_deadline = None
            self._post_filler_thinking = False
        ended.extend(self._close_reply_on_state_change(previous, event.state))
        return self._frame(ended) if ended else []

    def _handle_session_ended(self, event: _SessionEndedEvent) -> RealtimeFrame:
        self._session_ended = True
        is_error = event.reason in _ERROR_END_REASONS
        ended: list[RealtimeCodecEvent] = []
        if self._response_open:
            ended.extend(
                self._finish_open_turn(
                    interrupted=self._turn_interrupted or is_error,
                    provider_details={'end_reason': event.reason},
                )
            )
        elif self._calls_open:
            ended.extend(self._end_calls())
        self._reset_turn_state()
        frame: RealtimeFrame = [
            *(self._lifecycle.frame_for(ended) if ended else []),
            *self._lifecycle.connection_lost(),
        ]
        if is_error:
            frame.append(
                RealtimeSessionErrorEvent(
                    message=f'{_PROVIDER_LABEL} session ended: {event.reason}',
                    recoverable=False,
                )
            )
        return self._name_session(frame)

    def _finish_open_turn(
        self, *, interrupted: bool, provider_details: dict[str, Any] | None = None
    ) -> list[RealtimeCodecEvent]:
        """Close the active spoken turn, ending it with `SessionUsage` if it also made client tool calls."""
        if self._calls_open and not interrupted:
            return self._end_calls()
        return self._finalize_response(interrupted=interrupted, provider_details=provider_details)

    def _end_calls(self) -> list[RealtimeCodecEvent]:
        self._calls_open = False
        self._calls_batch_deadline = None
        self._response_open = False
        self._response_spoke = False
        self._turn_interrupted = False
        self._transcript_tail_deadline = None
        self._unspoken_reply_deadline = None
        self._post_filler_thinking = False
        self._native_part_index = 0
        return [SessionUsage(usage=RequestUsage(unmeasured_requests=1), response_scoped=True)]

    def _finalize_response(
        self, *, interrupted: bool, provider_details: dict[str, Any] | None = None
    ) -> list[RealtimeCodecEvent]:
        had_calls = self._calls_open
        self._calls_open = False
        self._turn_interrupted = False
        self._calls_batch_deadline = None
        self._transcript_tail_deadline = None
        self._unspoken_reply_deadline = None
        self._awaiting_post_tool_reply = False
        self._post_filler_thinking = False
        if not self._response_open:
            return []
        self._response_open = False
        self._response_spoke = False
        self._native_part_index = 0
        done = ResponseDone(interrupted=interrupted, provider_details=provider_details)
        if had_calls:
            # `InferredLifecycle._calls_usage` treats a response-scoped `SessionUsage` while
            # `_calls_awaiting_usage` is set as a normal tool-call completion; close the
            # interrupted turn with `ResponseDone` first and record the unmeasured request after.
            return [done, SessionUsage(usage=RequestUsage(unmeasured_requests=1), response_scoped=False)]
        return [SessionUsage(usage=RequestUsage(unmeasured_requests=1), response_scoped=True), done]

    def _reset_turn_state(self) -> None:
        self._response_open = False
        self._response_spoke = False
        self._calls_open = False
        self._calls_batch_deadline = None
        self._turn_interrupted = False
        self._transcript_tail_deadline = None
        self._unspoken_reply_deadline = None
        self._active_agent_segments.clear()
        self._abandoned_agent_segments.clear()
        self._pending_tool_results.clear()
        self._awaiting_post_tool_reply = False
        self._post_filler_thinking = False
        self._native_calls.clear()
        self._native_part_index = 0

    def _frame(self, events: list[RealtimeCodecEvent]) -> RealtimeFrame:
        return self._name_session(self._lifecycle.frame_for(events))

    def _name_session(self, frame: RealtimeFrame) -> RealtimeFrame:
        return [
            replace(event, provider_details={'session_id': self._session_id, **(event.provider_details or {})})
            if isinstance(event, ResponseEnded)
            else event
            for event in frame
        ]

    def _connection_lost(self, detail: str) -> RealtimeFrame:
        ended = self._end_calls() if self._calls_open else []
        self._reset_turn_state()
        return self._name_session(
            [
                *(self._lifecycle.frame_for(ended) if ended else []),
                *self._lifecycle.connection_lost(),
                RealtimeSessionErrorEvent(message=f'{_PROVIDER_LABEL} connection closed: {detail}', recoverable=False),
            ]
        )
