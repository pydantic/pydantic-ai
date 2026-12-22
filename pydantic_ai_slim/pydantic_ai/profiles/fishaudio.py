from __future__ import annotations as _annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..realtime.profiles import RealtimeModelProfile


def fishaudio_agents_realtime_model_profile(model_name: str) -> RealtimeModelProfile:
    """Get the realtime model profile for a Fish Audio hosted voice agent.

    The "model name" is a Fish Audio agent id, so nothing about the underlying LLM or speech engine
    can be inferred from it: every capability fact below describes the Fish Audio Agents platform
    and its LiveKit wire protocol, which is shared across hosted agents.
    """
    del model_name
    return {
        # Per-turn text output is supported via `"audio": false` on `user.message` (no speech is
        # synthesized and the reply arrives over `lk.transcription`). There is no session-wide
        # text-only toggle on `POST /v1/agent/sessions`.
        'supports_text_output': True,
        # Fish Audio Agents' LiveKit wire protocol carries audio tracks and JSON events only; no image input.
        'supports_image_input': False,
        # Turn-taking is owned server-side by the agent's turn detector or Live 3 full-duplex engine;
        # there is no push-to-talk commit/create verb on `client-event`.
        'supports_manual_turn_control': False,
        # `client-event` accepts `{"type": "user.interrupt"}` to interrupt the agent's active speech.
        'supports_interruption': True,
        # The server itself closes interrupted `lk.transcription` segments at the words actually spoken;
        # there is no client-side `played_ms` truncation verb.
        'supports_output_truncation': False,
        # Neither `POST /v1/agent/sessions` nor `client-event` supports seeding prior conversation history.
        'supports_session_seeding': False,
        # `client-event` has no mid-session system prompt channel; mid-session system prompts are sent
        # `<system>`-tagged as `user.message`.
        'supports_system_messages': False,
        # `client-event` has no non-responding context verb (`send(..., respond=False)` raises),
        # so mid-session instruction refreshes warn once and keep the opening instructions.
        'supports_context_input': False,
        # Fish Audio Agents connects over LiveKit WebRTC directly rather than OpenAI/Azure's
        # browser-SDP-offer + control-plane sideband API.
        'supports_webrtc': False,
        'supports_thinking': False,
        # Client tools with `expects_response: true` suspend the agent's tool call until `client_tool.result`
        # arrives or the tool's timeout elapses.
        'async_tool_call_mode': 'never',
        # Client tools are workspace resources pinned to the agent's published version and cannot be revealed
        # mid-session.
        'supports_tool_updates': False,
        'supported_native_tools': frozenset(),
        # The protocol reports agent pipeline state (`lk.agent.state`) and transcripts (`lk.transcription`),
        # not explicit user speech start/stop VAD events.
        'emits_input_speech_events': False,
        'output_speech_timestamp_granularity': None,
        # Fish Audio's wire protocol has no explicit end-of-response frame: turn boundaries are synthesized
        # from `lk.agent.state` transitions and final `lk.transcription` segment closure.
        'synthesizes_turn_boundary': True,
        'responses_are_requests': True,
        # No token usage or context consumption is reported over the LiveKit session; session records are
        # fetched post-hoc via `GET /v1/agent/sessions/{session_id}`.
        'response_usage_covers_context': False,
        'context_window': None,
        # LiveKit WebRTC resamples internally to/from Opus; 24 kHz mono PCM16 matches Pydantic AI's
        # default realtime audio rate and can be overridden via `profile=`.
        'audio_input_sample_rate': 24000,
        'audio_output_sample_rate': 24000,
    }
