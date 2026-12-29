# Pydantic AI vs LiveKit Agents

LiveKit Agents is a voice-agent framework built on LiveKit's WebRTC transport: rooms, SIP telephony, turn detection, noise cancellation, mid-call handoffs, and plugins for STT, LLM and TTS vendors, with a cascaded pipeline as the default. Pydantic AI's [realtime support](../realtime/overview.md) is a speech-to-speech agent loop on six providers behind one API, and it is the same typed [`Agent`][pydantic_ai.Agent] that runs as text, in a [web chat](../web.md) or behind your API: the call uses the same tools, dependencies and [capabilities](../realtime/capabilities.md), becomes ordinary message history you can [hand to a text agent](../realtime/history.md#handing-off-to-a-text-agent) for structured output, and is traced end to end in [Logfire](https://pydantic.dev/logfire). You bring the transport; with LiveKit, the transport is the product.

Pydantic AI is one part of a stack: the [Harness SDK](https://pydantic.dev/docs/ai/harness/) for capabilities and complete agents, [Pax](../harness/pax.md) to run any of your agents in a coding terminal, [Pydantic Evals](../evals.md) for evaluation, [Pydantic Graph](../graph.md) for graph-based workflows, [Pydantic Logfire](https://pydantic.dev/logfire) for observability, and [Pydantic](https://pydantic.dev/docs/validation/latest/get-started/) itself for validation. The tables below cover the whole of it.

## Framework

| | LiveKit Agents | Pydantic AI and [Harness SDK](https://pydantic.dev/docs/ai/harness/) |
|---|---|---|
| Language | Python (also Node) | Python |
| License | Apache-2.0 | MIT |
| Model providers | Many (plugins) | [Many](../models/overview.md) |
| Extensibility | Pipeline nodes (`stt_node`, `llm_node`, …) | [Capabilities and toolsets](../extensibility.md); [120+ with the Harness SDK](https://pydantic.dev/docs/ai/harness/) |
| Harnesses | Build your own | Built-in [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) and [`Researcher`](https://pydantic.dev/docs/ai/harness/researcher/), or compose your own |
| Observability | OpenTelemetry | [OpenTelemetry](../logfire.md#using-opentelemetry), including [Pydantic Logfire](https://pydantic.dev/logfire) |
| Enterprise support | With a [LiveKit Cloud plan](https://livekit.com/pricing) | [For the framework itself](../enterprise-support.md), no platform required |
| Durable execution | No | [Ten integrations](../durable_execution/overview.md) |
| Interfaces | WebRTC rooms, telephony, text sessions | [Pax](../harness/pax.md) coding terminal (`pax --agent` runs yours), [legacy CLI](../cli.md) (`clai`), [web chat](../web.md), [AG-UI](../ui/ag-ui.md), [Vercel AI](../ui/vercel-ai.md), [ACP](https://pydantic.dev/docs/ai/harness/acp/) (experimental), [GitHub Agentic Workflows](https://pydantic.dev/docs/ai/harness/gh-aw/) |
| Realtime voice | Speech-to-speech and cascaded STT + LLM + TTS | [Speech-to-speech](../realtime/overview.md), six providers |
| Evals | Yes | [Pydantic Evals](../evals.md) |
| Image generation | No | [Image Generation](../image-generation.md) |

## Realtime, side by side

Our realtime support means speech-to-speech models: one persistent connection, audio in and audio out, on the six providers below. LiveKit also runs a cascaded pipeline you compose from plugins; we don't build one in, though [ElevenLabs Agents](../realtime/elevenlabs.md#elevenlabs-agents), [Fish Audio](../realtime/fishaudio.md)'s cascaded agents (alongside its Live 3 speech-to-speech engine), and [Azure AI Voice Live](../realtime/azure.md#azure-ai-voice-live)'s cascade models run hosted ones. If you are choosing a voice stack, these are the rows that decide it:

| | LiveKit Agents | Pydantic AI |
|---|---|---|
| Speech-to-speech providers | Plugins for several providers | [Six](../realtime/overview.md#provider-support) behind one API: OpenAI, Azure OpenAI, Gemini Live, xAI, ElevenLabs, Fish Audio |
| Cascaded STT + LLM + TTS | Yes, the default; dozens of STT and TTS plugins | Hosted only, via [ElevenLabs Agents](../realtime/elevenlabs.md#elevenlabs-agents), [Fish Audio](../realtime/fishaudio.md) (also supports Live 3), or [Azure AI Voice Live](../realtime/azure.md#azure-ai-voice-live); otherwise [compose it yourself](../realtime/overview.md#other-ways-to-build-voice) around a text agent |
| Audio transport | WebRTC rooms via LiveKit server or Cloud | Yours: [browser WebRTC sideband or WebSocket relay](../realtime/deployment.md) |
| Telephony | SIP in and out, DTMF, transfers; numbers on Cloud | [Bridge Twilio Media Streams](../realtime/deployment.md#twilio-media-streams) to a session |
| Turn detection | Silero VAD, own turn-detector model, adaptive interruption | [Provider turn detection, barge-in, push-to-talk](../realtime/turns.md) |
| Noise cancellation | Krisp and ai-coustics plugins; enhanced models on Cloud | Provider-side only |
| Hand off to another agent mid-call | Yes, context carried over | No; [delegate from a tool](../realtime/tools.md#delegating-work-during-a-call) instead |
| Tools mid-call | `@function_tool`, MCP | [The same tools, toolsets and dependencies](../realtime/tools.md) as a text agent |
| Capabilities mid-call | `DecisionGuardrail` (beta) can block a reply or steer a turn's instructions, tool calls and tool choice | [Capabilities and hooks](../realtime/capabilities.md), with documented limits |
| After the call | `session.history`, `SessionReport` JSON | [`Agent.run()` on the call's history](../realtime/history.md#handing-off-to-a-text-agent) for structured output or follow-up; a LiveKit call's history [converts too](#handing-a-livekit-call-to-pydantic-ai) |
| Observability | OpenTelemetry; Insights on Cloud | [OpenTelemetry](../realtime/observability.md): session, turn and tool spans, usage attributed per response |
| Evals | pytest framework with an LLM judge; simulations on Cloud | [Pydantic Evals](../evals.md) on the text hand-off; nothing realtime-specific yet |
| Deployment | Agent server, dispatch, jobs; Cloud or self-host | Your process, your backend; [Hosting the backend](../realtime/deployment.md#hosting) covers long-lived sessions, routing, and draining |
| The same agent without voice | Text-only sessions, still a room and a server | [`run()`, CLI, web chat, AG-UI, Vercel AI](../interfaces.md) |

## Handing a LiveKit call to Pydantic AI

If you keep LiveKit's cascaded pipeline for the call, you can still use a Pydantic AI agent afterwards for structured output or follow-up. LiveKit records the call as a `ChatContext` in `AgentSession.history`, not as Pydantic AI [message history](../message-history.md), so convert its items to [`ModelRequest`][pydantic_ai.messages.ModelRequest]s and [`ModelResponse`][pydantic_ai.messages.ModelResponse]s first:

```python {test="skip - needs livekit-agents, which the docs tests do not install" typecheck="skip - livekit-agents is not installed in the test environment"}
from livekit.agents import AgentSession, llm
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)


def to_model_messages(chat_ctx: llm.ChatContext) -> list[ModelMessage]:
    messages: list[ModelMessage] = []
    for item in chat_ctx.items:
        if isinstance(item, llm.ChatMessage):
            text = item.text_content  # the transcript; images and audio are dropped
            if not text or item.role in ('system', 'developer'):
                continue  # the LiveKit agent's instructions; the text agent has its own
            if item.role == 'user':
                messages.append(ModelRequest(parts=[UserPromptPart(text)]))
            else:
                if item.interrupted:
                    text += ' [Interrupted]'
                messages.append(ModelResponse(parts=[TextPart(text)]))
        elif isinstance(item, llm.FunctionCall):
            part = ToolCallPart(item.name, item.arguments, item.call_id)
            messages.append(ModelResponse(parts=[part]))
        elif isinstance(item, llm.FunctionCallOutput):
            outcome = 'failed' if item.is_error else 'success'
            part = ToolReturnPart(item.name, item.output, item.call_id, outcome=outcome)
            messages.append(ModelRequest(parts=[part]))
    return messages


class CallSummary(BaseModel):
    summary: str
    follow_up_needed: bool


notetaker = Agent('{{ openai:medium }}', output_type=CallSummary)


async def summarize_call(session: AgentSession) -> CallSummary:
    result = await notetaker.run(
        'Summarize the call.', message_history=to_model_messages(session.history)
    )
    return result.output
```

Pydantic AI merges consecutive requests or responses, such as a spoken reply followed by a tool call, before sending the history to the model. Agent handoffs and configuration updates in the LiveKit history have no Pydantic AI equivalent and are skipped.

*Last checked: 2026-12-22*

## Sources

- [LiveKit Agents documentation](https://docs.livekit.io/agents/)
- [LiveKit voice AI quickstart](https://docs.livekit.io/agents/start/voice-ai/)
- [LiveKit Agents 1.9.3: decision guardrails](https://github.com/livekit/agents/releases/tag/livekit-agents%401.9.3)
