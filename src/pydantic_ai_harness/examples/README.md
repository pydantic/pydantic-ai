# Examples

Complete agents to read, run, and copy into your own code.

If you just want the assembled version, use the packaged harnesses instead
([`Coder`](../../../docs/harness/coder.md), [`Researcher`](../../../docs/harness/researcher.md)), and
[`Coder`](../../../docs/harness/coder.md) needs no setup at all: `uvx pydantic-ai-pax` runs it.

## Setup

From the repo root, install the workspace members as well as the root package.

```bash
make install
uv run src/pydantic_ai_harness/examples/coding_agent.py
```

Each example states its default model at the top and reads that provider's API
key from the environment (e.g. `ANTHROPIC_API_KEY`). Set
`PYDANTIC_AI_MODEL=provider:model` to run against a different model with that
provider's key.
The video example also needs `OPENAI_API_KEY` for ingestion and search.

## The examples

| Example | What it does | Default model |
|---|---|---|
| [`coding_agent.py`](coding_agent.py) | A coding agent for the current repo: `Coder` in a local workspace that passes on `PATH`, `HOME`, `LANG`, `LC_ALL` and `LC_CTYPE` | `anthropic:claude-opus-5-5` |
| [`research_agent.py`](research_agent.py) | A web-research agent that cites every claim, built from the blocks that make up `Researcher` | `openai:gpt-5.6-sol` |
| [`pixeltable_video.py`](pixeltable_video.py) | Search stored video transcripts and frame captions with timestamps and persistent memory; see the [Pixeltable guide](../../../docs/harness/pixeltable.md#video-audio-and-images) for setup | `openai:gpt-5.6-sol` |

Every example exposes a `build_agent()` factory (imported by the test suite, and
handy for embedding the agent in your own code) and a `main()`. The coding and research
examples' `main()` starts an interactive session.
