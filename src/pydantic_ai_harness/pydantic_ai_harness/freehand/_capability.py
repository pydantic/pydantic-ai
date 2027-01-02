"""Minimal coding-agent harness assembled from `Shell`, self-managed `transcript.json`, and a status meter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic_ai.capabilities import AbstractCapability, CombinedCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._coding_helpers import _DefaultCaching, _SetToolStrict
from pydantic_ai_harness._from_spec import use_default_from_spec
from pydantic_ai_harness._workspace import RequireWorkspace, WorkingDirWorkspace
from pydantic_ai_harness.freehand._instructions import _FreehandGuidance, validate_transcript_path
from pydantic_ai_harness.freehand._meter import _TurnMeter
from pydantic_ai_harness.freehand._transcript import _EditableTranscript
from pydantic_ai_harness.shell import MAX_FOREGROUND_WAIT, Shell
from pydantic_ai_harness.tool_output_limits import Band, Spill, ToolOutputLimits, Truncate

DEFAULT_MAX_OUTPUT_CHARS = 40_000
"""Characters of shell output above which it is spilled to the workspace and truncated inline."""


class _FreehandToolOutputs(ToolOutputLimits[AgentDepsT]):
    """Spills large shell outputs to `.pydantic-ai-harness/tool-output/` without adding extra spill-query tools."""

    id: str | None = None

    def get_toolset(self) -> None:
        return None

    def _read_hint(self, ctx: RunContext[AgentDepsT], handle: str) -> str:
        return f' Read it with `shell` at {handle!r}.'


@dataclass(init=False)
class Freehand(CombinedCapability[AgentDepsT]):
    """Minimal coding-agent harness: one `shell` tool, a short descriptive prompt, self-managed `transcript.json`, and a meter.

    Modeled on Microsoft's FreeHand design as a lightweight alternative to `Coder`. Rather than prescribing
    workflows, bundling a dedicated file tool suite, or forcing threshold compaction, `Freehand` gives the
    model a single `shell` tool in `ctx.workspace`, mirrors conversation history to a Pydantic AI JSON
    transcript file the model can inspect and edit, and appends a compact per-turn status meter.

    Files and commands go through `ctx.workspace`: pass `working_dir` for a local directory, or attach a
    workspace/sandbox capability alongside `Freehand()`. A run without a workspace fails at its start.
    `shell` commands are not confined to the workspace root on a local workspace; use a sandbox workspace
    or add `Permissions` when isolation or approval is needed.

    Args:
        working_dir: A directory on this machine to work in, through a `LocalWorkspace` (`WindowsWorkspace`
            on Windows) of its own. For when the agent has no other workspace: a run that also has one fails
            at its start.
        instructions: Optional extra text appended after the minimal `Freehand` runtime description.
        transcript_path: Workspace path for the editable JSON transcript. Defaults to
            `.pydantic-ai-harness/freehand/<conversation_id>/transcript.json` (git-ignored inside the
            workspace working directory). Include `{conversation_id}` (for example
            `'state/{conversation_id}/transcript.json'`) to give each conversation its own file; concurrent
            runs sharing a workspace must use distinct conversation IDs (or be serialized per conversation),
            and a static custom path without `{conversation_id}` must not be shared across conversations or
            concurrent runs. A custom path is not automatically git-ignored or permission-restricted and
            holds full prompts and tool outputs, including any secrets commands print.
        default_timeout: Default foreground timeout in seconds for `shell` calls. Must be positive and at most 270.
        max_output_chars: Characters of tool output above which output spills to the workspace and is
            truncated inline. The model reads spilled files directly with `shell`.
        meter: Append a request-scoped `FreehandMeterPart` before each model request reporting the run's
            step number, estimated context usage, the run's token totals, cost when known, and elapsed minutes since the
            first message in the transcript.
        context_window: Optional context window override in tokens for the status meter. `None` resolves
            it from the request's model.
        caching: Turn on prompt caching through the unified `cache` model setting unless already configured.
        strict: The `strict` value for `Freehand`'s `shell` tool. Defaults to `False`; pass `None` to
            leave the choice to the provider.
    """

    def __init__(
        self,
        *,
        working_dir: str | Path | None = None,
        instructions: str | None = None,
        transcript_path: str | None = None,
        default_timeout: float = MAX_FOREGROUND_WAIT,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        meter: bool = True,
        context_window: int | None = None,
        caching: bool = True,
        strict: bool | None = False,
    ) -> None:
        validated_path = validate_transcript_path(transcript_path)
        if not 0 < default_timeout < math.inf:
            raise UserError(f'`Freehand.default_timeout` must be a positive finite number, got {default_timeout}.')
        if max_output_chars <= 0:
            raise UserError(f'`Freehand.max_output_chars` must be positive, got {max_output_chars}.')
        if context_window is not None and context_window <= 0:
            raise UserError(f'`Freehand.context_window` must be positive, got {context_window}.')

        capabilities: list[AbstractCapability[AgentDepsT]] = [
            RequireWorkspace[AgentDepsT]('Freehand')
            if working_dir is None
            else WorkingDirWorkspace[AgentDepsT]('Freehand', working_dir),
            _FreehandGuidance[AgentDepsT](
                extra_instructions=instructions,
                transcript_path=validated_path,
                meter=meter,
            ),
            Shell[AgentDepsT](
                denied_commands=[],
                default_timeout=default_timeout,
                allow_interactive=True,
                tools=['shell'],
            ),
            _EditableTranscript[AgentDepsT](id='freehand_transcript', transcript_path=validated_path),
            _FreehandToolOutputs[AgentDepsT](
                id='freehand_tool_output_limits',
                bands=[
                    Band(over=max_output_chars, action=Spill(then=Truncate(max_chars=max_output_chars))),
                ],
            ),
        ]
        if meter:
            capabilities.append(_TurnMeter[AgentDepsT](context_window=context_window))
        if caching:
            capabilities.append(_DefaultCaching[AgentDepsT]())
        if strict is not None:
            capabilities.append(_SetToolStrict[AgentDepsT](strict=strict, tool_names=frozenset({'shell'})))
        super().__init__(capabilities)

    @classmethod
    def from_spec(
        cls,
        *,
        working_dir: str | None = None,
        instructions: str | None = None,
        transcript_path: str | None = None,
        default_timeout: float = MAX_FOREGROUND_WAIT,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        meter: bool = True,
        context_window: int | None = None,
        caching: bool = True,
        strict: bool | None = False,
    ) -> Freehand[Any]:
        """Build `Freehand` from an agent spec."""
        return cls(
            working_dir=working_dir,
            instructions=instructions,
            transcript_path=transcript_path,
            default_timeout=default_timeout,
            max_output_chars=max_output_chars,
            meter=meter,
            context_window=context_window,
            caching=caching,
            strict=strict,
        )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        use_default_from_spec(cls, Freehand)
