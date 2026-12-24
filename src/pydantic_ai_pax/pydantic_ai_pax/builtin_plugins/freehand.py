"""Minimal Freehand coding plugin: one `shell` tool, self-managed `transcript.json`, and a per-turn status meter.

An opt-in alternative to `coder` (off by default). While `freehand` is on, `coder` and `compaction` stay off and code
mode reads off; in purist mode every other plugin whose `Plugin.shapes_context` holds stays off too
(`compatibility.SOLE_CONTEXT`), so the model has only `shell` and manages its own context through `transcript.json`.
Nothing saved changes, so turning either off brings them back as they were.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.freehand import Freehand
from pydantic_ai_harness.shell import MAX_FOREGROUND_WAIT
from pydantic_ai_pax.plugins import DepsT, FieldRow, ModelFieldSource, Plugin, SettingsMenu

PURIST_FEATURE = 'freehand-purist'
"""Tags `purist`, so a build without it drops a saved value instead of failing to load the plugin."""
PURIST = (
    'Also hold off every other plugin that changes what the model is sent, `ask_user` included, so a command that '
    'needs approval is denied unless `/permissions full` is set.'
)


class FreehandSettings(BaseModel):
    """Validated preferences for the built-in `freehand` plugin."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)

    instructions: str | None = Field(
        default=None,
        description='Add these instructions after the default Freehand runtime description.',
    )
    meter: bool = Field(
        default=True,
        description='Include a per-turn status meter with context size, tokens, cost, and elapsed time.',
    )
    default_timeout: float = Field(
        default=MAX_FOREGROUND_WAIT,
        gt=0,
        description='Default foreground timeout in seconds for shell commands.',
    )
    purist: bool = Field(default=False, description=PURIST)


_SETTINGS_ROWS: tuple[FieldRow, ...] = (
    FieldRow(
        key='instructions',
        label='Instructions',
        description='Add these instructions after the default Freehand runtime description.',
        default='(none)',
    ),
    FieldRow(
        key='meter',
        label='Turn meter',
        description='Include a per-turn status meter with context size, tokens, cost, and elapsed time.',
        default='true',
        choices=('true', 'false'),
    ),
    FieldRow(
        key='default_timeout',
        label='Default timeout',
        description='Default foreground timeout in seconds for shell commands.',
        default=str(MAX_FOREGROUND_WAIT),
    ),
    FieldRow(key='purist', label='Purist mode', description=PURIST, default='false', choices=('true', 'false')),
)


class FreehandPlugin(Plugin[FreehandSettings, DepsT]):
    """Provide the minimal `Freehand` harness as an opt-in alternative to `coder`."""

    requires = {'purist': [PURIST_FEATURE]}

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        settings = self.settings
        return (
            Freehand[DepsT](
                instructions=settings.instructions,
                meter=settings.meter,
                default_timeout=settings.default_timeout,
            ),
        )

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(
            source=ModelFieldSource(
                self.host,
                FreehandSettings,
                title='Freehand settings',
                rows=_SETTINGS_ROWS,
            )
        )
