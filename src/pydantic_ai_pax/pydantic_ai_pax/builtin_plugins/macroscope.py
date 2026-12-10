"""Run a local Macroscope code review on the current branch; adds /review.

The built-in `macroscope` plugin, off until enabled: harness `Macroscope` (`run_macroscope_review` tool),
deferred until the model loads it, plus a `/review [base or focus]` command that asks the model to run it.

The `macroscope` CLI must be installed and signed in first; loading never installs or opens a sign-in flow,
and setup problems surface harness `UserError` when the tool runs. Running a review uploads the current
branch's diff to Macroscope's service. Like the browser built-ins, the review tool is held for
approval outside `full` permission mode or while plan mode is on.
"""

from collections.abc import Sequence

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.macroscope import Macroscope
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.plugins import DepsT, NoSettings, Plugin
from pydantic_ai_pax.runtime.permissions import BrowserGuard, host_permission_mode

DESCRIPTION = (
    'Run a local Macroscope code review (`run_macroscope_review`) on the current branch; '
    'uploads the branch diff to Macroscope and returns findings to validate and fix. '
    'Needs the `macroscope` CLI installed and signed in in the active workspace.'
)
"""The catalog line the model reads before it loads the tool."""

REVIEW_PROMPT = (
    'Load the `macroscope` capability if it is not loaded yet, run a Macroscope code review on the current '
    'branch with `run_macroscope_review`, validate each finding against the real code, and fix the confirmed issues.'
)
"""Prompt submitted by `/review`."""


async def _always_available() -> None:
    """No load-time check: a missing or unsigned-in CLI surfaces at tool time."""


class MacroscopePlugin(Plugin[NoSettings, DepsT]):
    """Harness `Macroscope`, deferred until loaded, with a `/review` command."""

    def _permission_mode(self) -> str:
        return host_permission_mode(self.host.setting)

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        return (
            Macroscope[DepsT](defer_loading=True, description=DESCRIPTION),
            BrowserGuard[DepsT](
                capability_id='macroscope',
                permission_mode=self._permission_mode,
                check_available=_always_available,
            ),
        )

    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='review',
                description='Run a Macroscope code review on the current branch; add a base ref or focus if needed',
                handler=self._review,
                raw=True,
            ),
        )

    def _review(self, args: list[str]) -> str:
        note = f'\n\nBase ref or focus: {args[0]}' if args else ''
        self.host.submit_prompt(REVIEW_PROMPT + note)
        return ''
