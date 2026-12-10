"""Shell capability: gives agents configurable command execution."""

from pydantic_ai_harness.shell._capability import LLM_API_KEY_ENV_PATTERNS, Shell
from pydantic_ai_harness.shell._events import (
    SHELL_EVENTS,
    BackgroundShellJob,
    CommandBackgroundedEvent,
    CommandCollectedEvent,
    CommandFinishedEvent,
    CommandOutputEvent,
    CommandStartedEvent,
    ShellLaunchTool,
)
from pydantic_ai_harness.shell._persistent import MAX_FOREGROUND_WAIT
from pydantic_ai_harness.shell._toolset import RUN_SCOPED_TOOL_NAMES, SHELL_TOOL_NAMES, ShellToolset
from pydantic_ai_harness.shell._watcher import (
    LIVENESS_CHECK_INTERVAL,
    ShellJobFinishedPart,
    ShellJobReports,
    ShellJobWatcher,
)

__all__ = [
    'LIVENESS_CHECK_INTERVAL',
    'LLM_API_KEY_ENV_PATTERNS',
    'MAX_FOREGROUND_WAIT',
    'RUN_SCOPED_TOOL_NAMES',
    'SHELL_EVENTS',
    'SHELL_TOOL_NAMES',
    'BackgroundShellJob',
    'CommandBackgroundedEvent',
    'CommandCollectedEvent',
    'CommandFinishedEvent',
    'CommandOutputEvent',
    'CommandStartedEvent',
    'Shell',
    'ShellJobFinishedPart',
    'ShellJobReports',
    'ShellJobWatcher',
    'ShellLaunchTool',
    'ShellToolset',
]
