"""Persisted output from user shell commands."""

from dataclasses import dataclass

from pydantic_ai.messages import DataCapabilityPart


@dataclass(kw_only=True)
class ShellOutputPart(
    DataCapabilityPart[str],
    namespace='pax',
    tag='shell_output',
    attributes=('command', 'exit_code'),
    note=(
        'The accompanying {frame} holds the output of a shell command the user ran directly (not an agent tool call).'
    ),
):
    """Output of a `!command` line, saved as untrusted data rather than part of the user prompt."""

    command: str
    exit_code: int | None
