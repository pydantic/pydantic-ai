"""The `hooks` table: commands Pax runs before and after tool calls, and as a turn starts and ends.

Validated here, apart from the plugin that runs them, so `.pax/settings.json` (or `.clai/settings.json`) is checked at startup
without importing it.
"""

import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

HOOKS_FACTORY = 'pydantic_ai_pax.builtin_plugins.hooks'
"""The built-in plugin that runs a `hooks` table, from your settings or from the project file."""
PROJECT_HOOKS = 'project_hooks'
"""The id of the declaration a project file's `hooks` table becomes, which `/plugins enable` approves."""

HookEvent = Literal['before_tool', 'after_tool', 'turn_start', 'turn_end']


def project_program(program: str, root: Path) -> str:
    """`program` taken from the project `root` when it is a relative path, such as `./scripts/x.sh`; else as written."""
    if ('/' in program or os.sep in program) and not Path(program).is_absolute():
        return str(root / program)
    return program


def command_files(command: str | Sequence[str], root: Path, cwd: Path) -> list[Path]:
    """The files in the project `root` that `command` runs, an argv or a shell string run in `cwd`.

    An argv's program counts when `project_program` takes it from `root` or it is an absolute path inside it.
    Any other word counts when it names a file inside `root` from `cwd`, such as the script an interpreter
    runs. A shell string is split as `cmd.exe` would on Windows, where a backslash separates folders, and a file
    it writes output to, as in `> hook.log`, is not one it runs.
    """
    inside = os.path.normpath(root)
    if isinstance(command, str):
        programs, words = [], _words(command)
    else:
        program, *words = command
        found = project_program(program, root)
        absolute = Path(program).is_absolute() and Path(os.path.normpath(program)).is_relative_to(inside)
        programs = [Path(found)] if found != program or absolute else []
    named = (cwd / word for word in words)
    return [
        *programs,
        *(path for path in named if Path(os.path.normpath(path)).is_relative_to(inside) and path.is_file()),
    ]


def _words(command: str) -> list[str]:
    posix = sys.platform != 'win32'
    lexer = shlex.shlex(command, posix=posix, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError:  # An unclosed quote.
        words = command.split()
    kept = [word for before, word in zip(['', *words], words) if not ('>' in before and set(before) <= set('>&|'))]
    return kept if posix else [word.strip('"') for word in kept]


class HookCommand(BaseModel):
    """One command to run for an event."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    command: (
        Annotated[str, Field(min_length=1)] | Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)]
    )
    """An argv list, run without a shell, whose `{name}` placeholders are filled from the tool's arguments; or a
    string, run by the shell as written."""
    tools: list[str] | None = Field(default=None, min_length=1)
    """Run only for these tool names; every tool when left out. Tool events only."""
    timeout: float = Field(default=60, gt=0, le=3600, allow_inf_nan=False)
    """Seconds before the command is stopped and reported as failed."""
    pin: bool = False
    """In a project's table, run an argv's program or interpreter script from a copy of the bytes approved,
    so a write to the project file landing just before the start does not run; the script's `$0` or `__file__` is
    then the copy's path. A pinned command with nothing to copy, or naming another project file, does not run."""

    @model_validator(mode='after')
    def _pin_only_an_argv(self) -> 'HookCommand':
        if self.pin and isinstance(self.command, str):
            raise ValueError('`pin` needs an argv list `command`, not a shell string')
        return self


class HookTable(BaseModel):
    """The commands for each event, run in order. A project file's `hooks` key takes this shape."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    before_tool: list[HookCommand] = Field(default_factory=list[HookCommand])
    after_tool: list[HookCommand] = Field(default_factory=list[HookCommand])
    turn_start: list[HookCommand] = Field(default_factory=list[HookCommand])
    turn_end: list[HookCommand] = Field(default_factory=list[HookCommand])

    @model_validator(mode='after')
    def _tools_only_on_tool_events(self) -> 'HookTable':
        for event, commands in (('turn_start', self.turn_start), ('turn_end', self.turn_end)):
            if any(command.tools is not None for command in commands):
                raise ValueError(f'{event} hooks run once per turn, not per tool: remove `tools`')
        return self

    def commands(self, event: HookEvent) -> list[HookCommand]:
        """The commands for `event`, in the order they run."""
        tables = {
            'before_tool': self.before_tool,
            'after_tool': self.after_tool,
            'turn_start': self.turn_start,
            'turn_end': self.turn_end,
        }
        return tables[event]


class HooksSettings(HookTable):
    """The `hooks` plugin's settings: a table, plus the project it came from when a project file declared it."""

    project: str | None = None
    """The folder holding `.pax` (or `.clai`) for a project's table. It runs only in sessions under that folder, since
    the approval is saved with your settings, which every repository shares."""

    @model_validator(mode='after')
    def _pin_only_in_a_project(self) -> 'HooksSettings':
        if self.project is None and any(
            command.pin for event in get_args(HookEvent) for command in self.commands(event)
        ):
            raise ValueError("`pin` applies only to a project's `hooks` table")
        return self

    def project_files(self, workspace: Path | None = None) -> list[Path]:
        """The project files the table's commands run, by `command_files` from the project folder and `workspace`.

        Programs elsewhere, such as `/bin/sh` or one found on `PATH`, are not project files.
        """
        if self.project is None:
            return []
        root = Path(self.project)
        found = (
            path
            for cwd in dict.fromkeys((root, workspace or root))
            for event in get_args(HookEvent)
            for command in self.commands(event)
            for path in command_files(command.command, root, cwd)
        )
        return list(dict.fromkeys(found))
