"""Which package installed the running Pax, with which extras, and so which command starts it."""

import sys
import tomllib
from pathlib import Path
from typing import Required

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai_pax.paths import config_dir

DISTRIBUTION = 'pydantic-ai-pax'
COMMAND = 'pax'
"""The command `DISTRIBUTION` provides: what `/update` installs, from any environment."""
LEGACY_DISTRIBUTION = 'pydantic-clai2'
"""Pax's former name: `/update` in a `uv tool` environment installed under it installs `pydantic-ai-pax` as its own tool.

That leaves the old environment and its `clai2` command in place until the person removes them, so no
`pydantic-clai2` release is needed after the last one that moves its environments this way.
"""
_COMMANDS = {DISTRIBUTION: COMMAND, LEGACY_DISTRIBUTION: 'clai2'}
RECEIPT = 'uv-receipt.toml'
"""The file `uv tool install` writes in the environment, recording the requirements it was asked for."""


class _ReceiptRequirement(TypedDict, total=False):
    name: Required[str]
    extras: list[str]


class _ReceiptTool(TypedDict, total=False):
    requirements: list[_ReceiptRequirement]


class _Receipt(TypedDict, total=False):
    tool: _ReceiptTool


_RECEIPT = TypeAdapter(_Receipt)


def tool_distribution(prefix: Path | None = None) -> str:
    """The package the `uv tool` environment at `prefix` (defaulting to the running one) was installed from."""
    root = Path(sys.prefix) if prefix is None else prefix
    return LEGACY_DISTRIBUTION if root.name == LEGACY_DISTRIBUTION else DISTRIBUTION


def command_name() -> str:
    """The command this install provides: `clai2` from a `pydantic-clai2` environment, otherwise `pax`."""
    return _COMMANDS[tool_distribution()]


def resume_argv(conversation_id: str | None, *, database: Path, saved: bool = True) -> list[str]:
    """The command that reopens `conversation_id`, kept beside the settings `database`; without an ID, the browser.

    `saved=False` names a conversation no prompt has saved yet, which `--resume` cannot open, so the command
    starts it under its ID with `--session-id`.
    """
    argv = [command_name(), '--resume' if saved else '--session-id']
    if conversation_id is not None:
        argv.append(conversation_id)
    return argv + database_argv(database)


def database_argv(database: Path) -> list[str]:
    """`--database` and the settings `database` for a command to paste, or nothing when it is the default."""
    return (
        [] if database.resolve() == (config_dir() / 'config.db').resolve() else ['--database', str(database.resolve())]
    )


def agent_name() -> str:
    """The name integrations such as herdr show for the running agent: `pax`, also under the `clai2` command.

    A distribution of Pax that ships under its own name replaces this function, as it replaces `command_name`.
    """
    return 'pax'


def tool_extras(prefix: Path | None = None) -> tuple[str, ...]:
    """The extras the `uv tool` environment at `prefix` (defaulting to the running one) installed Pax with.

    Read from uv's receipt; none outside a `uv tool` environment or when the receipt cannot be read.
    """
    root = Path(sys.prefix) if prefix is None else prefix
    try:
        receipt = _RECEIPT.validate_python(tomllib.loads((root / RECEIPT).read_text(encoding='utf-8')))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, ValidationError):
        return ()
    distribution = tool_distribution(root)
    requirements = receipt.get('tool', {}).get('requirements', [])
    found = {
        extra
        for requirement in requirements
        if requirement['name'] == distribution
        for extra in requirement.get('extras', [])
    }
    return tuple(sorted(found))


def with_extras(name: str, extras: tuple[str, ...]) -> str:
    """`name[a,b]`, or `name` without extras."""
    return f'{name}[{",".join(extras)}]' if extras else name


def install_hint(extra: str) -> str:
    """The `uv tool install` command that adds `extra` to Pax and keeps the extras it was installed with."""
    return f"uv tool install '{with_extras(DISTRIBUTION, tuple(sorted({*tool_extras(), extra})))}'"
