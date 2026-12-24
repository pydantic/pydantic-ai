"""One command registry for execution, help, and Termflow completion."""

import json
import re
import shlex
import sys
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self, Unpack, get_args, get_origin

from pydantic import JsonValue, TypeAdapter, ValidationError
from termflow.tui.completion import (
    CompleteEvent,
    Completer,
    Completion,
    Document,
)
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import known_model_names
from pydantic_ai_pax.config import (
    PERMISSION_MODES,
    PERMISSIONS_SETTING,
    SETTING_FIELDS,
    PluginSettings,
    Settings,
    parse_setting_text,
    resolve_settings,
    validation_reason,
)
from pydantic_ai_pax.config.managed import LoadedManaged
from pydantic_ai_pax.config.project_settings import SAFE_PROJECT_KEYS, widens
from pydantic_ai_pax.config.settings_store import SettingsStore, canonical_plugin_declarations
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.rendering.spinners import BUILTIN_SPINNERS
from pydantic_ai_pax.ui.rendering.theme import names as theme_names

if TYPE_CHECKING:
    # Only for the annotation: `pydantic_ai_pax.plugins` imports this module.
    from pydantic_ai_pax.plugins.menus import SettingsMenu

_COMMAND_NAME = re.compile(r'\w[\w-]*')
"""Letters, digits, underscores, and hyphens, not starting with a hyphen: what a skill such as `code-review` is called."""


def is_command_input(text: str) -> bool:
    """Recognize slash commands without routing path-like prefixes to the registry.

    A slash, dot, or backslash in the first token after `/` denotes a path, not a command
    name. This is lexical: it neither reads local files nor parses prompt text
    as shell arguments. Unknown command-shaped names still reach the registry.
    """
    if not text.startswith('/'):
        return False
    name = text.split(maxsplit=1)[0][1:]
    return not any(marker in name for marker in ('/', '.', '\\'))


def is_silent(result: str) -> bool:
    """Whether a command result is not worth printing: blank, or a one-line no-op such as `API key unchanged.`.

    A menu that closed without changes has nothing to report, and neither blank lines
    nor 'settings unchanged' chatter should land in the transcript.
    """
    text = result.strip()
    return not text or (text.endswith(' unchanged.') and len(text.splitlines()) == 1)


def expand_bare_command(text: str) -> str:
    """Map bare `clear` to `/clear`, as Code Puppy does, so every input path dispatches it as a command."""
    return '/clear' if text.strip().lower() == 'clear' else text


SubcommandHandler = Callable[[], str | Awaitable[str]]
"""Handler for one subcommand (or the bare command) in `Command.subcommands`."""


def _dispatch_subcommand(
    args: list[str],
    *,
    table: Mapping[str, SubcommandHandler],
    default: SubcommandHandler | None,
    usage: str,
) -> str | Awaitable[str]:
    if not args:
        if default is None:
            raise ValueError(usage)
        return default()
    if len(args) == 1 and args[0] in table:
        return table[args[0]]()
    raise ValueError(usage)


class CommandOptions(TypedDict, total=False):
    """Optional `Command` flags forwarded by `Command.subcommands`."""

    available: Callable[[], bool]
    during_turn: bool
    args_during_turn: bool
    ahead: bool
    during_turn_subcommands: tuple[str, ...]
    live: bool
    overridable: bool
    menu: 'Callable[[], SettingsMenu] | None'


def _complete_subcommand(args: list[str], *, names: tuple[str, ...]) -> tuple[str, ...]:
    return names if len(args) <= 1 else ()


@dataclass(frozen=True, kw_only=True)
class Command:
    """A command available to both dispatch and autocomplete."""

    name: str
    description: str
    handler: Callable[[list[str]], str | Awaitable[str]]
    complete: Callable[[list[str]], Iterable[str]] = lambda _: ()
    available: Callable[[], bool] = lambda: True
    """Whether dispatch, help, and completion expose this command in the current session."""
    raw: bool = False
    """Pass the argument text unparsed, as one element, so free-form prompts keep quotes and apostrophes."""
    during_turn: bool = False
    """Run the bare command as soon as it is entered, even while a turn streams.

    Use this for a bare command that only reads state (such as status output), opens a menu
    whose changes take effect on the next turn, or edits live settings that safely apply to
    the running turn's next model request. When it opens a menu, the run's output is held
    while the menu owns the screen. With arguments the command still queues, keeping its order
    among queued follow-ups, unless the only argument is one of `during_turn_subcommands` or
    `args_during_turn` is set.
    """
    args_during_turn: bool = False
    """Also run the command with any arguments as soon as it is entered mid-turn, instead of queueing it.

    For commands whose every form is safe mid-turn, such as read-only queries, `/plugins`,
    or live settings controls like `/effort` and `/fast` whose edits apply to the next request.
    The command then runs ahead of queued follow-ups instead of in order among them.
    """
    during_turn_subcommands: tuple[str, ...] = ()
    """Subcommands, like `add` in `/model add` or `list` in `/project list`, whose bare form also runs mid-turn."""
    ahead: bool = False
    """Run ahead of prompts queued since the last command, as `/compact` does so they run on the compacted context."""
    live: bool = False
    """Keep the editor live while the handler runs, as it is during a turn.

    The working spinner shows, Esc or Ctrl+C cancels, and Enter queues a follow-up. Only for
    handlers that may take a while and only print through the console: one that reads keys or
    opens a menu needs the suspended editor every other command gets.
    """
    overridable: bool = False
    """Give way to another command with the same name, whichever registers first, instead of clashing.

    For commands named after something the user names, such as a skill, which may collide with a
    built-in like `/model`. The hidden command is reported, not dropped silently.
    """
    menu: 'Callable[[], SettingsMenu] | None' = None
    """A settings menu over what the bare command changes, for surfaces that cannot show the terminal's own.

    The terminal still runs `handler`, whose menu may offer more, such as `/spinner`'s speed keys; the
    web UI shows this one in the page instead, so its edits must save and apply as the command's do.
    Built each time it is shown.
    """

    async def run(self, args: list[str]) -> str:
        """Invoke `handler(args)`, awaiting the result when it is asynchronous."""
        result = self.handler(args)
        return result if isinstance(result, str) else await result

    @classmethod
    def subcommands(
        cls,
        name: str,
        description: str,
        handlers: Mapping[str, SubcommandHandler],
        *,
        default: str | SubcommandHandler | None = None,
        usage: str | None = None,
        **options: Unpack[CommandOptions],
    ) -> Self:
        """Build a command that dispatches single-word subcommands with completion and a usage error.

        `handlers` maps each subcommand name to a zero-argument sync or async handler. When `default`
        is a subcommand name, bare `/NAME` runs that handler; when it is a callable, bare `/NAME` runs
        it; when `None`, bare `/NAME` raises `ValueError` with the usage line.
        """
        table = dict(handlers)
        if not table:
            raise ValueError('Command.subcommands requires at least one subcommand.')
        if isinstance(default, str) and default not in table:
            raise ValueError(f'Unknown default subcommand {default!r}.')
        names = tuple(table)
        default_handler = table[default] if isinstance(default, str) else default
        joined = ' | '.join(names)
        default_usage = f'Usage: /{name} [{joined}]' if default_handler is not None else f'Usage: /{name} <{joined}>'
        usage_text = default_usage if usage is None else usage
        return cls(
            name=name,
            description=description,
            handler=partial(_dispatch_subcommand, table=table, default=default_handler, usage=usage_text),
            complete=partial(_complete_subcommand, names=names),
            **options,
        )


class Commands(Completer):
    """Instance-owned registry, based on Code Puppy's registry/completer pattern."""

    def __init__(self, *, workspace: Callable[[], Path] = Path.cwd) -> None:
        """Create an empty registry and filesystem completer; relative `@` paths complete in `workspace()`."""
        self._commands: dict[str, Command] = {}
        self._workspace = workspace

    def register(self, command: Command) -> None:
        """Register one command, rejecting ambiguous duplicate names."""
        self.register_many((command,))

    def register_many(self, commands: Iterable[Command]) -> list[Command]:
        """Validate a provider's declarations atomically, including collisions.

        Returns the `overridable` commands hidden by another of the same name: new ones that found
        their name taken, and registered ones that a new command took it from.
        """
        pending: dict[str, Command] = {}
        hidden: list[Command] = []
        for command in commands:
            if not _COMMAND_NAME.fullmatch(command.name):
                raise ValueError(f'Invalid or duplicate command: {command.name}')
            existing = pending.get(command.name) or self._commands.get(command.name)
            if existing is not None and command.overridable:
                hidden.append(command)
                continue
            if existing is not None and not existing.overridable:
                raise ValueError(f'Invalid or duplicate command: {command.name}')
            if existing is not None:
                hidden.append(existing)
            pending[command.name] = command
        self._commands.update(pending)
        return hidden

    def unregister(self, commands: Iterable[str | Command]) -> None:
        """Remove commands a plugin registered; unknown names are ignored.

        A name removes the command registered under it. A `Command` is removed only while it is the
        one registered, so a command that took the name of a hidden `overridable` one stays.
        """
        for command in commands:
            if isinstance(command, str):
                self._commands.pop(command, None)
            elif self._commands.get(command.name) is command:
                del self._commands[command.name]

    def __contains__(self, name: object) -> bool:
        """Whether a command called `name` (without its slash) is registered."""
        return name in self._commands

    def __iter__(self) -> Iterator[Command]:
        """Iterate a snapshot, so callers may register or unregister while looping."""
        return iter(list(self._commands.values()))

    def get(self, name: str) -> Command | None:
        """The command called `name` (without its slash), or `None` when there is none or it is not available now."""
        command = self._commands.get(name)
        return command if command is not None and command.available() else None

    def execute(self, text: str) -> str | Awaitable[str]:
        """Parse shell-style arguments and dispatch without invoking a shell."""
        parts = text.removeprefix('/').split(maxsplit=1)
        if not parts:
            return self.help([])
        name, rest = parts[0], parts[1] if len(parts) > 1 else ''
        command = self._commands.get(name)
        if command is None or not command.available():
            raise ValueError(f'Unknown command /{name}. Use /help.')
        if command.raw:
            return command.handler([rest] if rest else [])
        return command.handler(shlex.split(rest))

    def runs_during_turn(self, text: str) -> bool:
        """Whether `text` runs mid-turn: a `during_turn` bare command or subcommand, or any `args_during_turn` use."""
        if not is_command_input(text):
            return False
        words = text.split()
        command = self._commands.get(words[0][1:])
        if command is None or not command.available():
            return False
        if len(words) == 1:
            return command.during_turn
        return command.args_during_turn or (len(words) == 2 and words[1] in command.during_turn_subcommands)

    def runs_ahead(self, text: str) -> bool:
        """Whether `text` names an available `ahead` command, which queues before prompts."""
        command = self._named(text)
        return command is not None and command.ahead

    def runs_live(self, text: str) -> bool:
        """Whether `text` names an available command that keeps the editor live while it runs."""
        command = self._named(text)
        return command is not None and command.live

    def _named(self, text: str) -> Command | None:
        return self.get(text.split(maxsplit=1)[0][1:]) if is_command_input(text) else None

    async def execute_async(self, text: str) -> str:
        """Await asynchronous plugin commands without blocking the event loop.

        The UI telemetry span names a registered command and counts its arguments; the arguments, and any
        unregistered name, which is just typed text, stay out.

        The shell shows a failure instead of raising it, so one that is not a usage error (`ValueError`,
        `UserError`) is also recorded here as a handled error, under the command's span.
        """
        name, *arguments = text.removeprefix('/').split() or ['help']
        command = name if name in self else 'unknown'
        with telemetry.span('command /{command}', command=command, arguments=len(arguments)):
            try:
                result = self.execute(text)
                return result if isinstance(result, str) else await result
            except Exception as exc:
                if not isinstance(exc, ValueError | UserError):
                    telemetry.handled_error('command /{command} failed', exc, command=command)
                raise

    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterator[Completion]:
        """Complete slash commands, contextual arguments, and @file paths."""
        text = document.text_before_cursor
        if not is_command_input(text):
            yield from self._path_completions(document.get_word_before_cursor(WORD=True))
            return
        words = text[1:].split()
        if len(words) <= 1 and not text.endswith(' '):
            yield from self._name_completions(text[1:])
            return
        if not words:
            return
        command = self._commands.get(words[0])
        if command is None or not command.available():
            return
        args = words[1:]
        if text.endswith(' '):
            args.append('')
        prefix = args[-1] if args else ''
        for candidate in command.complete(args):
            if prefix in candidate:
                yield Completion(candidate, start_position=-len(prefix))

    def _path_completions(self, word: str) -> Iterator[Completion]:
        if not word.startswith('@'):
            return
        path = Path(word[1:]).expanduser()
        directory = path if word.endswith('/') else path.parent
        prefix = '' if word.endswith('/') else path.name
        try:
            for child in sorted((self._workspace() / directory).iterdir()):
                if prefix in child.name:
                    yield Completion(child.name + ('/' if child.is_dir() else ''), start_position=-len(prefix))
        except OSError:
            return

    def _name_completions(self, prefix: str) -> Iterator[Completion]:
        # Best match first: the exact name, then names starting with the fragment, then the rest.
        matches = sorted(
            (command for command in list(self._commands.values()) if prefix in command.name),
            key=lambda command: (command.name != prefix, not command.name.startswith(prefix)),
        )
        for command in matches:
            if command.available():
                yield Completion(
                    command.name,
                    start_position=-len(prefix),
                    display='/' + command.name,
                    display_meta=command.description,
                )

    def help(self, _: list[str]) -> str:
        """Generate help from the same registry used for completion."""
        return '\n'.join(
            f'/{command.name}: {command.description}' for command in self._commands.values() if command.available()
        )


def refuse_locked(managed: LoadedManaged | None, args: list[str]) -> None:
    """Refuse a `config set` or `config reset` of a key the managed settings file locks."""
    if managed is not None and len(args) >= 2 and args[0] in ('set', 'reset'):
        managed.refuse(args[1])
        if args[0] == 'set' and len(args) == 3 and args[1] == PERMISSIONS_SETTING and args[2] in PERMISSION_MODES:
            managed.refuse_mode(args[2])


def config_command(store: SettingsStore, args: list[str], *, managed: LoadedManaged | None = None) -> str:
    """Share settings commands between the terminal and CLI.

    With `managed`, `show` lists what it sets first, and a locked key cannot be set or reset.
    """
    if args == ['show'] or not args:
        return with_managed_listing(managed, store.load().model_dump_json(indent=2))
    refuse_locked(managed, args)
    if len(args) == 2 and args[0] == 'get':
        field = SETTING_FIELDS.get(args[1])
        if field is None:
            raise ValueError(f'Unknown setting: {args[1]}')
        return json.dumps(store.load().model_dump()[field])
    if len(args) == 2 and args[0] == 'reset':
        store.reset(args[1])
    elif len(args) == 3 and args[0] == 'set':
        if args[1] not in SETTING_FIELDS:
            raise ValueError(f'Unknown setting: {args[1]}')
        store.set(args[1], _typed_value(args[1], args[2]))
    else:
        raise ValueError('Usage: config show|get KEY|set KEY VALUE|reset KEY')
    return 'Saved. Applies when you restart Pax or run /reload.'


def _typed_value(key: str, raw: str) -> JsonValue:
    """`raw` typed in a shell for `key`, checked as a setting, or an error that names the key."""
    try:
        value = parse_setting_text(key, raw)
    except ValidationError as exc:
        raise ValueError(f'{key}: {validation_reason(exc)}') from None
    # `store.set` checks again, but would show Pydantic's raw error text; this check gives the one-line reason first.
    try:
        resolve_settings({key: value})
    except ValidationError as exc:
        raise ValueError(validation_reason(exc)) from None
    return value


def with_managed_listing(managed: LoadedManaged | None, shown: str) -> str:
    """`shown` settings, after what the managed settings file sets and whether it is locked down."""
    if managed is None:
        return shown
    who = 'an account other than Administrators, SYSTEM or TrustedInstaller' if sys.platform == 'win32' else 'this user'
    notes = [] if managed.locked_down else [f'{managed.path} can be changed by {who}, so it is not locked down.']
    return '\n'.join([*managed.listing(), *notes, '', shown])


def refuse_widening(store: SettingsStore, args: list[str]) -> None:
    """Refuse a `pax config` change that could widen what the agent may do: only `/config` in a session makes it."""
    match args:
        case ['set', key, raw] if key in SETTING_FIELDS:
            value = _typed_value(key, raw)
        case ['reset', key] if key in SETTING_FIELDS:
            value = Settings().model_dump()[SETTING_FIELDS[key]]
        case _:
            return
    # Before loading: an invalid saved display setting must stay fixable from the shell.
    if key not in SAFE_PROJECT_KEYS and widens(key, value, saved=store.load()):
        raise _session_only('config', args)


def _session_only(command: str, args: list[str]) -> ValueError:
    """The agent can run `pax` from its shell, so a change that lets it do more is a `/command` the user types."""
    return ValueError(
        f'`pax {command} {args[0]}` cannot let the agent do more, since the agent can run pax from its shell. '
        f'Run `/{shlex.join([command, *args])}` in a Pax session instead.'
    )


def setting_choices(key: str, *, models: Iterable[str] = ()) -> tuple[str, ...]:
    """The values a setting offers: flags, `Literal` options, themes, spinners, and for `model`, every candidate.

    `model` lists Codex and known models, then `models` (plugin, saved, and chain ones): saving a model keeps its place.
    """
    if key == 'display.theme':
        return theme_names()
    if key == 'display.spinner':
        return tuple(BUILTIN_SPINNERS)
    if key == 'model':
        from pydantic_ai_pax.models.model_catalog import CLAUDE_AGENT_MODELS, CODEX_MODELS

        return tuple(dict.fromkeys((*CODEX_MODELS, *CLAUDE_AGENT_MODELS, *known_model_names(), *models)))
    annotation = Settings.model_fields[SETTING_FIELDS[key]].annotation if key in SETTING_FIELDS else None
    if annotation is bool:
        return ('true', 'false')
    return get_args(annotation) if get_origin(annotation) is Literal else ()


def set_completions(
    args: list[str], *, plugin_models: Iterable[str] = (), saved_models: Iterable[str] = ()
) -> Iterable[str]:
    """Complete setting names and values without network calls or credentials.

    `plugin_models` are `PREFIX:NAME` models that loaded plugins offer, and `saved_models` the saved and chain ones,
    completed beside the built-in ones.
    """
    if len(args) <= 1:
        return (*SETTING_FIELDS, 'api_key')
    if len(args) != 2:
        return ()
    choices = setting_choices(args[0], models=(*plugin_models, *saved_models))
    if args[0] != 'model':
        return choices
    providers = sorted({name.partition(':')[0] + ':' for name in choices if ':' in name})
    return (*providers, *choices)


def config_completions(args: list[str]) -> Iterable[str]:
    """Suggest operations, setting names, and boolean values."""
    if len(args) <= 1:
        return ('show', 'get', 'set', 'reset')
    if len(args) == 2 and args[0] in ('get', 'set', 'reset'):
        return SETTING_FIELDS
    if len(args) == 3 and args[0] == 'set':
        return set_completions(args[1:])
    return ()


PLUGINS_USAGE = (
    'Usage: plugins list|add ID MODULE[:ATTR] [JSON]|enable ID|disable ID|remove ID'
    '\nGit repositories can be installed only inside a Pax session: /plugins add GIT_URL'
)
"""Unused by Pax, which shows `SESSION_PLUGINS_USAGE`; kept unchanged for code that imports it."""
SESSION_PLUGINS_USAGE = (
    'Usage: /plugins [list|add GIT_URL|add ID MODULE[:ATTR] [JSON]|enable ID|disable ID|remove ID|reload ID'
    '|configure ID]'
)
"""The `/plugins` usage a session shows for a bad command."""
_SHELL_PLUGINS_USAGE = (
    'Usage: plugins list\nAdd, enable, disable, or remove plugins with /plugins inside a Pax session.'
)


def added_plugin(args: list[str]) -> PluginSettings:
    """The declaration `/plugins add ID MODULE[:ATTR] [JSON]` describes, without saving it."""
    if len(args) not in (3, 4) or args[0] != 'add':
        raise ValueError(SESSION_PLUGINS_USAGE)
    settings = TypeAdapter(dict[str, JsonValue]).validate_json(args[3]) if len(args) == 4 else {}
    return PluginSettings(id=args[1], factory=args[2], settings=settings)


def plugins_command(
    store: SettingsStore,
    args: list[str],
    *,
    builtin: Sequence[PluginSettings] = (),
    project: Sequence[PluginSettings] = (),
) -> str:
    """`pax plugins`: list what a session would see, without importing plugins; only `/plugins` changes them.

    That is the saved declarations, the drop-in files, and the `project` and `builtin` ones they override.
    """
    match args:
        case [] | ['list']:
            from rich.console import Console

            from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins
            from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

            process = ProcessPlugins[None](store=store, builtin=builtin)
            pinned = canonical_plugin_declarations(project)
            entries = process.declared_entries(pinned, console=Console(stderr=True))
            return (
                '\n'.join(
                    f'{terminal_text(e.name, keep="")}: {terminal_text(e.source, keep="")} '
                    f'({"enabled" if e.declaration.enabled else "disabled"})'
                    for e in entries
                )
                or 'No plugins.'
            )
        case ['add' | 'enable' | 'disable' | 'remove', *_]:
            # Disabling can widen too: a plugin such as `hooks` may be what blocks a tool call.
            raise _session_only('plugins', args)
        case _:
            raise ValueError(_SHELL_PLUGINS_USAGE)
