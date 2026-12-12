"""The `/mcp install` and `/mcp edit` form, ported from Code Puppy's custom server form.

A list of fields: the server name, its type (stdio, http, or sse), and its JSON configuration,
edited in `$VISUAL`/`$EDITOR` in the terminal, else in a text dialog. Remote servers also get an
OAuth toggle, which Code Puppy's HTTP wizard asks about. Every server gets an on-demand toggle and,
while it is on, the description the model reads before loading it. The list's description shows the JSON and
whether it is valid. It asks through `Dialogs`, so the web UI shows the same form.
"""

import json
import shlex
import shutil
from collections.abc import Callable
from functools import partial
from typing import get_args

from anyio import to_thread
from pydantic import HttpUrl, JsonValue, TypeAdapter, ValidationError

from pydantic_ai_pax.mcp.settings import OAUTH_TIMEOUT, Server, ServerName, ServerType, StdioServer, missing
from pydantic_ai_pax.mcp.store import MCPStore
from pydantic_ai_pax.mcp.tokens import TokenStore
from pydantic_ai_pax.plugins.menus import Dialogs, Option
from pydantic_ai_pax.runtime.processes import program_executable
from pydantic_ai_pax.ui.menus.field_menu import first_error
from pydantic_ai_pax.ui.menus.menu_worker import run_worker
from pydantic_ai_pax.ui.menus.text_editor import editor_command, run_editor

SERVER_TYPES: tuple[ServerType, ...] = get_args(ServerType)
TYPE_DESCRIPTIONS: dict[ServerType, str] = {
    'stdio': 'Local command (npx, python, uvx) via stdin/stdout',
    'http': 'Streamable HTTP endpoint implementing the MCP protocol',
    'sse': 'Server-Sent Events endpoint (older MCP servers)',
}
EXAMPLES: dict[ServerType, str] = {
    'stdio': json.dumps(
        {
            'type': 'stdio',
            'command': 'npx',
            'args': ['-y', '@modelcontextprotocol/server-filesystem', '/path/to/dir'],
            'env': {'NODE_ENV': 'production'},
            'timeout': 30,
        },
        indent=2,
    ),
    'http': json.dumps(
        {
            'type': 'http',
            'url': 'http://localhost:8080/mcp',
            'headers': {'Authorization': 'Bearer $MY_API_KEY'},
            'timeout': 30,
        },
        indent=2,
    ),
    'sse': json.dumps(
        {'type': 'sse', 'url': 'http://localhost:8080/sse', 'headers': {'Authorization': 'Bearer $MY_API_KEY'}},
        indent=2,
    ),
}

NAME, TYPE, TARGET, OAUTH, ON_DEMAND, DESCRIPTION, CONFIG, EXAMPLE, SAVE, CANCEL = (
    'name',
    'type',
    'target',
    'oauth',
    'on_demand',
    'description',
    'json',
    'example',
    'save',
    'cancel',
)
Editor = Callable[[str], str | None]
_NAME: TypeAdapter[str] = TypeAdapter(ServerName)
_SERVER: TypeAdapter[Server] = TypeAdapter(Server)
_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
_URL: TypeAdapter[HttpUrl] = TypeAdapter(HttpUrl)


class ServerForm:
    """Form state and persistence for adding or editing one user server."""

    def __init__(self, store: MCPStore, *, name: str = '', server: Server | None = None) -> None:
        """Pass the saved `server` to edit it; without one the form adds a new server."""
        self.store = store
        self.editing = server is not None
        self.original = name
        self.name = name
        self.type: ServerType = server.type if server else 'stdio'
        self.config = (
            json.dumps(server.model_dump(mode='json', exclude_defaults=True) | {'type': server.type}, indent=2)
            if server
            else EXAMPLES['stdio']
        )
        self.status: str | None = None
        self._raised_from: int | float | None = None

    def name_problem(self, name: str) -> str | None:
        """Why `name` cannot be saved, or `None`."""
        name = name.strip()
        if not name:
            return 'Server name is required'
        try:
            _NAME.validate_python(name)
        except ValidationError:
            return 'Start with a letter; then letters, digits, or hyphens (max 64)'
        if name != self.original and name in self.store.load().servers:
            return f'{name} already exists'
        return None

    def parse(self) -> Server:
        """The configuration as a server of the selected type; `ValueError` explains a problem."""
        try:
            data = _OBJECT.validate_json(self.config)
        except ValidationError as exc:
            raise ValueError(f'Invalid JSON: {first_error(exc)}') from None
        try:
            return _SERVER.validate_python({**data, 'type': self.type})
        except ValidationError as exc:
            error = exc.errors()[0]
            location = '.'.join(str(part) for part in error['loc'][1:])
            raise ValueError(f'{location}: {error["msg"]}' if location else error['msg']) from None

    def problem(self) -> str | None:
        """Why the configuration cannot be saved, or `None`."""
        try:
            self.parse()
        except ValueError as exc:
            return str(exc)
        return None

    @property
    def oauth(self) -> bool:
        """Whether the configuration asks for OAuth sign-in."""
        return self._field('auth') == 'oauth'

    def toggle_oauth(self) -> None:
        """Switch browser sign-in on or off.

        A timeout too short for a browser sign-in is raised while OAuth is on, and restored when it is switched off.
        """
        try:
            data = _OBJECT.validate_json(self.config)
        except ValidationError:
            self.status = 'Fix the JSON before switching OAuth'
            return
        timeout = data.get('timeout')
        if data.get('auth') == 'oauth':
            data.pop('auth')
            if self._raised_from is not None and timeout == OAUTH_TIMEOUT:
                data['timeout'] = self._raised_from
            self._raised_from = None
            self.status = None
        else:
            data['auth'] = 'oauth'
            if isinstance(timeout, int | float) and timeout < OAUTH_TIMEOUT:
                self._raised_from, data['timeout'] = timeout, OAUTH_TIMEOUT
            self.status = None
            self._drop_authorization(data)
        self.config = json.dumps(data, indent=2)

    def _drop_authorization(self, data: dict[str, JsonValue]) -> None:
        """Remove `Authorization` headers from `data`, which OAuth replaces after sign-in."""
        headers = data.get('headers')
        if isinstance(headers, dict) and any(key.lower() == 'authorization' for key in headers):
            kept = {key: value for key, value in headers.items() if key.lower() != 'authorization'}
            data['headers'] = kept
            if not kept:
                data.pop('headers')
            self.status = 'Removed the Authorization header; OAuth sets it after sign-in'

    @property
    def on_demand(self) -> bool:
        """Whether the configuration keeps `defer_loading`, which is on unless set to `false`."""
        return self._field('defer_loading') is not False

    @property
    def description(self) -> str:
        """The configured catalog description, or `''`."""
        description = self._field('description')
        return description if isinstance(description, str) else ''

    def toggle_on_demand(self) -> None:
        """Switch on-demand loading on or off; on is the default, so it leaves the JSON."""
        self._update('on-demand loading', defer_loading=False if self.on_demand else None)

    def set_description(self, text: str) -> None:
        """Write the catalog description; empty text removes it, so the server's own one is used."""
        self._update('description', description=text.strip() or None)

    def _field(self, key: str) -> JsonValue:
        try:
            return _OBJECT.validate_json(self.config).get(key)
        except ValidationError:
            return None

    def _update(self, label: str, **values: JsonValue) -> None:
        """Set keys in the JSON; `None` removes one."""
        try:
            data = _OBJECT.validate_json(self.config)
        except ValidationError:
            self.status = f'Fix the JSON before changing {label}'
            return
        for key, value in values.items():
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
        self.config = json.dumps(data, indent=2)
        self.status = None

    def select_type(self, new: ServerType) -> None:
        """Swap in the new type's example only while the configuration is the old, untouched example."""
        if self.config.strip() == EXAMPLES[self.type].strip():
            self.config = EXAMPLES[new]
        self.type = new

    def load_example(self) -> None:
        """Replace the configuration with the selected type's example."""
        self.config = EXAMPLES[self.type]
        self.status = None

    def save(self) -> bool:
        """Persist the server; on failure `status` says why."""
        problem = self.name_problem(self.name) or self.problem()
        if problem:
            self.status = f'Save failed: {problem}'
            return False
        name = self.name.strip()
        self.store.put(name, self.parse())
        if self.editing and self.original and name != self.original:
            self.store.delete(self.original)
            TokenStore(self.original).forget()  # Tokens belong to the old name; the renamed server signs in again.
        self.name = name
        return True

    @property
    def target_label(self) -> str:
        """`URL` for remote servers, `Command` for stdio ones."""
        return 'Command' if self.type == 'stdio' else 'URL'

    def target(self) -> str:
        """The URL, or the command line with its arguments, read from the JSON."""
        try:
            data = _OBJECT.validate_json(self.config)
        except ValidationError:
            return ''
        if self.type != 'stdio':
            url = data.get('url')
            return url if isinstance(url, str) else ''
        command, args = data.get('command'), data.get('args')
        if not isinstance(command, str):
            return ''
        extra = [arg for arg in args if isinstance(arg, str)] if isinstance(args, list) else []
        return shlex.join([command, *extra])

    def target_problem(self, text: str) -> str | None:
        """Why `text` is not a usable URL or command line, or `None`."""
        text = text.strip()
        if self.type == 'stdio':
            try:
                return None if shlex.split(text) else 'Enter the program to run, then its arguments'
            except ValueError as exc:
                return str(exc)
        try:
            _URL.validate_python(text)
        except ValidationError:
            return 'Enter an http:// or https:// URL'
        return None

    def set_target(self, text: str) -> None:
        """Write the URL, or split the command line into `command` and `args`."""
        try:
            data = _OBJECT.validate_json(self.config)
        except ValidationError:
            self.status = f'Fix the JSON before editing the {self.target_label}'
            return
        if self.type == 'stdio':
            command, *args = shlex.split(text)
            data['command'] = command
            data['args'] = list[JsonValue](args)
            if not args:
                data.pop('args')
        else:
            data['url'] = text.strip()
        self.config = json.dumps(data, indent=2)
        self.status = None

    @property
    def title(self) -> str:
        """`Edit MCP Server` or `Add Custom MCP Server`."""
        return 'Edit MCP Server' if self.editing else 'Add Custom MCP Server'

    def options(self) -> list[Option]:
        """The form's rows; the OAuth row only for remote servers."""
        rows = [
            Option(value=NAME, label=f'Server Name: {self.name or "(not set)"}'),
            Option(value=TYPE, label=f'Server Type: {self.type}'),
            Option(value=TARGET, label=f'{self.target_label}: {self.target() or "(not set)"}'),
        ]
        if self.type != 'stdio':
            rows.append(Option(value=OAUTH, label=f'OAuth sign-in: {"on" if self.oauth else "off"}'))
        rows.append(Option(value=ON_DEMAND, label=f'On demand: {"on" if self.on_demand else "off"}'))
        if self.on_demand:
            rows.append(Option(value=DESCRIPTION, label=f'Description: {self.description or "(from the server)"}'))
        return [
            *rows,
            Option(value=CONFIG, label=f'JSON Configuration ({"INVALID" if self.problem() else "valid"})'),
            Option(value=EXAMPLE, label=f'Load example for {self.type}'),
            Option(value=SAVE, label='Save changes' if self.editing else 'Save & Install'),
            Option(value=CANCEL, label='Cancel'),
        ]

    def preview(self) -> str:
        """Beside the rows: name, type, JSON, and validation status."""
        problem = self.problem()
        lines = [
            f'Name   {self.name or "(not set)"}',
            f'Type   {self.type} - {TYPE_DESCRIPTIONS[self.type]}',
            '',
            *self.config.splitlines(),
            '',
            f'Invalid: {problem}' if problem else 'Configuration is valid',
        ]
        if self.status:
            lines.append(self.status)
        lines += ['', 'Use $VAR in env or headers to read secrets from your environment.']
        if self.type != 'stdio':
            lines.append('With OAuth on, /mcp auth NAME signs in through your browser.')
        lines.append(
            'On demand keeps its tools out of every prompt until the agent loads them by the description.'
            if self.on_demand
            else 'Its tools go into every prompt; turn on On demand to keep them out until the agent needs them.'
        )
        return '\n'.join(lines)


def _json_problem(text: str) -> str | None:
    try:
        json.loads(text)
    except (ValueError, RecursionError) as exc:  # also integers past the digit limit, and deeply nested JSON
        return f'Invalid JSON: {exc.msg if isinstance(exc, json.JSONDecodeError) else exc}'
    return None


def edit_in_editor(initial: str) -> str | None:
    """Open `$VISUAL` or `$EDITOR` (default `vi`) on the JSON; `None` when it could not run."""
    try:
        program, *args = editor_command(default='vi')
        return run_editor([program_executable(program), *args], initial, prefix='mcp_server_', suffix='.json')
    except (OSError, ValueError):  # ValueError: an unparsable or blank $EDITOR; the text dialog takes over.
        return None


async def run_form(form: ServerForm, dialogs: Dialogs, editor: Editor | None = None) -> bool:
    """The field-edit loop, until Save succeeds (`True`) or Cancel or backing out (`False`).

    `editor` edits the JSON on the terminal, as `edit_in_editor` does; without one, or when it cannot
    run, a text dialog asks for it. The web UI passes none: an editor would open on Pax's terminal.
    """
    while True:
        row = await dialogs.choose(title=form.title, options=form.options(), description=form.preview())
        if row is None or row == CANCEL:
            return False
        if row == SAVE:
            # Renaming forgets the old name's sign-in, which is in the keyring.
            if await to_thread.run_sync(form.save):
                return True
        else:
            await _edit_row(form, row, dialogs, editor)


async def _edit_row(form: ServerForm, row: str, dialogs: Dialogs, editor: Editor | None) -> None:
    if row == NAME:
        name = await dialogs.text(
            title='Server Name',
            label='Name',
            placeholder='letters, digits, and hyphens',
            initial=form.name,
            check=form.name_problem,
        )
        if name:
            form.name = name
    elif row == TYPE:
        await _edit_type(form, dialogs)
    elif row == TARGET:
        await _edit_target(form, dialogs)
    elif row == OAUTH:
        form.toggle_oauth()
    elif row == ON_DEMAND:
        form.toggle_on_demand()
    elif row == DESCRIPTION:
        description = await dialogs.text(
            title='Description',
            label='Description',
            placeholder="what it is for; empty uses the server's own",
            initial=form.description,
        )
        if description is not None:
            form.set_description(description)
    elif row == CONFIG:
        await _edit_json(form, dialogs, editor)
    else:  # EXAMPLE: `choose` answers only with a row it offered.
        form.load_example()


async def _edit_type(form: ServerForm, dialogs: Dialogs) -> None:
    options = [Option(value=kind, label=kind, description=TYPE_DESCRIPTIONS[kind]) for kind in SERVER_TYPES]
    picked = await dialogs.choose(title='Server Type', options=options, current=form.type)
    for kind in SERVER_TYPES:
        if kind == picked:
            form.select_type(kind)


async def _edit_target(form: ServerForm, dialogs: Dialogs) -> None:
    remote = form.type != 'stdio'
    target = await dialogs.text(
        title=form.target_label,
        label=form.target_label,
        placeholder='https://example.com/mcp' if remote else 'uvx my-mcp-server --flag',
        initial=form.target(),
        check=form.target_problem,
    )
    if target:
        form.set_target(target)


async def _edit_json(form: ServerForm, dialogs: Dialogs, editor: Editor | None) -> None:
    edited = None if editor is None else await run_worker(partial(editor, form.config))
    if edited is None:
        # The terminal's input holds one line; the browser's dialog edits the indented JSON as it is.
        initial = form.config if editor is None else _one_line(form.config)
        typed = await dialogs.text(title='JSON Configuration', label='JSON', initial=initial, check=_json_problem)
        if typed:
            edited = json.dumps(json.loads(typed), indent=2)
    if edited is not None:
        form.config = edited


def _one_line(config: str) -> str:
    try:
        return json.dumps(json.loads(config))
    except (ValueError, RecursionError):  # also integers past the digit limit, and deeply nested JSON
        return config


def _not_on_path(command: str) -> bool:
    """Whether starting `command` would fail: the lookup `/mcp start` makes, then `shutil.which` on what it returns."""
    try:
        executable = program_executable(command, pathext=True)
    except FileNotFoundError:
        return True
    return shutil.which(executable) is None


def saved_message(form: ServerForm, server: Server) -> str:
    """Next steps after saving, plus anything that will stop the server from connecting."""
    verb = 'Updated' if form.editing else 'Added'
    lines = [f'{verb} {form.name}. The agent can use it on your next prompt; /mcp start {form.name} connects now.']
    if isinstance(server, StdioServer) and _not_on_path(server.command):
        lines.append(f'{server.command} is not on PATH; install it before starting {form.name}.')
    unset = missing(server)
    if unset:
        lines.append(f'Set {", ".join(unset)} in your environment; the saved file only holds the reference.')
    return '\n'.join(lines)


async def install_form(store: MCPStore, dialogs: Dialogs, editor: Editor | None = None) -> str:
    """`/mcp install`: add a server through the form."""
    form = ServerForm(store)
    if not await run_form(form, dialogs, editor):
        return 'Exited custom server form.'
    return await to_thread.run_sync(lambda: saved_message(form, store.load().servers[form.name]))


async def edit_form(
    store: MCPStore, name: str, dialogs: Dialogs, editor: Editor | None = None
) -> tuple[str, str] | None:
    """`/mcp edit NAME`: the same form, prefilled. The saved name and message, or `None` when cancelled."""
    form = ServerForm(store, name=name, server=await to_thread.run_sync(lambda: store.load().servers[name]))
    if not await run_form(form, dialogs, editor):
        return None
    return form.name, await to_thread.run_sync(lambda: saved_message(form, store.load().servers[form.name]))
