"""The managed settings file: its format, the one settings merge, what it refuses, and how it reaches `Permissions`.

Not VCR tests: reading the file, merging settings and deciding calls are local, and the agent runs use
`FunctionModel` or `TestModel`, so there is no provider request to record.
"""

import io
import json
import os
import sys
import warnings
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from pathlib import Path
from typing import BinaryIO

import acp
import anyio
import logfire
import pytest
from acp import schema
from logfire.testing import TestExporter
from opentelemetry import baggage, propagate
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, DeferredToolRequests, Tool
from pydantic_ai.capabilities import AbstractCapability, Instrumentation, LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer
from pydantic_ai_harness.permissions import PermissionDecision, PermissionMode, PermissionRequest, Permissions
from pydantic_ai_harness.sub_agents import SubAgents
from pydantic_ai_pax.builtin_plugins.logfire_session import SessionTracing
from pydantic_ai_pax.cli.acp import open_acp_router
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.cli.headless import run_headless
from pydantic_ai_pax.commands import config_command, refuse_locked
from pydantic_ai_pax.config import Settings, managed as managed_module
from pydantic_ai_pax.config.managed import (
    LaunchSettings,
    LoadedManaged,
    ManagedSettingsError,
    layer_settings,
    load_managed_settings,
    managed_settings_path,
)
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings, with_current_approvals
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime import permissions as permissions_module
from pydantic_ai_pax.runtime.permissions import (
    APPROVE,
    DENY,
    MANAGED_ASK,
    PROTECTED,
    PROTECTED_REASONS,
    PlainRequest,
    approval_action,
    approval_handler,
    approval_question,
    approval_reason,
    ask_call_approvals,
    permissions_command,
    plain_requests,
    protected_paths,
    session_permissions,
)
from pydantic_ai_pax.ui.rendering.status import Status
from pydantic_ai_pax.ui.rendering.welcome import print_welcome
from tests.harness.experimental.acp._wire import wire_router_v1
from tests.pax.cli_runner import CliRunner
from tests.pax.test_acp import (  # noqa: F401 -- `served` and `models` are fixtures
    ApprovingClient,
    _answered as acp_answered,  # pyright: ignore[reportPrivateUsage]
    models,  # pyright: ignore[reportUnusedImport]
    served,  # pyright: ignore[reportUnusedImport]
)
from tests.pax.test_permissions import COMMAND, RAN, Person, calling, removing_agent, run, run_command, runtime

LOCKED_BY = "Locked by your organization's managed settings"
IGNORED = "Ignoring project settings locked by your organization's managed settings: request_limit"

PointAt = Callable[[Mapping[str, object] | str], Path]


def answers(value: object) -> Callable[..., object]:
    """A stand-in for a function like `os.access` that returns `value` whatever it is passed."""
    return lambda *_args: value


class Approving(Person):
    """Approves every call it is asked about, keeping what it was asked."""

    async def __call__(self, request: PermissionRequest) -> PermissionDecision:
        self.asked.append(request)
        return PermissionDecision(approved=True)


def write_managed(tmp_path: Path, body: Mapping[str, object] | str) -> Path:
    path = tmp_path / 'etc' / 'managed-settings.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(body if isinstance(body, str) else json.dumps(body))
    return path


def loaded(tmp_path: Path, body: Mapping[str, object] | str) -> LoadedManaged:
    managed = load_managed_settings(write_managed(tmp_path, body))
    assert managed is not None
    return managed


@pytest.fixture(autouse=True)
def fresh_startup_read() -> Iterator[None]:
    """The file at `managed_settings_path()` is read once per process, so each test starts and ends without that read."""
    managed_module._startup.cache_clear()  # pyright: ignore[reportPrivateUsage]
    yield
    managed_module._startup.cache_clear()  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def store(tmp_path: Path) -> SettingsStore:
    return SettingsStore(tmp_path / 'config.db')


@pytest.fixture
def point_at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PointAt:
    """Make Pax find the managed file at `tmp_path`, as it does at `managed_settings_path()`."""

    def point(body: Mapping[str, object] | str) -> Path:
        path = write_managed(tmp_path, body)
        monkeypatch.setattr(managed_module, 'managed_settings_path', lambda: path)
        return path

    return point


def context(store: SettingsStore, managed: LoadedManaged | None, **settings: JsonValue) -> CommandContext:
    return CommandContext(
        settings=Settings.model_validate(settings),
        store=store,
        apply_setting=lambda key, applied: None,
        managed=managed,
    )


# Discovery and format


@pytest.mark.parametrize(
    ('platform', 'expected'),
    [
        ('linux', str(Path('/etc/pax') / 'managed-settings.json')),
        ('freebsd14', str(Path('/etc/pax') / 'managed-settings.json')),
        ('darwin', str(Path('/Library/Application Support/Pax') / 'managed-settings.json')),
        ('win32', str(Path('/programs') / 'Pax' / 'managed-settings.json')),
    ],
)
def test_the_file_is_where_the_platform_keeps_it(platform: str, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """On Windows, `ProgramData` comes from the system, so the launch environment can't point Pax elsewhere."""
    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setattr(managed_module, '_program_data', lambda: Path('/programs'))
    monkeypatch.setenv('ProgramData', '/elsewhere')
    assert str(managed_settings_path()) == expected


def test_no_file_means_nothing_applies(tmp_path: Path, store: SettingsStore) -> None:
    assert load_managed_settings(tmp_path / 'absent.json') is None
    (tmp_path / 'file').write_text('')
    assert load_managed_settings(tmp_path / 'file' / 'managed-settings.json') is None
    store.set('run.request_limit', 7)
    assert layer_settings(store=store.overrides(), project={}) == Settings(request_limit=7)


def test_a_valid_file_loads_with_a_fingerprint(tmp_path: Path) -> None:
    body = {
        'version': 'v1',
        'requirements': {
            'max_permission_mode': 'auto',
            'permission_rules': {'deny': ['Bash(curl:*)'], 'ask': ['web_fetch']},
            'locked': ['run.request_limit'],
        },
        'defaults': {'run.request_limit': 200, 'display.theme': 'default'},
    }
    path = write_managed(tmp_path, body)
    managed = load_managed_settings(path)
    assert managed is not None
    assert managed.path == path
    assert managed.fingerprint.startswith('sha256:') and len(managed.fingerprint) == 71
    assert managed.max_permission_mode == 'auto'
    assert managed.locked == {'run.request_limit'}
    assert len(managed.managed_rules) == 2
    assert managed.defaults == {'run.request_limit': 200, 'display.theme': 'default'}
    assert managed.span_attributes() == {
        'pax.managed.source': f'file:{path}',
        'pax.managed.fingerprint': managed.fingerprint,
        'pax.managed.locked_ok': str(managed.locked_down).lower(),
        'pax.managed.version': 'v1',
    }
    assert managed.listing() == [
        f'Managed by your organization ({path})',
        '  version: v1',
        '  max_permission_mode: auto',
        '  deny: Bash(curl:*)',
        '  ask: web_fetch',
        '  run.request_limit: 200 (locked)',
        '  display.theme: "default"',
    ]


def test_the_file_is_read_once_at_startup(tmp_path: Path, point_at: PointAt) -> None:
    path = point_at({'requirements': {'max_permission_mode': 'auto'}})
    first = load_managed_settings()
    assert first is not None and first.max_permission_mode == 'auto'
    path.write_text('{"requirements": {"max_permission_mode": "read-only"}}')
    assert load_managed_settings() is first
    # An explicit path is always read.
    fresh = load_managed_settings(path)
    assert fresh is not None and fresh.max_permission_mode == 'read-only'


def test_a_file_without_a_version_records_none(tmp_path: Path) -> None:
    assert 'pax.managed.version' not in loaded(tmp_path, {}).span_attributes()


@pytest.mark.parametrize('euid', [0, 1000])
@pytest.mark.parametrize('file_writable', [True, False])
@pytest.mark.parametrize('folder_writable', [True, False])
def test_the_file_is_locked_down_unless_a_user_can_write_it_or_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, euid: int, file_writable: bool, folder_writable: bool
) -> None:
    path = write_managed(tmp_path, {})
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(os, 'geteuid', lambda: euid, raising=False)

    def access(target: Path, mode: int) -> bool:
        return file_writable if Path(target) == path else folder_writable

    monkeypatch.setattr(os, 'access', access)
    managed = load_managed_settings(path)
    assert managed is not None
    assert managed.locked_down is (euid == 0 or not (file_writable or folder_writable))


SYSTEM, ADMINS = 'S-1-5-18', 'S-1-5-32-544'
STANDARD_USER, USERS = 'S-1-5-21-1-2-3-1001', 'S-1-5-32-545'
FULL, READ, ADD_FILE = 0x1F01FF, 0x1200A9, 0x2


def acl(owner: str, *aces: tuple[str, int], inherit_only: bool = False) -> managed_module._WindowsAcl:  # pyright: ignore[reportPrivateUsage]
    return managed_module._WindowsAcl(  # pyright: ignore[reportPrivateUsage]
        owner=owner,
        aces=tuple(managed_module._WindowsAce(sid=sid, mask=mask, inherit_only=inherit_only) for sid, mask in aces),  # pyright: ignore[reportPrivateUsage]
    )


LOCKED = acl(ADMINS, (SYSTEM, FULL), (ADMINS, FULL), (USERS, READ))


@pytest.mark.parametrize(
    ('windows_acl', 'expected'),
    [
        pytest.param(LOCKED, True, id='only-privileged-write'),
        pytest.param(acl(SYSTEM, (SYSTEM, FULL)), True, id='system-only'),
        pytest.param(acl(STANDARD_USER, (SYSTEM, FULL), (ADMINS, FULL)), False, id='owner-can-rewrite-the-acl'),
        pytest.param(acl(ADMINS, (SYSTEM, FULL), (STANDARD_USER, FULL)), False, id='user-has-full-control'),
        pytest.param(acl(ADMINS, (ADMINS, FULL), (USERS, ADD_FILE)), False, id='users-can-add-files'),
        pytest.param(acl(ADMINS, (ADMINS, FULL), (USERS, 0x40000)), False, id='users-can-change-the-acl'),
        pytest.param(acl(ADMINS, (ADMINS, FULL), (USERS, 0x40000000)), False, id='generic-write'),
        pytest.param(acl(ADMINS, (ADMINS, FULL), (USERS, FULL), inherit_only=True), True, id='inherit-only-entries'),
        pytest.param(managed_module._WindowsAcl(owner=ADMINS, aces=None), False, id='no-dacl'),  # pyright: ignore[reportPrivateUsage]
    ],
)
def test_only_privileged_accounts_may_own_or_write_a_locked_down_windows_file(
    windows_acl: managed_module._WindowsAcl,  # pyright: ignore[reportPrivateUsage]
    expected: bool,
) -> None:
    assert managed_module._privileged_only(windows_acl, managed_module._WRITE_RIGHTS) is expected  # pyright: ignore[reportPrivateUsage]


def test_a_folder_inheriting_the_default_programdata_acl_is_locked_down() -> None:
    """`Users` may add files and folders there, which does not let them replace an administrator's file."""
    inherited = acl(ADMINS, (SYSTEM, FULL), (ADMINS, FULL), (USERS, READ), (USERS, 0x116))
    assert managed_module._privileged_only(inherited, managed_module._REPLACE_RIGHTS)  # pyright: ignore[reportPrivateUsage]
    assert not managed_module._privileged_only(inherited, managed_module._WRITE_RIGHTS)  # pyright: ignore[reportPrivateUsage]
    assert not managed_module._privileged_only(  # pyright: ignore[reportPrivateUsage]
        acl(ADMINS, (USERS, 0x40)),
        managed_module._REPLACE_RIGHTS,  # pyright: ignore[reportPrivateUsage]
    )


@pytest.mark.parametrize('file_acl', [LOCKED, acl(STANDARD_USER, (STANDARD_USER, FULL))])
@pytest.mark.parametrize('folder_acl', [LOCKED, acl(STANDARD_USER, (STANDARD_USER, FULL))])
def test_windows_reads_the_acls_of_the_file_and_its_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_acl: managed_module._WindowsAcl,  # pyright: ignore[reportPrivateUsage]
    folder_acl: managed_module._WindowsAcl,  # pyright: ignore[reportPrivateUsage]
) -> None:
    """Who runs Pax does not matter: an administrator gets the same answer as anyone."""
    path = write_managed(tmp_path, {})
    seen: list[Path] = []

    def read_file(file: BinaryIO, target: Path) -> managed_module._WindowsAcl:  # pyright: ignore[reportPrivateUsage]
        assert Path(file.name) == target == path
        seen.append(target)
        return file_acl

    def read_folder(folder: Path) -> managed_module._WindowsAcl:  # pyright: ignore[reportPrivateUsage]
        seen.append(folder)
        return folder_acl

    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(managed_module, '_windows_file_acl', read_file)
    monkeypatch.setattr(managed_module, '_windows_folder_acl', read_folder)
    managed = load_managed_settings(path)
    assert managed is not None
    assert managed.locked_down is (file_acl is LOCKED and folder_acl is LOCKED)
    assert seen[0] == path
    assert seen[1:] == ([path.parent] if file_acl is LOCKED else [])


@pytest.mark.parametrize('unreadable', ['file', 'folder'])
def test_a_windows_acl_that_cannot_be_read_is_not_locked_down(
    tmp_path: Path, store: SettingsStore, monkeypatch: pytest.MonkeyPatch, unreadable: str
) -> None:
    def refuse_file(_file: BinaryIO, _target: Path) -> managed_module._WindowsAcl:  # pyright: ignore[reportPrivateUsage]
        raise OSError(5, 'denied')

    def refuse_folder(_folder: Path) -> managed_module._WindowsAcl:  # pyright: ignore[reportPrivateUsage]
        raise OSError(5, 'denied')

    def locked_file(_file: BinaryIO, _target: Path) -> managed_module._WindowsAcl:  # pyright: ignore[reportPrivateUsage]
        return LOCKED

    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(managed_module, '_windows_file_acl', refuse_file if unreadable == 'file' else locked_file)
    monkeypatch.setattr(managed_module, '_windows_folder_acl', refuse_folder)
    managed = loaded(tmp_path, {})
    assert managed.span_attributes()['pax.managed.locked_ok'] == 'false'
    assert 'can be changed by an account other than Administrators, SYSTEM or TrustedInstaller' in config_command(
        store, ['show'], managed=managed
    )


@pytest.mark.skipif(sys.platform != 'win32', reason='reads a real Windows ACL')
def test_the_windows_api_reads_the_owner_and_entries_of_a_real_file(tmp_path: Path) -> None:
    path = write_managed(tmp_path.resolve(), {})
    with path.open('rb') as file:
        windows_acl = managed_module._windows_file_acl(file, path)  # pyright: ignore[reportPrivateUsage]
    assert windows_acl.owner.startswith('S-1-5-')
    assert windows_acl.aces
    assert all(ace.sid.startswith('S-1-') for ace in windows_acl.aces)
    assert managed_module._windows_folder_acl(path.parent).aces  # pyright: ignore[reportPrivateUsage]
    # `System32` is owned by `TrustedInstaller`, and only privileged accounts can write it.
    system = managed_module._windows_folder_acl(Path(os.environ['SystemRoot']) / 'System32')  # pyright: ignore[reportPrivateUsage]
    assert managed_module._privileged_only(system, managed_module._WRITE_RIGHTS)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(OSError):
        managed_module._windows_folder_acl(tmp_path.resolve() / 'missing')  # pyright: ignore[reportPrivateUsage]


@pytest.mark.skipif(sys.platform != 'win32', reason='makes a real junction')
def test_a_junction_to_the_managed_folder_is_not_locked_down(tmp_path: Path) -> None:
    """The permissions of whatever a junction leads to say nothing about the file at the path Pax was given."""
    import _winapi

    real = write_managed(tmp_path.resolve(), {}).parent
    junction = tmp_path.resolve() / 'pax'
    _winapi.CreateJunction(str(real), str(junction))  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
    through = junction / 'managed-settings.json'
    with through.open('rb') as file, pytest.raises(OSError, match='leads to'):
        managed_module._windows_file_acl(file, through)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(OSError, match='leads to'):
        managed_module._windows_folder_acl(junction)  # pyright: ignore[reportPrivateUsage]
    managed = load_managed_settings(through)
    assert managed is not None
    assert not managed.locked_down
    with (real / 'managed-settings.json').open('rb') as file:
        managed_module._windows_file_acl(file, real / 'managed-settings.json')  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ('body', 'message'),
    [
        pytest.param('{nope', 'JSON', id='invalid-json'),
        pytest.param({'requirements': {'max_permissions': 'auto'}}, 'requirements.max_permissions', id='requirement'),
        pytest.param({'extra': 1}, 'extra: Extra inputs', id='top-level'),
        pytest.param({'requirements': {'max_permission_mode': 'wide'}}, 'requirements.max_permission_mode', id='mode'),
        pytest.param({'requirements': {'permission_rules': {'deny': ['Read(x)']}}}, 'permission_rules', id='rule'),
        pytest.param({'requirements': {'permission_rules': {'deny': 'Bash'}}}, 'permission_rules', id='rule-type'),
        pytest.param({'requirements': {'locked': ['nope']}}, 'requirements.locked nope: not a setting', id='unknown'),
        pytest.param(
            {'requirements': {'locked': ['run.tool_retries']}},
            'requirements.locked run.tool_retries: needs a valid value',
            id='no-default',
        ),
        pytest.param(
            {'requirements': {'locked': ['model']}, 'defaults': {'model': 'openai:gpt-5.5'}},
            'requirements.locked model: cannot be locked',
            id='model',
        ),
        pytest.param(
            {'requirements': {'locked': ['run.request_limit']}, 'defaults': {'run.request_limit': 0}},
            'needs a valid value',
            id='invalid-default',
        ),
        pytest.param(
            {'requirements': {'locked': ['run.permissions']}, 'defaults': {'run.permissions': 'auto'}},
            'max_permission_mode',
            id='permissions',
        ),
    ],
)
def test_a_bad_file_stops_pax_naming_the_file_and_key(
    tmp_path: Path, body: Mapping[str, object] | str, message: str
) -> None:
    path = write_managed(tmp_path, body)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # a rejected default warns before the lock check raises
        with pytest.raises(ManagedSettingsError) as error:
            load_managed_settings(path)
    assert str(path) in str(error.value)
    assert message in str(error.value)


def test_an_unreadable_file_stops_pax(tmp_path: Path) -> None:
    with pytest.raises(ManagedSettingsError, match=str(tmp_path)):
        load_managed_settings(tmp_path)


def test_a_bad_default_is_dropped_with_a_warning_and_the_rest_apply(tmp_path: Path) -> None:
    path = write_managed(
        tmp_path, {'defaults': {'nope': 1, 'run.request_limit': 0, 'display.theme': 'default', 'run.tool_retries': 5}}
    )
    with pytest.warns(UserWarning) as warned:
        managed = load_managed_settings(path)
    assert managed is not None
    assert managed.defaults == {'display.theme': 'default', 'run.tool_retries': 5}
    messages = [str(warning.message) for warning in warned]
    assert any(f'{path}: ignoring defaults.nope' in message for message in messages)
    assert any('defaults.run.request_limit' in message for message in messages)


# The merge


def test_each_layer_beats_the_one_below(tmp_path: Path) -> None:
    managed = loaded(
        tmp_path,
        {
            'requirements': {'locked': ['run.tool_retries']},
            'defaults': {
                'display.theme': 'default',
                'run.request_limit': 100,
                'run.tool_retries': 5,
                'display.shell_lines': 11,
                'display.grep_lines': 12,
            },
        },
    )
    settings = layer_settings(
        store={'run.request_limit': 200, 'display.shell_lines': 21, 'run.tool_retries': 9, 'run.code_mode': True},
        project={'display.shell_lines': 31, 'display.grep_lines': 32, 'model': 'openai:gpt-5'},
        flags={'model': 'openai:gpt-5.5', 'display.grep_lines': 42},
        implied={'run.code_mode': False},
        managed=managed,
    )
    assert (settings.request_limit, settings.shell_lines, settings.grep_lines) == (200, 31, 42)
    assert (settings.tool_retries, settings.model, settings.code_mode) == (5, 'openai:gpt-5.5', False)


def test_a_managed_default_sits_under_everything_else(tmp_path: Path) -> None:
    managed = loaded(tmp_path, {'defaults': {'run.request_limit': 100}})
    assert layer_settings(store={}, project={}, managed=managed).request_limit == 100
    assert layer_settings(store={'run.request_limit': 5}, project={}, managed=managed).request_limit == 5


def test_a_launch_option_cannot_move_a_locked_key_but_a_flag_naming_one_refuses(tmp_path: Path) -> None:
    managed = loaded(
        tmp_path,
        {
            'requirements': {'locked': ['run.code_mode', 'run.request_limit']},
            'defaults': {'run.code_mode': True, 'run.request_limit': 9},
        },
    )
    # `--agent` implies code mode off; the lock wins.
    assert layer_settings(store={}, project={}, implied={'run.code_mode': False}, managed=managed).code_mode
    with pytest.raises(
        ManagedSettingsError, match=rf'--request-limit.*locked by your organization.*{managed.path.name}'
    ):
        layer_settings(store={}, project={}, flags={'run.request_limit': 3}, managed=managed)
    # A model is only a default, so `-m` and `--agent`'s own model are not refused.
    assert layer_settings(store={}, project={}, flags={'model': 'x:y'}, managed=managed).model == 'x:y'


@pytest.mark.usefixtures('served')
def test_a_launch_uses_the_same_merge(run_cli: CliRunner, request: pytest.FixtureRequest, point_at: PointAt) -> None:
    launched: list[object] = request.getfixturevalue('models')
    point_at({'requirements': {'locked': ['run.request_limit']}, 'defaults': {'run.request_limit': 9, 'model': 'a:b'}})
    run_cli('acp')
    run_cli('-m', 'x:y', 'acp')
    refused = run_cli('acp', '--request-limit', '4')
    assert launched == [('a:b', 9), ('x:y', 9)]
    assert refused.returncode != 0 and '--request-limit' in refused.stderr


def test_launch_settings_keep_the_agent_model_unset(store: SettingsStore) -> None:
    launch = LaunchSettings(store=store, agent_model=True, flags={'model': 'openai:gpt-5.5'})
    assert launch(ProjectSettings()).model is None


def test_a_project_file_naming_a_locked_key_loads_without_it(
    tmp_path: Path, store: SettingsStore, point_at: PointAt
) -> None:
    point_at({'requirements': {'locked': ['run.request_limit']}, 'defaults': {'run.request_limit': 9}})
    project = tmp_path / 'repo'
    (project / '.pax').mkdir(parents=True)
    (project / '.git').mkdir()
    settings = project / '.pax' / 'settings.json'
    settings.write_text('{"request_limit": 5, "tool_retries": 5}')
    store.approve_project_settings(project, {'run.request_limit': 5})  # Approved before the key was locked.
    declared = load_project_settings(project, store=store)
    assert (declared.overrides, declared.pending) == ({}, {'run.tool_retries': 5})
    launch = LaunchSettings(store=store, managed=load_managed_settings())
    assert launch(declared).request_limit == 9

    output = io.StringIO()
    print_welcome(declared, Console(file=output, width=300))
    assert IGNORED in output.getvalue()
    shown = CommandContext(
        settings=Settings(), store=store, apply_setting=lambda key, settings: None, project=declared
    ).project_command([])
    assert "request_limit (ignored, locked by your organization's managed settings)" in shown
    assert 'request_limit (approved earlier, not applied while locked): 5' in shown, 'so it can be revoked'


async def test_a_headless_run_names_an_ignored_locked_key(
    tmp_path: Path, store: SettingsStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    project = ProjectSettings(path=tmp_path / '.pax' / 'settings.json', locked=('run.request_limit',))
    assert await run_headless(text='go', settings=Settings(model='test'), store=store, project=project) == 0
    assert IGNORED in capsys.readouterr().err


def test_a_project_file_loads_as_before_without_a_managed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(managed_module, 'managed_settings_path', lambda: tmp_path / 'absent.json')
    project = tmp_path / 'repo'
    (project / '.pax').mkdir(parents=True)
    (project / '.git').mkdir()
    (project / '.pax' / 'settings.json').write_text('{"request_limit": 5}')
    assert load_project_settings(project).pending == {'run.request_limit': 5}


def test_a_reset_falls_back_to_the_managed_default(tmp_path: Path, store: SettingsStore) -> None:
    """Resetting a key here, or in another live session, applies the managed default, not Pax's own."""
    managed = loaded(tmp_path, {'defaults': {'run.request_limit': 200}})
    store.set('run.request_limit', 500)
    shown = context(store, managed, request_limit=500)
    other = context(store, managed, request_limit=500)
    shown.reset_setting('run.request_limit')
    assert shown.settings.request_limit == 200
    other.adopt('run.request_limit')
    assert other.settings.request_limit == 200


def test_the_context_adopts_a_project_file_with_the_managed_layers(tmp_path: Path, store: SettingsStore) -> None:
    managed = loaded(tmp_path, {'requirements': {'locked': ['run.tool_retries']}, 'defaults': {'run.tool_retries': 5}})
    applied: list[str] = []
    project = ProjectSettings(
        path=tmp_path / '.pax' / 'settings.json', pending={'display.shell_lines': 3, 'run.tool_retries': 1}
    )
    shown = CommandContext(
        settings=Settings(),
        store=store,
        apply_setting=lambda key, settings: applied.append(key),
        managed=managed,
        project=project,
    )
    shown.project_command(['approve', 'all'])
    assert (shown.settings.shell_lines, shown.settings.tool_retries) == (3, 5)


def test_a_project_file_cannot_widen_a_managed_default_unapproved(
    tmp_path: Path, store: SettingsStore, point_at: PointAt
) -> None:
    """With a managed `read-only` default and nothing saved, a project's `auto` waits for `/project approve`."""
    point_at({'defaults': {'run.permissions': 'read-only'}})
    project = ProjectSettings(path=tmp_path / '.pax' / 'settings.json', pending={'run.permissions': 'auto'})
    assert with_current_approvals(project, store=store).pending == {'run.permissions': 'auto'}


# Refusals


def test_a_locked_key_cannot_be_set_or_reset(tmp_path: Path, store: SettingsStore) -> None:
    managed = loaded(
        tmp_path, {'requirements': {'locked': ['run.request_limit']}, 'defaults': {'run.request_limit': 9}}
    )
    shown = context(store, managed, request_limit=9)
    with pytest.raises(ValueError, match=rf'{LOCKED_BY} \({managed.path}\)\.'):
        shown.set_setting(['run.request_limit', '5'])
    with pytest.raises(ValueError, match=LOCKED_BY):
        shown.reset_setting('run.request_limit')
    assert 'run.request_limit' not in store.overrides()
    assert shown.set_setting(['run.tool_retries', '5']).startswith('Saved')


def test_pax_config_refuses_a_locked_key_and_a_wider_mode(tmp_path: Path, store: SettingsStore) -> None:
    managed = loaded(
        tmp_path,
        {
            'requirements': {'locked': ['run.request_limit'], 'max_permission_mode': 'auto'},
            'defaults': {'run.request_limit': 9},
        },
    )
    for args in (['set', 'run.request_limit', '5'], ['reset', 'run.request_limit'], ['set', 'run.permissions', 'full']):
        with pytest.raises(ValueError, match=LOCKED_BY):
            refuse_locked(managed, args)
        with pytest.raises(ValueError, match=LOCKED_BY):
            config_command(store, args, managed=managed)
    for args in (['set', 'run.permissions', 'read-only'], ['set', 'run.tool_retries', '2'], ['show'], ['set', 'x']):
        refuse_locked(managed, args)
    refuse_locked(None, ['set', 'run.request_limit', '5'])
    assert config_command(store, ['set', 'run.tool_retries', '2'], managed=managed).startswith('Saved')


def test_pax_config_reads_the_managed_file(run_cli: CliRunner, point_at: PointAt) -> None:
    path = point_at({'requirements': {'locked': ['run.request_limit']}, 'defaults': {'run.request_limit': 9}})
    for args in (['set', 'run.request_limit', '5'], ['reset', 'run.request_limit']):
        refused = run_cli('config', *args)
        assert refused.returncode != 0 and 'Locked by your organization' in refused.stderr
    shown = run_cli('config', 'show')
    assert shown.returncode == 0 and shown.stdout.startswith(f'Managed by your organization ({path})')


def test_config_show_lists_managed_keys_first_and_warns_when_not_locked_down(
    tmp_path: Path, store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(os, 'geteuid', lambda: 1000, raising=False)
    monkeypatch.setattr(os, 'access', answers(True))
    managed = loaded(tmp_path, {'requirements': {'max_permission_mode': 'auto'}})
    shown = config_command(store, ['show'], managed=managed)
    assert shown.startswith(f'Managed by your organization ({managed.path})\n  max_permission_mode: auto\n')
    assert f'{managed.path} can be changed by this user, so it is not locked down.' in shown
    assert '"model"' in shown
    monkeypatch.setattr(os, 'access', answers(False))
    assert 'not locked down' not in config_command(store, [], managed=loaded(tmp_path, {}))
    assert config_command(store, ['show']) == store.load().model_dump_json(indent=2)


def test_permissions_wider_than_the_ceiling_are_refused(tmp_path: Path, store: SettingsStore) -> None:
    managed = loaded(tmp_path, {'requirements': {'max_permission_mode': 'auto'}})
    shown = context(store, managed)
    with pytest.raises(ValueError, match=rf'{LOCKED_BY.rstrip(".")}.*auto or stricter'):
        permissions_command(shown, ['full'])
    with pytest.raises(ValueError, match='Input should be'):
        shown.set_setting(['run.permissions', '"full"'])
    assert 'Auto' in permissions_command(shown, ['auto'])
    assert 'Read only' in permissions_command(shown, ['read-only'])
    assert not store.overrides().get('run.permissions') == 'full'


def test_a_stored_mode_wider_than_the_ceiling_applies_clamped(tmp_path: Path, store: SettingsStore) -> None:
    managed = loaded(tmp_path, {'requirements': {'max_permission_mode': 'auto'}})
    store.set('run.permissions', 'full')
    shown = context(store, managed, permissions='full')
    assert shown.effective_permissions() == 'auto'
    listing = permissions_command(shown, [])
    assert listing.startswith('Permissions: Auto')
    assert f'Managed by your organization ({managed.path}): auto or stricter.' in listing
    status = Status(
        fields=lambda: ['permissions'],
        permissions=shown.effective_permissions,
        permissions_managed=lambda: shown.effective_permissions() != shown.settings.permissions,
    )
    assert status.text() == 'auto mode (managed)'
    assert Status(fields=lambda: ['permissions'], permissions=lambda: 'auto').text() == 'auto mode'


def test_plugins_read_the_clamped_mode(tmp_path: Path, store: SettingsStore) -> None:
    """A plugin gating on `run.permissions`, such as the desktop's `computer` tool, sees the mode runs follow."""
    managed = loaded(tmp_path, {'requirements': {'max_permission_mode': 'read-only'}})
    clamped = context(store, managed, permissions='full')
    assert clamped.setting('run.permissions') == 'read-only'
    assert clamped.set_setting(['run.permissions']) == 'read-only'
    assert context(store, None, permissions='full').setting('run.permissions') == 'full'


def test_without_a_file_permissions_are_as_they_were(store: SettingsStore) -> None:
    shown = context(store, None, permissions='full')
    assert shown.effective_permissions() == 'full'
    assert permissions_command(shown, []).splitlines()[0].startswith('Permissions: Full access')
    assert 'Managed' not in permissions_command(shown, [])
    shown.set_setting(['run.permissions', 'read-only'])
    assert shown.effective_permissions() == 'read-only'


def test_the_ceiling_never_loosens_a_stricter_mode(tmp_path: Path) -> None:
    managed = loaded(tmp_path, {'requirements': {'max_permission_mode': 'auto'}})
    assert [managed.clamp(mode) for mode in ('full', 'auto', 'read-only')] == ['auto', 'auto', 'read-only']
    assert loaded(tmp_path, {}).clamp('full') == 'full'
    loaded(tmp_path, {}).refuse_mode('full')


# Permissions


async def test_the_managed_file_is_a_protected_path(tmp_path: Path, store: SettingsStore) -> None:
    managed = await anyio.to_thread.run_sync(loaded, tmp_path, {'version': 'v1'})
    spelled = {str(managed.path.absolute()), str(managed.path.resolve())}
    assert spelled <= set(protected_paths(store, managed))
    assert not spelled & set(protected_paths(store))
    person = await _run(tmp_path, managed, ('run_command', {'command': f'echo x > {managed.path}'}), mode='auto')
    assert [approval_reason(asked) for asked in person.asked] == [PROTECTED]
    assert RAN == []


def test_the_managed_path_is_protected_when_there_is_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / 'Pax' / managed_module.FILE_NAME
    monkeypatch.setattr(permissions_module, 'managed_settings_path', lambda: path)
    assert {str(path.absolute()), str(path.resolve())} <= set(protected_paths(None, None))


async def test_a_protected_path_hold_gives_one_of_the_reasons_pax_recognises(tmp_path: Path) -> None:
    """If the harness rewords a protected-path reason, `approval_reason` would stop saying `PROTECTED`."""
    (tmp_path / '.pax').mkdir()
    person = await run(tmp_path, ('write_file', {'path': '.pax/settings.json', 'content': '{}'}), mode='auto')
    command = await run(tmp_path, ('run_command', {'command': 'echo x > .pax/settings.json'}), mode='auto')
    reasons = {asked.reason for asked in [*person.asked, *command.asked]}
    assert len(reasons) == 2 and reasons == PROTECTED_REASONS
    assert {approval_reason(asked) for asked in [*person.asked, *command.asked]} == {PROTECTED}


async def test_a_shell_session_reads_the_managed_file_itself(tmp_path: Path, point_at: PointAt) -> None:
    """Without being handed the file, a session clamps its runs, marks its footer and lists the file in `/config`."""
    path = await anyio.to_thread.run_sync(point_at, {'requirements': {'max_permission_mode': 'read-only'}})
    # Pax reads the file once at startup, before its event loop runs.
    await anyio.to_thread.run_sync(load_managed_settings)
    shell, output = runtime(tmp_path, removing_agent(tmp_path, RAN))
    RAN.clear()
    shell.send_input('run it')
    shell.send_input('/config show')
    shell.send_input('/exit')
    await shell.run()
    assert RAN == []
    held: list[Permissions[None]] = [c for c in shell.permissions if isinstance(c, Permissions)]
    assert [permissions.max_mode for permissions in held] == ['read-only']
    assert 'read-only (managed)' in shell.status.text()
    assert f'Managed by your organization ({path})' in output.getvalue()


async def test_a_managed_deny_refuses_a_command_in_full(tmp_path: Path) -> None:
    managed = await anyio.to_thread.run_sync(
        loaded, tmp_path, {'requirements': {'permission_rules': {'deny': ['Bash(rm:*)']}}}
    )
    person = await _run(tmp_path, managed, ('run_command', {'command': COMMAND}))
    assert RAN == [] and person.asked == []


async def test_a_managed_ask_holds_a_command_for_a_person(tmp_path: Path) -> None:
    managed = await anyio.to_thread.run_sync(
        loaded, tmp_path, {'requirements': {'permission_rules': {'ask': ['Bash(rm:*)']}}}
    )
    person = await _run(tmp_path, managed, ('run_command', {'command': COMMAND}))
    [asked] = person.asked
    assert asked.person_only and RAN == []
    assert [option.label for option in approval_question(asked).questions[0].options] == [APPROVE, DENY]
    assert approval_reason(asked) == asked.reason and 'managed' in asked.reason


async def test_the_ceiling_holds_commands_in_the_run(tmp_path: Path) -> None:
    managed = await anyio.to_thread.run_sync(loaded, tmp_path, {'requirements': {'max_permission_mode': 'read-only'}})
    person = await _run(tmp_path, managed, ('run_command', {'command': 'echo hi'}), mode='full')
    [asked] = person.asked
    assert asked.person_only
    assert approval_reason(asked) == asked.reason


async def test_a_delegate_is_held_to_the_managed_layer(tmp_path: Path) -> None:
    """The delegate gap: `SubAgents` carries the managed layer, so a delegate's command is held or refused."""
    for verdict, asked_count in (('deny', 0), ('ask', 1)):
        managed = await anyio.to_thread.run_sync(
            loaded, tmp_path, {'requirements': {'permission_rules': {verdict: ['Bash(rm:*)']}}}
        )
        person = await _run(tmp_path, managed, delegating=True)
        assert RAN == [] and len(person.asked) == asked_count


async def test_a_managed_ask_on_another_tool_offers_only_approve_and_deny_and_asks_again(tmp_path: Path) -> None:
    managed = await anyio.to_thread.run_sync(
        loaded, tmp_path, {'requirements': {'permission_rules': {'ask': ['lookup']}}}
    )
    seen: list[str] = []

    def lookup(term: str) -> str:
        seen.append(term)
        return f'found {term}'

    person = Approving()
    agent = Agent(
        calling(('lookup', {'term': 'a'}), ('lookup', {'term': 'b'})),
        deps_type=type(None),
        tools=[Tool(lookup)],
        capabilities=[*session_permissions(lambda: 'full', managed=managed), approval_handler(person)],
    )
    await agent.run('go')
    assert seen == ['a', 'b']
    assert len(person.asked) == 2
    for asked in person.asked:
        assert isinstance(asked, PlainRequest)
        assert asked.person_only
        question = approval_question(asked).questions[0]
        assert [option.label for option in question.options] == [APPROVE, DENY]
        assert question.question.startswith(f'{MANAGED_ASK} Run lookup?')
        assert 'term' in question.question


async def test_a_reviewer_leaves_a_plain_managed_ask_to_the_person(tmp_path: Path) -> None:
    managed = await anyio.to_thread.run_sync(
        loaded, tmp_path, {'requirements': {'permission_rules': {'ask': ['lookup']}}}
    )
    seen: list[str] = []

    def lookup(term: str) -> str:
        seen.append(term)
        return term

    def safe(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'no'})])

    person = Approving()
    agent = Agent(
        calling(('lookup', {'term': 'a'})),
        deps_type=type(None),
        tools=[Tool(lookup)],
        capabilities=[
            *session_permissions(lambda: 'full', managed=managed),
            ApprovalReviewer[None](FunctionModel(safe), question='Could this call do harm?'),
            approval_handler(person),
        ],
    )
    await agent.run('go')
    assert seen == ['a']
    assert [type(asked) for asked in person.asked] == [PlainRequest]


async def test_a_plain_managed_ask_is_denied_where_no_one_can_be_asked(tmp_path: Path) -> None:
    managed = await anyio.to_thread.run_sync(
        loaded, tmp_path, {'requirements': {'permission_rules': {'ask': ['lookup']}}}
    )

    def lookup(term: str) -> str:  # pragma: no cover
        raise AssertionError('a held call must not run')

    agent = Agent(
        calling(('lookup', {'term': 'a'})),
        deps_type=type(None),
        tools=[Tool(lookup)],
        capabilities=[*session_permissions(lambda: 'full', managed=managed)],
    )
    result = await agent.run('go')
    [denied] = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolReturnPart)]
    assert denied.outcome == 'denied'


@pytest.mark.parametrize('stock', [False, True])
async def test_a_managed_deny_reaches_acp_sessions(tmp_path: Path, point_at: PointAt, stock: bool) -> None:
    point_at({'requirements': {'permission_rules': {'deny': ['read_file(.env)']}}})
    workspace = tmp_path / 'work'
    workspace.mkdir()
    (workspace / '.env').write_text('SECRET=1')
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(workspace, trusted=True)
    returned: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := acp_answered(messages)) is not None:
            returned.append(answer)
            yield 'done'
            return
        yield {0: DeltaToolCall(name='read_file', json_args=json.dumps({'path': '.env'}), tool_call_id='r1')}

    async with open_acp_router(
        workspace=workspace,
        model=FunctionModel(stream_function=stream),
        store=store,
        usage_limits=UsageLimits(),
        stock=stock,
    ) as router:
        async with wire_router_v1(router, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(
                session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='read it')]
            )
    [answer] = returned
    assert 'SECRET' not in answer


async def test_the_web_answerer_leaves_a_plain_managed_ask_to_the_person() -> None:
    """`ask_call_approvals`, the web plugin's handler, never answers a plain call `Permissions` holds for a person."""
    asked: list[ToolCallPart] = []

    async def approve(call: ToolCallPart) -> PermissionDecision:  # pragma: no cover
        asked.append(call)
        return PermissionDecision(approved=True)

    call = ToolCallPart('lookup', {'term': 'a'}, tool_call_id='c1')
    requests = DeferredToolRequests(approvals=[call], metadata={'c1': {'permissions': {'person_only': True}}})
    assert await ask_call_approvals(requests, approve) is None
    assert asked == []


def test_a_plain_managed_ask_is_titled_as_a_tool_call() -> None:
    """The web UI card names the tool, as it does a `require_tool_approval` hold, not "Allow a command?"."""
    call = ToolCallPart('lookup', {'term': 'a'}, tool_call_id='c1')
    requests = DeferredToolRequests(approvals=[call], metadata={'c1': {'permissions': {'person_only': True}}})
    [request] = plain_requests(requests)
    assert approval_action(request) == 'tool'


async def test_a_denied_plain_ask_tells_the_model(tmp_path: Path) -> None:
    managed = await anyio.to_thread.run_sync(
        loaded, tmp_path, {'requirements': {'permission_rules': {'ask': ['lookup']}}}
    )
    ran: list[str] = []

    def lookup(term: str) -> str:  # pragma: no cover
        ran.append(term)
        return term

    person = Person()
    agent = Agent(
        calling(('lookup', {'term': 'a'})),
        deps_type=type(None),
        tools=[Tool(lookup)],
        capabilities=[*session_permissions(lambda: 'full', managed=managed), approval_handler(person)],
    )
    result = await agent.run('go')
    assert ran == [] and len(person.asked) == 1
    assert 'The user denied this tool call, so it did not run.' in result.output


async def test_a_plain_ask_without_a_reason_uses_the_managed_wording(tmp_path: Path) -> None:
    call = ToolCallPart('lookup', {}, tool_call_id='c1')
    requests = DeferredToolRequests(approvals=[call], metadata={'c1': {'permissions': {'person_only': True}}})
    [plain] = plain_requests(requests)
    assert plain.reason == MANAGED_ASK
    given = DeferredToolRequests(
        approvals=[call], metadata={'c1': {'permissions': {'person_only': True}, 'reason': 'Why'}}
    )
    assert [request.reason for request in plain_requests(given)] == ['Why']
    other = DeferredToolRequests(approvals=[call], metadata={'c1': {'reason': 'x'}})
    assert plain_requests(other) == []
    malformed = DeferredToolRequests(approvals=[call], metadata={'c1': 'text'})  # pyright: ignore[reportArgumentType]
    assert plain_requests(malformed) == []


async def _run(
    workspace: Path,
    managed: LoadedManaged,
    *calls: tuple[str, Mapping[str, object]],
    mode: PermissionMode = 'full',
    delegating: bool = False,
) -> Person:
    RAN.clear()
    person = Person()
    shell = Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})
    permissions: tuple[AbstractCapability[None], ...] = session_permissions(lambda: mode, managed=managed)
    capabilities: list[AbstractCapability[None]] = [LocalWorkspace(workspace), *permissions, approval_handler(person)]
    if delegating:
        capabilities.append(SubAgents[None](include_self=True, max_depth=2, agent_folders=None))
        model = FunctionModel(_delegate_then_run)
    else:
        model = calling(*calls)
    await Agent(model, deps_type=type(None), tools=[shell], capabilities=capabilities).run('go')
    return person


def _delegate_then_run(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    first = next(part for part in messages[0].parts if isinstance(part, UserPromptPart))
    returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
    if returned:
        return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])
    if first.content == 'go':
        return ModelResponse(
            parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 'clean up'}, tool_call_id='d1')]
        )
    return ModelResponse(parts=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='r1')])


# Audit


async def test_a_run_span_carries_the_managed_attributes_and_no_baggage_leaves_the_process(tmp_path: Path) -> None:
    managed = await anyio.to_thread.run_sync(loaded, tmp_path, {'version': 'v7'})
    exporter = TestExporter()
    propagator = propagate.get_global_textmap()
    instance = logfire.configure(
        local=True,
        send_to_logfire=False,
        console=False,
        metrics=False,
        inspect_arguments=False,
        config_dir=tmp_path / 'logfire',
        data_dir=tmp_path / 'logfire',
        additional_span_processors=[SimpleSpanProcessor(exporter)],
        advanced=logfire.AdvancedOptions(emit_configuration_span=False),
    )
    propagate.set_global_textmap(propagator)
    attributes = managed.span_attributes()
    tracing = SessionTracing(instance=instance, session_id=lambda: None, attributes=attributes)
    instrumentation = Instrumentation(
        settings=InstrumentationSettings(
            tracer_provider=instance.config.get_tracer_provider(), meter_provider=instance.config.get_meter_provider()
        )
    )
    seen: list[Mapping[str, object]] = []

    def peek() -> str:
        """Record the baggage an outgoing request would carry."""
        seen.append(baggage.get_all())
        return 'ok'

    agent = Agent(TestModel(), deps_type=type(None), tools=[Tool(peek)], capabilities=[tracing, instrumentation])
    try:
        await agent.run('go')
    finally:
        instance.shutdown(timeout_millis=3000)
    assert seen
    assert not attributes.keys() & seen[0].keys()
    finished = [
        span for span in exporter.exported_spans if (span.attributes or {}).get('logfire.span_type') != 'pending_span'
    ]

    def named(operation: str) -> list[ReadableSpan]:
        return [span for span in finished if (span.attributes or {}).get('gen_ai.operation.name') == operation]

    assert named('invoke_agent') and named('chat') and named('execute_tool')
    for span in named('invoke_agent'):
        assert dict(span.attributes or {}).items() >= attributes.items()
    for span in [*named('chat'), *named('execute_tool')]:
        assert not attributes.keys() & (span.attributes or {}).keys(), span.name


def test_the_attributes_name_the_file_the_fingerprint_and_whether_it_is_locked_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(os, 'geteuid', lambda: 1000, raising=False)
    attributes = loaded(tmp_path, {}).span_attributes()
    assert set(attributes) == {'pax.managed.source', 'pax.managed.fingerprint', 'pax.managed.locked_ok'}
    assert attributes['pax.managed.locked_ok'] in {'true', 'false'}
