"""Validated settings, independent of persistence and terminal code."""

import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from typing_extensions import TypedDict

from pydantic_ai_pax.config.input_bindings import (
    BusyDelivery,
    InputAction,
    InputBindings,
    KeyboardLabels,
    QuestionPlacement,
    QuestionSubmit,
    canonical_key,
)
from pydantic_ai_pax.config.theme_names import names

_WORKTREE_COMMAND_PLACEHOLDER = re.compile(r'{[A-Za-z_]\w*}')
_PROVIDER = re.compile(r'[a-z0-9][a-z0-9_-]*(?:/[a-z0-9][a-z0-9_-]*)?')


class _StoredFooter(TypedDict):
    """`footer_fields` checked on its own, so an error's location starts with the field's name."""

    footer_fields: list[str]


_STORED_FOOTER_FIELDS: TypeAdapter[_StoredFooter] = TypeAdapter(_StoredFooter)

UpdateChannel = Literal['stable', 'main']
UPDATE_CHANNELS: tuple[UpdateChannel, ...] = get_args(UpdateChannel)
STORED_MAIN_CHANNEL = 'bleeding'
"""`main`'s former name, still what is saved for it: older builds accept only this name."""
ToolCallDisplay = Literal['detailed', 'grouped']
TOOL_CALL_DISPLAYS: tuple[ToolCallDisplay, ...] = get_args(ToolCallDisplay)
TranscriptDisplay = Literal['full', 'compact']
TRANSCRIPT_DISPLAYS: tuple[TranscriptDisplay, ...] = get_args(TranscriptDisplay)
TrustLevel = Literal['trusted', 'untrusted']
FooterField = Literal[
    'model',
    'workspace',
    'permissions',
    'context',
    'output',
    'cost',
    'activity',
    'plugins',
    'updates',
    'live',
    'queued',
    'assistant_age',
]
FOOTER_FIELDS: tuple[FooterField, ...] = get_args(FooterField)
DEFAULT_FOOTER_FIELDS: tuple[FooterField, ...] = tuple(name for name in FOOTER_FIELDS if name != 'assistant_age')
PermissionMode = Literal['full', 'auto', 'read-only']
"""harness `PermissionMode`, spelled out so reading settings imports no harness code."""
PERMISSION_MODES: tuple[PermissionMode, ...] = get_args(PermissionMode)
CodeModeBackend = Literal['monty', 'ipython']
"""Code mode runner: the Monty sandbox or a local persistent IPython kernel."""
CODE_MODE_BACKENDS: tuple[CodeModeBackend, ...] = get_args(CodeModeBackend)
PERMISSIONS_SETTING = 'run.permissions'
"""The setting `/permissions` changes, defined once for every reader."""
INSTRUCTION_FILENAMES = ('AGENTS.override.md', 'AGENTS.md', 'CLAUDE.md', '.claude/CLAUDE.md')
"""Per directory, the first that exists: Codex reads `AGENTS.override.md`, then `AGENTS.md`, one file per directory.

https://learn.chatgpt.com/docs/agent-configuration/agents-md and https://code.claude.com/docs/en/memory
"""
CLAUDE_GLOBAL_FILE = '~/.claude/CLAUDE.md'
"""Claude Code's user-global file: only `global_files` loads it, never the walk-up as `~`'s `.claude/CLAUDE.md`."""
DEFAULT_GLOBAL_INSTRUCTION_FILES: tuple[str, ...] = (
    '~/.claude/CLAUDE.md',
    '~/.agents/AGENTS.md',
    '~/.codex/AGENTS.md',
)
"""User-global instruction files loaded before repository instructions by default."""
DEFAULT_UNTRUSTED_PATHS: tuple[str, ...] = (
    'node_modules',
    'vendor',
    'third_party',
    '.venv',
    'venv',
    'site-packages',
)
"""Workspace paths, besides git submodules, whose files have `'none'` authority even in a trusted folder."""


def _validate_user_path(value: str) -> str:
    path = Path(value)
    if '\0' in value or not value.strip() or (not path.is_absolute() and path.parts[:1] != ('~',)):
        raise ValueError('Use an absolute path or a path starting with `~/`.')
    return value


_UserPath = Annotated[str, AfterValidator(_validate_user_path)]


def _validate_worktree_remove_command(argv: list[str]) -> None:
    placeholders = {'{path}', '{branch}', '{repo}'}
    if not argv or not argv[0]:
        raise ValueError('Worktree removal commands must have a non-empty executable and argv')
    if any('\0' in token for token in argv):
        raise ValueError('Worktree removal command arguments cannot contain NUL')
    if any(token not in placeholders and any(name in token for name in placeholders) for token in argv):
        raise ValueError('Worktree command placeholders must fill a whole argv token')
    unknown = {token for token in argv if _WORKTREE_COMMAND_PLACEHOLDER.fullmatch(token) and token not in placeholders}
    if unknown:
        raise ValueError(f'Unknown worktree command placeholders: {", ".join(sorted(unknown))}')


class AccountSettings(BaseModel):
    """An account the settings list: `PROVIDER` or `PROVIDER@PROFILE`, as model names write it.

    Keys a newer Pax adds, such as usage thresholds, are ignored.
    """

    model_config = ConfigDict(extra='ignore', frozen=True, strict=True)
    account: str
    label: str | None = Field(default=None, min_length=1)
    settings: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    """`/model settings` for every model on this account, beneath each model's own."""

    @field_validator('account')
    @classmethod
    def _one_account(cls, value: str) -> str:
        from pydantic_ai_pax.models import LOGIN_ALIASES
        from pydantic_ai_pax.models.profiles import ALL, DEFAULT, account, split_profile

        provider, profile = split_profile(value)
        provider = LOGIN_ALIASES.get(provider, provider)
        if not _PROVIDER.fullmatch(provider) or profile == ALL:
            raise ValueError(f'{value!r}: name one account, as PROVIDER or PROVIDER@PROFILE.')
        return account(provider, None if profile == DEFAULT else profile)

    @field_validator('label')
    @classmethod
    def _printable(cls, value: str | None) -> str | None:
        if value is not None and not value.isprintable():
            raise ValueError('An account label must be printable text.')
        return value

    @field_validator('settings')
    @classmethod
    def _model_settings(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if local := sorted({'base_url', 'api_key', 'custom_params'} & value.keys()):
            raise ValueError(f'Set {", ".join(local)} in /model settings, which stay on this machine.')
        if value:
            from pydantic_ai_pax.models.model_settings import ModelSettingsForm

            ModelSettingsForm.model_validate(value, extra='ignore')
        return value

    @property
    def provider(self) -> str:
        """The model prefix it runs."""
        return self.account.partition('@')[0]

    @property
    def profile(self) -> str | None:
        """`None` for the provider's default account."""
        return self.account.partition('@')[2] or None


def _validate_chains(chains: dict[str, list[str]]) -> dict[str, list[str]]:
    from pydantic_ai_pax.models.profiles import check_name, parse_model

    for name, models in chains.items():
        check_name(name, kind='Chain name')
        if len(models) < 2:
            raise ValueError(f'chain:{name} needs at least two models.')
        for model in models:
            if model.startswith('chain:') or not parse_model(model).provider or not model.isprintable():
                raise ValueError(f'chain:{name}: {model!r} must be a PROVIDER[@PROFILE]:MODEL, not a chain.')
    return chains


class Settings(BaseModel):
    """An immutable snapshot; storage contains only explicit overrides."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    model: str | None = Field(
        default='openai-codex:gpt-6-astra',
        min_length=1,
        description='Provider-qualified model for every turn. Overrides the model baked into the agent.',
    )
    input_bindings: InputBindings = Field(
        default=InputBindings(),
        description='Decoded send, steer, newline, question and queue keys. /input test checks your terminal.',
    )
    keyboard_labels: KeyboardLabels = Field(
        default='neutral',
        description='Keyboard labels only: neutral, mac or pc. Does not detect SSH keys.',
    )
    busy_delivery: BusyDelivery = Field(
        default='next-checkpoint',
        description=(
            'Busy composer prompts: next-checkpoint steers them in after current tool work, before the next '
            'feasible model request, and the steer key queues one after the turn instead; after-turn queues a '
            'separate turn, and the steer key steers. A prompt the run refuses is queued after the turn. '
            'Commands retain their own routing.'
        ),
    )
    question_submit: QuestionSubmit = Field(
        default='ask', description='When a question waits: ask, answer it, or queue a follow-up. Never approves tools.'
    )
    question_placement: QuestionPlacement = Field(
        default='picker',
        description=(
            'Where questions and tool approvals wait: picker takes the keys as each one arrives; composer keeps '
            'your draft and keys, and the question binding (F2 by default) reviews the choices.'
        ),
    )
    request_limit: int = Field(
        default=10000,
        gt=0,
        description=(
            'Most model requests one prompt may make. The last one answers with what the model has '
            'instead of failing the turn.'
        ),
    )
    tool_retries: int = Field(
        default=3, ge=0, description='Default retries per tool call. Explicit tool retry limits take precedence.'
    )
    pool_accounts: bool = Field(
        default=False,
        description=(
            'A model without @PROFILE runs on every signed-in account of its provider, in /accounts order, '
            'as @* does, instead of on the default account. PROVIDER@default:MODEL runs the default account alone.'
        ),
    )
    accounts: list[AccountSettings] = Field(
        default=[],
        description=(
            'JSON list of accounts, each {"account": "PROVIDER[@PROFILE]"} with an optional "label" and "settings" '
            '(/model settings for every model on it). They come first in /accounts, in this order; a provider '
            'listed here pools only its listed accounts in @* and accounts.pool.'
        ),
    )
    chains: Annotated[dict[str, list[str]], AfterValidator(_validate_chains)] = Field(
        default={},
        description=(
            'JSON object of fallback chains, each NAME to its PROVIDER[@PROFILE]:MODEL list in order, run as '
            'chain:NAME. One here replaces a /model chains chain of the same name.'
        ),
    )
    code_mode: bool = Field(
        default=True,
        description=(
            'Fold tools into a run_code tool, running in the Monty sandbox or a local IPython kernel per '
            'run.code_mode_backend. Off, every tool is called natively.'
        ),
    )
    code_mode_backend: CodeModeBackend = Field(
        default='monty',
        description=(
            'Code mode runner: monty runs inside the Monty sandbox with eager execution; '
            'ipython runs full CPython in a persistent local IPython kernel (requires pydantic-ai-pax[ipython]).'
        ),
    )
    speculative_code_mode: bool = Field(
        default=False,
        description=(
            'Also start read-only calls in run_code before the model reaches them. Turns on code mode '
            'for its runs. Ctrl+X Ctrl+S toggles it.'
        ),
    )
    permissions: PermissionMode = Field(
        default='auto',
        description=(
            'What runs without asking: full runs everything; auto has a reviewer model check commands and asks only '
            'about those it flags as destructive or that delete, push, install, or reach the network, always asks '
            "before changes to Pax's own settings or the web orchestrator's state, and gives run_code the workspace "
            'read-only; read-only asks before every file write and command. /permissions sets it.'
        ),
    )
    instructions: str = Field(
        default='',
        description=(
            "Your own instructions, sent after Pax's built-in, AGENTS.md, and plugin instructions. "
            '/system-prompt edits them.'
        ),
    )
    interrupt_note: str = Field(
        default='',
        description="User-only: what Pax tells the model after you interrupt a turn; empty uses Pax's own note.",
    )
    repo_context_walk_up_roots: list[_UserPath] = Field(
        default=['~'],
        description=(
            'User-only JSON list of inclusive stops for repo_context walk_up; the nearest one containing the '
            'workspace wins, and none scans only the workspace. Requires walk_up enabled.'
        ),
    )
    repo_context_autoload_symlink_roots: list[_UserPath] = Field(
        default=[],
        description='User-only JSON list of trusted target directories for external instruction symlinks. Autoload only.',
    )
    repo_context_global_file_paths: list[_UserPath] = Field(
        default=list(DEFAULT_GLOBAL_INSTRUCTION_FILES),
        description=(
            'User-only JSON list of user-global instruction files or directories loaded before repository '
            'instructions when repo_context global_files is on. Use [] to turn them off.'
        ),
    )
    workspace_untrusted_paths: list[str] = Field(
        default=[],
        description=(
            'User-only JSON list of workspace paths, such as vendored code, whose files have no authority in a '
            'trusted folder, added to node_modules, vendor, third_party, .venv, venv, site-packages and every git '
            'submodule, which always apply.'
        ),
    )
    session_namer: bool = Field(
        default=True,
        description=(
            'Name saved sessions in the background using a model, at extra cost. By default only sessions held with '
            'the current model are named; once saved, even as true, every session from any workspace is.'
        ),
    )
    session_namer_model: str | None = Field(
        default=None, description='Naming model override; null uses the current model.'
    )
    session_import_external: bool = Field(
        default=True,
        description=(
            'List Claude Code and Codex sessions in the /resume browser next to saved ones. '
            'Off, /resume claude and /resume codex still import them.'
        ),
    )
    session_accept_messages: bool = Field(
        default=True,
        description=(
            'User-only: let other local processes, such as `pax sessions send` or another agent, and the web '
            "UI's orchestrator message your live sessions. Their messages reach the model as a named peer's words, "
            'never as yours.'
        ),
    )
    decision_model: str | None = Field(
        default=None,
        pattern=r'^(system-one|typesafe)(@[^:]+)?:.+',
        description=(
            'Decision model, such as system-one:nimble or typesafe:jev-latest, that judges smart_search and '
            'relevance compaction and answers the system_one tool; null turns them off. '
            'Its /model settings set its base_url and api_key. Applies at next start or /reload.'
        ),
    )
    theme: str = Field(
        default='default',
        description='Keep Pax colours, readable on light and dark terminals, or select a bundled Termflow palette with /theme.',
    )
    spinner: str = Field(
        default='working',
        min_length=1,
        description='Working animation; /spinner previews the choices. An unknown name shows working.',
    )
    footer_fields: list[FooterField] = Field(
        default=list(DEFAULT_FOOTER_FIELDS),
        description=(
            'Visible main-footer fields in display order, as a JSON list. An empty list hides the footer figures. '
            'Use /set to configure the layout or reset it. assistant_age is off by default.'
        ),
    )
    diff_blocks: bool = Field(
        default=False,
        description='Fill added and removed diff lines across the terminal width, instead of only behind their text.',
    )
    thinking: bool = Field(default=True, description="Show the model's thinking as it streams.")
    task_models: bool = Field(
        default=True,
        description=(
            'Name the model each sub-agent runs on in its start row, which waits for the child to report it. '
            'Off, the row prints at once without it.'
        ),
    )
    splash: bool = Field(default=True, description='Animate the startup splash. Takes effect next start.')
    full_screen: bool = Field(
        default=False,
        description=(
            'Take the whole terminal height from the start, instead of starting compact below the shell '
            'and growing as the session needs room. Takes effect next start.'
        ),
    )
    transcript: TranscriptDisplay = Field(
        default='full',
        description=(
            'How each turn renders: full prints thinking, intermediate text, tool calls, and file diffs as '
            'they arrive; compact folds a turn into a bounded process summary between the prompt and final '
            'reply that Ctrl+O expands, overriding display.tool_calls, display.tool_output, and '
            'display.grep_lines while clipping expanded shell output to display.shell_lines.'
        ),
    )
    tool_calls: ToolCallDisplay = Field(
        default='detailed',
        description=(
            'How tool calls print: detailed gives each call its own line with arguments, and in the '
            'interactive prompt collapses consecutive file reads, searches, and listings into one Explored '
            'line Ctrl+O expands; '
            'grouped counts consecutive calls by tool on one live line. Grouped ignores display.tool_output '
            'and display.tool_arg_chars; file diffs still print.'
        ),
    )
    tool_output: bool = Field(
        default=False,
        description=(
            'Show shell and grep output below tool summaries. File diffs are always shown, except that '
            'display.transcript compact folds them under Ctrl+O.'
        ),
    )
    shell_lines: int = Field(
        default=20, ge=0, le=1000, description='Shell preview lines when display.tool_output is enabled.'
    )
    grep_lines: int = Field(
        default=20, ge=0, le=1000, description='Grep preview lines when display.tool_output is enabled.'
    )
    tool_arg_chars: int = Field(
        default=40, ge=0, le=1000, description='Characters shown per tool argument value; 0 hides arguments.'
    )
    smooth_seconds: float = Field(
        default=0.5,
        ge=0.1,
        le=5,
        allow_inf_nan=False,
        description='Catch-up window for smoothed response streaming, 0.1 to 5 seconds.',
    )
    update_channel: UpdateChannel = Field(
        default='stable',
        description='Where /update looks: stable PyPI releases, or main for the newest Pax commit on main.',
    )
    worktree_remove_commands: dict[str, list[str]] = Field(
        default={},
        description='Confirmed removal on exit: absolute Git common directory -> argv.',
    )
    acp_sub_agents: bool = Field(
        default=False,
        description=(
            'Let Coder delegate tasks to itself in pax acp. Delegated tasks cannot ask the ACP client for '
            'approval, so a delegated file write or command fails instead of running, and named sub-agents '
            'are refused.'
        ),
    )

    @field_validator('accounts')
    @classmethod
    def validate_accounts(cls, value: list[AccountSettings]) -> list[AccountSettings]:
        """Each account once, so its place and settings are unambiguous."""
        counts = Counter(item.account for item in value)
        if duplicates := sorted(name for name, count in counts.items() if count > 1):
            raise ValueError(f'Accounts listed more than once: {", ".join(duplicates)}')
        return value

    @field_validator('footer_fields')
    @classmethod
    def validate_footer_fields(cls, value: list[FooterField]) -> list[FooterField]:
        """One occurrence per visible field; omitted fields are hidden."""
        if len(value) != len(set(value)):
            raise ValueError('Footer fields must be unique')
        return value

    @field_validator('workspace_untrusted_paths')
    @classmethod
    def validate_workspace_untrusted_paths(cls, value: list[str]) -> list[str]:
        """Each entry names a path: not empty, and without a NUL."""
        for path in value:
            if '\0' in path or not path.strip():
                raise ValueError('Use a path, such as `vendor` or `~/code/shared`.')
        return value

    @field_validator('worktree_remove_commands')
    @classmethod
    def validate_worktree_remove_commands(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        """Validate executable argv entries and canonical absolute repository keys."""
        normalized: dict[str, list[str]] = {}
        original_keys: dict[str, str] = {}
        for directory, argv in value.items():
            if '\0' in directory:
                raise ValueError('Worktree command keys cannot contain NUL')
            if not Path(directory).is_absolute():
                raise ValueError(f'Worktree command key must be an absolute path: {directory!r}')
            _validate_worktree_remove_command(argv)
            canonical = str(Path(directory).resolve())
            if canonical in original_keys:
                raise ValueError(
                    f'Worktree command keys {original_keys[canonical]!r} and {directory!r} resolve to the same directory'
                )
            original_keys[canonical] = directory
            normalized[canonical] = argv
        return normalized

    @field_validator('update_channel', mode='before')
    @classmethod
    def read_former_channel_name(cls, value: object) -> object:
        """Read `bleeding`, saved by older builds and by this one, as `main`."""
        return 'main' if value == STORED_MAIN_CHANNEL else value

    @field_validator('theme')
    @classmethod
    def validate_theme(cls, value: str) -> str:
        """Keep picker, project files, and saved preferences on the same registry."""
        if value not in names():
            raise ValueError(f'Unknown theme: {value}. Choose from: {", ".join(names())}')
        return value


SETTING_FIELDS = {
    'model': 'model',
    'run.request_limit': 'request_limit',
    'display.thinking': 'thinking',
    'display.task_models': 'task_models',
    'display.theme': 'theme',
    'display.diff_blocks': 'diff_blocks',
    'display.spinner': 'spinner',
    'display.footer_fields': 'footer_fields',
    'display.splash': 'splash',
    'display.full_screen': 'full_screen',
    'display.transcript': 'transcript',
    'display.tool_calls': 'tool_calls',
    'display.tool_output': 'tool_output',
    'display.shell_lines': 'shell_lines',
    'display.grep_lines': 'grep_lines',
    'display.tool_arg_chars': 'tool_arg_chars',
    'display.smooth_seconds': 'smooth_seconds',
    'run.tool_retries': 'tool_retries',
    'run.code_mode': 'code_mode',
    'run.code_mode_backend': 'code_mode_backend',
    'run.speculative_code_mode': 'speculative_code_mode',
    'run.permissions': 'permissions',
    'run.instructions': 'instructions',
    'run.interrupt_note': 'interrupt_note',
    'accounts.pool': 'pool_accounts',
    'accounts.list': 'accounts',
    'models.chains': 'chains',
    'sessions.naming': 'session_namer',
    'sessions.naming_model': 'session_namer_model',
    'sessions.import_external': 'session_import_external',
    'sessions.accept_messages': 'session_accept_messages',
    'run.decision_model': 'decision_model',
    'updates.channel': 'update_channel',
    'repo_context.walk_up_roots': 'repo_context_walk_up_roots',
    'repo_context.autoload_symlink_roots': 'repo_context_autoload_symlink_roots',
    'repo_context.global_file_paths': 'repo_context_global_file_paths',
    'workspace.untrusted_paths': 'workspace_untrusted_paths',
    'worktrees.remove_commands': 'worktree_remove_commands',
    'input.bindings': 'input_bindings',
    'input.keyboard_labels': 'keyboard_labels',
    'input.question_submit': 'question_submit',
    'input.questions': 'question_placement',
    'input.busy_delivery': 'busy_delivery',
    'acp.sub_agents': 'acp_sub_agents',
}

SETTING_KEYS = {name: key for key, name in SETTING_FIELDS.items()}
"""`Settings` field name to `/set` key, so a project file can use the model's own names."""

USER_ONLY_SETTINGS = frozenset(
    {
        'input_bindings',
        'keyboard_labels',
        'question_submit',
        'question_placement',
        'busy_delivery',
        'repo_context_walk_up_roots',
        'repo_context_autoload_symlink_roots',
        'repo_context_global_file_paths',
        'workspace_untrusted_paths',
        'worktree_remove_commands',
        'update_channel',
        'acp_sub_agents',
        'session_accept_messages',
        'interrupt_note',
    }
)
"""`Settings` fields a project file cannot set, even with approval; a file that sets one stops startup."""

STRING_SETTINGS = frozenset(
    {
        'model',
        'run.instructions',
        'run.interrupt_note',
        'input.keyboard_labels',
        'input.question_submit',
        'input.questions',
        'input.busy_delivery',
        'run.code_mode_backend',
        'run.permissions',
        'display.theme',
        'display.spinner',
        'display.transcript',
        'display.tool_calls',
        'updates.channel',
    }
)
"""Keys whose typed value is taken as text rather than parsed as JSON."""

NULLABLE_STRING_SETTINGS = frozenset({'sessions.naming_model', 'run.decision_model'})
"""Keys whose typed value is taken as text, except `null`, which resets them, and a JSON string."""


def parse_setting_text(key: str, raw: str) -> JsonValue:
    """The value that text typed for `key` stands for, before it is checked against `Settings`."""
    json_form = raw.strip() == 'null' or raw.lstrip().startswith('"')
    if key in STRING_SETTINGS or (key in NULLABLE_STRING_SETTINGS and not json_form):
        return raw
    adapter: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
    return adapter.validate_json(raw)


_BINDING_ACTIONS: tuple[InputAction, ...] = ('send', 'steer', 'newline', 'question', 'queue')


def _colliding_bindings(chosen: dict[InputAction, str], defaults: InputBindings) -> set[InputAction]:
    seen: dict[str, InputAction] = {}
    drop: set[InputAction] = set()
    for action in _BINDING_ACTIONS:
        key = chosen.get(action, defaults.key(action))
        if key in seen:
            drop.add(action if action in chosen else seen[key])
        else:
            seen[key] = action
    return drop


def _sanitize_stored_bindings(raw: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Drop future actions, future keys, and cross-version collisions; preserve invalid types for validation."""
    chosen: dict[InputAction, str] = {}
    invalid: dict[str, JsonValue] = {}
    for action in _BINDING_ACTIONS:
        if action not in raw:
            continue
        value = raw[action]
        if not isinstance(value, str):
            invalid[action] = value
            continue
        try:
            chosen[action] = canonical_key(value)
        except ValueError:
            continue
    defaults = InputBindings()
    while drop := _colliding_bindings(chosen, defaults):
        for action in drop:
            chosen.pop(action, None)
    return {**chosen, **invalid}


def validation_reason(exc: ValidationError, *, within: str | None = None, setting_keys: bool = True) -> str:
    """Each value `exc` rejects as `where: reason`, without pydantic's details.

    `where` is the location, under `within` when given; with `setting_keys`, a settings field is named by its `/set`
    key, as `pax config set` takes it, and otherwise as written, as in a project file.
    """
    keys = {field: key for key, field in SETTING_FIELDS.items()} if setting_keys else {}
    reasons: list[str] = []
    for error in exc.errors():
        reason = error['msg'].removeprefix('Value error, ')
        head, *rest = (within, *error['loc']) if within else (error['loc'] or ('',))
        where = '.'.join([str(keys.get(str(head), head)), *map(str, rest)])
        reasons.append(f'{where}: {reason}' if where else reason)
    return '; '.join(reasons)


def resolve_settings(overrides: dict[str, JsonValue], *, stored: bool = False) -> Settings:
    """Validate values; stored layouts may name fields supported only by another build."""
    unknown = overrides.keys() - SETTING_FIELDS.keys()
    if unknown:
        raise ValueError(f'Unknown settings: {", ".join(sorted(unknown))}')
    values: dict[str, JsonValue] = {SETTING_FIELDS[key]: value for key, value in overrides.items()}
    if stored and 'footer_fields' in values:
        # Project and store overrides remain raw; only the effective snapshot skips future names.
        fields = _STORED_FOOTER_FIELDS.validate_python({'footer_fields': values['footer_fields']}, strict=True)[
            'footer_fields'
        ]
        values['footer_fields'] = [field for name in fields for field in FOOTER_FIELDS if field == name]
    if stored and isinstance(stored_bindings := values.get('input_bindings'), dict):
        values['input_bindings'] = _sanitize_stored_bindings(stored_bindings)
    return Settings.model_validate(values)


_CODER_FACTORY = 'pydantic_ai_harness.coder:Coder'
_FORMER_PACKAGE = re.compile(r'^pydantic_clai2(?=[.:]|$)')
_FORMER_FOLDER_PACKAGE = re.compile(r'^pydantic_clai2_plugins_')


class PluginSettings(BaseModel):
    """Declaration for a trusted plugin: a module defining one `Plugin` subclass, `module:PluginClass`, or `module:Capability`."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    id: str = Field(min_length=1)
    factory: str = Field(pattern=r'^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?::[A-Za-z_]\w*)?$')
    path: str | None = None
    enabled: bool = True
    settings: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator('factory')
    @classmethod
    def _renamed_package(cls, factory: str) -> str:
        """Name a module of `pydantic_clai2`, this package's name before `pydantic_ai_pax`, by its current path.

        Older builds store and import factories under `pydantic_clai2`, so without this one module would pass checks
        that compare factories.
        Saved drop-in plugin namespaces (`pydantic_clai2_plugins_*`) are also mapped to `pax_plugins_*`.
        """
        return _FORMER_FOLDER_PACKAGE.sub('pax_plugins_', _FORMER_PACKAGE.sub('pydantic_ai_pax', factory))

    @model_validator(mode='after')
    def _coder_without_delegation(self) -> 'PluginSettings':
        """Preserve the delegation opt-out of declarations saved before `sub_agents` existed.

        The stock declaration explicitly opts in. Supplied agents still receive plugins per run,
        where self-delegation requires capabilities bound to the agent instead.
        """
        if self.factory != _CODER_FACTORY or 'sub_agents' in self.settings:
            return self
        return self.model_copy(update={'settings': {**self.settings, 'sub_agents': False}})
