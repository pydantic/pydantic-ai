"""Coding tools, Agent Skills, and opt-in named disk-agent folders for the terminal shell."""

from __future__ import annotations

import json
import os
import unicodedata
import warnings
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import groupby
from pathlib import Path
from typing import Generic

import anyio
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
)
from rich.console import RenderableType

from pydantic_ai import Agent, AgentStreamEvent, ModelRetry
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    WrapperCapability,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import InstructionPart, ModelResponse
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness.coder import MAX_IMAGE_SIDE, Coder
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_harness.report_stale_files import ReportStaleFiles
from pydantic_ai_harness.require_verification import RequireVerification
from pydantic_ai_harness.skills import SkillCatalog, SkillDefinition, Skills
from pydantic_ai_harness.sub_agents import ModelOption, SubAgent, SubAgents, TaskControl
from pydantic_ai_harness.sub_agents._toolset import FrameworkSubAgent
from pydantic_ai_harness.warn_on_cache_busts import CacheBustDetectedEvent, WarnOnCacheBusts
from pydantic_ai_pax.builtin_plugins.coder_cache_notices import cache_footer_label, cache_notice_row
from pydantic_ai_pax.builtin_plugins.coder_folders import edit_agent_folders, is_folder_name
from pydantic_ai_pax.builtin_plugins.coder_recall import recall_capabilities, repo_scope, search_index
from pydantic_ai_pax.builtin_plugins.coder_skill_commands import SkillCommands
from pydantic_ai_pax.builtin_plugins.coder_skills import edit_skills
from pydantic_ai_pax.builtin_plugins.repo_context import codex_global_override_file
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import INSTRUCTION_FILENAMES, AccountSettings
from pydantic_ai_pax.config.project_settings import repository_directories
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.accounts import Account, signed_in_profiles
from pydantic_ai_pax.models.profiles import parse_model
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    DepsT,
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TaskProgress,
    TurnEnd,
    TurnStart,
)
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, ModelFieldSource, SettingsMenu
from pydantic_ai_pax.runtime.model_cooldowns import CooldownModel, ModelCooldowns, cooldowns_for
from pydantic_ai_pax.runtime.session import (
    ClampOversizedParts,
    InheritedSelectionFallback,
    LocalBackend,
    ModelDefaults,
    RetryOversizedParts,
    SessionModels,
    local_workspace_backend,
    resolve_model_name,
)
from pydantic_ai_pax.runtime.strict_schemas import NON_STRICT_SCHEMAS
from pydantic_ai_pax.runtime.tasks import REVIEW_AGENT_NAME, review_workspace
from pydantic_ai_pax.ui.rendering.status import StatusSegment
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

DEFAULT_SKILL_FOLDERS = ('~/.agents/skills', '~/.claude/skills', '.agents/skills', '.claude/skills')
"""Personal skills before project ones, `.agents` before `.claude`: the first skill with a name wins.

A repository, possibly untrusted, cannot shadow a skill of your own, as in Claude Code."""

SKILL_FOLDERS_FEATURE = 'coder-skill-folders'
"""Builds without it would reject a saved `skill_folders`, so they drop the setting instead."""

DISABLED_SKILLS_FEATURE = 'coder-disabled-skills'
"""Builds without it would reject a saved `disabled_skills`, so they drop the setting and offer every skill."""

TASK_CONTROL_FEATURE = 'coder-task-control'
"""Builds without it would reject a saved `task_control`, so they drop the setting."""

DELEGATE_MODELS_FEATURE = 'coder-delegate-models'
"""Builds without the delegate model menu ignore its saved configuration."""

REVIEW_AGENT_FEATURE = 'coder-review-agent'
"""Builds without the Review specialist ignore its saved opt-in."""

REQUIRE_VERIFICATION_FEATURE = 'coder-require-verification'
"""Builds without required verification ignore its saved opt-in."""

SESSION_RECALL_FEATURE = 'coder-session-recall'
"""Builds without session recall ignore its saved opt-out."""

_SAVED_KEYS = {'conversation_search': 'session_recall', 'sub_agent_models': 'delegate_models'}
"""Settings renamed for #16764, by the key they are saved under, which older builds read."""

CACHE_NOTICES_FEATURE = 'coder-cache-notices'
"""Builds without prompt-cache notices ignore its saved preference."""

REPORT_STALE_FILES_FEATURE = 'coder-report-stale-files'
"""Builds without stale-file notices ignore their saved opt-in."""

CACHE_NOTICES_CAPABILITY_ID = 'pax_cache_notices'
"""Shared capability id so sub-agents inheriting `Coder` replace the parent monitor rather than running twice."""


class DelegateModel(BaseModel):
    """One named option in the delegate model menu."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    model: str
    description: str | None = None
    settings: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator('settings')
    @classmethod
    def valid_settings(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        # The model settings menu stays unloaded until delegate overrides are configured.
        from pydantic_ai_pax.models.model_settings import ModelSettingsForm

        ModelSettingsForm.model_validate(value)
        if built := {'base_url', 'api_key'} & value.keys():
            raise ValueError(f'Set {" and ".join(sorted(built))} in /model settings, where the model is built with it.')
        return value

    @model_serializer(mode='plain')
    def _only_chosen(self) -> dict[str, JsonValue]:
        values: dict[str, JsonValue] = {'model': self.model}
        if 'description' in self.model_fields_set:
            values['description'] = self.description
        if 'settings' in self.model_fields_set:
            values['settings'] = self.settings
        return values

    @field_validator('model')
    @classmethod
    def valid_model(cls, value: str) -> str:
        ref = parse_model(value)
        if not ref.provider or not ref.name or value != value.strip() or not value.isprintable():
            raise ValueError('Use a nonempty PROVIDER[@ACCOUNT]:MODEL or chain:NAME.')
        return value


def _expand_home(value: str, *, home: Path) -> str:
    return (home / value[2:]).as_posix() if value.startswith('~/') else value


def _is_clean_name(value: str) -> bool:
    return bool(value) and value == value.strip() and value.isprintable()


class CoderSettings(BaseModel):
    """Validated coding preferences, including explicitly selected agent folders."""

    model_config = ConfigDict(extra='forbid', strict=True)

    instructions: str | None = Field(
        default=None, description='Add these instructions after the default coding instructions.'
    )
    unrestricted_filesystem: bool = Field(
        default=False, description='Let file tools reach any path on this machine, not only the project directory.'
    )
    workspace: str | None = Field(default=None, description='Deprecated workspace option, retained for saved settings.')
    repo_context: bool = Field(default=True, description='Include repository instructions with coding tools.')
    sub_agents: bool = Field(default=True, description='Enable delegation to sub-agents.')
    task_control: bool = Field(
        default=True,
        description='With sub-agents, let the model run tasks in the background and steer, answer, or cancel them.',
    )
    sub_agent_models: dict[str, DelegateModel] = Field(
        default_factory=dict,
        validation_alias=AliasChoices('sub_agent_models', 'delegate_models'),
        description=(
            'With Sub-agents enabled, offer named models or saved chains to delegate_task, '
            'in place of the saved /model list.'
        ),
    )
    review_agent: bool = Field(
        default=False,
        description='With Sub-agents enabled, add a read-only Review specialist that can use another directory.',
    )
    agent_folders: list[str] = Field(
        default_factory=list,
        description=(
            'Agent folder names or explicit paths. Names search .agents, .claude and .codex in the project and home. '
            'Use ["agents"] for standard folders, ["agents", "global"] to include global folders, or [] to disable.'
        ),
    )
    skill_folders: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SKILL_FOLDERS),
        description=(
            'Agent Skills folders, in precedence order: relative paths are in the project directory and each one '
            'above it up to the git root, nearest first; ~/ is your home. '
            'Missing folders are skipped. Use [] to turn skills off.'
        ),
    )
    disabled_skills: list[str] = Field(
        default_factory=list,
        description='Skill names hidden from the model and from the /commands, in every project.',
    )
    require_verification: bool = Field(
        default=False,
        description='Send the model back to run tests, lint, type checks, or a build when it finishes after editing code.',
    )
    conversation_search: bool = Field(
        default=True,
        validation_alias=AliasChoices('conversation_search', 'session_recall'),
        description=(
            'Let the model search this conversation and earlier saved sessions: in any repository once the search '
            'index is built, and in this repository until then. By default only sessions held with the current model '
            'are searched; once saved, even as true, every unarchived session is.'
        ),
    )
    cache_notices: bool = Field(
        default=True,
        description='Show a muted notice in the footer and transcript when a request misses the prompt cache.',
    )
    report_stale_files: bool = Field(
        default=False,
        description='Tell the model when a file it read or wrote has since changed or been deleted, as by your edits.',
    )

    @field_validator('agent_folders', 'skill_folders')
    @classmethod
    def valid_folders(cls, values: list[str], info: ValidationInfo) -> list[str]:
        for value in values:
            if not value.strip() or value != value.strip() or '\x00' in value:
                kind = 'Agent' if info.field_name == 'agent_folders' else 'Skill'
                raise ValueError(
                    f'{kind} folders must be nonempty names or paths without surrounding whitespace or NUL.'
                )
        return values

    @field_validator('disabled_skills')
    @classmethod
    def valid_skill_names(cls, values: list[str]) -> list[str]:
        for value in values:
            if not _is_clean_name(value):
                raise ValueError('Skill names must be nonempty, without surrounding whitespace or control characters.')
        # Harness compares skill names after NFKC normalization, so a name typed another way still matches.
        return [unicodedata.normalize('NFKC', value) for value in values]

    @field_validator('sub_agent_models')
    @classmethod
    def valid_delegate_keys(cls, values: dict[str, DelegateModel]) -> dict[str, DelegateModel]:
        for key in values:
            if not _is_clean_name(key):
                raise ValueError('Delegate model keys must be nonempty, without surrounding whitespace or controls.')
        return values

    @model_serializer(mode='wrap')
    def _only_chosen(self, handler: SerializerFunctionWrapHandler) -> dict[str, JsonValue]:
        """Save only the settings someone chose, so menu edits never pin the other defaults.

        Renamed settings keep their saved key, so every build sharing the database still reads them.
        """
        dumped: dict[str, JsonValue] = handler(self)
        return {_SAVED_KEYS.get(key, key): value for key, value in dumped.items() if key in self.model_fields_set}

    def folders(self, *, home: Path) -> list[str]:
        """Explicit selections and project names precede automatic personal counterparts."""
        project: list[str] = []
        personal: list[str] = []
        for value in self.agent_folders:
            if is_folder_name(value):
                for prefix in ('.agents', '.claude', '.codex'):
                    folder = f'{prefix}/{value}'
                    project.append(folder)
                    personal.append((home / folder).as_posix())
            else:
                project.append(_expand_home(value, home=home))
        return list(dict.fromkeys([*project, *personal]))

    def skill_libraries(self, *, home: Path, parents: Sequence[Path] = ()) -> list[str]:
        """`skill_folders` with `~/` expanded, each once, in precedence order.

        Relative folders are searched in the session directory and then in each of `parents`, its parents
        up to the git root, nearest directory first: every relative folder in one directory comes before
        any in the next, so `src/.claude/skills` takes precedence over the repository's `.agents/skills`,
        the way nearer instruction files do. Consecutive relative folders are searched together, so they
        keep their place relative to absolute and `~/` folders.
        """
        libraries: list[str] = []
        expanded = [_expand_home(value, home=home) for value in self.skill_folders]
        for relative, group in groupby(expanded, key=lambda library: not Path(library).is_absolute()):
            folders = list(group)
            libraries.extend(folders)
            if relative:
                libraries.extend((parent / folder).as_posix() for parent in parents for folder in folders)
        return list(dict.fromkeys(libraries))


def _below_home(value: str, *, home: Path) -> bool:
    """Whether `value` is a `~/` folder inside `home`: not `home` itself (`~/`), nor outside it (`~/../shared`)."""
    if not value.startswith('~/'):
        return False
    folder = Path(os.path.normpath(home / value[2:]))
    return folder != home and folder.is_relative_to(home)


def operator_paths(settings: CoderSettings, *, home: Path) -> list[str]:
    """The files in your home that an untrusted folder's `LocalWorkspace` keeps at `'operator'` authority.

    That is the skill and agent folders `settings` names under `home`, the instruction files in `home` itself
    (`INSTRUCTION_FILENAMES`: `~/AGENTS.override.md`, `~/AGENTS.md`, `~/CLAUDE.md`, `~/.claude/CLAUDE.md`), and
    Codex's global `AGENTS.override.md`, which `codex_sessions.home()` locates, not `home`. The folders between the
    repository and `home` are not on it: they belong to whoever put them there.
    """
    # The skill and agent folders under `home`, which are yours whatever the folder you work in.
    skills = [_expand_home(value, home=home) for value in settings.skill_folders if _below_home(value, home=home)]
    agents = [_expand_home(value, home=home) for value in settings.agent_folders if _below_home(value, home=home)] + [
        (home / f'{prefix}/{value}').as_posix()
        for value in settings.agent_folders
        if is_folder_name(value)
        for prefix in ('.agents', '.claude', '.codex')
    ]
    return [
        *dict.fromkeys([*skills, *agents]),
        *(str(home / name) for name in INSTRUCTION_FILENAMES),
        str(codex_global_override_file()),
    ]


def _description(key: str) -> str:
    return CoderSettings.model_fields[key].description or ''


_INSTRUCTIONS = FieldRow(
    key='instructions',
    label='Instructions',
    description=f'{_description("instructions")}\nChoosing it opens a text editor.',
    default='',
)


class CoderSource(ModelFieldSource[CoderSettings], Generic[DepsT]):
    """File access and delegation settings, saved through the same validated model."""

    title = 'Coder settings'

    def __init__(self, host: PluginHost[DepsT]) -> None:
        super().__init__(host, CoderSettings, title=self.title)
        self.host = host

    def rows(self) -> tuple[FieldRow, ...]:
        settings = self.settings
        folders, disabled = settings.agent_folders, settings.disabled_skills
        return (
            self._toggle('unrestricted_filesystem', 'Unrestricted filesystem'),
            self._toggle('sub_agents', 'Sub-agents', 'Enable delegation.'),
            self._toggle('task_control', 'Task control'),
            FieldRow(
                key='agent_folders',
                label='Agent folders',
                description='Manage sub-agent definition folders.\nChoosing it opens the folder list.\nAn empty list turns disk agents off.',
                default=self._default('agent_folders'),
                choice_labels={
                    '[]': 'None (off)',
                    **({json.dumps(folders): f'{len(folders)} selected'} if folders else {}),
                },
            ),
            FieldRow(
                key='skill_folders',
                label='Skill folders',
                description=_description('skill_folders'),
                default=self._default('skill_folders'),
            ),
            FieldRow(
                key='disabled_skills',
                label='Skills',
                description='Turn each skill on or off.\nChoosing it opens the skill list.',
                default=self._default('disabled_skills'),
                choice_labels={
                    '[]': 'All on',
                    **({json.dumps(disabled): f'{len(disabled)} off'} if disabled else {}),
                },
            ),
            FieldRow(
                key='sub_agent_models',
                label='Sub-agent models',
                description=_description('sub_agent_models'),
                default=self._default('sub_agent_models'),
            ),
            self._toggle('review_agent', 'Review specialist'),
            self._toggle('require_verification', 'Require verification'),
            self._toggle('conversation_search', 'Conversation search'),
            self._toggle('cache_notices', 'Cache notices'),
            self._toggle('report_stale_files', 'Stale file notices'),
            _INSTRUCTIONS,
        )

    def _default(self, key: str) -> str:
        """The value a reset restores, as typed: the shipped declaration's, else the model's."""
        shipped = self.host.default_settings
        value = (
            shipped[key] if key in shipped else CoderSettings.model_fields[key].get_default(call_default_factory=True)
        )
        return json.dumps(value)

    def _toggle(self, key: str, label: str, description: str | None = None) -> FieldRow:
        return FieldRow(
            key=key,
            label=label,
            description=description or _description(key),
            default=self._default(key),
            choices=('true', 'false'),
            allow_custom=False,
        )

    def current(self, row: FieldRow) -> str:
        """Instructions show their first line, so several lines never reach the row."""
        text = super().current(row)
        if row.key == _INSTRUCTIONS.key and '\n' in text:
            return f'{text.splitlines()[0]} …'
        return text

    async def edit_instructions(self, dialogs: Dialogs) -> list[str]:
        """The Instructions row: edit them over several lines; an empty text resets them."""
        current = await anyio.to_thread.run_sync(lambda: self.settings.instructions or '')
        text = await dialogs.text(
            title='Instructions',
            label='Instructions',
            initial=current,
            multiline=True,
            description=_description('instructions'),
        )
        if text is None or text == current:
            return []
        if not text:
            return [await anyio.to_thread.run_sync(self.reset, _INSTRUCTIONS)]
        return [await anyio.to_thread.run_sync(self.apply, _INSTRUCTIONS, text)]

    def reset(self, row: FieldRow) -> str:
        """Restore Pax's built-in value, else the model's default."""
        shipped = self.host.default_settings
        if row.key not in shipped:
            return super().reset(row)
        self.save(self._with(row.key, shipped[row.key]))
        return f'Reset {row.label}.'

    def _with(self, key: str, value: JsonValue) -> CoderSettings:
        data: dict[str, JsonValue] = self.settings.model_dump(mode='json')
        data[key] = value
        return CoderSettings.model_validate(data)

    def agent_folders(self) -> list[str]:
        return self.settings.agent_folders

    def sub_agents_enabled(self) -> bool:
        return self.settings.sub_agents

    def expand_folder(self, value: str) -> list[str]:
        """The locations one entry searches, in the order the Coder plugin passes them on."""
        return CoderSettings(agent_folders=[value]).folders(home=Path.home())

    def save_agent_folders(self, folders: list[str]) -> None:
        """Persist the folder list, keeping every other Coder preference."""
        self.save(self._with('agent_folders', list[JsonValue](folders)))

    def disabled_skills(self) -> list[str]:
        return self.settings.disabled_skills

    def save_disabled_skills(self, names: list[str]) -> None:
        """Persist the skills that are off, keeping every other Coder preference."""
        self.save(self._with('disabled_skills', list[JsonValue](names)))


@dataclass
class _ProjectSkills(WrapperCapability[DepsT]):
    """Harness `Skills` that read the run's directory and its repository, or the project directory without a workspace.

    A run in another directory on this machine, such as an ACP session's folder, reads the skill folders there and
    in its parents up to its own git root in place of the project directory's. A workspace elsewhere, whose paths
    are not this machine's, keeps the project directory's folders.

    Core attaches the run's workspace before `for_run`, even one a capability function supplies, so
    `Skills` reads its catalog from the workspace the run works in. A run with none at all, such as an
    agent a session tool runs with `coder`'s capabilities and no workspace source of its own, reads the
    project directory here, but `Coder` then fails the run in `before_run`, before the model sees the
    catalog, so an untrusted folder's skills never reach it.

    The `Skills` sits in a group, so core still sees it and another `Skills` on the agent combines with it.
    Core keeps the combined one where the last of them was, so one combined outside this wrapper reads
    the run's workspace as before.
    """

    project: LocalBackend = field(kw_only=True)
    """The session's directory (`PluginHost.directory`), where the commands' skills are read."""

    skills: Skills[DepsT] | None = field(kw_only=True)
    """`coder`'s `Skills` for the project directory, which the group holds; `None`, and an empty group, where they
    failed to load."""

    skills_in: Callable[[Path], Awaitable[Skills[DepsT] | None]] = field(kw_only=True)
    """The model's `Skills` for a directory: `skills` in the project directory, its own elsewhere."""

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
        if not ctx.workspace.attached:
            ctx = replace(ctx, workspace=Workspace(self.project))
        # Combined with another `Skills`, the group serves that one's libraries too, so it is kept as it is.
        held = self.wrapped.capabilities if isinstance(self.wrapped, CombinedCapability) else [self.wrapped]
        alone = len(held) == (self.skills is not None) and all(capability is self.skills for capability in held)
        if not alone or not isinstance(ctx.workspace.backend, LocalBackend):
            return await super().for_run(ctx)
        skills = await self.skills_in(Path(await ctx.workspace.working_dir()))
        if skills is self.skills or skills is None:
            return await super().for_run(ctx)
        try:
            return await WrapperCapability[DepsT].for_run(replace(self, wrapped=CombinedCapability([skills])), ctx)
        except (UserError, ValueError, OSError) as exc:
            # As at load: a folder that fails there leaves skills out of this run, not the file and shell tools.
            warnings.warn(terminal_text(f'Skills are off: {exc}', keep=''), UserWarning)
            return CombinedCapability([])


class CoderPlugin(Plugin[CoderSettings, DepsT]):
    """Harness `Coder` and `Skills`, a `/command` per skill, and a field editor for the preferences."""

    # Tags each setting, so a build that cannot read it uses the default instead of failing to load `coder`.
    requires = {
        'task_control': [TASK_CONTROL_FEATURE],
        'skill_folders': [SKILL_FOLDERS_FEATURE],
        'disabled_skills': [DISABLED_SKILLS_FEATURE],
        'delegate_models': [DELEGATE_MODELS_FEATURE],
        'review_agent': [REVIEW_AGENT_FEATURE],
        'require_verification': [REQUIRE_VERIFICATION_FEATURE],
        'session_recall': [SESSION_RECALL_FEATURE],
        'cache_notices': [CACHE_NOTICES_FEATURE],
        'report_stale_files': [REPORT_STALE_FILES_FEATURE],
    }

    def __init__(self, host: PluginHost[DepsT], settings: CoderSettings) -> None:
        super().__init__(host, settings)
        self._skills: Skills[DepsT] | None = None
        self._skills_repository: tuple[Path, ...] = ()
        self._skill_workspace: LocalBackend | None = None
        self._skill_definitions: tuple[SkillDefinition, ...] = ()
        self._skill_notices: tuple[str, ...] = ()
        self._skill_commands: SkillCommands[DepsT] | None = None
        self._saved_models: tuple[str, ...] = ()
        self._cache_monitor: WarnOnCacheBusts[DepsT] | None = (
            WarnOnCacheBusts[DepsT](warn=False, id=CACHE_NOTICES_CAPABILITY_ID) if settings.cache_notices else None
        )
        self._cache_notice: str = ''
        self._conversation_id: str = host.conversation.conversation_id

    async def prepare(self) -> None:
        """Read the saved models and the skill folders once, for the delegate menu, the `/skill-name` commands, and load notices.

        The model's catalog is read again at the start of every run, so it lists a skill added since;
        its command arrives when the plugin loads again.
        """
        self._saved_models = await self._offered_models()
        if not self.settings.skill_folders:
            return
        directory = self.host.directory
        self._skills_repository = await self._repository(directory)
        libraries = await self._skill_libraries(self._skills_repository)
        self._skill_workspace = local_workspace_backend(directory)
        self._skill_commands = SkillCommands[DepsT](
            project=self._skills_repository[0], repository=self._skills_repository[-1], load=self._command_skills
        )
        listed = Skills[DepsT](libraries, missing_directories='skip', duplicate_names='keep_first')
        try:
            catalog = await listed.load(self._skill_workspace)
        except (UserError, ValueError, OSError) as exc:
            # A misconfigured or unreadable folder would otherwise fail every turn, so runs here leave skills
            # out and the file and shell tools still load.
            self._skill_notices = (f'Skills are off: {exc}',)
            return
        self._skills = self._model_skills(libraries)
        self._skill_definitions = catalog.skills
        # Only skipped skills are reported. Fields such as `allowed-tools` belong to other clients that share
        # the skill folders, so naming them at every launch would be a warning nobody can act on.
        self._skill_notices = tuple(skipped.message for skipped in catalog.skipped)

    @staticmethod
    async def _repository(directory: Path) -> tuple[Path, ...]:
        """`directory`, resolved, then its parents up to the git root."""
        return tuple(await anyio.to_thread.run_sync(repository_directories, directory))

    async def _skill_libraries(self, directories: Sequence[Path]) -> list[str]:
        """`skill_folders` for a directory and its parents up to the git root; the directory itself stays relative."""
        _, *parents = directories
        return self.settings.skill_libraries(home=Path(await anyio.Path.home()), parents=parents)

    def _model_skills(self, libraries: Sequence[str]) -> Skills[DepsT]:
        """The model's skills, without the ones turned off.

        The setting is the same in every project, so a name this project lacks is skipped. The commands and the
        settings menu read every skill.
        """
        return Skills[DepsT](
            libraries,
            exclude=self.settings.disabled_skills,
            missing_directories='skip',
            duplicate_names='keep_first',
            unknown_names='skip',
        )

    async def _skills_in(self, directory: Path) -> Skills[DepsT] | None:
        """The model's `Skills` for a run in `directory`: the project directory's, or another's, such as an ACP session's.

        The git root is found again each run, as launching Pax there would. The run's workspace gives each skill
        file its authority, as for the session's own folder.
        """
        directories = await self._repository(directory)
        if directories == self._skills_repository:
            return self._skills
        return self._model_skills(await self._skill_libraries(directories))

    def _host_setting(self, key: str) -> JsonValue:
        try:
            return self.host.setting(key)
        except KeyError:
            return None

    def _model_filter_options(self) -> tuple[bool, list[AccountSettings], dict[str, list[str]]]:
        pool_raw = self._host_setting('accounts.pool')
        pool_accounts = pool_raw if isinstance(pool_raw, bool) else False
        accounts_raw = self._host_setting('accounts.list')
        listed_accounts = (
            [AccountSettings.model_validate(item) for item in accounts_raw] if isinstance(accounts_raw, list) else []
        )
        chains_raw = self._host_setting('models.chains')
        configured_chains = (
            {
                k: [m for m in v if isinstance(m, str)]
                for k, v in chains_raw.items()
                if isinstance(k, str) and isinstance(v, list)
            }
            if isinstance(chains_raw, dict)
            else {}
        )
        return pool_accounts, listed_accounts, configured_chains

    async def _offered_models(self) -> tuple[str, ...]:
        """The saved models, their signed-in profile variants and the active model, for delegation to offer.

        Empty when that leaves no model besides the active one, when `sub_agent_models` is configured, so that menu
        stays the only one, or when sub-agents are off.
        Excludes saved models whose signed-in account or profile credentials are missing.
        Read when the plugin loads, so the menu in the tool schema changes only when the saved models do and
        `/reload` or a new session reads them.
        """
        database = self.host.settings_database
        if self.settings.sub_agent_models or not self.settings.sub_agents or database is None:
            return ()
        options = self._model_filter_options()
        configured = self._host_setting('model')
        active = configured if isinstance(configured, str) else await self.host.default_model_name()
        names = await anyio.to_thread.run_sync(lambda: _usable_saved_models(SettingsStore(database), active, *options))
        return tuple(names) if any(name != active for name in names) else ()

    def _cooldowns(self) -> ModelCooldowns | None:
        database = self.host.settings_database
        return None if database is None else cooldowns_for(database)

    def _offered_model_targets(self) -> tuple[tuple[str, str], ...]:
        if self.settings.sub_agent_models:
            return tuple((key, option.model) for key, option in self.settings.sub_agent_models.items())
        return tuple((name, name) for name in self._saved_models)

    def _sub_agents(self) -> SubAgents[DepsT] | None:
        settings = self.settings
        if not settings.sub_agents:
            return None
        has_options = bool(settings.sub_agent_models or self._saved_models or settings.review_agent)
        agents: list[SubAgent[object]] = []
        if settings.review_agent:
            reviewer = Agent(
                deps_type=object,
                name=REVIEW_AGENT_NAME,
                description='Review code and proposed changes with read-only file tools.',
                instructions=(
                    'Read the repository instructions in your workspace. '
                    'Review the code or changes described in the task. '
                    'Return actionable findings with file paths.'
                ),
                capabilities=[
                    FileSystem[object](read_only=True, max_image_side=MAX_IMAGE_SIDE),
                    RepoContext[object](walk_up='repo_root'),
                    NON_STRICT_SCHEMAS,
                ],
            )
            agents.append(FrameworkSubAgent(reviewer, read_only=True, resumable=False, can_ask_questions=False))
        models: dict[str, ModelOption] = {}
        if settings.sub_agent_models:
            # Keep `model_settings` unloaded at startup until delegate overrides are configured.
            from pydantic_ai_pax.models.model_settings import ModelSettingsForm

            models = {
                key: ModelOption(
                    option.model,
                    description=option.description,
                    settings=ModelSettingsForm.model_validate(option.settings).to_model_settings(),
                )
                for key, option in settings.sub_agent_models.items()
            }
        elif self._saved_models:
            models = {name: ModelOption(name) for name in self._saved_models}
        shared: list[AgentCapability[DepsT]] = (
            [SessionModels[DepsT](self._resolve_delegate_model), ModelDefaults[DepsT](self.host.model_settings)]
            if has_options
            else []
        )
        if (cooldowns := self._cooldowns()) is not None:
            shared.append(_DelegateCooldownTracker[DepsT](cooldowns))
        shared.append(InheritedSelectionFallback(None if has_options else self.host.resolve_model))
        shared += [ClampOversizedParts[DepsT](), RetryOversizedParts[DepsT]()]
        if self._cache_monitor is not None:
            shared.append(self._cache_monitor)
        return SubAgents[DepsT](
            agents=agents,
            models=models,
            include_self=True,
            agent_folders=settings.folders(home=Path.home()) or None,
            # Pax asks you about each delegation to an untrusted folder's sub-agent, through its approval handling.
            untrusted_agents='ask',
            task_control=TaskControl() if settings.task_control else None,
            workspace_resolver=review_workspace if settings.review_agent else None,
            shared_capabilities=shared,
        )

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        settings = self.settings
        sub_agents = self._sub_agents()
        coder = Coder[DepsT](
            instructions=settings.instructions,
            unrestricted_filesystem=settings.unrestricted_filesystem,
            repo_context=settings.repo_context,
            # Pax supplies its own `Skills` below, with `skill_folders` and `disabled_skills`.
            skills=False,
            sub_agents=sub_agents or False,
            detect_loops=False,
        )
        capabilities: list[AgentCapability[DepsT]] = [coder]
        if sub_agents is not None:
            offered = self._offered_model_targets()
            if offered:
                capabilities.append(
                    _CooldownNotice[DepsT](self._cooldowns, offered, self._runs_on, id='pax.delegate_model_cooldowns')
                )
        if self._cache_monitor is not None:
            capabilities.append(self._cache_monitor)
        if settings.require_verification:
            capabilities.append(RequireVerification[DepsT]())
        if settings.report_stale_files:
            # One instance for the plugin's life, so a conversation's records outlast each run.
            capabilities.append(ReportStaleFiles[DepsT]())
        if self._skill_workspace is not None and self._skill_commands is not None:
            capabilities += [
                _ProjectSkills[DepsT](
                    CombinedCapability([] if self._skills is None else [self._skills]),
                    project=self._skill_workspace,
                    skills=self._skills,
                    skills_in=self._skills_in,
                ),
                self._skill_commands,
            ]
        if settings.conversation_search:
            capabilities.extend(
                recall_capabilities(self.host, cross_model='conversation_search' in settings.model_fields_set)
            )
        return capabilities

    async def _runs_on(self, name: str) -> Sequence[str]:
        """The models `name` runs on, or `name` alone when it can't run, which resolving it reports."""
        try:
            return await self.host.expand_model(name)
        except Exception:  # noqa: BLE001 -- a plugin's account check can raise anything; it mustn't fail the turn.
            return (name,)

    async def _resolve_delegate_model(self, ctx: ModelResolutionContext[DepsT], name: str) -> Model | None:
        """Build `name` without the models of a chain or pool in quota cooldown, refusing it when all of them are."""
        if (cooldowns := self._cooldowns()) is None:
            return await resolve_model_name(self.host.resolve_model, name)
        members = await self._runs_on(name)
        if (label := cooldowns.status_label(*members)) is not None:
            alternatives = [
                key
                for key, target in self._offered_model_targets()
                if target != name and cooldowns.remaining(*await self._runs_on(target)) is None
            ]
            alt_text = (
                f' Try one of: {", ".join(alternatives)}.' if alternatives else ' Omit `model` or handle directly.'
            )
            raise ModelRetry(f'Model {name!r} is unavailable ({label}).{alt_text}')
        if list(members) == [name]:
            return await resolve_model_name(self.host.resolve_model, name)
        from pydantic_ai_pax.models.resolver import fallback_model

        first, *rest = [
            CooldownModel(await self.host.resolve_model(member), name=member, cooldowns=cooldowns)
            for member in members
            if cooldowns.remaining(member) is None
        ]
        return fallback_model(first, *rest) if rest else first

    def get_commands(self) -> Sequence[Command]:
        return tuple(
            Command(
                name=skill.name,
                # Skill files come from the repository, so control characters must not reach the terminal.
                description=f'Skill: {terminal_text(skill.description.splitlines()[0])}',
                handler=partial(self._invoke, skill),
                raw=True,
                overridable=True,
            )
            for skill in self._skill_definitions
            if skill.user_invocable and skill.name not in self.settings.disabled_skills
        )

    async def _command_skills(self) -> SkillCatalog:
        """The skills the commands run, read from the launch directory now."""
        assert self._skills is not None and self._skill_workspace is not None, 'skill commands need loaded skills'
        return await self._skills.load(self._skill_workspace)

    async def _invoke(self, loaded: SkillDefinition, args: list[str]) -> str:
        """Run the command line as a prompt, followed by the skill as the folders hold it then, not as it was at load."""
        assert self._skill_commands is not None, 'skill commands need loaded skills'
        catalog = await self._command_skills()
        skill = next((skill for skill in catalog.skills if skill.name == loaded.name), None)
        if skill is None:
            problem = next((skipped.message for skipped in catalog.skipped if skipped.path == loaded.path), None)
            detail = problem or f'no skill folder has it any more; it was in {loaded.path}.'
            # Skill files come from the repository, so control characters must not reach the terminal.
            raise ValueError(terminal_text(f'Skill {loaded.name!r} is gone: {detail} /reload updates the commands.'))
        if not skill.user_invocable:
            raise ValueError(f'Skill {loaded.name!r} is now `user-invocable: false`. /reload updates the commands.')
        self._skill_commands.pending = skill.name, args[0] if args else ''
        self.host.submit_prompt(f'/{skill.name} {args[0] if args else ""}'.rstrip())
        return ''

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (self._cache_notice_segment,) if self.settings.cache_notices else ()

    def _cache_notice_segment(self) -> str:
        return self._cache_notice

    def render(self, event: AgentStreamEvent) -> RenderableType | None:
        if not self.settings.cache_notices or not isinstance(event, CacheBustDetectedEvent):
            return None
        self._cache_notice = cache_footer_label(event)
        return cache_notice_row(event)

    def render_task(self, event: TaskProgress) -> RenderableType | None:
        if not self.settings.cache_notices or not isinstance(event.event, CacheBustDetectedEvent):
            return None
        self._cache_notice = cache_footer_label(event.event, sub_agent=True)
        return cache_notice_row(event.event, sub_agent=f'{event.task.agent} [{event.task.id[:8]}]')

    async def on_session_start(self, event: SessionStart) -> None:
        for notice in self._skill_notices:
            self.host.warn(terminal_text(notice))
        if self.settings.conversation_search and (index := search_index(self.host.conversation.step_store)) is not None:
            # Searches use the index for this repository's sessions once its scoped warm-up (`repo_scope`) is done,
            # before the full build of every session, and scan until then. Sessions in this process share the build;
            # it is cancelled only once the last of them ends.
            index.start(self, scope=repo_scope(self.host))

    async def on_session_end(self, event: SessionEnd) -> None:
        if (index := search_index(self.host.conversation.step_store)) is not None:
            await index.stop(self)

    async def on_turn_start(self, event: TurnStart) -> None:
        if not event.automated:
            self._cache_notice = ''
            if (commands := self._skill_commands) is not None:
                # A command's prompt runs before input queued in the editor, so a turn with a line starting `/name` is its own.
                # One without it means the shell dropped that prompt, such as with no model chosen yet.
                ours = commands.pending is not None and any(
                    line.split(maxsplit=1)[:1] == [f'/{commands.pending[0]}'] for line in event.text.splitlines()
                )
                commands.armed, commands.pending = commands.pending if ours else None, None

    async def on_turn_end(self, event: TurnEnd) -> None:
        if self._skill_commands is not None:
            self._skill_commands.armed = None

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        if event.conversation_id != self._conversation_id:
            self._conversation_id = event.conversation_id
            self._cache_notice = ''

    def settings_menu(self) -> SettingsMenu:
        source = CoderSource(self.host)
        return SettingsMenu(
            source=source,
            actions={
                'agent_folders': partial(edit_agent_folders, source),
                'disabled_skills': partial(edit_skills, source, self._skill_definitions),
                'instructions': source.edit_instructions,
            },
        )


def _usable_saved_models(
    store: SettingsStore,
    active: str | None,
    pool_accounts: bool,
    listed_accounts: list[AccountSettings],
    configured_chains: dict[str, list[str]],
) -> list[str]:
    """Saved models, their signed-in profile variants and the active model, kept only when their credentials work."""
    from pydantic_ai_pax.models.resolver import model_has_credentials, saved_key_names

    saved = [name for name in store.models() if _is_clean_name(name)]
    if not saved:
        return []
    candidates = _expand_profile_models(saved, signed_in_profiles(store))
    if active and _is_clean_name(active) and active not in candidates:
        candidates.append(active)
    all_chains = {**store.chains(), **configured_chains}
    keys = saved_key_names()
    checked_accounts: dict[str, bool] = {}
    return [
        name
        for name in candidates
        if model_has_credentials(
            store,
            name,
            pool_accounts=pool_accounts,
            listed_accounts=listed_accounts,
            chains=all_chains,
            keys=keys,
            checked_accounts=checked_accounts,
        )
    ]


def _expand_profile_models(names: Sequence[str], profiles: Sequence[Account]) -> list[str]:
    """Return `names` plus signed-in named profile variants for bare saved models."""
    expanded = list(names)
    seen = set(expanded)
    by_provider: dict[str, list[Account]] = {}
    for acct in profiles:
        by_provider.setdefault(acct.provider, []).append(acct)
    for name in names:
        try:
            ref = parse_model(name)
        except ValueError:
            continue
        if not ref.provider or ref.profile is not None:
            continue
        for acct in by_provider.get(ref.provider, ()):
            qualified = acct.model(ref.name)
            if _is_clean_name(qualified) and qualified not in seen:
                seen.add(qualified)
                expanded.append(qualified)
    return expanded


@dataclass
class _DelegateCooldownTracker(AbstractCapability[DepsT]):
    """Record `ModelQuotaExceededError` cooldowns from sub-agents and clear them on success."""

    cooldowns: ModelCooldowns

    async def after_model_request(
        self,
        ctx: RunContext[DepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        self.cooldowns.clear_after(response, ctx.model_id or response.model_name)
        return response

    async def on_model_request_error(
        self,
        ctx: RunContext[DepsT],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        self.cooldowns.record_error(ctx.model_id or ctx.model.model_id, error)
        raise error


@dataclass
class _CooldownNotice(AbstractCapability[DepsT]):
    """Append a dynamic notice naming offered delegation models currently in quota cooldown."""

    get_cooldowns: Callable[[], ModelCooldowns | None]
    offered: tuple[tuple[str, str], ...]
    runs_on: Callable[[str], Awaitable[Sequence[str]]]
    _members: dict[str, Sequence[str]] = field(default_factory=dict[str, Sequence[str]], init=False, repr=False)
    """What each offered model runs on, read at most once per run."""

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
        return replace(self)

    async def _runs_on(self, target: str) -> Sequence[str]:
        if target not in self._members:
            self._members[target] = await self.runs_on(target)
        return self._members[target]

    def get_instructions(self) -> Callable[[RunContext[DepsT]], Awaitable[InstructionPart]]:
        async def _instructions(ctx: RunContext[DepsT]) -> InstructionPart:
            del ctx
            cooldowns = self.get_cooldowns()
            if cooldowns is None or not cooldowns.active():
                return InstructionPart(name='delegate_model_cooldowns', content='', on_change='append')
            unavailable = [
                f'- `{key}` ({label})'
                for key, target in self.offered
                if (label := cooldowns.notice_label(*await self._runs_on(target))) is not None
            ]
            if not unavailable:
                return InstructionPart(name='delegate_model_cooldowns', content='', on_change='append')
            body = 'Currently quota-exhausted delegation models (do not delegate to these until reset):\n' + '\n'.join(
                unavailable
            )
            return InstructionPart(name='delegate_model_cooldowns', content=body, on_change='append')

        return _instructions
