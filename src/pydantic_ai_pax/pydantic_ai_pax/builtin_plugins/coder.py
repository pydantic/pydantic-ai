"""Coding tools, Agent Skills, and opt-in named disk-agent folders for the terminal shell."""

from __future__ import annotations

import json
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

from pydantic_ai import Agent, AgentStreamEvent
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    WrapperCapability,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    OperatorText,
    UserPromptPart,
    UserSource,
    WorkspaceSource,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import AuthorityWorkspace, LocalWorkspaceBackend, Workspace
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_harness.report_stale_files import ReportStaleFiles
from pydantic_ai_harness.require_verification import RequireVerification
from pydantic_ai_harness.skills import SkillCatalog, SkillDefinition, Skills
from pydantic_ai_harness.sub_agents import ModelOption, SubAgent, SubAgents, TaskControl
from pydantic_ai_harness.warn_on_cache_busts import CacheBustDetectedEvent, WarnOnCacheBusts
from pydantic_ai_pax.builtin_plugins.coder_cache_notices import cache_footer_label, cache_notice_row
from pydantic_ai_pax.builtin_plugins.coder_folders import edit_agent_folders, is_folder_name
from pydantic_ai_pax.builtin_plugins.coder_recall import recall_capabilities
from pydantic_ai_pax.builtin_plugins.coder_skills import edit_skills
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config.project_settings import repository_directories
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.profiles import parse_model
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    DepsT,
    Plugin,
    PluginHost,
    SessionStart,
    TaskProgress,
    TurnEnd,
    TurnStart,
)
from pydantic_ai_pax.plugins.menus import FieldRow, ModelFieldSource, SettingsMenu
from pydantic_ai_pax.runtime.session import (
    ModelDefaults,
    SessionModels,
    folder_lowered_paths,
    resolve_model_name,
    run_folder_authority,
    supports_local_workspace,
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
    delegate_models: dict[str, DelegateModel] = Field(
        default_factory=dict,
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
    session_recall: bool = Field(
        default=True,
        description=(
            'Let the model search this conversation and earlier saved sessions in this repository. By default only '
            'sessions held with the current model are searched; once saved, even as true, every unarchived session '
            'in this repository is.'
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

    @field_validator('delegate_models')
    @classmethod
    def valid_delegate_keys(cls, values: dict[str, DelegateModel]) -> dict[str, DelegateModel]:
        for key in values:
            if not _is_clean_name(key):
                raise ValueError('Delegate model keys must be nonempty, without surrounding whitespace or controls.')
        return values

    @model_serializer(mode='wrap')
    def _only_chosen(self, handler: SerializerFunctionWrapHandler) -> dict[str, JsonValue]:
        """Save only the settings someone chose, so menu edits never pin the other defaults."""
        dumped: dict[str, JsonValue] = handler(self)
        return {key: value for key, value in dumped.items() if key in self.model_fields_set}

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
            FieldRow(
                key='unrestricted_filesystem',
                label='Unrestricted filesystem',
                description=CoderSettings.model_fields['unrestricted_filesystem'].description or '',
                default='false',
                choices=('true', 'false'),
                allow_custom=False,
            ),
            FieldRow(
                key='sub_agents',
                label='Sub-agents',
                description='Enable delegation.',
                default='true',
                choices=('true', 'false'),
                allow_custom=False,
            ),
            FieldRow(
                key='agent_folders',
                label='Agent folders',
                description='Manage sub-agent definition folders.\nChoosing it opens the folder list.\nAn empty list turns disk agents off.',
                default='[]',
                choice_labels={
                    '[]': 'None (off)',
                    **({json.dumps(folders): f'{len(folders)} selected'} if folders else {}),
                },
            ),
            FieldRow(
                key='skill_folders',
                label='Skill folders',
                description=CoderSettings.model_fields['skill_folders'].description or '',
                default=json.dumps(DEFAULT_SKILL_FOLDERS),
            ),
            FieldRow(
                key='disabled_skills',
                label='Skills',
                description='Turn each skill on or off.\nChoosing it opens the skill list.',
                default='[]',
                choice_labels={
                    '[]': 'All on',
                    **({json.dumps(disabled): f'{len(disabled)} off'} if disabled else {}),
                },
            ),
            FieldRow(
                key='delegate_models',
                label='Delegate models',
                description=CoderSettings.model_fields['delegate_models'].description or '',
                default='{}',
            ),
            FieldRow(
                key='review_agent',
                label='Review specialist',
                description=CoderSettings.model_fields['review_agent'].description or '',
                default='false',
                choices=('true', 'false'),
                allow_custom=False,
            ),
            FieldRow(
                key='require_verification',
                label='Require verification',
                description=CoderSettings.model_fields['require_verification'].description or '',
                default='false',
                choices=('true', 'false'),
                allow_custom=False,
            ),
            FieldRow(
                key='session_recall',
                label='Session recall',
                description=CoderSettings.model_fields['session_recall'].description or '',
                default='true',
                choices=('true', 'false'),
                allow_custom=False,
            ),
            FieldRow(
                key='cache_notices',
                label='Cache notices',
                description=CoderSettings.model_fields['cache_notices'].description or '',
                default='true',
                choices=('true', 'false'),
                allow_custom=False,
            ),
            FieldRow(
                key='report_stale_files',
                label='Stale file notices',
                description=CoderSettings.model_fields['report_stale_files'].description or '',
                default='false',
                choices=('true', 'false'),
                allow_custom=False,
            ),
        )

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

    project: LocalWorkspaceBackend = field(kw_only=True)
    """The session's directory (`PluginHost.workspace`), where the commands' skills are read."""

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
        if not alone or not isinstance(ctx.workspace.backend, LocalWorkspaceBackend):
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


@dataclass(kw_only=True)
class SkillCommandPart(InstructionCapabilityPart, namespace='pax', name='skill_command'):
    """The skill a `/skill-name` command ran, as the user's: as the repository's data where its `SKILL.md` has no authority."""


@dataclass
class _SkillCommands(AbstractCapability[DepsT]):
    """Sends the skill a `/skill-name` command ran with the command line, which the command submits as the prompt.

    A skill that is yours takes the line's place in the prompt; one with less authority follows it as data.

    `CoderPlugin` arms it for the next turn a person starts, whatever `on_turn_start` makes of its text, and disarms
    it when that turn ends. The skill is read when that turn's run starts. One outside the repository, such as your personal skills, is
    yours unless `workspace.untrusted_paths` lowers it. A run in the project directory gives one in the repository the
    authority its `SKILL.md` has there, as `Skills` does for the model's own loads. A run in another workspace, such as
    a sandbox, judges it in the project directory with the session folder's trust and lowered paths.
    """

    project: Path
    """The directory the commands' skills are read from, resolved."""

    repository: Path
    """The git root above `project`, or `project` outside a repository."""

    load: Callable[[], Awaitable[SkillCatalog]]
    """Read the commands' skills from `project`."""

    pending: tuple[str, str] | None = None
    """The skill whose command submitted a prompt and the command's arguments, until the next turn a person starts."""

    armed: tuple[str, str] | None = None
    """`pending` once its turn starts, until that turn's run starts or the turn ends."""

    sending: tuple[str, str] | None = None
    """`armed`, in the copy `for_run` gives the turn's run, until its first request sends it."""

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
        # The first run to start once the turn is armed is the turn's, and only its own copy sends the skill: a run
        # already going, such as a background delegate's, shares this instance and never takes it.
        if self.armed is None:
            return self
        run, self.armed = replace(self, armed=None, sending=self.armed), None
        return run

    async def before_model_request(
        self, ctx: RunContext[DepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self.sending is None or ctx.prompt is None:
            return request_context
        (name, recorded), self.sending = self.sending, None
        skill = next(
            (skill for skill in (await self.load()).skills if skill.name == name and skill.user_invocable), None
        )
        if skill is None:
            # Gone, or no longer a command, since the command checked it: the command line goes alone.
            return request_context
        line = _command_line(ctx.messages, name, recorded)
        # The line as the shell left it has `+high` and image markers out; another plugin may have rewritten it.
        arguments = recorded if line is None else line[2]
        text = skill.render(arguments)
        source = await self._source(ctx, skill.path)
        if source is None and line is not None:
            # The user ran a skill that is theirs: it takes the command line's place, as their prompt, before any
            # text a plugin added after it.
            prompt, index, _, after = line
            item = text + after
            prompt.content = (
                item
                if isinstance(prompt.content, str)
                else [*prompt.content[:index], item, *prompt.content[index + 1 :]]
            )
            return request_context
        ctx.enqueue(SkillCommandPart(content=OperatorText(text), source=source or UserSource()))
        return request_context

    async def _source(self, ctx: RunContext[DepsT], path: str) -> WorkspaceSource | None:
        """The source of the `SKILL.md` at `path` when it has less than `'operator'` authority; `None` when it's yours."""
        if await self._yours(path):
            return None
        here = isinstance(ctx.workspace.backend, LocalWorkspaceBackend) and (
            await anyio.Path(await ctx.workspace.working_dir()).resolve() == anyio.Path(self.project)
        )
        # Elsewhere the skill path is not the run's: the project directory names it, with the folder's trust.
        workspace = (
            ctx.workspace
            if here
            else AuthorityWorkspace(
                Workspace(LocalWorkspaceBackend(self.project)),
                authority=run_folder_authority(),
                path_authority=folder_lowered_paths(),
            )
        )
        # As `Skills`: a library is the operator's, so the skill's directory gets the level of what covers it.
        directory = workspace.paths.dirname(await workspace.resolve(path))
        view = AuthorityWorkspace(workspace, authority='operator', path_authority={directory: 'operator'})
        source = await WorkspaceSource.from_workspace(view, path)
        return None if source.authority == 'operator' else source

    async def _yours(self, path: str) -> bool:
        """Whether the `SKILL.md` at `path` is outside the repository and no `workspace.untrusted_paths` entry covers it.

        Judged where the skill was found, not where a link there points, as `Skills` gives a link target no more than
        the link's location: a repository's skill linking outside it stays the repository's.
        """
        found = Path(path)
        if found.is_relative_to(self.repository):
            return False
        # An entry covers it as written or through links, on both sides: a link never lifts what it leads to.
        resolved = Path(await anyio.Path(path).resolve())
        for entry in folder_lowered_paths():
            if found.is_relative_to(entry) or resolved.is_relative_to(await anyio.Path(entry).resolve()):
                return False
        return True


def _command_line(
    messages: Sequence[ModelMessage], name: str, recorded: str
) -> tuple[UserPromptPart, int, str, str] | None:
    """The run's prompt part holding the `/name` line, its place there, the arguments, and text a plugin added after them.

    The arguments are the command's own, `recorded`, when the line still holds them, multi-line ones included; else
    what follows `/name` on its line, as the shell left it with `+high` and image markers out. `None` when another
    plugin rewrote the line. With Monty notes or images the prompt is a list that holds it.
    """
    request = messages[-1]
    parts = request.parts if isinstance(request, ModelRequest) else ()
    lines = [
        (part, index, item.strip())
        for part in parts
        if isinstance(part, UserPromptPart)
        for index, item in enumerate([part.content] if isinstance(part.content, str) else part.content)
        if isinstance(item, str)
    ]
    for part, index, item in lines:
        if item.split(maxsplit=1)[:1] != [f'/{name}']:
            continue
        remainder = item.removeprefix(f'/{name}').strip()
        if recorded and remainder.startswith(recorded):
            return part, index, recorded, remainder.removeprefix(recorded)
        first, newline, rest = remainder.partition('\n')
        return part, index, first.strip(), newline + rest
    return None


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
        self._skill_workspace: LocalWorkspaceBackend | None = None
        self._skill_definitions: tuple[SkillDefinition, ...] = ()
        self._skill_notices: tuple[str, ...] = ()
        self._skill_commands: _SkillCommands[DepsT] | None = None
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
        # Without a local workspace (Windows), the folders cannot be read here or by the run.
        if not self.settings.skill_folders or not supports_local_workspace():
            return
        directory = self.host.workspace
        self._skills_repository = await self._repository(directory)
        libraries = await self._skill_libraries(self._skills_repository)
        self._skill_workspace = LocalWorkspaceBackend(directory)
        self._skill_commands = _SkillCommands[DepsT](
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

    async def _offered_models(self) -> tuple[str, ...]:
        """What `/model` lists, for delegation to offer, when it holds a model besides the active one.

        Empty when `delegate_models` is configured, so that menu stays the only one, or when sub-agents are off.
        Read when the plugin loads, so the menu in the tool schema changes only when the saved models do and
        `/reload` or a new session reads them.
        """
        database = self.host.settings_database
        if self.settings.delegate_models or not self.settings.sub_agents or database is None:
            return ()
        names = await anyio.to_thread.run_sync(SettingsStore(database).models)
        names = [name for name in names if _is_clean_name(name)]
        try:
            configured = self.host.setting('model')
        except KeyError:
            configured = None
        active = configured if isinstance(configured, str) else await self.host.default_model_name()
        return tuple(names) if any(name != active for name in names) else ()

    def _sub_agents(self) -> bool | SubAgents[DepsT]:
        settings = self.settings
        if not settings.sub_agents:
            return False
        has_options = bool(settings.delegate_models or self._saved_models or settings.review_agent)
        if not has_options and self._cache_monitor is None:
            return True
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
                    FileSystem[object](read_only=True),
                    RepoContext[object](walk_up='repo_root'),
                    NON_STRICT_SCHEMAS,
                ],
            )
            agents.append(SubAgent(reviewer, read_only=True, resumable=False, can_ask_questions=False))
        models: dict[str, ModelOption] = {}
        if settings.delegate_models:
            # Keep `model_settings` unloaded at startup until delegate overrides are configured.
            from pydantic_ai_pax.models.model_settings import ModelSettingsForm

            models = {
                key: ModelOption(
                    option.model,
                    description=option.description,
                    settings=ModelSettingsForm.model_validate(option.settings).to_model_settings(),
                )
                for key, option in settings.delegate_models.items()
            }
        elif self._saved_models:
            models = {name: ModelOption(name) for name in self._saved_models}
        shared: list[AgentCapability[DepsT]] = (
            [SessionModels[DepsT](self._resolve_delegate_model), ModelDefaults[DepsT](self.host.model_settings)]
            if has_options
            else []
        )
        if self._cache_monitor is not None:
            shared.append(self._cache_monitor)
        return SubAgents[DepsT](
            agents=agents,
            models=models,
            include_self=True,
            agent_folders=settings.folders(home=Path.home()) or None,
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
            workspace=settings.workspace,
            repo_context=settings.repo_context,
            sub_agents=sub_agents,
            agent_folders=None if isinstance(sub_agents, SubAgents) else settings.folders(home=Path.home()) or None,
            task_control=TaskControl() if sub_agents is True and settings.task_control else None,
            detect_loops=False,
        )
        capabilities: list[AgentCapability[DepsT]] = [coder]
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
        if settings.session_recall:
            capabilities.extend(
                recall_capabilities(self.host, cross_model='session_recall' in settings.model_fields_set)
            )
        return capabilities

    async def _resolve_delegate_model(self, ctx: ModelResolutionContext[DepsT], name: str) -> Model | None:
        return await resolve_model_name(self.host.resolve_model, name)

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

    async def on_turn_start(self, event: TurnStart) -> None:
        if not event.automated:
            self._cache_notice = ''
            if self._skill_commands is not None:
                # A command's prompt runs before input queued in the editor, so this turn is its own.
                self._skill_commands.armed, self._skill_commands.pending = self._skill_commands.pending, None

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
            },
        )
