"""How `coder`'s `/skill-name` commands send their skill: as your prompt, or as data where its `SKILL.md` has no authority."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import anyio

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    OperatorText,
    UserPromptPart,
    UserSource,
    WorkspaceSource,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import AuthorityWorkspace, Workspace, host_realpath
from pydantic_ai_harness.skills import SkillCatalog
from pydantic_ai_pax.plugins import DepsT
from pydantic_ai_pax.runtime.session import (
    LocalBackend,
    folder_lowered_paths,
    local_workspace_backend,
    run_folder_authority,
)


@dataclass(kw_only=True)
class SkillCommandPart(InstructionCapabilityPart, namespace='pax', name='skill_command'):
    """The skill a `/skill-name` command ran, as the user's: as the repository's data where its `SKILL.md` has no authority."""


@dataclass
class SkillCommands(AbstractCapability[DepsT]):
    """Sends the skill a `/skill-name` command ran with the command line, which the command submits as the prompt.

    A skill that is yours takes the line's place in the prompt; one with less authority follows it as data.

    `CoderPlugin` arms it for the next turn a person starts, whatever `on_turn_start` makes of its text, and disarms
    it when that turn ends. The skill is read when that turn's run starts. One outside the repository, such as your
    personal skills, is yours unless `workspace.untrusted_paths` lowers it; one linking into the repository has its
    target's authority there. A run in the project directory gives one in the repository the authority its
    `SKILL.md` has there, as `Skills` does for the model's own loads. A run in another workspace, such as a sandbox,
    judges it in the project directory with the session folder's trust and lowered paths.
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
        judged = await self._judged(path)
        if judged is None:
            return None
        path = judged
        here = isinstance(ctx.workspace.backend, LocalBackend) and (
            await anyio.Path(await ctx.workspace.working_dir()).resolve() == anyio.Path(self.project)
        )
        # Elsewhere the skill path is not the run's: the project directory names it, with the folder's trust.
        workspace = (
            ctx.workspace
            if here
            else AuthorityWorkspace(
                Workspace(local_workspace_backend(self.project)),
                authority=run_folder_authority(),
                path_authority=folder_lowered_paths(),
            )
        )
        # As `Skills`: a library is the operator's, so the skill's directory gets the level of what covers it.
        directory = workspace.paths.dirname(await workspace.resolve(path))
        view = AuthorityWorkspace(workspace, authority='operator', path_authority={directory: 'operator'})
        source = await WorkspaceSource.from_workspace(view, path)
        return None if source.authority == 'operator' else source

    async def _judged(self, path: str) -> str | None:
        """The path the `SKILL.md` at `path` gets its authority from; `None` when it's yours.

        A skill in the repository is judged where it was found, as `Skills` gives a link target no more than the
        link's location: one linking outside stays the repository's. One outside it is yours unless a
        `workspace.untrusted_paths` entry covers it, or it links into the repository, where its target is judged: a
        link never lifts what it leads to.
        """
        found = Path(path)
        if found.is_relative_to(self.repository):
            return path
        # An entry covers it as written or through links, on both sides.
        resolved = Path(await anyio.to_thread.run_sync(host_realpath, path))
        for entry in folder_lowered_paths():
            if found.is_relative_to(entry) or resolved.is_relative_to(
                await anyio.to_thread.run_sync(host_realpath, entry)
            ):
                return path
        return str(resolved) if resolved.is_relative_to(self.repository) else None


def _command_line(
    messages: Sequence[ModelMessage], name: str, recorded: str
) -> tuple[UserPromptPart, int, str, str] | None:
    """The run's prompt part holding the `/name` line, its place there, the arguments, and text a plugin added after them.

    The arguments are the command's own, `recorded`, when the line still holds them, multi-line ones included; else
    what follows `/name` on its line, as the shell left it with `+high` and image markers out. `None` when another
    plugin rewrote the line, a prefix line before it included: the skill then follows the prompt, with `recorded`.
    With images the prompt is a list that holds it.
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
