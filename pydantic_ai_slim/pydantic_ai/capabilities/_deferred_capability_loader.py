from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

from pydantic_ai._deferred_capabilities import (
    DEFERRED_CAPABILITY_CATALOG_ID,
    CapabilityNoun,
    render_loader_text,
    resolve_capability_noun,
)
from pydantic_ai._instructions import AgentInstructions, SourcedInstruction, append_on_change_by_default
from pydantic_ai._run_context import RunContext
from pydantic_ai._system_prompt import SystemPromptRunner
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import DeferredCapabilityEntry
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets._deferred_capability_loader import (
    LOAD_CAPABILITY_TOOL_DESCRIPTION,
    LOAD_CAPABILITY_TOOL_NAME,
    DeferredCapabilityLoaderToolset,
)

from .abstract import (
    AbstractCapability,
    CapabilityOrdering,
)
from .instrumentation import Instrumentation

_TOOL_NAME_PATTERN = re.compile(r'[a-zA-Z0-9_-]+')
_DISALLOWED_TOOL_NAME_CHARS = re.compile(r'[^a-zA-Z0-9_-]+')

DEFERRED_CAPABILITY_CATALOG_PREFIX = (
    'The following {plural} are deferred and can be loaded using the `{tool_name}` tool. '
    "{A_singular}'s tools stay hidden until it is loaded:"
)
DEFERRED_CAPABILITY_CATALOG_PREFIX_WITH_SEARCH = (
    'The following {plural} are deferred and can be loaded using the `{tool_name}` tool. '
    "{A_singular}'s tools stay hidden until it is loaded — load the {singular} first rather than searching for its tools:"
)


async def _render_deferred_capability_catalog(
    ctx: RunContext[AgentDepsT], catalog: list[DeferredCapabilityEntry], tool_name: str, noun: CapabilityNoun
) -> str:
    # Deliberately lists EVERY deferred capability on every turn, including ones the model
    # has already loaded — do not filter by load state here.
    #
    # This catalog is a dynamic instruction, so it renders into the request *prefix* (ahead
    # of the message history). With static descriptions it renders byte-identical on every
    # request, which keeps the provider's prompt-cache prefix warm across loads — the entire
    # reason the native tool-search path exists. Dropping (or annotating) already-loaded
    # capabilities would mutate that prefix the moment any capability loads, and because
    # instructions sit at the very front, it would invalidate essentially the whole cached
    # prefix on every single load.
    #
    # The cost of keeping the list stable is that a loaded capability still appears as
    # "loadable". That is intentional and cheap: the model rarely re-loads something whose
    # instructions and tools it can already see, and if it does, the loader tool answers the
    # redundant call with an "already active" no-op return. One occasional wasted call is
    # far cheaper than busting the prefix cache on every load.
    entries = '\n'.join(
        f'- {entry.id}: {entry.description}' if entry.description else f'- {entry.id}' for entry in catalog
    )
    # Steer the model away from tool search only when a search surface actually exists in the
    # run — mentioning searching in a run that has none invites hallucinated search calls. Two
    # signals cover the two ways a surface arises: the `search_tools` definition is registered
    # when `ToolSearch` runs with its local fallback enabled and a non-empty corpus, and a
    # searchable (non-capability) deferred tool marks the corpus itself for the named-native
    # strategies (`'bm25'`/`'regex'`), which register no local fallback but either get a native
    # surface or fail the run before this catalog matters. Both signals are authored, never
    # mutated mid-run, so the chosen variant is as byte-stable across the run as the rest of
    # this catalog.
    has_search_surface = any(
        tool_def.tool_kind == 'tool-search' or (tool_def.defer_loading and tool_def.capability_id is None)
        for tool_def in ctx.tools.values()
    )
    prefix = render_loader_text(
        DEFERRED_CAPABILITY_CATALOG_PREFIX_WITH_SEARCH if has_search_surface else DEFERRED_CAPABILITY_CATALOG_PREFIX,
        noun,
        tool_name=tool_name,
    )
    return f'{prefix}\n{entries}'


@dataclass
class CapabilityLoader(AbstractCapability[AgentDepsT]):
    """Configures the tool the model loads [on-demand capabilities](../capabilities/on-demand.md) with.

    The agent adds one with the defaults whenever a capability has `defer_loading=True`, so you only pass this
    in `capabilities=[...]` to rename the tool or call capabilities something else, for example when your
    application already uses "capability" for something else. `noun` is what the model-facing text calls a
    capability: the tool's name and description, the id parameter, the catalog of loadable capabilities the
    framework adds to the instructions, and the messages the tool returns. A loader with nothing deferred adds
    neither the tool nor the catalog.

    The tool name and noun are part of the cached prompt prefix, so keep them the same across an agent's runs.
    Histories recorded under another name or noun keep working, as loads are recognised by the kind of tool,
    not by its name or wording.
    """

    tool_name: str | None = None
    """The name of the tool the model calls to load a capability, `load_<noun>` unless set. Must not collide with another tool's name."""

    noun: str | CapabilityNoun = 'capability'
    """What the model-facing text calls a capability.

    A string is the singular, and the plural adds an `s`: `'playbook'` gives `'playbooks'`. Pass a
    [`CapabilityNoun`][pydantic_ai.capabilities.CapabilityNoun] for a plural that doesn't. The default
    `'capability'` is already known to pluralize as `'capabilities'`.
    """

    DEFAULT_TOOL_DESCRIPTION: ClassVar[str] = LOAD_CAPABILITY_TOOL_DESCRIPTION
    """The description of the tool the model calls to load a capability, with `{singular}` standing in for the noun.

    The other wording follows the same pattern for `noun`; this is the text to see what a noun replaces:
    `CapabilityLoader.DEFAULT_TOOL_DESCRIPTION.format(singular='playbook')`.
    """

    _step: tuple[str | None, int] | None = field(default=None, init=False, repr=False)
    _catalog: list[DeferredCapabilityEntry] = field(
        default_factory=list[DeferredCapabilityEntry], init=False, repr=False
    )

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> CapabilityLoader[AgentDepsT]:
        # The catalog is cached per step, and its descriptions can depend on the run's `deps`: a loader shared by
        # runs, even ones given the same `run_id`, mustn't hand one run's catalog to another.
        return replace(self)

    def __post_init__(self) -> None:
        if not resolve_capability_noun(self.noun)['singular'].strip():
            raise UserError('`CapabilityLoader(noun=...)` needs a non-empty noun.')
        if self.tool_name is not None and not _TOOL_NAME_PATTERN.fullmatch(self.tool_name):
            raise UserError(
                f'`CapabilityLoader(tool_name={self.tool_name!r})` is not a valid tool name: '
                'model providers accept only letters, digits, underscores and hyphens.'
            )

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return self._render_catalog

    async def _render_catalog(self, ctx: RunContext[AgentDepsT]) -> str | None:
        catalog = await self.catalog(ctx)
        if not catalog:
            # An explicit loader with nothing deferred has no tool, so no catalog pointing at one either.
            return None
        return await _render_deferred_capability_catalog(ctx, catalog, loader_tool_name(self), loader_noun(self))

    async def catalog(self, ctx: RunContext[AgentDepsT]) -> list[DeferredCapabilityEntry]:
        """Every deferred capability, with its description and whether it's active, for the current run step.

        The one source for the catalog: the instructions are rendered from it, and the step's
        [`ModelRequestParameters.deferred_capabilities`][pydantic_ai.models.ModelRequestParameters.deferred_capabilities]
        is it. Resolved once per step, the first time it's asked for. That's when the instructions are rendered,
        after the step's tools are prepared, so a callable `description` sees them in `ctx.tools`; the request
        parameters are built after that. A request resumed without rendering instructions resolves it then.
        """
        step = (ctx.run_id, ctx.run_step)
        if step == self._step:
            return self._catalog
        active = ctx.active_capability_ids
        catalog: list[DeferredCapabilityEntry] = []
        for capability_id, capability in ctx.capabilities.items():
            if capability.defer_loading is not True:
                continue
            description = capability.get_description()
            if description is not None and not isinstance(description, str):
                # The description function is the capability's code, held to its authority if it enqueues.
                description = await SystemPromptRunner[AgentDepsT](description).run(
                    ctx._attributed_to(capability)  # pyright: ignore[reportPrivateUsage]
                )
            catalog.append(
                DeferredCapabilityEntry(id=capability_id, description=description, active=capability_id in active)
            )
        self._step, self._catalog = step, catalog
        return catalog

    def _collect_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        # The catalog gets a key of its own, though this capability has no `id`, so a catalog that changes
        # between runs (a skill added to the workspace) is appended as a change instead of rewriting the
        # cached prompt.
        return append_on_change_by_default(super()._collect_instructions(), key=DEFERRED_CAPABILITY_CATALOG_ID)

    def get_ordering(self) -> CapabilityOrdering | None:
        return CapabilityOrdering(position='outermost', wrapped_by=[Instrumentation])

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        return DeferredCapabilityLoaderToolset(
            wrapped=toolset,
            tool_name=loader_tool_name(self),
            noun=loader_noun(self),
            name_from_noun=self.tool_name is None and loader_tool_name(self) != LOAD_CAPABILITY_TOOL_NAME,
        )


def loader_noun(loader: CapabilityLoader[Any]) -> CapabilityNoun:
    """The singular and plural `loader.noun` stands for."""
    return resolve_capability_noun(loader.noun)


def loader_tool_name(loader: CapabilityLoader[Any]) -> str:
    """The name of `loader`'s tool: its `tool_name`, or `load_` and the singular noun, with runs of other characters as `_`."""
    if loader.tool_name is not None:
        return loader.tool_name
    return f'load_{_DISALLOWED_TOOL_NAME_CHARS.sub("_", loader_noun(loader)["singular"].strip())}'
