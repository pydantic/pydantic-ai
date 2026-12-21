from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from pydantic_ai._deferred_capabilities import (
    DEFERRED_CAPABILITY_CATALOG_ID,
    LOAD_APPROVAL_CATALOG_SUFFIX,
    code_unloaded_capability_ids,
    is_deferred,
    requires_load_approval,
)
from pydantic_ai._instructions import AgentInstructions, SourcedInstruction, append_on_change_by_default
from pydantic_ai._run_context import RunContext
from pydantic_ai._system_prompt import SystemPromptRunner
from pydantic_ai.messages import (
    _LOWERED_CATALOG_BLOCK_PREFIX,  # pyright: ignore[reportPrivateUsage]
    _LOWERED_CATALOG_HASHED_BLOCK_PREFIX,  # pyright: ignore[reportPrivateUsage]
    Authority,
)
from pydantic_ai.models import DeferredCapabilityEntry
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets._deferred_capability_loader import DeferredCapabilityLoaderToolset

from .abstract import (
    AbstractCapability,
    CapabilityOrdering,
)
from .instrumentation import Instrumentation

DEFERRED_CAPABILITY_CATALOG_PREFIX = (
    'The following capabilities are deferred and can be loaded using the `load_capability` tool. '
    "A capability's tools stay hidden until it is loaded:"
)
DEFERRED_CAPABILITY_CATALOG_PREFIX_WITH_SEARCH = (
    'The following capabilities are deferred and can be loaded using the `load_capability` tool. '
    "A capability's tools stay hidden until it is loaded — load the capability first rather than searching for its tools:"
)


def _catalog_line(ctx: RunContext[AgentDepsT], entry: DeferredCapabilityEntry) -> str:
    line = f'- {entry.id}: {entry.description}' if entry.description else f'- {entry.id}'
    capability = ctx.capabilities.get(entry.id)
    if capability is not None and requires_load_approval(capability):
        line += LOAD_APPROVAL_CATALOG_SUFFIX
    return line


LOWERED_CATALOG_ENTRIES_LINE = (
    '- More deferred capabilities are listed in separate blocks of data, one per capability, each starting with its id. '
    'Load them by that id with `load_capability` the same way.'
)
"""The catalog's line, in the operator's voice, that points the model at the lowered entries stated as data."""


async def _render_deferred_capability_catalog(
    ctx: RunContext[AgentDepsT], catalog: list[DeferredCapabilityEntry], *, has_lowered_entries: bool = False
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
    #
    # A capability whose load needs the user's approval says so on its line, so the model can tell the user
    # before asking. The suffix is static, so it keeps the prefix stable too.
    #
    # Only entries from `'operator'` authority are in the operator's voice: the id and description of a lower
    # authority's capability are text it wrote, and are stated as framed data instead (`catalog` leaves them out).
    lines = [_catalog_line(ctx, entry) for entry in catalog]
    if has_lowered_entries:
        lines.append(LOWERED_CATALOG_ENTRIES_LINE)
    entries = '\n'.join(lines)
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
    prefix = (
        DEFERRED_CAPABILITY_CATALOG_PREFIX_WITH_SEARCH if has_search_surface else DEFERRED_CAPABILITY_CATALOG_PREFIX
    )
    return f'{prefix}\n{entries}'


_BLOCK_ID_SAFE = re.compile(r'[A-Za-z0-9_.-]{1,64}')
_BLOCK_ID_UNSAFE = re.compile(r'[^A-Za-z0-9_.-]')


def lowered_catalog_block_id(capability_id: str) -> str:
    """The id of the block that states a lowered deferred capability's catalog entry.

    A capability id of no more than 64 letters, digits, `_`, `.` or `-` is used as is. Any other id (the
    capability-id rule only forbids `:`) has its other characters replaced with `_` and is cut to 48 characters, with
    a hash of the whole id appended, so two ids that differ only in what was replaced or cut still get distinct blocks.
    The two kinds take different prefixes, so an id used as is never collides with another id's hashed form.
    """
    if _BLOCK_ID_SAFE.fullmatch(capability_id):
        return f'{_LOWERED_CATALOG_BLOCK_PREFIX}{capability_id}'
    digest = hashlib.sha256(capability_id.encode()).hexdigest()[:12]
    return f'{_LOWERED_CATALOG_HASHED_BLOCK_PREFIX}{_BLOCK_ID_UNSAFE.sub("_", capability_id)[:48]}-{digest}'


@dataclass
class DeferredCapabilityLoader(AbstractCapability[AgentDepsT]):
    """Internal capability that installs deferred capability catalog and loading support."""

    _telemetry_internal = True

    _step: tuple[str | None, int] | None = field(default=None, init=False, repr=False)
    _catalog: list[DeferredCapabilityEntry] = field(
        default_factory=list[DeferredCapabilityEntry], init=False, repr=False
    )
    lowered_entries: dict[str, tuple[str | None, Authority]] = field(
        default_factory=dict[str, tuple[str | None, Authority]], init=False, repr=False
    )
    """The deferred capabilities below `'operator'` authority, by id, with their description and authority.

    Neither the id nor the description is part of the catalog the application's instructions carry, nor does the
    description reach the entries the provider's own tool search gets: text a lower authority wrote is stated as
    data instead (see `_add_lowered_catalog_entries`).
    """

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return self._render_catalog

    async def _render_catalog(self, ctx: RunContext[AgentDepsT]) -> str | None:
        # Empty while a per-step `DynamicCapability` has returned no on-demand capability yet, or no longer returns any.
        if not (catalog := await self.catalog(ctx)):
            return None
        # Entries below `'operator'` authority are stated as data instead. With all of them lowered, the catalog still
        # renders, without entries, so the operator's guidance on loading capabilities stays in the prefix. A realtime
        # session has no channel for that data yet (#14458), so there the catalog doesn't point the model at it.
        return await _render_deferred_capability_catalog(
            ctx,
            [entry for entry in catalog if entry.id not in self.lowered_entries],
            has_lowered_entries=bool(self.lowered_entries) and not ctx.realtime,
        )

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
        # A capability the application unloaded as not reloadable isn't offered again until the application loads it.
        unloaded = {
            capability_id
            for capability_id, reloadable in code_unloaded_capability_ids(ctx.messages).items()
            if not reloadable
        }
        catalog: list[DeferredCapabilityEntry] = []
        lowered: dict[str, tuple[str | None, Authority]] = {}
        for capability_id, capability in ctx.capabilities.items():
            if not is_deferred(capability) or capability_id in unloaded:
                continue
            description = capability.get_description()
            if description is not None and not isinstance(description, str):
                # The description function is the capability's code, held to its authority if it enqueues.
                description = await SystemPromptRunner[AgentDepsT](description).run(
                    ctx._attributed_to(capability)  # pyright: ignore[reportPrivateUsage]
                )
            authority = capability._effective_authority
            if authority != 'operator':
                # What a lower authority wrote, its id included, is never in the operator's prefix.
                lowered[capability_id] = (description or None, authority)
                description = None
            catalog.append(
                DeferredCapabilityEntry(id=capability_id, description=description, active=capability_id in active)
            )
        self._step, self._catalog, self.lowered_entries = step, catalog, lowered
        return catalog

    def _collect_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        # The catalog gets a key of its own, though this capability has no `id`, so a catalog that changes
        # between runs (a skill added to the workspace) is appended as a change instead of rewriting the
        # cached prompt.
        return append_on_change_by_default(super()._collect_instructions(), key=DEFERRED_CAPABILITY_CATALOG_ID)

    def get_ordering(self) -> CapabilityOrdering | None:
        return CapabilityOrdering(position='outermost', wrapped_by=[Instrumentation])

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        return DeferredCapabilityLoaderToolset(wrapped=toolset)
