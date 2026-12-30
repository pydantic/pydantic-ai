"""Docs toolset: a single `read_pyai_docs` tool that locates one pyai doc on demand."""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path

import httpx2
from pydantic import TypeAdapter

import pydantic_ai
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.workspaces import WorkspaceError, WorkspaceUnavailableError
from pydantic_ai_harness._workspace import resolve_contained, resolves_symlinks, workspace_path

_REMOTE_BASE = 'https://raw.githubusercontent.com/pydantic/pydantic-ai/{ref}/docs'
"""Raw-markdown base for the remote fallback at a git ref; each topic maps to
`{base}/{page}` -- byte-identical to a local checkout."""

_RELEASE_VERSION_RE = re.compile(r'\A\d+\.\d+\.\d+((a|b|rc)\d+)?')
"""A released `pydantic_ai` version, which has a `v{version}` tag. Dev and local builds have none.

Anchored, so a search would not retry it from every digit of a run."""

_FETCH_TIMEOUT = 30.0
"""Per-request timeout (seconds) for the remote markdown fetch."""

_MODEL_ALIAS_RE = re.compile(r'\{\{ ([a-z0-9-]+:[a-z]+)(\.name)? \}\}')
"""A model alias in a docs page, as the docs site expands it.

`{{ openai:medium }}` stands for the full model string, like `openai:<model>`, and
`{{ openai:medium.name }}` for the bare model name, like `<model>`."""

_MODEL_ALIASES_FILE = 'model_aliases/aliases.json'
"""The file, relative to the docs directory, that maps each model alias to the model it stands for."""

CONFINED_READS_PATCH = 'pydantic_ai_harness.pydantic_ai_docs.confined_reads'
"""The replay patch for refusing a page that links out of the local docs directory.

That looks up real paths before each read, in durable units a run recorded before doesn't have: such a run replays reading
the page as it did.
"""

_MODEL_ALIASES_ADAPTER = TypeAdapter(dict[str, str])


def _installed_docs_ref() -> str:
    """The git tag of the installed `pydantic_ai` release, or `main` for a build that has no tag."""
    version = pydantic_ai.__version__
    return f'v{version}' if _RELEASE_VERSION_RE.fullmatch(version) else 'main'


# Preserve string formatting of existing public enum members.
class PydanticAIDocsTopic(str, Enum):  # noqa: UP042
    """A Pydantic AI documentation page that `read_pyai_docs` can return.

    The value is the topic name the model passes; `page` is the page's path
    relative to the pydantic-ai `docs/` directory, used for both a local
    checkout file and a raw-markdown URL.
    """

    capabilities = 'capabilities'
    hooks = 'hooks'
    tools = 'tools'
    tools_advanced = 'tools-advanced'
    toolsets = 'toolsets'
    agent = 'agent'

    @property
    def page(self) -> str:
        """This topic's page, relative to pydantic-ai's `docs/` directory, such as `capabilities/overview.md`."""
        return _PAGES[self]


_PAGES: dict[PydanticAIDocsTopic, str] = {
    PydanticAIDocsTopic.capabilities: 'capabilities/overview.md',
    PydanticAIDocsTopic.hooks: 'hooks.md',
    PydanticAIDocsTopic.tools: 'tools.md',
    PydanticAIDocsTopic.tools_advanced: 'tools-advanced.md',
    PydanticAIDocsTopic.toolsets: 'toolsets.md',
    PydanticAIDocsTopic.agent: 'agent.md',
}
"""Each topic's page relative to pydantic-ai's `docs/` directory."""


class PydanticAIDocsToolset(FunctionToolset[AgentDepsT]):
    """Exposes one `read_pyai_docs` tool that locates and returns a pyai doc.

    Resolution per call: a configured local checkout first (when the topic's
    page exists there), otherwise a raw-markdown fetch at `remote_ref`. The full doc
    is returned with its model aliases, like `{{ openai:medium }}`, replaced by the
    models they stand for, read from the docs' alias file through the same
    resolution. Results are memoized in the run-scoped `cache` dict when caching
    is enabled.
    """

    def __init__(
        self,
        *,
        local_docs_path: Path | None,
        cache: dict[PydanticAIDocsTopic, str] | None,
        remote_ref: str | None = None,
        id: str | None = None,
    ) -> None:
        """Build the toolset.

        Args:
            local_docs_path: Docs checkout inside the run workspace, or `None` to always fetch.
            cache: Dict to memoize pages in, or `None` to disable caching.
            remote_ref: Git ref of `pydantic/pydantic-ai` to fetch from. `None` uses the
                installed `pydantic_ai` release's tag, or `main` for a build without one.
            id: An optional unique ID for the toolset, which durable execution
                needs to identify it.
        """
        super().__init__(id=id)
        self._local_docs_path = local_docs_path
        self._remote_ref = remote_ref
        # `None` disables caching entirely.
        self._cache = cache
        self.add_function(self.read_pyai_docs, name='read_pyai_docs')

    async def read_pyai_docs(self, ctx: RunContext[AgentDepsT], topic: PydanticAIDocsTopic) -> str:  # noqa: D417
        """Return the Pydantic AI documentation for `topic` as markdown.

        Reads from a configured local docs checkout when available, otherwise
        fetches the page from the Pydantic AI docs on GitHub. Returns the full page; call
        it once per topic you need.

        Args:
            topic: Which documentation page to return. One of `capabilities`,
                `hooks`, `tools`, `tools-advanced`, `toolsets`, `agent`.
        """
        cache = self._run_cache(ctx)
        if cache is not None and topic in cache:
            return cache[topic]

        markdown = await self._read(ctx, _PAGES[topic])
        # Only pages that use aliases need the alias file, so checkouts from before it existed keep working.
        if _MODEL_ALIAS_RE.search(markdown):
            try:
                aliases = _MODEL_ALIASES_ADAPTER.validate_json(await self._read(ctx, _MODEL_ALIASES_FILE))
            except RuntimeError:
                # The page is still worth returning with its aliases as written.
                aliases = {}

            def resolve(match: re.Match[str]) -> str:
                alias, bare = match.groups()
                if (model := aliases.get(alias)) is None:
                    return match.group()
                return model.partition(':')[2] if bare else model

            markdown = _MODEL_ALIAS_RE.sub(resolve, markdown)

        if cache is not None:
            cache[topic] = markdown
        return markdown

    def _run_cache(self, ctx: RunContext[AgentDepsT]) -> dict[PydanticAIDocsTopic, str] | None:
        """The dict this run memoizes pages in, or `None` to not memoize them."""
        return self._cache

    def _run_local_docs_path(self) -> Path | None:
        """The docs checkout to read from, or `None` to always fetch."""
        return self._local_docs_path

    async def _read(self, ctx: RunContext[AgentDepsT], file: str) -> str:
        """Return `file`, relative to the docs directory, from the local checkout, else from the remote source."""
        text = await self._read_local(ctx, file)
        if text is None:
            text = await self._fetch_remote(file)
        return text

    async def _read_local(self, ctx: RunContext[AgentDepsT], file: str) -> str | None:
        """Return the local checkout's `file`, or `None` to fall back to remote when it's missing or links out of it."""
        local_docs_path = self._run_local_docs_path()
        if local_docs_path is None:
            return None
        workspace = ctx.workspace
        docs = await workspace.resolve(workspace_path(local_docs_path))
        path: str | None = workspace.paths.join(docs, file)
        if await replay_patched(ctx, CONFINED_READS_PATCH):
            try:
                path = await resolve_contained(workspace, docs, file) if resolves_symlinks(workspace) else None
            except WorkspaceUnavailableError:
                raise
            except WorkspaceError:
                # A link that can't be read, as in a shell without `readlink`, can't be shown to stay inside.
                return None
        if path is None:
            return None
        try:
            return await workspace.read_text(path)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            return None

    async def _fetch_remote(self, file: str) -> str:
        """Fetch `file` from the remote source, or raise a descriptive error."""
        url = f'{_REMOTE_BASE.format(ref=self._remote_ref or _installed_docs_ref())}/{file}'
        try:
            async with httpx2.AsyncClient(timeout=_FETCH_TIMEOUT) as client:
                response = await client.get(url)
                response.raise_for_status()
        except httpx2.HTTPError as exc:
            local_docs_path = self._run_local_docs_path()
            local = 'no local checkout configured' if local_docs_path is None else str(local_docs_path)
            raise RuntimeError(
                f'Could not locate {file!r} in the Pydantic AI docs. Local source: {local}. '
                f'Remote fetch from {url} failed: {exc}'
            ) from exc
        return response.text
