---
title: Repo Context
description: "Load a repo's AGENTS.md and CLAUDE.md instruction files into a Pydantic AI agent and inventory its skills, sub-agents, and hooks under .claude or .agents."
---

# Repo Context

Load a repository's coding-assistant instruction files (`AGENTS.md`/`CLAUDE.md`) and locate its skills, sub-agents, and hooks under `.claude`, `.agents`, `.codex`, and `.grok`. Add `RepoContext` when an agent works in a repo that already carries setup for tools like Claude Code or Codex.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/repo_context/)

```mermaid
flowchart TB
    accTitle: Repo Context: load the instruction files a repo already has
    accDescr: On by default, RepoContext instruction autoload loads AGENTS.md or CLAUDE.md in the working directory as instructions once, at run start, and nested traversal adds AGENTS.md in src/api to the message tail after a read or listing. Off by default, asset inventory answers the model's inventory_agent_context() with skills, agents and hooks from .claude, .agents, .codex and .grok.
    subgraph workspace["Workspace"]
        files["AGENTS.md or<br/>CLAUDE.md in the<br/>working directory"]
        roots[".claude, .agents,<br/>.codex, .grok"]
        nested["AGENTS.md<br/>in src/api"]
    end
    subgraph repo["RepoContext()"]
        autoload["instruction<br/>autoload<br/>on by default"]:::capability
        inventory["asset<br/>inventory<br/>off by default"]:::capability
        traversal["nested<br/>traversal<br/>on by default"]:::capability
    end
    model(["model"])
    files -->|"once, at run start"| autoload
    roots -->|"skills, agents, hooks"| inventory
    nested -->|"after a read or listing"| traversal
    autoload -->|"instructions"| model
    inventory <-->|"inventory_agent_context()"| model
    traversal -->|"message tail"| model
    classDef capability stroke:#E520E9,stroke-width:2px
```

## Usage

`RepoContext` bundles three independently toggleable strategies so an agent can pick up nested directory instructions and repo assets beyond the top-level instruction file, and, with `walk_up`, ancestor rules. Add it to an `Agent`'s `capabilities` alongside a workspace:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import RepoContext

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[LocalWorkspace('.'), RepoContext(walk_up='repo_root')],
)

result = agent.run_sync('Summarize the coding-assistant setup in this repo.')
print(result.output)
```

`RepoContext` reads from the run's [workspace](../workspace.md), starting at its working directory. To point it at a subdirectory, set it on the workspace: `LocalWorkspace('./repo')`. `home_dir`, `asset_roots`, `autoload_symlink_roots` and `extra_sources` are paths in the workspace: relative ones resolve from the working directory, and `~` is not expanded. A run without a workspace fails at its start. [Why the workspace is a separate capability](../workspace.md#why-the-workspace-is-a-separate-capability) explains why none is picked for you.

### 1. Instruction autoload (on by default)

Loads the working directory's instruction file at run start. Each directory contributes one file: the first of `filenames` that exists there, `AGENTS.md` and then `CLAUDE.md` by default, as Codex picks one per directory. Pass `filenames=('CLAUDE.md', 'AGENTS.md')` to prefer `CLAUDE.md`. Where the workspace can resolve symlinks, a same-directory symlink is labeled with its target's name, so `CLAUDE.md -> AGENTS.md` reaches the model as `AGENTS.md`. A `filenames` entry with a directory part, such as `.github/copilot-instructions.md`, loads only when that directory resolves inside the scanned one. A copy with `defer_loading=True` reads them when it's loaded instead, and they reach the model in the instructions the load reveals.

A same-directory link loads only when it points to another instruction file,
one named in `filenames` or `AGENTS.md`/`CLAUDE.md`: `CLAUDE.md -> AGENTS.md`
works, while a link to any other file, such as `AGENTS.md -> CONTRIBUTING.md` or
`AGENTS.md -> .env`, is skipped, so a repository can't use one to hand the model
a file the file tools may deny. Make such a file a regular file, or rename its
target, to load it.

`walk_up` adds the working directory's ancestors:

- `None` scans only the working directory.
- `'repo_root'` (the default) walks up to the nearest directory, starting at the working directory, that contains one of `root_markers` (`('.git',)` by default), as Codex does. A `.git` file, as in a linked worktree, counts like a `.git` directory. When no such directory exists, only the working directory is scanned.
- `'all'` walks every ancestor up to the filesystem root, as Claude Code does.

`home_dir` also walks up, to that workspace directory inclusive, in place of the stopping point `walk_up` names. For a remote sandbox, use its home (for example `home_dir='/home/user'` on E2B), not the agent host's `Path.home()`. If `home_dir`, with its symlinks followed, is not an ancestor of the working directory, only the working directory is scanned.

`exclude_files` names workspace files, matched after symlinks are followed, that the walk-up and nested traversal skip for the next of `filenames` in that directory, such as a home's `.claude/CLAUDE.md` that you load as a user-global file instead.

Precedence is ancestor-first, workspace-last: broadest context first, most specific last. Files are deduped by content hash, so two ancestors with identical content load once. A file in an ancestor is labeled relative to the working directory, such as `../AGENTS.md`, not by its absolute path.

#### Shared instruction symlinks

If several repositories symlink their instruction files into a shared directory,
authorize that directory with
`RepoContext(autoload_symlink_roots=('/opt/agent-context',))`. This keyword-only
option defaults to empty, which skips links outside the directory being scanned
when the backend resolves symlinks. Each resolved target must be inside a resolved
authorized root when a nonempty allowlist is used. The option only
affects autoload: it does not scan the shared directory, extend the walk-up, or
change inventory or nested traversal. The workspace backend needs native realpath
support (`SupportsRealpath`) or command execution (`SupportsCommands`) to resolve
links; a nonempty `autoload_symlink_roots` raises `UserError` without either.
With neither protocol, `Workspace.realpath` only normalizes path strings, so
scans with the empty default cannot enforce symlink containment. Use symlink-free
storage or a backend that resolves symlinks.

An external link keeps its scanned entry's label, such as `../AGENTS.md`, because
that directory defines where the instructions apply. Same-directory links keep
their target-name labels (`CLAUDE.md -> AGENTS.md` is labeled `AGENTS.md`). Files
are still deduplicated by resolved target and content hash, and broken links and
directories are skipped.

#### Extra sources

Pass `extra_sources` to load additional instruction files or directories at run start alongside the walk-up, such as user-global files (`~/.claude/CLAUDE.md`, `~/.agents/AGENTS.md`, `~/.codex/AGENTS.md`) or sibling repositories in a multi-repo workspace:

```python
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness.repo_context import ContextSource, RepoContext

home = Path.home()
agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        LocalWorkspace(
            '.',
            authority={'.': 'none', str(home / '.claude' / 'CLAUDE.md'): 'operator'},
        ),
        RepoContext(
            walk_up='repo_root',
            extra_sources=(
                ContextSource(home / '.claude' / 'CLAUDE.md', label='~/.claude/CLAUDE.md'),
                ContextSource('packages/app', position='after'),
            ),
        ),
    ],
)
```

Each entry is a workspace path (`~` is not expanded) or a `ContextSource(path, position='before' | 'after', label=None)`:

- A file path loads that exact file under its resolved path. A file outside the working directory follows symlinks (for example dotfiles links); a file inside the working directory whose symlink leaves it is skipped unless its target is beneath `autoload_symlink_roots`.
- A directory path loads the first of `filenames` in that directory (with no walk-up), using the same symlink rules as the walk-up, and Strategy 3 does not repeat that directory.
- Missing paths are skipped, and files are deduped by resolved target and content hash across extra sources and the walk-up (at the same authority level).
- Plain paths default to `position='before'`, framed so repository instructions below take precedence where they conflict (when workspace authority is `'operator'`); `position='after'` loads after the walk-up as additional workspace instructions that override earlier ones.
- Pass `label` (such as `'~/.claude/CLAUDE.md'`) for a stable display label in `<context-file path="...">` and `loaded_files`; when omitted, paths outside the working directory and its ancestors use `extra:<parent>/<name>` so host usernames and directory layouts stay out of the prompt and cannot be mistaken for repository paths.

### 2. Asset inventory (off by default)

Set `tools=['inventory_agent_context']` (the deprecated `expose_inventory_tool=True` still works, with a warning) to expose `inventory_agent_context()`, which reports where the repo's coding-assistant assets live: the `.claude`/`.agents`/`.codex`/`.grok` roots and, within each, the `skills/` (`SKILL.md`), `agents/` (`.md`), and `settings.json` (hooks) it contains, plus `loaded_files` listing the display paths of instruction files autoloaded at run start. It returns a structured `AgentContextInventory`; it locates assets and does not parse them.

Rename the tool with `inventory_tool_name`, or scope which roots it scans with `asset_roots`.
Skill discovery goes at most eight directories deep.

With `FileSystem` on the agent, the inventory tool steps aside for `FileSystem`'s `read_file`, as long as every asset root is inside the working directory (the default roots are). The tool is marked with [`unless_tool_kind`][pydantic_ai.tools.ToolDefinition.unless_tool_kind] set to `READ_FILE_KIND`, so it is left out of every run step that has a tool of that kind. The instructions name the asset roots and say to inspect them with file tools, or with the inventory tool when it's offered. They name no reader, so they're the same with or without `FileSystem` and stay static. The decision is made from `asset_roots`, not from `FileSystem`'s access rules: `denied_patterns` that cover the roots, or `allowed_patterns` that leave them out, still drop the inventory tool.

### 3. Nested-on-traversal (on by default)

When the model lists a directory, reads a file in it, or writes or edits a file
in it, surface the instruction file of that directory and of every directory
between it and the working directory, shallowest first: reading
`packages/foo/src/x.py` also surfaces `packages/foo/AGENTS.md`. A plain
`FileWrittenEvent` for the instruction file itself counts as surfacing it, since
the model wrote the whole file. A `FileReadEvent` or `FileEditedEvent` for it
doesn't: a read can return part of the file and an edit changes part of it. This
strategy subscribes to `FileReadEvent`, `DirectoryListedEvent` and
`FileWrittenEvent`, so it receives normalized, containment-checked paths instead
of inspecting raw tool arguments. It is on by default, so with `FileSystem` on the
agent nothing else is needed; this switches it to pointers:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import FileSystem, RepoContext

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        LocalWorkspace('.'),
        FileSystem(),
        RepoContext(nested_inject='pointer'),
    ],
)
result = agent.run_sync('List the source directory.')
```

`nested_inject='contents'` (default) states the file body; `'pointer'` enqueues a one-line note pointing at the file. `'contents'` gets nested rules followed most reliably; `'pointer'` spends less context, but the model has to choose to read the file. Pass `nested_traversal=False` to turn nested traversal off.

`nested_max_chars` (32,000 by default) caps the total characters of nested files `'contents'` states per conversation. It counts every nested file the conversation currently states, from earlier runs too, whatever its authority, and a compaction frees no room, as every file is stated again after it. A file that would exceed the cap is surfaced as a pointer instead, and a stated file that grew past it is withdrawn for one; `None` removes the cap.

With `'contents'`, each file is [keyed state](../capabilities/custom.md#state): a `ContextFileState` whose key is `repo_context/` and its directory's path relative to the working directory, such as `repo_context/src` (`repo_context/.` for the working directory), one per surfaced directory. A directory whose path no key can hold (letters, digits and `_.:/-`, up to 128 characters), such as `docs/Design Notes`, is keyed `repo_context:sha256:` and a digest of its path instead, and its statement's description names the directory, which the key no longer does. `RepoContext` states the files from its `get_state()` hook, which reads nothing from the workspace, and Pydantic AI records only what changed:

- **Deduplication and compaction:** a file the conversation states isn't stated again while it's unchanged, in later runs too, and Pydantic AI states every file again after a compaction, so a summary never drops one.
- **Edits and deletes:** a run's first traversal of a stated file's directory reads the file again: a change is sent as a change (a diff, when that's shorter), a deleted file is withdrawn, and a directory whose file is now another of `filenames` states that one under the same key. An edit after that traversal waits for the next run's.
- **Each run's start:** before the first request, a stated file whose directory `nested_exclude` now covers, or whose directory the walk-up now loads, is withdrawn, and one whose file has less authority now is stated again at the lower level, so a compaction never restates it in a voice its author lost; one under a digest key is withdrawn instead, and its directory's next traversal points at it. Neither reads the file.

A pointer is a `ContextFilePathPart`, an event rather than state: a directory counts as pointed at while its pointer remains in the conversation, and once compaction summarizes the pointer away, the next traversal points at it again. A pointer isn't re-sent when the file changes, because following it reads the current file. Under `'contents'`, a file under a digest key is pointed at too when it's below `'operator'` authority, or when its directory's path holds a line break, `<` or `>`: the description that names the directory is sent in the application's voice, so it can't carry repository text. Find either in history by its type, or read a file's latest statement with `ContextFileState.current(messages, 'repo_context/src')`.

The working directory's files are not surfaced again when the walk-up already loaded them.

Same-directory instruction symlinks are labeled with their target's name and load only when the target is itself an instruction file, matching the walk-up. Where the backend resolves symlinks, external instruction symlinks are skipped even when `autoload_symlink_roots` authorizes their targets for autoload.

`nested_exclude` skips directories whose instruction files are written for
someone else: by default `node_modules`, `.venv`, `venv` and `site-packages`,
where package managers install dependencies, and `vendor` and `third_party`,
where projects copy dependencies in. Without it, reading a file in an
installed package would surface that package's `AGENTS.md`, and as the deeper
file it would take precedence over the project's. Each entry is an `fnmatch`
pattern matched against every directory name below the working directory, ignoring
case (a case-insensitive volume opens `Vendor` as `vendor`), both as written and after
resolving symlinks, so a link such as
`libs/dep -> node_modules/dep` is skipped too. Everything beneath a match is
skipped, while the directories above it are still surfaced. A directory holding
a `.git` file is skipped as well: that's how Git marks a submodule (and a linked
worktree), a separate repository whose instruction files aren't the project's.
So is a directory that the working directory's `.gitmodules` lists as a submodule
`path`, whatever its own `.git` entry is: an old-form submodule keeps its
repository in a `.git` directory, and one checked out without its `.git` file
has none. Only the working directory's `.gitmodules` is read, once per run, so
below the repository root submodules are told apart by their `.git` entry
alone; a missing `.gitmodules`, or a directory in its place, lists none. If it
exists but can't be read, `RepoContext` warns and sends every nested instruction
file as data for that run, since it can't tell a submodule without its `.git`
file from an ordinary directory.
The working directory itself is never skipped, and `nested_exclude=()` leaves
the `.git` and `.gitmodules` checks in place. A directory holding a `.git`
directory that `.gitmodules` doesn't list, such as a repository cloned into the
project, is surfaced, but only as data: its files are the workspace's, not
necessarily the project's, so they never go out in the application's voice.

With nested traversal on, the instructions also tell the model how instruction
files relate: each applies to its own directory and everything below it, the
more deeply nested file wins a conflict, and the user's direct instructions win
over all of them. This doesn't apply to repository files sent in a `<pyai:data>` frame, which are data, not instruction files. The statement is static, so it stays in the cached prefix.

`FileSystem` emits these events directly. Hosts with other file tools can emit
the same types by importing `FileReadEvent`, `DirectoryListedEvent` and
`FileWrittenEvent` from `pydantic_ai_harness.file_system`; set `root_dir` to the
directory the event's `path` is relative to.

The traversed location is `root_dir / path`, so a `FileSystem` rooted at a
subdirectory of the working directory still surfaces the right directory. A
traversal that resolves outside the working directory is ignored: it is not nested in
the workspace, so there is no nested context to surface. Each directory in the
chain must itself resolve inside the working directory, so a symlinked directory
in the path can't surface an instruction file from outside it.

## Trust

Walk-up files become part of the agent's instructions, so the model gives them the same weight as the instructions you write yourself. That is what the strategy is for, and it means the working directory and every directory the walk-up reaches (`home_dir`, the repository root for `walk_up='repo_root'`, or every ancestor for `'all'`) should hold only instruction files you would put in your own instructions.

Whatever the workspace's [authority](../workspace.md#workspace-authority), the walk-up reads each file at its own level, `Workspace.authority_of(path)`. A file above the working directory gets the level of the `authority` mapping entry covering it, or else the workspace's own level, so a plain workspace loads its ancestors' files as before. Only files at `'operator'` go in the instructions:

- The working directory's own file below `'operator'` is named in the instructions, by its configured name, and the model reads it with its file tools, so its contents reach it as tool output.
- An ancestor's or extra source's file below `'operator'` is stated as a `ContextFileState`, [state](../capabilities/custom.md#state) keyed by the file's label, such as `repo_context:file:../AGENTS.md` for an ancestor's: repository data on the user channel, before the prompt of the run's first request, with a note saying what it is and who wrote it. It's stated again when its text changed, as a diff when that's shorter, again in full after a compaction, and withdrawn when the file is gone or moves into the instructions. A label no state key can hold, such as `~/.claude/CLAUDE.md` or one with a space, is keyed `repo_context:file_sha256:` and a digest of the label, and the file is stated without its path: the note can't quote that label either.
- When the workspace or an `authority` mapping entry puts any file in the working directory below `'operator'`, or the walk-up loads an instruction file below it, the instructions leave out the sentence on how nested instruction files relate ("the more deeply nested one takes precedence"), which would rank repository files over the operator's.

Give the operator's own files above an untrusted checkout their level in an `authority` mapping, such as `LocalWorkspace('./checkout', authority={'.': 'none', '~/AGENTS.md': 'operator'})`.

Authorize a directory containing only trusted instruction files, such as
`/opt/agent-context`, rather than `/` or your entire home directory. A repository's
instruction symlinks can select any readable file beneath an authorized root,
not just the file you originally linked.

Nested files follow the same rule as the walk-up's: a `ContextFileState`'s voice follows the file's own authority, `Workspace.authority_of(path)`, however the traversal found it, through the `WorkspaceSource` it carries. A file at `'operator'` is stated in the application's voice: a `<pyai:context>` element in a mid-conversation system message (`<system>`-tagged user text where the model has none). A file below `'operator'`, such as one under an `authority` mapping entry that lowers a vendored directory or a checkout someone else wrote, is stated as repository data on the user channel, in a `<pyai:data kind="repo_context.context_file_state">` frame behind a note saying who wrote it. A file at `'operator'` whose text looks like one of Pydantic AI's frames, such as a `<system>` tag, can't speak in the application's voice, so Pydantic AI states it as data with no authority. A file below a nested repository's `.git` directory is stated at `'none'`. A file the model writes or edits in the run is stated like any other, at its own folder's authority, though writing one the conversation doesn't state yet doesn't state it: the model has what it wrote. A `'pointer'` note is a `ContextFilePathPart` that sends the file's path in a `<pyai:data kind="repo_context.context_file_path">` frame, with a note in the application's voice asking the model to read the file if it's relevant (a system message where the model supports one mid-conversation, and `<system>`-tagged user text otherwise). Every kind of note carries a `WorkspaceSource`: for a workspace the operator doesn't control, it has no authority, and a data note also says the file was written by its author, not by the user or the application.

Lowering a file's authority mid-conversation, such as adding an `authority` mapping entry after the file was stated in the application's voice, states it again as data at its new authority before the next run's first request, which replaces the earlier statement. The earlier statement stays in the history as sent, so the model can still read it. Retracting it is tracked in [#16609](https://github.com/pydantic/pydantic-ai/issues/16609).

Walk-up files are wrapped in `<context-file path="...">` tags in the instructions. The `<` of every opening or closing `<context-file>` tag inside a file, and of every framing tag Pydantic AI writes (`<system>`, `<pyai:context>`, `<pyai:tool_result>` and the rest), is escaped as `&lt;`, and the path is HTML-escaped, so a file stays inside its own block.

A `ContextFileState` below `'operator'` sends the file in a `<pyai:data kind="repo_context.context_file_state" key="...">` frame. The file goes out as written: an opening or closing `<pyai:data>` tag in it, a tag another capability registered with [`register_tag`][pydantic_ai.framing.register_tag], such as `<plan_reminder>`, or text that looks like one of Pydantic AI's frames, such as a `<system>` tag, gets a note saying the file's author wrote it, so a file stays inside its own block. Find a note in history by its type.

### Pinning accepted files

An app that asks the user to accept a workspace's instruction files, skills or sub-agent definitions before trusting them can pin what was accepted. Record [`file_digest(workspace, path)`][pydantic_ai_harness.repo_context.file_digest] when the user accepts a file, and before each run pass the recorded digests to [`pin_accepted_files`][pydantic_ai_harness.repo_context.pin_accepted_files]. A file whose content no longer matches is capped at `changed` (`'none'` by default) through an [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace], so [`authority_of`][pydantic_ai.workspaces.Workspace.authority_of] reports the lower level until the user accepts the new content and the app records its new digest. Showing the user what changed is up to the app, which holds the accepted content.

```python {test="skip - fragment: awaits at the top level, on a ./project directory"}
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
from pydantic_ai_harness.repo_context import file_digest, pin_accepted_files

workspace = Workspace(LocalWorkspaceBackend('./project'))
accepted = {'AGENTS.md': await file_digest(workspace, 'AGENTS.md')}  # when the user accepts it

# Later, after AGENTS.md changed:
pinned = await pin_accepted_files(workspace, accepted)
print(await pinned.authority_of('AGENTS.md'))
#> none
# Pass `pinned` as the run's `workspace=`.
```

A changed file never rises above the level the workspace already gives it, and files not in `accepted` keep the workspace's level. Files are compared when `pin_accepted_files` is called, not when they are read later in the run.

The lower level changes what reaches the model only in capabilities that check `authority_of` (see [Marking who wrote the files](../workspace-custom.md#workspace-authority)). `RepoContext` sends a lowered instruction file as data rather than as instructions, `Skills` offers a lowered skill through `list_skills` instead of its catalog, and `SubAgents` skips a lowered agent definition with a warning.

## Cache cost

Injecting file contents into the system prompt costs prompt-cache stability: a changed prefix re-bills the whole cached region. `RepoContext` keeps the two cache-relevant paths separate:

- Strategy 1 reads its files once at run start and injects them as system instructions, so the cached prefix stays byte-identical across the turns of a run. If a file changes between runs of the same conversation, the change is [appended](../agent.md#appending-instruction-changes), as a diff when that's shorter, instead of rewriting the prefix.
- Strategy 3 is volatile (it depends on which directory was just touched), so its note is enqueued in the message tail, never in the system prompt, and cannot invalidate the cached prefix.

## Two of them

`RepoContext` declares the default `id` `'repo_context'`, since two would read the same files from the run's workspace. Two on one agent, such as one of your own beside the one `Coder` bundles, combine into one: list options such as `filenames` are unioned, and any other option both set takes the later value. A `RepoContext` passed to a run replaces the agent's instead of combining with it. To keep two apart, give one its own `id`.

## Configuration

```python {test="skip - signature listing with defaults, not a complete call"}
RepoContext(
    walk_up='repo_root',            # None | 'repo_root' | 'all': how far above the working directory to look
    root_markers=('.git',),         # what marks the repository root for walk_up='repo_root'
    home_dir=None,                  # str | Path | None: walk up to this workspace dir, inclusive
    exclude_files=(),               # files the walk-up and nested traversal skip
    filenames=('AGENTS.md', 'CLAUDE.md'),  # one per directory: the first that exists
    autoload_instructions=True,     # Strategy 1
    autoload_symlink_roots=(),      # authorized external target roots for Strategy 1 only
    extra_sources=(),               # extra files or directories (or ContextSource) for Strategy 1
    tools=(),                       # ('inventory_agent_context',) for Strategy 2
    inventory_tool_name='inventory_agent_context',
    nested_traversal=True,          # Strategy 3
    nested_inject='contents',       # 'contents' | 'pointer'
    nested_exclude=('node_modules', '.venv', 'venv', 'site-packages', 'vendor', 'third_party'),  # fnmatch patterns Strategy 3 skips
    nested_max_chars=32_000,        # int | None: cap on inlined nested contents per conversation
    asset_roots=('.claude', '.agents', '.codex', '.grok'),
)
```

## Scope

`RepoContext` loads instruction files and locates assistant assets; it does not parse skill or sub-agent frontmatter or hook bodies, and it does not modify assets. Strategy 1 reads its files once per run, so mid-run edits to those files are not reloaded.

## Upgrading

`RepoContext()` now also loads instruction files from the working directory up to the repository root, so a working directory below the root picks up its ancestors' `AGENTS.md`/`CLAUDE.md`. Pass `RepoContext(walk_up=None)` to scan only the working directory, as before. A bare `RepoContext()` now also checks each ancestor for the root markers and reads their instruction files, so a durable run started before the upgrade records fewer workspace calls than its replay makes: let such runs finish or version the deployment first.

`RepoContext()` now loads one instruction file per directory, `AGENTS.md` first and `CLAUDE.md` as the fallback, and surfaces nested instruction files by default, inlining up to 32,000 characters of their contents per conversation before surfacing the rest as pointers (`nested_max_chars=None` removes the cap). To get close to the old behavior, pass `RepoContext(filenames=('CLAUDE.md', 'AGENTS.md'), nested_traversal=False)`. It only approximates it: no setting loads both files from one directory any more, so a directory holding both loads only `CLAUDE.md`. Durable runs started before the upgrade record fewer workspace calls than a new run makes, so let them finish or version the deployment first.

Nested traversal no longer surfaces instruction files under `node_modules`, `.venv`, `venv` or `site-packages` below the working directory, nor anything beneath them; pass `nested_exclude=()` to surface them again. It also skips the workspace calls it used to make for those directories, so a durable run that read a file under one of them before the upgrade records more workspace calls than its replay makes: let such runs finish or version the deployment first.

Nested traversal now sends a nested instruction file in the voice its own authority gives it, rather than always as data: a file at `'operator'` goes out as a `ContextFileInstructionPart`, in the application's voice, like the walk-up's files, and one below it stays a `ContextFilePart`. A conversation whose history holds a `ContextFilePart` for a directory doesn't get a second note for the same text. `nested_exclude` also skips `vendor` and `third_party` by default, and any directory holding a `.git` file, which marks a submodule or linked worktree; pass `nested_exclude=('node_modules', '.venv', 'venv', 'site-packages')`, the previous default, to surface `vendor` and `third_party` again (the `.git` check stays). Each nested file now costs three more workspace calls: a `realpath` of the file, the authority of the file it resolves to, and a `stat` of its directory's `.git`. A durable run recorded before the upgrade replays nested reads with the earlier calls and classification on Temporal, DBOS, AWS Lambda and Absurd, through a replay patch. Prefect and Azure Durable Task can't gate the change, so finish their in-flight runs that use `RepoContext` before upgrading; other engines are tracked in [#17467](https://github.com/pydantic/pydantic-ai/issues/17467).

Nested traversal now sends a nested instruction file again when it changed since a note in the conversation inlined it. To compare them, a run's first traversal of such a directory makes the workspace calls a first surface makes, so a durable run that traversed one before the upgrade records fewer workspace calls than its replay makes: let such runs finish or version the deployment first.

Nested traversal now also skips a directory the working directory's `.gitmodules` lists as a submodule, even when its `.git` entry is a directory or missing; before, such a directory was surfaced as data or, without a `.git` entry, as an ordinary directory. With nested traversal on, each run reads `.gitmodules` once as it starts, one more workspace call. A durable run recorded before the upgrade replays without that read on Temporal, DBOS, AWS Lambda, Absurd and pgtask, through a replay patch. Prefect and Azure Durable Task can't gate the change, so finish their in-flight runs that use `RepoContext` before upgrading; other engines are tracked in [#17467](https://github.com/pydantic/pydantic-ai/issues/17467).

Nested traversal now states a nested file as keyed state, a `ContextFileState` keyed by its directory, rather than enqueueing a `ContextFileInstructionPart` at `'operator'` or a `ContextFilePart` below it. The model reads a `<pyai:context>` element or a `<pyai:data kind="repo_context.context_file_state">` frame in their place, with the file as written: no `<context-file>` block. A change to a stated file is sent as a change, a deleted file is withdrawn, and Pydantic AI states every file again after a compaction, so a compaction no longer frees room under `nested_max_chars`, which now counts the files' text alone. A directory whose path no state key can hold, such as `docs/Design Notes`, is keyed by a digest of the path, with a description naming the directory, and pointed at below `'operator'`. A history saved earlier still loads: a directory its notes inlined is stated once more on its first traversal, and its pointers still count. The instructions' sentence on how instruction files relate now says it doesn't apply to repository files sent in a `<pyai:data>` frame, so the cached prefix changes once. A run whose history states nested files asks the workspace for each one's authority at its start. A durable run recorded before the upgrade replays with the workspace calls it recorded on Temporal, DBOS, AWS Lambda, Absurd and pgtask, through a replay patch. On Prefect and Azure Durable Task, finish in-flight runs whose history holds a nested note for a directory the model writes to, or whose configured instruction file links into a nested clone, before upgrading; other engines are tracked in [#17467](https://github.com/pydantic/pydantic-ai/issues/17467).

The walk-up now states an ancestor's or extra source's file below `'operator'` as keyed state, a `ContextFileState` keyed by the file's label, such as `repo_context:file:../AGENTS.md`, rather than sending a `ContextFilePart`. The model reads a `<pyai:data kind="repo_context.context_file_state" key="repo_context:file:../AGENTS.md">` frame in place of `<pyai:data kind="repo_context.context_file" path="../AGENTS.md">`, before the run's first prompt rather than after it, with a note saying what the file is. A change is sent as a diff when that's shorter, a file that's gone or now `'operator'` is withdrawn, and Pydantic AI states every file again after a compaction, in any run rather than only the one that loaded it. A label no state key can hold, such as `~/.claude/CLAUDE.md`, is keyed by a digest, and the file is stated without its path. A history saved earlier still loads, and states each such file once more. Look for `ContextFileState` instead of `ContextFilePart` to find these files in history. The workspace calls are unchanged, so a durable run recorded before the upgrade replays as it ran.

A `RepoContext` with `defer_loading=True` now reads its instruction files when it's loaded, as one that's always on does at run start, so a copy loaded mid-run makes the walk-up's workspace calls (and the `.gitmodules` read and authority lookups of nested traversal) at the load, and a deferred copy asks the prepare replay patch as each run starts, plus the three nested-traversal patches when `nested_traversal` is on, whether or not it's loaded. A durable run recorded before the upgrade replays a load without those calls on Temporal, DBOS, AWS Lambda, Absurd and pgtask, through a replay patch, and so loads no files at it. Prefect and Azure Durable Task can't gate the change, so finish their in-flight runs that use a deferred `RepoContext` before upgrading; other engines are tracked in [#17467](https://github.com/pydantic/pydantic-ai/issues/17467). A `RepoContext` inside a deferred group, or wrapped by a capability that defers, asks them as each run starts too.

A run now asks the workspace about each path once while it loads its instruction files, where it repeated the same `stat` and `realpath` lookups before; the files it loads don't change. A durable run recorded before the upgrade replays with the calls it recorded on Temporal, DBOS, Hatchet, AWS Lambda, Absurd and pgtask, through a replay patch. Prefect and Azure Durable Task can't gate the change ([#17467](https://github.com/pydantic/pydantic-ai/issues/17467)), so finish their in-flight runs that use `RepoContext` before upgrading. A deferred copy asks this patch as each run starts, as it does the others.

## Telemetry

`RepoContext` emits no spans, events, or callbacks of its own. Before the run (or, for a copy with `defer_loading=True`, when it's loaded) it walks up from the working directory and reads instruction files through the run's workspace, which can be a remote sandbox, and the files it loads appear in the model's instructions and as context file parts in the message history. Nested instruction files are loaded as it follows `FileSystem` events for the directories the agent reads. Each read is a [`workspace {operation}` span](../logfire.md#workspace-spans).

## Further reading

- [Pydantic AI capabilities](../capabilities/overview.md)
- [Pydantic AI hooks](../hooks.md)

## API reference

::: pydantic_ai_harness.repo_context.RepoContext

::: pydantic_ai_harness.repo_context.ContextSource

::: pydantic_ai_harness.repo_context.ContextFileState

::: pydantic_ai_harness.repo_context.AgentContextInventory

::: pydantic_ai_harness.repo_context.AssetRoot

::: pydantic_ai_harness.repo_context.file_digest

::: pydantic_ai_harness.repo_context.pin_accepted_files
