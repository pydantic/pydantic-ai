---
title: Skills
description: "Load Agent Skills (SKILL.md files) from the run's workspace into a Pydantic AI agent on demand: the model sees each skill's name and description and loads its instructions when needed."
---

# Skills

Use [Agent Skills](https://agentskills.io/specification) to give an agent
specialized instructions without putting every instruction in its initial
prompt.

Point `Skills` at one or more skill libraries. The model first sees each
skill's name and description, followed by its `when_to_use` text if it has one.
When a skill is useful, the model loads it with
the `load_capability` tool to receive that skill's instructions.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/skills/)

```mermaid
flowchart TB
    accTitle: Skills: load SKILL.md instructions on demand
    accDescr: At run start, the Skills capability reads the workspace files under .agents/skills/, here code-review/SKILL.md and release-notes/SKILL.md. It puts each skill's name and description in the model's instructions. When a skill is needed, the model calls load_capability and gets a heading, the skill directory and the SKILL.md body.
    subgraph workspace["Workspace"]
        files[".agents/skills/<br/>code-review/SKILL.md<br/>release-notes/SKILL.md"]:::external
    end
    skills["Skills()"]:::capability
    model(["model"])
    load["load_capability"]:::capability
    files -->|"read at run start"| skills
    skills -->|"instructions: each skill's<br/>name and description"| model
    model <-->|"when a skill is needed:<br/>heading, skill directory,<br/>SKILL.md body"| load
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Installation

Install the `skills` extra for YAML frontmatter support:

```bash
pip/uv-add "pydantic-ai-harness[skills]"
```

## Quick start

Create a skill library:

```text
.agents/skills/
  code-review/
    SKILL.md
```

Add the skill's description and instructions:

```markdown
---
name: code-review
description: Review a change for correctness and repository conventions.
---

Inspect the change and report findings by severity.
```

Then add the library to your agent, with a
[workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/) to read it from:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import Skills

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[LocalWorkspace('.'), Skills('.agents/skills')],
)
```

[Why the workspace is a separate capability](../workspace.md#why-the-workspace-is-a-separate-capability) explains why none is picked for you.

`Skills` does not search `.agents`, `.claude`, or your home directory
automatically. Pass each library you want it to load; to layer several the way
coding agents do, see [Layer project and personal skills](#layer-project-and-personal-skills).

!!! note
    `Skills` loads instructions from `SKILL.md` and tells the model where the
    skill's directory is. It does not run scripts. With `read_files=True`, it
    gives the model a tool to read a loaded skill's bundled files; see
    [Bundled files](#bundled-files).

## How it works

At the start of every run, `Skills`:

1. Reads each configured library from the run's workspace. Relative paths
   resolve from its working directory.
2. Scans the immediate child directories and validates the selected `SKILL.md` files.
3. Offers each selected skill as a
   [deferred capability](../capabilities/on-demand.md)
   named after it: the model sees its name, description and `when_to_use`, and loads it with the
   `load_capability` tool.

Loading a skill returns a `# Skill: <name>` heading, a line naming the skill's
directory in the workspace, and the skill's Markdown body. The catalog is the
same on every run over the same files, so it stays in the cached prefix; a new
or renamed skill appears in it on the next run. Without any skills, `Skills`
adds no instructions and no `load_capability` tool.

A run without a workspace fails at its start, unless every library has its own
`workspace=` backend, as in [Ship skills with your application](#ship-skills-with-your-application).

## Ship skills with your application

To load skills that ship inside your application, keep `Skills` and pass
`workspace=` a `LocalWorkspaceBackend` rooted at your application's files.
`Skills` then reads its libraries from that directory instead of the run's
workspace, and discovers, validates, and selects `SKILL.md` packages the same
way. The agent needs no workspace of its own:

```python
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import Skills

APP_DIR = Path(__file__).parent  # contains skills/code-review/SKILL.md

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[Skills('skills', workspace=LocalWorkspaceBackend(APP_DIR))],
)
```

Relative library paths resolve against the backend's directory, so `'skills'`
above is `APP_DIR / 'skills'`. `LocalWorkspaceBackend` takes a path on disk:
build it from `Path(__file__)`, not from `importlib.resources.files()`, which
returns a `Traversable` that is a real directory only when the package is
installed unzipped.

The model sees each skill's name and description in the catalog, and loading a
skill returns its heading and `SKILL.md` body. The loaded instructions do not
name the skill's directory, since the model's file and shell tools don't work
there. Pass `read_files=True` to let the model read a loaded skill's
`references/` and other text files from `APP_DIR`. To run its `scripts/`, put
its library in the run's workspace instead and give the agent `Shell` there;
see [Bundled files](#bundled-files).

The same backend works when the agent's own workspace is a sandbox: `Skills`
reads the skills from your application's files, and the agent's tools act in the
sandbox. `workspace=` takes a backend, not the `LocalWorkspace` capability.
Under a durable engine such as Temporal, a `workspace=` backend is read
in-process, not through the workflow.

For instructions that are not `SKILL.md` packages in a directory, such as
runbooks kept in a database or files in a custom format, skip `Skills` and
define each one as a deferred `Capability`:
[Loading skills from Markdown files](../capabilities/on-demand.md#loading-skills-from-markdown-files)
shows a file loader, and
[Loading runbooks from a database](../capabilities/on-demand.md#loading-runbooks-from-a-database)
reads the instructions at run time.

## Skills from files you didn't write

The model reads the catalog as your instructions, so a skill whose `SKILL.md` is
below `'operator'` [authority](../workspace.md#workspace-authority), such as one
in a repository the operator doesn't control, stays out of it. Instead, the
instructions point the model at two tools whose results reach it as tool output
rather than as your instructions:

- `list_skills` returns those skills' names and descriptions, with any
  `when_to_use` text.
- `load_skill` returns one skill's instructions (for a skill at `'user'`, see
  [Skills from the user's files](#skills-from-the-users-files)).

With `read_files=True`, `read_skill_file` also reads the files of a skill
`list_skills` lists, without loading it first. Each of these costs a tool call
when a task may need a skill.

The tools offer the skills the run started with, read again on each call. A
skill skipped on that read, such as one an artifact scan now flags, is reported
in the tool's result; the run warns about skips only once, at its start.

The run keeps the names of those skills in a
[`CapabilityState`](../capabilities/custom.md#per-run-state-isolation).
Under durable execution each call gets a copy of it, so a tool that runs in an
activity of its own, such as on a Temporal worker in another process, offers
the same skills.

Each skill takes the level of its own file, [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of], in the workspace its library is read from. So with a run workspace at `authority='none'`, `Skills('skills', workspace=LocalWorkspaceBackend('/app'))` keeps its skills in the catalog, while `Skills('skills')`, read from the run's workspace, offers its skills through `list_skills`; and an `authority` mapping entry such as `{'skills/vendored': 'none'}` moves just those skills.

When two libraries have a skill with the same name, one at `'operator'` and the
other below it, the `'operator'` skill wins, whichever library comes first, and
the other is skipped with a `UserWarning`, whatever `duplicate_names` says. So a
file the operator doesn't control can't take the place of a skill the operator
configured. Two clashing skills that are both at `'operator'`, or both below it,
are settled by `duplicate_names` as usual.

A library you lower yourself, such as `Skills('vendor').with_authority('none')`, keeps its skills loadable with `load_capability`, but their names and descriptions are left out of the catalog too: they reach the model as [framed data](../capabilities/custom.md#lowered-instructions) at the library's authority, like the instructions of a skill it loads.

## Skills from the user's files

A skill whose `SKILL.md` is at `'user'` authority, such as one in the user's own
workspace (`LocalWorkspace(..., authority='user')` or an `authority` mapping entry
of `'user'`), works without the model calling `list_skills` first. It still stays
out of the catalog, the instructions and every tool definition, but:

- Each such skill is listed in the conversation: its name, description and
  `when_to_use`, framed on the user channel with a note attributing it to the
  user's `SKILL.md`. A conversation lists a skill once, again when its listing
  changes, and again after a compaction drops it.
- `load_skill` adds the skill's instructions to the conversation right after its
  result, framed the same way, rather than returning them as tool output. A
  compaction keeps the latest copy of each loaded skill's instructions, as it
  keeps a skill loaded with `load_capability`.

Realtime sessions don't call `before_model_request`, so they warn instead of
adding these listings to the conversation. The model can still call `list_skills`.

`list_skills` lists these skills as well, and `read_skill_file` returns their
files as tool output, as for any skill below `'operator'`. Like all framing, this
is [best-effort hardening](../workspace.md#workspace-authority): the model still
reads the text. Find the parts in a conversation's history by their
[`kind`](../capabilities/custom.md#capability-parts): `'skills.listing'`
(namespace `skills`, name `listing`) for a listing, and `'skills.skill'` for a
skill's instructions.

## Choose which skills to expose

By default, all discovered skills are included. Use `include` or `exclude` to
change the catalog for a particular agent:

```python
from pydantic_ai_harness import Skills

review_skills = Skills(
    '.agents/skills',
    include=['code-review'],
)

release_skills = Skills(
    '.agents/skills',
    exclude=['code-review'],
)
```

| Configuration | Skills in the catalog |
|---|---|
| Neither option | All discovered skills |
| `include=['a', 'b']` | Only `a` and `b` |
| `include=[]` | No skills |
| `exclude=['a', 'b']` | All except `a` and `b` |
| `exclude=[]` | All discovered skills |

`include` and `exclude` cannot be used together. The constructor overloads catch
this in typed code, and runtime validation covers agent specs and untyped
callers. Unknown names fail at run start. Pass `unknown_names='skip'` to ignore
them instead, for a selection shared by projects that do not all have every
skill it names, such as a person's list of skills to hide.

Selection happens before frontmatter is parsed. An unselected skill does not add
instructions or frontmatter validation errors to that `Skills` instance.

These options control catalog exposure. They are not filesystem permissions or
an access-control boundary.

Directory paths choose where discovery starts in the workspace; they do not
create a containment boundary, and normal symlink resolution applies.

A selected `SKILL.md` body becomes model instructions. Load libraries only from
sources you trust, and review repository-provided skills before exposing them.

## Skill format

Each immediate child directory containing `SKILL.md` is a skill:

```text
.agents/skills/
  code-review/
    SKILL.md
  release-notes/
    SKILL.md
```

The loader uses these parts of `SKILL.md`:

| Part | Requirement |
|---|---|
| `name` | Optional. Defaults to the parent directory name. If provided, it must match the directory after Unicode normalization. |
| `description` | Required and non-blank. The Agent Skills limit is 1,024 characters; longer descriptions load with a warning. This appears in the initial catalog. |
| `when_to_use` | Optional. Appended to the description in the catalog, so write the whole trigger clause, such as "Use when ...". A blank value counts as unset. |
| Markdown body | Optional. This is loaded under a generated `# Skill: <name>` heading. |
| `disable-model-invocation` | Optional, `true` or `false`. `true` leaves the skill out of the model's catalog; see [Invoke a skill yourself](#invoke-a-skill-yourself). |
| `user-invocable` | Optional, `true` or `false`. `false` tells a host not to offer the skill as a command; the model still sees it. |

Skill names and `include` or `exclude` values are normalized with Unicode NFKC
before matching. A normalized name can contain at most 64 lowercase Unicode
letters or numbers, separated by single hyphens. It cannot start or end with a
hyphen.

`disable-model-invocation` and `user-invocable` come from
[Claude Code](https://code.claude.com/docs/en/skills#control-who-invokes-a-skill).
Any value other than `true` or `false` (in any letter case) skips the skill
with a warning, rather than guessing whether it may be invoked.

Only immediate children are discovered. For example,
`code-review/references/SKILL.md` does not create another skill. Ordinary files
and child directories without `SKILL.md` are ignored.

You can pass several libraries:

```python
from pydantic_ai_harness import Skills

skills = Skills([
    '.agents/skills',
    'company/skills',
])
```

By default, selected skill names must be unique across those libraries.
Repeated references to the same resolved library are scanned once, and a skill
found twice, through a symlinked library or skill directory or as a
byte-identical copy of its `SKILL.md`, counts once.

## Layer project and personal skills

Coding agents read skills from conventional locations that a project may not
have, and let a project's skill take precedence over a personal one with the
same name. `Skills` skips a missing location by default, and one more option
gives it the same precedence:

```python
from pydantic_ai_harness import Skills

skills = Skills(
    ['.agents/skills', '.claude/skills', '/home/me/.agents/skills', '/home/me/.claude/skills'],
    duplicate_names='keep_first',
)
```

- `missing_directories='skip'`, the default, leaves out a library directory
  that does not exist, instead of failing the run. A path that is a file, or
  that holds a `SKILL.md` itself (a skill package rather than a library of
  them), is left out with a `UserWarning`, so one a model creates mid-session
  doesn't fail every later run. So is a library directory the workspace raises
  `PermissionError` for, such as a local one whose permissions changed
  mid-session. Pass `missing_directories='error'` to fail the run instead.
- `duplicate_names='keep_first'` keeps the skill from the earlier directory when
  two valid skills with different `SKILL.md` files share a name, and skips the
  other with a `UserWarning`. An invalid `SKILL.md` is skipped first, so it does
  not hide a valid skill with its name. Either way, a skill at `'operator'`
  authority wins over one below it, in any order (see
  [Skills from files you didn't write](#skills-from-files-you-didnt-write)).

Directories are listed in precedence order. Paths are workspace paths, and `~`
is not expanded, because the workspace may be a sandbox with a home directory of
its own; spell out the absolute path for a library on this machine.

If `.agents/skills` is a symlink to `.claude/skills`, or holds byte-identical
copies of its `SKILL.md` files, as in many repositories, each skill is listed
once. Only `SKILL.md` is compared: the first directory's bundled files are the
ones the model is pointed at.

[`Coder`](coder.md) bundles `Skills('.agents/skills', '.claude/skills')`. A
`Skills` you bind yourself, on the agent or the run, replaces that discovery
rather than adding to it, even when it reads other folders: list the project
folders in yours, or pass `Coder(skills=False)` and keep only yours.
A `Skills` a capability function or `DynamicCapability` returns is only known
once the run starts, too late for that: with a `Coder` passed to the run, pass
`Coder(skills=False)` there.

## Bundled files

Agent Skill packages can contain directories such as `references/`, `assets/`,
and `scripts/`. `Skills` does not run those files, and reads them only with
`read_files=True`.

The loaded instructions name the skill's directory in the run's workspace, so a
model with file or shell tools, such as those from `FileSystem` or `Shell`, can
follow a relative reference like `references/guide.md` or run
`scripts/check.py`. `${CLAUDE_SKILL_DIR}` and `${SKILL_DIR}` in the body become
that directory. Skills read from a `workspace=` backend are not where those
tools work, so their instructions leave the directory out and keep the
placeholders as written.

To let the model read a loaded skill's files without giving it general file
access, pass `read_files=True`:

```python
from pydantic_ai_harness import Skills

skills = Skills('.agents/skills', read_files=True)
```

The model gets a `read_skill_file` tool that takes a skill name and a path
relative to its directory, such as `references/guide.md`. It reads from the
workspace the skill came from, including a `workspace=` backend, so it also
works for [skills shipped with your application](#ship-skills-with-your-application).
A read returns at most 50,000 characters, and says which `offset` to pass to
read on. A file over 10 MiB is refused.

The tool refuses:

- a skill the model has neither loaded with `load_capability` nor seen in
  [`list_skills`](#skills-from-files-you-didnt-write)
- a skill with `disable-model-invocation: true`, even after a host sends its
  `render()` as a prompt; a host-rendered skill the model can load becomes
  readable once the model loads it
- an absolute path, or a path that leads outside the skill's directory through
  `..` or a symlink
- a file that is not UTF-8 text

It reads nothing from a workspace that can't resolve symlinks, such as a custom
backend that only stores files. When two `Skills` combine, only the libraries of
one with `read_files=True` are readable. With a `scanner`, the text a read
returns is scanned first and withheld if flagged.

`Skills` reads the libraries itself: the model does not need `FileSystem` or
`Shell` to load a skill, and adding either does not change which files `Skills`
reads.

[`pydantic-ai-skills`](https://github.com/DougTrajano/pydantic-ai-skills), a
community package by [Doug Trajano](https://github.com/DougTrajano) that builds
on `Skills`, was the first to offer skill-scoped file tools. It also runs a skill's
scripts through sandboxed executors and loads skill libraries from Git and S3.
For a library kept elsewhere, you can also sync it to a directory in the
workspace and point `Skills` at that directory.

## Compatibility with existing skill libraries

The portable `name`, `description`, and Markdown instructions are supported.
`name` may be omitted and derived from the directory.

The following behavioral fields are accepted for compatibility, but their
behavior is not implemented:

```text
agent, allowed-tools, argument-hint, arguments, context, dependencies,
disallowed-tools, effort, hooks, model, paths, shell, tools
```

If a selected skill uses any of these fields, the run emits one aggregated
`UserWarning` at its start, and `load` returns the same message in the catalog's
`advice`. Fields such as `license`, `compatibility`, and `metadata` are
accepted without changing runtime behavior. Other unknown, non-behavioral fields
are also accepted.

`when_to_use` is not one of them: its text is appended to the skill's
description in the model's catalog, so the model sees when to load the skill.
Multiline values keep their line breaks, with continuation lines indented
inside the catalog entry. Write the whole trigger clause, since it's appended
as written:

```markdown
---
name: review
description: Review a pull request.
when_to_use: Use when the user asks for a review or a second opinion on a diff.
---
```

To keep a skill's tools hidden until the skill is loaded, define that skill as
an [on-demand capability with its tools](../capabilities/on-demand.md#hide-tools-until-loaded)
instead: `Skills` delivers instructions only. Such a capability sits alongside
`Skills` on the same agent: both appear in one catalog, and the model loads
either with the `load_capability` tool. A capability `id` that matches a skill
name `Skills` exposes to the model fails the run, so leave that skill out of
the library or out of `include`, or pass its name in `exclude`.

## Invoke a skill yourself

The model decides when to load a skill. A host that also lets a person invoke a
skill, such as a `/code-review src/app.py` command in a terminal client, reads
the same catalog with `load` and renders the skill as a prompt:

```python {test="skip - needs a code-review skill in .agents/skills"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import Skills

skills = Skills('.agents/skills')
agent = Agent('{{ anthropic:large }}', capabilities=[LocalWorkspace('.'), skills])


async def main():
    catalog = await skills.load(LocalWorkspaceBackend('.'))
    review = next(skill for skill in catalog.skills if skill.name == 'code-review')
    result = await agent.run(review.render('src/app.py'))
    print(result.output)
```

`load` reads the libraries as a run would, without emitting warnings. Each
entry in the catalog's `skipped` is a `SkippedSkill` with the `path` left out,
a `reason`, and the `message` a run would warn with, for the host to show:

| `reason` | Left out |
|---|---|
| `'invalid'` | A `SKILL.md` with malformed frontmatter, invalid UTF-8, or an invalid or mismatched name, or past [`Coder`](coder.md)'s bundled-discovery limits (or the rest of a library past them) |
| `'duplicate_name'` | A `SKILL.md` named like a skill found earlier, with `duplicate_names='keep_first'`, or one below `'operator'` authority named like a skill at `'operator'` |
| `'not_a_directory'` | A library path that is a file, unless `missing_directories='error'` |
| `'skill_package'` | A library path that holds a `SKILL.md` itself, unless `missing_directories='error'` |
| `'unreadable'` | A skill directory or `SKILL.md` the workspace raises `PermissionError` for, or such a library directory, such as a local one without permission (the library unless `missing_directories='error'`) |
| `'flagged'` | A skill whose description, `when_to_use` or body the `scanner` flagged; see [Scan skills before loading them](#scan-skills-before-loading-them) |

A skipped library path leaves out every skill it holds, so `SkippedSkill`
covers library paths as well as single `SKILL.md` files.

The catalog's `advice` holds the other messages a run warns with, about skills
that did load: descriptions over the 1,024-character limit, and frontmatter
fields whose behavior isn't implemented. A host that hides warnings, such as a
terminal client, can show them instead.

Each `SkillDefinition` has the skill's `name`, `description`, `when_to_use`,
`body`, `path`, `directory`, `in_run_workspace`, `model_invocable`, and
`user_invocable`. The
catalog includes skills with `disable-model-invocation: true`
(`model_invocable` is `False`), which a run leaves out of the model's catalog,
so a host can offer them as commands only. `Skills` doesn't offer commands
itself, so `user_invocable` is for the host to check before it offers one.

`render(arguments)` returns what loading the skill returns, with every
`$ARGUMENTS` in the body replaced by `arguments`. A body without `$ARGUMENTS`
gets `ARGUMENTS: <arguments>` appended. Other placeholders, such as Claude
Code's indexed `$0` or `$ARGUMENTS[0]`, are left unchanged, and do not count as
`$ARGUMENTS`. `render()` without arguments returns the instructions the model
gets when it loads the skill, including leaving the directory out for a skill
read from `workspace=` (`in_run_workspace` is `False`).

A prompt speaks as the user, so check that the skill may before sending it as one.
`await skill_source(workspace, review.path)` returns the
[`WorkspaceSource`][pydantic_ai.messages.WorkspaceSource] `Skills` gives the skill's file in a run, where
`workspace` is the [`Workspace`][pydantic_ai.workspaces.Workspace] the skill was
read from. When its `authority` is below `'operator'`, such as for a skill in a
cloned repository, send the text with that source in a
[capability part](../capabilities/custom.md#capability-parts) instead, so
the model gets it as data. The source covers the file only: for a library you
lowered with `with_authority('none')`, use `source.lowered('none')`.

## Use an agent spec

`Skills` works with Pydantic AI's [YAML and JSON agent specs](../agent-spec.md):

```yaml
model: {{ anthropic:large }}
capabilities:
  - Skills:
      directories: .agents/skills
      include:
        - code-review
        - release-notes
```

Register `Skills` when loading the spec:

```python {test="skip - loads agent.yaml from disk"}
from pydantic_ai import Agent
from pydantic_ai_harness import Skills

agent = Agent.from_file('agent.yaml', custom_capability_types=[Skills])
```

The `skills` extra installs PyYAML. It parses `SKILL.md` frontmatter and YAML
agent specs.

## Scan skills before loading them

Skills an agent wrote, or that came from a third party, can carry instructions that take effect in a later session. Pass an [`ArtifactScanner`](artifact-scanning.md) to check each skill's description, `when_to_use` and body for prompt injection, credential exfiltration, HTML comments, and invisible characters before it is offered:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import ArtifactScanner, Skills

agent = Agent(
    capabilities=[
        LocalWorkspace('.'),
        Skills('.agents/skills', scanner=ArtifactScanner()),
    ],
)
```

A flagged skill is left out of the catalog with a `UserWarning`, and a zero-duration `artifact_scan flagged` span. `Skills.load()` reports it as a `SkippedSkill` with `reason='flagged'` and the findings in `scan`. Bundled files are scanned only when the model reads them with `read_files=True`. The scanner belongs to the `Skills` it is passed to, so when two combine, a vetted library can go unscanned while an agent-written one is scanned.

## Configuration

```python {test="skip - signature listing with defaults, not a complete call" lint="skip"}
Skills(
    directories: str | Path | Sequence[str | Path],
    *,
    include: Collection[str] | None = None,
    exclude: Collection[str] | None = None,
    missing_directories: Literal['error', 'skip'] = 'skip',
    duplicate_names: Literal['error', 'keep_first'] = 'error',
    unknown_names: Literal['error', 'skip'] = 'error',
    workspace: WorkspaceBackend | None = None,
    scanner: ArtifactScanner | None = None,
    read_files: bool = False,
)
```

Pass at least one library directory, not the path of an individual skill
package. `missing_directories`, `duplicate_names`, and `unknown_names` decide
whether a missing library, a duplicate skill name, or an unknown `include` or
`exclude` name fails the run at its start.

Two `Skills` on one agent combine into one catalog.

## Telemetry

`Skills` emits no spans of its own, apart from the scan decision below. It reads skill libraries through the run's workspace at the start of a run, and the model's `load_capability` and file reads are ordinary tool calls in core's tool spans. Each skill offered in `pydantic_ai.capabilities` on the run's `invoke_agent` span records `content_hash` (a 16-character SHA-256 hex digest of its catalog description and Markdown body) and `line_count` (the number of lines in its Markdown body) alongside `defer_loading` and `active`, whether or not the run captures content; the skill's `id` is recorded only when `include_content=True`. When a skill below `'operator'` authority is loaded with `load_skill`, its `execute_tool` span records `pydantic_ai.skills.content_hash` and `pydantic_ai.skills.line_count`.

With an `ArtifactScanner`, each flagged skill adds a zero-duration `artifact_scan flagged` span with `pydantic_ai.skills.artifact_scan.*` attributes (see [Artifact Scanning](artifact-scanning.md)), plus `pydantic_ai.capability.id` and `pydantic_ai.capability.namespace` (`skills`). A skill the scan keeps out of the run is recorded with the action `skipped` when the run reads its libraries, which is before the run's `invoke_agent` span opens, so the record sits outside that span. A bundled file withheld from `read_skill_file` is recorded with `withheld`. The matched text is recorded only when the run captures content. A skill that is skipped or flagged is also reported once at the start of the run as a `UserWarning`.

## Further reading

- [Agent Skills specification](https://agentskills.io/specification)
- [Adding skills support to an agent](https://agentskills.io/client-implementation/adding-skills-support)
- [Pydantic AI workspaces](../workspace.md)
- [Pydantic AI capabilities overview](../capabilities/overview.md)
- For instructions or tools defined in Python rather than a `SKILL.md` package, use core [`Capability`](../capabilities/overview.md) with `defer_loading=True`.

## API reference

::: pydantic_ai_harness.skills.Skills

::: pydantic_ai_harness.skills.SkillDefinition

::: pydantic_ai_harness.skills.SkillCatalog

::: pydantic_ai_harness.skills.SkippedSkill

::: pydantic_ai_harness.skills.skill_source
