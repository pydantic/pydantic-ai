"""Default guidance for autonomous software work."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

from pydantic_ai.messages import Authority, InstructionPart
from pydantic_ai.models import AbstractModel, Model
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import AgentDepsT, RunContext

if TYPE_CHECKING:
    from pydantic_ai.workspaces import Workspace
    from pydantic_ai_harness.repo_context import RepoContext

Autonomy = Literal['low', 'medium', 'high', 'max']
"""How far `Coder` works on its own before it checks in with the user."""

_AUTONOMY: dict[Autonomy, str] = {
    'low': 'Propose a plan and wait for approval before editing.',
    'medium': 'Work until done; ask when a choice really matters.',
    'high': 'Work until done. Ask only for credentials, approvals, or real ambiguity.',
    'max': 'Work fully autonomously; nobody will answer questions. Choose sensible defaults and finish.',
}

_DELEGATED = 'You are running a delegated task. Choose sensible defaults and finish.'
"""Replaces the autonomy sentence in a delegate. The parent already chose the task, so a plan-and-wait level would
leave it idle. It does not say whether anyone can answer: `ask_parent`, when the run has it, says when to ask."""

_INTRO = "You are a software engineering agent. Match the surrounding code's style, structure, and imports."

_READING = (
    'Read files with `read_file`, not batched `cat`. '
    "Save effort on repeated work, not on understanding the task. Don't re-read files that haven't changed."
)

_REPO_FILES = "Instruction files ({names}) for the project, if any, are already in your context; don't search for them."
"""Only when the bundled `RepoContext` autoloads instruction files."""

_NESTED_REPO_FILES = (
    "A subdirectory's instruction files are added to your context "
    'the first time you read, list, write or edit something in it.'
)
"""Only when that `RepoContext` inlines nested files (`nested_traversal` and `nested_inject='contents'`)."""

_REPO_FILES_NOT_LOADED = (
    "At this workspace's authority, {files} aren't loaded as instructions, "
    "so they aren't in your context as instructions, whatever the guidance above says."
)
"""Appended below `'operator'` workspace authority, where `RepoContext` withholds the files or sends them as data."""

_REPO_FILES_SOME_LOADED = (
    'Per-path authority in this workspace can keep {files} from being loaded as instructions; '
    'only those that were loaded are in your context as instructions.'
)
"""Appended at `'operator'` authority when a `path_authority` zone is lower, which may withhold a file or send it as
data."""

_DELEGATION = (
    "Don't spawn sub-agents with `{tool_name}` unless the user or AGENTS.md asks, "
    'whatever other instructions say about delegating.'
)
"""Overrides the instruction a `DelegationTasks` owner adds, which tells the model to delegate when it
saves context. A delegate starts from a fresh context and re-explores the project, so unrequested
delegation multiplies tool calls and cost. Sent only to models whose profile sets `delegates_unprompted`: other
models don't delegate unasked, and keep the `DelegationTasks` guidance as it is."""

_DELEGATION_USER_ONLY = (
    "At this workspace's authority, AGENTS.md isn't loaded as instructions, so it can't ask you to spawn sub-agents "
    'with `{tool_name}`: only the user can.'
)
"""Appended after `_DELEGATION` below `'operator'` workspace authority, where `RepoContext` withholds `AGENTS.md` or
sends it as data."""

_TARGETS = 'Measure results against any numeric target the task states.'
"""Wherever the agent decides on its own when the work is good enough: `'high'`, `'max'`, and every delegate."""

_CLEANUP = 'Leave only the requested change; delete your scratch files.'
"""At `'max'` only: nobody reviews the workspace before the result is used."""

BENCHMARK_INSTRUCTIONS = (
    'Deliverables may be used outside this workspace, where only the files you were asked to produce are present. '
    'Make them self-contained, with no reliance on other workspace files, caches, or data you did not include, '
    'and check that they still work when run from a clean directory. '
    'Make sure your solution uses every field the provided data supplies unless the task says to ignore it.'
)
"""Added by `BenchmarkInstructions`: a verifier grades only the requested files, in a clean directory,
and benchmark data is built so that every field matters."""

_CONFIRM = (
    'Before finishing, go through each requirement and edge case the task states and confirm each one explicitly.'
)

_EXACT = "Write checks from the task's stated behavior, not your code."
_MISREAD = (
    'If inputs seem inconsistent or goals impossible, assume you misread. '
    'Re-read, and try other interpretations before settling.'
)
_MISREAD_MAX = (
    'If inputs seem inconsistent or a criterion impossible (no feasible plan, matching item, or reachable target), '
    'assume you misread. Re-read the task and inputs, and try interpretations meeting every stated criterion '
    'before settling for a partial answer. A result that leaves a stated criterion unmet means your '
    'interpretation is likely wrong, not that the answer is "none".'
)
"""Replaces `_MISREAD` at `'max'` only: nobody can confirm a reading, so a partial answer goes unchallenged."""

_MISREAD_CLASSIFY = (
    'If inputs look inconsistent, first check whether the task or its rules classify them '
    '(for example as malformed, conflicting, or rejected) and apply that rule. '
    'Only when no rule covers them, assume you misread: re-read, and try other interpretations before settling.'
)
"""Refines `_MISREAD_MAX` for models whose profile sets `reinterprets_malformed_inputs`, at `'max'` only: they get both."""

_STRUCTURED_HANDOFF = (
    'When asked for notes or a handoff, use headed sections: each decision and why, '
    'the exact verification commands with their observed results, the remaining risk, '
    'and what was out of scope or not done.'
)
"""For models whose profile sets `omits_handoff_evidence`, at `'max'` only."""

_RUNTIME_CONSTRAINTS = (
    'When a task states constraints on where or how the code will run '
    '(a restricted or sandboxed interpreter, no dependencies, a specific Python version, pure functions, no I/O), '
    "find out what's actually allowed before writing code. Then prefer the simplest constructs that fit, "
    'and if possible check the code under those constraints.'
)
"""For models whose profile sets `ignores_stated_runtime_constraints`, at `'max'` only."""
_HEREDOC = 'Check behavior with heredocs for one-offs, not new files.'

_FINISHING = (
    'Finish long-running work before replying; poll until done or blocked. '
    'Servers the task needs may keep running; stop the rest.'
)


def _checks(*, measure: bool, cleanup: bool, misread_max: bool) -> str:
    return ' '.join(
        [
            *([_TARGETS] if measure else []),
            _CONFIRM,
            _MISREAD_MAX if misread_max else _MISREAD,
            _EXACT,
            _HEREDOC,
            *([_CLEANUP] if cleanup else []),
        ]
    )


def _compose(lead: str, *, context: Sequence[str], checks: str, suffix: str) -> str:
    return '\n\n'.join([_INTRO, lead, *context, _READING, checks, _FINISHING]) + '\n' + suffix


def _profile_says(model: AbstractModel, flag: Callable[[ModelProfile], bool]) -> bool:
    try:
        return isinstance(model, Model) and flag(model.profile)
    except NotImplementedError:
        # `FallbackModel` picks its model per request, so no one profile speaks for it.
        return False


def _model_specific(
    name: str, flag: Callable[[ModelProfile], bool], *, flagged: str
) -> Callable[[RunContext[AgentDepsT]], InstructionPart]:
    """A named block, `capability:coder_instructions:<name>`, sent only to models whose profile sets `flag`.

    Its text depends only on the model handling the request, so it changes only when a conversation moves to a model
    on the other side of the flag. It then rewrites the prefix rather than appending the change, so the new model is
    sent the instructions it would have had from the start. An appended withdrawal left Claude models delegating less
    than when the rule against it was never sent, and they repeated it to the user; an appended line can't undo what
    the earlier model already said in history either. The new model is cache-cold anyway, so the rewrite costs little.
    """

    def instruction(ctx: RunContext[AgentDepsT]) -> InstructionPart:
        return InstructionPart(flagged if _profile_says(ctx.model, flag) else '', name=name)

    return instruction


def path_authority_levels(workspace: Workspace) -> set[Authority]:
    """The levels the workspace's `path_authority` zones set.

    Decided from configuration alone: no file is looked up and no workspace method is called, since `Coder` decides
    its notes in `for_run`, before the run is authorized, where a call could provision a sandbox. A zone at another
    level than the workspace's may or may not cover an instruction file, so a note then only says what's true either
    way. The configured zones are read from the workspace's private layers: the public `lowest_authority_under` is
    async and resolves paths in the workspace, which is the call this avoids.
    """
    return {
        level
        for _, path_authority in workspace._authority_layers()  # pyright: ignore[reportPrivateUsage]
        for level in path_authority.values()
    }


def _delegation_authority(delegate_tool: str) -> Callable[[RunContext[AgentDepsT]], InstructionPart]:
    """The `capability:coder_instructions:delegation_authority` block, which qualifies the `delegation` rule.

    The rule says `AGENTS.md` can ask for delegation, but below `'operator'` workspace authority `RepoContext`
    withholds it or sends it as data. The rule stays as it is at every authority, so the cached prefix doesn't depend
    on the workspace, and this block says only the user can ask, to models that get the rule, when the run's
    workspace is below `'operator'` and no `path_authority` zone raises a path to `'operator'`. A change of authority
    between runs of a conversation, such as Pax's `/trust`, then appends the note, or its withdrawal, to the history
    (`on_change='append'`) instead of rewriting the instructions. It's empty otherwise, so the model is sent nothing
    extra.
    """
    note = _DELEGATION_USER_ONLY.format(tool_name=delegate_tool)

    def instruction(ctx: RunContext[AgentDepsT]) -> InstructionPart:
        workspace = ctx.workspace
        # A zone raised to `'operator'` can hold an `AGENTS.md` that `RepoContext` loads as instructions.
        applies = (
            workspace.authority != 'operator'
            and 'operator' not in path_authority_levels(workspace)
            and _profile_says(ctx.model, _delegates_unprompted)
        )
        return InstructionPart(note if applies else '', name='delegation_authority', on_change='append')

    return instruction


def _delegates_unprompted(profile: ModelProfile) -> bool:
    return profile.get('delegates_unprompted', False)


def model_specific_instructions(
    *, autonomy: Autonomy, delegate_tool: str | None
) -> list[Callable[[RunContext[AgentDepsT]], InstructionPart]]:
    """The blocks of `Coder`'s guidance that only some models get, each empty for the others.

    - `delegation`, with `SubAgents` only: the rule against unrequested delegation, for `delegates_unprompted`.
    - `delegation_authority`, with `SubAgents` only: for the same models, below `'operator'` workspace authority,
      that only the user can ask for delegation. Unlike the others, it appends its changes: see
      `_delegation_authority`.
    - `misread`: at `'max'`, `_MISREAD_CLASSIFY`, for `reinterprets_malformed_inputs`. It refines the `_MISREAD_MAX`
      check the shared text carries for every model.
    - `handoff`: at `'max'`, `_STRUCTURED_HANDOFF`, for `omits_handoff_evidence`.
    - `runtime_constraints`: at `'max'`, `_RUNTIME_CONSTRAINTS`, for `ignores_stated_runtime_constraints`.

    The others rewrite the prefix on a model switch (see `_model_specific`). Below `'max'`, the last three are left out
    rather than sent empty, so they don't add dynamic parts to an otherwise static instruction list.
    """
    delegation = (
        [
            _model_specific('delegation', _delegates_unprompted, flagged=_DELEGATION.format(tool_name=delegate_tool)),
            _delegation_authority(delegate_tool),
        ]
        if delegate_tool is not None
        else []
    )
    if autonomy != 'max':
        return delegation
    return [
        *delegation,
        _model_specific('misread', lambda p: p.get('reinterprets_malformed_inputs', False), flagged=_MISREAD_CLASSIFY),
        _model_specific('handoff', lambda p: p.get('omits_handoff_evidence', False), flagged=_STRUCTURED_HANDOFF),
        _model_specific(
            'runtime_constraints',
            lambda p: p.get('ignores_stated_runtime_constraints', False),
            flagged=_RUNTIME_CONSTRAINTS,
        ),
    ]


def repo_context_sentences(repo_context: RepoContext[AgentDepsT] | None) -> list[str]:
    """What the model is told about the instruction files `repo_context` loads.

    The sentence for the files already in context, when it autoloads them, and the one for a subdirectory's files,
    when it inlines them on first touch. `Coder` adds these for the `RepoContext` it bundles; a host that loads
    instruction files through its own `RepoContext` calls this for the same text. Static, so it stays in the
    cached prompt prefix.
    """
    if repo_context is None:
        return []
    return [
        *([_REPO_FILES.format(names=', '.join(repo_context.filenames))] if repo_context.autoload_instructions else []),
        *([_NESTED_REPO_FILES] if repo_context.nested_traversal and repo_context.nested_inject == 'contents' else []),
    ]


def repo_context_notes(repo_context: RepoContext[AgentDepsT] | None) -> tuple[str, str] | None:
    """What qualifies `repo_context_sentences` for a run whose workspace authority keeps instruction files out.

    The note for a run below `'operator'` authority, and the one for an `'operator'` run with a `path_authority`
    zone below it. `None` when there are no sentences to qualify. The sentences stay in the cached prefix as they
    are, and `Coder` appends the note that applies, so a change of authority between runs adds to the history
    instead of rewriting the instructions.
    """
    if repo_context is None or not (sentences := repo_context_sentences(repo_context)):
        return None
    names = ', '.join(repo_context.filenames)
    autoloaded = repo_context.autoload_instructions
    files = f'instruction files ({names})' if autoloaded else f"a subdirectory's instruction files ({names})"
    if autoloaded and len(sentences) > 1:
        files += ", including a subdirectory's,"
    return _REPO_FILES_NOT_LOADED.format(files=files), _REPO_FILES_SOME_LOADED.format(files=files)


def coder_instructions(
    *,
    autonomy: Autonomy,
    extra: str | None = None,
    repo_context: RepoContext[AgentDepsT] | None = None,
) -> tuple[str, str]:
    """The top-level guidance and the delegate guidance.

    They differ in the lead sentence. A delegate also measures numeric targets, because it decides on its
    own when the work is good enough. Non-empty `extra` is appended after a blank line.
    `repo_context` is the `RepoContext` loading the project's instruction files, if there is one: see
    `repo_context_sentences`.
    """
    is_max = autonomy == 'max'
    parent_checks = _checks(measure=autonomy in ('high', 'max'), cleanup=is_max, misread_max=is_max)
    delegate_checks = _checks(measure=True, cleanup=is_max, misread_max=is_max)
    context = repo_context_sentences(repo_context)
    suffix = '\n' + extra if extra else ''
    return (
        _compose(_AUTONOMY[autonomy], context=context, checks=parent_checks, suffix=suffix),
        _compose(_DELEGATED, context=context, checks=delegate_checks, suffix=suffix),
    )
