"""Publish the review statuses, and the `.github/` and compliance-lock gates, from trusted default-branch code."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import posixpath
import re
import secrets
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, NamedTuple, Protocol
from urllib.parse import quote, urlencode

import compliance_lock as compliance_lock_module
from pr_gates import ChangedFile, Commit, GateError, GhCli, Label, Verdict
from publish_douwebot_review import (
    APPROVAL_BODY,
    DOUWEBOT_MARKER,
    EARLIER_REVIEW_ATTRIBUTIONS,
    REVIEW_BODIES,
    REVIEW_ENGINES,
)
from publish_pr_review_checks import MARKER as PR_REVIEW_CHECKS_MARKER
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, ValidationError

ReviewGate = Literal['douwebot', 'github-dir', 'compliance', 'dispositions', 'cooldown']
Size = Literal['size: S', 'size: M', 'size: L', 'size: XL']
CommitStatus = Literal['pending', 'success', 'failure']
REVIEW_CONTEXTS: dict[ReviewGate, str] = {
    'douwebot': 'Gate: clean douwebot approval',
    'github-dir': 'Gate: .github changes by a maintainer',
    'compliance': 'Gate: compliance lock',
    'dispositions': 'Gate: review findings dispositioned',
    'cooldown': 'Gate: dependency cooldown exemption approved',
}
# The security policy and the threat model decide what counts as a vulnerability and how one is reported, so the
# `.github/` gate guards them as well.
PROTECTED_ROOT_FILES = frozenset({'SECURITY.md', 'THREAT_MODEL.md'})
PROTECTED_DESCRIPTION = '`.github/`, `SECURITY.md` or `THREAT_MODEL.md`'
# Dependabot owns the action-pin bumps in `.github/workflows/` and holds no repository permission of its own.
# Exact logins, not a `*[bot]` glob: `pydanty[bot]` builds branches out of outside text.
GITHUB_DIR_BOTS = frozenset({'dependabot[bot]'})
# uv holds every dependency to releases older than `exclude-newer`; `exclude-newer-package` sets another cutoff per
# package, or `false` to lift it. Each lets a release that is hours old into the lock.
# In a directory with both files, uv reads `uv.toml` and ignores `[tool.uv]` in `pyproject.toml`.
# Names the global cutoff apart from a package; no package name holds a space.
GLOBAL_CUTOFF = 'global exclude-newer'
COOLDOWN_PROJECT = 'pyproject.toml'
# uv installs from the lock when it is frozen, so the cutoffs it records in `[options]` apply without the other files.
COOLDOWN_LOCK = 'uv.lock'
# Each read is a request on the repository's shared API budget, and a pull request chooses how many it causes.
MAX_COOLDOWN_FILES = 50
MAX_COOLDOWN_READS = 200
# Files whose matching lines are compared at both ends (two reads each); a pull request with more needs the approval.
MAX_TEXT_COMPARES = 40
MAX_COOLDOWN_BYTES = 64 * 1024 * 1024
# The contents API lists at most this many entries of a directory.
MAX_LISTED_ENTRIES = 1000
# The lockfile of the runner script; its `[options]` table has the shape of a `uv.lock`'s.
RUNNER_LOCK = '.github/scripts/pydantic-ai-runner.lock'
COOLDOWN_FILES = frozenset({COOLDOWN_PROJECT, 'uv.toml', COOLDOWN_LOCK})
# Any other file under `.github/`, and the root `Makefile` that CI runs, that mentions the cooldown settings: any
# spelling of `exclude-newer` (a workflow flag, a `UV_EXCLUDE_NEWER*` variable, a script that rewrites a pyproject),
# and the flags and variables that make uv ignore its configuration files, `--no-config` and `--config-file`.
# The text is matched, not parsed: a tripwire for the direct spellings, not a proof.
COOLDOWN_TEXT = re.compile(r'exclude[-_]newer|no[-_]config|config[-_]file', re.IGNORECASE)
NOT_COMPARED_KEY = 'files whose lines were not compared'
TEXT_KEY = 'lines that mention the cooldown settings'
TEXT_ROOT_FILES = frozenset({'Makefile'})
# The gate's own code, tests and documentation name the settings throughout, so an edit to them would trigger itself.
GATE_FILES = frozenset(
    {'.github/scripts/review_gates.py', '.github/scripts/test_pr_gates.py', '.github/workflows/AGENTS.md'}
)
# Scripts that CI runs with `uv run --script`. An inline `[tool.uv]` block in one overrides the project's cutoffs.
# `test_every_script_with_inline_metadata_is_judged_by_the_cooldown_gate` keeps this list whole.
COOLDOWN_SCRIPTS = frozenset(
    {
        '.github/scripts/pydantic-ai-runner',
        'src/pydantic_ai_harness/scripts/gh_aw_engine_lock.py',
        'src/pydantic_ai_harness/scripts/gh_aw_engine_version.py',
    }
)
# The branch whose merge queue the gates judge.
QUEUE_BASE = 'main'
# The `before` of the push that created a branch.
NO_COMMIT = '0' * 40
# The douwebot prompt in `bots.yml` asks for this prefix on every optional finding.
OPTIONAL_FINDING_PREFIX = 'Optional:'
# Review bots by REST login. `finding_reviewer` tells the `github-actions[bot]` reviewers apart by receipt.
REVIEWER_LOGINS: dict[str, str] = {
    'chatgpt-codex-connector[bot]': 'Codex',
    'claude[bot]': 'Claude',
    'coderabbitai[bot]': 'CodeRabbit',
    'Copilot': 'Copilot',
    'cursor[bot]': 'Cursor',
    'devin-ai-integration[bot]': 'Devin',
    'github-advanced-security[bot]': 'CodeQL',
    'macroscopeapp[bot]': 'Macroscope',
    'pydanty[bot]': 'pydanty',
    'veria-ai[bot]': 'Veria',
}
# gh-aw reviews share `github-actions[bot]`; each run's receipt names its workflow.
GH_AW_REVIEWERS: dict[str, str] = {
    # Both retired, but an open PR's head can still carry their comments.
    'pydantic/pydantic-ai/pydantic-ai-pr-review': 'CI Review',
    'pydantic/pydantic-ai/pydantic-ai-ui-security-review': 'UI security review',
}
# Resolving a thread settled a finding started before this time. GitHub records no resolution time.
# Delete this baseline once no open PR has a bot thread started before it.
RESOLVED_THREADS_STARTED_BEFORE = datetime(2026, 11, 27, 2, tzinfo=UTC)
# A reply's first line in this form answers its finding; the reply can open with an attribution line.
DISPOSITION = re.compile(
    r'^(?:Fixed in (?P<sha>[0-9a-f]{7,40})\b|Tracked in #(?P<number>[1-9][0-9]{0,8})\b|(?P<declined>Declined: \S))',
    re.MULTILINE,
)


class ReviewUser(BaseModel):
    """The GitHub identity attached to a review or review comment."""

    id: int
    login: str
    type: str


class _Repository(BaseModel):
    id: int = Field(gt=0)
    full_name: str


class _Branch(Commit):
    """A pull request's head or base: its branch, its commit and the repository that holds it."""

    ref: str
    repo: _Repository


class ReviewPullRequest(BaseModel):
    """The live head, base, and labels that determine the review bar."""

    state: Literal['open', 'closed']
    merged: bool = False
    number: int
    html_url: str
    user: ReviewUser
    head: _Branch
    base: _Branch
    labels: list[Label]
    changed_files: int


class Review(BaseModel):
    """A submitted review; GitHub can move its `commit_id` after a push, but not its body's marker."""

    id: int
    user: ReviewUser
    state: Literal['APPROVED', 'CHANGES_REQUESTED', 'COMMENTED', 'DISMISSED', 'PENDING']
    commit_id: str
    body: str
    submitted_at: datetime | None


class ReviewComment(BaseModel):
    """The parent review's marker identifies the head, else `original_commit_id`; `commit_id` can move on later pushes."""

    id: int
    pull_request_review_id: int
    # REST omits it on a thread's first comment and points every reply at that comment.
    in_reply_to_id: int | None = None
    user: ReviewUser
    original_commit_id: str
    created_at: datetime
    body: str


class Push(BaseModel):
    """One update of a branch in the repository activity log, and the account that made it."""

    before: str
    after: str
    # `None` for an account GitHub has since deleted.
    actor: ReviewUser | None
    timestamp: datetime


class ReviewRun(BaseModel):
    """Trusted workflow metadata for a marked douwebot publication."""

    name: str
    path: str
    event: str
    head_sha: str
    conclusion: str | None


class ReviewJob(BaseModel):
    """A job's terminal outcome in the originating run."""

    name: str
    conclusion: str | None


class _Jobs(BaseModel):
    jobs: list[ReviewJob]


class _CommentId(BaseModel):
    databaseId: int


class _ThreadComments(BaseModel):
    nodes: list[_CommentId]


class _Thread(BaseModel):
    isResolved: bool
    comments: _ThreadComments


class _Threads(BaseModel):
    nodes: list[_Thread]


class _ThreadsPull(BaseModel):
    reviewThreads: _Threads


class _ThreadsRepository(BaseModel):
    pullRequest: _ThreadsPull


class _ThreadsData(BaseModel):
    repository: _ThreadsRepository


class _ThreadsPage(BaseModel):
    data: _ThreadsData


class _PageInfo(BaseModel):
    hasNextPage: bool


class _QueueCommit(BaseModel):
    oid: str


class _QueuedPull(BaseModel):
    number: int


class QueueEntry(BaseModel):
    """One merge queue entry: the group commit it builds, the commit it builds on, and its pull request.

    An entry the queue has not built yet has none of them.
    """

    headCommit: _QueueCommit | None
    baseCommit: _QueueCommit | None
    pullRequest: _QueuedPull | None


class VerifiedMerge(BaseModel):
    """What the verification job computed for one carried pull request: the revisions it merged, and the result."""

    base: str
    head_sha: str
    merge_base: str
    files: dict[str, str] = Field(default_factory=dict[str, str])
    error: str = ''


_VERIFIED_MERGES = TypeAdapter(dict[int, VerifiedMerge])


class MergeQueue(BaseModel):
    """What the merge queue holds for a branch, and the commit that branch points at."""

    base_head: str
    entries: list[QueueEntry]


class _Entries(BaseModel):
    nodes: list[QueueEntry]
    pageInfo: _PageInfo


class _Queue(BaseModel):
    entries: _Entries


class _QueueRef(BaseModel):
    target: _QueueCommit


class _QueueRepository(BaseModel):
    ref: _QueueRef
    mergeQueue: _Queue


class _QueueData(BaseModel):
    repository: _QueueRepository


class _QueueResponse(BaseModel):
    data: _QueueData


class _SizedFile(ChangedFile):
    additions: int = Field(ge=0)
    deletions: int = Field(ge=0)


class _SizeResult(BaseModel):
    size: Size
    score: int


class IssueEvent(BaseModel):
    """An event in a pull request's history, such as a force push, with when GitHub recorded it."""

    event: str
    created_at: datetime


class ReviewGitHub(Protocol):
    """The metadata needed by the review gates."""

    def pull_request(self) -> ReviewPullRequest: ...
    def for_pull(self, number: int) -> ReviewGitHub: ...
    def merge_queue(self, branch: str) -> MergeQueue: ...
    def expected_protected_files(self, pull: ReviewPullRequest, before: str, merge_base: str) -> dict[str, str]: ...
    def is_ancestor(self, commit: str, descendant: str) -> bool: ...
    def pulls_sharing_head(self, pull: ReviewPullRequest) -> list[int]: ...
    def changed_files(self) -> list[ChangedFile]: ...
    def file_text(self, path: str, ref: str) -> str | None: ...
    def is_symlink(self, path: str, ref: str) -> bool: ...
    def permission(self, login: str) -> str: ...
    def issue_events(self) -> list[IssueEvent]: ...
    def size(self, pull: ReviewPullRequest) -> Size: ...
    def reviews(self) -> list[Review]: ...
    def review_comments(self) -> list[ReviewComment]: ...
    def resolved_comment_ids(self) -> set[int]: ...
    def verified_review_run(self, run_id: int, head: str) -> bool: ...
    def own_commits(self, base: str, head: str, shas: set[str]) -> set[str]: ...
    def merge_base(self, base: str, head: str) -> str: ...
    def changed_between(self, base: str, head: str) -> set[str] | None: ...
    def renames_between(self, base: str, head: str) -> dict[str, str] | None: ...
    def head_pushes(self, repo: str, ref: str) -> list[Push]: ...
    def protected_files(self, sha: str) -> dict[str, str]: ...
    def issue_created_at(self, number: int) -> datetime | None: ...
    def status(self, head: str, gate: ReviewGate, state: CommitStatus, description: str, url: str) -> None: ...


def review_verdicts(
    github: ReviewGitHub,
    pull: ReviewPullRequest,
    reviews: list[Review],
    comments: list[ReviewComment],
    resolved: set[int],
    files: list[ChangedFile] | None = None,
) -> dict[ReviewGate, Verdict]:
    """Apply the `.github/` change gate and the size-dependent review bar to a live metadata snapshot."""
    return {
        'douwebot': douwebot_verdict(github, pull, reviews, comments, resolved),
        'github-dir': github_dir_change(github, pull, files),
        'compliance': compliance_lock(github, pull, reviews, files),
    }


def douwebot_verdict(
    github: ReviewGitHub,
    pull: ReviewPullRequest,
    reviews: list[Review],
    comments: list[ReviewComment],
    resolved: set[int],
) -> Verdict:
    """Apply the size-dependent review bar: the size label checks, then the clean douwebot approval."""
    verdict = Verdict()
    size = github.size(pull)
    size_labels = {label.name for label in pull.labels if label.name.startswith('size:')}
    if not size_labels:
        # The status description keeps only 140 characters, so the next step must fit in them.
        next_step = (
            'PR Bots labels a PR whose author has write access, or with `trusted:ci-run`.'
            if pull.head.repo.id == pull.base.repo.id
            else 'PR Bots skips fork PRs. A maintainer recreates the change as a same-repository PR.'
        )
        verdict.failures.append(f'No size label (computed `{size}`): {next_step}')
        return verdict
    if size_labels != {size}:
        verdict.failures.append(f'Expected exactly the recomputed `{size}` label; found {sorted(size_labels)!r}.')
        return verdict
    if size == 'size: S':
        verdict.summary.append('Size S: automated review enforcement is skipped; the manual merge bar still applies.')
        return verdict
    return douwebot_approval(github, pull, reviews, comments, resolved)


def is_protected(path: str) -> bool:
    """Whether only a maintainer may change `path`."""
    return path.startswith('.github/') or path in PROTECTED_ROOT_FILES


def protected_paths(files: list[ChangedFile]) -> set[str]:
    """The protected paths that `files` change, a rename's old path included."""
    return {
        path
        for file in files
        for path in (file.filename, file.previous_filename)
        if path is not None and is_protected(path)
    }


def github_dir_change(github: ReviewGitHub, pull: ReviewPullRequest, files: list[ChangedFile] | None = None) -> Verdict:
    """Files under `.github/` run with the repository's credentials, so only a maintainer may change them.

    The same holds for `PROTECTED_ROOT_FILES`, which define the security boundary. A pull request runs its own copy
    of `protect-github-dir.yml`, which a fork can edit; this verdict comes from default-branch code. It judges the
    author, then every account that pushed a change the head still carries. Resolved permission is the trust signal:
    an app pushes branches into this repository without holding write access, and `author_association` misreports
    private org members. `files` is the pull request's changed files when the caller has already read them.
    """
    protected = sorted(protected_paths(github.changed_files() if files is None else files))
    if not protected:
        return Verdict(summary=[f'No file in {PROTECTED_DESCRIPTION} changed.'])
    author = pull.user
    if not may_change_github_dir(github, author):
        return Verdict(
            failures=[f'Only a maintainer may change {PROTECTED_DESCRIPTION}; this PR changes {", ".join(protected)}.']
        )
    if failures := github_dir_push_failures(github, pull, protected):
        return Verdict(failures=failures)
    return Verdict(
        summary=[f'@{author.login} and every account that pushed these changes may change {PROTECTED_DESCRIPTION}.']
    )


def may_change_github_dir(github: ReviewGitHub, user: ReviewUser | None) -> bool:
    """A person with write access, or an allowlisted bot."""
    return user is not None and (
        user.login in GITHUB_DIR_BOTS or (user.type == 'User' and _has_write_access(github, user.login))
    )


def github_dir_push_failures(github: ReviewGitHub, pull: ReviewPullRequest, protected: list[str]) -> list[str]:
    """Name each account that may not change `protected` and pushed a change to it that the head still carries."""
    permitted = {pull.user.login: True}

    def forbidden(login: str, actor: ReviewUser | None) -> bool:
        if login not in permitted:
            permitted[login] = may_change_github_dir(github, actor)
        return not permitted[login]

    pushed = head_pushers(github, pull, protected, github.protected_files, forbidden)
    if pushed is None:
        return ['The repository activity log does not trace this branch back to its base, so its pushers are unknown.']
    return [
        f'Only a maintainer may change {PROTECTED_DESCRIPTION}; @{login} pushed {", ".join(sorted(paths))}.'
        for login, paths in sorted(pushed.items())
        if paths
    ]


def head_pushers(
    github: ReviewGitHub,
    pull: ReviewPullRequest,
    paths: list[str],
    read: Callable[[str], dict[str, str]],
    counted: Callable[[str, ReviewUser | None], bool],
    unchanged: Callable[[str, str], bool] | None = None,
) -> dict[str, dict[str, datetime]] | None:
    """Map each counted account to the `paths` it pushed a change to that the head still carries, with the time of its newest such push; `None` if untraceable.

    `read` maps a commit to a comparable state per path. The repository activity log names the account behind each
    update of the branch, by `git push` or through the API, while a commit's author and committer are whatever its
    creator wrote. The walk follows each update's `before` back from the head to the update that created the branch,
    or to a commit on the base branch. A push counts for a path only when it changed the path's state and the head
    still differs from the state before that push. A merge of the base branch that changes only other paths, or a
    push a later push reverts, does not count; a merge that combines the base branch's change to a path with the pull
    request's own change to it does. `counted` selects which accounts to record. `unchanged` says that two commits hold
    the same state, so reading them can be skipped.
    """
    head = pull.head.sha
    states: dict[str, dict[str, str]] = {}
    pushed: dict[str, dict[str, datetime]] = {}
    expected = head
    for push in github.head_pushes(pull.head.repo.full_name, pull.head.ref):
        # Updates after the evaluated head, and those of an earlier branch with the same name, lead elsewhere.
        if push.after != expected:
            continue
        login = push.actor.login if push.actor else 'ghost'
        if counted(login, push.actor):
            before = github.merge_base(pull.base.sha, push.after) if push.before == NO_COMMIT else push.before
            if unchanged and before not in states and push.after in states and unchanged(before, push.after):
                states[before] = states[push.after]
            for sha in (head, push.after, before):
                if sha not in states:
                    states[sha] = read(sha)
            old, new, now = states[before], states[push.after], states[head]
            changed = pushed.setdefault(login, {})
            for path in paths:
                if old.get(path) != new.get(path) and old.get(path) != now.get(path):
                    changed[path] = max(push.timestamp, changed.get(path, push.timestamp))
        if push.before == NO_COMMIT:
            break
        expected = push.before
    else:
        if github.merge_base(pull.base.sha, expected) != expected:
            return None
    return pushed


_NAME_SEPARATORS = re.compile(r'[-_.]+')
_NORMALIZED_NAME = re.compile(r'[a-z0-9-]+')


def _package_name(name: str) -> str:
    """The name uv keys a package by (PEP 503): `termflow_md` and `Termflow.MD` are `termflow-md`."""
    normalized = _NAME_SEPARATORS.sub('-', name).lower()
    # A name uv rejects is quoted, so it never equals a key that names a table's own cutoff.
    return normalized if _NORMALIZED_NAME.fullmatch(normalized) else json.dumps(normalized)


def _accepted_cutoff(value: object) -> object:
    """A cutoff in a form uv accepts: a bool, a string, a date or a datetime.

    uv rejects any other type (a number, a list, a table) and drops the whole `[tool.uv]` table, so such a
    value stays as a spelling `_later` cannot order and counts as later. Without this a lax parse reads `0`
    as `False` and `2` as a datetime, and changing `false` to `0` passes the gate.
    """
    if value is None or isinstance(value, (bool, str, date, datetime)):
        return value
    return f'unreadable {json.dumps(value, sort_keys=True, default=str)}'


Cutoff = Annotated[bool | datetime | date | str, BeforeValidator(_accepted_cutoff)]


class _Cutoffs(BaseModel):
    """The `exclude-newer` keys that the global table, an index entry and a lockfile's options share."""

    model_config = ConfigDict(extra='allow')

    exclude_newer: Cutoff | None = Field(default=None, alias='exclude-newer')
    exclude_newer_package: dict[str, Cutoff] = Field(default_factory=dict[str, Cutoff], alias='exclude-newer-package')


class _UvIndex(_Cutoffs):
    """The cutoffs of one `[[tool.uv.index]]` entry, which replace the global cutoff for packages from that index."""

    name: str | None = None
    url: str | None = None


class _Source(BaseModel):
    """One `[tool.uv.sources]` entry. Registry (`index`) and workspace sources leave all three fields empty."""

    model_config = ConfigDict(extra='allow')

    git: str | None = None
    url: str | None = None
    path: str | None = None

    def outside_registry(self, directory: str) -> bool:
        """Whether the package comes from a git repository, a URL or a path outside the repository, not an index."""
        if self.git is not None or self.url is not None:
            return True
        if self.path is None:
            return False
        resolved = posixpath.normpath(posixpath.join(directory, self.path))
        return resolved.startswith('..') or posixpath.isabs(resolved)


class _Uv(_Cutoffs):
    """The `[tool.uv]` keys that set a dependency cooldown. A value is a timestamp, a duration or `false`."""

    index: list[_UvIndex] = Field(default_factory=list[_UvIndex])
    pip: _Cutoffs = Field(default_factory=_Cutoffs)
    sources: dict[str, _Source | list[_Source]] = Field(default_factory=dict[str, _Source | list[_Source]])

    def cutoffs(self, directory: str = '.') -> dict[str, Cutoff]:
        """Every cutoff set, by key, and each package source that skips the registry's cooldown.

        The cutoffs are the global one, each package's, and those of the `pip` table and of each index. A git, URL or
        out-of-repository path source takes its package from where no cutoff applies, so it is judged like an
        exemption: `directory` is where the file sits, which relative paths start from.
        """
        found: dict[str, Cutoff] = {_package_name(name): cutoff for name, cutoff in self.exclude_newer_package.items()}
        for package, source in self.sources.items():
            external = [
                entry.model_dump(mode='json', exclude_none=True)
                for entry in (source if isinstance(source, list) else [source])
                if entry.outside_registry(directory)
            ]
            if external:
                found[f'source {_package_name(package)}'] = json.dumps(external, sort_keys=True)
        if self.exclude_newer is not None:
            found[GLOBAL_CUTOFF] = self.exclude_newer
        if self.pip.exclude_newer is not None:
            found[f'pip {GLOBAL_CUTOFF}'] = self.pip.exclude_newer
        found |= {
            f'pip package {_package_name(package)}': cutoff
            for package, cutoff in self.pip.exclude_newer_package.items()
        }
        for entry in self.index:
            where = f'index {json.dumps(entry.name or entry.url)}'
            if entry.exclude_newer is not None:
                found[f'{where} {GLOBAL_CUTOFF}'] = entry.exclude_newer
            found |= {
                f'{where} package {_package_name(package)}': cutoff
                for package, cutoff in entry.exclude_newer_package.items()
            }
        return found


class _UvTool(BaseModel):
    uv: _Uv | None = None


class _Workspace(BaseModel):
    members: list[str] = Field(default_factory=list[str])
    exclude: list[str] = Field(default_factory=list[str])


class _WorkspaceUv(BaseModel):
    workspace: _Workspace | None = None


class _WorkspaceTool(BaseModel):
    uv: _WorkspaceUv = Field(default_factory=_WorkspaceUv)


class _WorkspaceProject(BaseModel):
    tool: _WorkspaceTool = Field(default_factory=_WorkspaceTool)


class _Pyproject(BaseModel):
    tool: _UvTool = Field(default_factory=_UvTool)


class _LockOptions(_Cutoffs):
    """The cutoffs a lockfile resolved with. A relative cutoff is `exclude-newer-span`; its `exclude-newer` is a dummy."""

    exclude_newer_span: str | None = Field(default=None, validation_alias='exclude-newer-span')


class _Lock(BaseModel):
    options: _LockOptions = Field(default_factory=_LockOptions)


_ISO_DURATION = re.compile(r'P(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?')
# uv takes a friendly duration in lower case only, from the largest unit to the smallest, each unit at most once.
_FRIENDLY_DURATION = re.compile(r'(?:\d+\s*[a-z]+\s*)+')
_FRIENDLY_PART = re.compile(r'(\d+)\s*([a-z]+)')
_DURATION_UNITS = {
    **dict.fromkeys(('w', 'wk', 'wks', 'week', 'weeks'), (0, timedelta(weeks=1))),
    **dict.fromkeys(('d', 'day', 'days'), (1, timedelta(days=1))),
    **dict.fromkeys(('h', 'hr', 'hrs', 'hour', 'hours'), (2, timedelta(hours=1))),
    **dict.fromkeys(('m', 'min', 'mins', 'minute', 'minutes'), (3, timedelta(minutes=1))),
    **dict.fromkeys(('s', 'sec', 'secs', 'second', 'seconds'), (4, timedelta(seconds=1))),
}


def _duration(cutoff: Cutoff) -> timedelta | None:
    """The length of a relative cutoff such as `7 days` or `P7D`; `None` for anything else, a spelling uv rejects included.

    uv ignores the whole `[tool.uv]` table of a file with a value it rejects, so such a value must never order as a duration.
    """
    if not isinstance(cutoff, str):
        return None
    try:
        if (iso := _ISO_DURATION.fullmatch(cutoff.upper())) and any(iso.groups()) and not cutoff.upper().endswith('T'):
            weeks, days, hours, minutes, seconds = (int(part or 0) for part in iso.groups())
            return timedelta(weeks=weeks, days=days, hours=hours, minutes=minutes, seconds=seconds)
        if _FRIENDLY_DURATION.fullmatch(cutoff):
            parts = [(int(count), _DURATION_UNITS.get(unit)) for count, unit in _FRIENDLY_PART.findall(cutoff)]
            ranks = [unit[0] for _, unit in parts if unit]
            if len(ranks) == len(parts) and ranks == sorted(set(ranks)):
                return sum((count * unit[1] for count, unit in parts if unit), timedelta())
    except (OverflowError, ValueError):
        # A count no duration can hold orders against nothing, so the caller treats the cutoff as later.
        return None
    return None


_DATE = re.compile(r'\d{4}-\d{2}-\d{2}')
_TIMESTAMP = re.compile(r'\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:\d{2})?')


def _instant(cutoff: Cutoff, *, latest: bool = True) -> datetime | None:
    """The moment an absolute cutoff names; `None` for anything else.

    uv reads a bare date in the machine's time zone and counts it through that day: the end of the day is 12:00 UTC the
    next day in UTC-12, and 10:00 UTC the same day in UTC+14. A caller that must not order a date later than it may be
    takes the earliest, and one that must not order it earlier takes the latest, which is the default.
    """
    if isinstance(cutoff, bool):
        return None
    if isinstance(cutoff, str):
        # Python reads spellings uv rejects, such as an ISO week date, so only the plain forms are read.
        try:
            if _DATE.fullmatch(cutoff):
                cutoff = date.fromisoformat(cutoff)
            elif _TIMESTAMP.fullmatch(cutoff):
                cutoff = datetime.fromisoformat(cutoff)
            else:
                return None
        except ValueError:
            return None
    if not isinstance(cutoff, datetime):
        try:
            return datetime(cutoff.year, cutoff.month, cutoff.day, tzinfo=UTC) + (
                timedelta(days=1, hours=12) if latest else timedelta(hours=10)
            )
        except OverflowError:
            # The last days of year 9999 order against nothing, so the caller treats the cutoff as later.
            return None
    # A timestamp without an offset is read in the machine's time zone, so it orders against nothing.
    return cutoff if cutoff.tzinfo else None


def _later(old: Cutoff, new: Cutoff) -> bool:
    """Whether cutoff `new` may admit a release that `old` held back. Cutoffs that cannot be ordered count as later."""
    if new == old:
        return False
    if old is False:
        # Already exempt: only a value uv rejects (it then drops the whole table) widens it.
        return new is not False and _instant(new) is None and _duration(new) is None
    if new is False:
        return True
    if (old_at := _instant(old, latest=False)) is not None and (new_at := _instant(new)) is not None:
        return new_at > old_at
    if (old_for := _duration(old)) is not None and (new_for := _duration(new)) is not None:
        return new_for < old_for
    return True


class _UnreadableCooldown(GateError):
    """A cooldown file that does not parse; `digest` tells two unparseable texts apart."""

    def __init__(self, message: str, digest: str) -> None:
        super().__init__(message)
        self.digest = digest


def _script_metadata(text: str) -> str | None:
    """The TOML of a script's inline metadata block; `None`: it has none. A second block is an error, as it is for uv.

    Like uv, find each `# /// script` line and read the comment lines that follow it up to the last `# ///` among them.
    Another block type before it does not hide it. One pass, so a long text of repeated headers costs linear time.
    """
    # uv reads a script with CRLF line endings.
    lines = text.replace('\r\n', '\n').split('\n')
    blocks: list[list[str]] = []
    at = 0
    while at < len(lines):
        if lines[at] != '# /// script':
            at += 1
            continue
        closing = None
        after = at + 1
        while after < len(lines) and (lines[after] == '#' or lines[after].startswith('# ')):
            if lines[after] == '# ///':
                closing = after
            after += 1
        if closing is None:
            at = after
            continue
        blocks.append(lines[at + 1 : closing])
        at = closing + 1
    if len(blocks) > 1:
        raise ValueError('more than one inline script metadata block')
    return ''.join((line[2:] if line.startswith('# ') else line[1:]) + '\n' for line in blocks[0]) if blocks else None


def _uv_config(path: str, text: str) -> _Uv | None:
    """The cooldown keys of a `pyproject.toml`, `uv.toml`, lockfile or script. `None`: a `pyproject.toml` with no `[tool.uv]`.

    An unreadable file raises.
    """
    try:
        name = PurePosixPath(path).name
        if path in COOLDOWN_SCRIPTS:
            metadata = _script_metadata(text)
            return (_Pyproject.model_validate(tomllib.loads(metadata)).tool.uv if metadata else None) or _Uv()
        document = tomllib.loads(text)
        if name == 'uv.toml':
            return _Uv.model_validate(document)
        if _is_lock(path):
            options = _Lock.model_validate(document).options
            return _Uv.model_validate(
                {
                    'exclude-newer': options.exclude_newer_span or options.exclude_newer,
                    'exclude-newer-package': options.exclude_newer_package,
                }
            )
        return _Pyproject.model_validate(document).tool.uv
    except ValueError as error:
        raise _UnreadableCooldown(
            f'Cannot read the dependency cooldown keys of {path}: {type(error).__name__}.',
            hashlib.sha256(text.encode()).hexdigest(),
        ) from error


def widened_exemptions(before: dict[str, Cutoff], after: dict[str, Cutoff]) -> list[str]:
    """What `after` adds to or widens in `before`: a new entry or a later cutoff of a package or an index, and the global cutoff.

    Removing the global cutoff widens it. Removing an entry, or moving a cutoff earlier, does not.
    """
    names = [
        key
        for key, cutoff in sorted(after.items())
        if key != GLOBAL_CUTOFF and (key not in before or _later(before[key], cutoff))
    ]
    if GLOBAL_CUTOFF in before and (GLOBAL_CUTOFF not in after or _later(before[GLOBAL_CUTOFF], after[GLOBAL_CUTOFF])):
        names.insert(0, GLOBAL_CUTOFF)
    return names


class _CooldownReads(Protocol):
    def file_text(self, path: str, ref: str) -> str | None: ...
    def renames(self, base: str, head: str) -> dict[str, str] | None: ...
    def merge_base(self, base: str, head: str) -> str: ...
    def is_symlink(self, path: str, ref: str) -> bool: ...
    def regular_files(self, ref: str) -> frozenset[str]: ...


@dataclass
class _CachedReads:
    """The reads of one evaluation, each made once: the same path at the same commit is probed from several places.

    A pull request chooses how many files and commits the gate reads, and every read is a request on the repository's
    shared API budget, so the reads and the text kept are capped.
    """

    github: ReviewGitHub
    texts: dict[tuple[str, str], str | None] = field(default_factory=dict[tuple[str, str], str | None])
    bases: dict[tuple[str, str], str] = field(default_factory=dict[tuple[str, str], str])
    moves: dict[tuple[str, str], dict[str, str] | None] = field(
        default_factory=dict[tuple[str, str], dict[str, str] | None]
    )
    links: dict[tuple[str, str], bool] = field(default_factory=dict[tuple[str, str], bool])
    regular: dict[str, frozenset[str]] = field(default_factory=dict[str, frozenset[str]])
    size: int = 0

    def _spend(self) -> None:
        if len(self.texts) + len(self.moves) + len(self.links) + len(self.regular) >= MAX_COOLDOWN_READS:
            raise GateError(f'The cooldown gate reads more than {MAX_COOLDOWN_READS} files of this branch.')

    def is_symlink(self, path: str, ref: str) -> bool:
        if (path, ref) not in self.links:
            self._spend()
            self.links[path, ref] = self.github.is_symlink(path, ref)
        return self.links[path, ref]

    def regular_files(self, ref: str) -> frozenset[str]:
        """The `.github/` files that are regular files at `ref`, not symbolic links, from one read of its tree."""
        if ref not in self.regular:
            self._spend()
            self.regular[ref] = frozenset(
                path for path, mode in self.github.protected_files(ref).items() if mode.startswith('100')
            )
        return self.regular[ref]

    def file_text(self, path: str, ref: str) -> str | None:
        if (path, ref) not in self.texts:
            self._spend()
            text = self.github.file_text(path, ref)
            self.size += len(text or '')
            if self.size > MAX_COOLDOWN_BYTES:
                raise GateError(f'The cooldown files of this branch exceed {MAX_COOLDOWN_BYTES // 2**20} MiB.')
            self.texts[path, ref] = text
        return self.texts[path, ref]

    def merge_base(self, base: str, head: str) -> str:
        if (base, head) not in self.bases:
            self.bases[base, head] = self.github.merge_base(base, head)
        return self.bases[base, head]

    def renames(self, base: str, head: str) -> dict[str, str] | None:
        """The path each file renamed between two commits had at `base`, by its path at `head`; `None`: not known."""
        if (base, head) not in self.moves:
            self._spend()
            self.moves[base, head] = self.github.renames_between(base, head)
        return self.moves[base, head]


def _cooldown_text(github: _CooldownReads, path: str, ref: str) -> str | None:
    """A cooldown file's text; a file that is not UTF-8 is unreadable, and its raw bytes tell it from another."""
    try:
        return github.file_text(path, ref)
    except UnicodeDecodeError as error:
        raise _UnreadableCooldown(
            f'Cannot read the dependency cooldown keys of {path}: UnicodeDecodeError.',
            hashlib.sha256(error.object).hexdigest(),
        ) from error


def _own_source(path: str) -> bool:
    """Whether `path` sets cutoffs by itself, not for the directory it is in: a lockfile or a script."""
    return _is_lock(path) or path in COOLDOWN_SCRIPTS


def _is_lock(path: str) -> bool:
    return PurePosixPath(path).name == COOLDOWN_LOCK or path == RUNNER_LOCK


def _listed(parts: tuple[str, ...], patterns: list[str]) -> bool:
    """Whether a workspace's `members` or `exclude` globs name the directory `parts`. A `**` glob is not read."""
    return any(
        '**' not in (segments := PurePosixPath(pattern).parts)
        and len(segments) == len(parts)
        and all(fnmatch.fnmatchcase(part, segment) for part, segment in zip(parts, segments, strict=True))
        for pattern in patterns
    )


def _workspace_root(github: _CooldownReads, directory: str, ref: str) -> str | None:
    """The workspace root that the project in `directory` is a member of at `ref`; `None`: it is not a member.

    uv starts its settings search at the workspace root and ignores a member's own `[tool.uv]` cutoffs, because the
    workspace locks as one unit (https://docs.astral.sh/uv/concepts/configuration-files/). A workspace or a glob this
    cannot read is not matched, so the directory keeps judging its own file, which can only over-trigger.
    """
    here = PurePosixPath(directory)
    if directory == '.' or _cooldown_text(github, str(here / COOLDOWN_PROJECT), ref) is None:
        return None
    for parent in here.parents:
        if (text := _cooldown_text(github, str(parent / COOLDOWN_PROJECT), ref)) is None:
            continue
        try:
            workspace = _WorkspaceProject.model_validate(tomllib.loads(text)).tool.uv.workspace
        except ValueError:
            continue
        parts = here.relative_to(parent).parts
        if workspace is not None and _listed(parts, workspace.members) and not _listed(parts, workspace.exclude):
            return str(parent)
    return None


def _cooldown_config(github: _CooldownReads, directory: str, ref: str) -> tuple[str, dict[str, Cutoff]] | None:
    """The file uv reads in `directory` at `ref` and the cutoffs it applies; `None`: no file sets any.

    uv takes `uv.toml` over `pyproject.toml`, skips a `pyproject.toml` with no `[tool.uv]` and then reads the nearest
    parent directory's file, so a nested project that gains an empty `[tool.uv]` stops inheriting its parent's cutoffs.
    A lockfile is its own source: its path stands for `directory`. So is a script, whose inline `[tool.uv]` overrides
    the cutoffs of the repository root that CI runs it from, key by key.
    """
    if _own_source(directory):
        if (text := _cooldown_text(github, directory, ref)) is None:
            return None
        own = (_uv_config(directory, text) or _Uv()).cutoffs(str(PurePosixPath(directory).parent))
        if directory not in COOLDOWN_SCRIPTS:
            return directory, own
        root = _cooldown_config(github, '.', ref)
        return directory, {**(root[1] if root else {}), **own}
    current = PurePosixPath(_workspace_root(github, directory, ref) or directory)
    while True:
        for name in ('uv.toml', COOLDOWN_PROJECT):
            path = str(current / name)
            if (text := _cooldown_text(github, path, ref)) is not None and (
                config := _uv_config(path, text)
            ) is not None:
                return path, config.cutoffs(str(current))
        if current == current.parent:
            return None
        current = current.parent


def _effective_cooldown(github: _CooldownReads, directory: str, ref: str) -> dict[str, Cutoff] | None:
    """The cutoffs uv applies in `directory` at `ref`. `None`: no file sets any."""
    found = _cooldown_config(github, directory, ref)
    return None if found is None else found[1]


def _candidate_files(source: str) -> set[str]:
    """Every file whose change can change the cutoffs of `source`."""
    if _is_lock(source):
        return {source}
    if source in COOLDOWN_SCRIPTS:
        return {source, *_candidate_files('.')}
    return {
        str(directory / name)
        for directory in (PurePosixPath(source), *PurePosixPath(source).parents)
        for name in ('uv.toml', COOLDOWN_PROJECT)
    }


def _is_cooldown_file(path: str) -> bool:
    return PurePosixPath(path).name in COOLDOWN_FILES or path in COOLDOWN_SCRIPTS or path == RUNNER_LOCK


def _text_judged(path: str) -> bool:
    """Whether a changed `path` is judged by its mentions of the cooldown settings: a `.github/` file or the `Makefile`."""
    return (
        (path.startswith('.github/') or path in TEXT_ROOT_FILES)
        and path not in GATE_FILES
        and PurePosixPath(path).name not in COOLDOWN_FILES
        and path != RUNNER_LOCK
    )


def _mentions(github: _CooldownReads, path: str, ref: str) -> tuple[str, ...]:
    """The lines of `path` at `ref` that mention the cooldown settings, in order, each with the lines that enclose it.

    A line's enclosing lines are the less indented ones above it (its job and step in a workflow), so moving a line
    to another step changes it. They are kept as a chain of digests, one per line, so a long enclosing line costs
    nothing per match. A file that is not UTF-8 reads as its bytes' digest.
    """
    try:
        text = github.file_text(path, ref)
    except UnicodeDecodeError as error:
        return (f'unreadable {hashlib.sha256(error.object).hexdigest()}',)
    found: list[str] = []
    enclosing: list[tuple[int, str]] = []
    for line in (text or '').splitlines():
        if not (stripped := line.strip()):
            continue
        indent = len(line) - len(line.lstrip())
        while enclosing and enclosing[-1][0] >= indent:
            enclosing.pop()
        above = enclosing[-1][1] if enclosing else ''
        if COOLDOWN_TEXT.search(line):
            found.append(f'{above} > {stripped}')
        enclosing.append((indent, hashlib.sha256(f'{above}\n{stripped}'.encode()).hexdigest()))
    return tuple(found)


def _patch_holds_every_line(github: _CooldownReads, pull: ReviewPullRequest, file: ChangedFile) -> bool:
    """Whether the patch GitHub sent holds every line of the file at both ends, none as context.

    It does for an added or removed file, except a symbolic link: its patch holds only its target, while the runner
    reads the file it points to. Whether it is a regular file at the end it exists at comes from one read of the
    `.github/` tree there, not one read a file, so a pull request that adds many files spends no more of the read
    budget. The `Makefile`, outside that tree, is compared.
    """
    if file.patch is None or file.status not in {'added', 'removed'}:
        return False
    end = pull.head.sha if file.status == 'added' else github.merge_base(pull.base.sha, pull.head.sha)
    return file.filename in github.regular_files(end)


def _mentioning_paths(
    github: _CooldownReads, pull: ReviewPullRequest, files: list[ChangedFile]
) -> tuple[dict[str, str], list[str]]:
    """The changed files whose diff adds, changes, removes or moves a line that mentions the cooldown settings.

    Each maps to the path it had at the merge base. A diff that adds or removes such a line decides. Otherwise the
    lines that mention the settings, each with the less indented lines above it, are compared at the merge base and at
    the head: a diff can leave a moved line as context, or move the lines around it, and GitHub sends none for a
    binary file, a pure rename or a very large diff. A renamed file holding such a line counts as changed: the line
    moves between paths. An added or removed file whose patch GitHub sent needs no comparison: its patch holds every
    line, so it decides alone. A symbolic link does: its patch holds only its target.

    Reading both ends costs two reads a file, so only `MAX_TEXT_COMPARES` files are compared. The rest, returned
    second, are not judged: the caller counts them as a change instead of failing the gate.
    """
    found: dict[str, str] = {}
    skipped: list[str] = []
    compared = 0
    for file in files:
        old_path = file.previous_filename or file.filename
        if not (_text_judged(file.filename) or _text_judged(old_path)):
            continue
        # Git ends a line only at LF. `splitlines` would also split at CR and Unicode separators inside a line, leaving
        # the text after one without its `+` or `-`.
        hit = file.patch is not None and any(
            line[:1] in '+-' and COOLDOWN_TEXT.search(line) is not None for line in file.patch.split('\n')
        )
        if not hit and _patch_holds_every_line(github, pull, file):
            # A patch without a matching line already shows the file mentions no setting at either end.
            continue
        if not hit and compared >= MAX_TEXT_COMPARES:
            skipped.append(file.filename)
            continue
        if not hit:
            compared += 1
            before = _mentions(github, old_path, github.merge_base(pull.base.sha, pull.head.sha))
            after = () if file.status == 'removed' else _mentions(github, file.filename, pull.head.sha)
            hit = before != after or (old_path != file.filename and bool(before))
        if hit:
            found[file.filename] = old_path
    return found, skipped


def _earlier_paths(
    reads: _CooldownReads, sha: str, head: str, files: list[ChangedFile], text: bool
) -> tuple[dict[str, str] | None, dict[str, list[str]]]:
    """Where each file the pull request moved was at `sha`, by its path at `head`, and the sources its cooldown files had.

    A push before a later rename wrote the file at another path, which no changed file of the head names.
    """
    renames = reads.renames(sha, head) if files or text else {}
    moved: dict[str, list[str]] = {}
    for file in files:
        if renames and file.filename in renames:
            moved.setdefault(_cooldown_source(file.filename), []).append(_cooldown_source(renames[file.filename]))
    return renames, moved


def _may_be_earlier_path(changed: set[str], files: list[ChangedFile], mentioning: dict[str, str]) -> bool:
    """Whether a push that changed `changed` may have written a file at the path it had before a later rename."""
    return bool(
        (mentioning and any(_text_judged(path) for path in changed))
        or (files and any(_is_cooldown_file(path) for path in changed))
    )


def _cooldown_source(path: str) -> str:
    """What a changed cooldown file sets cutoffs for: its directory, or for a lockfile or a script its own path."""
    return path if _own_source(path) else str(PurePosixPath(path).parent)


def _widened_directories(
    github: _CooldownReads, pull: ReviewPullRequest, files: list[ChangedFile]
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The widened keys of each directory a changed file is in or left, and the source directories of each move."""
    merge_base = github.merge_base(pull.base.sha, pull.head.sha) if files else ''
    # A directory that a renamed file moved into starts from the directory the file set the cutoffs of.
    sources: dict[str, list[str]] = {}
    directories: set[str] = set()
    for file in files:
        directory = _cooldown_source(file.filename)
        directories.add(directory)
        if file.status == 'renamed' and file.previous_filename:
            source = _cooldown_source(file.previous_filename)
            directories.add(source)
            if (found := _cooldown_config(github, source, merge_base)) and found[0] == file.previous_filename:
                sources.setdefault(directory, []).append(source)
        if (
            _is_cooldown_file(file.filename)
            and file.status != 'removed'
            and _cooldown_text(github, file.filename, pull.head.sha) is None
        ):
            raise GateError(f'Cannot read {file.filename} at the head.')
    widened: dict[str, list[str]] = {}
    for directory in sorted(directories):
        new = _effective_cooldown(github, directory, pull.head.sha) or {}
        old = _effective_cooldown(github, directory, merge_base)
        bases = (
            [old]
            if old is not None
            else [_effective_cooldown(github, src, merge_base) for src in sources.get(directory, [])]
        )
        if names := list(
            dict.fromkeys(name for base in bases or [None] for name in widened_exemptions(base or {}, new))
        ):
            widened[directory] = names
    return widened, sources


def _cooldown_approvers(
    github: ReviewGitHub, pull: ReviewPullRequest, reviews: list[Review], excluded: set[str], changed_at: datetime
) -> list[str]:
    """Users with write access whose latest decision approves the head after its newest push to the keys, not `excluded`.

    GitHub can move a review's `commit_id` to a later head, so the approval must also postdate the last push that
    changed a widened key: an approval of an earlier head never covers a later change.
    """
    latest: dict[str, Review] = {}
    for review in sorted(reviews, key=review_order):
        if review.user.type == 'User' and review.state in {'APPROVED', 'CHANGES_REQUESTED', 'DISMISSED'}:
            latest[review.user.login] = review
    return [
        login
        for login, review in latest.items()
        if review.state == 'APPROVED'
        and review.commit_id == pull.head.sha
        and review.submitted_at is not None
        and review.submitted_at > changed_at
        and login.lower() not in excluded
        and github.permission(login) in {'write', 'admin'}
    ]


def _reject_symlinks(reads: _CooldownReads, pull: ReviewPullRequest, files: list[ChangedFile]) -> None:
    """Fail the gate for a changed cooldown file that is a symbolic link at the merge base or the head."""
    merge_base = reads.merge_base(pull.base.sha, pull.head.sha)
    for file in files:
        for path, ref in (
            (file.filename, pull.head.sha),
            (file.previous_filename or file.filename, merge_base),
        ):
            if reads.is_symlink(path, ref):
                raise GateError(
                    f'{path} is a symbolic link at {ref[:10]}, and uv reads its target, which this gate does not judge.'
                )


def cooldown_exemption(
    github: ReviewGitHub, pull: ReviewPullRequest, reviews: list[Review], changed: list[ChangedFile] | None = None
) -> Verdict:
    """A pull request that adds or widens a uv cooldown exemption needs a second maintainer's approval of its head.

    The trigger compares what uv applies at the merge base and at the head, from these sources:

    - the cutoffs of each directory with a changed `pyproject.toml` or `uv.toml` (a nested project that gains a
      `[tool.uv]` table stops inheriting; a workspace member uses its root's);
    - the `[options]` table of a changed lockfile and of `RUNNER_LOCK`;
    - the inline `[tool.uv]` metadata of a changed script in `COOLDOWN_SCRIPTS`, laid over the root's cutoffs;
    - a `[tool.uv.sources]` entry from `git`, a `url` or a path outside the repository;
    - the `.github/` files and `Makefile` that mention the cooldown settings, matched as text (`_mentioning_paths`).

    The approver must hold write access on the current head and be neither the author nor an account that pushed a
    change to a widened key that the head still carries. A review's `commit_id` ties an approval to the head.
    """
    everything = github.changed_files() if changed is None else changed
    files = [
        file
        for file in everything
        if _is_cooldown_file(file.filename) or (file.previous_filename and _is_cooldown_file(file.previous_filename))
    ]
    reads = _CachedReads(github)
    mentioning, not_compared = _mentioning_paths(reads, pull, everything)
    if len(files) > MAX_COOLDOWN_FILES or len(mentioning) > MAX_COOLDOWN_FILES:
        raise GateError(f'More than {MAX_COOLDOWN_FILES} changed files set or mention a dependency cooldown.')
    _reject_symlinks(reads, pull, files)
    widened, sources = _widened_directories(reads, pull, files)
    if not widened and not mentioning and not not_compared:
        return Verdict(summary=['No file adds or widens a dependency cooldown exemption.'])

    keys = [
        *(f'{directory}:{name}' for directory, names in widened.items() for name in names),
        *(f'{path}:{TEXT_KEY}' for path in mentioning),
        *([NOT_COMPARED_KEY] if not_compared else []),
    ]

    def keys_at(sha: str) -> dict[str, str]:
        """Each widened key's cutoff at `sha`. A file that does not parse there reads as a state of its own."""
        state: dict[str, str] = {}
        renames, moved = _earlier_paths(reads, sha, pull.head.sha, files, bool(mentioning))
        if renames is None:
            # Not comparable with the head (a force push dropped it, or 100 files or more changed since): no path the
            # keys had there is known, so this commit's state is its own and a push to or from it counts as a change.
            return dict.fromkeys(keys, f'unknown renames {sha}')
        if not_compared:
            # Never read, so no state is known: every commit has its own and every push counts as a change.
            state[NOT_COMPARED_KEY] = 'not compared' if sha == pull.head.sha else f'not compared {sha}'
        for directory, names in widened.items():
            try:
                config = _effective_cooldown(reads, directory, sha)
                if config is None:
                    config = next(
                        (
                            found
                            for src in [*sources.get(directory, []), *moved.get(directory, [])]
                            if (found := _effective_cooldown(reads, src, sha)) is not None
                        ),
                        dict[str, Cutoff](),
                    )
            except _UnreadableCooldown as error:
                state |= {f'{directory}:{name}': f'unreadable {error.digest}' for name in names}
                continue
            for name in names:
                cutoff = config.get(name)
                state[f'{directory}:{name}'] = json.dumps(cutoff, default=str)
        for path, old_path in mentioning.items():
            # Both paths: a push before a rename wrote the earlier one, and the rename itself moves the lines.
            earlier = renames.get(path, old_path)
            lines = [_mentions(reads, path, sha), _mentions(reads, earlier, sha) if earlier != path else None]
            state[f'{path}:{TEXT_KEY}'] = json.dumps(lines)
        return state

    sources_read = {
        read
        for source in (*widened, *(src for found in sources.values() for src in found))
        for read in _candidate_files(source)
    } | {
        path
        for file in everything
        if file.filename in mentioning
        for path in (file.filename, file.previous_filename)
        if path
    }

    def unchanged(before: str, after: str) -> bool:
        """A push that touches none of the files the keys come from leaves every widened key as it was."""
        changed = github.changed_between(before, after)
        return (
            not not_compared
            and changed is not None
            and not changed & sources_read
            and not _may_be_earlier_path(changed, files, mentioning)
        )

    pushed = head_pushers(
        github,
        pull,
        keys,
        keys_at,
        lambda login, actor: True,
        unchanged,
    )
    exempted = ', '.join(
        [
            f'{directory if _own_source(directory) else f"{directory}/"}: {", ".join(f"`{name}`" for name in names)}'
            for directory, names in sorted(widened.items())
        ]
        + [f'{path}: a line that mentions the cooldown settings' for path in mentioning]
        + (
            [
                f'{len(not_compared)} changed files with no matching diff line, over the {MAX_TEXT_COMPARES} that are compared'
            ]
            if not_compared
            else []
        )
    )
    if pushed is None:
        return Verdict(
            failures=[
                'The repository activity log does not trace this branch back to its base, so its pushers are unknown.'
            ]
        )
    excluded = {pull.user.login.lower(), *(login.lower() for login, paths in pushed.items() if paths)}
    changed_at = max(
        (at for changed in pushed.values() for at in changed.values()), default=datetime.min.replace(tzinfo=UTC)
    )
    approvers = _cooldown_approvers(github, pull, reviews, excluded, changed_at)
    if approvers:
        return Verdict(summary=[f'Adds or widens a cooldown exemption ({exempted}); approved by @{approvers[0]}.'])
    return Verdict(
        failures=[
            f"Adds or widens a cooldown exemption ({exempted}): needs another maintainer's approval of this head.",
            'The approver needs write access and must not be '
            + ', '.join(f'@{login}' for login in sorted(excluded))
            + ', the author or an account that pushed a change to these keys.',
        ]
    )


def compliance_lock(
    github: ReviewGitHub, pull: ReviewPullRequest, reviews: list[Review], files: list[ChangedFile] | None = None
) -> Verdict:
    """`Gate: compliance lock`, whose verdict is the locked `compliance_lock.verdict`: this only reads what it needs.

    `files` is the pull request's changed files when the caller has already read them. A review GitHub hasn't recorded
    as submitted can't approve or withdraw anything, so it isn't passed on.
    """
    decisions = sorted(
        (r for r in reviews if r.state in ('APPROVED', 'CHANGES_REQUESTED', 'DISMISSED')), key=review_order
    )
    return compliance_lock_module.verdict(
        changed_paths=[
            path
            for file in (github.changed_files() if files is None else files)
            for path in (file.filename, file.previous_filename)
            if path
        ],
        author=pull.user.login,
        head_sha=pull.head.sha,
        decisions=[
            compliance_lock_module.Decision(
                reviewer=review.user.login,
                reviewer_type=review.user.type,
                state=review.state,
                commit_id=review.commit_id,
                submitted_at=review.submitted_at,
            )
            for review in decisions
            if review.submitted_at is not None
        ],
        is_maintainer=partial(_has_write_access, github),
        head_pushes=lambda: [
            push.timestamp
            for push in github.head_pushes(pull.head.repo.full_name, pull.head.ref)
            if push.after == pull.head.sha
        ],
        force_pushes=lambda: [
            event.created_at for event in github.issue_events() if event.event == 'head_ref_force_pushed'
        ],
    )


def _has_write_access(github: ReviewGitHub, login: str) -> bool:
    return github.permission(login) in {'write', 'admin'}


def _douwebot_body_failures(review: Review, marker: re.Match[str]) -> list[str]:
    """Why the body of marked douwebot review `review` isn't a clean one, if it isn't."""
    failures: list[str] = []
    body = review.body[: marker.start()]
    if (engine := marker[3]) in REVIEW_ENGINES:
        attributions = (REVIEW_ENGINES[engine], *EARLIER_REVIEW_ATTRIBUTIONS.get(engine, ()))
        suffix = next((f'\n\n{text}' for text in attributions if body.endswith(f'\n\n{text}')), None)
        if suffix:
            body = body[: -len(suffix)]
        else:
            failures.append('Douwebot review engine attribution is missing.')
    if body not in REVIEW_BODIES.values() or (review.state == 'APPROVED' and body != APPROVAL_BODY):
        failures.append('Douwebot has discussion findings on this head.')
    return failures


def douwebot_approval(
    github: ReviewGitHub,
    pull: ReviewPullRequest,
    reviews: list[Review],
    comments: list[ReviewComment],
    resolved: set[int],
) -> Verdict:
    """Verify provenance and associate findings with their immutable review head.

    GitHub can move a review's and a comment's `commit_id` after a push. Use the parent's
    marker head, or `original_commit_id` when the parent is unavailable or unmarked.

    An optional inline finding on a verified approval stops blocking once its review thread
    is resolved, given by the thread root ids in `resolved`. The body findings of a review a maintainer
    dismissed (`DISMISSED`) are set aside. Every other finding blocks.
    """
    verdict = Verdict()
    own_reviews: list[Review] = []
    marked_ids: set[int] = set()
    for review in reviews:
        if review.user.login != 'github-actions[bot]' or review.user.type != 'Bot' or review.commit_id != pull.head.sha:
            continue
        marker = DOUWEBOT_MARKER.search(review.body)
        if marker and marker[2] == pull.head.sha:
            marked_ids.add(review.id)
            # A maintainer who dismisses a review sets its body findings aside. Every other review on the head,
            # including one a later clean run followed, still counts.
            if review.state != 'DISMISSED':
                verdict.failures.extend(_douwebot_body_failures(review, marker))
            if github.verified_review_run(int(marker[1]), pull.head.sha):
                own_reviews.append(review)

    decisions: list[Review] = [
        review for review in own_reviews if review.state in ('APPROVED', 'CHANGES_REQUESTED', 'COMMENTED')
    ]
    if not decisions or max(decisions, key=review_order).state != 'APPROVED':
        verdict.failures.append('Requires a marked, successful douwebot approval on the current head.')
    by_id: dict[int, Review] = {review.id: review for review in reviews}
    for comment in comments:
        if comment.user.login != 'github-actions[bot]' or comment.user.type != 'Bot':
            continue
        parent = by_id.get(comment.pull_request_review_id)
        marker = DOUWEBOT_MARKER.search(parent.body) if parent else None
        reviewed_head = marker[2] if marker else comment.original_commit_id
        if reviewed_head != pull.head.sha:
            continue
        if comment.pull_request_review_id in marked_ids:
            if parent in own_reviews and settled_optional_finding(comment, parent, resolved):
                continue
            verdict.failures.append('Douwebot has blocking or unresolved optional inline findings on this head.')
        else:
            if other_review_receipt(comment, parent):
                continue
            verdict.failures.append(
                'Cannot attribute an unmarked bot comment on this head; obtain a fresh review/head.'
            )
        break
    return verdict


def other_review_receipt(comment: ReviewComment, parent: Review | None) -> bool:
    """gh-aw and PR Review Checks give their reviews separate receipts despite sharing the account."""
    if parent and PR_REVIEW_CHECKS_MARKER.search(parent.body):
        return True
    return gh_aw_reviewer(comment, parent) is not None


def gh_aw_reviewer(comment: ReviewComment, parent: Review | None) -> str | None:
    """Name the gh-aw workflow whose receipt the comment or its parent review carries."""
    receipt = f'{parent.body if parent else ""}\n{comment.body}'
    return next(
        (
            reviewer
            for workflow, reviewer in GH_AW_REVIEWERS.items()
            if f'<!-- gh-aw-workflow-call-id: {workflow} -->' in receipt
            or f'[gh-aw-workflow-call-id]: # "{workflow.replace("/", "%2F")}"' in receipt
        ),
        None,
    )


def finding_reviewer(comment: ReviewComment, parent: Review | None) -> str | None:
    """Name the registered reviewer that started a thread, or `None` for a bot nobody registered."""
    if comment.user.login != 'github-actions[bot]':
        return REVIEWER_LOGINS.get(comment.user.login)
    if parent and DOUWEBOT_MARKER.search(parent.body):
        return 'douwebot'
    if parent and PR_REVIEW_CHECKS_MARKER.search(parent.body):
        return 'PR Review Checks'
    return gh_aw_reviewer(comment, parent)


def _rejection(
    login: str,
    line: re.Match[str],
    finding: ReviewComment,
    reviewer: str | None,
    pull: ReviewPullRequest,
    writers: set[str],
    own: set[str],
    opened: dict[str, datetime],
) -> str | None:
    """Why a disposition reply does not answer its finding, or `None` when it does."""
    writer = login in writers
    if reviewer is None and not writer:
        return f'only write access answers a thread no registered reviewer started, and `{login}` has none'
    if not writer and login != pull.user.login:
        return f'`{login}` is neither the PR author nor a user with write access'
    if sha := line['sha']:
        return None if sha in own else f'`{sha}` is not a commit of this PR'
    if number := line['number']:
        if (at := opened.get(number)) is None:
            return f'#{number} is not another issue or PR'
        return None if writer or at >= finding.created_at else f'#{number} was opened before the finding'
    optional = reviewer == 'douwebot' and finding.body.startswith(OPTIONAL_FINDING_PREFIX)
    return None if writer or optional else '`Declined:` needs write access'


def finding_dispositions(
    github: ReviewGitHub,
    pull: ReviewPullRequest,
    reviews: list[Review],
    comments: list[ReviewComment],
    resolved: set[int],
) -> Verdict:
    """Every inline thread a review bot started, on any head, needs a person's recorded answer.

    A reply counts from the PR author or from write access. A reply line `Fixed in <sha>` names a commit of this PR,
    and `Tracked in #N` another issue or PR, opened at or after the finding unless the replier has write access.
    `Declined: <reason>` counts from write access, and from the author on a douwebot `Optional:` finding.
    On a thread no registered reviewer started, only a reply from write access counts.
    A resolved thread started before `RESOLVED_THREADS_STARTED_BEFORE` is settled, whatever bot started it.
    """
    parents = {review.id: review for review in reviews}
    findings = [comment for comment in comments if comment.in_reply_to_id is None and comment.user.type == 'Bot']
    answers: dict[int, list[tuple[str, re.Match[str]]]] = {}
    finding_ids = {finding.id for finding in findings}
    for comment in comments:
        if (
            comment.in_reply_to_id in finding_ids
            and comment.user.type == 'User'
            and (line := DISPOSITION.search(comment.body))
        ):
            answers.setdefault(comment.in_reply_to_id, []).append((comment.user.login, line))
    lines = [line for replies in answers.values() for _, line in replies]
    own = github.own_commits(pull.base.sha, pull.head.sha, {line['sha'] for line in lines if line['sha']})
    tracked = {number for line in lines if (number := line['number']) and int(number) != pull.number}
    opened = {number: at for number in tracked if (at := github.issue_created_at(int(number)))}
    repliers = {login for replies in answers.values() for login, _ in replies}
    writers = {login for login in repliers if github.permission(login) in {'write', 'admin'}}
    unanswered: list[str] = []
    unregistered: list[str] = []
    for finding in findings:
        if finding.created_at < RESOLVED_THREADS_STARTED_BEFORE and finding.id in resolved:
            continue
        url = f'{pull.html_url}#discussion_r{finding.id}'
        reviewer = finding_reviewer(finding, parents.get(finding.pull_request_review_id))
        name = f'the {reviewer} finding' if reviewer else f'the `{finding.user.login}` thread'
        if reviewer is None:
            unregistered.append(f'{url}: no registered reviewer started this `{finding.user.login}` thread.')
        rejections = [
            _rejection(login, line, finding, reviewer, pull, writers, own, opened)
            for login, line in answers.get(finding.id, [])
        ]
        if None in rejections:
            continue
        reasons = '; '.join(reason for reason in rejections if reason)
        unanswered.append(
            f'{url}: {name} has no accepted disposition reply: {reasons}.'
            if reasons
            else f'{url}: {name} has no disposition reply.'
        )
    summary = [f'{len(findings)} review bot findings.']
    if unregistered:
        summary += [
            f'{len(unregistered)} review bot threads have no registered reviewer, so only a reply from write access '
            'answers them. Register the bot in `REVIEWER_LOGINS`, or see #14014 for a `github-actions[bot]` thread '
            'without a receipt.',
            *unregistered,
        ]
    failures: list[str] = []
    if unanswered:
        failures += [
            f'{len(unanswered)} of {len(findings)} review bot findings need a reply: '
            '`Fixed in <sha>`, `Tracked in #N` or `Declined: <reason>`.',
            *unanswered,
        ]
    return Verdict(summary=summary, failures=failures)


def settled_optional_finding(comment: ReviewComment, parent: Review | None, resolved: set[int]) -> bool:
    """An approval's optional finding stops blocking once its thread is resolved."""
    return (
        parent is not None
        and parent.state == 'APPROVED'
        and comment.body.startswith(OPTIONAL_FINDING_PREFIX)
        and comment.id in resolved
    )


def review_order(review: Review) -> tuple[float, int]:
    """Order submitted decisions chronologically, including reviews created as drafts."""
    return (review.submitted_at.timestamp() if review.submitted_at else 0, review.id)


def _disposition_verdict(
    github: ReviewGitHub,
    pull: ReviewPullRequest,
    reviews: list[Review],
    comments: list[ReviewComment],
    resolved: set[int],
) -> tuple[Verdict, bool]:
    """A failed disposition lookup fails only its own status and the job; the douwebot verdict stands."""
    try:
        return finding_dispositions(github, pull, reviews, comments, resolved), False
    except (GateError, ValidationError, OSError) as error:
        return Verdict(failures=[f'{type(error).__name__}: {error}']), True


def _cooldown_verdict(
    github: ReviewGitHub, pull: ReviewPullRequest, reviews: list[Review], files: list[ChangedFile] | None = None
) -> tuple[Verdict, bool]:
    """A file or lookup the cooldown gate cannot read fails only its own status and the job."""
    try:
        return cooldown_exemption(github, pull, reviews, files), False
    except (GateError, ValidationError, OSError) as error:
        return Verdict(failures=[f'{type(error).__name__}: {error}']), True


def reconcile_reviews(github: ReviewGitHub, env: Mapping[str, str]) -> int:
    """Serialize externally, read live state, and replace the statuses on that exact head."""
    url = f'{env["GITHUB_SERVER_URL"]}/{env["GITHUB_REPOSITORY"]}/actions/runs/{env["GITHUB_RUN_ID"]}'
    if group := env.get('MERGE_GROUP_SHA'):
        return reconcile_merge_group(github, group, env, url)
    expected_head = env['EXPECTED_HEAD_SHA']
    expected_repository = int(env['EXPECTED_HEAD_REPOSITORY_ID'])
    head = ''
    failed = False
    verdicts: dict[ReviewGate, Verdict]
    try:
        for _ in range(3):
            pull = github.pull_request()
            if pull.state != 'open' or pull.head.sha != expected_head or pull.head.repo.id != expected_repository:
                print('Observed PR head is no longer open/current; no new statuses written.')
                return 0
            head = pull.head.sha
            # Commit statuses belong to the head commit, so open PRs at one head share every `Gate:` status.
            if shared := github.pulls_sharing_head(pull):
                others = ', '.join(f'#{number}' for number in shared)
                failure = f'Several open PRs share this head commit. Close all but one and rerun PR Review Gates, or push a new commit. Others: {others}'
                verdicts = {gate: Verdict(failures=[failure]) for gate in REVIEW_CONTEXTS}
                break
            reviews = github.reviews()
            comments = github.review_comments()
            resolved = github.resolved_comment_ids()
            files = github.changed_files()
            verdicts = review_verdicts(github, pull, reviews, comments, resolved, files)
            verdicts['dispositions'], failed = _disposition_verdict(github, pull, reviews, comments, resolved)
            verdicts['cooldown'], cooldown_failed = _cooldown_verdict(github, pull, reviews, files)
            failed = failed or cooldown_failed
            # A push, relabel, thread resolution or new PR at the head during the API reads must not
            # publish an old snapshot.
            if (
                github.pull_request() == pull
                and github.reviews() == reviews
                and github.review_comments() == comments
                and github.resolved_comment_ids() == resolved
                and not github.pulls_sharing_head(pull)
            ):
                break
        else:
            raise GateError('PR changed repeatedly while evaluating reviews; retry the gate.')
    except (GateError, ValidationError, OSError) as error:
        failed = True
        if not head:
            # Setup already left the independently verified target pending.
            # Never write to a caller-supplied SHA when no PR snapshot was read.
            print(f'Cannot read live PR: {type(error).__name__}: {error}')
            return 1
        verdicts = {gate: Verdict(failures=[f'{type(error).__name__}: {error}']) for gate in REVIEW_CONTEXTS}
    publish_verdicts(github, head, verdicts, env, url)
    return int(failed)


class CarriedPull(NamedTuple):
    """A pull request in a merge group, with the commit its group commit builds on and the group commit itself."""

    number: int
    base: str
    head: str


def carried_pulls(queue: MergeQueue, group: str) -> list[CarriedPull]:
    """The pull requests that the merge group commit `group` carries, its own first.

    The queue builds each group commit on the group commit of the entry ahead of it, and can merge the whole chain on
    the last commit's checks. The chain runs through `baseCommit` to the head of the base branch. A group the queue
    does not list, a break in the chain, or a loop is an error.
    """
    by_head = {entry.headCommit.oid: entry for entry in queue.entries if entry.headCommit}
    carried: list[CarriedPull] = []
    commit = group
    while commit != queue.base_head:
        if commit not in by_head or len(carried) == len(by_head):
            raise GateError(f'The merge queue has no chain of entries from {group} to the head of the base branch.')
        entry = by_head[commit]
        if not (entry.pullRequest and entry.baseCommit):
            raise GateError(f'The merge queue entry for {commit} lacks its pull request or its base commit.')
        carried.append(CarriedPull(entry.pullRequest.number, entry.baseCommit.oid, commit))
        commit = entry.baseCommit.oid
    if not carried:
        raise GateError(f'The merge queue has no entry for {group}.')
    return carried


def _live_review_verdicts(
    queued: ReviewGitHub, pull: ReviewPullRequest, number: int
) -> tuple[dict[ReviewGate, Verdict], bool, ReviewPullRequest, list[ChangedFile]]:
    """The live review verdicts for a queued pull request, from one consistent read of its reviews.

    These are `douwebot`, `compliance`, `dispositions` and `cooldown`. Also returns the pull request and changed
    files they were judged on, so the `.github/` verdict can use the same snapshot: a retarget or a new head during
    the reads changes both.
    """
    for _ in range(3):
        files = queued.changed_files()
        reviews, comments, resolved = queued.reviews(), queued.review_comments(), queued.resolved_comment_ids()
        dispositioned, lookup_failed = _disposition_verdict(queued, pull, reviews, comments, resolved)
        cooldown, cooldown_failed = _cooldown_verdict(queued, pull, reviews, files)
        if pull.base.ref != QUEUE_BASE:
            # A retargeted pull request would be judged against a base the queue does not merge into.
            cooldown = Verdict(
                failures=[f'It targets `{pull.base.ref}`, not `{QUEUE_BASE}`, which the merge queue merges into.']
            )
        verdicts: dict[ReviewGate, Verdict] = {
            'douwebot': douwebot_verdict(queued, pull, reviews, comments, resolved),
            'compliance': compliance_lock(queued, pull, reviews, files),
            'dispositions': dispositioned,
            'cooldown': cooldown,
        }
        # As at admission, a review, finding or thread resolution that lands during the reads must not let the group
        # commit pass on an old snapshot: nothing re-judges the group commit afterwards.
        latest = queued.pull_request()
        if (
            latest == pull
            and queued.reviews() == reviews
            and queued.review_comments() == comments
            and queued.resolved_comment_ids() == resolved
        ):
            return verdicts, lookup_failed or cooldown_failed, pull, files
        pull = latest
    raise GateError(f'#{number} changed repeatedly while evaluating its reviews; retry the gate.')


def reconcile_merge_group(github: ReviewGitHub, group: str, env: Mapping[str, str], url: str) -> int:
    """Judge every pull request that the merge group commit carries.

    Each pull request is judged with the rules at admission: the `.github/` changes against the base branch the queue
    merges into, and, for a pull request still open, the clean douwebot approval, the compliance lock and the finding
    dispositions on its current head, read live because a status from admission can be stale by now, and the
    cooldown exemptions against the pull request's current base.
    """
    verdict = Verdict()
    reviewed: dict[ReviewGate, Verdict] = {
        'douwebot': Verdict(),
        'compliance': Verdict(),
        'dispositions': Verdict(),
        'cooldown': Verdict(),
    }
    failed = False
    try:
        queue = github.merge_queue(QUEUE_BASE)
        listed = {entry.headCommit.oid for entry in queue.entries if entry.headCommit}
        # The queue merges a chain on the last group commit's checks, so a run for an earlier group can start after its
        # commit is already in the base branch, where the group's pending statuses would otherwise stay. A group the queue
        # still lists is always judged.
        if (group == queue.base_head or group not in listed) and github.is_ancestor(group, queue.base_head):
            print(f'::notice::{group} is already in `{QUEUE_BASE}`; merge-group evaluation skipped.')
            for gate in REVIEW_CONTEXTS:
                github.status(
                    group, gate, 'success', f'Already in `{QUEUE_BASE}`; merge-group evaluation skipped.', url
                )
            return 0
        carried = carried_pulls(queue, group)
        for number, base, head in carried:
            queued = github.for_pull(number)
            pull = queued.pull_request()
            if pull.merged:
                # The queue merged this pull request while this ran; it reached `main` through a merge group whose gate judged it.
                if github.is_ancestor(head, QUEUE_BASE):
                    verdict.summary.append(f'#{number}: already merged.')
                else:
                    verdict.failures.append(f'#{number} merged, but its group commit is not in `{QUEUE_BASE}`.')
            elif pull.state != 'open':
                verdict.failures.append(f'#{number} is closed without merging.')
            else:
                results, lookup_failed, pull, files = _live_review_verdicts(queued, pull, number)
                failed = failed or lookup_failed
                for gate, result in results.items():
                    reviewed[gate].summary += [f'#{number}: {line}' for line in result.summary]
                    reviewed[gate].failures += [f'#{number}: {line}' for line in result.failures]
                result = github_dir_change(queued, pull, files)
                verdict.summary += [f'#{number}: {line}' for line in result.summary]
                verdict.failures += [f'#{number}: {line}' for line in result.failures]
                own = protected_paths(files)
                before, after = queued.protected_files(base), queued.protected_files(head)
                carried_over = [
                    f"#{number}: the group commit changes {path}, which #{number}'s own diff does not change."
                    for path in sorted(before.keys() | after.keys())
                    if before.get(path) != after.get(path) and path not in own
                ]
                verdict.failures += carried_over
                # Only a pull request that changes a protected path, and has not already failed, needs the merge. The
                # decision comes from this run's own read of the files, never from the verification job's selection.
                if own and not result.failures and not carried_over:
                    merge_base = queued.merge_base(base, pull.head.sha)
                    at_merge_base = queued.protected_files(merge_base)
                    live = queued.protected_files(pull.head.sha)
                    expected = queued.expected_protected_files(pull, base, merge_base)
                    for path in sorted(own):
                        if path not in at_merge_base:
                            # Content a merge carries into a path the merge base lacks never passed the protected rule.
                            if after.get(path) != live.get(path):
                                verdict.failures.append(
                                    f"#{number}: the group commit's {path} is not the pull request's head. "
                                    'Update the pull request from `main` once the earlier change has merged.'
                                )
                        elif after.get(path) != expected.get(path):
                            verdict.failures.append(
                                f"#{number}: the group commit's {path} is not the pull request's head merged onto the commit before it."
                            )
    except (GateError, ValidationError, OSError) as error:
        failed = True
        for gate_verdict in (verdict, *reviewed.values()):
            gate_verdict.failures.append(f'{type(error).__name__}: {error}')
    publish_verdicts(github, group, {'github-dir': verdict, **reviewed}, env, url)
    return int(failed)


def publish_verdicts(
    github: ReviewGitHub, head: str, verdicts: Mapping[ReviewGate, Verdict], env: Mapping[str, str], url: str
) -> None:
    """Post each verdict as its `Gate:` status, and report it in the log and the step summary."""
    for gate, verdict in verdicts.items():
        state = 'failure' if verdict.failures else 'success'
        description = verdict.failures[0] if verdict.failures else 'Review requirement satisfied.'
        github.status(head, gate, state, description[:140], url)
        report = '\n\n'.join([f'## {REVIEW_CONTEXTS[gate]}: {state}', *verdict.summary, *verdict.failures])
        # Paths in the report are repository-controlled; the runner must not read them as workflow commands.
        token = secrets.token_hex(16)
        print(f'::stop-commands::{token}\n{report}\n::{token}::')
        if summary_path := env.get('GITHUB_STEP_SUMMARY'):
            with open(summary_path, 'a', encoding='utf-8') as summary:
                summary.write(report + '\n')


class _Permission(BaseModel):
    permission: str


class _CommitComparison(BaseModel):
    status: str


class _ComparedFile(BaseModel):
    filename: str
    previous_filename: str | None = None


class _ComparedFiles(BaseModel):
    status: str
    files: list[_ComparedFile]


class _Issue(BaseModel):
    created_at: datetime


class _TreeEntry(BaseModel):
    path: str
    mode: str
    type: str
    sha: str


class _ContentEntry(BaseModel):
    name: str
    type: str


_ContentListing = TypeAdapter(list[_ContentEntry])


class _Tree(BaseModel):
    tree: list[_TreeEntry]
    truncated: bool


class _PullHead(BaseModel):
    state: Literal['open', 'closed']
    head: Commit


_PERMISSION = TypeAdapter(_Permission)
_ISSUE = TypeAdapter(_Issue)
_COMMIT_PAGES = TypeAdapter(list[list[Commit]])
_SIZED_FILE_PAGES = TypeAdapter(list[list[_SizedFile]])
_SIZED_FILES = TypeAdapter(list[_SizedFile])
_REVIEW_PAGES = TypeAdapter(list[list[Review]])
_COMMENT_PAGES = TypeAdapter(list[list[ReviewComment]])
_PUSH_PAGES = TypeAdapter(list[list[Push]])
_ISSUE_EVENT_PAGES = TypeAdapter(list[list[IssueEvent]])
_JOB_PAGES = TypeAdapter(list[_Jobs])
_THREAD_PAGES = TypeAdapter(list[_ThreadsPage])
# A douwebot finding always starts its own thread, so the first comment identifies it.
_THREADS_QUERY = """
query($owner: String!, $name: String!, $number: Int!, $endCursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $endCursor) {
        nodes { isResolved comments(first: 1) { nodes { databaseId } } }
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}
"""


_QUEUE_RESPONSE = TypeAdapter(_QueueResponse)
_QUEUE_QUERY = """
query($owner: String!, $name: String!, $branch: String!, $ref: String!) {
  repository(owner: $owner, name: $name) {
    ref(qualifiedName: $ref) { target { oid } }
    mergeQueue(branch: $branch) {
      entries(first: 100) {
        pageInfo { hasNextPage }
        nodes { headCommit { oid } baseCommit { oid } pullRequest { number } }
      }
    }
  }
}
"""


def merge_protected_files(remote: str, number: int, head_sha: str, before: str, merge_base: str) -> dict[str, str]:
    """The mode and blob of each protected file in the pull request's head merged onto `before`.

    It fetches objects only, into a bare repository with no checkout and no hooks, config or attributes from fetched
    content, and merges with `git merge-tree` against `merge_base`, the one the compare API reports. A conflict, a
    missing object or any git failure raises. The job that runs it holds no secret.
    """
    # An allowlist, so git sees no token and none of the runner's file-command paths.
    env = {key: os.environ[key] for key in ('PATH', 'HOME') if key in os.environ} | {
        'GIT_CONFIG_NOSYSTEM': '1',
        'GIT_CONFIG_GLOBAL': os.devnull,
        'GIT_TERMINAL_PROMPT': '0',
    }
    with tempfile.TemporaryDirectory() as directory:

        def git(*args: str) -> str:
            result = subprocess.run(
                ['git', '-c', f'core.hooksPath={os.devnull}', '-c', f'core.attributesFile={os.devnull}', *args],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode:
                raise GateError(f'`git {args[0]}` failed: {result.stderr.strip()}')
            return result.stdout

        git('init', '--bare', '--quiet')
        git('remote', 'add', 'origin', remote)
        git('config', 'remote.origin.promisor', 'true')
        git('config', 'remote.origin.partialclonefilter', 'blob:none')
        git('config', 'extensions.partialClone', 'origin')
        git(
            'fetch',
            '--no-tags',
            '--filter=blob:none',
            '--depth=1',
            'origin',
            before,
            merge_base,
            f'+refs/pull/{number}/head:refs/tmp/head',
        )
        head = git('rev-parse', 'refs/tmp/head').strip()
        if head != head_sha:
            raise GateError(f'The pull request head moved from {head_sha} to {head}.')
        tree = git('merge-tree', '--write-tree', f'--merge-base={merge_base}', before, head).splitlines()[0]
        listing = git('ls-tree', '-r', '-z', tree, '--', '.github', *sorted(PROTECTED_ROOT_FILES))
        files: dict[str, str] = {}
        for line in listing.split('\0'):
            if line:
                info, path = line.split('\t', 1)
                mode, _, blob = info.split(' ')
                if is_protected(path):
                    files[path] = f'{mode} {blob}'
        return files


# Seconds to wait before each retry of a status POST: three attempts in all.
STATUS_RETRY_DELAYS = (2.0, 5.0)
# What `gh api` reports, lowercased, for an empty reply, a server error, a dropped connection or a timeout.
TRANSIENT_STATUS_ERRORS = (
    'unexpected end of json input',
    'http 500',
    'http 502',
    'http 503',
    'http 504',
    'connection reset',
    'eof',
    'timeout',
    'timed out',
)
_sleep = time.sleep


class ReviewGhCli(GhCli):
    """Review metadata through `GH_TOKEN`, and commit statuses through `status_token`."""

    def __init__(
        self, repo: str, number: int, status_token: str, verified: dict[int, VerifiedMerge] | None = None
    ) -> None:
        super().__init__(repo, number)
        self._owner, self._name = repo.split('/')
        self._verified = verified
        self._number = number
        self._status_token = status_token

    def pull_request(self) -> ReviewPullRequest:
        """Read current PR metadata, never an event's stale labels/head."""
        return ReviewPullRequest.model_validate_json(self._api(self._pull))

    def expected_protected_files(self, pull: ReviewPullRequest, before: str, merge_base: str) -> dict[str, str]:
        """The verification job's merge of the pull request's head onto `before`, when it still matches."""
        if self._verified is None:
            raise GateError('The merge verification job did not succeed.')
        verified = self._verified.get(pull.number)
        if verified is None:
            raise GateError(f'The merge verification job has no merge for #{pull.number}.')
        if verified.error:
            raise GateError(f'The merge verification job could not merge #{pull.number}: {verified.error}')
        if (verified.base, verified.head_sha, verified.merge_base) != (before, pull.head.sha, merge_base):
            raise GateError(f'#{pull.number} changed since the merge verification job merged it.')
        return verified.files

    def for_pull(self, number: int) -> ReviewGhCli:
        """The same reads and status token, for another pull request."""
        return ReviewGhCli(f'{self._owner}/{self._name}', number, self._status_token, self._verified)

    def merge_queue(self, branch: str) -> MergeQueue:
        """Read the queue's entries and the branch head in one query, so the chain is judged on one snapshot."""
        response = _QUEUE_RESPONSE.validate_json(
            self._api(
                '-f',
                f'owner={self._owner}',
                '-f',
                f'name={self._name}',
                '-f',
                f'branch={branch}',
                '-f',
                f'ref=refs/heads/{branch}',
                '-f',
                f'query={_QUEUE_QUERY}',
                'graphql',
            )
        )
        repository = response.data.repository
        if repository.mergeQueue.entries.pageInfo.hasNextPage:
            raise GateError('The merge queue holds more entries than one page.')
        return MergeQueue(base_head=repository.ref.target.oid, entries=repository.mergeQueue.entries.nodes)

    def is_symlink(self, path: str, ref: str) -> bool:
        """Whether `path` is a symbolic link at `ref`, from the listing of its directory.

        The contents API follows a link when asked for the file, but types the link in its directory's listing. A
        directory that does not exist at `ref` holds no link; a commit the repository cannot resolve raises.
        """
        parent, _, name = path.rpartition('/')
        try:
            listing = _ContentListing.validate_json(
                self._api(f'{self._repo}/contents{f"/{quote(parent)}" if parent else ""}?ref={ref}')
            )
        except GateError as error:
            if 'HTTP 404' in str(error) and 'No commit found' not in str(error):
                return False
            raise
        if len(listing) >= MAX_LISTED_ENTRIES:
            raise GateError(f'The directory of {path} lists {MAX_LISTED_ENTRIES} entries or more at {ref[:10]}.')
        return any(entry.name == name and entry.type == 'symlink' for entry in listing)

    def _compared(self, base: str, head: str) -> list[_ComparedFile] | None:
        """The files that differ between two commits; `None` when the list may differ from the commits' own difference.

        The comparison is three-dot, so it equals the difference only when `base` is an ancestor of `head`, and the files
        come in one page.
        """
        compared = _ComparedFiles.model_validate_json(self._api(f'{self._repo}/compare/{base}...{head}?per_page=100'))
        if compared.status not in {'ahead', 'identical'} or len(compared.files) >= 100:
            return None
        return compared.files

    def changed_between(self, base: str, head: str) -> set[str] | None:
        """The paths that differ between two commits, old names of renames included. `None`: not known."""
        files = self._compared(base, head)
        return None if files is None else {path for f in files for path in (f.filename, f.previous_filename) if path}

    def renames_between(self, base: str, head: str) -> dict[str, str] | None:
        """The path at `base` of each file that git sees renamed on the way to `head`, by its path at `head`."""
        files = self._compared(base, head)
        return None if files is None else {f.filename: f.previous_filename for f in files if f.previous_filename}

    def is_ancestor(self, commit: str, descendant: str) -> bool:
        """Whether `descendant` is `commit` or builds on it; a failed read raises."""
        comparison = _CommitComparison.model_validate_json(self._api(f'{self._repo}/compare/{commit}...{descendant}'))
        return comparison.status in {'identical', 'ahead'}

    def pulls_sharing_head(self, pull: ReviewPullRequest) -> list[int]:
        """The other open PRs whose head is this PR's head.

        GitHub keeps every PR's head at `refs/pull/<n>/head`, a closed PR's included. The commit-to-PR
        endpoints list no fork PR, and listing every open PR takes a request per 100 of them.
        """
        listed = subprocess.run(
            ['git', 'ls-remote', 'origin', 'refs/pull/*/head'], capture_output=True, text=True, check=False
        )
        if listed.returncode:
            raise GateError(f'Cannot list pull request heads: {listed.stderr.strip()}')
        candidates = sorted(
            int(ref.split('/')[2])
            for sha, ref in (line.split('\t') for line in listed.stdout.splitlines())
            if sha == pull.head.sha and ref != f'refs/pull/{pull.number}/head'
        )
        return [
            number
            for number in candidates
            if (other := _PullHead.model_validate_json(self._api(f'{self._repo}/pulls/{number}'))).state == 'open'
            and other.head.sha == pull.head.sha
        ]

    def permission(self, login: str) -> str:
        """Fail closed: an account the endpoint cannot resolve has no write access."""
        try:
            permission = _PERMISSION.validate_json(self._api(f'{self._repo}/collaborators/{login}/permission'))
        except GateError as error:
            print(f'No repository permission for @{login}: {error}')
            return 'none'
        return permission.permission

    def issue_events(self) -> list[IssueEvent]:
        """Read every event of the PR's history, force pushes included."""
        pages = _ISSUE_EVENT_PAGES.validate_json(
            self._api('--paginate', '--slurp', f'{self._issue}/events?per_page=100')
        )
        return [event for page in pages for event in page]

    def size(self, pull: ReviewPullRequest) -> Size:
        """Use the same Git-attribute-aware calculation as PR Bots."""
        files = self.file_pages(_SIZED_FILE_PAGES, pull.changed_files, exact=True)
        # Fetch base objects as data only; never check out or execute PR code.
        present = subprocess.run(['git', 'cat-file', '-e', f'{pull.base.sha}^{{commit}}'], capture_output=True)
        if present.returncode:
            fetched = subprocess.run(
                ['git', 'fetch', '--no-tags', '--depth=1', 'origin', pull.base.sha], capture_output=True
            )
            if fetched.returncode:
                raise GateError('Cannot fetch base attributes for size calculation.')
        result = subprocess.run(
            ['bash', str(Path(__file__).with_name('pr_size.sh')), pull.base.sha],
            input=_SIZED_FILES.dump_json(files).decode(),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise GateError(f'Size calculation failed: {result.stderr.strip()}')
        return _SizeResult.model_validate_json(result.stdout).size

    def reviews(self) -> list[Review]:
        """Read every review, including superseded and dismissed decisions."""
        pages = _REVIEW_PAGES.validate_json(self._api('--paginate', '--slurp', f'{self._pull}/reviews?per_page=100'))
        return [review for page in pages for review in page]

    def review_comments(self) -> list[ReviewComment]:
        """Read every inline comment, resolved or not."""
        pages = _COMMENT_PAGES.validate_json(self._api('--paginate', '--slurp', f'{self._pull}/comments?per_page=100'))
        return [comment for page in pages for comment in page]

    def resolved_comment_ids(self) -> set[int]:
        """Read the root comment id of every resolved review thread; REST does not expose resolution."""
        pages = _THREAD_PAGES.validate_json(
            self._api(
                '--paginate',
                '--slurp',
                '-f',
                f'owner={self._owner}',
                '-f',
                f'name={self._name}',
                '-F',
                f'number={self._number}',
                '-f',
                f'query={_THREADS_QUERY}',
                'graphql',
            )
        )
        return {
            comment.databaseId
            for page in pages
            for thread in page.data.repository.pullRequest.reviewThreads.nodes
            if thread.isResolved
            for comment in thread.comments.nodes
        }

    def verified_review_run(self, run_id: int, head: str) -> bool:
        """Only the trusted PR Bots publisher can supply a qualifying marker."""
        run = ReviewRun.model_validate_json(self._api(f'{self._repo}/actions/runs/{run_id}'))
        if not (
            run.path == '.github/workflows/bots.yml'
            # Receipts on heads reviewed before `bots.yml` moved to `pull_request` come from `main`'s copy
            # on `pull_request_target`. `main` no longer has that trigger, so no new run can carry it.
            and run.event in {'pull_request', 'pull_request_target'}
            and run.name == 'PR Bots'
            and run.head_sha == head
            and run.conclusion == 'success'
        ):
            return False
        pages = _JOB_PAGES.validate_json(
            self._api('--paginate', '--slurp', f'{self._repo}/actions/runs/{run_id}/jobs?per_page=100')
        )
        jobs: dict[str, str | None] = {job.name: job.conclusion for page in pages for job in page.jobs}
        return jobs.get('douwebot') == 'success' and jobs.get('Publish douwebot review') == 'success'

    def own_commits(self, base: str, head: str, shas: set[str]) -> set[str]:
        """Return the given SHAs, full or abbreviated, that name a commit this PR adds to its base."""
        if not shas:
            return set()
        pages = _COMMIT_PAGES.validate_json(self._api('--paginate', '--slurp', f'{self._pull}/commits?per_page=100'))
        listed = [commit.sha for page in pages for commit in page]
        own = {sha for sha in shas if any(commit.startswith(sha) for commit in listed)}
        # The endpoint lists at most 250 commits; past that, compare each unmatched SHA with both ends.
        if len(listed) < 250:
            return own
        for sha in shas - own:
            try:
                # The compare endpoint finds a fork's commit only by its full SHA.
                full = Commit.model_validate_json(self._api(f'{self._repo}/commits/{sha}')).sha
                after_base = self._api(f'{self._repo}/compare/{base}...{full}?per_page=1')
                in_head = self._api(f'{self._repo}/compare/{full}...{head}?per_page=1')
            except GateError as error:
                if 'HTTP 404' in str(error) or 'HTTP 422' in str(error):
                    continue
                raise
            if _CommitComparison.model_validate_json(after_base).status in {'ahead', 'diverged'} and (
                _CommitComparison.model_validate_json(in_head).status in {'ahead', 'identical'}
            ):
                own.add(sha)
        return own

    def head_pushes(self, repo: str, ref: str) -> list[Push]:
        """Every recorded update of branch `ref`, newest first, from `repo`, the repository that holds the branch."""
        query = urlencode({'ref': f'refs/heads/{ref}', 'per_page': 100})
        pages = _PUSH_PAGES.validate_json(self._api('--paginate', '--slurp', f'repos/{repo}/activity?{query}'))
        return [push for page in pages for push in page]

    def protected_files(self, sha: str) -> dict[str, str]:
        """The mode and blob of each protected file at a commit; a fork's commits resolve here too."""
        root = _Tree.model_validate_json(self._api(f'{self._repo}/git/trees/{sha}'))
        files = {
            entry.path: f'{entry.mode} {entry.sha}'
            for entry in root.tree
            if entry.path in PROTECTED_ROOT_FILES and entry.type != 'tree'
        }
        directory = next((entry.sha for entry in root.tree if entry.path == '.github' and entry.type == 'tree'), None)
        if directory is None:
            return files
        tree = _Tree.model_validate_json(self._api(f'{self._repo}/git/trees/{directory}?recursive=1'))
        if tree.truncated:
            raise GateError(f'GitHub truncated the `.github/` tree at {sha}.')
        return files | {
            f'.github/{entry.path}': f'{entry.mode} {entry.sha}' for entry in tree.tree if entry.type != 'tree'
        }

    def issue_created_at(self, number: int) -> datetime | None:
        """The issues endpoint also serves pull requests; `None` when the number names neither."""
        try:
            issue = _ISSUE.validate_json(self._api(f'{self._repo}/issues/{number}'))
        except GateError as error:
            if 'HTTP 404' in str(error) or 'HTTP 410' in str(error):
                return None
            raise
        return issue.created_at

    def status(self, head: str, gate: ReviewGate, state: CommitStatus, description: str, url: str) -> None:
        """Latest-per-context commit statuses replace a previous failing verdict."""
        payload: dict[str, str] = {
            'context': REVIEW_CONTEXTS[gate],
            'state': state,
            'description': description,
            'target_url': url,
        }
        # A status POST is idempotent, so a transient failure is safe to retry; a gate left `pending` blocks merges.
        for delay in (*STATUS_RETRY_DELAYS, None):
            try:
                self._api(
                    '--method',
                    'POST',
                    '--input',
                    '-',
                    f'{self._repo}/statuses/{head}',
                    input=json.dumps(payload),
                    token=self._status_token,
                )
            except GateError as error:
                if delay is None or not any(marker in str(error).lower() for marker in TRANSIENT_STATUS_ERRORS):
                    raise
                _sleep(delay)
            else:
                return


def verify_merge_group(
    github: ReviewGitHub, group: str, merge: Callable[[int, str, str, str], dict[str, str]]
) -> dict[int, VerifiedMerge]:
    """Merge the head of each open, unmerged carried pull request that changes a protected path onto its entry's base.

    This runs in a job with no secret, since `merge` hands contributor-controlled objects to git. A group the queue
    does not list yields nothing, and the publisher then fails closed on its own read of the queue.
    """
    try:
        carried = carried_pulls(github.merge_queue(QUEUE_BASE), group)
    except GateError:
        return {}
    verified: dict[int, VerifiedMerge] = {}
    for number, base, _ in carried:
        queued = github.for_pull(number)
        pull = queued.pull_request()
        if pull.merged or pull.state != 'open' or not protected_paths(queued.changed_files()):
            continue
        merge_base = queued.merge_base(base, pull.head.sha)
        try:
            files = merge(number, pull.head.sha, base, merge_base)
        except GateError as error:
            verified[number] = VerifiedMerge(
                base=base, head_sha=pull.head.sha, merge_base=merge_base, error=str(error)[:300]
            )
        else:
            verified[number] = VerifiedMerge(base=base, head_sha=pull.head.sha, merge_base=merge_base, files=files)
    return verified


def main() -> int:
    """Evaluate the verified PR or merge group pinned by the workflow, or merge a group's pull requests."""
    env = os.environ
    repo = env['GITHUB_REPOSITORY']
    if sys.argv[1:] == ['verify']:
        github = ReviewGhCli(repo, 0, '')
        remote = f'https://github.com/{repo}'
        verified = verify_merge_group(
            github,
            env['MERGE_GROUP_SHA'],
            lambda number, head, before, merge_base: merge_protected_files(remote, number, head, before, merge_base),
        )
        Path(env['MERGE_VERIFICATION']).write_bytes(_VERIFIED_MERGES.dump_json(verified))
        return 0
    verified = None
    if (
        env.get('MERGE_GROUP_SHA')
        and env.get('VERIFY_RESULT') == 'success'
        and env.get('DOWNLOAD_OUTCOME') == 'success'
    ):
        try:
            verified = _VERIFIED_MERGES.validate_json(Path(env['MERGE_VERIFICATION']).read_bytes())
        except OSError as error:
            print(f'Unreadable merge verification: {type(error).__name__}.')
        except ValidationError as error:
            print(f'Invalid merge verification: {error.error_count()} errors.')
    github = ReviewGhCli(repo, int(env.get('PR_NUMBER') or '0'), env['GATE_STATUS_TOKEN'], verified)
    return reconcile_reviews(github, env)


if __name__ == '__main__':
    sys.exit(main())
