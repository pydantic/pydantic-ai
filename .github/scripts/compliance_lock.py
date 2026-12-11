"""The compliance-locked files, and the verdict on whether a maintainer approved a change to them.

`tests/models/test_claude_agent_compliance.py` pins what keeps `ClaudeAgentModel` within Anthropic's terms for
using a Claude subscription, and an agent that "fixes" a failing test there could put users' accounts at risk.
`.github/workflows/AGENTS.md` ("PR metadata gates enforce the merge bar") describes `Gate: compliance lock`, which
`review_gates.py` publishes from `verdict` below. This module is locked too, so taking a file off the list, or
loosening the verdict, needs the same approval.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from pr_gates import Verdict

LOCKED_PATHS = frozenset(
    {
        'tests/models/test_claude_agent_compliance.py',
        # The stand-in Claude Code the tests read the options it's started with from.
        'tests/models/claude_code_fake.py',
        '.github/scripts/compliance_lock.py',
    }
)


@dataclass(frozen=True)
class Decision:
    """A reviewer's approval, request for changes, or dismissal of one, in the order GitHub recorded them."""

    reviewer: str
    reviewer_type: str
    state: str
    commit_id: str
    submitted_at: datetime | None


def verdict(
    *,
    changed_paths: Iterable[str],
    author: str,
    head_sha: str,
    decisions: Sequence[Decision],
    is_maintainer: Callable[[str], bool],
    head_pushes: Callable[[], list[datetime]],
    force_pushes: Callable[[], list[datetime]],
) -> Verdict:
    """A change to a file in `LOCKED_PATHS` needs an approving review of the head from a maintainer other than its author.

    The two people are the PR's author and the approver; who pushed to the branch doesn't count. A maintainer's agents
    open and push PRs as that maintainer, so another maintainer approves those, and a maintainer's approval counts on a
    PR someone else opened even after their agents pushed to it.

    The review counts when GitHub records it on the current head, from a `User` with write access who didn't open the
    PR, and after GitHub last received that head: after the newest push of it to the PR's branch in the repository
    activity log (`head_pushes`), and after any force push (`force_pushes`). The time check exists because GitHub can
    move an earlier review's `commit_id` to the head on a later push (seen on #12375), and an approval from before the
    head arrived can't have reviewed it. It's the newest push, since a branch can leave a commit and return to it later,
    by a force push and then a fast-forward. The activity log is GitHub's own record, which deleting workflow runs
    doesn't change; commit dates are the author's, so they aren't read.

    `decisions` are in the order GitHub recorded them, so a maintainer's later request for changes withdraws their
    earlier approval, and a dismissal withdraws the approval it dismissed.
    """
    locked = sorted(set(changed_paths) & LOCKED_PATHS)
    if not locked:
        return Verdict(summary=['No compliance-locked file changed.'])
    changes = f'Changes compliance-locked {", ".join(locked)}'
    latest = {decision.reviewer: decision for decision in decisions}
    approvals = [
        decision
        for decision in latest.values()
        if decision.state == 'APPROVED'
        and decision.commit_id == head_sha
        and decision.submitted_at is not None
        and decision.reviewer != author
        and decision.reviewer_type == 'User'
        and is_maintainer(decision.reviewer)
    ]
    if not approvals:
        return Verdict(failures=[f'{changes}: a maintainer other than its author approves this head in a review.'])
    pushes = head_pushes()
    if not pushes:
        return Verdict(failures=[f"{changes}: the repository activity log shows no push of this PR's head."])
    pushed = max([*pushes, *force_pushes()])
    current = [d for d in approvals if d.submitted_at is not None and d.submitted_at > pushed]
    if not current:
        return Verdict(
            failures=[f"{changes}: its approval predates the head's last push; a maintainer approves the head again."]
        )
    approver = max(current, key=lambda d: d.submitted_at or pushed).reviewer
    return Verdict(summary=[f'@{approver} approved the compliance-locked changes on this head.'])
