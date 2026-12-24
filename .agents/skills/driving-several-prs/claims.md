# Claims

A claim records which manager owns a target, an issue or a PR, so that two managers never pick the
same target. Your setup's instructions name its claims ledger and the commands that read and write
it.

## Choose and claim

1. Before you choose a target, list the active claims. Then check the live signals, because not
   every manager writes to the ledger: each checkout's `git worktree list`, the live PR agents, and
   GitHub. A target with a worktree or a live PR agent is taken, even without a claim. Back-fill a
   claim for it.
2. On GitHub, a target is taken when an open PR already addresses it, when a teammate commented
   that they will take it, or when recent pushes or reviews that no claim of yours explains show
   that a manager elsewhere drives it. Search open PRs on three axes: the same closing issue, the
   same core files or symbols, and the PRs the issue or PR body links.
3. Claim the target before you validate it, not when you start its worktree. A claim made only at
   start-up lets another manager take the target while you validate it.
4. Release a claim yourself when you drop its target without starting a PR agent.

## Who owns a target

A claim and a live agent together own a target.

- A claim without a live agent is stale. Release it; the target is free. Two exceptions keep the
  claim:
  - A claim made for validation, before any worktree, belongs to its manager while that manager is
    live. Ask that manager before you release it.
  - A parked target keeps its claim while its PR is open (or its issue, when it has no PR), no
    worktree has its branch checked out, and your setup's park record for it exists.
- A live agent without a claim owns the target. Back-fill the claim; do not contest it.
- Neither, but live work exists, and the GitHub checks in step 2 of "Choose and claim" found no
  other owner: the manager who noticed the work owns it.
