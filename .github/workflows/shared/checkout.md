---
# Full git history for all pydantic-ai gh-aw workflows.
# Needed for git log / git diff in the agent container.
#
# `pull-request: false` drops gh-aw's `Checkout PR branch` step, so the agent job's setup steps run on the ref the
# workflow started on. A workflow that needs a PR head checks it out in `pre-agent-steps:`, after the setup steps, as
# `pydantic-ai-pr-review.md` does.
checkout:
  fetch-depth: 0
  pull-request: false
---
