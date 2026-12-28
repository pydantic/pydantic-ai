#!/usr/bin/env bash
# Checks one open pull request for PR Guard; `pr_guard_sweep.py` runs it once per pull request that an
# opened, reopened, ready-for-review or edited event changed since the last sweep. The
# `GITHUB_EVENT_*` variables describe the pull request and the event: `GITHUB_EVENT_SENDER_LOGIN`
# is the user who acted. It exits 1, leaving the pull request untouched, when GitHub cannot answer.
set -euo pipefail

PR_NUMBER="${GITHUB_EVENT_PULL_REQUEST_NUMBER}"
PR_AUTHOR="${GITHUB_EVENT_PULL_REQUEST_USER_LOGIN}"
AUTHOR_ASSOCIATION="${GITHUB_EVENT_PULL_REQUEST_AUTHOR_ASSOCIATION}"

echo "PR #${PR_NUMBER} by ${PR_AUTHOR} (${AUTHOR_ASSOCIATION})"

# `edited` also fires on closed and merged PRs (e.g. an author updating
# the description before reopening, as the close comment suggests, or a
# bot rewriting the description). Nothing to check, and `gh pr close`
# on an already-closed PR would fail the job.
if [ "${GITHUB_EVENT_PULL_REQUEST_STATE}" != "open" ]; then
  echo "PR is ${GITHUB_EVENT_PULL_REQUEST_STATE}, skipping checks."
  exit 0
fi

# Skip draft PRs — authors may create drafts to save progress
if [ "${GITHUB_EVENT_PULL_REQUEST_DRAFT}" = "true" ]; then
  echo "PR is a draft, skipping checks."
  exit 0
fi

# Only check PRs targeting the default branch. GitHub interprets closing
# keywords ("Fixes #123") *only* on default-branch PRs; on any other base
# branch they're ignored and closingIssuesReferences is always empty, so
# enforcing the issue-link policy there would close validly-linked PRs (e.g.
# a fix targeting a maintenance branch). Fail open if either value is empty.
if [ -z "${DEFAULT_BRANCH}" ] || [ -z "${GITHUB_EVENT_PULL_REQUEST_BASE_REF}" ] || [ "${GITHUB_EVENT_PULL_REQUEST_BASE_REF}" != "${DEFAULT_BRANCH}" ]; then
  echo "PR base '${GITHUB_EVENT_PULL_REQUEST_BASE_REF}' is not the default branch '${DEFAULT_BRANCH}'; skipping checks."
  exit 0
fi

# Maintainer bypass
if [[ "$AUTHOR_ASSOCIATION" == "MEMBER" || "$AUTHOR_ASSOCIATION" == "OWNER" || "$AUTHOR_ASSOCIATION" == "COLLABORATOR" ]]; then
  echo "Author is a maintainer/collaborator, skipping checks."
  exit 0
fi

# Prints a login's role on this repo, and fails when the API can't say (rate limit,
# outage). `gh api` writes an HTTP error's JSON body to stdout, so the previous
# `$(gh api ... || echo "unknown")` captured that body as the "role": on #9370 a
# rate-limited lookup returned the error text, every bypass below missed, and a
# maintainer's PR was closed for not linking an issue.
repo_role() {
  local role
  role=$(gh api "repos/${REPO}/collaborators/$1/permission" --jq '.role_name' 2>/dev/null) || return 1
  echo "$role"
}

# Prints whether a login has triage-or-higher access to this repo, then whether it has
# write-or-higher access (`true` or `false` each), then its role name, and fails like
# `repo_role`. `.user.permissions` answers for every role: a custom role's `role_name` is
# its own name, such as `maintain_with_advisories` (#15444), which no list of role names
# matches, and `.permission` reports triage as `read`.
repo_access() {
  local access
  access=$(gh api "repos/${REPO}/collaborators/$1/permission" --jq '"\(.user.permissions.triage) \(.user.permissions.push) \(.role_name)"' 2>/dev/null) || return 1
  echo "$access"
}

# Closing a PR is a judgement about who opened or reopened it, so it needs an
# answer the API actually gave. Without one, stop without acting: the PR stays
# open, the sweep fails visibly, and the next sweep checks again.
cannot_verify() {
  echo "::error::$1 (GitHub API error or rate limit); leaving PR #${PR_NUMBER} untouched. The next sweep checks it again."
  exit 1
}

# Author repo-role bypass. The webhook's `author_association` is unreliable — it
# can report CONTRIBUTOR for a genuine org member/collaborator (observed on #6359:
# `dsfaccini`, a public org member with `maintain` role, came through as
# CONTRIBUTOR, so the bypass above missed and the PR was wrongly closed). Confirm
# the author's actual access to THIS repo via the API (see `repo_access`) and skip
# for triage-or-higher, custom roles included.
# A role below triage continues the checks and an unreadable one stops the run
# without acting, so an external contributor can never gain a bypass this way.
if ! AUTHOR_ACCESS=$(repo_access "$PR_AUTHOR"); then
  cannot_verify "Could not read ${PR_AUTHOR}'s role on this repo"
fi
read -r AUTHOR_CAN_TRIAGE _ AUTHOR_ROLE <<< "$AUTHOR_ACCESS"
case "$AUTHOR_CAN_TRIAGE" in
  true)
    echo "Author ${PR_AUTHOR} has ${AUTHOR_ROLE} access to this repo; skipping checks."
    exit 0
    ;;
  *)
    echo "Author ${PR_AUTHOR} repo role: ${AUTHOR_ROLE}; continuing checks."
    ;;
esac

# Trusted-actor bypass. AUTHOR_ASSOCIATION above is the PR *author's*
# relationship to the repo, so without this the guard re-closes a
# contributor PR every time a maintainer acts on it: reopening it, or
# editing its title/body (`reopened` and `edited` both re-run this
# workflow, so a reopen-only bypass gets undone by the next edit). When
# the person who triggered this run isn't the author, confirm they have
# triage-or-higher access on *this* repo and, if so, treat their action
# as a deliberate decision to keep the PR open and skip the checks.
#   - We read `role_name`, not the legacy `permission` (which collapses
#     triage into read), so a triager — who can legitimately reopen —
#     still counts.
#   - We require `sender != author` and a base-repo role because GitHub
#     also lets a collaborator on the contributor's *fork* reopen the PR;
#     `sender != author` alone isn't proof of base-repo trust.
#   - If the role can't be determined, err toward respecting the action:
#     this is a courtesy gate (trivially satisfied by linking any open
#     issue), not a security boundary, and a deliberate maintainer action
#     shouldn't be undone by a transient API hiccup.
# The author acting on their own PR (e.g. the `opened` event, where the
# sender is always the author) still gets checked, so the issue-link
# policy can't be bypassed this way.
if [ "${GITHUB_EVENT_SENDER_LOGIN}" != "$PR_AUTHOR" ]; then
  SENDER_ROLE=$(repo_role "$GITHUB_EVENT_SENDER_LOGIN") || SENDER_ROLE="unknown"
  case "$SENDER_ROLE" in
    read | none)
      echo "Event triggered by ${GITHUB_EVENT_SENDER_LOGIN} (role: ${SENDER_ROLE}, no write access); continuing checks."
      ;;
    *)
      echo "Event triggered by ${GITHUB_EVENT_SENDER_LOGIN} (role: ${SENDER_ROLE}); a trusted collaborator acted on this PR, skipping checks."
      exit 0
      ;;
  esac
fi

# Durable-reopen bypass. The bypass above only holds while the trusted
# actor is the one triggering the run, so a maintainer's reopen survives
# exactly until the author touches their own PR again: that `edited` event
# arrives with `sender == author`, the block above is skipped, and the
# guard closes the PR a maintainer deliberately reopened (observed on
# #6885, re-closed 46s after the author renamed it). A reopen is a
# decision about the PR, not about the event that carried it, so it has to
# outlive its own run: once a trusted actor has reopened this PR, the
# guard never closes it again. The timeline is that decision's only
# durable record — look for a `reopened` event whose actor has
# triage-or-higher access on *this* repo (the same `repo_access` signal the
# author bypass uses; a collaborator on the contributor's fork can reopen
# too, and must not count). An unreadable timeline or role stops the run
# without acting (see `cannot_verify`): closing on a guess would undo a
# reopen the API failed to report.
if ! REOPEN_TIMELINE=$(gh api "repos/${REPO}/issues/${PR_NUMBER}/timeline" --paginate --jq '.[] | select(.event == "reopened") | .actor.login' 2>/dev/null); then
  cannot_verify "Could not read the timeline of PR #${PR_NUMBER}"
fi
REOPEN_ACTORS=$(sort -u <<< "$REOPEN_TIMELINE")
for REOPEN_ACTOR in $REOPEN_ACTORS; do
  if ! REOPEN_ACCESS=$(repo_access "$REOPEN_ACTOR"); then
    cannot_verify "Could not read ${REOPEN_ACTOR}'s role on this repo"
  fi
  read -r REOPEN_CAN_TRIAGE _ REOPEN_ROLE <<< "$REOPEN_ACCESS"
  case "$REOPEN_CAN_TRIAGE" in
    true)
      echo "PR was previously reopened by ${REOPEN_ACTOR} (role: ${REOPEN_ROLE}); a trusted collaborator deliberately kept this PR open, skipping checks."
      exit 0
      ;;
    *)
      echo "PR was previously reopened by ${REOPEN_ACTOR} (role: ${REOPEN_ROLE}, no triage access); continuing checks."
      ;;
  esac
done

# Pydantic's own GitHub Apps that open PRs:
#   - pydanty[bot]: the autonomous agent that opens PRs from issues.
#   - montybot-pydantic[bot]: the team's agent, opening PRs a maintainer asked for.
# A GitHub App's `role_name` on the repo is always empty and it has no triage
# access, so the author and reopen bypasses above never match them (#13240, montybot's, was closed as a duplicate that way).
# Their PRs are never auto-closed for duplication; instead a team app's PR
# supersedes a competing PR opened within WINDOW_SECONDS before it (see the loop
# below). Exact logins, not a `*[bot]` glob, so a bot installed later doesn't
# inherit this.
TEAM_APP_LOGINS=("pydanty[bot]" "montybot-pydantic[bot]")
is_team_app() {
  local login
  for login in "${TEAM_APP_LOGINS[@]}"; do
    [ "$1" = "$login" ] && return 0
  done
  return 1
}
WINDOW_SECONDS=600
IS_TEAM_APP_PR="false"
if is_team_app "$PR_AUTHOR"; then
  IS_TEAM_APP_PR="true"
fi
PR_CREATED_EPOCH=$(date -u -d "$GITHUB_EVENT_PULL_REQUEST_CREATED_AT" +%s)

DOCS_ONLY_STATUS=""
classify_changed_files() {
  if [ -n "$DOCS_ONLY_STATUS" ]; then
    return
  fi

  local changed_files changed_file
  if ! changed_files=$(gh api "repos/${REPO}/pulls/${PR_NUMBER}/files?per_page=100" --paginate --jq '.[].filename') || [ -z "$changed_files" ]; then
    DOCS_ONLY_STATUS="unknown"
    return
  fi

  DOCS_ONLY_STATUS="docs_only"
  while IFS= read -r changed_file; do
    case "$changed_file" in
      docs/*|*.md) ;;
      *) DOCS_ONLY_STATUS="not_docs"; return ;;
    esac
  done <<< "$changed_files"
}

# Helper: close a contributor PR that doesn't link to any existing issue.
# Only external contributors reach this point (maintainers/collaborators
# bypass above). Exemptions:
#   - bot authors (pydanty, dependabot, etc.) — they never file issues first
#   - docs-only changes — small doc fixes are welcome without an issue
close_for_missing_issue() {
  case "$PR_AUTHOR" in
    *"[bot]")
      echo "Author ${PR_AUTHOR} is a bot; not closing for missing issue link."
      return 0
      ;;
  esac

  classify_changed_files
  if [ "$DOCS_ONLY_STATUS" = "unknown" ]; then
    echo "Could not determine changed files; not closing for missing issue link."
    return 0
  fi
  if [ "$DOCS_ONLY_STATUS" = "docs_only" ]; then
    echo "PR only touches documentation; not closing for missing issue link."
    return 0
  fi

  echo "Closing PR #${PR_NUMBER} — no linked issue."
  COMMENT=$(printf '%s\n\n%s\n\n%s\n\n%s' \
    "Thanks for the contribution! To make sure changes are discussed before code is written, we ask that every PR references an existing issue with a closing keyword (e.g. \`Fixes #1234\`) in its description, so this PR has been closed automatically." \
    "If there's no issue for this yet, please open one (e.g. a bug report with a reproducible example) and wait for a maintainer to respond. Opening an issue isn't enough on its own: a PR that links it is closed the same way until a maintainer has commented on the issue, labeled it or assigned it to you. Then reference the issue in this PR's description and reopen the PR." \
    "Documentation-only fixes are exempt and don't need an issue." \
    "Feel free to ping our team if you think this was closed in error.")
  # Comment before closing so the PR can never end up closed without an
  # explanation; if commenting fails, set -e stops us and the PR stays open.
  gh pr comment "$PR_NUMBER" --repo "$REPO" --body "$COMMENT"
  gh pr close "$PR_NUMBER" --repo "$REPO"
}

# Succeeds when a maintainer has engaged on issue $1: commented on it, labeled it
# or assigned it. The issue's author may open a PR for it without being assigned
# only then; otherwise filing an issue is a way past the assignment rule that needs
# nobody's sign-off (#12483 linked #12482, which its author filed one second
# earlier, right after this guard closed their previous PR). Engagement needs
# write-or-higher access on this repo (see `repo_access`), custom roles included.
# Triage, which the bypasses above trust, doesn't count: labeling issues is that
# role's routine work, not a maintainer's sign-off. Bots never count either: pydanty triages every new issue, commenting,
# labeling and assigning a maintainer, before any maintainer has read it. Bots are
# skipped before the role lookup, which 404s for them. An unreadable timeline or
# role stops the run without acting (see `cannot_verify`).
maintainer_engaged() {
  local timeline actor access can_write role
  if ! timeline=$(gh api "repos/${REPO}/issues/$1/timeline" --paginate --jq '.[] | select(.event == "commented" or .event == "labeled" or .event == "assigned") | .actor.login' 2>/dev/null); then
    cannot_verify "Could not read the timeline of issue #$1"
  fi
  for actor in $(sort -u <<< "$timeline"); do
    case "$actor" in
      *"[bot]" | github-actions)
        continue
        ;;
    esac
    if ! access=$(repo_access "$actor"); then
      cannot_verify "Could not read ${actor}'s role on this repo"
    fi
    read -r _ can_write role <<< "$access"
    case "$can_write" in
      true)
        echo "${actor} (role: ${role}) has engaged on issue #$1."
        return 0
        ;;
    esac
  done
  return 1
}

# Ask GitHub which issues this PR would close, rather than parsing the
# body ourselves: GitHub's own parser is the authority on closing-keyword
# syntax ("Fixes #123", "Fixes: #123", "Fixes owner/repo#123", full issue
# URLs) and only counts references that resolve to real issues. Closed
# issues are included (with state CLOSED), so the checks below still see
# them. References to issues in other repos don't count: the policy
# requires an issue in this repo. If the query fails, set -e fails the
# job and the PR is left open.
fetch_linked_issues() {
  gh api graphql \
    -f owner="${REPO%/*}" -f name="${REPO#*/}" -F number="$PR_NUMBER" \
    -f query='
      query($owner: String!, $name: String!, $number: Int!) {
        repository(owner: $owner, name: $name) {
          pullRequest(number: $number) {
            closingIssuesReferences(first: 100) {
              nodes { number repository { nameWithOwner } }
            }
          }
        }
      }' \
    --jq ".data.repository.pullRequest.closingIssuesReferences.nodes[] | select(.repository.nameWithOwner == \"${REPO}\") | .number"
}

ISSUE_NUMBERS=$(fetch_linked_issues)

# GitHub resolves closing references asynchronously, so a query right
# after a PR is opened, edited or marked ready can come back empty. A
# single 30s re-check was not enough: #9449, #9450, #9451, #9453 and
# #9899 all had `Closes #N` in the body and were closed anyway.
# Closing is destructive, so keep polling for a minute before acting on it.
for ATTEMPT in 1 2 3 4 5 6; do
  [ -n "$ISSUE_NUMBERS" ] && break
  echo "No linked issues found; re-checking in 10s (attempt ${ATTEMPT}/6) in case GitHub hasn't resolved references yet."
  sleep 10
  ISSUE_NUMBERS=$(fetch_linked_issues)
done

if [ -z "$ISSUE_NUMBERS" ]; then
  echo "No linked issues found in PR body."
  close_for_missing_issue
  exit 0
fi

echo "Found linked issues: $ISSUE_NUMBERS"

FOUND_OPEN_ISSUE="false"
FOUND_CLOSED_ISSUE="false"
for ISSUE_NUM in $ISSUE_NUMBERS; do
  echo ""
  echo "--- Checking issue #${ISSUE_NUM} ---"

  # Issues come from closingIssuesReferences, so they are known to exist;
  # a fetch failure here is transient. Let set -e fail the job (leaving
  # the PR open) rather than treating the reference as unresolved, which
  # could get a validly-linked PR closed.
  ISSUE_JSON=$(gh api "repos/${REPO}/issues/${ISSUE_NUM}")

  # Skip if this is actually a pull request
  IS_PR=$(echo "$ISSUE_JSON" | jq 'has("pull_request")')
  if [ "$IS_PR" = "true" ]; then
    echo "#${ISSUE_NUM} is a pull request, not an issue. Skipping."
    continue
  fi

  # Skip closed issues — duplicate check only applies to open issues
  ISSUE_STATE=$(echo "$ISSUE_JSON" | jq -r '.state')
  if [ "$ISSUE_STATE" != "open" ]; then
    echo "Issue #${ISSUE_NUM} is ${ISSUE_STATE}, skipping."
    FOUND_CLOSED_ISSUE="true"
    continue
  fi

  FOUND_OPEN_ISSUE="true"
  ISSUE_AUTHOR=$(echo "$ISSUE_JSON" | jq -r '.user.login')

  # Contributors should discuss and be assigned an issue before opening
  # a PR. Bot authors are exempt, and so is the issue's author once a
  # maintainer has engaged on it.
  if [[ "$PR_AUTHOR" != *"[bot]" ]]; then
    classify_changed_files
    case "$DOCS_ONLY_STATUS" in
      unknown)
        echo "Could not determine changed files; not closing for missing issue assignment."
        ;;
      docs_only)
        echo "PR only touches documentation; not requiring issue assignment."
        ;;
      not_docs)
        ASSIGNEES=$(echo "$ISSUE_JSON" | jq -r '[.assignees[].login] | join(",")')
        if echo ",$ASSIGNEES," | grep -qF ",${PR_AUTHOR},"; then
          echo "Issue #${ISSUE_NUM} is assigned to ${PR_AUTHOR}."
        elif [ "$PR_AUTHOR" = "$ISSUE_AUTHOR" ] && maintainer_engaged "$ISSUE_NUM"; then
          echo "${PR_AUTHOR} opened issue #${ISSUE_NUM} and a maintainer has engaged on it; not requiring assignment."
        else
          echo "Closing PR #${PR_NUMBER} — issue #${ISSUE_NUM} is not assigned to ${PR_AUTHOR}."
          if [ "$PR_AUTHOR" = "$ISSUE_AUTHOR" ]; then
            COMMENT=$(printf '%s\n\n%s' \
              "Thanks for the contribution! Before a PR for an issue you opened can stay open, a maintainer needs to have commented on the issue, labeled it or assigned it, so changes are discussed before code is written." \
              "No maintainer has done so on [issue #${ISSUE_NUM}](https://github.com/${REPO}/issues/${ISSUE_NUM}) yet, so this PR has been closed automatically. Once one has, reopen this PR.")
          else
            COMMENT=$(printf '%s\n\n%s' \
              "Thanks for your interest in this issue! To avoid duplicate effort, please wait to be assigned before opening a PR." \
              "This PR has been closed automatically because [issue #${ISSUE_NUM}](https://github.com/${REPO}/issues/${ISSUE_NUM}) is not assigned to you. If you believe this was closed in error, please comment on the issue and a maintainer can reassess.")
          fi
          gh pr comment "$PR_NUMBER" --repo "$REPO" --body "$COMMENT"
          gh pr close "$PR_NUMBER" --repo "$REPO"
          exit 0
        fi
        ;;
    esac
  fi

  # Check for duplicate/blocking PRs after validating issue ownership.
  # As with the current PR's linked issues, ask GitHub which open PRs
  # would close this issue instead of regex-matching PR bodies, so all
  # closing syntaxes (and manually linked PRs) are recognized. Bot
  # logins get their "[bot]" suffix restored to match the REST-style
  # logins used elsewhere (TEAM_APP_LOGINS, ISSUE_AUTHOR).
  # Only PRs created before this one can block it: two PRs racing each
  # other's guard runs would otherwise both see the other as open and
  # both get closed, and a newer PR (e.g. a team app's, deliberately left
  # alongside an older human PR) must not close the older one when an
  # edit re-triggers the guard. The team-app supersede logic below is
  # unaffected: it only ever targets PRs opened before the app's.
  echo "Checking for existing PRs targeting issue #${ISSUE_NUM}..."

  BLOCKING_PRS=""
  FOUND_STALE_PR="false"
  MATCHING_PRS=$(gh api graphql \
    -f owner="${REPO%/*}" -f name="${REPO#*/}" -F number="$ISSUE_NUM" \
    -f query='
      query($owner: String!, $name: String!, $number: Int!) {
        repository(owner: $owner, name: $name) {
          issue(number: $number) {
            closedByPullRequestsReferences(first: 100) {
              nodes {
                number
                state
                createdAt
                repository { nameWithOwner }
                author { __typename login }
                labels(first: 100) { nodes { name } }
              }
            }
          }
        }
      }' \
    --jq ".data.repository.issue.closedByPullRequestsReferences.nodes[]
      | select(.state == \"OPEN\" and .repository.nameWithOwner == \"${REPO}\" and .number != ${PR_NUMBER} and .createdAt < \"${GITHUB_EVENT_PULL_REQUEST_CREATED_AT}\")
      | {number, created_at: .createdAt, user: {login: (if .author.__typename == \"Bot\" then .author.login + \"[bot]\" else .author.login end)}, labels: [.labels.nodes[]]}")

  while IFS= read -r PR_JSON; do
    [ -z "$PR_JSON" ] && continue
    EXISTING_PR_NUM=$(echo "$PR_JSON" | jq -r '.number')
    EXISTING_PR_AUTHOR=$(echo "$PR_JSON" | jq -r '.user.login')
    echo "Found PR #${EXISTING_PR_NUM} by ${EXISTING_PR_AUTHOR} that references issue #${ISSUE_NUM}."

    # Check if the existing PR has the Stale label
    HAS_STALE=$(echo "$PR_JSON" | jq '[.labels[].name] | any(. == "Stale")')
    if [ "$HAS_STALE" = "true" ]; then
      echo "PR #${EXISTING_PR_NUM} is stale. Allowing new PR to supersede."
      FOUND_STALE_PR="true"
      continue
    fi

    # A team app's own PR is never closed here. Instead it supersedes a
    # competing PR that opened within WINDOW_SECONDS before it, unless
    # that PR belongs to the issue author (who keeps priority).
    if [ "$IS_TEAM_APP_PR" = "true" ]; then
      if is_team_app "$EXISTING_PR_AUTHOR"; then
        echo "PR #${EXISTING_PR_NUM} is also a team app's (${EXISTING_PR_AUTHOR}); leaving it."
        continue
      fi
      if [ "$EXISTING_PR_AUTHOR" = "$ISSUE_AUTHOR" ]; then
        echo "PR #${EXISTING_PR_NUM} is by the issue author (${ISSUE_AUTHOR}); leaving both open for a maintainer."
        continue
      fi
      EXISTING_EPOCH=$(date -u -d "$(echo "$PR_JSON" | jq -r '.created_at')" +%s)
      DELTA=$(( PR_CREATED_EPOCH - EXISTING_EPOCH ))
      if [ "$DELTA" -ge 0 ] && [ "$DELTA" -le "$WINDOW_SECONDS" ]; then
        echo "${PR_AUTHOR} PR #${PR_NUMBER} opened ${DELTA}s after PR #${EXISTING_PR_NUM} (<= ${WINDOW_SECONDS}s); superseding it."
        SUPERSEDE_COMMENT=$(printf '%s\n\n%s' \
          "An automated pull request from @${PR_AUTHOR} addressing issue #${ISSUE_NUM} opened within ~10 minutes of this one, so it is taking precedence and this PR has been closed to avoid duplicate effort." \
          "Thanks for contributing — if you'd like to keep working on this, please comment on [issue #${ISSUE_NUM}](https://github.com/${REPO}/issues/${ISSUE_NUM}) and a maintainer can help coordinate.")
        gh pr comment "$EXISTING_PR_NUM" --repo "$REPO" --body "$SUPERSEDE_COMMENT"
        gh pr close "$EXISTING_PR_NUM" --repo "$REPO"
      else
        echo "PR #${EXISTING_PR_NUM} opened more than ${WINDOW_SECONDS}s before ${PR_AUTHOR}'s; leaving both open for a maintainer."
      fi
      continue
    fi

    # Collect all non-stale blocking PRs
    if [ -z "$BLOCKING_PRS" ]; then
      BLOCKING_PRS="#${EXISTING_PR_NUM}"
    else
      BLOCKING_PRS="${BLOCKING_PRS}, #${EXISTING_PR_NUM}"
    fi
  done <<< "$MATCHING_PRS"

  if [ "$IS_TEAM_APP_PR" != "true" ] && [ -n "$BLOCKING_PRS" ]; then
    echo "Closing PR #${PR_NUMBER} — issue #${ISSUE_NUM} already has active PRs: ${BLOCKING_PRS}"

    COMMENT=$(printf '%s\n\n%s\n\n%s' \
      "Thanks for your interest in this issue! However, there are already open PRs addressing issue #${ISSUE_NUM}: ${BLOCKING_PRS}." \
      "To avoid duplicate efforts, this PR has been closed. If you'd like to contribute, you can review the existing PRs or share your thoughts on [issue #${ISSUE_NUM}](https://github.com/${REPO}/issues/${ISSUE_NUM})." \
      "If you believe the existing PRs are inactive, please comment on the issue and a maintainer can reassess.")
    gh pr comment "$PR_NUMBER" --repo "$REPO" --body "$COMMENT"
    gh pr close "$PR_NUMBER" --repo "$REPO"
    exit 0
  fi

  if [ "$FOUND_STALE_PR" = "true" ]; then
    echo "All existing PRs for issue #${ISSUE_NUM} are stale. Allowing new PR."
  fi

done

# If none of the referenced numbers resolved to an actual issue (open or
# closed), the PR is effectively unlinked — same policy as no keywords at all.
if [ "$FOUND_OPEN_ISSUE" = "false" ] && [ "$FOUND_CLOSED_ISSUE" = "false" ]; then
  echo "No referenced numbers resolved to actual issues."
  close_for_missing_issue
  exit 0
fi

# If we found closed issues but no open ones, close the PR (team app PRs are exempt).
if [ "$IS_TEAM_APP_PR" != "true" ] && [ "$FOUND_CLOSED_ISSUE" = "true" ] && [ "$FOUND_OPEN_ISSUE" = "false" ]; then
  echo "All referenced issues are closed. Closing PR."
  gh pr comment "$PR_NUMBER" --repo "$REPO" --body "All issues referenced by this PR are already closed. If you believe an issue should be reopened, please comment on it first."
  gh pr close "$PR_NUMBER" --repo "$REPO"
fi
