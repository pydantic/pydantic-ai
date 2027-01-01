#!/bin/bash
# Append one decision entry to .claude/skills/branch-context/pr-decisions.md in the worktree
# this is called from (the working directory's toplevel), not the one the script lives in.
#
# Preferred (named flags — resistant to arg-order mistakes):
#   append-pr-decision.sh \
#     --title "thread #123: use kwargs not positional" \
#     --decision "Reviewer suggestion adopted: kwargs-only for new param" \
#     --why "Reduces breakage risk at call sites" \
#     --source "https://github.com/pydantic/pydantic-ai/pull/4567#discussion_r987654" \
#     [--iter 3] [--supersedes "..."]
#
# Positional (compat):
#   append-pr-decision.sh <title> <decision> <why> <source> [iteration] [supersedes]
#
# Source is a URL, or relay:<sender>@<YYYY-MM-DDTHH:MMZ> for a decision relayed in chat.
#
# Field order in the file is always: title, decision, why, source, iter.
# Do NOT pass iteration as the second positional arg — that mangles the entry.

set -euo pipefail

TITLE=""
DECISION=""
WHY=""
SOURCE=""
ITER="-"
SUPERSEDES=""

usage() {
    cat >&2 <<'EOF'
Usage:
  append-pr-decision.sh --title T --decision D --why W --source SOURCE [--iter N] [--supersedes S]
  append-pr-decision.sh <title> <decision> <why> <source> [iteration] [supersedes]

SOURCE is a URL, or relay:<sender>@<YYYY-MM-DDTHH:MMZ> for a decision relayed in chat.
<sender> is the GitHub login of the person who made the decision,
design-review for a decision made in design review with no single person
to name, or the role maintainer when neither applies. Never use an internal
agent or session name: the PR body publishes it.

Named flags are preferred. Positional order is title, decision, why, source
(NOT title, iter, decision, ...).
EOF
    exit 1
}

if [[ $# -eq 0 ]]; then
    usage
fi

# Named-flag path if first arg starts with -
if [[ "${1:-}" == -* ]]; then
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help) usage ;;
            --title) TITLE="${2:?}"; shift 2 ;;
            --decision) DECISION="${2:?}"; shift 2 ;;
            --why) WHY="${2:?}"; shift 2 ;;
            --source) SOURCE="${2:?}"; shift 2 ;;
            --iter|--iteration) ITER="${2:?}"; shift 2 ;;
            --supersedes) SUPERSEDES="${2:?}"; shift 2 ;;
            *)
                echo "error: unknown option $1" >&2
                usage
                ;;
        esac
    done
else
    # Named-flag mode triggers only on a leading flag, so `"$title" --decision D ...` parses
    # as positional and writes the literal "--decision" into a field. Fail instead.
    for arg in "$@"; do
        if [[ "$arg" == --* ]]; then
            echo "error: '$arg' looks like a named flag, but this call parsed as positional." >&2
            echo "       Flags are only honoured when the FIRST argument is one." >&2
            echo "       Pass every field as a flag, or none of them." >&2
            usage
        fi
    done

    if [[ $# -lt 4 ]]; then
        usage
    fi
    TITLE="$1"
    DECISION="$2"
    WHY="$3"
    SOURCE="$4"
    ITER="${5:--}"
    SUPERSEDES="${6:-}"
fi

if [[ -z "$TITLE" || -z "$DECISION" || -z "$WHY" || -z "$SOURCE" ]]; then
    echo "error: --title, --decision, --why, and --source are required" >&2
    usage
fi

validate_field() {
    local label="$1" value="$2"
    if [[ "$value" == *$'\n'* || "$value" == *$'\r'* ]] || \
        LC_ALL=C grep -q '[[:cntrl:]]' <<< "$value"; then
        echo "error: $label must be one line without control characters" >&2
        exit 1
    fi
}

validate_field 'title' "$TITLE"
validate_field 'decision' "$DECISION"
validate_field 'why' "$WHY"
validate_field 'source' "$SOURCE"
validate_field 'iteration' "$ITER"
validate_field 'supersedes' "$SUPERSEDES"

# Static helpers can be reached through any harness skill root. All harnesses
# share the Claude compatibility directory as the branch-local live-state home.
WORKTREE="$(git rev-parse --show-toplevel 2>/dev/null)" || {
    echo 'error: run this helper from inside a git worktree' >&2
    exit 1
}
DIR="$WORKTREE/.claude/skills/branch-context"
FILE="$DIR/pr-decisions.md"

# One implementation of the import test, in check-autoload-safety.sh. Duplicating
# the pattern here is how the two copies drifted the first time. The check needs a
# file to resolve relative paths against, so hand it one inside the live directory.
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
reject_import_syntax() {
    local label="$1" value="$2" probe checker
    checker="$SELF_DIR/check-autoload-safety.sh"
    if [ ! -x "$checker" ]; then
        echo "error: cannot find $checker; refusing to write unchecked text" >&2
        exit 1
    fi
    # Not initialized yet -- let the friendlier "initialize branch context" error below win.
    [ -d "$DIR" ] || return 0
    probe="$(mktemp "$DIR/.autoload-check.XXXXXX")"
    printf '%s\n' "$value" > "$probe"
    if ! "$checker" "$probe" >/dev/null 2>&1; then
        rm -f "$probe"
        echo "error: $label must not contain an active @-import" >&2
        echo "       Write the reference without its leading @ before writing autoloaded branch context." >&2
        exit 1
    fi
    rm -f "$probe"
}

reject_import_syntax 'title' "$TITLE"
reject_import_syntax 'decision' "$DECISION"
reject_import_syntax 'why' "$WHY"
reject_import_syntax 'source' "$SOURCE"
reject_import_syntax 'iteration' "$ITER"
reject_import_syntax 'supersedes' "$SUPERSEDES"
if [[ "$TITLE" == *' · '* || "$ITER" == *' · '* ]]; then
    echo "error: title and iteration must not contain the decision-header separator" >&2
    exit 1
fi

# Source is the load-bearing field — an entry whose link doesn't resolve can't be traced back,
# and it's the field prose lands in when positional args go in the wrong order.
# A relayed decision has no URL; the sender and UTC time let a later agent find the session.
RELAY_FORM='relay:<sender>@<YYYY-MM-DDTHH:MMZ>'
case "$SOURCE" in
    http://*|https://*) ;;
    relay:*)
        if [[ ! "$SOURCE" =~ ^relay:[A-Za-z0-9._-]+@[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}Z$ ]]; then
            echo "error: a relay source must read $RELAY_FORM, with the UTC time, got: $SOURCE" >&2
            exit 1
        fi
        ;;
    *)
        echo "error: source must be a URL or $RELAY_FORM, got: $SOURCE" >&2
        echo "       Cite a decision relayed in chat as $RELAY_FORM." >&2
        echo "       Never put a local path in any field: the PR body publishes this log." >&2
        echo "       Prose here usually means the fields landed out of order." >&2
        echo "       Positional order is: title, decision, why, source." >&2
        exit 1
        ;;
esac

if [ ! -f "$FILE" ]; then
    echo "error: $FILE not found. Initialize branch context before appending a decision." >&2
    exit 1
fi

# Record the harness session that made the decision, so a later agent can find it. Claude Code
# exports CLAUDE_CODE_SESSION_ID and Codex exports CODEX_THREAD_ID to shell commands. The field is
# best-effort: without a usable id the entry is written without it.
SESSION="${CLAUDE_CODE_SESSION_ID:-${CODEX_THREAD_ID:-}}"
if [[ -n "$SESSION" && ! "$SESSION" =~ ^[A-Za-z0-9._:-]+$ ]]; then
    echo "warning: ignoring session id with unexpected characters" >&2
    SESSION=""
fi

DATE="$(date -u +%Y-%m-%d)"

ENTRY="
## $DATE · $TITLE · iter $ITER
- Decision: $DECISION
- Why: $WHY
- Source: $SOURCE"
if [ -n "$SESSION" ]; then
    ENTRY="$ENTRY
- Session: $SESSION"
fi
if [ -n "$SUPERSEDES" ]; then
    ENTRY="$ENTRY
- Supersedes: $SUPERSEDES"
fi

if ! printf '%s\n' "$ENTRY" >> "$FILE"; then
    echo "error: could not append decision to $FILE" >&2
    exit 1
fi

echo "Appended decision to $FILE"
