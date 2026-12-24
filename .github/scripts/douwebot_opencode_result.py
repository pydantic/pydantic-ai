"""Validate a completed OpenCode review before passing it to the publisher."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from publish_douwebot_review import ReviewResult
from pydantic import TypeAdapter, ValidationError

_EVENT = TypeAdapter(dict[str, object])
# Some models write prose, then the requested JSON object in a Markdown code fence, despite the prompt.
# The last fenced block is the answer when it ends the text; text after it still fails.
_OPENING_FENCE = re.compile(r'[ \t]*```[\w+-]*[ \t]*')
_CLOSING_FENCE = re.compile(r'[ \t]*```')
# The shape of the JSON parser's message, such as `trailing characters at line 40 column 1`: fixed text and a position.
_JSON_ERROR = re.compile(r'[a-zA-Z0-9 `:,()\\-]{1,80} at line [0-9]{1,9} column [0-9]{1,9}')


def final_text(path: Path) -> str:
    """Return the final assistant text only after a normal completed stream.

    The `ValueError`s it raises itself carry fixed messages, which `rejection_reason` prints to public job logs.
    """
    # Only LF ends an event: `JSON.stringify` leaves U+2028 and U+2029 raw, and `splitlines` would split at them.
    events = [_EVENT.validate_json(line) for line in path.read_text(encoding='utf-8').split('\n') if line]
    if not events or events[-1].get('type') != 'step_finish':
        raise ValueError('OpenCode review did not complete')
    finish = _EVENT.validate_python(events[-1].get('part'), strict=True)
    if finish.get('reason') != 'stop':
        raise ValueError('OpenCode review did not stop normally')
    message_id = finish.get('messageID')
    if not isinstance(message_id, str) or not message_id:
        raise ValueError('OpenCode final message is missing its identity')
    if any(event.get('type') == 'error' for event in events):
        raise ValueError('OpenCode review reported an error')
    for event in reversed(events[:-1]):
        if event.get('type') == 'text':
            part = _EVENT.validate_python(event.get('part'), strict=True)
            if part.get('messageID') != message_id:
                continue
            content = part.get('text')
            if not isinstance(content, str):
                raise ValueError('Invalid OpenCode text event')
            return content
    raise ValueError('OpenCode review did not return text')


def unfenced(text: str) -> str:
    """Return the JSON object that ends the answer in `text`.

    The answer is the fenced block that ends `text`, or `text` itself when no fence ends it. Some models write prose
    before a bare JSON object, and that prose can hold a `{`, so the object starts at the `{` that matches the answer's
    final `}`. An answer that does not end with an object is returned whole, and fails validation.

    One pass over the text: the answer is model-controlled, and a backtracking regex over it is quadratic.
    """
    *lines, closing = text.rstrip().split('\n')
    if _CLOSING_FENCE.fullmatch(closing):
        # The block between the opening and the closing fence has at least one line, possibly empty.
        for index in range(len(lines) - 2, -1, -1):
            if _OPENING_FENCE.fullmatch(lines[index]):
                text = '\n'.join(lines[index + 1 :])
                break
    answer = text.rstrip()
    if not answer.endswith('}'):
        return text
    depth = 0
    in_string = False
    for index in range(len(answer) - 1, -1, -1):
        char = answer[index]
        if char == '"':
            # A quote after an odd run of backslashes is escaped. Each run of backslashes precedes at most one quote,
            # so counting runs stays linear.
            backslashes = 0
            while backslashes < index and answer[index - backslashes - 1] == '\\':
                backslashes += 1
            if backslashes % 2 == 0:
                in_string = not in_string
        elif not in_string and char == '}':
            depth += 1
        elif not in_string and char == '{':
            depth -= 1
            if not depth:
                return answer[index:]
    return text


def rejection_reason(error: ValueError) -> str:
    """Say why `final_text`, or validation of the text it returned, rejected a stream, without repeating the stream."""
    if isinstance(error, ValidationError):
        # A validation error's message repeats its input, which can be model text, and job logs are public. The JSON
        # parser's own message names only where parsing stopped; one of another shape is left out.
        reasons: set[str] = set()
        for detail in error.errors():
            parsed = str(detail.get('ctx', {}).get('error', ''))
            json_error = detail['type'] == 'json_invalid' and _JSON_ERROR.fullmatch(parsed)
            reasons.add(f'{detail["type"]} ({parsed})' if json_error else detail['type'])
        return 'validation failed: ' + ', '.join(sorted(reasons))
    # A subclass, such as `UnicodeDecodeError`, can describe its input.
    return str(error) if type(error) is ValueError else type(error).__name__


def review_result(path: Path) -> ReviewResult:
    """Return the final assistant result only after a normal completed stream."""
    return ReviewResult.model_validate_json(unfenced(final_text(path)))


def main() -> None:
    """Write one compact validated result to the file named by the second argument, or as the `result` job output.

    The file is the artifact hand-off; the job output remains for PRs whose `bots.yml` predates it. A job output is
    fragile: GitHub drops a job output whose value contains any secret's value, and a review can match one by
    coincidence, which left the publisher with an empty result.
    """
    try:
        result = review_result(Path(sys.argv[1]))
    except ValueError as exc:
        sys.exit(f'OpenCode returned an invalid review: {rejection_reason(exc)}')
    compact = json.dumps(result.model_dump(), separators=(',', ':'))
    if len(sys.argv) < 3:
        # A PR whose `bots.yml` predates the artifact still reads the result from a job output.
        with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as github_output:
            github_output.write(f'result={compact}\n')
        return
    output = Path(sys.argv[2])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(compact, encoding='utf-8')


if __name__ == '__main__':
    main()
