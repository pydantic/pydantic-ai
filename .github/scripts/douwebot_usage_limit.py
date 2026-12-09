"""Recognize explicit Claude subscription quota rejections in SDK execution files.

The pinned SDK emits rate_limit_event messages for Claude subscription users.
Only rejected five-hour or seven-day limits trigger the fallback; missing or
unknown signals fail closed. The no-signature failure annotation names the
API-error fields the pinned SDK recorded on the file's last result message.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TypeGuard

_SUBSCRIPTION_WINDOWS = {'five_hour', 'seven_day', 'seven_day_opus', 'seven_day_sonnet'}
_MESSAGE_TYPE_FIELD = 'type'


def _is_container(value: object) -> TypeGuard[list[object] | dict[object, object]]:
    return isinstance(value, (list, dict))


def is_usage_limit(payload: object) -> bool:
    """Return whether the last rate-limit event rejects a subscription window."""
    if not _is_container(payload) or not isinstance(payload, list):
        return False
    events: list[dict[object, object]] = []
    for message in payload:
        if not _is_container(message) or not isinstance(message, dict):
            return False
        if not all(isinstance(key, str) for key in message):
            return False
        if message.get(_MESSAGE_TYPE_FIELD) == 'rate_limit_event':
            events.append(message)
    if not events:
        return False
    info = events[-1].get('rate_limit_info')
    if not _is_container(info) or not isinstance(info, dict):
        return False
    if not all(isinstance(key, str) for key in info):
        return False
    if info.get('status') != 'rejected':
        return False
    window = info.get('rateLimitType')
    return isinstance(window, str) and window in _SUBSCRIPTION_WINDOWS


def _read_execution_file(path: str) -> object:
    """Return the parsed execution file, or `None` when it is missing, unreadable, or unparsable."""
    if not path:
        return None
    try:
        text = Path(path).read_text(encoding='utf-8')
    except OSError:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def is_usage_limit_file(path: str) -> bool:
    """Return whether the execution file at `path` is a subscription-limit rejection."""
    return is_usage_limit(_read_execution_file(path))


def main() -> None:
    """Write `fallback=true` only for a subscription-limit execution file.

    Any other execution file fails the step with one error annotation that names the
    diagnostic fields of the file's last result message.
    """
    payload = _read_execution_file(os.environ.get('EXECUTION_FILE', ''))
    if not is_usage_limit(payload):
        result_message_type = 'result'
        # The pinned Claude Code sets one of these on a result message only when its turn ended on an API
        # error: `api_error_status` holds the HTTP status, or null for an error without one, such as a lost
        # connection. `api_error` is not in the Agent SDK's public result type; the CLI's result builder and
        # the captured runner files in `fixtures/claude-execution-output/` carry it.
        api_error_signals = ('api_error_status', 'api_error')
        diagnostic_fields = (*api_error_signals, 'terminal_reason')
        # On an API-error turn this field holds the API error text; on any other turn, text Claude wrote.
        result_text_field = 'result'
        # `api_error_type` is the API error body's `error.type`; Claude Code 2.1.330's result builder writes it,
        # and the SDK's public result type does not declare it.
        api_error_detail_fields = ('api_error_type', result_text_field)
        session_fields = ('is_error', 'num_turns')
        result: dict[object, object] = {}
        if _is_container(payload) and isinstance(payload, list):
            for message in payload:
                if (
                    _is_container(message)
                    and isinstance(message, dict)
                    and message.get(_MESSAGE_TYPE_FIELD) == result_message_type
                ):
                    result = message
        fields: tuple[str, ...] = diagnostic_fields
        if any(result.get(field) is not None for field in api_error_signals):
            fields += api_error_detail_fields
        parts = ['Claude Code failed without the subscription-limit signature; not falling back to OpenCode.']
        present = [field for field in fields if result.get(field) is not None]
        if payload is None:
            parts.append('no readable execution file at `EXECUTION_FILE`')
        elif not present:
            parts.append('session failed; no API-error fields were recorded in the execution file')
            present = [field for field in session_fields if result.get(field) is not None]
        for field in present:
            value = result[field]
            rendered = value if isinstance(value, str) else json.dumps(value)
            # Prose stays bare; every other value is an SDK value, so it is quoted as code.
            parts.append(f'`{field}`={rendered}' if field == result_text_field else f'`{field}`=`{rendered}`')
        # A workflow command is one line, so escape `%`, carriage returns and line feeds.
        print(
            '::error::' + ' '.join(parts).replace('%', '%25').replace('\r', '%0D').replace('\n', '%0A'), file=sys.stderr
        )
        raise SystemExit(1)
    output = os.environ.get('GITHUB_OUTPUT')
    if not output:
        print('::error::GITHUB_OUTPUT is not set.', file=sys.stderr)
        raise SystemExit(1)
    with Path(output).open('a', encoding='utf-8') as handle:
        handle.write('fallback=true\n')


if __name__ == '__main__':
    main()
