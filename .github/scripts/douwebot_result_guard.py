"""Fail the review job when the structured review holds a secret value, then hand the result on as a file.

The runner drops a job output that its secret masker would change, so a result that holds a secret never
reached the publisher as an output. A file is not masked, so this check does what the masker did for the
secrets the review model's environment holds: it matches each value, each of its lines and the encodings the
runner registers, and names only the secret that matched.

The runner registers (https://github.com/actions/runner):
- `InitializeSecretMasker` in `src/Runner.Worker/Worker.cs`: the trimmed value and each trimmed line, with no minimum length.
- `ValueEncoders` in `src/Sdk/DTLogging/Logging/ValueEncoders.cs`: base64 of the value and of the value without
  its first one and two bytes, the JSON-escaped value and the URI-escaped value.
- `src/Runner.Worker/ExecutionContext.cs`: base64 of `x-access-token:` and the GitHub token.
The runner's other encoders (XML, expression, command line, PowerShell `&`) only change characters that none of these
tokens hold.

This is not an exact mirror of the masker. The runner also masks values this step cannot read from its environment: the
job's system connection token (`ACTIONS_RUNTIME_TOKEN` in node actions) and anything an action registers with
`core.setSecret` or `::add-mask::`, such as `claude-code-action`. The check covers only the secrets the review job holds.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TypeGuard
from urllib.parse import quote

GUARDED_VARIABLES = ('GITHUB_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN', 'LOGFIRE_TOKEN')


def _base64_forms(data: bytes) -> set[str]:
    """The base64 of `data`, and its leading characters that stay the same whatever bytes follow `data`."""
    full = base64.b64encode(data).decode('ascii')
    return {full, full[: len(data) // 3 * 4]}


def encodings(value: str) -> set[str]:
    """The strings the runner's masker registers for `value` (`Base64StringEscape*`, `JsonStringEscape`, `UriDataEscape`).

    The base64 forms also include their stable leading characters, so a value followed by other bytes before it was
    encoded, such as `base64(token + newline)`, still matches.
    """
    data = value.encode()
    forms = {json.dumps(value, ensure_ascii=False)[1:-1], quote(value, safe='-_.~'), value}
    for shift in range(3):
        forms |= _base64_forms(data[shift:] if len(data) > shift else data)
    return forms - {''}


def masked_values(name: str, secret: str) -> set[str]:
    """Every string the runner masks for one secret: the whole value, each line, and each one's encodings."""
    secret = secret.strip()
    values = {secret, *(line.strip() for line in secret.splitlines())} - {''}
    if name == 'GITHUB_TOKEN' and secret:
        values.add(f'x-access-token:{secret}')
    variants: set[str] = set()
    for value in values:
        variants |= encodings(value)
    return variants


def _is_list(node: object) -> TypeGuard[list[object]]:
    return isinstance(node, list)


def _is_dict(node: object) -> TypeGuard[dict[object, object]]:
    return isinstance(node, dict)


def _strings(node: object) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif _is_list(node):
        for item in node:
            yield from _strings(item)
    elif _is_dict(node):
        for key, item in node.items():
            yield from _strings(key)
            yield from _strings(item)


def texts(result: str) -> list[str]:
    """The raw result and every string it decodes to, so a JSON escape cannot hide a value."""
    try:
        decoded = json.loads(result)
    except ValueError:
        return [result]
    return [result, *_strings(decoded)]


def leaked_names(result: str, environment: Mapping[str, str]) -> list[str]:
    """The names of the secrets whose masked values occur in `result`.

    The names come from `GUARDED_VARIABLES`, never from the mapping, so no value flows into what `main` prints.
    """
    haystacks = texts(result)
    return [
        name
        for name in GUARDED_VARIABLES
        if any(value in text for value in masked_values(name, environment.get(name, '')) for text in haystacks)
    ]


def main() -> None:
    """Write the result to `RESULT_PATH` unless it holds a secret value of this job."""
    env = os.environ
    result = env['REVIEW_RESULT']
    matches = leaked_names(result, env)
    if matches:
        print(f'::error::The review result holds the value of {", ".join(matches)}; nothing was published.')
        sys.exit(1)
    if not result.strip():
        print('::error::The review step produced no structured result.')
        sys.exit(1)
    path = Path(env['RESULT_PATH'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result, encoding='utf-8')


if __name__ == '__main__':
    main()
