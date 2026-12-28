"""Ready-made checks to plug into a guard.

These are plain functions returning a
[`GuardrailResult`][pydantic_ai_harness.GuardrailResult], not capabilities. That is the
difference that makes them compose: several go into one `InputGuardrail` or
`OutputGuardrail` and run as a chain, next to whatever you write yourself, sharing
one place in the capability list and one set of spans.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import InputGuardrail
from pydantic_ai_harness.guardrails.detectors import blocked_keywords, redact_secrets

agent = Agent(
    'openai:gpt-5.4',
    capabilities=[InputGuardrail(guard=[redact_secrets, blocked_keywords(['internal-only'])])],
)
```

They read text, so they suit a prompt directly. A structured agent output is
not text, and replacing one with a scrubbed string would change its type, so
reach for [`for_text`][pydantic_ai_harness.guardrails.detectors.for_text] to
say what should happen there.

A regex finds a credential because credentials have a shape; it does not find a
prompt injection, which is ordinary language, and it does not understand context,
so `email` also matches `git@github.com` in a clone URL. See the guardrails docs
for narrowing the defaults.
"""

from __future__ import annotations

import re
import string
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Literal

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ToolReturn
from pydantic_ai_harness._unicode_fold import (
    MAX_ADDED_CHARS,
    FoldMap,
    adds_past,
    check_max_added_chars,
    fold,
    fold_spans,
)
from pydantic_ai_harness.guardrails._shared import GuardrailResult, TextDetector as TextDetector
from pydantic_ai_harness.guardrails._tool_guardrail import ToolResultInfo
from pydantic_ai_harness.guardrails._tool_return_text import (
    detect_tool_return_content as _detect_tool_return_content,
    is_text_tool_return as _is_text_tool_return,
)

_NEWLINE = r'(?:\r?\n|\\+n)'
"""A line break as it reaches a detector.

A key pasted from a JSON service-account file or a `.env` line carries the two characters
a backslash and an `n` where the file had a newline. Requiring a real one left the most common way a
private key arrives in a support chat unredacted.
"""

_PEM_BODY = (
    rf'(?:[A-Za-z0-9+/=\s\\]*?-----END[^-\n]*PRIVATE KEY(?: BLOCK)?-----'
    rf'|(?:\s|\\+n)*(?:[A-Za-z0-9+/=]+(?:{_NEWLINE})?)+)'
)
"""What follows a PEM block's BEGIN line and any header lines: its body when it runs straight to an END marker, or else its body lines alone."""

DEFAULT_SECRET_PATTERNS: Mapping[str, str] = {
    # Vendor key bodies are base64url, whose alphabet includes `_`. A class that
    # stops at `_` redacts half a key and leaves the rest under a label saying it
    # is gone, which is worse than not matching at all.
    'anthropic_key': r'\bsk-ant-[A-Za-z0-9_-]{20,}',
    # Declared after the Anthropic shape it must not claim, and excluding it
    # explicitly so the label does not depend on declaration order.
    'openai_key': r'\bsk-(?!ant-)[A-Za-z0-9_-]{20,}',
    'aws_access_key': r'\b(?:AKIA|ASIA)[0-9A-Z]{16}\b',
    'github_token': r'\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}',
    'slack_token': r'\bxox[bporas]-[A-Za-z0-9-]{10,}',
    'slack_app_token': r'\bxapp-\d-[A-Za-z0-9-]{10,}',
    'stripe_key': r'\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{20,}',
    'stripe_webhook_secret': r'\bwhsec_[A-Za-z0-9]{20,}',
    # AI Studio has issued `AQ.` keys since May 2026, beside legacy `AIza` keys.
    # Known ones carry 50 characters after `AQ.`, but Google does not document a
    # length. The floor keeps a dotted name such as `AQ.average_response_time`
    # from being taken for a key. The ceiling keeps the scan linear, and the
    # match must end there, so a longer run is left whole, not half redacted.
    'google_api_key': r'\b(?:AIza[A-Za-z0-9_-]{35}|AQ\.[A-Za-z0-9_-]{40,200}(?![A-Za-z0-9_-]))',
    'google_oauth_secret': r'\bGOCSPX-[A-Za-z0-9_-]{20,}',
    # A `-` directly before `eyJ` ends the header segment, so a failed match does
    # not rescan the rest of the token from each `eyJ` in it. A header segment
    # that contains `-eyJ` is not matched.
    'jwt': r'\beyJ(?:[A-Za-z0-9_]|-(?!eyJ)){10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}',
    # A PEM block, terminated or not. The newline after the BEGIN line is
    # required so prose naming both markers in one sentence is not swallowed as
    # a key.
    # The optional header lines are RFC 1421 fields (`Proc-Type`, `DEK-Info`),
    # which an encrypted key carries and whose `:` and `,` the body class stops
    # at.
    #
    # The two tails share one name rather than sitting under two, because
    # `only` selects by name: a caller narrowing to private keys would pick the
    # terminated shape, and a key pasted without its END marker -- the usual way
    # one reaches a chat window -- would then pass through unredacted under a
    # setting that says it is covered. Alternation is ordered, so a body that
    # runs straight to an END marker is claimed by the first tail, and the
    # second takes the body alone otherwise. That tail stops at the first
    # character that is not body, since running to the end of the input would
    # delete whatever the user wrote after the key; it starts past any blank
    # lines, as the terminated tail does.
    #
    # The lines after BEGIN are read one of three ways, in order:
    #
    # - With real line breaks and a header line first, the header section --
    #   every line up to the first blank one -- is taken whole, so a line in it
    #   that is not a header, or a value quoting an END marker or holding the
    #   two characters `\n` as a path does, does not end the block. A section
    #   with no blank line after it, a line in it that starts with an END
    #   marker, or a BEGIN marker anywhere in it, sends the block to the next
    #   reading instead.
    # - Otherwise, each header line runs to the end of its line, or, when no
    #   real line break follows, to the last escaped one: a key pasted with
    #   escaped newlines is a single line, so its header lines take everything
    #   up to that last escaped line break, END marker included. The body after
    #   them may be empty.
    # - With no header line, the body follows the BEGIN line.
    #
    # A header section stops at every BEGIN marker, so sections read from
    # different markers never overlap; a header value is read in runs, a
    # backslash run in one step; and a header line is never split again once
    # read. So the pattern runs in time linear in its input.
    'private_key': (
        rf'-----BEGIN[^-\n]*PRIVATE KEY(?: BLOCK)?-----[ \t]*'
        rf'(?:\r?\n(?=[A-Za-z-]+: )'
        rf'(?:(?!-----(?:BEGIN|END))(?:(?!-----BEGIN)[^\r\n]|\r(?!\n))+\r?\n)++(?=\r?\n){_PEM_BODY}'
        rf'|{_NEWLINE}(?:[A-Za-z-]+: (?>(?:[^\n\\]|\\++(?!n)|\\++n)*(?:\r?\n|(?<=\\n))))+(?:{_PEM_BODY})?'
        rf'|{_NEWLINE}{_PEM_BODY})'
    ),
}
"""Credential shapes worth redacting, in tie-break order for overlapping matches that start together.

Prefixed and left-anchored on a word boundary, so false positives are rare: a
prefix is also a substring of ordinary text, and `sk-` without the boundary
takes the rest of `task-management-and-deployment` with it.

An AWS *secret* access key is deliberately absent. It is 40 characters of
base64 with no prefix, so nothing in the value marks it as a key; matching one
means anchoring on the name written beside it, which finds the key only where
it appears as an assignment. That narrower pattern is left to `extra` rather
than shipped as a default.
"""

DEFAULT_PII_PATTERNS: Mapping[str, str] = {
    # A spaced IBAN starts with its country code, before any digit group
    # `credit_card` could claim, so the merged span is labelled an IBAN. The country code is drawn
    # from the IBAN registry rather than any two letters: the set is closed, and
    # anchoring on it is what keeps a build id or a patent number from reading
    # as an account. Case-insensitive, since the printed form is uppercase but
    # the standard is not. Spaces are allowed only where the printed form puts
    # them -- every fourth character -- and the whole match is checked against
    # the ISO 7064 mod-97 digit. Allowing a space before any character let the
    # pattern run across word boundaries and eat whole sentences.
    #
    # External assumption. The 89 codes below are the IBAN-adopting countries
    # and territories in the ISO 13616 IBAN Registry, which SWIFT maintains as
    # registration authority and republishes as members join. Verified
    # 2026-07-29 against
    # <https://www.swift.com/standards/data-standards/iban-international-bank-account-number>.
    # To re-check: download the registry (PDF or .txt) from that page, take its
    # `IBAN prefix country code (ISO 3166)` column, and diff it against this
    # list. A missing code means real IBANs from a new member pass through
    # unredacted, so add it and bump the date; if nothing changed, bump the date
    # alone.
    #
    # The lookahead is a cheap shape check ahead of the 89-way alternation, which the regex
    # engine otherwise tries at every word boundary. It leaves the matches unchanged and makes
    # the pattern about twenty times faster on text with many short words.
    'iban': (
        r'\b(?=[A-Za-z]{2}\d{2})(?i:AD|AE|AL|AT|AZ|BA|BE|BG|BH|BI|BR|BY|CH|CR|CY|CZ|DE|DJ|DK|DO|EE|EG|ES|FI|FK|FO|FR|GB|GE|GI|GL|GR'  # codespell:ignore fo
        r'|GT|HN|HR|HU|IE|IL|IQ|IS|IT|JO|KW|KZ|LB|LC|LI|LT|LU|LV|LY|MA|MC|MD|ME|MK|MN|MR|MT|MU|NI|NL|NO|OM|PK|PL'
        r'|PS|PT|QA|RO|RS|RU|SA|SC|SD|SE|SI|SK|SM|SO|ST|SV|TL|TN|TR|UA|VA|VG|XK)'
        r'\d{2}(?:[A-Za-z0-9]{10,30}|(?: [A-Za-z0-9]{4}){2,7}(?: [A-Za-z0-9]{1,3})?)\b'
    ),
    # 13 to 19 digits, the range ISO/IEC 7812 allows, in any grouping: fixing
    # the groups to 4-4-4-4 and Amex's 4-6-5 left a 13-digit Visa, a 14-digit
    # Diners and a 19-digit PAN unmatched, so a real card passed through.
    # Length alone would then take a millisecond timestamp with it, hence the
    # leading digit: the major industry identifier of a payment card is 2 to 6,
    # which is the same trick the IBAN country code plays above. Every match is
    # checked against the Luhn algorithm, which discards most runs of digits
    # that are not card numbers. Not all of them: roughly one in ten runs of
    # four consecutive years satisfies the checksum by chance.
    'credit_card': r'\b(?=[2-6])(?:\d[ -]?){12,18}\d\b',
    'us_ssn': r'\b\d{3}[- ]\d{2}[- ]\d{4}\b',
    # The local part is bounded and preceded by a negative lookbehind: an
    # unbounded `+` lets a failed match restart at every interior offset, which
    # makes a pasted log quadratic and blocks the event loop for seconds.
    'email': (
        r'(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63})*\.[A-Za-z]{2,24}\b'
    ),
}
"""Personal data shapes, in tie-break order for overlapping matches that start together.

Narrower than the secret set, because these overlap ordinary text. `email`
matches anything shaped like an address, which includes `git@github.com` in a
shell command -- see the module docstring on where that matters.
"""

_REDACTED = '[redacted:{name}]'


def _luhn(digits: str) -> bool:
    """Whether a run of digits satisfies the Luhn checksum every card number does."""
    values = [int(character) for character in digits if character.isdigit()][::-1]
    total = sum(value if index % 2 == 0 else sum(divmod(value * 2, 10)) for index, value in enumerate(values))
    return len(values) >= 12 and total % 10 == 0


_LETTER_VALUES = str.maketrans({letter: str(value) for value, letter in enumerate(string.ascii_uppercase, 10)})
"""The digits ISO 7064 reads each letter as, from A as 10."""


def _iban_mod97(candidate: str) -> bool:
    """Whether a candidate satisfies the ISO 7064 mod-97 check every IBAN carries.

    The country code narrows the prefix; nothing narrowed the body, so any `XX##` token
    followed by ten more letters or digits read as an account number -- `RS232 serial cable
    adapter and reboot` among them. A shape this loose needs the checksum the standard
    defines, the same way `credit_card` needs Luhn.
    """
    compact = ''.join(candidate.split()).upper()
    if not 15 <= len(compact) <= 34:
        return False
    rotated = compact[4:] + compact[:4]
    return int(rotated.translate(_LETTER_VALUES)) % 97 == 1


_VALIDATORS: Mapping[str, Callable[[str], bool]] = {'credit_card': _luhn, 'iban': _iban_mod97}
"""Semantic checks that a shape alone cannot make. A name absent here is taken on its shape."""


def _compile(
    patterns: Mapping[str, str], only: Iterable[str] | None, extra: Mapping[str, str] | None
) -> tuple[tuple[str, re.Pattern[str], Callable[[str], bool] | None], ...]:
    """The patterns a detector will run, as `(name, compiled, validator)` triples.

    A validator belongs to the built-in pattern it was written for, not to its
    name. A custom pattern supplied under a built-in name -- possible once
    `only` has dropped that built-in -- would otherwise be judged by a check
    written for different text and silently never match.
    """
    selected = dict(patterns) if only is None else _select_only(patterns, only)
    if extra:
        clashes = sorted(set(extra) & set(selected))
        if clashes:
            raise UserError(
                f'`extra` would replace the built-in pattern(s) {clashes} rather than add to them. '
                'Rename them, or pass `only` to drop the built-in first.'
            )
        selected.update(extra)
    if not selected:
        raise UserError('This detector was given no patterns, so it would never match anything.')
    overridden = set(extra or ())
    return tuple(
        (name, re.compile(pattern), None if name in overridden else _VALIDATORS.get(name))
        for name, pattern in selected.items()
    )


def _select_only(patterns: Mapping[str, str], only: Iterable[str]) -> dict[str, str]:
    """The `patterns` named in `only`, in the order of `patterns`; raises on a name it does not have."""
    # `only` filters, it does not reorder: list order names the placeholder when two
    # matches start together, and building the dict by iterating `only` would hand that
    # choice to the caller's argument order instead.
    requested = set(only)
    for name in requested:
        if name not in patterns:
            raise UserError(f'Unknown pattern {name!r}; available: {sorted(patterns)}.')
    return {name: pattern for name, pattern in patterns.items() if name in requested}


def _require_text(value: object) -> str:
    """Return `value` as text, naming the mistake when it is not.

    Every detector takes `object` rather than `str`, because one plugged
    straight into an `OutputGuardrail` is handed the agent output unchanged.
    Checking here says which knob answers that, instead of letting `re` raise a
    TypeError from three frames down.
    """
    if not isinstance(value, str):
        raise UserError(
            f'A text detector received {type(value).__name__}, which it cannot scan. An OutputGuardrail '
            'hands the guard the agent output unchanged, so wrap the detector in for_text() to say '
            'what should happen when that output is not text.'
        )
    return value


_EXTRA_PIECE_SHAPES: Mapping[Callable[[str], bool], re.Pattern[str]] = {
    # Printed card groups hold four or more digits, except the last, so short-number lists stay.
    # No listed card network uses 20 or 21, so years stay:
    # <https://en.wikipedia.org/w/index.php?title=Payment_card_number&oldid=1388918296>.
    _luhn: re.compile(r'(?!2[01])(?:\d{4,}[ -])*\d+'),
}
"""The shape, by validator, that a piece of a match must also have. A validator absent here accepts any."""


def _longest_valid_end(
    source: str, start: int, end: int, pattern: re.Pattern[str], valid: Callable[[str], bool]
) -> int | None:
    """Where the longest piece of `source[start:end]` that matches and passes ends, cutting at spaces and dashes."""
    # Mod-97 rejects most cuts for less than the IBAN match costs. Luhn costs more than the card match.
    checksum_first = valid is _iban_mod97
    while end > start:
        if (
            (not checksum_first or valid(source[start:end]))
            and pattern.fullmatch(source, start, end)
            and (checksum_first or valid(source[start:end]))
        ):
            return end
        end = max(source.rfind(' ', start, end), source.rfind('-', start, end))
    return None


_Cuts = dict[tuple[re.Pattern[str], str, int], int | None]
"""The length of the piece that passes, by pattern, match text and length searched, within one `detect` call.

The passes and the folded text mostly repeat the same matches. It holds the user's text, so it must not outlive the call.
"""


def _remembered_valid_end(match: re.Match[str], end: int, valid: Callable[[str], bool], cuts: _Cuts) -> int | None:
    """`_longest_valid_end` for `match` searched up to `end`, worked out once per match text in `cuts`."""
    start = match.start()
    key = (match.re, match.group(), end - start)
    if key not in cuts:
        found = _longest_valid_end(match.string, start, end, match.re, valid)
        cuts[key] = None if found is None else found - start
    length = cuts[key]
    return None if length is None else start + length


def _validated_spans(
    source: str, pattern: re.Pattern[str], valid: Callable[[str], bool], cuts: _Cuts
) -> list[tuple[int, int]]:
    """The spans of values that pass `valid`, including those a greedy match runs past.

    A digit group or a word beside a card number or IBAN widens the match, and the validator rejects
    it. So the search resumes at every group and keeps the longest piece from there that passes.
    Resuming after a passing piece instead would skip a second value it overlaps by chance. A whole
    match that starts after the previous one ends needs only the validator, not the piece shape.
    """
    shape = _EXTRA_PIECE_SHAPES.get(valid)
    spans: list[tuple[int, int]] = []
    position = previous_end = 0
    while (match := pattern.search(source, position)) is not None:
        start, end = match.span()
        position = start + 1
        after_previous = start >= previous_end
        if after_previous:
            previous_end = end
        cut = end
        if shape is not None and not (after_previous and valid(match.group())):
            shaped = shape.match(source, start, end)
            cut = shaped.end() if shaped else start
        if (cut := _remembered_valid_end(match, cut, valid, cuts)) is not None:
            spans.append((start, cut))
    return spans


def _spans(
    text: str,
    folding: tuple[str, FoldMap],
    pattern: re.Pattern[str],
    valid: Callable[[str], bool] | None,
    cuts: _Cuts,
) -> list[tuple[int, int]]:
    """The spans of `text` that `pattern` validly matches, on `text` itself or on its `folding`.

    Both are searched: folding can remove a boundary a pattern needs, as a zero-width space before a key does.
    """
    folded, fold_map = folding

    def found(source: str) -> list[tuple[int, int]]:
        if valid is None:
            return [m.span() for m in pattern.finditer(source) if m.end() > m.start()]
        return _validated_spans(source, pattern, valid, cuts)

    spans = found(text)
    if folded != text:
        spans += [fold_map.source(*span) for span in found(folded)]
    return spans


_Compiled = tuple[tuple[str, re.Pattern[str], Callable[[str], bool] | None], ...]


def _unscanned(max_added_chars: int) -> GuardrailResult:
    return GuardrailResult.block(
        f'Not scanned: NFKC normalization would add over {max_added_chars:,} characters to this text.'
    )


def _redact_once(
    text: str, compiled: _Compiled, placeholder: str, opaque: list[tuple[int, int]], cuts: _Cuts
) -> tuple[str, list[tuple[int, int]]]:
    """`text` with every match on it and its fold merged and replaced, and the placeholders' spans in the result.

    A match overlapping an `opaque` span, a placeholder an earlier pass inserted, is skipped, so a pattern
    never redacts a placeholder's own text.
    """
    folding = fold_spans(text)
    opaque_starts = [start for start, _ in opaque]

    def clear(start: int, end: int) -> bool:
        i = bisect_left(opaque_starts, end) - 1
        return i < 0 or opaque[i][1] <= start

    matches = sorted(
        (start, rank, end, name)
        for rank, (name, pattern, valid) in enumerate(compiled)
        for start, end in _spans(text, folding, pattern, valid, cuts)
        if clear(start, end)
    )
    replaced: list[tuple[int, int, str]] = []
    for start, _, end, name in matches:
        if replaced and start < replaced[-1][1]:
            replaced[-1] = (replaced[-1][0], max(replaced[-1][1], end), replaced[-1][2])
        else:
            replaced.append((start, end, placeholder.replace('{name}', name)))
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    kept = length = 0
    edges = sorted([(start, end, None) for start, end in opaque] + replaced, key=lambda edge: edge[0])
    for start, end, out in edges:
        parts.append(text[kept:start])
        length += start - kept
        piece = text[start:end] if out is None else out
        parts.append(piece)
        if piece:
            spans.append((length, length + len(piece)))
        length += len(piece)
        kept = end
    return ''.join(parts) + text[kept:], spans


def _redactor(compiled: _Compiled, placeholder: str, max_added_chars: int) -> TextDetector:
    """A detector that rewrites every match and allows text with none.

    Every pattern matches the unchanged text, so one redaction cannot hide part of another match. Overlapping
    matches become one placeholder, named for the earliest, and on a tie for the pattern listed first. The pass
    repeats on its output, at most once per pattern, so a boundary a placeholder exposes is checked too; the
    placeholders themselves are never matched again. Text NFKC lengthens by over `max_added_chars` is blocked.
    """
    check_max_added_chars(max_added_chars)

    def detect(text: object) -> GuardrailResult:
        text = cleaned = _require_text(text)
        if adds_past(text, max_added_chars):
            return _unscanned(max_added_chars)
        opaque: list[tuple[int, int]] = []
        cuts: _Cuts = {}
        for _ in compiled:
            redacted, opaque = _redact_once(cleaned, compiled, placeholder, opaque, cuts)
            if redacted == cleaned:
                break
            cleaned = redacted
        return GuardrailResult.replace(cleaned) if cleaned != text else GuardrailResult.allow()

    return detect


def secret_data(
    *,
    only: Iterable[str] | None = None,
    extra: Mapping[str, str] | None = None,
    placeholder: str = _REDACTED,
    max_added_chars: int = MAX_ADDED_CHARS,
) -> TextDetector:
    """Build a detector that rewrites credentials out of text.

    It redacts rather than refuses: an agent that quotes a key back has still
    done the work, and blocking the answer would lose it while leaving the key
    in the message history. Text NFKC lengthens by over `max_added_chars` is
    blocked instead.

    Args:
        only: Restrict to these names from `DEFAULT_SECRET_PATTERNS`.
        extra: Additional `name -> regex` patterns to include.
        placeholder: What each match is replaced with. `{name}` in it becomes
            the pattern that matched, so a redaction says what it removed.
        max_added_chars: How many characters NFKC normalization may add before the text is blocked unscanned.
    """
    return _redactor(_compile(DEFAULT_SECRET_PATTERNS, only, extra), placeholder, max_added_chars)


def personal_data(
    *,
    only: Iterable[str] | None = None,
    extra: Mapping[str, str] | None = None,
    placeholder: str = _REDACTED,
    max_added_chars: int = MAX_ADDED_CHARS,
) -> TextDetector:
    """Build a detector that rewrites personal data out of text.

    Redaction, not refusal. An email address in a prompt is usually the user
    telling the agent something it needs, so blocking the turn would break
    ordinary use; removing it before it reaches the model does not.

    Args and behaviour match
    [`secret_data`][pydantic_ai_harness.guardrails.detectors.secret_data],
    over `DEFAULT_PII_PATTERNS`.
    """
    return _redactor(_compile(DEFAULT_PII_PATTERNS, only, extra), placeholder, max_added_chars)


redact_secrets = secret_data()
"""`secret_data()` with every default pattern, for the common case."""

redact_personal_data = personal_data()
"""`personal_data()` with every default pattern, for the common case."""


def _keyword_patterns(
    terms: tuple[str, ...], *, whole_words: bool, flags: int
) -> tuple[tuple[re.Pattern[str], ...], tuple[re.Pattern[str], ...], tuple[re.Pattern[str], ...]]:
    """The raw keywords, their non-empty folds, and only the folds that differ from the keyword.

    Raw keywords match the raw text, so one made of hidden characters still finds them; folded keywords
    match the folded text, so hiding or widening a keyword's letters does not dodge it. Text that is its
    own fold needs only the folds that differ, since the raw pass covers the rest.
    """

    def compile_keyword(keyword: str) -> re.Pattern[str]:
        # `(?<!\w)`/`(?!\w)` rather than `\b`: a boundary needs a word character on
        # one side, so `\bC\+\+\b` never matches `C++` and the keyword would be
        # silently inert.
        return re.compile(rf'(?<!\w){re.escape(keyword)}(?!\w)' if whole_words else re.escape(keyword), flags)

    folds = [(term, fold(term)) for term in terms]
    return (
        tuple(map(compile_keyword, terms)),
        tuple(compile_keyword(folded) for _, folded in folds if folded),
        tuple(compile_keyword(folded) for term, folded in folds if folded and folded != term),
    )


def _first_match(patterns: Iterable[re.Pattern[str]], text: str) -> re.Match[str] | None:
    return next((match for pattern in patterns if (match := pattern.search(text))), None)


def blocked_keywords(
    keywords: Iterable[str],
    *,
    case_sensitive: bool = False,
    whole_words: bool = False,
    message: str | None = None,
    max_added_chars: int = MAX_ADDED_CHARS,
) -> TextDetector:
    """Build a detector that refuses text containing any of `keywords`.

    Args:
        keywords: Literal strings to look for. They are escaped, so a keyword
            with regex punctuation matches itself.
        case_sensitive: Match case exactly. Off by default.
        whole_words: Require word boundaries, so `class` stops matching inside
            `classification`.
        message: The refusal text. The default names the keyword that matched,
            which is useful to an operator and visible to the model, so pass
            something neutral when the list itself is sensitive.
        max_added_chars: How many characters NFKC normalization may add before the text is blocked unscanned.
    """
    if isinstance(keywords, str):
        raise UserError(
            'blocked_keywords() was given a single string, which would be one keyword per character and '
            f'block nearly every input. Pass a sequence: blocked_keywords([{keywords!r}]).'
        )
    flags = 0 if case_sensitive else re.IGNORECASE
    terms = tuple(keywords)
    if any(not keyword for keyword in terms):
        raise UserError('blocked_keywords() was given an empty keyword, which would match every input.')
    if not terms:
        raise UserError('blocked_keywords() was given no keywords, so it would never match anything.')

    check_max_added_chars(max_added_chars)
    raw, folded_terms, changed_terms = _keyword_patterns(terms, whole_words=whole_words, flags=flags)

    def detect(text: object) -> GuardrailResult:
        text = _require_text(text)
        if adds_past(text, max_added_chars):
            return _unscanned(max_added_chars)
        folded = fold(text)
        match = _first_match(raw, text) or _first_match(changed_terms if folded == text else folded_terms, folded)
        return (
            GuardrailResult.block(message or f'Blocked term: {match.group()!r}.') if match else GuardrailResult.allow()
        )

    return detect


def for_text(
    detector: TextDetector, *, on_other: Literal['raise', 'allow'] = 'raise'
) -> Callable[[object], GuardrailResult]:
    """Adapt a text detector to a guard over a value that may not be text.

    An `OutputGuardrail` receives the agent output unchanged, which for a structured
    output is a model instance rather than a string. Substituting a scrubbed
    string for it would change the output's type, so this refuses to guess:
    `'raise'` fails loudly, telling you to apply the detector to a field
    instead, and `'allow'` lets non-text through when you know the other output
    types carry nothing to check.
    """

    def guard(value: object) -> GuardrailResult:
        if isinstance(value, str):
            return detector(value)
        if on_other == 'allow':
            return GuardrailResult.allow()
        raise UserError(
            f'A text detector received {type(value).__name__}, which it cannot rewrite without changing the '
            "output's type. Apply it to a field of the output, or pass on_other='allow' to skip non-text."
        )

    return guard


def for_tool_result_text(
    detector: TextDetector, *, on_other: Literal['raise', 'allow'] = 'raise'
) -> Callable[[ToolResultInfo], GuardrailResult]:
    """Adapt a text detector to the result object `ToolGuardrail` supplies.

    Plain string results are passed to `detector`. For a `ToolReturn` with a
    string `return_value`, the detector also checks the text in its
    model-directed `content`, both part by part and over each stretch of
    adjacent text parts joined, so a secret split across two of them is caught.
    The `ToolReturn` is rebuilt when either channel is redacted, retaining its
    `metadata`, `kind`, and non-text content.

    A non-text result has no safe text replacement. The default raises with the
    adapter name. `on_other='allow'` skips the whole result rather than part of
    it: neither `return_value` nor `content` is scanned, so a `ToolReturn` with a
    structured `return_value` reaches the model with its `content` untouched.
    Leave `on_other` at its default and apply the detector to a field of the
    output when a skipped result may carry sensitive `content`.
    """

    def guard(info: ToolResultInfo) -> GuardrailResult:
        result = info.result
        if isinstance(result, str):
            verdict = detector(result)
            if verdict.action == 'replace' and not isinstance(verdict.replacement, str):
                raise UserError(
                    'A text detector used with for_tool_result_text() must replace a tool result with text.'
                )
            return verdict
        if _is_text_tool_return(result):
            return _tool_return_verdict(detector, result)
        if on_other == 'allow':
            return GuardrailResult.allow()
        raise UserError(
            f'for_tool_result_text() received {type(result).__name__}, which has no text payload to rewrite. '
            "Pass on_other='allow' to skip non-text tool results."
        )

    return guard


def _tool_return_verdict(detector: TextDetector, result: ToolReturn[str]) -> GuardrailResult:
    """Run `detector` over a `ToolReturn`'s string `return_value` and its `content`.

    The `ToolReturn` is rebuilt when either changed.
    """
    # `ToolReturn`'s type parameter does not type `return_value`, so the guard cannot narrow it.
    assert isinstance(result.return_value, str)
    verdict = detector(result.return_value)
    if verdict.action not in ('allow', 'replace'):
        return verdict
    return_value = verdict.replacement if verdict.action == 'replace' else result.return_value
    if not isinstance(return_value, str):
        raise UserError('A text detector used with for_tool_result_text() must replace a tool result with text.')

    content_verdict, content = _detect_tool_return_content(detector, result.content)
    if content_verdict is not None:
        return content_verdict

    if verdict.action == 'replace' or content is not None:
        return GuardrailResult.replace(
            replace(
                result,
                return_value=return_value,
                content=result.content if content is None else content,
            )
        )
    return GuardrailResult.allow()
