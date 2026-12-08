"""Allow, ask about, or deny tool calls and shell commands by rule."""

from __future__ import annotations

import itertools
import ntpath
import posixpath
import re
import shlex
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from fnmatch import fnmatchcase
from typing import Any, Generic, Literal, NamedTuple, Required

from typing_extensions import TypedDict

from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, ToolSelector
from pydantic_ai_harness._judge import SerializableToolSelector

PermissionVerdict = Literal['allow', 'ask', 'deny']
"""What a `PermissionRule` does with the calls it matches: run them, ask a person first, or refuse them."""

_SEVERITY: dict[PermissionVerdict, int] = {'allow': 0, 'ask': 1, 'deny': 2}
_SEPARATORS = frozenset({';', '&', '&&', '|', '||', '|&'})
_OPERATOR_CHARS = frozenset('();<>|&')
_UNSPLITTABLE = ('$', '`', '<(', '>(', '\n', '\r')
_LOOSE_SPLIT = re.compile(r'[\s;&|()<>`${}]+')
_UNSPLITTABLE_OPERATOR = re.compile(r'[()]|<<|;;')
_GLOB = re.compile(r'[*?]|\[[^\[\]]*\]')
"""A pattern the shell expands: `*`, `?`, or a closed bracket expression, so the `[` builtin isn't one."""
_LITERAL = re.compile(r'[^*?\[\]]')
_OPTIONS = re.compile(r'-[A-Za-z]+')
_REDIRECTION = re.compile(r'(?<!\d)\d*[<>]+&?\s*[^\s;&|<>()]*')
_GLOB_LIMIT = 4096
"""Longer argument values aren't globbed, which could take quadratic time: ask and deny rules match them."""
_COMMAND_LIMIT = 65536
"""Longer commands aren't parsed: no rule allows them, and they ask when an ask or deny command rule applies."""
_ASSIGNMENT = re.compile(r'[A-Za-z_]\w*=')
_REDIRECTS = frozenset({'>', '>>', '<', '<>', '>&', '<&', '&>', '&>>', '>|'})
_DESCRIPTOR = re.compile(r'.*&(\d+|-)')
"""A redirection to a file descriptor, such as `2>&1` or `>&-`, rather than to a file."""
_HARMLESS_REDIRECTS = frozenset({('>', '/dev/null'), *(('>&', str(fd)) for fd in range(10))})


@dataclass(frozen=True)
class PermissionRule(Generic[AgentDepsT]):
    """Allow, ask about, or deny the tool calls that match every field set.

    When several rules match a call, `'deny'` beats `'ask'`, which beats `'allow'`, whatever their order;
    among rules with the same verdict, the first one gives the reason.
    """

    verdict: PermissionVerdict
    """What to do with a matching call."""

    _: KW_ONLY

    tools: ToolSelector[AgentDepsT] = 'all'
    """Which tools the rule applies to: `'all'`, a list of names, a metadata match, or a predicate."""

    command: str | None = None
    """The words of a shell command, such as `'git push'`, matched against each simple command in a compound one.

    Only tools that declare a shell command argument (`code_arg_language='shell'` and a `code_arg_name` in their
    metadata) match a rule with a `command`. An `'allow'` rule matches a simple command that starts with these
    words and has no redirection other than to `/dev/null` or a file descriptor.

    An `'ask'` or `'deny'` rule matches a simple command that contains its first word followed by the others in order,
    other words allowed in between, so `sudo git -C x push` matches `'git push'`. A short-option cluster such as `-rf`
    matches those options in any grouping, the first word also matches a path ending in it, such as `/bin/rm`, and a
    pattern such as `r[m]` matches the words it could expand to. Quoted text that matches may only be data, so there a
    deny rule asks instead.
    """

    args: Mapping[str, str] = field(default_factory=dict[str, str])
    """Globs for string arguments by name, such as `{'path': 'docs/*'}`; a missing or non-string argument doesn't match.

    An `'allow'` rule that globs a shell tool's command argument never matches: use `command` to allow commands.

    Each value is matched as given and as a normalized path: an `'allow'` rule needs both to match, others either,
    and also match the end of a longer path, so `'secrets/*'` covers `/project/secrets/key`.
    """

    writes: Sequence[str] = ()
    """Globs for the paths a call writes, matched as `args` globs are: a file write tool's `path`, or a command's
    `shell_write_targets`, or every word of a command too complex to split.

    An `'ask'` or `'deny'` rule matches when any written path does; an `'allow'` rule only a file write whose path does.
    """

    remember: bool = True
    """Whether a person approving a call this rule asks about may have it remembered for the conversation."""

    reason: str | None = None
    """Why the rule asks or denies, shown to the person asked or to the model when denied."""

    def __post_init__(self) -> None:
        """Fail at construction on a `command` with no words or unbalanced quotes."""
        if self.command is not None and not _loose(_words(self.command)):
            raise UserError(f'PermissionRule.command must be a shell command, got {self.command!r}.')


class PermissionRuleSpec(TypedDict, total=False):
    """A `PermissionRule` in an agent spec, where `tools` cannot be a predicate."""

    verdict: Required[PermissionVerdict]
    tools: SerializableToolSelector
    command: str
    args: dict[str, str]
    writes: list[str]
    remember: bool
    reason: str


@dataclass
class _Segment:
    words: list[str] = field(default_factory=list[str])
    redirected: bool = False
    targets: list[str] = field(default_factory=list[str])
    """The files its output redirections write."""
    descriptors: set[int] = field(default_factory=set[int])
    """Indexes of `words` that may be the file descriptor of the redirection after them, as in `2>`."""


def _words(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return []


def _chars(command: str) -> Iterator[tuple[str, str]]:
    """Each character of `command` other than quoting syntax, with how it is quoted: `''`, a quote, or a backslash."""
    quote = ''
    escaped = comment = False
    previous = ' '
    for char in command:
        if comment:
            comment = char != '\n'
        elif escaped:
            escaped = False
            yield char, '\\'
        elif char == '\\' and quote != "'":
            escaped = True
        elif char == quote:
            quote = ''
        elif not quote and char in '\'"':
            quote = char
        elif not quote and char == '#' and (previous.isspace() or previous in _OPERATOR_CHARS):
            comment = True  # the shell ignores the rest of the line, quotes included
        else:
            yield char, quote
        previous = char


def _quotes_an_operator(command: str) -> bool:
    """Whether `command` quotes or escapes an operator character, which `shlex` would not tell apart from a real one."""
    return any(char in _OPERATOR_CHARS and how for char, how in _chars(command))


def _expands(command: str) -> bool:
    """Whether the shell expands part of `command`, which could hide a rule's words from a scan of its text.

    That is `$` or a backtick outside single quotes, an unquoted `{` (brace expansion), or a line continuation.
    """
    return any(
        (char in '$`' and how in ('', '"')) or (char == '{' and not how) or (char == '\n' and how == '\\')
        for char, how in _chars(command)
    )


def _tokens(command: str) -> list[str] | None:
    """`command`'s words and operators, or `None` when it has syntax the lexer cannot follow."""
    if any(marker in command for marker in _UNSPLITTABLE) or _quotes_an_operator(command) or _expands(command):
        return None
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ''
    try:
        return list(lexer)
    except ValueError:
        return None


def _is_word(token: str) -> bool:
    """Whether a token is a word rather than an operator; an empty quoted argument lexes as an empty word."""
    return not token or not set(token) <= _OPERATOR_CHARS


def _segments(command: str) -> list[_Segment] | None:
    """The simple commands in `command`, or `None` when its syntax is too complex to split safely."""
    tokens = _tokens(command)
    if tokens is None:
        return None
    segments = [_Segment()]
    target = False
    for token, following in itertools.pairwise([*tokens, '']):
        segment = segments[-1]
        if target:
            target = False
        elif token in _SEPARATORS:
            segments.append(_Segment())
        elif _is_word(token):
            segment.words.append(token)
        elif _UNSPLITTABLE_OPERATOR.search(token) or token not in _REDIRECTS:
            return None  # such as `;>`, two operators the lexer joined
        else:
            target = True
            _redirect(segment, token, following)
    return [segment for segment in segments if segment.words or segment.redirected]


def _redirect(segment: _Segment, operator: str, following: str) -> None:
    """Note on `segment` a redirection `operator` to `following`, and the descriptor it may follow."""
    segment.redirected |= (operator, following) not in _HARMLESS_REDIRECTS
    to_file = '>' in operator and _is_word(following) and not _DESCRIPTOR.fullmatch(f'{operator}{following}')
    if to_file and following:
        segment.targets.append(following)
    if segment.words and segment.words[-1].isdigit():
        segment.descriptors.add(len(segment.words) - 1)


def _loose(words: Iterable[str]) -> list[str]:
    """`words` split again at whitespace and shell punctuation, so a quoted command such as `sh -c '...'` shows."""
    return [part for word in words for part in _LOOSE_SPLIT.split(word) if part]


def _matches_word(word: str, expected: str) -> bool:
    """Whether `word` is `expected`, or a pattern with a literal character that could expand into it, such as `r[m]`.

    A bare wildcard such as `*` stands for any file, not for the program or flag a rule names.
    """
    return word == expected or (
        _GLOB.search(word) is not None and _LITERAL.search(word) is not None and fnmatchcase(expected, word)
    )


def _contains(words: Sequence[str], rule: Sequence[str]) -> bool:
    """Whether `rule`'s first word is in `words`, followed by the rest in order, other words allowed in between.

    The first word also matches a path ending in it. A short-option cluster such as `-rf` matches when the options
    after the first word include its letters in any grouping or case, as in `-fr`, `-Rf`, or `-r -f`.
    """
    head, rest = rule[0], rule[1:]
    start = next(
        (
            i
            for i, word in enumerate(words)
            if _matches_word(word, head) or _matches_word(posixpath.basename(word), head)
        ),
        None,
    )
    if start is None:
        return False
    following = words[start + 1 :]
    letters = {letter for word in following if _OPTIONS.fullmatch(word) for letter in word[1:].lower()}
    remaining = iter(following)
    return all(
        set(expected[1:].lower()) <= letters or any(_matches_word(word, expected) for word in following)
        if _OPTIONS.fullmatch(expected)
        else any(_matches_word(word, expected) for word in remaining)
        for expected in rest
    )


class _CommandRule(NamedTuple):
    rule: PermissionRule[Any]
    words: list[str]
    loose: list[str]


def _as_data(rule: PermissionRule[Any] | None) -> PermissionRule[Any] | None:
    """`rule` for a match inside quoted text, which may only be data such as a commit message: a deny asks instead."""
    return replace(rule, verdict='ask') if rule is not None and rule.verdict == 'deny' else rule


def _segment_rule(rules: Sequence[_CommandRule], segment: _Segment) -> PermissionRule[Any] | None:
    """The strictest rule matching one simple command: allow rules by prefix, others in its words or a quoted one."""
    # A number before a redirection may be its file descriptor or an argument, so either reading can match.
    readings = (segment.words, [word for index, word in enumerate(segment.words) if index not in segment.descriptors])
    quoted = [_loose([word]) for word in segment.words if _LOOSE_SPLIT.search(word)]
    matched = (_match(parsed, segment, readings, quoted) for parsed in rules)
    return _strictest(rule for rule in matched if rule is not None)


def _match(
    parsed: _CommandRule, segment: _Segment, readings: Iterable[list[str]], quoted: Iterable[list[str]]
) -> PermissionRule[Any] | None:
    """What `parsed` makes of one simple command: its rule, the rule as for data, or `None`."""
    if parsed.rule.verdict == 'allow':
        allowed = not segment.redirected and segment.words[: len(parsed.words)] == parsed.words
        return parsed.rule if allowed else None
    if any(_contains(reading, parsed.words) for reading in readings):
        return parsed.rule
    if any(_contains(parts, parsed.loose) for parts in quoted):
        return _as_data(parsed.rule)
    return None


def _strictest(rules: Iterable[PermissionRule[Any]]) -> PermissionRule[Any] | None:
    found: PermissionRule[Any] | None = None
    for rule in rules:
        if found is None or _SEVERITY[rule.verdict] > _SEVERITY[found.verdict]:
            found = rule
    return found


_UNSPLITTABLE_RULE = PermissionRule[Any](
    'ask', reason='Permission rules cannot split this command into simple commands, so it asks first.'
)


def _restricts(rules: Iterable[PermissionRule[Any]]) -> bool:
    return any(rule.verdict != 'allow' for rule in rules)


def _unquoted(command: str) -> str:
    """`command` with quoted spaces and punctuation as placeholders, so quoted text stays one word."""
    return ''.join('\0' if how and _LOOSE_SPLIT.match(char) else char for char, how in _chars(command))


def _globbed_name(segments: Iterable[_Segment]) -> bool:
    """Whether a command name is a pattern, such as `/bin/r[m]`, which the shell expands into the program run."""
    return any(_GLOB.search(segment.words[0]) for segment in segments if segment.words)


def _unsplittable_rule(
    rules: Sequence[PermissionRule[Any]], command: str, *, expands: bool, posix: bool = True
) -> PermissionRule[Any] | None:
    """Match a command too complex to split word by word, quotes removed; no rule allows it.

    When the shell `expands` part of it, a rule's words could be hidden, so an ask or deny rule makes it ask.
    PowerShell names are case-insensitive, so without `posix` words are compared ignoring case.
    """
    if not _restricts(rules):
        return None
    fold = str if posix else str.lower
    restrictive = [(rule, _loose(_words(fold(rule.command or '')))) for rule in rules if rule.verdict != 'allow']

    def strictest_in(text: str) -> PermissionRule[Any] | None:
        words = _loose([fold(_REDIRECTION.sub(' ', text))])
        return _strictest(rule for rule, rule_words in restrictive if _contains(words, rule_words))

    everywhere = _as_data(strictest_in(re.sub(r'[\'"\\]', '', command)))
    found = _strictest(rule for rule in (strictest_in(_unquoted(command)), everywhere) if rule is not None)
    return found or (_UNSPLITTABLE_RULE if expands else None)


def _command_rule(rules: Sequence[PermissionRule[Any]], command: str, *, posix: bool) -> PermissionRule[Any] | None:
    """The rule deciding a shell command: the strictest any simple command matches, `'allow'` only if all do."""
    if len(command) > _COMMAND_LIMIT:
        return _UNSPLITTABLE_RULE if _restricts(rules) else None
    segments = _segments(command) if posix else None
    if segments is None:
        return _unsplittable_rule(rules, command, expands=_expands(command), posix=posix)
    if _globbed_name(segments):
        return _unsplittable_rule(rules, command, expands=True)
    parsed = [_CommandRule(rule, words := _words(rule.command or ''), _loose(words)) for rule in rules]
    deciders = [_segment_rule(parsed, segment) for segment in segments]
    restrictive = _strictest(rule for rule in deciders if rule is not None and rule.verdict != 'allow')
    if restrictive is not None or None in deciders:
        return restrictive
    return deciders[0] if deciders else None


def _arg_matches(rule: PermissionRule[Any], value: object, glob: str, *, posix: bool) -> bool:
    """Whether a string argument matches `glob` as given and as a normalized path: both for `'allow'`, else either.

    For `'ask'` and `'deny'` the glob also matches the end of a longer path, such as an absolute one. On Windows
    paths are compared case-insensitively, with `/` for separators.
    """
    if not isinstance(value, str):
        return False
    if len(value) > _GLOB_LIMIT:
        return rule.verdict != 'allow'
    forms = [value, posixpath.normpath(value)]
    if not posix:
        forms = [form.replace('\\', '/').lower() for form in (value, ntpath.normpath(value))]
        glob = glob.lower()
    if rule.verdict == 'allow':
        return all(fnmatchcase(form, glob) for form in forms)
    return any(fnmatchcase(form, glob) or fnmatchcase(form, f'*/{glob}') for form in forms)


_WRITE_EVERY_OPERAND = frozenset({'tee', 'rm', 'truncate'})
_WRITE_DESTINATION = frozenset({'cp', 'install', 'ln', 'mv'})
_WRITE_IN_PLACE = frozenset({'sed', 'perl'})
_IN_PLACE_OPTION = re.compile(r'-[A-Za-z]*i(.*)|--(?:i|in|in-|in-p|in-pl|in-pla|in-plac|in-place)(?:=(.*))?')
"""`sed -i` or `perl -i`, with the backup suffix, if any, as its group."""
_WRITERS = _WRITE_EVERY_OPERAND | _WRITE_DESTINATION | _WRITE_IN_PLACE
_BACKUP_OPTION = re.compile(r'--b|--su|-[A-Za-z]*[bS]')
"""A `cp`, `install`, `ln` or `mv` option that makes or names a backup of the destination."""
_SHORT_TARGET_DIRECTORY = re.compile(r'-[A-Za-z]*?t(.*)')


def _target_directory(arg: str) -> str | None:
    """The directory a `-t` or `--target-directory` option, or a GNU abbreviation of it, names in `arg`.

    `''` when it is in the next argument, `None` for another option.
    """
    name, _, value = arg.partition('=')
    if len(name) > 3 and '--target-directory'.startswith(name):
        return value
    match = None if arg.startswith('--') else _SHORT_TARGET_DIRECTORY.fullmatch(arg)
    return None if match is None else match[1]


def _split_options(args: Sequence[str], *, target: bool) -> tuple[list[str], list[str]]:
    """`args`' options and operands, with `target` a `-t` option holding its directory; all after `--` are operands."""
    options: list[str] = []
    operands: list[str] = []
    words = iter(args)
    for arg in words:
        if arg == '--':
            operands += words
        elif not arg.startswith('-'):
            operands.append(arg)
        elif target and _target_directory(arg) == '':
            options.append(f'--target-directory={next(words, "")}')
        else:
            options.append(arg)
    return options, operands


def _destinations(options: Sequence[str], operands: Sequence[str]) -> list[str] | None:
    """Each operand in `cp`, `install`, `ln` or `mv`'s `-t` directory, else in its last one; `None` past a size budget."""
    directory = next(
        (directory for arg in options if (directory := _target_directory(arg)) is not None),
        operands[-1] if operands else '',
    )
    if len(directory) * len(operands) > _COMMAND_LIMIT:
        return None
    return [posixpath.join(directory, posixpath.basename(operand)) for operand in operands]


def shell_write_targets(command: str) -> list[str] | None:
    """Best effort: the files a POSIX command writes, or `None` when it can't tell.

    `None` is for a command too complex or too long to split, holding a `#`, or naming its program with a pattern. Otherwise it is
    the target of a `>`, `>>` or `>&` redirection, the operands of `tee`, `rm`, `truncate`, `cp`, `install`, `ln` and
    `mv`, with each in a `-t` directory or in the last operand, as for a directory, and the operands of `sed -i` or
    `perl -i`, with their backup suffix. Scripts, `cd`, and commands that run other
    commands, such as `git apply` or `python x.py`, are not seen through.
    """
    # A `#` may start a comment, which the lexer would read as operands.
    segments = None if len(command) > _COMMAND_LIMIT or '#' in command else _segments(command)
    if segments is None:
        return None
    targets: list[str] = []
    for segment in segments:
        written = _segment_targets(segment)
        if written is None:
            return None
        targets += written
    return targets


def _segment_targets(segment: _Segment) -> list[str] | None:
    """The files one simple command writes, or `None` when it can't tell."""
    # The program is the first word that isn't a redirection's descriptor or an assignment.
    words = [
        (index, word)
        for index, word in enumerate(segment.words)
        if index not in segment.descriptors and not _ASSIGNMENT.match(word)
    ]
    if words and _GLOB.search(words[0][1]):
        return None
    found = next(((index, name) for index, word in words if (name := posixpath.basename(word)) in _WRITERS), None)
    if found is None:
        return segment.targets
    index, name = found
    options, operands = _split_options(segment.words[index + 1 :], target=name in _WRITE_DESTINATION)
    written = _operand_targets(name, options, operands)
    return None if written is None else [*segment.targets, *written]


def _operand_targets(name: str, options: Sequence[str], operands: Sequence[str]) -> list[str] | None:
    """The files writer `name` writes given its `options` and `operands`, or `None` when it can't tell."""
    if name in _WRITE_EVERY_OPERAND:
        return list(operands)
    if name in _WRITE_DESTINATION:
        destinations = _destinations(options, operands)
        if destinations is None:
            return None
        # Every operand, as an option's value can follow the destination, as in `install a b -m 0644`;
        # a backup may take any name, so any file may be written.
        backup = ['*'] if any(_BACKUP_OPTION.match(arg) for arg in options) else []
        return [*operands, *destinations, *backup]
    in_place = [match for arg in options if (match := _IN_PLACE_OPTION.fullmatch(arg))]
    if not in_place:
        return []
    suffix = in_place[-1][1] or in_place[-1][2]
    return [*operands, *(f'{operand}{suffix}' for operand in operands if suffix)]


def _written(command: str | None, paths: Sequence[str], *, posix: bool) -> list[str] | None:
    """The paths a call writes, for `writes` rules; `None` for a command naming a shell pattern, which may be any."""
    if command is None:
        return list(paths)
    targets = shell_write_targets(command) if posix else None
    if targets is None:
        # PowerShell also passes a value as `-Name:value`, and a list as `a,b`.
        unquoted = re.sub(r'[\'"\\]' if posix else r'[\'"`]|(?<!\w)-\w+:', '', command)
        targets = _loose([re.sub(r'=' if posix else r'[=,]', ' ', unquoted)])  # also `--opt=PATH`
        if _expands(command) and ('>' in command or any(posixpath.basename(word) in _WRITERS for word in targets)):
            return None  # an expanded word may be the file written
    return None if any(_GLOB.search(target) for target in targets) else targets


def _writes_match(
    rule: PermissionRule[Any], *, command: str | None, paths: Sequence[str], written: list[str] | None, posix: bool
) -> bool:
    """Whether the paths a call writes match `rule.writes`: any of them for ask and deny, a file write's for allow.

    Ask and deny also match a command writing a folder a glob names, such as `mv .pax old` for `.pax/*`.
    """
    if not rule.writes:
        return True
    if rule.verdict == 'allow':
        return (
            command is None
            and bool(paths)
            and all(any(_arg_matches(rule, path, glob, posix=posix) for glob in rule.writes) for path in paths)
        )
    if written is None:
        return True
    globs = list(rule.writes)
    if command is not None:
        globs += [folder for glob in globs for folder in _folders(glob)]
    return any(_arg_matches(rule, value, glob, posix=posix) for value in written for glob in globs)


def _folders(glob: str) -> list[str]:
    """The folders `glob` names, such as `.agents` and `.agents/skills` for `.agents/skills/*`."""
    parts = posixpath.normpath(glob).split('/')[:-1]
    return ['/'.join(parts[: end + 1]) for end in range(len(parts))]


def _applies(
    rule: PermissionRule[Any],
    *,
    command: str | None,
    command_arg: str | None,
    args: Mapping[str, Any],
    paths: Sequence[str],
    written: list[str] | None,
    posix: bool,
) -> bool:
    """Whether `rule`'s `args` and `writes` match the call; an allow globbing the command argument never does."""
    if rule.verdict == 'allow' and command_arg in rule.args:
        return False
    if not all(_arg_matches(rule, args.get(name), glob, posix=posix) for name, glob in rule.args.items()):
        return False
    return _writes_match(rule, command=command, paths=paths, written=written, posix=posix)


def decide(
    rules: Sequence[PermissionRule[Any]],
    *,
    command: str | None,
    command_arg: str | None,
    args: Mapping[str, Any],
    paths: Sequence[str] = (),
    posix: bool,
) -> PermissionRule[Any] | None:
    """The rule deciding a call to a tool `rules` all apply to, or `None` when no rule does.

    An allow rule that globs the shell command argument (`command_arg`) is skipped: only `command` splits a command.
    `paths` are the spellings of the file a file write tool writes: an allow needs every one to match. With `posix=False`, for a Windows
    workspace, a command is never split, since PowerShell quotes differently. An ask is never remembered when any
    matching ask rule says so.
    """
    written = _written(command, paths, posix=posix) if any(rule.writes for rule in rules) else []
    applicable = [
        rule
        for rule in rules
        if _applies(
            rule, command=command, command_arg=command_arg, args=args, paths=paths, written=written, posix=posix
        )
    ]
    found = [rule for rule in applicable if rule.command is None]
    command_rules = [rule for rule in applicable if rule.command is not None]
    if command is not None and command_rules:
        decided = _command_rule(command_rules, command, posix=posix)
        if decided is not None:
            found.append(decided)
    result = _strictest(found)
    if result is not None and result.verdict == 'ask' and _one_time(applicable, command, posix=posix):
        return replace(result, remember=False)
    return result


def _one_time(rules: Sequence[PermissionRule[Any]], command: str | None, *, posix: bool) -> bool:
    """Whether an ask rule with `remember=False` among `rules` matches the call."""
    return any(
        rule.verdict == 'ask'
        and not rule.remember
        and (rule.command is None or (command is not None and _command_rule([rule], command, posix=posix)))
        for rule in rules
    )
