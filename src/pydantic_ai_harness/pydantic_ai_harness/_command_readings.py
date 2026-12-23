"""Read a shell command with a program's pre-subcommand options removed."""

import re

PROGRAM_END = r"""(\.(exe|cmd|bat))?["']?"""
"""What may follow a program's name before its arguments: a Windows suffix such as `.exe`, and a closing quote."""

_SHELL_WORDS = (
    r"""[^\s"'\\;&|<>]|\\.|"(?:[^"\\]|\\.)*+"|'[^']*'""",
    r"""[^\s"';&|<>]|"[^"]*"|'[^']*'""",
)
"""One shell word under two readings of a backslash: escaping the next character, as POSIX shells do, and part of a
value, as in the Windows path `C:\\repo\\`. Every repeat in a word is possessive, so a word has one reading."""

_GIT_VALUE_OPTIONS = r'(?-i:-[Cc])|--(?:git-dir|work-tree|namespace|config-env|attr-source|shallow-file|super-prefix)'
"""The options `git` takes before its subcommand whose value is the next word, as in `-C repo` or `--git-dir .git`."""
GIT_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bgit{PROGRAM_END})(?:\s++(?:(?:{_GIT_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)
"""`git` and one or more options before its subcommand, each with its value when it takes one, quoted or not.

Any other option counts as taking no value, and `.git` is a folder, not the program. Every repeat is possessive,
so each word has one reading and a command is read once, in linear time.
"""


_PIP_VALUE_OPTIONS = (
    r'--(?:python|log|log-file|local-log|keyring-provider|proxy|retries|timeout|exists-action|trusted-host|cert|client-cert|'
    r'cache-dir|use-feature|use-deprecated|resume-retries)'
)
"""`pip`'s general options before its subcommand whose value is the next word, as in `--python /path/to/python`."""
_PIP_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bpip3?{PROGRAM_END})(?:\s++(?:(?:{_PIP_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_NPM_VALUE_OPTIONS = (
    r'(?-i:-[BDEHOPSadfghlnpqsvy]*[CcLmw])|--(?:prefix|location|call|cache|registry|userconfig|globalconfig|proxy|https-proxy|noproxy|'
    r'cafile|cert|key|ca|loglevel|workspace|include|omit|only|tag|before|save-prefix|fetch-retries|'
    r'fetch-retry-factor|fetch-retry-mintimeout|fetch-retry-maxtimeout|fetch-timeout|maxsockets|otp|editor|'
    r'shell|script-shell|message)'
)
"""`npm`'s config options before its subcommand whose value is the next word, as in `--prefix /tmp` or `-C /tmp`."""
_NPM_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bnpm{PROGRAM_END})(?:\s++(?:(?:{_NPM_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_PNPM_VALUE_OPTIONS = (
    r'(?-i:-[DEHLOPSdfghilpqrsvw]*[CF])|--(?:dir|filter|store-dir|state-dir|npmrc-auth-file|userconfig|workspace-packages|registry|'
    r'https-proxy|http-proxy|no-proxy|reporter|loglevel|filter-prod|test-pattern|changed-files-ignore-pattern|'
    r'workspace-concurrency|env-file)'
)
"""`pnpm`'s rc-options before its subcommand whose value is the next word, as in `--dir /tmp` or `-F pkg`."""
_PNPM_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bpnpm{PROGRAM_END})(?:\s++(?:(?:{_PNPM_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_YARN_VALUE_OPTIONS = (
    r'--(?:emoji|prod|production|scripts-prepend-node-path)(?!\s++(?:-|install\b))|'
    r'--(?:cache-folder|cwd|global-folder|https-proxy|link-folder|modules-folder|mutex|network-concurrency|'
    r'network-timeout|otp|preferred-cache-folder|proxy|registry|use-yarnrc)'
)
"""`yarn`'s options before its subcommand whose value is the next word, as in `--cwd /tmp`. Its `--emoji`,
`--prod`/`--production` and `--scripts-prepend-node-path` take an optional value. Yarn 1's parser binds the next
non-option word to them, `install` included. This pattern leaves `install` unbound, because `yarn --prod install`
then has no command word and runs yarn's default `install`, so reading `install` as the subcommand asks for that
install; `yarn --prod install left-pad`, which runs the script `left-pad`, asks too."""
_YARN_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\byarn{PROGRAM_END})(?:\s++(?:(?:{_YARN_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_GEM_VALUE_OPTIONS = r'(?-i:-C)|--config-file'
"""`gem -C PATH`, which changes directory before the command, and `--config-file`, its common option taking a
separate value. `--install-dir`, `--user-install` and `-v VERSION` come after `install`."""
_GEM_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bgem{PROGRAM_END})(?:\s++(?:(?:{_GEM_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_CARGO_VALUE_OPTIONS = r'(?-i:-[hqvV]*[ZC])|--(?:color|config|explain)'
"""`cargo`'s options before its subcommand whose value is the next word, as in `--color always` or `-Z flag`."""
_CARGO_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bcargo{PROGRAM_END})(?:\s++(?:\+(?:{part})++|(?:{_CARGO_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_BREW_GLOBAL_OPTIONS = tuple(
    re.compile(rf'((?<!\.)\bbrew{PROGRAM_END})(?:\s++(?:-(?:{part})++))++\s*+', re.IGNORECASE) for part in _SHELL_WORDS
)
"""`brew` takes no option value before its subcommand: its `--prefix`, `--cellar` and `--cache` words are info
commands taking no value, and its other options follow the subcommand."""

_APT_VALUE_OPTIONS = (
    r'(?-i:-[bdfhimqsuvyUV]*[octaPSe])|--(?:option|config-file|target-release|default-release|host-architecture|build-profiles|'
    r'snapshot|comment|cli-version|error-on|with-source)'
)
"""`apt`'s and `apt-get`'s options before their subcommand whose value is the next word, as in `-o k=v`."""
_APT_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bapt{PROGRAM_END})(?:\s++(?:(?:{_APT_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)
_APT_GET_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bapt-get{PROGRAM_END})(?:\s++(?:(?:{_APT_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_UV_VALUE_OPTIONS = (
    r'--(?:cache-dir|color|allow-insecure-host|trusted-host|tls-ca-store|directory|project|config-file|'
    r'preview-features|python-preference|python-fetch)'
)
"""`uv`'s global options before its subcommand whose value is the next word, as in `--directory pkg`."""
_UV_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\buv{PROGRAM_END})(?:\s++(?:(?:{_UV_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

GLOBAL_OPTIONS_BY_PROGRAM: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    ('git', GIT_GLOBAL_OPTIONS),
    ('pip', _PIP_GLOBAL_OPTIONS),
    ('npm', _NPM_GLOBAL_OPTIONS),
    ('pnpm', _PNPM_GLOBAL_OPTIONS),
    ('yarn', _YARN_GLOBAL_OPTIONS),
    ('gem', _GEM_GLOBAL_OPTIONS),
    ('cargo', _CARGO_GLOBAL_OPTIONS),
    ('brew', _BREW_GLOBAL_OPTIONS),
    ('apt', _APT_GLOBAL_OPTIONS),
    ('apt-get', _APT_GET_GLOBAL_OPTIONS),
    ('uv', _UV_GLOBAL_OPTIONS),
)
"""Each program whose options before its subcommand are read out, with the patterns that match them, in both
readings of a backslash: `program` and one or more options before its subcommand, each with its value when it
takes one, quoted or not. Each program's value options are its `_X_VALUE_OPTIONS` string beside its patterns: a
listed option takes the next word as its value, any other option counts as taking none, and a dotted program
name is a folder, not the program. A joined short-option word made of the program's no-value shorts and ending
in a listed letter, as in `npm -gC /tmp`, takes the next word for that letter; a value-taking letter ends the
scan, so an attached value such as apt's `-tunstable` is never re-read as more shorts. Short options are scoped
`(?-i:...)`, so an option's other case never takes a value. Every repeat is possessive, so each word has one
reading and a command is read once, in linear time."""


def command_readings(command: str, programs: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...]) -> tuple[str, ...]:
    """The command as written, and with each named program's pre-subcommand options removed.

    Only a program the command names, searched the way the patterns search with `re.IGNORECASE` (so `İ` and `ı`
    count as `i`), is read out. Each match is replaced by the program name and
    one space, so what follows the options stays a word of its own, as in `git -C repo"push`.
    """
    return tuple(
        dict.fromkeys(
            (
                command,
                *(
                    options.sub(r'\1 ', command)
                    for name, patterns in programs
                    if re.search(re.escape(name), command, re.IGNORECASE)
                    for options in patterns
                ),
            )
        )
    )
