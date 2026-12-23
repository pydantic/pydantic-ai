"""Read a shell command with a program's pre-subcommand options removed."""

import re

PROGRAM_END = r"""(\.(exe|cmd|bat))?["']?"""
"""What may follow a program's name before its arguments: a Windows suffix such as `.exe`, and a closing quote."""

SHELL_WORDS = (
    r"""[^\s"'\\;&|<>]|\\.|"(?:[^"\\]|\\.)*+"|'[^']*'""",
    r"""[^\s"';&|<>]|"[^"]*"|'[^']*'""",
)
"""One shell word under two readings of a backslash: escaping the next character, as POSIX shells do, and part of a
value, as in the Windows path `C:\\repo\\`. Every repeat in a word is possessive, so a word has one reading."""

GIT_VALUE_OPTIONS = r'(?-i:-[Cc])|--(?:git-dir|work-tree|namespace|config-env|attr-source|shallow-file|super-prefix)'
"""The options `git` takes before its subcommand whose value is the next word, as in `-C repo` or `--git-dir .git`."""
GIT_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bgit{PROGRAM_END})(?:\s++(?:(?:{GIT_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in SHELL_WORDS
)
"""`git` and one or more options before its subcommand, each with its value when it takes one, quoted or not.

Any other option counts as taking no value, and `.git` is a folder, not the program. Every repeat is possessive,
so each word has one reading and a command is read once, in linear time.
"""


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
