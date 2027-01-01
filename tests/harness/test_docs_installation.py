"""Keep user-facing Python installation examples available for pip and uv."""

import re
from pathlib import Path

_ROOT = Path(__file__).parents[2]
_HARNESS = _ROOT / 'src' / 'pydantic_ai_harness'
_PAGES = sorted((_ROOT / 'docs' / 'harness').rglob('*.md'))
_READMES = [_HARNESS / 'README.md', *sorted((_HARNESS / 'pydantic_ai_harness').rglob('README.md'))]
_INSTALL = re.compile(r'^[ \t]*(?:pip[ \t]+install|uv[ \t]+add)[ \t]+(.+)$', re.MULTILINE)


def test_docs_installation_commands_use_shorthand() -> None:
    shorthand = re.compile(r'^```bash\n(?:pip/uv-add|py-cli) [^\n]+\n```', re.MULTILINE)
    for path in _PAGES:
        text = path.read_text(encoding='utf-8')
        assert not _INSTALL.search(text), f'{path}: use pip/uv-add in a bash fence instead of hand-written install tabs'
        assert not re.search(r'\b(?:pip/uv-add|py-cli)\b', shorthand.sub('', text)), (
            f'{path}: each shorthand command needs its own single-line bash fence'
        )


def test_installation_commands_are_paired() -> None:
    pair = re.compile(
        r'^uv:\n\n```bash\n'
        r'uv add (?P<args>[^\n]+)\n'
        r'(?P<uv_followup>(?:(?!```)[^\n]*\n)*)```\n\n'
        r'pip:\n\n```bash\n'
        r'pip install (?P=args)\n'
        r'(?P<pip_followup>(?:(?!```)[^\n]*\n)*)```',
        re.MULTILINE,
    )
    for path in _READMES:
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'\b(?:pip/uv-add|py-cli)\b', text), f'{path}: READMEs need executable commands'
        for match in pair.finditer(text):
            assert not _INSTALL.search(match['pip_followup'] + match['uv_followup']), (
                f'{path}: additional installation commands need their own paired blocks'
            )
        assert not _INSTALL.search(pair.sub('', text)), (
            f'{path}: each installation needs adjacent labeled uv / pip blocks, uv first, with identical package arguments'
        )


def test_installation_commands_are_not_inline() -> None:
    for path in (*_PAGES, *_READMES):
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'`(?:pip[ \t]+install|uv[ \t]+add)[ \t]+[^`]+`', text), (
            f'{path}: move inline installation commands into fenced installation examples'
        )
