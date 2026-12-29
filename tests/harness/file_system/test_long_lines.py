"""`FileSystem.max_line_chars` and the count header that starts `search_files` and `grep` results."""

from pathlib import Path

import pytest

from pydantic_ai.workspaces import LocalWorkspaceBackend, ReadOnlyWorkspace, Workspace, WorkspaceBackend
from pydantic_ai_harness.file_system import FILE_SYSTEM_TOOL_NAMES, FileSystem, FileSystemToolset

ONE = '[1 matching line in 1 file]\n'

WIDE = 'é' * 5000 + 'needle' + 'z' * 5000
"""A line whose match is past column 4096, in two-byte characters, so `rg`'s byte column differs from its offset."""

WIDE_MATCH = f'…{"é" * 10}needlezzzz… [line 1 is 10,006 chars; 20 shown around the match]'
"""`WIDE` cut to 20 characters centred on the start of its match."""

REPLACEMENT = '\ufffd'
"""What an invalid UTF-8 byte reads back as."""


def toolset(*, max_line_chars: int | None = 2000, max_search_results: int = 1000) -> FileSystemToolset[None]:
    built = FileSystem[None](
        tools=FILE_SYSTEM_TOOL_NAMES,
        content_hashes=False,
        max_line_chars=max_line_chars,
        max_search_results=max_search_results,
    ).get_toolset()
    assert isinstance(built, FileSystemToolset)
    return built


SEARCHES = pytest.mark.parametrize('search', ['ripgrep', 'posix', 'walk'])
"""Each way a search runs: `rg`, the POSIX fallback without it, and a walk where commands can't run."""


def workspace_for(search: str, root: Path, no_rg_path: str) -> WorkspaceBackend:
    if search == 'ripgrep':
        return LocalWorkspaceBackend(root)
    if search == 'posix':
        return LocalWorkspaceBackend(root, env={'PATH': no_rg_path})
    return ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(root)))


class TestReadFile:
    async def test_long_line_keeps_its_start_and_names_its_length(self, tmp_path: Path) -> None:
        (tmp_path / 'min.js').write_text('a' * 16_384 + '\nshort\n')
        result = await toolset().read_file('min.js', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == (
            f'[min.js | 2 lines]\n     1\t{"a" * 2000}… [line 1 is 16,384 chars; first 2,000 shown; '
            'grep with a pattern shows the text around each match]\n     2\tshort\n'
        )

    async def test_the_hint_names_a_search_the_toolset_offers(self, tmp_path: Path) -> None:
        (tmp_path / 'min.js').write_bytes(b'a' * 30 + b'\r\nshort')
        workspace = LocalWorkspaceBackend(tmp_path)
        search_files = FileSystem[None](content_hashes=False, max_line_chars=20).get_toolset()
        assert isinstance(search_files, FileSystemToolset)
        assert await search_files.read_file('min.js', workspace=workspace) == (
            f'[min.js | 2 lines]\n     1\t{"a" * 20}… [line 1 is 30 chars; first 20 shown; '
            'search_files with a pattern shows the text around each match]\r\n     2\tshort\n'
        )
        no_search = FileSystem[None](tools=['read_file'], content_hashes=False, max_line_chars=20).get_toolset()
        assert isinstance(no_search, FileSystemToolset)
        assert await no_search.read_file('min.js', workspace=workspace) == (
            f'[min.js | 2 lines]\n     1\t{"a" * 20}… [line 1 is 30 chars; first 20 shown]\r\n     2\tshort\n'
        )

    async def test_a_line_at_the_cap_is_unchanged(self, tmp_path: Path) -> None:
        (tmp_path / 'a.txt').write_text('a' * 20 + '\n')
        result = await toolset(max_line_chars=20).read_file('a.txt', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == f'[a.txt | 1 lines]\n     1\t{"a" * 20}\n'

    async def test_none_shows_every_line_whole(self, tmp_path: Path) -> None:
        (tmp_path / 'min.js').write_text('a' * 16_384 + '\n')
        result = await toolset(max_line_chars=None).read_file('min.js', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == f'[min.js | 1 lines]\n     1\t{"a" * 16_384}\n'


class TestSearch:
    @SEARCHES
    async def test_long_match_line_is_cut_around_the_match(self, tmp_path: Path, no_rg_path: str, search: str) -> None:
        search_workspace = workspace_for(search, tmp_path, no_rg_path)
        (tmp_path / 'a.txt').write_text(f'{WIDE}\n')
        tools = toolset(max_line_chars=20)
        expected = f'{ONE}a.txt:1:{WIDE_MATCH}'
        assert await tools.search_files('needle', workspace=search_workspace) == expected
        assert await tools.grep('needle', workspace=search_workspace) == expected

    @SEARCHES
    async def test_none_shows_the_whole_line(self, tmp_path: Path, no_rg_path: str, search: str) -> None:
        search_workspace = workspace_for(search, tmp_path, no_rg_path)
        (tmp_path / 'a.txt').write_text(f'{WIDE}\n')
        tools = toolset(max_line_chars=None)
        assert await tools.search_files('needle', workspace=search_workspace) == f'{ONE}a.txt:1:{WIDE}'

    async def test_default_cap_keeps_2000_characters(self, tmp_path: Path) -> None:
        (tmp_path / 'a.txt').write_text(f'{WIDE}\n')
        result = await toolset().grep('needle', workspace=LocalWorkspaceBackend(tmp_path))
        window = 'é' * 1000 + 'needle' + 'z' * 994
        assert result == f'{ONE}a.txt:1:…{window}… [line 1 is 10,006 chars; 2,000 shown around the match]'

    @pytest.mark.parametrize('search', ['ripgrep', 'posix'])
    async def test_context_line_keeps_its_start(self, tmp_path: Path, no_rg_path: str, search: str) -> None:
        (tmp_path / 'a.txt').write_text('c' * 30 + '\nneedle\n')
        workspace = workspace_for(search, tmp_path, no_rg_path)
        assert await toolset(max_line_chars=20).grep('needle', context=1, workspace=workspace) == (
            f'{ONE}a.txt-1-{"c" * 20}… [line 1 is 30 chars; first 20 shown]\na.txt:2:needle'
        )

    async def test_posix_pattern_the_linear_engine_cannot_place_keeps_the_start(
        self, tmp_path: Path, no_rg_path: str
    ) -> None:
        (tmp_path / 'a.txt').write_text(f'{WIDE}\n')
        workspace = LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_path})
        # A backreference: POSIX `grep -E` matches it, the linear-time engine that finds the match cannot compile it.
        assert await toolset(max_line_chars=20).grep('(z)\\1', workspace=workspace) == (
            f'{ONE}a.txt:1:{"é" * 20}… [line 1 is 10,006 chars; first 20 shown]'
        )

    async def test_a_line_ripgrep_cut_says_so(self, tmp_path: Path) -> None:
        """A line past `rg`'s own column bound reaches the host cut, so its length is a lower bound."""
        (tmp_path / 'early.txt').write_text('needle' + 'x' * 200_000 + '\n')
        (tmp_path / 'late.txt').write_text('x' * 200_000 + 'needle\n')
        result = await toolset(max_line_chars=20).grep('needle', workspace=LocalWorkspaceBackend(tmp_path))
        assert result.splitlines() == [
            '[2 matching lines in 2 files]',
            f'early.txt:1:needle{"x" * 14}… [line 1 is over 131,072 chars; 20 shown around the match]',
            f'late.txt:1:…{"x" * 20} [line 1 is over 131,072 chars; last 20 shown; the match is past char 131,072]',
        ]
        # A context line ends in `rg`'s other preview suffix, ` [... omitted end of long line]`.
        (tmp_path / 'context.txt').write_text('c' * 200_000 + '\nneedle\n')
        context = await toolset(max_line_chars=20).grep(
            'needle', path='context.txt', context=1, workspace=LocalWorkspaceBackend(tmp_path)
        )
        assert context == (
            f'{ONE}context.txt-1-{"c" * 20}… [line 1 is over 131,072 chars; first 20 shown]\ncontext.txt:2:needle'
        )

    async def test_a_two_byte_line_is_cut_by_ripgrep_at_131072_characters(self, tmp_path: Path) -> None:
        """`rg` adds its preview suffix to every line over 128 KiB, but keeps 131,072 characters, not bytes."""
        (tmp_path / 'whole.txt').write_text('é' * 100_000 + 'needle\n')
        (tmp_path / 'wide.txt').write_text('é' * 150_000 + 'needle\n')
        result = await toolset(max_line_chars=20).grep('needle', workspace=LocalWorkspaceBackend(tmp_path))
        assert result.splitlines() == [
            '[2 matching lines in 2 files]',
            f'whole.txt:1:…{"é" * 14}needle [line 1 is 100,006 chars; 20 shown around the match]',
            f'wide.txt:1:…{"é" * 20} [line 1 is over 131,072 chars; last 20 shown; the match is past char 131,072]',
        ]

    @pytest.mark.parametrize('search', ['ripgrep', 'walk'])
    async def test_invalid_utf8_line_is_cut_around_the_match(
        self, tmp_path: Path, no_rg_path: str, search: str
    ) -> None:
        """Each invalid byte reads back as a three-byte U+FFFD, so `rg`'s byte column can't place the match."""
        (tmp_path / 'a.txt').write_bytes(b'\xe9' * 5000 + b'needle' + b'z' * 5000 + b'\n')
        workspace = workspace_for(search, tmp_path, no_rg_path)
        tools = toolset(max_line_chars=20)
        expected = f'{ONE}a.txt:1:…{REPLACEMENT * 10}needlezzzz… [line 1 is 10,006 chars; 20 shown around the match]'
        assert await tools.search_files('needle', workspace=workspace) == expected
        assert await tools.grep('needle', workspace=workspace) == expected

    async def test_a_match_far_into_a_huge_line_keeps_the_line_start(self, tmp_path: Path) -> None:
        """Only the start of a line is searched for the match, so a multi-MiB line costs a bounded amount of work."""
        (tmp_path / 'far.txt').write_text('x' * (4 << 20) + 'needle\n')
        (tmp_path / 'near.txt').write_text('x' * 10_000 + 'needle' + 'x' * (4 << 20) + '\n')
        walk = ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
        result = await toolset(max_line_chars=20).search_files('needle', workspace=walk)
        assert result.splitlines() == [
            '[2 matching lines in 2 files]',
            f'far.txt:1:{"x" * 20}… [line 1 is 4,194,310 chars; first 20 shown]',
            f'near.txt:1:…{"x" * 10}needlexxxx… [line 1 is 4,204,310 chars; 20 shown around the match]',
        ]

    @pytest.mark.parametrize('search', ['posix', 'walk'])
    async def test_a_window_without_the_match_keeps_the_line_start(
        self, tmp_path: Path, no_rg_path: str, search: str
    ) -> None:
        """An end anchor matches any prefix that ends in its text, so the first such prefix need not be the match."""
        # The search over prefixes lands on `needle` at the start, where only a prefix ends in it.
        (tmp_path / 'a.txt').write_text('needleneedle\n')
        workspace = workspace_for(search, tmp_path, no_rg_path)
        assert await toolset(max_line_chars=10).search_files('needle$', workspace=workspace) == (
            f'{ONE}a.txt:1:needleneed… [line 1 is 12 chars; first 10 shown]'
        )


class TestCountHeader:
    @SEARCHES
    async def test_counts_matching_lines_and_files(self, tmp_path: Path, no_rg_path: str, search: str) -> None:
        search_workspace = workspace_for(search, tmp_path, no_rg_path)
        (tmp_path / 'a.txt').write_text('needle\nneedle\n')
        (tmp_path / 'b.txt').write_text('needle\n')
        tools = toolset()
        expected = '[3 matching lines in 2 files]\na.txt:1:needle\na.txt:2:needle\nb.txt:1:needle'
        assert await tools.search_files('needle', workspace=search_workspace) == expected
        assert await tools.grep('needle', workspace=search_workspace) == expected
        assert await tools.search_files('absent', workspace=search_workspace) == 'No matches found.'

    @SEARCHES
    async def test_capped_results_give_lower_bounds(self, tmp_path: Path, no_rg_path: str, search: str) -> None:
        search_workspace = workspace_for(search, tmp_path, no_rg_path)
        (tmp_path / 'a.txt').write_text('needle\nneedle\n')
        (tmp_path / 'b.txt').write_text('needle\n')
        result = await toolset(max_search_results=2).search_files('needle', workspace=search_workspace)
        assert result.splitlines()[:3] == [
            '[at least 2 matching lines in at least 1 file, showing the first 2 lines]',
            'a.txt:1:needle',
            'a.txt:2:needle',
        ]

    @pytest.mark.parametrize('search', ['ripgrep', 'posix'])
    async def test_context_lines_are_not_counted(self, tmp_path: Path, no_rg_path: str, search: str) -> None:
        (tmp_path / 'a.txt').write_text('before\nneedle\nafter\n')
        workspace = workspace_for(search, tmp_path, no_rg_path)
        assert await toolset().grep('needle', context=1, workspace=workspace) == (
            f'{ONE}a.txt-1-before\na.txt:2:needle\na.txt-3-after'
        )


def test_max_line_chars_defaults_to_2000_and_must_be_positive() -> None:
    assert FileSystem().max_line_chars == 2000
    assert FileSystem(max_line_chars=None).max_line_chars is None
    with pytest.raises(ValueError, match='max_line_chars must be a positive integer'):
        FileSystem(max_line_chars=0)
